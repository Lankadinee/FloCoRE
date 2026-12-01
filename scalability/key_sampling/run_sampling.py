"""Key sampling (bounded-memory checkpoints) vs the full-key engine on the TPC-H sweep arms.

For each scale-factor arm the full checkpoint of the table-size sweep is loaded once and, in
process, every sampled variant is made with flocore.sample.sample_keys and benched on the
323 tree queries with the GPU engine (bench.run, --reps passes, per-query median latency):

    baseline        full keys (also checked against the sweep's recorded estimates)
    uniform / hash  frac in --fracs x seeds in --seeds
    uniform / hash  cap --cap rows per cluster, seed 0 (resident keys independent of SF)

Per arm one row in OUT/results/arms.csv (append-only; an arm already there is skipped, --redo
appends): q-error p50/p90/p95/p99/max against the truths, the same percentiles of the
estimate ratio against the baseline estimates (the sampling error alone), latency, peak GPU
memory of the bench (torch max_memory_allocated), resident key bytes, kept rows, sampling
time, and the lzma checkpoint size for seed-0 arms (written under OUT/models/). Estimates go
to OUT/results/bench/<arm>.npz.

    .venv/bin/python scalability/key_sampling/run_sampling.py --out runs_key_sampling [--only sf3 sf10]
    .venv/bin/python scalability/key_sampling/run_sampling.py --out runs_key_sampling --dataset tpcds \
        --ckpt runs_auto2/models/tpcds_s1234.pt --workload evaluated --fracs 0.5,0.25 --cap 0 --min-rows 50
"""
import argparse
import csv
import gc
import datetime as dt
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

import torch                                                          # noqa: E402
from flocore import bench, checkpoint                                 # noqa: E402
from flocore.data import load_dataset                                 # noqa: E402
from flocore.sample import sample_keys, key_bytes                     # noqa: E402

DATA = "/datadrive500/cardinality-estimation-data/original_data/tpch_sweep"
FIELDS = ["sf", "arm", "scheme", "frac", "cap", "seed", "p_lineitem", "rows_kept", "rows_total", "key_mb", "key_frac",
          "lost_mass_max", "sample_s", "n", "p50", "p90", "p95", "p99", "max",
          "r_n_changed", "r_p50", "r_p95", "r_p99", "r_max", "ms_mean", "ms_p50", "ms_p95", "ms_max",
          "gpu_peak_mb", "gpu_base_mb", "setup_s", "ckpt_mb", "reps", "timestamp", "commit"]


def commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


def ratio_stats(est, base):
    r = np.maximum(est / base, base / est)
    p = lambda k: float(np.percentile(r, k))
    return dict(r_n_changed=int((r != 1.0).sum()), r_p50=p(50), r_p95=p(95), r_p99=p(99), r_max=float(r.max()))


def run_arm(model, ds, qs, device, reps):
    gc.collect(); torch.cuda.empty_cache()
    base = 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated() / 2 ** 20
    r = bench.run(model, ds, qs, device, reps=reps)
    s = bench.summary(r)
    s["gpu_base_mb"] = base                      # allocated before the arm (anything an earlier arm left behind)
    s["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20 - base if device == "cuda" else 0.0
    s["setup_s"] = float(r["setup_s"][0])
    return r, s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs_key_sampling")
    ap.add_argument("--models", default="out=runs_table_size_arrow/models", help="the sweep's models/<arm>/tpch_unif_s1234.pt")
    ap.add_argument("--sweep-bench", default="out=runs_table_size_arrow/results/bench", help="the sweep's bench npz (baseline check)")
    ap.add_argument("--only", nargs="*", default=["sf3", "sf10"], help="sweep arms (TPC-H mode)")
    ap.add_argument("--dataset", help="single-checkpoint mode: dataset name (with --ckpt, --data-dir, --workload, --label)")
    ap.add_argument("--ckpt"); ap.add_argument("--data-dir"); ap.add_argument("--workload"); ap.add_argument("--label")
    ap.add_argument("--tables", help="comma list: sample only these tables (both schemes); default every clustered table")
    ap.add_argument("--fracs", default="0.5,0.25,0.1")
    ap.add_argument("--schemes", default="uniform,hash")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cap", type=int, default=300_000)
    ap.add_argument("--min-rows", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-baseline-bench", action="store_true", help="take the baseline estimates from the sweep's npz only")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    fracs = [float(x) for x in a.fracs.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x]
    res = os.path.join(a.out, "results"); os.makedirs(os.path.join(res, "bench"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    csv_path = os.path.join(res, "arms.csv")
    done = set()
    if os.path.exists(csv_path) and not a.redo:
        with open(csv_path) as f:
            done = {(r["sf"], r["arm"]) for r in csv.DictReader(f)}
    log = lambda m: print(f"[{dt.datetime.now():%H:%M:%S}] {m}", flush=True)

    def record(row):
        new = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in FIELDS})

    if a.dataset:
        jobs = [(a.label or a.dataset, a.dataset, a.ckpt, a.data_dir, a.workload, [])]
    else:
        jobs = [(sf, "tpch_unif", os.path.join(a.models, sf, "tpch_unif_s1234.pt"), os.path.join(DATA, sf), "tree_only",
                 [f"{sf}__tree.npz", f"{sf}__tree_cpu.npz"]) for sf in a.only]
    for sf, dsname, path, data_dir, wl, base_files in jobs:
        t0 = time.perf_counter(); full = checkpoint.load(path); log(f"{sf}: loaded {path} in {time.perf_counter() - t0:.0f}s")
        ds = load_dataset(dsname, data_dir, cat_map=full.get("cat_map", {}))
        qs = ds.parse(ds.workloads.get(wl, wl) if wl else next(iter(ds.workloads.values())))   # name or a path
        qs = [q for q in qs if q.true > 0]
        if a.limit:
            qs = qs[:a.limit]
        rows_total = sum(int(e["n"]) for e in full["tables"].values())
        key_full = key_bytes(full)
        # baseline estimates: the sweep's recorded GPU (or CPU) estimates, checked against an in-process pass
        base = None
        for name in base_files:
            p = os.path.join(a.sweep_bench, name)
            if os.path.exists(p):
                base = np.load(p)["est"][:len(qs)]; log(f"{sf}: baseline estimates from {p}"); break
        arms = []
        if not a.no_baseline_bench:
            arms.append(("baseline", dict(scheme="full", frac=1.0, cap="", seed="")))
        for scheme in a.schemes.split(","):
            for fr in fracs:
                for sd in seeds:
                    arms.append((f"{scheme}_f{fr:g}_s{sd}", dict(scheme=scheme, frac=fr, cap="", seed=sd)))
            if a.cap:
                arms.append((f"{scheme}_cap{a.cap}_s0", dict(scheme=scheme, frac="", cap=a.cap, seed=0)))
        for arm, spec in arms:
            if (sf, arm) in done:
                log(f"{sf}/{arm}: already in arms.csv, skipped"); continue
            if spec["scheme"] == "full":
                model, sample_s, info = full, 0.0, dict(tables={})
            else:
                model = sample_keys(full, scheme=spec["scheme"], frac=spec["frac"] or None, cap=spec["cap"] or None,
                                    seed=spec["seed"], min_rows=a.min_rows, dataset=dsname, log=log,
                                    tables=set(a.tables.split(",")) if a.tables else None)
                info, sample_s = model["sample"], model["sample"]["seconds"]
            kept = {t: d["kept"] for t, d in info["tables"].items()}
            rows_kept = sum(kept.get(t, int(e["n"])) for t, e in model["tables"].items())
            try:
                r, s = run_arm(model, ds, qs, a.device, a.reps)
            except torch.cuda.OutOfMemoryError as ex:
                log(f"{sf}/{arm}: GPU out of memory ({str(ex)[:80]})"); torch.cuda.empty_cache()
                record(dict(sf=sf, arm=arm, **{k: spec[k] for k in ("scheme", "frac", "cap", "seed")}, rows_kept=rows_kept,
                            rows_total=rows_total, key_mb=key_bytes(model) / 2 ** 20, key_frac=key_bytes(model) / key_full,
                            sample_s=sample_s, n=0, ms_mean="OOM", reps=a.reps, timestamp=dt.datetime.now().isoformat(timespec="seconds"),
                            commit=commit()))
                continue
            row = dict(sf=sf, arm=arm, **{k: spec[k] for k in ("scheme", "frac", "cap", "seed")},
                       p_lineitem=(kept["lineitem"] / info["tables"]["lineitem"]["n"]) if "lineitem" in kept else "",
                       rows_kept=rows_kept, rows_total=rows_total, key_mb=key_bytes(model) / 2 ** 20,
                       key_frac=key_bytes(model) / key_full,
                       lost_mass_max=max([d["lost_mass"] for d in info["tables"].values()] or [0.0]), sample_s=sample_s,
                       reps=a.reps, timestamp=dt.datetime.now().isoformat(timespec="seconds"), commit=commit(), **s)
            if base is not None:
                row.update(ratio_stats(r["est"], base))
                if spec["scheme"] == "full":
                    log(f"{sf}/baseline: in-process vs sweep estimates, max ratio {row['r_max']:.3e}")
            elif spec["scheme"] == "full":
                base = r["est"].copy()                   # no recorded baseline: this pass is the reference
                row.update(ratio_stats(r["est"], base))
            if spec["scheme"] != "full" and spec["seed"] == 0:
                mp = os.path.join(a.out, "models", f"{sf}__{arm}.pt"); t0 = time.perf_counter()
                checkpoint.save(model, mp, stamp=False); row["ckpt_mb"] = os.path.getsize(mp) / 2 ** 20
                log(f"{sf}/{arm}: wrote {mp} ({row['ckpt_mb']:.1f} MB, {time.perf_counter() - t0:.0f}s)")
            bench.save(r, s, os.path.join(res, "bench", f"{sf}__{arm}"), sf=sf, arm=arm, spec=spec, sample=info)
            record(row)
            log(f"{sf}/{arm}: keys {row['key_frac']:.3f} of full, q-err p50 {s['p50']:.3f} p95 {s['p95']:.3f} p99 {s['p99']:.3f} "
                f"max {s['max']:.2f} | vs full p95 {row.get('r_p95', float('nan')):.4f} max {row.get('r_max', float('nan')):.3f} | "
                f"{s['ms_mean']:.2f} ms, GPU peak {s['gpu_peak_mb']:.0f} MB")
            del model, r
        del full


if __name__ == "__main__":
    main()
