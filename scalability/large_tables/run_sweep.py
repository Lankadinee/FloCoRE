"""Table size: TPC-H uniform scale-factor sweep (EXP-072 design) on the v2 recipe, one arm at a time, strictly
sequential on an idle GPU:

    truths (data venv, DuckDB; reused if <data>/queries/join_workload*.sql exist) -> v2 build (shipped recipe, seed
    1234) under /usr/bin/time -v with nvidia-smi streamed at 100 ms (wall, peak RSS, peak GPU) -> GPU-engine bench
    tree_only (323 q; the cyclic workload is not part of this experiment), --reps passes, peak RSS / GPU each; an out-of-memory bench is recorded in
    OUT/results/oom/ and the arm goes on -> CPU-engine bench of the same two workloads (--device cpu; the copula
    decode stays on the GPU) -> one row in OUT/results/sweep.csv (GPU engine) and two in OUT/results/sweep_cpu.csv
    (append-only; an arm already there is skipped unless --redo). Outputs that exist are reused, so a crashed run resumes.

Arms: sf1 / sf3 / sf10 / sf30 (DuckDB dbgen parquet under SWEEP; gen_tpch.py makes a missing one) and, with
--arms all, shipped_sf1 (the paper's tpch_uniform_sf1 with its own truths; reference arm).

v2 vs the EXP-072 run: the checkpoint is self-contained (join keys inside), so ckpt_mb is the whole model and the
bench reads no data; resident_keys_mb (int64 keys as the old selector held them) is kept for comparison only.

    .venv/bin/python scalability/large_tables/run_sweep.py --out runs_table_size [--only sf1 sf3] [--redo]
"""
from __future__ import annotations

import argparse, csv, json, os, re, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
GEN_PY = os.environ.get("GEN_PY", "/datadrive500/cardinality-estimation-data/.venv/bin/python")   # duckdb lives here
PY = os.path.join(ROOT, ".venv", "bin", "python")
SWEEP = os.environ.get("SWEEP_DATA", "/datadrive500/cardinality-estimation-data/original_data/tpch_sweep")
SEED = 1234
ARMS = {
    "sf1": dict(sf=1, data=f"{SWEEP}/sf1", dbgen=True),
    "sf3": dict(sf=3, data=f"{SWEEP}/sf3", dbgen=True),
    "sf10": dict(sf=10, data=f"{SWEEP}/sf10", dbgen=True),
    "sf30": dict(sf=30, data=f"{SWEEP}/sf30", dbgen=True),
    "shipped_sf1": dict(sf=1, data="/datadrive500/cardinality-estimation-data/original_data/tpch_uniform_sf1", dbgen=False),
}
DEFAULT_ARMS = ("sf1", "sf3", "sf10", "sf30")
KEYS = {"region": 1, "nation": 2, "customer": 2, "supplier": 2, "part": 1, "partsupp": 2, "orders": 2, "lineitem": 3}
FIELDS = ["arm", "sf", "generator", "rows_lineitem", "rows_total", "distinct_orderkey", "distinct_partkey", "distinct_custkey",
          "parquet_gb", "truths_s", "build_wall_s", "build_tables_s_sum", "build_lineitem_s", "fm_train_s_max", "fm_train_s_sum",
          "n_nets", "build_peak_rss_mb", "build_peak_gpu_mb", "ckpt_mb", "resident_keys_mb", "row_cl_mb", "n_clustered_tables", "gpu_bench"]
for w in ("tree",):
    FIELDS += [f"{w}_{m}" for m in ("n", "q_p50", "q_p90", "q_p95", "q_p99", "q_max", "ms_mean", "ms_p50", "ms_p95", "ms_p99", "ms_max",
                                   "setup_s", "load_s", "peak_rss_mb", "peak_gpu_mb", "wall_s")]
FIELDS += ["stream_rows", "timestamp", "commit"]
CPU_FIELDS = ["arm", "workload", "device", "reps", "n", "q_p50", "q_p90", "q_p95", "q_p99", "q_max", "ms_mean", "ms_p50", "ms_p95", "ms_p99", "ms_max",
              "setup_s", "load_s", "peak_rss_mb", "peak_gpu_mb", "wall_s", "timestamp", "stream_rows", "commit"]
WORKLOADS = (("tree", ["--workload", "tree_only"]),)        # tree_only only: cyclic queries are not part of this experiment


class GpuPeak:
    """Peak nvidia-smi used memory (MiB) streamed every 100 ms while the block runs."""
    def __enter__(self):
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, text=True)
        self.peak = 0
        def rd():
            for ln in self.p.stdout:
                try: self.peak = max(self.peak, int(ln.strip()))
                except ValueError: pass
        self.t = threading.Thread(target=rd, daemon=True); self.t.start(); return self
    def __exit__(self, *a):
        time.sleep(0.3); self.p.terminate(); self.p.wait(); self.t.join(timeout=2)


def timed(cmd, log, cwd=None, check=True):
    """Run under /usr/bin/time -v -> (ok, wall_s, peak_rss_mb, peak_gpu_mb)."""
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n"); f.flush()
        t0 = time.time()
        with GpuPeak() as g:
            rc = subprocess.run(["/usr/bin/time", "-v"] + cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd).returncode
        wall = time.time() - t0
    if rc and check:
        raise subprocess.CalledProcessError(rc, cmd)
    rss = [int(m) for m in re.findall(r"Maximum resident set size \(kbytes\): (\d+)", open(log).read())]
    return rc == 0, round(wall, 1), round(rss[-1] / 1024, 1) if rss else None, g.peak


def summary_fields(prefix, j, probe):
    sm = j["summary"]
    return {f"{prefix}n": sm["n"], f"{prefix}q_p50": sm["p50"], f"{prefix}q_p90": sm["p90"], f"{prefix}q_p95": sm["p95"], f"{prefix}q_p99": sm["p99"],
            f"{prefix}q_max": sm["max"], f"{prefix}ms_mean": sm["ms_mean"], f"{prefix}ms_p50": sm["ms_p50"], f"{prefix}ms_p95": sm["ms_p95"],
            f"{prefix}ms_p99": sm["ms_p99"], f"{prefix}ms_max": sm["ms_max"], f"{prefix}setup_s": j["setup_s"], f"{prefix}load_s": j["load_s"],
            f"{prefix}peak_rss_mb": probe["peak_rss_mb"], f"{prefix}peak_gpu_mb": probe["peak_gpu_mb"], f"{prefix}wall_s": probe["wall_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_table_size", help="run root: models/, bench/, logs/, results/")
    ap.add_argument("--arms", choices=("sweep", "all"), default="sweep", help="sweep = sf1 sf3 sf10 sf30; all adds shipped_sf1")
    ap.add_argument("--only", nargs="*"); ap.add_argument("--redo", action="store_true")
    ap.add_argument("--reps", type=int, default=3, help="passes of the GPU-engine bench and the CPU tree bench")
    ap.add_argument("--no-gpu", action="store_true"); ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--stream-rows", type=int, default=0, help="GPU-engine bench: tree queries stream each table in row chunks "
                    "of this size (flocore bench --stream-rows; 0 = whole table per query, the engine's default)")
    ap.add_argument("--key-sample", default="", help="build every arm with `flocore build --key-sample` (e.g. 0.5; samples "
                    "lineitem's stored keys, flocore.sample); use a fresh --out, existing checkpoints are reused as they are")
    ap.add_argument("--stream-cpu", action="store_true", help="apply --stream-rows to the CPU-engine bench too")
    a = ap.parse_args()
    arms = list(ARMS) if a.arms == "all" else list(DEFAULT_ARMS)
    if a.only:
        bad = set(a.only) - set(ARMS)
        if bad:
            raise SystemExit(f"unknown arms {sorted(bad)}; known: {list(ARMS)}")
        arms = list(a.only)
    from flocore import checkpoint                                           # noqa: E402
    out = os.path.abspath(a.out); res = os.path.join(out, "results")
    for d in ("bench", "oom"):
        os.makedirs(os.path.join(res, d), exist_ok=True)
    csv_path, cpu_csv = os.path.join(res, "sweep.csv"), os.path.join(res, "sweep_cpu.csv")
    for p, fields in ((csv_path, FIELDS), (cpu_csv, CPU_FIELDS)):
        if not os.path.exists(p):
            with open(p, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()
    done = {r["arm"] for r in csv.DictReader(open(csv_path))}
    done_cpu = {(r["arm"], r["workload"]) for r in csv.DictReader(open(cpu_csv))}
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "flocore"], cwd=ROOT, text=True).strip():
        commit += "+dirty"
    print(f"[sweep] out={out} arms={arms} reps={a.reps} commit={commit} {time.strftime('%FT%TZ', time.gmtime())}", flush=True)
    for arm in arms:
        s = ARMS[arm]
        if arm in done and not a.redo:
            print(f"[sweep] {arm}: already in sweep.csv, skip", flush=True); continue
        data = s["data"]; logd = os.path.join(out, "logs", arm); os.makedirs(logd, exist_ok=True)
        print(f"\n=== {arm} ({time.strftime('%FT%TZ', time.gmtime())}) data={data}", flush=True)
        row = dict(arm=arm, sf=s["sf"], commit=commit)
        if s["dbgen"]:
            if not os.path.exists(os.path.join(data, "manifest.json")):
                print(f"[sweep] {arm}: generating SF{s['sf']} with DuckDB dbgen", flush=True)
                with open(os.path.join(logd, "gen.log"), "a") as f:
                    subprocess.run([GEN_PY, os.path.join(HERE, "gen_tpch.py"), "--sf", str(s["sf"]), "--out", data], check=True, stdout=f, stderr=subprocess.STDOUT)
            man = json.load(open(os.path.join(data, "manifest.json")))
            row.update(generator=man["generator"], rows_lineitem=man["tables"]["lineitem"]["rows"],
                       rows_total=sum(v["rows"] for v in man["tables"].values()),
                       distinct_orderkey=man["tables"]["orders"]["distinct_keys"]["o_orderkey"],
                       distinct_partkey=man["tables"]["part"]["distinct_keys"]["p_partkey"],
                       distinct_custkey=man["tables"]["customer"]["distinct_keys"]["c_custkey"],
                       parquet_gb=round(man["bytes_total"] / 1024**3, 2))
            rows = {t: v["rows"] for t, v in man["tables"].items()}
            if not all(os.path.exists(os.path.join(data, "queries", w)) for w in ("join_workload.sql", "join_workload_tree_only.sql")):
                t0 = time.time()
                with open(os.path.join(logd, "truths.log"), "a") as f:      # factorized counter; cyclic queries fall back to the direct count
                    subprocess.run([GEN_PY, os.path.join(HERE, "truths_fast.py"), "--data-dir", data, "--arm", arm],
                                   check=True, stdout=f, stderr=subprocess.STDOUT)
                row["truths_s"] = round(time.time() - t0, 1)
        else:
            import pyarrow.parquet as pq
            rows = {t: pq.ParquetFile(os.path.join(data, t + ".parquet")).metadata.num_rows for t in KEYS}
            row.update(generator="shipped tpch_uniform_sf1 (not dbgen: 6,000,003 lineitem rows)", rows_lineitem=rows["lineitem"],
                       rows_total=sum(rows.values()),
                       parquet_gb=round(sum(os.path.getsize(os.path.join(data, t + ".parquet")) for t in KEYS) / 1024**3, 2))
        # build (v2 shipped recipe); wall clock = the training-time figure
        mdir = os.path.join(out, "models", arm); os.makedirs(mdir, exist_ok=True)
        ck = os.path.join(mdir, f"tpch_unif_s{SEED}.pt")
        if not os.path.exists(ck + ".train.json"):
            _, wall, rss, gpu = timed([PY, "-m", "flocore.cli", "build", "--dataset", "tpch_unif", "--data-dir", data, "--out", mdir,
                                       "--seeds", str(SEED)] + (["--key-sample", a.key_sample] if a.key_sample else []),
                                      os.path.join(logd, "build.log"), cwd=ROOT)
            json.dump(dict(arm=arm, copula="flow", seed=SEED, key_sample=a.key_sample, train_wall_s=wall, peak_rss_mb=rss, peak_gpu_mb=gpu, commit=commit,
                           started=time.strftime("%FT%TZ", time.gmtime())), open(ck + ".train.json", "w"))
        tj = json.load(open(ck + ".train.json"))
        bj = ck + ".build.json"
        if not os.path.exists(bj):                                           # stage times etc. read once from the checkpoint
            m = checkpoint.load(ck)
            bs = m["meta"]["build_s"]; fm_s = {t: e["fm"]["train_s"] for t, e in m["tables"].items() if e.get("fm")}
            json.dump(dict(build_s=bs, fm_train_s=fm_s, n_nets=len(fm_s),
                           n_clustered_tables=sum(1 for e in m["tables"].values() if e.get("per_cluster")),
                           row_cl_mb=round(sum(e["row_cl"].nbytes for e in m["tables"].values() if e.get("per_cluster")) / 2**20, 1),
                           ckpt_mb=round(os.path.getsize(ck) / 2**20, 2), flow_nets_mb=round(checkpoint.net_size_mb(m), 2)), open(bj, "w"), indent=1)
            del m
        b = json.load(open(bj)); bs, fm_s = b["build_s"], b["fm_train_s"]
        row.update(build_wall_s=tj["train_wall_s"], build_tables_s_sum=round(sum(bs.values()), 1), build_lineitem_s=bs.get("lineitem"),
                   fm_train_s_max=max(fm_s.values(), default=0), fm_train_s_sum=round(sum(fm_s.values()), 1), n_nets=b["n_nets"],
                   build_peak_rss_mb=tj["peak_rss_mb"], build_peak_gpu_mb=tj["peak_gpu_mb"], ckpt_mb=b["ckpt_mb"],
                   resident_keys_mb=round(sum(rows[t] * KEYS[t] * 8 for t in KEYS) / 2**20, 1), row_cl_mb=b["row_cl_mb"],
                   n_clustered_tables=b["n_clustered_tables"], gpu_bench="skipped" if a.no_gpu else "ok")
        # GPU-engine bench; an out-of-memory failure is recorded and the arm continues on the CPU engine
        for w, args in (() if a.no_gpu else WORKLOADS):
            o = os.path.join(res, "bench", f"{arm}__{w}"); oom = os.path.join(res, "oom", f"{arm}_gpu_{w}_oom.txt")
            if os.path.exists(oom) and not os.path.exists(o + ".json"):
                row["gpu_bench"] = "OOM"; continue
            if not os.path.exists(o + ".json"):
                log = os.path.join(logd, f"bench_{w}.log")
                ok, wall, rss, gpu = timed([PY, "-m", "flocore.cli", "bench", "--dataset", "tpch_unif", "--data-dir", data, "--ckpt", ck,
                                            "--reps", str(a.reps), "--stream-rows", str(a.stream_rows), "--out", o] + args, log, cwd=ROOT, check=False)
                if not ok:
                    tail = open(log).read()[-4000:]
                    open(oom, "w").write(tail)
                    row["gpu_bench"] = "OOM" if "OutOfMemoryError" in tail or "out of memory" in tail else "failed"
                    print(f"[sweep] {arm} {w}: GPU bench {row['gpu_bench']} (see {oom})", flush=True); continue
                json.dump(dict(wall_s=wall, peak_rss_mb=rss, peak_gpu_mb=gpu), open(o + ".probe.json", "w"))
            row.update(summary_fields(f"{w}_", json.load(open(o + ".json")), json.load(open(o + ".probe.json"))))
            print(f"[sweep] {arm} {w} gpu: q p50/p95/p99 {row[f'{w}_q_p50']:.3f}/{row[f'{w}_q_p95']:.3f}/{row[f'{w}_q_p99']:.3f}, "
                  f"ms mean {row[f'{w}_ms_mean']:.2f}, GPU peak {row[f'{w}_peak_gpu_mb']} MB", flush=True)
        # CPU-engine bench (same model, --device cpu); the only latency line that covers every arm
        for w, args in (() if a.no_cpu else WORKLOADS):
            if (arm, w) in done_cpu and not a.redo:
                continue
            reps = a.reps
            o = os.path.join(res, "bench", f"{arm}__{w}_cpu")
            if not os.path.exists(o + ".json"):
                _, wall, rss, gpu = timed([PY, "-m", "flocore.cli", "bench", "--dataset", "tpch_unif", "--data-dir", data, "--ckpt", ck,
                                           "--device", "cpu", "--reps", str(reps), "--stream-rows", str(a.stream_rows if a.stream_cpu else 0),
                                           "--out", o] + args, os.path.join(logd, f"bench_{w}_cpu.log"), cwd=ROOT)
                json.dump(dict(wall_s=wall, peak_rss_mb=rss, peak_gpu_mb=gpu), open(o + ".probe.json", "w"))
            c = summary_fields("", json.load(open(o + ".json")), json.load(open(o + ".probe.json")))
            c.update(arm=arm, workload=w, device="cpu", reps=reps, stream_rows=a.stream_rows if a.stream_cpu else 0,
                     timestamp=time.strftime("%FT%TZ", time.gmtime()), commit=commit)
            with open(cpu_csv, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=CPU_FIELDS).writerow(c)
            print(f"[sweep] {arm} {w} cpu: q p50/p95/p99 {c['q_p50']:.3f}/{c['q_p95']:.3f}/{c['q_p99']:.3f}, ms mean {c['ms_mean']:.2f}, "
                  f"RSS {c['peak_rss_mb']} MB", flush=True)
        row["stream_rows"] = a.stream_rows; row["timestamp"] = time.strftime("%FT%TZ", time.gmtime())
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        print(f"[sweep] {arm} done: build {row['build_wall_s']} s, RSS {row['build_peak_rss_mb']} MB, ckpt {row['ckpt_mb']} MB, GPU bench {row['gpu_bench']}", flush=True)
    print(f"[sweep] done {time.strftime('%FT%TZ', time.gmtime())}", flush=True)


if __name__ == "__main__":
    main()
