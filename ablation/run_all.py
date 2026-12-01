"""The whole study, one job at a time on an idle GPU (build wall clock and latency are results, so
nothing runs concurrently).

    .venv/bin/python ablation/run_all.py --stages 1            # core: reference, 3 seeds, leave-one-out arms
    .venv/bin/python ablation/run_all.py --stages 1 5 2 3 4    # everything, in priority order
    .venv/bin/python ablation/run_all.py --stages 2 --dry-run  # the plan only
    .venv/bin/python ablation/run_all.py --stages 1 --only K1 H0 --datasets stats
    ABL_RUNS=ablation/runs_noshrink .venv/bin/python ablation/run_all.py --set sweeps --stages 1 2 3 6 4 6   # part of the registry

Stages (see README.md for the arms of each):
  1  core, all five datasets: the reference (seed 1234), every inference arm on it, the reference on two
     more seeds (the retraining-noise band), and the leave-one-out builds K1 / H0 / K1H0 / atoms0 with
     their inference arms.
  5  robustness: the core arms re-benched with half of the join keys stored (the paper's deployed setting).
  2  sensitivity sweeps on the four fast datasets.
  3  flow-copula internals on the datasets where the copula is exercised (arms.FLOW_MIN_ACTIVE).
  4  TPC-DS for the sweep arms (arms.STAGE4_TPCDS).
  6  copula-level fit of the dependence, read-out and flow arms against held-out rows (copula_fit.py);
     run it last, it only reads checkpoints that exist.

A job whose outputs exist is skipped, a failed job is logged and the run moves on, so the command is
safe to repeat. Every job is its own process (``run_arm.py``): arms cannot leak config into each other.
Log: ``runs/JOBS.tsv`` (start, stage, kind, arm, dataset, seed, status, seconds) and ``runs/<arm>/logs/``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
RUNS = os.environ.get("ABL_RUNS", os.path.join(HERE, "runs"))
PY = os.path.join(ROOT, ".venv", "bin", "python")

from arms import (ARMS, CYCLIC, FIGS, FLOW_MIN_ACTIVE, NOISE_SEEDS, REF_SEED, SETS, WORKLOADS, build_arm, datasets_of,  # noqa: E402
                  fig_arms)

ORDER = ("stats", "tpch_skew", "tpch_unif", "imdb", "tpcds")          # fastest build first
KS_ARMS = ("ref", "K1", "H0", "K1H0", "atoms0", "copula_off", "gauss", "uniform_sel")
CFIT_ARMS = ("ref", "copula_off", "gauss", "pooled", "gate010")   # + every read-out and flow arm
KS_FRAC = 0.5


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def bench_outputs(arm, dataset, seed, ks=None):
    d = os.path.join(RUNS, arm + (f"@ks{ks:g}" if ks else ""), "bench")
    wl = list(WORKLOADS[dataset]) + (["cyclic"] if dataset in CYCLIC else [])
    return [os.path.join(d, f"{dataset}_s{seed}__{w}.json") for w in wl]


def ckpt(arm, dataset, seed):
    return os.path.join(RUNS, arm, "models", f"{dataset}_s{seed}.pt")


def flow_datasets():
    """Stage-3 rule, evaluated on the reference's bench files: datasets with a standard workload in which at
    least FLOW_MIN_ACTIVE of the queries read a gated pair. None until the reference is benched."""
    import numpy as np
    out = []
    for d in ORDER:
        share = []
        for w in WORKLOADS[d]:
            f = os.path.join(RUNS, "ref", "bench", f"{d}_s{REF_SEED}__{w}.npz")
            if not os.path.exists(f):
                return None
            z = np.load(f)
            share.append(float((z["pairs_active"][z["true"] > 0] > 0).mean()))
        if max(share) >= FLOW_MIN_ACTIVE:
            out.append(d)
    return out


def plan(stage, only=None, datasets=None):
    """Ordered jobs of one stage: dict(stage, kind, arm, dataset, seeds, ks)."""
    jobs = []

    def add(kind, arm, d, seeds=(REF_SEED,), ks=None):
        if (only and arm not in only) or (datasets and d not in datasets) or ARMS[arm].retired:
            return
        jobs.append(dict(stage=stage, kind=kind, arm=arm, dataset=d, seeds=tuple(seeds), ks=ks))

    def arm_jobs(a, d):
        if a.kind == "build":
            add("build", a.name, d)
        add("bench", a.name, d)

    if stage == 1:
        for d in ORDER:                                    # dataset-major: a full row of arms per dataset
            arm_jobs(ARMS["ref"], d)
            for a in ARMS.values():                        # inference arms on the reference
                if a.stage == 1 and a.kind == "infer" and a.base == "ref" and d in a.datasets:
                    arm_jobs(a, d)
            add("build", "ref", d, NOISE_SEEDS)
            for s in NOISE_SEEDS:
                add("bench", "ref", d, (s,))
            for a in ARMS.values():                        # leave-one-out builds, then the arms that read them
                if a.stage == 1 and a.name != "ref" and d in a.datasets and (a.kind == "build" or a.base != "ref"):
                    arm_jobs(a, d)
    elif stage == 5:
        for d in ORDER:
            for n in KS_ARMS:
                add("bench", n, d, ks=KS_FRAC)
    elif stage in (2, 3):
        fd = flow_datasets() if stage == 3 else None
        for a in ARMS.values():                            # arm-major: a full sweep point across datasets
            if a.stage != stage:
                continue
            for d in ORDER:
                if d in datasets_of(a) and (fd is None or d in fd):
                    arm_jobs(a, d)
    elif stage == 4:
        fd = flow_datasets() or ()
        for a in ARMS.values():
            if datasets_of(a, 4) and (a.stage != 3 or "tpcds" in fd):
                arm_jobs(a, "tpcds")
    elif stage == 6:                                       # copula-level fit (copula_fit.py): arms that share the
        for d in ORDER:                                    # reference's clusters and marginals, table-kind datasets
            if d == "imdb":
                continue
            for a in ARMS.values():
                cfit = a.name in CFIT_ARMS or a.group in ("readout", "flow")
                if cfit and d in a.datasets and os.path.exists(ckpt(build_arm(a).name, d, REF_SEED)):
                    add("cfit", a.name, d)
    else:
        raise SystemExit(f"unknown stage {stage}")
    return jobs


def done(j):
    if j["kind"] == "cfit":
        return os.path.exists(os.path.join(RUNS, j["arm"], "copula_fit", f"{j['dataset']}_s{j['seeds'][0]}.json"))
    if j["kind"] == "build":
        return all(os.path.exists(ckpt(j["arm"], j["dataset"], s)) for s in j["seeds"])
    return all(os.path.exists(f) for f in bench_outputs(j["arm"], j["dataset"], j["seeds"][0], j["ks"]))


def command(j):
    if j["kind"] == "cfit":
        return [PY, os.path.join(HERE, "copula_fit.py"), "--arm", j["arm"], "--dataset", j["dataset"], "--seed", str(j["seeds"][0])]
    c = [PY, os.path.join(HERE, "run_arm.py"), j["kind"], "--arm", j["arm"], "--dataset", j["dataset"]]
    if j["kind"] == "build":
        return c + ["--seeds", ",".join(map(str, j["seeds"]))]
    c += ["--seed", str(j["seeds"][0])]
    return c + (["--keysample", str(j["ks"])] if j["ks"] else [])


def provenance():
    """Written once per run root: commit, hardware, and the config / arm definitions as they were when the
    first job started (the experiment's embedded config)."""
    os.makedirs(RUNS, exist_ok=True)
    p = os.path.join(RUNS, "PROVENANCE.json")
    if os.path.exists(p):
        return
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", ROOT, *a], stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    emb = os.path.join(RUNS, "config_embedded"); os.makedirs(emb, exist_ok=True)
    for f in (os.path.join(ROOT, "flocore", "config.py"), os.path.join(HERE, "arms.py"), os.path.join(HERE, "patches.py"),
              os.path.join(HERE, "run_arm.py"), os.path.join(HERE, "run_all.py"), os.path.join(ROOT, "uv.lock")):
        shutil.copy2(f, emb)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None)
    mem = next((int(l.split()[1]) / 2 ** 20 for l in open("/proc/meminfo") if l.startswith("MemTotal")), None)
    json.dump(dict(started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), commit=g("rev-parse", "HEAD"),
                   branch=g("rev-parse", "--abbrev-ref", "HEAD"), flocore_dirty=bool(g("status", "--porcelain", "--", "flocore")),
                   untracked_ablation=True, seed=REF_SEED, noise_seeds=list(NOISE_SEEDS), gpu=gpu, cpu=cpu, cpus=os.cpu_count(),
                   ram_gb=round(mem, 1) if mem else None, python=sys.version.split()[0],
                   config_embedded=sorted(os.listdir(emb))), open(p, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stages", type=int, nargs="+", default=[1])
    ap.add_argument("--only", nargs="+", help="arm names"); ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--set", choices=sorted(SETS), help="a named selection of arms (arms.SETS), instead of --only")
    ap.add_argument("--fig", nargs="+", choices=list(FIGS), help="the arms of these figures (arms.FIGS), instead of --only")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if sum(bool(x) for x in (a.set, a.fig, a.only)) > 1:
        raise SystemExit("--set, --fig and --only exclude each other")
    if a.set:
        a.only = list(SETS[a.set])
    if a.fig:                                              # with the build arm every inference arm reads
        a.only = list(dict.fromkeys(n for f in a.fig for x in fig_arms(f) for n in (build_arm(ARMS[x]).name, x)))
    if not a.dry_run:
        provenance()
    t_all = time.time(); n_ok = n_fail = n_skip = 0
    for st in a.stages:
        jobs = plan(st, a.only, a.datasets)                # planned when the stage starts (stage 3 reads stage-1 results)
        print(f"[{now()}] stage {st}: {len(jobs)} jobs" + (f" (flow datasets: {flow_datasets()})" if st in (3, 4) else ""), flush=True)
        for i, j in enumerate(jobs):
            name = f"{j['kind']:5s} {j['arm']}{'@ks%g' % j['ks'] if j['ks'] else ''} {j['dataset']} s{','.join(map(str, j['seeds']))}"
            if done(j):
                n_skip += 1
                continue
            if a.dry_run:
                print(f"   {i + 1:3d}/{len(jobs)} {name}"); continue
            dep = build_arm(ARMS[j["arm"]]).name
            if j["kind"] != "build" and not os.path.exists(ckpt(dep, j["dataset"], j["seeds"][0])):
                print(f"[{now()}] SKIP  {name}: no checkpoint of {dep}", flush=True); n_fail += 1
                status, secs = "nockpt", 0.0
            else:
                logd = os.path.join(RUNS, j["arm"] + (f"@ks{j['ks']:g}" if j["ks"] else ""), "logs"); os.makedirs(logd, exist_ok=True)
                logf = os.path.join(logd, f"{j['kind']}_{j['dataset']}_s{'-'.join(map(str, j['seeds']))}.log")
                t0 = time.time()
                with open(logf, "a") as f:
                    rc = subprocess.run(command(j), stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
                secs = time.time() - t0
                status = "ok" if rc == 0 and done(j) else f"fail({rc})"
                n_ok += status == "ok"; n_fail += status != "ok"
                tail = ""
                if j["kind"] == "bench" and status == "ok":
                    s = json.load(open(bench_outputs(j["arm"], j["dataset"], j["seeds"][0], j["ks"])[0]))["summary"]
                    tail = f"  p50 {s['p50']:.3f} p95 {s['p95']:.3f} p99 {s['p99']:.3f} max {s['max']:.4g}"
                print(f"[{now()}] {status:9s} {i + 1:3d}/{len(jobs)} {name}  {secs:6.0f}s{tail}", flush=True)
            with open(os.path.join(RUNS, "JOBS.tsv"), "a") as f:
                f.write("\t".join(map(str, [now(), st, j["kind"], j["arm"], j["dataset"], ",".join(map(str, j["seeds"])),
                                            j["ks"] or "", status, round(secs, 1)])) + "\n")
    print(f"[{now()}] done: {n_ok} ok, {n_fail} failed, {n_skip} already there, {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
