"""Fill every gap of the sweep set on all five datasets, one job at a time, with retries.

    ABL_RUNS=ablation/runs_noshrink .venv/bin/python ablation/fill_gaps.py [--dry-run] [--only ARM ...] [--retries 3]

Added 2026-11-22 (user request): the second study ran the flow settings (Bernstein m, OT chunk S, training steps, net
width) only where >= 10 % of a workload's queries read a copula pair, and TPC-DS only at the points of
arms.STAGE4_TPCDS. This driver runs every arm of arms.SETS["sweeps"] on every dataset in its ``Arm.datasets`` (seed
1234), skipping any job whose outputs exist (run_all.done), so recorded results are never redone or overwritten.

Order: read-time arms first (minutes), then builds dataset by dataset, fastest first, TPC-DS last; each build is followed
by its bench. Before every job the GPU must be free of compute processes (another user's job would crash builds and
distort timings); while a job runs, any other GPU process is recorded in the job's line of JOBS.tsv-fill.tsv ("foreign")
so its timing can be discounted. A failed job is retried up to --retries times after the GPU is idle again; a bench whose
build failed for good is skipped. Writes: <RUNS>/JOBS.tsv (same columns as run_all.py) and <RUNS>/FILL.tsv (the same plus
attempt and foreign GPU processes).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import run_all  # noqa: E402  (reads ABL_RUNS at import)
from arms import ARMS, REF_SEED, SETS  # noqa: E402

ORDER = run_all.ORDER                                       # stats, tpch_skew, tpch_unif, imdb, tpcds
RUNS = run_all.RUNS


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def gpu_pids():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return {int(x) for x in out.split() if x.strip().isdigit()}


def descendants(pid):
    out = subprocess.run(["ps", "-e", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
    kids = {}
    for line in out.splitlines():
        p, pp = map(int, line.split())
        kids.setdefault(pp, []).append(p)
    seen, todo = {pid}, [pid]
    while todo:
        for k in kids.get(todo.pop(), []):
            if k not in seen:
                seen.add(k); todo.append(k)
    return seen


def wait_gpu_idle():
    t0 = time.time(); warned = False
    while gpu_pids():
        if not warned:
            log(f"GPU busy (pids {sorted(gpu_pids())}), waiting"); warned = True
        time.sleep(60)
    if warned:
        log(f"GPU idle after {time.time() - t0:.0f}s")


def plan(only=None, sets=("sweeps",)):
    names = dict.fromkeys(n for st in sets for n in SETS[st])
    arms = [ARMS[n] for n in names if not ARMS[n].retired and (not only or n in only)]
    jobs = []

    def add(kind, a, d):
        j = dict(stage=a.stage, kind=kind, arm=a.name, dataset=d, seeds=(REF_SEED,), ks=None)
        if not run_all.done(j):
            jobs.append(j)

    for d in ORDER:                                         # read-time arms first: they read existing checkpoints
        for a in arms:
            if a.kind == "infer" and d in a.datasets and os.path.exists(run_all.ckpt(a.base, d, REF_SEED)):
                add("bench", a, d)
    for d in ORDER:                                         # then builds, each followed by its bench
        for a in arms:
            if a.kind == "build" and d in a.datasets:
                add("build", a, d); add("bench", a, d)
    return jobs


def run(j, attempt):
    name = f"{j['kind']:5s} {j['arm']} {j['dataset']} s{j['seeds'][0]}"
    logd = os.path.join(RUNS, j["arm"], "logs"); os.makedirs(logd, exist_ok=True)
    t0 = time.time(); foreign = set()
    with open(os.path.join(logd, f"{j['kind']}_{j['dataset']}_s{j['seeds'][0]}.log"), "a") as f:
        f.write(f"\n==== fill_gaps.py {now()} attempt {attempt}\n"); f.flush()
        p = subprocess.Popen(run_all.command(j), stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=dict(os.environ, ABL_RUNS=RUNS))
        while p.poll() is None:
            time.sleep(20)
            other = gpu_pids() - descendants(p.pid)
            foreign |= other
        rc = p.returncode
    secs = time.time() - t0
    status = "ok" if rc == 0 and run_all.done(j) else f"fail({rc})"
    log(f"{status:9s} {name}  {secs:6.0f}s  attempt {attempt}" + (f"  FOREIGN GPU PIDS {sorted(foreign)}" if foreign else ""))
    row = [now(), j["stage"], j["kind"], j["arm"], j["dataset"], ",".join(map(str, j["seeds"])), "", status, round(secs, 1)]
    with open(os.path.join(RUNS, "JOBS.tsv"), "a") as f:
        f.write("\t".join(map(str, row)) + "\n")
    with open(os.path.join(RUNS, "FILL.tsv"), "a") as f:
        f.write("\t".join(map(str, row + [attempt, ",".join(map(str, sorted(foreign)))])) + "\n")
    return status == "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+"); ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sets", nargs="+", default=["sweeps"], choices=sorted(SETS), help="arms.SETS to fill (default: sweeps)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    jobs = plan(a.only, a.sets)
    nb = sum(j["kind"] == "build" for j in jobs)
    log(f"{len(jobs)} jobs to run in {RUNS}: {nb} builds, {len(jobs) - nb} benches")
    if a.dry_run:
        for j in jobs:
            print(f"   {j['kind']:5s} {j['arm']} {j['dataset']}")
        return
    failed_builds, ok, fail = set(), 0, []
    t_all = time.time()
    for i, j in enumerate(jobs):
        if run_all.done(j):
            continue
        base = j["arm"] if ARMS[j["arm"]].kind == "build" else ARMS[j["arm"]].base
        if j["kind"] == "bench" and (base, j["dataset"]) in failed_builds:
            log(f"skip      bench {j['arm']} {j['dataset']}: its build failed {a.retries} times"); fail.append(j); continue
        log(f"--- job {i + 1}/{len(jobs)}")
        for attempt in range(1, a.retries + 1):
            wait_gpu_idle()
            if run(j, attempt):
                ok += 1; break
            time.sleep(60)
        else:
            fail.append(j)
            if j["kind"] == "build":
                failed_builds.add((j["arm"], j["dataset"]))
    log(f"done: {ok} ok, {len(fail)} failed after {a.retries} attempts, {(time.time() - t_all) / 3600:.2f} h"
        + ("".join(f"\n   FAILED {j['kind']} {j['arm']} {j['dataset']}" for j in fail)))


if __name__ == "__main__":
    main()
