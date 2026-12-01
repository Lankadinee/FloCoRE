"""Re-measure the cost of jobs whose timing was distorted, into a separate run root.

    .venv/bin/python ablation/rerun_cost.py --src ablation/runs_noshrink --dst ablation/runs_noshrink_cost \
        --window "2026-11-21 02:58:14" "2026-11-21 08:08:10" --window "2026-11-21 00:45:00" "2026-11-21 00:48:30"

A job is re-run if its last ``ok`` line in ``<src>/JOBS.tsv`` overlaps a window (its interval is [finish - seconds,
finish]). Only builds and benches are re-run: they carry the cost columns (build wall clock, latency, setup).
Copula fits are not (their duration is not a result).

``<dst>`` gets a symlink to every checkpoint of ``<src>`` except the ones being rebuilt, so a re-run bench reads
either the original checkpoint or, when its build is re-run too, the new one (jobs run in their original order,
builds before the benches that read them). Recorded results in ``<src>`` are never touched. Jobs run one at a time,
through ``run_all.command``; a job whose output exists in ``<dst>`` is skipped, so the script resumes.

Afterwards every re-run bench is compared with its original: the estimates must be bitwise equal (the engine is
deterministic), otherwise the job is reported as a mismatch. ``analyze.py`` with ``ABL_COST_RUNS=<dst>`` takes the
cost columns from ``<dst>`` where it has them and everything else from the main run root.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FMT = "%Y-%m-%d %H:%M:%S"


def jobs_in_windows(src, windows):
    last = {}
    for line in open(os.path.join(src, "JOBS.tsv")):
        r = line.rstrip("\n").split("\t")
        if len(r) < 9:
            continue
        ts, stage, kind, arm, ds, seeds, ks, status, secs = r[:9]
        last[(kind, arm, ds, seeds, ks)] = (dt.datetime.strptime(ts, FMT), stage, status, float(secs))
    out = []
    for (kind, arm, ds, seeds, ks), (t, stage, status, secs) in last.items():
        if kind not in ("build", "bench") or status != "ok":
            continue
        t0 = t - dt.timedelta(seconds=secs)
        if any(t > a and t0 < b for a, b in windows):
            out.append(dict(t=t, stage=int(stage), kind=kind, arm=arm, dataset=ds, seeds=tuple(int(s) for s in seeds.split(",")),
                            ks=float(ks) if ks else None))
    return sorted(out, key=lambda j: j["t"])


def link_checkpoints(src, dst, rebuild):
    """Symlink every checkpoint (and its .train.json) of src into dst, except (arm, dataset, seed) in rebuild."""
    n = 0
    for p in glob.glob(os.path.join(src, "*", "models", "*.pt")):
        arm = p.split(os.sep)[-3]
        ds, seed = os.path.basename(p)[:-3].rsplit("_s", 1)
        if (arm, ds, int(seed)) in rebuild:
            continue
        d = os.path.join(dst, arm, "models"); os.makedirs(d, exist_ok=True)
        for f in (p, p[:-3] + ".train.json"):
            q = os.path.join(d, os.path.basename(f))
            if os.path.exists(f) and not os.path.lexists(q):
                os.symlink(os.path.abspath(f), q); n += 1
    return n


def compare(src, dst, jobs):
    import numpy as np
    bad, n = [], 0
    for j in jobs:
        if j["kind"] != "bench":
            continue
        tag = f"@ks{j['ks']:g}" if j["ks"] else ""
        for f in glob.glob(os.path.join(dst, j["arm"] + tag, "bench", f"{j['dataset']}_s{j['seeds'][0]}__*.npz")):
            g = os.path.join(src, os.path.relpath(f, dst))
            a, b = np.load(f), np.load(g)
            n += 1
            if not np.array_equal(a["est"], b["est"]):
                bad.append(os.path.relpath(f, dst))
    return n, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--window", nargs=2, action="append", required=True, metavar=("START", "END"), help="local time, " + FMT)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    windows = [(dt.datetime.strptime(x, FMT), dt.datetime.strptime(y, FMT)) for x, y in a.window]
    jobs = jobs_in_windows(src, windows)
    rebuild = {(j["arm"], j["dataset"], s) for j in jobs if j["kind"] == "build" for s in j["seeds"]}
    print(f"[cost] {len(jobs)} jobs to re-measure: {sum(j['kind'] == 'build' for j in jobs)} builds, "
          f"{sum(j['kind'] == 'bench' for j in jobs)} benches", flush=True)
    if a.dry_run:
        for j in jobs:
            print(f"   {j['kind']:5s} {j['arm']} {j['dataset']} s{','.join(map(str, j['seeds']))}")
        return
    os.makedirs(dst, exist_ok=True)
    os.environ["ABL_RUNS"] = dst                           # run_all.command / done read RUNS at import
    sys.path.insert(0, HERE)
    import run_all
    with open(os.path.join(dst, "SOURCE.txt"), "w") as f:
        f.write(f"src {src}\nwindows {[(str(x), str(y)) for x, y in windows]}\nstarted {time.strftime(FMT)}\n")
    print(f"[cost] linked {link_checkpoints(src, dst, rebuild)} checkpoint files from {src}", flush=True)
    ok = fail = skip = 0
    for i, j in enumerate(jobs):
        name = f"{j['kind']:5s} {j['arm']} {j['dataset']} s{','.join(map(str, j['seeds']))}"
        if run_all.done(j):
            skip += 1; continue
        logd = os.path.join(dst, j["arm"], "logs"); os.makedirs(logd, exist_ok=True)
        t0 = time.time()
        with open(os.path.join(logd, f"{j['kind']}_{j['dataset']}_s{'-'.join(map(str, j['seeds']))}.log"), "a") as f:
            rc = subprocess.run(run_all.command(j), stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                                env=dict(os.environ, ABL_RUNS=dst)).returncode
        secs = time.time() - t0
        status = "ok" if rc == 0 and run_all.done(j) else f"fail({rc})"
        ok += status == "ok"; fail += status != "ok"
        print(f"[{time.strftime(FMT)}] {status:9s} {i + 1:3d}/{len(jobs)} {name}  {secs:6.0f}s", flush=True)
        with open(os.path.join(dst, "JOBS.tsv"), "a") as f:
            f.write("\t".join(map(str, [time.strftime(FMT), j["stage"], j["kind"], j["arm"], j["dataset"], ",".join(map(str, j["seeds"])),
                                        j["ks"] or "", status, round(secs, 1)])) + "\n")
    n, bad = compare(src, dst, jobs)
    print(f"[cost] done: {ok} ok, {fail} failed, {skip} already there. Estimates of {n} re-run bench files: "
          f"{n - len(bad)} bitwise equal to the original" + (f", MISMATCH: {bad}" if bad else ""), flush=True)


if __name__ == "__main__":
    main()
