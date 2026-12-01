"""Provenance of a run root: what code, config, seed and hardware produced it.

Written once per invocation into a new folder (an existing one is refused, nothing is overwritten):

    PROVENANCE.json   commit, branch, uncommitted code changes, seed, flow steps, key sample, stages, hardware, versions
    config.py         flocore/config.py as run
    uv.lock, Justfile as run
    CHANGE.diff       only with uncommitted code changes (ALLOW_DIRTY=1): the diff against the commit

Uncommitted changes under CODE make the commit hash a wrong description of the run, so they are refused
(exit 3, nothing written) unless ALLOW_DIRTY=1.

    .venv/bin/python scripts/provenance.py --out runs_all/provenance/20261121T101500Z --stages "standard chain" --key-sample 0.5
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = ["flocore", "scripts", "scalability", "Justfile", "pyproject.toml", "uv.lock"]      # what a run executes


def git(*a):
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).rstrip("\n")


def first(path, key):
    with open(path) as f:
        return next((l.split(":", 1)[1].strip() for l in f if l.startswith(key)), "not recorded")


def gpus():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True)
        return [l.strip() for l in out.splitlines() if l.strip()]
    except (OSError, subprocess.CalledProcessError):
        return []


def version(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "not installed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="new folder for the provenance files")
    ap.add_argument("--stages", default="", help="what this invocation was asked to run")
    ap.add_argument("--seed", default="1234"); ap.add_argument("--flow-steps", default="8")
    ap.add_argument("--key-sample", default="", help="key sample of the sampled stages")
    a = ap.parse_args()
    dirty = [l for l in git("status", "--porcelain", "--", *CODE).splitlines() if l.strip()]
    if dirty and os.environ.get("ALLOW_DIRTY") != "1":
        print("[provenance] uncommitted code changes: the commit would not describe this run.\n  " + "\n  ".join(dirty) +
              "\n  Commit them, or set ALLOW_DIRTY=1 (the diff is then stored next to the results).", file=sys.stderr)
        raise SystemExit(3)
    if os.path.exists(a.out):
        raise SystemExit(f"[provenance] {a.out} exists: provenance is never overwritten")
    os.makedirs(a.out)
    for f, name in (("flocore/config.py", "config.py"), ("uv.lock", "uv.lock"), ("Justfile", "Justfile")):
        shutil.copy2(os.path.join(ROOT, f), os.path.join(a.out, name))
    if dirty:
        tracked = git("diff", "HEAD", "--", *CODE)
        new = [l[3:] for l in dirty if l.startswith("??")]
        with open(os.path.join(a.out, "CHANGE.diff"), "w") as f:
            f.write(tracked + "\n" + "".join(f"# untracked, not in the diff: {p}\n" for p in new))
    info = dict(
        written=dt.datetime.now(dt.timezone.utc).strftime("%FT%TZ"),
        commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
        uncommitted=dirty, diff="CHANGE.diff" if dirty else None,
        config_file="config.py (copy of flocore/config.py as run)",
        seed=int(a.seed), flow_steps=int(a.flow_steps), key_sample_of_sampled_stages=a.key_sample or None, stages=a.stages.split(),
        hardware=dict(host=platform.node(), gpu=gpus() or "none", cpu=first("/proc/cpuinfo", "model name"), cpu_threads=os.cpu_count(),
                      ram_gb=round(int(first("/proc/meminfo", "MemTotal").split()[0]) / 2 ** 20, 1), os=platform.platform()),
        versions=dict(python=platform.python_version(), **{p: version(p) for p in ("torch", "numpy", "scipy", "scikit-learn")}),
    )
    with open(os.path.join(a.out, "PROVENANCE.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"[provenance] {a.out}: commit {info['commit'][:7]}{' + uncommitted changes (CHANGE.diff)' if dirty else ''}, seed {a.seed}")


if __name__ == "__main__":
    main()
