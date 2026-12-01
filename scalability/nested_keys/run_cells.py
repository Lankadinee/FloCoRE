"""Composite-key width, nesting depth and key cardinality (EXP-069 design) on the v2 recipe, one cell
at a time on an idle GPU:

    data (reused if data/<cell> exists; else gen_nested.py in the data venv) -> controlled queries + DuckDB
    truths (reused if queries/<cell>_*.sql exist; else gen_queries.py) -> v2 build (shipped recipe, seed 1234,
    wall clock timed) -> bench pair / chainA / chainB (3 passes, per-query median latency) -> row-oracle engine
    check -> one row appended to OUT/results/cells.csv (append-only; a cell already there is skipped unless --redo).

Default cells are the ten of the paper figure (width w1..w8 at 1e5 leaf keys; leaf keys 1e3..1e7 at width 3);
--cells all adds encoding, skew, FK-count and corner cells. A crashed run resumes in the same OUT.

    .venv/bin/python scalability/nested_keys/run_cells.py --out runs_nested_keys
    .venv/bin/python scalability/nested_keys/run_cells.py --out runs_nested_keys --only w1 w2
    .venv/bin/python scalability/nested_keys/run_cells.py --list
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
GEN_PY = os.environ.get("GEN_PY", "/datadrive500/cardinality-estimation-data/.venv/bin/python")   # duckdb lives here
PY = os.path.join(ROOT, ".venv", "bin", "python")
ROWS = 2_000_000
SEED = 1234

# knob -> cell spec. Base cell: w=3, |K|=1e5, global, uniform. One factor at a time around it.
CELLS = {
    # width / nesting depth (figure row 1)
    "w1": dict(group="width", width=1, n_fk=1, leaf_keys=100_000, encoding="global", skew="uniform"),
    "w2": dict(group="width", width=2, n_fk=1, leaf_keys=100_000, encoding="global", skew="uniform"),
    "w3": dict(group="width", width=3, n_fk=1, leaf_keys=100_000, encoding="global", skew="uniform"),   # = base
    "w4": dict(group="width", width=4, n_fk=1, leaf_keys=100_000, encoding="global", skew="uniform"),
    "w6": dict(group="width", width=6, n_fk=1, leaf_keys=100_000, encoding="global", skew="uniform"),
    "w8": dict(group="width", width=8, n_fk=1, leaf_keys=100_000, encoding="global", skew="uniform"),
    # key cardinality (figure row 2, with w3)
    "k1e3": dict(group="keys", width=3, n_fk=1, leaf_keys=1_000, encoding="global", skew="uniform"),
    "k1e4": dict(group="keys", width=3, n_fk=1, leaf_keys=10_000, encoding="global", skew="uniform"),
    "k1e6": dict(group="keys", width=3, n_fk=1, leaf_keys=1_000_000, encoding="global", skew="uniform"),
    "k1e6c": dict(group="keys", width=3, n_fk=1, leaf_keys=1_000_000, encoding="global", skew="uniform", cover=True),  # every key referenced
    "k1e7": dict(group="keys", width=3, n_fk=1, leaf_keys=10_000_000, encoding="global", skew="uniform"),
    # --cells all: sparse vs dense composite domain, key skew, several composite FKs, the compound corner
    "local": dict(group="encoding", width=3, n_fk=1, leaf_keys=100_000, encoding="local", skew="uniform"),
    "zipf": dict(group="skew", width=3, n_fk=1, leaf_keys=100_000, encoding="global", skew="zipf_leaf"),
    "hier": dict(group="skew", width=3, n_fk=1, leaf_keys=100_000, encoding="global", skew="hier"),
    "fk3": dict(group="fk", width=3, n_fk=3, leaf_keys=100_000, encoding="global", skew="uniform"),
    "corner": dict(group="corner", width=6, n_fk=3, leaf_keys=1_000_000, encoding="global", skew="hier"),
    "corner-w": dict(group="corner", width=3, n_fk=3, leaf_keys=1_000_000, encoding="global", skew="hier"),
    "corner-fk": dict(group="corner", width=6, n_fk=1, leaf_keys=1_000_000, encoding="global", skew="hier"),
    "corner-k": dict(group="corner", width=6, n_fk=3, leaf_keys=100_000, encoding="global", skew="hier"),
    "corner-skew": dict(group="corner", width=6, n_fk=3, leaf_keys=1_000_000, encoding="global", skew="uniform"),
}
FIG_CELLS = ("w1", "w2", "w3", "w4", "w6", "w8", "k1e3", "k1e4", "k1e6", "k1e7")
SHAPES1, SHAPESN = ("pair", "chainA", "chainB"), ("pair", "chainA", "chainB", "star", "full")

FIELDS = ["knob", "group", "cell", "width", "n_fk", "leaf_keys", "encoding", "skew", "rows", "key_columns", "distinct_key_tuples",
          "column_domain_product", "leaf_rows", "build_wall_s", "build_tables_s", "fm_train_s_max", "fm_train_s_sum", "n_nets",
          "n_clustered_tables", "model_mb", "oracle_max_rel_err", "oracle_n_exact", "oracle_n"]
for sh in SHAPESN:
    FIELDS += [f"{sh}_{m}" for m in ("n", "q_p50", "q_p95", "q_p99", "q_max", "ms_mean", "ms_p50", "ms_p95", "n_views")]
FIELDS += ["timestamp", "commit", "gen_s", "queries_s"]


def cell_name(s):
    fk = "" if s["n_fk"] == 1 else f"_fk{s['n_fk']}"
    return f"w{s['width']}{fk}_k{s['leaf_keys']:.0e}_{s['encoding']}_{s['skew']}_n{ROWS:.0e}_s{SEED}".replace("+0", "") + ("_cover" if s.get("cover") else "")


def sh(cmd, log, **kw):
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n"); f.flush()
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_nested_keys", help="run root: models/, bench/, logs/, results/cells.csv")
    ap.add_argument("--cells", choices=("figure", "all"), default="figure")
    ap.add_argument("--only", nargs="*", help="knobs to run (subset of --cells)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--redo", action="store_true", help="re-run cells already in cells.csv (appends a new row; never edits one)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-oracle", action="store_true", help="skip the row-oracle engine check")
    ap.add_argument("--key-sample", default="", help="build every cell with `flocore build --key-sample` (e.g. 0.5; samples the "
                    "fact table's stored keys, flocore.sample); use a fresh --out, existing checkpoints are reused as they are")
    ap.add_argument("--pair-only", action="store_true", help="build only the two tables of the single composite-key join (fact and "
                    "the deepest level) and bench the pair shape alone; the cell's data and pair queries are reused. Use a fresh --out")
    a = ap.parse_args()
    todo = list(CELLS) if a.cells == "all" else list(FIG_CELLS)
    if a.only:
        bad = set(a.only) - set(CELLS)
        if bad:
            raise SystemExit(f"unknown knobs {sorted(bad)}; known: {list(CELLS)}")
        todo = [k for k in a.only]
    if a.list:
        for k in todo:
            print(f"{k:12s} {cell_name(CELLS[k])}")
        return
    from flocore import checkpoint                                   # noqa: E402 (FloCoRE venv)
    out = os.path.abspath(a.out)
    res = os.path.join(out, "results"); os.makedirs(res, exist_ok=True)
    csv_path = os.path.join(res, "cells.csv")
    done = set()
    if os.path.exists(csv_path):
        done = {r["knob"] for r in csv.DictReader(open(csv_path))}
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--", "flocore"], cwd=ROOT, text=True).strip())
    commit += "+dirty" if dirty else ""
    print(f"[cells] out={out} cells={todo} commit={commit} {time.strftime('%FT%TZ', time.gmtime())}", flush=True)
    for knob in todo:
        s = CELLS[knob]
        if knob in done and not a.redo:
            print(f"[cells] {knob}: already in cells.csv, skip", flush=True); continue
        cell = cell_name(s)
        data = os.path.join(HERE, "data", cell); logd = os.path.join(out, "logs", knob); os.makedirs(logd, exist_ok=True)
        log = os.path.join(logd, "run.log")
        print(f"\n=== {knob}: {cell} ({time.strftime('%FT%TZ', time.gmtime())}) ===", flush=True)
        t0 = time.time(); gen_s = None
        if not os.path.exists(os.path.join(data, "manifest.json")):
            sh([GEN_PY, os.path.join(HERE, "gen_nested.py"), "--width", str(s["width"]), "--n-fk", str(s["n_fk"]),
                "--leaf-keys", str(s["leaf_keys"]), "--rows", str(ROWS), "--encoding", s["encoding"], "--skew", s["skew"],
                "--seed", str(SEED), "--out", data] + (["--cover"] if s.get("cover") else []), log)
            gen_s = round(time.time() - t0, 1)
        man = json.load(open(os.path.join(data, "manifest.json")))
        shapes = SHAPES1 if s["n_fk"] == 1 else SHAPESN
        qfiles = {x: os.path.join(HERE, "queries", f"{cell}_{x}.sql") for x in shapes}
        t0 = time.time(); queries_s = None
        if not all(os.path.exists(p) for p in qfiles.values()):
            sh([GEN_PY, os.path.join(HERE, "gen_queries.py"), "--cell", data], log)
            queries_s = round(time.time() - t0, 1)
        if a.pair_only:                                    # a view of the cell with the two joined tables only (parquet files linked)
            if s["n_fk"] != 1:
                raise SystemExit(f"--pair-only needs a single-hierarchy cell, {knob} has n_fk={s['n_fk']}")
            keep = ("fact", f"lvl{s['width']}")
            pdir = os.path.join(out, "data", cell); os.makedirs(pdir, exist_ok=True)
            for t in keep:
                if not os.path.exists(os.path.join(pdir, f"{t}.parquet")):
                    os.symlink(os.path.join(data, f"{t}.parquet"), os.path.join(pdir, f"{t}.parquet"))
            man = dict(man, schema={t: man["schema"][t] for t in keep}, tables={t: man["tables"][t] for t in keep}, pair_only_of=data)
            json.dump(man, open(os.path.join(pdir, "manifest.json"), "w"), indent=1)
            data, shapes = pdir, ("pair",); qfiles = {"pair": qfiles["pair"]}
        # build (v2 shipped recipe), wall clock = the training-time figure
        mdir = os.path.join(out, "models", knob); os.makedirs(mdir, exist_ok=True)
        ck = os.path.join(mdir, f"nestkeys_s{SEED}.pt")
        if not os.path.exists(ck):
            t0 = time.time()
            sh([PY, "-m", "flocore.cli", "build", "--dataset", "nestkeys", "--data-dir", data, "--out", mdir, "--seeds", str(SEED)]
               + (["--key-sample", a.key_sample] if a.key_sample else []), os.path.join(logd, "build.log"), cwd=ROOT)
            wall = round(time.time() - t0, 1)
            json.dump(dict(cell=cell, knob=knob, copula="flow", seed=SEED, key_sample=a.key_sample, train_wall_s=wall, commit=commit,
                           started=time.strftime("%FT%TZ", time.gmtime(t0))), open(ck + ".train.json", "w"))
        wall = json.load(open(ck + ".train.json"))["train_wall_s"]
        m = checkpoint.load(ck)
        build_s = m["meta"]["build_s"]; fm_s = {t: e["fm"]["train_s"] for t, e in m["tables"].items() if e.get("fm")}
        row = dict(knob=knob, group=s["group"], cell=cell, width=s["width"], n_fk=s["n_fk"], leaf_keys=man["leaf_keys_actual"],
                   encoding=s["encoding"], skew=s["skew"], rows=ROWS, key_columns=man["tables"]["fact"]["key_columns"],
                   distinct_key_tuples=man["tables"]["fact"]["distinct_key_tuples"], column_domain_product=man["tables"]["fact"]["column_domain_product"],
                   leaf_rows=sum(v["rows"] for t, v in man["tables"].items() if t != "fact"),
                   build_wall_s=wall, build_tables_s=round(sum(build_s.values()), 1), fm_train_s_max=max(fm_s.values(), default=0),
                   fm_train_s_sum=round(sum(fm_s.values()), 1), n_nets=len(fm_s),
                   n_clustered_tables=sum(1 for e in m["tables"].values() if e["per_cluster"]),
                   model_mb=round(os.path.getsize(ck) / 2 ** 20, 2), gen_s=gen_s, queries_s=queries_s)
        del m
        # bench every shape (3 passes), idle GPU
        bdir = os.path.join(out, "bench", knob); os.makedirs(bdir, exist_ok=True)
        for x, qf in qfiles.items():
            o = os.path.join(bdir, f"nestkeys_s{SEED}__{x}")
            if not os.path.exists(o + ".json"):
                sh([PY, "-m", "flocore.cli", "bench", "--dataset", "nestkeys", "--data-dir", data, "--ckpt", ck, "--workload", qf,
                    "--reps", str(a.reps), "--out", o], os.path.join(logd, f"bench_{x}.log"), cwd=ROOT)
            j = json.load(open(o + ".json")); su = j["summary"]
            row.update({f"{x}_n": su["n"], f"{x}_q_p50": round(su["p50"], 4), f"{x}_q_p95": round(su["p95"], 4), f"{x}_q_p99": round(su["p99"], 4),
                        f"{x}_q_max": round(su["max"], 4), f"{x}_ms_mean": round(su["ms_mean"], 3), f"{x}_ms_p50": round(su["ms_p50"], 3),
                        f"{x}_ms_p95": round(su["ms_p95"], 3), f"{x}_n_views": j.get("n_views")})
            print(f"[cells] {knob} {x:7s} n {su['n']:3d}  q p50/p95/p99/max {su['p50']:.3f}/{su['p95']:.3f}/{su['p99']:.3f}/{su['max']:.2f}  "
                  f"ms mean/p50 {su['ms_mean']:.2f}/{su['ms_p50']:.2f}  views {j.get('n_views')}", flush=True)
        # row-oracle engine check: exact per-row indicators -> the engine must return the truth
        if not a.no_oracle:
            oj = os.path.join(bdir, "oracle.json")
            if not os.path.exists(oj):
                sh([PY, os.path.join(HERE, "oracle_check.py"), "--cell", data, "--queries", *qfiles.values(), "--out", oj],
                   os.path.join(logd, "oracle.log"), cwd=ROOT)
            o = json.load(open(oj))["files"]
            row.update(oracle_max_rel_err=max(v["max_rel_err"] for v in o.values()), oracle_n_exact=sum(v["n_exact_1e9"] for v in o.values()),
                       oracle_n=sum(v["n"] for v in o.values()))
        row.update(timestamp=time.strftime("%FT%TZ", time.gmtime()), commit=commit)
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        orc = f"oracle max rel err {row['oracle_max_rel_err']:.1e} ({row['oracle_n_exact']}/{row['oracle_n']} exact)" if not a.no_oracle else "oracle skipped"
        print(f"[cells] {knob}: build {wall}s (tables {row['build_tables_s']}s, fm max {row['fm_train_s_max']}s), {row['model_mb']} MB, {orc}", flush=True)
    print(f"[cells] done {time.strftime('%FT%TZ', time.gmtime())}", flush=True)


if __name__ == "__main__":
    main()
