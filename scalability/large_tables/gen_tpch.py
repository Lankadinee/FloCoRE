"""Generate TPC-H uniform data at one scale factor as parquet, with DuckDB's dbgen (EXP-072).

Writes `<SCALE_DATA_ROOT>/sf<N>/<table>.parquet` (one file per table, full schema, no column
pruning) plus `manifest.json` (row counts, file sizes, distinct join keys per key column,
duckdb version, timings). Every SF of the sweep comes from this one generator: the shipped
`tpch_uniform_sf1` (6,000,003 lineitem rows) and `tpch_uniform_sf10` (row counts of dbgen, but
customer / orders / lineitem / supplier hashes differ from DuckDB dbgen) are NOT reused.

    .venv/bin/python gen_tpch.py --sf 30 --dry-run
    .venv/bin/python gen_tpch.py --sf 30
"""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, time
from pathlib import Path

import duckdb

TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]
KEYS = {"region": ["r_regionkey"], "nation": ["n_nationkey", "n_regionkey"],
        "customer": ["c_custkey", "c_nationkey"], "supplier": ["s_suppkey", "s_nationkey"],
        "part": ["p_partkey"], "partsupp": ["ps_partkey", "ps_suppkey"],
        "orders": ["o_orderkey", "o_custkey"], "lineitem": ["l_orderkey", "l_partkey", "l_suppkey"]}
GB_PER_SF = 0.53          # measured on the shipped data (SF1 534 MB, SF10 5.3 GB)
DATA_ROOT = Path(os.environ.get("SCALE_DATA_ROOT",
                                "/datadrive500/cardinality-estimation-data/original_data/tpch_sweep"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, required=True)
    ap.add_argument("--memory-limit", default="80GB")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--compression", default="zstd")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    tag = f"{a.sf:g}"
    out = Path(a.out) if a.out else DATA_ROOT / f"sf{tag}"
    need = GB_PER_SF * a.sf
    free = shutil.disk_usage(out.parent if out.parent.exists() else Path("/")).free / 1024**3
    print(f"[gen] SF={tag} out={out} est {need:.1f} GB, free {free:.1f} GB", flush=True)
    if a.dry_run:
        return
    if free < need * 1.15 and not a.force:
        raise SystemExit(f"[gen] ABORT: need ~{need*1.15:.1f} GB, {free:.1f} GB free")
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"[gen] ABORT: {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    man = dict(sf=a.sf, generator=f"duckdb {duckdb.__version__} tpch dbgen (children=1)", compression=a.compression,
               full_schema=True, started=time.strftime("%FT%T"), tables={})
    t_all = time.time()
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory_limit}'; SET threads={a.threads}; SET temp_directory='{out/'_tmp'}';")
    con.execute("INSTALL tpch; LOAD tpch;")
    t0 = time.time(); con.execute(f"CALL dbgen(sf={a.sf});"); man["dbgen_s"] = round(time.time() - t0, 1)
    print(f"[gen] dbgen {man['dbgen_s']}s", flush=True)
    for t in TABLES:
        t0 = time.time()
        con.execute(f"COPY {t} TO '{out/(t+'.parquet')}' (FORMAT PARQUET, COMPRESSION {a.compression});")
        n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        dk = {k: con.execute(f"SELECT count(DISTINCT {k}) FROM {t}").fetchone()[0] for k in KEYS[t]}
        man["tables"][t] = dict(rows=int(n), bytes=(out/(t+'.parquet')).stat().st_size, distinct_keys=dk, write_s=round(time.time()-t0, 1))
        print(f"[gen] {t:<9} {n:>12,} rows {man['tables'][t]['bytes']/1024**3:6.2f} GB  distinct {dk}", flush=True)
    con.close(); shutil.rmtree(out / "_tmp", ignore_errors=True)
    man["seconds_total"] = round(time.time() - t_all, 1); man["bytes_total"] = sum(v["bytes"] for v in man["tables"].values())
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    print(f"[gen] done {man['seconds_total']}s, {man['bytes_total']/1024**3:.1f} GB -> {out}", flush=True)


if __name__ == "__main__":
    main()
