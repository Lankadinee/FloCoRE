"""Ground truth of the canonical query sets at one scale factor (EXP-072), with DuckDB.

Reads `queries/canonical_tree_only.sql` and `queries/canonical_cyclic.sql` (SQL||@tag@), runs
each query against the parquet tables of the SF and writes, in the engine's format
(`SQL||true||@tag@`), the two files `flocore.cli bench` reads from a data dir:

    <data_dir>/queries/join_workload_tree_only.sql     (--workload tree_only)
    <data_dir>/queries/join_workload.sql               (--cyclic: the 8 cyclic queries)

plus `results/truths/<arm>_<set>.csv` (tag, n_tables, true, selectivity, seconds); the CSV is
resumable. The query text never changes across scale factors, only this truth column does.

    .venv/bin/python truths.py --data-dir .../tpch_sweep/sf30 --arm sf30
"""
from __future__ import annotations

import argparse, csv, os, re, time
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]
SETS = {"tree_only": ("canonical_tree_only.sql", "join_workload_tree_only.sql"),
        "cyclic": ("canonical_cyclic.sql", "join_workload.sql")}


def load(path):
    out = []
    for ln in path.read_text().splitlines():
        if ln.strip():
            sql, _, tag = ln.rpartition("||")
            out.append((sql.strip(), tag.strip()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8); ap.add_argument("--memory-limit", default="80GB")
    a = ap.parse_args()
    dd = Path(a.data_dir); (dd / "queries").mkdir(exist_ok=True)
    (HERE / "truths").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory_limit}'; SET threads={a.threads};")
    t0 = time.time()
    for t in TABLES:                     # materialised (not views): the parquet scan is paid once, not per query
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_parquet('{dd / (t + '.parquet')}')")
    print(f"[truths] {a.arm} loaded {len(TABLES)} tables in {time.time() - t0:.0f}s", flush=True)
    nrows = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}
    for name, (src, dst) in SETS.items():
        qs = load(HERE / "queries" / src)
        csv_path = HERE / "truths" / f"{a.arm}_{name}.csv"
        done = {r["tag"]: r for r in csv.DictReader(csv_path.open())} if csv_path.exists() else {}
        rows = []
        for i, (sql, tag) in enumerate(qs, 1):
            if tag in done:
                rows.append(done[tag]); continue
            t0 = time.time(); true = con.execute(sql).fetchone()[0]; secs = time.time() - t0
            denom = 1
            for t in TABLES:
                if re.search(rf"\b{t}\b", sql):
                    denom *= nrows[t]
            rows.append(dict(tag=tag, n_tables=tag.rsplit("-t", 1)[-1].rstrip("@"), true=int(true),
                             selectivity=f"{true / denom:.6e}", seconds=f"{secs:.3f}"))
            print(f"[truths] {a.arm} {name} {i:>4}/{len(qs)} {tag:<12} true={true:>16,} {secs:7.2f}s", flush=True)
            with csv_path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        by = {r["tag"]: r for r in rows}
        with (dd / "queries" / dst).open("w") as f:
            for sql, tag in qs:
                f.write(f"{sql}||{by[tag]['true']}||{tag}\n")
        print(f"[truths] -> {dd / 'queries' / dst} ({len(qs)})", flush=True)


if __name__ == "__main__":
    main()
