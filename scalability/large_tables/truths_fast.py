"""Exact ground truth of tree-shaped COUNT(*) join queries by factorized counting in DuckDB (EXP-072).

A direct COUNT(*) enumerates the join result; for a many-to-many through a shared dimension
(customer x lineitem via nation) that is ~1e13 rows at SF30. The count of a tree-shaped equi-join
is the same number computed by message passing: a leaf's message is its per-key count under its
predicates, an inner table multiplies its children's messages at its matching keys and groups by
its parent key, the root sums. Each table is scanned once; messages have at most one row per
distinct key. Same engine (DuckDB), same integer. Queries whose join graph is not a tree after
removing the equalities implied by column-equivalence classes fall back to the direct COUNT(*).

    truths_fast.py --check sf1 sf3 sf10          # every tag equal to results/truths/<arm>_tree_only.csv
    truths_fast.py --data-dir .../sf30 --arm sf30 [--set tree_only|cyclic]   # same outputs as truths.py
"""
from __future__ import annotations

import argparse, csv, os, re, sys, time
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]
SETS = {"tree_only": ("canonical_tree_only.sql", "join_workload_tree_only.sql"),
        "cyclic": ("canonical_cyclic.sql", "join_workload.sql")}
PREFIX = [("ps_", "partsupp"), ("l_", "lineitem"), ("o_", "orders"), ("c_", "customer"), ("p_", "part"),
          ("s_", "supplier"), ("n_", "nation"), ("r_", "region")]
JOIN = re.compile(r"^(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)$")


def table_of(col):
    for p, t in PREFIX:
        if col.startswith(p):
            return t
    raise KeyError(col)


def parse(sql):
    frm = re.search(r"\bFROM\b(.*?)\bWHERE\b", sql, re.I | re.S)
    tables = [t.strip() for t in frm.group(1).split(",")]
    where = sql.split(" WHERE ", 1)[1] if " WHERE " in sql else ""
    edges, preds = [], {t: [] for t in tables}
    for c in [x.strip() for x in re.split(r"\s+AND\s+", where) if x.strip()]:
        m = JOIN.match(c)
        if m:
            edges.append(((m.group(1), m.group(2)), (m.group(3), m.group(4))))
        else:
            preds[table_of(re.search(r"\b([a-z]{1,2}_\w+)\b", c).group(1))].append(c)
    return tables, edges, preds


def tree_edges(tables, edges):
    """Spanning edges after collapsing column-equivalence classes; None if a real cycle remains.
    Inside one class (columns all equal to each other) any spanning tree of its tables gives the
    same count, so the class's extra equalities are implied. A class edge that joins two tables
    already connected THROUGH OTHER CLASSES is a real cycle (e.g. customer - nation - supplier -
    lineitem - orders - customer) and the query is not a tree."""
    par = {}
    def find(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in edges:
        par[find(a)] = find(b)
    classes = {}
    for a, b in edges:
        classes.setdefault(find(a), set()).update([a, b])
    tp = {t: t for t in tables}
    def tfind(x):
        while tp[x] != x:
            tp[x] = tp[tp[x]]; x = tp[x]
        return x
    out = []
    for cols in classes.values():
        cols = sorted(cols)
        local = {}                                   # connectivity inside this class only
        def lfind(x):
            while local.setdefault(x, x) != x:
                local[x] = local[local[x]]; x = local[x]
            return x
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                (ta, ca), (tb, cb) = cols[i], cols[j]
                if ta == tb or lfind(ta) == lfind(tb):
                    continue                         # implied by the class's other equalities
                local[lfind(ta)] = lfind(tb)
                if tfind(ta) == tfind(tb):
                    return None                      # already connected via other classes: a real cycle
                tp[tfind(ta)] = tfind(tb); out.append(((ta, ca), (tb, cb)))
    if len(out) != len(tables) - 1 or len({tfind(t) for t in tables}) != 1:
        return None
    return out


def factorized_sql(tables, edges, preds):
    te = tree_edges(tables, edges)
    if te is None:
        return None
    adj = {t: [] for t in tables}
    for (ta, ca), (tb, cb) in te:
        adj[ta].append((tb, ca, cb)); adj[tb].append((ta, cb, ca))
    root = tables[0]; ctes = []; seen = set()

    def build(t, parent, my_col):
        seen.add(t)
        kids = [(c, mc, cc) for c, mc, cc in adj[t] if c != parent]
        for c, mc, cc in kids:
            build(c, t, cc)
        prod = " * ".join(f"m_{c}.m" for c, _, _ in kids) or "1"
        joins = " ".join(f"JOIN m_{c} ON {t}.{mc} = m_{c}.k" for c, mc, _ in kids)
        where = (" WHERE " + " AND ".join(preds[t])) if preds[t] else ""
        if parent is None:
            return f"SELECT COALESCE(SUM(({prod})::HUGEINT), 0) FROM {t} {joins}{where}"
        ctes.append(f"m_{t} AS (SELECT {t}.{my_col} AS k, SUM(({prod})::HUGEINT) AS m FROM {t} {joins}{where} GROUP BY {t}.{my_col})")
        return None
    final = build(root, None, None)
    assert seen == set(tables)
    return ("WITH " + ", ".join(ctes) + " " if ctes else "") + final


def load(path):
    out = []
    for ln in path.read_text().splitlines():
        if ln.strip():
            sql, _, tag = ln.rpartition("||"); out.append((sql.strip(), tag.strip()))
    return out


def connect(dd, threads, mem):
    con = duckdb.connect(); con.execute(f"SET memory_limit='{mem}'; SET threads={threads};")
    for t in TABLES:
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{dd / (t + '.parquet')}')")
    return con


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", nargs="*", help="arms whose truths/<arm>_tree_only.csv to reproduce")
    ap.add_argument("--data-dir"); ap.add_argument("--arm"); ap.add_argument("--set", nargs="*", default=list(SETS))
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8); ap.add_argument("--memory-limit", default="60GB")
    a = ap.parse_args()
    sweep = Path("/datadrive500/cardinality-estimation-data/original_data/tpch_sweep")
    if a.check:
        for arm in a.check:
            con = connect(sweep / arm, a.threads, a.memory_limit)
            for name in a.set:
                qs = load(HERE / "queries" / SETS[name][0])
                ref = {r["tag"]: int(r["true"]) for r in csv.DictReader((HERE / "truths" / f"{arm}_{name}.csv").open())}
                t0 = time.time(); bad = 0; nfall = 0
                for sql, tag in qs:
                    fs = factorized_sql(*parse(sql))
                    if fs is None:
                        nfall += 1; continue
                    v = int(con.execute(fs).fetchone()[0])
                    if v != ref[tag]:
                        bad += 1; print(f"  MISMATCH {arm} {name} {tag}: factorized {v} direct {ref[tag]}")
                print(f"[check] {arm} {name}: {len(qs) - nfall} factorized ({nfall} fallback), {bad} mismatches, {time.time() - t0:.0f}s", flush=True)
        return
    dd = Path(a.data_dir); (dd / "queries").mkdir(exist_ok=True); (HERE / "truths").mkdir(parents=True, exist_ok=True)
    con = connect(dd, a.threads, a.memory_limit)
    nrows = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}
    for name in a.set:
        src, dst = SETS[name]
        qs = load(HERE / "queries" / src)
        csv_path = HERE / "truths" / f"{a.arm}_{name}.csv"
        done = {r["tag"]: r for r in csv.DictReader(csv_path.open())} if csv_path.exists() else {}
        rows = []
        for i, (sql, tag) in enumerate(qs, 1):
            if tag in done:
                rows.append(done[tag]); continue
            fs = factorized_sql(*parse(sql)); mode = "factorized" if fs else "direct"
            t0 = time.time(); true = int(con.execute(fs or sql).fetchone()[0]); secs = time.time() - t0
            denom = 1
            for t in TABLES:
                if re.search(rf"\b{t}\b", sql):
                    denom *= nrows[t]
            rows.append(dict(tag=tag, n_tables=tag.rsplit("-t", 1)[-1].rstrip("@"), true=true, selectivity=f"{true / denom:.6e}", seconds=f"{secs:.3f}"))
            print(f"[truths-fast] {a.arm} {name} {i:>4}/{len(qs)} {tag:<12} true={true:>18,} {secs:7.2f}s {mode}", flush=True)
            with csv_path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        by = {r["tag"]: r for r in rows}
        with (dd / "queries" / dst).open("w") as f:
            for sql, tag in qs:
                f.write(f"{sql}||{by[tag]['true']}||{tag}\n")
        print(f"[truths-fast] -> {dd / 'queries' / dst} ({len(qs)})", flush=True)


if __name__ == "__main__":
    main()
