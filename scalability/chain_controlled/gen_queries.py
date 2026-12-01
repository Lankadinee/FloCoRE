"""Controlled chain-length workload on a synthetic chain cell (see gen_chain.py).

  root      t1 with a FIXED predicate set (24 sets drawn once from t1's quantiles)
  chain     t1 -> t2 -> ... -> tk for k = 2 .. L (one more join per step, fixed path)
  variant A no predicate on the added tables
  variant B one FIXED predicate per added table on v1: t<i>_v1 <= quantile(0.65) (the
            same literal at every chain length). v1 is correlated ALONG the chain
            (child v1 = 0.6 parent v1 + noise), so these predicates are dependent
            across tables through the join.
  variant C as B but on v2 (t<i>_v2 <= quantile(0.65)): v2 is independent of
            everything, so the per-table predicates are independent across tables.
            B - C isolates cross-table attribute dependence from depth.
  variant B2 (cells generated with gen_chain.py --pair) two FIXED predicates per added
            table on the within-table dependent pair (v2, v3), each literal at cumulative
            selectivity sqrt(0.65) so the joint is ~0.65 under independence; the achieved
            joint is higher by the pair's dependence, which the gated pair copula has to
            reproduce. Independent across tables.

Roots are drawn with the same seed and accepted only if every variant's query has true > 0,
so a --pair cell reproduces the 24 roots of the plain cell unless a B2 query is empty (reported).

Output: queries/<cell>_chain_<variant>.sql (``SQL||true||@r<root>-L<k>-chain<variant>@``)
and queries/<cell>_manifest.json. Truths by DuckDB. Run with the data venv:

    /datadrive500/cardinality-estimation-data/.venv/bin/python gen_queries.py --cell <cell>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261031
N_ROOTS = 24
QUANT = [0.1, 0.25, 0.5, 0.75, 0.9]
DIM_SEL = 0.65
COL_SEL = DIM_SEL ** 0.5          # per-column target of the B2 pair predicates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    a = ap.parse_args()
    t0 = time.time()
    data = os.path.join(HERE, "data", a.cell)
    man = json.load(open(os.path.join(data, "manifest.json")))
    order, schema = man["order"], man["schema"]
    L = len(order)
    con = duckdb.connect()
    for t in order:
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{data}/{t}.parquet')")
    n_fact = con.execute("SELECT count(*) FROM t1").fetchone()[0]

    pair = man.get("pair")
    variants = ["A", "B", "C"] + (["B2"] if pair else [])
    dim_pred, dim_info = {v: {} for v in variants if v != "A"}, {v: {} for v in variants if v != "A"}
    for variant, attr in (("B", "v1"), ("C", "v2")):
        for t in order[1:]:
            c = f"{t}_{attr}"
            v = float(con.execute(f"SELECT quantile_cont({c}, {DIM_SEL}) FROM {t}").fetchone()[0])
            pred = f"{c} <= {v:.6f}"
            sel = con.execute(f"SELECT avg(CASE WHEN {pred} THEN 1 ELSE 0 END) FROM {t}").fetchone()[0]
            dim_pred[variant][t] = pred; dim_info[variant][t] = dict(pred=pred, selectivity=float(sel), rows=man["tables"][t]["rows"])
    if pair:
        for t in order[1:]:
            parts = []
            for attr in pair["cols"]:
                c = f"{t}_{attr}"
                v = float(con.execute(f"SELECT quantile_cont({c}, {COL_SEL}) FROM {t}").fetchone()[0])
                parts.append(f"{c} <= {v:.6f}")
            pred = " AND ".join(parts)
            col_sel = [float(con.execute(f"SELECT avg(CASE WHEN {q} THEN 1 ELSE 0 END) FROM {t}").fetchone()[0]) for q in parts]
            sel = float(con.execute(f"SELECT avg(CASE WHEN {pred} THEN 1 ELSE 0 END) FROM {t}").fetchone()[0])
            dim_pred["B2"][t] = pred
            dim_info["B2"][t] = dict(pred=pred, col_preds=parts, col_selectivity=col_sel, indep_product=col_sel[0] * col_sel[1],
                                     selectivity=sel, rows=man["tables"][t]["rows"])
            print(f"[B2] {t}: {pred}  joint {sel:.3f} (indep {col_sel[0] * col_sel[1]:.3f})", flush=True)

    cols = ["t1_v1", "t1_v2"]
    qs = {c: [float(x) for x in con.execute(f"SELECT {', '.join(f'quantile_cont({c}, {q})' for q in QUANT)} FROM t1").fetchone()] for c in cols}
    cats = [r[0] for r in con.execute("SELECT DISTINCT t1_c1 FROM t1 ORDER BY 1").fetchall()]
    rng = random.Random(SEED)

    def draw_root():
        k = rng.choice([1, 2, 3])
        picks = rng.sample(cols + ["t1_c1"], k)
        conds = []
        for c in picks:
            if c == "t1_c1":
                conds.append(f"t1_c1 = {rng.choice(cats)}"); continue
            kind = rng.choice(["le", "ge", "between"])
            if kind == "le":
                conds.append(f"{c} <= {rng.choice(qs[c][1:]):.6f}")
            elif kind == "ge":
                conds.append(f"{c} >= {rng.choice(qs[c][:-1]):.6f}")
            else:
                lo, hi = sorted(rng.sample(qs[c], 2)); conds += [f"{c} >= {lo:.6f}", f"{c} <= {hi:.6f}"]
        return conds

    def sql_for(rc, variant, k):
        frm = order[:k]
        joins = [f"{order[i]}.{order[i + 1]}key = {order[i + 1]}.{order[i + 1]}key" for i in range(k - 1)]
        conds = joins + list(rc) + ([dim_pred[variant][t] for t in frm[1:]] if variant != "A" else [])
        return f"SELECT COUNT(*) FROM {', '.join(frm)} WHERE {' AND '.join(conds)}"

    roots, lines, n_drawn = [], {v: [] for v in variants}, 0
    while len(roots) < N_ROOTS:
        n_drawn += 1
        rc = draw_root()
        root_true = con.execute(f"SELECT COUNT(*) FROM t1 WHERE {' AND '.join(rc)}").fetchone()[0]
        cand, ok = {}, True
        for variant in variants:
            for k in range(2, L + 1):
                sql = sql_for(rc, variant, k)
                tr = con.execute(sql).fetchone()[0]
                if tr <= 0:
                    ok = False; break
                cand[(variant, k)] = (sql, int(tr))
            if not ok:
                break
        if not ok:
            print(f"[root] draw {n_drawn}: {' AND '.join(rc)} -> a query has true = 0, redrawn", flush=True); continue
        r = len(roots)
        roots.append(dict(id=r, conds=rc, root_true=int(root_true), root_selectivity=root_true / n_fact))
        for (variant, k), (sql, tr) in sorted(cand.items()):
            lines[variant].append(f"{sql}||{tr}||@r{r}-L{k}-chain{variant}@")
        print(f"[root] {r}: {' AND '.join(rc)}  true {root_true} ({root_true / n_fact:.3%})  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.join(HERE, "queries"), exist_ok=True)
    for variant, ls in lines.items():
        p = os.path.join(HERE, "queries", f"{a.cell}_chain_{variant}.sql")
        open(p, "w").write("\n".join(ls) + "\n"); print(f"[write] {p}: {len(ls)} queries")
    json.dump(dict(cell=a.cell, seed=SEED, n_roots=N_ROOTS, roots_drawn=n_drawn, quantiles=QUANT, root_quantiles=qs, roots=roots,
                   dim_selectivity_target=DIM_SEL, pair_col_selectivity_target=COL_SEL if pair else None, pair=pair, dim_predicates=dim_info, fact_rows=n_fact, duckdb=duckdb.__version__,
                   generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=round(time.time() - t0, 1)),
              open(os.path.join(HERE, "queries", f"{a.cell}_manifest.json"), "w"), indent=1)
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
