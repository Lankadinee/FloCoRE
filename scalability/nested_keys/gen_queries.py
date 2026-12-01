"""Controlled query set + DuckDB ground truth for one nested-composite-key cell.

Every shape uses the SAME fixed root predicate set on the fact table (N_ROOTS sets drawn once from
the fact's quantiles, seed SEED): ``f_v1`` in a quantile interval AND ``f_v2 <= quantile``, so the
fact's gated pair (v1, v2) is evaluated through the copula in every query. Each level table gets
two FIXED predicates on its gated pair, ``<p>v1 <= q`` AND ``<p>v2 <= q`` with q the distinct value
whose cumulative selectivity on that table is closest to sqrt(0.65) (the pair's independent
product is ~0.65, as in EXP-067/068), so a predicated level is a copula evaluation too.

Shapes (h1 = hierarchy 1; a width-w join is w equalities, merged into one edge by the parser):
    pair    fact ⋈ lvl<w>                         one width-w join; preds on fact + lvl<w>
    chainA  fact ⋈ lvl<w> ⋈ ... ⋈ lvl1            joins of width w..1; preds on fact + lvl<w> only
                                                  (the added levels carry no predicate: depth of nested
                                                  composite joins only)
    chainB  as chainA, plus the two fixed preds on EVERY level (v1 is correlated along the hierarchy)
    star    fact ⋈ h1lvl<w> ⋈ h2lvl<w> ⋈ ...      (n_fk > 1) one width-w join per FK; preds on fact + each lvl<w>
    full    fact + every level of every hierarchy  (n_fk > 1) preds as star (added levels unpredicated)

Output: queries/<cell>_<shape>.sql (``SQL||true||@r<root>-<shape>-w<w>@``) + queries/<cell>_manifest.json.

    /datadrive500/cardinality-estimation-data/.venv/bin/python gen_queries.py --cell <cell>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261102
N_ROOTS = 48
QUANT = [0.1, 0.25, 0.5, 0.75, 0.9]
COL_SEL = math.sqrt(0.65)


def hierarchies(schema, width, n_fk):
    """Per hierarchy, its level tables deepest first."""
    pre = ["lvl"] if n_fk == 1 else [f"h{h}lvl" for h in range(1, n_fk + 1)]
    return [[f"{p}{i}" for i in range(width, 0, -1)] for p in pre]


def edges(tables, schema, hiers):
    present, conds = set(tables), []
    for levels in hiers:
        for deeper, shallower in zip(levels, levels[1:]):
            if deeper in present and shallower in present:
                conds += [f"{deeper}.{c} = {shallower}.{c}" for c in schema[shallower]["keys"]]
        for t in levels:                                  # fact -> deepest present level of the hierarchy
            if t in present:
                conds += [f"fact.{c} = {t}.{c}" for c in schema[t]["keys"]]
                break
    return conds


def closest_literal(con, t, c, target):
    """Distinct value whose cumulative selectivity is closest to target, and that selectivity."""
    v, s = con.execute(f"SELECT v, s FROM (SELECT {c} AS v, cume_dist() OVER (ORDER BY {c}) AS s FROM {t}) "
                       f"ORDER BY abs(s - {target}), v LIMIT 1").fetchone()
    return float(v), float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, help="cell name under data/ or a path to a cell dir")
    ap.add_argument("--n-roots", type=int, default=N_ROOTS)
    a = ap.parse_args()
    t0 = time.time()
    data = a.cell if os.path.isdir(a.cell) else os.path.join(HERE, "data", a.cell)
    man = json.load(open(os.path.join(data, "manifest.json")))
    cell = man["cell"]; width, n_fk, schema = int(man["width"]), int(man.get("n_fk", 1)), man["schema"]
    hiers = hierarchies(schema, width, n_fk)
    con = duckdb.connect()
    for t in schema:
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{data}/{t}.parquet')")

    # fixed two-predicate set per level table (closest cumulative selectivity to sqrt(0.65) per column)
    lvl_pred, lvl_info = {}, {}
    for t, spec in schema.items():
        if t == "fact":
            continue
        v1, v2 = spec["attrs"][0], spec["attrs"][1]
        (q1, s1), (q2, s2) = closest_literal(con, t, v1, COL_SEL), closest_literal(con, t, v2, COL_SEL)
        pred = f"{v1} <= {q1:.6f} AND {v2} <= {q2:.6f}"
        sel = con.execute(f"SELECT avg(CASE WHEN {pred} THEN 1 ELSE 0 END) FROM {t}").fetchone()[0]
        lvl_pred[t] = pred
        lvl_info[t] = dict(pred=pred, col_sel=[s1, s2], indep_product=s1 * s2, sel_table=float(sel), rows=man["tables"][t]["rows"])

    # root predicate sets on the fact: f_v1 in a quantile interval AND f_v2 <= quantile
    rng = random.Random(SEED)
    qv1 = [float(x) for x in con.execute(f"SELECT {', '.join(f'quantile_cont(f_v1, {q})' for q in QUANT)} FROM fact").fetchone()]
    qv2 = [float(x) for x in con.execute(f"SELECT {', '.join(f'quantile_cont(f_v2, {q})' for q in QUANT)} FROM fact").fetchone()]
    roots = []
    for r in range(a.n_roots):
        i, j = sorted(rng.sample(range(len(QUANT)), 2))
        k = rng.choice([2, 3, 4])                          # f_v2 <= q50 / q75 / q90
        roots.append(dict(root=r, preds=f"f_v1 >= {qv1[i]:.6f} AND f_v1 <= {qv1[j]:.6f} AND f_v2 <= {qv2[k]:.6f}",
                          v1_quantiles=[QUANT[i], QUANT[j]], v2_quantile=QUANT[k]))

    deepest = [levels[0] for levels in hiers]
    shapes = {"pair": (["fact", deepest[0]], [deepest[0]]),
              "chainA": (["fact"] + hiers[0], [deepest[0]]),
              "chainB": (["fact"] + hiers[0], list(hiers[0]))}
    if n_fk > 1:
        shapes["star"] = (["fact"] + deepest, deepest)
        shapes["full"] = (["fact"] + [t for levels in hiers for t in levels], deepest)

    os.makedirs(os.path.join(HERE, "queries"), exist_ok=True)
    out_man = dict(cell=cell, width=width, n_fk=n_fk, seed=SEED, n_roots=a.n_roots, duckdb=duckdb.__version__,
                   roots=roots, level_preds=lvl_info, shapes={}, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    for shape, (tables, pred_tables) in shapes.items():
        lines, nz = [], 0
        for rt in roots:
            conds = edges(tables, schema, hiers) + [rt["preds"]] + [lvl_pred[t] for t in pred_tables]
            sql = f"SELECT COUNT(*) FROM {', '.join(tables)} WHERE " + " AND ".join(conds)
            true = int(con.execute(sql).fetchone()[0]); nz += true == 0
            lines.append(f"{sql}||{true}||@r{rt['root']}-{shape}-w{width}@")
        path = os.path.join(HERE, "queries", f"{cell}_{shape}.sql")
        open(path, "w").write("\n".join(lines) + "\n")
        out_man["shapes"][shape] = dict(tables=tables, predicated=["fact"] + pred_tables, n=len(lines), n_true_zero=nz, path=path)
        print(f"[queries] {shape:7s} {len(tables):2d} tables, {len(lines)} queries, {nz} with true=0 ({time.time() - t0:.0f}s)", flush=True)
    json.dump(out_man, open(os.path.join(HERE, "queries", f"{cell}_manifest.json"), "w"), indent=1)
    print(f"[queries] level preds: " + "; ".join(f"{t}: sel {v['sel_table']:.3f} (indep {v['indep_product']:.3f})" for t, v in lvl_info.items()))


if __name__ == "__main__":
    main()
