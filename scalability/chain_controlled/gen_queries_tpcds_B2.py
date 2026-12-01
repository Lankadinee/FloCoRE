"""Variant B2 of the controlled TPC-DS star and snowflake sweeps (EXP-068 design): two predicates
per added dimension on a copula-gated attribute pair, so every added per-table factor includes a
copula evaluation.

Variant B (EXP-067) puts ONE predicate per added table, which the model answers with a single
per-cluster marginal lookup; the copula is never evaluated on the added tables. B2 keeps the same
24 root predicate sets and the same star / snowflake orders (queries/tpcds_manifest.json) and replaces
each dimension predicate by a conjunction on a pair that passed the MI gate in the v2 tpcds model
(runs_auto2/models/tpcds_s1234.pt, detected clustering; verified from its ``pairs`` lists). time_dim's
EXP-068 pair (t_hour, t_minute) is no longer gated there, as the two are independent, so it takes
(t_hour, t_time) instead; income_band (snowflake) is a global-model table and keeps its B predicate. Each literal is the distinct value whose cumulative
selectivity is closest to sqrt(0.65) = 0.806, so that under within-table independence the joint
selectivity would be ~0.65 as in B; the achieved joint selectivity differs by the pair's dependence,
which is what the copula has to reproduce. Dimensions without a usable numeric gated pair keep
their variant-B predicate (customer: both columns categorical; customer_address: ca_state has
~2 % per value; store, promotion: global model, no copula): those steps are a no-copula control.

Also recorded, for every B and B2 dimension predicate: the selectivity over dimension rows and the
selectivity over store_sales rows after the join (fan-out weighted). Their ratio is the per-table
error a cluster-blind selectivity would produce (the date_dim x1.57 mechanism of EXP-067).

Output: queries/tpcds_<shape>_B2.sql (tag @r<root>-L<tables>-<shape>B2@), queries/tpcds_manifest_B2.json.
Run with the data venv: /datadrive500/cardinality-estimation-data/.venv/bin/python gen_queries_tpcds_B2.py
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time

import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = json.load(open(os.path.join(HERE, "queries", "tpcds_manifest.json")))
DATA = MANIFEST["data"]
SHAPES = {"star": [tuple(x) for x in MANIFEST["star"]], "snowflake": [tuple(x) for x in MANIFEST["snowflake"]]}
COL_SEL = math.sqrt(0.65)
MODEL_FOR_GATE = "runs_auto2/models/tpcds_s1234.pt"
# gated numeric pairs in the v2 tpcds model; None -> keep the variant-B predicate (no numeric gated pair / global model)
PAIRS = {"date_dim": ("d_moy", "d_qoy"),
         "item": ("i_current_price", "i_wholesale_cost"),
         "customer": None,
         "store": None,
         "promotion": None,
         "household_demographics": ("hd_dep_count", "hd_vehicle_count"),
         "customer_demographics": ("cd_dep_count", "cd_dep_employed_count"),
         "customer_address": None,
         "time_dim": ("t_hour", "t_time"),
         "income_band": None}


def main():
    t0 = time.time()
    con = duckdb.connect()
    for t in sorted({"store_sales"} | {t for order in SHAPES.values() for t, _ in order}):
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{DATA}/{t}.parquet')")

    def sel_dim(t, pred):
        return float(con.execute(f"SELECT avg(CASE WHEN {pred} THEN 1 ELSE 0 END) FROM {t}").fetchone()[0])

    def sel_joined(order, t, pred):
        """Selectivity of ``pred`` over store_sales rows after joining the path up to ``t`` (fan-out weighted)."""
        upto = order[:[x for x, _ in order].index(t) + 1]
        frm = ["store_sales"] + [x for x, _ in upto]; joins = [j for _, j in upto]
        return float(con.execute(f"SELECT avg(CASE WHEN {pred} THEN 1 ELSE 0 END) FROM {', '.join(frm)} WHERE {' AND '.join(joins)}").fetchone()[0])

    def literal(t, c, target):
        cum = con.execute(f"SELECT {c}, sum(count(*)) OVER (ORDER BY {c}) * 1.0 / (SELECT count(*) FROM {t}) "
                          f"FROM {t} WHERE {c} IS NOT NULL GROUP BY {c} ORDER BY {c}").fetchall()
        v = float(min(cum, key=lambda r: abs(float(r[1]) - target))[0])
        return f"{c} <= {int(v)}" if v == int(v) else f"{c} <= {v:.4f}"

    dim_pred, info = {}, {}
    for t in sorted({t for order in SHAPES.values() for t, _ in order}):
        b = MANIFEST["dim_predicates"][t]["pred"]
        rec = dict(B=dict(pred=b, sel_dim=sel_dim(t, b)))
        if PAIRS[t] is None:
            pred = b
            rec["B2"] = dict(pred=pred, copula=False, reason="no numeric gated pair / global model", sel_dim=rec["B"]["sel_dim"])
        else:
            parts = [literal(t, c, COL_SEL) for c in PAIRS[t]]
            pred = " AND ".join(parts)
            m = [sel_dim(t, p) for p in parts]
            rec["B2"] = dict(pred=pred, copula=True, pair=list(PAIRS[t]), col_preds=parts, col_sel_dim=m, indep_product=m[0] * m[1], sel_dim=sel_dim(t, pred))
        for shape, order in SHAPES.items():
            if t in {x for x, _ in order}:
                rec["B2"][f"sel_joined_{shape}"] = sel_joined(order, t, pred)
        dim_pred[t] = pred; info[t] = rec
        r = rec["B2"]
        print(f"[dim] {t:24s} {pred:52s} copula={r['copula']!s:5s} sel_dim {r['sel_dim']:.3f}" + (f" (indep {r['indep_product']:.3f})" if r["copula"] else ""), flush=True)

    zero = []
    for shape, order in SHAPES.items():
        lines = []
        for root in MANIFEST["roots"]:
            r, rc = root["id"], root["conds"]
            for L in range(2, len(order) + 2):
                added = order[:L - 1]
                frm = ["store_sales"] + [t for t, _ in added]
                conds = [j for _, j in added] + list(rc) + [dim_pred[t] for t, _ in added]
                sql = f"SELECT COUNT(*) FROM {', '.join(frm)} WHERE {' AND '.join(conds)}"
                tr = int(con.execute(sql).fetchone()[0])
                if tr <= 0:
                    zero.append((shape, r, L))
                lines.append(f"{sql}||{tr}||@r{r}-L{L}-{shape}B2@")
        p = os.path.join(HERE, "queries", f"tpcds_{shape}_B2.sql")
        open(p, "w").write("\n".join(lines) + "\n")
        print(f"[write] {p}: {len(lines)} queries ({time.time() - t0:.0f}s)", flush=True)
    print(f"[zero] {len(zero)} queries with true = 0: {zero}")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = "unknown"
    json.dump(dict(data=DATA, base_manifest="queries/tpcds_manifest.json", seed=MANIFEST["seed"], n_roots=len(MANIFEST["roots"]),
                   col_selectivity_target=COL_SEL, pairs=PAIRS, dim_predicates=info, shapes={k: v for k, v in SHAPES.items()}, true_zero=zero,
                   model_for_gate=MODEL_FOR_GATE, duckdb=duckdb.__version__, flocore_commit=commit,
                   generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=round(time.time() - t0, 1)),
              open(os.path.join(HERE, "queries", "tpcds_manifest_B2.json"), "w"), indent=1)
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
