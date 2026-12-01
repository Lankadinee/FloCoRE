"""Controlled chain-length workload on TPC-DS (SF1, the FloCoRE tpcds data).

Each query family holds everything fixed except the number of joined tables:

  root      store_sales with a FIXED predicate set (24 root sets, drawn once from the
            data's quantiles of the columns the evaluated workload predicates).
  star      tables added one at a time in a fixed order, each joined to store_sales
            (date_dim, item, customer, store, promotion, household_demographics,
            customer_demographics, customer_address, time_dim): 2..10 tables.
  snowflake tables added one at a time AWAY from the fact: store_sales -> customer ->
            household_demographics -> income_band, then customer_address,
            customer_demographics, date_dim off customer: 2..7 tables.
  variant A no predicate on any added table (depth only: a join can only drop the
            ~4.5 % NULL-FK rows);
  variant B one FIXED predicate per added table (the same literal at every chain
            length; the distinct value whose cumulative selectivity on the
            dimension is closest to 0.65).

Output: queries/tpcds_<shape>_<variant>.sql in the engine's workload format
``SQL||true||@r<root>-L<tables>-<shape><variant>@`` and queries/manifest.json (root
sets, dimension predicates with achieved selectivity, seed, timings). Truths by DuckDB
over the parquet files. Run with the data venv (needs duckdb):

    /datadrive500/cardinality-estimation-data/.venv/bin/python gen_queries.py
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import time

import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/datadrive500/TPCDS/cardinality-estimation-data/original_data/tpcds_uniform"
SEED = 20261031
N_ROOTS = 24
QUANT = [0.1, 0.25, 0.5, 0.75, 0.9]
ROOT_COLS = ["ss_sales_price", "ss_quantity", "ss_ext_sales_price", "ss_net_profit", "ss_wholesale_cost", "ss_list_price"]
DIM_SEL = 0.65

# (table, join clause) in the order tables are added
STAR = [("date_dim", "store_sales.ss_sold_date_sk = date_dim.d_date_sk"),
        ("item", "store_sales.ss_item_sk = item.i_item_sk"),
        ("customer", "store_sales.ss_customer_sk = customer.c_customer_sk"),
        ("store", "store_sales.ss_store_sk = store.s_store_sk"),
        ("promotion", "store_sales.ss_promo_sk = promotion.p_promo_sk"),
        ("household_demographics", "store_sales.ss_hdemo_sk = household_demographics.hd_demo_sk"),
        ("customer_demographics", "store_sales.ss_cdemo_sk = customer_demographics.cd_demo_sk"),
        ("customer_address", "store_sales.ss_addr_sk = customer_address.ca_address_sk"),
        ("time_dim", "store_sales.ss_sold_time_sk = time_dim.t_time_sk")]
SNOW = [("customer", "store_sales.ss_customer_sk = customer.c_customer_sk"),
        ("household_demographics", "customer.c_current_hdemo_sk = household_demographics.hd_demo_sk"),
        ("income_band", "household_demographics.hd_income_band_sk = income_band.ib_income_band_sk"),
        ("customer_address", "customer.c_current_addr_sk = customer_address.ca_address_sk"),
        ("customer_demographics", "customer.c_current_cdemo_sk = customer_demographics.cd_demo_sk"),
        ("date_dim", "customer.c_first_sales_date_sk = date_dim.d_date_sk")]
# variant-B predicate column per dimension (numeric: "<= smallest quantile reaching DIM_SEL"; promotion: categorical)
DIM_COL = {"date_dim": "d_moy", "item": "i_current_price", "customer": "c_birth_year", "store": "s_number_employees",
           "promotion": None, "household_demographics": "hd_dep_count", "customer_demographics": "cd_purchase_estimate",
           "customer_address": "ca_gmt_offset", "time_dim": "t_hour", "income_band": "ib_lower_bound"}
PROMO_PRED = "p_channel_dmail = 'Y'"


def main():
    t0 = time.time()
    con = duckdb.connect()
    tables = sorted({"store_sales"} | {t for t, _ in STAR} | {t for t, _ in SNOW})
    for t in tables:
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{DATA}/{t}.parquet')")
    n_fact = con.execute("SELECT count(*) FROM store_sales").fetchone()[0]

    # fixed dimension predicates (variant B) with achieved selectivity
    dim_pred, dim_info = {}, {}
    for t, c in DIM_COL.items():
        if c is None:
            pred = PROMO_PRED
            sel = con.execute(f"SELECT avg(CASE WHEN {pred} THEN 1 ELSE 0 END) FROM {t}").fetchone()[0]
        else:
            # the distinct value whose cumulative selectivity P(col <= v) is closest to DIM_SEL
            # (discrete columns: a plain quantile can overshoot badly, e.g. ca_gmt_offset <= -5 = 0.97)
            cum = con.execute(f"SELECT {c}, sum(count(*)) OVER (ORDER BY {c}) * 1.0 / (SELECT count(*) FROM {t}) "
                              f"FROM {t} WHERE {c} IS NOT NULL GROUP BY {c} ORDER BY {c}").fetchall()
            v = float(min(cum, key=lambda r: abs(float(r[1]) - DIM_SEL))[0])
            lit = f"{v:.4f}" if v != int(v) else f"{int(v)}"
            pred = f"{c} <= {lit}"
            sel = con.execute(f"SELECT avg(CASE WHEN {pred} THEN 1 ELSE 0 END) FROM {t}").fetchone()[0]
        dim_pred[t] = pred
        dim_info[t] = dict(pred=pred, selectivity=float(sel), rows=con.execute(f"SELECT count(*) FROM {t}").fetchone()[0])
        print(f"[dim] {t:24s} {pred:32s} sel {sel:.3f}")

    # root predicate sets on store_sales from the data's quantiles
    qs = {c: [float(x) for x in con.execute(f"SELECT {', '.join(f'quantile_cont({c}, {q})' for q in QUANT)} FROM store_sales").fetchone()]
          for c in ROOT_COLS}
    rng = random.Random(SEED)

    def draw_root():
        cols = rng.sample(ROOT_COLS, rng.choice([1, 2, 3]))
        conds = []
        for c in cols:
            kind = rng.choice(["le", "ge", "between"])
            if kind == "le":
                conds.append(f"{c} <= {rng.choice(qs[c][1:]):.4f}")
            elif kind == "ge":
                conds.append(f"{c} >= {rng.choice(qs[c][:-1]):.4f}")
            else:
                lo, hi = sorted(rng.sample(qs[c], 2))
                conds += [f"{c} >= {lo:.4f}", f"{c} <= {hi:.4f}"]
        return conds

    def queries_for(root_conds, shape):
        order = STAR if shape == "star" else SNOW
        out = {}
        for variant in ("A", "B"):
            for L in range(2, len(order) + 2):
                added = order[:L - 1]
                frm = ["store_sales"] + [t for t, _ in added]
                conds = [j for _, j in added] + list(root_conds)
                if variant == "B":
                    conds += [dim_pred[t] for t, _ in added]
                out[(variant, L)] = f"SELECT COUNT(*) FROM {', '.join(frm)} WHERE {' AND '.join(conds)}"
        return out

    roots, lines = [], {("star", "A"): [], ("star", "B"): [], ("snowflake", "A"): [], ("snowflake", "B"): []}
    n_drawn = 0
    while len(roots) < N_ROOTS:
        n_drawn += 1
        rc = draw_root()
        root_true = con.execute(f"SELECT COUNT(*) FROM store_sales WHERE {' AND '.join(rc)}").fetchone()[0]
        cand = {}
        ok = True
        for shape in ("star", "snowflake"):
            for (variant, L), sql in queries_for(rc, shape).items():
                tr = con.execute(sql).fetchone()[0]
                if tr <= 0:
                    ok = False; break
                cand[(shape, variant, L)] = (sql, int(tr))
            if not ok:
                break
        if not ok:
            print(f"[root] draw {n_drawn}: {' AND '.join(rc)} -> a query has true = 0, redrawn", flush=True)
            continue
        r = len(roots)
        roots.append(dict(id=r, conds=rc, root_true=int(root_true), root_selectivity=root_true / n_fact))
        for (shape, variant, L), (sql, tr) in sorted(cand.items()):
            lines[(shape, variant)].append(f"{sql}||{tr}||@r{r}-L{L}-{shape}{variant}@")
        print(f"[root] {r}: {' AND '.join(rc)}  true {root_true} ({root_true / n_fact:.3%})  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.join(HERE, "queries"), exist_ok=True)
    for (shape, variant), ls in lines.items():
        p = os.path.join(HERE, "queries", f"tpcds_{shape}_{variant}.sql")
        open(p, "w").write("\n".join(ls) + "\n")
        print(f"[write] {p}: {len(ls)} queries")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = "unknown"
    json.dump(dict(data=DATA, seed=SEED, n_roots=N_ROOTS, roots_drawn=n_drawn, quantiles=QUANT, root_cols=ROOT_COLS,
                   root_quantiles=qs, roots=roots, dim_selectivity_target=DIM_SEL, dim_predicates=dim_info,
                   star=STAR, snowflake=SNOW, fact_rows=n_fact, duckdb=duckdb.__version__, flocore_commit=commit,
                   generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=round(time.time() - t0, 1)),
              open(os.path.join(HERE, "queries", "manifest.json"), "w"), indent=1)
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
