"""Synthetic linear join chain for the controlled chain-length sweep.

Tables t1 .. tL form one FK path:  t1 (fact) -> t2 -> t3 -> ... -> tL.
  t_i  has a unique key column  t<i>key  (i >= 2; t1 has no key of its own),
       a foreign key column     t<i+1>key  (i < L) referencing t_{i+1}, NULL with
       probability --dangling (mirrors TPC-DS's ~4.5 % NULL foreign keys, so every
       join drops a few rows), and three attributes
       t<i>_v1  = 0.6 x parent's v1 + N(0,1)   (hierarchically correlated: predicates on
                  different tables interact through the join)
       t<i>_v2  ~ lognormal(0, 1)
       t<i>_c1  ~ uniform{0..7}                  (categorical)
       t<i>_v3  = log(v2) + 0.5 N(0,1)   (--pair only: a within-table dependent pair (v2, v3),
                  Pearson ~0.89 on the log scale, independent of everything across tables; drawn
                  from its own rng stream so every other column equals the cell without --pair)
Key columns end in "key" and attributes carry the table prefix, so the TPC-H-style
parser and the shared per-table builder apply unchanged (schema injection via the
manifest). All keys are single-column: this sweep isolates chain length from
composite-key width (the nested-keys sweep covers width).

    /datadrive500/cardinality-estimation-data/.venv/bin/python gen_chain.py --length 20

Writes data/<cell>/{t1..tL}.parquet + manifest.json (schema, rows, bytes, knobs, seed).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N_CATS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=20)
    ap.add_argument("--fact-rows", type=int, default=2_000_000)
    ap.add_argument("--dim-rows", type=int, default=100_000)
    ap.add_argument("--dangling", type=float, default=0.05, help="NULL-FK fraction per table")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--pair", action="store_true", help="add t<i>_v3 = log(v2) + 0.5 N(0,1) (within-table gated pair); cell suffix _pair")
    ap.add_argument("--out")
    a = ap.parse_args()
    cell = f"chain_L{a.length}_f{a.fact_rows:.0e}_d{a.dim_rows:.0e}_null{a.dangling:g}_s{a.seed}".replace("+0", "") + ("_pair" if a.pair else "")
    out = a.out or os.path.join(HERE, "data", cell)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    schema, tables = {}, {}
    parent_v1 = None                                     # v1 of the parent row of each row
    parent_keys = None
    # build from the far end (tL, no FK) down to the fact t1
    for i in range(a.length, 0, -1):
        n = a.fact_rows if i == 1 else a.dim_rows
        df = pd.DataFrame()
        keys = []
        if i >= 2:
            df[f"t{i}key"] = np.arange(n, dtype=np.int64)
            keys.append(f"t{i}key")
        if i < a.length:
            fk = rng.integers(0, len(parent_keys), n)
            pv1 = parent_v1[fk]
            fkv = pd.array(parent_keys[fk], dtype="Int64")
            null = rng.random(n) < a.dangling
            fkv[null] = pd.NA
            df[f"t{i + 1}key"] = fkv
            keys.append(f"t{i + 1}key")
            v1 = 0.6 * pv1 + rng.normal(0, 1, n)
        else:
            v1 = rng.normal(0, 1, n)
        df[f"t{i}_v1"] = v1
        df[f"t{i}_v2"] = rng.lognormal(0.0, 1.0, n)
        df[f"t{i}_c1"] = rng.integers(0, N_CATS, n)
        attrs = [f"t{i}_v1", f"t{i}_v2", f"t{i}_c1"]
        if a.pair:
            df[f"t{i}_v3"] = np.log(df[f"t{i}_v2"].to_numpy()) + 0.5 * np.random.default_rng([a.seed, 3, i]).normal(0, 1, n)
            attrs.append(f"t{i}_v3")
        p = os.path.join(out, f"t{i}.parquet")
        df.to_parquet(p, compression="zstd", index=False)
        schema[f"t{i}"] = dict(keys=keys, primary=f"t{i}key" if i >= 2 else None, attrs=attrs)
        tables[f"t{i}"] = dict(rows=int(n), bytes=os.path.getsize(p), null_fk=float(null.mean()) if i < a.length else 0.0)
        parent_v1, parent_keys = v1, (df[f"t{i}key"].to_numpy() if i >= 2 else None)
        print(f"[gen] t{i}: {n:,} rows, keys {keys}", flush=True)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = "unknown"
    man = dict(cell=cell, kind="chain", length=a.length, fact_rows=a.fact_rows, dim_rows=a.dim_rows, dangling=a.dangling,
               seed=a.seed, n_cats=N_CATS, v1_parent_weight=0.6,
               pair=(dict(cols=["v2", "v3"], v3="log(v2) + 0.5 N(0,1)", rng="default_rng([seed, 3, i])") if a.pair else None), order=[f"t{i}" for i in range(1, a.length + 1)],
               schema=schema, tables=tables, flocore_commit=commit,
               generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), seconds=round(time.time() - t0, 1))
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(f"[gen] {cell}: {sum(t['bytes'] for t in tables.values()) / 2**20:.0f} MB, {man['seconds']}s -> {out}")


if __name__ == "__main__":
    main()
