"""Generate one cell of the nested-composite-key experiment (FloCoRE/scalability/nested_keys).

Ported from join-cardest-2/scalability/nested_keys/scripts/gen_nested.py (Sep 2026) with two changes:
the manifest records each table's primary key, and every table's ``v2`` DEPENDS on its ``v1``
(``v2 = exp(0.7 v1 + 0.7 N(0,1))``), so the MI gate keeps one pair per clustered table and the
copula net - conditioned on the k-means centroid of the table's join keys, i.e. on key structure -
is in the loop. (The Sep 2026 cells had independent attributes and never trained a copula.)

Schema families, written as data/<cell>/{tables}.parquet + manifest.json:

1. one hierarchy (--n-fk 1): lvl1 .. lvl<w>, level i keyed by the full path a1key..a<i>key, and a
   fact table joining lvl<w> on the full width-w composite key. A chain fact -> lvl<w> -> ... -> lvl1
   carries composite joins of width w, w-1, ..., 1 (depth and key width grow together).
2. several composite FKs (--n-fk N): N independent hierarchies h<h>lvl<i> with their own key spaces
   h<h>a<j>key, and one fact carrying N x w key columns (N composite foreign keys at once).

Knobs: --width, --n-fk, --leaf-keys (per hierarchy), --rows (fact), --encoding global|local
(global: child ids unique across parents, so only |K| of the column-domain product occurs; local:
ids restart inside each parent, so every combination occurs), --skew uniform|zipf_leaf|hier.

    /datadrive500/cardinality-estimation-data/.venv/bin/python gen_nested.py --width 3 --leaf-keys 100000
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N_CATS = 8
DATA_ROOT = HERE / "data"


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return "unknown"


def branching(width: int, leaf_keys: int) -> list[int]:
    """Per-level fan-out whose product is ~leaf_keys (equal split across levels)."""
    b = [max(2, round(leaf_keys ** (1.0 / width)))] * width
    b[-1] = max(2, round(leaf_keys / np.prod(b[:-1]))) if width > 1 else leaf_keys
    return b


def names(width: int, n_fk: int, h: int):
    """(table names, key column names, attribute prefixes) of hierarchy h (1-based)."""
    if n_fk == 1:
        return ([f"lvl{i}" for i in range(1, width + 1)], [f"a{j}key" for j in range(1, width + 1)],
                [f"l{i}_" for i in range(1, width + 1)])
    return ([f"h{h}lvl{i}" for i in range(1, width + 1)], [f"h{h}a{j}key" for j in range(1, width + 1)],
            [f"h{h}l{i}_" for i in range(1, width + 1)])


def attrs(prefix, v1, rng, n):
    """v1 given; v2 depends on v1 (lognormal with log-mean 0.7 v1, Spearman ~ 0.6); c1 uniform categorical."""
    return {f"{prefix}v1": v1,
            f"{prefix}v2": np.exp(0.7 * v1 + 0.7 * rng.normal(0, 1, n)),
            f"{prefix}c1": rng.integers(0, N_CATS, n)}


def build_hierarchy(width, b, encoding, rng, keycols, prefixes):
    """-> ([DataFrame per level], leaf key array (n_leaf x width))."""
    levels, keys = [], np.empty((1, 0), dtype=np.int64)
    parent_v1 = np.zeros(1)
    for i, bi in enumerate(b, start=1):
        n_parent = keys.shape[0]
        keys = np.repeat(keys, bi, axis=0)
        child = (np.tile(np.arange(bi, dtype=np.int64), n_parent) if encoding == "local"
                 else np.arange(n_parent * bi, dtype=np.int64))
        keys = np.column_stack([keys, child])
        n = keys.shape[0]
        v1 = np.repeat(parent_v1, bi) * 0.6 + rng.normal(0, 1, n)        # inherits from the parent level
        df = pd.DataFrame({keycols[j - 1]: keys[:, j - 1] for j in range(1, i + 1)})
        for c, v in attrs(prefixes[i - 1], v1, rng, n).items():
            df[c] = v
        levels.append(df)
        parent_v1 = v1
    return levels, keys


def _hier_weights(keys, zipf_a, rng, decay=0.7):
    """Hierarchical skew: a hot id at one level makes its whole subtree hot; exponent decays with depth."""
    n_leaf, width = keys.shape
    w = np.ones(n_leaf, dtype=np.float64)
    for lvl in range(width):
        _, inv = np.unique(keys[:, lvl], return_inverse=True)
        rank = rng.permutation(inv.max() + 1) + 1
        w *= rank[inv].astype(np.float64) ** (-zipf_a * decay ** lvl)
    return w


def assign_fact_keys(keys, n_rows, skew, zipf_a, rng, cover=False):
    n_leaf = keys.shape[0]
    if cover:                                             # every leaf key at least once, the other rows uniform; row order shuffled
        if skew != "uniform" or n_rows < n_leaf:
            raise SystemExit("--cover needs --skew uniform and rows >= leaf keys")
        return rng.permutation(np.concatenate([np.arange(n_leaf), rng.integers(0, n_leaf, n_rows - n_leaf)]))
    if skew == "uniform":
        return rng.integers(0, n_leaf, n_rows)
    if skew == "zipf_leaf":
        w = np.arange(1, n_leaf + 1, dtype=np.float64) ** (-zipf_a)
        w = w[np.argsort(rng.permutation(n_leaf))]
    elif skew == "hier":
        w = _hier_weights(keys, zipf_a, rng)
    else:
        raise SystemExit(f"unknown skew {skew}")
    return rng.choice(n_leaf, size=n_rows, p=w / w.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=3, choices=range(1, 9), metavar="1-8")
    ap.add_argument("--n-fk", type=int, default=1, choices=range(1, 7), metavar="1-6")
    ap.add_argument("--leaf-keys", type=int, default=100_000, help="per hierarchy")
    ap.add_argument("--rows", type=int, default=2_000_000, help="fact rows")
    ap.add_argument("--encoding", choices=["global", "local"], default="global")
    ap.add_argument("--skew", choices=["uniform", "zipf_leaf", "hier"], default="uniform")
    ap.add_argument("--zipf-a", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cover", action="store_true", help="the fact table references every leaf key at least once (uniform "
                    "draws alone leave 1 - exp(-rows / keys) of them referenced); cell name gets _cover")
    a = ap.parse_args()

    fk = "" if a.n_fk == 1 else f"_fk{a.n_fk}"
    cell = f"w{a.width}{fk}_k{a.leaf_keys:.0e}_{a.encoding}_{a.skew}_n{a.rows:.0e}_s{a.seed}".replace("+0", "") + ("_cover" if a.cover else "")
    out = Path(a.out) if a.out else DATA_ROOT / cell
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"[gen] {out} exists (use --force)")
    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 1024 ** 3
    est_gb = (a.rows * (a.width * a.n_fk + 3) * 8 * 0.6 + a.leaf_keys * a.n_fk * (a.width + 3) * 8 * 0.6) / 1024 ** 3
    print(f"[gen] cell {cell}   est {est_gb:.2f} GB   free {free_gb:.1f} GB", flush=True)
    if free_gb < est_gb * 2 + 2:
        raise SystemExit("[gen] ABORT: not enough free disk")

    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    b = branching(a.width, a.leaf_keys)
    schema, fact_cols, man_tables = {}, {}, {}
    leaf_v1_for_fact = None
    for h in range(1, a.n_fk + 1):
        tables, keycols, prefixes = names(a.width, a.n_fk, h)
        levels, leaf = build_hierarchy(a.width, b, a.encoding, rng, keycols, prefixes)
        idx = assign_fact_keys(leaf, a.rows, a.skew, a.zipf_a, rng, a.cover)
        for j, kc in enumerate(keycols):
            fact_cols[kc] = leaf[idx, j]
        if leaf_v1_for_fact is None:                      # fact attrs follow hierarchy 1's leaf
            leaf_v1_for_fact = levels[-1][f"{prefixes[-1]}v1"].to_numpy()[idx]
        for i, df in enumerate(levels, start=1):
            p = out / f"{tables[i - 1]}.parquet"
            df.to_parquet(p, compression="zstd", index=False)
            schema[tables[i - 1]] = dict(keys=keycols[:i], primary=keycols[:i],
                                         attrs=[c for c in df.columns if not c.endswith("key")])
            man_tables[tables[i - 1]] = dict(rows=len(df), bytes=p.stat().st_size, distinct_key_tuples=len(df))
        print(f"[gen] hierarchy {h}: branching {b} -> {leaf.shape[0]:,} leaf tuples", flush=True)

    fact = pd.DataFrame(fact_cols)
    f_v1 = leaf_v1_for_fact * 0.5 + rng.normal(0, 1, a.rows)        # correlated with the leaf it points at
    for c, v in attrs("f_", f_v1, rng, a.rows).items():
        fact[c] = v
    p = out / "fact.parquet"
    fact.to_parquet(p, compression="zstd", index=False)
    key_cols = list(fact_cols)
    schema["fact"] = dict(keys=key_cols, primary=None, attrs=["f_v1", "f_v2", "f_c1"])
    per_fk = []
    for h in range(1, a.n_fk + 1):
        _, keycols, _ = names(a.width, a.n_fk, h)
        sub = fact[keycols]
        per_fk.append(dict(hierarchy=h, distinct_key_tuples=int(len(sub.drop_duplicates())),
                           column_domain_product=int(np.prod([sub[c].nunique() for c in keycols], dtype=object))))
    man_tables["fact"] = dict(rows=len(fact), bytes=p.stat().st_size, key_columns=len(key_cols),
                              distinct_key_tuples=int(len(fact[key_cols].drop_duplicates())),
                              column_domain_product=int(np.prod([fact[c].nunique() for c in key_cols], dtype=object)),
                              per_fk=per_fk)
    manifest = dict(cell=cell, width=a.width, n_fk=a.n_fk, leaf_keys_target=a.leaf_keys, leaf_keys_actual=int(np.prod(b)),
                    branching=b, rows=a.rows, encoding=a.encoding, skew=a.skew, cover=a.cover, zipf_a=a.zipf_a, seed=a.seed,
                    attr_dependence="v2 = exp(0.7 v1 + 0.7 N(0,1)); level v1 = 0.6 parent v1 + N(0,1); fact v1 = 0.5 leaf v1 + N(0,1)",
                    git_commit=_git_commit(), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    schema=schema, tables=man_tables, seconds=round(time.time() - t0, 1))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    tot = sum(v["bytes"] for v in man_tables.values()) / 1024 ** 2
    print(f"[gen] {cell}: fact {len(fact):,} rows, {len(key_cols)} key columns, "
          f"{man_tables['fact']['distinct_key_tuples']:,} distinct key tuples, {tot:.0f} MB, {manifest['seconds']}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
