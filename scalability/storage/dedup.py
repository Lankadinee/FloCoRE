"""Keys + counts (the IMDB layout) vs one entry per row, on a table dataset.

    python scalability/storage/dedup.py tpcds <data_dir> <ckpt> [workload]

1. Full dedup: distinct (all join keys of a table, cluster) with a count vs the row store
   (every row: all join keys + cluster id), both exactly packed + lzma as checkpoints are.
2. Per query: which join-key columns each table is joined on in the workload, and how
   many distinct (those keys, cluster) tuples they leave.
3. Count tables per single key column: (key, cluster) -> count for every key of every
   table (what a table joined on one key needs instead of its rows).
"""
import collections
import io
import lzma
import sys

import numpy as np
import pandas as pd
import torch

from flocore import checkpoint
from flocore.data import load_dataset

MB = 2 ** 20


def lz(cols):
    buf = io.BytesIO(); torch.save(checkpoint._walk(cols, checkpoint._pack), buf)
    return len(lzma.compress(buf.getvalue(), preset=6)) / MB


def frame(tp, m, t, keys):
    e = m["tables"][t]; df = tp.tables[t]
    d = pd.DataFrame({c: df[c].to_numpy() for c in keys})
    d["__cl"] = np.asarray(e["row_cl"]) if e["per_cluster"] else np.zeros(len(df), np.uint8)
    return d


def counts(d):
    g = d.groupby(list(d.columns), dropna=False, sort=True).size().reset_index(name="__n")
    return g, lz({c: g[c].to_numpy() for c in g.columns})


def main():
    name, data_dir, ckpt = sys.argv[1:4]
    ds = load_dataset(name, data_dir); tp = ds.tp; m = checkpoint.load(ckpt)
    wl = sys.argv[4] if len(sys.argv) > 4 else next(iter(ds.workloads))

    print("## 1. full dedup: distinct (all keys, cluster) + count vs row store")
    tot = np.zeros(4)
    for t in tp.tables:
        keys = list(tp.KEYS[t])
        if not keys:
            continue
        d = frame(tp, m, t, keys)
        rs = d.sort_values(max(keys, key=lambda c: d[c].nunique()), kind="stable")
        row_mb = lz({c: rs[c].to_numpy() for c in rs.columns})
        g, dd_mb = counts(d)
        print(f"  {t:22s} keys {len(keys):2d} rows {len(d):>11,} tuples {len(g):>11,} | row {row_mb:7.2f} MB  counts {dd_mb:7.2f} MB")
        tot += [len(d), len(g), row_mb, dd_mb]
    print(f"  {'TOTAL':22s}          rows {int(tot[0]):>11,} tuples {int(tot[1]):>11,} | row {tot[2]:7.2f} MB  counts {tot[3]:7.2f} MB")

    print(f"\n## 2. join-key columns used per table occurrence ({wl})")
    qs = ds.parse(ds.workloads.get(wl, wl)); hist = collections.Counter(); use = collections.Counter()
    for q in qs:
        for t in q.aliases:
            cols = set()
            for (a, ca, b, cb) in q.edges:
                if a == t: cols |= set(ca if isinstance(ca, tuple) else [ca])
                if b == t: cols |= set(cb if isinstance(cb, tuple) else [cb])
            hist[len(cols)] += 1; use[(t, tuple(sorted(cols)))] += 1
    print(f"  {len(qs)} queries; occurrences by #key columns: {dict(sorted(hist.items()))}")
    for (t, cols), n in use.most_common(12):
        d = frame(tp, m, t, list(cols)); g, dd_mb = counts(d)
        print(f"  {t:16s} {n:4d}x {str(cols):55s} rows {len(d):>11,} -> {len(g):>10,} ({len(d) / len(g):9.1f}x)"
              f" | row {lz({c: d[c].to_numpy() for c in d.columns}):6.2f} MB  counts {dd_mb:6.2f} MB")

    print("\n## 3. count tables per single key column (all keys of all tables)")
    cells = ent = mb = 0
    for t in tp.tables:
        for c in tp.KEYS[t]:
            g, dd_mb = counts(frame(tp, m, t, [c]))
            cells += int(g["__n"].sum()); ent += len(g); mb += dd_mb
    print(f"  {ent:,} entries for {cells:,} key cells, lzma {mb:.2f} MB")


if __name__ == "__main__":
    main()
