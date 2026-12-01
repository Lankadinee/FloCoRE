"""Does key sampling preserve per-key skew? A worked example with the engine's own sampler (flocore.sample).

    .venv/bin/python ablation/keyskew_demo.py

One fact-table cluster of 10,000 rows: key 7 has 3,000 rows, key 9 has 2,000, and 500 tail keys have 10 rows each.
The sampler keeps k of the cluster's rows uniformly and gives every kept row the weight n / k (Horvitz-Thompson), so
the estimated number of rows of key x is (kept rows of x) * n / k. The cluster total is exact by construction; a single
key's count is only right on average. A heavy-key singleton (a cluster holding one key) is exact, because all its kept
rows are that key.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flocore.sample import _keep_uniform, _target  # noqa: E402


def cluster():
    keys = np.concatenate([np.full(3000, 7), np.full(2000, 9), np.repeat(np.arange(100, 600), 10)])
    return keys, {7: 3000, 9: 2000, **{k: 10 for k in range(100, 600)}}


def sample(keys, frac, min_rows, seed):
    cl = np.zeros(len(keys), dtype=np.int64)
    sizes = np.bincount(cl)
    k = _target(sizes, frac, None, min_rows)
    keep = _keep_uniform(cl, sizes, k, np.random.default_rng(seed))
    w = sizes[0] / keep.sum()
    est = {int(x): c * w for x, c in zip(*np.unique(keys[keep], return_counts=True))}
    return int(keep.sum()), w, est


def main():
    keys, true = cluster()
    tail = list(range(100, 600))
    print(f"cluster: {len(keys):,} rows; key 7: 3,000; key 9: 2,000; 500 tail keys x 10 rows\n")
    print("| floor | fraction | rows kept | weight | key 7 est. | key 9 est. | tail keys kept | a kept tail key est. | tail keys estimated 0 | cluster total est. |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for min_rows, frac in ((1000, 0.01), (1, 0.10), (1, 0.01), (1, 0.001)):
        n, w, est = sample(keys, frac, min_rows, seed=0)
        kept_tail = [k for k in tail if k in est]
        print(f"| {min_rows} | {frac:.1%} | {n:,} | {w:g} | {est.get(7, 0):,.0f} | {est.get(9, 0):,.0f} | {len(kept_tail)} of 500 | "
              f"{est[kept_tail[0]]:,.0f} (true 10) | {500 - len(kept_tail)} | {sum(est.values()):,.0f} |" if kept_tail else
              f"| {min_rows} | {frac:.1%} | {n:,} | {w:g} | {est.get(7, 0):,.0f} | {est.get(9, 0):,.0f} | 0 of 500 | - | 500 | {sum(est.values()):,.0f} |")
    print("\nkey 7 estimate over 10 sample seeds, floor 1, fraction 1 % (true 3,000):")
    print("  " + ", ".join(f"{sample(keys, 0.01, 1, s)[2].get(7, 0):,.0f}" for s in range(10)))
    print("\nheavy-key singleton (a cluster holding only key 7, 3,000 rows), floor 1, fraction 1 %:")
    k7 = np.full(3000, 7)
    n, w, est = sample(k7, 0.01, 1, 0)
    print(f"  {n} rows kept, weight {w:g}, key 7 estimated {est[7]:,.0f} (true 3,000): exact")


if __name__ == "__main__":
    main()
