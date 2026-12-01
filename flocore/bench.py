"""Workload runner: per-query estimate, q-error and wall-clock latency."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from .data.joingraph import cycle_labels, spanning_tree
from .engine import JoinEngine
from .selector import make_selector


def qerror(est, true, floor=1.0):
    e, t = max(float(est), floor), max(float(true), floor)
    return max(e / t, t / e)


def is_cyclic(q):
    tree = spanning_tree(q.aliases, q.edges)
    return bool(cycle_labels(tree, [e for e in q.edges if e not in tree])[0])


def run(model, ds, queries, device=None, warmup=3, reps=1):
    """-> dict(est, true, qerr, ms) arrays, one entry per query (latency per call,
    selectivity + copula decode + join, device synchronised). With reps > 1 the workload
    is run reps times and ms is the per-query median (the EXP-046 protocol); the first
    pass also pays each table's one-time key-column upload."""
    t0 = time.perf_counter()
    sel = make_selector(model, ds, device or ("cuda" if torch.cuda.is_available() else "cpu"))
    setup_s = time.perf_counter() - t0                      # copula construction (incl. graph capture)
    eng = JoinEngine(device)
    cuda = eng.dev.type == "cuda"
    for q in queries[:warmup]:                              # kernels, resident key columns
        eng.estimate(q, sel)
    sel.n_views = 0
    passes = []
    for _ in range(reps):
        ests, ms = [], []
        for q in queries:
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ests.append(eng.estimate(q, sel))
            if cuda:
                torch.cuda.synchronize()
            ms.append((time.perf_counter() - t0) * 1000.0)
        passes.append(ms)
    ms = np.median(np.array(passes), 0)
    trues = np.array([q.true for q in queries], np.float64)
    ests = np.array(ests, np.float64)
    r = dict(est=ests, true=trues, qerr=np.array([qerror(e, t) for e, t in zip(ests, trues)]), ms=ms)
    r["n_views"] = np.array([getattr(sel, "n_views", 0) // max(reps, 1)], np.int64)   # pair decodes per pass
    r["setup_s"] = np.array([setup_s])
    return r


def summary(r):
    keep = r["true"] > 0
    q, t = r["qerr"][keep], r["ms"][keep]
    p = lambda x, k: float(np.percentile(x, k))
    return dict(n=int(keep.sum()), p50=p(q, 50), p90=p(q, 90), p95=p(q, 95), p99=p(q, 99), max=float(q.max()),
                ms_mean=float(t.mean()), ms_p50=p(t, 50), ms_p95=p(t, 95), ms_p99=p(t, 99), ms_max=float(t.max()))


def save(r, s, path, **meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path + ".npz", **r)
    json.dump(dict(summary=s, **meta), open(path + ".json", "w"), indent=1)
