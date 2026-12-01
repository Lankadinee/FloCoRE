"""Drift-dial check (report-only): weaken (or strengthen) one pair's dependence, re-position
the dial from fresh PIT rows, and compare single-table range estimates at the stale endpoint
(t = 1), the dialled t and independence (t = 0).

Drift: inside every cluster a fraction f of the rows has column b permuted among
themselves, so each cluster's marginals are unchanged and only the dependence weakens.

Fresh rows enter as jittered PIT (a uniform draw inside each tied value's interval), the
convention the copula was trained on; midpoint PIT overstates rank correlation on columns
with few distinct values and the dial then cannot see mild weakening. The dial's reference
is the checkpoint's build-time ``dial_rho0`` (the training rows' per-cluster rank
correlation); the sampled reference of 200k undrifted rows is reported next to it.

    .venv/bin/python scripts/dial_check.py --dataset tpch_skew --ckpt runs/models/tpch_skew_s1234.pt \
        --table lineitem --pair l_extendedprice l_quantity
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flocore import checkpoint                                       # noqa: E402
from flocore.bench import qerror                                     # noqa: E402
from flocore.copula.dial import DialTracker                          # noqa: E402
from flocore.data import load_dataset                                # noqa: E402
from flocore.dependence import pit_rows                              # noqa: E402
from flocore.selector import make_selector                           # noqa: E402


def drift(b, cl, f, rng, a=None):
    """Weaken: a fraction f of each cluster's rows has b permuted among themselves (those
    rows become independent given the cluster). Strengthen (a given): the picked rows'
    b values are re-assigned in the order of a (comonotone among them). Both keep every
    cluster's marginals."""
    b = b.copy()
    for k in np.unique(cl):
        idx = np.flatnonzero(cl == k)
        pick = idx[rng.random(len(idx)) < f]
        if a is None:
            b[pick] = b[rng.permutation(pick)]
        else:
            b[pick[np.argsort(a[pick], kind="stable")]] = np.sort(b[pick])
    return b


def queries(a, b, n, rng):
    qa, qb = np.quantile(a, np.linspace(0, 1, 1001)), np.quantile(b, np.linspace(0, 1, 1001))
    out = []
    for _ in range(n):
        box = []
        for q in (qa, qb):
            w = rng.uniform(0.05, 0.5); s = rng.uniform(0, 1 - w)
            box.append((float(q[int(s * 1000)]), float(q[int((s + w) * 1000)])))
        out.append(box)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset"); ap.add_argument("--ckpt"); ap.add_argument("--table")
    ap.add_argument("--pair", nargs=2); ap.add_argument("--fracs", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--n-queries", type=int, default=300); ap.add_argument("--fresh-rows", type=int, default=200_000)
    ap.add_argument("--drift", default="weaken", choices=["weaken", "strengthen"])
    ap.add_argument("--out")
    a = ap.parse_args()
    ds = load_dataset(a.dataset); model = checkpoint.load(a.ckpt)
    sel = make_selector(model, ds); e = model["tables"][a.table]
    if e.get("dial_rho0") is None:
        raise SystemExit("checkpoint has no dial_rho0 (built by FloCoRE v1 before EXP-073): rebuild it")
    ca, cb = a.pair; key = tuple(a.pair) if tuple(a.pair) in e["pairs"] else tuple(a.pair[::-1])
    pid = e["pairs"].index(key)
    cl = np.asarray(e["row_cl"]); cnt = np.bincount(cl, minlength=e["K"]).astype(np.float64)
    df = ds.tp.tables[a.table]
    A, B0 = df[ca].to_numpy(np.float64), df[cb].to_numpy(np.float64)
    tracker = DialTracker(sel.cops[a.table], len(e["pairs"]), cnt, rho0=e["dial_rho0"], ema=1.0)   # no EMA: one observation = the position
    sel.dials[a.table] = tracker
    rng = np.random.default_rng(0); boxes = queries(A, B0, a.n_queries, rng)

    def pit(B, idx, seed):
        X = np.stack([A if key[0] == ca else B, A if key[1] == ca else B], 1)[idx]
        U = np.stack([pit_rows(e["gmarg"][c], e["cmarg"][c], e["alpha"], X[:, i], cl[idx], rng=np.random.default_rng((seed, i)))
                      for i, c in enumerate(key)], 1)
        return U, X

    ref = np.random.default_rng(4).choice(len(A), a.fresh_rows, replace=False)     # undrifted rows: the sampled reference
    U0, X0 = pit(B0, ref, 5)
    rho0_sample = tracker._rho(tracker._rho_K(U0, cl[ref], X0))
    rho0_stored = tracker._rho(tracker.rho0_K[pid])
    print(json.dumps(dict(rho0_stored=rho0_stored, rho0_sample=rho0_sample)), flush=True)
    rows = []
    for f in a.fracs:
        B = drift(B0, cl, f, np.random.default_rng(1), A if a.drift == "strengthen" else None)
        fresh = np.random.default_rng(2).choice(len(A), a.fresh_rows, replace=False)
        U, X = pit(B, fresh, 3)
        t_dial = sel.observe(a.table, pid, U, cl[fresh], X)
        truth = np.array([((A >= la) & (A <= ha) & (B >= lb) & (B <= hb)).sum() for (la, ha), (lb, hb) in boxes], np.float64)
        res = dict(frac=f, rho_fresh=tracker.rho(pid), t_dial=t_dial)
        for name, t in (("stale_t1", 1.0), ("dialled", t_dial), ("indep_t0", 0.0)):
            tracker.t[pid] = t
            est = np.array([cnt @ sel.cluster_sel(a.table, {ca: [(">=", la), ("<=", ha)], cb: [(">=", lb), ("<=", hb)]})
                            for (la, ha), (lb, hb) in boxes])
            q = np.array([qerror(x, y) for x, y in zip(est, truth)])[truth > 0]
            res[name] = {k: float(np.percentile(q, p)) for k, p in (("p50", 50), ("p95", 95), ("p99", 99))} | {"max": float(q.max())}
        tracker.t[pid] = t_dial
        rows.append(res)
        print(json.dumps(res), flush=True)
    if a.out:
        json.dump(dict(dataset=a.dataset, ckpt=a.ckpt, table=a.table, pair=list(key), drift=a.drift,
                       rho0_stored=rho0_stored, rho0_sample=rho0_sample, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
