"""Copula-level fit of an arm: the pair copula against the rows themselves, with marginals, clusters and
the join taken out of the comparison.

    .venv/bin/python ablation/copula_fit.py --arm ref --dataset tpch_skew
    .venv/bin/python ablation/copula_fit.py --arm m8 gauss copula_off --dataset tpch_skew

End-to-end q-error mixes every component, and a flow setting can move a pair copula without moving a
workload percentile. Here each gated pair of the reference is evaluated in its own copula space:

* evaluation rows: rows of the table that were NOT in the copula's training sample when the table has
  more than TRAIN_ROWS rows (held out), otherwise all rows (in sample, flagged). At most ``--max-rows``.
* their randomised PIT under the model's own cluster marginals (``dependence.pit_rows`` with a jitter
  stream different from the training one), binned per (pair, cluster) on a G x G grid;
* ``L1``: mean |C_model - C_empirical| over a 33 x 33 grid, row-weighted over clusters, x 1e3; next to it
  the sampling floor ``l1_floor`` = E|C_empirical - C| of n rows if the model were exact
  (sqrt(2 / pi) sqrt(C (1 - C) / n), same weighting): an L1 at the floor cannot be improved measurably;
* box q-error: ``--boxes`` random grid-aligned rectangles per (pair, cluster) with sides in [0.1, 0.5],
  true count = rows inside, estimate = n_cluster x C-volume, both floored at 1 row (decisions/0001),
  boxes with true >= 1.

Only clusters with at least ``--min-rows`` evaluation rows and two non-constant columns are scored. The
boxes and the evaluation rows depend on the data and a fixed seed only, so arms that share the reference's
clusters and marginals (flow, read-out and dependence arms) are scored on identical boxes (``pit_sha``
in the output must match) and compare box by box. Table-kind models only.

-> runs/<arm>/copula_fit/<dataset>_s<seed>.json (per pair) and .npz (per box)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
RUNS = os.environ.get("ABL_RUNS", os.path.join(HERE, "runs"))

import patches  # noqa: E402
from arms import ARMS, REF_SEED, build_arm  # noqa: E402

G = 256            # grid of the empirical copula (box edges lie on it)
EVAL_SEED = 7      # evaluation rows and boxes
JITTER = 99        # randomised-PIT stream of the evaluation rows (the training one is config.JITTER_SEED)


def eval_rows(n, train_rows, max_rows):
    """(row indices, held_out flag): the complement of the training sample when there is one."""
    if n > train_rows:
        tr = np.random.default_rng(0).choice(n, train_rows, replace=False)       # = copula.train.training_pit
        mask = np.ones(n, bool); mask[tr] = False
        idx, held = np.flatnonzero(mask), True
    else:
        idx, held = np.arange(n), False
    if len(idx) > max_rows:
        idx = np.sort(np.random.default_rng(EVAL_SEED).choice(idx, max_rows, replace=False))
    return idx, held


def boxes(n_box, rng):
    """(n_box, 4) int grid edges (u_lo, u_hi, v_lo, v_hi), sides in [0.1, 0.5]."""
    out = np.empty((n_box, 4), np.int64)
    for j in (0, 2):
        w = rng.integers(int(0.1 * G), int(0.5 * G) + 1, n_box)
        lo = (rng.random(n_box) * (G - w + 1)).astype(np.int64)
        out[:, j], out[:, j + 1] = lo, lo + w
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", nargs="+", required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=REF_SEED); ap.add_argument("--boxes", type=int, default=200)
    ap.add_argument("--min-rows", type=int, default=5000); ap.add_argument("--max-rows", type=int, default=2_000_000)
    ap.add_argument("--device"); ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if len(a.arm) > 1:                                  # one process per arm: config overrides do not leak
        import subprocess
        for arm in a.arm:
            subprocess.run([sys.executable, os.path.abspath(__file__), "--arm", arm, "--dataset", a.dataset, "--seed", str(a.seed),
                            "--boxes", str(a.boxes), "--min-rows", str(a.min_rows), "--max-rows", str(a.max_rows)] + (["--redo"] if a.redo else []))
        return
    arm = ARMS[a.arm[0]]; barm = build_arm(arm)
    out = os.path.join(RUNS, arm.name, "copula_fit", f"{a.dataset}_s{a.seed}")
    if os.path.exists(out + ".json") and not a.redo:
        print(f"[copula_fit] {arm.name} {a.dataset}: exists, kept"); return
    patches.apply_config(barm.set, barm.flow)
    if barm.patch:
        patches.BUILD[barm.patch]()
    if arm is not barm:
        patches.apply_config(arm.set, arm.flow)
    import torch
    from flocore import checkpoint, config
    from flocore.data import load_dataset
    from flocore.dependence import pit_rows
    from flocore.selector import make_selector
    ckpt = os.path.join(RUNS, barm.name, "models", f"{a.dataset}_s{a.seed}.pt")
    base = checkpoint.load(ckpt)
    if base.get("kind") != "table":
        raise SystemExit("copula_fit covers table-kind models")
    refm = checkpoint.load(os.path.join(RUNS, "ref", "models", f"{a.dataset}_s{a.seed}.pt")) if barm.name != "ref" else base
    ds = load_dataset(a.dataset)
    model = base
    pre, post = patches.INFER[arm.infer or "none"]
    args = {k: v for k, v in arm.infer_args.items() if k != "keysample"}
    if pre is not None:
        model = pre(model, ds, **args)
    sel = make_selector(model, ds, a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if post is not None:
        post(sel, model, ds, **(args if pre is None else {}))

    views = {}

    def C(t, pair, U, cl):                              # the arm's copula of a reference pair; absent pair = independence
        e = model["tables"][t]
        if t not in sel.cops or pair not in e["pairs"]:
            return U[:, 0] * U[:, 1]
        if (t, pair) not in views:                      # one decode per pair (all clusters at once), as a query does
            views.clear()
            p = e["pairs"].index(pair)
            views[(t, pair)] = sel.cops[t].view(p, sel.dials[t].t[p])
        return views[(t, pair)].cdf_lookup_multi(np.clip(U, 1e-6, 1 - 1e-6), cl)

    edges = np.arange(G + 1) / G
    gi = np.arange(0, G + 1, 8)                         # 33 x 33 grid for L1
    rec, box_rows, sha = [], [], hashlib.sha256()
    t0 = time.time()
    for ti, (t, e_ref) in enumerate(refm["tables"].items()):
        e = base["tables"][t]
        if not e_ref.get("pairs") or not e.get("per_cluster"):
            continue
        df = ds.tp.tables[t]
        idx, held = eval_rows(len(df), config.TRAIN_ROWS, a.max_rows)
        cl = np.asarray(e["row_cl"]).astype(np.int64)[idx]
        cols = sorted({c for p in e_ref["pairs"] for c in p})
        U, X = {}, {}
        for c in cols:
            v = df[c].to_numpy()[idx].astype(np.float64)
            ok = np.isfinite(v)
            u = np.full(len(v), np.nan)
            u[ok] = pit_rows(e["gmarg"][c], e["cmarg"][c], e["alpha"], v[ok], cl[ok],
                             rng=np.random.default_rng([JITTER, zlib.crc32(f"{t}|{c}".encode())]))
            U[c], X[c] = u, v
            sha.update(np.ascontiguousarray(u).tobytes())
        order = np.argsort(cl, kind="stable"); cls, starts = np.unique(cl[order], return_index=True)
        ends = np.append(starts[1:], len(order))
        for pi, pair in enumerate(e_ref["pairs"]):
            ca, cb = pair
            rng = np.random.default_rng([EVAL_SEED, zlib.crc32(f"{t}|{ca}|{cb}".encode())])
            l1_num = l1_den = fl_num = 0.0; nk = 0; rows_scored = 0; pr = []
            for k, s0, s1 in zip(cls, starts, ends):
                r = order[s0:s1]
                ua, ub = U[ca][r], U[cb][r]
                ok = np.isfinite(ua) & np.isfinite(ub)
                if ok.sum() < a.min_rows or np.nanstd(X[ca][r][ok]) < 1e-9 or np.nanstd(X[cb][r][ok]) < 1e-9:
                    continue
                ua, ub = ua[ok], ub[ok]; n = len(ua)
                H = np.histogram2d(ua, ub, bins=[edges, edges])[0]
                cum = np.zeros((G + 1, G + 1)); cum[1:, 1:] = H.cumsum(0).cumsum(1)          # rows with u <= edge_i, v <= edge_j
                gu, gv = np.meshgrid(edges[gi], edges[gi], indexing="ij")
                Cm = C(t, pair, np.stack([gu.ravel(), gv.ravel()], 1), np.full(gu.size, k)).reshape(gu.shape)
                Ce = cum[np.ix_(gi, gi)] / n
                l1_num += n * float(np.abs(Cm - Ce).mean()); l1_den += n
                fl_num += n * float(np.sqrt(2 / np.pi) * np.sqrt(Ce * (1 - Ce) / n).mean())    # E|C_emp - C| if the model were exact
                bx = boxes(a.boxes, rng)
                true = cum[bx[:, 1], bx[:, 3]] - cum[bx[:, 0], bx[:, 3]] - cum[bx[:, 1], bx[:, 2]] + cum[bx[:, 0], bx[:, 2]]
                corner = lambda i, j: C(t, pair, np.stack([edges[bx[:, i]], edges[bx[:, j]]], 1), np.full(a.boxes, k))
                est = n * np.clip(corner(1, 3) - corner(0, 3) - corner(1, 2) + corner(0, 2), 0.0, None)
                rho = float(np.corrcoef(ua, ub)[0, 1])
                pr.append(np.column_stack([np.full(a.boxes, ti), np.full(a.boxes, pi), np.full(a.boxes, k), np.full(a.boxes, n),
                                           np.full(a.boxes, rho), true, est]))
                nk += 1; rows_scored += n
            if not nk:
                continue
            br = np.concatenate(pr); box_rows.append(br)
            m = br[:, 5] >= 1
            q = np.maximum(np.maximum(br[m, 6], 1) / np.maximum(br[m, 5], 1), np.maximum(br[m, 5], 1) / np.maximum(br[m, 6], 1))
            w = br[:, 3]
            rec.append(dict(table=t, pair=list(pair), held_out=bool(held), clusters=nk, rows=int(rows_scored), boxes=int(m.sum()),
                            rho_s=float((br[:, 4] * w).sum() / w.sum()), abs_rho_s=float((np.abs(br[:, 4]) * w).sum() / w.sum()),
                            l1_e3=1e3 * l1_num / l1_den, l1_floor_e3=1e3 * fl_num / l1_den,
                            q_p50=float(np.percentile(q, 50)), q_p95=float(np.percentile(q, 95)),
                            q_p99=float(np.percentile(q, 99)), q_max=float(q.max()), mlq=float(np.log(q).mean())))
            print(f"[copula_fit] {arm.name} {a.dataset} {t} {ca} x {cb}: clusters {nk} rows {rows_scored:,} |rho| {rec[-1]['abs_rho_s']:.2f} "
                  f"L1e3 {rec[-1]['l1_e3']:.3f} q p50 {rec[-1]['q_p50']:.3f} p95 {rec[-1]['q_p95']:.3f} p99 {rec[-1]['q_p99']:.3f}", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    B = np.concatenate(box_rows) if box_rows else np.zeros((0, 7))
    np.savez(out + ".npz", table=B[:, 0], pair=B[:, 1], cluster=B[:, 2], n=B[:, 3], rho=B[:, 4], true=B[:, 5], est=B[:, 6])
    json.dump(dict(arm=arm.name, base=barm.name, dataset=a.dataset, seed=a.seed, boxes=a.boxes, min_rows=a.min_rows, max_rows=a.max_rows,
                   tables=list(refm["tables"]),
                   grid=G, pit_sha=sha.hexdigest()[:16], seconds=round(time.time() - t0, 1), pairs=rec), open(out + ".json", "w"), indent=1)
    print(f"[copula_fit] wrote {out}.json ({len(rec)} pairs, {len(B):,} boxes, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
