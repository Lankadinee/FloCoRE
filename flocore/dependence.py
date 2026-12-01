"""Probability integral transform and the pair dependence gate.

A pair of columns gets a copula iff its within-cluster mutual information, on the
correlation scale r = sqrt(1 - exp(-2 MI)) (= |rho| for a Gaussian pair), is at least
GATE_THRESH on midpoint-PIT rows; otherwise the two columns are independent given the
cluster. NULL rows are dropped pairwise.
"""
from __future__ import annotations

import zlib

import numpy as np

from . import config


def jitter_rng(table, col, seed=config.JITTER_SEED):
    """Deterministic per-(table, column) stream of the randomised PIT."""
    return np.random.default_rng([int(seed), zlib.crc32(f"{table}|{col}".encode())])


def pit_rows(gmarg, cmarg, alpha, vals, cl, rng=None):
    """Per-row conditional PIT under each row's cluster marginal (weight ``alpha``, 1 since
    2026-11-20; the global marginal where the cluster has none): the midpoint of
    [F(x-), F(x)], or with ``rng`` a uniform draw inside it."""
    vals = np.asarray(vals, np.float64); u = np.empty(len(vals))
    w = None if rng is None else rng.random(len(vals))
    for k in np.unique(cl):
        mk = cl == k
        lo, hi = gmarg.cdf(vals[mk], left=True), gmarg.cdf(vals[mk], left=False)
        if cmarg[k] is not None:
            a = alpha[k]
            lo = (1 - a) * lo + a * cmarg[k].cdf(vals[mk], left=True)
            hi = (1 - a) * hi + a * cmarg[k].cdf(vals[mk], left=False)
        u[mk] = 0.5 * (lo + hi) if w is None else lo + w[mk] * (hi - lo)
    return np.clip(u, config.PIT_CLIP, 1 - config.PIT_CLIP)


def conditional_dep(ua, ub, cl, min_n=50):
    """Size-weighted mean within-cluster |Pearson| of two PIT columns (diagnostic)."""
    ok = np.isfinite(ua) & np.isfinite(ub)
    ua, ub, cl = ua[ok], ub[ok], cl[ok]
    num = den = 0.0
    for k in np.unique(cl):
        m = cl == k
        if m.sum() < min_n:
            continue
        a, b = ua[m], ub[m]
        if a.std() < 1e-9 or b.std() < 1e-9:
            continue
        r = np.corrcoef(a, b)[0, 1]
        if np.isfinite(r):
            num += m.sum() * abs(r); den += m.sum()
    return num / den if den else 0.0


def mi_dep(ua, ub, cl, min_n=50):
    """Size-weighted within-cluster MI (G x G histogram, G ~ sqrt(n/5)/2 in [4, 12],
    Miller-Madow corrected), averaged unclipped, then mapped to the correlation scale."""
    ok = np.isfinite(ua) & np.isfinite(ub)
    ua, ub, cl = ua[ok], ub[ok], cl[ok]
    num = den = 0.0
    for k in np.unique(cl):
        m = cl == k
        n = int(m.sum())
        if n < min_n:
            continue
        a, b = ua[m], ub[m]
        if a.std() < 1e-9 or b.std() < 1e-9:
            continue
        G = int(np.clip(round((n / 5) ** 0.5 / 2), 4, 12))
        ia = np.minimum((a * G).astype(int), G - 1); ib = np.minimum((b * G).astype(int), G - 1)
        P = np.bincount(ia * G + ib, minlength=G * G).reshape(G, G) / n
        pa, pb = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
        nz = P > 0
        mi = float((P[nz] * np.log(P[nz] / (pa @ pb)[nz])).sum())
        mi -= (nz.sum() - (pa > 0).sum() - (pb > 0).sum() + 1) / (2 * n)
        num += n * mi; den += n
    return float(np.sqrt(1 - np.exp(-2 * max(num / den, 0.0)))) if den else 0.0


def gate(cols, U, ok, cl):
    """Canonical (a < b) gated pairs in combination order: [(a, b, rho, score)]."""
    import itertools
    out = []
    for a, b in itertools.combinations(cols, 2):
        m = ok[a] & ok[b]
        ua, ub, sc = U[a][m], U[b][m], cl[m]
        rho = conditional_dep(ua, ub, sc)
        score = mi_dep(ua, ub, sc)
        if np.isfinite(score) and score >= config.GATE_THRESH:
            out.append((min(a, b), max(a, b), float(rho), float(score)))
    return out
