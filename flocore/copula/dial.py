"""Drift dial of the flow copula: a one-parameter mixture family through the trained
copula C (t = 1), with exact margins at every t, re-positioned from fresh rows without
retraining by inverting the pair's Spearman curve rho_S(t) = 12 int int C_t - 3.

    C_t = (1 - t) uv + t C            (t <= 1)
    C_t = (2 - t) C + (t - 1) F       (t  > 1),  F = M or W (Frechet bound, sign of C)

A mixture of copulas is a copula. rho_S(C_t) is exactly linear in t, so two evaluations
fix the curve and t = rho_fresh / rho_build. A drift that makes a fraction f of rows
independent of each other given the cluster IS the mixture (1 - f) C + f uv, which this
family represents exactly; t > 1 covers dependence that strengthens past the trained
endpoint (EXP-049, EXP-073).

Calibration: the build stores, per gated pair, the per-cluster rank correlation of the
training rows (``dial_rho0``, ``reference_rho``), so the dial reads the CHANGE of
dependence and the model's own fit error at t = 1 is not read as drift: undrifted fresh
rows give t = 1 (EXP-073 R-nodrift).
"""
from __future__ import annotations

import numpy as np
import torch

from .. import config


@torch.no_grad()
def spearman_K(cop, pid, t, n=41):
    """Per-cluster Spearman rho (K,) of pair pid at dial position t (midpoint rule on an
    n x n grid of C_t)."""
    view = cop.view(pid, t)
    g = torch.linspace(0, 1, n, device=cop.dev)
    uu, vv = torch.meshgrid(g, g, indexing="ij")
    X = uu.numel()
    unit = torch.arange(cop.K, device=cop.dev).repeat_interleave(X)
    U = torch.stack([uu.reshape(-1).repeat(cop.K), vv.reshape(-1).repeat(cop.K)], 1).cpu().numpy()
    C = torch.as_tensor(view.cdf_lookup_multi(U, unit.cpu().numpy())).reshape(cop.K, n, n)
    cm = 0.25 * (C[:, 1:, 1:] + C[:, :-1, 1:] + C[:, 1:, :-1] + C[:, :-1, :-1])
    return (12 * cm.mean((1, 2)) - 3).double().numpy()


def spearman(cop, pid, t, weights, n=41):
    """Cluster-weighted Spearman rho of pair pid at dial position t."""
    w = np.asarray(weights, np.float64)
    return float((w * spearman_K(cop, pid, t, n)).sum() / max(w.sum(), 1e-12))


def reference_rho(U, cl, K, X=None, min_rows=50):
    """Per-cluster rank correlation (Pearson on jittered PIT) of one pair: U (n, 2) PIT rows
    with cluster ids cl -> (K,) with NaN where the cluster has fewer than ``min_rows`` rows
    or a raw column (X, the values behind U) is constant: no dependence to measure, and
    the jitter would hide that. Rows with a NaN PIT (NULLs) are dropped. This is the
    dial's statistic on both sides: stored per pair at build as ``dial_rho0`` and
    re-computed from fresh rows by ``DialTracker.observe``."""
    U = np.asarray(U, np.float64); cl = np.asarray(cl); X = U if X is None else np.asarray(X, np.float64)
    ok = np.isfinite(U).all(1)
    U, cl, X = U[ok], cl[ok], X[ok]
    out = np.full(int(K), np.nan)
    for k in np.unique(cl):
        mk = cl == k
        if mk.sum() < min_rows or X[mk, 0].std() < 1e-9 or X[mk, 1].std() < 1e-9:
            continue
        out[k] = float(np.corrcoef(U[mk, 0], U[mk, 1])[0, 1])
    return out


class DialTracker:
    """Per-pair dial positions of one table (``t[pid]``, 1.0 = trained endpoint), re-solved
    from fresh PIT rows.

    Observed and modelled dependence are the same functional: the weighted mean of
    within-cluster rank correlations over the clusters where both columns vary in the
    fresh rows (a cluster with a constant column carries no dependence, and the model
    is independent there). ``rho0``: the checkpoint's build-time reference, (n_pairs, K)
    (``dial_rho0``); without it the tracker is uncalibrated until ``calibrate`` is called
    per pair with undrifted rows (then the dial reads fit error as drift)."""

    def __init__(self, cop, n_pairs, weights, rho0=None, ema=config.DIAL_EMA, n_grid=config.DIAL_GRID, min_rows=50):
        self.cop, self.ema, self.min_rows = cop, ema, min_rows
        self.w = np.asarray(weights, np.float64)
        self.ts = np.linspace(0.0, 2.0, 2 * n_grid - 1)
        self.curve_K = {}
        for p in range(n_pairs):                            # linear in t: two evaluations fix the curve
            r1 = spearman_K(cop, p, 1.0); r2 = spearman_K(cop, p, 2.0)
            self.curve_K[p] = np.where(self.ts[:, None] <= 1, self.ts[:, None] * r1,
                                       (2 - self.ts[:, None]) * r1 + (self.ts[:, None] - 1) * r2)
        self.i1 = int(np.argmin(np.abs(self.ts - 1.0)))     # index of the trained endpoint
        self.rho_K = {p: np.full(cop.K, np.nan) for p in range(n_pairs)}
        self.rho0_K = {p: np.full(cop.K, np.nan) for p in range(n_pairs)}   # build-time data rho
        if rho0 is not None:
            rho0 = np.asarray(rho0, np.float64)
            assert rho0.shape == (n_pairs, cop.K), (rho0.shape, n_pairs, cop.K)
            self.rho0_K = {p: rho0[p].copy() for p in range(n_pairs)}
        self.t = {p: 1.0 for p in range(n_pairs)}

    def curve(self, pid, mask=None):
        m = np.ones(len(self.w), bool) if mask is None else mask
        return self.curve_K[pid][:, m] @ self.w[m] / max(self.w[m].sum(), 1e-12)

    def rho(self, pid):
        return self._rho(self.rho_K[pid])

    def t_for(self, pid, rho, mask=None):
        """Dial position whose modelled rho equals ``rho``. With a build-time reference the
        target is the model's own endpoint rho scaled by the observed change,
        rho(t=1) * rho_fresh / rho_build, so the model's fit error at t = 1 is not read as
        drift and undrifted data gives t = 1 exactly."""
        c = self.curve(pid, mask)
        rho0 = self._rho(self.rho0_K[pid], mask)
        if np.isfinite(rho0) and abs(rho0) > 0.02:      # weaker pairs: the ratio is noise
            rho = c[self.i1] * rho / rho0
        s = 1.0 if c[self.i1] >= c[0] else -1.0             # negative dependence: rho falls with t
        rs = np.maximum.accumulate(s * c)                   # monotone in t
        tgt = float(np.clip(s * rho, rs[0], rs[-1]))
        return float(np.interp(tgt, rs, self.ts))

    def _rho(self, r, mask=None):
        m = np.isfinite(r) if mask is None else (mask & np.isfinite(r))
        return float(r[m] @ self.w[m] / max(self.w[m].sum(), 1e-12)) if m.any() else float("nan")

    def _rho_K(self, U, cl, X):
        return reference_rho(U, cl, self.cop.K, X, self.min_rows)

    def calibrate(self, pid, U, cl, X=None):
        """Build-time (undrifted) PIT rows of pair pid -> per-cluster reference rho."""
        self.rho0_K[pid] = self._rho_K(U, cl, X)

    def observe(self, pid, U, cl, X=None):
        """Fresh PIT pairs U (n, 2) of pair pid with their clusters cl (X: the raw values,
        for the constant-column mask) -> per-cluster EMA rank correlation -> new t. U must
        be jittered PIT (``pit_rows(..., rng=...)``), the training convention; the model's
        curve is the rank correlation of that continuous copula, which is weaker than the
        midpoint-PIT one on columns with few distinct values."""
        x = self._rho_K(U, cl, X); r = self.rho_K[pid]
        new = np.isfinite(x)
        r[new] = np.where(np.isnan(r[new]), x[new], (1 - self.ema) * r[new] + self.ema * x[new])
        m = np.isfinite(r)
        if m.any():
            self.t[pid] = self.t_for(pid, self.rho(pid), m)
        return self.t[pid]
