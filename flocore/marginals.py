"""1-D marginals: exact atoms + the empirical quantile function of the continuous residual.

For one attribute (one table, one cluster) the CDF is

    F(t) = sum_{atoms a <= t} P(X = a) + cont_mass * Fc(t),

atoms = values with frequency >= ATOM_THRESH (categoricals: every value), Fc = linear
interpolation of the residual's quantile function at KNOTS tail-dense levels (12
geometric levels per tail down to 1e-6). A support of at most MAX_ATOMS distinct values
is stored exactly, every value an atom, whatever its frequencies: small integer domains
(type codes, counts, ratings) are discrete, and an equality on a value that only the
residual carried had no mass at all (P(X < x) = P(X <= x) off the atoms; 2026-11-08,
STATS posthistorytypeid = 12). ``cdf(x, left=True)`` is P(X < x) (inclusive
lower bound), ``left=False`` is P(X <= x).

:class:`ClusterCDF` evaluates the CDF of all K per-cluster marginals of a column at one
value in a few vectorised numpy passes; it is what the selectors call per query.
"""
from __future__ import annotations

import numpy as np

from . import config

EPSILON = config.EPSILON


def tail_levels(J: int) -> np.ndarray:
    """Quantile levels dense in both tails: 3J/16 per tail geometric from 1e-6 to 0.05,
    the rest even in [0.05, 0.95]; 0 and 1 included (J=64 -> 12 + 38 + 12 + 2)."""
    k = round(3 * J / 16)
    tail = np.geomspace(1e-6, 0.05, k)
    return np.concatenate([[0.0], tail, np.linspace(0.05, 0.95, J - 2 * k)[1:-1], 1 - tail[::-1], [1.0]])


LEVELS = tail_levels(config.KNOTS)


def _interp_at(x, j, x0, x1, J, lv):
    jc = np.clip(j, 1, J - 1)
    dx = x1 - x0
    t = np.clip(np.where(dx > 0, (x - x0) / np.where(dx > 0, dx, 1.0), 1.0), 0.0, 1.0)
    u0 = lv[jc - 1]
    return np.clip(u0 + t * (lv[jc] - u0), 0.0, 1.0)


def interp_knots(x: np.ndarray, qxn: np.ndarray, lv: np.ndarray) -> np.ndarray:
    """Fc of one marginal at normalised x."""
    J = qxn.size
    j = np.searchsorted(qxn, x, side="right")
    jc = np.clip(j, 1, J - 1)
    return _interp_at(x, j, qxn[jc - 1], qxn[jc], J, lv)


def interp_rows(x: np.ndarray, Q: np.ndarray, lv: np.ndarray) -> np.ndarray:
    """Row-wise :func:`interp_knots`: x (n,), Q (n, J) -> (n,)."""
    n, J = Q.shape
    j = (Q <= x[:, None]).sum(axis=1)
    r = np.arange(n)
    return _interp_at(x, j, Q[r, np.clip(j, 1, J - 1) - 1], Q[r, np.clip(j, 1, J - 1)], J, lv)


class Marginal:
    """Atoms + quantile-knot residual of one attribute."""

    def __init__(self, values, categorical: bool = False):
        thresh, max_atoms = (0.0, 10 ** 9) if categorical else (config.ATOM_THRESH, config.MAX_ATOMS)
        x = np.asarray(values, dtype=np.float64).ravel()
        x = x[np.isfinite(x)]
        self.n = x.shape[0]
        vals, counts = np.unique(x, return_counts=True)
        freq = counts / self.n
        sel = freq >= thresh
        if vals.size <= max_atoms:                            # the whole support fits the atom budget: exact
            sel[:] = True
        if sel.sum() > max_atoms:
            mask = np.zeros_like(sel); mask[np.argsort(-freq)[:max_atoms]] = True
            sel = sel & mask
        self.atom_vals = vals[sel]
        self.atom_mass = freq[sel]
        self.atom_cum = np.cumsum(self.atom_mass)
        self.cont_mass = float(1.0 - self.atom_mass.sum())
        self.qxn = None                                       # None -> linear residual
        if self.cont_mass > 1e-6:
            cont = x[~np.isin(x, self.atom_vals)] if self.atom_vals.size else x
        else:
            cont = x[:0]
        if cont.size >= 50 and self.cont_mass > 1e-6:
            span = max(cont.max() - cont.min(), 1.0)            # tie-breaking jitter
            cont = cont + np.random.default_rng(0).uniform(-0.5, 0.5, size=cont.shape) * (span * 1e-6)
            xs = np.sort(cont)
            self.lo, self.hi = float(xs[0]), float(xs[-1])
            if self.hi <= self.lo:
                self.hi = self.lo + 1.0
            q = np.quantile(xs, LEVELS)
            self.qxn = np.clip((q - self.lo) / (self.hi - self.lo), 0.0, 1.0)
        else:
            self.lo, self.hi = float(x.min()), float(max(x.max(), x.min() + 1.0))

    def cdf(self, x, left: bool = False) -> np.ndarray:
        t = np.atleast_1d(np.asarray(x, dtype=np.float64)).ravel()
        if self.atom_vals.size:
            a_cum = np.concatenate([[0.0], self.atom_cum])
            atom = a_cum[np.searchsorted(self.atom_vals, t, side=("left" if left else "right"))]
        else:
            atom = np.zeros_like(t)
        if self.cont_mass > 0.0:
            xn = np.clip((t - self.lo) / (self.hi - self.lo), 0.0, 1.0)
            cont = xn if self.qxn is None else interp_knots(xn, self.qxn, LEVELS)
            return np.clip(atom + self.cont_mass * cont, EPSILON, 1.0 - EPSILON)
        return np.clip(atom, EPSILON, 1.0 - EPSILON)


class ClusterCDF:
    """All K per-cluster marginals of one column, evaluated together. ``margs[k]`` is
    None for clusters without their own marginal (they use the global one)."""

    def __init__(self, margs, alpha):
        K = len(margs)
        self.valid = np.array([m is not None for m in margs], dtype=bool)
        self.alpha = np.asarray(alpha, np.float64)
        self.lo_m = np.zeros(K); self.hi_m = np.ones(K); self.cont_mass = np.zeros(K)
        avs, cums, idx = [], [], []
        for k, m in enumerate(margs):
            if m is None:
                continue
            self.lo_m[k], self.hi_m[k], self.cont_mass[k] = float(m.lo), float(m.hi), float(m.cont_mass)
            if m.atom_vals is not None and m.atom_vals.size:
                idx.append(k); avs.append(np.asarray(m.atom_vals, np.float64))
                cums.append(np.concatenate([[0.0], np.asarray(m.atom_cum, np.float64)]))
        self.q_idx = np.array([k for k, m in enumerate(margs) if m is not None and m.qxn is not None], np.int64)
        self.Q = np.stack([margs[k].qxn for k in self.q_idx]) if self.q_idx.size else None
        self.atom_idx = np.asarray(idx, np.int64)
        if avs:
            n = np.array([len(a) for a in avs], np.int64)
            self.seg_av = np.concatenate([[0], np.cumsum(n)[:-1]])
            self.seg_cum = np.concatenate([[0], np.cumsum(n + 1)[:-1]])
            self.flat_av, self.flat_cum0 = np.concatenate(avs), np.concatenate(cums)
        else:
            self.seg_av = self.seg_cum = np.zeros(0, np.int64)
            self.flat_av = self.flat_cum0 = np.zeros(0)

    def _cont(self, x):
        cont = x.copy()
        if self.q_idx.size:
            cont[self.q_idx] = interp_rows(x[self.q_idx], self.Q, LEVELS)
        return self.cont_mass * cont

    def _atoms(self, val, left):
        out = np.zeros(len(self.valid))
        if self.atom_idx.size:
            hits = (self.flat_av < val) if left else (self.flat_av <= val)
            out[self.atom_idx] = self.flat_cum0[self.seg_cum + np.add.reduceat(hits.astype(np.int64), self.seg_av)]
        return out

    def at(self, val, left: bool) -> np.ndarray:
        """(K,) per-cluster CDF at a scalar value."""
        val = float(np.asarray(val, np.float64))
        xn = np.clip((val - self.lo_m) / (self.hi_m - self.lo_m), 0.0, 1.0)
        return np.clip(self._atoms(val, left) + self._cont(xn), EPSILON, 1.0 - EPSILON)

    def bounds(self, lo, hi, glo: float, ghi: float, lo_left: bool = True, hi_left: bool = False):
        """(loK, hiK): every cluster's own F(lo-) / F(hi), weighted ``alpha`` against the global
        bounds (glo, ghi). ``alpha`` is 1 in checkpoints built since 2026-11-20 (no shrinkage);
        older checkpoints carry n / (n + 5) and read as they were built. Clusters without their
        own marginal and open bounds (None) stay at glo / ghi. ``lo_left`` /
        ``hi_left`` select F(x-) (True) or F(x) (False): strict '>' uses F(lo), strict '<' F(hi-)."""
        K = len(self.valid)
        loK, hiK = np.full(K, glo), np.full(K, ghi)
        v = self.valid; a = self.alpha[v]
        lv = glo if lo is None else self.at(lo, lo_left)[v]
        hv = ghi if hi is None else self.at(hi, hi_left)[v]
        loK[v] = (1.0 - a) * glo + a * lv
        hiK[v] = (1.0 - a) * ghi + a * hv
        return loK, hiK

    def atom_bounds(self, r, glo: float, ghi: float):
        """Categorical equality on rank r: per-cluster atom-only (P(<r), P(<=r)), blended."""
        K = len(self.valid)
        loK, hiK = np.full(K, glo), np.full(K, ghi)
        vi = self.atom_idx
        if vi.size:
            clo = np.clip(self.flat_cum0[self.seg_cum + np.add.reduceat((self.flat_av < r).astype(np.int64), self.seg_av)],
                          EPSILON, 1.0 - EPSILON)
            chi = np.clip(self.flat_cum0[self.seg_cum + np.add.reduceat((self.flat_av <= r).astype(np.int64), self.seg_av)],
                          EPSILON, 1.0 - EPSILON)
            a = self.alpha[vi]
            loK[vi] = (1.0 - a) * glo + a * clo
            hiK[vi] = (1.0 - a) * ghi + a * chi
        return loK, hiK
