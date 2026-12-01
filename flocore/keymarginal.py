"""Per-attribute marginal conditioned on the join-key-domain cluster (single-key-domain schemas).

Categoricals live on a global frequency-rank axis (rank 0 = most frequent value), so a
cluster's atoms are exactly P(A = c | cluster). A cluster with its own marginal reads it in
full (alpha_k = 1): there is no shrinkage toward the global marginal (removed 2026-11-20;
before, alpha_k = n_k / (n_k + 5 * nC) for categoricals and n_k / (n_k + 5) for ordinals).
A cluster too small for its own marginal (MIN_CLUSTER_ROWS) reads the global one.
"""
from __future__ import annotations

import numpy as np

from . import config
from .marginals import ClusterCDF, Marginal


class KeyMarginal:
    def __init__(self, categorical: bool):
        self.categorical = categorical
        self.rank: dict = {}
        self.nC = 0
        self.gmarg = None
        self.cmarg: list = []
        self.alpha = np.zeros(0)
        self._ccdf = None

    def axis(self, values):
        if not self.categorical:
            return np.asarray(values, np.float64)
        v = np.asarray(values).astype(np.int64, copy=False)
        if v.size == 0 or not self.rank:
            return np.full(v.shape, self.nC, np.float64)
        keys = np.fromiter(self.rank.keys(), dtype=np.int64, count=len(self.rank))
        rnk = np.fromiter(self.rank.values(), dtype=np.int64, count=len(self.rank))
        srt = np.argsort(keys)
        keys_s, rnk_s = keys[srt], rnk[srt]
        idx = np.clip(np.searchsorted(keys_s, v), 0, len(keys_s) - 1)
        return np.where(keys_s[idx] == v, rnk_s[idx], self.nC).astype(np.float64)

    def fit(self, keys, vals, clusters):
        ok = np.isfinite(vals)
        keys, vals = keys[ok], vals[ok]
        if self.categorical:
            uC, cnt = np.unique(vals, return_counts=True)
            self.rank = {int(c): i for i, c in enumerate(uC[np.argsort(-cnt)])}
            self.nC = len(uC)
        x = self.axis(vals)
        cl = clusters.cluster_of(keys)
        K, n_base = clusters.K, clusters.n_base
        self.gmarg = Marginal(x, self.categorical)
        sizes = np.bincount(cl, minlength=K)[:K].astype(np.float64)
        order = np.argsort(cl, kind="stable"); x_ord = x[order]
        ends = np.cumsum(sizes.astype(np.int64)); starts = ends - sizes.astype(np.int64)
        self.cmarg = [None] * K
        for k in range(K):
            n = int(sizes[k])
            if (n >= config.MIN_CLUSTER_ROWS or k >= n_base) and n >= 1:
                self.cmarg[k] = Marginal(x_ord[starts[k]:ends[k]], self.categorical)
        self.alpha = np.ones(K)                # weight of a cluster's own marginal: no shrinkage toward the global one (2026-11-20)
        return self

    def ccdf(self):
        if self._ccdf is None:
            self._ccdf = ClusterCDF(self.cmarg, self.alpha)
        return self._ccdf

    def cdf_bounds(self, cl, lo, hi):
        """Ordinal range [lo, hi] -> per-key (F(lo-), F(hi)) for cluster ids cl."""
        glo = 0.0 if lo is None else float(self.gmarg.cdf(lo, left=True)[0])
        ghi = 1.0 if hi is None else float(self.gmarg.cdf(hi, left=False)[0])
        loK, hiK = self.ccdf().bounds(lo, hi, glo, ghi)
        return loK[cl], hiK[cl]

    def cdf_bounds_cat(self, cl, value):
        """Categorical equality -> per-key (P(rank < r), P(rank <= r)); unseen -> empty band."""
        r = self.rank.get(int(value))
        if r is None:
            z = np.zeros(len(cl)); return z, z
        glo = float(self.gmarg.cdf(r, left=True)[0]); ghi = float(self.gmarg.cdf(r, left=False)[0])
        loK, hiK = self.ccdf().atom_bounds(r, glo, ghi)
        return loK[cl], hiK[cl]

    def pit_rows(self, cl, values, rng=None):
        """Per-row PIT: rank bin (categorical) or value +- 0.5 (ordinal); midpoint, or a
        uniform draw inside the bin with ``rng``."""
        x = self.axis(values) if self.categorical else np.asarray(values, np.float64)
        u = np.full(len(x), 0.5, np.float64)
        w = None if rng is None else rng.random(len(x))
        d = 0.0 if self.categorical else 0.5
        for k in np.unique(cl):
            mk = cl == k
            cm = self.cmarg[k] if self.cmarg[k] is not None else self.gmarg
            a = self.alpha[k]; xv = x[mk]
            lo = (1 - a) * self.gmarg.cdf(xv - d, left=True) + a * cm.cdf(xv - d, left=True)
            hi = (1 - a) * self.gmarg.cdf(xv + d, left=False) + a * cm.cdf(xv + d, left=False)
            u[mk] = 0.5 * (lo + hi) if w is None else lo + w[mk] * (hi - lo)
        return np.clip(u, config.PIT_CLIP, 1 - config.PIT_CLIP)
