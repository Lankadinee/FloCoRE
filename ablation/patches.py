"""How each arm is realised, without editing ``flocore/``.

Three mechanisms, in order of preference:

1. a config value (``apply_config``): the build and the selectors read ``flocore.config`` at call time.
   One exception is handled here: the quantile levels are computed once at import
   (``marginals.LEVELS``), so a KNOTS override also replaces that array.
2. a build patch (``BUILD``): a wrapper around one function of the build, for changes no config value
   expresses (even quantile levels; a velocity net that does not see the cluster).
3. an inference transform (``INFER``): ``pre(model, ds) -> model`` edits the loaded checkpoint dict and
   ``post(sel, model, ds)`` edits the constructed selector. The learned parameters are never touched.

Each transform states which line of ``flocore`` makes it correct.
"""
from __future__ import annotations

import types

import numpy as np
from scipy.special import ndtr, ndtri


# ====================================================================================================
# config
# ====================================================================================================
def apply_config(set_=None, flow=None):
    """Override ``flocore.config`` scalars and ``config.FLOW`` keys (types kept, unknown keys refused)."""
    from flocore import config, marginals
    for k, v in (set_ or {}).items():
        cur = getattr(config, k, None)
        if not k.isupper() or cur is None or isinstance(cur, (dict, tuple)):
            raise KeyError(f"unknown or unsupported config key {k!r}")
        setattr(config, k, type(cur)(v))
        if k == "KNOTS":                       # marginals.LEVELS is bound at import
            marginals.LEVELS = marginals.tail_levels(int(v))
    for k, v in (flow or {}).items():
        if k not in config.FLOW:
            raise KeyError(f"unknown FLOW key {k!r}")
        config.FLOW[k] = type(config.FLOW[k])(v)


# ====================================================================================================
# build patches
# ====================================================================================================
def _levels_uniform():
    """Evenly spaced quantile levels (decision 0006's alternative), same knot count."""
    from flocore import config, marginals
    marginals.LEVELS = np.linspace(0.0, 1.0, config.KNOTS)


def _copula_pooled():
    """The velocity net gets a constant centroid, so it cannot tell clusters apart: one copula per pair.

    The centroid is read in two places only, both as the net's conditioning input: ``build._fit_flow``
    (training) and ``selector`` -> ``make_copula(fm, cent, ...)`` (decode). Cluster membership is carried
    by ``row_cl`` / ``KeyClusters.labels``, which are not touched, so clusters, marginals, PIT rows and
    the gate are those of the reference."""
    import flocore.build as B
    ct, kc = B.cluster_table, B.KeyClusters

    def cluster_table(*a, **k):
        C = ct(*a, **k)
        return dict(C, cent=np.zeros_like(C["cent"]))

    def key_clusters(*a, **k):                 # a factory, so the pickled object is still clustering.KeyClusters
        c = kc(*a, **k)
        c.centroids = np.zeros_like(c.centroids)
        return c

    B.cluster_table, B.KeyClusters = cluster_table, key_clusters


def _residual_fix():
    """Candidate fix for an edge case of ``marginals.Marginal`` found by this study (not part of the shipped recipe).

    When more than MAX_ATOMS distinct values pass the frequency threshold, the atoms kept are the first MAX_ATOMS in
    ``argsort(-freq)`` order, which for tied frequencies is the smallest values; and when fewer than 50 values are
    left over, that residual is modelled as uniform over the column's whole range (``qxn = None``) although the
    left-over values are the largest ones. Both happen together for a column with all-distinct values in a sample of
    129..177 rows (every value has frequency >= ATOM_THRESH = 1/200): up to 28 % of the mass is then placed
    uniformly over [min, max] instead of at the top of the range (150 rows: P(X > q90) = 0.017 for a true 0.100).

    The fix keeps the atoms as they are and gives a non-empty residual its own empirical quantile function whatever
    its size (the lines of ``Marginal.__init__`` for a residual of 50 or more values, applied to fewer). Marginals
    whose residual already has 50 values, or none, are untouched, so every other marginal is bitwise the shipped one."""
    from flocore import marginals

    orig = marginals.Marginal.__init__

    def init(self, values, categorical=False):
        orig(self, values, categorical)
        if self.qxn is not None or self.cont_mass <= 1e-6:
            return
        x = np.asarray(values, dtype=np.float64).ravel()
        x = x[np.isfinite(x)]
        cont = x[~np.isin(x, self.atom_vals)] if self.atom_vals.size else x
        if cont.size == 0:
            return
        span = max(cont.max() - cont.min(), 1.0)
        xs = np.sort(cont + np.random.default_rng(0).uniform(-0.5, 0.5, size=cont.shape) * (span * 1e-6))
        self.lo, self.hi = float(xs[0]), float(xs[-1])
        if self.hi <= self.lo:
            self.hi = self.lo + 1.0
        self.qxn = np.clip((np.quantile(xs, marginals.LEVELS) - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    marginals.Marginal.__init__ = init


BUILD = {"levels_uniform": _levels_uniform, "copula_pooled": _copula_pooled, "residual_fix": _residual_fix}


# ====================================================================================================
# bivariate normal CDF, vectorised over the correlation (for the Gaussian-copula arm)
# ====================================================================================================
# 20-point Gauss-Legendre rule on [0, 2] (Genz's table for the strongest-correlation class, used throughout)
_W10 = np.array([0.01761400713915212, 0.04060142980038694, 0.06267204833410906, 0.08327674157670475, 0.1019301198172404,
                 0.1181945319615184, 0.1316886384491766, 0.1420961093183821, 0.1491729864726037, 0.1527533871307259])
_X10 = np.array([0.9931285991850949, 0.9639719272779138, 0.9122344282513259, 0.8391169718222188, 0.7463319064601508,
                 0.6360536807265150, 0.5108670019508271, 0.3737060887154196, 0.2277858511416451, 0.07652652113349733])
_GLW, _GLX = np.concatenate([_W10, _W10]), np.concatenate([1.0 - _X10, 1.0 + _X10])
_TWOPI = 2.0 * np.pi


def bvn_upper(h, k, r):
    """P(Z1 > h, Z2 > k) for standard bivariate normals with correlation r, arrays broadcast together.

    Genz's algorithm (Drezner-Wesolowsky with the high-correlation expansion), the one behind
    ``flocore.gaussian._bvnu_vec``, here with a per-element correlation and the |r| >= 0.925 branch
    vectorised. Checked against adaptive quadrature in ``tests/test_patches.py`` (max error < 1e-10)."""
    h, k, r = np.broadcast_arrays(np.asarray(h, np.float64), np.asarray(k, np.float64), np.asarray(r, np.float64))
    h, k, r = h.ravel().copy(), k.ravel().copy(), np.clip(r.ravel(), -1.0, 1.0)
    out = np.empty(h.shape)
    w, x = _GLW, _GLX

    lo = np.abs(r) < 0.925                                         # ---- |r| < 0.925: Gauss-Legendre in asin(r)
    if lo.any():
        hh, kk, rr = h[lo], k[lo], r[lo]
        hs = (hh * hh + kk * kk) / 2.0
        asr = np.arcsin(rr) / 2.0
        sn = np.sin(asr[:, None] * x[None, :])
        bvn = (np.exp((sn * (hh * kk)[:, None] - hs[:, None]) / (1.0 - sn * sn)) * w[None, :]).sum(1)
        out[lo] = bvn * asr / _TWOPI + ndtr(-hh) * ndtr(-kk)

    hi = ~lo                                                        # ---- |r| >= 0.925: expansion around |r| = 1
    if hi.any():
        hh, kk, rr = h[hi], k[hi].copy(), r[hi]
        neg = rr < 0
        kk[neg] = -kk[neg]
        hk = hh * kk
        bvn = np.zeros(hh.shape)
        inner = np.abs(rr) < 1.0
        if inner.any():
            a_s = (1.0 - rr[inner] ** 2); a = np.sqrt(a_s)
            bs = (hh[inner] - kk[inner]) ** 2
            hki = hk[inner]
            asr = -(bs / a_s + hki) / 2.0
            c = (4.0 - hki) / 8.0; d = (12.0 - hki) / 80.0
            b0 = np.where(asr > -100.0, a * np.exp(np.maximum(asr, -745.0)) * (1.0 - c * (bs - a_s) * (1.0 - d * bs) / 3.0 + c * d * a_s * a_s), 0.0)
            b = np.sqrt(bs)
            sp = np.sqrt(_TWOPI) * ndtr(-b / a)
            b0 = b0 - np.where(hki > -100.0, np.exp(-np.minimum(hki, 1400.0) / 2.0) * sp * b * (1.0 - c * bs * (1.0 - d * bs) / 3.0), 0.0)
            a2 = a / 2.0
            xs = (a2[:, None] * x[None, :]) ** 2
            asr2 = -(bs[:, None] / xs + hki[:, None]) / 2.0
            ok = asr2 > -100.0
            sp2 = 1.0 + c[:, None] * xs * (1.0 + 5.0 * d[:, None] * xs)
            rs = np.sqrt(1.0 - xs)
            ep = np.exp(-(hki[:, None] / 2.0) * xs / (1.0 + rs) ** 2) / rs
            term = np.where(ok, np.exp(np.where(ok, asr2, 0.0)) * (sp2 - ep), 0.0)
            bvn[inner] = (a2 * (term * w[None, :]).sum(1) - b0) / _TWOPI
        pos = rr > 0
        res = np.empty(hh.shape)
        res[pos] = bvn[pos] + ndtr(-np.maximum(hh[pos], kk[pos]))
        ng = ~pos
        hn, kn, bn = hh[ng], kk[ng], bvn[ng]
        L = np.where(hn < 0, ndtr(kn) - ndtr(hn), ndtr(-hn) - ndtr(-kn))
        res[ng] = np.where(hn >= kn, -bn, L - bn)
        out[hi] = res
    return np.clip(out, 0.0, 1.0)


def bvn_cdf(z1, z2, r):
    """P(Z1 <= z1, Z2 <= z2), correlation r (arrays broadcast)."""
    return bvn_upper(-np.asarray(z1, np.float64), -np.asarray(z2, np.float64), r)


# ====================================================================================================
# Gaussian-copula arm
# ====================================================================================================
def gauss_rho(rho_s, rows):
    """Gaussian-copula parameter of one gated pair in every cluster.

    rho_s : (K,) the build's per-cluster rank correlation of the pair (``dial_rho0``: Pearson on the
            jittered-PIT training rows = Spearman's rho of the randomised data). NaN where the build did
            not measure it: fewer than 50 training rows in the cluster, or a column that is constant there.
    rows  : (K,) rows per cluster (1 for a heavy-key singleton of a primary-key table).
    ->      (K,) correlation of the Gaussian copula, in [-1, 1].

    This decides how strong the baseline is that the flow copula is compared against, so it is the one
    place in the study where a modelling judgement is needed.

    TODO(researcher): review / replace the fallback below. Options:
      * independence (0) for every unmeasured cluster: the weakest baseline;
      * the pair's pooled correlation (row-weighted over the measured clusters) for unmeasured clusters
        with more than one row: borrows strength across clusters the way the amortised net does
        (the default below);
      * shrinkage n / (n + c) toward the pooled value for every cluster, as the marginals do.
    """
    rho_s = np.asarray(rho_s, np.float64); rows = np.asarray(rows, np.float64)
    ok = np.isfinite(rho_s)
    pooled = float((rho_s[ok] * rows[ok]).sum() / rows[ok].sum()) if ok.any() and rows[ok].sum() > 0 else 0.0
    r = np.where(ok, rho_s, np.where(rows > 1, pooled, 0.0))       # one-row clusters: independent, as the flow decode
    return np.clip(2.0 * np.sin(np.pi * np.clip(r, -1.0, 1.0) / 6.0), -1.0, 1.0)   # Spearman -> Gaussian correlation


class _GaussView:
    def __init__(self, rho):
        self.rho = rho

    def cdf_lookup_multi(self, U, cl):
        U = np.atleast_2d(np.asarray(U, np.float64))
        return bvn_cdf(ndtri(U[:, 0]), ndtri(U[:, 1]), self.rho[np.asarray(cl)])


class GaussPairCopula:
    """Stands in for ``FlowCopula`` on the read path: ``view(pid, t).cdf_lookup_multi(U, cl)``, the only
    calls ``selector._pair_cdf_factory`` makes. ``rho`` is (n_pairs, K)."""

    def __init__(self, rho):
        self.rho = np.asarray(rho, np.float64)

    def view(self, pid, t=1.0):
        return _GaussView(self.rho[int(pid)])


# ====================================================================================================
# inference transforms
# ====================================================================================================
def _tables(model, f):
    return dict(model, tables={t: f(t, dict(e)) for t, e in model["tables"].items()})


def pre_copula_off(model, ds, small_tables=False):
    """Gated pairs dropped: ``TableSelector._sel_K`` then takes its product branch (``if len(cols) >= 2 and
    e["pairs"]``) and ``KeyDomainSelector._sel`` runs CoLSE with ``u * v`` for every pair. With
    ``small_tables`` the Gaussian copula of the global tables (``_global_sel``) becomes the identity too."""
    def f(t, e):
        if e.get("pairs"):
            e.update(pairs=[], fm=None, pair_rhos=np.zeros(0, np.float32))
            e.pop("dial_rho0", None); e.pop("gate_scores", None)
        if small_tables and e.get("sigma") is not None:
            e["sigma"] = np.eye(len(np.atleast_2d(e["sigma"])))
        return e
    return _tables(model, f)


def pre_strip_nets(model, ds):
    """Flow nets removed, pairs kept: the selector builds no ``FlowCopula``; ``post_gauss`` installs the
    Gaussian one in its place."""
    return _tables(model, lambda t, e: dict(e, fm=None))


def post_gauss(sel, model, ds):
    recs = getattr(sel, "models", None) or sel.tables
    for t, e in recs.items():
        if not e.get("pairs"):
            continue
        if e.get("dial_rho0") is None:
            raise RuntimeError(f"{t}: checkpoint has no dial_rho0 (per-cluster rank correlation of the training rows)")
        rows = sel._cluster_rows(t)
        sel.cops[t] = GaussPairCopula(np.stack([gauss_rho(r, rows) for r in np.asarray(e["dial_rho0"], np.float64)]))
        sel.dials[t] = types.SimpleNamespace(t={p: 1.0 for p in range(len(e["pairs"]))})


def post_dial0(sel, model, ds):
    """Every pair read at dial position 0: ``PairView`` returns ``1 * u v + 0 * C + 0 * F``, exactly
    independence through the copula code path. Used only to cross-check ``pre_copula_off``."""
    for d in sel.dials.values():
        for p in d.t:
            d.t[p] = 0.0


def post_gate(sel, model, ds, tau):
    """Pairs whose build-time gate score is below ``tau`` are read at dial position 0 (independent). The
    pair index of the amortised net is unchanged, so the remaining pairs decode as in the reference."""
    recs = getattr(sel, "models", None) or sel.tables
    for t, d in sel.dials.items():
        for p, s in enumerate(recs[t]["gate_scores"]):
            if s < tau:
                d.t[p] = 0.0


def post_uniform_sel(sel, model, ds):
    """Every row of a table carries the table-level selectivity s = sum_k n_k sel_k / sum_k n_k. The
    single-table estimate (sum over rows of sel_K[cluster]) is unchanged; in a join the selectivity no
    longer varies with the key, which is the attribute-key independence assumption with exact join sizes."""
    rows = {}

    def w(t):
        if t not in rows:
            rows[t] = np.asarray(sel._cluster_rows(t), np.float64)
        return rows[t]

    if hasattr(sel, "_sel_K"):                                     # TableSelector: before the key-sample weights
        orig = sel._sel_K

        def _sel_K(t, e, preds):
            sk = orig(t, e, preds)
            return np.full_like(sk, float(sk @ w(t) / max(w(t).sum(), 1e-300)))
        sel._sel_K = _sel_K
    else:                                                          # KeyDomainSelector
        orig = sel.cluster_sel

        def cluster_sel(a, preds):
            sk = orig(a, preds)
            return np.where(w(a) > 0, float(sk @ w(a) / max(w(a).sum(), 1e-300)), 0.0)
        sel.cluster_sel = cluster_sel


def post_eq_cc(sel, model, ds):
    """Continuity correction for equality predicates: ``x = v`` is read as the unit interval
    [v - 0.5, v + 0.5]. On a model built without atoms (``atoms0``) this is the standard way a purely
    continuous marginal answers an equality on an integer column, so ``atoms0`` is not judged only by the
    zero mass a continuous CDF gives a point. Patches the two places an equality becomes CDF bounds:
    ``selector.bounds`` (table models) and ``KeyMarginal.cdf_bounds`` (ordinal columns of a key-domain
    model; its categorical columns always keep their atoms)."""
    import flocore.selector as S
    from flocore.keymarginal import KeyMarginal
    if getattr(S.bounds, "_eq_cc", False):
        return
    b0, c0 = S.bounds, KeyMarginal.cdf_bounds

    def bounds(conds, date_int):
        lo, hi, ls, hs = b0(conds, date_int)
        if lo is not None and hi is not None and lo == hi and not ls and not hs:
            return lo - 0.5, hi + 0.5, False, False
        return lo, hi, ls, hs

    def cdf_bounds(self, cl, lo, hi):
        if lo is not None and hi is not None and lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        return c0(self, cl, lo, hi)

    bounds._eq_cc = True
    S.bounds, KeyMarginal.cdf_bounds = bounds, cdf_bounds


def pre_keysample(model, ds, frac):
    """``flocore sample-keys`` on the loaded checkpoint (bitwise the keys ``build --key-sample`` stores)."""
    from flocore import config
    from flocore.sample import sample_keys
    tp = None if model.get("kind") == "keydomain" else ds.tp
    return sample_keys(model, tp, frac=frac, cap=None, seed=config.KEY_SAMPLE_SEED, min_rows=config.KEY_SAMPLE_MIN_ROWS)


# name -> (pre | None, post | None)
INFER = {
    "none": (None, None),
    "copula_off": (pre_copula_off, None),
    "gauss": (pre_strip_nets, post_gauss),
    "dial0": (None, post_dial0),
    "gate": (None, post_gate),
    "uniform_sel": (None, post_uniform_sel),
    "eq_cc": (None, post_eq_cc),
}


def install_post(post, **kw):
    """Run ``post(sel, model, ds, **kw)`` on every selector ``flocore.bench.run`` constructs."""
    import flocore.bench as B
    orig = B.make_selector

    def make_selector(model, ds, device="cuda"):
        sel = orig(model, ds, device)
        post(sel, model, ds, **kw)
        return sel
    B.make_selector = make_selector
    return orig
