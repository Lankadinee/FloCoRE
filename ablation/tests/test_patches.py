"""The ablation's own primitives are checked before any arm is trusted.

    .venv/bin/python -m pytest ablation/tests -q

* the bivariate normal CDF of the Gaussian-copula arm against adaptive quadrature;
* the Gaussian pair view is a copula (exact margins, independence at rho = 0, Frechet bounds at +-1);
* on a real checkpoint: `no copula` realised two independent ways (pairs dropped vs. every pair read at
  dial position 0) gives the same estimates; `uniform selectivity` leaves every single-table estimate
  unchanged; an inference arm with no transform reproduces the reference bit for bit.

The checkpoint tests read ``ablation/runs/ref/models/stats_s1234.pt`` (or ``ABL_TEST_CKPT``); they are
skipped until the reference is built.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from scipy import integrate
from scipy.special import ndtr, ndtri

HERE = os.path.dirname(os.path.abspath(__file__))
ABL = os.path.dirname(HERE)
ROOT = os.path.dirname(ABL)
sys.path.insert(0, ROOT); sys.path.insert(0, ABL)

import patches  # noqa: E402

CKPT = os.environ.get("ABL_TEST_CKPT", os.path.join(ABL, "runs", "ref", "models", "stats_s1234.pt"))


def _bvn_ref(z1, z2, r):
    """P(Z1 <= z1, Z2 <= z2) by adaptive quadrature of phi(x) Phi((z2 - r x) / sqrt(1 - r^2))."""
    s = np.sqrt(1.0 - r * r)
    f = lambda x: np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi) * ndtr((z2 - r * x) / s)
    pts = [p for p in (z2 / r if abs(r) > 1e-12 else None,) if p is not None and -12 < p < z1]
    return integrate.quad(f, -12.0, z1, points=pts or None, epsabs=1e-13, epsrel=1e-13, limit=400)[0]


def test_bvn_matches_quadrature():
    rng = np.random.default_rng(0)
    rs = np.concatenate([rng.uniform(-0.999, 0.999, 300), [0.0, 0.3, -0.3, 0.9249, 0.925, -0.925, 0.95, -0.95, 0.99, -0.99,
                                                              0.999, -0.999, 0.9999, -0.9999]])
    z1 = rng.normal(0, 1.5, len(rs)); z2 = rng.normal(0, 1.5, len(rs))
    z2[::7] = z1[::7] + rng.normal(0, 0.01, len(z1[::7]))          # near the ridge, where high correlation is hard
    got = patches.bvn_cdf(z1, z2, rs)
    ref = np.array([_bvn_ref(a, b, r) for a, b, r in zip(z1, z2, rs)])
    assert np.abs(got - ref).max() < 1e-9, np.abs(got - ref).max()


def test_bvn_limits():
    z = np.linspace(-3, 3, 13); a, b = np.meshgrid(z, z)
    a, b = a.ravel(), b.ravel()
    assert np.allclose(patches.bvn_cdf(a, b, 0.0), ndtr(a) * ndtr(b), atol=1e-14)
    assert np.allclose(patches.bvn_cdf(a, b, 1.0), ndtr(np.minimum(a, b)), atol=1e-14)
    assert np.allclose(patches.bvn_cdf(a, b, -1.0), np.clip(ndtr(a) + ndtr(b) - 1, 0, 1), atol=1e-14)


def test_gauss_view_is_a_copula():
    K = 7
    rho = np.array([[-0.99, -0.5, 0.0, 0.3, 0.8, 0.97, 0.9995]])
    v = patches.GaussPairCopula(rho).view(0)
    u = np.linspace(1e-6, 1 - 1e-6, 41)
    for k in range(K):
        cl = np.full(len(u), k)
        hi = np.full(len(u), 1 - 1e-9)
        assert np.abs(v.cdf_lookup_multi(np.stack([u, hi], 1), cl) - u).max() < 1e-6        # C(u, 1) = u
        assert np.abs(v.cdf_lookup_multi(np.stack([hi, u], 1), cl) - u).max() < 1e-6        # C(1, v) = v
        uu, vv = np.meshgrid(u, u)
        C = v.cdf_lookup_multi(np.stack([uu.ravel(), vv.ravel()], 1), np.full(uu.size, k)).reshape(uu.shape)
        box = C[1:, 1:] - C[:-1, 1:] - C[1:, :-1] + C[:-1, :-1]
        assert box.min() > -1e-10                                                            # 2-increasing
    cl = np.full(len(u), 2)
    assert np.abs(v.cdf_lookup_multi(np.stack([u, u[::-1]], 1), cl) - u * u[::-1]).max() < 1e-12   # rho = 0


def test_gauss_rho_fallback():
    r = patches.gauss_rho(np.array([0.5, np.nan, np.nan, -1.0]), np.array([100.0, 40.0, 1.0, 100.0]))
    assert np.isclose(r[0], 2 * np.sin(np.pi * 0.5 / 6)) and np.isclose(r[3], -1.0)
    assert r[2] == 0.0                                                # a one-row cluster carries no dependence
    assert np.isfinite(r).all() and np.abs(r).max() <= 1.0


# ---------------------------------------------------------------------------------------------------- real checkpoint
needs_ckpt = pytest.mark.skipif(not os.path.exists(CKPT), reason=f"no reference checkpoint at {CKPT}")


def _estimates(post=None, pre=None, limit=400, **kw):
    import flocore.bench as B
    from flocore import checkpoint
    from flocore.data import load_dataset
    model = checkpoint.load(CKPT)
    ds = load_dataset("stats", None, cat_map=model.get("cat_map", {}))
    qs = ds.parse(ds.workloads["ins_heavy"])[:limit]
    if pre is not None:
        model = pre(model, ds, **kw)
    orig = patches.install_post(post, **(kw if pre is None else {})) if post is not None else None
    try:
        return B.run(model, ds, qs, None, reps=1), qs
    finally:
        if orig is not None:
            B.make_selector = orig


@needs_ckpt
def test_no_transform_is_the_reference():
    a, _ = _estimates()
    b, _ = _estimates(post=lambda sel, model, ds: None)
    assert np.array_equal(a["est"], b["est"])


@needs_ckpt
def test_copula_off_two_ways():
    """Pairs dropped (product branch) vs every pair at dial 0 (copula code path, C_0 = uv). The two paths clip
    differently below 1e-6, so they agree to round-off wherever the estimate is above the 1-row floor."""
    a, _ = _estimates(pre=patches.pre_copula_off)
    b, _ = _estimates(post=patches.post_dial0)
    big = (a["est"] > 10) & (b["est"] > 10)
    rel = np.abs(a["est"] - b["est"])[big] / b["est"][big]
    assert big.sum() > 100 and np.quantile(rel, 0.99) < 1e-4, (big.sum(), np.quantile(rel, [0.5, 0.99, 1.0]))


@needs_ckpt
def test_uniform_sel_keeps_single_table_estimates():
    """The workload has no single-table query, so each query is also cut down to its first predicated table:
    on those the arm must return the reference estimate, while the joins themselves must move."""
    from flocore import checkpoint
    from flocore.data import load_dataset
    from flocore.data.workload import Query
    from flocore.engine import JoinEngine
    from flocore.selector import make_selector
    model = checkpoint.load(CKPT)
    ds = load_dataset("stats", None, cat_map=model.get("cat_map", {}))
    qs = ds.parse(ds.workloads["ins_heavy"])[:300]
    single = [Query([t], {t: q.preds[t]}, 1.0, []) for q in qs for t in list(q.preds)[:1]]
    eng = JoinEngine()
    ref = make_selector(model, ds)
    arm = make_selector(model, ds); patches.post_uniform_sel(arm, model, ds)
    s_ref = np.array([eng.estimate(q, ref) for q in single]); s_arm = np.array([eng.estimate(q, arm) for q in single])
    j_ref = np.array([eng.estimate(q, ref) for q in qs]); j_arm = np.array([eng.estimate(q, arm) for q in qs])
    assert len(single) > 100 and np.allclose(s_ref, s_arm, rtol=1e-9)
    assert (np.abs(j_ref - j_arm) > 1e-6 * j_ref).mean() > 0.5


def test_residual_fix_small_sample():
    """The edge case (all-distinct values, 129..177 rows) and its candidate fix; marginals outside the case are
    untouched by the patch."""
    from flocore import marginals
    orig = marginals.Marginal.__init__
    rng = np.random.default_rng(0)
    xs = {n: np.sort(rng.uniform(-1000, 10000, n)) for n in (100, 150, 250, 5000)}
    disc = rng.integers(0, 20, 5000).astype(float)                       # a small support: all atoms, no residual
    before = {n: marginals.Marginal(x) for n, x in xs.items()}
    b_disc = marginals.Marginal(disc)
    grid = lambda x: np.quantile(x, np.linspace(0.02, 0.98, 49))
    ecdf = lambda x: np.searchsorted(x, grid(x), side="right") / len(x)
    assert np.abs(before[150].cdf(grid(xs[150])) - ecdf(xs[150])).max() > 0.1          # the defect is there
    try:
        patches._residual_fix()
        after = {n: marginals.Marginal(x) for n, x in xs.items()}
        a_disc = marginals.Marginal(disc)
    finally:
        marginals.Marginal.__init__ = orig
    assert np.abs(after[150].cdf(grid(xs[150])) - ecdf(xs[150])).max() < 0.02          # and gone
    for n in (100, 250, 5000):                                                          # untouched elsewhere
        g = grid(xs[n])
        assert np.array_equal(before[n].cdf(g), after[n].cdf(g))
        assert np.array_equal(before[n].atom_vals, after[n].atom_vals)
    assert np.array_equal(b_disc.cdf(np.arange(20.0)), a_disc.cdf(np.arange(20.0)))
