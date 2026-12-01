"""The dial's build-time reference (reference_rho / dial_rho0) and the selector entry point."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from flocore.build import dial_reference
from flocore.copula.dial import DialTracker, reference_rho
from flocore.selector import TableSelector
from test_copula import C, random_flow


def _rows(rho, cl, r):
    z = r.normal(size=(len(cl), 2)); z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    return norm.cdf(z)


def test_reference_rho_masks_and_measures():
    r = np.random.default_rng(0); K = 4
    cl = np.repeat(np.arange(K), 2000); U = _rows(0.6, cl, r)
    X = U.copy(); X[cl == 1, 1] = 7.0                          # cluster 1: constant raw column -> NaN
    small = np.flatnonzero(cl == 2)[40:]; cl[small] = 3        # cluster 2: 40 rows -> NaN
    out = reference_rho(U, cl, K, X)
    assert np.isnan(out[1]) and np.isnan(out[2])
    assert abs(out[0] - 0.58) < 0.08                            # Pearson on PIT of Gaussian rho 0.6 ~ 0.58
    assert np.isfinite(out[3])


def test_reference_rho_drops_nan_rows():
    r = np.random.default_rng(1); cl = np.zeros(3000, int); U = _rows(0.5, cl, r)
    full = reference_rho(U, cl, 1)
    U2 = U.copy(); U2[:100, 0] = np.nan
    part = reference_rho(U2, cl, 1)
    assert np.isfinite(part[0]) and abs(part[0] - full[0]) < 0.05
    assert np.isnan(reference_rho(U2[:100], cl[:100], 1)[0])    # all NaN rows -> NaN


def test_dial_reference_matches_reference_rho():
    """The build's (n_pairs, K) array is reference_rho per pair, columns picked by name, raw
    values aligned with the sampled rows."""
    r = np.random.default_rng(9); K = 3
    cl = np.repeat(np.arange(K), 1000); U = np.stack([_rows(0.5, cl, r)[:, 0], _rows(0.5, cl, r)[:, 1], r.random(len(cl))], 1)
    cols = ["a", "b", "c"]; vals = {c: U[:, i] * 10 for i, c in enumerate(cols)}
    out = dial_reference([("a", "c"), ("b", "c")], cols, U, cl, K, lambda c: vals[c])
    assert out.shape == (2, K) and out.dtype == np.float32
    np.testing.assert_allclose(out[0], reference_rho(U[:, [0, 2]], cl, K, np.stack([vals["a"], vals["c"]], 1)), rtol=1e-6)
    np.testing.assert_allclose(out[1], reference_rho(U[:, [1, 2]], cl, K, np.stack([vals["b"], vals["c"]], 1)), rtol=1e-6)


def test_tracker_stored_rho0_equals_calibrate():
    """A tracker built from the stored (n_pairs, K) array positions the dial exactly as one
    calibrated from the same rows (the build path and the check path agree)."""
    cop = random_flow(); r = np.random.default_rng(2)
    cl = np.repeat(np.arange(cop.K), 3000); U0 = _rows(0.6, cl, r); X0 = U0
    ref = reference_rho(U0, cl, cop.K, X0)
    tr_cal = DialTracker(cop, 2, np.ones(cop.K), n_grid=9, ema=1.0); tr_cal.calibrate(0, U0, cl, X0)
    tr_sto = DialTracker(cop, 2, np.ones(cop.K), n_grid=9, ema=1.0, rho0=np.stack([ref, ref]))
    np.testing.assert_array_equal(tr_cal.rho0_K[0], tr_sto.rho0_K[0])
    fresh = _rows(0.3, cl, np.random.default_rng(3))
    assert tr_cal.observe(0, fresh, cl) == tr_sto.observe(0, fresh, cl)
    assert tr_sto.observe(0, _rows(0.6, cl, np.random.default_rng(4)), cl) == pytest.approx(1.0, abs=0.05)


def test_tracker_rejects_wrong_shape():
    cop = random_flow()
    with pytest.raises(AssertionError):
        DialTracker(cop, 2, np.ones(cop.K), rho0=np.zeros((3, cop.K)))


def test_selector_observe_moves_the_dial_used_by_views():
    """TableSelector.observe re-positions the table's tracker; the position it holds is the
    one the read-out of that pair uses (the mixture at that t)."""
    cop = random_flow(); r = np.random.default_rng(5)
    cl = np.repeat(np.arange(cop.K), 3000); U0 = _rows(0.6, cl, r)
    ref = reference_rho(U0, cl, cop.K)
    sel = TableSelector.__new__(TableSelector)                  # no dataset: wire the fields observe needs
    sel.models = {"t": dict(pairs=[("a", "b"), ("a", "c")], row_cl=cl, K=cop.K, dial_rho0=np.stack([ref, ref]))}
    sel.cops = {"t": cop}
    sel.dials = {"t": DialTracker(cop, 2, np.ones(cop.K), rho0=np.stack([ref, ref]))}
    t1 = sel.observe("t", 0, _rows(0.6, cl, np.random.default_rng(6)), cl)
    assert sel.dials["t"].t == {0: t1, 1: 1.0} and t1 == pytest.approx(1.0, abs=0.05)
    t2 = sel.observe("t", 0, _rows(0.3, cl, np.random.default_rng(7)), cl)
    assert sel.dials["t"].t[0] == t2 and 0.75 < t2 < 0.97            # EMA 0.25: rho 0.6 -> 0.525, a quarter of the way to t = 0.5
    g = np.linspace(0.1, 0.9, 5); uu, vv = (x.ravel() for x in np.meshgrid(g, g, indexing="ij"))
    got = C(cop, 0, uu, vv, t=sel.dials["t"].t[0]); c1 = C(cop, 0, uu, vv)
    np.testing.assert_allclose(got, (1 - t2) * uu * vv + t2 * c1, atol=1e-9)
