"""Flow copula read-out, drift dial (mix family), CoLSE and marginals."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from flocore import config
from flocore.colse import colse_fm_prob
from flocore.copula.dial import DialTracker, spearman
from flocore.copula.flow import FlowCopula, VelNet, make_copula
from flocore.marginals import ClusterCDF, Marginal

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CFG = config.FLOW


def random_flow(K=6, n_pairs=2, seed=0, scale=3.0, n_steps=8, weights=None):
    torch.manual_seed(seed)
    net = VelNet(n_pairs, 4, CFG["m"], CFG["width"], CFG["depth"], CFG["emb"])
    with torch.no_grad():                                   # move away from independence
        net.mlp[-1].weight.normal_(0, scale / np.sqrt(CFG["width"]))
    cent = np.random.default_rng(seed).normal(size=(K, 4)).astype(np.float32)
    return FlowCopula(net.state_dict(), cent, n_pairs, DEV, n_steps=n_steps, weights=weights)


def C(cop, pid, u, v, t=1.0):
    """C_t(u, v) for every cluster: (K, n), through the query read-out (PairView)."""
    K = cop.K; n = len(u)
    U = np.stack([np.tile(u, K), np.tile(v, K)], 1)
    return cop.view(pid, t).cdf_lookup_multi(U, np.repeat(np.arange(K), n)).reshape(K, n)


def test_margins_monotone_deterministic():
    cop = random_flow(); g = np.linspace(0, 1, 33)
    assert np.abs(C(cop, 0, g, np.ones_like(g)) - g).max() < 1e-5
    assert np.abs(C(cop, 0, np.ones_like(g), g) - g).max() < 1e-5
    uu, vv = np.meshgrid(g, g, indexing="ij")
    Cg = C(cop, 1, uu.ravel(), vv.ravel()).reshape(-1, 33, 33)
    mixed = Cg[:, 1:, 1:] - Cg[:, :-1, 1:] - Cg[:, 1:, :-1] + Cg[:, :-1, :-1]
    assert mixed.min() > -1e-6                              # a valid copula: non-negative mass
    a, b = cop.decode(0), cop.decode(0)
    assert all(torch.equal(x, y) for x, y in zip(a, b))    # deterministic
    h = np.linspace(0.05, 0.95, 9); hu, hv = (x.ravel() for x in np.meshgrid(h, h, indexing="ij"))
    one = random_flow(n_steps=1)
    assert np.abs(C(one, 1, hu, hv) - C(cop, 1, hu, hv)).max() > 1e-4          # steps matter (non-trivial field)


def test_dial_is_copula_mixture():
    """C_t = (1-t) uv + t C below 1, (2-t) C + (t-1) F above; equals the trained copula at
    t = 1 bitwise; rho(t) exactly linear; margins exact at every t; |rho(2)| = 1."""
    cop = random_flow()
    g = np.linspace(0.05, 0.95, 7)
    uu, vv = (x.ravel() for x in np.meshgrid(g, g, indexing="ij"))
    C1 = C(cop, 0, uu, vv, t=1.0)
    assert np.array_equal(C1, C(cop, 0, uu, vv))
    assert np.abs(C(cop, 0, uu, vv, t=0.0) - uu * vv).max() < 1e-12                  # t = 0: independence
    assert np.allclose(C(cop, 0, uu, vv, t=0.4), 0.6 * uu * vv + 0.4 * C1, atol=1e-9)
    F = np.minimum(uu, vv) if cop.sign(0) > 0 else np.maximum(uu + vv - 1, 0)
    assert np.allclose(C(cop, 0, uu, vv, t=1.5), 0.5 * C1 + 0.5 * F, atol=1e-9)
    w = np.ones(cop.K)
    r1 = spearman(cop, 0, 1.0, w)
    for t in (0.0, 0.3, 0.7, 1.0):
        assert abs(spearman(cop, 0, t, w) - t * r1) < 1e-6
    assert abs(spearman(cop, 0, 2.0, w) - cop.sign(0)) < 2e-3   # Frechet bound: |rho| = 1
    one = np.full_like(g, 1 - 1e-6)
    for t in (0.0, 0.5, 1.5):
        assert np.allclose(C(cop, 0, g, one, t=t), g, atol=1e-4)      # C(u, 1) = u
        assert np.allclose(C(cop, 0, one, g, t=t), g, atol=1e-4)
    with pytest.raises(ValueError):
        cop.view(0, 2.5)


def test_dial_tracker_inverts_curve():
    cop = random_flow()
    tr = DialTracker(cop, 2, np.ones(cop.K), n_grid=9)
    for p in range(2):
        target = spearman(cop, p, 0.5, np.ones(cop.K))
        if abs(tr.curve(p)[tr.i1]) > 0.05:
            assert abs(tr.t_for(p, target) - 0.5) < 0.05
        assert tr.t[p] == 1.0                              # untouched: the trained endpoint


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_dial_tracker_observe(sign):
    """Per-cluster observation -> t, for positive and negative dependence; clusters with
    a constant column are ignored. The rho(t) curve is set directly (rho = 0.8 t)."""
    cop = random_flow(); r = np.random.default_rng(0)
    tr = DialTracker(cop, 1, np.ones(cop.K), n_grid=9, ema=1.0)
    tr.curve_K[0] = sign * 0.8 * np.outer(np.minimum(tr.ts, 1.0), np.ones(cop.K))
    cl = np.repeat(np.arange(cop.K), 4000)
    z = r.normal(size=(len(cl), 2)); rho = 0.4                   # Gaussian, Pearson ~0.4 on PIT
    z[:, 1] = sign * (rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1])
    from scipy.stats import norm
    U = norm.cdf(z)
    U[cl == 0, 1] = 0.5                                          # constant column: no information
    t = tr.observe(0, U, cl)
    assert np.isnan(tr.rho_K[0][0])
    assert abs(t - abs(tr.rho(0)) / 0.8) < 1e-6 and 0.4 < t < 0.6


def test_dial_tracker_calibration():
    """With a build-time reference rho the dial reads the CHANGE: the model's own fit
    error at t = 1 is not drift (undrifted rows -> t = 1), halved rho -> t = 0.5, and
    doubled rho -> t above 1."""
    cop = random_flow(); r = np.random.default_rng(1)
    tr = DialTracker(cop, 1, np.ones(cop.K), n_grid=9, ema=1.0)
    tt = tr.ts[:, None] * np.ones(cop.K)                      # rho(t) = 0.5 t, then up to 1 at t = 2
    tr.curve_K[0] = np.where(tt <= 1, 0.5 * tt, 0.5 * (2 - tt) + (tt - 1))
    cl = np.repeat(np.arange(cop.K), 4000)
    from scipy.stats import norm

    def rows(rho):
        z = r.normal(size=(len(cl), 2)); z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
        return norm.cdf(z)
    tr.calibrate(0, rows(0.6), cl)                              # data rho 0.6 vs model 0.5: fit error
    assert tr.observe(0, rows(0.6), cl) == pytest.approx(1.0, abs=0.03)
    assert tr.observe(0, rows(0.3), cl) == pytest.approx(0.5, abs=0.03)
    assert tr.observe(0, rows(0.9), cl) > 1.3                   # strengthening: past the endpoint


@pytest.mark.parametrize("d", [2, 3, 4])
def test_colse_independence_is_product(d):
    r = np.random.default_rng(d)
    lo = r.uniform(0.0, 0.5, (d, 7)); hi = lo + r.uniform(0.1, 0.5, (d, 7))
    lb_ub = [x for i in range(d) for x in (lo[i], hi[i])]
    got = colse_fm_prob(lambda i, j, u, v: u * v, lb_ub, list(range(1, d + 1)))
    assert np.allclose(got, np.prod(hi - lo, axis=0), rtol=1e-9, atol=1e-12)


def test_colse_d2_comonotone():
    lo0, hi0, lo1, hi1 = (np.array([x]) for x in (0.1, 0.6, 0.3, 0.8))
    got = colse_fm_prob(lambda i, j, u, v: np.minimum(u, v), [lo0, hi0, lo1, hi1], [1, 2])
    assert np.allclose(got, 0.3)                            # |[0.3, 0.6]|


def test_marginal_atoms_and_cluster_cdf():
    r = np.random.default_rng(0)
    xs = [np.concatenate([np.full(300, 5.0), r.normal(10, 2, 2000)]), r.integers(0, 7, 1000).astype(float), None]
    margs = [Marginal(x) if x is not None else None for x in xs]
    m0 = margs[0]
    assert abs((m0.cdf(5.0) - m0.cdf(5.0, left=True))[0] - 300 / 2300) < 1e-9   # exact atom mass
    cc = ClusterCDF(margs, np.array([0.5, 0.9, 0.3]))
    for v in (4.0, 5.0, 9.3, 3.0):
        for left in (True, False):
            got = cc.at(v, left)
            for k in (0, 1):
                assert np.isclose(got[k], margs[k].cdf(v, left=left)[0], rtol=0, atol=1e-12)


@pytest.mark.skipif(DEV != "cuda", reason="CUDA graphs")
def test_graph_decode_equals_eager():
    """The graphed endpoint decode is bitwise the eager decode, for every pair index (the
    static index is refilled before each replay), and outputs are independent copies."""
    cop = random_flow()
    assert cop._graph is not None
    for pid in (1, 0, 1):
        g = cop.decode(pid)
        e = cop._decode_eager(cop._pid_tensor(pid, cop.K))
        assert all(torch.equal(a, b) for a, b in zip(g, e))
    a = cop.decode(0); b = cop.decode(1)
    assert not all(torch.equal(x, y) for x, y in zip(a, b))
    assert all(torch.equal(x, y) for x, y in zip(a, cop.decode(0)))
    cpu = FlowCopula(cop.net.state_dict(), cop.cent.cpu().numpy(), 2, "cpu")
    assert cpu._graph is None
    assert np.abs(C(cpu, 1, *[np.linspace(0.1, 0.9, 5)] * 2) - C(cop, 1, *[np.linspace(0.1, 0.9, 5)] * 2)).max() < 1e-4


def test_subset_decode():
    """Clusters of <= 1 row get the independence copula, the others the decoded copula (equal to
    an all-active decode up to float batching noise); with every cluster active, or without
    weights, the decode is the same chunking and bitwise equal."""
    w = np.array([5, 1, 7, 1, 1, 3], np.float64); g = np.linspace(0.05, 0.95, 7)
    uu, vv = (x.ravel() for x in np.meshgrid(g, g, indexing="ij"))
    sub = random_flow(weights=w); nowt = random_flow(); allbig = random_flow(weights=w + 1)
    assert sub.act.tolist() == [0, 2, 5] and nowt.act.tolist() == list(range(6)) and allbig.act.tolist() == list(range(6))
    for pid in (0, 1):
        Cf, Cs = C(allbig, pid, uu, vv), C(sub, pid, uu, vv)
        assert np.abs(Cs[[1, 3, 4]] - (uu * vv)[None]).max() < 1e-5          # 1-row clusters: independence
        assert np.abs(Cs[[0, 2, 5]] - Cf[[0, 2, 5]]).max() < 1e-5            # others: the decoded copula
        assert np.abs(Cf - (uu * vv)[None]).max() > 1e-4                       # (the random net is not independence)
        assert all(torch.equal(x, y) for x, y in zip(allbig.decode(pid), nowt.decode(pid)))
    if DEV == "cuda":
        for pid in (1, 0):
            assert all(torch.equal(x, y) for x, y in zip(sub.decode(pid), sub._decode_eager(sub._pid_tensor(pid, sub.K))))


def test_strict_bounds():
    """'<' / '>' on non-date columns exclude the boundary atom; dates keep the integer step."""
    from flocore.selector import bounds
    assert bounds([("<", 5.0)], False) == (None, 5.0, False, True)
    assert bounds([(">", 3.0), ("<=", 5.0)], False) == (3.0, 5.0, True, False)
    assert bounds([(">=", 3.0), (">", 3.0)], False) == (3.0, None, True, False)     # strict wins at an equal bound
    assert bounds([("<", 7), (">", 2)], True) == (2 + 1, 7 - 1, False, False)       # integer dates: inclusive step
    assert bounds([("=", 4.0)], False) == (4.0, 4.0, False, False)
    r = np.random.default_rng(0); x = np.concatenate([np.full(300, 5.0), r.normal(10, 2, 2000)])
    m = Marginal(x); cc = ClusterCDF([m, None], np.array([1.0, 0.0]))
    glo_in, ghi_in = float(m.cdf(5.0, left=True)[0]), float(m.cdf(5.0, left=False)[0])
    loK, hiK = cc.bounds(5.0, 5.0, glo_in, ghi_in)                                       # inclusive: X in [5, 5] = atom
    assert abs((hiK - loK)[0] - 300 / 2300) < 1e-9
    ge = cc.bounds(5.0, None, glo_in, 1.0)[0]; gt = cc.bounds(5.0, None, ghi_in, 1.0, lo_left=False)[0]
    assert abs((gt - ge)[0] - 300 / 2300) < 1e-9                                        # P(X > 5) = P(X >= 5) - atom


def test_projected_euler():
    """The flow state stays in [0, 1] under a wild field (projection after every step), margins
    survive it, and a constant field v = c gives x = clamp(w + c) to float32 rounding."""
    wild = random_flow(scale=40.0)
    x = wild._integrate(wild.cent, wild._pid_tensor(0, wild.K))
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    g = np.linspace(0.05, 0.95, 9); hu = np.tile(g, 1)
    assert np.abs(C(wild, 0, hu, np.ones_like(hu)) - hu).max() < 1e-5
    torch.manual_seed(3); net = VelNet(1, 4, CFG["m"], CFG["width"], CFG["depth"], CFG["emb"])
    with torch.no_grad():
        net.mlp[-1].weight.zero_(); net.mlp[-1].bias.fill_(0.2)
    cc = FlowCopula(net.state_dict(), np.zeros((3, 4), np.float32), 1, DEV, n_steps=8)
    x = cc._integrate(cc.cent, cc._pid_tensor(0, 3))
    assert float((x - (cc.wgrid + 0.2).clamp(0, 1)).abs().max()) < 1e-5


def test_pool_truncation_top():
    """A unit's surplus rows (n mod S) are dropped from the top of the u-sorted unit."""
    from flocore.copula.train import TrainingPool
    r = np.random.default_rng(0); n, S = 21, 8
    U = r.random((n, 2)).astype(np.float32); cl = np.zeros(n, np.int64)
    top = TrainingPool(U, cl, 1, [(0, 1)], S, torch.device(DEV))
    kept = set(top.rows.cpu().tolist()); assert len(kept) == 16
    assert kept == set(np.argsort(U[:, 0])[:16].tolist())                      # the 5 largest u are gone
    u_sorted = top.U[top.rows, 0].cpu().numpy(); assert np.all(np.diff(u_sorted) >= 0)   # unit sorted by u


def test_fm24_records_are_refused():
    with pytest.raises(ValueError, match="flow checkpoints only"):
        make_copula({"kind": "fm24", "state": {}}, np.zeros((2, 4), np.float32), 1, DEV)


def test_marginal_small_support_is_exact():
    """A support of <= MAX_ATOMS distinct values is all atoms: a rare integer code keeps its
    mass under equality (STATS posthistorytypeid = 12, share 0.0015 < ATOM_THRESH)."""
    import numpy as np
    from flocore import config
    from flocore.marginals import Marginal
    rng = np.random.default_rng(0)
    x = rng.choice(np.arange(1, 26), size=100_000, p=np.r_[0.9, np.full(23, 0.1 / 24), 0.1 / 24])
    x[:150] = 12                                                  # share 0.0015
    m = Marginal(x)
    assert m.atom_vals.size == 25 and m.cont_mass == 0.0
    p12 = float((m.cdf(12, left=False) - m.cdf(12, left=True))[0])
    assert abs(p12 - np.mean(x == 12)) < 1e-9
    big = Marginal(rng.integers(0, 10_000, 100_000))              # > MAX_ATOMS distinct: residual as before
    assert big.atom_vals.size <= config.MAX_ATOMS and big.cont_mass > 0.5
