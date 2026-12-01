"""Gaussian-copula CoLSE for global (root / tiny) tables: closed-form bivariate-normal
inclusion-exclusion for d = 2, the recursive Schur-complement CoLSE for d >= 3."""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr
from scipy.stats import multivariate_normal, norm

EPSILON = 1e-10
_TWOPI = 2.0 * np.pi
_GL_X, _GL_W = leggauss(20)          # 20-point Gauss–Legendre on [-1, 1]


# --------------------------------------------------------------------------- #
# Bivariate-normal helpers (scalar; used by within_copula only for |r|>=0.925)
# --------------------------------------------------------------------------- #
def _bvn_cdf(z1: float, z2: float, r: float) -> float:
    """P(Z1<=z1, Z2<=z2) for a standard bivariate normal with correlation r."""
    r = float(np.clip(r, -0.999999, 0.999999))
    return float(multivariate_normal(mean=[0.0, 0.0],
                                     cov=[[1.0, r], [r, 1.0]],
                                     allow_singular=True).cdf([z1, z2]))


def _bvnu(h: float, k: float, r: float) -> float:
    """P(Z1>h, Z2>k) = 1 - Φ(h) - Φ(k) + Φ₂(h,k;r)."""
    return float(norm.cdf(-h) + norm.cdf(-k) - 1.0 + _bvn_cdf(h, k, r))


# --------------------------------------------------------------------------- #
# Gaussian-copula plumbing.
# --------------------------------------------------------------------------- #
def _enforce_psd(S: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    _S = 0.5 * (S + S.T)
    w, V = np.linalg.eigh(_S)
    return (V * np.maximum(w, eps)) @ V.T


def covarience_value(*args, **kwargs) -> np.ndarray:
    """Covariance/PSD matrix S -> correlation matrix R (diag=1)."""
    S = np.asarray(kwargs.get("S"), dtype=np.float64)
    S = _enforce_psd(S)
    std = np.sqrt(np.clip(np.diag(S), 1e-8, None))
    R = S / np.outer(std, std)
    np.fill_diagonal(R, 1.0)
    return R


def get_copula(covv, cdf1, cdf2) -> float:
    """Gaussian copula CDF C(u,v) with correlation `covv` (2x2). Accepts u in
    [0,1] (copula args) or z (Gaussian quantiles), auto-mapped via Φ."""
    S = _enforce_psd(np.asarray(covv, dtype=np.float64))
    eps = 1e-10

    def to_u(x: float) -> float:
        x = float(x)
        if 0.0 <= x <= 1.0:
            return min(1.0 - eps, max(eps, x))
        return min(1.0 - eps, max(eps, float(norm.cdf(x))))

    z1 = float(norm.ppf(to_u(cdf1)))
    z2 = float(norm.ppf(to_u(cdf2)))
    return _bvn_cdf(z1, z2, float(S[0, 1]) / np.sqrt(S[0, 0] * S[1, 1] + 1e-12))


def _var_id(x) -> int:
    if isinstance(x, str):
        return int(x.split("_")[0]) - 1
    return int(x[0]) - 1


def part_of_s(S, a, b, cond=None) -> np.ndarray:
    """2x2 (conditional) covariance for variables a, b. With `cond` -> Schur
    complement Σ_ab − Σ_aK Σ_KK^{-1} Σ_Kb."""
    i, j = _var_id(a), _var_id(b)
    if cond is None or (isinstance(cond, (list, tuple)) and len(cond) == 0):
        return S[np.ix_([i, j], [i, j])]
    if not isinstance(cond, (list, tuple)):
        cond = [cond]
    K = [_var_id(c) for c in cond]
    S_ij = S[np.ix_([i, j], [i, j])]
    S_iK = S[np.ix_([i, j], K)]
    S_KK = S[np.ix_(K, K)]
    S_Kj = S[np.ix_(K, [i, j])]
    return S_ij - S_iK @ np.linalg.pinv(S_KK) @ S_Kj


def _pkey(*args) -> str:
    vals = []
    for a in args:
        if isinstance(a, (list, tuple)):
            vals.extend(a)
        else:
            vals.append(a)
    return ",".join(sorted(str(v) for v in vals))


def predict_coupla_colse(S, lb_ub_list, column_list=None):
    """P[U ∈ rectangle] under GaussianCopula(S), u-space bounds interleaved in
    `lb_ub_list` = [lo1,hi1,lo2,hi2,...]."""
    S = np.asarray(S, dtype=np.float64)
    p_values: dict = {}
    cache: dict = {}

    d = len(lb_ub_list) // 2
    if column_list is None:
        column_list = [i + 1 for i in range(d)]

    def get_cdf_value(name):
        col, bound = str(name).split("_")
        idx = column_list.index(int(col))
        return lb_ub_list[(1 if bound == "ub" else 0) + idx * 2]

    if len(lb_ub_list) == 4:
        R = covarience_value(S=S)
        ll = get_copula(R, lb_ub_list[0], lb_ub_list[2])
        lh = get_copula(R, lb_ub_list[0], lb_ub_list[3])
        hl = get_copula(R, lb_ub_list[1], lb_ub_list[2])
        hh = get_copula(R, lb_ub_list[1], lb_ub_list[3])
        ce = ll + hh - lh - hl
        return ce if ce > 0 else EPSILON

    it_left = f"{column_list[0]}"
    it_middle = [f"{i}" for i in column_list[1:-1]]
    it_right = f"{column_list[-1]}"

    def compute(left_bound, middle_bound, right_bound, level=0):
        if len(middle_bound) == 1:
            mv = middle_bound[0]
            m_lb, m_ub = f"{mv}_lb", f"{mv}_ub"
            c_ll = cache.get(_pkey(left_bound, m_lb))
            if c_ll is None:
                c_ll = get_copula(covarience_value(S=part_of_s(S, left_bound, m_lb)),
                                  get_cdf_value(left_bound), get_cdf_value(m_lb))
                cache[_pkey(left_bound, m_lb)] = c_ll
            c_lr = cache.get(_pkey(left_bound, m_ub))
            if c_lr is None:
                c_lr = get_copula(covarience_value(S=part_of_s(S, left_bound, m_ub)),
                                  get_cdf_value(left_bound), get_cdf_value(m_ub))
                cache[_pkey(left_bound, m_ub)] = c_lr
            c_rl = cache.get(_pkey(right_bound, m_lb))
            if c_rl is None:
                c_rl = get_copula(covarience_value(S=part_of_s(S, right_bound, m_lb)),
                                  get_cdf_value(right_bound), get_cdf_value(m_lb))
                cache[_pkey(right_bound, m_lb)] = c_rl
            c_rr = cache.get(_pkey(right_bound, m_ub))
            if c_rr is None:
                c_rr = get_copula(covarience_value(S=part_of_s(S, right_bound, m_ub)),
                                  get_cdf_value(right_bound), get_cdf_value(m_ub))
                cache[_pkey(right_bound, m_ub)] = c_rr

            left_diff = c_lr - c_ll
            right_diff = c_rr - c_rl
            mid_p = get_cdf_value(m_ub) - get_cdf_value(m_lb)
            p_values[_pkey(f"{mv}")] = mid_p
            p_values[_pkey([left_bound, mv])] = left_diff
            p_values[_pkey([mv, right_bound])] = right_diff
            mid_p = mid_p if mid_p > 0 else EPSILON
            return get_copula(
                covarience_value(S=part_of_s(S, left_bound, right_bound, cond=[mv])),
                left_diff / mid_p, right_diff / mid_p)

        # recursive case (|middle| > 1)
        l_middle = middle_bound[:-1]
        right_column = middle_bound[-1]
        ll_rb, lr_rb = f"{right_column}_lb", f"{right_column}_ub"
        f1_p1 = cache.get(_pkey(left_bound, l_middle, ll_rb))
        if f1_p1 is None:
            f1_p1 = compute(left_bound, l_middle, ll_rb, level + 1)
            cache[_pkey(left_bound, l_middle, ll_rb)] = f1_p1
        f1_p2 = cache.get(_pkey(left_bound, l_middle, lr_rb))
        if f1_p2 is None:
            f1_p2 = compute(left_bound, l_middle, lr_rb, level + 1)
            cache[_pkey(left_bound, l_middle, lr_rb)] = f1_p2
        value, bound = lr_rb.split("_")
        if bound == "ub":
            p_values[_pkey(l_middle, value)] = (p_values[_pkey(l_middle, f"{value}_ub")]
                                                - p_values[_pkey(l_middle, f"{value}_lb")])
        f1_p3_m = p_values[_pkey(l_middle)]
        f1_p3_d = p_values[_pkey(middle_bound)]
        p_values[_pkey(middle_bound, left_bound)] = (f1_p1 - f1_p2) * f1_p3_m
        f1_p3_d = f1_p3_d if f1_p3_d > 0 else EPSILON
        f1 = (f1_p2 - f1_p1) * f1_p3_m / f1_p3_d

        r_middle = middle_bound[1:]
        left_column = middle_bound[0]
        rl_lb, rr_lb = f"{left_column}_lb", f"{left_column}_ub"
        f2_p1 = cache.get(_pkey(rl_lb, r_middle, right_bound))
        if f2_p1 is None:
            f2_p1 = compute(rl_lb, r_middle, right_bound, level + 1)
            cache[_pkey(rl_lb, r_middle, right_bound)] = f2_p1
        f2_p2 = cache.get(_pkey(rr_lb, r_middle, right_bound))
        if f2_p2 is None:
            f2_p2 = compute(rr_lb, r_middle, right_bound, level + 1)
            cache[_pkey(rr_lb, r_middle, right_bound)] = f2_p2
        f2_p3_m = p_values[_pkey(r_middle)]
        f2_p3_d = p_values[_pkey(middle_bound)]
        p_values[_pkey(middle_bound, right_bound)] = (f2_p2 - f2_p1) * f2_p3_m
        f2_p3_d = f2_p3_d if f2_p3_d > 0 else EPSILON
        f2 = (f2_p2 - f2_p1) * f2_p3_m / f2_p3_d

        value, bound = right_bound.split("_")
        if bound == "ub":
            p_values[_pkey(middle_bound, value)] = (p_values[_pkey(middle_bound, f"{value}_ub")]
                                                    - p_values[_pkey(middle_bound, f"{value}_lb")])
        return get_copula(
            covarience_value(S=part_of_s(S, left_bound, right_bound, cond=middle_bound)),
            f1, f2)

    result = 0.0
    for idx, pair in enumerate([["lb", "lb"], ["lb", "ub"], ["ub", "ub"], ["ub", "lb"]]):
        value = compute(f"{it_left}_{pair[0]}", list(it_middle), f"{it_right}_{pair[1]}")
        result += ((-1) ** idx) * value
    return result * p_values[_pkey(it_middle)]


def _rect(sigma, lo_u, hi_u):
    """Scalar d >= 3 rectangle mass under GaussianCopula(sigma) (clamped, >= EPSILON)."""
    lo_u = np.clip(np.asarray(lo_u, np.float64).ravel(), EPSILON, 1.0 - EPSILON)
    hi_u = np.clip(np.asarray(hi_u, np.float64).ravel(), EPSILON, 1.0 - EPSILON)
    if np.any(np.maximum(hi_u - lo_u, 0.0) <= 0.0):
        return EPSILON
    lb_ub = np.empty(2 * len(lo_u)); lb_ub[0::2] = lo_u; lb_ub[1::2] = hi_u
    val = predict_coupla_colse(np.asarray(sigma, np.float64), lb_ub.tolist(), list(range(1, len(lo_u) + 1)))
    return EPSILON if val is None or not np.isfinite(val) else float(max(val, EPSILON))


def _bvnu_vec(h: np.ndarray, k: np.ndarray, r: float) -> np.ndarray:
    """Vectorised P(Z1>h, Z2>k) for arrays h,k and scalar correlation r.

    Mirrors `copula_logic._bvnu` (Drezner–Wesolowsky, 20-pt Gauss–Legendre) for
    the common |r|<0.925 branch; defers to the exact scalar routine otherwise.
    """
    h = np.asarray(h, np.float64); k = np.asarray(k, np.float64)
    if abs(r) < 0.925:
        hk = h * k
        hs = (h * h + k * k) / 2.0
        asr = np.arcsin(r)
        sn = np.sin(asr * (_GL_X + 1.0) / 2.0)                      # (20,)
        E = np.exp((sn[:, None] * hk[None, :] - hs[None, :]) / (1.0 - sn[:, None] ** 2))
        bvn = (_GL_W[:, None] * E).sum(0) * asr / (2.0 * _TWOPI) + ndtr(-h) * ndtr(-k)
        return np.clip(bvn, 0.0, 1.0)
    return np.array([_bvnu(float(hi), float(ki), r) for hi, ki in zip(h, k)])


def _bvn_cdf_vec(z1: np.ndarray, z2: np.ndarray, r: float) -> np.ndarray:
    """Vectorised standard bivariate-normal CDF P(Z1<=z1, Z2<=z2; r)."""
    z1 = np.asarray(z1, np.float64); z2 = np.asarray(z2, np.float64)
    if abs(r) < 1e-15:
        return ndtr(z1) * ndtr(z2)
    if r > 1.0 - 1e-12:
        return ndtr(np.minimum(z1, z2))
    if r < -1.0 + 1e-12:
        return np.clip(ndtr(z1) + ndtr(z2) - 1.0, 0.0, 1.0)
    return _bvnu_vec(-z1, -z2, r)                                   # = bvnu(-z1,-z2,r)


def colse_d2_batch(rho: float, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """P[U ∈ rectangle] under GaussianCopula([[1,rho],[rho,1]]) for N keys.

    `lo`, `hi` are (N,2) u-space bounds. Returns (N,) probabilities — identical
    to `predict_coupla_colse` at d=2 (inclusion–exclusion of the BVN CDF).
    """
    lo = np.clip(np.asarray(lo, np.float64), EPSILON, 1.0 - EPSILON)
    hi = np.clip(np.asarray(hi, np.float64), EPSILON, 1.0 - EPSILON)
    zlo = norm.ppf(lo); zhi = norm.ppf(hi)
    ll = _bvn_cdf_vec(zlo[:, 0], zlo[:, 1], rho)
    lh = _bvn_cdf_vec(zlo[:, 0], zhi[:, 1], rho)
    hl = _bvn_cdf_vec(zhi[:, 0], zlo[:, 1], rho)
    hh = _bvn_cdf_vec(zhi[:, 0], zhi[:, 1], rho)
    return np.clip(hh - lh - hl + ll, 0.0, 1.0)


def colse_rect_batch(R: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Generic d-dim CoLSE per key, vectorised over keys.

    d==1 -> marginal width (CoLSE at d=1); d==2 -> closed-form BVN inclusion–
    exclusion (== `predict_coupla_colse`); d>=3 -> scalar recursion looped.
    """
    N, d = lo.shape
    if d == 1:
        return np.clip(hi[:, 0] - lo[:, 0], 0.0, 1.0)
    if d == 2:
        return colse_d2_batch(float(R[0, 1]), lo, hi)
    out = np.empty(N, np.float64)
    for i in range(N):
        out[i] = _rect(R, lo[i], hi[i])
    return out
