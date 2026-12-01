"""CoLSE rectangle probability with a pluggable bivariate copula.

CoLSE decomposes a d-dimensional rectangle probability into a recursion whose only
primitive is a pairwise copula CDF; conditioning is carried by CoLSE's normalised
h-function arguments and the 4-sign inclusion-exclusion telescoping. ``pair_cdf`` is the
flow pair copula of that column pair (u * v for an ungated pair). Everything is
vectorised over the K clusters of a table.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-10


def colse_fm_prob(pair_cdf, lb_ub_list, column_list=None):
    """P[U in rectangle] via CoLSE with ``pair_cdf(col_i, col_j, u, v)`` as the bivariate
    copula; ``lb_ub_list`` = [lo_1, hi_1, lo_2, hi_2, ...], arrays vectorised over clusters;
    ``column_list`` = 1-based column ids in that order."""
    d = len(lb_ub_list) // 2
    if column_list is None:
        column_list = [i + 1 for i in range(d)]

    if d == 1:
        return np.clip(lb_ub_list[1] - lb_ub_list[0], EPS, None)

    p_values: dict[str, np.ndarray] = {}
    cache: dict[str, np.ndarray] = {}

    def pkey(*args) -> str:
        vals = []
        for a in args:
            if isinstance(a, (list, tuple)):
                vals.extend(a)
            else:
                vals.append(a)
        return ",".join(sorted(str(v) for v in vals))

    def get_cached(*args):
        return cache.get(pkey(*args))

    def store(*args, value):
        cache[pkey(*args)] = value

    def cid(name) -> int:
        return int(str(name).split("_")[0])

    def cdf_val(name):
        column_id, bound = str(name).split("_")
        column_index = column_list.index(int(column_id))
        add = 1 if bound == "ub" else 0
        return lb_ub_list[add + column_index * 2]

    def join(left_bound, middle_bound, right_bound, h_left, h_right):
        """P[U_L <= l, U_R <= r | middle columns in their boxes] (simplifying assumption)."""
        return pair_cdf(cid(left_bound), cid(right_bound), h_left, h_right)

    # d == 2: 4-corner inclusion–exclusion of the pair copula CDF.
    if d == 2:
        c0, c1 = column_list[0], column_list[1]
        lo0, hi0, lo1, hi1 = lb_ub_list[0], lb_ub_list[1], lb_ub_list[2], lb_ub_list[3]
        ll = pair_cdf(c0, c1, lo0, lo1)
        lh = pair_cdf(c0, c1, lo0, hi1)
        hl = pair_cdf(c0, c1, hi0, lo1)
        hh = pair_cdf(c0, c1, hi0, hi1)
        return np.clip(hh - lh - hl + ll, EPS, None)

    it_left = f"{column_list[0]}"
    it_middle = [f"{i}" for i in column_list[1:-1]]
    it_right = f"{column_list[-1]}"

    def compute(left_bound, middle_bound, right_bound):
        if len(middle_bound) == 1:
            mv = middle_bound[0]
            m_lb, m_ub = f"{mv}_lb", f"{mv}_ub"
            cl, cr, cm = cid(left_bound), cid(right_bound), int(mv)

            cop_ll = get_cached(left_bound, m_lb)
            if cop_ll is None:
                cop_ll = pair_cdf(cl, cm, cdf_val(left_bound), cdf_val(m_lb))
                store(left_bound, m_lb, value=cop_ll)
            cop_lr = get_cached(left_bound, m_ub)
            if cop_lr is None:
                cop_lr = pair_cdf(cl, cm, cdf_val(left_bound), cdf_val(m_ub))
                store(left_bound, m_ub, value=cop_lr)
            cop_rl = get_cached(right_bound, m_lb)
            if cop_rl is None:
                cop_rl = pair_cdf(cr, cm, cdf_val(right_bound), cdf_val(m_lb))
                store(right_bound, m_lb, value=cop_rl)
            cop_rr = get_cached(right_bound, m_ub)
            if cop_rr is None:
                cop_rr = pair_cdf(cr, cm, cdf_val(right_bound), cdf_val(m_ub))
                store(right_bound, m_ub, value=cop_rr)

            left_diff = cop_lr - cop_ll
            right_diff = cop_rr - cop_rl
            mid_p = cdf_val(m_ub) - cdf_val(m_lb)

            p_values[pkey(f"{mv}")] = mid_p
            p_values[pkey([left_bound, mv])] = left_diff
            p_values[pkey([mv, right_bound])] = right_diff

            mid_p_s = np.maximum(mid_p, EPS)
            h_left = np.clip(left_diff / mid_p_s, 0.0, 1.0)
            h_right = np.clip(right_diff / mid_p_s, 0.0, 1.0)
            return join(left_bound, middle_bound, right_bound, h_left, h_right)

        # ---- recursive case (|middle| > 1) -------------------------------- #
        # left bound: peel the last middle column
        l_middle = middle_bound[:-1]
        right_col = middle_bound[-1]
        ll_rb, lr_rb = f"{right_col}_lb", f"{right_col}_ub"

        f1_p1 = get_cached(left_bound, l_middle, ll_rb)
        if f1_p1 is None:
            f1_p1 = compute(left_bound, l_middle, ll_rb)
            store(left_bound, l_middle, ll_rb, value=f1_p1)
        f1_p2 = get_cached(left_bound, l_middle, lr_rb)
        if f1_p2 is None:
            f1_p2 = compute(left_bound, l_middle, lr_rb)
            store(left_bound, l_middle, lr_rb, value=f1_p2)

        value, bound = lr_rb.split("_")
        if bound == "ub":
            p_values[pkey(l_middle, value)] = (p_values[pkey(l_middle, f"{value}_ub")]
                                               - p_values[pkey(l_middle, f"{value}_lb")])
        f1_p3_m = p_values[pkey(l_middle)]
        f1_p3_d = p_values[pkey(middle_bound)]
        p_values[pkey(middle_bound, left_bound)] = (f1_p1 - f1_p2) * f1_p3_m
        f1 = np.clip((f1_p2 - f1_p1) * f1_p3_m / np.maximum(f1_p3_d, EPS), 0.0, 1.0)

        # right bound: peel the first middle column
        r_middle = middle_bound[1:]
        left_col = middle_bound[0]
        rl_lb, rr_lb = f"{left_col}_lb", f"{left_col}_ub"

        f2_p1 = get_cached(rl_lb, r_middle, right_bound)
        if f2_p1 is None:
            f2_p1 = compute(rl_lb, r_middle, right_bound)
            store(rl_lb, r_middle, right_bound, value=f2_p1)
        f2_p2 = get_cached(rr_lb, r_middle, right_bound)
        if f2_p2 is None:
            f2_p2 = compute(rr_lb, r_middle, right_bound)
            store(rr_lb, r_middle, right_bound, value=f2_p2)

        f2_p3_m = p_values[pkey(r_middle)]
        f2_p3_d = p_values[pkey(middle_bound)]
        p_values[pkey(middle_bound, right_bound)] = (f2_p2 - f2_p1) * f2_p3_m
        f2 = np.clip((f2_p2 - f2_p1) * f2_p3_m / np.maximum(f2_p3_d, EPS), 0.0, 1.0)

        value, bound = right_bound.split("_")
        if bound == "ub":
            p_values[pkey(middle_bound, value)] = (p_values[pkey(middle_bound, f"{value}_ub")]
                                                   - p_values[pkey(middle_bound, f"{value}_lb")])

        return join(left_bound, middle_bound, right_bound, f1, f2)

    result = 0.0
    for idx, pair in enumerate([["lb", "lb"], ["lb", "ub"], ["ub", "ub"], ["ub", "lb"]]):
        value = compute(f"{it_left}_{pair[0]}", list(it_middle), f"{it_right}_{pair[1]}")
        result = result + ((-1) ** idx) * value
    final = result * p_values[pkey(it_middle)]
    return np.clip(final, EPS, None)
