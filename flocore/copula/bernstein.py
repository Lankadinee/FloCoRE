"""Bernstein read-out of a tabulated conditional quantile map.

The flow copula gives, for every cluster, the map Q(w | u) = the flow of w under the
velocity field from t = 0 to 1, tabulated at n_s hat nodes in u on an NW-point w grid.
The read-out inverts it on N + 1 v-knots and regrids the v-axis so the v-margin is exact;
the corner C(u, v) = sum_s L_s(u) H_s(v) integrates the hat functions L_s over u, so the
u-margin is exact as well. Everything is float32 (the production read-out).
"""
from __future__ import annotations

import math

import torch

_LB: dict = {}
_HAT: dict = {}


def bern(x, d):
    """(...,) -> (..., d+1) degree-d Bernstein basis (x clamped to [1e-7, 1 - 1e-7])."""
    key = (d, x.device)
    if key not in _LB:
        i = torch.arange(d + 1, dtype=torch.float32, device=x.device)
        l = torch.tensor([math.lgamma(d + 1) - math.lgamma(k + 1) - math.lgamma(d - k + 1) for k in range(d + 1)],
                         device=x.device)
        _LB[key] = (i, l)
    i, l = _LB[key]
    x = x.clamp(1e-7, 1 - 1e-7)[..., None]
    return torch.exp(l + i * torch.log(x) + (d - i) * torch.log1p(-x))


def hat_tabs(n_s, dev):
    """(h, node positions, left / right hat weights), float32."""
    key = (n_s, dev)
    if key not in _HAT:
        h = 1.0 / (n_s - 1); sj = torch.arange(n_s, device=dev, dtype=torch.float32) * h
        mr = torch.ones(n_s, device=dev); mr[0] = 0; mf = torch.ones(n_s, device=dev); mf[-1] = 0
        _HAT[key] = (h, sj, mr * 0.5 * h, mf * h)
    return _HAT[key]


def hat_L(u, tabs):
    """L_s(u) = integral_0^u of the s-th hat function: (Q,) -> (Q, n_s)."""
    h, sj, cr, cf = tabs
    z = (u[:, None] - sj[None, :]) / h
    a = (z + 1).clamp(0, 1); b = z.clamp(0, 1)
    return cr * a * a + cf * (b - 0.5 * b * b)


def regrid(H, w):
    """H (U, n_s, N+1) node CDFs, w (n_s,) hat weights -> (edges, H, cell masses, column masses)."""
    m = (H[..., 1:] - H[..., :-1]).clamp_min(0)
    c = (w[None, :, None] * m).sum(1)
    e = torch.cat([torch.zeros_like(c[:, :1]), torch.cumsum(c, 1)], 1)
    e = e / e[:, -1:]
    return e, H, m, c


def node_vals(G, unit, v):
    """H_s(v) per query from a regrid tuple G: unit (Q,), v (Q,) -> (Q, n_s)."""
    e, H, m, c = G; N = m.shape[-1]; v = v.to(e.dtype)
    k = (torch.searchsorted(e[unit], v[:, None].contiguous())[:, 0] - 1).clamp(0, N - 1)
    e0 = e[unit, k]; f = ((v - e0) / c[unit, k].clamp_min(1e-12)).clamp(0, 1)
    j = torch.arange(H.shape[1], device=v.device)[None, :]
    return H[unit[:, None], j, k[:, None]] + f[:, None] * m[unit[:, None], j, k[:, None]]


@torch.no_grad()
def tables_from_q(q, U, cfg):
    """Tabulated maps q (U * n_s, NW) = Q(w_j | u_s) on the NW-point w grid -> regrid tuple of
    node tables (U units): monotone fix, inversion on N + 1 v-knots, exact v-margin."""
    dev = q.device; tabs = hat_tabs(cfg["n_s"], dev); NW, N = cfg["NW"], cfg["N"]
    dt = q.dtype
    w = torch.linspace(0, 1, NW, device=dev, dtype=dt)
    q = torch.cummax(q, -1).values + torch.linspace(0, 1e-6, NW, device=dev, dtype=dt)
    vk = torch.linspace(0, 1, N + 1, device=dev, dtype=dt).expand(len(q), N + 1).contiguous()
    k = torch.searchsorted(q.contiguous(), vk).clamp(1, NW - 1)
    q0, q1 = q.gather(1, k - 1), q.gather(1, k); f = ((vk - q0) / (q1 - q0).clamp_min(1e-12)).clamp(0, 1)
    H = w[k - 1] + f * (w[k] - w[k - 1])
    H = torch.where(vk <= q[:, :1], torch.zeros_like(H), H); H = torch.where(vk >= q[:, -1:], torch.ones_like(H), H)
    H[:, 0] = 0; H[:, -1] = 1
    return regrid(H.reshape(U, cfg["n_s"], N + 1), hat_L(torch.ones(1, device=dev, dtype=dt), tabs)[0])


@torch.no_grad()
def independence_tables(cfg, dev):
    """Node tables (1 unit) of the independence copula, Q(w | u) = w, read out through the
    Bernstein grid G_ij = j / m like a decoded unit, so the one-row clusters that get them sit
    on the same float path as the decoded clusters (bitwise the v1 tables)."""
    m = cfg["m"]; tabs = hat_tabs(cfg["n_s"], dev); NW = cfg["NW"]
    G = (torch.arange(m + 1, device=dev, dtype=torch.float32) / m).expand(1, m + 1, m + 1)
    w = torch.linspace(0, 1, NW, device=dev)
    q = torch.einsum("si,nij,wj->nsw", bern(tabs[1], m), G, bern(w, m)).reshape(cfg["n_s"], NW)
    return tables_from_q(q, 1, cfg)


def corner(Gd, unit, u, v, tabs):
    """C(u, v) of decoded units: (Q,) each -> (Q,), in the tables' dtype."""
    u = u.to(Gd[0].dtype)
    return (hat_L(u, tabs) * node_vals(Gd, unit, v)).sum(1)
