"""Flow copula: one amortised velocity field per table, read by n forward-Euler steps.

    v(u, x, t | centroid, pair) = sum_ij V_ij(t) B_i(u) B_j(x),   V = Net(centroid, pair emb, t)

trained by OT-coupled conditional flow matching on the jittered-PIT pool (copula/train.py):
rows of a (pair, cluster) unit sorted by u and cut into chunks of S, x0 = (rank + U) / S,
x1 = v, t ~ U(0, 1), loss E || v(u, x_t, t) - (x1 - x0) ||^2.  At query time the map
Q(w | u) is the flow of w under v from t = 0 to 1 at the n_s u-nodes (FLOW_STEPS projected
Euler steps, deterministic), then the inversion / regrid / hat read-out of
bernstein.tables_from_q.

Decode (``FlowCopula.decode(pid)``): the node tables of pair ``pid`` for all K clusters at
the trained endpoint. Clusters with more than one row are decoded (chunks of DECODE_CHUNK);
the one-row clusters (heavy-key singletons) carry no within-cluster dependence and never
formed a training chunk, so they get the independence tables (EXP-064, decision 0008). On
CUDA the whole decode is captured once as a CUDA graph with a static pair index and
replayed per query, bitwise the eager decode (EXP-059/060).

Read-out (``PairView``): the drift dial enters here, never in the decode. ``C_t`` is the
"mix" family, a mixture of copulas with exact margins at every t in [0, 2]:

    C_t = (1 - t) uv + t C            (t <= 1)
    C_t = (2 - t) C + (t - 1) F       (t  > 1),  F = M or W, the Frechet bound in the
                                                 direction of the trained dependence
so Spearman's rho is exactly linear in t, and the decode is always the t = 1 graph replay.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .. import config
from .bernstein import bern, corner, hat_tabs, independence_tables, tables_from_q

_BINOM: dict = {}


def _binom(m, dev):
    if (m, dev) not in _BINOM:
        _BINOM[(m, dev)] = torch.tensor([math.comb(m, j) for j in range(m + 1)], dtype=torch.float32, device=dev)
    return _BINOM[(m, dev)]


def bern_eval(A, x):
    """sum_j A_j B_j(x) for A (..., m+1) broadcast against x (..., NW) -> (..., NW), by the two-sided
    Horner scheme (r = x / (1 - x) <= 1 on the side used), which never materialises the (..., NW, m+1)
    basis; agrees with (bern(x, m) * A).sum(-1) to float32 rounding (~3e-6)."""
    m = A.shape[-1] - 1
    c = A * _binom(m, A.device)
    x = x.clamp(1e-7, 1 - 1e-7); lo = x <= 0.5
    xs = torch.where(lo, x, 1 - x); xb = 1 - xs; r = xs / xb
    a1 = c[..., m:m + 1].expand_as(x).clone(); a2 = c[..., 0:1].expand_as(x).clone()
    for j in range(m - 1, -1, -1):
        a1 = a1 * r + c[..., j:j + 1]; a2 = a2 * r + c[..., m - j:m - j + 1]
    return torch.where(lo, a1, a2) * xb ** m


import torch._dynamo
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)   # one kernel per decode shape
_bern_eval_cuda = torch.compile(bern_eval, dynamic=False)      # one fused kernel per shape (compiled at warm-up)


def bern_eval_fast(A, x):
    return (_bern_eval_cuda if x.is_cuda else bern_eval)(A, x)


class VelNet(nn.Module):
    """(centroid, pair, t) -> (m+1)^2 velocity coefficients."""

    def __init__(self, n_pairs, dc, m, width, depth, emb):
        super().__init__()
        self.m = m
        self.emb = nn.Embedding(n_pairs, emb)
        d = dc + emb + 1; layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]; d = width
        head = nn.Linear(d, (m + 1) ** 2)
        with torch.no_grad():                                   # start near zero velocity = identity map
            head.weight.mul_(0.01); head.bias.zero_()
        self.mlp = nn.Sequential(*layers, head)

    def coeffs(self, cent, pid, t):
        """(B, dc), (B,), (B,) -> (B, m+1, m+1)"""
        return self.mlp(torch.cat([cent, self.emb(pid), t[:, None]], 1)).view(-1, self.m + 1, self.m + 1)

    def vel_chunks(self, cent, pid, u, x, t):
        """training: cent (C, dc), pid (C,), u / x / t (C, S) -> (C, S)"""
        V = self.coeffs(cent, pid, t[:, 0])
        return torch.einsum("csi,cij,csj->cs", bern(u, self.m), V, bern(x, self.m))

    @torch.no_grad()
    def vel_grid(self, cent, pid, us, x, t):
        """decode: cent (K, dc), pid (K,) long, us (n_s,), x (K, n_s, NW), t float -> (K, n_s, NW)"""
        K = len(x)
        V = self.coeffs(cent, pid, torch.full((K,), float(t), device=x.device))
        A = torch.einsum("si,kij->ksj", bern(us, self.m), V)                      # (K, n_s, m+1)
        return bern_eval_fast(A, x)


def make_vel_net(n_pairs, dc, cfg):
    return VelNet(n_pairs, dc, cfg["m"], cfg["width"], cfg["depth"], cfg["emb"])


def flow_loss(pool, cent, net, gen, cfg):
    """One minibatch: sample chunks, OT pairing, t ~ U(0, 1) per chunk, velocity regression."""
    dev = cent.device; S = cfg["S"]; nc = cfg["batch"] // S
    j = (torch.randint(0, len(pool.rows) // S, (nc,), device=dev, generator=gen)[:, None] * S
         + torch.arange(S, device=dev)).reshape(-1)
    u, v = pool.uv(j); u, v = u.view(nc, S), v.view(nc, S)
    kk, pid = pool.kks[j[::S]], pool.pids[j[::S]]
    r = v.argsort(1).argsort(1).float()
    x0 = (r + torch.rand(r.shape, device=dev, generator=gen)) / S           # OT pairing = sorting
    t = torch.rand(nc, 1, device=dev, generator=gen).expand(nc, S)
    xt = (1 - t) * x0 + t * v
    return ((net.vel_chunks(cent[kk], pid, u, xt, t) - (v - x0)) ** 2).mean()


def _frechet_M(u, v):
    return torch.minimum(u, v)


def _frechet_W(u, v):
    return torch.clamp(u + v - 1, min=0.0)


class FlowCopula:
    """A table's trained velocity net + cluster centroids (+ rows per cluster).

    ``decode(pid)`` -> node tables of pair ``pid`` for all K clusters at the trained endpoint;
    ``view(pid, t)`` -> the query read-out at dial position t; ``frechet[pid]`` -> the Frechet
    bound a dial above t = 1 moves toward (M for positive trained dependence, W for negative)."""

    def __init__(self, state_dict, cent, n_pairs, dev, cfg=config.FLOW, weights=None, n_steps=None):
        self.cfg, self.dev = cfg, torch.device(dev)
        self.cent = torch.as_tensor(np.asarray(cent), dtype=torch.float32, device=self.dev)
        self.K, self.n_pairs = len(self.cent), int(n_pairs)
        self.w = np.ones(self.K) if weights is None else np.asarray(weights, np.float64)   # rows per cluster
        self.net = make_vel_net(n_pairs, self.cent.shape[1], cfg).to(self.dev)
        self.net.load_state_dict(state_dict); self.net.eval()
        self.tabs = hat_tabs(cfg["n_s"], self.dev)
        self.kk = torch.arange(self.K, device=self.dev)
        self.n_steps = int(config.FLOW_STEPS if n_steps is None else n_steps)
        self.wgrid = torch.linspace(0, 1, cfg["NW"], device=self.dev)
        # decoded clusters: those with more than one row (no weights given: every cluster)
        act = np.arange(self.K) if weights is None else np.flatnonzero(self.w > 1)
        self.act = torch.as_tensor(act, device=self.dev)
        self._ident = independence_tables(cfg, self.dev)
        self._decode_eager(self._pid_tensor(0, self.K))        # warm-up: compiles the fused kernel for this K
        self._graph = None
        if self.dev.type == "cuda":                             # device dispatch, fixed at construction
            self._graph_setup()
        self.frechet = {p: (_frechet_M if self._positive(p) else _frechet_W) for p in range(self.n_pairs)}

    # ---- decode -------------------------------------------------------------------------
    def _pid_tensor(self, pid, n):
        return pid if torch.is_tensor(pid) else torch.full((n,), int(pid), device=self.dev)

    def _integrate(self, cent, pidk):
        """Flow of the w-grid from time 0 to 1 under v(u_s, x, t): n_steps forward-Euler steps,
        each projected onto [0, 1] (the training path x_t never leaves it; EXP-065)."""
        n = self.n_steps; h = 1.0 / n
        x = self.wgrid[None, None, :].expand(len(cent), self.cfg["n_s"], -1).clone()
        us = self.tabs[1]
        for s in range(n):
            x = (x + h * self.net.vel_grid(cent, pidk, us, x, s * h)).clamp(0, 1)
        return x

    @torch.no_grad()
    def _decode_eager(self, pidt):
        """pidt (K,) long: the pair index per cluster. Decodes the active clusters in chunks and
        scatters them into full-K tables whose other rows are the independence tables."""
        parts = []
        for i in range(0, len(self.act), config.DECODE_CHUNK):
            k = self.act[i:i + config.DECODE_CHUNK]; cent = self.cent[k]
            x = self._integrate(cent, pidt[k])
            parts.append(tables_from_q(x.reshape(len(cent) * self.cfg["n_s"], -1), len(cent), self.cfg))
        out = []
        for j, I in enumerate(self._ident):
            T = I.expand(self.K, *I.shape[1:]).clone()
            if parts:
                T[self.act] = torch.cat([p[j] for p in parts])
            out.append(T)
        return tuple(out)

    def _graph_setup(self):
        """Capture the endpoint decode as one CUDA graph with a static pair index; ``decode``
        fills the index and replays it. The captured ops are the eager ops in the eager order
        on static shapes, so the replay is bitwise equal to ``_decode_eager``."""
        self._gpid = torch.zeros(self.K, dtype=torch.long, device=self.dev)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):                              # warm-up on a side stream (allocator, kernels)
                self._decode_eager(self._gpid)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._gout = self._decode_eager(self._gpid)
        self._graph = g

    @torch.no_grad()
    def decode(self, pid):
        if self._graph is None:                             # CPU: eager
            return self._decode_eager(self._pid_tensor(pid, self.K))
        self._gpid.fill_(int(pid))
        self._graph.replay()
        return tuple(o.clone() for o in self._gout)        # a query may hold several pairs' tables

    # ---- read-out -----------------------------------------------------------------------
    def view(self, pid, t=1.0):
        return PairView(self, pid, t)

    @torch.no_grad()
    def _positive(self, pid, n=41):
        """Direction of the trained dependence of pair pid: row-weighted mean of the per-cluster
        int int C at t = 1 against 1/4 (independence). Row weights matter: the heavy-key singleton
        clusters are the majority of clusters and carry no dependence."""
        Gd = self.decode(pid)
        g = torch.linspace(0, 1, n, device=self.dev)
        uu, vv = torch.meshgrid(g, g, indexing="ij"); X = uu.numel()
        C = corner(Gd, self.kk.repeat_interleave(X), uu.reshape(-1).repeat(self.K), vv.reshape(-1).repeat(self.K), self.tabs)
        cK = C.reshape(self.K, X).mean(1).double().cpu().numpy()
        return float(cK @ self.w / max(self.w.sum(), 1e-12)) >= 0.25

    def sign(self, pid):
        return 1.0 if self.frechet[pid] is _frechet_M else -1.0


class PairView:
    """One query's decoded pair at dial position t: ``cdf_lookup_multi(U (N, 2), cl (N,))`` =
    C_t(u, v) of cluster cl, U in the stored (a < b) orientation.

    C_t = a uv + b C + c F with (a, b, c) = (1 - t, t, 0) for t <= 1 and (0, 2 - t, t - 1) above;
    at t = 1 that is C exactly (0 uv + 1 C + 0 F), so the endpoint read-out is unchanged."""

    def __init__(self, cop, pid, t=1.0):
        t = float(t)
        if not 0.0 <= t <= 2.0:
            raise ValueError(f"dial position must be in [0, 2], got {t}")
        self.cop, self.pid, self.t = cop, int(pid), t
        self.Gd = cop.decode(self.pid)
        self.F = cop.frechet[self.pid]
        self.a, self.b, self.c = max(1.0 - t, 0.0), 1.0 - abs(1.0 - t), max(t - 1.0, 0.0)

    def cdf_lookup_multi(self, U, cl):
        c = self.cop
        U = np.atleast_2d(np.asarray(U, np.float64))
        ut = torch.as_tensor(U[:, 0], dtype=torch.float64, device=c.dev)    # corner() casts to the tables' dtype
        vt = torch.as_tensor(U[:, 1], dtype=torch.float64, device=c.dev)
        unit = torch.as_tensor(np.asarray(cl), device=c.dev).long()
        C = corner(self.Gd, unit, ut, vt, c.tabs).double()
        return (self.a * ut * vt + self.b * C + self.c * self.F(ut, vt)).cpu().numpy()


def make_copula(fm, cent, n_pairs, dev, weights=None):
    """The copula object of a table record's ``fm`` entry (a flow net; FM-24 records are refused)."""
    if fm.get("kind", "flow") != "flow":
        raise ValueError(f"FloCoRE v2 reads flow checkpoints only (got copula kind {fm.get('kind')!r})")
    return FlowCopula(fm["state"], cent, n_pairs, dev, weights=weights)
