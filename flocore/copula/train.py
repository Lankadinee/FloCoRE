"""OT flow-matching training of the flow copula: one velocity net per table.

Training rows of one (pair, cluster) unit are sorted by u and cut into chunks of S
consecutive rows; within a chunk the OT coupling between W ~ U(0, 1) and the observed v
is the sorted pairing, so the row with v-rank r gets source point x0 = (r + U) / S
(copula/flow.py: ``flow_loss``). On CUDA the step's sample / forward / backward / clip runs
as one captured CUDA graph (Adam and the schedule stay eager); the eager loop is the
reference and both give bitwise the same net.
"""
from __future__ import annotations

import copy
import threading
import time

import numpy as np
import torch

from .. import config
from ..dependence import jitter_rng, pit_rows
from .flow import flow_loss, make_vel_net

GPU_LOCK = threading.Lock()   # tables train in threads: pool builds, net init (global RNG) and graph
                              # captures (which toggle the process-wide deterministic flag) take turns


class _deterministic:
    def __enter__(self):
        self.prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)

    def __exit__(self, *exc):
        torch.use_deterministic_algorithms(self.prev)


class TrainingPool:
    """Jittered-PIT rows of one table grouped by (pair, cluster) unit: each unit's rows
    sorted by u and truncated to a multiple of S (the top-u surplus is dropped; no chunk
    crosses a unit)."""

    def __init__(self, U, cl, K, ab, S, dev):
        U = torch.tensor(U, device=dev)
        o = np.argsort(cl, kind="stable")
        self.U = U[torch.as_tensor(o, device=dev)]; cl = cl[o]
        size = np.bincount(cl, minlength=K); start = np.concatenate([[0], np.cumsum(size)[:-1]])
        rows, pids, kks = [], [], []
        for p, (ia, ib) in enumerate(ab):
            ok = ~torch.isnan(self.U[:, ia]) & ~torch.isnan(self.U[:, ib])
            for k in range(K):
                s0, n = int(start[k]), int(size[k])
                idx = torch.arange(s0, s0 + n, device=dev)[ok[s0:s0 + n]]
                n2 = (len(idx) // S) * S
                if n2:
                    rows.append(idx[self.U[idx, ia].argsort()][:n2])
                    pids.append(torch.full((n2,), p, device=dev)); kks.append(torch.full((n2,), k, device=dev))
        self.rows, self.pids, self.kks = torch.cat(rows), torch.cat(pids), torch.cat(kks)
        self.a = torch.tensor([a for a, _ in ab], device=dev); self.b = torch.tensor([b for _, b in ab], device=dev)

    def uv(self, j):
        r, p = self.rows[j], self.pids[j]
        return self.U[r, self.a[p]], self.U[r, self.b[p]]


def training_pit(table, cols, frame_values, gmarg, cmarg, alpha, row_cl):
    """(n, len(cols)) float32 jittered PIT of TRAIN_ROWS rows (rng 0), NaN for NULLs;
    returns (U, cluster ids of the sampled rows, the sampled row indices). The dial's
    build-time reference is measured on the same rows and jitter (EXP-073)."""
    n = len(row_cl)
    idx = np.arange(n) if n <= config.TRAIN_ROWS else np.sort(
        np.random.default_rng(0).choice(n, config.TRAIN_ROWS, replace=False))
    cl = np.asarray(row_cl, np.int64)[idx]
    U = np.full((len(idx), len(cols)), np.nan, np.float32)
    for j, c in enumerate(cols):
        v = frame_values(c)[idx]
        ok = ~np.isnan(np.asarray(v, np.float64))
        if ok.any():
            U[ok, j] = pit_rows(gmarg[c], cmarg[c], alpha, v[ok], cl[ok], rng=jitter_rng(table, c))
    return U, cl, idx


def _setup(cent, n_pairs, seed, cfg):
    dev = cent.device
    torch.manual_seed(seed); gen = torch.Generator(device=dev).manual_seed(seed)
    net = make_vel_net(n_pairs, cent.shape[1], cfg).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"])
    return gen, net, opt, sched


def train(pool, cent, n_pairs, seed, cfg=config.FLOW, log=print, graph=None):
    """-> (net in eval mode, train seconds, skipped steps). ``graph`` None: CUDA graph on a
    GPU, the eager loop on CPU; False forces the eager (reference) loop."""
    if graph is None:
        graph = cent.device.type == "cuda"
    return (_train_graph if graph else _train_eager)(pool, cent, n_pairs, seed, cfg, log)


def _train_eager(pool, cent, n_pairs, seed, cfg, log):
    with _deterministic():
        return _eager_loop(pool, cent, n_pairs, seed, cfg, log)


def _eager_loop(pool, cent, n_pairs, seed, cfg, log):
    dev = cent.device
    gen, net, opt, sched = _setup(cent, n_pairs, seed, cfg)
    skipped = 0
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for it in range(cfg["steps"]):
        loss = flow_loss(pool, cent, net, gen, cfg)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(loss) and torch.isfinite(gn):
            opt.step()
        else:
            skipped += 1
        sched.step()
        if (it + 1) % 10000 == 0:
            log(f"    step {it + 1} loss {float(loss):.5f} ({time.time() - t0:.0f}s)")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return net.eval(), time.time() - t0, skipped


def _train_graph(pool, cent, n_pairs, seed, cfg, log, window=1000):
    """The eager loop with the step captured as a CUDA graph (Adam and the schedule stay
    eager, so their arithmetic is unchanged). Finiteness is checked once per window from a
    device flag; a window with a non-finite step is rolled back (net, Adam, schedule,
    generator) and replayed with the per-step check, so skips match the eager loop."""
    dev = cent.device
    with GPU_LOCK, _deterministic():                    # global RNG seeds the init
        gen, net, opt, sched = _setup(cent, n_pairs, seed, cfg)
    params = list(net.parameters())

    def step():
        loss = flow_loss(pool, cent, net, gen, cfg); loss.backward()
        return loss, torch.nn.utils.clip_grad_norm_(params, 1.0)

    stream = torch.cuda.current_stream()
    with GPU_LOCK, _deterministic():                    # kernels are fixed at capture
        warm = copy.deepcopy(net); wgen = torch.Generator(device=dev).manual_seed(seed + 1)
        side = torch.cuda.Stream(); side.wait_stream(stream)
        with torch.cuda.stream(side):                   # kernels / allocator warm-up, off the run
            for _ in range(3):
                warm.zero_grad(set_to_none=True)
                flow_loss(pool, cent, warm, wgen, cfg).backward()
                torch.nn.utils.clip_grad_norm_(warm.parameters(), 1.0)
        stream.wait_stream(side); del warm
        bad = torch.zeros((), dtype=torch.bool, device=dev)
        g = torch.cuda.CUDAGraph(); g.register_generator_state(gen)
        net.zero_grad(set_to_none=True)
        with torch.cuda.graph(g, stream=torch.cuda.Stream(), capture_error_mode="thread_local"):
            loss, gn = step()
            bad |= ~(torch.isfinite(loss) & torch.isfinite(gn))

    skipped, it = 0, 0
    stream.synchronize(); t0 = time.time()
    while it < cfg["steps"]:
        n = min(window, cfg["steps"] - it)
        snap = ([p.detach().clone() for p in params], copy.deepcopy(opt.state_dict()),
                sched.state_dict(), gen.get_state())
        bad.zero_()
        for _ in range(n):
            g.replay(); opt.step(); sched.step()
        if bool(bad):                                   # one host sync per window
            with torch.no_grad():
                for p, x in zip(params, snap[0]):
                    p.copy_(x)
            opt.load_state_dict(snap[1]); sched.load_state_dict(snap[2]); gen.set_state(snap[3])
            for _ in range(n):
                g.replay()
                if torch.isfinite(loss) and torch.isfinite(gn):
                    opt.step()
                else:
                    skipped += 1
                sched.step()
        it += n
        if it % 10000 == 0:
            log(f"    step {it} loss {float(loss):.5f} ({time.time() - t0:.0f}s)")
    stream.synchronize()
    return net.eval(), time.time() - t0, skipped
