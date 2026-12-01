"""CUDA-graph flow training == the eager loop, bitwise (incl. skipped non-finite steps)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from flocore import config
from flocore.copula.train import TrainingPool, _train_eager, _train_graph

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
CFG = dict(config.FLOW, steps=400, batch=1024)


def pool(n_inf=0, K=4, n=6000, seed=0):
    r = np.random.default_rng(seed)
    z = r.normal(size=(n, 3)); z[:, 1] = 0.7 * z[:, 0] + 0.7 * z[:, 1]
    U = (np.argsort(np.argsort(z, 0), 0) + 0.5) / n
    U = U.astype(np.float32)
    if n_inf:
        U[r.choice(n, n_inf, replace=False), 1] = np.inf      # kept by the pool, poisons a step
    cl = r.integers(0, K, n)
    cent = torch.as_tensor(r.normal(size=(K, 3)), dtype=torch.float32, device="cuda")
    return TrainingPool(U, cl, K, [(0, 1), (1, 2)], CFG["S"], torch.device("cuda")), cent


def run(fn, p, cent, **kw):
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        net, _, skipped = fn(p, cent, 2, 1234, CFG, lambda *_: None, **kw)
    finally:
        torch.use_deterministic_algorithms(False)
    return net.state_dict(), skipped


@pytest.mark.parametrize("n_inf,window", [(0, 1000), (0, 64), (3, 64), (3, 1000)])
def test_graph_equals_eager(n_inf, window):
    p, cent = pool(n_inf)
    a, sa = run(_train_eager, p, cent)
    b, sb = run(_train_graph, p, cent, window=window)
    assert sa == sb
    if n_inf:
        assert sa > 0                                             # the rollback path ran
    assert all(torch.equal(a[k], b[k]) for k in a)
