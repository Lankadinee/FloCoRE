"""The rich/key clustering gate (EXP-071): score semantics and auto == explicit choice, bitwise."""
from __future__ import annotations

import numpy as np
import pandas as pd

from flocore import clustering as C, config


class TP:
    EXCLUDE_ATTRS = frozenset()

    def __init__(self, parent, child):
        self.tables = {"parent": parent, "child": child}
        self.KEYS = {"parent": ["pid"], "child": ["pid"]}
        self.FK_FEATS = {"child": [("pid", "parent", "pid", [])]}


def make(corr, n=5000, seed=0):
    r = np.random.default_rng(seed)
    fan = np.rint(np.exp(r.normal(2.0, 1.2, n))).astype(int)            # log-normal fan-out, heavy tail
    attr = fan * corr + r.normal(0, 1, n) * (1 - corr) * fan.std()        # corr=1: monotone in fan-out
    attr = np.round(attr, 1)                                              # <= 20 % distinct: passes attr_cols
    parent = pd.DataFrame(dict(pid=np.arange(n), a=attr, b=np.round(r.normal(size=n), 1), c=r.integers(0, 5, n)))
    child = pd.DataFrame(dict(pid=np.repeat(np.arange(n), fan), x=r.normal(size=fan.sum())))
    return TP(parent, child)


def test_score_zero_without_edges():
    tp = make(1.0)
    s, det = C.rich_gate_score(tp, "child")
    assert s == 0.0 and det["edges"] == 0


def test_score_orders_by_correlation():
    s1, d1 = C.rich_gate_score(make(1.0), "parent")
    s0, d0 = C.rich_gate_score(make(0.0), "parent")
    assert d1["rho"]["a"] > 0.95 and d1["skew"] > 1          # 'a' monotone in fan-out (ties from rounding)
    assert s1 > s0 and s1 > config.RICH_GATE_THRESH and d1["attrs"] == 3


def test_rank_corr():
    x = np.arange(100.0)
    assert abs(C._rank_corr(x, x) - 1) < 1e-12 and abs(C._rank_corr(x, -x) - 1) < 1e-12
    assert C._rank_corr(x, np.ones(100)) == 0.0
    assert C._rank_corr(x, np.repeat([0, 1], 50)) < 0.9       # tie-averaged: a 2-level column is not a perfect rank match


def test_auto_equals_explicit_bitwise():
    for corr, want in ((1.0, "rich"), (0.0, "key")):
        tp = make(corr)
        s, _ = C.rich_gate_score(tp, "parent")
        assert (s > config.RICH_GATE_THRESH) == (want == "rich")
        A = C.cluster_table(tp, "parent", "auto"); E = C.cluster_table(tp, "parent", want)
        assert A["feats"] == want and A["gate_score"] == s and E["gate_score"] is None
        assert np.array_equal(A["row_cl"], E["row_cl"]) and np.array_equal(A["cent"], E["cent"])
        assert A["K"] == E["K"] and np.array_equal(A["alpha"], E["alpha"])
