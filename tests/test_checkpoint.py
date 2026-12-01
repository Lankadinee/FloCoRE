"""Compact + compressed checkpoints load back bitwise equal (incl. the cases where packing
must refuse: -0.0, NaN payloads, non-monotone keys, out-of-range values)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

from flocore import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from compare_models import diff                                     # noqa: E402


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def model():
    r = np.random.default_rng(0)
    keys = np.unique(r.integers(0, 10 ** 12, 5000))                  # strictly increasing -> deltas
    neg_zero = np.arange(200.0); neg_zero[[3, 7]] = -0.0               # integer-valued, but -0.0
    nan = r.normal(size=100); nan[5] = np.nan
    return {
        "tables": {"t": {
            "keys": keys,
            "perm_keys": r.permutation(keys),                         # not monotone -> plain narrowing
            "counts": r.integers(0, 300, 5000).astype(np.int64),      # -> uint16
            "big": r.integers(-2 ** 62, 2 ** 62, 500),                # no narrowing possible
            "int_f64": r.integers(-50, 50, 1000).astype(np.float64),  # integer-valued float64
            "f32_f64": r.normal(size=1000).astype(np.float32).astype(np.float64),
            "f64": r.normal(size=1000),                               # must stay float64
            "neg_zero": neg_zero,
            "nan": nan,
            "small": np.arange(10, dtype=np.int64),                   # below MIN_PACK
            "f2d": r.integers(0, 9, (64, 3)).astype(np.float64),
            "obj": Obj(a=r.integers(0, 4, 200), b=[np.arange(70, dtype=np.int64), 1.5]),
            "fm": {"state": {"w": torch.randn(16, 8)}, "n_params": 128},
        }},
        "meta": {"commit": "x"},
    }


@pytest.mark.parametrize("codec", sorted(checkpoint.CODECS))
def test_round_trip_bitwise(tmp_path, codec):
    m = model(); p = tmp_path / "m.pt"
    checkpoint.save(m, p, codec=codec)
    back = checkpoint.load(p)
    assert diff(m, back) == []
    t = back["tables"]["t"]
    assert np.signbit(t["neg_zero"]).sum() == 2                       # -0.0 survived
    assert all(t[k].dtype == m["tables"]["t"][k].dtype for k in ("keys", "counts", "int_f64", "f64"))


def test_packing_shrinks_and_plain_files_still_load(tmp_path):
    m = model()
    checkpoint.save(m, tmp_path / "plain.pt", codec=None)
    checkpoint.save(m, tmp_path / "z.pt")
    assert os.path.getsize(tmp_path / "z.pt") < os.path.getsize(tmp_path / "plain.pt")
    assert diff(m, checkpoint.load(tmp_path / "plain.pt")) == []


def test_pack_refuses_lossy():
    a = np.full(100, 0.1)                                             # 0.1 is not exact in float32
    assert checkpoint._pack(a) is a
    b = np.arange(100.0); b[1] = -0.0                                 # int path would drop the sign
    p = checkpoint._pack(b)
    assert isinstance(p, checkpoint._Packed) and p.data.dtype == np.float32
    assert p.unpack().tobytes() == b.tobytes()
