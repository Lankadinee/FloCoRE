"""Checkpoints: the model dict (marginals, clusters, flow-net state dicts on CPU) plus
provenance, written compact and compressed.

Compaction is exact: each numpy array is stored in the smallest integer type that holds
it (strictly increasing integer arrays, e.g. sorted key lists, as first value + deltas),
or float64 as float32 when that round-trips; every packed array is unpacked and
compared byte for byte at save time, and kept as is otherwise. ``load`` returns arrays
of the original dtype, so a loaded model is bitwise the model that was saved. The file
is then compressed (``CODEC``); uncompressed files from earlier versions still load.
"""
from __future__ import annotations

import bz2
import io
import lzma
import os
import subprocess
import zlib

import numpy as np
import torch

from . import config

MAGIC = b"FLOCOREZ"
CODECS = {1: ("zlib", lambda b: zlib.compress(b, 6), zlib.decompress),
          2: ("lzma", lambda b: lzma.compress(b, preset=6), lzma.decompress),
          3: ("bz2", lambda b: bz2.compress(b, 9), bz2.decompress)}
CODEC = 2
MIN_PACK = 64                       # arrays smaller than this are stored as they are


class _Packed:
    """An exactly packed numpy array (see module docstring)."""

    def __init__(self, data, dtype, shape, first=None):
        self.data, self.dtype, self.shape, self.first = data, dtype, shape, first

    def unpack(self):
        if self.first is None:
            a = self.data.astype(self.dtype)
        else:
            a = np.empty(int(np.prod(self.shape)), self.dtype)
            a[0] = self.first
            a[1:] = self.data
            a = np.cumsum(a, dtype=self.dtype)
        return a.reshape(self.shape)


def _smallest(a):
    lo, hi = int(a.min()), int(a.max())
    for dt in (np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32):
        i = np.iinfo(dt)
        if lo >= i.min and hi <= i.max:
            return a.astype(dt)
    return a


def _pack(a):
    if a.size < MIN_PACK or a.dtype.kind not in "iuf" or a.dtype.itemsize < 4:
        return a
    cands = []
    flat = a.reshape(-1)
    if a.dtype.kind in "iu":
        if a.dtype == np.int64 and np.all(np.diff(flat) > 0):
            cands.append(_Packed(_smallest(np.diff(flat)), a.dtype, a.shape, first=flat[0]))
        cands.append(_Packed(_smallest(flat), a.dtype, a.shape))
    elif a.dtype == np.float64:
        if np.all(np.isfinite(flat)) and np.all(flat == np.round(flat)) and np.abs(flat).max() < 2 ** 53:
            cands.append(_Packed(_smallest(flat.astype(np.int64)), a.dtype, a.shape))
        cands.append(_Packed(flat.astype(np.float32), a.dtype, a.shape))
    for p in cands:
        if p.data.nbytes < a.nbytes:
            b = p.unpack()
            if b.dtype == a.dtype and b.shape == a.shape and b.tobytes() == np.ascontiguousarray(a).tobytes():
                return p
    return a


def _walk(x, f):
    if isinstance(x, np.ndarray):
        return f(x)
    if isinstance(x, _Packed):
        return x.unpack()
    if isinstance(x, dict):
        return {k: _walk(v, f) for k, v in x.items()}
    if isinstance(x, list):
        return [_walk(v, f) for v in x]
    if isinstance(x, tuple):
        return tuple(_walk(v, f) for v in x)
    if hasattr(x, "__dict__") and not torch.is_tensor(x) and not isinstance(x, type):
        y = x.__class__.__new__(x.__class__)
        y.__dict__.update({k: _walk(v, f) for k, v in vars(x).items()})
        return y
    return x


def _commit():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def save(model, path, codec=CODEC, stamp=True):
    """``codec=None`` writes the plain torch.save file (no compaction); ``stamp=False``
    keeps the model's own provenance (used when re-packing an existing checkpoint)."""
    model = dict(model)
    if stamp:
        model["meta"] = dict(model.get("meta", {}), commit=_commit(), torch=torch.__version__,
                             recipe={k: v for k, v in vars(config).items() if k.isupper()})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if codec is None:
        torch.save(model, path)
        return
    buf = io.BytesIO(); torch.save(_walk(model, _pack), buf)
    with open(path, "wb") as f:
        f.write(MAGIC + bytes([codec]) + CODECS[codec][1](buf.getvalue()))


def load(path):
    with open(path, "rb") as f:
        head = f.read(len(MAGIC) + 1)
        if head[:len(MAGIC)] != MAGIC:
            return torch.load(path, map_location="cpu", weights_only=False)
        raw = CODECS[head[-1]][2](f.read())
    return _walk(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False), lambda a: a)


def net_size_mb(model):
    """Size of the flow nets (float32 parameters) of every table, in MiB."""
    return sum(e["fm"]["n_params"] * 4 for e in model["tables"].values() if e.get("fm")) / 2 ** 20
