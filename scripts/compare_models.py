"""Deep bitwise comparison of two FloCoRE models (timing fields ignored).

    .venv/bin/python scripts/compare_models.py runs/models/tpch_unif_s1234.pt runs48/models/tpch_unif_s1234.pt
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flocore import checkpoint                                       # noqa: E402

IGNORE = {"train_s", "build_s", "meta"}


def diff(a, b, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'b' if k not in a else 'a'}")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype
                and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")):
            out.append(f"{path}: array differs")
    elif torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and torch.equal(a, b)):
            out.append(f"{path}: tensor differs")
    elif hasattr(a, "__dict__") and not isinstance(a, type):
        if type(a) is not type(b):
            out.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")
        else:
            diff(vars(a), vars(b), path, out)
    elif isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        pass
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


def main(pa, pb):
    d = diff(checkpoint.load(pa), checkpoint.load(pb))
    print(f"{os.path.basename(pb)}: {'IDENTICAL' if not d else f'{len(d)} differences'}")
    for x in d[:20]:
        print("  ", x)
    return not d


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)
