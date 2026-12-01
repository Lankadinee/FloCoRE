"""Migration check: a v2 bench (--out prefix) against a v1 bench of the same checkpoint and
workload, per query. Pass = every estimate bitwise equal (same GPU, deterministic engine).

    .venv/bin/python scripts/migration_check.py runs_v2/bench/tpch_skew_s1234__template \
        /datadrive500/FloCoRE/runs73/bench/tpch_skew_s1234__template
"""
from __future__ import annotations

import json
import sys

import numpy as np


def main(new, ref):
    a, b = np.load(new + ".npz"), np.load(ref + ".npz")
    assert a["est"].shape == b["est"].shape, (a["est"].shape, b["est"].shape)
    assert np.array_equal(a["true"], b["true"]), "different query sets"
    ea, eb = a["est"], b["est"]
    rel = np.abs(ea - eb) / np.maximum(np.abs(eb), 1.0)
    keep = a["true"] > 0
    pct = lambda x: [float(np.percentile(x[keep], p)) for p in (50, 95, 99)]
    out = dict(n=int(len(ea)), identical=int((ea == eb).sum()), max_rel=float(rel.max()),
               q_new=pct(a["qerr"]), q_ref=pct(b["qerr"]), ms_new=float(np.median(a["ms"])), ms_ref=float(np.median(b["ms"])),
               verdict="PASS" if np.array_equal(ea, eb) else "FAIL")
    print(json.dumps(out))
    return out["verdict"] == "PASS"


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)
