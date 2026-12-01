"""Row-oracle engine check (hypothesis H4): with EXACT per-row selectivities (0/1 indicator of each
table's predicates, one 'cluster' per row) the join engine must return the true cardinality of every
query, at every composite-key width. Any deviation is an engine error (key coding, message passing),
not a model error. Run under the FloCoRE venv:

    .venv/bin/python scalability/nested_keys/oracle_check.py --cell <cell dir> --queries q1.sql q2.sql --out o.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from flocore.data import load_dataset          # noqa: E402
from flocore.engine import JoinEngine          # noqa: E402

OPS = {"<=": np.less_equal, ">=": np.greater_equal, "<": np.less, ">": np.greater, "=": np.equal}


class RowOracleSel:
    """Engine-side selector whose clusters are the rows themselves and whose selectivity is the
    predicate indicator: the engine then computes the exact weighted join count."""
    unit_weight = True

    def __init__(self, tp):
        self.tp = tp
        self._keys, self._cl = {}, {}

    def keys(self, t):
        if t not in self._keys:
            self._keys[t] = {c: self.tp.tables[t][c].to_numpy() for c in self.tp.KEYS[t]}
        return self._keys[t]

    def cluster_ids(self, t):
        if t not in self._cl:
            self._cl[t] = np.arange(len(self.tp.tables[t]), dtype=np.int64)
        return self._cl[t]

    def weights(self, t):
        return None

    def cluster_sel(self, t, preds):
        df = self.tp.tables[t]
        m = np.ones(len(df), dtype=bool)
        for c, conds in preds.items():
            v = df[c].to_numpy()
            for op, val in conds:
                m &= OPS[op](v, val)
        return m.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--queries", nargs="+", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out")
    a = ap.parse_args()
    ds = load_dataset("nestkeys", a.cell)
    sel = RowOracleSel(ds.tp); eng = JoinEngine(a.device)
    out = dict(cell=a.cell, device=a.device, files={})
    for path in a.queries:
        qs = ds.parse(path); rel = []
        t0 = time.perf_counter()
        for q in qs:
            est = eng.estimate(q, sel)
            rel.append(abs(est - q.true) / max(q.true, 1.0))
        rel = np.array(rel)
        r = dict(n=len(qs), max_rel_err=float(rel.max()), n_exact_1e9=int((rel <= 1e-9).sum()),
                 n_tables=sorted({len(q.aliases) for q in qs}), widths=sorted({len(e[1]) if isinstance(e[1], tuple) else 1 for q in qs for e in q.edges}),
                 seconds=round(time.perf_counter() - t0, 1))
        out["files"][os.path.basename(path)] = r
        print(f"[oracle] {os.path.basename(path)}: n {r['n']}, max rel err {r['max_rel_err']:.2e}, exact (1e-9) {r['n_exact_1e9']}/{r['n']}, "
              f"join widths {r['widths']}, {r['seconds']}s", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
