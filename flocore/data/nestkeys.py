"""Nested-composite-key synthetic schema (scalability/nested_keys). The schema is read from the
cell's ``manifest.json`` (written by ``scalability/nested_keys/gen_nested.py``): per table its key
columns (names end in ``key``; level i of a hierarchy is keyed by the full path of i columns, the
fact table by the full width-w key of every hierarchy), its attributes (``<prefix>v1``, ``v2``,
``c1``; ``*_c1`` categorical) and its primary key. Keys are int64 (there are no NULL keys in these
cells; a nullable key column would become float64 with NaN = NULL, as in the TPC-DS layer).
No date columns, no heavy-key carve-out, no FK-parent features (``FK_FEATS`` empty, as for TPC-DS
and ``synth``): clustering is k-means on the table's own join-key columns."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd


class NestKeys:
    DATE_COLS: frozenset = frozenset()
    EXCLUDE_ATTRS: frozenset = frozenset()
    FK_FEATS: dict = {}

    def __init__(self, data_dir: str):
        if not data_dir or not os.path.exists(os.path.join(data_dir, "manifest.json")):
            raise FileNotFoundError(f"nestkeys needs --data-dir pointing at a cell with manifest.json (got {data_dir!r})")
        self.data_dir = data_dir
        self.manifest = json.load(open(os.path.join(data_dir, "manifest.json")))
        sch = self.manifest["schema"]
        self.width = int(self.manifest["width"]); self.n_fk = int(self.manifest.get("n_fk", 1))
        self.KEYS = {t: {c: c for c in s["keys"]} for t, s in sch.items()}
        self.PRIMARY = {t: (tuple(s["primary"]) if s.get("primary") else None) for t, s in sch.items()}
        self.CAT_COLS = {c for s in sch.values() for c in s["attrs"] if c.endswith("c1")}
        self._col_table = {c: t for t, s in sch.items() for c in s["attrs"]}
        self.tables: dict[str, pd.DataFrame] = {}

    def load(self, names=None):
        for t in names or list(self.KEYS):
            df = pd.read_parquet(os.path.join(self.data_dir, f"{t}.parquet"))
            for c in df.columns:
                if c in self.KEYS[t]:
                    df[c] = df[c].astype(np.int64) if not df[c].isna().any() else df[c].astype(np.float64)
                elif c in self.CAT_COLS:
                    df[c] = df[c].astype(np.int64)
                else:
                    df[c] = df[c].astype(np.float64)
            self.tables[t] = df
        return self

    def col_table(self, col: str) -> str:
        return self._col_table[col]

    def encode_value(self, col: str, raw: str):
        raw = raw.strip().strip("'")
        return int(float(raw)) if col in self.CAT_COLS else float(raw)
