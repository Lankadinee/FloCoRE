"""Synthetic schema data layer (scalability sweeps). The schema is read from the cell's
``manifest.json`` (written by ``scalability/chain_controlled/synthetic/gen_chain.py``):
per table its key columns (all single-column, names end in ``key``), the attributes, and
which attributes are categorical (``*_c1``). Keys become float64 (NULL -> NaN, so a NULL
foreign key never joins, as in the TPC-DS layer); categoricals int64 codes; the rest
float64. No date columns, no heavy-key carve-out, no FK-parent features."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd


class Synth:
    DATE_COLS: frozenset = frozenset()
    EXCLUDE_ATTRS: frozenset = frozenset()
    FK_FEATS: dict = {}

    def __init__(self, data_dir: str):
        if not data_dir or not os.path.exists(os.path.join(data_dir, "manifest.json")):
            raise FileNotFoundError(f"synthetic dataset needs --data-dir pointing at a cell with manifest.json (got {data_dir!r})")
        self.data_dir = data_dir
        self.manifest = json.load(open(os.path.join(data_dir, "manifest.json")))
        sch = self.manifest["schema"]
        self.KEYS = {t: {c: c for c in s["keys"]} for t, s in sch.items()}
        self.PRIMARY = {t: s.get("primary") for t, s in sch.items()}
        self.CAT_COLS = {c for s in sch.values() for c in s["attrs"] if c.endswith("_c1")}
        self._col_table = {c: t for t, s in sch.items() for c in s["attrs"]}
        self.tables: dict[str, pd.DataFrame] = {}

    def load(self, names=None):
        for t in names or list(self.KEYS):
            df = pd.read_parquet(os.path.join(self.data_dir, f"{t}.parquet"))
            for c in df.columns:
                df[c] = df[c].astype(np.int64) if c in self.CAT_COLS else df[c].astype(np.float64)   # NA -> NaN
            self.tables[t] = df
        return self

    def col_table(self, col: str) -> str:
        return self._col_table[col]

    def encode_value(self, col: str, raw: str):
        raw = raw.strip().strip("'")
        return int(float(raw)) if col in self.CAT_COLS else float(raw)
