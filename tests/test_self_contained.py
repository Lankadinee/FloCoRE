"""Self-contained checkpoints: the join keys live in the model, so inference reads no data.

The selector serves the stored keys (and never touches the data layer), a stored-keys
checkpoint round-trips bitwise (incl. NaN = NULL float keys), ``embed_keys`` refuses data
that is not the data the model was built on, a checkpoint without keys is an error, and
the engine's estimate from stored keys is the exact join count.
"""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from flocore import checkpoint
from flocore.build import embed_keys, is_self_contained, join_keys
from flocore.data.workload import Query
from flocore.engine import JoinEngine
from flocore.selector import TableSelector

rng = np.random.default_rng(5)


class TP:
    KEYS = {"p": {"pk": "k"}, "c": {"fk": "k"}}
    DATE_COLS = frozenset()

    def __init__(self, tables):
        self.tables = tables
        self.cat_map = {"x_cat": {"A": 0, "B": 1}}


def data():
    fk = rng.integers(0, 300, 5000).astype(np.float64); fk[::97] = np.nan        # nullable FK
    return {"p": pd.DataFrame({"pk": np.arange(300, dtype=np.int64)}),
            "c": pd.DataFrame({"fk": fk})}


def model(tables):
    return {"kind": "table", "tables": {t: dict(per_cluster=False, n=len(df), attrs=[], gmarg={}, fm=None)
                                        for t, df in tables.items()}}


def test_selector_serves_stored_keys_without_data():
    tables = data(); m = embed_keys(model(tables), types.SimpleNamespace(tp=TP(tables)))
    assert is_self_contained(m) and m["cat_map"] == {"x_cat": {"A": 0, "B": 1}}
    sel = TableSelector(m, types.SimpleNamespace(tp=TP({})), "cpu")          # no data tables at all
    np.testing.assert_array_equal(sel.keys("c")["fk"], tables["c"]["fk"].to_numpy())


def test_missing_keys_is_an_error():
    sel = TableSelector(model(data()), types.SimpleNamespace(tp=TP({})), "cpu")
    with pytest.raises(RuntimeError, match="embed-keys"):
        sel.keys("c")


def test_embed_refuses_other_data():
    m = model(data())
    other = data(); other["c"] = other["c"].iloc[:-1]
    with pytest.raises(ValueError, match="not the data it was built on"):
        embed_keys(m, types.SimpleNamespace(tp=TP(other)))


def test_stored_keys_round_trip_bitwise(tmp_path):
    tables = data(); m = embed_keys(model(tables), types.SimpleNamespace(tp=TP(tables)))
    checkpoint.save(m, tmp_path / "m.pt")
    back = checkpoint.load(tmp_path / "m.pt")
    for t in tables:
        for c, a in join_keys(TP(tables), t).items():
            b = back["tables"][t]["keys"][c]
            assert b.dtype == a.dtype and b.tobytes() == a.tobytes()


def test_engine_estimate_from_stored_keys():
    tables = data()
    q = Query(aliases=["p", "c"], edges=[("p", "pk", "c", "fk")], preds={}, true=0)
    stored = TableSelector(embed_keys(model(tables), types.SimpleNamespace(tp=TP(tables))),
                           types.SimpleNamespace(tp=TP({})), "cpu")
    assert JoinEngine("cpu").estimate(q, stored) == float(tables["c"]["fk"].notna().sum())
