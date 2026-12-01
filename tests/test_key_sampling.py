"""Key sampling at build (flocore.sample): the fact-table rule on the real schemas, the spec
parser, a build-time sampled table model equal to the post-hoc one, exact single-table masses
and near-exact joins under the per-cluster weights, and the key-domain scheme (one keep decision
per key shared by every table, per-cluster join factor at the root)."""
from __future__ import annotations

import types

import numpy as np
import pytest

from flocore import config
from flocore.build import apply_key_sample
from flocore.data import stats, tpcds, tpch
from flocore.data.workload import Query
from flocore.engine import JoinEngine
from flocore.sample import fact_tables, key_bytes, parse_spec, sample_keys
from flocore.selector import KeyDomainSelector, TableSelector

rng = np.random.default_rng(3)


def test_fact_tables_are_the_many_side_of_every_join():
    assert fact_tables(tpch) == ["lineitem"]
    assert fact_tables(tpcds) == ["catalog_returns", "catalog_sales", "inventory", "store_returns", "store_sales",
                                  "web_returns", "web_sales"]
    assert fact_tables(stats) == ["badges", "comments", "posthistory", "postlinks", "tags", "votes"]


def test_parse_spec():
    assert parse_spec("") is None and parse_spec(None) is None
    assert parse_spec("0.5") == dict(frac=0.5, cap=None)
    assert parse_spec("cap=300000") == dict(frac=None, cap=300000)
    for bad in ("uniform:0.5", "hash:0.5", "1.5", "0"):
        with pytest.raises(ValueError):
            parse_spec(bad)


# ---- table kind -------------------------------------------------------------------------
class TP:
    KEYS = {"p": {"pk": "k"}, "c": {"fk": "k"}}
    PRIMARY = {"p": "pk", "c": None}
    DATE_COLS = frozenset()


def table_model(K=6, n_p=3000, n_c=40000):
    """A parent of unique keys and a child of n_c rows on them, both clustered (the parent's
    clusters are exempt only through min_rows; here every cluster is above it)."""
    def entry(keys, K):
        n = len(next(iter(keys.values())))
        return dict(per_cluster=True, n=n, attrs=[], gmarg={}, cmarg={}, pairs=[], pair_rhos=np.zeros(0, np.float32),
                    K=K, row_cl=rng.integers(0, K, n).astype(np.uint8), cent=np.zeros((K, 1), np.float32), fm=None, keys=keys)
    fk = rng.integers(0, n_p, n_c).astype(np.int64)
    return {"kind": "table", "dataset": "x", "tables": {"p": entry({"pk": np.arange(n_p, dtype=np.int64)}, K),
                                                       "c": entry({"fk": fk}, K)}, "meta": {}}


def est(model, aliases, edges, device="cpu"):
    sel = TableSelector(model, types.SimpleNamespace(tp=TP), device)
    return JoinEngine(device).estimate(Query(aliases, {}, 0.0, edges), sel)


def test_build_time_sample_equals_post_hoc_and_keeps_masses():
    full = table_model()
    ds = types.SimpleNamespace(tp=TP, name="x")
    built = apply_key_sample({1: dict(full, tables={t: dict(e) for t, e in full["tables"].items()})}, ds,
                             spec=parse_spec("0.5"), log=lambda m: None)[1]
    post = sample_keys(full, TP, frac=0.5, seed=config.KEY_SAMPLE_SEED, min_rows=config.KEY_SAMPLE_MIN_ROWS)
    assert "keys" in built["tables"]["p"] and "cluster_w" not in built["tables"]["p"]      # the parent is whole
    np.testing.assert_array_equal(built["tables"]["c"]["keys"]["fk"], post["tables"]["c"]["keys"]["fk"])
    np.testing.assert_array_equal(built["tables"]["c"]["row_cl"], post["tables"]["c"]["row_cl"])
    assert built["sample"]["tables"]["c"]["kept"] == len(built["tables"]["c"]["row_cl"])
    assert 0.49 < key_bytes(built) / key_bytes(full) < 0.6                                 # the child holds the bytes
    assert built["meta"]["build_s"]["sample"] == built["sample"]["seconds"]
    # single-table masses are exact, the PK-FK join a Horvitz-Thompson estimate within a few percent
    assert est(built, ["c"], []) == pytest.approx(est(full, ["c"], []), rel=1e-12)
    e = [("c", "fk", "p", "pk")]
    assert est(built, ["c", "p"], e) == pytest.approx(est(full, ["c", "p"], e), rel=0.03)


def test_no_spec_is_a_no_op():
    full = table_model(); models = {1: full}
    assert apply_key_sample(models, types.SimpleNamespace(tp=TP, name="x"), spec=None) is models
    assert "sample" not in full


# ---- key domain --------------------------------------------------------------------------
class Clusters:
    def __init__(self, keys, labels, K):
        self.keys, self.labels, self.K, self.n_base = keys, labels, K, K
        self.centroids = np.zeros((K, 1), np.float32)

    def cluster_of(self, keys):
        pos = np.clip(np.searchsorted(self.keys, np.asarray(keys)), 0, len(self.keys) - 1)
        return self.labels[pos]


def keydomain_model(n_keys=20000, K=8):
    keys = np.arange(n_keys, dtype=np.int64)
    labels = rng.integers(0, K - 3, n_keys)
    labels[:3] = np.arange(K - 3, K)                     # three singleton clusters: kept whole (min_rows)
    cl = Clusters(keys, labels, K)

    def table(frac_present, max_count):
        present = np.sort(rng.choice(n_keys, int(frac_present * n_keys), replace=False))
        counts = rng.integers(1, max_count, len(present)).astype(np.int64)
        return dict(key="k", attrs=[], ordinal=[], keys=keys[present], counts=counts, marg={}, pairs=[],
                    pair_rhos=np.zeros(0, np.float32), fm=None)
    return {"kind": "keydomain", "dataset": "kd", "clusters": cl, "meta": {},
            "tables": {"title": table(1.0, 2), "ci": table(0.8, 30), "mk": table(0.5, 10)}}


def kd_est(model, aliases, device="cpu"):
    sel = KeyDomainSelector(model, types.SimpleNamespace(tp=None), device)
    edges = [(aliases[0], "k", a, "k") for a in aliases[1:]]
    return JoinEngine(device).estimate(Query(aliases, {}, 0.0, edges), sel)


def test_keydomain_sample_shares_the_keep_decision_and_corrects_joins():
    full = keydomain_model()
    s = sample_keys(full, None, frac=0.5, seed=0, min_rows=10)
    cl, cl0 = s["clusters"], full["clusters"]
    assert len(cl.keys) < len(cl0.keys) and len(cl.keys) == s["sample"]["kept_keys"]
    # one decision per key: a kept key of one table is kept in every table that has it, and in the index
    kept = {t: set(e["keys"].tolist()) for t, e in s["tables"].items()}
    idx = set(cl.keys.tolist())
    for t, e in full["tables"].items():
        k = e["keys"]; held = np.isin(k, cl.keys)
        assert kept[t] == set(k[held].tolist()) <= idx
    assert (s["sample"]["p"] == 1).sum() == 3 and (s["sample"]["p"] < 1).sum() == 5
    # the tiny clusters are whole, every single-table mass is exact
    for t in full["tables"]:
        assert kd_est(s, [t]) == pytest.approx(kd_est(full, [t]), rel=1e-12)
    # joins: within a few percent of the full model, and the per-cluster factor is what makes them so
    for aliases in (["title", "ci"], ["title", "ci", "mk"]):
        assert kd_est(s, aliases) == pytest.approx(kd_est(full, aliases), rel=0.05)
    sel = KeyDomainSelector(s, types.SimpleNamespace(tp=None), "cpu")
    q = Query(["title", "ci"], {}, 0.0, [("title", "k", "ci", "k")])
    f = sel.cluster_factor(q, "title")
    assert f is not None and sel.cluster_factor(q, "ci") is None and np.allclose(f, s["sample"]["p"])
    uncorrected = JoinEngine("cpu").estimate(q, type("S", (KeyDomainSelector,), {"cluster_factor": lambda *_: None})(
        s, types.SimpleNamespace(tp=None), "cpu"))
    assert uncorrected > 1.5 * kd_est(full, ["title", "ci"])
