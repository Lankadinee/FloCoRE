"""JoinEngine == brute-force weighted join, on CPU and CUDA.

truth = sum over join tuples of prod_t sel_t[cluster(row_t)] * weight_t(row_t), NULL keys
never matching. Trees: composite edge, nullable float FK, keys absent from the child,
empty child. Cycles: a pentagon over every edge ordering, a label relayed through two
tables that do not hold it, two label classes, a composite edge inside a cycle, NULL
keys and labels.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
import torch

from flocore.data.workload import Query
from flocore.engine import JoinEngine

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
rng = np.random.default_rng(11)


class Sel:
    """Per-cluster selectivities on in-memory tables; optional per-row weights."""

    def __init__(self, tables, K=5, weighted=False):
        self.tables = tables
        self.cl = {t: rng.integers(0, K, len(df)) for t, df in tables.items()}
        self.sK = {t: rng.uniform(0.5, 2.0, K) for t in tables}       # totals well above the 1-row floor
        self.w = {t: rng.integers(1, 4, len(df)).astype(float) for t, df in tables.items()} if weighted else None
        self.unit_weight = not weighted

    def keys(self, t):
        return {c: self.tables[t][c].to_numpy() for c in self.tables[t].columns if c.endswith("key")}

    def cluster_sel(self, t, preds):
        return self.sK[t]

    def cluster_ids(self, t):
        return self.cl[t]

    def weights(self, t):
        return self.w[t]


def brute(T, sel, q):
    def prep(t):
        d = T[t].copy().add_prefix(t + ".")
        d[f"{t}.__w"] = sel.sK[t][sel.cl[t]] * (1.0 if sel.w is None else sel.w[t])
        return d

    def pairs(e):
        tA, cA, tB, cB = e
        ca = list(cA) if isinstance(cA, tuple) else [cA]
        cb = list(cB) if isinstance(cB, tuple) else [cB]
        return [(f"{tA}.{a}", f"{tB}.{b}") for a, b in zip(ca, cb)]

    done = {q.aliases[0]}; cur = prep(q.aliases[0]); pending = list(q.edges)
    while pending:
        for e in list(pending):
            tA, _, tB, _ = e
            if tA in done and tB in done:
                for a, b in pairs(e):
                    cur = cur[cur[a] == cur[b]]
                pending.remove(e)
            elif tA in done or tB in done:
                new = tB if tA in done else tA
                left = [a if a.split(".")[0] in done else b for a, b in pairs(e)]
                right = [b if a.split(".")[0] in done else a for a, b in pairs(e)]
                cur = cur.dropna(subset=left).merge(prep(new).dropna(subset=right), left_on=left, right_on=right)
                done.add(new); pending.remove(e)
    w = cur[[c for c in cur.columns if c.endswith("__w")]].to_numpy()
    return float(np.prod(w, axis=1).sum())


def close(est, truth):
    truth = max(truth, 1.0)                                 # the engine floors estimates at 1 row
    return abs(est - truth) <= 1e-9 * truth


def tree_tables(n=400):
    return dict(
        part=pd.DataFrame({"pkey": np.arange(50)}),
        supplier=pd.DataFrame({"skey": np.arange(20)}),
        partsupp=pd.DataFrame({"pkey": rng.integers(0, 50, 200), "skey": rng.integers(0, 20, 200)}).drop_duplicates(),
        lineitem=pd.DataFrame({"okey": rng.integers(0, 120, n), "pkey": rng.integers(0, 55, n),
                               "skey": rng.integers(0, 20, n)}),
        orders=pd.DataFrame({"okey": np.arange(120),
                             "ckey": np.where(rng.random(120) < 0.2, np.nan, rng.integers(0, 30, 120))}),
        customer=pd.DataFrame({"ckey": np.arange(30)}))


TREES = [
    (["orders", "lineitem", "part"], [("orders", "okey", "lineitem", "okey"), ("lineitem", "pkey", "part", "pkey")]),
    (["customer", "orders", "lineitem"], [("customer", "ckey", "orders", "ckey"), ("orders", "okey", "lineitem", "okey")]),
    (["lineitem", "partsupp", "supplier"], [("lineitem", ("pkey", "skey"), "partsupp", ("pkey", "skey")),
                                            ("partsupp", "skey", "supplier", "skey")]),
    (["part", "lineitem", "supplier", "orders", "customer"],
     [("part", "pkey", "lineitem", "pkey"), ("lineitem", "skey", "supplier", "skey"),
      ("lineitem", "okey", "orders", "okey"), ("orders", "ckey", "customer", "ckey")]),
]


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
def test_trees(dev, weighted):
    T = tree_tables(); sel = Sel(T, weighted=weighted)
    for aliases, edges in TREES:
        q = Query(aliases, {}, 0.0, edges)
        assert close(JoinEngine(dev).estimate(q, sel), brute(T, sel, q))


@pytest.mark.parametrize("dev", DEVICES)
def test_empty_child(dev):
    T = tree_tables(); T["part"] = T["part"].iloc[:0]; sel = Sel(T)
    assert JoinEngine(dev).estimate(Query(["lineitem", "part"], {}, 0.0, [("lineitem", "pkey", "part", "pkey")]), sel) == 1.0


def pentagon(n=60):
    return dict(
        nation=pd.DataFrame({"nkey": np.arange(4)}),
        customer=pd.DataFrame({"ckey": np.arange(n), "nkey": rng.integers(0, 4, n)}),
        supplier=pd.DataFrame({"skey": np.arange(10), "nkey": rng.integers(0, 4, 10)}),
        orders=pd.DataFrame({"okey": np.arange(2 * n), "ckey": rng.integers(0, n, 2 * n)}),
        lineitem=pd.DataFrame({"okey": rng.integers(0, 2 * n, 6 * n), "skey": rng.integers(0, 10, 6 * n)}))


PENT = [("customer", "ckey", "orders", "ckey"), ("orders", "okey", "lineitem", "okey"),
        ("lineitem", "skey", "supplier", "skey"), ("customer", "nkey", "nation", "nkey"),
        ("nation", "nkey", "supplier", "nkey")]


@pytest.mark.parametrize("dev", DEVICES)
def test_pentagon_every_ordering(dev):
    T = pentagon(); sel = Sel(T); truth = brute(T, sel, Query(list(T), {}, 0.0, PENT))
    eng = JoinEngine(dev)
    for perm in itertools.permutations(PENT):
        assert close(eng.estimate(Query(list(T), {}, 0.0, list(perm)), sel), truth)
        assert eng.last["n_nonimplied"] == 1


def cycle_cases():
    A = pd.DataFrame({"akey": np.arange(8), "vkey": rng.integers(0, 3, 8)})
    B = pd.DataFrame({"akey": rng.integers(0, 8, 30), "bkey": np.arange(30)})
    C = pd.DataFrame({"bkey": rng.integers(0, 30, 50), "ckey": np.arange(50)})
    D = pd.DataFrame({"ckey": rng.integers(0, 50, 40), "vkey": rng.integers(0, 3, 40)})
    relay = (dict(A=A, B=B, C=C, D=D), [("A", "akey", "B", "akey"), ("B", "bkey", "C", "bkey"),
                                        ("C", "ckey", "D", "ckey"), ("A", "vkey", "D", "vkey")])
    X = pd.DataFrame({"xkey": np.arange(10), "ukey": rng.integers(0, 3, 10), "vkey": rng.integers(0, 3, 10)})
    Y = pd.DataFrame({"xkey": rng.integers(0, 10, 40), "ykey": np.arange(40)})
    Z = pd.DataFrame({"ykey": rng.integers(0, 40, 60), "ukey": rng.integers(0, 3, 60), "vkey": rng.integers(0, 3, 60)})
    two = (dict(X=X, Y=Y, Z=Z), [("X", "xkey", "Y", "xkey"), ("Y", "ykey", "Z", "ykey"),
                                  ("X", "ukey", "Z", "ukey"), ("X", "vkey", "Z", "vkey")])
    P = pd.DataFrame({"pkey": np.repeat(np.arange(5), 3), "skey": np.tile(np.arange(3), 5), "nkey": rng.integers(0, 3, 15)})
    L = pd.DataFrame({"pkey": rng.integers(0, 5, 80), "skey": rng.integers(0, 3, 80), "nkey": rng.integers(0, 3, 80)})
    N = pd.DataFrame({"nkey": np.arange(3)})
    comp = (dict(P=P, L=L, N=N), [("P", ("pkey", "skey"), "L", ("pkey", "skey")), ("L", "nkey", "N", "nkey"),
                                  ("P", "nkey", "N", "nkey")])
    return [relay, two, comp]


@pytest.mark.parametrize("dev", DEVICES)
def test_relay_two_labels_composite(dev):
    eng = JoinEngine(dev)
    for T, edges in cycle_cases():
        sel = Sel(T); truth = brute(T, sel, Query(list(T), {}, 0.0, edges))
        for root in T:
            aliases = [root] + [t for t in T if t != root]
            for perm in itertools.permutations(edges):
                assert close(eng.estimate(Query(aliases, {}, 0.0, list(perm)), sel), truth)


@pytest.mark.parametrize("dev", DEVICES)
def test_null_keys_and_labels(dev):
    T = pentagon(200)
    li = T["lineitem"].astype({"skey": float}); li.loc[rng.random(len(li)) < 0.15, "skey"] = np.nan
    cu = T["customer"].astype({"nkey": float}); cu.loc[rng.random(len(cu)) < 0.1, "nkey"] = np.nan
    T["lineitem"], T["customer"] = li, cu
    sel = Sel(T); truth = brute(T, sel, Query(list(T), {}, 0.0, PENT))
    eng = JoinEngine(dev)
    for perm in list(itertools.permutations(PENT))[::7]:
        assert close(eng.estimate(Query(list(T), {}, 0.0, list(perm)), sel), truth)


def test_cpu_equals_cuda():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    T = pentagon(); sel = Sel(T, weighted=True)
    for edges in (PENT, PENT[:4]):
        q = Query(list(T), {}, 0.0, edges)
        assert close(JoinEngine("cpu").estimate(q, sel), JoinEngine("cuda").estimate(q, sel))


def sparse_engine(dev):
    e = JoinEngine(dev); e.dense_span = None                # sort-based messages only
    return e


@pytest.mark.parametrize("weighted", [False, True])
def test_dense_messages_equal_sorted_bitwise(weighted):
    """Direct-addressed messages == sort-based ones, bitwise (CPU adds rows in order), incl.
    parent keys outside the child's range, negative keys, and a key too wide to address."""
    T = tree_tables()
    T["orders"]["okey"] -= 60; T["lineitem"]["okey"] -= 60                    # negative keys
    for t in ("supplier", "partsupp", "lineitem"):                               # int, range >> rows
        T[t]["skey"] = T[t]["skey"] * 10 ** 6
    sel = Sel(T, weighted=weighted)
    dense, sparse = JoinEngine("cpu"), sparse_engine("cpu")
    for aliases, edges in TREES:
        q = Query(aliases, {}, 0.0, edges)
        a, b = dense.estimate(q, sel), sparse.estimate(q, sel)
        assert a == b and close(a, brute(T, sel, q))
    lo = lambda c, p, cc, pc: dense._dense_lo(sel, c, cc, p, pc)
    assert lo("lineitem", "orders", "okey", "okey") == -60                       # dense, negative keys
    assert lo("supplier", "lineitem", "skey", "skey") is None                    # too wide
    assert lo("customer", "orders", "ckey", "ckey") is None                      # parent side nullable


@pytest.mark.parametrize("dev", ["cuda"] if torch.cuda.is_available() else ["cpu"])
def test_segsum_deterministic_and_exact(dev):
    """EXP-060: the engine's run sums are run-to-run bitwise and equal the exact sum (1e-13)."""
    g = torch.Generator(device="cpu").manual_seed(0)
    lengths = torch.cat([torch.randint(1, 50, (2000,), generator=g), torch.tensor([200_000, 1, 33, 32, 1025])])
    vals = torch.rand(int(lengths.sum()), dtype=torch.float64, generator=g)
    ref = torch.tensor([float(np.add.reduce(seg.numpy(), dtype=np.longdouble)) for seg in torch.split(vals, lengths.tolist())], dtype=torch.float64)
    v, L = vals.to(dev), lengths.to(dev)
    plan = JoinEngine._seg_plan(L)
    outs = [JoinEngine._seg_apply(v, plan).cpu() for _ in range(10)]
    assert all(torch.equal(outs[0], o) for o in outs[1:])
    assert torch.allclose(outs[0], ref, rtol=1e-13, atol=0)
    perm = torch.randperm(len(vals), generator=g).to(dev)          # rows in arbitrary order
    plan_rows = JoinEngine._seg_plan(L, order=perm)                # level 0 indexed by row
    rows = torch.empty_like(v).index_copy_(0, perm, v)
    assert torch.equal(JoinEngine._seg_apply(rows, plan_rows).cpu(), outs[0])
    ones1 = torch.ones(len(v), dtype=torch.long, device=dev)
    assert torch.equal(JoinEngine._seg_apply(v, JoinEngine._seg_plan(ones1)), v)   # all runs of length 1
    assert JoinEngine._seg_apply(v[:0], JoinEngine._seg_plan(ones1[:0])).numel() == 0  # no keys
    ones = torch.ones(5000, dtype=torch.long, device=dev); p1 = torch.randperm(5000, generator=g).to(dev)
    x = torch.rand(5000, dtype=torch.float64, generator=g).to(dev)
    plan1 = JoinEngine._seg_plan(ones, order=p1)                   # all keys distinct: pure permutation
    assert torch.equal(JoinEngine._seg_apply(torch.empty_like(x).index_copy_(0, p1, x), plan1), x)


# ---- width-w composite keys (nested hierarchies; scalability/nested_keys) -----------------------
def nested_tables(width, local, n_fact=600, b=3, null_frac=0.0):
    """lvl1(a1key) -> ... -> lvl<w>(a1key..a<w>key) + fact on the full width-w key. ``local``: child
    ids restart inside each parent (every column combination exists), else ids are unique."""
    keys = np.empty((1, 0), dtype=np.int64); T = {}
    for i in range(1, width + 1):
        n_parent = keys.shape[0]
        keys = np.repeat(keys, b, axis=0)
        child = np.tile(np.arange(b), n_parent) if local else np.arange(n_parent * b)
        keys = np.column_stack([keys, child])
        T[f"lvl{i}"] = pd.DataFrame({f"a{j}key": keys[:, j - 1] for j in range(1, i + 1)})
    idx = rng.integers(0, keys.shape[0], n_fact)
    fact = pd.DataFrame({f"a{j}key": keys[idx, j - 1] for j in range(1, width + 1)})
    fact.loc[rng.random(n_fact) < 0.1, f"a{width}key"] = -1               # keys absent from lvl<w>
    if null_frac:
        fact = fact.astype({f"a{width}key": float})
        fact.loc[rng.random(n_fact) < null_frac, f"a{width}key"] = np.nan
    T["fact"] = fact
    return T


def nested_edges(width):
    """fact -> lvl<w> on the width-w key, lvl<i> -> lvl<i-1> on the width-(i-1) key."""
    full = lambda i: tuple(f"a{j}key" for j in range(1, i + 1))
    kc = lambda i: full(i) if i > 1 else "a1key"
    edges = [("fact", kc(width), f"lvl{width}", kc(width))]
    for i in range(width, 1, -1):
        edges.append((f"lvl{i}", kc(i - 1), f"lvl{i - 1}", kc(i - 1)))
    return edges


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("width", [3, 4, 6])
@pytest.mark.parametrize("local", [False, True])
def test_nested_composite_keys(dev, width, local):
    """pair (one width-w join) and chain (widths w, w-1, ..., 1 in one query) == brute force, with
    keys absent from the parent, NULL keys on the fact and both id encodings."""
    T = nested_tables(width, local, null_frac=0.05); sel = Sel(T, weighted=True)
    eng = JoinEngine(dev)
    edges = nested_edges(width)
    for aliases, es in (( ["fact", f"lvl{width}"], edges[:1]),
                        (["fact"] + [f"lvl{i}" for i in range(width, 0, -1)], edges),
                        ([f"lvl{width}", "fact"], edges[:1]),                      # parent as root
                        ([f"lvl{i}" for i in range(1, width + 1)] + ["fact"], edges[::-1])):
        q = Query(aliases, {}, 0.0, es)
        assert close(eng.estimate(q, sel), brute(T, sel, q))


@pytest.mark.parametrize("dev", DEVICES)
def test_nested_two_fks_star(dev):
    """Two independent width-3 hierarchies on one fact (star + full shapes)."""
    A = nested_tables(3, False); B = nested_tables(3, True, b=4)
    T = {f"h1{k}": v.add_prefix("h1") for k, v in A.items() if k != "fact"} | {f"h2{k}": v.add_prefix("h2") for k, v in B.items() if k != "fact"}
    fa, fb = A["fact"].add_prefix("h1"), B["fact"].add_prefix("h2").iloc[:len(A["fact"])].reset_index(drop=True)
    T["fact"] = pd.concat([fa, fb], axis=1)
    sel = Sel(T)
    ren = lambda es, h: [(h + a if a != "fact" else a, tuple(h + c for c in ca) if isinstance(ca, tuple) else h + ca,
                          h + bb, tuple(h + c for c in cb) if isinstance(cb, tuple) else h + cb) for a, ca, bb, cb in es]
    e1, e2 = ren(nested_edges(3), "h1"), ren(nested_edges(3), "h2")
    for aliases, es in ((["fact", "h1lvl3", "h2lvl3"], [e1[0], e2[0]]), (list(T), e1 + e2)):
        q = Query(aliases, {}, 0.0, es)
        assert close(JoinEngine(dev).estimate(q, sel), brute(T, sel, q))


def test_pack_overflow_redensify():
    """Mixed-radix codes stay exact past the int64 range (re-densify branch)."""
    g = np.random.default_rng(3)
    cols = [torch.as_tensor(g.integers(0, 2 ** 40, 500)) for _ in range(4)]      # radix ~ 500 per column -> 500^4 fits; force overflow
    big = [torch.as_tensor(np.arange(2 ** 20, 2 ** 20 + 500)) for _ in range(5)]
    for side in (cols, big):
        a = [c[:250] for c in side]; b = [c[250:] for c in side]
        pa, pb = JoinEngine._pack([a, b], torch.device("cpu"))
        ref = pd.DataFrame({j: c.numpy() for j, c in enumerate(side)}).drop_duplicates()
        codes = torch.cat([pa, pb])
        assert int(torch.unique(codes).numel()) == len(ref)
        # equal codes <=> equal tuples
        key = pd.DataFrame({j: c.numpy() for j, c in enumerate(side)}).apply(tuple, axis=1)
        assert (pd.Series(codes.numpy()).groupby(key.values).nunique() == 1).all()
