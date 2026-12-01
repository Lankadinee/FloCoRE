"""Join-graph bookkeeping: spanning tree, implied equalities and cycle labels.

A query's join graph is closed exactly: the spanning tree carries the messages and
every dropped equality that the tree does not already imply becomes a *label* (an
auxiliary key variable carried through the messages, see ``engine``)."""
from __future__ import annotations


def spanning_tree(tables, edges):
    """A spanning set of edges, composite (tuple) edges first so a multi-column
    equality is never replaced by a chain of single-column ones."""
    parent = {t: t for t in tables}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    keep = []
    for (tA, cA, tB, cB) in sorted(edges, key=lambda e: 0 if isinstance(e[1], tuple) else 1):
        ra, rb = find(tA), find(tB)
        if ra != rb:
            parent[ra] = rb; keep.append((tA, cA, tB, cB))
    return keep


def _implication_uf(tree_edges):
    """Union-find over (table, column) pairs equated by the kept tree edges."""
    parent: dict = {}

    def find(x):
        if x not in parent:
            parent[x] = x
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for (tA, cA, tB, cB) in tree_edges:
        if isinstance(cA, tuple):
            for ca, cb in zip(cA, cB):
                union((tA, ca), (tB, cb))
        else:
            union((tA, cA), (tB, cB))
    return parent, find


def nonimplied_edges(tree_edges, dropped_edges):
    """Dropped equalities that the kept tree does not imply transitively."""
    _, find = _implication_uf(tree_edges)
    out = []
    for (tA, cA, tB, cB) in dropped_edges:
        if isinstance(cA, tuple):
            if all(find((tA, ca)) == find((tB, cb)) for ca, cb in zip(cA, cB)):
                continue
        elif find((tA, cA)) == find((tB, cB)):
            continue
        out.append((tA, cA, tB, cB))
    return out


def cycle_labels(tree_edges, dropped_edges):
    """``(nonimplied, labels)``: each label is ``{table: [member cols]}``, one auxiliary
    variable per connected component of implication classes linked by dropped edges."""
    parent, find = _implication_uf(tree_edges)
    non = nonimplied_edges(tree_edges, dropped_edges)
    if not non:
        return non, []
    p2: dict = {}

    def f2(x):
        p2.setdefault(x, x)
        while p2[x] != x:
            p2[x] = p2[p2[x]]; x = p2[x]
        return x

    def _pairs(t, c):
        return [(t, cc) for cc in c] if isinstance(c, tuple) else [(t, c)]

    touched: set = set()
    for (tA, cA, tB, cB) in non:
        for a, b in zip(_pairs(tA, cA), _pairs(tB, cB)):
            ra, rb = find(a), find(b)
            touched.add(ra); touched.add(rb)
            r1, r2 = f2(ra), f2(rb)
            if r1 != r2:
                p2[r1] = r2
    comps: dict = {}
    for node in list(parent.keys()):
        r = find(node)
        if r in touched:
            comps.setdefault(f2(r), {}).setdefault(node[0], []).append(node[1])
    return non, list(comps.values())


def key_domains(tp):
    """The schema's key domains: connected components over the join columns ``(table, col)``
    of ``tp.KEYS``, two columns connected when they carry the same domain name or an
    ``FK_FEATS`` edge joins them. -> list of sorted ``(table, col)`` lists."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    nodes = []
    for t, cols in tp.KEYS.items():
        for c, dom in cols.items():
            nodes.append((t, c)); union((t, c), ("", dom))        # ("", dom): the domain's virtual node
    for child, edges in (getattr(tp, "FK_FEATS", None) or {}).items():
        for fk, par, ppk, _f in edges:
            union((child, fk), (par, ppk))
    comps: dict = {}
    for n in nodes:
        comps.setdefault(find(n), []).append(n)
    return sorted((sorted(v) for v in comps.values()), key=lambda v: v[0])


def hubs(tp, domain):
    """Tables whose primary key lies in ``domain``."""
    prim = getattr(tp, "PRIMARY", None) or {}
    return sorted({t for (t, c) in domain if prim.get(t) == c})


def clustering_kind(tp):
    """``"keydomain"`` when the whole schema joins on one key domain that one table owns as its
    primary key (JOB-light: ``title.id``); every table's rows are then conditioned on their
    key's cluster in a single clustering of that domain. Otherwise ``"table"``: each table's
    rows are clustered on their own join keys."""
    doms = key_domains(tp)
    return "keydomain" if len(doms) == 1 and len(hubs(tp, doms[0])) == 1 else "table"
