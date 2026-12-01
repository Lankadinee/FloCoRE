"""Workload parsers. Every query becomes a :class:`Query`: tables, join equalities
(composite equalities between the same two tables merged into one tuple edge) and
predicates in the dataset's native shape:

* TPC-H / TPC-DS / STATS: ``{table: {col: [(op, encoded value), ...]}}``;
* IMDB: ``{table: {col: (lo, hi)}}``, inclusive integer bounds (None = open).
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

OPS = ("<=", ">=", "<", ">", "=")


@dataclass
class Query:
    aliases: list
    preds: dict
    true: float
    edges: list


def merge_composite_edges(edges):
    """Collapse several equalities between the same two tables into one composite edge
    (e.g. partsupp-lineitem on partkey AND suppkey). Two single-column edges would make
    the join graph cyclic and the spanning tree would silently drop one of them."""
    grouped = defaultdict(list)
    for (tA, cA, tB, cB) in edges:
        if tA <= tB:
            grouped[(tA, tB)].append((cA, cB))
        else:
            grouped[(tB, tA)].append((cB, cA))
    out = []
    for (tA, tB), pairs in grouped.items():
        if len(pairs) == 1:
            out.append((tA, pairs[0][0], tB, pairs[0][1]))
        else:
            out.append((tA, tuple(p[0] for p in pairs), tB, tuple(p[1] for p in pairs)))
    return out


def _parse_conjuncts(where, keys, col_table, encode, join_re, preds, edges):
    for conj in re.split(r"\s+AND\s+", where, flags=re.I):
        conj = conj.strip()
        jm = join_re.fullmatch(conj)
        if jm:
            tA, cA, tB, cB = jm.groups()
            if cA in keys.get(tA, {}) and cB in keys.get(tB, {}):
                edges.append((tA, cA, tB, cB))
            continue
        bm = re.match(r"(\w+)\s+between\s+(.+?)\s+and\s+(.+)", conj, re.I)
        if bm:
            col, a, b = bm.groups(); t = col_table(col)
            preds[t][col] += [(">=", encode(col, a)), ("<=", encode(col, b))]
            continue
        conj = re.sub(r"^\w+\.(\w+)", r"\1", conj)          # redundant table prefix
        for op in OPS:
            m = re.match(rf"(\w+)\s*{re.escape(op)}\s*(.+)", conj)
            if m and "." not in m.group(1):
                col = m.group(1)
                preds[col_table(col)][col].append((op, encode(col, m.group(2))))
                break


def _where(sql):
    w = sql.split(" WHERE ", 1)[1] if " WHERE " in sql else (sql.split(" where ", 1)[1] if " where " in sql else "")
    return w.rstrip(";")


def parse_tpch(line: str, tp) -> Query:
    from .tpch import KEYS, col_table
    sql, _, rest = line.partition("||")
    true = float(rest.split("||")[0])
    tables = [t for t in KEYS if re.search(r"\b" + t + r"\b", sql)]
    edges, preds = [], defaultdict(lambda: defaultdict(list))
    _parse_conjuncts(_where(sql), KEYS, col_table, tp.encode_value,
                     re.compile(r"(\w+)\.(\w+key)\s*=\s*(\w+)\.(\w+key)", re.I), preds, edges)
    return Query(tables, {t: dict(c) for t, c in preds.items()}, true, merge_composite_edges(edges))


def parse_synth(line: str, tp) -> Query:
    """Synthetic cells (``flocore.data.synth``): tables from the FROM clause, keys end in
    ``key``, attributes carry their table prefix; schema read off ``tp``."""
    sql, _, rest = line.partition("||")
    true = float(rest.split("||")[0])
    fm = re.search(r"\bFROM\b(.*?)\bWHERE\b", sql, re.I | re.S)
    tables = [t.strip() for t in fm.group(1).split(",") if t.strip() in tp.KEYS]
    edges, preds = [], defaultdict(lambda: defaultdict(list))
    _parse_conjuncts(_where(sql), tp.KEYS, tp.col_table, tp.encode_value,
                     re.compile(r"(\w+)\.(\w+key)\s*=\s*(\w+)\.(\w+key)", re.I), preds, edges)
    return Query(tables, {t: dict(c) for t, c in preds.items()}, true, merge_composite_edges(edges))


def parse_tpcds(line: str, tp) -> Query:
    from .tpcds import KEYS, col_table
    sql, _, rest = line.partition("||")
    true = float(rest.split("||")[0])
    fm = re.search(r"\bFROM\b(.*?)\bWHERE\b", sql, re.I | re.S)
    if fm:
        tables = [t.strip() for t in fm.group(1).split(",") if t.strip() in KEYS]
    else:
        tables = [t for t in KEYS if re.search(r"\b" + t + r"\b", sql)]
    edges, preds = [], defaultdict(lambda: defaultdict(list))
    _parse_conjuncts(_where(sql), KEYS, col_table, tp.encode_value,
                     re.compile(r"(\w+)\.(\w+_sk)\s*=\s*(\w+)\.(\w+_sk)", re.I), preds, edges)
    return Query(tables, {t: dict(c) for t, c in preds.items()}, true, edges)


_STATS_ALIAS = re.compile(r"(\w+)\s+as\s+(\w+)", re.I)
_STATS_JOIN = re.compile(r"(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)", re.I)


def parse_stats(line: str) -> Optional[Query]:
    """One ``test_sub_query:`` line: ``<SQL>||<group>||<idx>||<true>||``."""
    if not line.startswith("test_sub_query:"):
        return None
    parts = line[len("test_sub_query:"):].strip().split("||")
    sql = parts[0].strip()
    try:
        true = float(parts[-2].strip())
    except (IndexError, ValueError):
        return None
    frm = re.split(r"\bwhere\b", re.split(r"\bfrom\b", sql, flags=re.I)[1], flags=re.I)[0]
    amap = {m.group(2).lower(): m.group(1).lower() for m in _STATS_ALIAS.finditer(frm)}
    where = re.split(r"\bwhere\b", sql, flags=re.I, maxsplit=1)[1] if re.search(r"\bwhere\b", sql, re.I) else ""
    edges, preds = [], defaultdict(lambda: defaultdict(list))
    for conj in re.split(r"\band\b", where.rstrip(";").strip(), flags=re.I):
        conj = conj.strip()
        if not conj:
            continue
        jm = _STATS_JOIN.fullmatch(conj)
        if jm:
            a1, c1, a2, c2 = (g.lower() for g in jm.groups())
            if amap.get(a1) and amap.get(a2):
                edges.append((amap[a1], c1, amap[a2], c2))
            continue
        bm = re.match(r"(\w+)\.(\w+)\s+between\s+(.+?)\s+and\s+(.+)", conj, re.I)
        if bm:
            al, col, lo, hi = bm.groups(); t = amap.get(al.lower())
            if t:
                preds[t][col.lower()] += [(">=", float(lo.strip())), ("<=", float(hi.strip()))]
            continue
        for op in OPS:
            m = re.match(rf"(\w+)\.(\w+)\s*{re.escape(op)}\s*(.+)", conj)
            if m:
                al, col, val = m.groups(); t = amap.get(al.lower())
                if t:
                    try:
                        preds[t][col.lower()].append((op, float(val.strip())))
                    except ValueError:
                        pass
                break
    aliases, seen = [], set()
    for al in re.findall(r"\bas\s+(\w+)", sql, re.I):
        t = amap.get(al.lower())
        if t and t not in seen:
            seen.add(t); aliases.append(t)
    return Query(aliases, {t: dict(c) for t, c in preds.items()}, true, merge_composite_edges(edges))


_IMDB_PRED = re.compile(r"(\w+)\.(\w+)\s*(>=|<=|=|>|<)\s*(-?\d+)")
_IMDB_JOIN = re.compile(r"(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)")
_IMDB_FROM = re.compile(r"\bfrom\s+(.+?)\s+where\b", re.I | re.S)


def parse_imdb(line: str, tp) -> Optional[Query]:
    """``sql||true||...`` (JOB-light). Aliases are resolved from the FROM clause, so the query
    is over table names; ``a.key = b.key`` conjuncts between key columns of ``tp.KEYS`` are the
    join edges and ``a.col op int`` conjuncts the inclusive integer bounds ``{table: {col: (lo, hi)}}``."""
    parts = line.split("||")
    try:
        true = float(parts[1])
    except (IndexError, ValueError):
        return None
    sql = parts[0]
    fm = _IMDB_FROM.search(sql)
    if not fm:
        return None
    alias = {}
    for item in fm.group(1).split(","):
        toks = [x for x in item.split() if x.lower() != "as"]
        if toks and toks[0] in tp.KEYS:
            alias[toks[-1]] = toks[0]
    tables = sorted(set(alias.values()))
    if not tables:
        return None
    edges = []
    for a, ca, b, cb in _IMDB_JOIN.findall(sql):
        ta, tb = alias.get(a), alias.get(b)
        if ta and tb and ta != tb and ca in tp.KEYS[ta] and cb in tp.KEYS[tb]:
            edges.append((ta, ca, tb, cb))
    preds = {}
    for a, col, op, val in _IMDB_PRED.findall(sql):
        t = alias.get(a)
        if t is None or col in tp.KEYS[t]:
            continue
        v = int(val)
        lo, hi = preds.setdefault(t, {}).get(col, (None, None))
        if op == "=":
            lo = hi = v
        elif op == ">":
            lo = v + 1 if lo is None else max(lo, v + 1)
        elif op == ">=":
            lo = v if lo is None else max(lo, v)
        elif op == "<":
            hi = v - 1 if hi is None else min(hi, v - 1)
        elif op == "<=":
            hi = v if hi is None else min(hi, v)
        preds[t][col] = (lo, hi)
    return Query(tables, preds, true, merge_composite_edges(edges))
