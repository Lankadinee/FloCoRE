"""Freeze the canonical TPC-H query set for the scale-factor sweep (EXP-072).

Source: the shipped SF1 workloads (`tpch_uniform_sf1/queries/join_workload_tree_only.sql`, the
323 queries the paper evaluates for tpch_unif, and the 8 cyclic queries of `join_workload.sql`
that `bench --cyclic` runs). The inline per-SF truth is dropped; query text + tag are kept:

    queries/canonical_tree_only.sql    SQL||@tag@   (323)
    queries/canonical_cyclic.sql       SQL||@tag@   (8)

`truths.py` recomputes only the truth column per SF. Every predicate is on a non-key
attribute whose domain does not grow with SF (asserted here), so one frozen text selects the
same fraction of the join at every SF.
"""
from __future__ import annotations

import hashlib, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flocore.data import load_dataset            # noqa: E402
from flocore.bench import is_cyclic               # noqa: E402
from flocore.data.tpch import KEYS                # noqa: E402

SRC = Path("/datadrive500/cardinality-estimation-data/original_data/tpch_uniform_sf1/queries")
OUT = Path(__file__).resolve().parent / "queries"
KEYCOLS = {c for t in KEYS.values() for c in t}
PRED = re.compile(r"\b([a-z]{1,2}_[a-z]+)\b\s*(<=|>=|<|>|=|!=)\s*('[^']*'|-?[0-9.]+)")


def strip(path):
    out = []
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        sql, _, rest = ln.partition("||")
        tag = rest.split("||", 1)[1]
        out.append((sql.strip(), tag.strip()))
    return out


def write(name, rows):
    body = "\n".join(f"{s}||{t}" for s, t in rows) + "\n"
    (OUT / name).write_text(body)
    print(f"[canonical] {name}: {len(rows)} queries, sha256 {hashlib.sha256(body.encode()).hexdigest()[:16]}")


def main():
    OUT.mkdir(exist_ok=True)
    tree = strip(SRC / "join_workload_tree_only.sql")
    ds = load_dataset("tpch_unif")
    full = strip(SRC / "join_workload.sql")
    qs = ds.parse(str(SRC / "join_workload.sql"))
    assert len(qs) == len(full)
    cyc = [(s, t) for (s, t), q in zip(full, qs) if is_cyclic(q)]
    for s, t in tree + cyc:
        for col, op, lit in PRED.findall(s):
            assert col not in KEYCOLS, f"key-column literal predicate in {t}: {col} {op} {lit}"
    tags = [t for _, t in tree]; assert len(set(tags)) == len(tags)
    write("canonical_tree_only.sql", tree)
    write("canonical_cyclic.sql", cyc)


if __name__ == "__main__":
    main()
