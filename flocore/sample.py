"""Row sampling of the stored join keys: a bounded-memory checkpoint, drawn at build (or post hoc).

A self-contained checkpoint carries one entry per table row (its join keys and its cluster id);
at SF30 that is 5 GB resident and every per-query temporary scales with it. ``sample_keys`` keeps,
in every cluster of a fact table, ``k_c`` of its ``n_c`` rows chosen uniformly without replacement
and gives the cluster the weight ``cluster_w[c] = n_c / k_c``, folded into the cluster selectivity
at inference (``TableSelector.cluster_sel``), so the engine's row mass ``sel_K[cluster] x child
messages`` sums per cluster to the same total as before: single-table estimates are unchanged and
joins become Horvitz-Thompson estimates over the kept rows. The learned model (marginals, clusters,
flow nets) is untouched. Clusters of at most ``min_rows`` rows are kept whole (the exactly stored
small supports and the heavy-key singletons).

Only the fact tables are sampled (``fact_tables``): a table whose primary key is not a join key is
the many side of every join it takes part in (TPC-H lineitem; the TPC-DS sales / returns /
inventory tables; the STATS activity tables), and those hold the bytes. A table other tables join
on its key is kept whole: dropping one of its rows drops every row that references it, and the
weights of a small dimension are coarse (TPC-DS with the dimensions sampled: tree p95 q-error
1.44 -> 1.66, deviation p99 1.50 against 1.05 with the fact tables alone; cyclic queries that match
fact rows through dimension keys collapse).

``frac`` keeps that fraction of each sampled cluster (k_c = ceil(frac n_c)); ``cap`` bounds the rows
per cluster (k_c <= cap), which makes the resident keys independent of the data size.

Single-key-domain models (``kind == "keydomain"``, JOB-light) store one row per distinct key and
table, and every table shares one clustering of the domain, so a key is kept or dropped in every
table at once: key ``k`` is kept iff ``hash(k) < p_c`` for its cluster ``c`` (p_c = k_c / n_c over
the keys per cluster, 1 for clusters of at most ``min_rows`` keys, the heavy singletons among them),
the clustering index is cut to the kept keys, each table's clusters are reweighted
``cluster_w[c] = mass_c / kept mass_c``, and a j-table join is scaled per cluster by p_c^(j-1) at
the root (``KeyDomainSelector.cluster_factor``), which is exact because every row of a join shares
the key, hence the cluster, in every table.

At build (``config.KEY_SAMPLE``, ``flocore build --key-sample 0.5``) the sampling runs on the freshly
built model, so the checkpoint only ever holds the kept rows; ``flocore sample-keys`` does the same
on a full checkpoint, bitwise the same keys for the same seed.
"""
import copy
import time

import numpy as np


def fact_tables(tp):
    """The tables sampled: a table whose primary key (``tp.PRIMARY``) is not a join key of the
    schema is the many side of every join it takes part in; the others own a key that other tables
    join on and are kept whole."""
    prim = getattr(tp, "PRIMARY", None) or {}
    out = []
    for t, cols in tp.KEYS.items():
        pk = prim.get(t)
        pk = pk if isinstance(pk, tuple) else ((pk,) if pk else ())
        if not pk or not all(c in cols for c in pk):
            out.append(t)
    return sorted(out)


def parse_spec(spec):
    """``"0.5"`` -> dict(frac=0.5, cap=None); ``"cap=300000"`` -> dict(frac=None, cap=300000);
    ``""`` / ``None`` -> None (full keys)."""
    if not spec:
        return None
    spec = str(spec)
    if spec.startswith("cap="):
        return dict(frac=None, cap=int(spec[4:]))
    try:
        frac = float(spec)
    except ValueError:
        raise ValueError(f"key sample spec {spec!r}: expected a fraction in (0, 1) or cap=N") from None
    if not 0 < frac < 1:
        raise ValueError(f"key sample spec {spec!r}: the fraction must be in (0, 1)")
    return dict(frac=frac, cap=None)


def hash01(v, seed):
    """Deterministic uniform [0, 1) per key value (splitmix64 finaliser of value ^ seed); the keep
    decision of a key-domain key, the same in every table."""
    x = np.asarray(v).astype(np.int64).astype(np.uint64) ^ np.uint64((seed * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) % 2 ** 64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / 2 ** 53)


def _target(sizes, frac, cap, min_rows):
    """Rows to keep per cluster."""
    k = sizes.astype(np.int64).copy()
    big = sizes > min_rows
    if frac is not None:
        k[big] = np.ceil(frac * sizes[big]).astype(np.int64)
    if cap is not None:
        k[big] = np.minimum(k[big], cap)
    k[big] = np.maximum(k[big], min_rows)
    return np.minimum(k, sizes)


def _keep_uniform(cl, sizes, k, rng):
    """Mask: for each cluster c, k[c] of its rows chosen uniformly without replacement."""
    u = rng.random(len(cl))
    order = np.lexsort((u, cl))                     # by cluster, then by the random draw
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rank = np.arange(len(cl)) - start[cl[order]]    # position within the cluster
    keep = np.zeros(len(cl), dtype=bool)
    keep[order[rank < k[cl[order]]]] = True
    return keep


def _apply(e, keep, sizes):
    """Rewrite table entry ``e`` to the kept rows with per-cluster weights n_c / k_c."""
    cl = np.asarray(e["row_cl"])
    kept = np.bincount(cl[keep], minlength=len(sizes))
    w = np.zeros(len(sizes), dtype=np.float64)
    nz = kept > 0
    w[nz] = sizes[nz] / kept[nz]
    e["keys"] = {c: np.ascontiguousarray(v[keep]) for c, v in e["keys"].items()}
    e["row_cl"] = np.ascontiguousarray(cl[keep])
    e["cluster_w"] = w
    e["cluster_n"] = sizes.astype(np.int64)
    return int(keep.sum())


def sample_keys(model, tp, frac=None, cap=None, seed=0, min_rows=1000, log=None):
    """A new model dict (the input is not modified) whose fact tables (``fact_tables(tp)``; ``tp``
    may be None for a key-domain model) carry sampled rows. ``model['sample']`` records frac / cap /
    seed / min_rows and the per-table row counts."""
    if frac is None and cap is None:
        raise ValueError("give frac and/or cap")
    if model.get("kind") == "keydomain":
        return sample_keydomain(model, frac=frac, cap=cap, seed=seed, min_rows=min_rows, log=log)
    t0 = time.perf_counter()
    out = dict(model, tables={t: dict(e) for t, e in model["tables"].items()})
    rng = np.random.default_rng(seed)
    facts = fact_tables(tp)
    info = dict(frac=frac, cap=cap, seed=seed, min_rows=min_rows, fact_tables=facts, tables={})
    for t, e in out["tables"].items():
        if t not in facts or not e.get("per_cluster") or "keys" not in e:
            continue
        sizes = np.bincount(np.asarray(e["row_cl"]), minlength=e["K"])
        k = _target(sizes, frac, cap, min_rows)
        if (k == sizes).all():
            continue
        n_kept = _apply(e, _keep_uniform(np.asarray(e["row_cl"]), sizes, k, rng), sizes)
        info["tables"][t] = dict(n=int(sizes.sum()), kept=n_kept)
    info["seconds"] = round(time.perf_counter() - t0, 2)
    out["sample"] = info
    if log:
        for t, d in info["tables"].items():
            log(f"[sample] {t}: {d['kept']:,} of {d['n']:,} rows kept ({d['kept'] / d['n']:.3f})")
    return out


def sample_keydomain(model, frac=None, cap=None, seed=0, min_rows=1000, log=None):
    """Key-domain model (JOB-light): keep key ``k`` in every table iff ``hash(k) < p_c`` for its
    cluster, cut the clustering index to the kept keys, reweight each table's clusters by
    mass / kept mass. ``model['sample']['p']`` is the per-cluster p used by
    ``KeyDomainSelector.cluster_factor``."""
    t0 = time.perf_counter()
    cl = model["clusters"]
    sizes = np.bincount(np.asarray(cl.labels), minlength=int(cl.K))
    k = _target(sizes, frac, cap, min_rows)
    p = np.ones(len(sizes))
    nz = sizes > 0
    p[nz] = k[nz] / sizes[nz]
    out = dict(model, tables={t: dict(e) for t, e in model["tables"].items()})
    keep_dom = hash01(cl.keys, seed) < p[np.asarray(cl.labels)]
    new_cl = copy.copy(cl)
    new_cl.keys = np.ascontiguousarray(np.asarray(cl.keys)[keep_dom])
    new_cl.labels = np.ascontiguousarray(np.asarray(cl.labels)[keep_dom])
    out["clusters"] = new_cl
    info = dict(kind="keydomain", frac=frac, cap=cap, seed=seed, min_rows=min_rows, tables={}, p=p,
                keys=int(len(cl.keys)), kept_keys=int(keep_dom.sum()))
    for t, e in out["tables"].items():
        keys = np.asarray(e["keys"]); counts = np.asarray(e["counts"], np.float64)
        c = cl.cluster_of(keys)
        keep = hash01(keys, seed) < p[c]
        mass = np.bincount(c, weights=counts, minlength=len(sizes))
        kept = np.bincount(c[keep], weights=counts[keep], minlength=len(sizes))
        w = np.zeros(len(sizes)); m = kept > 0
        w[m] = mass[m] / kept[m]
        e["keys"] = np.ascontiguousarray(keys[keep]); e["counts"] = np.ascontiguousarray(np.asarray(e["counts"])[keep])
        e["cluster_w"] = w; e["cluster_mass"] = mass
        info["tables"][t] = dict(n=int(len(keys)), kept=int(keep.sum()), rows=float(mass.sum()),
                                 lost_mass=float(mass[~m].sum() / max(mass.sum(), 1)))
    info["seconds"] = round(time.perf_counter() - t0, 2)
    out["sample"] = info
    if log:
        log(f"[sample] domain: {info['kept_keys']:,} of {info['keys']:,} keys kept; {(p < 1).sum()} of {len(p)} clusters sampled")
        for t, d in info["tables"].items():
            log(f"[sample] {t}: {d['kept']:,} of {d['n']:,} keys kept ({d['kept'] / d['n']:.3f}); mass lost {d['lost_mass']:.2e}")
    return out


def key_bytes(model):
    """Resident bytes of what inference holds per row: join keys + cluster ids of every table, or
    for a key-domain model the per-table keys + counts and the clustering index."""
    tot = 0
    for e in model["tables"].values():
        if model.get("kind") == "keydomain":
            tot += np.asarray(e["keys"]).nbytes + np.asarray(e["counts"]).nbytes
            continue
        tot += sum(np.asarray(v).nbytes for v in e.get("keys", {}).values())
        if e.get("row_cl") is not None:
            tot += np.asarray(e["row_cl"]).nbytes
    if model.get("kind") == "keydomain":
        cl = model["clusters"]
        tot += np.asarray(cl.keys).nbytes + np.asarray(cl.labels).nbytes
    return tot
