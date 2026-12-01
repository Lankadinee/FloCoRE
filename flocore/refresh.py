"""Retrain-free refresh of a key-domain model (JOB-light) on changed data: what counting can redo is
redone, what was learned is kept (the ``cm`` arm of EXP-056, which the counting-update and snapshot
copula arms matched to three decimals).

Refreshed from the new data, one pass per table:
  - the key index: the keys present in the new data, each with the cluster it had at build; a key
    the build never saw takes the cluster of the next key of the build's index (``KeyClusters.cluster_of``)
  - per table the distinct keys and their row counts
  - per attribute the cluster-conditional marginal (``KeyMarginal.fit``)
Frozen: the clustering (centroids, labels of the build's keys), the gated pairs, the flow nets and the
dial reference.

The input must be a full-key checkpoint: a key-sampled one has dropped half of the key -> cluster index,
and a dropped key's cluster cannot be recovered. Sampling is applied afterwards, to the refreshed model
(``flocore refresh --key-sample 0.5``), so the checkpoint that is served is sampled exactly as a build's is.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .keymarginal import KeyMarginal


def refresh_keydomain(model, ds, log=print):
    """-> (new model, info). ``model`` is not modified; ``ds`` is the changed data, loaded."""
    if model.get("kind") != "keydomain":
        raise ValueError("refresh: only key-domain models (IMDB / JOB-light) have a retrain-free refresh")
    if model.get("sample"):
        raise ValueError("refresh: the checkpoint is key-sampled; refresh needs the full-key base checkpoint "
                         "(sample the refreshed model instead: --key-sample)")
    tp = ds.tp; old = model["clusters"]; t0 = time.perf_counter()
    deg = {t: tp.tables[t].groupby(e["key"]).size() for t, e in model["tables"].items()}
    keys = np.unique(np.concatenate([d.index.to_numpy() for d in deg.values()]))
    pos = np.clip(np.searchsorted(old.keys, keys), 0, len(old.keys) - 1)
    known = np.asarray(old.keys)[pos] == keys
    cl = copy.copy(old)                                   # centroids, K, n_base frozen
    cl.keys = keys; cl.labels = np.asarray(old.labels)[pos].astype(np.int64)
    info = dict(keys_build=int(len(old.keys)), keys_now=int(len(keys)), keys_new=int((~known).sum()),
                keys_gone=int(len(old.keys) - known.sum()), new_in_singleton=int((cl.labels[~known] >= old.n_base).sum()), tables={})
    t_index = time.perf_counter() - t0
    out = dict(model, clusters=cl, tables={})
    for t, e in model["tables"].items():
        t1 = time.perf_counter(); df = tp.tables[t]; key = e["key"]; marg = {}
        for c in e["attrs"]:
            d = df.dropna(subset=[c])
            marg[c] = KeyMarginal(c not in e["ordinal"]).fit(d[key].to_numpy(), d[c].to_numpy(), cl)
        out["tables"][t] = dict(e, keys=deg[t].index.to_numpy(), counts=deg[t].to_numpy(), marg=marg)
        info["tables"][t] = dict(rows_build=int(np.asarray(e["counts"]).sum()), rows_now=int(len(df)),
                                 keys_build=int(len(e["keys"])), keys_now=int(len(deg[t])), seconds=round(time.perf_counter() - t1, 2))
        log(f"[refresh] {t:16s} rows {info['tables'][t]['rows_build']:>11,} -> {len(df):>11,}  keys {len(e['keys']):>9,} -> {len(deg[t]):>9,} "
            f"({info['tables'][t]['seconds']}s)")
    info["index_s"] = round(t_index, 2); info["seconds"] = round(time.perf_counter() - t0, 2)
    log(f"[refresh] key index {info['keys_build']:,} -> {info['keys_now']:,} keys ({info['keys_new']:,} new, {info['keys_gone']:,} gone; "
        f"{info['new_in_singleton']:,} new keys fell in a heavy-key cluster); {info['seconds']}s")
    return out, info
