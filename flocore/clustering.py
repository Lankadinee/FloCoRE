"""Clustering: the conditioning context of every marginal and copula.

* Per-table datasets (TPC-H, TPC-DS, STATS): each table's rows are k-means clustered in
  the joint space of its own join keys (``key`` features) or a mass-stratified feature
  set (``rich``: keys + within-table key frequency + cross-table fan-out + attribute
  ECDFs, STATS). The top-N keys by cross-table fan-out become singleton clusters (ids >= K).
* Single-key-domain schemas (detected by ``joingraph.clustering_kind``; JOB-light): the shared
  key domain is clustered once (:class:`KeyClusters`), with the heavy keys by total
  cross-table mass carved out the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from . import config


def child_edges(tp, table):
    """(child, child_fk_col, parent_pk_col) for every FK referencing ``table``."""
    return [(child, fk, ppk) for child, edges in tp.FK_FEATS.items()
            for (fk, parent, ppk, _f) in edges if parent == table]


def _fanout(tp, table, df):
    fo = np.zeros(len(df), np.float64)
    for child, fk, ppk in child_edges(tp, table):
        if ppk in df.columns:
            fo += df[ppk].map(tp.tables[child][fk].value_counts()).fillna(0.0).to_numpy()
    return fo


def key_features(tp, table):
    """Standardised values of the table's join keys (NULL -> 0 = the mean)."""
    df = tp.tables[table]
    feats = []
    for kc in tp.KEYS[table]:
        v = df[kc].to_numpy().astype(np.float64)
        feats.append(np.nan_to_num((v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)))
    return np.stack(feats, axis=1).astype(np.float32)


def _zlog(cnt):
    lv = np.log1p(np.asarray(cnt, np.float64))
    s = lv.std()
    return (lv - lv.mean()) / (s + 1e-9) if s > 1e-9 else None


def _ecdf(v):
    if v.dtype.kind not in "if":
        v = pd.factorize(v)[0]
    n = len(v)
    ranks = np.empty(n, np.float64); ranks[np.argsort(v, kind="mergesort")] = np.arange(n)
    return ranks / max(n - 1, 1)


def rich_features(tp, table, mass_weight=config.MASS_WEIGHT):
    """Join keys + mass_weight x (fan-in, fan-out) + attribute ECDFs, so clusters split
    on join mass first."""
    df = tp.tables[table]
    feats = list(key_features(tp, table).T)
    for kc in tp.KEYS[table]:
        z = _zlog(df[kc].map(df[kc].value_counts()).to_numpy())
        if z is not None:
            feats.append(mass_weight * z)
    for child, fk, ppk in child_edges(tp, table):
        if ppk not in df.columns:
            continue
        z = _zlog(df[ppk].map(tp.tables[child][fk].value_counts()).fillna(0.0).to_numpy())
        if z is not None:
            feats.append(mass_weight * z)
    for c in attr_cols(tp, table):
        feats.append(_ecdf(df[c].to_numpy()))
    return np.stack(feats, axis=1).astype(np.float32)


def attr_cols(tp, table):
    """Non-key, non-excluded columns with 1 < nunique <= RICH_ATTR_MAX_FRAC of the rows (default
    20 %: skips constants and near-unique ids / free text, and with them every continuous
    attribute): the attributes the rich features and the gate summarise."""
    df = tp.tables[table]
    out = []
    for c in df.columns:
        if c in tp.KEYS[table] or c in tp.EXCLUDE_ATTRS:
            continue
        nun = df[c].nunique()
        if 1 < nun <= config.RICH_ATTR_MAX_FRAC * len(df):
            out.append(c)
    return out


def _rank_corr(x, y):
    """|Spearman| with tie-averaged ranks (NaN ranks last); 0 if either side is constant.
    The old repo ranked ties by row position, which made any tied column look correlated with
    the row order (= the chronological ids on STATS); EXP-071 corrects that."""
    def rk(a):
        a = np.asarray(a, np.float64); a = np.where(np.isnan(a), np.inf, a)
        return rankdata(a, method="average")
    xr, yr = rk(x), rk(y); xr = xr - xr.mean(); yr = yr - yr.mean()
    d = xr.std() * yr.std()
    return abs(float((xr * yr).mean() / d)) if d > 1e-12 else 0.0


def rich_gate_score(tp, table):
    """Clustering-free rich-vs-key signal, query independent: how much a selective predicate on
    this table would be smeared across rows of unequal join mass by key-only clusters =
    mean_a |Spearman(attr_a, cross-table fan-out)| x log10(fan-out p99 / p50(fan-out > 0) + 1).
    0 when the table has no child edges or a constant fan-out. -> (score, detail dict)."""
    edges = child_edges(tp, table)
    df = tp.tables[table]
    det = dict(edges=len(edges), attrs=0, skew=0.0, mean_abs_rho=0.0, rho={})
    if not edges:
        return 0.0, det
    fo = _fanout(tp, table, df)
    if fo.std() < 1e-9 or fo.max() == 0:
        return 0.0, det
    pos = fo[fo > 0]
    skew = float(np.percentile(fo, 99) / max(np.percentile(pos, 50), 1e-9))
    for a in attr_cols(tp, table):
        v = df[a].to_numpy()
        if v.dtype.kind not in "if":
            v = pd.factorize(v)[0]
        v = np.asarray(v, np.float64)
        if np.nanstd(v) < 1e-9:
            continue
        det["rho"][a] = _rank_corr(v, fo)
    det["attrs"] = len(det["rho"]); det["skew"] = skew
    det["mean_abs_rho"] = float(np.mean(list(det["rho"].values()))) if det["rho"] else 0.0
    return det["mean_abs_rho"] * float(np.log10(max(skew, 1.0) + 1.0)), det


def resolve_feats(tp, table, feats):
    """'key' / 'rich' as given; 'auto' -> rich iff rich_gate_score > config.RICH_GATE_THRESH.
    -> (feats, score or None)."""
    if feats == "auto":
        s, _ = rich_gate_score(tp, table)
        return ("rich" if s > config.RICH_GATE_THRESH else "key"), s
    if feats not in ("key", "rich"):
        raise ValueError(f"cluster feats {feats!r}: expected key / rich / auto")
    return feats, None


def heavy_mask(tp, table, N):
    """Rows holding the top-N keys by cross-table fan-out (None: no children / N <= 0)."""
    if N <= 0 or not child_edges(tp, table):
        return None
    df = tp.tables[table]
    fo = _fanout(tp, table, df)
    if not (fo > 0).any():
        return None
    N = min(N, len(df))
    mask = np.zeros(len(df), bool)
    mask[np.argpartition(-fo, N - 1)[:N]] = True
    return mask


def cluster_table(tp, table, feats="key"):
    """-> dict(row_cl, cent, K, alpha, gate_rows, feats, gate_score): light clusters 0..K-1 by
    k-means on KMEANS_SAMPLE non-heavy rows (rng 0), heavy keys K.. one cluster each.
    ``feats`` is key / rich / auto (resolved per table by :func:`resolve_feats`)."""
    df = tp.tables[table]
    heavy = heavy_mask(tp, table, config.HEAVY_KEYS)
    nh = np.ones(len(df), bool) if heavy is None else ~heavy
    feats, gate_score = resolve_feats(tp, table, feats)
    feat = rich_features(tp, table) if feats == "rich" else key_features(tp, table)
    rng = np.random.default_rng(0)
    pool = np.flatnonzero(nh)
    fit_idx = rng.choice(pool, min(config.KMEANS_SAMPLE, len(pool)), replace=False)
    with threadpool_limits(limits=1):          # multi-threaded Lloyd is not reproducible run to run
        km = KMeans(n_clusters=config.K, random_state=config.KMEANS_SEED, n_init=config.KMEANS_N_INIT).fit(feat[fit_idx])
        row_cl = km.predict(feat).astype(np.int64)
    cent = km.cluster_centers_.astype(np.float32)
    n_heavy = 0
    if heavy is not None and heavy.any():
        ppk = child_edges(tp, table)[0][2]
        hidx = np.flatnonzero(heavy)
        uniq, inv = np.unique(df[ppk].to_numpy()[hidx], return_inverse=True)
        n_heavy = len(uniq)
        row_cl[hidx] = config.K + inv
        cent = np.vstack([cent, np.stack([feat[hidx[inv == g]].mean(axis=0) for g in range(n_heavy)]).astype(np.float32)])
    Kt = config.K + n_heavy
    alpha = np.ones(Kt)                        # weight of a cluster's own marginal: no shrinkage toward the global one (2026-11-20)
    # the gate's row draw continues the same rng stream after the k-means draw
    gsel = pool if len(pool) <= config.GATE_SAMPLE else rng.choice(pool, config.GATE_SAMPLE, replace=False)
    return dict(row_cl=row_cl, cent=cent, K=Kt, alpha=alpha, gate_rows=gsel, feats=feats, gate_score=gate_score)


class KeyClusters:
    """k-means over a shared join-key domain; keys sorted, ``labels[i]`` = cluster of
    ``keys[i]``; heavy keys carved as singleton clusters ids >= n_base."""

    def __init__(self, keys, feat, heavy_mass=None):
        self.keys = np.asarray(keys)
        X = np.asarray(feat, np.float32)
        K = int(min(config.K, len(X)))
        km = KMeans(n_clusters=K, random_state=config.KMEANS_SEED, n_init=config.KMEANS_N_INIT)
        with threadpool_limits(limits=1):      # multi-threaded Lloyd is not reproducible run to run
            self.labels = km.fit_predict(X).astype(np.int64)
        self.centroids = km.cluster_centers_.astype(np.float32)
        self.n_base = self.K = K
        if heavy_mass is not None and config.HEAVY_KEYS > 0:
            N = int(min(config.HEAVY_KEYS, len(self.keys)))
            hk = self.keys[np.argpartition(-heavy_mass, N - 1)[:N]]
            pos = np.clip(np.searchsorted(self.keys, hk), 0, len(self.keys) - 1)
            pos = pos[self.keys[pos] == hk]
            self.labels[pos] = K + np.arange(len(pos))
            self.centroids = np.vstack([self.centroids, X[pos]]).astype(np.float32)
            self.K = K + len(pos)

    def cluster_of(self, keys) -> np.ndarray:
        pos = np.clip(np.searchsorted(self.keys, np.asarray(keys)), 0, len(self.keys) - 1)
        return self.labels[pos]
