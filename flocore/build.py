"""Build a FloCoRE model from raw data, in one pass.

Per table: global marginals; if the table is large enough, row clusters (+ heavy-key
singletons), per-cluster marginals, the MI pair gate on midpoint PIT, and one flow net
over the gated pairs trained on jittered PIT; small / root tables get a global
Gaussian-copula model. A schema whose tables all join on one key domain owned by one
hub table (JOB-light) is detected from the join graph and gets one clustering of that
domain, shared by every table (``build_keydomain``).

The checkpoint is self-contained: it carries every table's join-key columns (one value
per row, in ``row_cl`` order; a sample of the rows with per-cluster weights when
``config.KEY_SAMPLE`` is set, see ``flocore.sample``) and the categorical literal maps, so
inference never reads the data; and per gated pair the dial's build-time reference ``dial_rho0`` (the
per-cluster rank correlation of the training rows), so the drift dial is calibrated
without a second pass over the data.

Clusters, marginals, the gate and the dial reference do not depend on the seed; only
the flow nets do, so one call builds the base once and trains a net per seed.
"""
from __future__ import annotations

import contextlib
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from . import config
from .clustering import KeyClusters, cluster_table
from .copula.dial import reference_rho
from .copula.train import GPU_LOCK, TrainingPool, train, training_pit
from .data.joingraph import hubs, key_domains
from .dependence import gate, jitter_rng, pit_rows
from .keymarginal import KeyMarginal
from .marginals import Marginal


def join_keys(tp, t):
    """The join-key columns of table ``t`` in row order (row i here is row i of ``row_cl``),
    stored in the checkpoint so inference never reads the data (the engine's only per-row
    input besides the cluster ids). Object columns are made numeric as the engine would."""
    df = tp.tables[t]
    out = {}
    for c in tp.KEYS[t]:
        a = df[c].to_numpy()
        out[c] = pd.to_numeric(pd.Series(a), errors="raise").to_numpy() if a.dtype.kind == "O" else np.array(a)
    return out


def is_self_contained(model):
    """True when the checkpoint carries everything inference needs (no data tables)."""
    return model.get("kind") in ("keydomain", "imdb") or all("keys" in e for e in model["tables"].values())


def embed_keys(model, ds):
    """Add the join keys (and the categorical literal maps) of ``ds`` to a checkpoint built
    before keys were stored. The data must be the data the model was built on: row counts
    are checked against ``n`` / ``row_cl``."""
    tp = ds.tp
    for t, e in model["tables"].items():
        n = len(tp.tables[t])
        if n != e["n"] or (e.get("row_cl") is not None and len(e["row_cl"]) != n):
            raise ValueError(f"{t}: data has {n:,} rows, the model {e['n']:,}: not the data it was built on")
        e["keys"] = join_keys(tp, t)
    model["cat_map"] = dict(getattr(tp, "cat_map", {}) or {})
    return model


def dial_reference(pairs, cols, U, cl, K, values):
    """(n_pairs, K) float32 build-time reference rho of every gated pair from the training PIT
    rows U (over ``cols``, the union of the pair columns), their clusters and the raw values
    behind them (``values(c)``, aligned with U's rows): the dial's calibration, stored in the
    checkpoint as ``dial_rho0``."""
    out = np.full((len(pairs), K), np.nan, np.float32)
    for p, (a, b) in enumerate(pairs):
        Up = U[:, [cols.index(a), cols.index(b)]]
        Xp = np.stack([np.asarray(values(a), np.float64), np.asarray(values(b), np.float64)], 1)
        out[p] = reference_rho(Up, cl, K, Xp)
    return out


def _fit_flow(table, pairs, cols, U, cl, cent, seeds, dev, log, eager=False):
    """Train one flow net per seed over ``pairs`` from the jittered-PIT rows U (over ``cols``)
    with cluster ids cl; -> {seed: net record}. Runs in a worker thread with its own CUDA
    stream (tables train concurrently; see train.GPU_LOCK)."""
    ab = [(cols.index(a), cols.index(b)) for a, b in pairs]
    cuda = dev.type == "cuda"
    with torch.cuda.stream(torch.cuda.Stream(dev)) if cuda else contextlib.nullcontext():
        with GPU_LOCK:
            pool = TrainingPool(U, cl, len(cent), ab, config.FLOW["S"], dev)
            cent_t = torch.as_tensor(np.asarray(cent), dtype=torch.float32, device=dev)
        out = {}
        for s in seeds:
            net, secs, skipped = train(pool, cent_t, len(pairs), s, log=log, graph=False if eager else None)
            n_par = sum(p.numel() for p in net.parameters())
            out[s] = dict(kind="flow", state={k: v.detach().cpu() for k, v in net.state_dict().items()}, train_s=round(secs, 1),
                          skipped=skipped, n_params=n_par, n_train_rows=int(len(pool.rows)))
            log(f"  [{table}] flow seed {s}: {len(pairs)} pairs, {len(pool.rows):,} rows, {secs:.0f}s, skipped {skipped}")
            del net
        del pool
        if cuda:
            torch.cuda.current_stream().synchronize()
            with GPU_LOCK:
                torch.cuda.empty_cache()
    return out


def _pair_cols(pairs, attrs):
    return sorted({c for p in pairs for c in p}, key=attrs.index)


def _workers(dev, eager):
    return ThreadPoolExecutor(max_workers=config.TRAIN_WORKERS if dev.type == "cuda" and not eager else 1)


def _collect(jobs, t0, log):
    out = {t: f.result() for t, f in jobs.items()}
    log(f"[build] flow-net jobs done ({time.time() - t0:.1f}s since build start)")
    return out


def build_tables(ds, seeds, dev, log=print, eager=False):
    """TPC-H / TPC-DS / STATS -> {seed: model}."""
    tp = ds.tp
    base, nets, times = {}, {}, {}
    ex = _workers(dev, eager); t_build = time.time()
    for t in tp.tables:
        t0 = time.time()
        df = tp.tables[t]; keyset = set(tp.KEYS[t])
        attrs = [c for c in df.columns if c not in keyset and c not in tp.EXCLUDE_ATTRS]
        gmarg = {c: Marginal(df[c].to_numpy(), c in tp.CAT_COLS) for c in attrs}
        per_cluster = len(tp.KEYS[t]) > 0 and len(df) >= config.MIN_ROWS and len(attrs) > 0
        e = dict(per_cluster=per_cluster, n=len(df), attrs=attrs, gmarg=gmarg, keys=join_keys(tp, t))
        if per_cluster:
            C = cluster_table(tp, t, config.CLUSTER_FEATS)
            row_cl, K, alpha = C["row_cl"], C["K"], C["alpha"]
            e["cluster_feats"] = C["feats"]; e["cluster_gate"] = C["gate_score"]
            if C["gate_score"] is not None:
                log(f"  [{t}] cluster gate {C['gate_score']:.3f} (thresh {config.RICH_GATE_THRESH}) -> {C['feats'].upper()} features")
            cmarg = {c: [None] * K for c in attrs}
            for k in range(K):
                m = row_cl == k
                if (k >= config.K or m.sum() >= config.MIN_CLUSTER_ROWS) and m.any():
                    sub = df[m]
                    for c in attrs:
                        x = sub[c].to_numpy()
                        if np.isfinite(x.astype(np.float64)).any():      # all-NULL in the cluster (heavy singletons): no own marginal
                            cmarg[c][k] = Marginal(x, c in tp.CAT_COLS)
            e.update(row_cl=row_cl.astype(np.uint8 if K <= 255 else np.uint16), alpha=alpha, cmarg=cmarg,
                     K=K, cent=C["cent"], pairs=[], pair_rhos=np.zeros(0, np.float32))
            if len(attrs) >= 2:
                ps = C["gate_rows"]; scl = row_cl[ps]; samp = df.iloc[ps]
                U = {c: pit_rows(gmarg[c], cmarg[c], alpha, samp[c].to_numpy(), scl) for c in attrs}
                ok = {c: samp[c].notna().to_numpy() & np.isfinite(U[c]) for c in attrs}
                g = gate(attrs, U, ok, scl)
                e["pairs"] = [(a, b) for a, b, _, _ in g]
                e["pair_rhos"] = np.array([r for _, _, r, _ in g], np.float32)
                e["gate_scores"] = [s for _, _, _, s in g]
            if e["pairs"]:
                cols = _pair_cols(e["pairs"], attrs)
                U, cl, idx = training_pit(t, cols, lambda c: df[c].to_numpy(), gmarg, cmarg, alpha, row_cl)
                e["dial_rho0"] = dial_reference(e["pairs"], cols, U, cl, K, lambda c: df[c].to_numpy()[idx])
                nets[t] = ex.submit(_fit_flow, t, e["pairs"], cols, U, cl, e["cent"], seeds, dev, log, eager)
        else:
            cop = [c for c in attrs if c not in tp.DATE_COLS]
            e["cop_cols"] = cop
            e["sigma"] = np.eye(max(len(cop), 1))
            if len(cop) >= 2:
                samp = df if len(df) <= 200_000 else df.sample(200_000, random_state=0)
                Z = []
                for c in cop:
                    v = samp[c].to_numpy().astype(np.float64)
                    u = 0.5 * (gmarg[c].cdf(v, left=True) + gmarg[c].cdf(v, left=False))
                    Z.append(norm.ppf(np.clip(u, 1e-6, 1 - 1e-6)))
                S = np.atleast_2d(np.corrcoef(np.stack(Z, 1), rowvar=False))
                e["sigma"] = np.nan_to_num(S, nan=0.0); np.fill_diagonal(e["sigma"], 1.0)
        base[t] = e
        times[t] = round(time.time() - t0, 1)
        log(f"[build] {t:24s} {'K=' + str(e.get('K')) if per_cluster else 'global':8s} "
            f"pairs {len(e.get('pairs', []))} ({times[t]}s)")
    nets = _collect(nets, t_build, log); ex.shutdown()
    return {s: dict(dataset=ds.name, kind="table", seed=s, cat_map=dict(getattr(tp, "cat_map", {}) or {}),
                    tables={t: dict(e, fm=nets.get(t, {}).get(s)) for t, e in base.items()},
                    meta=dict(build_s=times)) for s in seeds}


def keydomain_features(tp, tables, keycol, hub, keys, deg):
    """Per-key profile over the shared domain: log1p degree in each table (``tables`` order),
    then the hub table's attributes, ordinals first (z-scored + a missing flag) then the
    categorical codes; the whole matrix standardised. -> (n_keys, n_feats) float32."""
    feats = [np.log1p(deg[t].reindex(keys).fillna(0).to_numpy()) for t in tables]
    hdf = tp.tables[hub].drop_duplicates(keycol[hub], keep="first").set_index(keycol[hub])   # drifted data may repeat a hub id
    hattrs = [c for c in tp.tables[hub].columns if c != keycol[hub] and c not in tp.EXCLUDE_ATTRS]
    for c in [c for c in hattrs if c not in tp.CAT_COLS] + [c for c in hattrs if c in tp.CAT_COLS]:
        v = hdf[c].reindex(keys).to_numpy().astype(np.float64)
        if c in tp.CAT_COLS:
            feats.append(np.nan_to_num(v))
        else:
            mu = float(np.nanmean(v)); sd = float(np.nanstd(v) + 1e-9)
            feats.append(np.nan_to_num((v - mu) / sd))
            feats.append(np.isnan(v).astype(float))
    F = np.stack(feats, axis=1).astype(np.float32)
    return (F - F.mean(0, keepdims=True)) / (F.std(0, keepdims=True) + 1e-6)


def build_keydomain(ds, seeds, dev, log=print, eager=False):
    """Single-key-domain schema (JOB-light) -> {seed: model}. The domain is clustered once
    (:class:`KeyClusters` on :func:`keydomain_features`, heavy keys by total row mass) and
    every table's rows are conditioned on their key's cluster: per attribute a
    :class:`KeyMarginal`, the MI gate on GATE_SAMPLE rows, one flow net over the gated pairs."""
    tp = ds.tp
    dom = key_domains(tp)[0]; hub = hubs(tp, dom)[0]
    keycol = {}
    for t, c in dom:
        if t in keycol:
            raise NotImplementedError(f"{t}: two columns ({keycol[t]}, {c}) in the key domain")
        keycol[t] = c
    tables = sorted(tp.tables)
    deg = {t: tp.tables[t].groupby(keycol[t]).size() for t in tables}
    keys = np.unique(np.concatenate([d.index.to_numpy() for d in deg.values()]))
    mass = np.zeros(len(keys))
    for t in tables:
        mass += deg[t].reindex(keys).fillna(0).to_numpy()
    clusters = KeyClusters(keys, keydomain_features(tp, tables, keycol, hub, keys, deg), heavy_mass=mass)
    log(f"[build] {ds.name}: one key domain, hub {hub}.{keycol[hub]}; {len(keys):,} keys -> {clusters.K} clusters ({clusters.n_base} k-means)")
    hk = deg[hub].index.to_numpy()
    for t in tables:
        if t != hub:
            log(f"  [{t}] {keycol[t]}: {len(deg[t]):,} distinct keys, {np.isin(deg[t].index.to_numpy(), hk).mean():.4f} in {hub}.{keycol[hub]}")
    out, nets, times = {}, {}, {}
    ex = _workers(dev, eager); t_build = time.time()
    for t in tables:
        t0 = time.time()
        df = tp.tables[t]; key = keycol[t]
        attrs = [c for c in df.columns if c != key and c not in tp.EXCLUDE_ATTRS]
        marg = {}
        for c in attrs:
            d = df.dropna(subset=[c])
            marg[c] = KeyMarginal(c in tp.CAT_COLS).fit(d[key].to_numpy(), d[c].to_numpy(), clusters)
        e = dict(key=key, attrs=attrs, ordinal=[c for c in attrs if c not in tp.CAT_COLS],
                 keys=deg[t].index.to_numpy(), counts=deg[t].to_numpy(), marg=marg, pairs=[], pair_rhos=np.zeros(0, np.float32))
        if len(attrs) >= 2:
            sub = df.dropna(subset=attrs)
            if len(sub) > config.GATE_SAMPLE:
                sub = sub.sample(config.GATE_SAMPLE, random_state=0)
            cl_s = clusters.cluster_of(sub[key].to_numpy())
            U = {c: marg[c].pit_rows(cl_s, sub[c].to_numpy()) for c in attrs}
            ok = {c: np.ones(len(sub), bool) for c in attrs}
            g = gate(attrs, U, ok, cl_s)
            e["pairs"] = [(x, y) for x, y, _, _ in g]
            e["pair_rhos"] = np.array([r for _, _, r, _ in g], np.float32)
            e["gate_scores"] = [sc for _, _, _, sc in g]
            log(f"  [{t}] gate: " + (", ".join(f"{x}x{y} {sc:.3f}" for x, y, _, sc in g) or "no pair >= threshold"))
            if e["pairs"]:
                d = df.dropna(subset=attrs).reset_index(drop=True)
                n = len(d)
                idx = np.arange(n) if n <= config.TRAIN_ROWS else np.sort(
                    np.random.default_rng(0).choice(n, config.TRAIN_ROWS, replace=False))
                cl = clusters.cluster_of(d[key].to_numpy())[idx]
                cols = _pair_cols(e["pairs"], attrs)
                U = np.stack([marg[c].pit_rows(cl, d[c].to_numpy()[idx], rng=jitter_rng(t, c)) for c in cols], 1).astype(np.float32)
                e["dial_rho0"] = dial_reference(e["pairs"], cols, U, cl, int(clusters.K), lambda c: d[c].to_numpy()[idx])
                nets[t] = ex.submit(_fit_flow, t, e["pairs"], cols, U, cl, clusters.centroids, seeds, dev, log, eager)
        out[t] = e
        times[t] = round(time.time() - t0, 1)
        log(f"[build] {t:16s} {len(df):>12,} rows, pairs {len(e['pairs'])} ({times[t]}s)")
    nets = _collect(nets, t_build, log); ex.shutdown()
    return {s: dict(dataset=ds.name, kind="keydomain", seed=s, clusters=clusters,
                    tables={t: dict(e, fm=nets.get(t, {}).get(s)) for t, e in out.items()},
                    meta=dict(build_s=times, hub=hub)) for s in seeds}


def apply_key_sample(models, ds, spec=None, log=print):
    """``config.KEY_SAMPLE`` at build: replace the stored keys of every seed's model by the sampled
    rows (``flocore.sample``), the learned model untouched, so the checkpoint only ever holds the
    kept rows. The mask is drawn once (same keys for every seed); the fact tables (``fact_tables``)
    are the sampled tables of a table-kind model. ``spec``: a parsed KEY_SAMPLE dict, default the
    config's; a falsy spec returns ``models`` as they are."""
    from .sample import key_bytes, parse_spec, sample_keys
    spec = parse_spec(config.KEY_SAMPLE) if spec is None else spec
    if not spec:
        return models
    first = None
    for s, m in models.items():
        if first is None:
            before = key_bytes(m)
            first = sample_keys(m, getattr(ds, "tp", None), frac=spec["frac"], cap=spec["cap"], seed=config.KEY_SAMPLE_SEED,
                                min_rows=config.KEY_SAMPLE_MIN_ROWS, log=log)
            log(f"[build] key sample {config.KEY_SAMPLE}: resident keys {before / 2 ** 20:.1f} -> {key_bytes(first) / 2 ** 20:.1f} MB "
                f"({first['sample']['seconds']}s)")
        models[s] = dict(m, tables={t: dict(e, fm=m["tables"][t].get("fm")) for t, e in first["tables"].items()},
                         sample=first["sample"], **({"clusters": first["clusters"]} if "clusters" in first else {}))
        models[s]["meta"] = dict(m.get("meta", {}), build_s=dict(m.get("meta", {}).get("build_s", {}), sample=first["sample"]["seconds"]))
    return models


def build(ds, seeds=config.SEEDS, device=None, log=print, eager=False):
    """``eager=True``: the reference trainer (eager loop, one table at a time); the
    default trains with CUDA graphs and TRAIN_WORKERS tables at once, bitwise the same.
    ``config.KEY_SAMPLE`` set: the stored keys are sampled before the model is returned."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    f = build_keydomain if ds.kind == "keydomain" else build_tables
    return apply_key_sample(f(ds, seeds, dev, log, eager), ds, log=log)
