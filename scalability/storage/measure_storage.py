"""Measure what FloCoRE stores / loads / keeps resident for the join engine at inference,
and what a self-contained model file (join keys packed into the checkpoint) would cost.

usage: python scalability/storage/measure_storage.py <dataset> <data_dir> <ckpt> <out_json>

Works on checkpoints with or without stored join keys; the stored keys are reported as
their own part ("stored_keys"), the "self_contained" section packs keys + cluster ids alone.
"""
import io, json, lzma, os, sys, time

import numpy as np
import pandas as pd
import torch

from flocore import checkpoint
from flocore.data import load_dataset
from flocore.engine import JoinEngine
from flocore.selector import make_selector

dataset, data_dir, ckpt, out_json = sys.argv[1:5]
MB = 2 ** 20


def lz(obj):
    """(packed bytes, lzma bytes, lzma decompress+unpack seconds) as the checkpoint stores it."""
    buf = io.BytesIO(); torch.save(checkpoint._walk(obj, checkpoint._pack), buf)
    raw = buf.getvalue(); z = lzma.compress(raw, preset=6)
    t0 = time.perf_counter()
    checkpoint._walk(torch.load(io.BytesIO(lzma.decompress(z)), weights_only=False), lambda a: a)
    return len(raw), len(z), time.perf_counter() - t0


def tbytes(x):
    if torch.is_tensor(x):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(tbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(tbytes(v) for v in x)
    return 0


R = dict(dataset=dataset, ckpt_mb=os.path.getsize(ckpt) / MB)
imdb = dataset == "imdb"

# ---- 1. checkpoint breakdown ---------------------------------------------------------
t0 = time.perf_counter(); model = checkpoint.load(ckpt); R["ckpt_load_s"] = time.perf_counter() - t0
PER_ROW = ("keys", "counts") if imdb else ("row_cl",)
MARG = ("marg",) if imdb else ("gmarg", "cmarg", "alpha")
ck = {}
for t, e in model["tables"].items():
    parts = dict(per_row={k: e.get(k) for k in PER_ROW}, marginals={k: e.get(k) for k in MARG},
                 copula_net={"fm": e.get("fm")}, stored_keys={"keys": e.get("keys") if not imdb else None},
                 other={k: v for k, v in e.items() if k not in PER_ROW + MARG + ("fm", "keys")})
    ck[t] = {k: lz(v)[1] / MB for k, v in parts.items()}
if imdb:
    ck["_clusters"] = dict(per_row=0.0, marginals=0.0, copula_net=0.0, stored_keys=0.0, other=lz(model["clusters"])[1] / MB)
R["checkpoint"] = ck

# ---- 2. raw data the bench loads --------------------------------------------------------
t0 = time.perf_counter(); ds = load_dataset(dataset, data_dir); R["load_dataset_s"] = time.perf_counter() - t0
tp = ds.tp
tables = list(model["tables"]) if imdb else list(tp.tables)
raw = {}
if not imdb:
    for t, df in tp.tables.items():
        keys = list(tp.KEYS[t])
        raw[t] = dict(rows=len(df), n_cols=df.shape[1], n_key_cols=len(keys),
                      all_cols_mb=df.memory_usage(deep=True).sum() / MB,
                      key_cols_mb=df[keys].memory_usage(deep=True).sum() / MB if keys else 0.0)
    R["data_files_mb"] = sum(os.path.getsize(os.path.join(data_dir, f)) for f in os.listdir(data_dir)
                             if f.endswith((".parquet", ".csv"))) / MB
else:
    for a, e in model["tables"].items():
        raw[a] = dict(rows=int(e["counts"].sum()), n_cols=0, n_key_cols=1, all_cols_mb=0.0, key_cols_mb=0.0)
    R["data_files_mb"] = 0.0
R["raw_data"] = raw

# ---- 3. engine-resident state (what _raw/_cl/_sorted cache on the selector) -----------------
sel = make_selector(model, ds, "cpu"); eng = JoinEngine("cpu")
res = {}
for t in tables:
    keys = list(sel.keys(t))
    for c in keys:
        eng._raw(sel, t, c)
        eng._sorted(sel, t, c)          # sort plan for a message on this key (cached on first use)
    eng._cl(sel, t); eng._w(sel, t)
    res[t] = dict(engine_rows=int(len(sel.cluster_ids(t))),
                  raw_keys_mb=sum(tbytes(sel._raw[(t, c, "cpu")][0]) for c in keys) / MB,
                  cluster_ids_mb=tbytes(sel._cl[(t, "cpu")]) / MB,
                  weights_mb=tbytes(sel.__dict__.get("_w", {}).get((t, "cpu"))) / MB,
                  sort_plans_mb=sum(tbytes(sel._sorted[(t, c, "cpu")]) for c in keys) / MB)
R["engine_resident"] = res

# ---- 4. self-contained store: key columns + cluster ids packed into the model file --------------
sc = {}
if not imdb:
    for t in tables:
        keys = list(tp.KEYS[t]); df = tp.tables[t]
        if not keys:
            continue
        cols = {c: np.asarray(sel.keys(t)[c]) for c in keys}          # stored keys, else the data's
        cl = np.asarray(sel.cluster_ids(t))
        pk = tp.PRIMARY.get(t)
        by = pk if isinstance(pk, str) and pk in keys else max(keys, key=lambda c: df[c].nunique())
        order = np.argsort(np.nan_to_num(cols[by].astype(np.float64), nan=-1), kind="stable")
        orig = lz(dict(cols, __cl=cl))
        srt = lz({**{c: v[order] for c, v in cols.items()}, "__cl": cl[order]})
        sc[t] = dict(sort_by=by, packed_mb=orig[0] / MB, lzma_mb=orig[1] / MB, lzma_sorted_mb=srt[1] / MB,
                     load_s=srt[2])
R["self_contained"] = sc

# ---- 5. dedup potential: rows the engine must keep apart ----------------------------------------
comp = {}
if not imdb:
    for t in tables:
        keys = list(tp.KEYS[t]); df = tp.tables[t]
        if not keys:
            continue
        d = df[keys].copy(); d["__cl"] = np.asarray(sel.cluster_ids(t))
        row = dict(rows=len(df), distinct_allkeys_cluster=int(len(d.drop_duplicates())))
        for c in keys:
            row[f"({c},cl)"] = int(len(d[[c, "__cl"]].drop_duplicates()))
        comp[t] = row
R["dedup"] = comp
json.dump(R, open(out_json, "w"), indent=1)

# ---- print -----------------------------------------------------------------------------------
S = lambda d, k: sum(v.get(k, 0) for v in d.values())
print(f"\n### {dataset}: checkpoint {R['ckpt_mb']:.2f} MB (load {R['ckpt_load_s']:.2f}s); raw data files "
      f"{R['data_files_mb']:.0f} MB, load_dataset {R['load_dataset_s']:.2f}s")
print(f"ckpt lzma MB: per-row {sum(v['per_row'] for v in ck.values()):.2f}, marginals "
      f"{sum(v['marginals'] for v in ck.values()):.2f}, nets {sum(v['copula_net'] for v in ck.values()):.2f}, "
      f"stored keys {sum(v['stored_keys'] for v in ck.values()):.2f}, "
      f"other {sum(v['other'] for v in ck.values()):.2f}")
print(f"pandas RAM MB: all cols {S(raw, 'all_cols_mb'):.0f}, key cols {S(raw, 'key_cols_mb'):.0f}")
print(f"engine resident MB: keys {S(res, 'raw_keys_mb'):.0f}, cluster ids {S(res, 'cluster_ids_mb'):.0f}, "
      f"weights {S(res, 'weights_mb'):.0f}, sort plans {S(res, 'sort_plans_mb'):.0f}; rows {S(res, 'engine_rows'):,}")
if sc:
    print(f"self-contained keys+cl: packed {S(sc, 'packed_mb'):.1f} MB, lzma {S(sc, 'lzma_mb'):.1f} MB, "
          f"lzma sorted {S(sc, 'lzma_sorted_mb'):.1f} MB, load {S(sc, 'load_s'):.2f}s")
for t in tables:
    r, e = raw[t], res[t]; s = sc.get(t, {})
    print(f"  {t:24s} rows {r['rows']:>11,} keys {r['n_key_cols']:2d} | engine {e['raw_keys_mb'] + e['cluster_ids_mb'] + e['sort_plans_mb']:7.1f} MB"
          + (f" | self-contained lzma {s['lzma_mb']:6.2f} -> sorted {s['lzma_sorted_mb']:6.2f} MB" if s else ""))
