"""``flocore build`` / ``flocore bench`` / ``flocore embed-keys`` / ``flocore sample-keys`` / ``flocore refresh``.

    flocore build --dataset tpch_skew --out models/                 # seed 1234 (--seeds 1234,1,2 for more)
    flocore build --dataset tpcds --out models/ --key-sample 0.5   # half the fact-table rows stored (flocore.sample)
    flocore bench --dataset tpch_skew --ckpt models/tpch_skew_s1234.pt --workload template
    flocore bench --dataset tpcds --ckpt models/tpcds_s1234.pt --cyclic --reps 3
    flocore embed-keys --dataset tpcds --ckpt old/tpcds_s1234.pt --out models/tpcds_s1234.pt

Checkpoints carry the join keys, so ``bench`` reads only the checkpoint and the workload
file (``--data-dir`` then only locates the workload). A checkpoint built before keys were
stored is made self-contained once with ``embed-keys`` (the only command that reads the
data besides ``build``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import bench, checkpoint, config
from .build import build, embed_keys, is_self_contained
from .data import load_dataset


def apply_flow_override(spec):
    """Mutate the shared ``config.FLOW`` dict from ``KEY=VAL,...``; values keep the key's type."""
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("=")
        if k not in config.FLOW:
            raise SystemExit(f"--flow: unknown FLOW key {k!r} (known: {sorted(config.FLOW)})")
        config.FLOW[k] = type(config.FLOW[k])(v)
    return config.FLOW


def apply_set(spec):
    """``--set KEY=VAL,...``: override upper-case scalar config values; the value keeps the key's
    type (bool from 0/1/true/false). Recorded in the checkpoint recipe / bench JSON."""
    out = {}
    for kv in filter(None, spec.split(",")):
        k, v = kv.split("="); cur = getattr(config, k, None)
        if not k.isupper() or cur is None or isinstance(cur, (dict, tuple)):
            raise SystemExit(f"--set: unknown or unsupported config key {k!r}")
        val = (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v)
        setattr(config, k, val); out[k] = val
    return out


def cmd_build(a):
    if a.set:
        print(f"[build] config override {apply_set(a.set)}", flush=True)
    if a.flow:
        print(f"[build] FLOW override {a.flow} -> {apply_flow_override(a.flow)}", flush=True)
    if a.key_sample:
        from .sample import parse_spec
        parse_spec(a.key_sample)                                         # validate before the build runs
        config.KEY_SAMPLE = a.key_sample
        print(f"[build] KEY_SAMPLE {a.key_sample} (keys sampled at build, recorded in the recipe)", flush=True)
    ds = load_dataset(a.dataset, a.data_dir)
    seeds = [int(s) for s in a.seeds.split(",")]
    t0 = time.time()
    models = build(ds, seeds, a.device, log=lambda m: print(m, flush=True), eager=a.eager)
    for s, m in models.items():
        m["meta"]["wall_s"] = round(time.time() - t0, 1)
        path = os.path.join(a.out, f"{a.dataset}_s{s}.pt")
        checkpoint.save(m, path)
        print(f"[build] wrote {path} (flow nets {checkpoint.net_size_mb(m):.2f} MB)", flush=True)


def cmd_bench(a):
    if a.flow_steps:
        config.FLOW_STEPS = a.flow_steps
    if a.stream_rows is not None:
        config.STREAM_ROWS = a.stream_rows
    overrides = apply_set(a.set) if a.set else {}
    t0 = time.perf_counter(); model = checkpoint.load(a.ckpt); load_s = time.perf_counter() - t0
    if not is_self_contained(model):
        raise SystemExit(f"{a.ckpt} has no stored join keys: run `flocore embed-keys` on it first")
    t0 = time.perf_counter()
    ds = load_dataset(a.dataset, a.data_dir, cat_map=model.get("cat_map", {}))     # schema + literal maps only
    data_s = time.perf_counter() - t0
    recipe = (model.get("meta") or {}).get("recipe", {})
    rec = recipe.get("FLOW") or recipe.get("FM") or {}                 # read-out keys follow the checkpoint
    for k in ("n_s", "N", "NW"):
        if k in rec and rec[k] != config.FLOW[k]:
            print(f"[bench] FLOW[{k}] {config.FLOW[k]} -> {rec[k]} (checkpoint recipe)", flush=True); config.FLOW[k] = rec[k]
    if a.cyclic:
        name, path = "cyclic", ds.cyclic_workload
    else:
        name = a.workload or next(iter(ds.workloads))
        path = ds.workloads.get(name, name)
    qs = ds.parse(path)
    if a.cyclic:
        qs = [q for q in qs if q.true > 0 and bench.is_cyclic(q)]
    if a.limit:
        qs = qs[:a.limit]
    r = bench.run(model, ds, qs, a.device, reps=a.reps)
    s = bench.summary(r)
    extra = dict(copula=["flow"], flow_steps=config.FLOW_STEPS, n_views=int(r["n_views"][0]), setup_s=float(r["setup_s"][0]),
                 overrides=overrides, self_contained=True, data_load_s=data_s, stream_rows=config.STREAM_ROWS)
    print(json.dumps(dict(dataset=a.dataset, workload=name, seed=model.get("seed"), load_s=load_s, **extra, **s), indent=1), flush=True)
    if a.out:
        bench.save(r, s, a.out, dataset=a.dataset, workload=path, ckpt=a.ckpt, seed=model.get("seed"),
                   device=a.device or "auto", reps=a.reps, load_s=load_s,
                   ckpt_mb=os.path.getsize(a.ckpt) / 2 ** 20, **extra)


def cmd_embed_keys(a):
    """Make a checkpoint built before join keys were stored self-contained (no retraining):
    reads the data once, adds the join keys and categorical maps, writes ``--out``."""
    model = checkpoint.load(a.ckpt)
    if is_self_contained(model):
        print(f"[embed-keys] {a.ckpt} is already self-contained", flush=True)
    else:
        embed_keys(model, load_dataset(a.dataset, a.data_dir))
    model["meta"] = dict(model.get("meta", {}), keys_embedded_by=checkpoint._commit())
    checkpoint.save(model, a.out, stamp=False)
    print(f"[embed-keys] wrote {a.out} ({os.path.getsize(a.ckpt) / 2 ** 20:.2f} -> "
          f"{os.path.getsize(a.out) / 2 ** 20:.2f} MB)", flush=True)


def cmd_sample_keys(a):
    """Keep a sample of the stored join-key rows (flocore.sample): a bounded-memory checkpoint
    from a full one, the learned model untouched."""
    from .sample import key_bytes, sample_keys
    model = checkpoint.load(a.ckpt)
    if not is_self_contained(model):
        raise SystemExit(f"{a.ckpt} has no stored join keys: run `flocore embed-keys` on it first")
    before = key_bytes(model)
    tp = None if model.get("kind") == "keydomain" else load_dataset(a.dataset, a.data_dir).tp   # schema only
    out = sample_keys(model, tp, frac=a.frac, cap=a.cap, seed=a.seed, min_rows=a.min_rows,
                      log=lambda m: print(m, flush=True))
    out["meta"] = dict(out.get("meta", {}), sampled_by=checkpoint._commit())
    checkpoint.save(out, a.out, stamp=False)
    print(f"[sample-keys] keys {before / 2 ** 20:.1f} -> {key_bytes(out) / 2 ** 20:.1f} MB resident; wrote {a.out} "
          f"({os.path.getsize(a.ckpt) / 2 ** 20:.2f} -> {os.path.getsize(a.out) / 2 ** 20:.2f} MB)", flush=True)


def cmd_refresh(a):
    """Retrain-free refresh of a key-domain checkpoint on changed data (flocore.refresh): keys, counts
    and marginals recounted, clusters and flow nets frozen; then the key sample, as at build. Writes
    ``--out`` and ``<out stem>.refresh.json`` (seconds per step)."""
    from .refresh import refresh_keydomain
    from .sample import key_bytes, parse_spec, sample_keys
    log = lambda m: print(m, flush=True)
    spec = parse_spec(a.key_sample)
    T = {}; t0 = time.perf_counter()
    model = checkpoint.load(a.ckpt); T["load_ckpt_s"] = time.perf_counter() - t0
    t1 = time.perf_counter(); ds = load_dataset(a.dataset, a.data_dir); T["load_data_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    try:
        new, info = refresh_keydomain(model, ds, log)
    except ValueError as e:
        raise SystemExit(str(e))
    T["refresh_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    if spec:
        full = key_bytes(new)
        new = sample_keys(new, None, frac=spec["frac"], cap=spec["cap"], seed=config.KEY_SAMPLE_SEED, min_rows=config.KEY_SAMPLE_MIN_ROWS, log=log)
        log(f"[refresh] key sample {a.key_sample}: resident keys {full / 2 ** 20:.1f} -> {key_bytes(new) / 2 ** 20:.1f} MB")
    T["sample_s"] = time.perf_counter() - t1
    new["meta"] = dict(model.get("meta", {}), refresh=dict(commit=checkpoint._commit(), base_ckpt=a.ckpt, data_dir=ds.data_dir,
                                                           key_sample=a.key_sample or None, **{k: v for k, v in info.items() if k != "tables"}))
    t1 = time.perf_counter(); checkpoint.save(new, a.out, stamp=False); T["save_s"] = time.perf_counter() - t1
    T["total_s"] = time.perf_counter() - t0
    rec = dict(dataset=a.dataset, base_ckpt=a.ckpt, data_dir=ds.data_dir, key_sample=a.key_sample or None, commit=checkpoint._commit(),
               ckpt_mb=os.path.getsize(a.out) / 2 ** 20, **{k: round(v, 2) for k, v in T.items()}, refresh=info)
    json.dump(rec, open(os.path.splitext(a.out)[0] + ".refresh.json", "w"), indent=1)
    log(f"[refresh] wrote {a.out} ({rec['ckpt_mb']:.2f} MB): " + ", ".join(f"{k} {v:.1f}" for k, v in T.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="flocore")
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--dataset", required=True, choices=list(config.DATA))
    b.add_argument("--data-dir"); b.add_argument("--out", required=True)
    b.add_argument("--seeds", default=",".join(map(str, config.SEEDS))); b.add_argument("--device")
    b.add_argument("--eager", action="store_true", help="reference trainer: eager loop, one table at a time")
    b.add_argument("--flow", default="", help="override config.FLOW at build time, e.g. S=32 or steps=300 "
                                             "(recorded in the checkpoint recipe)")
    b.add_argument("--set", default="", help="override config values, e.g. CLUSTER_FEATS=rich (recorded in the recipe)")
    b.add_argument("--key-sample", default="", help="sample the stored join keys at build (config.KEY_SAMPLE), e.g. "
                                                   "0.5 (half the rows of every fact-table cluster) or cap=300000")
    r = sp.add_parser("bench")
    r.add_argument("--dataset", required=True, choices=list(config.DATA))
    r.add_argument("--data-dir"); r.add_argument("--ckpt", required=True)
    r.add_argument("--workload"); r.add_argument("--cyclic", action="store_true")
    r.add_argument("--limit", type=int); r.add_argument("--device"); r.add_argument("--out")
    r.add_argument("--reps", type=int, default=1, help="passes; per-query latency is the median")
    r.add_argument("--flow-steps", type=int, help="Euler steps of the flow decode (default config.FLOW_STEPS)")
    r.add_argument("--stream-rows", type=int, help="tree queries: walk each table in row chunks of this size "
                   "(bounded per-query memory; default config.STREAM_ROWS = 0, whole table at once)")
    r.add_argument("--set", default="", help="override config values, e.g. DECODE_CHUNK=512")
    k = sp.add_parser("embed-keys", help="store the join keys in an older checkpoint (no data needed at bench afterwards)")
    k.add_argument("--dataset", required=True, choices=list(config.DATA))
    k.add_argument("--data-dir"); k.add_argument("--ckpt", required=True); k.add_argument("--out", required=True)
    m = sp.add_parser("sample-keys", help="keep a sample of the stored join-key rows (bounded memory; flocore.sample)")
    m.add_argument("--dataset", required=True, choices=list(config.DATA))
    m.add_argument("--data-dir"); m.add_argument("--ckpt", required=True); m.add_argument("--out", required=True)
    m.add_argument("--frac", type=float, help="fraction of each fact-table cluster kept")
    m.add_argument("--cap", type=int, help="at most this many rows per cluster")
    m.add_argument("--seed", type=int, default=0); m.add_argument("--min-rows", type=int, default=1000)
    f = sp.add_parser("refresh", help="retrain-free refresh of a key-domain checkpoint on changed data (flocore.refresh)")
    f.add_argument("--dataset", required=True, choices=list(config.DATA))
    f.add_argument("--data-dir", required=True, help="the changed data"); f.add_argument("--ckpt", required=True, help="full-key base checkpoint")
    f.add_argument("--out", required=True); f.add_argument("--key-sample", default="", help="sample the refreshed keys, as --key-sample at build")
    a = ap.parse_args(argv)
    return {"refresh": cmd_refresh, "build": cmd_build, "bench": cmd_bench, "embed-keys": cmd_embed_keys, "sample-keys": cmd_sample_keys}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
