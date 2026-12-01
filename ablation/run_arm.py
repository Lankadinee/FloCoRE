"""One arm on one dataset: build its model (build arms) or bench it on every workload of the dataset.

    .venv/bin/python ablation/run_arm.py build --arm K1 --dataset stats
    .venv/bin/python ablation/run_arm.py bench --arm copula_off --dataset stats
    .venv/bin/python ablation/run_arm.py bench --arm ref --dataset stats --seed 1 --keysample 0.5
    .venv/bin/python ablation/run_arm.py list

The build is ``flocore.build.build`` and the bench is ``flocore.bench.run``, the functions behind
``flocore build`` / ``flocore bench``; this script only applies the arm (``patches``) around them and
writes the provenance next to every result. Outputs, under ``ablation/runs/``:

    <build arm>/models/<dataset>_s<seed>.pt, .train.json      checkpoint, wall clock and its parts
    <arm>[@ks<f>]/bench/<dataset>_s<seed>__<workload>.json    summary (q-error percentiles, latency) + provenance
    <arm>[@ks<f>]/bench/<dataset>_s<seed>__<workload>.npz     per query: est, true, qerr, ms, structural features

An existing output is kept (recorded results are never overwritten); pass ``--redo`` to a fresh run root
(``ABL_RUNS=...``) if a rerun is wanted.
"""
from __future__ import annotations

import time

T0 = time.time()                                  # before the heavy imports: the build wall clock includes them

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
RUNS = os.environ.get("ABL_RUNS", os.path.join(HERE, "runs"))

import patches  # noqa: E402
from arms import ARMS, CYCLIC, REF_SEED, WORKLOADS, build_arm  # noqa: E402


def log(m):
    print(m, flush=True)


def git_state():
    def g(*a):
        try:
            return subprocess.check_output(["git", "-C", ROOT, *a], stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    return dict(commit=g("rev-parse", "--short", "HEAD"),
                flocore_dirty=bool(g("status", "--porcelain", "--", "flocore", "pyproject.toml", "uv.lock")))


def hardware():
    import torch
    return dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch=torch.__version__,
                cpus=os.cpu_count())


def config_snapshot():
    from flocore import config
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in vars(config).items() if k.isupper() and k != "DATA"}


def config_diff(before, after):
    """{key: [reference value, arm value]} over the scalars and the FLOW keys."""
    out = {}
    for k in before:
        if isinstance(before[k], dict):
            out.update({f"FLOW.{j}": [before[k][j], after[k][j]] for j in before[k] if before[k][j] != after[k][j]})
        elif before[k] != after[k]:
            out[k] = [before[k], after[k]]
    return out


def ckpt_path(arm, dataset, seed):
    return os.path.join(RUNS, arm.name, "models", f"{dataset}_s{seed}.pt")


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------------------------------
def cmd_build(a):
    arm = ARMS[a.arm]
    if arm.retired:
        raise SystemExit(f"{arm.name} is retired: {arm.retired}")
    if arm.kind != "build":
        raise SystemExit(f"{arm.name} is an inference arm (reads the checkpoint of {arm.base}); nothing to build")
    seeds = [int(s) for s in a.seeds.split(",")]
    todo = [s for s in seeds if a.redo or not os.path.exists(ckpt_path(arm, a.dataset, s))]
    if not todo:
        log(f"[build] {arm.name} {a.dataset} seeds {seeds}: exists, kept"); return
    before = config_snapshot()
    patches.apply_config(arm.set, arm.flow)
    if arm.patch:
        patches.BUILD[arm.patch]()
    diff = config_diff(before, config_snapshot())
    import torch
    from flocore import checkpoint
    from flocore.build import build
    from flocore.data import load_dataset
    log(f"[build] {arm.name} {a.dataset} seeds {todo}: {arm.what}; config diff {diff}; patch {arm.patch or '-'}")
    t = time.time(); ds = load_dataset(a.dataset); load_s = time.time() - t
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t = time.time(); models = build(ds, todo, a.device, log=log); build_s = time.time() - t
    gpu_mb = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None
    t = time.time()
    for s, m in models.items():
        m["meta"]["wall_s"] = round(time.time() - T0, 1)
        m["meta"]["ablation"] = dict(arm=arm.name, set=arm.set, flow=arm.flow, patch=arm.patch, config_diff=diff)
        checkpoint.save(m, ckpt_path(arm, a.dataset, s))
    save_s = time.time() - t
    wall = time.time() - T0
    for s, m in models.items():
        nets = {t_: e["fm"] for t_, e in m["tables"].items() if e.get("fm")}
        p = ckpt_path(arm, a.dataset, s)
        rec = dict(arm=arm.name, dataset=a.dataset, seed=s, seeds_in_call=todo, what=arm.what, config_diff=diff, patch=arm.patch,
                   train_wall_s=round(wall, 1), load_data_s=round(load_s, 1), build_s=round(build_s, 1), save_s=round(save_s, 1),
                   flow_train_s=round(sum(f["train_s"] for f in nets.values()), 1), n_nets=len(nets),
                   n_pairs=int(sum(len(e.get("pairs") or []) for e in m["tables"].values())),
                   n_params=int(sum(f["n_params"] for f in nets.values())), skipped_steps=int(sum(f["skipped"] for f in nets.values())),
                   ckpt_mb=os.path.getsize(p) / 2 ** 20, net_mb=checkpoint.net_size_mb(m),
                   peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, gpu_peak_mb=gpu_mb,
                   started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T0)), **git_state(), **hardware())
        json.dump(rec, open(os.path.splitext(p)[0] + ".train.json", "w"), indent=1)
        log(f"[build] wrote {p} ({rec['ckpt_mb']:.2f} MB; wall {wall:.1f}s = load {load_s:.1f} + build {build_s:.1f} + save {save_s:.1f})")


# ----------------------------------------------------------------------------------------------------
def query_features(qs, model):
    """Structural facts of each query against the model it is benched on (no estimate involved):
    joined tables, predicated columns, equality predicates, and the gated pairs the query reads
    (both columns of the pair predicated on the pair's table)."""
    import numpy as np
    n_tab, n_col, n_eq, n_pair, max_col = [], [], [], [], []
    for q in qs:
        cols = eq = pairs = mx = 0
        for t, pr in q.preds.items():
            e = model["tables"].get(t)
            if e is None:
                continue
            act = set(pr)
            cols += len(act); mx = max(mx, len(act))
            for c, v in pr.items():
                if isinstance(v, tuple):                              # key-domain parser: inclusive (lo, hi)
                    eq += int(v[0] is not None and v[0] == v[1])
                else:                                                 # [(op, value), ...]
                    eq += int(any(op == "=" for op, _ in v))
            pairs += sum(1 for (x, y) in (e.get("pairs") or []) if x in act and y in act)
        n_tab.append(len(q.aliases)); n_col.append(cols); n_eq.append(eq); n_pair.append(pairs); max_col.append(mx)
    return dict(n_tables=np.array(n_tab, np.int64), n_pred_cols=np.array(n_col, np.int64), n_eq=np.array(n_eq, np.int64),
                pairs_active=np.array(n_pair, np.int64), max_cols_table=np.array(max_col, np.int64))


def cmd_bench(a):
    arm = ARMS[a.arm]; barm = build_arm(arm)
    if arm.retired or barm.retired:
        raise SystemExit(f"{arm.name} is retired: {arm.retired or barm.retired}")
    ckpt = ckpt_path(barm, a.dataset, a.seed)
    if not os.path.exists(ckpt):
        raise SystemExit(f"no checkpoint {ckpt}: build {barm.name} on {a.dataset} (seed {a.seed}) first")
    args = dict(arm.infer_args)
    ks = args.pop("keysample", None)
    if a.keysample:
        if ks:
            raise SystemExit(f"{arm.name} already samples the keys")
        ks = a.keysample
    tag = f"@ks{a.keysample:g}" if a.keysample else ""
    outdir = os.path.join(RUNS, arm.name + tag, "bench")
    wls = [(w, False) for w in WORKLOADS[a.dataset]] + ([("cyclic", True)] if a.dataset in CYCLIC and not a.no_cyclic else [])
    todo = [(w, c) for w, c in wls if a.redo or not os.path.exists(os.path.join(outdir, f"{a.dataset}_s{a.seed}__{w}.json"))]
    if not todo:
        log(f"[bench] {arm.name}{tag} {a.dataset} s{a.seed}: exists, kept"); return

    before = config_snapshot()
    patches.apply_config(barm.set, barm.flow)              # the checkpoint's own recipe: knot levels, net shape
    if barm.patch:
        patches.BUILD[barm.patch]()
    patches.apply_config(arm.set if arm is not barm else None, arm.flow if arm is not barm else None)
    diff = config_diff(before, config_snapshot())

    import numpy as np
    import torch
    from flocore import bench, checkpoint, config
    from flocore.data import load_dataset
    from flocore.sample import key_bytes
    t = time.perf_counter(); model = checkpoint.load(ckpt); load_s = time.perf_counter() - t
    ds = load_dataset(a.dataset, None, cat_map=model.get("cat_map", {}))      # schema + literal maps only
    base_model = model
    pre, post = patches.INFER[arm.infer or "none"]
    if ks:
        model = patches.pre_keysample(model, ds, ks)
    if pre is not None:                                    # the arm's arguments go to its pre step if it has one,
        model = pre(model, ds, **args)
    if post is not None:                                   # else to its post step
        patches.install_post(post, **(args if pre is None else {}))
    key_mb = key_bytes(model) / 2 ** 20
    git, hw = git_state(), hardware()
    for w, cyc in todo:
        path = ds.cyclic_workload if cyc else ds.workloads[w]
        qs = ds.parse(path)
        if cyc:
            qs = [q for q in qs if q.true > 0 and bench.is_cyclic(q)]
        if a.limit:
            qs = qs[:a.limit]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        r = bench.run(model, ds, qs, a.device, reps=a.reps)
        s = bench.summary(r)
        r.update(query_features(qs, base_model))
        out = os.path.join(outdir, f"{a.dataset}_s{a.seed}__{w}")
        meta = dict(arm=arm.name, base=barm.name, group=arm.group, what=arm.what, dataset=a.dataset, workload=w, workload_path=path,
                    seed=a.seed, ckpt=os.path.relpath(ckpt, ROOT), ckpt_mb=os.path.getsize(ckpt) / 2 ** 20, ckpt_sha=sha16(ckpt),
                    key_mb=key_mb, keysample=ks, infer=arm.infer or "none", infer_args=arm.infer_args, config_diff=diff,
                    patch=barm.patch, flow_steps=config.FLOW_STEPS, reps=a.reps, device=a.device or "auto", load_s=load_s,
                    setup_s=float(r["setup_s"][0]), n_views=int(r["n_views"][0]),
                    gpu_peak_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None,
                    n_queries=len(qs), started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **git, **hw)
        bench.save(r, s, out, **meta)
        log(f"[bench] {arm.name}{tag} {a.dataset} s{a.seed} {w}: n {s['n']} p50 {s['p50']:.3f} p95 {s['p95']:.3f} "
            f"p99 {s['p99']:.3f} max {s['max']:.1f} | ms p50 {s['ms_p50']:.2f} setup {meta['setup_s']:.1f}s views {meta['n_views']}")


def cmd_list(a):
    for arm in ARMS.values():
        print(f"{arm.stage}  {arm.kind:5s} {arm.group:11s} {arm.name:18s} {arm.what}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--arm", required=True); b.add_argument("--dataset", required=True)
    b.add_argument("--seeds", default=str(REF_SEED)); b.add_argument("--device"); b.add_argument("--redo", action="store_true")
    r = sp.add_parser("bench"); r.add_argument("--arm", required=True); r.add_argument("--dataset", required=True)
    r.add_argument("--seed", type=int, default=REF_SEED); r.add_argument("--keysample", type=float)
    r.add_argument("--reps", type=int, default=3, help="passes; per-query latency is the median")
    r.add_argument("--limit", type=int); r.add_argument("--no-cyclic", action="store_true")
    r.add_argument("--device"); r.add_argument("--redo", action="store_true")
    sp.add_parser("list")
    a = ap.parse_args()
    {"build": cmd_build, "bench": cmd_bench, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    main()
