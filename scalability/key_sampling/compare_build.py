"""Build-time key sampling vs the full-key build (scalability/key_sampling/run_build.sh): per dataset and
workload the q-error distribution of both, the deviation of the sampled estimates from the full ones
(max(a/b, b/a) per query), training time, inference time, checkpoint size, resident key bytes and kept rows,
read from the two run roots; and the check that the keys stored at build are bitwise the keys the post-hoc
``sample_keys`` draws from the full checkpoint (same seed, same fact tables). -> <out>/COMPARE.md, compare.json"""
import argparse, glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from flocore import checkpoint, config                           # noqa: E402
from flocore.data import load_dataset                            # noqa: E402
from flocore.sample import key_bytes, parse_spec, sample_keys  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--arm", default="uniform_0.5"); ap.add_argument("--spec", default="0.5")
ap.add_argument("--no-bitwise", action="store_true", help="skip the post-hoc == build-time key check (loads every checkpoint twice)")
ap.add_argument("--min-rows", type=int, default=config.KEY_SAMPLE_MIN_ROWS)
a = ap.parse_args()
full, arm = os.path.join(a.out, "full"), os.path.join(a.out, a.arm)
spec = parse_spec(a.spec)


def pct(x, p):
    return float(np.percentile(x, p))


rows, checks = [], {}
for f in sorted(glob.glob(f"{full}/bench/*__*.json")):
    name = os.path.basename(f); g = os.path.join(arm, "bench", name)
    if not os.path.exists(g):
        continue
    A, B = json.load(open(f)), json.load(open(g)); sa, sb = A["summary"], B["summary"]
    na, nb = np.load(f[:-5] + ".npz"), np.load(g[:-5] + ".npz")
    m = na["true"] > 0; r = nb["est"][m] / na["est"][m]; d = np.maximum(r, 1 / r)
    ds, wl = name.split("__")[0].rsplit("_s", 1)[0], name.split("__", 1)[1][:-5]
    def tj(ck):                                                      # post-hoc arms have no build of their own
        f = os.path.splitext(ck)[0] + ".train.json"
        return json.load(open(f))["train_wall_s"] if os.path.exists(f) else float("nan")
    rows.append(dict(dataset=ds, workload=wl, n=int(m.sum()),
                     full=dict(p50=sa["p50"], p95=sa["p95"], p99=sa["p99"], max=sa["max"], ms_mean=sa["ms_mean"], ms_p50=sa["ms_p50"],
                               ms_p99=sa["ms_p99"], train_s=tj(A["ckpt"]), ckpt_mb=os.path.getsize(A["ckpt"]) / 2 ** 20, load_s=A["load_s"]),
                     sampled=dict(p50=sb["p50"], p95=sb["p95"], p99=sb["p99"], max=sb["max"], ms_mean=sb["ms_mean"], ms_p50=sb["ms_p50"],
                                  ms_p99=sb["ms_p99"], train_s=tj(B["ckpt"]), ckpt_mb=os.path.getsize(B["ckpt"]) / 2 ** 20, load_s=B["load_s"]),
                     dev=dict(p50=pct(d, 50), p95=pct(d, 95), p99=pct(d, 99), max=float(d.max()), changed=int((d > 1 + 1e-9).sum())),
                     ckpt_full=A["ckpt"], ckpt_sampled=B["ckpt"]))

for ds in sorted({r["dataset"] for r in rows}):
    r0 = next(r for r in rows if r["dataset"] == ds)
    mf = checkpoint.load(r0["ckpt_full"]); ms = checkpoint.load(r0["ckpt_sampled"])
    kb_f, kb_s = key_bytes(mf), key_bytes(ms); s = ms.get("sample", {})
    rows_total = sum(e["n"] for e in mf["tables"].values()) if mf.get("kind") != "keydomain" else s.get("keys")
    kept = sum(e["n"] if "row_cl" not in e or e.get("cluster_n") is None else len(e["row_cl"]) for e in ms["tables"].values()) \
        if ms.get("kind") != "keydomain" else s.get("kept_keys")
    info = dict(key_mb_full=kb_f / 2 ** 20, key_mb_sampled=kb_s / 2 ** 20, key_frac=kb_s / kb_f, rows=rows_total, kept=kept,
                sampled_tables=sorted(s.get("tables", {})), sample_s=s.get("seconds"),
                build_sample_s=(ms.get("meta", {}).get("build_s", {}) or {}).get("sample"),
                nets_mb=checkpoint.net_size_mb(mf), lost_mass_max=max([v.get("lost_mass", 0.0) for v in s.get("tables", {}).values()] or [0.0]))
    if not a.no_bitwise:
        tp = load_dataset(ds).tp if mf.get("kind") != "keydomain" else None
        post = sample_keys(mf, tp, frac=spec["frac"], cap=spec["cap"], seed=config.KEY_SAMPLE_SEED, min_rows=a.min_rows)
        same = True
        for t, e in post["tables"].items():
            f = ms["tables"][t]
            if mf.get("kind") == "keydomain":
                same &= np.array_equal(e["keys"], f["keys"]) and np.array_equal(e["counts"], f["counts"]) \
                    and np.allclose(e["cluster_w"], f["cluster_w"]) if "cluster_w" in e else "cluster_w" not in f
            else:
                same &= all(np.array_equal(e["keys"][c], f["keys"][c], equal_nan=True) for c in e["keys"])
                if e.get("row_cl") is not None:
                    same &= np.array_equal(e["row_cl"], f["row_cl"])
                same &= ("cluster_w" in e) == ("cluster_w" in f) and ("cluster_w" not in e or np.allclose(e["cluster_w"], f["cluster_w"]))
        if mf.get("kind") == "keydomain":
            same &= np.array_equal(post["clusters"].keys, ms["clusters"].keys) and np.array_equal(post["clusters"].labels, ms["clusters"].labels)
        info["posthoc_bitwise_equal"] = bool(same)
    checks[ds] = info
    del mf, ms

out = dict(spec=a.spec, rows=rows, datasets=checks)
json.dump(out, open(os.path.join(a.out, f"compare_{a.arm}.json"), "w"), indent=1, default=float)
L = [f"# Key sampling ({a.spec}, fact tables, min_rows {a.min_rows}; arm {a.arm}) vs full keys\n",
     "Both arms built from the same code on the same GPU, one after the other (run_build.sh); every number is read from the run's files.\n",
     "## Accuracy and cost per workload\n",
     "| dataset | workload | n | q p50 full / sampled | q p95 | q p99 | q max | dev p50 | dev p95 | dev p99 | dev max | changed | train s full / sampled (nan = post hoc) | inf ms mean | inf ms p99 | ckpt MB |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    F, S, D = r["full"], r["sampled"], r["dev"]
    L.append(f"| {r['dataset']} | {r['workload']} | {r['n']} | {F['p50']:.3f} / {S['p50']:.3f} | {F['p95']:.3f} / {S['p95']:.3f} | "
             f"{F['p99']:.3f} / {S['p99']:.3f} | {F['max']:.1f} / {S['max']:.1f} | {D['p50']:.4f} | {D['p95']:.4f} | {D['p99']:.4f} | {D['max']:.3f} | "
             f"{D['changed']}/{r['n']} | {F['train_s']:.0f} / {S['train_s']:.0f} | {F['ms_mean']:.2f} / {S['ms_mean']:.2f} | "
             f"{F['ms_p99']:.2f} / {S['ms_p99']:.2f} | {F['ckpt_mb']:.1f} / {S['ckpt_mb']:.1f} |")
L += ["", "dev = max(sampled / full, full / sampled) per query (the sampling error alone; the learned model is the same by construction); "
      "changed = queries whose estimate moved by more than 1e-9 relative.", "", "## Checkpoint composition\n",
      "| dataset | rows (keys) | kept | sampled tables | resident keys MB full -> sampled | key frac | flow nets MB | sample s (in build) | mass lost max | post-hoc == build-time |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for ds, c in checks.items():
    L.append(f"| {ds} | {c['rows']:,} | {c['kept']:,} | {', '.join(c['sampled_tables'])} | {c['key_mb_full']:.1f} -> {c['key_mb_sampled']:.1f} | "
             f"{c['key_frac']:.3f} | {c['nets_mb']:.1f} | {c['build_sample_s']} | {c['lost_mass_max']:.1e} | {c.get('posthoc_bitwise_equal', 'n/a')} |")
open(os.path.join(a.out, f"COMPARE_{a.arm}.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
