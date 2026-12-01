"""Tables from a table-size sweep (run_sweep.py): OUT/results/{sweep.csv, sweep_cpu.csv, bench/*.npz}, the build
JSONs under OUT/models and the truth CSVs of truths/ -> OUT/results/TABLES.md and OUT/results/size.json (the
per-arm record fig_size.py draws; same layout as the paper repo's scale_data.json "size" list).

Comparability rule (pre-registered in EXP-072): a tag enters the cross-SF comparison iff its truth is > 0 at every
dbgen SF; per tag log true = a + d log SF is fitted and drift = exp(residual range); tags with drift > 2x are flagged
and the headline is also given without them. An arm whose GPU bench ran out of memory has no GPU latency; its
accuracy comes from the CPU-engine bench (same model; the two engines agree to float round-off).

    .venv/bin/python scalability/large_tables/analyze.py --out runs_table_size
"""
from __future__ import annotations

import argparse, csv, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_sweep import ARMS, SEED                                          # noqa: E402

SWEEP = ["sf1", "sf3", "sf10", "sf30"]
TABS = ["lineitem", "orders", "partsupp", "part", "customer", "supplier", "nation", "region"]


def pct(x):
    x = np.asarray(x, float)
    return dict(n=len(x), p50=np.median(x), p90=np.percentile(x, 90), p95=np.percentile(x, 95), p99=np.percentile(x, 99), max=x.max())


def fnum(r, k, d=3):
    v = r.get(k)
    return f"{float(v):.{d}f}" if v not in (None, "") else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_table_size")
    a = ap.parse_args()
    out = os.path.abspath(a.out); res = os.path.join(out, "results")
    rows = {}
    for r in csv.DictReader(open(os.path.join(res, "sweep.csv"))):
        rows[r["arm"]] = r                                                  # append-only csv: the last row per arm wins
    cpu = {}
    for r in csv.DictReader(open(os.path.join(res, "sweep_cpu.csv"))):
        cpu[(r["arm"], r["workload"])] = r
    arms = [x for x in ["shipped_sf1"] + SWEEP if x in rows]
    sw = [x for x in SWEEP if x in rows]
    commits = sorted({r["commit"] for r in rows.values()})
    L = [f"# Table size: TPC-H uniform scale-factor sweep on the v2 recipe (EXP-072 design)\n",
         f"Run root `{out}`, FloCoRE-v2 commit(s) {', '.join(commits)}. 323 tree frozen queries (tree_only; no cyclic workload), truths recomputed per SF, seed {SEED}.\n"]
    # ---- headline (GPU engine) ----------------------------------------------------------------------
    L.append("## Headline per arm (sweep.csv; GPU join engine, tree_only 323 q)\n")
    L.append("| arm | lineitem rows | tree p50 | p90 | p95 | p99 | max | ms mean | ms p50 | ms p95 | build wall s | build RSS GB | build GPU MB | ckpt MB (self-contained) | bench RSS GB | bench GPU MB |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in arms:
        r = rows[x]
        if r.get("tree_q_p50") in (None, ""):
            c = cpu.get((x, "tree"), {})
            L.append(f"| {x} (GPU bench {r.get('gpu_bench')}; accuracy from the CPU engine) | {int(r['rows_lineitem']):,} | {fnum(c, 'q_p50')} | {fnum(c, 'q_p90')} | {fnum(c, 'q_p95')} | "
                     f"{fnum(c, 'q_p99')} | {fnum(c, 'q_max', 2)} | n/a | n/a | n/a | {fnum(r, 'build_wall_s', 0)} | "
                     f"{float(r['build_peak_rss_mb'])/1024:.1f} | {r['build_peak_gpu_mb']} | {r['ckpt_mb']} | n/a | n/a |")
            continue
        L.append(f"| {x} | {int(r['rows_lineitem']):,} | {fnum(r, 'tree_q_p50')} | {fnum(r, 'tree_q_p90')} | {fnum(r, 'tree_q_p95')} | {fnum(r, 'tree_q_p99')} | {fnum(r, 'tree_q_max', 2)} | "
                 f"{fnum(r, 'tree_ms_mean', 2)} | {fnum(r, 'tree_ms_p50', 2)} | {fnum(r, 'tree_ms_p95', 2)} | "
                 f"{fnum(r, 'build_wall_s', 0)} | {float(r['build_peak_rss_mb'])/1024:.1f} | {r['build_peak_gpu_mb']} | {r['ckpt_mb']} | {float(r['tree_peak_rss_mb'])/1024:.1f} | {r['tree_peak_gpu_mb']} |")
    if cpu:
        L.append("\n## CPU join engine (bench --device cpu; copula decode on the GPU), every arm\n")
        L.append("| arm | workload | passes | n | p50 | p95 | p99 | max | ms mean | ms p50 | ms p95 | ms p99 | peak RSS GB | peak GPU MB |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for x in arms:
            for w in ("tree",):
                c = cpu.get((x, w))
                if c:
                    L.append(f"| {x} | {w} | {c.get('reps', '')} | {c['n']} | {fnum(c, 'q_p50')} | {fnum(c, 'q_p95')} | {fnum(c, 'q_p99')} | {fnum(c, 'q_max', 2)} | {fnum(c, 'ms_mean', 2)} | "
                             f"{fnum(c, 'ms_p50', 2)} | {fnum(c, 'ms_p95', 2)} | {fnum(c, 'ms_p99', 2)} | {float(c['peak_rss_mb'])/1024:.1f} | {c['peak_gpu_mb']} |")
    # ---- per-query aligned analysis -------------------------------------------------------------------
    lines = [ln for ln in open(os.path.join(HERE, "queries", "canonical_tree_only.sql")) if ln.strip()]
    tags = [ln.rpartition("||")[2].strip() for ln in lines]; sqls = [ln.rpartition("||")[0] for ln in lines]
    n_tab = np.array([int(t.rsplit("-t", 1)[1].rstrip("@")) for t in tags])
    per, src = {}, {}
    for x in arms:
        for suffix, dev in (("", "gpu"), ("_cpu", "cpu")):
            p = os.path.join(res, "bench", f"{x}__tree{suffix}.npz")
            if os.path.exists(p):
                z = np.load(p); per.setdefault(x, {})[dev] = dict(est=z["est"], true=z["true"], qerr=z["qerr"], ms=z["ms"])
    for x in list(per):
        src[x] = "cpu" if "cpu" in per[x] else "gpu"                       # one engine for accuracy on every arm when the CPU line is complete
        assert len(per[x][src[x]]["true"]) == len(tags), x
    if any("gpu" in per[x] and "cpu" in per[x] for x in per):
        L.append("\n## CPU vs GPU engine agreement (same model, same queries)\n")
        for x in arms:
            if "gpu" in per.get(x, {}) and "cpu" in per[x]:
                g, c = per[x]["gpu"]["est"], per[x]["cpu"]["est"]
                rel = np.abs(g - c) / np.maximum(np.abs(g), 1e-12)
                L.append(f"- {x}: {np.sum(g != c)} / {len(g)} estimates differ, max relative {rel.max():.2e}")
    Q = {x: per[x][src[x]] for x in per}
    sw = [x for x in sw if x in Q]
    keep = None
    if sw:
        T = np.stack([Q[x]["true"] for x in sw]); keep = (T > 0).all(0)
        lsf = np.log([float(rows[x]["sf"]) for x in sw]); lT = np.log(np.where(T > 0, T, 1.0))
        d_exp = np.full(len(tags), np.nan); drift = np.full(len(tags), np.nan)
        for i in np.flatnonzero(keep):
            co = np.polyfit(lsf, lT[:, i], 1); rs = lT[:, i] - np.polyval(co, lsf)
            d_exp[i] = co[0]; drift[i] = np.exp(rs.max() - rs.min())
        flag = keep & (drift > 2)
        L.append(f"\n## Comparability (dbgen arms {', '.join(sw)}; estimates from the {'/'.join(sorted(set(src[x] for x in sw)))} engine)\n")
        L.append(f"- tags with true > 0 at every SF: {keep.sum()} / {len(tags)}; growth exponent d of true ~ SF^d: "
                 f"{', '.join(f'{k}: {((np.round(d_exp[keep]) == k)).sum()}' for k in (0, 1, 2))}; drift from the power law: median {np.nanmedian(drift):.3f}, "
                 f"p95 {np.nanpercentile(drift, 95):.3f}, max {np.nanmax(drift):.3f}; flagged (> 2x): {flag.sum()}")
        L.append("\n## Aligned q-error on the comparable tags (same tags at every SF)\n")
        L.append("| arm | engine | n | p50 | p90 | p95 | p99 | max | mean log q | n (unflagged) | p95 (unflagged) | p99 (unflagged) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for x in sw:
            q = Q[x]["qerr"][keep]; qu = Q[x]["qerr"][keep & ~flag]; p = pct(q); pu = pct(qu)
            L.append(f"| {x} | {src[x]} | {p['n']} | {p['p50']:.3f} | {p['p90']:.3f} | {p['p95']:.3f} | {p['p99']:.3f} | {p['max']:.2f} | {np.mean(np.log(q)):.4f} | {pu['n']} | {pu['p95']:.3f} | {pu['p99']:.3f} |")
        base = sw[0]
        L.append(f"\n## Paired per-query change vs {base} (comparable tags): |log(q_sf) - log(q_{base})|\n")
        L.append("| arm | median | p95 | max | tags worse by > 1.5x | tags better by > 1.5x |"); L.append("|---|---|---|---|---|---|")
        for x in sw[1:]:
            d = np.log(Q[x]["qerr"][keep]) - np.log(Q[base]["qerr"][keep])
            L.append(f"| {x} | {np.median(np.abs(d)):.4f} | {np.percentile(np.abs(d), 95):.4f} | {np.abs(d).max():.3f} | {(d > np.log(1.5)).sum()} | {(d < -np.log(1.5)).sum()} |")
        L.append("\n## By number of joined tables (comparable tags): q p50 / p95\n")
        L.append("| tables | n | " + " | ".join(sw) + " |"); L.append("|" + "---|" * (2 + len(sw)))
        for k in sorted(set(n_tab)):
            m = keep & (n_tab == k)
            if m.sum():
                L.append(f"| {k} | {m.sum()} | " + " | ".join(f"{np.median(Q[x]['qerr'][m]):.3f} / {np.percentile(Q[x]['qerr'][m], 95):.3f}" for x in sw) + " |")
        big = np.array([next(t for t in TABS if re.search(rf"\b{t}\b", s)) for s in sqls])
        for dev in ("gpu", "cpu"):
            da = [x for x in arms if dev in per.get(x, {})]
            if len(da) < 2: continue
            L.append(f"\n## Latency, {dev.upper()} engine: ms mean (tree_only) by the largest table touched\n")
            L.append("| largest table | n | " + " | ".join(f"{x} ms" for x in da) + f" | x ({da[-1]} / {da[0]}) |"); L.append("|" + "---|" * (3 + len(da)))
            for t in TABS:
                m = big == t
                if m.sum():
                    L.append(f"| {t} | {m.sum()} | " + " | ".join(f"{per[x][dev]['ms'][m].mean():.2f}" for x in da) + f" | {per[da[-1]][dev]['ms'][m].mean() / per[da[0]][dev]['ms'][m].mean():.1f} |")
            dsw = [x for x in sw if x in da]
            if len(dsw) >= 2:
                xs = np.log([float(rows[x]["rows_lineitem"]) for x in dsw])
                L.append(f"\n- {dev.upper()} log-log slopes vs lineitem rows over {', '.join(dsw)}: ms mean {np.polyfit(xs, np.log([per[x][dev]['ms'].mean() for x in dsw]), 1)[0]:.2f}, "
                         f"ms p95 {np.polyfit(xs, np.log([np.percentile(per[x][dev]['ms'], 95) for x in dsw]), 1)[0]:.2f}")
        L.append("\n## Build cost and size scaling (ratios vs the first dbgen arm)\n")
        L.append("| arm | rows x | build wall x | build RSS x | build RSS GB | ckpt MB (self-contained) | old-style resident keys MB | bench GPU MB (tree) | bench RSS GB |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        b = rows[sw[0]]
        for x in sw:
            r = rows[x]; ratio = lambda k: float(r[k]) / float(b[k])
            gpu = f"{r['tree_peak_gpu_mb']}" if r.get("tree_peak_gpu_mb") not in (None, "") else f"{r.get('gpu_bench')}"
            rss = f"{float(r['tree_peak_rss_mb'])/1024:.1f}" if r.get("tree_peak_rss_mb") not in (None, "") else (f"{float(cpu[(x, 'tree')]['peak_rss_mb'])/1024:.1f} (cpu)" if (x, "tree") in cpu else "n/a")
            L.append(f"| {x} | {ratio('rows_lineitem'):.1f} | {ratio('build_wall_s'):.2f} | {ratio('build_peak_rss_mb'):.2f} | {float(r['build_peak_rss_mb'])/1024:.1f} | {r['ckpt_mb']} | {r['resident_keys_mb']} | {gpu} | {rss} |")
        sl = lambda k, aa: np.polyfit(np.log([float(rows[x]["rows_lineitem"]) for x in aa]), np.log([float(rows[x][k]) for x in aa]), 1)[0]
        ga = [x for x in sw if rows[x].get("tree_peak_gpu_mb") not in (None, "")]
        L.append(f"\n- log-log slopes vs lineitem rows: build wall {sl('build_wall_s', sw):.2f}, build RSS {sl('build_peak_rss_mb', sw):.2f}, ckpt {sl('ckpt_mb', sw):.2f}"
                 + (f"; GPU engine over {', '.join(ga)}: bench GPU {sl('tree_peak_gpu_mb', ga):.2f} (tree)" if len(ga) >= 2 else ""))
        L.append("\n## Build stage times (s, from the checkpoint meta build_s; FM = copula training inside the table's stage; wall includes the parquet load and the checkpoint save)\n")
        L.append("| arm | wall | " + " | ".join(TABS) + " | FM sum | FM max | wall - stages (load + save) |"); L.append("|" + "---|" * (5 + len(TABS)))
        for x in arms:
            bj = json.load(open(os.path.join(out, "models", x, f"tpch_unif_s{SEED}.pt.build.json"))); bs = bj["build_s"]; fm = list(bj["fm_train_s"].values())
            L.append(f"| {x} | {rows[x]['build_wall_s']} | " + " | ".join(str(bs.get(t, "")) for t in TABS) + f" | {sum(fm):.0f} | {max(fm):.0f} | {float(rows[x]['build_wall_s']) - sum(bs.values()):.0f} |")
    open(os.path.join(res, "TABLES.md"), "w").write("\n".join(L) + "\n")
    # ---- size.json: the per-arm record the paper figure is drawn from ----------------------------------
    size = []
    for x in sw:
        r = rows[x]; c = cpu.get((x, "tree"))
        acc = c if c else r; pre = "" if c else "tree_"
        d = dict(arm=x, sf=int(r["sf"]), rows_lineitem=int(r["rows_lineitem"]), acc_engine="cpu" if c else "gpu",
                 tree={k: float(acc[f"{pre}{k}"]) for k in ("q_p50", "q_p95", "q_p99", "q_max")}, stream_rows=int(r.get("stream_rows") or 0),
                 build_wall_s=float(r["build_wall_s"]), build_peak_rss_gb=float(r["build_peak_rss_mb"]) / 1024, build_peak_gpu_mb=float(r["build_peak_gpu_mb"]),
                 ckpt_mb=float(r["ckpt_mb"]), resident_keys_mb=float(r["resident_keys_mb"]), row_cl_mb=float(r["row_cl_mb"]))
        if c:
            d["tree"].update(cpu_ms_mean=float(c["ms_mean"]), cpu_ms_p50=float(c["ms_p50"]), cpu_ms_p95=float(c["ms_p95"])); d["bench_rss_gb"] = float(c["peak_rss_mb"]) / 1024
        if r.get("tree_ms_mean") not in (None, ""):
            d["tree"].update(gpu_ms_mean=float(r["tree_ms_mean"]), gpu_ms_p50=float(r["tree_ms_p50"]), gpu_ms_p95=float(r["tree_ms_p95"]))
            d.update(bench_gpu_mb_tree=float(r["tree_peak_gpu_mb"]), bench_rss_gb=float(r["tree_peak_rss_mb"]) / 1024)
        else:
            d["gpu_oom"] = r.get("gpu_bench") == "OOM"; d["gpu_bench"] = r.get("gpu_bench")
        size.append(d)
    json.dump(dict(source=dict(run=out, commits=commits), size=size), open(os.path.join(res, "size.json"), "w"), indent=1)
    print(f"[analyze] {len(arms)} arms -> {res}/TABLES.md, size.json" + (f" (comparable tags {int(keep.sum())}/{len(tags)})" if keep is not None else ""))


if __name__ == "__main__":
    main()
