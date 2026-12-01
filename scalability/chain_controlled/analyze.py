"""Controlled join-depth sweep on the v2 recipe: tables, slopes, the paper figure, and the comparison
with the EXP-067 / EXP-068 numbers of the old repo (arm flow_n8).

Reads the bench outputs written by run.sh (OUT/bench/tpcds_s1234__<shape>_<variant>, OUT/bench/synth_s1234__chain_<variant>),
re-keys every stored per-query estimate / latency by the tag in the workload file (``@r<root>-L<tables>-<shape><variant>@``)
and groups by the number of joined tables. Alignment asserts: stored array length = workload length; stored truths =
workload truths; the bench's own stored summary (n, p99, ms_mean) is reproduced from the arrays.

    .venv/bin/python scalability/chain_controlled/analyze.py --out runs_chain        # -> runs_chain/results/
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = "chain_L20_f2e6_d1e5_null0.05_s1234_pair"
OLD_GROUPS = "/datadrive500/FloCoRE/scalability/chain_controlled/results/groups.csv"   # EXP-067/068, arm flow_n8
ARM = "v2"


def sources(out, families=("synthetic", "tpcds"), variants=("A", "B2"), shapes=("star",)):
    """dataset, arm, bench prefix, workload file, shape, variant. ``families``: "synthetic" and / or "tpcds";
    ``variants``: the families to read in every shape (A depth only, B2 gated pair; B / C are the single-predicate
    families of EXP-067, dropped from the experiment 2026-11-09; the TPC-DS snowflake has no C)."""
    q = f"{HERE}/queries"; out_ = []
    if "synthetic" in families:
        out_ += [("synthetic", ARM, f"{out}/bench/synth_s1234__chain_{v}", f"{q}/{CELL}_chain_{v}.sql", "chain", v) for v in variants]
    if "tpcds" in families:
        out_ += [("tpcds", ARM, f"{out}/bench/tpcds_s1234__{s}_{v}", f"{q}/tpcds_{s}_{v}.sql", s, v)
                 for s in shapes for v in variants if os.path.exists(f"{q}/tpcds_{s}_{v}.sql")]
    return out_


TAG = re.compile(r"@r(\d+)-L(\d+)-(\w+?)([ABC]2?)@")


def pct(x, k):
    return float(np.percentile(x, k))


def load(dataset, arm, prefix, wl, shape, variant):
    if not os.path.exists(prefix + ".npz"):
        print(f"[skip] {dataset} {arm} {shape} {variant}: no {prefix}.npz"); return []
    z = np.load(prefix + ".npz"); meta = json.load(open(prefix + ".json"))
    lines = [l for l in open(wl).read().splitlines() if l.strip()]
    assert len(lines) == len(z["est"]) == len(z["true"]) == len(z["ms"]), (prefix, len(lines), len(z["est"]))
    rows = []
    for i, line in enumerate(lines):
        sql, true, tag = line.split("||")
        m = TAG.fullmatch(tag); assert m and m.group(3) == shape and m.group(4) == variant, tag
        assert float(true) == z["true"][i], (prefix, i)
        rows.append(dict(dataset=dataset, arm=arm, shape=shape, variant=variant, root=int(m.group(1)), n_tables=int(m.group(2)),
                         true=float(z["true"][i]), est=float(z["est"][i]), qerr=float(z["qerr"][i]), ms=float(z["ms"][i])))
    s = meta["summary"]; q = np.array([r["qerr"] for r in rows]); t = np.array([r["ms"] for r in rows])
    assert s["n"] == len(rows) and abs(pct(q, 99) - s["p99"]) < 1e-9 and abs(t.mean() - s["ms_mean"]) < 1e-9, prefix
    print(f"[load] {dataset} {arm} {shape} {variant}: {len(rows)} queries, reps {meta.get('reps')}, pair decodes/pass {meta.get('n_views')}, ckpt {meta.get('ckpt')}")
    return rows


def survivors():
    """Synthetic chain bottleneck (DuckDB, queries/survivors_t2.txt): rows of t2 that satisfy their own predicate and
    have a surviving ancestor path up to tL, and the t1 rows reachable from them with no root predicate."""
    p = os.path.join(HERE, "queries", "survivors_t2.txt")
    out = {}
    if os.path.exists(p):
        for line in open(p).read().splitlines()[1:]:
            v, L, s2, s1 = line.split(); out[(v, int(L))] = (int(s2), int(s1))
    return out


def groups(rows):
    out = []
    surv = survivors()
    keys = sorted({(r["dataset"], r["arm"], r["shape"], r["variant"], r["n_tables"]) for r in rows})
    for k in keys:
        g = [r for r in rows if (r["dataset"], r["arm"], r["shape"], r["variant"], r["n_tables"]) == k]
        q = np.array([r["qerr"] for r in g]); t = np.array([r["ms"] for r in g]); ratio = np.array([r["est"] / r["true"] for r in g])
        # paired to the 2-table query of the same root: (est/true at L) / (est/true at 2) = the error the extra joins add
        base = {r["root"]: r["est"] / r["true"] for r in rows if (r["dataset"], r["arm"], r["shape"], r["variant"], r["n_tables"]) == (*k[:4], 2)}
        rel = np.array([(r["est"] / r["true"]) / base[r["root"]] for r in g])
        out.append(dict(dataset=k[0], arm=k[1], shape=k[2], variant=k[3], n_tables=k[4], n=len(g),
                        q_p50=pct(q, 50), q_p95=pct(q, 95), q_p99=pct(q, 99), q_max=float(q.max()),
                        ratio_p50=pct(ratio, 50), under_frac=float((ratio < 1).mean()),
                        rel_to_2_p50=pct(rel, 50), rel_to_2_min=float(rel.min()), rel_to_2_max=float(rel.max()),
                        ms_mean=float(t.mean()), ms_p50=pct(t, 50), ms_p95=pct(t, 95), ms_max=float(t.max()),
                        true_p50=pct(np.array([r["true"] for r in g]), 50),
                        bottleneck_t2=surv.get((k[3], k[4]), ("", ""))[0] if k[0] == "synthetic" else ""))
    return out


def slopes(rows):
    out = []
    for k in sorted({(r["dataset"], r["arm"], r["shape"], r["variant"]) for r in rows}):
        g = [r for r in rows if (r["dataset"], r["arm"], r["shape"], r["variant"]) == k]
        x = np.array([r["n_tables"] for r in g], float); y = np.array([r["ms"] for r in g]); lq = np.log(np.array([r["qerr"] for r in g]))
        A = np.column_stack([x, np.ones_like(x)])
        (b, c), *_ = np.linalg.lstsq(A, y, rcond=None); r2 = 1 - ((y - A @ (b, c)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        (bq, cq), *_ = np.linalg.lstsq(A, lq, rcond=None)
        # paired per root: latency at max L minus at 2, divided by the extra joins
        roots = sorted({r["root"] for r in g}); Lmin, Lmax = int(x.min()), int(x.max())
        d = [(next(r["ms"] for r in g if r["root"] == ro and r["n_tables"] == Lmax) - next(r["ms"] for r in g if r["root"] == ro and r["n_tables"] == Lmin)) / (Lmax - Lmin) for ro in roots]
        out.append(dict(dataset=k[0], arm=k[1], shape=k[2], variant=k[3], n=len(g), tables_min=Lmin, tables_max=Lmax, n_roots=len(roots),
                        ms_per_table=float(b), ms_intercept=float(c), r2=float(r2), ms_per_table_paired_p50=float(np.median(d)),
                        logq_per_table=float(bq), q_p50_at_min=pct(np.array([r["qerr"] for r in g if r["n_tables"] == Lmin]), 50),
                        q_p50_at_max=pct(np.array([r["qerr"] for r in g if r["n_tables"] == Lmax]), 50)))
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def md_table(rows, cols, fmt):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return "\n".join(lines)


SERIES = {("tpcds", "star", "A"): ("star, depth only (A)", "#0072B2", "-", "o"),
          ("tpcds", "star", "B"): ("star, +1 predicate per table (B)", "#0072B2", "--", "o"),
          ("tpcds", "star", "B2"): ("star, +2 predicates per table on a gated pair (B2)", "#0072B2", "-.", "v"),
          ("tpcds", "snowflake", "A"): ("snowflake, depth only (A)", "#D55E00", "-", "s"),
          ("tpcds", "snowflake", "B"): ("snowflake, +1 predicate per table (B)", "#D55E00", "--", "s"),
          ("tpcds", "snowflake", "B2"): ("snowflake, +2 predicates per table on a gated pair (B2)", "#D55E00", "-.", "v"),
          ("synthetic", "chain", "B2"): ("chain, +2 predicates per table on the gated pair (v2, v3) (B2)", "#009E73", "-.", "v"),
          ("synthetic", "chain", "A"): ("chain, depth only (A)", "#009E73", "-", "D"),
          ("synthetic", "chain", "B"): ("chain, +1 predicate per table, correlated along the chain (B)", "#009E73", "--", "D"),
          ("synthetic", "chain", "C"): ("chain, +1 predicate per table, independent (C)", "#CC79A7", ":", "^")}


def figure(gr, out, arm=ARM):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = (("q_p50", "median q-error"), ("q_p95", "p95 q-error"), ("ms_mean", "mean latency per query (ms)"))
    cols = [(ds, t) for ds, t in (("tpcds", "TPC-DS SF1 (store_sales root, 24 fixed root predicate sets)"), ("synthetic", "synthetic linear chain (t1 root, 24 fixed root predicate sets)"))
            if any(r["dataset"] == ds for r in gr)]
    fig, axes = plt.subplots(3, len(cols), figsize=(5 * len(cols), 8.2), sharex="col", squeeze=False)
    for j, (ds, title) in enumerate(cols):
        for (d, shape, variant), (label, col, ls, mk) in SERIES.items():
            if d != ds:
                continue
            g = sorted([r for r in gr if r["dataset"] == ds and r["arm"] == arm and r["shape"] == shape and r["variant"] == variant], key=lambda r: r["n_tables"])
            if not g:
                continue
            x = [r["n_tables"] for r in g]
            for i, (stat, _) in enumerate(panels):
                axes[i, j].plot(x, [r[stat] for r in g], color=col, ls=ls, lw=1.6, marker=mk, ms=4.5, mfc=col if variant == "A" else "white", label=label)
            if ds == "synthetic" and variant == "B":
                axes[0, j].set_yscale("log")      # the correlated-predicate family compounds geometrically
        for i, (stat, name) in enumerate(panels):
            ax = axes[i, j]; ax.grid(alpha=0.25, lw=0.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if stat == "q_p95" and ds == "synthetic" and any(r["dataset"] == ds and r["variant"] == "B" for r in gr):
                ax.set_yscale("log")                # the correlated-predicate family compounds geometrically
            ax.set_xticks(range(2, 21 if ds == "synthetic" else 11, 2 if ds == "synthetic" else 1))
            if stat.startswith("q_"):
                ax.axhline(1.0, color="0.6", lw=0.8, zorder=0)
            else:
                ax.set_ylim(bottom=0)
            if j == 0:
                ax.set_ylabel(name)
        axes[0, j].set_title(title, fontsize=10); axes[2, j].set_xlabel("joined tables")
        if axes[0, j].get_legend_handles_labels()[0]:
            axes[0, j].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Join depth and fan-out with everything else fixed, {arm} recipe (24 queries per point; 3 passes, per-query median latency)", fontsize=9, color="0.3")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"chain_controlled_paper.{ext}"), dpi=200)
    plt.close(fig)
    # diagnostic: both arms on TPC-DS, bias (median est/true) and latency
    arms = sorted({r["arm"] for r in gr if r["dataset"] == "tpcds"})
    if len(arms) > 1:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        for (d, shape, variant), (label, col, ls, mk) in SERIES.items():
            if d != "tpcds":
                continue
            for a, alpha in zip(arms, (1.0, 0.45)):
                g = sorted([r for r in gr if r["dataset"] == "tpcds" and r["arm"] == a and r["shape"] == shape and r["variant"] == variant], key=lambda r: r["n_tables"])
                x = [r["n_tables"] for r in g]
                for ax, stat in zip(axes, ("q_p50", "ratio_p50", "ms_mean")):
                    ax.plot(x, [r[stat] for r in g], color=col, ls=ls, lw=1.4, marker=mk, ms=4, alpha=alpha, mfc=col if variant == "A" else "white", label=f"{label} [{a}]")
        for ax, name in zip(axes, ("median q-error", "median est / true (bias)", "mean latency (ms)")):
            ax.set_title(name, fontsize=10); ax.set_xlabel("joined tables"); ax.grid(alpha=0.25, lw=0.5)
            if name.startswith("median"):
                ax.axhline(1.0, color="0.6", lw=0.8, zorder=0)
            else:
                ax.set_ylim(bottom=0)
        axes[1].legend(fontsize=6, frameon=False, ncol=1)
        fig.suptitle("TPC-DS controlled families: flow_n8 (opaque) vs FM-24 (faint)", fontsize=10, color="0.3")
        fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(out, "tpcds_arms_bias.png"), dpi=150); plt.close(fig)


def compare_old(gr, path=OLD_GROUPS):
    """Per (shape, variant, joined tables): v2 vs the old repo's flow_n8 group statistics."""
    if not os.path.exists(path):
        print(f"[skip] no old groups file {path}"); return []
    old = {(r["dataset"], r["shape"], r["variant"], int(r["n_tables"])): r for r in csv.DictReader(open(path)) if r["arm"] == "flow_n8"}
    out = []
    for g in gr:
        o = old.get((g["dataset"], g["shape"], g["variant"], g["n_tables"]))
        if o is None or (g["dataset"], g["variant"]) in (("tpcds", "B2"),) or (g["dataset"] == "synthetic" and "_pair" in CELL):
            continue                                   # different queries / cell: not comparable
        out.append(dict(dataset=g["dataset"], shape=g["shape"], variant=g["variant"], n_tables=g["n_tables"], n=g["n"],
                        q_p50_old=float(o["q_p50"]), q_p50_v2=g["q_p50"], q_p95_old=float(o["q_p95"]), q_p95_v2=g["q_p95"],
                        ratio_p50_old=float(o["ratio_p50"]), ratio_p50_v2=g["ratio_p50"],
                        ms_mean_old=float(o["ms_mean"]), ms_mean_v2=g["ms_mean"]))
    return out


def report(run, out, gr, sl, cmp):
    """OUT/results/REPORT.md: the experiment write-up for this run (synthetic chain, variants present in ``gr``)."""
    import subprocess
    tj = json.load(open(os.path.join(run, "models", "synth_s1234.train.json")))
    ck_mb = os.path.getsize(os.path.join(run, "models", "synth_s1234.pt")) / 2 ** 20
    meta = json.load(open(glob.glob(os.path.join(run, "bench", "synth_s1234__chain_*.json"))[0]))
    log = open(os.path.join(run, "models", "build_synth_s1234.log")).read()
    n_rich = len(re.findall(r"-> RICH", log)); n_key = len(re.findall(r"-> KEY", log)); n_pairs = sum(int(x) for x in re.findall(r"pairs (\d+)", log))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.call(["git", "diff", "--quiet"]) != 0
    except Exception:
        commit, dirty = "?", False
    variants = sorted({g["variant"] for g in gr}); names = {"A": "A: depth only (no predicate on the added tables)", "B": "B: one fixed predicate per added table (synthetic: on v1, correlated along the chain)",
                                                            "C": "C: one fixed predicate per added table on v2, independent across tables",
                                                            "B2": "B2: two fixed predicates per added table on a copula-gated attribute pair (synthetic: v2, v3; TPC-DS: see queries/tpcds_manifest_B2.json; tables without a numeric gated pair keep one predicate)"}
    f = {k: "{:.3f}" for k in ("q_p50", "q_p95", "q_p99", "ratio_p50", "rel_to_2_p50", "q_p50_at_min", "q_p50_at_max")}
    f.update({k: "{:.2f}" for k in ("q_max", "ms_mean", "ms_p95", "ms_per_table", "ms_per_table_paired_p50", "ms_intercept", "r2")}); f["true_p50"] = "{:.0f}"
    tp = glob.glob(os.path.join(run, "bench", "tpcds_s1234__*.json"))
    tmeta = json.load(open(tp[0])) if tp else None
    md = [f"# Join depth and fan-out with everything else fixed (v2 recipe)", "",
          f"- run: `{run}`; started {tj['started']}; code {commit}{' + uncommitted changes' if dirty else ''}; seed {tj['seed']}; build override: {tj.get('build_set') or 'none (auto)'}",
          "- design: 24 fixed root predicate sets per family, one table added per step along a fixed join path; only the number of joined tables changes",
          f"- synthetic chain, cell `{tj['cell']}`: t1 (2 M rows) -> t2 -> ... -> t20 (100 k rows each), one FK per table, 5 % NULL FKs; clustering decided per table by the gate: "
          f"{n_key} tables key features, {n_rich} rich; {n_pairs} copula pairs passed the MI gate; build {tj['train_wall_s']:.1f} s wall (data load, clustering, marginals, gate, flow nets, checkpoint write); self-contained checkpoint {ck_mb:.1f} MB",
          (f"- TPC-DS SF1 star (store_sales + 9 dimensions, 2-10 tables): checkpoint `{tmeta.get('ckpt')}` ({tmeta.get('ckpt_mb', 0):.1f} MB), not retrained here" if tmeta else "- TPC-DS star: not run"),
          f"- latency = one estimate call per query, {meta.get('reps')} passes, per-query median, device {meta.get('device')}",
          "- Q-error per decisions/0001 over queries with true > 0; every point is 24 queries (one per root set)", "",
          "## Variants (the two lines)", ""] + [f"- {names.get(v, v)}" for v in variants] + ["", "## Results by number of joined tables", ""]
    cols = ["dataset", "shape", "variant", "n_tables", "true_p50", "bottleneck_t2", "q_p50", "q_p95", "q_p99", "q_max", "ratio_p50", "rel_to_2_p50", "ms_mean", "ms_p95"]
    md += [md_table(sorted(gr, key=lambda g: (g["dataset"], g["shape"], g["variant"], g["n_tables"])), cols, f), "",
           "ratio_p50 = median est / true; rel_to_2_p50 = median over roots of (est/true at L) / (est/true at 2 tables), the error the extra joins add (1 = none); bottleneck_t2 = rows of t2 with a surviving ancestor path to tL under the variant's predicates (the chain's narrowest level: when it is small the truth is a small-count realisation).", "",
           "## Slopes (least squares over per-query rows vs joined tables; paired = per root, (ms at max L - ms at 2) / extra joins)", "",
           md_table(sl, ["dataset", "shape", "variant", "tables_min", "tables_max", "q_p50_at_min", "q_p50_at_max", "ms_per_table", "ms_per_table_paired_p50", "ms_intercept", "r2"], f), ""]
    if cmp:
        dq = max(abs(c["q_p50_v2"] - c["q_p50_old"]) for c in cmp); dr = max(abs(c["ratio_p50_v2"] - c["ratio_p50_old"]) for c in cmp)
        ms = [c["ms_mean_v2"] / c["ms_mean_old"] for c in cmp]
        md += ["## Against EXP-067 / EXP-068 (old repo, arm flow_n8) where the same queries exist", "",
               "- Comparable groups: TPC-DS star A (same queries and truths). The synthetic cell here is the `_pair` cell (extra column v3), the TPC-DS B2 workloads changed time_dim's pair, and the old synthetic chain had no B2, so those groups are not compared.",
               f"- {len(cmp)} (shape, variant, length) groups compared: max |difference| in median Q-error {dq:.4f}, in median est/true {dr:.4f}; latency ratio v2/old min {min(ms):.3f}, median {float(np.median(ms)):.3f}, max {max(ms):.3f}.",
               "- Full per-group comparison: `vs_exp067.csv`.", ""]
    md += ["## Figure", "", "`figures/chain_controlled_paper.png` / `.pdf`: median Q-error, p95 Q-error and mean latency vs joined tables; TPC-DS star left, synthetic chain right; two lines each (A, B2).", "",
           "## Files", "", "`groups.csv` (per variant x length), `slopes.csv`, `per_query.csv` (every query: root, tables, true, est, Q-error, ms), `TABLES.md` (all columns)."]
    open(os.path.join(out, "REPORT.md"), "w").write("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs_chain", help="run root written by run.sh")
    ap.add_argument("--families", default="synthetic,tpcds", help="comma list: synthetic,tpcds")
    ap.add_argument("--variants", default="A,B2", help="variants to read, comma list (A,B2 default; B / C = EXP-067 single-predicate families)")
    ap.add_argument("--shapes", default="star", help="TPC-DS families to read, comma list (star default; snowflake is generated but not part of the experiment)"); a = ap.parse_args()
    run = a.out; a.out = os.path.join(run, "results"); os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    rows = [r for src in sources(run, tuple(a.families.split(",")), tuple(a.variants.split(",")), tuple(a.shapes.split(","))) for r in load(*src)]
    gr, sl = groups(rows), slopes(rows); cmp = compare_old(gr)
    write_csv(os.path.join(a.out, "per_query.csv"), rows); write_csv(os.path.join(a.out, "groups.csv"), gr); write_csv(os.path.join(a.out, "slopes.csv"), sl)
    if cmp:
        write_csv(os.path.join(a.out, "vs_exp067.csv"), cmp)
    f = {k: "{:.3f}" for k in ("q_p50", "q_p95", "q_p99", "ratio_p50", "q_p50_at_min", "q_p50_at_max", "logq_per_table", "rel_to_2_p50", "rel_to_2_min", "rel_to_2_max")}
    f.update({k: "{:.2f}" for k in ("q_max", "ms_mean", "ms_p50", "ms_p95", "ms_max", "ms_per_table", "ms_intercept", "r2", "ms_per_table_paired_p50", "under_frac")})
    f["true_p50"] = "{:.0f}"
    md = ["# Controlled join-depth sweep (v2 recipe)", "", f"Run root: `{run}`. Old-run comparison: `{OLD_GROUPS}` (arm flow_n8, EXP-067 / EXP-068).", "",
          "Every family holds the root predicate set fixed (24 sets) and adds one table per step along a fixed join path. "
          "Variant A adds no predicate (depth only); variant B adds one fixed predicate per added table (the same literal at every length; synthetic: on v1, correlated along the chain); "
          "variant C (synthetic only) adds one fixed predicate per added table on v2, independent across tables. "
          "ratio_p50 = median est/true (bias direction); under_frac = share of queries with est < true; rel_to_2 = (est/true at L) / (est/true at 2 tables) "
          "paired per root, i.e. the error the extra joins add (1 = none); bottleneck_t2 (synthetic) = rows of t2 with a surviving ancestor path to tL "
          "(the chain's narrowest level; the truth is a small-count realisation when it is small). Latency: 3 passes, per-query median, GPU.", "",
          "## By number of joined tables", "",
          md_table(gr, ["dataset", "arm", "shape", "variant", "n_tables", "n", "true_p50", "q_p50", "q_p95", "q_p99", "q_max", "ratio_p50", "under_frac", "rel_to_2_p50", "rel_to_2_min", "rel_to_2_max", "bottleneck_t2", "ms_mean", "ms_p50", "ms_p95"], f), "",
          "## Slopes per family (least squares over per-query rows vs joined tables; paired = per-root (ms at max L - ms at 2) / extra joins, median over roots)", "",
          md_table(sl, ["dataset", "arm", "shape", "variant", "n", "tables_min", "tables_max", "q_p50_at_min", "q_p50_at_max", "logq_per_table", "ms_per_table", "ms_per_table_paired_p50", "ms_intercept", "r2"], f), ""]
    if cmp:
        f.update({k: "{:.3f}" for k in ("q_p50_old", "q_p50_v2", "q_p95_old", "q_p95_v2", "ratio_p50_old", "ratio_p50_v2")}); f.update({k: "{:.2f}" for k in ("ms_mean_old", "ms_mean_v2")})
        md += ["## v2 vs EXP-067 / EXP-068 (old repo, arm flow_n8), per joined-table count", "",
               md_table(cmp, ["dataset", "shape", "variant", "n_tables", "n", "q_p50_old", "q_p50_v2", "q_p95_old", "q_p95_v2", "ratio_p50_old", "ratio_p50_v2", "ms_mean_old", "ms_mean_v2"], f), ""]
    open(os.path.join(a.out, "TABLES.md"), "w").write("\n".join(md))
    figure(gr, os.path.join(a.out, "figures"))
    report(run, a.out, gr, sl, cmp)
    print(f"[done] {len(rows)} per-query rows, {len(gr)} groups -> {a.out}")


if __name__ == "__main__":
    main()
