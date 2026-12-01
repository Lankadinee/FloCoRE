"""Figures of the ablation, every value read from results/ablation.json (written by analyze.py; this script
reads no run folder).

    .venv/bin/python ablation/analyze.py && .venv/bin/python ablation/fig_ablation.py
    .venv/bin/python ablation/fig_ablation.py --metric p99      # sensitivity figure on another metric (p50 | p95 | p99 | gm)

-> figures/ablation_components.pdf    one change at a time: q-error distribution per variant and workload
   figures/ablation_sensitivity.pdf   every sweep axis: metric relative to the default, with the retraining-noise band
   figures/ablation_dependence.pdf    flow copula vs independence / Gaussian / cluster-free, on the queries that read a pair
   figures/ablation_cost.pdf          what the knobs cost: latency, build time, checkpoint size
   figures/ablation_copula.pdf        pair copulas against held-out rows: dependence models and flow settings
   figures/sens_v2.pdf                single-column 2 x 3 selection of the sweeps (drop-in for the paper's fig:sens)
   (+ .png of each)

Conventions (shared with graphs/*_fig.py): serif / Computer Modern, 8 pt; one hue per workload in a fixed
order, validated for colour-vision deficiency (Okabe-Ito; dataviz validator: all checks pass, amber and sky
are below 3:1 on white, so every series also has its own marker and every value is in results/TABLES.md);
one y-scale per panel; solid hairline grid; text in ink, never in the series colour.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
# workload -> (colour, marker); the order is the validated one and never changes with what is plotted
WL = {"tpch_unif/tree_only": ("#0072B2", "o"), "tpch_skew/template": ("#D55E00", "s"), "tpch_skew/corrpair": ("#009E73", "^"),
      "stats/ins_heavy": ("#E69F00", "D"), "imdb/job_light": ("#CC79A7", "v"), "tpcds/evaluated": ("#56B4E9", "P")}
FULL, ARM = "#d95f02", "#4477aa"            # the two tones of the paper's q-error box figure: FloCoRE / everything else
LW, MS = 1.3, 3.8


class Data:
    def __init__(self, path):
        J = json.load(open(path))
        self.J = J
        self.cells = [(d, w, n) for d, w, n in J["cells"]]
        self.arms = J["arms"]
        self.by = {(r["arm"], r["series"], r["dataset"], r["workload"], r["seed"]): r for r in J["rows"]}
        self.noise = J["noise"]

    def get(self, arm, d, w, series="", seed=1234):
        return self.by.get((arm, series, d, w, seed))

    def sweep(self, axis, d, w):
        pts = [(a["x"], n) for n, a in self.arms.items() if a["sweep"] == axis] + [(self.J["sweep_default"][axis], "ref")]
        return [(x, n, self.get(n, d, w)) for x, n in sorted(pts) if self.get(n, d, w) is not None]


def style(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, loc="left", pad=3, color=INK)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=1.5)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=1.5)
    ax.grid(True, which="major", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED); ax.spines[sp].set_linewidth(0.6)
    ax.tick_params(length=2.5, pad=2, color=MUTED)
    ax.minorticks_off()


def tag(i):
    return f"({chr(ord('a') + i)})"


def save(fig, name, out):
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name + ".pdf")
    fig.savefig(p); fig.savefig(p[:-4] + ".png", dpi=220); plt.close(fig)
    print(f"[fig] {p} (+ .png)")


def wl_legend(fig, D, **kw):
    hs = [Line2D([], [], color=WL[f"{d}/{w}"][0], marker=WL[f"{d}/{w}"][1], lw=LW, ms=MS, mew=0, label=n) for d, w, n in D.cells]
    return fig.legend(handles=hs, frameon=False, handlelength=1.6, columnspacing=1.2, handletextpad=0.4, **kw)


# ---------------------------------------------------------------------------------------------------- components
COMPONENTS = [("ref", "full"), ("uniform_sel", "uniform sel."), ("K1", "$K{=}1$"), ("H0", "no heavy keys"),
              ("K1H0", "no key state"), ("atoms0_cc", "no atoms"), ("copula_off", "no copula"), ("gauss", "Gaussian cop.")]


def fig_components(D, out, ycap=1e5):
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.7))
    for i, (ax, (d, w, name)) in enumerate(zip(axs.flat, D.cells)):
        top = 1.0
        for k, (arm, lab) in enumerate(COMPONENTS):
            r = D.get(arm, d, w)
            if r is None:
                continue
            c = FULL if arm == "ref" else ARM
            bw = 0.56
            ax.add_patch(Rectangle((k - bw / 2, r["p50"]), bw, max(r["p95"] - r["p50"], 1e-9), facecolor=c, alpha=0.42 if arm == "ref" else 0.28,
                                   edgecolor=c, lw=0.9, zorder=2))
            ax.hlines(r["p50"], k - bw / 2, k + bw / 2, color=c, lw=1.6, zorder=3)
            ax.hlines(r["p90"], k - bw / 2, k + bw / 2, color=c, lw=0.8, zorder=3)
            ax.vlines(k, r["p95"], min(r["p99"], ycap), color=c, lw=0.9, zorder=2)
            if r["p99"] <= ycap:
                ax.hlines(r["p99"], k - bw / 4, k + bw / 4, color=c, lw=0.9, zorder=2)
            mx = r["max"]
            if mx <= ycap:
                ax.scatter(k, mx, s=11, marker="D", color=c, edgecolor="white", linewidth=0.4, zorder=4)
            else:                                           # off the scale: an arrow at the cap, the value written beside it
                ax.scatter(k, ycap, s=16, marker="^", color=c, edgecolor="white", linewidth=0.4, zorder=4, clip_on=False)
                ax.annotate(f"$10^{{{int(np.floor(np.log10(mx)))}}}$", (k, ycap), xytext=(0, 3.5), textcoords="offset points", ha="center",
                            fontsize=5.5, color=MUTED, annotation_clip=False)
            top = max(top, min(mx, ycap))
        ax.set_yscale("log"); ax.set_ylim(0.9, max(10.0, top * (4.0 if top >= ycap else 1.6))); ax.set_xlim(-0.6, len(COMPONENTS) - 0.4)
        ax.axhline(1.0, color=MUTED, lw=0.6, zorder=1)
        ax.set_xticks(range(len(COMPONENTS)))
        ax.set_xticklabels([l for _, l in COMPONENTS], fontsize=6, rotation=32, ha="right", rotation_mode="anchor")
        style(ax, f"{tag(i)} {name}", ylabel="q-error" if i % 3 == 0 else None)
        ax.grid(False, axis="x")
    hs = [Rectangle((0, 0), 1, 1, facecolor=FULL, alpha=0.42, edgecolor=FULL, lw=0.9, label="FloCoRE (full)"),
          Rectangle((0, 0), 1, 1, facecolor=ARM, alpha=0.28, edgecolor=ARM, lw=0.9, label="one component changed"),
          Line2D([], [], color=MUTED, lw=1.6, label="box: p50 to p95 (inner tick p90)"), Line2D([], [], color=MUTED, lw=0.9, label="whisker: p99"),
          Line2D([], [], color=MUTED, lw=0, marker="D", ms=3.2, label="max ($\\blacktriangle$: off scale)")]
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=1.3, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.12, top=0.905, wspace=0.2, hspace=0.62)
    save(fig, "ablation_components", out)


# ---------------------------------------------------------------------------------------------------- sensitivity
def metric_ratio(r, ref, metric):
    if metric == "gm":
        return 1.0 if r["arm"] == "ref" else float(np.exp(r["d_mlq"]))
    return r[metric] / ref[metric]


def fmt_x(x, compact=False):
    if x >= 1000 and x % 1000 == 0:
        return f"{int(x / 1000)}k"
    return f"{x:g}".lstrip("0") if compact and 0 < x < 1 else f"{x:g}"       # .2 instead of 0.2 in the single-column figure


def sweep_panel(ax, D, axis, metric, band=True, ycap=100.0, compact=False):
    """One sweep axis: metric relative to the default, one line per workload. A ratio above ``ycap`` is drawn at the
    cap as an upward triangle with its order of magnitude written beside it (the value itself is in TABLES.md)."""
    ref_x = D.J["sweep_default"][axis]
    xs = sorted({x for d, w, _ in D.cells for x, _, _ in D.sweep(axis, d, w)})
    pos = {x: i for i, x in enumerate(xs)}                 # ordinal positions: the values are roughly geometric, some are 0
    lo = hi = 1.0
    for d, w, _ in D.cells:
        pts = D.sweep(axis, d, w); ref = D.get("ref", d, w)
        if len(pts) < 2 or ref is None:
            continue
        c, m = WL[f"{d}/{w}"]
        y = np.array([metric_ratio(r, ref, metric) for _, _, r in pts]); xx = np.array([pos[x] for x, _, _ in pts])
        yc = np.minimum(y, ycap)
        ax.plot(xx, yc, color=c, lw=LW, zorder=3)
        ax.plot(xx[y <= ycap], yc[y <= ycap], color=c, marker=m, ls="none", ms=MS, mec="white", mew=0.5, zorder=4)
        for xo, yo in zip(xx[y > ycap], y[y > ycap]):
            ax.plot(xo, ycap, color=c, marker="^", ls="none", ms=MS + 0.6, mec="white", mew=0.5, zorder=4, clip_on=False)
            ax.annotate(f"$10^{{{int(np.floor(np.log10(yo)))}}}$", (xo, ycap), xytext=(5, -1), textcoords="offset points", ha="left", va="center",
                        fontsize=5.5, color=MUTED)
        lo, hi = min(lo, yc.min()), max(hi, yc.max())
    if band:
        key = dict(p95="p95_band", p99="p99_band").get(metric)
        b = [np.exp(z["d_mlq"]) if key is None else z[key] for z in D.noise.values()] if metric != "p50" else []
        if b:
            ax.axhspan(1 / max(b), max(b), color="#bdbdbd", alpha=0.35, lw=0, zorder=1)
    ax.axhline(1.0, color=MUTED, lw=0.6, zorder=2)
    if ref_x in pos:
        ax.axvline(pos[ref_x], color="#9a9a9a", lw=0.6, zorder=2)
    ax.set_yscale("log")
    top = max(hi * 1.15, 1.4); bot = min(lo / 1.15, 1 / 1.4)
    ax.set_ylim(bot, top)
    if top / bot > 30:
        ticks = [t for t in (0.01, 0.1, 1, 10, 100, 1000) if bot <= t <= top]
    else:
        ticks = [t for t in (0.5, 0.8, 1, 1.25, 1.5, 2, 3, 5, 10, 20) if bot <= t <= top]
        if len(ticks) > 5:
            ticks = [t for t in ticks if t in (0.5, 1, 2, 5, 10, 20)]
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_xticks(range(len(xs))); ax.set_xticklabels([fmt_x(x, compact) for x in xs]); ax.set_xlim(-0.35, len(xs) - 0.65)
    return len(xs) > 1


SWEEP_ORDER = ("K", "H", "A", "J", "kappa", "tau", "n", "m", "S", "T", "W", "ns", "N", "ks")
METRIC_NAME = dict(p50="median q-error", p95="p95 q-error", p99="p99 q-error", gm="geometric-mean q-error")


SHORT = dict(K="clusters $K$", H="heavy keys $H$", A="atom budget", J="knots $J$", kappa=r"shrinkage $\kappa$", tau=r"gate $\tau$", n="steps $n$",
             m="degree $m$", S="chunk $S$", T="train steps", W="net width", ns="nodes $n_s$", N="knots $N$", ks="key fraction")
PAPER_AXES = ("K", "H", "A", "tau", "n", "m")


def fig_sensitivity(D, out, metric="p95", axes=SWEEP_ORDER, name=None, ncol=5, width=7.2, compact=False):
    """One panel per sweep axis. ``compact``: the single-column paper figure (short titles, two-row legend, no footnote;
    the caption says what the vertical line and the band are)."""
    have = [a for a in axes if any(len(D.sweep(a, d, w)) > 1 for d, w, _ in D.cells)]
    if not have:
        print("[fig] no sweep has two points yet"); return
    nrow = int(np.ceil(len(have) / ncol))
    ph, pad = (1.18, 0.5) if compact else (1.55, 0.55)
    H = ph * nrow + pad
    with plt.rc_context({"font.size": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.labelsize": 7} if compact else {}):
        fig, axs = plt.subplots(nrow, ncol, figsize=(width, H), squeeze=False)
        for i, ax in enumerate(axs.flat):
            if i >= len(have):
                ax.axis("off"); continue
            a = have[i]
            sweep_panel(ax, D, a, metric, compact=compact)
            style(ax, f"{tag(i)} {SHORT[a]}",
                  ylabel=("relative " + metric if metric != "gm" else "GM ratio") if i % ncol == 0 else None)
        wl_legend(fig, D, loc="upper center", ncol=3 if compact else 6, bbox_to_anchor=(0.5, 1.0), fontsize=6 if compact else 6.5)
        if not compact:
            fig.text(0.995, 0.004, f"{METRIC_NAME[metric]} relative to the default (vertical line); grey band: reference retrained on three seeds",
                     ha="right", va="bottom", fontsize=6, color=MUTED)
        fig.subplots_adjust(left=0.125 if compact else 0.07, right=0.99 if compact else 0.995, bottom=(0.2 if compact else 0.42) / H,
                            top=1 - (0.52 if compact else 0.42) / H, wspace=0.5 if compact else 0.36, hspace=0.75 if compact else 0.62)
        save(fig, name or ("ablation_sensitivity" + ("" if metric == "p95" else "_" + metric)), out)


# ---------------------------------------------------------------------------------------------------- dependence
DEP = [("copula_off", "independence (no copula)", "#0072B2", "o"), ("gauss", "Gaussian copula", "#D55E00", "s"),
       ("pooled", "flow copula, not conditioned on the cluster", "#009E73", "^")]


def fig_dependence(D, out):
    """Paired geometric-mean q-error ratio against the flow copula, with its 95 % bootstrap interval."""
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    cells = [c for c in D.cells if D.get("ref", c[0], c[1]) is not None]
    for j, (ax, pre, title) in enumerate(zip(axs, ("act_", ""), ("queries that read a gated pair", "whole workload"))):
        for i, (d, w, name) in enumerate(cells):
            y0 = len(cells) - 1 - i
            for k, (arm, lab, c, m) in enumerate(DEP):
                r = D.get(arm, d, w)
                if r is None or r.get(pre + "d_mlq") is None:
                    continue
                y = y0 + (1 - k) * 0.24
                e = lambda key: float(np.exp(r[pre + key]))
                ax.plot([e("d_mlq_lo"), e("d_mlq_hi")], [y, y], color=c, lw=1.1, zorder=2, solid_capstyle="butt")
                ax.plot(e("d_mlq"), y, marker=m, color=c, ms=MS + 0.4, mec="white", mew=0.5, zorder=3)
        ax.axvline(1.0, color=MUTED, lw=0.7, zorder=1)
        ax.set_xscale("log"); ax.set_ylim(-0.6, len(cells) - 0.4)
        ax.set_yticks(range(len(cells)))
        ax.set_yticklabels([f"{n}\n{D.get('ref', d, w)['n_active']} of {D.get('ref', d, w)['n']} queries" for d, w, n in cells][::-1], linespacing=1.05)
        lo, hi = ax.get_xlim(); ax.set_xlim(min(lo, 0.9) / 1.03, max(hi, 1.25) * 1.05)
        wide = ax.get_xlim()[1] > 2.0
        t = [v for v in ((0.5, 1, 1.5, 2, 3, 5, 10) if wide else (0.8, 0.9, 1, 1.1, 1.25, 1.5, 2)) if ax.get_xlim()[0] <= v <= ax.get_xlim()[1]]
        ax.set_xticks(t); ax.set_xticklabels([f"{v:g}" for v in t])
        style(ax, f"{tag(j)} {title}")
        ax.grid(False, axis="y")
    hs = [Line2D([], [], color=c, marker=m, lw=1.1, ms=MS + 0.4, mew=0, label=lab) for _, lab, c, m in DEP if any(D.get(_, d, w) for d, w, n in cells)]
    fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, fontsize=6.8, bbox_to_anchor=(0.55, 1.0), handlelength=1.8)
    fig.supxlabel("geometric-mean q-error relative to the flow copula, 95 % interval (right of 1 = worse)", fontsize=7.5, x=0.57, y=0.01)
    fig.subplots_adjust(left=0.15, right=0.99, bottom=0.15, top=0.86, wspace=0.08)
    save(fig, "ablation_dependence", out)


# ---------------------------------------------------------------------------------------------------- cost
def fig_cost(D, out):
    panels = [("K", "ms_p50", "latency p50 (ms)", False), ("K", "train_wall_s", "build time (s)", True), ("K", "ckpt_mb", "checkpoint (MB)", True),
              ("H", "ms_p50", "latency p50 (ms)", False), ("H", "train_wall_s", "build time (s)", True), ("H", "ckpt_mb", "checkpoint (MB)", True),
              ("n", "act_ms_p50", "pair-query latency (ms)", False), ("T", "train_wall_s", "build time (s)", True)]
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.5))
    for i, (ax, (axis, key, ylab, per_dataset)) in enumerate(zip(axs.flat, panels)):
        xs = sorted({x for d, w, _ in D.cells for x, _, _ in D.sweep(axis, d, w)})
        pos = {x: k for k, x in enumerate(xs)}
        seen = set()
        for d, w, _ in D.cells:
            if per_dataset and d in seen:                  # one model per dataset: its workloads share build time and size
                continue
            seen.add(d)
            pts = [(x, r) for x, _, r in D.sweep(axis, d, w) if r.get(key) is not None]
            if len(pts) < 2:
                continue
            c, m = WL[f"{d}/{w}"]
            ax.plot([pos[x] for x, _ in pts], [r[key] for _, r in pts], color=c, marker=m, lw=LW, ms=MS, mec="white", mew=0.5, zorder=3)
        if D.J["sweep_default"][axis] in pos:
            ax.axvline(pos[D.J["sweep_default"][axis]], color=MUTED, lw=0.6, zorder=2)
        ax.set_yscale("log")
        if xs:
            ax.set_xticks(range(len(xs))); ax.set_xticklabels([fmt_x(x) for x in xs]); ax.set_xlim(-0.35, len(xs) - 0.65)
        style(ax, f"{tag(i)} {ylab}", xlabel=D.J["sweep_label"][axis])
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    wl_legend(fig, D, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.115, top=0.875, wspace=0.34, hspace=0.72)
    save(fig, "ablation_cost", out)


# ---------------------------------------------------------------------------------------------------- copula-level fit
DS_STYLE = {"tpch_unif": WL["tpch_unif/tree_only"], "tpch_skew": WL["tpch_skew/template"], "stats": WL["stats/ins_heavy"],
            "tpcds": WL["tpcds/evaluated"]}
DS_NAME = {"tpch_unif": "TPC-H-unif", "tpch_skew": "TPC-H-skew", "stats": "STATS-CEB", "tpcds": "TPC-DS"}
# (a)-(b) compare dependence models, (c)-(h) datasets: the models are drawn in ink and grey with their own shapes, so
# no hue of the dataset palette means two things in one figure. (arm, label, face, edge, marker)
MODELS = [("copula_off", "independence", "white", INK, "o"), ("gauss", "Gaussian copula", "#9a9a9a", "#9a9a9a", "s"),
          ("pooled", "flow, cluster-free", "white", INK, "^"), ("ref", "flow (FloCoRE)", INK, INK, "D")]


def fig_copula(D, out):
    """Pair copulas against held-out rows (copula_fit.py): which dependence model fits, and how the flow's fit
    moves with each of its settings. L1 in (c)-(h) is relative to the default setting."""
    C = {(r["arm"], r["dataset"]): r for r in D.J.get("cfit", [])}
    if not C:
        print("[fig] no copula_fit results yet"); return
    dss = [d for d in DS_STYLE if ("ref", d) in C]
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.7))
    for i, (key, ylab) in enumerate((("l1_e3", "$L_1$ to the data ($10^{-3}$)"), ("q_p95", "box q-error, p95"))):
        ax = axs.flat[i]
        for k, d in enumerate(dss):
            for j, (arm, lab, fc, ec, m) in enumerate(MODELS):
                r = C.get((arm, d))
                if r is not None:
                    ax.plot(k + (j - 1.5) * 0.17, r[key], marker=m, mfc=fc, mec=ec, ms=MS + 0.4, mew=0.8, zorder=3, ls="none")
            if key == "l1_e3" and C[("ref", d)].get("l1_floor_e3") == C[("ref", d)].get("l1_floor_e3"):
                ax.hlines(C[("ref", d)]["l1_floor_e3"], k - 0.4, k + 0.4, color=MUTED, lw=0.9, zorder=2)
        ax.set_yscale("log"); ax.set_xticks(range(len(dss))); ax.set_xticklabels([DS_NAME[d] for d in dss], fontsize=6, rotation=20, ha="right",
                                                                                 rotation_mode="anchor")
        ax.set_xlim(-0.6, len(dss) - 0.4)
        style(ax, f"{tag(i)} {ylab}"); ax.grid(False, axis="x")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    for i, axis in enumerate(("n", "m", "S", "T", "W", "ns"), start=2):
        ax = axs.flat[i]
        pts = sorted([(a["x"], n) for n, a in D.arms.items() if a["sweep"] == axis] + [(D.J["sweep_default"][axis], "ref")])
        xs = [x for x, n in pts if any((n, d) in C for d in dss)]
        pos = {x: k for k, x in enumerate(xs)}
        for d in dss:
            c, m = DS_STYLE[d]
            y = [(pos[x], 1.0 if n == "ref" else C[(n, d)].get("l1_ratio")) for x, n in pts if (n, d) in C]
            y = [(a, b) for a, b in y if b is not None]
            if len(y) > 1:
                ax.plot([a for a, _ in y], [b for _, b in y], color=c, marker=m, lw=LW, ms=MS, mec="white", mew=0.5, zorder=3)
        ax.axhline(1.0, color=MUTED, lw=0.6, zorder=2)
        if D.J["sweep_default"][axis] in pos:
            ax.axvline(pos[D.J["sweep_default"][axis]], color="#9a9a9a", lw=0.6, zorder=2)
        ax.set_yscale("log")
        lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, 0.8), max(hi, 1.25))
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0), numticks=12))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        if xs:
            ax.set_xticks(range(len(xs))); ax.set_xticklabels([fmt_x(x) for x in xs]); ax.set_xlim(-0.35, len(xs) - 0.65)
        style(ax, f"{tag(i)} {SHORT[axis]}", ylabel="relative $L_1$" if i == 4 else None)
    h1 = [Line2D([], [], marker=m, mfc=fc, mec=ec, lw=0, ms=MS + 0.4, mew=0.8, label=lab) for _, lab, fc, ec, m in MODELS]
    h1.append(Line2D([], [], color=MUTED, lw=0.9, label="sampling floor"))
    fig.legend(handles=h1, loc="upper left", ncol=3, frameon=False, fontsize=6.3, bbox_to_anchor=(0.03, 1.0), handlelength=1.2, columnspacing=1.0,
               handletextpad=0.3, title="(a)-(b): dependence model", title_fontsize=6.3, alignment="left")
    h2 = [Line2D([], [], color=DS_STYLE[d][0], marker=DS_STYLE[d][1], lw=LW, ms=MS, mew=0, label=DS_NAME[d]) for d in dss]
    fig.legend(handles=h2, loc="upper right", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.995, 1.0), handlelength=1.6, columnspacing=1.0,
               handletextpad=0.3, title="(c)-(h): flow copula, $L_1$ relative to the default setting", title_fontsize=6.3, alignment="right")
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.1, top=0.8, wspace=0.36, hspace=0.62)
    save(fig, "ablation_copula", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(HERE, "results", "ablation.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    ap.add_argument("--metric", default="p95", choices=["p50", "p95", "p99", "gm"])
    ap.add_argument("--only", nargs="+", choices=["components", "sensitivity", "dependence", "cost", "copula", "paper"])
    a = ap.parse_args()
    D = Data(a.data)
    todo = a.only or ["components", "sensitivity", "dependence", "cost", "copula", "paper"]
    if "components" in todo:
        fig_components(D, a.out)
    if "sensitivity" in todo:
        fig_sensitivity(D, a.out, a.metric)
    if "dependence" in todo:
        fig_dependence(D, a.out)
    if "cost" in todo:
        fig_cost(D, a.out)
    if "copula" in todo:
        fig_copula(D, a.out)
    if "paper" in todo:                                     # single-column replacement of the paper's fig:sens
        fig_sensitivity(D, a.out, a.metric, axes=PAPER_AXES, name="sens_v2" + ("" if a.metric == "p95" else "_" + a.metric), ncol=3, width=3.4,
                        compact=True)


if __name__ == "__main__":
    main()
