"""One figure per ablation (arms.FIGS), every value read from results/ablation.json (written by analyze.py; this
script reads no run folder).

    .venv/bin/python ablation/fig_single.py --data ablation/results_noshrink/ablation.json --out ablation/figures_noshrink
    .venv/bin/python ablation/fig_single.py ... --only clusters atoms

-> <out>/abl_<name>.pdf (+ .png), <name> in arms.FIGS:

   a sweep axis (clusters, heavy_keys, atoms, knots, euler_steps, bernstein, ot_chunk, train_steps, net_width,
   key_fraction; readout_grid has two axes, one row each):
       top row     accuracy relative to the default: paired geometric-mean q-error ratio with its 95 % bootstrap
                   interval, p95, p99. One line per workload; vertical line = the default; grey band = the reference
                   retrained on three seeds.
       bottom row  what the setting costs (latency, build time, size, resident keys), and for the flow settings the
                   fit of the pair copulas to the rows themselves (copula_fit.py), relative to the default.
   named variants (key_state, knot_levels): the q-error distribution of every variant per workload, the box figure
       of the first study (box p50 to p95, whisker p99, diamond max), with the paired geometric-mean ratio against
       the full model under each variant.

The visual conventions are fig_ablation.py's (one hue and one marker per workload in a fixed order, 8 pt serif).
A workload is drawn in a panel only where it has the default and at least one other point; which datasets an arm
runs on is a rule of the study (arms.py, README.md), not of this script.
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from arms import FIGS  # noqa: E402
from fig_ablation import (ARM, DS_NAME, DS_STYLE, FULL, INK, LW, MS, MUTED, WL, Data, fmt_x, metric_ratio, save, style, tag,  # noqa: E402
                          wl_legend)

RATIO_NAME = dict(gm="GM q-error ratio", p95="p95 q-error, relative", p99="p99 q-error, relative")
# cost keys: (panel title, one line per dataset instead of per workload)
COST = dict(ms_p50=("latency p50 (ms)", False), act_ms_p50=("pair-query latency p50 (ms)", False), ms_p99=("latency p99 (ms)", False),
            train_wall_s=("build time (s)", True), flow_train_s=("flow training (s)", True), ckpt_mb=("checkpoint (MB)", True),
            key_mb=("resident keys (MB)", True), setup_s=("query setup (s)", True), net_mb=("flow nets (MB)", True))
CFIT = dict(l1_ratio="copula $L_1$ to the rows, relative", p95_ratio="copula box q-error p95, relative")
# the same titles where a row has more than three panels
NARROW = dict(gm="GM ratio", p95="p95, relative", p99="p99, relative", l1_ratio="copula $L_1$, rel.", p95_ratio="copula p95, rel.",
              ms_p50="latency (ms)", act_ms_p50="pair lat. (ms)", train_wall_s="build (s)", ckpt_mb="checkpoint (MB)")

ACC = [("ratio", "gm"), ("ratio", "p95"), ("ratio", "p99")]
BUILD_COST = [("cost", "ms_p50"), ("cost", "train_wall_s"), ("cost", "ckpt_mb")]
# figure -> one list of panels per (row, axis). A figure with one axis has two rows on that axis.
LAYOUT = {
    "clusters":     [("K", ACC), ("K", BUILD_COST)],
    "heavy_keys":   [("H", ACC), ("H", [("cost", "ms_p50"), ("cost", "setup_s"), ("cost", "ckpt_mb")])],
    "atoms":        [("A", ACC), ("A", BUILD_COST)],
    "knots":        [("J", ACC), ("J", BUILD_COST)],
    "euler_steps":  [("n", ACC), ("n", [("cfit", "l1_ratio"), ("cost", "act_ms_p50"), ("cost", "ms_p50")])],
    "readout_grid": [("ns", ACC + [("cfit", "l1_ratio"), ("cost", "act_ms_p50")]), ("N", ACC + [("cfit", "l1_ratio"), ("cost", "act_ms_p50")])],
    "bernstein":    [("m", ACC), ("m", [("cfit", "l1_ratio"), ("cost", "act_ms_p50"), ("cost", "train_wall_s")])],
    "ot_chunk":     [("S", ACC), ("S", [("cfit", "l1_ratio"), ("cfit", "p95_ratio"), ("cost", "train_wall_s")])],
    "train_steps":  [("T", ACC), ("T", [("cfit", "l1_ratio"), ("cost", "flow_train_s"), ("cost", "train_wall_s")])],
    "net_width":    [("W", ACC), ("W", [("cfit", "l1_ratio"), ("cost", "act_ms_p50"), ("cost", "train_wall_s")])],
    "key_fraction": [("ks", ACC), ("ks", [("cost", "key_mb"), ("cost", "ms_p50"), ("cost", "setup_s")])],
}
# named variants: (arm, tick label); the reference first
VARIANTS = {
    "key_state":   [("ref", "full\nmodel"), ("K1", "one cluster\n($K{=}1$)"), ("H0", "no heavy\nkeys"), ("K1H0", "no key\nstate")],
    "knot_levels": [("ref", "tail-dense\nlevels"), ("knots_uniform", "uniform\nlevels")],
}
# an arm drawn beside a sweep axis at one of its values, hollow: (axis) -> (arm, x, legend label)
EXTRA = {"A": ("atoms0_cc", 0, "budget 0, an equality read as a unit interval")}
assert set(LAYOUT) | set(VARIANTS) == set(FIGS), "every figure of arms.FIGS needs a layout here"


def positions(D, axis):
    xs = sorted({x for d, w, _ in D.cells for x, _, _ in D.sweep(axis, d, w)})
    return xs, {x: i for i, x in enumerate(xs)}


def xaxis(ax, D, axis, xs, pos):
    ref_x = D.J["sweep_default"][axis]
    if ref_x in pos:
        ax.axvline(pos[ref_x], color="#9a9a9a", lw=0.6, zorder=2)
    if xs:
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([fmt_x(x) for x in xs]); ax.set_xlim(-0.35, len(xs) - 0.65)


def ratio_ticks(ax, lo, hi):
    top = max(hi * 1.15, 1.4); bot = min(lo / 1.15, 1 / 1.4)
    ax.set_ylim(bot, top)
    if top / bot > 30:
        ticks = [t for t in (0.01, 0.1, 1, 10, 100, 1000) if bot <= t <= top]
    else:
        ticks = [t for t in (0.5, 0.8, 1, 1.25, 1.5, 2, 3, 5, 10, 20) if bot <= t <= top]
        if len(ticks) > 5:
            ticks = [t for t in ticks if t in (0.5, 1, 2, 5, 10, 20)]
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])


def ratio_panel(ax, D, axis, metric, ycap=100.0):
    """Accuracy relative to the default on one sweep axis, one line per workload. A ratio above ``ycap`` is drawn at
    the cap as an upward triangle with its order of magnitude (the value is in TABLES.md). The geometric-mean panel
    carries the 95 % bootstrap interval of every point."""
    xs, pos = positions(D, axis)
    lo = hi = 1.0
    for d, w, _ in D.cells:
        pts = D.sweep(axis, d, w); ref = D.get("ref", d, w)
        if len(pts) < 2 or ref is None:
            continue
        c, m = WL[f"{d}/{w}"]
        y = np.array([metric_ratio(r, ref, metric) for _, _, r in pts]); xx = np.array([pos[x] for x, _, _ in pts])
        yc = np.minimum(y, ycap)
        ax.plot(xx, yc, color=c, lw=LW, zorder=3)
        if metric == "gm":
            for xo, (_, n, r) in zip(xx, pts):
                if n != "ref" and r.get("d_mlq_lo") is not None and np.exp(r["d_mlq"]) <= ycap:
                    a, b = float(np.exp(r["d_mlq_lo"])), min(float(np.exp(r["d_mlq_hi"])), ycap)
                    ax.plot([xo, xo], [a, b], color=c, lw=0.7, zorder=3, solid_capstyle="butt")
                    lo, hi = min(lo, a), max(hi, b)
        ax.plot(xx[y <= ycap], yc[y <= ycap], color=c, marker=m, ls="none", ms=MS, mec="white", mew=0.5, zorder=4)
        for xo, yo in zip(xx[y > ycap], y[y > ycap]):
            ax.plot(xo, ycap, color=c, marker="^", ls="none", ms=MS + 0.6, mec="white", mew=0.5, zorder=4, clip_on=False)
            ax.annotate(f"$10^{{{int(np.floor(np.log10(yo)))}}}$", (xo, ycap), xytext=(5, -1), textcoords="offset points", ha="left", va="center",
                        fontsize=5.5, color=MUTED)
        lo, hi = min(lo, yc.min()), max(hi, yc.max())
        if axis in EXTRA:                                   # the same budget read another way: hollow, off the line
            arm, x0, _ = EXTRA[axis]
            r = D.get(arm, d, w)
            if r is not None and x0 in pos:
                v = min(metric_ratio(r, ref, metric), ycap)
                ax.plot(pos[x0] + 0.22, v, marker=m, mfc="white", mec=c, mew=0.9, ms=MS, ls="none", zorder=4)
                lo, hi = min(lo, v), max(hi, v)
    key = dict(p95="p95_band", p99="p99_band").get(metric)
    b = [np.exp(z["d_mlq"]) if key is None else z[key] for z in D.noise.values()]
    if b:
        ax.axhspan(1 / max(b), max(b), color="#bdbdbd", alpha=0.35, lw=0, zorder=1)
    ax.axhline(1.0, color=MUTED, lw=0.6, zorder=2)
    ax.set_yscale("log"); ratio_ticks(ax, lo, hi); xaxis(ax, D, axis, xs, pos)


def cost_panel(ax, D, axis, key):
    """An absolute cost on one sweep axis. Build time, sizes and setup are per model: one line per dataset."""
    xs, pos = positions(D, axis)
    per_dataset = COST[key][1]; seen = set(); drawn = False
    for d, w, _ in D.cells:
        if per_dataset and d in seen:
            continue
        pts = [(x, r) for x, _, r in D.sweep(axis, d, w) if r.get(key) is not None]
        if len(pts) < 2:
            continue
        seen.add(d); drawn = True
        c, m = WL[f"{d}/{w}"]
        ax.plot([pos[x] for x, _ in pts], [r[key] for _, r in pts], color=c, marker=m, lw=LW, ms=MS, mec="white", mew=0.5, zorder=3)
    ax.set_yscale("log"); xaxis(ax, D, axis, xs, pos)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    return drawn


def cfit_panel(ax, D, axis, key):
    """Fit of the pair copulas to the rows themselves (copula_fit.py) relative to the default, one line per dataset."""
    C = {(r["arm"], r["dataset"]): r for r in D.J.get("cfit", [])}
    pts = sorted([(a["x"], n) for n, a in D.arms.items() if a["sweep"] == axis] + [(D.J["sweep_default"][axis], "ref")])
    xs, pos = positions(D, axis)
    lo = hi = 1.0; drawn = False
    for d in DS_STYLE:
        c, m = DS_STYLE[d]
        y = [(pos[x], 1.0 if n == "ref" else C[(n, d)].get(key)) for x, n in pts if (n, d) in C and x in pos]
        y = [(a, b) for a, b in y if b is not None]
        if len(y) > 1:
            ax.plot([a for a, _ in y], [b for _, b in y], color=c, marker=m, lw=LW, ms=MS, mec="white", mew=0.5, zorder=3)
            lo, hi = min(lo, min(b for _, b in y)), max(hi, max(b for _, b in y)); drawn = True
    ax.axhline(1.0, color=MUTED, lw=0.6, zorder=2)
    ax.set_yscale("log"); ratio_ticks(ax, lo, hi); xaxis(ax, D, axis, xs, pos)
    return drawn


def fig_sweep(D, out, name):
    rows = LAYOUT[name]
    if not any(len(D.sweep(axis, d, w)) > 1 for axis, _ in rows for d, w, _ in D.cells):
        print(f"[fig] {name}: no arm of this ablation in the data yet"); return
    ncol = max(len(p) for _, p in rows); nrow = len(rows)
    same_axis = len({axis for axis, _ in rows}) == 1        # one axis: it is named under the bottom row only
    notes = ["Ratios are against the default (vertical line). Bars: 95 % bootstrap interval. Grey band: the reference retrained on three seeds."]
    if any(axis in EXTRA for axis, _ in rows):
        notes.append("Hollow markers: " + next(EXTRA[axis][2] for axis, _ in rows if axis in EXTRA) + ".")
    row_h = 1.42 if same_axis else 1.6
    foot = 0.24 + 0.11 * len(notes)
    H = row_h * nrow + 0.38 + foot
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, H), squeeze=False)
    i = 0
    for ri, (axis, panels) in enumerate(rows):
        for ci in range(ncol):
            ax = axs[ri][ci]
            if ci >= len(panels):
                ax.axis("off"); continue
            kind, key = panels[ci]
            if kind == "ratio":
                ratio_panel(ax, D, axis, key); ok = True; title = RATIO_NAME[key]
            elif kind == "cost":
                ok = cost_panel(ax, D, axis, key); title = COST[key][0]
            else:
                ok = cfit_panel(ax, D, axis, key); title = CFIT[key]
            if ncol > 3:
                title = NARROW.get(key, title)
            style(ax, f"{tag(i)} {title}", xlabel=D.J["sweep_label"][axis] if (ri == nrow - 1 or not same_axis) else None)
            if ncol > 3:
                ax.title.set_fontsize(7.4)
            if not ok:
                ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color=MUTED)
            i += 1
    wl_legend(fig, D, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    for k, t in enumerate(notes):
        fig.text(0.008, (0.03 + 0.11 * (len(notes) - 1 - k)) / H, t, ha="left", va="bottom", fontsize=5.8, color=MUTED)
    fig.subplots_adjust(left=0.065, right=0.995, bottom=(foot + 0.2) / H, top=1 - 0.4 / H, wspace=0.34 if ncol <= 3 else 0.5,
                        hspace=0.42 if same_axis else 0.72)
    save(fig, f"abl_{name}", out)


def fig_variants(D, out, name, ycap=1e5):
    """Named variants beside the full model: q-error distribution per workload (the box figure of the first study)."""
    variants = [(a, lab) for a, lab in VARIANTS[name] if any(D.get(a, d, w) for d, w, _ in D.cells)]
    if len(variants) < 2:
        print(f"[fig] {name}: no arm of this ablation in the data yet"); return
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.2))
    for i, (ax, (d, w, wname)) in enumerate(zip(axs.flat, D.cells)):
        top = 1.0; ticks = []
        for k, (arm, lab) in enumerate(variants):
            r = D.get(arm, d, w)
            if r is None:
                ticks.append(f"{lab}\nnot run"); continue
            c = FULL if arm == "ref" else ARM
            bw = 0.5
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
            else:
                ax.scatter(k, ycap, s=16, marker="^", color=c, edgecolor="white", linewidth=0.4, zorder=4, clip_on=False)
                ax.annotate(f"$10^{{{int(np.floor(np.log10(mx)))}}}$", (k, ycap), xytext=(0, 3.5), textcoords="offset points", ha="center",
                            fontsize=5.5, color=MUTED, annotation_clip=False)
            top = max(top, min(mx, ycap))
            if arm == "ref":
                ticks.append(lab)
            else:                                           # paired geometric-mean ratio against the full model, and the verdict
                mark = {"worse": " $\\blacktriangle$", "better": " $\\blacktriangledown$"}.get(r.get("verdict", ""), "")
                ticks.append(f"{lab}\n$\\times${np.exp(r['d_mlq']):.2f}{mark}")
        ax.set_yscale("log"); ax.set_ylim(0.9, max(10.0, top * (4.0 if top >= ycap else 1.6))); ax.set_xlim(-0.6, len(variants) - 0.4)
        ax.axhline(1.0, color=MUTED, lw=0.6, zorder=1)
        ax.set_xticks(range(len(variants))); ax.set_xticklabels(ticks, fontsize=6, linespacing=1.2)
        style(ax, f"{tag(i)} {wname}", ylabel="q-error" if i % 3 == 0 else None)
        ax.grid(False, axis="x")
    hs = [Rectangle((0, 0), 1, 1, facecolor=FULL, alpha=0.42, edgecolor=FULL, lw=0.9, label="FloCoRE (full)"),
          Rectangle((0, 0), 1, 1, facecolor=ARM, alpha=0.28, edgecolor=ARM, lw=0.9, label="one change"),
          Line2D([], [], color=MUTED, lw=1.6, label="box: p50 to p95 (inner tick p90)"), Line2D([], [], color=MUTED, lw=0.9, label="whisker: p99"),
          Line2D([], [], color=MUTED, lw=0, marker="D", ms=3.2, label="max ($\\blacktriangle$: off scale)")]
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=1.3, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.008, 0.006, "Under each variant: geometric-mean q-error ratio against the full model; $\\blacktriangle$ worse, "
             "$\\blacktriangledown$ better by the verdict rule, unmarked: not distinguishable.", ha="left", va="bottom", fontsize=5.8, color=MUTED)
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.16, top=0.9, wspace=0.2, hspace=0.62)
    save(fig, f"abl_{name}", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=os.path.join(HERE, "results", "ablation.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    ap.add_argument("--only", nargs="+", choices=list(FIGS))
    a = ap.parse_args()
    D = Data(a.data)
    for name in a.only or FIGS:
        (fig_variants if name in VARIANTS else fig_sweep)(D, a.out, name)


if __name__ == "__main__":
    main()
