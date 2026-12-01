"""Scalability figure, 4 x 4: one row per experiment, every value read from graphs/data/scale_all.json
(written by graphs/scale_all_extract.py from the run folders; this script reads no run folder).

Row 1 (a)-(d) join depth and fan-out, x = joined tables: synthetic chain (p95 q-error, latency), TPC-DS star (same).
Row 2 (e)-(h) key width, x = w:                           p95 q-error and latency per query shape; build time and model size
                                                           of the two models behind them (every table / the two joined tables).
Row 3 (i)-(l) distinct keys, x = distinct key tuples:     same four panels for the single composite-key join alone; its two
                                                           tables are the only ones built, so (k), (l) are that join's model.
Row 4 (m)-(p) database size, x = TPC-H scale factor (GB):     p99 q-error, GPU latency, build time, memory and size.

    .venv/bin/python graphs/scale_all_extract.py      # refresh the JSON from the runs
    .venv/bin/python graphs/scale_all_fig.py          # -> graphs/figures/scale_all.{pdf,png}
"""
import argparse, json, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8.5,
                     "legend.fontsize": 7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
# Okabe-Ito subset; hue follows the entity, never the rank.
BLUE, GREEN, VERM, PURPLE, GREY = "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#8a8a8a"
AMBER = "#E69F00"      # build time, in every row
LW, MS = 1.4, 3.6
LEG = dict(frameon=False, handlelength=1.3, fontsize=6.2, borderaxespad=0.15, labelspacing=0.2, handletextpad=0.4)
VARIANTS = [("A", BLUE, "o", "-", None, "depth only"), ("B2", VERM, "^", "-", None, "predicates on added tables")]
SHAPES = [("pair", BLUE, "o", "-", None, "single composite-key join"),
          ("chainA", GREEN, "s", "--", "white", "full nested chain"),
          ("chainB", VERM, "^", "-", None, "full nested chain + predicates")]


def style(ax, title, xlabel, one=False):
    ax.set_title(title, loc="left", pad=3); ax.set_xlabel(xlabel, labelpad=1.5)
    ax.grid(alpha=0.25, lw=0.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if one: ax.axhline(1.0, color=GREY, lw=0.7, zorder=0)
    ax.tick_params(length=2.5, pad=2)


def line(ax, x, y, color, marker, label, ls="-", mfc=None, ms=MS):
    return ax.plot(x, y, color=color, ls=ls, lw=LW, marker=marker, ms=ms, mfc=color if mfc is None else mfc, mew=0.9, label=label)[0]


def tag(i):
    return f"({chr(ord('a') + i)})"


def row_joins(ax, J, i0):
    for j, (ds, name) in enumerate((("synthetic", "synthetic chain"), ("tpcds", "TPC-DS star"))):
        q, lat = ax[2 * j], ax[2 * j + 1]
        for v, c, m, ls, mfc, lab in VARIANTS:
            pts = J[ds][v]; x = [p["n_tables"] for p in pts]
            line(q, x, [p["q_p95"] for p in pts], c, m, lab, ls, mfc, ms=2.6)
            line(lat, x, [p["ms_mean"] for p in pts], c, m, lab, ls, mfc, ms=2.6)
        style(q, f"{tag(i0 + 2 * j)} p95 q-error", f"tables, {name}", one=True)
        style(lat, f"{tag(i0 + 2 * j + 1)} latency (ms)", f"tables, {name}")
        q.set_ylim(0.98, max(1.3, q.get_ylim()[1])); lat.set_ylim(0, None)
        for a_ in (q, lat):
            a_.set_xticks([2, 5, 10, 15, 20] if ds == "synthetic" else [2, 4, 6, 8, 10])
    ax[1].legend(loc="upper left", **LEG)


def row_keys(ax, cells, xof, xlab, logx, i0, legend, shapes=SHAPES):
    x = [xof(c) for c in cells]
    for sh, c, m, ls, mfc, lab in shapes:
        line(ax[0], x, [r[sh]["q_p95"] for r in cells], c, m, lab, ls, mfc)
        line(ax[1], x, [r[sh]["ms_p50"] for r in cells], c, m, lab, ls, mfc)
    # One model per x serves every query shape, so build time and size are per model, not per line of the first two panels:
    # solid = every table built (the chain queries need it), dashed with open markers = only the two tables of the single join.
    PAIR = dict(ls="--", mfc="white")
    if "pair_build" in cells[0]:                       # both builds were run
        line(ax[2], x, [r["build_wall_s"] / 60 for r in cells], AMBER, "o", "all tables (chains)")
        line(ax[2], x, [r["pair_build"]["build_wall_s"] / 60 for r in cells], AMBER, "o", "two tables (single join)", **PAIR)
        line(ax[3], x, [r["model_mb"] for r in cells], PURPLE, "D", "all tables (chains)")
        line(ax[3], x, [r["pair_build"]["model_mb"] for r in cells], PURPLE, "D", "two tables (single join)", **PAIR)
        notes = [(r, r, 4) for r in cells] + [(r, r["pair_build"], -9) for r in cells if r["model_mb"] - r["pair_build"]["model_mb"] > 0.5]
    else:                                              # the cells themselves are two-table builds
        line(ax[2], x, [r["build_wall_s"] / 60 for r in cells], AMBER, "o", "two tables (single join)", **PAIR)
        line(ax[3], x, [r["model_mb"] for r in cells], PURPLE, "D", "two tables (single join)", **PAIR)
        notes = [(r, r, 4) for r in cells]
    for r, b, dy in notes:
        xx = xof(r)           # the number of copula nets explains every step in build time and size
        ax[3].annotate(b["n_nets"], xy=(xx, b["model_mb"]), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=6, color=GREY)
    ax[2].legend(loc="lower right", **LEG); ax[3].legend(loc="lower right", bbox_to_anchor=(1.0, 0.11 if legend else 0.0), **LEG)
    ax[0].set_ylim(1.0, 3.0); ax[1].set_ylim(0, 19); ax[2].set_ylim(0, 1.5); ax[3].set_ylim(0, 18)
    style(ax[0], f"{tag(i0)} p95 q-error", xlab, one=True); style(ax[1], f"{tag(i0 + 1)} latency (ms)", xlab)
    style(ax[2], f"{tag(i0 + 2)} build time (min)", xlab); style(ax[3], f"{tag(i0 + 3)} model size (MB)", xlab)
    for a_ in ax:
        if logx:
            a_.set_xscale("log"); a_.set_xticks([1e3, 1e4, 1e5, 1e6]); a_.set_xlim(6e2, 1.7e6); a_.minorticks_off()
        else:
            a_.set_xticks(x)
    ax[1].legend(loc="upper left", **LEG)
    if legend:
        ax[3].text(0.97, 0.06, "point label = copula nets", transform=ax[3].transAxes, ha="right", fontsize=6, color=GREY)


def row_size(ax, S, i0):
    xlab = "database size (GB)"            # the TPC-H scale factor = nominal raw data size in GB
    M = lambda r: r["sf"]
    x = [M(r) for r in S]
    line(ax[0], x, [r["tree"]["q_p99"] for r in S], VERM, "^", "p99")
    ax[0].set_ylim(0.95, 1.75); style(ax[0], f"{tag(i0)} p99 q-error", xlab, one=True)
    ref = np.array([x[0], x[-1]])
    for k, c, m, lab in (("gpu_ms_mean", BLUE, "o", "GPU engine"),):
        rr = [r for r in S if k in r["tree"]]                # an engine that ran out of memory at an arm has no point there
        if rr:
            line(ax[1], [M(r) for r in rr], [r["tree"][k] for r in rr], c, m, lab)
            ax[1].plot(ref, rr[0]["tree"][k] * ref / M(rr[0]), color=GREY, lw=0.7, ls=":", zorder=0)
    ax[1].set_yscale("log"); ax[1].set_ylim(0.3, 100); ax[1].set_yticks([1, 10, 100]); ax[1].set_yticklabels(["1", "10", "100"])
    style(ax[1], f"{tag(i0 + 1)} latency per query (ms)", xlab)
    ax[1].legend(loc="upper left", **LEG)
    ax[1].text(0.97, 0.04, "dotted: linear in rows", transform=ax[1].transAxes, ha="right", fontsize=6, color=GREY)
    line(ax[2], x, [r["build_wall_s"] / 60 for r in S], AMBER, "o", "total build")
    ax[2].set_yscale("log"); ax[2].set_ylim(1, 60); ax[2].set_yticks([1, 3, 10, 30]); ax[2].set_yticklabels(["1", "3", "10", "30"])
    style(ax[2], f"{tag(i0 + 2)} build time (min)", xlab)
    line(ax[3], x, [r["build_peak_rss_gb"] for r in S], BLUE, "o", "build peak RAM")
    gb = [r for r in S if "bench_gpu_mb_tree" in r]
    line(ax[3], [M(r) for r in gb], [r["bench_gpu_mb_tree"] / 1024 for r in gb], PURPLE, "D", "GPU peak at inference")
    line(ax[3], x, [r["ckpt_mb"] / 1024 for r in S], VERM, "^", "checkpoint file")
    ax[3].set_yscale("log"); ax[3].set_ylim(0.005, 3000); ax[3].set_yticks([0.01, 0.1, 1, 10, 100]); ax[3].set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    style(ax[3], f"{tag(i0 + 3)} memory, size (GB)", xlab)
    ax[3].legend(loc="upper left", **LEG)
    for a_ in ax:
        a_.set_xscale("log"); a_.set_xticks([1, 3, 10, 30]); a_.set_xticklabels(["1", "3", "10", "30"]); a_.set_xlim(0.75, 40); a_.minorticks_off()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "scale_all.json"))
    ap.add_argument("--fig-dir", default=os.path.join(HERE, "figures")); ap.add_argument("--name", default="scale_all")
    a = ap.parse_args()
    D = json.load(open(a.data))
    fig, ax = plt.subplots(4, 4, figsize=(7.2, 7.0))
    row_joins(ax[0], D["joins"], 0)
    row_keys(ax[1], D["keys"]["width"], lambda r: r["width"], "key width $w$", False, 4, True)
    row_keys(ax[2], D["keys"]["distinct"], lambda r: r["distinct_key_tuples"], "distinct key tuples", True, 8, False,
             shapes=SHAPES[:1])      # the single join only: its fixed predicates leave the key count as the one thing that
    #                                  changes. In every cell the fact table references every key of the joined table.
    row_size(ax[3], D["size"], 12)
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.05, top=0.97, wspace=0.3, hspace=0.6)
    os.makedirs(a.fig_dir, exist_ok=True)
    pdf = os.path.join(a.fig_dir, a.name + ".pdf")
    fig.savefig(pdf); fig.savefig(pdf[:-4] + ".png", dpi=200); plt.close(fig)
    print(f"[fig] wrote {pdf} (+ .png) from {a.data}: {D.get('note')}")


if __name__ == "__main__":
    main()
