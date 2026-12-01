"""Paper figure "Composite-key width, nesting depth and key cardinality" (fig:scalekeys), 2 x 3, from a
nested-keys run's OUT/results/cells.csv (run_cells.py) or any cells.csv of the same layout (--cells).

Row 1 (a)-(c): key width w = 1, 2, 3, 4, 6, 8 (cells w1..w8, 1e5 leaf keys).
Row 2 (d)-(f): width 3, leaf keys 1e3..1e7 (cells k1e3, k1e4, w3, k1e6, k1e7), x = distinct key tuples in the fact (log).
Columns: p95 q-error per query shape; latency (per-query median of 3 passes); total build wall clock (minutes, left
axis) with model size (MB, right axis), point labels = copula nets.

    .venv/bin/python scalability/nested_keys/fig_keys.py --out runs_nested_keys [--labels structure|isolates|short]
    .venv/bin/python scalability/nested_keys/fig_keys.py --cells /datadrive500/FloCoRE/scalability/nested_keys/results/cells.csv --out runs_nested_keys_old
Writes OUT/results/figures/scale_keys.{pdf,png}; --paper DIR also writes DIR/figures/scale_keys.pdf.

Copy of scalability/nested_keys/fig_keys.py (2026-11-16) for editing the paper figure: the only change is that the figure is
written to graphs/figures/ (--fig-dir), not into the run folder; --out / --cells / --size still name the data read.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402

WIDTH_CELLS = ("w1", "w2", "w3", "w4", "w6", "w8")
KEY_CELLS = ("k1e3", "k1e4", "w3", "k1e6", "k1e7")

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
                     "axes.titlesize": 8.5, "legend.fontsize": 7, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
# Okabe-Ito subset (as the paper's scale_fig.py); hue follows the entity, never the rank.
BLUE, GREEN, VERM, PURPLE, GREY = "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#8a8a8a"
LW, MS = 1.4, 3.6

# Legend wording for the three query shapes (pair / chainA / chainB). Pick with --labels.
LABEL_SETS = {
    # names the query structure
    "structure": {"pair": "two-table join (fact, leaf)",
                  "chainA": "full chain, leaf predicate only",
                  "chainB": "full chain, predicate on every level"},
    # names what each line isolates, read top to bottom as increments
    "isolates": {"pair": "key width only (2 tables)",
                 "chainA": "+ nesting depth (lossless joins)",
                 "chainB": "+ one predicate set per level"},
    # compact, matches the shape names of the record (EXP-069)
    "short": {"pair": "pair", "chainA": "chain, lossless", "chainB": "chain, predicated"},
}
SHAPES = [("pair", BLUE, "o", "-", None), ("chainA", GREEN, "s", "--", "white"), ("chainB", VERM, "^", "-", None)]
LEG = dict(frameon=False, handlelength=1.3, fontsize=6.2, borderaxespad=0.15, labelspacing=0.2, handletextpad=0.4)


def load_cells(path):
    last = {}
    for r in csv.DictReader(open(path)):          # append-only csv: the last row of a knob wins
        last[r["knob"]] = r
    return last


def style(ax, title, xlabel=None, ylabel=None, one=False):
    ax.set_title(title, loc="left", pad=3)
    if xlabel: ax.set_xlabel(xlabel, labelpad=1.5)
    if ylabel: ax.set_ylabel(ylabel, labelpad=2)
    ax.grid(alpha=0.25, lw=0.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if one: ax.axhline(1.0, color=GREY, lw=0.7, zorder=0)
    ax.tick_params(length=2.5, pad=2)


def line(ax, x, y, color, marker, label, ls="-", mfc=None, **kw):
    return ax.plot(x, y, color=color, ls=ls, lw=LW, marker=marker, ms=MS, mfc=color if mfc is None else mfc,
                   mew=0.9, label=label, clip_on=False, **kw)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_nested_keys", help="run root; reads OUT/results/cells.csv, writes OUT/results/figures/")
    ap.add_argument("--cells", help="cells.csv to read instead of OUT/results/cells.csv (e.g. the EXP-069 record of the old repo)")
    ap.add_argument("--labels", choices=sorted(LABEL_SETS), default="structure")
    ap.add_argument("--paper", help="paper repo root: also write <paper>/figures/scale_keys.pdf")
    ap.add_argument("--fig-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"),
                    help="where scale_keys.pdf / .png are written (default graphs/figures/)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    cells = load_cells(a.cells or os.path.join(out, "results", "cells.csv"))
    missing = [k for k in set(WIDTH_CELLS + KEY_CELLS) if k not in cells]
    if missing:
        raise SystemExit(f"cells.csv lacks {sorted(missing)}: run run_cells.py for them first")
    labels = LABEL_SETS[a.labels]
    f = lambda r, k: float(r[k])

    fig, ax = plt.subplots(2, 3, figsize=(7.2, 3.3))
    rows = [([cells[k] for k in WIDTH_CELLS], lambda r: int(r["width"]), "a", "key width $w$", False),
            ([cells[k] for k in KEY_CELLS], lambda r: int(r["distinct_key_tuples"]), "d", "distinct key tuples", True)]
    for i, (cs, xof, p0, xlab, logx) in enumerate(rows):
        x = [xof(r) for r in cs]
        q, lat, cost = ax[i]
        for sh, c, m, ls, mfc in SHAPES:
            line(q, x, [f(r, f"{sh}_q_p95") for r in cs], c, m, labels[sh], ls=ls, mfc=mfc)
            line(lat, x, [f(r, f"{sh}_ms_p50") for r in cs], c, m, labels[sh], ls=ls, mfc=mfc)
        q.set_ylim(1.0, 3.0); lat.set_ylim(0, 19)
        style(q, f"({chr(ord(p0))}) p95 q-error", xlab, one=True)
        style(lat, f"({chr(ord(p0) + 1)}) latency (ms)", xlab)

        # total build wall clock (minutes) on the left axis, model size (MB) on the right axis
        size = cost.twinx()
        l_build = line(cost, x, [f(r, "build_wall_s") / 60 for r in cs], BLUE, "o", "build time (min)")
        l_size = line(size, x, [f(r, "model_mb") for r in cs], PURPLE, "D", "model size (MB)", ls="--", mfc="white")
        for xx, r in zip(x, cs):              # the number of copula nets explains every step in both curves
            size.annotate(r["n_nets"], xy=(xx, f(r, "model_mb")), xytext=(0, 4), textcoords="offset points",
                          ha="center", fontsize=6, color=GREY)
        cost.set_ylim(0, 1.5); size.set_ylim(0, 7)
        cost.set_yticks([0, 0.5, 1.0, 1.5]); size.set_yticks([0, 2, 4, 6])
        style(cost, f"({chr(ord(p0) + 2)}) build time, model size", xlab)
        size.spines["top"].set_visible(False); size.spines["left"].set_visible(False)
        size.spines["right"].set_color(PURPLE); size.tick_params(length=2.5, pad=2, colors=PURPLE)
        cost.tick_params(axis="y", colors=BLUE); cost.spines["left"].set_color(BLUE)
        cost.set_ylabel("min", color=BLUE, labelpad=1); size.set_ylabel("MB", color=PURPLE, labelpad=1)
        size.grid(False)
        if i == 0:
            cost.legend(handles=[l_build, l_size], loc="lower right", **LEG)
            size.text(0.03, 0.9, "point label = copula nets", transform=size.transAxes, ha="left", fontsize=6, color=GREY)
        for a_ in (q, lat, cost, size):
            if logx:
                a_.set_xscale("log"); a_.set_xticks([1e3, 1e4, 1e5, 1e6]); a_.set_xlim(6e2, 3e6)
            else:
                a_.set_xticks(x)
    ax[0, 1].legend(loc="upper left", **LEG)
    fig.subplots_adjust(left=0.05, right=0.965, bottom=0.1, top=0.94, wspace=0.3, hspace=0.62)
    fdir = os.path.abspath(a.fig_dir); os.makedirs(fdir, exist_ok=True)
    pdf = os.path.join(fdir, "scale_keys.pdf")
    fig.savefig(pdf); fig.savefig(os.path.join(fdir, "scale_keys.png"), dpi=200)
    plt.close(fig)
    print(f"[fig] wrote {pdf} (+ .png; labels: {a.labels}; cells from {a.cells or os.path.join(out, 'results', 'cells.csv')})")
    if a.paper:
        dst = os.path.join(a.paper, "figures", "scale_keys.pdf"); shutil.copyfile(pdf, dst); print(f"[fig] copied to {dst}")


if __name__ == "__main__":
    main()
