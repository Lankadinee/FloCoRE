"""OT chunk size S: is the chosen S = 8 the right one? Built only from recorded results (copula_fit.py outputs,
results_noshrink/ablation.json, build records). Paper style, same look as readout_convergence.py.

    .venv/bin/python ablation/plots/ot_chunk_evidence.py         -> figures_noshrink/ot_chunk_evidence.png  (--pdf)

S is a training setting (the minibatch size of the optimal-transport pairing; S = 1 pairs at random, i.e. no OT), so
every S is a separately trained model (seed 1234) and differences include retraining noise. Panels:
    (a) copula error against the held-out rows: row-weighted L1 to the empirical copula / its sampling floor (copula_fit.py),
        the four datasets it scores (JOB-light has no copula pairs to score);
    (b) end-to-end accuracy: paired geometric-mean q-error ratio against S = 8 with its 95 % bootstrap interval
        (ablation.json, stats.paired), six workloads;
    (c) build cost: build wall clock relative to S = 8, five datasets (re-measured timings where the first run
        overlapped another GPU job; others from the original runs, 2026-11-21/22).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ABL, CELLS, COST_RUNS, FIGS, LW, MUTED, RUNS, WL, save, style, tag  # noqa: E402
from fig_ablation import DS_NAME, DS_STYLE  # noqa: E402

LEVELS = [(1, "S1"), (2, "S2"), (8, "ref"), (32, "S32")]
CHOSEN = 8
CFIT_DS = ["tpch_unif", "tpch_skew", "stats", "tpcds"]
BUILD_DS = ["tpch_unif", "tpch_skew", "stats", "imdb", "tpcds"]
DS_STYLE = dict(DS_STYLE, imdb=WL["imdb/job_light"])
DS_NAME = dict(DS_NAME, imdb="JOB-light")
MS_P = 3.4
ROWS = {(r["arm"], r["dataset"], r["workload"]): r for r in json.load(open(os.path.join(ABL, "results_noshrink", "ablation.json")))["rows"]
        if r["series"] == "" and r["seed"] == 1234}


def l1_over_floor(arm, d):
    P = json.load(open(os.path.join(RUNS, arm, "copula_fit", f"{d}_s1234.json")))["pairs"]
    w = np.array([p["rows"] for p in P], float)
    return float(np.average([p["l1_e3"] for p in P], weights=w) / np.average([p["l1_floor_e3"] for p in P], weights=w))


def build_s(arm, d):
    """Build wall clock: the re-measured record when there is one (a real file, not a link), else the original."""
    q = os.path.join(COST_RUNS, arm, "models", f"{d}_s1234.train.json")
    p = q if os.path.isfile(q) and not os.path.islink(q) else os.path.join(RUNS, arm, "models", f"{d}_s1234.train.json")
    return json.load(open(p))["train_wall_s"]


def xaxis(ax, label_y=0.97):
    xs = [x for x, _ in LEVELS]
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs]); ax.minorticks_off()
    ax.set_xlim(xs[0] / 1.5, xs[-1] * 1.5)
    ax.axvline(CHOSEN, color="#555555", lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(CHOSEN * 1.06, label_y, "chosen", transform=ax.get_xaxis_transform(), ha="left", va="top" if label_y > 0.5 else "bottom",
            fontsize=6.0, color="#555555")
    ax.set_xlabel("OT chunk size $S$", labelpad=1.5)


def plot(ax, xs, ys, c, m, dx=0.0):
    ax.plot(np.array(xs) * 2 ** dx, ys, color=c, marker=m, lw=LW * 0.9, ms=MS_P, mec="white", mew=0.4, zorder=3)


def draw_fit(ax, title="copula error vs. rows"):
    for d in CFIT_DS:
        plot(ax, [x for x, _ in LEVELS], [l1_over_floor(a, d) for _, a in LEVELS], *DS_STYLE[d])
    ax.axhline(1.0, color=MUTED, lw=0.6, zorder=1)
    ax.text(0.02, 0.985, "sampling floor", transform=ax.get_yaxis_transform(), ha="left", va="top", fontsize=5.8, color=MUTED)
    ax.set_ylim(0.4, max(2.1, ax.get_ylim()[1]))
    style(ax, title, ylabel="L1 / sampling floor")
    xaxis(ax)


def draw_ratio(ax, title="accuracy vs. $S{=}8$"):
    for k, (d, w, _) in enumerate(CELLS):
        c, m = WL[f"{d}/{w}"]; dx = (k - (len(CELLS) - 1) / 2) * 0.05
        ys = []
        for x, a in LEVELS:
            if a == "ref":
                ys.append(1.0); continue
            r = ROWS[(a, d, w)]
            g, lo, hi = np.exp([r["d_mlq"], r["d_mlq_lo"], r["d_mlq_hi"]])
            ax.plot([x * 2 ** dx] * 2, [lo, hi], color=c, lw=0.6, alpha=0.8, zorder=2, solid_capstyle="butt")
            ys.append(g)
        plot(ax, [x for x, _ in LEVELS], ys, c, m, dx)
    ax.axhline(1.0, color=MUTED, lw=0.6, zorder=1)
    style(ax, title, ylabel="GM q-error ratio")
    xaxis(ax)


def draw_build(ax, title="build time vs. $S{=}8$"):
    for d in BUILD_DS:
        ref = build_s("ref", d)
        plot(ax, [x for x, _ in LEVELS], [build_s(a, d) / ref for _, a in LEVELS], *DS_STYLE[d])
    ax.axhline(1.0, color=MUTED, lw=0.6, zorder=1)
    ax.set_ylim(0.8, max(1.7, ax.get_ylim()[1]))
    style(ax, title, ylabel="build wall clock, relative")
    xaxis(ax)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35))
    for i, (f, t) in enumerate(((draw_fit, "copula error vs. rows"), (draw_ratio, "accuracy vs. $S{=}8$"),
                                (draw_build, "build time vs. $S{=}8$"))):
        f(axs[i], f"{tag(i)} {t}"); axs[i].title.set_fontsize(8)
    hs = [Line2D([], [], color=WL[f"{d}/{w}"][0], marker=WL[f"{d}/{w}"][1], lw=LW * 0.9, ms=MS_P, mew=0, label=n) for d, w, n in CELLS]
    fig.legend(handles=hs, loc="upper center", ncol=len(hs), frameon=False, fontsize=6.6, handlelength=1.6, columnspacing=1.1,
               handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.19, top=0.76, wspace=0.4)
    save(fig, "ot_chunk_evidence", FIGS)


if __name__ == "__main__":
    main()
