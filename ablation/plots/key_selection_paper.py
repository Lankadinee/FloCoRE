"""Paper version of key_selection.py: the same three panels, no emphasis colours and no footnote (the caption carries
the explanation). The chosen fraction is a thin dashed line.

    .venv/bin/python ablation/plots/key_selection_paper.py         -> figures_noshrink/key_selection_paper.png
    .venv/bin/python ablation/plots/key_selection_paper.py --pdf   -> also .pdf (vector, for LaTeX)

Data and statistics as key_selection.py (default floor of 1000 rows per sampled cluster, seed 1234, one key sample per
fraction; paired ratio and bootstrap interval of stats.paired).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FIGS, INK, LW, MUTED, WL, load, log_axis, save, style, tag  # noqa: E402
from key_selection import MODEL_CELLS, SELECTED, SETTINGS, ratio  # noqa: E402

LABELS = [l.rstrip("%") for l, _ in SETTINGS]
X = np.arange(len(SETTINGS))
SEL = [l for l, _ in SETTINGS].index(SELECTED)
MS_P = 3.2                                   # marker size for print


def xaxis(ax):
    ax.set_xticks(X); ax.set_xticklabels(LABELS, fontsize=6.5)
    ax.set_xlim(-0.4, len(X) - 0.6)
    ax.axvline(SEL, color="#555555", lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(SEL + 0.12, 0.97, "chosen", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=6.0, color="#555555")


def line(ax, x, y, d, w, **kw):
    c, m = WL[f"{d}/{w}"]
    ax.plot(x, y, color=c, marker=m, lw=LW * 0.9, ms=MS_P, mec="white", mew=0.4, zorder=3, **kw)


def draw_memory(ax, title="resident join keys"):
    for d, w, _ in MODEL_CELLS:
        ref = load("ref", d, w)["key_mb"]
        line(ax, X, [load(a, d, w)["key_mb"] / ref for _, a in SETTINGS], d, w)
    ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    style(ax, title, xlabel="join-key rows stored (%)", ylabel="share of all keys")
    xaxis(ax)


def draw_ratio(ax, title="accuracy vs. all keys"):
    lo_all, hi_all = 1.0, 1.0
    for k, (d, w, _) in enumerate(CELLS):
        c, _ = WL[f"{d}/{w}"]
        dx = (k - (len(CELLS) - 1) / 2) * 0.06
        ys = []
        for i, (_, a) in enumerate(SETTINGS):
            if a == "ref":
                ys.append(1.0); continue
            p = ratio(a, d, w)
            g, lo, hi = np.exp([p["d_mlq"], p["d_mlq_lo"], p["d_mlq_hi"]])
            ax.plot([i + dx] * 2, [lo, hi], color=c, lw=0.6, alpha=0.8, zorder=2, solid_capstyle="butt")
            ys.append(g); lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
        line(ax, X + dx, ys, d, w)
    ax.axhline(1.0, color=MUTED, lw=0.5, zorder=1)
    ax.set_ylim(min(0.98, lo_all - 0.005), max(1.04, hi_all + 0.005))
    style(ax, title, xlabel="join-key rows stored (%)", ylabel="GM q-error ratio")
    xaxis(ax)


def draw_max(ax, title="worst query"):
    hi = 1.0
    for d, w, _ in CELLS:
        ys = [load(a, d, w)["max"] for _, a in SETTINGS]
        line(ax, X, ys, d, w); hi = max(hi, max(ys))
    log_axis(ax, 1.0, hi * 2.5)
    style(ax, title, xlabel="join-key rows stored (%)", ylabel="max q-error")
    xaxis(ax)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25))
    for i, (ax, f, t) in enumerate(zip(axs, (draw_memory, draw_ratio, draw_max),
                                       ("resident join keys", "accuracy vs. all keys", "worst query"))):
        f(ax, f"{tag(i)} {t}")
        ax.title.set_fontsize(8)
    hs = [Line2D([], [], color=WL[f"{d}/{w}"][0], marker=WL[f"{d}/{w}"][1], lw=LW * 0.9, ms=MS_P, mew=0, label=n) for d, w, n in CELLS]
    fig.legend(handles=hs, loc="upper center", ncol=len(CELLS), frameon=False, fontsize=6.6, handlelength=1.6,
               columnspacing=1.1, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.2, top=0.78, wspace=0.36)
    save(fig, "key_selection_paper", FIGS)


if __name__ == "__main__":
    main()
