"""All ablations in one figure for the paper: a 4 x 4 grid of panels taken from the per-ablation scripts, from recorded
results only (no run).

    .venv/bin/python ablation/plots/ablation_overview.py         -> figures_noshrink/ablation_overview.png   (--pdf)

Panels (script that draws it, what it shows):
    clusters.py        K: p95 q-error; mean inference latency           (five workloads, TPC-H-skew corr. left out)
    heavy_keys.py      H: p95 q-error; mean inference latency           (same)
    knots.py           J: p99 q-error
    bernstein.py       m: p99 q-error
    train_steps.py     training steps: p99 q-error
    ot_chunk_evidence  S: GM q-error ratio against S = 8 (95 % bootstrap interval)
    net_width.py       width: p99 q-error; checkpoint size (the whole model, join keys included)
    readout_convergence  n_s and N: copula L1 / sampling floor; pair-query latency
    key_selection_paper  stored key fraction: share of all keys; GM q-error ratio against all keys
Every chosen value is a thin dashed line; for the key fraction it is the 50 % the paper's results use (KEYS_USED).
Seed 1234 for every changed setting.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bernstein  # noqa: E402
import clusters  # noqa: E402
import heavy_keys  # noqa: E402
import key_selection_paper as keys  # noqa: E402
import knots  # noqa: E402
import net_width  # noqa: E402
import ot_chunk_evidence as ot  # noqa: E402
import readout_convergence as ro  # noqa: E402
import train_steps  # noqa: E402
from common import CELLS, FIGS, LW, WL, draw_settings, save, tag  # noqa: E402


def p99(mod, default):
    """The module's sweep, p99 q-error over all queries."""
    return lambda ax, t: draw_settings(ax, mod.SETTINGS, key="p99", default=default, title=t, xlabel=mod.XLABEL, cells=CELLS,
                                       ylabel="p99 q-error (log)")


PANELS = [  # (title, draw(ax, title)); the x axis names the knob, the title what is measured
    ("$K$: p95 q-error", lambda ax, t: clusters.draw_p95(ax, t)),
    ("$K$: latency", lambda ax, t: clusters.draw_latency(ax, t)),
    ("$H$: p95 q-error", lambda ax, t: heavy_keys.draw_p95(ax, t)),
    ("$H$: latency", lambda ax, t: heavy_keys.draw_latency(ax, t)),
    ("knots: p99 q-error", p99(knots, "64")),
    ("$m$: p99 q-error", p99(bernstein, "24")),
    ("steps: p99 q-error", p99(train_steps, "40k")),
    ("$S$: accuracy", lambda ax, t: ot.draw_ratio(ax, t)),
    ("width: p99 q-error", p99(net_width, "256")),
    ("width: model size", lambda ax, t: draw_settings(ax, net_width.SETTINGS, key="ckpt_mb", default="256", title=t,
                                                       xlabel=net_width.XLABEL, cells=net_width.MODEL_CELLS, ylabel="checkpoint (MB)")),
    ("$n_s$: copula error", lambda ax, t: ro.draw_fit(ax, "ns", t)),
    ("$n_s$: pair latency", lambda ax, t: ro.draw_cost(ax, "ns", t)),
    ("$N$: copula error", lambda ax, t: ro.draw_fit(ax, "N", t)),
    ("$N$: pair latency", lambda ax, t: ro.draw_cost(ax, "N", t)),
    ("keys: share stored", lambda ax, t: keys.draw_memory(ax, t)),
    ("keys: accuracy", lambda ax, t: keys.draw_ratio(ax, t)),
]


def unify(ax):
    """One look for every panel: the chosen / default value as a thin dashed line, no in-panel 'chosen' labels,
    print-sized fonts."""
    for l in ax.get_lines():
        if l.get_transform() is not ax.transData and list(l.get_ydata()) == [0, 1]:      # axvline
            l.set_color("#555555"); l.set_linewidth(0.7); l.set_linestyle((0, (3, 2))); l.set_zorder(1)
    for t in list(ax.texts):
        if t.get_text() == "chosen":
            t.remove()
        elif t.get_text() == "sampling floor":
            t.set_fontsize(5.2)
    ax.title.set_fontsize(7.2)
    ax.xaxis.label.set_fontsize(6.4); ax.yaxis.label.set_fontsize(6.4)
    ax.tick_params(labelsize=5.6, length=2)
    for line in ax.get_lines():
        if line.get_marker() not in (None, "None", "", " ") and line.get_markersize() > 3.2:
            line.set_markersize(3.0)


# the key fraction the paper's results use (Section 6.2: 50 %); key_selection.py marks the smallest safe one (25 %)
KEYS_USED = "50%"


def main():
    keys.SEL = [l for l, _ in keys.SETTINGS].index(KEYS_USED)
    fig, axs = plt.subplots(4, 4, figsize=(7.1, 7.9))
    for i, (ax, (title, draw)) in enumerate(zip(axs.flat, PANELS)):
        draw(ax, f"{tag(i)} {title}")
        unify(ax)
    hs = [Line2D([], [], color=WL[f"{d}/{w}"][0], marker=WL[f"{d}/{w}"][1], lw=LW * 0.9, ms=3.2, mew=0, label=n) for d, w, n in CELLS]
    hs.append(Line2D([], [], color="#555555", lw=0.7, ls=(0, (3, 2)), label="chosen value"))
    fig.legend(handles=hs, loc="upper center", ncol=len(hs), frameon=False, fontsize=6.4, handlelength=1.6, columnspacing=0.9,
               handletextpad=0.35, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.05, top=0.955, wspace=0.52, hspace=0.55)
    save(fig, "ablation_overview", FIGS)


if __name__ == "__main__":
    main()
