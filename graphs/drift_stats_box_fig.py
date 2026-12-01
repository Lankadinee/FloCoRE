#!/usr/bin/env python3
"""Combined robustness figure -> figures/drift_stats_box.pdf
(a) data-drift q-error percentile boxes on IMDB, one panel per scenario
    (2x2 grid; open box = stale, filled = adapted), 
(b) STATS-CEB dynamic-workload panels (insert-heavy / update-heavy). Same percentile-box glyph as qerr_box: box = p50..p95
    (inner tick p90), whisker = p99, marker = max where recorded.
Every value is read from graphs/data/drift_stats_box.json; its "source" block says where each came from.
Baselines: transcribed (not rerun). FloCoRE: written by graphs/drift_stats_box_extract.py from run folders
(just fig-drift <drift-refresh run> <streams run>). Copy of the paper repo's (Overleaf)
scripts/drift_stats_box_fig.py, 2026-11-17. Output: graphs/figures/drift_stats_box.pdf (argv[1] overrides).

    .venv/bin/python graphs/drift_stats_box_fig.py
"""
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "font.size": 7})
BLUE, ORANGE = "#4477aa", "#d95f02"

# ---------------------------------------------------------------- data
# Every plotted value is in graphs/data/drift_stats_box.json (its "source" block says where each came from):
# drift[phase][scenario][method] = [p50, p90, p95, p99, max]; stats[stream][method] = [p50, p90, p95, p99].
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data", "drift_stats_box.json")))
ORDER_D, SCEN, DRIFT = D["drift_order"], D["scenarios"], D["drift"]
ORDER_S, STATS = D["stats_order"], D["stats"]
DX, W = 0.19, 0.30  # stale/adapted offset and box width

def box5(ax, xpos, stats, c, filled):
    p50, p90, p95, p99, mx = stats
    face = c if filled else "none"
    alpha = (0.5 if c == ORANGE else 0.34) if filled else 1.0
    ax.add_patch(Rectangle((xpos - W / 2, p50), W, p95 - p50, facecolor=face,
                           alpha=alpha, edgecolor=c, lw=0.9, zorder=2))
    ax.hlines(p90, xpos - W / 2, xpos + W / 2, color=c, lw=0.8, zorder=3)
    ax.hlines(p50, xpos - W / 2, xpos + W / 2, color=c, lw=1.4, zorder=3)
    ax.vlines(xpos, p95, p99, color=c, lw=0.8, zorder=2)
    ax.hlines(p99, xpos - W / 4, xpos + W / 4, color=c, lw=0.8, zorder=2)
    ax.scatter(xpos, mx, s=16 if c == ORANGE else 10,
               marker="*" if c == ORANGE else "D",
               facecolor=c if filled else "white",
               edgecolor="black" if filled else c, linewidth=0.4, zorder=4)


def drift_panel(ax, stale, adapted, title):
    methods = [m for m in ORDER_D if m in stale]
    for i, m in enumerate(methods):
        c = ORANGE if m == "FloCoRE" else BLUE
        box5(ax, i - DX, stale[m], c, filled=False)
        box5(ax, i + DX, adapted[m], c, filled=True)
    style_axis(ax, methods, title)


def stats_panel(ax, data, title):
    methods = [m for m in ORDER_S if m in data]
    w = 0.52
    for i, m in enumerate(methods):
        p50, p90, p95, p99 = data[m]
        ours = m == "FloCoRE"
        c = ORANGE if ours else BLUE
        ax.add_patch(Rectangle((i - w / 2, p50), w, p95 - p50,
                               facecolor=c, alpha=0.45 if ours else 0.28,
                               edgecolor=c, lw=1.1 if ours else 0.8, zorder=2))
        ax.hlines(p90, i - w / 2, i + w / 2, color=c, lw=1.0, zorder=3)
        ax.hlines(p50, i - w / 2, i + w / 2, color=c, lw=1.6, zorder=3)
        ax.vlines(i, p95, p99, color=c, lw=0.9, zorder=2)
        ax.hlines(p99, i - w / 4, i + w / 4, color=c, lw=0.9, zorder=2)
    style_axis(ax, methods, title)


def style_axis(ax, methods, title):
    ax.axhline(1.0, color="grey", lw=0.6, ls=":", zorder=1)
    ax.set_yscale("log")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=5.8)
    for lbl in ax.get_xticklabels():
        if lbl.get_text() == "FloCoRE":
            lbl.set_color(ORANGE); lbl.set_fontweight("bold")
    ax.grid(True, axis="y", which="major", lw=0.3, alpha=0.4)
    ax.set_xlim(-0.7, len(methods) - 0.3)
    ax.set_title(title, fontsize=7.5)


fig = plt.figure(figsize=(7.0, 3.3))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.85],
                      wspace=0.30, hspace=0.75,
                      left=0.055, right=0.995, top=0.90, bottom=0.16)
axd = [[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)]
for ax, scen in zip([axd[0][0], axd[0][1], axd[1][0], axd[1][1]], SCEN):
    drift_panel(ax, DRIFT["Stale"][scen], DRIFT["Adapted"][scen], scen)
axd[0][0].set_ylabel("q-error"); axd[1][0].set_ylabel("q-error")

axs_top = fig.add_subplot(gs[0, 2])
axs_bot = fig.add_subplot(gs[1, 2])
stats_panel(axs_top, STATS["Insert-heavy"], "Insert-heavy")
stats_panel(axs_bot, STATS["Update-heavy"], "Update-heavy")

legend = [Patch(facecolor="none", edgecolor="#555555", label="stale (pre-drift model)"),
          Patch(facecolor="#555555", alpha=0.34, edgecolor="#555555", label="adapted (post-drift model)")]
fig.legend(handles=legend, loc="upper center", ncol=2, frameon=False,
           fontsize=6.8, bbox_to_anchor=(0.40, 1.015))
fig.text(0.015, 0.955, "(a)", fontsize=9, fontweight="bold")
fig.text(0.755, 0.955, "(b)", fontsize=9, fontweight="bold")

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "drift_stats_box.pdf")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, bbox_inches="tight"); fig.savefig(out[:-4] + ".png", dpi=200, bbox_inches="tight")
print("wrote", out)
