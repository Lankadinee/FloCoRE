"""Q-error percentile boxplots for the four benchmarks, compact single-column
figure (1 column x 4 rows). All numbers transcribed from Notion PhD/RQ2/Q-Error
(fetched 2026-07-07). No raw per-query errors are recorded there, so boxes are
drawn from the five recorded statistics: box = p50..p95 (inner tick p90),
whisker = p99, marker = max.

Methods use the original two-tone scheme (blue for baselines, orange for
FloCoRE). Each panel is packed tightly with only the methods it reports (no
placeholder gaps for missing methods), and long method names are replaced on
the x-axis by a two-letter code, decoded once via a text legend above the
panels instead of per-panel rotated full names.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8})

ORDER = ["MSCN", "PRICE (pre)", "PRICE (ft)", "NeuroCard", "UAE",
         "DeepDB", "QSPN", "FactorJoin", "DistJoin", "ASM", "CoLSE", "FloCoRE"]

ABBR = {
    "MSCN":        "MS",
    "PRICE (pre)": "PP",
    "PRICE (ft)":  "PF",
    "NeuroCard":   "NC",
    "UAE":         "UA",
    "DeepDB":      "DD",
    "QSPN":        "QS",
    "FactorJoin":  "FJ",
    "DistJoin":    "DJ",
    "ASM":         "AS",
    "CoLSE":       "CL",
    "FloCoRE":     "FC",
}

# method: (p50, p90, p95, p99, max)
DATA = {
    "IMDB (JOB-light)": {
        "MSCN":        (3.24, 19.05, 70.51, 315.28, 937.23),
        "PRICE (pre)": (1.78, 8.40, 15.45, 70.89, 235.15),
        "PRICE (ft)":  (1.61, 6.77, 10.26, 45.10, 97.65),
        "NeuroCard":   (2.06, 4.79, 6.50, 56.99, 90.66),
        "UAE":         (1.25, 2.70, 6.02, 12.95, 16.67),
        "DeepDB":      (1.45, 2.95, 7.28, 34.01, 72.44),
        "QSPN":        (1.41, 3.67, 6.44, 11.45, 38.94),
        "FactorJoin":  (11.44, 219.34, 588.46, 2314.26, 4423.83),
        # DistJoin: run of 2026-09-14 on the same 766-query workload, seed 42, recomputed from the per-query file
        # /datadrive500/JCE/DistJoin/result/DistJoin/jce_imdb_seed42/jce_imdb_seed42_jce_imdb766_=.csv.
        # IMDB only: the released estimator composes joins over one shared key per table (JCE/DistJoin/results.md).
        "DistJoin":    (1.226, 2.493, 3.209, 6.857, 10.182),
        "ASM":         (5.31, 45.0, 89.5, 214.7, 289.33),
        # CoLSE: measured 2026-07-17 on the same 766-query workload
        # (/datadrive500/CoLSE-baseline/results/colse_imdb_766_qerrors.csv),
        # released 7-bin join extension, est/true floored at 1.
        "CoLSE":       (1.54, 6.25, 30.7, 359.0, 370041.0),
        # FloCoRE: runs_keysample_2/bench/imdb_s1234__job_light.json (key sample 0.5, seed 1234, n=766)
        "FloCoRE":     (1.032, 1.357, 1.589, 4.299, 33.000),
    },
    "TPC-H-unif": {
        "MSCN":        (1.31, 3.50, 1422, 2361, 2361),
        "PRICE (pre)": (1.19, 2.21, 3.08, 45.81, 70.27),
        "PRICE (ft)":  (1.10, 1.80, 2.70, 27.10, 97.53),
        "DeepDB":      (1.01, 1.04, 1.07, 1.23, 10.29),
        "QSPN":        (1.0, 16.71, 37.60, 255.63, 545.41),
        "FactorJoin":  (1.39, 3497, 9134, 73118, 76731),
        "ASM":         (1.03, 1.28, 1.94, 11.80, 55.58),
        # FloCoRE: runs_keysample_2/bench/tpch_unif_s1234__tree_only.json (key sample 0.5, seed 1234, n=323)
        "FloCoRE":     (1.002, 1.116, 1.218, 1.586, 2.176),
    },
    "TPC-H-skew": {
        "MSCN":        (1.57, 5.31, 10.05, 48.11, 4231),
        "PRICE (pre)": (1.95, 17.77, 71.87, 553.48, 3136.89),
        "PRICE (ft)":  (1.58, 11.77, 19.50, 63.18, 3412),
        "NeuroCard":   (1.17, 25.88, 73.38, 193.45, 7603),
        "UAE":         (1.28, 2.40, 6.02, 44.42, 702.0),
        "DeepDB":      (1.06, 14.15, 224.0, 224.0, 224.0),
        "QSPN":        (5.16, 359.65, 964.39, 9173, 73269),
        "FactorJoin":  (24.08, 5581, 33958, 607014, 735442),
        "ASM":         (1.17, 6.86, 17.02, 215.90, 4646.15),
        # FloCoRE: runs_keysample_2/bench/tpch_skew_s1234__template.json (key sample 0.5, seed 1234, n=393)
        "FloCoRE":     (1.014, 4.932, 7.032, 15.799, 103.284),
    },
    "TPC-DS": {
        "MSCN":        (1.92, 155.41, 3609, 5.69e10, 4.99e11),
        "PRICE (pre)": (2.48, 27.34, 63.92, 334.65, 206263),
        "PRICE (ft)":  (1.96, 20.55, 31.36, 151.4, 1084),
        "DeepDB":      (1.31, 296299, 3.91e11, 1.12e21, 1.34e22),
        "FactorJoin":  (1.66, 29.61, 137.76, 4537, 1.62e7),
        "ASM":         (1.41, 12.99, 53.71, 1408, 44500),
        # FloCoRE: runs_keysample_2/bench/tpcds_s1234__evaluated.json (key sample 0.5, seed 1234, n=389)
        "FloCoRE":     (1.020, 1.187, 1.446, 3.140, 5.171),
    },
}

BLUE, ORANGE = "#4477aa", "#d95f02"

def panel(ax, data, title):
    methods = [m for m in ORDER if m in data]
    for i, m in enumerate(methods):
        p50, p90, p95, p99, mx = data[m]
        ours = m == "FloCoRE"
        c = ORANGE if ours else BLUE
        w = 0.52
        # box: p50..p95
        ax.add_patch(Rectangle((i - w / 2, p50), w, p95 - p50,
                               facecolor=c, alpha=0.45 if ours else 0.28,
                               edgecolor=c, lw=1.1 if ours else 0.8, zorder=2))
        # inner tick at p90, bottom edge = median
        ax.hlines(p90, i - w / 2, i + w / 2, color=c, lw=1.0, zorder=3)
        ax.hlines(p50, i - w / 2, i + w / 2, color=c, lw=1.6, zorder=3)
        # upper whisker to p99 with cap
        ax.vlines(i, p95, p99, color=c, lw=0.9, zorder=2)
        ax.hlines(p99, i - w / 4, i + w / 4, color=c, lw=0.9, zorder=2)
        # max marker
        ax.scatter(i, mx, s=26 if ours else 14, marker="*" if ours else "D",
                   color=c, edgecolor="black", linewidth=0.4, zorder=4)
    ax.axhline(1.0, color="grey", lw=0.6, ls=":", zorder=1)
    ax.set_yscale("log")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([ABBR[m] for m in methods], rotation=0, fontsize=6.5)
    for lbl, m in zip(ax.get_xticklabels(), methods):
        if m == "FloCoRE":
            lbl.set_color(ORANGE)
            lbl.set_fontweight("bold")
    ax.set_title(title, fontsize=7.5, loc="left", pad=2)
    ax.grid(True, axis="y", which="major", lw=0.3, alpha=0.4)
    ax.set_xlim(-0.7, len(methods) - 0.3)
    ax.set_ylabel("q-error", fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.tick_params(axis="x", pad=1, length=1.5)

fig, axs = plt.subplots(4, 1, figsize=(5, 5.3),
                         gridspec_kw={"hspace": 0.3})
PANELS = [("(a) IMDB (JOB-light)", "IMDB (JOB-light)"), ("(b) TPC-H-unif", "TPC-H-unif"),
          ("(c) TPC-H-skew", "TPC-H-skew"), ("(d) TPC-DS", "TPC-DS")]
for ax, (label, name) in zip(axs.flat, PANELS):
    panel(ax, DATA[name], label)

# Two-letter code decode key, standing in for per-panel x-axis method names:
# a compact 5-column x 2-row table, one cell per method.
ROW1, ROW2 = ORDER[:6], ORDER[6:]
legend_ax = fig.add_axes((0.05, 0.93, 0.9, 0.055))
legend_ax.axis("off")
cell_text = [[f"{ABBR[m]}={m}" for m in ROW1],
             [f"{ABBR[m]}={m}" for m in ROW2] + [""] * (len(ROW1) - len(ROW2))]
tbl = legend_ax.table(cellText=cell_text, cellLoc="center", loc="center",
                       bbox=(0, 0, 1, 1))
tbl.auto_set_font_size(False)
tbl.set_fontsize(6)
for cell in tbl.get_celld().values():
    cell.set_edgecolor("#bbbbbb")
    cell.set_linewidth(0.5)
for row, methods_row in ((0, ROW1), (1, ROW2)):
    for col, m in enumerate(methods_row):
        if m == "FloCoRE":
            cell = tbl[row, col]
            cell.get_text().set_color(ORANGE)
            cell.get_text().set_fontweight("bold")
            cell.set_edgecolor(ORANGE)
            cell.set_linewidth(1.1)

fig.subplots_adjust(left=0.16, right=0.95, bottom=0.03, top=0.895)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "qerr_box_v3.pdf")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
fig.savefig(OUT)
print(f"wrote {OUT}")
