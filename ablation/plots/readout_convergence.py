"""Read-out resolution as a numerical method: does the copula read-out converge at the chosen hat nodes n_s and
inversion knots N? Built only from recorded results (copula_fit.py outputs and benches of the read-time arms).

    .venv/bin/python ablation/plots/readout_convergence.py         -> figures_noshrink/readout_convergence.png  (--pdf)

Rows: n_s in {16, 32, 64} (N = 128), N in {64, 128, 256} (n_s = 32). Columns:
    (a) read-out change: mean |log(est_r / est_2r)| over the copula-fit boxes between a resolution r and the next finer
        one 2r, same model, same boxes (pit_sha checked). It falls as the read-out converges; at the chosen value it is
        the error left by stopping there (an estimate of it).
    (b) copula error against the held-out rows: row-weighted L1 between the model copula and the empirical one, divided
        by its sampling floor (the L1 an exact model would show on these rows; 1 = cannot be improved measurably).
    (c) cost: mean latency of the queries that read a copula pair (bench), per dataset's standard workload.
Datasets: the four scored by copula_fit.py (JOB-light has no copula pairs to score). Seed 1234; one trained model per
dataset, read with each setting.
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
from common import FIGS, LW, MUTED, RUNS, load, save, style, tag  # noqa: E402
from fig_ablation import DS_NAME, DS_STYLE  # noqa: E402

DATASETS = [("tpch_unif", "tree_only"), ("tpch_skew", "template"), ("stats", "ins_heavy"), ("tpcds", "evaluated")]
AXES = {"ns": dict(levels=[(16, "ns16"), (32, "ref"), (64, "ns64")], chosen=32, label="hat nodes $n_s$"),
        "N": dict(levels=[(64, "N64"), (128, "ref"), (256, "N256")], chosen=128, label="inversion knots $N$")}
MS_P = 3.4


def cf(arm, d):
    j = json.load(open(os.path.join(RUNS, arm, "copula_fit", f"{d}_s1234.json")))
    z = np.load(os.path.join(RUNS, arm, "copula_fit", f"{d}_s1234.npz"))
    return j, z


def change(a, b, d):
    """Mean |log| ratio of the box estimates of two read-outs of the same model on the same boxes."""
    ja, za = cf(a, d); jb, zb = cf(b, d)
    assert ja["pit_sha"] == jb["pit_sha"], f"{a} and {b} were scored on different boxes ({d})"
    return float(np.abs(np.log(np.maximum(za["est"], 1)) - np.log(np.maximum(zb["est"], 1))).mean())


def l1_over_floor(arm, d):
    P = cf(arm, d)[0]["pairs"]
    w = np.array([p["rows"] for p in P], float)
    return float(np.average([p["l1_e3"] for p in P], weights=w) / np.average([p["l1_floor_e3"] for p in P], weights=w))


def xaxis(ax, levels, chosen, label, label_y=0.97):
    xs = [x for x, _ in levels]
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlim(xs[0] / 1.35, xs[-1] * 1.35); ax.minorticks_off()
    ax.axvline(chosen, color="#555555", lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(chosen * 1.04, label_y, "chosen", transform=ax.get_xaxis_transform(), ha="left", va="top" if label_y > 0.5 else "bottom",
            fontsize=6.0, color="#555555")
    ax.set_xlabel(label, labelpad=1.5)


def plot(ax, xs, ys, d):
    c, m = DS_STYLE[d]
    ax.plot(xs, ys, color=c, marker=m, lw=LW * 0.9, ms=MS_P, mec="white", mew=0.4, zorder=3)


def draw_change(ax, axis, title="read-out change to 2x resolution"):
    A = AXES[axis]; lv = A["levels"]
    for d, _ in DATASETS:
        plot(ax, [x for x, _ in lv[:-1]], [100 * change(a, b, d) for (_, a), (_, b) in zip(lv, lv[1:])], d)
    ax.set_yscale("log")
    style(ax, title, ylabel="mean |log ratio| (%)")
    xaxis(ax, lv, A["chosen"], A["label"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def draw_fit(ax, axis, title="copula error vs. rows"):
    A = AXES[axis]; lv = A["levels"]
    for d, _ in DATASETS:
        plot(ax, [x for x, _ in lv], [l1_over_floor(a, d) for _, a in lv], d)
    ax.axhline(1.0, color=MUTED, lw=0.6, ls="-", zorder=1)
    ax.text(0.02, 0.985, "sampling floor", transform=ax.get_yaxis_transform(), ha="left", va="top", fontsize=5.8, color=MUTED)
    lo, hi = ax.get_ylim(); ax.set_ylim(min(0.4, lo), max(2.2, hi))
    style(ax, title, ylabel="L1 / sampling floor")
    xaxis(ax, lv, A["chosen"], A["label"])


def draw_cost(ax, axis, title="cost: pair-query latency"):
    A = AXES[axis]; lv = A["levels"]
    for d, w in DATASETS:
        plot(ax, [x for x, _ in lv], [load(a, d, w)["act_ms_mean"] for _, a in lv], d)
    ax.set_ylim(0, None)
    style(ax, title, ylabel="ms per pair query")
    xaxis(ax, lv, A["chosen"], A["label"], label_y=0.03)


def main():
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.3))
    k = 0
    for r, axis in enumerate(("ns", "N")):
        for c, (f, t) in enumerate(((draw_change, "read-out change to 2x"), (draw_fit, "copula error vs. rows"),
                                    (draw_cost, "pair-query latency"))):
            f(axs[r][c], axis, f"{tag(k)} {t}"); axs[r][c].title.set_fontsize(8); k += 1
    hs = [Line2D([], [], color=DS_STYLE[d][0], marker=DS_STYLE[d][1], lw=LW * 0.9, ms=MS_P, mew=0, label=DS_NAME[d]) for d, _ in DATASETS]
    fig.legend(handles=hs, loc="upper center", ncol=len(hs), frameon=False, fontsize=6.8, handlelength=1.6, columnspacing=1.3,
               handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.09, top=0.89, wspace=0.38, hspace=0.62)
    save(fig, "readout_convergence", FIGS)


if __name__ == "__main__":
    main()
