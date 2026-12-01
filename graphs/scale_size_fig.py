"""Paper figure "Table size" (fig:scalesize), 1 x 4, x = TPC-H scale factor (ticks 1, 3, 10, 30; 6M lineitem rows per unit).

Reads OUT/results/size.json (analyze.py) or any JSON with the same "size" list (--size; the paper repo's
figures/data/scale_data.json qualifies). Panels: (a) q-error p50 / p95 / p99 of the 323 tree queries; (b) mean latency
per query of the GPU and CPU join engines, the GPU engine marked out of memory where it did not run; (c) total build wall
clock (min); (d) peak RAM during build, peak GPU memory at inference and the self-contained checkpoint file (GB).

    .venv/bin/python scalability/large_tables/fig_size.py --out runs_table_size
    .venv/bin/python scalability/large_tables/fig_size.py --size /datadrive500/Join-Cardinality-Estimation-SIGMOD/figures/data/scale_data.json --out runs_table_size_old
Writes OUT/results/figures/scale_size.{pdf,png}; --paper DIR also writes DIR/figures/scale_size.pdf.

Copy of scalability/large_tables/fig_size.py (2026-11-16) for editing the paper figure: the only change is that the figure is
written to graphs/figures/ (--fig-dir), not into the run folder; --out / --cells / --size still name the data read.
"""
from __future__ import annotations

import argparse, json, os, shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
                     "axes.titlesize": 8.5, "legend.fontsize": 7, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
# Okabe-Ito subset (as the paper's scale_fig.py); hue follows the entity, never the rank.
BLUE, GREEN, VERM, PURPLE, GREY = "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#8a8a8a"
LW, MS = 1.4, 3.6
LEG = dict(frameon=False, handlelength=1.3, fontsize=6.2, borderaxespad=0.15, labelspacing=0.2, handletextpad=0.4)
XLAB = "scale factor"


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
    ap.add_argument("--out", default="runs_table_size", help="run root; reads OUT/results/size.json, writes OUT/results/figures/")
    ap.add_argument("--size", help="size JSON to read instead of OUT/results/size.json")
    ap.add_argument("--paper", help="paper repo root: also write <paper>/figures/scale_size.pdf")
    ap.add_argument("--fig-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"),
                    help="where scale_size.pdf / .png are written (default graphs/figures/)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    S = json.load(open(a.size or os.path.join(out, "results", "size.json")))["size"]
    S = sorted(S, key=lambda r: r["sf"])
    x = [r["sf"] for r in S]

    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.8))
    # (a) accuracy of the 323 tree queries
    line(ax[0], x, [r["tree"]["q_p99"] for r in S], VERM, "^", "p99")
    line(ax[0], x, [r["tree"]["q_p95"] for r in S], GREEN, "s", "p95")
    line(ax[0], x, [r["tree"]["q_p50"] for r in S], BLUE, "o", "median")
    ax[0].set_ylim(0.95, 1.75)
    style(ax[0], "(a) q-error, 323 tree queries", XLAB, one=True)
    ax[0].legend(loc="center right", **LEG)
    # (b) mean latency per query: GPU engine where it ran, CPU engine on every arm; dotted = linear in rows
    g = [r for r in S if "gpu_ms_mean" in r["tree"]]; c = [r for r in S if "cpu_ms_mean" in r["tree"]]
    if g:
        line(ax[1], [r["sf"] for r in g], [r["tree"]["gpu_ms_mean"] for r in g], BLUE, "o", "GPU engine")
    if c:
        line(ax[1], [r["sf"] for r in c], [r["tree"]["cpu_ms_mean"] for r in c], GREEN, "s", "CPU engine")
    ref = np.array([x[0], x[-1]])
    for rr, k in ((g, "gpu_ms_mean"), (c, "cpu_ms_mean")):
        if rr:
            ax[1].plot(ref, rr[0]["tree"][k] * ref / rr[0]["sf"], color=GREY, lw=0.7, ls=":", zorder=0)
    oom = [r for r in S if "gpu_ms_mean" not in r["tree"]]
    if g and oom:                                  # mark where the GPU engine would sit if it were linear in rows, and say it did not run
        r0 = oom[0]; y0 = g[-1]["tree"]["gpu_ms_mean"] * r0["sf"] / g[-1]["sf"]
        ax[1].plot([r0["sf"]], [y0], marker="x", ms=5, color=BLUE, ls="none", mew=1.2, clip_on=False)
        ax[1].annotate("GPU: out of\nmemory (24 GB)", xy=(r0["sf"], y0), xytext=(-5, 5), textcoords="offset points", ha="right", va="bottom", fontsize=6, color=BLUE)
    ax[1].set_yscale("log"); ax[1].set_ylim(0.6, 1500); ax[1].set_yticks([1, 10, 100, 1000]); ax[1].set_yticklabels(["1", "10", "100", "1000"])
    style(ax[1], "(b) latency per query (ms)", XLAB)
    ax[1].legend(loc="upper left", **LEG)
    ax[1].text(0.97, 0.04, "dotted: linear in rows", transform=ax[1].transAxes, ha="right", fontsize=6, color=GREY)
    # (c) total build wall clock, minutes
    bm = [r["build_wall_s"] / 60 for r in S]
    line(ax[2], x, bm, BLUE, "o", "total build")
    ax[2].set_yscale("log"); ax[2].set_ylim(1, 60); ax[2].set_yticks([1, 3, 10, 30]); ax[2].set_yticklabels(["1", "3", "10", "30"])
    style(ax[2], "(c) build time (min)", XLAB)
    ax[2].minorticks_off()
    # (d) memory and size (GB): build peak RAM, GPU peak at inference (where the GPU engine ran), checkpoint file
    line(ax[3], x, [r["build_peak_rss_gb"] for r in S], BLUE, "o", "build peak RAM")
    gb = [r for r in S if "bench_gpu_mb_tree" in r]
    if gb:
        line(ax[3], [r["sf"] for r in gb], [r["bench_gpu_mb_tree"] / 1024 for r in gb], PURPLE, "D", "GPU peak at inference")
    line(ax[3], x, [r["ckpt_mb"] / 1024 for r in S], VERM, "^", "checkpoint file")
    ax[3].set_yscale("log"); ax[3].set_ylim(0.005, 150); ax[3].set_yticks([0.01, 0.1, 1, 10, 100]); ax[3].set_yticklabels(["0.01", "0.1", "1", "10", "100"])
    style(ax[3], "(d) memory, size (GB)", XLAB)
    ax[3].legend(loc="upper left", **LEG)
    for a_ in ax:
        a_.set_xscale("log"); a_.set_xticks([1, 3, 10, 30]); a_.set_xticklabels(["1", "3", "10", "30"]); a_.set_xlim(0.75, 40)
        a_.minorticks_off()
    fig.subplots_adjust(left=0.045, right=0.995, bottom=0.19, top=0.88, wspace=0.26)
    fdir = os.path.abspath(a.fig_dir); os.makedirs(fdir, exist_ok=True)
    pdf = os.path.join(fdir, "scale_size.pdf")
    fig.savefig(pdf); fig.savefig(os.path.join(fdir, "scale_size.png"), dpi=200); plt.close(fig)
    print(f"[fig] wrote {pdf} (+ .png; arms {[r['arm'] for r in S]}; accuracy engine {sorted(set(r.get('acc_engine', 'cpu') for r in S))})")
    if a.paper:
        dst = os.path.join(a.paper, "figures", "scale_size.pdf"); shutil.copyfile(pdf, dst); print(f"[fig] copied to {dst}")


if __name__ == "__main__":
    main()
