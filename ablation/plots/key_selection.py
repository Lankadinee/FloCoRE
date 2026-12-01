"""Choosing the stored key fraction: memory, accuracy and the tail against the fraction (default floor of 1000 rows per
sampled cluster), with the chosen setting marked.

    .venv/bin/python ablation/plots/key_selection.py      -> figures_noshrink/key_selection.png   (--pdf as in common)

Read-time arms (arms.py), seed-1234 models, one key sample each: ks001 ks005 ks01 ks02 ks05 ks10 ks25 ks50, ref (all keys).
The paired ratios and verdicts are computed here with the study's own functions (stats.paired, stats.verdict; noise band
of ablation.json), so they match results_noshrink/TABLES.md and cover ks001 / ks005, which were run after the tables.

Panels (each draws on a given axis, for combined figures):
    draw_memory(ax)   resident join keys as a share of all keys, per dataset
    draw_ratio(ax)    geometric-mean q-error ratio against all keys, 95 % bootstrap interval; ringed = worse by the verdict rule
    draw_max(ax)      max q-error, log
The selected fraction (SELECTED) is a highlighted band in every panel; fractions where a workload is worse by the verdict
rule or its max q-error exceeds MAX_TOL x all keys are shaded as the region to avoid.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ABL, CELLS, FIGS, INK, LW, MS, MUTED, RUNS, WL, _path, draw_settings, load, panels, style, tag  # noqa: E402

sys.path.insert(0, ABL)
from stats import paired, verdict  # noqa: E402

SETTINGS = [("0.1%", "ks001"), ("0.5%", "ks005"), ("1%", "ks01"), ("2%", "ks02"), ("5%", "ks05"), ("10%", "ks10"),
            ("25%", "ks25"), ("50%", "ks50"), ("100%", "ref")]
SELECTED = "25%"
MAX_TOL = 2.0                     # a max q-error more than 2 x the all-keys max counts as a tail failure
NOISE = {k: v["d_mlq"] for k, v in json.load(open(os.path.join(ABL, "results_noshrink", "ablation.json")))["noise"].items()}
MODEL_CELLS = [c for c in CELLS if c[1] != "corrpair"]
POS = {lab: i for i, (lab, _) in enumerate(SETTINGS)}
SEL_C, BAD_C = "#2ca25f", "#de2d26"


def ratio(arm, d, w):
    """Paired comparison against all keys over the same queries (stats.paired) and its verdict."""
    q = np.load(_path(RUNS, arm, d, w, 1234, "npz"))["qerr"]
    qr = np.load(_path(RUNS, "ref", d, w, 1234, "npz"))["qerr"]
    p = paired(q, qr)
    p["verdict"] = verdict(p, NOISE.get(f"{d}/{w}"))
    return p


def failing():
    """Tick labels where some workload is worse by the verdict rule or its max q-error exceeds MAX_TOL x all keys."""
    bad = {}
    for lab, a in SETTINGS[:-1]:
        why = [n for d, w, n in CELLS if ratio(a, d, w)["verdict"] == "worse" or load(a, d, w)["max"] > MAX_TOL * load("ref", d, w)["max"]]
        if why:
            bad[lab] = why
    return bad


def frame(ax, bad):
    """The selected band and the region to avoid, behind everything."""
    i = POS[SELECTED]
    ax.axvspan(i - 0.42, i + 0.42, color=SEL_C, alpha=0.16, lw=0, zorder=0.5)
    if bad:
        hi = max(POS[l] for l in bad)
        ax.axvspan(-0.5, hi + 0.5, color=BAD_C, alpha=0.06, lw=0, zorder=0.4)
    ax.set_xticks(range(len(SETTINGS))); ax.set_xticklabels([l for l, _ in SETTINGS])
    for t in ax.get_xticklabels():
        t.set_rotation(45); t.set_ha("right"); t.set_rotation_mode("anchor")
        if t.get_text() == SELECTED:
            t.set_color(SEL_C); t.set_fontweight("bold")
    ax.set_xlim(-0.5, len(SETTINGS) - 0.5)
    ax.text(i, 0.97, "selected", transform=ax.get_xaxis_transform(), rotation=90, ha="center", va="top", fontsize=6.4,
            color=SEL_C, fontweight="bold", zorder=6)


def draw_memory(ax, title="resident join keys", cells=MODEL_CELLS, bad=None):
    for d, w, n in cells:
        ref = load("ref", d, w)["key_mb"]
        c, m = WL[f"{d}/{w}"]
        ys = [load(a, d, w)["key_mb"] / ref for _, a in SETTINGS]
        ax.plot(range(len(SETTINGS)), ys, color=c, marker=m, lw=LW, ms=MS, mec="white", mew=0.5, zorder=3)
    ax.set_ylim(0, 1.08); ax.axhline(1.0, color=MUTED, lw=0.6, zorder=2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    style(ax, title, xlabel="join-key rows stored", ylabel="share of all keys")
    frame(ax, bad)


def draw_ratio(ax, title="accuracy vs all keys", cells=CELLS, bad=None):
    lo_all, hi_all = 1.0, 1.0
    for k, (d, w, n) in enumerate(cells):
        c, m = WL[f"{d}/{w}"]
        xs, ys = [], []
        for i, (lab, a) in enumerate(SETTINGS):
            x = i + (k - (len(cells) - 1) / 2) * 0.07                        # small dodge: the intervals overlap at 1
            if a == "ref":
                xs.append(x); ys.append(1.0); continue
            p = ratio(a, d, w)
            g, lo, hi = np.exp([p["d_mlq"], p["d_mlq_lo"], p["d_mlq_hi"]])
            ax.plot([x, x], [lo, hi], color=c, lw=0.8, zorder=3, solid_capstyle="butt")
            if p["verdict"] == "worse":
                ax.plot(x, g, marker="o", ms=MS + 4, mfc="none", mec=BAD_C, mew=1.1, zorder=5)
            xs.append(x); ys.append(g); lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
        ax.plot(xs, ys, color=c, marker=m, lw=LW, ms=MS, mec="white", mew=0.5, zorder=4)
    ax.axhline(1.0, color=MUTED, lw=0.6, zorder=2)
    ax.set_ylim(min(0.97, lo_all - 0.01), max(1.05, hi_all + 0.01))
    style(ax, title, xlabel="join-key rows stored", ylabel="GM q-error ratio (1 = all keys)")
    frame(ax, bad)


def draw_max(ax, title="worst query (max q-error)", cells=CELLS, bad=None):
    draw_settings(ax, SETTINGS, key="max", default="100%", cells=cells, ycap=1e6, title=title, xlabel="join-key rows stored",
                  ylabel="max q-error (log)")
    frame(ax, bad)


if __name__ == "__main__":
    bad = failing()
    print("[fig] region to avoid:", {k: v for k, v in bad.items()})
    tpcds = lambda a: load(a, "tpcds", "evaluated")

    def a_(ax):
        draw_memory(ax, f"{tag(0)} resident join keys", bad=bad)

    def b_(ax):
        draw_ratio(ax, f"{tag(1)} accuracy vs all keys", bad=bad)
        ax.text(0.02, 0.03, "ringed: worse by the verdict rule", transform=ax.transAxes, ha="left", va="bottom", fontsize=5.8, color=BAD_C)

    def c_(ax):
        draw_max(ax, f"{tag(2)} worst query (max q-error)", bad=bad)
        ax.annotate(f"TPC-DS: {tpcds('ks10')['max']:.0f}", (POS["10%"], tpcds("ks10")["max"]), xytext=(-6, -4), textcoords="offset points",
                    ha="right", va="top", fontsize=5.8, color=BAD_C)

    sel = dict(SETTINGS)[SELECTED]
    mem = ", ".join(f"{n} {load(sel, d, w)['key_mb']:.0f}/{load('ref', d, w)['key_mb']:.0f} MB" for d, w, n in MODEL_CELLS)
    panels([a_, b_, c_], "key_selection", width=7.6, pad_in=0.12,
           foot=f"Default floor of 1000 rows per sampled cluster; seed 1234, one key sample per fraction; the model is the same in every setting. "
                f"Green band: the selected fraction ({SELECTED}), the smallest at which no workload is worse than all keys by the verdict rule "
                f"(bootstrap interval excludes 1, beyond the retraining-noise band and >= 1 %) and no max q-error exceeds {MAX_TOL:g} x all keys. "
                f"Red shade: fractions where one of these fails.\nKeys at {SELECTED} vs all keys: {mem}.")
