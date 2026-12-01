"""Ablation overview (paper Sec. 7.8, \\label{fig:ablation}) drawn in Ipe, from the recorded ablation runs.

    .venv/bin/python graphs/ablation_fig.py               # writes graphs/figures/ablation_overview.pdf (Ipe-editable)
    .venv/bin/python graphs/ablation_fig.py --ipe x.ipe   # writes only the Ipe XML

Same 16 panels, order, colours, markers and data as ablation/plots/ablation_overview.py (matplotlib): every value is
taken from the functions of the ablation/plots/ scripts, which read FloCoRE-v2 ablation/runs_noshrink (seed 1234), the
re-measured timings of ablation/runs_noshrink_cost, results_noshrink/ablation.json and the copula fits. Nothing is run.

Drawn at the final size, text 5.8-6 pt (ipe/flocore.isy). Default: 6 x 2 panels, 504.4 x 120 bp, the read-out panels
(n_s, N) left out, setting and measure in each title, no axis labels. --grid4: all 16 panels 4 x 4, 504.4 x 224.2 bp
(h:w = 4:9). --tall: 4 x 4, 504.4 x 336.3 bp (h:w = 2:3) with axis labels on every panel.
Re-running the script overwrites hand edits made in Ipe; make lasting changes here.
"""
import argparse
import math
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "ablation" / "plots"))
import ipe_draw as D  # noqa: E402

import bernstein  # noqa: E402
import clusters  # noqa: E402
import heavy_keys  # noqa: E402
import key_selection  # noqa: E402
import knots  # noqa: E402
import net_width  # noqa: E402
import ot_chunk_evidence as ot  # noqa: E402
import readout_convergence as ro  # noqa: E402
import train_steps  # noqa: E402
from common import CELLS, WL, load  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator  # noqa: E402

W = 504.4                                           # \textwidth
H_TALL = round(W * 2 / 3, 1)                         # h:w = 2:3, axis labels on every panel (--tall)
H_COMPACT = round(W * 4 / 9, 1)                      # --grid4: h:w = 4:9 (2/3 of the 2:3 height): setting and unit in the title
WIDE_DROP = {10, 11, 12, 13}                         # default 6 x 2 layout: the read-out panels (n_s, N) are left out
WIDE_ROW, WIDE_PLOT = 53.0, 35.0                     # 6 x 2: row height and plot height (bp)
WIDE_TITLES = ["clusters $K$: p95", "clusters $K$: lat. (ms)", "heavy keys $H$: p95", "heavy keys $H$: lat. (ms)",
               "knots $J$: p99", "Bernstein $m$: p99", "train steps: p99", "OT chunk $S$: GM ratio", "net width: p99",
               "net width: size (MB)", "key rows (\\%): share kept", "key rows (\\%): GM ratio"]
# compact titles: the knob and what is measured (with its unit), since the panels carry no axis labels
COMPACT_TITLES = ["clusters $K$: p95 q-error", "clusters $K$: latency (ms)", "heavy keys $H$: p95 q-error",
                  "heavy keys $H$: latency (ms)", "knots $J$: p99 q-error", "Bernstein $m$: p99 q-error",
                  "train steps: p99 q-error", "OT chunk $S$: GM ratio", "net width: p99 q-error", "net width: checkpoint (MB)",
                  "hat nodes $n_s$: L1 / floor", "hat nodes $n_s$: pair ms", "inv. knots $N$: L1 / floor",
                  "inv. knots $N$: pair ms", "key rows (\\%): share kept", "key rows (\\%): GM ratio"]
NAME = {f"{d}/{w}": n for d, w, n in CELLS}
NAME["imdb/job_light"] = "JOB-light"
MUTED, GRID, AXIS, CHOSEN = (0.42, 0.42, 0.42), (0.89, 0.89, 0.89), (0.42, 0.42, 0.42), (0.33, 0.33, 0.33)
KEYS_USED = "50%"                                    # the key fraction the paper's results use (Sec. 6.2)
TICK = "\\fontsize{5.6}{6.6}\\selectfont "          # axis tick labels (between \\tiny 5 pt and \\scriptsize 6 pt)


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


STYLE = {k: (hexrgb(c), m) for k, (c, m) in WL.items()}
DS_CELL = {"tpch_unif": "tpch_unif/tree_only", "tpch_skew": "tpch_skew/template", "stats": "stats/ins_heavy",
           "imdb": "imdb/job_light", "tpcds": "tpcds/evaluated"}


# ------------------------------------------------------------------------------------------------ data per panel
def sweep(mod, key, cells, default):
    """Categorical sweep of a plots/ module: x = position, one series per workload."""
    labels = [l for l, _ in mod.SETTINGS]
    series = []
    for d, w, _ in cells:
        pts = [(i, load(a, d, w)) for i, (_, a) in enumerate(mod.SETTINGS)]
        pts = [(i, r[key]) for i, r in pts if r is not None and r.get(key) is not None]
        if len(pts) > 1:
            series.append(dict(cell=f"{d}/{w}", xs=[p[0] for p in pts], ys=[p[1] for p in pts]))
    return dict(ticks=list(enumerate(labels)), xlim=(-0.4, len(labels) - 0.6), chosen=labels.index(default), series=series)


NO_CORR = [c for c in CELLS if c[1] != "corrpair"]
MODEL_CELLS = NO_CORR


def p_sweep(mod, key, default, ylabel, cells=CELLS, log=True, xlabel=None):
    s = sweep(mod, key, cells, default)
    return dict(s, log=log, ylabel=ylabel, xlabel=xlabel or mod.XLABEL)


def p_ot():
    lv = ot.LEVELS
    series = []
    for d, w, _ in CELLS:
        xs, ys, err = [], [], []
        for x, a in lv:
            if a == "ref":
                xs.append(math.log2(x)); ys.append(1.0); err.append(None); continue
            r = ot.ROWS[(a, d, w)]
            g, lo, hi = np.exp([r["d_mlq"], r["d_mlq_lo"], r["d_mlq_hi"]])
            xs.append(math.log2(x)); ys.append(float(g)); err.append((float(lo), float(hi)))
        series.append(dict(cell=f"{d}/{w}", xs=xs, ys=ys, err=err))
    return dict(ticks=[(math.log2(x), str(x)) for x, _ in lv], xlim=(-0.6, 5.6), chosen=math.log2(8), series=series, log=False,
                ylabel="GM q-error ratio", xlabel="OT chunk size $S$", hline=1.0, dodge=0.09)


def p_readout(axis, what):
    A = ro.AXES[axis]; lv = A["levels"]
    series = []
    for d, w in ro.DATASETS:
        ys = [ro.l1_over_floor(a, d) if what == "fit" else load(a, d, w)["act_ms_mean"] for _, a in lv]
        series.append(dict(cell=DS_CELL[d], xs=list(range(len(lv))), ys=ys))
    p = dict(ticks=[(i, str(x)) for i, (x, _) in enumerate(lv)], xlim=(-0.4, len(lv) - 0.6), series=series, log=False,
             chosen=[x for x, _ in lv].index(A["chosen"]), xlabel=A["label"])
    if what == "fit":
        p.update(ylabel="L1 / sampling floor", hline=1.0, ylim=(0.4, 2.15))     # grey line at 1 = the sampling floor
    else:
        p.update(ylabel="ms / pair query", y0=True)
    return p


def p_keys(what):
    S = key_selection.SETTINGS
    labels = [l.rstrip("%") for l, _ in S]
    series = []
    if what == "share":
        for d, w, _ in NO_CORR:
            ref = load("ref", d, w)["key_mb"]
            series.append(dict(cell=f"{d}/{w}", xs=list(range(len(S))), ys=[load(a, d, w)["key_mb"] / ref for _, a in S]))
        extra = dict(ylabel="share of all keys", ylim=(0, 1.05), yticks=[0, 0.25, 0.5, 0.75, 1.0])
    else:
        for d, w, _ in CELLS:
            ys, err = [], []
            for _, a in S:
                if a == "ref":
                    ys.append(1.0); err.append(None); continue
                p = key_selection.ratio(a, d, w)
                g, lo, hi = np.exp([p["d_mlq"], p["d_mlq_lo"], p["d_mlq_hi"]])
                ys.append(float(g)); err.append((float(lo), float(hi)))
            series.append(dict(cell=f"{d}/{w}", xs=list(range(len(S))), ys=ys, err=err))
        extra = dict(ylabel="GM q-error ratio", hline=1.0, dodge=0.07)
    return dict(ticks=list(enumerate(labels)), xlim=(-0.5, len(S) - 0.5), series=series, log=False,
                chosen=[l for l, _ in S].index(KEYS_USED), xlabel="join-key rows stored (\\%)", **extra)


def panels():
    return [
        ("$K$: p95 q-error", p_sweep(clusters, "p95", "64", "p95 q-error", NO_CORR, xlabel="clusters per table $K$")),
        ("$K$: latency", dict(p_sweep(clusters, "ms_mean", "64", "ms / query", NO_CORR, log=False, xlabel="clusters per table $K$"), y0=True)),
        ("$H$: p95 q-error", p_sweep(heavy_keys, "p95", "500", "p95 q-error", NO_CORR, xlabel="heavy-key singletons $H$")),
        ("$H$: latency", dict(p_sweep(heavy_keys, "ms_mean", "500", "ms / query", NO_CORR, log=False, xlabel="heavy-key singletons $H$"), y0=True)),
        ("knots: p99 q-error", p_sweep(knots, "p99", "64", "p99 q-error", xlabel="quantile knots $J$")),
        ("$m$: p99 q-error", p_sweep(bernstein, "p99", "24", "p99 q-error", xlabel="Bernstein degree $m$")),
        ("steps: p99 q-error", p_sweep(train_steps, "p99", "40k", "p99 q-error", xlabel="flow training steps")),
        ("$S$: accuracy", p_ot()),
        ("width: p99 q-error", p_sweep(net_width, "p99", "256", "p99 q-error", xlabel="velocity net width")),
        ("width: model size", dict(p_sweep(net_width, "ckpt_mb", "256", "checkpoint (MB)", MODEL_CELLS, log=False,
                                           xlabel="velocity net width"), y0=True)),
        ("$n_s$: copula error", p_readout("ns", "fit")),
        ("$n_s$: pair latency", p_readout("ns", "cost")),
        ("$N$: copula error", p_readout("N", "fit")),
        ("$N$: pair latency", p_readout("N", "cost")),
        ("keys: share stored", p_keys("share")),
        ("keys: accuracy", p_keys("ratio")),
    ]


# ------------------------------------------------------------------------------------------------ drawing
def marker(x, y, shape, c, r=1.55):
    """Filled marker with a thin white edge, as in the matplotlib figures."""
    kw = dict(fill=D.rgb(c), stroke="white", pen=0.25)
    if shape == "o":
        D.circle(x, y, r * 0.95, **kw)
    elif shape == "s":
        D.rect(x - r * 0.85, y - r * 0.85, 1.7 * r, 1.7 * r, **kw)
    elif shape == "^":
        D.poly([(x - r, y - 0.8 * r), (x + r, y - 0.8 * r), (x, y + 1.05 * r)], closed=True, **kw)
    elif shape == "v":
        D.poly([(x - r, y + 0.8 * r), (x + r, y + 0.8 * r), (x, y - 1.05 * r)], closed=True, **kw)
    elif shape == "D":
        D.poly([(x, y - 1.15 * r), (x + 0.9 * r, y), (x, y + 1.15 * r), (x - 0.9 * r, y)], closed=True, **kw)
    else:                                            # "P": filled plus
        a, b = r * 1.05, r * 0.38
        D.poly([(x - b, y - a), (x + b, y - a), (x + b, y - b), (x + a, y - b), (x + a, y + b), (x + b, y + b), (x + b, y + a),
                (x - b, y + a), (x - b, y + b), (x - a, y + b), (x - a, y - b), (x - b, y - b)], closed=True, **kw)


def yaxis(p):
    vals = [v for s in p["series"] for v in s["ys"]] + [b for s in p["series"] for e in s.get("err", []) if e for b in e]
    if p.get("log"):
        lo, hi = 1.0, max(vals) * 1.6
        t = [x for x in LogLocator(base=10, subs=(1.0, 2.0, 5.0)).tick_values(lo, hi) if lo <= x <= hi]
        if len(t) > 5:
            t = [x for x in t if abs(math.log10(x) - round(math.log10(x))) < 1e-9]
        return lo, hi, t, True
    if "ylim" in p:
        lo, hi = p["ylim"]
    elif p.get("y0"):
        lo, hi = 0.0, max(vals) * 1.12
    else:
        lo, hi = min(vals + [p.get("hline", min(vals))]), max(vals + [p.get("hline", max(vals))])
        pad = (hi - lo) * 0.08 or 0.01
        lo, hi = lo - pad, hi + pad
    t = p.get("yticks") or [x for x in MaxNLocator(nbins=p.get("nbins", 4)).tick_values(lo, hi) if lo - 1e-12 <= x <= hi + 1e-12]
    return lo, hi, t, False


def fmt(v):
    return f"{v:g}"


def draw_panel(x0, y0, w, h, title, p, labels=True):
    """One panel: plot box at (x0, y0) with size w x h (bp); title above, axis labels outside."""
    lo, hi, yt, ylog = yaxis(p)
    xl0, xl1 = p["xlim"]
    X = lambda v: x0 + (v - xl0) / (xl1 - xl0) * w
    Y = (lambda v: y0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * h) if ylog else \
        (lambda v: y0 + (v - lo) / (hi - lo) * h)
    # grid, ticks, axes
    for v in yt:
        D.line(x0, Y(v), x0 + w, Y(v), stroke=D.rgb(GRID), pen=0.25)
        lab = f"$10^{{{int(round(math.log10(v)))}}}$" if ylog and v >= 1e4 else fmt(v)
        D.text(x0 - 1.8, Y(v), TICK + lab, size="normal", ha="right", va="center", color=D.rgb(MUTED))
    for k, (v, lab) in enumerate(p["ticks"]):
        D.line(X(v), y0, X(v), y0 + h, stroke=D.rgb(GRID), pen=0.25)
        if k % p.get("label_every", 1) == 0:
            D.text(X(v), y0 - 1.6, TICK + lab, size="normal", ha="center", va="top", color=D.rgb(MUTED))
    D.line(x0, y0, x0, y0 + h, stroke=D.rgb(AXIS), pen=0.6)
    D.line(x0, y0, x0 + w, y0, stroke=D.rgb(AXIS), pen=0.6)
    if "hline" in p:
        D.line(x0, Y(p["hline"]), x0 + w, Y(p["hline"]), stroke=D.rgb(MUTED), pen=0.55)
        if p.get("hline_label"):
            D.text(x0 + 1.5, Y(p["hline"]) - 1.0, "\\fontsize{5.6}{6.6}\\selectfont " + p["hline_label"], size="normal", va="top", color=D.rgb(MUTED))
    D.line(X(p["chosen"]), y0, X(p["chosen"]), y0 + h, stroke=D.rgb(CHOSEN), pen=0.65, dash="[2 1.4] 0")
    # data
    n = len(p["series"])
    for k, s in enumerate(p["series"]):
        c, m = STYLE[s["cell"]]
        dx = (k - (n - 1) / 2) * p.get("dodge", 0.0)
        pts = [(X(x + dx), Y(min(max(y, lo), hi))) for x, y in zip(s["xs"], s["ys"])]
        for e, (px, _) in zip(s.get("err", [None] * len(pts)), pts):
            if e:
                D.line(px, Y(max(e[0], lo)), px, Y(min(e[1], hi)), stroke=D.rgb(c), pen=0.5)
        D.poly(pts, stroke=D.rgb(c), pen=1.0)
        for px, py in pts:
            marker(px, py, m, c)
    # labels
    D.text(x0 - 2, y0 + h + 3.2, "\\fontsize{6.4}{7.4}\\selectfont " + title, size="normal", ha="left", va="baseline")
    if labels:
        D.text(x0 + w / 2, y0 - 8.4, "\\fontsize{5.8}{6.8}\\selectfont " + p["xlabel"], size="normal", ha="center", va="top")
        D.text(x0 - 15.5, y0 + h / 2, "\\fontsize{5.8}{6.8}\\selectfont " + p["ylabel"], size="normal", ha="center", va="bottom", rot=True)


def legend(y):
    items = [(NAME[f"{d}/{w}"], f"{d}/{w}") for d, w, _ in CELLS]
    # estimated label width at 6 pt (capitals are wider), + line, gap and spacing
    widths = [sum(3.6 if ch.isupper() else 2.65 if ch.islower() else 1.9 for ch in nm) + 24 for nm, _ in items] + [40]
    x = (W - sum(widths)) / 2
    for (nm, cell), wd in zip(items, widths):
        c, m = STYLE[cell]
        D.line(x, y, x + 10, y, stroke=D.rgb(c), pen=1.0); marker(x + 5, y, m, c)
        D.text(x + 12.5, y, "\\fontsize{5.8}{6.8}\\selectfont " + nm, size="normal", va="center"); x += wd
    D.line(x, y, x + 10, y, stroke=D.rgb(CHOSEN), pen=0.65, dash="[2 1.4] 0")
    D.text(x + 12.5, y, "\\fontsize{5.8}{6.8}\\selectfont chosen value", size="normal", va="center")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ipe", help="write only the Ipe XML to this path")
    ap.add_argument("--tall", action="store_true", help="the 4 x 4, 2:3 layout with axis labels")
    ap.add_argument("--grid4", action="store_true", help="the 4 x 4, 4:9 layout with all 16 panels")
    ap.add_argument("--out", help="default graphs/figures/ablation_overview.pdf (--tall / --grid4: _tall / _grid4 suffix)")
    a = ap.parse_args()
    global H
    P = panels()
    ncol = 4
    if not (a.tall or a.grid4):                      # default: 6 x 2, without the read-out panels
        P = [q for i, q in enumerate(P) if i not in WIDE_DROP]
        for _, q in P:
            q["nbins"] = 3
            if len(q["ticks"]) > 7:                  # the nine key fractions: label every other tick
                q["label_every"] = 2
        ncol = 6
        top_legend, left, right, bottom = 12.5, 13.5, 2.0, 1.0
        H = round(top_legend + 2 * WIDE_ROW + bottom, 1)
        cw, ch = (W - left - right) / ncol, WIDE_ROW
        pw, ph, lift = cw - 15.0, WIDE_PLOT, bottom + 7.5
        titles = WIDE_TITLES
    elif a.tall:
        H = H_TALL
        top_legend, left, right, bottom = 14.0, 23.0, 2.0, 12.5
        cw, ch = (W - left - right) / 4, (H - top_legend - bottom) / 4
        pw, ph, lift = cw - 24.5, ch - 25.5, bottom + 2.5   # room for y ticks / label, title, x ticks / label
        titles = [t for t, _ in P]
    else:
        H = H_COMPACT
        top_legend, left, right, bottom = 12.5, 13.5, 2.0, 1.0
        cw, ch = (W - left - right) / 4, (H - top_legend - bottom) / 4
        pw, ph, lift = cw - 15.0, ch - 18.0, bottom + 7.5    # room for y ticks, title and x ticks only
        titles = COMPACT_TITLES
    for i, (_, p) in enumerate(P):
        r, c = divmod(i, ncol)
        x0 = left + c * cw
        y0 = H - top_legend - (r + 1) * ch + lift
        draw_panel(x0, y0, pw, ph, f"({chr(97 + i)}) {titles[i]}", p, labels=a.tall)
    legend(H - 5.5)
    suffix = "_tall" if a.tall else "_grid4" if a.grid4 else ""
    out = a.out or str(HERE / "figures" / f"ablation_overview{suffix}.pdf")
    if a.ipe:
        pathlib.Path(a.ipe).write_text(D.ipe_document(W, H, "ablation_fig.py"))
        print(f"wrote {a.ipe}")
        return
    os.makedirs(pathlib.Path(out).parent, exist_ok=True)
    D.build(out, W, H, "ablation_fig.py")


if __name__ == "__main__":
    main()
