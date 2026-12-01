"""Shared pieces of the per-ablation plot scripts (ablation/plots/<name>.py).

Every plot script exposes ``draw_<panel>(ax, ...)`` functions that draw on a matplotlib axis they are given, plus a
``main()`` that lays them out and saves one figure. A combined paper figure imports the draw functions and gives each its
own axis; nothing here depends on the figure size.

Data are read straight from the run folders (no analyze.py step):

    <RUNS>/<arm>/bench/<dataset>_s<seed>__<workload>.json   summary: n, p50, p90, p95, p99, max, ms_p50, ms_mean, ...
    <RUNS>/<arm>/bench/<dataset>_s<seed>__<workload>.npz    per query: est, true, qerr, ms

Cost columns (latency, setup, GPU peak) come from ``<COST_RUNS>`` when that folder holds a re-measured bench file for the
same cell (ablation/rerun_cost.py: the GPU was shared 02:58-08:08 on 2026-11-21, which distorted those timings). The
re-measured file is used only if its estimates are bitwise equal to the original; accuracy always comes from ``<RUNS>``.

    ABL_RUNS       default ablation/runs_noshrink
    ABL_COST_RUNS  default ablation/runs_noshrink_cost (ignored if missing)
    ABL_FIGS       default ablation/figures_noshrink

Output: PNG only while a figure is being reviewed; ``--pdf`` on any plot script (or ABL_PDF=1) also writes the PDF.
``--metric p99`` (or ABL_METRIC=p99) draws every q-error panel with p99 instead of p95 and saves <name>_p99.
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache

import numpy as np

PLOTS = os.path.dirname(os.path.abspath(__file__))
ABL = os.path.dirname(PLOTS)
sys.path.insert(0, ABL)
from fig_ablation import FULL, ARM, GRID, INK, LW, MS, MUTED, WL, style, tag  # noqa: E402,F401  (rcParams set on import)

RUNS = os.environ.get("ABL_RUNS", os.path.join(ABL, "runs_noshrink"))
COST_RUNS = os.environ.get("ABL_COST_RUNS", os.path.join(ABL, "runs_noshrink_cost"))
FIGS = os.environ.get("ABL_FIGS", os.path.join(ABL, "figures_noshrink"))
PDF = "--pdf" in sys.argv or os.environ.get("ABL_PDF") == "1"
# accuracy percentile of every q-error panel: --metric p99 (or ABL_METRIC=p99) redraws the p95 panels with p99 and saves
# the figure as <name>_p99; p95 is the default and keeps the plain name
METRIC = (sys.argv[sys.argv.index("--metric") + 1] if "--metric" in sys.argv else os.environ.get("ABL_METRIC", "p95"))
assert METRIC in ("p50", "p95", "p99", "max"), f"--metric {METRIC}: expected p50, p95, p99 or max"
SUFFIX = "" if METRIC == "p95" else f"_{METRIC}"
SEEDS = (1234, 1, 2)                      # the reference is built on all three; every other arm on 1234 only
COST_KEYS = ("ms_mean", "ms_p50", "ms_p95", "ms_p99", "ms_max")
COST_META = ("setup_s", "load_s", "gpu_peak_mb")

# the six acyclic workloads, in the fixed order (and colours) of fig_ablation.WL
CELLS = [("tpch_unif", "tree_only", "TPC-H-unif"), ("tpch_skew", "template", "TPC-H-skew"),
         ("tpch_skew", "corrpair", "TPC-H-skew corr."), ("stats", "ins_heavy", "STATS-CEB"),
         ("imdb", "job_light", "JOB-light"), ("tpcds", "evaluated", "TPC-DS")]


def save(fig, name, out=None):
    """<out>/<name>.png (220 dpi), and <name>.pdf when PDF is on."""
    from matplotlib import pyplot as plt
    out = out or FIGS
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name + SUFFIX)
    fig.savefig(p + ".png", dpi=220)
    if PDF:
        fig.savefig(p + ".pdf")
    plt.close(fig)
    print(f"[fig] {p}.png" + (" + .pdf" if PDF else ""))


@lru_cache(maxsize=None)
def distorted():
    """{(arm folder, dataset, seed)} of benches in <RUNS> timed inside a window of <COST_RUNS>/SOURCE.txt (a shared
    GPU). Their timings are usable only once re-measured."""
    import ast
    import datetime as dt
    src = os.path.join(COST_RUNS, "SOURCE.txt")
    if not os.path.exists(src):
        return frozenset()
    line = next(x for x in open(src) if x.startswith("windows "))
    fmt = "%Y-%m-%d %H:%M:%S"
    win = [(dt.datetime.strptime(a, fmt), dt.datetime.strptime(b, fmt)) for a, b in ast.literal_eval(line[len("windows "):])]
    last = {}
    for r in (x.rstrip("\n").split("\t") for x in open(os.path.join(RUNS, "JOBS.tsv"))):
        if len(r) >= 9 and r[2] == "bench" and r[7] == "ok":
            arm = r[3] + (f"@ks{float(r[6]):g}" if r[6] else "")
            last[(arm, r[4], int(r[5].split(",")[0]))] = (dt.datetime.strptime(r[0], fmt), float(r[8]))
    return frozenset(k for k, (t, secs) in last.items() if any(t > a and t - dt.timedelta(seconds=secs) < b for a, b in win))


def _path(root, arm, d, w, seed, ext):
    return os.path.join(root, arm, "bench", f"{d}_s{seed}__{w}.{ext}")


@lru_cache(maxsize=None)
def load(arm, d, w, seed=1234):
    """Summary dict of one bench cell, or None if it was not run. Adds ``cost_from``: 'rerun' (re-measured timing),
    'original', or 'pending' (timed on a shared GPU and not re-measured yet: its timing is not to be trusted)."""
    p = _path(RUNS, arm, d, w, seed, "json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    s = dict(r["summary"], **{k: r.get(k) for k in COST_META + ("ckpt_mb", "key_mb", "commit")})
    s["cost_from"] = "pending" if (arm, d, seed) in distorted() else "original"
    q = _path(COST_RUNS, arm, d, w, seed, "json")
    if os.path.isfile(q) and not os.path.islink(q):
        a = np.load(_path(RUNS, arm, d, w, seed, "npz"))["est"]
        b = np.load(_path(COST_RUNS, arm, d, w, seed, "npz"))["est"]
        if not np.array_equal(a, b):
            raise RuntimeError(f"re-measured {q} has different estimates from the original; refusing to mix them")
        rc = json.load(open(q))
        s.update({k: rc["summary"][k] for k in COST_KEYS}, **{k: rc.get(k) for k in COST_META})
        s["cost_from"] = "rerun"
    # model size from the build record (arms that build a model; read-time arms have no models/ folder)
    tj = os.path.join(RUNS, arm, "models", f"{d}_s{seed}.train.json")
    if os.path.exists(tj):
        t = json.load(open(tj))
        s.update(net_mb=t.get("net_mb"), n_params=t.get("n_params"), build_commit=t.get("commit"))
    # latency over the queries that read a copula pair (pairs_active > 0), from the per-query file the timing came from
    z = np.load(_path(COST_RUNS if s["cost_from"] == "rerun" else RUNS, arm, d, w, seed, "npz"))
    act = z["pairs_active"] > 0
    s["n_act"], s["act_share"] = int(act.sum()), float(act.mean())
    s["act_ms_mean"] = float(z["ms"][act].mean()) if act.any() else None
    s["act_ms_p50"] = float(np.median(z["ms"][act])) if act.any() else None
    return s


def seed_range(arm, d, w, key):
    """(min, max) of ``key`` over the seeds this arm was built on, or None if fewer than two exist."""
    v = [r[key] for r in (load(arm, d, w, s) for s in SEEDS) if r is not None and r.get(key) is not None]
    return (min(v), max(v)) if len(v) > 1 else None


def log_axis(ax, lo, hi, ticks=(1, 1.5, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000) + tuple(10.0 ** e for e in range(4, 16))):
    """Log y axis with plain-number ticks between lo and hi."""
    ax.set_yscale("log"); ax.set_ylim(lo, hi)
    t = [x for x in ticks if lo <= x <= hi]
    if len(t) > 6:
        t = [x for x in t if np.log10(x) % 1 == 0 or x in (2, 5, 20, 50)]
    if len(t) > 8:                                          # many decades: every other one, as powers of ten
        t = [x for x in t if np.log10(x) % 1 == 0][::2]
    ax.set_yticks(t); ax.set_yticklabels([f"{x:g}" if x < 1e4 else f"$10^{{{int(round(np.log10(x)))}}}$" for x in t]); ax.minorticks_off()


# ------------------------------------------------------------------------------------------- line graphs over settings
SIZE_KEYS = ("ckpt_mb", "net_mb", "key_mb", "gpu_peak_mb")
YLABEL = dict(ckpt_mb="MB", net_mb="MB", key_mb="MB", gpu_peak_mb="MB", p50="median q-error (log)", p95="p95 q-error (log)", p99="p99 q-error (log)", max="max q-error (log)",
              ms_mean="ms per query, mean", act_ms_mean="ms per pair query, mean", act_ms_p50="ms per pair query, p50", ms_p50="ms per query, p50", ms_p95="ms per query, p95", ms_p99="ms per query, p99")


def draw_settings(ax, settings, key="p95", default=None, extra=None, ycap=100.0, cells=CELLS, title=None, xlabel=None,
                  ylabel=None, ls="-", hollow=False, log=None, overlay=False):
    """One line per workload across ``settings`` = [(tick label, arm), ...], evenly spaced in that order.

    ``key``      a q-error column (p50/p95/p99/max: log axis from 1, capped) or a latency column (ms_*: linear from 0).
    ``default``  tick label of the shipped setting: grey vertical line, and the min-max of ``key`` over the reference's
                 three seeds as a short tick beside its point.
    ``extra``    (tick label, arm, ...) drawn as a hollow marker just right of that tick, off the line.
    ``log``      force a log (True) or linear (False) y axis; default: log for q-error, linear from 0 for cost and size.
    ``overlay``  a second series on an axis already drawn: the y range grows to cover both, never shrinks.
    An arm name that has no run folder (e.g. "-") leaves that tick empty, so two series can share one tick list.
    A q-error above ``ycap`` is drawn at the cap as an upward triangle labelled with its order of magnitude. A latency
    whose timing awaits re-measuring (load(...)["cost_from"] == "pending") is marked with an asterisk.
    Returns {"capped": [(workload, arm, value)], "pending": [(workload, arm)]}.
    """
    if key == "p95":                                        # the figure's accuracy percentile (--metric)
        key = METRIC
    if key in ("p99", "max") and ycap == 100.0:              # tails run higher: cap later
        ycap = 1000.0
    if title:
        title = title.replace("p95", METRIC)
    prev_ylim = ax.get_ylim() if overlay else None
    cost = key in COST_KEYS or key.startswith("act_ms") or key in SIZE_KEYS
    cap = np.inf if cost else ycap
    pos = {lab: i for i, (lab, _) in enumerate(settings)}
    hi, out = (0.0 if cost else 1.0), dict(capped=[], pending=[])

    def mark_pending(x, v, r, n, arm):
        if cost and r["cost_from"] == "pending":
            ax.annotate("*", (x, v), xytext=(3, 1), textcoords="offset points", fontsize=8, color=INK, ha="left", va="bottom")
            out["pending"].append((n, arm))

    for d, w, n in cells:
        rows = [(pos[lab], arm, load(arm, d, w)) for lab, arm in settings]
        rows = [(x, arm, r) for x, arm, r in rows if r is not None and r.get(key) is not None]
        if len(rows) < 2:
            continue
        c, m = WL[f"{d}/{w}"]
        xs = np.array([x for x, _, _ in rows]); ys = np.array([r[key] for _, _, r in rows]); yc = np.minimum(ys, cap)
        ax.plot(xs, yc, color=c, lw=LW, ls=ls, zorder=3)
        mk = dict(mfc="white", mec=c, mew=0.9) if hollow else dict(mec="white", mew=0.5)
        ax.plot(xs[ys <= cap], yc[ys <= cap], color=c, marker=m, ls="none", ms=MS, zorder=4, **mk)
        for x, v in zip(xs[ys > cap], ys[ys > cap]):
            ax.plot(x, cap, color=c, marker="^", ls="none", ms=MS + 0.6, mec="white", mew=0.5, zorder=4, clip_on=False)
            ax.annotate(f"$10^{{{int(np.floor(np.log10(v)))}}}$", (x, cap), xytext=(5, -1), textcoords="offset points",
                        ha="left", va="center", fontsize=5.5, color=MUTED)
            out["capped"].append((n, settings[int(x)][1], v))
        for (x, arm, r), v in zip(rows, yc):
            mark_pending(x, v, r, n, arm)
        hi = max(hi, yc.max())
        if default is not None:
            rg = seed_range("ref", d, w, key)
            if rg and rg[1] > rg[0]:
                ax.plot([pos[default] - 0.1] * 2, rg, color=c, lw=0.9, zorder=3, solid_capstyle="butt")
        if extra is not None:
            r = load(extra[1], d, w)
            if r is not None:
                v = min(r[key], cap)
                ax.plot(pos[extra[0]] + 0.18, v, marker=m, mfc="white", mec=c, mew=0.9, ms=MS, ls="none", zorder=4)
                mark_pending(pos[extra[0]] + 0.18, v, r, n, extra[1])
                hi = max(hi, v)
    if default is not None:
        ax.axvline(pos[default], color="#9a9a9a", lw=0.6, zorder=2)
    if cost and log:
        import matplotlib.ticker as mt
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mt.LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_locator(mt.NullLocator())
    elif cost:
        ax.set_ylim(0, hi * 1.12)
    else:
        ax.axhline(1.0, color=MUTED, lw=0.6, zorder=2)
        log_axis(ax, 1.0, hi * 1.5)
    if overlay and prev_ylim is not None:
        ax.set_ylim(min(prev_ylim[0], ax.get_ylim()[0]), max(prev_ylim[1], ax.get_ylim()[1]))
    ax.set_xticks(range(len(settings))); ax.set_xticklabels([lab for lab, _ in settings])
    ax.set_xlim(-0.3, len(settings) - 0.6 if extra is None else len(settings) - 0.5)
    style(ax, title, xlabel=xlabel, ylabel=ylabel or YLABEL.get(key, key))
    return out


def wl_legend(fig, cells=CELLS, **kw):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=WL[f"{d}/{w}"][0], marker=WL[f"{d}/{w}"][1], lw=LW, ms=MS, mew=0, label=n) for d, w, n in cells]
    return fig.legend(handles=hs, frameon=False, handlelength=1.6, columnspacing=1.0, handletextpad=0.4, **kw)


FOOT = "Seed 1234, code ed2b4fe / 9d3dc3a (same flocore/, shrinkage removed). Grey line: the default; short tick beside it: min-max over seeds 1234, 1, 2 (where visible)."
FOOT_LAT = ("Latency: GPU (L40S), every query of the workload; timings from the shared-GPU window re-measured on an idle GPU "
            "(runs_noshrink_cost).")
FOOT_PENDING = " *: timing taken on the shared GPU, not re-measured yet."


def panels(draws, name, foot=FOOT, width=None, height=None, cells=CELLS, pad_in=0.0):
    """Panels in a grid: ``draws`` = [draw, ...] (one row) or [[draw, ...], ...] (rows); each draw(ax) returns the result
    of draw_settings or None. The legend of ``cells`` above, a footnote below (an asterisk note is added if any latency
    drawn is pending), saved as <FIGS>/<name>. Margins are fixed in inches, so any grid size keeps the same look.
    ``pad_in``: extra inches under every row (rotated tick labels)."""
    from matplotlib import pyplot as plt
    rows = draws if isinstance(draws[0], (list, tuple)) else [draws]
    nr, nc = len(rows), max(len(r) for r in rows)
    pending = []
    W = width or 3.5 * nc
    import textwrap                                         # wrap the footnote to the figure width (5 pt serif: ~25 chars/inch)
    foot = "\n".join(textwrap.fill(line, width=int(W * 25.5)) for line in foot.split("\n"))
    n_foot = foot.count("\n") + 1 + 1                     # one spare line for the asterisk note
    top_in, bot_in, row_in = 0.42, 0.42 + 0.085 * n_foot + pad_in, 2.0
    gap_in = 0.45 + pad_in
    H = height or top_in + bot_in + row_in * nr + gap_in * (nr - 1)
    fig, axs = plt.subplots(nr, nc, figsize=(W, H), squeeze=False)
    for ri, row in enumerate(rows):
        for ci in range(nc):
            if ci >= len(row):
                axs[ri][ci].axis("off"); continue
            pending += (row[ci](axs[ri][ci]) or {}).get("pending", [])
    if pending:
        foot += "\n" + FOOT_PENDING.strip()
        print(f"[fig] {name}: timing not re-measured yet for {sorted(set(pending))}")
    wl_legend(fig, cells=cells, loc="upper center", ncol=len(cells) if (nc > 1 or len(cells) <= 4) else 3, bbox_to_anchor=(0.5, 1.0), fontsize=6.3)
    fig.text(0.01, 0.06 / H, foot, ha="left", va="bottom", fontsize=5.0, color=MUTED, linespacing=1.35)
    fig.subplots_adjust(left=0.55 / W, right=1 - 0.08 / W, bottom=bot_in / H, top=1 - (top_in + (0.18 if (nc == 1 and len(cells) > 4) else 0)) / H,
                        wspace=0.28, hspace=gap_in / row_in * 1.6)
    save(fig, name, FIGS)


def single_panel(draw, name, foot=FOOT, width=3.4, height=None, cells=CELLS):
    panels([draw], name, foot=foot, width=width, height=height, cells=cells)


# workloads where >= 10 % of the queries read a copula pair: the study's rule for flow settings (README.md)
FLOW_CELLS = [c for c in CELLS if c[0] in ("tpch_skew", "stats", "tpcds")]
FOOT_FLOW = ("Seed 1234, code ed2b4fe / 9d3dc3a (same flocore/). One trained model per dataset, read with each setting. Grey line: the default; short tick beside it: "
             "min-max over seeds 1234, 1, 2 (where visible).\nPair queries (read a copula pair): TPC-H-unif 6 of 323, TPC-H-skew 100 of 393, "
             "TPC-H-skew corr. 120 of 150, STATS-CEB 1150 of 2603, JOB-light 32 of 766, TPC-DS 116 of 389.")
FOOT_BUILD = ("Seed 1234, code ed2b4fe / 9d3dc3a (same flocore/). Each setting is a separately trained model (one seed), so differences "
              "include retraining noise. Grey line: the default; short tick beside it: its min-max over seeds 1234, 1, 2. "
              "A workload is drawn where at least two settings were run.")
FOOT_COMMIT = "Code: ed2b4fe for the default, 9d3dc3a for later arms; flocore/ is identical in both."
