"""Scalability figure (paper Sec. 7.7, \\label{fig:scaleall}) drawn in Ipe, from graphs/data/scale_all.json.

    .venv/bin/python graphs/scale_all_ipe.py               # writes graphs/figures/scale_all_ipe.pdf (Ipe-editable)
    .venv/bin/python graphs/scale_all_ipe.py --ipe x.ipe   # writes only the Ipe XML

The Ipe port of graphs/scale_all_fig.py (matplotlib): the same 4 x 4 panels, data, colours, markers, line styles, axis
ranges and annotations. Default: the ablation overview's shape, 504.4 x 224.2 bp (\\textwidth, h:w = 4:9): the swept quantity
and unit in each panel title, no axis labels, each row's legend in one strip above it, short panels with every other y
tick. --tall: the matplotlib figure's shape (518.4 x 504 bp -> 504.4 x 490.4 bp) with axis labels and in-panel legends.
Text 5.2-7 pt with the paper's fonts from ipe/flocore.isy. Reads only the JSON that
graphs/scale_all_extract.py writes from the runs; nothing is run. Re-running overwrites hand edits made in Ipe.
"""
import argparse
import json
import math
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ipe_draw as D  # noqa: E402

W = 504.4
H_TALL = round(W * 504 / 518.4, 1)                    # --tall: the matplotlib figure's shape, axis labels and in-panel legends
H_COMPACT = round(W * 4 / 9, 1)                       # default: the ablation overview's shape (h:w = 4:9)
H = H_COMPACT
COMPACT = True
NARROW = False                                        # --width below 450 bp: short titles, legend strips wrap to two lines
SHORT = False                                         # --bottom-legend: very short panels, at most about three y ticks
CTN = dict(a="chain: p95", b="chain: latency (ms)", c="TPC-DS: p95", d="TPC-DS: latency (ms)", e="width $w$: p95",
           f="width $w$: latency (ms)", g="width $w$: build (min)", h="width $w$: size (MB)", i="keys: p95",
           j="keys: latency (ms)", k="keys: build (min)", l="keys: size (MB)", m="DB GB: p99", n="DB GB: latency (ms)",
           o="DB GB: build (min)", p="DB GB: memory (GB)")
# compact titles: the swept quantity and the measure (with unit); legends and notes go to one strip above each row
CT = dict(a="chain tables: p95 q-error", b="chain tables: latency (ms)", c="TPC-DS tables: p95 q-error",
          d="TPC-DS tables: latency (ms)", e="key width $w$: p95 q-error", f="key width $w$: latency (ms)",
          g="key width $w$: build (min)", h="key width $w$: size (MB)", i="distinct keys: p95 q-error",
          j="distinct keys: latency (ms)", k="distinct keys: build (min)", l="distinct keys: size (MB)",
          m="DB size (GB): p99 q-error", n="DB size (GB): latency (ms)", o="DB size (GB): build (min)",
          p="DB size (GB): memory (GB)")


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


BLUE, GREEN, VERM, PURPLE, GREY, AMBER = map(hexrgb, ("#0072B2", "#009E73", "#D55E00", "#CC79A7", "#8a8a8a", "#E69F00"))
GRID, AXIS, TICKC = (0.9, 0.9, 0.9), (0.2, 0.2, 0.2), (0.15, 0.15, 0.15)
VARIANTS = [("A", BLUE, "o", "-", False, "depth only"), ("B2", VERM, "^", "-", False, "predicates on added tables")]
SHAPES = [("pair", BLUE, "o", "-", False, "single composite-key join"),
          ("chainA", GREEN, "s", "--", True, "full nested chain"),
          ("chainB", VERM, "^", "-", False, "full nested chain + predicates")]
DASH = {"--": "[2.4 1.6] 0", ":": "[0.5 1.3] 0"}
PEN = 1.2
FS = 1.0                                              # --font-scale: multiplies every text size


def fs(size, s):
    """LaTeX text at an absolute size (pt)."""
    size = round(size * FS, 2)
    return f"\\fontsize{{{size}}}{{{size + 1}}}\\selectfont {s}"


def tw(s, size):
    """Estimated width (bp) of plain text at ``size`` pt in Libertine (for legend placement)."""
    return sum(0.80 if c.isupper() else 0.48 if c.islower() or c.isdigit() else 0.30 for c in s) * size * FS


class Ax:
    """A plot box at (x0, y0), w x h bp, with linear or log axes, drawn straight into the Ipe page."""

    def __init__(self, x0, y0, w, h, xlim, ylim, xlog=False, ylog=False):
        self.x0, self.y0, self.w, self.h, self.xlim, self.ylim, self.xlog, self.ylog = x0, y0, w, h, xlim, ylim, xlog, ylog

    def X(self, v):
        a, b = self.xlim
        t = (math.log10(v) - math.log10(a)) / (math.log10(b) - math.log10(a)) if self.xlog else (v - a) / (b - a)
        return self.x0 + t * self.w

    def Y(self, v):
        a, b = self.ylim
        t = (math.log10(v) - math.log10(a)) / (math.log10(b) - math.log10(a)) if self.ylog else (v - a) / (b - a)
        return self.y0 + t * self.h

    def frame(self, title, xlabel, xticks, yticks, one=False):
        tick = 6
        if COMPACT:
            title = f"({title[1]}) " + (CTN if NARROW else CT)[title[1]]
            tick = 5.6
            if len(yticks) >= (4 if SHORT else 5):    # short panels: every other y tick
                yticks = yticks[::2]
        for v, lab in xticks:
            D.line(self.X(v), self.y0, self.X(v), self.y0 + self.h, stroke=D.rgb(GRID), pen=0.3)
            D.line(self.X(v), self.y0, self.X(v), self.y0 - 1.8, stroke=D.rgb(AXIS), pen=0.5)
            D.text(self.X(v), self.y0 - 2.8, fs(tick, lab), size="normal", ha="center", va="top", color=D.rgb(TICKC))
        for v, lab in yticks:
            D.line(self.x0, self.Y(v), self.x0 + self.w, self.Y(v), stroke=D.rgb(GRID), pen=0.3)
            D.line(self.x0 - 1.8, self.Y(v), self.x0, self.Y(v), stroke=D.rgb(AXIS), pen=0.5)
            D.text(self.x0 - 2.8, self.Y(v), fs(tick, lab), size="normal", ha="right", va="center", color=D.rgb(TICKC))
        if one:
            D.line(self.x0, self.Y(1.0), self.x0 + self.w, self.Y(1.0), stroke=D.rgb(GREY), pen=0.65)
        D.line(self.x0, self.y0, self.x0, self.y0 + self.h, stroke=D.rgb(AXIS), pen=0.65)
        D.line(self.x0, self.y0, self.x0 + self.w, self.y0, stroke=D.rgb(AXIS), pen=0.65)
        D.text(self.x0, self.y0 + self.h + 3.0, fs(6.4 if COMPACT else 7, title), size="normal", ha="left", va="baseline")
        if not COMPACT:
            D.text(self.x0 + self.w / 2, self.y0 - 10.5, fs(6.6, xlabel), size="normal", ha="center", va="top")

    def plot(self, xs, ys, color, mk, ls="-", hollow=False, r=1.65, mcolor=None):
        pts = [(self.X(x), self.Y(y)) for x, y in zip(xs, ys)]
        D.poly(pts, stroke=D.rgb(color), pen=PEN, dash=DASH.get(ls))
        for px, py in pts:
            marker(px, py, mk, mcolor or color, hollow, r)

    def ref(self, xs, ys, color=GREY, ls=":"):
        D.poly([(self.X(x), self.Y(y)) for x, y in zip(xs, ys)], stroke=D.rgb(color), pen=0.6, dash=DASH.get(ls))

    def note(self, fx, fy, s, ha="right"):
        if COMPACT:
            return
        D.text(self.x0 + fx * self.w, self.y0 + fy * self.h, fs(5.8, s), size="normal", ha=ha, va="baseline", color=D.rgb(GREY))

    def label(self, x, y, s, dy):
        D.text(self.X(x), self.Y(y) + (dy * 0.75 if COMPACT else dy), fs(5.4 if COMPACT else 5.8, s), size="normal", ha="center", va="bottom" if dy > 0 else "top",
               color=D.rgb(GREY))

    def legend(self, entries, loc="upper left", lift=0.0):
        """entries: (label, color, marker, ls, hollow[, marker colour]). Stacked rows of handle + text inside the box."""
        if COMPACT:
            return
        size, row, hw = 5.8, 7.0, 11.0
        n = len(entries)
        if loc == "upper left":
            x, y = self.x0 + 3.0, self.y0 + self.h - 4.0
        else:                                         # lower right
            x = self.x0 + self.w - 2.0 - hw - 2.5 - max(tw(e[0], size) for e in entries)
            y = self.y0 + 3.5 + lift * self.h + (n - 1) * row
        for k, e in enumerate(entries):
            lab, color, mk, ls, hollow = e[:5]
            yy = y - k * row
            D.line(x, yy, x + hw, yy, stroke=D.rgb(color), pen=PEN, dash=DASH.get(ls))
            marker(x + hw / 2, yy, mk, e[5] if len(e) > 5 else color, hollow, 1.5)
            D.text(x + hw + 2.5, yy, fs(size, lab), size="normal", ha="left", va="center")


def item_w(it):
    return (0.9 * tw(it, 5.8) if isinstance(it, str) else 12.5 + 0.9 * tw(it[0], 5.8)) + 8.0


def strip(y, items, right=None, draw=True):
    """One-line legend of a row (compact mode): items are (label, color, marker, ls, hollow) or plain text strings;
    left-aligned at the figure's left margin, or ending at x = ``right``. Returns the number of lines used
    (``draw=False``: only counts them)."""
    lines = 1
    x = 18.0 if right is None else right - sum(item_w(it) for it in items) + 8.0
    for it in items:
        if it == "\n":                                # forced line break (keeps a legend group on one line)
            x, y, lines = 18.0, y - 7.0 * FS, lines + 1
            continue
        if x + item_w(it) - 8.0 > W - 2.0:            # narrow figure: continue on a second line
            x, y, lines = 18.0, y - 7.0 * FS, lines + 1
        if not draw:
            x += item_w(it)
            continue
        if isinstance(it, str):
            D.text(x, y, fs(5.8, it), size="normal", va="center", color=D.rgb(GREY))
            x += 0.9 * tw(it, 5.8) + 8.0
            continue
        lab, color, mk, ls, hollow = it[:5]
        D.line(x, y, x + 10, y, stroke=D.rgb(color), pen=PEN, dash=DASH.get(ls))
        if mk:
            marker(x + 5, y, mk, it[5] if len(it) > 5 else color, hollow, 1.45)
        D.text(x + 12.5, y, fs(5.8, lab), size="normal", va="center")
        x += 12.5 + 0.9 * tw(lab, 5.8) + 8.0
    return lines


# --bottom-legend: every row's entries in one legend under the figure, each group led by its panel letters
LEGEND_BOTTOM = [
    "(a--d)", ("depth only", BLUE, "o", "-", False), ("predicates on added tables", VERM, "^", "-", False),
    "(e--l)", (SHAPES[0][5], BLUE, "o", "-", False), (SHAPES[1][5], GREEN, "s", "--", True), (SHAPES[2][5], VERM, "^", "-", False),
    ("(g, h) model of both nested chains", VERM, "s", "-", False, GREEN), "(h, l) number = copula nets",
    "\n", "(p)", ("build peak RAM", GREEN, "o", "-", False), ("GPU peak at inference", PURPLE, "D", "-", False),
    ("checkpoint file", VERM, "^", "-", False)]

ROW_LEGENDS = [
    [(lab, c, m, ls, hol) for _, c, m, ls, hol, lab in VARIANTS],
    [(lab, c, m, ls, hol) for _, c, m, ls, hol, lab in SHAPES]
    + [("(g, h) model of both nested chains", VERM, "s", "-", False, GREEN), "(h) number = copula nets"],
    [(SHAPES[0][5], BLUE, "o", "-", False), "(l) number = copula nets"],
    [("(p) build peak RAM", GREEN, "o", "-", False), ("GPU peak at inference", PURPLE, "D", "-", False),
     ("checkpoint file", VERM, "^", "-", False)],
]


def marker(x, y, shape, c, hollow=False, r=1.65):
    kw = dict(fill="white", stroke=D.rgb(c), pen=0.75) if hollow else dict(fill=D.rgb(c), stroke=D.rgb(c), pen=0.3)
    if shape == "o":
        D.circle(x, y, r, **kw)
    elif shape == "s":
        D.rect(x - 0.9 * r, y - 0.9 * r, 1.8 * r, 1.8 * r, **kw)
    elif shape == "^":
        D.poly([(x - 1.05 * r, y - 0.85 * r), (x + 1.05 * r, y - 0.85 * r), (x, y + 1.1 * r)], closed=True, **kw)
    elif shape == "D":
        D.poly([(x, y - 1.2 * r), (x + 0.95 * r, y), (x, y + 1.2 * r), (x - 0.95 * r, y)], closed=True, **kw)


def padded(lo, hi, frac=0.05):
    d = (hi - lo) * frac
    return lo - d, hi + d


def nice_top(vmax, step):
    return math.ceil(vmax * 1.05 / step) * step


def ticks(vals, fmt="{:g}"):
    return [(v, fmt.format(v)) for v in vals]


LOG3 = [(1e3, "$10^3$"), (1e4, "$10^4$"), (1e5, "$10^5$"), (1e6, "$10^6$")]
GB = ticks([1, 3, 10, 30])


# ------------------------------------------------------------------------------------------------ rows
def row_joins(axs, J):
    for j, (ds, name) in enumerate((("synthetic", "synthetic chain"), ("tpcds", "TPC-DS star"))):
        q, lat = axs[2 * j], axs[2 * j + 1]
        xt = [2, 5, 10, 15, 20] if ds == "synthetic" else [2, 4, 6, 8, 10]
        allx = [p["n_tables"] for v in J[ds].values() for p in v]
        xlim = padded(min(allx), max(allx))
        qmax = max(p["q_p95"] for v in J[ds].values() for p in v)
        q.xlim, q.ylim = xlim, (0.98, max(1.3, qmax * 1.02))
        lmax = max(p["ms_mean"] for v in J[ds].values() for p in v)
        step = 20 if lmax > 30 else 5
        lat.xlim, lat.ylim = xlim, (0, max(lmax * 1.05, step))
        q.frame(f"({'ac'[j]}) p95 q-error", f"tables, {name}", ticks(xt), ticks([1.0, 1.1, 1.2, 1.3], "{:.1f}"), one=True)
        lat.frame(f"({'bd'[j]}) latency (ms)", f"tables, {name}", ticks(xt),
                  ticks([v for v in range(0, int(lat.ylim[1]) + 1, step)]))
        for v, c, m, ls, hol, lab in VARIANTS:
            pts = J[ds][v]; x = [p["n_tables"] for p in pts]
            q.plot(x, [p["q_p95"] for p in pts], c, m, ls, hol, r=1.2)
            lat.plot(x, [p["ms_mean"] for p in pts], c, m, ls, hol, r=1.2)
    axs[1].legend([(lab, c, m, ls, hol) for _, c, m, ls, hol, lab in VARIANTS])


def row_keys(axs, cells, xof, xlab, logx, tags, legend, shapes=SHAPES):
    x = [xof(c) for c in cells]
    if logx:
        xlim, xt = (6e2, 1.7e6), LOG3
    else:
        xlim, xt = padded(min(x), max(x)), ticks(x)
    for a_, yl in zip(axs, ((1.0, 3.0), (0, 19), (0, 1.5), (0, 18))):
        a_.xlim, a_.ylim, a_.xlog = xlim, yl, logx
    axs[0].frame(f"({tags[0]}) p95 q-error", xlab, xt, ticks([1.0, 1.5, 2.0, 2.5, 3.0], "{:.1f}"), one=True)
    axs[1].frame(f"({tags[1]}) latency (ms)", xlab, xt, ticks([0, 5, 10, 15]))
    axs[2].frame(f"({tags[2]}) build time (min)", xlab, xt, ticks([0.0, 0.5, 1.0, 1.5], "{:.1f}"))
    axs[3].frame(f"({tags[3]}) model size (MB)", xlab, xt, ticks([0, 5, 10, 15]))
    for sh, c, m, ls, hol, lab in shapes:
        axs[0].plot(x, [r[sh]["q_p95"] for r in cells], c, m, ls, hol)
        axs[1].plot(x, [r[sh]["ms_p50"] for r in cells], c, m, ls, hol)
    # One model per x serves the query shapes, so build time and size are per model: the two-table model is the single
    # composite-key join's (its blue line), the all-tables model serves both nested chains (red line, green squares).
    BOTH = dict(color=VERM, mk="s", mcolor=GREEN)
    if "pair_build" in cells[0]:                      # both builds were run
        axs[2].plot(x, [r["build_wall_s"] / 60 for r in cells], BOTH["color"], BOTH["mk"], mcolor=BOTH["mcolor"])
        axs[2].plot(x, [r["pair_build"]["build_wall_s"] / 60 for r in cells], BLUE, "o")
        axs[3].plot(x, [r["model_mb"] for r in cells], BOTH["color"], BOTH["mk"], mcolor=BOTH["mcolor"])
        axs[3].plot(x, [r["pair_build"]["model_mb"] for r in cells], BLUE, "o")
        notes = [(r, r, 3.2) for r in cells] + [(r, r["pair_build"], -3.6) for r in cells if r["model_mb"] - r["pair_build"]["model_mb"] > 0.5]
        build_leg = size_leg = [("both nested chains", VERM, "s", "-", False, GREEN),
                                ("single composite-key join", BLUE, "o", "-", False)]
    else:                                             # the cells themselves are the single join's two-table builds
        axs[2].plot(x, [r["build_wall_s"] / 60 for r in cells], BLUE, "o")
        axs[3].plot(x, [r["model_mb"] for r in cells], BLUE, "o")
        notes = [(r, r, 3.2) for r in cells]
        build_leg = size_leg = [("single composite-key join", BLUE, "o", "-", False)]
    for r, b, dy in notes:                            # the number of copula nets explains every step in build time and size
        axs[3].label(xof(r), b["model_mb"], str(b["n_nets"]), dy)
    axs[1].legend([(lab, c, m, ls, hol) for _, c, m, ls, hol, lab in shapes])
    axs[2].legend(build_leg, "lower right")
    axs[3].legend(size_leg, "lower right", lift=0.11 if legend else 0.0)
    if legend:
        axs[3].note(0.98, 0.05, "point label = copula nets")


def row_size(axs, S, tags):
    xlab = "database size (GB)"                       # the TPC-H scale factor = nominal raw data size in GB
    x = [r["sf"] for r in S]
    for a_ in axs:
        a_.xlim, a_.xlog = (0.75, 40), True
    q, lat, bt, mem = axs
    q.ylim = (0.95, 1.75)
    q.frame(f"({tags[0]}) p99 q-error", xlab, GB, ticks([1.0, 1.2, 1.4, 1.6], "{:.1f}"), one=True)
    q.plot(x, [r["tree"]["q_p99"] for r in S], BLUE, "o")      # (m)-(o): one series, one colour
    lat.ylim, lat.ylog = (0.3, 100), True
    lat.frame(f"({tags[1]}) latency per query (ms)", xlab, GB, ticks([1, 10, 100]))
    rr = [r for r in S if "gpu_ms_mean" in r["tree"]]  # an engine that ran out of memory at an arm has no point there
    lat.plot([r["sf"] for r in rr], [r["tree"]["gpu_ms_mean"] for r in rr], BLUE, "o")
    bt.ylim, bt.ylog = (1, 60), True
    bt.frame(f"({tags[2]}) build time (min)", xlab, GB, ticks([1, 3, 10, 30]))
    bt.plot(x, [r["build_wall_s"] / 60 for r in S], BLUE, "o")
    mem.ylim, mem.ylog = (0.005, 3000), True
    mem.frame(f"({tags[3]}) memory, size (GB)", xlab, GB, ticks([0.01, 0.1, 1, 10, 100]))
    mem.plot(x, [r["build_peak_rss_gb"] for r in S], GREEN, "o")
    gb = [r for r in S if "bench_gpu_mb_tree" in r]
    mem.plot([r["sf"] for r in gb], [r["bench_gpu_mb_tree"] / 1024 for r in gb], PURPLE, "D")
    mem.plot(x, [r["ckpt_mb"] / 1024 for r in S], VERM, "^")
    mem.legend([("build peak RAM", GREEN, "o", "-", False), ("GPU peak at inference", PURPLE, "D", "-", False),
                ("checkpoint file", VERM, "^", "-", False)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(HERE / "data" / "scale_all.json"))
    ap.add_argument("--ipe", help="write only the Ipe XML to this path")
    ap.add_argument("--tall", action="store_true", help="the matplotlib figure's shape with axis labels and in-panel legends")
    ap.add_argument("--out", help="default graphs/figures/scale_all_ipe.pdf (--tall: scale_all_ipe_tall.pdf)")
    ap.add_argument("--width", type=float, help="compact layout at this width (bp); below 450: short titles, two-line legends")
    ap.add_argument("--height", type=float, help="compact layout height (bp), with --width")
    ap.add_argument("--bottom-legend", action="store_true", help="compact: one legend under the figure instead of a strip "
                    "above each row (for short figures, e.g. --width 330.4 --height 165.2)")
    ap.add_argument("--no-notes", action="store_true", help="drop '(g, h) model of both nested chains' and '(h) number = "
                    "copula nets' from the row-2 legend (explain them in the caption) so it fits one line when narrow")
    ap.add_argument("--font-scale", type=float, default=1.0, help="multiply every text size (e.g. 1.15)")
    a = ap.parse_args()
    J = json.load(open(a.data))
    global H, COMPACT, W, NARROW, SHORT, FS
    FS = a.font_scale
    grow = FS - 1.0                                    # extra text height takes room from the plot boxes
    COMPACT = not a.tall
    H = H_COMPACT if COMPACT else H_TALL
    if COMPACT and a.width:
        W = a.width
        H = a.height or round(W * 4 / 9, 1)
        NARROW = W < 450
    if COMPACT and a.bottom_legend:
        SHORT = True
        n_leg = strip(0.0, LEGEND_BOTTOM, draw=False)
        left, right, top, legend_h = 18.0 + 4 * grow, 3.0, 0.5, 3.0 + 7.0 * FS * n_leg
        cw, ch = (W - left - right) / 4, (H - top - legend_h) / 4
        pw, ph, lift = cw - 21.0 - 6 * grow, ch - 17.5 - 14 * grow, 8.0 + 5 * grow           # title above, ticks below
        strip(legend_h - 0.5 - 4.0 * FS, LEGEND_BOTTOM)               # wraps onto as many lines as the width needs
    elif COMPACT:
        left, right, top, bottom = 18.0 + 4 * grow, 3.0, 0.5, 0.5
        cw, ch = (W - left - right) / 4, (H - top - bottom) / 4
        if a.no_notes:
            ROW_LEGENDS[1] = ROW_LEGENDS[1][:len(SHAPES)]
        extra = max(strip(0.0, items, draw=False) for items in ROW_LEGENDS) - 1   # wrapped legend lines take room
        pw, ph, lift = cw - 21.0 - 6 * grow, ch - 25.0 - 7.0 * FS * extra - 18 * grow, 8.5 + 5 * grow   # strip(s) + title above, ticks below
        for r in range(4):
            strip(H - top - r * ch - 4.2, ROW_LEGENDS[r], right=left + 3 * cw + pw if r == 3 else None)
    else:
        left, right, top, bottom = 18.0, 3.0, 1.0, 1.0
        cw, ch = (W - left - right) / 4, (H - top - bottom) / 4
        pw, ph, lift = cw - 21.0, ch - 33.0, 21.5         # room for y ticks of the next panel, title above, ticks + label below
    axs = [[Ax(left + c * cw, H - top - (r + 1) * ch + lift, pw, ph, (0, 1), (0, 1)) for c in range(4)] for r in range(4)]
    row_joins(axs[0], J["joins"])
    row_keys(axs[1], J["keys"]["width"], lambda r: r["width"], "key width $w$", False, "efgh", True)
    row_keys(axs[2], J["keys"]["distinct"], lambda r: r["distinct_key_tuples"], "distinct key tuples", True, "ijkl", False,
             shapes=SHAPES[:1])      # the single join only: its fixed predicates leave the key count as the one thing that changes
    row_size(axs[3], J["size"], "mnop")
    if a.ipe:
        pathlib.Path(a.ipe).write_text(D.ipe_document(W, H, "scale_all_ipe.py"))
        print(f"wrote {a.ipe}")
        return
    out = a.out or str(HERE / "figures" / ("scale_all_ipe_tall.pdf" if a.tall else "scale_all_ipe.pdf"))
    os.makedirs(pathlib.Path(out).parent, exist_ok=True)
    D.build(out, W, H, "scale_all_ipe.py")
    print(f"from {a.data}: {J.get('note')}")


if __name__ == "__main__":
    main()
