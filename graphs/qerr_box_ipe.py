"""Q-error box figure (paper \\label{fig:qerrbox}) drawn in Ipe, in the design of graphs/drift_stats_box_ipe.py.

    .venv/bin/python graphs/qerr_box_ipe.py               # writes graphs/figures/qerr_box_ipe.pdf (Ipe-editable)
    .venv/bin/python graphs/qerr_box_ipe.py --ipe x.ipe   # writes only the Ipe XML

Ipe port of graphs/qerr_box_fig.py (matplotlib, figures/qerr_box_v3.pdf): the same four benchmarks stacked in one column,
the same methods, codes, colours and glyph (box = p50..p95 with the thick median edge and an inner tick at p90, whisker
p99, marker = max: diamond, FloCoRE star). The values, method order and codes are read from qerr_box_fig.py itself (its
DATA / ORDER / ABBR literals, parsed, not executed), so they have one source. Design as the drift figure: framed log
panels with decade ticks, the codes under the boxes (FloCoRE bold orange), centred titles, and the code key at the bottom
instead of the table on top. Drawn at \\columnwidth (240.25 bp) with the paper's fonts (ipe/flocore.isy); semi-transparent
fills as the equivalent solid tints. Nothing is run.
"""
import argparse
import ast
import math
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ipe_draw as D  # noqa: E402
from drift_stats_box_ipe import AXIS, BLUE, GREY, GRID, ORANGE, TICKC, Panel, maxmark, tint  # noqa: E402
from drift_stats_box_ipe import fs as _fs  # noqa: E402

W = 240.25                                            # \columnwidth (--width: e.g. 343 = 0.68\textwidth)
FS = 1.0                                              # --font-scale: multiplies every text size


def fs(size, s):
    return _fs(round(size * FS, 2), s)


def source_literals(path, names=("ORDER", "ABBR", "DATA")):
    """The literal assignments ``names`` of a Python file, evaluated without running the file."""
    out = {}
    for node in ast.parse(pathlib.Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in names:
            out[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(out)
    assert not missing, f"{path}: no literal {missing}"
    return out


class QPanel(Panel):
    """The drift figure's panel with this figure's codes and a decade step that keeps at most five ticks."""

    def frame(self, title, methods, code, ylabel=True):
        top = int(math.floor(math.log10(self.hi)))
        dec = list(range(0, top + 1))
        step = max(1, math.ceil(len(dec) / 5))
        for k in dec[::step]:
            y = self.Y(10.0 ** k)
            D.line(self.x0, y, self.x0 + self.w, y, stroke=D.rgb(GRID), pen=0.3)
            D.line(self.x0 - 1.6, y, self.x0, y, stroke=D.rgb(AXIS), pen=0.5)
            D.text(self.x0 - 2.4, y, fs(5.6, f"$10^{{{k}}}$"), size="normal", ha="right", va="center", color=D.rgb(TICKC))
        D.line(self.x0, self.Y(1.0), self.x0 + self.w, self.Y(1.0), stroke=D.rgb(GREY), pen=0.55, dash="[0.5 1.2] 0")
        D.rect(self.x0, self.y0, self.w, self.h, stroke=D.rgb(AXIS), pen=0.65)
        for i, m in enumerate(methods):
            ours = m == "FloCoRE"
            lab = f"\\textbf{{{code[m]}}}" if ours else code[m]
            D.text(self.X(i), self.y0 - 2.0, fs(5.4, lab), size="normal", ha="center", va="top",
                   color=D.rgb(ORANGE if ours else TICKC))
        D.text(self.x0 + self.w / 2, self.y0 + self.h + 2.4, fs(6.4, title), size="normal", ha="center", va="baseline")
        if ylabel:
            D.text(self.x0 - 14.5 - 2 * (FS - 1.0), self.y0 + self.h / 2, fs(6.2, "q-error"), size="normal", ha="center", va="bottom", rot=True)


def panel(P, data, order):
    methods = [m for m in order if m in data]
    for i, m in enumerate(methods):
        ours = m == "FloCoRE"
        c = ORANGE if ours else BLUE
        p50, p90, p95, p99, mx = data[m]
        xm = P.box(i, 0.52, p50, p90, p95, p99, c, tint(c, 0.45 if ours else 0.28), edge_pen=0.95 if ours else 0.75)
        maxmark(xm, P.Y(mx), c, True)
    return methods


def key_lines(order, code, per_line=4):
    """The code key, a few entries per line (FloCoRE bold orange)."""
    def entry(m):
        e = f"{code[m]}\\,=\\,{m}"
        return f"\\textcolor[rgb]{{{D.rgb(ORANGE).replace(' ', ',')}}}{{\\textbf{{{e}}}}}" if m == "FloCoRE" else e
    return [", ".join(entry(m) for m in order[i:i + per_line]) for i in range(0, len(order), per_line)]


PANELS = [("(a) IMDB (JOB-light)", "IMDB (JOB-light)"), ("(b) TPC-H-unif", "TPC-H-unif"),
          ("(c) TPC-H-skew", "TPC-H-skew"), ("(d) TPC-DS", "TPC-DS")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default=str(HERE / "qerr_box_fig.py"), help="the matplotlib script holding DATA / ORDER / ABBR")
    ap.add_argument("--ipe", help="write only the Ipe XML to this path")
    ap.add_argument("--grid22", action="store_true", help="2 x 2 panels in the column (default out: qerr_box_22.pdf)")
    ap.add_argument("--width", type=float, help="draw at this width (bp) instead of \\columnwidth, so it is not rescaled")
    ap.add_argument("--row-h", type=float, help="--grid22 row height (bp); default 66 scaled with the width")
    ap.add_argument("--font-scale", type=float, default=1.0, help="multiply every text size (e.g. 1.15)")
    ap.add_argument("--out", help="default graphs/figures/qerr_box_ipe.pdf (--grid22: qerr_box_22.pdf)")
    a = ap.parse_args()
    global W, FS
    W, FS = a.width or W, a.font_scale
    grow = FS - 1.0                                   # extra text height takes room from the plot boxes
    L = source_literals(a.source)
    ORDER, CODE, DATA = L["ORDER"], L["ABBR"], L["DATA"]
    used = [m for m in ORDER if any(m in d for d in DATA.values())]
    keys = key_lines(used, CODE, per_line=6)          # two lines
    key_h = 7.2 * FS * len(keys) + 3.0
    if a.grid22:                                      # 2 x 2: (a) (b) over (c) (d); y label on the left column only
        row_h = a.row_h or round(66.0 * W / 240.25 * 0.8 + 66.0 * 0.2, 1)
        H = round(2 * row_h + key_h + 1.0, 1)
        left, gapc, right = 19.0 + 10 * grow, 15.0 + 3 * grow, 2.0
        pw, ph = (W - left - right - gapc) / 2, row_h - 18.0 - 12 * grow
        cells = [(r, c) for r in range(2) for c in range(2)]
    else:
        row_h = 51.0
        H = round(len(PANELS) * row_h + key_h + 1.0, 1)
        left, right = 23.0, 2.0
        pw, ph = W - left - right, row_h - 18.0
        cells = [(r, 0) for r in range(len(PANELS))]
    for (r, c), (title, name) in zip(cells, PANELS):
        data = DATA[name]
        n = len([m for m in ORDER if m in data])
        y0 = H - 0.5 - (r + 1) * row_h + 9.5 + 5 * grow
        x0 = left + c * (pw + (gapc if a.grid22 else 0))
        P = QPanel(x0, y0, pw, ph, n, max(v[4] for v in data.values()))
        P.frame(title, [m for m in ORDER if m in data], CODE, ylabel=(c == 0))
        panel(P, data, ORDER)
    for k, line in enumerate(keys):
        D.text(W / 2, key_h - 4.0 * FS - k * 7.2 * FS, fs(5.8, line), size="normal", ha="center", va="center")
    if a.ipe:
        pathlib.Path(a.ipe).write_text(D.ipe_document(W, H, "qerr_box_ipe.py"))
        print(f"wrote {a.ipe}")
        return
    out = a.out or str(HERE / "figures" / ("qerr_box_22.pdf" if a.grid22 else "qerr_box_ipe.pdf"))
    os.makedirs(pathlib.Path(out).parent, exist_ok=True)
    D.build(out, W, H, "qerr_box_ipe.py")


if __name__ == "__main__":
    main()
