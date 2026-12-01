"""Robustness figure (paper Secs. 7.4-7.5: drift on IMDB, dynamic STATS-CEB) drawn in Ipe, from graphs/data/drift_stats_box.json.

    .venv/bin/python graphs/drift_stats_box_ipe.py               # writes graphs/figures/drift_stats_box_ipe.pdf (Ipe-editable)
    .venv/bin/python graphs/drift_stats_box_ipe.py --ipe x.ipe   # writes only the Ipe XML
    .venv/bin/python graphs/drift_stats_box_ipe.py --width 330.4 --height 215 --out graphs/figures/drift_stats_box_23.pdf
                                                   # the same figure drawn for 0.655\textwidth beside two tables

Ipe port of graphs/drift_stats_box_fig.py (matplotlib) with the same data, glyph and layout: (a) four IMDB drift scenarios,
stale (open) and adapted (filled) box per method; (b) STATS-CEB insert- and update-heavy streams. Box = p50..p95, inner
tick p90, whisker p99, marker = max where recorded (diamond, FloCoRE star). Shrunk for the paper: the methods are short
codes under each box (no rotated names), and one legend at the bottom holds the glyph key and the codes. Drawn at
\\textwidth, 504.4 x 150 bp (the matplotlib figure is 519 x 247 bp), paper fonts (ipe/flocore.isy). Semi-transparent fills
of the original are drawn as the equivalent solid tints. Reads only the JSON; nothing is run.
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

W, H = 504.4, 150.0
NARROW = False                                       # set by main(): figure narrower than 450 bp


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


BLUE, ORANGE = hexrgb("#4477aa"), hexrgb("#d95f02")
GRID, AXIS, TICKC, GREY = (0.88, 0.88, 0.88), (0.15, 0.15, 0.15), (0.15, 0.15, 0.15), (0.45, 0.45, 0.45)
WHITE = (1.0, 1.0, 1.0)
CODE = {"MSCN": "MS", "PRICE": "PR", "PRICE (ft)": "PR-ft", "NeuroCard": "NC", "UAE": "UA", "DeepDB": "DD", "QSPN": "QS",
        "FactorJoin": "FJ", "ASM": "AS", "ALECE": "AL", "FloCoRE": "FC"}
KEY_ORDER = ["MSCN", "PRICE", "PRICE (ft)", "NeuroCard", "UAE", "DeepDB", "QSPN", "FactorJoin", "ASM", "ALECE", "FloCoRE"]
KEY_NAME = {"PRICE (ft)": "PRICE fine-tuned"}


FS = 1.0                                              # --font-scale: multiplies every text size


def fs(size, s):
    size = round(size * FS, 2)
    return f"\\fontsize{{{size}}}{{{size + 1}}}\\selectfont {s}"


def tint(c, a):
    """The colour c at opacity a over white."""
    return D.lerp(WHITE, c, a)


class Panel:
    def __init__(self, x0, y0, w, h, n, vmax):
        self.x0, self.y0, self.w, self.h, self.n = x0, y0, w, h, n
        self.lo, self.hi = 0.75, vmax * 1.7
        self.xl = (-0.7, n - 0.3)

    def X(self, v):
        return self.x0 + (v - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.w

    def Y(self, v):
        return self.y0 + (math.log10(v) - math.log10(self.lo)) / (math.log10(self.hi) - math.log10(self.lo)) * self.h

    def frame(self, title, methods, ylabel=False):
        top = int(math.floor(math.log10(self.hi)))
        dec = list(range(0, top + 1))
        if len(dec) > 4:
            dec = dec[::2]
        for k in dec:
            y = self.Y(10.0 ** k)
            D.line(self.x0, y, self.x0 + self.w, y, stroke=D.rgb(GRID), pen=0.3)
            D.line(self.x0 - 1.6, y, self.x0, y, stroke=D.rgb(AXIS), pen=0.5)
            D.text(self.x0 - 2.4, y, fs(5.6, f"$10^{{{k}}}$"), size="normal", ha="right", va="center", color=D.rgb(TICKC))
        D.line(self.x0, self.Y(1.0), self.x0 + self.w, self.Y(1.0), stroke=D.rgb(GREY), pen=0.55, dash="[0.5 1.2] 0")
        D.rect(self.x0, self.y0, self.w, self.h, stroke=D.rgb(AXIS), pen=0.65)
        for i, m in enumerate(methods):
            ours = m == "FloCoRE"
            lab = f"\\textbf{{{CODE[m]}}}" if ours else CODE[m]
            size = 4.8 if W < 340 and len(CODE[m]) > 3 else 5.4   # PR-ft, only below 340 bp (330.4 version)
            D.text(self.X(i), self.y0 - 2.0, fs(size, lab), size="normal", ha="center", va="top",
                   color=D.rgb(ORANGE if ours else TICKC))
        D.text(self.x0 + self.w / 2, self.y0 + self.h + 2.4, fs(6.4, title), size="normal", ha="center", va="baseline")
        if ylabel:
            D.text(self.x0 - 13.5 - 2 * (FS - 1.0), self.y0 + self.h / 2, fs(6.2, "q-error"), size="normal", ha="center", va="bottom", rot=True)

    def box(self, xc, bw, p50, p90, p95, p99, c, fill, edge_pen=0.8):
        x0, x1 = self.X(xc - bw / 2), self.X(xc + bw / 2)
        D.rect(x0, self.Y(p50), x1 - x0, self.Y(p95) - self.Y(p50), stroke=D.rgb(c), fill=D.rgb(fill) if fill else None,
               pen=round(edge_pen * OUTLINE, 3))
        D.line(x0, self.Y(p90), x1, self.Y(p90), stroke=D.rgb(c), pen=0.65)
        D.line(x0, self.Y(p50), x1, self.Y(p50), stroke=D.rgb(c), pen=1.3)
        xm = (x0 + x1) / 2
        D.line(xm, self.Y(p95), xm, self.Y(p99), stroke=D.rgb(c), pen=0.7)
        q = (x1 - x0) / 4
        D.line(xm - q, self.Y(p99), xm + q, self.Y(p99), stroke=D.rgb(c), pen=0.7)
        return xm


def diamond(x, y, r, fill, stroke):
    D.poly([(x, y - 1.2 * r), (x + 0.85 * r, y), (x, y + 1.2 * r), (x - 0.85 * r, y)], closed=True,
           fill=D.rgb(fill), stroke=D.rgb(stroke), pen=0.3)


def star(x, y, r, fill, stroke):
    pts = []
    for k in range(10):
        a = math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    D.poly(pts, closed=True, fill=D.rgb(fill), stroke=D.rgb(stroke), pen=0.3)


def maxmark(x, y, c, filled):
    if c == ORANGE:
        star(x, y, 2.3, c if filled else WHITE, (0, 0, 0) if filled else c)
    else:
        diamond(x, y, 1.6, c if filled else WHITE, (0, 0, 0) if filled else c)


DX, BW = 0.19, 0.30                                  # stale / adapted offset and box width (method slots), as the original
BOX = 1.0                                             # --box-scale: multiplies every box width (narrower candles)
OUTLINE = 1.0                                         # --outline-scale: multiplies the box border pen only


def drift_panel(P, stale, adapted, order):
    methods = [m for m in order if m in stale]
    for i, m in enumerate(methods):
        c = ORANGE if m == "FloCoRE" else BLUE
        for dx, v, filled in ((-DX, stale[m], False), (DX, adapted[m], True)):
            p50, p90, p95, p99, mx = v
            xm = P.box(i + dx, BW * BOX, p50, p90, p95, p99, c, tint(c, 0.5 if c == ORANGE else 0.34) if filled else None)
            maxmark(xm, P.Y(mx), c, filled)
    return methods


def stats_panel(P, data, order):
    methods = [m for m in order if m in data]
    for i, m in enumerate(methods):
        ours = m == "FloCoRE"
        c = ORANGE if ours else BLUE
        p50, p90, p95, p99 = data[m]
        P.box(i, 0.52 * BOX, p50, p90, p95, p99, c, tint(c, 0.45 if ours else 0.28), edge_pen=0.95 if ours else 0.75)
    return methods


def legend(y_glyph, y_key, used, one_line=False):
    # glyph key (one line), centred
    items = []
    x = 0.0
    parts = [("open", "stale (pre-drift model)"), ("fill", "adapted (post-drift model)")]
    widths = [12 + 0.43 * 5.8 * FS * len(t) + 12 for _, t in parts]
    x = (W - sum(widths)) / 2
    for (kind, t), wd in zip(parts, widths):
        if kind == "max":
            diamond(x + 3, y_glyph, 1.6, BLUE, (0, 0, 0)); star(x + 8.5, y_glyph, 2.3, ORANGE, (0, 0, 0))
        else:
            D.rect(x, y_glyph - 2.6, 9, 5.2, stroke=D.rgb((0.33, 0.33, 0.33)), pen=0.6,
                   fill=D.rgb(tint((0.33, 0.33, 0.33), 0.34)) if kind == "fill" else None)
        D.text(x + 12, y_glyph, fs(5.8, t), size="normal", va="center")
        x += wd
    # method codes, centred: one line at full width, two lines when the figure is narrower
    eq = "=" if one_line else "\\,=\\,"           # one line in a narrow figure: no thin spaces around "="
    entries = [f"{CODE[m]}{eq}{KEY_NAME.get(m, m)}" for m in KEY_ORDER if m in used]
    lines = [entries] if W >= 450 or one_line else [entries[:(len(entries) + 1) // 2], entries[(len(entries) + 1) // 2:]]
    for k, line in enumerate(lines):
        D.text(W / 2, y_key - k * 7.0 * FS, fs(5.4 if one_line and W < 450 else 5.8, ", ".join(line)), size="normal", ha="center", va="center")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(HERE / "data" / "drift_stats_box.json"))
    ap.add_argument("--ipe", help="write only the Ipe XML to this path")
    ap.add_argument("--out", default=str(HERE / "figures" / "drift_stats_box_ipe.pdf"))
    ap.add_argument("--width", type=float, default=504.4, help="figure width in bp (default \\textwidth)")
    ap.add_argument("--height", type=float, default=150.0, help="figure height in bp")
    ap.add_argument("--box-scale", type=float, default=1.0, help="multiply every box width (e.g. 0.7 for narrower boxes)")
    ap.add_argument("--outline-scale", type=float, default=1.0, help="multiply the box border width (e.g. 0.6)")
    ap.add_argument("--font-scale", type=float, default=1.0, help="multiply every text size (e.g. 1.15)")
    ap.add_argument("--one-line-key", action="store_true", help="narrow figure: the code key on one line (5.4 pt, "
                    "no spaces around =) instead of two")
    a = ap.parse_args()
    global W, H, NARROW, BOX, OUTLINE, FS
    FS = a.font_scale
    grow = FS - 1.0                                   # extra text size takes room from the panels
    BOX, OUTLINE = a.box_scale, a.outline_scale
    W, H = a.width, a.height
    J = json.load(open(a.data))
    narrow = NARROW = W < 450                         # the code key takes two lines
    left, gap, right = (20.0, 12.0, 2.0) if narrow else (22.0, 15.0, 2.0)
    left, gap = left + 6 * grow, gap + 4 * grow
    sw = 1.0 if narrow else 0.85                      # width of the STATS panels relative to a drift panel
    units = (W - left - right - 2 * gap) / (2 + sw)
    wd, ws = units, sw * units
    bottom_key = 28.0 if narrow and not a.one_line_key else 21.0
    row_h, top = (H - bottom_key - 1.0) / 2, 1.0
    bottom_key *= FS
    row_h = (H - bottom_key - 1.0) / 2
    ph = row_h - 17.5 - 14 * grow                     # title above, codes below
    used = set()
    for r in range(2):
        y0 = H - top - (r + 1) * row_h + 9.5 + 6 * grow
        for c in range(2):
            scen = J["scenarios"][2 * r + c]
            st, ad = J["drift"]["Stale"][scen], J["drift"]["Adapted"][scen]
            vmax = max(v[4] for d in (st, ad) for v in d.values())
            n = len([m for m in J["drift_order"] if m in st])
            P = Panel(left + c * (wd + gap), y0, wd, ph, n, vmax)
            P.frame(scen, [m for m in J["drift_order"] if m in st], ylabel=(c == 0))
            used |= set(drift_panel(P, st, ad, J["drift_order"]))
        stream = ["Insert-heavy", "Update-heavy"][r]
        data = J["stats"][stream]
        n = len([m for m in J["stats_order"] if m in data])
        P = Panel(left + 2 * (wd + gap), y0, ws, ph, n, max(v[3] for v in data.values()))
        P.frame(stream, [m for m in J["stats_order"] if m in data])
        used |= set(stats_panel(P, data, J["stats_order"]))
    # group labels (a) drift on IMDB, (b) dynamic STATS-CEB
    D.text(2.0, H - top - 6.4, fs(7, "\\textbf{(a)}"), size="normal", va="baseline")
    D.text(left + 2 * (wd + gap) - 13.0, H - top - 6.4, fs(7, "\\textbf{(b)}"), size="normal", va="baseline")
    legend(bottom_key - 6.0 * FS, bottom_key - 15.0 * FS, used, a.one_line_key)          # glyph key, then the code key below it
    if a.ipe:
        pathlib.Path(a.ipe).write_text(D.ipe_document(W, H, "drift_stats_box_ipe.py"))
        print(f"wrote {a.ipe}")
        return
    os.makedirs(pathlib.Path(a.out).parent, exist_ok=True)
    D.build(a.out, W, H, "drift_stats_box_ipe.py")


if __name__ == "__main__":
    main()
