r"""FloCoRE pipeline figure (paper Fig. pipeline) as an editable Ipe document.

Layout: Training (left) | Inference (right), as the original draw.io figure.
  Training : (1) join-key conditioning across the top; below it (3) the amortized copula network trained by
             flow matching (data lane / model lane / loss / update) and (2) per-cluster marginals, which the
             centroid arrows of (1) drop into (paper Secs. 4.2-4.5; flocore/copula/flow.py).
  Inference: SQL query, (1) per-table selectivity (a/b/c), (2) join engine worked example.
The page is drawn at design scale (858 x 286 bp, h:w = 1:3) with every text size 1.2x the acmart size (K);
\includegraphics[width=\textwidth] prints it at 0.588x (504.4 x 168 bp, text 4.2-4.9 pt, headers 7 pt).

The output PDF is also the Ipe source: small edits can be made in Ipe directly, but
re-running this script overwrites them.

Usage:  python3 graphs/arch_fig.py [out.pdf]          (default graphs/figures/arch_v3.pdf)
        python3 graphs/arch_fig.py --ipe out.ipe      (write the Ipe XML only)
Needs Ipe 7.2 (default: the Flatpak org.otfried.Ipe; set IPE_CMD="" to use ipetoipe on PATH)
with a TeX Live that has libertine, newtx, zi4, dsfont.  Setup notes: graphs/ipe/README.md.
"""
import math
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
STYLES = HERE / 'ipe'
W, H = 504.4, 268.0
OUT = []

BLUE = (0.122, 0.467, 0.706)
ORANGE = (0.902, 0.494, 0.133)


# ---------------------------------------------------------------- primitives
def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def f(v):
    return f'{v:.2f}'.rstrip('0').rstrip('.')


def _attrs(stroke=None, fill=None, pen=None, dash=None, arrow=None, rarrow=None, opacity=None):
    a = ['layer="alpha"']
    if stroke: a.append(f'stroke="{stroke}"')
    if fill: a.append(f'fill="{fill}"')
    if pen is not None: a.append(f'pen="{pen}"')
    if dash: a.append(f'dash="{dash}"')
    if arrow: a.append(f'arrow="{arrow}"')
    if rarrow: a.append(f'rarrow="{rarrow}"')
    if opacity: a.append(f'opacity="{opacity}"')
    return ' '.join(a)


def path(d, **kw):
    OUT.append(f'<path {_attrs(**kw)}>\n{d}</path>')


def poly(pts, closed=False, **kw):
    d = f'{f(pts[0][0])} {f(pts[0][1])} m\n' + ''.join(f'{f(x)} {f(y)} l\n' for x, y in pts[1:])
    path(d + ('h\n' if closed else ''), **kw)


def line(x0, y0, x1, y1, **kw):
    poly([(x0, y0), (x1, y1)], **kw)


def arrow(pts, size='small', color='black', pen=None, dash=None, both=False):
    poly(pts, stroke=color, pen=pen, dash=dash, arrow=f'normal/{size}',
         rarrow=f'normal/{size}' if both else None)


def rect(x, y, w, h, r=0, **kw):
    if r <= 0:
        poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], closed=True, **kw)
        return
    R = f(r)
    d = (f'{f(x+r)} {f(y)} m\n{f(x+w-r)} {f(y)} l\n'
         f'{R} 0 0 {R} {f(x+w-r)} {f(y+r)} {f(x+w)} {f(y+r)} a\n'
         f'{f(x+w)} {f(y+h-r)} l\n'
         f'{R} 0 0 {R} {f(x+w-r)} {f(y+h-r)} {f(x+w-r)} {f(y+h)} a\n'
         f'{f(x+r)} {f(y+h)} l\n'
         f'{R} 0 0 {R} {f(x+r)} {f(y+h-r)} {f(x)} {f(y+h-r)} a\n'
         f'{f(x)} {f(y+r)} l\n'
         f'{R} 0 0 {R} {f(x+r)} {f(y+r)} {f(x+r)} {f(y)} a\nh\n')
    path(d, **kw)


def text(x, y, s, size='footnote', ha='left', va='baseline', color='black', rot=False):
    sz = '' if size == 'normal' else f' size="{size}"'
    if rot:
        OUT.append(f'<text layer="alpha" matrix="0 1 -1 0 {f(x)} {f(y)}" pos="0 0" stroke="{color}" '
                   f'type="label"{sz} halign="{ha}" valign="{va}">{esc(s)}</text>')
    else:
        OUT.append(f'<text layer="alpha" pos="{f(x)} {f(y)}" stroke="{color}" type="label"{sz} '
                   f'halign="{ha}" valign="{va}">{esc(s)}</text>')


def mark(x, y, shape='disk', size='small', color='black'):
    OUT.append(f'<use layer="alpha" name="mark/{shape}(sx)" pos="{f(x)} {f(y)}" size="{size}" stroke="{color}"/>')


def rgb(c):
    return ' '.join(f'{v:.3f}' for v in c)


def lerp(c0, c1, t):
    t = max(0.0, min(1.0, t))
    return tuple(a + (b - a) * t for a, b in zip(c0, c1))


def heat(x, y, w, h, M, c0=(1, 1, 1), c1=BLUE, frame=True):
    n, m = len(M), len(M[0])
    lo = min(min(r) for r in M); hi = max(max(r) for r in M)
    cw, ch = w / m, h / n
    for i, row in enumerate(M):          # row 0 = bottom
        for j, v in enumerate(row):
            t = (v - lo) / (hi - lo + 1e-12)
            rect(x + j * cw, y + i * ch, cw + 0.05, ch + 0.05, fill=rgb(lerp(c0, c1, t)))
    if frame:
        rect(x, y, w, h, stroke='black', pen='0.4')


YEL = '1 1 0.45'           # yellow title highlight of the original
DARK = '0.2 0.2 0.2'
K = 1.2                    # text scale over the acmart sizes (arch-sizes style); text-bearing boxes grow with it


def k(v):
    return v * K


def badge(cx, cy, letter, col):
    path(f'{f(k(4.2))} 0 0 {f(k(4.2))} {f(cx)} {f(cy)} e\n', fill=col, stroke='black', pen='0.3')
    text(cx, cy, r'\textbf{' + letter + '}', size='script', ha='center', va='center', color='white')


def hl_title(x, y, s):      # yellow-highlighted section label, baseline at y
    rect(x - 1.5, y - k(2.2), k(4 + 3.25 * len(s.replace('$', '').replace('\\hat', '').replace('\\', ''))), k(9.2),
         fill=YEL, stroke=None)
    text(x, y, r'\textbf{' + s + '}', size='footnote')


def panel(x, y, w, h, title, color, fill=None, dash='dashed'):
    rect(x, y, w, h, r=3, stroke=color, fill=fill, pen='0.6', dash=dash)
    hl_title(x + 4, y + h - k(9), title)


# ---------------------------------------------------------------- data helpers
def gauss_density(n, rho):
    """Gaussian-copula density on an n x n grid (illustration only)."""
    from statistics import NormalDist
    N = NormalDist()
    M = []
    for i in range(n):
        v = (i + 0.5) / n; b = N.inv_cdf(v)
        row = []
        for j in range(n):
            u = (j + 0.5) / n; a = N.inv_cdf(u)
            q = (a * a - 2 * rho * a * b + b * b) / (2 * (1 - rho * rho)) - (a * a + b * b) / 2
            row.append(math.exp(-q) / math.sqrt(1 - rho * rho))
        M.append(row)
    return M


# ================================================================ layout
# Training (left) | Inference (right), drawn at design scale W = 858 bp; \includegraphics[width=\textwidth]
# prints it at 504.4 / 858 = 0.588x.  Training: (1) on top across the full width; (3) and (2) below it,
# (2) on the right so the centroid arrows of (1) drop straight into its per-cluster marginals.
W = 858.0
LX = 2.0                    # training left edge
IW = 390.0                  # inference width
TW = W - 2 * LX - 8.0 - IW  # training width
TXR = LX + TW
IXL = TXR + 8.0             # inference left edge
R2H, R1H = 140.0, 120.0     # training row 2 ((3), (2)) and row 1 ((1)) heights: H = W / 3
BY0, BY1 = 2.0, 2.0 + R2H
AY0 = BY1 + 4.0
AY1 = AY0 + R1H
IY0, IY1 = BY0, AY1         # inference spans the same height
HB = 14.0                   # header bar height
H = AY1 + 4 + HB + 2

# header bars (as in the original)
rect(LX, AY1 + 4, TW, HB, fill='grnBox2', stroke='cfmGreen', pen='0.5')
text(LX + TW / 2, AY1 + 4 + HB / 2, r'\textbf{Training} (per table)', size='large', ha='center', va='center')
rect(IXL, AY1 + 4, IW, HB, fill='0.97 0.85 0.85', stroke='cfmRed', pen='0.5')
text(IXL + IW / 2, AY1 + 4 + HB / 2, r'\textbf{Inference} (per query)', size='large', ha='center', va='center')

# ---------------------------------------------------------------- (1) conditioning (row 1, full training width)
P1x, P1w = LX, TW
panel(P1x, AY0, P1w, R1H, '(1) Conditioning on the Join-key State', 'cfmRed')
PURP, GRN1 = '0.36 0.18 0.55', '0.2 0.5 0.3'
# table
tx, cws, rh = P1x + 6, [k(27), k(27), k(15), k(26)], k(10)
thead = AY1 - k(20) - rh
xs_ = [tx]
for c in cws:
    xs_.append(xs_[-1] + c)
for j, h_ in enumerate(['custkey', 'suppkey', '. . .', 'Fanout']):
    rect(xs_[j], thead, cws[j], rh, fill=None if j == 2 else 'hdrOr', stroke='black', pen='0.4')
    text(xs_[j] + cws[j] / 2, thead + rh / 2, h_ if j == 2 else r'\textbf{' + h_ + '}', size='script', ha='center', va='center')
trows = [('1', '2', '1000'), ('2', '3', '1500'), ('5', '4', '230'), ('6', '4', '120'), ('8', '7', '80'), ('9', '9', '150')]
for i, (k1, k2, fo) in enumerate(trows):
    yy = thead - (i + 1) * rh
    for j, v in enumerate([k1, k2, '', fo]):
        rect(xs_[j], yy, cws[j], rh, stroke='black', pen='0.4')
        if v:
            text(xs_[j] + cws[j] / 2, yy + rh / 2, v, size='script', ha='center', va='center')
tr = xs_[-1]


def bracket(x, ytop, ybot):
    poly([(x, ytop), (x + 4, ytop), (x + 4, ybot), (x, ybot)], stroke='black', pen='0.7')


bracket(tr + 3, thead - 0.5, thead - 2 * rh + 0.5)
text(tr + k(13), thead - rh, r'\textbf{Top Keys}', size='script', ha='center', va='center', rot=True)
bracket(tr + 3, thead - 2 * rh - 1.5, thead - 6 * rh + 0.5)
# heavy keys -> singleton clusters
hx, hw, hh = tr + k(22), k(90), k(28)
hy = AY1 - k(14) - hh
rect(hx, hy, hw, hh, r=2.5, fill='purpBox', stroke=PURP, pen='0.6')
text(hx + 5, hy + hh - k(8), r'\textbf{Heavy keys:} singleton clusters', size='script', color=PURP)
text(hx + 8, hy + k(11), r'key[1,2] $\to$ cluster S0', size='script')
text(hx + 8, hy + k(4), r'key[2,3] $\to$ cluster S1', size='script')
arrow([(tr + k(17), thead - rh), (hx - 0.5, hy + hh / 2)], color=PURP, pen='0.9')
# centroid box, at the right edge of (1): its arrows drop into the marginals of (2) below
ew_, eh_ = k(92), k(48)
ex_ = P1x + P1w - 5 - ew_
ey1 = AY1 - 5
rect(ex_, ey1 - eh_, ew_, eh_, r=2.5, fill='purpBox2', stroke=PURP, pen='0.6')
cent = [r'e\_S1 = feat(hvy \#1)=[-1.43, -1.18]', r'e\_S2 = feat(hvy \#2)=[-1.09, -0.76]', r'$\vdots$ (N singletons)',
        r'e1\ \ \ = [ 0.11, -0.36 ]', r'e2\ \ \ = [ 1.14,\ \ 1.31 ]', r'$\vdots$ (K light clusters)']
for i, s in enumerate(cent):
    text(ex_ + 3, ey1 - k(7.5) - i * k(7.0), s, size='script')
arrow([(hx + hw, hy + hh / 2), (ex_ - 0.5, hy + hh / 2)], color=PURP, pen='0.6')
# light tail -> feature vector -> KMeans
wx, wy, wh = hx - k(4), AY0 + 3, k(52)
fvx, fvw, fvh = wx + 4, k(100), k(39)
fvy = wy + 4
kmx, kmw = fvx + fvw + k(10), k(48)
kmy, kmh = wy + 4, k(39)
ww = kmx + kmw + 4 - wx
rect(wx, wy, ww, wh, r=3, stroke=GRN1, pen='0.6', dash='dashed')
text(wx + 6, wy + wh - k(8), r'\textbf{Light tail $\to$ feature vector}', size='footnote', color=GRN1)
rect(fvx, fvy, fvw, fvh, r=2.5, fill='grnBox', stroke=GRN1, pen='0.6')
fv = [r'$\phi$ = [ z(JK1), z(JK2) ]', r'key [5,4] $\to$ [ -0.06, -0.36 ]', r'key [6,4] $\to$ [ 0.28, -0.36 ]',
      r'key [8,7] $\to$ [ 0.96,\ \ 0.89 ]', r'key [9,9] $\to$ [ 1.32,\ \ 1.73 ]']
for i, s in enumerate(fv):
    text(fvx + 4, fvy + fvh - k(8) - i * k(7.0), s, size='script')
arrow([(tr + 8, thead - 4 * rh), (wx - 0.5, fvy + fvh / 2 + 6)], color=GRN1, pen='0.9')
rect(kmx, kmy, kmw, kmh, r=2.5, fill='grnBox', stroke=GRN1, pen='0.8')
text(kmx + 4, kmy + kmh - k(8), r'\textbf{KMeans}', size='script', color=GRN1)
poly([(kmx + 5, kmy + kmh - k(13)), (kmx + 5, kmy + 5), (kmx + kmw - 4, kmy + 5)], stroke='0.5 0.5 0.5', pen='0.3')
for (cx, cy), col in [((kmx + k(23), kmy + k(22)), '0.4 0.4 0.7'), ((kmx + k(14), kmy + k(10)), '0.3 0.65 0.4'),
                      ((kmx + k(35), kmy + k(11)), '0.8 0.25 0.25')]:
    for dx, dy in [(-3, 0), (3, 0), (0, 3), (-1.5, -3), (2.5, -3), (0, 0)]:
        mark(cx + k(1.4) * dx, cy + k(1.2) * dy, 'circle', 'small', col)
arrow([(fvx + fvw, fvy + fvh / 2), (kmx - 0.5, kmy + kmh / 2)], color=GRN1, pen='0.8')
kx = ex_ + k(10)
arrow([(kmx + kmw, kmy + kmh - k(10)), (kx, kmy + kmh - k(10)), (kx, ey1 - eh_ - 0.5)], color=GRN1, pen='0.8')

# ---------------------------------------------------------------- (2) marginals (row 2, right)
P2w = k(157)
P2x = TXR - P2w
panel(P2x, BY0, P2w, R2H, '(2) Per-cluster marginals', 'cfmBlue')
KN = [(0, 0.0), (34, 0.2), (56, 0.4)]          # continuous part up to the atom (left limit 56^-)
KN2 = [(56, 0.6), (98, 0.8), (120, 1.0)]       # after the atom
AMAX = 120.0
fw, fh = k(92), k(72)
fx = TXR - 6 - 6 - fw                          # stacked frames on the right, under the centroid box of (1)
fy = BY1 - k(16) - 6 - fh
for kk in (2, 1):   # stacked frames = one marginal per (attribute, cluster)
    rect(fx + 3 * kk, fy + 3 * kk, fw, fh, fill='white', stroke='gray', pen='0.4')
rect(fx, fy, fw, fh, fill='white', stroke='black', pen='0.4')
ox, oy = fx + k(15), fy + k(10)
ax_w, ax_h = fw - k(22), fh - k(17)
X = lambda a_: ox + a_ / AMAX * ax_w
Y = lambda p_: oy + p_ * ax_h
arrow([(ox, oy), (ox + ax_w + 4, oy)], size='tiny', pen='0.4')
arrow([(ox, oy), (ox, oy + ax_h + 4)], size='tiny', pen='0.4')
text(ox + ax_w + 4, oy + 2, '$a$', size='footnote', ha='right', va='bottom')
text(ox + 3, oy + ax_h + 4, r'$F^c_A$', size='footnote', va='top')
for p_ in (0.2, 0.4, 0.6, 0.8, 1.0):
    line(ox - 1.5, Y(p_), ox, Y(p_), stroke='black', pen='0.4')
    text(ox - 2.5, Y(p_), f'{p_:g}', size='script', ha='right', va='center')
for a_, p_ in ((34, 0.2), (98, 0.8)):
    line(X(a_), oy, X(a_), Y(p_), stroke='gray', dash='dotted', pen='0.4')
    line(ox, Y(p_), X(a_), Y(p_), stroke='gray', dash='dotted', pen='0.4')
rect(X(34), oy - 1.2, X(98) - X(34), 2.4, fill='cfmOrange')
line(ox, Y(0.2), ox, Y(0.8), stroke='cfmOrange', pen='2.2')
poly([(X(a_), Y(p_)) for a_, p_ in KN], stroke='cfmBlue', pen='0.9')
poly([(X(a_), Y(p_)) for a_, p_ in KN2], stroke='cfmBlue', pen='0.9')
for a_, p_ in KN[1:-1] + KN2[1:]:
    mark(X(a_), Y(p_), 'disk', 'tiny', 'black')
mark(X(56), Y(0.4), 'circle', 'small', 'cfmBlue')
mark(X(56), Y(0.6), 'disk', 'small', 'cfmBlue')
arrow([(X(56) + 2.5, Y(0.4)), (X(56) + 2.5, Y(0.6))], size='tiny', color='cfmRed', pen='0.5', both=True)
text(X(56) + 5, Y(0.47), r'atom $p_v{=}0.2$', size='script', va='center', color='cfmRed')
for a_ in (34, 56, 98):
    text(X(a_), oy - k(7.5), str(a_), size='script', ha='center')
# per-cluster arrows from the centroid box of (1) into the stacked marginals
t2_end = P2x + 4 + k(4 + 3.25 * len('(2) Per-cluster marginals'))   # right end of the (2) title
a0_, a1_ = max(ex_ + k(14), t2_end + 8), min(ex_ + ew_ - k(10), fx + fw - 4)
for i in range(4):
    xx = a0_ + i * (a1_ - a0_) / 3
    arrow([(xx, ey1 - eh_), (xx, fy + fh + 6 + 0.5)], size='tiny', color=PURP, pen='0.6')
# knot table (as in the original figure), left of the plot
c1, c2, rr = k(17), k(17), k(9.0)
tbx = P2x + 7
ttop = fy + fh - 2
rect(tbx, ttop - rr, c1, rr, fill='0.78 0.86 0.96', stroke='black', pen='0.4')
rect(tbx + c1, ttop - rr, c2, rr, fill='0.78 0.92 0.78', stroke='black', pen='0.4')
text(tbx + c1 / 2, ttop - rr / 2, r'\textbf{Attr}', size='script', ha='center', va='center')
text(tbx + c1 + c2 / 2, ttop - rr / 2, r'\textbf{CDF}', size='script', ha='center', va='center')
for i, (a_, p_) in enumerate([('34', '0.2'), ('56$^-$', '0.4'), ('56', '0.6'), ('98', '0.8')]):
    yy = ttop - (i + 2) * rr
    rect(tbx, yy, c1, rr, fill='white', stroke='black', pen='0.4')
    rect(tbx + c1, yy, c2, rr, fill='white', stroke='black', pen='0.4')
    text(tbx + c1 / 2, yy + rr / 2, a_, size='script', ha='center', va='center')
    text(tbx + c1 + c2 / 2, yy + rr / 2, p_, size='script', ha='center', va='center')
text(tbx + (c1 + c2) / 2, ttop - 5 * rr - k(7), 'stored', size='script', ha='center')
text(tbx + (c1 + c2) / 2, ttop - 5 * rr - k(14), 'knots', size='script', ha='center')
text(P2x + P2w / 2, BY0 + k(7), r'$34\le A\le 98\ \mapsto\ [F^c_A(34^-),F^c_A(98)]=[0.2,0.8]$', size='script', ha='center')

# ---------------------------------------------------------------- (3) amortized copula network (row 2, left)
# Two lanes meeting at the loss: top = training data (chunk -> rank pairs -> target), bottom = velocity model
# (E -> p_ij, e_c, t -> MLP -> grid V -> Bernstein field).  (u, x_t, t) go down a bus from the data lane;
# the update path (red, dashed) runs along the bottom.  MLP input = (e_c, p_ij, t); (u, x_t) enter only through
# the Bernstein basis; p_ij = row of a learned table E (paper Eq. velnet; flocore/copula/flow.py VelNet).
P3x = LX
P3w = P2x - 4 - P3x
P3r = P3x + P3w - 4                     # inner right edge
panel(P3x, BY0, P3w, R2H, '(3) Amortized copula network (flow matching)', 'cfmGreen')
DATA = 'cfmOrange'          # sampled training data
BACK = 'cfmRed'             # gradient / update
# ======== top lane: data
lh_ = k(28)
ly0 = BY1 - k(19) - lh_
sx, sw = P3x + k(13), k(46)
import random
rnd = random.Random(7)
pts = []
for _ in range(70):
    u = rnd.random(); v = min(0.98, max(0.02, 0.15 + 0.7 * u + rnd.gauss(0, 0.09)))
    pts.append((u, v))
cu0, cu1 = 0.52, 0.64
rect(sx, ly0, sw, lh_, fill='white', stroke='black', pen='0.4')
rect(sx + cu0 * sw, ly0, (cu1 - cu0) * sw, lh_, fill='orBox', stroke=DATA, pen='0.4')
for u, v in pts:
    mark(sx + u * sw, ly0 + v * lh_, 'disk', 'tiny', DATA if cu0 <= u <= cu1 else 'gray')
text(sx + sw / 2, ly0 - k(7), '$u$', size='footnote', ha='center')
text(sx - 2, ly0 + lh_ / 2, '$v$', size='footnote', ha='right', va='center')
text(sx + sw / 2, ly0 + lh_ + 3, r'chunk of $S$ rows', size='script', ha='center')
px0 = sx + sw + k(16)
px1 = px0 + k(38)
arrow([(sx + sw + 2, ly0 + lh_ / 2), (px0 - 4, ly0 + lh_ / 2)], size='tiny', pen='0.5')
line(px0, ly0, px0, ly0 + lh_, stroke='black', pen='0.4')
line(px1, ly0, px1, ly0 + lh_, stroke='black', pen='0.4')
S = 6
x1s = sorted(v for u, v in pts if cu0 <= u <= cu1)[:S]
while len(x1s) < S:
    x1s.append(0.9)
x1s = sorted(x1s)
tt = 0.55
for r, x1 in enumerate(x1s):
    x0 = (r + 0.5) / S
    a0 = (px0, ly0 + x0 * lh_); a1 = (px1, ly0 + x1 * lh_)
    line(*a0, *a1, stroke='cfmGreen', pen='0.6')
    mark(*a0, 'disk', 'tiny', 'black'); mark(*a1, 'disk', 'tiny', DATA)
    mark(a0[0] + tt * (a1[0] - a0[0]), a0[1] + tt * (a1[1] - a0[1]), 'disk', 'tiny', DATA)
xt = px0 + tt * (px1 - px0)
line(xt, ly0, xt, ly0 + lh_, stroke=DATA, pen='0.4', dash='dashed')
text(px0, ly0 - k(7), r'$x_0$', size='footnote', ha='center')
text(px1, ly0 - k(7), r'$x_1$', size='footnote', ha='center')
text(xt, ly0 - k(7), r'$x_t$', size='footnote', ha='center', color=DATA)
text((px0 + px1) / 2, ly0 + lh_ + 3, r'pair by rank', size='script', ha='center')
text(px1 + k(9), ly0 + lh_ - k(5), r'only gated pairs', size='script', color='cfmGreen')
text(px1 + k(9), ly0 + lh_ - k(12), r'($s_{ij}\ge\tau$, MI score)', size='script', color='cfmGreen')
# ======== loss, at the right between the lanes
lw, lh = k(54), k(22)
lx = P3r - 4 - lw
lyt = ly0 - k(3)                        # loss top
lyb = lyt - lh
lxc = lx + lw / 2
rect(lx, lyb, lw, lh, r=2, fill='white', stroke=BACK, pen='0.7')
text(lxc, lyb + lh - k(7.5), r'flow-matching loss', size='script', ha='center', color=BACK)
text(lxc, lyb + k(4), r'$\bigl(v_\theta-(x_1{-}x_0)\bigr)^2$', size='script', ha='center')
ty_ = ly0 + k(9)                        # target x1 - x0, from the pairs straight to the loss
arrow([(px1 + 2, ty_), (lxc, ty_), (lxc, lyt + 0.5)], size='tiny', color=DATA, pen='0.7')
text(lxc - 3, ty_ - 1.5, r'target $x_1{-}x_0$', size='script', ha='right', va='top', color=DATA)
# ======== bottom lane: velocity model
gyc = lyb - k(20)                       # centre line of the model lane
fbw = k(74)
fbx = P3r - 4 - fbw
fbh = k(26)
fby = gyc - fbh / 2
ex0, ewd, erh = P3x + k(14), k(16), k(3.4)
ix = ex0 + ewd + k(11)                  # input column
iw_, ih_ = k(16), k(9)
icy = [gyc + k(12), gyc, gyc - k(12)]   # t, e_c, p_ij
for cy_, (lab, fill, stroke) in zip(icy, [('$t$', 'orBox', DATA), (r'$\mathbf{e}_c$', 'purpBox', 'cfmPurple'),
                                          (r'$\mathbf{p}_{ij}$', 'blueBox', 'cfmBlue')]):
    rect(ix, cy_ - ih_ / 2, iw_, ih_, fill=fill, stroke=stroke, pen='0.5')
    text(ix + iw_ / 2, cy_, lab, ha='center', va='center')
mx, mw = ix + iw_ + k(11), k(30)
for cy_ in icy:
    arrow([(ix + iw_, cy_), (mx, gyc)], size='tiny', pen='0.4')
# learned pair embedding table E, feeding p_ij
ey0 = icy[2] - ih_ / 2                  # bottom row level with the p_ij box
for r_ in range(5):
    rect(ex0, ey0 + r_ * erh, ewd, erh, fill=DATA if r_ == 2 else 'hdrOr', stroke=DATA, pen='0.3')
text(ex0 - 2, icy[2], '$E$', size='footnote', ha='right', va='center')
text(ex0 + ewd / 2, ey0 + 5 * erh + 2, r'pair $(i,j)$', size='script', ha='center', va='bottom')
arrow([(ex0 + ewd, icy[2]), (ix - 0.5, icy[2])], size='tiny', pen='0.5')
poly([(mx, gyc - k(14)), (mx + mw, gyc - k(8)), (mx + mw, gyc + k(8)), (mx, gyc + k(14))], closed=True,
     fill='hdrOr', stroke='cfmOrange', pen='0.5')
text(mx + mw / 2, gyc + k(3), r'MLP $g_\theta$', ha='center', va='center')
text(mx + mw / 2, gyc - k(5), r'(per table)', size='script', ha='center', va='center')
vs = k(24)
vx = (mx + mw + fbx) / 2 - vs / 2
Vg = [[math.sin(0.9 * i + 0.4 * j) * math.cos(0.5 * j - 0.3 * i) for j in range(7)] for i in range(7)]
heat(vx, gyc - vs / 2, vs, vs, Vg, c0=(0.85, 0.35, 0.3), c1=BLUE)
arrow([(mx + mw, gyc), (vx - 1, gyc)], size='tiny', pen='0.5')
text(vx + vs / 2, gyc - vs / 2 - k(7), r'grid $V$', size='script', ha='center')
rect(fbx, fby, fbw, fbh, r=2, fill='grnBox', stroke='cfmGreen', pen='0.5')
text(fbx + fbw / 2, fby + fbh - k(7), r'Bernstein field', size='script', ha='center', color='cfmGreen')
text(fbx + fbw / 2, fby + k(11), r'$v_\theta(u,x_t,t)=$', size='script', ha='center')
text(fbx + fbw / 2, fby + k(3.5), r'$\sum_{a,b}V_{ab}B^m_a(u)B^m_b(x_t)$', size='script', ha='center')
arrow([(vx + vs + 0.5, gyc), (fbx - 0.5, gyc)], size='tiny', pen='0.5')
arrow([(lxc, fby + fbh), (lxc, lyb - 0.5)], size='tiny', pen='0.6')          # v_theta into the loss
# ======== bus: sampled (u, x_t, t) from the data lane into the model lane
bus_y = (ly0 - k(9) + lyb) / 2 + k(2)
bxs = px1 + k(5)
bx_f = fbx + k(7)                        # drop into the Bernstein field, left of the loss
arrow([(px1 + 2, ly0 + k(3)), (bxs, ly0 + k(3)), (bxs, bus_y), (ix + iw_ / 2, bus_y), (ix + iw_ / 2, icy[0] + ih_ / 2 + 0.5)],
      size='tiny', color=DATA, pen='0.7')
arrow([(bxs, bus_y), (bx_f, bus_y), (bx_f, fby + fbh + 0.5)], size='tiny', color=DATA, pen='0.7')
text(ix + iw_ / 2 + 3, bus_y + 1.5, r'$(u,\,x_t,\,t)$', size='script', va='bottom', color=DATA)
text(bx_f - 3, bus_y + 1.5, r'$(u,\,x_t)$', size='script', ha='right', va='bottom', color=DATA)
# ======== update (red, dashed) along the right edge and the bottom: updates the MLP and E
by_ = BY0 + k(3)
rx_ = P3r - 1.5
arrow([(lx + lw, lyb + lh / 2), (rx_, lyb + lh / 2), (rx_, by_), (ex0 + ewd / 2, by_), (ex0 + ewd / 2, ey0 - 0.5)],
      size='tiny', color=BACK, pen='0.6', dash='dashed')
arrow([(mx + mw / 2, by_), (mx + mw / 2, gyc - k(11) - 0.5)], size='tiny', color=BACK, pen='0.6', dash='dashed')
text(rx_ - 3, by_ + 1.5, r'update $\theta$ = MLP + $E$ \ ($\mathbf{e}_c$ fixed)', size='script',
     ha='right', va='bottom', color=BACK)

# ================================================================ INFERENCE
LX = IXL                           # inference left edge
LC_W = k(178)                      # (1) per-table selectivity width
RX = LX + LC_W + 4                 # right column x
RW = IXL + IW - RX

# ---------------------------------------------------------------- SQL query
sql = [r'\textbf{SELECT} COUNT(*) \textbf{FROM} nation n, customer c, orders o, lineitem l',
       r'\textbf{WHERE} n.n\_nationkey=c.c\_nationkey \textbf{AND} c.c\_custkey=o.o\_custkey',
       r"\textbf{AND} o.o\_orderkey=l.l\_orderkey \textbf{AND} n.n\_name='FRANCE'",
       r'\textbf{AND} l.l\_quantity \textbf{BETWEEN} 21 \textbf{AND} 50 \textbf{AND} l.l\_discount \textbf{BETWEEN} 0 \textbf{AND} .04']
qh = k(8.2) * len(sql) + k(5)
rect(LX, IY1 - qh, IW, qh, r=3, fill='qBox', stroke='0.2 0.3 0.45', pen='0.6')
for i, s in enumerate(sql):
    text(LX + 5, IY1 - k(9) - i * k(8.2), s, size='footnote')

# ---------------------------------------------------------------- (1) per-table selectivity
t1y = IY1 - qh - k(10)
hl_title(LX + 1.5, t1y, r'(1) Per-table selectivity $\hat s_l$')
s1top = t1y - 4
rect(LX, IY0, LC_W, s1top - IY0, r=4, fill='0.98 0.98 0.98', stroke='cfmBlue', pen='0.6')
x1 = LX + 6
# (a)
ya = s1top - k(10)
badge(x1 + k(4), ya + k(2.3), 'a', '0.18 0.45 0.27')
text(x1 + k(11), ya, r'\textbf{Each predicate $\to$ marginal read-out $\to$ u-bound}', size='footnote')
text(x1 + 1, ya - k(11), r'l\_quantity $\in[21,50]\to u_1=[F_1(21^-|k),F_1(50|k)]=[0.30,0.72]$', size='script')
text(x1 + 1, ya - k(20), r'l\_discount $\in[0,.04]\to u_2=[F_2(0^-|k),F_2(.04|k)]=[0.08,0.45]$', size='script')
# (b)
yb = ya - k(33)
badge(x1 + k(4), yb + k(2.3), 'b', '0.75 0.45 0.15')
text(x1 + k(11), yb, r'\textbf{Flow-matched pair copula $C_\alpha$ at $t^\ast$}', size='footnote')
hs = k(42)
hx, hy = x1 + k(30), yb - k(8) - hs
heat(hx, hy, hs, hs, gauss_density(12, 0.55), c0=(1, 1, 1), c1=(0.55, 0.6, 0.72))
U1, U2, L1, L2 = 0.72, 0.45, 0.30, 0.08
P_ = lambda a_, b_: (hx + a_ * hs, hy + b_ * hs)
poly([P_(L1, L2), P_(L1, U2), P_(U1, U2)], stroke='cfmPurple', pen='0.6', dash='dashed')
poly([P_(L1, L2), P_(U1, L2), P_(U1, U2)], stroke='cfmPurple', pen='0.6', dash='dashed')
RED, GRN = '0.75 0.15 0.25', '0.15 0.5 0.3'
for (a_, b_, col, lab, dx, ha) in [(L1, U2, RED, r'\textbf{lh .192}', -1, 'right'), (U1, U2, GRN, r'\textbf{hh .377}', 0, 'center'),
                                   (L1, L2, GRN, r'\textbf{ll .047}', -1, 'right'), (U1, L2, RED, r'\textbf{hl .074}', 1.5, 'left')]:
    x_, y_ = P_(a_, b_)
    mark(x_, y_, 'disk', 'small', col)
    text(x_ + dx, y_ + (3 if b_ == U2 else 2), lab, size='script', ha=ha, color=col, va='bottom')
PUR = 'cfmPurple'
text(hx + L1 * hs, hy - k(6.5), '.30', size='script', ha='center', color=PUR)
text(hx + U1 * hs, hy - k(6.5), r'$u_1$\,.72', size='script', ha='center', color=PUR)
text(hx - k(11), hy + U2 * hs, '.45', size='script', ha='right', va='center', color=PUR)
text(hx - k(11), hy + L2 * hs, '.08', size='script', ha='right', va='center', color=PUR)
text(hx - k(11), hy + (U2 + L2) / 2 * hs, '$u_2$', size='script', ha='right', va='center', color=PUR)
# corner table
cx0, cw_a, cw_b, rh_ = hx + hs + k(10), k(46), k(26), k(9.5)
ty_top = yb - k(7)
rect(cx0, ty_top - rh_, cw_a + cw_b, rh_, fill=DARK)
text(cx0 + cw_a / 2, ty_top - rh_ / 2, r'\textbf{corner}', size='script', ha='center', va='center', color='white')
text(cx0 + cw_a + cw_b / 2, ty_top - rh_ / 2, r'$\boldsymbol{C_\alpha}$', size='script', ha='center', va='center', color='white')
crow = [(r'$C_{hh}$ (.72,.45)', '0.377', GRN), (r'$C_{lh}$ (.30,.45)', '0.192', RED),
        (r'$C_{hl}$ (.72,.08)', '0.074', RED), (r'$C_{ll}$ (.30,.08)', '0.047', GRN)]
for i, (lab, val, col) in enumerate(crow):
    yy = ty_top - (i + 2) * rh_
    rect(cx0, yy, cw_a, rh_, fill='0.94 0.96 0.99', stroke='0.85 0.85 0.85', pen='0.3')
    rect(cx0 + cw_a, yy, cw_b, rh_, fill='0.93 0.97 0.93', stroke='0.85 0.85 0.85', pen='0.3')
    text(cx0 + 3, yy + rh_ / 2, lab, size='script', va='center', color=col)
    text(cx0 + cw_a + cw_b / 2, yy + rh_ / 2, r'\textbf{' + val + '}', size='script', ha='center', va='center')
text(cx0 + (cw_a + cw_b) / 2, ty_top - 5 * rh_ - k(8), 'Copula CDF at each corner', size='script', ha='center')
# (c)
yc = hy - k(18)
badge(x1 + k(4), yc + k(2.3), 'c', '0.3 0.17 0.5')
text(x1 + k(11), yc, r'\textbf{CoLSE}', size='small')
text(x1 + 4, yc - k(12), r'$\hat s_l(k)=C_{hh}(.72,.45)-C_{lh}(.30,.45)$', size='script')
text(x1 + k(30), yc - k(21), r'$-\,C_{hl}(.72,.08)+C_{ll}(.30,.08)$', size='script')
text(x1 + 4, yc - k(31), r'$\hat s_l(k)=0.377-0.192-0.074+0.047$', size='script')
bw_, bh_ = k(70), k(11)
rect(LX + LC_W / 2 - bw_ / 2, yc - k(46), bw_, bh_, r=1.5, fill='purpBox2', stroke='cfmPurple', pen='0.6')
text(LX + LC_W / 2, yc - k(46) + bh_ / 2, r'$\boldsymbol{\hat s_l(k)=0.159}$', size='footnote', ha='center', va='center')

# ---------------------------------------------------------------- (2) join engine
hl_title(RX + 1.5, t1y, r'(2) Join Engine')
jtop = t1y - 4
rect(RX, IY0, RW, jtop - IY0, r=4, fill='white', stroke='cfmRed', pen='0.6')
bx0, bw0 = RX + 4, RW - 8
P = 6.9                                   # row pitch
HL = 8.2                               # header line pitch
lab_w = k(40)                             # label column width
GA = '0.18 0.45 0.27'                     # green arrows
text(RX + 5, jtop - k(8), r'$|Q|=\gamma\;(\,4+0\,)=\mathbf{4}$ \ \ ($\gamma$=1; = true count)', size='script')


def tbox(ytop, header, rows, fill, stroke, colw=None, sep=True):
    """header: one line or a list of lines; rows: list of (label, [values], bold).  Returns bottom y."""
    hdr = header if isinstance(header, list) else [header]
    n = len(rows)
    top_h = k(2) + HL * len(hdr)
    h = top_h + n * P + k(2.5)
    rect(bx0, ytop - h, bw0, h, r=2.5, fill=fill, stroke=stroke, pen='0.7')
    for i, s in enumerate(hdr):
        text(bx0 + 4, ytop - k(7) - i * HL, s, size='script')
    for i, (lab, vals, bold) in enumerate(rows):
        yy = ytop - top_h - (i + 1) * P + k(1.6)
        text(bx0 + 5, yy, lab, size='script')
        cw = colw or (bw0 - lab_w - 5) / max(1, len(vals))
        for j, v in enumerate(vals):
            vv = r'\textbf{' + v + '}' if bold else v
            text(bx0 + lab_w + cw * (j + 0.5), yy, vv, size='script', ha='center')
    if sep:
        line(bx0 + lab_w - 3, ytop - top_h, bx0 + lab_w - 3, ytop - h + 2, stroke='0.6 0.6 0.6', pen='0.3')
    return ytop - h


def mu(ytop, s):
    arrow([(bx0 + 8, ytop - 9.6), (bx0 + 8, ytop - 1)], size='small', color=GA, pen='1')
    text(bx0 + k(15), ytop - 7.6, s, size='script')
    return ytop - 9.6


y = jtop - 12.0
arrow([(bx0 + 8, y), (bx0 + 8, jtop - 10.5)], size='small', color=GA, pen='1')
y = tbox(y, [r'\textbf{nation} (root)', r'$\hat s_n$: FRANCE=1, GERMANY=0'],
         [('n\\_nationkey', ['1', '2'], False), (r'$\phi_n=\hat s_n\cdot\mu_c$', [r'1$\cdot$4', r'0$\cdot$1'], True)],
         'orBox', 'cfmOrange', sep=False)
y = mu(y, r'$\mu_c$ on nationkey: \{1:4, 2:1\}')
y = tbox(y, r'\textbf{customer} (no predicate, $\hat s_c\equiv1$)',
         [('c\\_custkey', ['10', '11', '12'], False), ('c\\_nationkey', ['1', '1', '2'], False),
          (r'$\phi_c=\hat s_c\cdot\mu_o$', ['3', '1', '1'], True)], 'blueBox', 'cfmBlue')
y = mu(y, r'\textit{$\mu_o$ on custkey: \{10:3, 11:1, 12:1\}}')
y = tbox(y, r'\textbf{orders} (no predicate, $\hat s_o\equiv1$)',
         [('o\\_orderkey', ['100', '101', '102', '103'], False), ('o\\_custkey', ['10', '10', '11', '12'], False),
          (r'$\phi_o=\hat s_o\cdot\mu_l$', ['2', '1', '1', '1'], True)], 'blueBox', 'cfmBlue', sep=False)
y = mu(y, r'\textit{$\mu_l$ on orderkey: \{100:2,101:1,102:1,103:1\}}')
li_rows = [('l\\_orderkey', '100 100 100 101 102 102 103 103'.split(), False),
           ('l\\_quantity', '18 35 40 22 15 30 19 45'.split(), False),
           ('l\\_discount', '.02 .01 .03 .02 .06 .04 .07 .00'.split(), False),
           (r'$\phi_l=\hat s_l$', '0 1 1 1 0 1 0 1'.split(), True)]
y = tbox(y, [r'\textbf{lineitem} (leaf)', r'$\hat s_l=\mathds{1}[\,\mathrm{qty}\in[21,50]\wedge\mathrm{disc}\le.04\,]$'],
         li_rows + [('', [], False)], 'blueBox', 'cfmBlue', sep=False)
text(bx0 + 4, y + k(3.5), r'\textit{group-sum $\phi_l$ by l\_orderkey $\to\mu_l$}', size='script')
assert y >= IY0 + 1, f'join engine overflows by {IY0 + 1 - y:.1f} bp'
# ================================================================ write document
import os

IPE_CMD = os.environ.get('IPE_CMD', 'flatpak run --command={tool} org.otfried.Ipe')


def ipe_tool(tool):
    """Command prefix for an Ipe tool (Flatpak by default, else the binary on PATH)."""
    return IPE_CMD.format(tool=tool).split() if IPE_CMD else [tool]


def body(text):
    return text[text.index('<ipestyle'):]


def basic_isy():
    """Ipe's built-in 'basic' style sheet (arrows, marks, sizes) from the installed Ipe."""
    if IPE_CMD:
        cmd = ipe_tool('sh') + ['-c', 'cat /app/share/ipe/*/styles/basic.isy']
    else:
        cmd = ['sh', '-c', 'cat "$(dirname "$(command -v ipe)")"/../share/ipe/*/styles/basic.isy']
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def ipe_document():
    sizes = ''.join(f'<textsize name="{nm}" value="\\fontsize{{{f(sz * K)}}}{{{f(ld * K)}}}\\selectfont"/>\n'
                    for nm, sz, ld in (('tiny', 5, 6), ('script', 6, 7), ('footnote', 7, 8), ('small', 8, 10), ('large', 10, 12)))
    styles = [body(basic_isy()), body((STYLES / 'flocore.isy').read_text()),
              f'<ipestyle name="arch-sizes">\n{sizes}</ipestyle>',
              f'<ipestyle name="arch-layout">\n<layout paper="{W} {H}" origin="0 0" frame="{W} {H}" crop="yes"/>\n</ipestyle>']
    page = ('<page>\n<layer name="extent" edit="no"/>\n<layer name="alpha"/>\n'
            '<view layers="extent alpha" active="alpha"/>\n'
            f'<path layer="extent" fill="white">\n0 0 m\n{W} 0 l\n{W} {H} l\n0 {H} l\nh\n</path>\n'
            + '\n'.join(OUT) + '\n</page>')
    return ('<?xml version="1.0"?>\n<!DOCTYPE ipe SYSTEM "ipe.dtd">\n<ipe version="70218" creator="arch_fig.py">\n'
            + '\n'.join(styles) + '\n' + page + '\n</ipe>\n')


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['--ipe']:
        pathlib.Path(args[1]).write_text(ipe_document())
        print(f'wrote {args[1]}: {len(OUT)} objects, {W} x {H} bp')
        sys.exit(0)
    out = pathlib.Path(args[0] if args else HERE / 'figures' / 'arch_v3.pdf').resolve()
    tmp = out.with_name('.' + out.stem + '.ipe')        # beside the output: the Flatpak sandbox can read it
    tmp.write_text(ipe_document())
    try:
        subprocess.run(ipe_tool('ipetoipe') + ['-pdf', str(tmp), str(out)], check=True)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'wrote {out}: {len(OUT)} objects, {W} x {H} bp')
