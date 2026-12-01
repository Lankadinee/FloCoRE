r"""Copula read-out walk-through (paper Sec. 4.6) as a one-column Ipe figure.

A toy example: u-nodes {0, .5, 1}, reference points w and v-knots {0, .25, .5, .75, 1},
n = 2 Euler steps (h = 1/2).  Stages: (1) Euler integration -> Q(w|u_s), (2) running max +
inversion -> H(v|u_s), (3) hat-function integration -> C-bar, (4) margin correction -> C.
Every number below was recomputed by hand from the stage before.

Drawn at design width 320 bp; \includegraphics[width=\columnwidth] prints it at 0.751x
(text 4.5 / 5.3 pt for Ipe sizes script / footnote).

Usage:  python3 graphs/readout_fig.py [out.pdf]     (default graphs/figures/readout.pdf)
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ipe_draw import (HERE, OUT, arrow, build, circle, line, mark, poly, rect, text)  # noqa: E402

W = 320.0
PUR = '0.45 0.40 0.80'          # reference points / curves
COR = '0.85 0.38 0.23'          # clipped / violated / corrected
LAV = '0.93 0.92 0.99'          # result boxes
ROSE = '0.99 0.93 0.91'
GRID = '0.8 0.8 0.8'
S, F = 'script', 'footnote'


def stage(y0, h, title, right=None):
    rect(4, y0, W - 8, h, r=4, fill='0.985 0.985 0.98', stroke='0.75 0.75 0.75', pen='0.5')
    text(10, y0 + h - 10, r'\textbf{' + title + '}', size=F)
    if right:
        text(W - 10, y0 + h - 10, right, size=S, ha='right')


def result(x, y, w, h, s, fill=LAV, stroke=PUR, size=F):
    rect(x, y, w, h, r=2, fill=fill, stroke=stroke, pen='0.5')
    text(x + w / 2, y + h / 2, s, size=size, ha='center', va='center')


def down(y):                     # arrow between stages: from y (bottom of upper stage) down 8
    arrow([(W / 2, y - 0.5), (W / 2, y - 7.5)], size='tiny', color='0.4 0.4 0.4', pen='0.5')


# ------------------------------------------------------------------ layout (top-down)
H1, H2, H3, H4, GAP = 100, 96, 102, 92, 8
y4 = 4
y3 = y4 + H4 + GAP
y2 = y3 + H3 + GAP
y1 = y2 + H2 + GAP
H = y1 + H1 + 4

# ================================================================== 1  Euler integration
stage(y1, H1, r'1 \;$\cdot$\; Euler integration on a fixed grid $\to$ transport map $Q(w\mid u_s)$',
      r'shown for $u=.5$')
T = {0: 34, 0.5: 82, 1: 130}
Y1 = lambda v: y1 + 22 + v * 54
for x in (T[0.5], T[1]):
    line(x, Y1(-0.14), x, Y1(1.14), stroke=GRID, pen='0.3')
for v in (0, 1):
    line(T[0], Y1(v), T[1], Y1(v), stroke='0.6 0.6 0.6', pen='0.3', dash='dashed')
paths = {0: [0, 0, 0], .25: [.25, 0, 0], .5: [.5, .6, .5], .75: [.75, .55, .40], 1: [1, 1, 1]}
for w, xs in paths.items():
    col = COR if w == .75 else PUR
    pts = [(T[t], Y1(v)) for t, v in zip((0, .5, 1), xs)]
    poly(pts, stroke=col, pen='0.8')
    for p in pts:
        mark(*p, 'disk', 'small', col)
    text(T[0] - 4, Y1(w), {0: '$w{=}0$', .25: '.25', .5: '.5', .75: '.75', 1: '1'}[w], size=S, ha='right', va='center')
for t, v in [(.5, -.10), (.5, -.05), (.5, 1.10), (1, -.10), (1, 1.05)]:   # unclipped positions
    circle(T[t], Y1(v), 1.4, stroke=COR, pen='0.4')
text(T[1] + 4, Y1(1), '1*', size=S, va='center')
text(T[1] + 4, Y1(.5) + 2, '.50', size=S, va='center')
text(T[1] + 4, Y1(.4) - 2, '.40', size=S, va='center', color=COR)
text(T[1] + 4, Y1(0), '0*', size=S, va='center')
for t, s in [(0, '$t{=}0$'), (.5, r'$1/2$'), (1, '$1$')]:
    text(T[t], y1 + 6, s, size=S, ha='center')
text((T[0] + T[.5]) / 2, y1 + 6, 'step 1', size=S, ha='center', color='0.5 0.5 0.5')
text((T[.5] + T[1]) / 2, y1 + 6, 'step 2', size=S, ha='center', color='0.5 0.5 0.5')
# right: update rule, table, worked line
rx = 152
text(rx, y1 + 78, r'$x_{j+1}=\mathrm{clip}_{[0,1]}\bigl(x_j+1/2\cdot v_\theta(.5,x_j,t_j)\bigr)$', size=S)
cols = [rx + 6, rx + 34, rx + 62, rx + 92, rx + 124]
rect(rx, y1 + 62, 150, 8, r=1.5, fill=LAV, stroke=PUR, pen='0.4')
for x, h_ in zip(cols, ['$w$', r'$v_\theta$ at $0$', r'$x_{1/2}$', r'$v_\theta$ at $1/2$', r'$Q(w\,|\,.5)$']):
    text(x, y1 + 66, h_, size=S, ha='center', va='center')
rows = [('0', '$-.2$', '0*', '$-.2$', '0*'), ('.25', '$-.6$', '0*', '$-.2$', '0*'), ('.50', '$+.2$', '.60', '$-.2$', '.50'),
        ('.75', '$-.4$', '.55', '$-.3$', '.40'), ('1', '$+.2$', '1*', '$+.1$', '1*')]
for i, r in enumerate(rows):
    yy = y1 + 55 - i * 7
    for j, (x, v) in enumerate(zip(cols, r)):
        col = COR if ('*' in v or (i == 3 and j == 4)) else 'black'
        text(x, yy, v, size=S, ha='center', color=col)
text(rx, y1 + 13, r'$w{=}.75$: $.75+1/2\cdot(-.4)=.55\ \to\ .55+1/2\cdot(-.3)=.40$', size=S)
text(rx, y1 + 5, r'* clipped to $[0,1]$; \ coral: order violated ($.40<.50$)', size=S)
down(y1)

# ================================================================== 2  monotone inversion
stage(y2, H2, r'2 \;$\cdot$\; Running max and inversion $\to$ conditional CDF $H(v\mid u_s)$', r'$u=.5$')
qx = [52, 70, 88, 106, 124]
for k, (lab, vals) in enumerate([('$Q$ raw', ['0', '0', '.50', '.40', '1']), ('run.\\ max', ['0', '0', '.50', '.50', '1'])]):
    yy = y2 + 78 - k * 10
    text(10, yy, lab, size=S, va='center')
    for x, v in zip(qx, vals):
        text(x, yy, v, size=S, ha='center', va='center', color=COR if x == qx[3] else 'black')
rect(qx[3] - 7, y2 + 64.5, 14, 17, r=1.5, stroke=COR, pen='0.4')
# plot H(v | .5)
X2 = lambda v: 26 + v * 100
Y2 = lambda h: y2 + 13 + h * 46
poly([(X2(0), Y2(1.05)), (X2(0), Y2(0)), (X2(1.05), Y2(0))], stroke='black', pen='0.4')
for v in (0, .25, .5, .75, 1):
    text(X2(v), Y2(0) - 6.5, f'{v:g}'.replace('0.', '.') if v not in (0, 1) else f'{v:g}', size=S, ha='center')
text(X2(0) - 3, Y2(0), '0', size=S, ha='right', va='center')
text(X2(0) - 3, Y2(1), '1', size=S, ha='right', va='center')
text(X2(0) - 3, Y2(.55), '$H$', size=S, ha='right', va='center')
text(X2(1.05), Y2(0) - 6.5, '$v$', size=S, ha='center')
poly([(X2(0), Y2(.25)), (X2(.5), Y2(.5)), (X2(.5), Y2(.75))], stroke='black', pen='0.4', dash='dashed')
line(X2(0), Y2(0), X2(0), Y2(.25), stroke=COR, pen='1.4')
Hk = [(0, 0), (.25, .375), (.5, .75), (.75, .875), (1, 1)]
poly([(X2(v), Y2(h)) for v, h in Hk], stroke=PUR, pen='0.8')
for v, h in Hk:
    mark(X2(v), Y2(h), 'disk', 'small', PUR)
rx = 140
text(rx, y2 + 76, r'$H(v_j\,|\,.5)=Q^{-1}(v_j)$: share of reference', size=S)
text(rx, y2 + 68, r'points with $Q\le v_j$ (the $w$ are uniform)', size=S)
text(rx, y2 + 57, r'$v{=}.25$: \ $.25+.25\cdot(.25-0)/(.50-0)=.375$', size=S)
text(rx, y2 + 47, r'$v{=}0$: atom of mass $.25$ ($Q{=}0$ for $w\le.25$);', size=S)
text(rx + 18, y2 + 40, r'$H(0)=0$ imposed', size=S)
text(rx, y2 + 30, r'dashed: generalized inverse; \ solid: knots,', size=S)
text(rx + 18, y2 + 23, r'linear in between', size=S)
result(rx, y2 + 5, 170, 13, r'$H(\cdot\mid .5)=[0,\ .375,\ .75,\ .875,\ 1]$')
down(y2)

# ================================================================== 3  hat integration
stage(y3, H3, r'3 \;$\cdot$\; Hat-function integration over $u$ $\to$ preliminary $\bar C(u,v)$')
cx = [34, 62, 82, 102, 122, 142]
rect(8, y3 + 72, 142, 9, r=1.5, fill='0.95 0.95 0.93', stroke='0.6 0.6 0.6', pen='0.4')
for x, h_ in zip(cx, [r'$u_s\backslash v$', '0', '.25', '.5', '.75', '1']):
    text(x, y3 + 76.5, h_, size=S, ha='center', va='center')
Ht = [('$u_1{=}0$', ['0', '.625', '.75', '.875', '1']), ('$u_2{=}.5$', ['0', '.375', '.75', '.875', '1']),
      ('$u_3{=}1$', ['0', '.125', '.25', '.375', '1'])]
for i, (lab, vals) in enumerate(Ht):
    yy = y3 + 66 - i * 9
    if i == 1:
        rect(8, yy - 4.5, 142, 9, r=1.5, fill=LAV, stroke=PUR, pen='0.4')
    for x, v in zip(cx, [lab] + vals):
        text(x, yy, v, size=S, ha='center', va='center')
text(10, y3 + 33, r'row $u_2$ = result of stage 2', size=S)
# hats l_s(z) with nodes 0, .5, 1
X3 = lambda z: 176 + z * 120
Y3 = lambda h: y3 + 49 + h * 31
poly([(X3(0), Y3(0)), (X3(0), Y3(1)), (X3(.5), Y3(0))], closed=True, fill='0.82 0.80 0.95', stroke=None)
poly([(X3(0), Y3(0)), (X3(.5), Y3(1)), (X3(.5), Y3(0))], closed=True, fill='0.88 0.88 0.86', stroke=None, opacity='75%')
line(X3(0), Y3(0), X3(1), Y3(0), stroke='black', pen='0.4')
poly([(X3(0), Y3(1)), (X3(.5), Y3(0))], stroke=PUR, pen='0.7')
poly([(X3(0), Y3(0)), (X3(.5), Y3(1)), (X3(1), Y3(0))], stroke='0.25 0.25 0.25', pen='0.7')
poly([(X3(.5), Y3(0)), (X3(1), Y3(1))], stroke='0.25 0.25 0.25', pen='0.6', dash='dashed')
line(X3(.5), Y3(0), X3(.5), Y3(1), stroke=COR, pen='0.4', dash='dashed')
text(X3(0) - 2, Y3(1), r'$\ell_1$', size=S, ha='right', va='center')
text(X3(.5), Y3(1) + 1.5, r'$\ell_2$', size=S, ha='center', va='bottom')
text(X3(1) + 2, Y3(1), r'$\ell_3$', size=S, va='center')
for z, s in [(0, '0'), (.5, '$u=.5$'), (1, '1')]:
    text(X3(z), Y3(0) - 6.5, s, size=S, ha='center')
text(X3(.5), y3 + 33, r'$L_s(.5)=\int_0^{.5}\ell_s$: \ $(.25,\ .25,\ 0)$', size=S, ha='center')
result(8, y3 + 17, W - 16, 11,
       r'$\bar C(u,v)=\sum_s L_s(u)\,H(v\,|\,u_s)$, \ e.g. $\bar C(.5,.5)=.25{\cdot}.75+.25{\cdot}.75+0=.375$', size=S)
rect(8, y3 + 4, W - 16, 11, r=2, fill=ROSE, stroke=COR, pen='0.5')
text(W / 2, y3 + 9.5, r'$F_V(v)=\bar C(1,v)=[0,.375,.625,.75,1]\neq$ uniform \quad 2-increasing \checkmark\ \ '
     r'$\bar C(u,1)=u$ \checkmark', size=S, ha='center', va='center')
down(y3)

# ================================================================== 4  margin correction
stage(y4, H4, r'4 \;$\cdot$\; Margin correction $\to$ valid copula $C(u,v)=\bar C\bigl(u,F_V^{-1}(v)\bigr)$')
X4 = lambda v: 26 + v * 90
Y4 = lambda p: y4 + 14 + p * 56
poly([(X4(0), Y4(1.05)), (X4(0), Y4(0)), (X4(1.05), Y4(0))], stroke='black', pen='0.4')
line(X4(0), Y4(0), X4(1), Y4(1), stroke='black', pen='0.4', dash='dashed')
FV = [(0, 0), (.25, .375), (.5, .625), (.75, .75), (1, 1)]
poly([(X4(v), Y4(p)) for v, p in FV], stroke=PUR, pen='0.8')
for v, p in FV:
    mark(X4(v), Y4(p), 'disk', 'small', PUR)
arrow([(X4(0), Y4(.5)), (X4(.375) - 0.5, Y4(.5))], size='tiny', color=COR, pen='0.6')
arrow([(X4(.375), Y4(.5)), (X4(.375), Y4(0) + 0.5)], size='tiny', color=COR, pen='0.6')
text(X4(0) - 3, Y4(.5), '.5', size=S, ha='right', va='center', color=COR)
text(X4(.375), Y4(0) - 6.5, '.375', size=S, ha='center', color=COR)
text(X4(0) - 3, Y4(0), '0', size=S, ha='right', va='center')
text(X4(0) - 3, Y4(1), '1', size=S, ha='right', va='center')
text(X4(1), Y4(0) - 6.5, '1', size=S, ha='center')
text(X4(1) + 2, Y4(1), '$F_V$', size=S, va='center', color=PUR)
text(X4(1.05), Y4(0) - 6.5, '$v$', size=S, ha='left')
rx = 132
text(rx, y4 + 71, r'(a) invert the margin at $v=.5$:', size=S)
text(rx + 8, y4 + 62, r'$F_V^{-1}(.5)=.25+.25\cdot(.5-.375)/(.625-.375)=.375$', size=S)
text(rx, y4 + 51, r'(b) read $\bar C$ at the re-ranked point:', size=S)
text(rx + 8, y4 + 43, r'$H(.375\,|\,u_s)=(.6875,\ .5625,\ .1875)$', size=S)
text(rx + 8, y4 + 35, r'$C(.5,.5)=.25{\cdot}.6875+.25{\cdot}.5625+0$', size=S)
result(rx, y4 + 15, 178, 13, r'$C(.5,.5)=.3125$ \ (uncorrected $.375$)')
text(rx, y4 + 6, r'$C(1,.5)=.5$ \checkmark; \ $uv=.25\le.3125\le\min(u,v)=.5$ \checkmark', size=S)

if __name__ == '__main__':
    build(sys.argv[1] if len(sys.argv) > 1 else HERE / 'figures' / 'readout.pdf', W, H, 'readout_fig.py')
