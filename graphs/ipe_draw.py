"""Small helpers for drawing Ipe figures from Python (shared by the *_fig.py Ipe scripts).

Coordinates are Ipe points (bp), y up.  Text is LaTeX, typeset by Ipe with the preamble of
ipe/flocore.isy.  build() writes the Ipe XML and converts it to an Ipe-editable PDF with ipetoipe.
"""
import os
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
STYLES = HERE / 'ipe'
OUT = []            # drawing objects of the current page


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



def circle(cx, cy, r, **kw):
    path(f'{f(r)} 0 0 {f(r)} {f(cx)} {f(cy)} e\n', **kw)


# ---------------------------------------------------------------- document + build
IPE_CMD = os.environ.get('IPE_CMD', 'flatpak run --command={tool} org.otfried.Ipe')


def ipe_tool(tool):
    """Command prefix for an Ipe tool (Flatpak by default, else the binary on PATH)."""
    return IPE_CMD.format(tool=tool).split() if IPE_CMD else [tool]


def _body(text):
    return text[text.index('<ipestyle'):]


def basic_isy():
    """Ipe's built-in 'basic' style sheet (arrows, marks, sizes) from the installed Ipe."""
    if IPE_CMD:
        cmd = ipe_tool('sh') + ['-c', 'cat /app/share/ipe/*/styles/basic.isy']
    else:
        cmd = ['sh', '-c', 'cat "$(dirname "$(command -v ipe)")"/../share/ipe/*/styles/basic.isy']
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def ipe_document(W, H, creator):
    styles = [_body(basic_isy()), _body((STYLES / 'flocore.isy').read_text()),
              f'<ipestyle name="page-layout">\n<layout paper="{W} {H}" origin="0 0" frame="{W} {H}" crop="yes"/>\n</ipestyle>']
    page = ('<page>\n<layer name="extent" edit="no"/>\n<layer name="alpha"/>\n'
            '<view layers="extent alpha" active="alpha"/>\n'
            f'<path layer="extent" fill="white">\n0 0 m\n{W} 0 l\n{W} {H} l\n0 {H} l\nh\n</path>\n'
            + '\n'.join(OUT) + '\n</page>')
    return (f'<?xml version="1.0"?>\n<!DOCTYPE ipe SYSTEM "ipe.dtd">\n<ipe version="70218" creator="{creator}">\n'
            + '\n'.join(styles) + '\n' + page + '\n</ipe>\n')


def build(out_pdf, W, H, creator):
    """Write the page as an Ipe-editable PDF (LaTeX is run by ipetoipe)."""
    out = pathlib.Path(out_pdf).resolve()
    tmp = out.with_name('.' + out.stem + '.ipe')        # beside the output: the Flatpak sandbox can read it
    tmp.write_text(ipe_document(W, H, creator))
    try:
        subprocess.run(ipe_tool('ipetoipe') + ['-pdf', str(tmp), str(out)], check=True)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'wrote {out}: {len(OUT)} objects, {W} x {H} bp')
