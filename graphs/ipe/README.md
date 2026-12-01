# Ipe figures for the paper (PVLDB template)

These are the Ipe drawing files for the FloCoRE paper. The PDF files here are both the figure and its
editable Ipe source: open one in Ipe, edit it, save it. Sizes and fonts were measured from the PVLDB
template (`\documentclass[sigconf, nonacm]{acmart}`, acmart v2.19 + `pvldb.sty`).

| File | Use |
|---|---|
| `../arch_fig.py` | generator for the pipeline figure, writes `../figures/arch_v3.pdf` |
| `flocore.isy` | style sheet: acmart's pdflatex fonts, its 9 pt size steps, and the FloCoRE colour palette |
| `flocore-column.isy` | layout override for single-column figures |
| `template_wide.pdf` | blank `figure*`: 504.40 bp = `\textwidth` (506.295 pt) |
| `template_col.pdf` | blank `figure`: 240.25 bp = `\columnwidth` (241.147 pt) |
| `style_check.pdf` | every text size and palette colour at print size |

## The pipeline figure (`../figures/arch_v3.pdf`, `\label{fig:pipeline}`)

Build it with:

```bash
python3 graphs/arch_fig.py               # writes graphs/figures/arch_v3.pdf
python3 graphs/arch_fig.py --ipe x.ipe   # writes only the Ipe XML
```

Re-running the script overwrites any hand edits made in Ipe. Make lasting changes in `arch_fig.py`.

```latex
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures/arch_v3.pdf}
\caption{Overview of the FloCoRE pipeline.}
\Description{...}
\label{fig:pipeline}
\end{figure*}
```

- **Layout.** The figure follows the original draw.io figure: Training (left) and Inference (right), each under a
  header bar. Training has (1) join-key conditioning and (2) per-cluster marginals on the top row, and (3) the
  amortized copula network on the bottom row. Inference has the SQL query, then (1) per-table selectivity (steps
  a, b, c) and (2) the join-engine worked example.
- **Scale.** This figure is drawn at design scale, 858 x 254 bp. `width=\textwidth` prints it at 0.588x, which is
  504 x 149 bp. Text then prints at 3.5 / 4.1 / 4.7 pt (Ipe sizes script / footnote / small). It is the only
  exception to the true-scale rule below.
- **Panel (2).** The CDF is piecewise linear between the stored knots (paper Sec. 4.4) and jumps at the atom
  (a = 56, p_v = 0.2). The Attr/CDF table uses the same numbers, and the predicate 34 <= A <= 98 maps to [0.2, 0.8].
- **Panel (3).** The top lane is the training data (chunk -> pairing -> target x1 - x0). The bottom lane is the
  model: t, e_c and E -> p_ij feed MLP g_theta, which gives grid V and then the Bernstein field. One orange bus
  carries (u, x_t, t) from the data lane into the model lane. Orange means sampled data; red means backprop only.
  - The MLP input is (e_c, p_ij, t). u and x_t enter only through the Bernstein basis
    (paper Eq. velnet; `flocore/copula/flow.py`, `VelNet.coeffs` and `VelNet.vel_chunks`).
  - p_ij is a row of a learned lookup table `nn.Embedding(n_pairs, emb)`, indexed only by the pair id (i, j).
    It takes no column data as input. It is trained together with the MLP (`Adam(net.parameters())`,
    `flocore/copula/fm24.py`). e_c is the fixed k-means centroid.
- **Inference.** This half reproduces the inference half of the old draw.io figure. Two deliberate differences:
  the customer subscript "+" is written as c, and the indicator is `\mathds{1}` from `dsfont`, because newtxmath
  has no double-struck 1.
- **Open points carried over from the original figure:**
  - The CoLSE sum is printed as 0.159, but 0.377 - 0.192 - 0.074 + 0.047 = 0.158.
  - "C_alpha at t*" is wording from the old transport method.
  - The singleton clusters are named S0/S1, but their centroids are named e_S1/e_S2.
- **The plots are illustrative.** The scatter, the velocity grid and the copula heat maps show shapes, not data.

## Rules for true-scale figures (made from the templates)

- Draw on layer `alpha`. Layer `extent` holds a locked white box that fixes the PDF width.
  To change the figure height, unlock `extent` and resize the box, keeping its width.
- Draw inside the box. Anything outside it widens the crop, and then `\includegraphics` shrinks the text.
- Text sizes: `normal` = 9 pt (body), `small` = 8 pt, `footnote` = 7 pt. Stay at 7 pt or larger.
- At scale 1.0, Ipe's `normal` text is exactly the 9 pt body text. This was checked on 2026-11-22 by compiling
  the paper with `style_check.pdf` inserted: the same word measures 31.91 x 8.37 pt in both.
- Colours: `cfmBlue`, `cfmOrange`, ... for lines; `blueBox`, `grnBox`, `orBox`, ... for box fills.
- Edit and save only in Ipe. Saving from Acrobat, Preview or Inkscape removes the Ipe data.
- Overleaf only needs the `.pdf`.

## Setup (server, 2026-11-22)

- Ipe 7.2.30 is installed as a user Flatpak (`flatpak install --user flathub org.otfried.Ipe`). This needs no sudo.
- The Flatpak sandbox has no LaTeX of its own. It uses the host TeX Live 2026 and may write only to the folders
  it was granted:
  `flatpak override --user --filesystem=host-os:ro --filesystem=<repo>/graphs --env=IPELATEXPATH=/run/host/usr/local/texlive/2026/bin/x86_64-linux org.otfried.Ipe`
- The Ipe window needs a display, so use `ssh -X` or Ipe on a laptop. The build script runs without one.
- If the paper's `acmart.cls` is upgraded, re-measure `\textwidth`, `\columnwidth` and the size steps before
  trusting the templates.
