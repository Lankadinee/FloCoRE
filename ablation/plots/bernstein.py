"""Bernstein degree m: p95 q-error against the setting, one line per workload (default 24).

    .venv/bin/python ablation/plots/bernstein.py      -> figures_noshrink/bernstein.png   (--pdf: also the .pdf)

Build arms (arms.py): every setting is a separate trained model on seed 1234; the reference also on seeds 1 and 2,
whose min-max is the tick beside the default point. All six workloads where run (the study first ran flow settings only where
>= 10 % of queries read a copula pair; the other datasets were added 2026-11-22, fill_gaps.py) (m = 8).

    draw_p95(ax)   p95 q-error over all queries, log (draws on a given axis, for combined figures)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FOOT_BUILD, draw_settings, single_panel  # noqa: E402

SETTINGS = [("4", "m4"), ("8", "m8"), ("16", "m16"), ("24", "ref"), ("32", "m32")]
XLABEL = "Bernstein degree $m$"


def draw_p95(ax, title="p95 q-error", cells=CELLS):
    return draw_settings(ax, SETTINGS, key="p95", default="24", title=title, xlabel=XLABEL, cells=cells)


if __name__ == "__main__":
    single_panel(lambda ax: draw_p95(ax, "p95 q-error vs Bernstein degree"), "bernstein", foot=FOOT_BUILD, width=4.6, cells=CELLS)
