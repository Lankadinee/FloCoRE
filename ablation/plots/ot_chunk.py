"""OT chunk size S: p95 q-error against the setting, one line per workload (default 8).

    .venv/bin/python ablation/plots/ot_chunk.py      -> figures_noshrink/ot_chunk.png   (--pdf: also the .pdf)

Build arms (arms.py): every setting is a separate trained model on seed 1234; the reference also on seeds 1 and 2,
whose min-max is the tick beside the default point. All six workloads where run (the study first ran flow settings only where
>= 10 % of queries read a copula pair; the other datasets were added 2026-11-22, fill_gaps.py) (S = 1).

    draw_p95(ax)   p95 q-error over all queries, log (draws on a given axis, for combined figures)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FOOT_BUILD, draw_settings, single_panel  # noqa: E402

SETTINGS = [("1", "S1"), ("2", "S2"), ("8", "ref"), ("32", "S32")]
XLABEL = "OT chunk size $S$"


def draw_p95(ax, title="p95 q-error", cells=CELLS):
    return draw_settings(ax, SETTINGS, key="p95", default="8", title=title, xlabel=XLABEL, cells=cells)


if __name__ == "__main__":
    single_panel(lambda ax: draw_p95(ax, "p95 q-error vs OT chunk size"), "ot_chunk", foot=FOOT_BUILD, width=4.6, cells=CELLS)
