"""Euler steps n: p95 q-error and inference latency against the read-time integration steps of the flow (default 8).

    .venv/bin/python ablation/plots/euler_steps.py      -> figures_noshrink/euler_steps.png   (--pdf: also the .pdf)

Arms (arms.py): steps1, steps2, steps4, ref (8), steps16, steps32. Read-time arms: every setting reads the same trained
model (seed 1234), so a difference between settings is the setting's effect, not retraining noise. One line per
workload, all six (TPC-H-unif and JOB-light have few pair queries: 6 and 32).

Panels (each draws on a given axis, for combined figures):
    draw_p95(ax)       p95 q-error over all queries, log
    draw_latency(ax)   mean latency of the queries that read a copula pair (ms), linear from 0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FOOT_LAT, FOOT_FLOW, draw_settings, panels, tag  # noqa: E402

SETTINGS = [("1", "steps1"), ("2", "steps2"), ("4", "steps4"), ("8", "ref"), ("16", "steps16"), ("32", "steps32")]
XLABEL = "Euler steps $n$"


def draw_p95(ax, title="p95 q-error", cells=CELLS):
    return draw_settings(ax, SETTINGS, key="p95", default="8", title=title, xlabel=XLABEL, cells=cells)


def draw_latency(ax, title="latency of pair queries", stat="act_ms_mean", cells=CELLS):
    return draw_settings(ax, SETTINGS, key=stat, default="8", title=title, xlabel=XLABEL, cells=cells)


if __name__ == "__main__":
    panels([lambda ax: draw_p95(ax, f"{tag(0)} p95 q-error, all queries"),
            lambda ax: draw_latency(ax, f"{tag(1)} latency of pair queries, mean")],
           "euler_steps", foot=FOOT_FLOW + "\n" + FOOT_LAT, cells=CELLS)
