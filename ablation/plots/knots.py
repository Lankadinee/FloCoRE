"""Quantile knots J: p95 q-error and inference latency against the number of knots per cluster marginal (default 64).

    .venv/bin/python ablation/plots/knots.py      -> figures_noshrink/knots.png   (--pdf: also the .pdf)

Arms (arms.py): knots8, knots16, knots32, ref (64), knots128. Seed 1234; the reference also on seeds 1 and 2. One line
per workload.

Panels (each draws on a given axis, for combined figures):
    draw_p95(ax)       p95 q-error, log
    draw_latency(ax)   mean inference latency per query (ms), linear from 0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FOOT, FOOT_LAT, draw_settings, panels, tag  # noqa: E402

SETTINGS = [("8", "knots8"), ("16", "knots16"), ("32", "knots32"), ("64", "ref"), ("128", "knots128")]
XLABEL = "quantile knots $J$"


def draw_p95(ax, title="p95 q-error"):
    return draw_settings(ax, SETTINGS, key="p95", default="64", title=title, xlabel=XLABEL)


def draw_latency(ax, title="inference latency", stat="ms_mean"):
    return draw_settings(ax, SETTINGS, key=stat, default="64", title=title, xlabel=XLABEL)


if __name__ == "__main__":
    panels([lambda ax: draw_p95(ax, f"{tag(0)} p95 q-error"), lambda ax: draw_latency(ax, f"{tag(1)} inference latency, mean")],
           "knots", foot=FOOT + "\n" + FOOT_LAT)
