"""Uniform knot levels: p95 q-error and inference latency with the 64 knots at tail-dense (default) or evenly spaced
quantile levels.

    .venv/bin/python ablation/plots/knot_levels.py      -> figures_noshrink/knot_levels.png   (--pdf: also the .pdf)

Arms (arms.py): ref (tail-dense), knots_uniform. Slope charts, one line per workload. Seed 1234; the reference also on
seeds 1 and 2.

Panels (each draws on a given axis, for combined figures):
    draw_p95(ax)       p95 q-error, log
    draw_latency(ax)   mean inference latency per query (ms), linear from 0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FOOT, FOOT_LAT, draw_settings, panels, tag  # noqa: E402

DEFAULT = "tail-dense\n(default)"
SETTINGS = [(DEFAULT, "ref"), ("uniform", "knots_uniform")]
XLABEL = "quantile levels of the 64 knots"


def draw_p95(ax, title="p95 q-error"):
    return draw_settings(ax, SETTINGS, key="p95", default=DEFAULT, title=title, xlabel=XLABEL)


def draw_latency(ax, title="inference latency", stat="ms_mean"):
    return draw_settings(ax, SETTINGS, key=stat, default=DEFAULT, title=title, xlabel=XLABEL)


if __name__ == "__main__":
    panels([lambda ax: draw_p95(ax, f"{tag(0)} p95 q-error"), lambda ax: draw_latency(ax, f"{tag(1)} inference latency, mean")],
           "knot_levels", foot=FOOT + "\n" + FOOT_LAT, width=5.6)
