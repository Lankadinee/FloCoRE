"""Atom budget: p95 q-error and inference latency against the number of exact atoms per column (default 128).

    .venv/bin/python ablation/plots/atom_budget.py      -> figures_noshrink/atom_budget.png   (--pdf: also the .pdf)

Arms (arms.py): atoms0, atoms8, atoms32, ref (128); hollow at budget 0: atoms0_cc (no atoms, an equality predicate read
as a unit interval). Seed 1234; the reference also on seeds 1 and 2. One line per workload.

Panels (each draws on a given axis, for combined figures):
    draw_p95(ax)       p95 q-error, log
    draw_latency(ax)   mean inference latency per query (ms), linear from 0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FOOT, FOOT_LAT, draw_settings, panels, tag  # noqa: E402

SETTINGS = [("0", "atoms0"), ("8", "atoms8"), ("32", "atoms32"), ("128", "ref")]
EXTRA = ("0", "atoms0_cc")
XLABEL = "exact atoms per column"


def draw_p95(ax, title="p95 q-error"):
    return draw_settings(ax, SETTINGS, key="p95", default="128", extra=EXTRA, title=title, xlabel=XLABEL)


def draw_latency(ax, title="inference latency", stat="ms_mean"):
    return draw_settings(ax, SETTINGS, key=stat, default="128", extra=EXTRA, title=title, xlabel=XLABEL)


if __name__ == "__main__":
    panels([lambda ax: draw_p95(ax, f"{tag(0)} p95 q-error"), lambda ax: draw_latency(ax, f"{tag(1)} inference latency, mean")],
           "atom_budget", foot=FOOT + "\nHollow: budget 0 with an equality read as a unit interval. $\\blacktriangle$: off scale.\n" + FOOT_LAT)
