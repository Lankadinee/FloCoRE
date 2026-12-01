"""Heavy-key singletons H: accuracy, inference latency and model size against the setting (default 500). TPC-H-skew corr. left out
(user request, 2026-11-22): five workloads, one per dataset.

    .venv/bin/python ablation/plots/heavy_keys.py      -> figures_noshrink/heavy_keys.png   (--pdf, --metric p99 as in common)

Build arms (arms.py): H0, H50, ref (500), H2000. Each setting is a separately trained model on seed 1234; the reference also on seeds 1 and 2
(min-max tick beside the default).

Panels (each draws on a given axis, for combined figures):
    draw_p95(ax)       p95 q-error over all queries (or --metric), log
    draw_latency(ax)   mean inference latency per query (ms)
    draw_size(ax)      checkpoint file, the whole model with join keys (MB)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FOOT_BUILD, FOOT_LAT, draw_settings, panels, tag  # noqa: E402

SETTINGS = [("0", "H0"), ("50", "H50"), ("500", "ref"), ("2000", "H2000")]
DEFAULT = "500"
XLABEL = "heavy-key singletons $H$"
NO_CORR = [c for c in CELLS if c[1] != "corrpair"]          # one workload per dataset


def draw_p95(ax, title="p95 q-error", cells=NO_CORR):
    return draw_settings(ax, SETTINGS, key="p95", default=DEFAULT, title=title, xlabel=XLABEL, cells=cells)


def draw_latency(ax, title="inference latency, mean", stat="ms_mean", cells=NO_CORR):
    return draw_settings(ax, SETTINGS, key=stat, default=DEFAULT, title=title, xlabel=XLABEL, cells=cells)


def draw_size(ax, title="model size", cells=NO_CORR):
    return draw_settings(ax, SETTINGS, key="ckpt_mb", default=DEFAULT, title=title, xlabel=XLABEL, cells=cells, ylabel="MB")


if __name__ == "__main__":
    panels([lambda ax: draw_p95(ax, f"{tag(0)} p95 q-error"),
            lambda ax: draw_latency(ax, f"{tag(1)} inference latency, mean"),
            lambda ax: draw_size(ax, f"{tag(2)} model size (checkpoint, MB)")],
           "heavy_keys", width=7.4, cells=NO_CORR,
           foot=FOOT_BUILD + " TPC-H-skew corr. not shown.\n(c) the checkpoint file: the whole model, join keys included.\n" + FOOT_LAT)
