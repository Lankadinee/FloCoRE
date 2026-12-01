"""Number of clusters K: accuracy, inference latency and model size against the setting (default 64). TPC-H-skew corr. left out
(user request, 2026-11-22): five workloads, one per dataset.

    .venv/bin/python ablation/plots/clusters.py      -> figures_noshrink/clusters.png   (--pdf, --metric p99 as in common)

Build arms (arms.py): K1, K4, K16, ref (64), K256. Each setting is a separately trained model on seed 1234; the reference also on seeds 1 and 2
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

SETTINGS = [("1", "K1"), ("4", "K4"), ("16", "K16"), ("64", "ref"), ("256", "K256")]
DEFAULT = "64"
XLABEL = "k-means clusters per table $K$"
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
           "clusters", width=7.4, cells=NO_CORR,
           foot=FOOT_BUILD + " TPC-H-skew corr. not shown.\n(c) the checkpoint file: the whole model, join keys included.\n" + FOOT_LAT)
