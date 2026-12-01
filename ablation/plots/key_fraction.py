"""Stored key fraction: memory, accuracy and inference time against the share of join-key rows the join engine keeps
(default 1 = all).

    .venv/bin/python ablation/plots/key_fraction.py      -> figures_noshrink/key_fraction.png   (--pdf: also the .pdf)

Read-time arms (arms.py): ks001, ks005, ks01, ks02, ks05 (added 2026-11-22), ks10, ks25, ks50, ref (1.0). The learned model and the checkpoint file are untouched; at load the
join engine keeps a sample of each fact-table cluster's join-key rows and reweights them (flocore/sample.py). Seed 1234,
one key sample per fraction. All six workloads.

Panels (each draws on a given axis, for combined figures):
    draw_memory(ax)    resident join keys (solid) and GPU peak during the bench (dashed, hollow), MB per dataset, log
    draw_p95(ax)       p95 q-error over all queries, log
    draw_latency(ax)   mean inference latency per query (ms)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FOOT_LAT, draw_settings, panels, tag  # noqa: E402

SETTINGS = [("0.1%", "ks001"), ("0.5%", "ks005"), ("1%", "ks01"), ("2%", "ks02"), ("5%", "ks05"), ("10%", "ks10"), ("25%", "ks25"), ("50%", "ks50"), ("100%", "ref")]
XLABEL = "join-key rows stored"
MODEL_CELLS = [c for c in CELLS if c[1] != "corrpair"]       # memory is per dataset: corrpair shares TPC-H-skew's model


def draw_memory(ax, title="memory", cells=MODEL_CELLS):
    draw_settings(ax, SETTINGS, key="gpu_peak_mb", default="100%", cells=cells, ls="--", hollow=True, log=True)
    return draw_settings(ax, SETTINGS, key="key_mb", default="100%", title=title, xlabel=XLABEL, cells=cells, ylabel="MB (log)", log=True)


def draw_p95(ax, title="p95 q-error", cells=CELLS):
    return draw_settings(ax, SETTINGS, key="p95", default="100%", title=title, xlabel=XLABEL, cells=cells)


def draw_latency(ax, title="inference latency", stat="ms_mean", cells=CELLS):
    return draw_settings(ax, SETTINGS, key=stat, default="100%", title=title, xlabel=XLABEL, cells=cells)


if __name__ == "__main__":
    panels([lambda ax: draw_memory(ax, f"{tag(0)} memory"),
            lambda ax: draw_p95(ax, f"{tag(1)} p95 q-error"),
            lambda ax: draw_latency(ax, f"{tag(2)} inference latency, mean")],
           "key_fraction", width=7.6,
           foot="Seed 1234, one key sample per fraction; model and checkpoint file identical in every setting. Grey line: the default (all keys); "
                "short tick beside it: min-max over seeds 1234, 1, 2.\n"
                "(a) solid: join-key rows resident at inference; dashed, hollow: GPU peak during the bench (incl. CUDA context). "
                "TPC-H-unif and TPC-H-skew have the same key size.\n"
                "Each sampled cluster keeps at least 1000 rows (flocore/sample.py, min_rows): below ~5 % most clusters sit at that floor, "
                "so 0.1 % to 2 % store nearly the same rows (key_floor.png: the floor lowered to 1 row).\n"
                + FOOT_LAT)
