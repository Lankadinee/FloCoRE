"""Read-out grid: p95 q-error and inference latency against the hat nodes n_s (default 32) and the inversion knots N
(default 128) of the copula read-out.

    .venv/bin/python ablation/plots/readout_grid.py      -> figures_noshrink/readout_grid.png   (--pdf: also the .pdf)

Arms (arms.py): ns16, ref (32), ns64; N64, ref (128), N256. Read-time arms: every setting reads the same trained model
(seed 1234), so a difference between settings is the setting's effect, not retraining noise. One line per workload;
all six workloads (TPC-H-unif and JOB-light have few pair queries: 6 and 32).

Rows: n_s, then N. Panels (each draws on a given axis, for combined figures):
    draw_p95(ax, axis)       p95 q-error over all queries, log;              axis = "ns" or "N"
    draw_latency(ax, axis)   mean latency of the queries that read a copula pair (ms), linear from 0
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FOOT_LAT, FOOT_FLOW, draw_settings, panels, tag  # noqa: E402

AXES = {"ns": dict(settings=[("16", "ns16"), ("32", "ref"), ("64", "ns64")], default="32", xlabel="hat nodes $n_s$"),
        "N": dict(settings=[("64", "N64"), ("128", "ref"), ("256", "N256")], default="128", xlabel="inversion knots $N$")}


def _draw(ax, axis, key, title, cells):
    a = AXES[axis]
    return draw_settings(ax, a["settings"], key=key, default=a["default"], title=title, xlabel=a["xlabel"], cells=cells)


def draw_p95(ax, axis="ns", title="p95 q-error", cells=CELLS):
    return _draw(ax, axis, "p95", title, cells)


def draw_latency(ax, axis="ns", title="latency of pair queries", stat="act_ms_mean", cells=CELLS):
    return _draw(ax, axis, stat, title, cells)


if __name__ == "__main__":
    panels([[lambda ax: draw_p95(ax, "ns", f"{tag(0)} p95 q-error, all queries"),
             lambda ax: draw_latency(ax, "ns", f"{tag(1)} latency of pair queries, mean")],
            [lambda ax: draw_p95(ax, "N", f"{tag(2)} p95 q-error, all queries"),
             lambda ax: draw_latency(ax, "N", f"{tag(3)} latency of pair queries, mean")]],
           "readout_grid", foot=FOOT_FLOW + "\n" + FOOT_LAT, cells=CELLS)
