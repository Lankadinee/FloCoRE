"""Net width: accuracy, model size and inference speed against the width of the velocity nets (default 256).

    .venv/bin/python ablation/plots/net_width.py      -> figures_noshrink/net_width.png   (--pdf: also the .pdf)

Build arms (arms.py): width64, width128, ref (256), width512. Each width is a separately trained model on seed 1234; the
reference also on seeds 1 and 2 (min-max tick beside the default). First run on STATS-CEB and TPC-H-skew only (the >= 10 %
pair-query rule); the other datasets were added 2026-11-22 (fill_gaps.py). A workload is drawn where run.

Panels (each draws on a given axis, for combined figures):
    draw_p95(ax)        p95 q-error over all queries, log
    draw_size(ax)       checkpoint file (solid: the whole model, join keys included) and the flow nets in it (dashed,
                        hollow), MB per dataset
    draw_latency(ax)    mean latency of the queries that read a copula pair (ms)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FOOT_COMMIT, FOOT_LAT, draw_settings, load, panels, tag  # noqa: E402

SETTINGS = [("64", "width64"), ("128", "width128"), ("256", "ref"), ("512", "width512")]
XLABEL = "velocity net width"
WIDTH_CELLS = CELLS                                                    # drawn where run
MODEL_CELLS = [c for c in WIDTH_CELLS if c[1] != "corrpair"]            # one line per model (corrpair shares template's)


def draw_p95(ax, title="p95 q-error", cells=WIDTH_CELLS):
    return draw_settings(ax, SETTINGS, key="p95", default="256", title=title, xlabel=XLABEL, cells=cells)


def draw_size(ax, title="model size", cells=MODEL_CELLS):
    draw_settings(ax, SETTINGS, key="net_mb", default="256", cells=cells, ls="--", hollow=True)
    out = draw_settings(ax, SETTINGS, key="ckpt_mb", default="256", title=title, xlabel=XLABEL, cells=cells, ylabel="MB")
    top = max(r["ckpt_mb"] for _, a in SETTINGS for d, w, _ in cells if (r := load(a, d, w)) is not None)
    ax.set_ylim(0, top * 1.12)
    return out


def draw_latency(ax, title="latency of pair queries", stat="act_ms_mean", cells=WIDTH_CELLS):
    return draw_settings(ax, SETTINGS, key=stat, default="256", title=title, xlabel=XLABEL, cells=cells)


if __name__ == "__main__":
    panels([lambda ax: draw_p95(ax, f"{tag(0)} p95 q-error"),
            lambda ax: draw_size(ax, f"{tag(1)} model size (MB)"),
            lambda ax: draw_latency(ax, f"{tag(2)} latency of pair queries, mean")],
           "net_width", cells=WIDTH_CELLS, width=7.4,
           foot="Seed 1234; each width is a separately trained model. Grey line: the default; short tick beside it: min-max over seeds "
                "1234, 1, 2 (where visible).\n(b) solid: checkpoint file, the whole model with join keys; dashed, hollow: the flow nets in it. "
                "Resident join keys do not change with width.\n"
                "A workload is drawn where at least two widths were run. "
                + FOOT_COMMIT + "\n" + FOOT_LAT)
