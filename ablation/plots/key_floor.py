"""Stored key fraction below 1 %: where key sampling starts to cost accuracy, with the default per-cluster floor of 1000
rows and with the floor lowered to 1 row (the stored fraction is then the nominal one).

    .venv/bin/python ablation/plots/key_floor.py      -> figures_noshrink/key_floor.png   (--pdf, --metric p99 as in common)

Read-time arms (arms.py), seed-1234 models, one key sample each (KEY_SAMPLE_SEED 0):
    floor 1000 (dashed, hollow): ks001 ks005 ks01 ks02 ks05 ks10 ks25 ks50   (0.1 % ... 50 %)
    floor 1    (solid):          ks00001_r1 ks0001_r1 ks001_r1 ks005_r1 ks01_r1 ks10_r1   (0.001 % ... 10 %)
    both end at the reference (100 %, all keys).

Panels (each draws on a given axis, for combined figures):
    draw_memory(ax)   resident join keys, MB, log
    draw_p95(ax)      p95 q-error (or --metric), log
    draw_max(ax)      max q-error, log
    draw_latency(ax)  mean inference latency per query (ms)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CELLS, FOOT_LAT, draw_settings, panels, tag  # noqa: E402

LABELS = ["0.001%", "0.01%", "0.1%", "0.5%", "1%", "2%", "5%", "10%", "25%", "50%", "100%"]
FLOOR1 = dict(zip(LABELS, ["ks00001_r1", "ks0001_r1", "ks001_r1", "ks005_r1", "ks01_r1", "-", "-", "ks10_r1", "-", "-", "ref"]))
FLOOR1000 = dict(zip(LABELS, ["-", "-", "ks001", "ks005", "ks01", "ks02", "ks05", "ks10", "ks25", "ks50", "ref"]))
XLABEL = "join-key rows stored (nominal fraction)"
MODEL_CELLS = [c for c in CELLS if c[1] != "corrpair"]


def _both(ax, key, title, cells, ylabel=None, log=None, ycap=100.0):
    draw_settings(ax, list(FLOOR1000.items()), key=key, default="100%", cells=cells, ls="--", hollow=True, log=log, ycap=ycap,
                  ylabel=ylabel)
    return draw_settings(ax, list(FLOOR1.items()), key=key, default="100%", title=title, xlabel=XLABEL, cells=cells,
                         ylabel=ylabel, log=log, ycap=ycap, overlay=True)


def draw_memory(ax, title="resident join keys", cells=MODEL_CELLS):
    return _both(ax, "key_mb", title, cells, ylabel="MB (log)", log=True)


def draw_p95(ax, title="p95 q-error", cells=CELLS):
    return _both(ax, "p95", title, cells, ycap=1e15)            # no cap: the collapse spans ten decades


def draw_max(ax, title="max q-error", cells=CELLS):
    return _both(ax, "max", title, cells, ycap=1e15)


def draw_latency(ax, title="inference latency, mean", cells=CELLS):
    return _both(ax, "ms_mean", title, cells)


def rotated(draw, title):
    """draw(ax, title), then the x tick labels at 45 degrees (eleven ticks)."""
    def f(ax):
        r = draw(ax, title)
        for t in ax.get_xticklabels():
            t.set_rotation(45); t.set_ha("right"); t.set_fontsize(6.2)
        return r
    return f


if __name__ == "__main__":
    panels([[rotated(draw_memory, f"{tag(0)} resident join keys"), rotated(draw_p95, f"{tag(1)} p95 q-error")],
            [rotated(draw_max, f"{tag(2)} max q-error"), rotated(draw_latency, f"{tag(3)} inference latency, mean")]],
           "key_floor", width=7.4, pad_in=0.35,
           foot="Seed 1234, one key sample per setting (KEY_SAMPLE_SEED 0); model and checkpoint file identical in every setting. Solid: "
                "per-cluster floor lowered to 1 row (KEY_SAMPLE_MIN_ROWS = 1), so the nominal fraction is what is stored. Dashed, hollow: "
                "the default floor of 1000 rows per sampled cluster, below ~5 % most clusters sit at the floor. Grey line: all keys.\n"
                + FOOT_LAT)
