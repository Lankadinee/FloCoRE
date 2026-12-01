"""Tables from OUT/results/arms.csv -> OUT/results/TABLES.md and summary.json.

Per scale factor: one row per (scheme, frac | cap) with the seed-aggregated q-error
distribution against the truths (median over seeds of each percentile; the max column is the
largest over seeds), the same percentiles of the estimate ratio against the full-key
estimates (the sampling error alone), resident key bytes relative to full, bench peak GPU
memory, mean latency and the seed-0 lzma checkpoint size.

    .venv/bin/python scalability/key_sampling/analyze.py --out runs_key_sampling
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np


def f(x, d=3):
    return "" if x in ("", None) else (f"{float(x):.{d}f}" if isinstance(x, (int, float, str)) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_key_sampling")
    a = ap.parse_args()
    res = os.path.join(a.out, "results")
    with open(os.path.join(res, "arms.csv")) as fh:
        rows = [r for r in csv.DictReader(fh) if r["n"] not in ("", "0")]
    groups = defaultdict(list)
    for r in rows:
        key = (r["sf"], r["scheme"], r["frac"], r["cap"])
        groups[key].append(r)
    sfs = sorted({r["sf"] for r in rows}, key=lambda s: (0, int(s[2:])) if s[:2] == "sf" and s[2:].isdigit() else (1, s))
    out, summary = [], []
    out.append("# Key sampling: sampled join-key rows vs the full-key engine (GPU engine, 323 tree queries)\n")
    out.append("q-error columns: median over seeds of each percentile (max: largest over seeds). "
               "`vs full` columns: percentiles of max(est/full, full/est) over the 323 queries, i.e. the sampling "
               "error alone; `changed` = queries whose estimate moved. `keys` = resident join-key + cluster-id bytes "
               "relative to the full checkpoint; GPU peak = max allocated during the bench; ckpt = lzma file of the "
               "seed-0 arm.\n")
    for sf in sfs:
        out.append(f"\n## {sf}\n")
        out.append("| arm | seeds | keys | rows kept | p50 | p95 | p99 | max | vs full p50 | p95 | p99 | max | changed | "
                   "ms mean | GPU peak MB | ckpt MB |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        order = sorted((k for k in groups if k[0] == sf),
                       key=lambda k: (k[1] != "full", k[1], -(float(k[2]) if k[2] else 0), k[3]))
        for k in order:
            g = groups[k]
            med = lambda c: float(np.median([float(r[c]) for r in g if r[c] != ""])) if any(r[c] != "" for r in g) else None
            mx = lambda c: float(np.max([float(r[c]) for r in g if r[c] != ""])) if any(r[c] != "" for r in g) else None
            arm = "full keys" if k[1] == "full" else (f"{k[1]} frac {float(k[2]):g}" if k[2] else f"{k[1]} cap {int(k[3]):,}")
            ck = [r["ckpt_mb"] for r in g if r["ckpt_mb"] != ""]
            d = dict(sf=sf, scheme=k[1], frac=k[2], cap=k[3], seeds=len(g), key_frac=med("key_frac"),
                     rows_kept=med("rows_kept"), rows_total=med("rows_total"),
                     p50=med("p50"), p95=med("p95"), p99=med("p99"), max=mx("max"),
                     r_p50=med("r_p50"), r_p95=med("r_p95"), r_p99=med("r_p99"), r_max=mx("r_max"), r_n_changed=med("r_n_changed"),
                     ms_mean=med("ms_mean"), gpu_peak_mb=med("gpu_peak_mb"), ckpt_mb=float(ck[0]) if ck else None)
            summary.append(d)
            out.append(f"| {arm} | {len(g)} | {d['key_frac']:.3f} | {d['rows_kept'] / d['rows_total']:.3f} | {d['p50']:.3f} | "
                       f"{d['p95']:.3f} | {d['p99']:.3f} | {d['max']:.2f} | "
                       + (f"{d['r_p50']:.4f} | {d['r_p95']:.4f} | {d['r_p99']:.4f} | {d['r_max']:.3f} | {int(d['r_n_changed'])} | "
                          if d["r_p50"] is not None else "| | | | | ")
                       + f"{d['ms_mean']:.2f} | {d['gpu_peak_mb']:.0f} | {f(d['ckpt_mb'], 1)} |")
    open(os.path.join(res, "TABLES.md"), "w").write("\n".join(out) + "\n")
    json.dump(summary, open(os.path.join(res, "summary.json"), "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
