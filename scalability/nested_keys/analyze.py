"""Tables and verdict values from a nested-keys run: OUT/results/cells.csv + the per-shape bench npz files.
Re-runnable; every number is read from files written by run_cells.py / flocore. Figures: fig_keys.py.

Outputs (OUT/results/): TABLES.md, per_query.csv, checks.json.

    .venv/bin/python scalability/nested_keys/analyze.py --out runs_nested_keys
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SHAPES = ("pair", "chainA", "chainB", "star", "full")
STR_COLS = {"cell", "knob", "group", "encoding", "skew", "timestamp", "commit"}


def load_cells(csv_path):
    last = {}
    for r in csv.DictReader(open(csv_path)):      # append-only csv: the last row of a knob wins (--redo)
        last[r["knob"]] = r
    for r in last.values():
        for k, v in r.items():
            if v in ("", None):
                r[k] = None
            elif k not in STR_COLS:
                try:
                    r[k] = int(v) if v.lstrip("-").isdigit() else float(v)
                except ValueError:
                    pass
    return last


def per_query(cells, out):
    """One row per (cell, shape, query) from the bench npz files, with the root id from the query tag."""
    rows = []
    for knob, r in cells.items():
        qman = json.load(open(os.path.join(HERE, "queries", f"{r['cell']}_manifest.json")))
        for sh in SHAPES:
            p = os.path.join(out, "bench", knob, f"nestkeys_s1234__{sh}")
            wl = os.path.join(HERE, "queries", f"{r['cell']}_{sh}.sql")
            if not os.path.exists(p + ".npz"):
                continue
            z = np.load(p + ".npz")
            lines = [ln for ln in open(wl) if ln.strip()]
            tags = [ln.rsplit("||", 1)[1].strip() for ln in lines]
            assert len(tags) == len(z["est"]), (knob, sh)
            trues = np.array([float(ln.split("||")[1]) for ln in lines])
            assert np.array_equal(trues, z["true"]), (knob, sh, "stored truths differ from the workload")
            for tag, e, t, q, ms in zip(tags, z["est"], z["true"], z["qerr"], z["ms"]):
                rows.append(dict(knob=knob, group=r["group"], width=r["width"], n_fk=r["n_fk"], shape=sh,
                                 root=int(tag.split("-")[0][2:]), n_tables=len(qman["shapes"][sh]["tables"]),
                                 true=float(t), est=float(e), ratio=float(e) / max(float(t), 1.0), qerr=float(q), ms=float(ms)))
    return rows


def checks(cells, pq):
    """Verdict values of rules R1-R6 (thresholds in the EXP-069 record); a rule whose cells are absent is skipped."""
    c = {}
    width = sorted((r for r in cells.values() if r["group"] == "width"), key=lambda r: r["width"])
    if any(r.get("oracle_n") for r in cells.values()):
        orc = [r for r in cells.values() if r.get("oracle_n")]
        c["R1_oracle_max_rel_err"] = max(r["oracle_max_rel_err"] for r in orc)
        c["R1_oracle_exact"] = f"{sum(r['oracle_n_exact'] for r in orc)}/{sum(r['oracle_n'] for r in orc)}"
    if width:
        p50 = [r["pair_q_p50"] for r in width]; p95 = [r["pair_q_p95"] for r in width]
        c["R2_pair_p50_by_width"] = dict(zip([r["width"] for r in width], p50)); c["R2_pair_p50_span"] = max(p50) - min(p50)
        c["R2_pair_p95_by_width"] = dict(zip([r["width"] for r in width], p95)); c["R2_pair_p95_maxmin"] = max(p95) / min(p95)
        c["R3_build_wall_by_width"] = {r["width"]: r["build_wall_s"] for r in width}
        c["R3_build_w8_over_min"] = width[-1]["build_wall_s"] / min(r["build_wall_s"] for r in width)
        c["R3_pair_ms_p50_by_width"] = {r["width"]: r["pair_ms_p50"] for r in width}
        c["R3_chainA_ms_p50_by_width"] = {r["width"]: r["chainA_ms_p50"] for r in width}
        w2 = next((r for r in width if r["width"] == 2), None)
        if w2:
            c["R3_pair_ms_w8_over_w2"] = width[-1]["pair_ms_p50"] / w2["pair_ms_p50"]
        xs = np.array([r["width"] for r in width if r["width"] >= 2]); ys = np.array([r["chainA_ms_p50"] - r["pair_ms_p50"] for r in width if r["width"] >= 2])
        c["R3_chainA_extra_ms_per_added_join"] = float(np.polyfit(xs - 1, ys, 1)[0]) if len(xs) > 1 else None   # chainA adds w-1 joins over pair
    rel = {}
    for knob in cells:
        a = {q["root"]: q for q in pq if q["knob"] == knob and q["shape"] == "pair"}
        b = {q["root"]: q for q in pq if q["knob"] == knob and q["shape"] == "chainA"}
        if a and b:
            assert all(a[k]["true"] == b[k]["true"] for k in a), knob          # lossless added joins
            rel[knob] = max(abs(a[k]["est"] - b[k]["est"]) / max(a[k]["est"], 1.0) for k in a)
    c["R2_chainA_vs_pair_max_rel"] = rel
    g, l = cells.get("w3"), cells.get("local")
    if g and l:
        c["R4_local_vs_global"] = dict(tuples=(g["distinct_key_tuples"], l["distinct_key_tuples"]), domain_product=(g["column_domain_product"], l["column_domain_product"]),
                                       pair_p50=(g["pair_q_p50"], l["pair_q_p50"]), pair_ms_p50=(g["pair_ms_p50"], l["pair_ms_p50"]), model_mb=(g["model_mb"], l["model_mb"]))
    keys = sorted((r for r in cells.values() if r["group"] == "keys" or r["knob"] == "w3"), key=lambda r: r["distinct_key_tuples"])
    c["R5_by_tuples"] = [dict(knob=r["knob"], tuples=r["distinct_key_tuples"], pair_ms_p50=r["pair_ms_p50"], model_mb=r["model_mb"], build_wall_s=r["build_wall_s"],
                              pair_p50=r["pair_q_p50"], pair_p95=r["pair_q_p95"]) for r in keys]
    if len(keys) >= 2:
        c["R5_latency_ratio_vs_tuple_ratio"] = (keys[-1]["pair_ms_p50"] / keys[0]["pair_ms_p50"], keys[-1]["distinct_key_tuples"] / keys[0]["distinct_key_tuples"])
        c["R5_monotone_ms"] = all(keys[i]["pair_ms_p50"] <= keys[i + 1]["pair_ms_p50"] for i in range(len(keys) - 1))
        c["R5_monotone_mb"] = all(keys[i]["model_mb"] <= keys[i + 1]["model_mb"] for i in range(len(keys) - 1))
    corner = {k: cells[k] for k in ("fk3", "corner", "corner-w", "corner-fk", "corner-k", "corner-skew") if k in cells}
    if "corner" in corner and "fk3" in corner:
        dec = {}
        for sh in ("pair", "star", "full"):
            base, cor = corner["fk3"].get(f"{sh}_q_p50"), corner["corner"].get(f"{sh}_q_p50")
            if base is None or cor is None:
                continue
            gap = cor - base
            dec[sh] = dict(fk3=base, corner=cor, gap=gap,
                           recovered={k: (cor - corner[k][f"{sh}_q_p50"]) / gap if gap and corner[k].get(f"{sh}_q_p50") is not None else None
                                      for k in ("corner-w", "corner-fk", "corner-k", "corner-skew") if k in corner})
        c["R6_corner_decomposition"] = dec
    return c


def tables(cells, pq, c, out):
    commits = sorted({r["commit"] for r in cells.values()})
    L = [f"# Nested composite keys on the v2 recipe (EXP-069 design; flow, 8 Euler steps, seed 1234, 48 roots per shape, reps 3)\n",
         f"Run root `{out}`, FloCoRE-v2 commit(s) {', '.join(commits)}. Cells: {', '.join(cells)}.\n"]
    L.append("## Cells\n")
    L.append("| knob | width | n_fk | leaf keys | encoding | skew | key cols | distinct tuples | domain product | build wall s | tables s | fm max s | nets | model MB | oracle max rel err | oracle exact |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in cells.items():
        orc = (f"{r['oracle_max_rel_err']:.1e} | {r['oracle_n_exact']}/{r['oracle_n']}" if r.get("oracle_n") else "skipped | skipped")
        L.append(f"| {k} | {r['width']} | {r['n_fk']} | {r['leaf_keys']:,} | {r['encoding']} | {r['skew']} | {r['key_columns']} | {r['distinct_key_tuples']:,} | {r['column_domain_product']:.2e} | "
                 f"{r['build_wall_s']} | {r['build_tables_s']} | {r['fm_train_s_max']} | {r['n_nets']} | {r['model_mb']} | {orc} |")
    L.append("\n## Accuracy and latency per shape (q-error p50 / p95 / p99 / max; ms mean / p50 / p95 per query; views = pair decodes per pass)\n")
    L.append("| knob | shape | n | q p50 | q p95 | q p99 | q max | ms mean | ms p50 | ms p95 | views |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in cells.items():
        for sh in SHAPES:
            if r.get(f"{sh}_n") is None:
                continue
            L.append(f"| {k} | {sh} | {r[f'{sh}_n']} | {r[f'{sh}_q_p50']:.3f} | {r[f'{sh}_q_p95']:.3f} | {r[f'{sh}_q_p99']:.3f} | {r[f'{sh}_q_max']:.2f} | "
                     f"{r[f'{sh}_ms_mean']:.2f} | {r[f'{sh}_ms_p50']:.2f} | {r[f'{sh}_ms_p95']:.2f} | {r[f'{sh}_n_views']} |")
    L.append("\n## Bias direction (median est/true per shape)\n")
    L.append("| knob | " + " | ".join(SHAPES) + " |"); L.append("|---|" + "---|" * len(SHAPES))
    for k in cells:
        vals = []
        for sh in SHAPES:
            x = [q["ratio"] for q in pq if q["knob"] == k and q["shape"] == sh]
            vals.append(f"{np.median(x):.3f}" if x else "")
        L.append(f"| {k} | " + " | ".join(vals) + " |")
    L.append("\n## Verdict values (rules R1-R6 of the EXP-069 record)\n")
    L.append("```json\n" + json.dumps(c, indent=1, default=str) + "\n```")
    open(os.path.join(out, "results", "TABLES.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_nested_keys", help="run root written by run_cells.py")
    a = ap.parse_args()
    out = os.path.abspath(a.out); res = os.path.join(out, "results")
    cells = load_cells(os.path.join(res, "cells.csv"))
    pq = per_query(cells, out)
    with open(os.path.join(res, "per_query.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pq[0].keys())); w.writeheader(); w.writerows(pq)
    c = checks(cells, pq)
    json.dump(c, open(os.path.join(res, "checks.json"), "w"), indent=1, default=str)
    tables(cells, pq, c, out)
    print(f"[analyze] {len(cells)} cells, {len(pq)} per-query rows -> {res}/TABLES.md, per_query.csv, checks.json")
    print(json.dumps({k: v for k, v in c.items() if not isinstance(v, (list, dict))}, indent=1))


if __name__ == "__main__":
    main()
