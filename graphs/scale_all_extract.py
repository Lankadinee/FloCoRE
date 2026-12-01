"""Collect the values of the 4 x 4 scalability figure (graphs/scale_all_fig.py) into graphs/data/scale_all.json.

Reads the result files of three runs and copies the plotted values, nothing is recomputed:
  joins  <- <chain>/results/groups.csv   (just chain;  join depth and fan-out, synthetic chain + TPC-DS star)
  keys   <- <nested>/results/cells.csv   (just nested; key width cells w1..w8, every table built, three query shapes)
            <pair>/results/cells.csv     (run_cells.py --pair-only: only the two tables of the single composite-key join built.
                                          Distinct-key cells k1e3..k1e6c are read from here whole; each width cell gets this
                                          build's time, size and net count as "pair_build", next to its full build)
  size   <- <size>/results/size.json     (just size;   TPC-H SF1, 3, 10, 30)

    .venv/bin/python graphs/scale_all_extract.py
    .venv/bin/python graphs/scale_all_extract.py --chain runs_depth_fanout --nested runs_nested_keys --size "out=runs_table_size_arrow" --json graphs/data/scale_all_full.json
"""
import argparse, csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTH_CELLS = ("w1", "w2", "w3", "w4", "w6", "w8")
KEY_CELLS = ("k1e3", "k1e4", "w3", "k1e6c")       # k1e6c: 1e6 keys, every one referenced by the 2M-row fact table. Not plotted:
#   k1e6 (uniform draws reference 864,605 of 1e6) and k1e7 (1,812,349 of 9,984,600: 2M rows cannot reference 1e7 keys)
SHAPES = ("pair", "chainA", "chainB")


def joins(root):
    out = {}
    for r in csv.DictReader(open(os.path.join(root, "results", "groups.csv"))):
        s = out.setdefault(r["dataset"], {}).setdefault(r["variant"], [])
        s.append(dict(n_tables=int(r["n_tables"]), n=int(r["n"]), **{k: float(r[k]) for k in ("q_p50", "q_p95", "q_p99", "q_max", "ms_mean", "ms_p50", "ms_p95")}))
    for d in out.values():
        for v in d.values():
            v.sort(key=lambda p: p["n_tables"])
    return out


def keys(root, pair_root):
    def read(root):
        last = {}
        for r in csv.DictReader(open(os.path.join(root, "results", "cells.csv"))):     # append-only: the last row of a knob wins
            last[r["knob"]] = r
        return last
    full, pair = read(root), read(pair_root)

    def cell(k, last, shapes=SHAPES):
        r = last[k]
        d = dict(knob=k, width=int(r["width"]), distinct_key_tuples=int(r["distinct_key_tuples"]), leaf_keys=int(r["leaf_keys"]), build_wall_s=float(r["build_wall_s"]),
                 model_mb=float(r["model_mb"]), n_nets=int(r["n_nets"]), commit=r["commit"])
        for sh in shapes:
            d[sh] = {m: float(r[f"{sh}_{m}"]) for m in ("q_p50", "q_p95", "q_p99", "q_max", "ms_mean", "ms_p50", "ms_p95")}
        return d
    def both(k):
        d, p = cell(k, full), cell(k, pair, SHAPES[:1])
        d["pair_build"] = {m: p[m] for m in ("build_wall_s", "model_mb", "n_nets", "commit")}
        return d
    return dict(width=[both(k) for k in WIDTH_CELLS], distinct=[cell(k, pair, SHAPES[:1]) for k in KEY_CELLS])


def size(root):
    S = json.load(open(os.path.join(root, "results", "size.json")))
    keep = ("arm", "sf", "rows_lineitem", "tree", "build_wall_s", "build_peak_rss_gb", "ckpt_mb", "bench_gpu_mb_tree")
    return [{k: r[k] for k in keep if k in r} for r in sorted(S["size"], key=lambda r: r["sf"])], S.get("source", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default="runs_depth_fanout_ks"); ap.add_argument("--nested", default="runs_nested_keys_ks")
    ap.add_argument("--nested-pair", default="runs_nested_keys_pair_ks", help="two-table (fact + deepest level) builds of the distinct-key cells")
    ap.add_argument("--size", default="runs_table_size_ks"); ap.add_argument("--note", default="key sample 0.5, seed 1234")
    ap.add_argument("--json", default=os.path.join(HERE, "data", "scale_all.json"))
    a = ap.parse_args()
    sz, src = size(a.size)
    out = dict(note=a.note, source=dict(joins=os.path.join(a.chain, "results", "groups.csv"), keys=os.path.join(a.nested, "results", "cells.csv"),
                                        keys_distinct=os.path.join(a.nested_pair, "results", "cells.csv"),
                                        size=os.path.join(a.size, "results", "size.json"), size_commits=src.get("commits")),
               joins=joins(a.chain), keys=keys(a.nested, a.nested_pair), size=sz)
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=1)
    print(f"[extract] wrote {a.json}")


if __name__ == "__main__":
    main()
