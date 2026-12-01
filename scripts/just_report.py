"""Metrics table from Justfile run artifacts: <OUT>/bench/<ds>_s<seed>__<wl>.json (flocore bench --out),
<OUT>/models/<ds>_s<seed>.train.json (wall clock written by `just train`), checkpoint size on disk.
Nothing here is typed in; every cell is read from those files."""
import argparse, glob, json, os

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs_just"); ap.add_argument("--dataset"); a = ap.parse_args()
pat = f"{a.out}/bench/{a.dataset or '*'}_s*__*.json"
files = sorted(glob.glob(pat))
if not files:
    raise SystemExit(f"no bench results match {pat}")
hdr = ["dataset", "workload", "steps", "n", "q p50", "q p90", "q p95", "q p99", "q max", "train s", "inf ms mean", "inf ms p50", "inf ms p99", "setup s", "load s", "model MB", "checkpoint"]
rows = []
for f in files:
    b = json.load(open(f)); s = b["summary"]; ck = b["ckpt"]
    tj = os.path.splitext(ck)[0] + ".train.json"
    train = json.load(open(tj))["train_wall_s"] if os.path.exists(tj) else None
    mb = os.path.getsize(ck) / 2**20 if os.path.exists(ck) else b.get("ckpt_mb")
    wl = os.path.basename(f).split("__", 1)[1][:-5]
    rows.append([b["dataset"], wl, b["flow_steps"], s["n"],
                 f"{s['p50']:.3f}", f"{s['p90']:.3f}", f"{s['p95']:.3f}", f"{s['p99']:.3f}", f"{s['max']:.1f}",
                 f"{train:.1f}" if train is not None else "n/a", f"{s['ms_mean']:.2f}", f"{s['ms_p50']:.2f}", f"{s['ms_p99']:.2f}",
                 f"{b['setup_s']:.2f}", f"{b['load_s']:.2f}", f"{mb:.2f}", os.path.basename(ck)])
w = [max(len(str(x)) for x in col) for col in zip(hdr, *rows)]
line = lambda r: "| " + " | ".join(str(x).ljust(k) for x, k in zip(r, w)) + " |"
print(line(hdr)); print("|" + "|".join("-" * (k + 2) for k in w) + "|")
for r in rows:
    print(line(r))
print("\nq = q-error over queries with true > 0 (decisions/0001); inference ms = per-query wall clock of the full estimate call "
      "(per-query copula decode, no cache; graphed decode); setup s = copula construction incl. graph capture and dial calibration; "
      "train s = wall clock of `flocore build` for this seed (all tables, shared stage + flow nets); model MB = checkpoint on disk (lzma).")
