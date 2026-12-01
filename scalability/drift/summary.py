"""Data drift on IMDB (scalability/drift/run.sh, refresh.sh): per scenario the q-error distribution and cost of the stale
base model, of the retrain-free refresh and of a refit on the drifted data, read from the run's bench / train / refresh
files; an arm the run root does not hold is left out. -> <out>/SUMMARY.md, summary.json"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--scenarios", default="cardinality outliers scale skew"); ap.add_argument("--seed", default="1234")
a = ap.parse_args()
name = f"imdb_s{a.seed}"


def arm(root):
    b = os.path.join(root, "bench", f"{name}__job_light.json")
    if not os.path.exists(b):
        return None
    j = json.load(open(b)); s = j["summary"]; t = os.path.join(root, "models", f"{name}.train.json")
    w, f = os.path.join(root, "models", f"{name}.wall.json"), os.path.join(root, "models", f"{name}.refresh.json")
    if os.path.exists(w):                                  # refresh arm: wall clock of the command + its steps
        R = json.load(open(f))
        return dict(n=s["n"], p50=s["p50"], p95=s["p95"], p99=s["p99"], max=s["max"], ms_mean=s["ms_mean"], ms_p99=s["ms_p99"], ckpt_mb=j["ckpt_mb"],
                    train_s=json.load(open(w))["refresh_wall_s"], steps={k: R[k] for k in ("load_ckpt_s", "load_data_s", "refresh_s", "sample_s", "save_s")},
                    key_sample=R["key_sample"], keys_new=R["refresh"]["keys_new"], keys_gone=R["refresh"]["keys_gone"])
    return dict(n=s["n"], p50=s["p50"], p95=s["p95"], p99=s["p99"], max=s["max"], ms_mean=s["ms_mean"], ms_p99=s["ms_p99"], ckpt_mb=j["ckpt_mb"],
                train_s=json.load(open(t))["train_wall_s"] if os.path.exists(t) else None)


have = lambda *p: os.path.isdir(os.path.join(a.out, *p))
rows = [("undrifted", "base", arm(os.path.join(a.out, "base")))] if have("base") else []
for s in a.scenarios.split():
    rows += [(s, k, arm(os.path.join(a.out, s, k))) for k in ("stale", "refresh", "refit") if have(s, k)]
base_train = next((r["train_s"] for s, k, r in rows if k == "base" and r), None)
L = ["# Data drift on IMDB (JOB-light, drifted truths): stale base model, retrain-free refresh, refit on the drifted data\n",
     "| scenario | arm | n | q p50 | q p95 | q p99 | q max | inf ms mean | inf ms p99 | ckpt MB | adapt s (wall) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for s, k, r in rows:
    if r is None:
        L.append(f"| {s} | {k} | not recorded | | | | | | | | |"); continue
    tr = r["train_s"] if k != "stale" else None
    L.append(f"| {s} | {k} | {r['n']} | {r['p50']:.3f} | {r['p95']:.3f} | {r['p99']:.3f} | {r['max']:.1f} | {r['ms_mean']:.2f} | {r['ms_p99']:.2f} | "
             f"{r['ckpt_mb']:.2f} | {('%.1f' % tr) if tr is not None else ('0 (base model, built in %.1f)' % base_train if base_train else '0 (base model)')} |")
fr = [(s, r) for s, k, r in rows if k == "refresh" and r]
if fr:
    L += ["", "Refresh steps (s): the wall clock above is the whole command, python start-up included.", "",
          "| scenario | key sample | load base ckpt | load data | recount + marginals | sample | save (lzma) | new keys | gone keys |", "|---|---|---|---|---|---|---|---|---|"]
    for s, r in fr:
        t = r["steps"]
        L.append(f"| {s} | {r['key_sample']} | {t['load_ckpt_s']} | {t['load_data_s']} | {t['refresh_s']} | {t['sample_s']} | {t['save_s']} | {r['keys_new']:,} | {r['keys_gone']:,} |")
json.dump([dict(scenario=s, arm=k, **(r or {})) for s, k, r in rows], open(os.path.join(a.out, "summary.json"), "w"), indent=1)
open(os.path.join(a.out, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
