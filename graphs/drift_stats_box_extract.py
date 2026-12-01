"""Refresh the FloCoRE values of the drift / streams box figure (graphs/drift_stats_box_fig.py) in
graphs/data/drift_stats_box.json from run folders. Only the FloCoRE entries and the source notes change; the
baselines are left as they are. Values are the bench summaries of the runs (<bench>.json).

  drift   <drift>/<scenario>/stale/bench    -> drift["Stale"][scenario]["FloCoRE"]      [p50, p90, p95, p99, max]
          <drift>/<scenario>/<arm>/bench    -> drift["Adapted"][scenario]["FloCoRE"]    arm: refresh (default) | refit
  streams <streams>/<stream>/bench          -> stats[stream]["FloCoRE"]                 [p50, p90, p95, p99]

    .venv/bin/python graphs/drift_stats_box_extract.py --drift runs_drift_refresh_ks --streams runs_streams_k
"""
import argparse, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ARM = {"refresh": "a retrain-free refresh on the drifted data (flocore refresh: keys, counts, marginals recounted; clusters and flow nets frozen)",
       "refit": "a refit on the drifted data"}


def stats(path, pcts):
    """The bench summary's percentiles (queries with a true count of 0 are not scored, flocore.bench.summary)."""
    j = json.load(open(path + ".json")); s = j["summary"]
    return [round(s[f"p{p}"], 3) for p in pcts], s["n"], j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drift", default="runs_drift_refresh"); ap.add_argument("--arm", default="refresh", choices=list(ARM))
    ap.add_argument("--streams", default="", help="streams run root; empty = leave panel (b) as it is")
    ap.add_argument("--seed", default="1234"); ap.add_argument("--json", default=os.path.join(HERE, "data", "drift_stats_box.json"))
    a = ap.parse_args()
    D = json.load(open(a.json)); ks = set(); n = set()
    for sc in D["scenarios"]:
        for phase, arm in (("Stale", "stale"), ("Adapted", a.arm)):
            v, k, j = stats(os.path.join(a.drift, sc.lower(), arm, "bench", f"imdb_s{a.seed}__job_light"), (50, 90, 95, 99))
            D["drift"][phase][sc]["FloCoRE"] = v + [round(j["summary"]["max"], 3)]; n.add(k)
            print(f"[extract] {sc:12s} {phase:8s} {D['drift'][phase][sc]['FloCoRE']}  n={k}")
    f = os.path.join(a.drift, D["scenarios"][0].lower(), a.arm, "models", f"imdb_s{a.seed}.refresh.json")
    note = f"key sample {json.load(open(f))['key_sample']}, " if os.path.exists(f) else ""
    D["source"]["flocore_drift"] = (f"{a.drift}/<scenario>/{{stale,{a.arm}}}/bench/imdb_s{a.seed}__job_light.json ({note}seed {a.seed}, "
                                    f"{sorted(n)} JOB-light queries); Stale = base model on the drifted workload, Adapted = {ARM[a.arm]}")
    if a.streams:
        ns = {}
        for name, w in zip(D["stats"], ("ins_heavy", "upd_heavy")):
            v, k, _ = stats(os.path.join(a.streams, w, "bench", f"stats_s{a.seed}__{w}"), (50, 90, 95, 99))
            D["stats"][name]["FloCoRE"] = v; ns[name] = k
            print(f"[extract] {name:12s} {v}  n={k}")
        D["source"]["flocore_stats"] = f"{a.streams}/<stream>/bench/stats_s{a.seed}__<stream>.json (seed {a.seed}; queries {ns})"
    json.dump(D, open(a.json, "w"), indent=1)
    print(f"[extract] wrote {a.json}")


if __name__ == "__main__":
    main()
