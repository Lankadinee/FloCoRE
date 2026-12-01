"""Tables of the ablation, read from the run artifacts only (nothing is typed in).

    .venv/bin/python ablation/analyze.py            # -> results/cells.csv, results/ablation.json, results/TABLES.md

Reads ``runs/<arm>[@ks<f>]/bench/*.{json,npz}`` and ``runs/<build arm>/models/*.train.json``. One row per
(arm, key series, dataset, workload, seed): the q-error distribution, the paired comparison against the
reference of the same key series and seed 1234 (``stats.paired``), the same on the queries that read a
gated pair, the workload's retraining-noise band (reference on three seeds), the costs, and the verdict
(``stats.verdict``). The figure scripts read ``results/ablation.json`` and no run folder.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
RUNS = os.environ.get("ABL_RUNS", os.path.join(HERE, "runs"))
RES = os.environ.get("ABL_RESULTS", os.path.join(HERE, "results"))
# A root of re-measured cost (rerun_cost.py): where it has a bench or a build, its timings replace the main root's.
# Estimates must be bitwise equal; everything but cost comes from RUNS.
COST_RUNS = os.environ.get("ABL_COST_RUNS", "")
COST_KEYS = ("ms_p50", "ms_mean", "ms_p99")
COST_META = ("setup_s", "load_s", "gpu_peak_mb")
N_COST = dict(bench=0, build=0)

import stats  # noqa: E402
from arms import ARMS, CELLS, NOISE_SEEDS, REF_SEED, SWEEP_DEFAULT, SWEEP_LABEL, build_arm  # noqa: E402

CORE = ("ref", "uniform_sel", "K1", "H0", "K1H0", "atoms0", "atoms0_cc", "knots_uniform", "copula_off", "gauss", "pooled")
# The standard runs of the same code that the reference must reproduce bitwise (section 9): full keys, key sample 0.5.
# The first study (d46b823) is checked against runs_auto2 / runs_keysample_2; a later one names its own, e.g.
# ABL_RECORDED=runs_noshrink (ABL_RECORDED_KS empty: no key-sample run of that code is recorded).
RECORDED = os.environ.get("ABL_RECORDED", "runs_auto2")
RECORDED_KS = os.environ.get("ABL_RECORDED_KS", "" if "ABL_RECORDED" in os.environ else "runs_keysample_2")
NOT_RUN = "(not part of this run)"
NAME = {(d, w): n for d, w, n in CELLS}


# ---------------------------------------------------------------------------------------------------- loading
def load_all():
    """{(arm, series, dataset, workload, seed): dict(json=..., z=npz arrays)}; series = '' or 'ks0.5'."""
    out = {}
    for d in sorted(glob.glob(os.path.join(RUNS, "*", "bench"))):
        arm_dir = os.path.basename(os.path.dirname(d))
        arm, _, ks = arm_dir.partition("@")
        if arm not in ARMS:
            continue
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            stem = os.path.basename(f)[:-5]
            head, wl = stem.split("__", 1)
            ds, seed = head.rsplit("_s", 1)
            z = np.load(f[:-5] + ".npz")
            j = json.load(open(f))
            c = os.path.join(COST_RUNS, os.path.relpath(f, RUNS)) if COST_RUNS else ""
            if c and os.path.exists(c):
                zc = np.load(c[:-5] + ".npz")
                assert np.array_equal(zc["est"], z["est"]), f"re-measured bench {c} has other estimates"
                jc = json.load(open(c))
                j["summary"].update({k: jc["summary"][k] for k in COST_KEYS})
                j.update({k: jc.get(k) for k in COST_META}, cost_from=os.path.relpath(c, ROOT))
                z = dict(z); z["ms"] = zc["ms"]
                N_COST["bench"] += 1
            out[(arm, ks, ds, wl, int(seed))] = dict(json=j, z={k: z[k] for k in (z.files if hasattr(z, "files") else z)})
    return out


_TJ = {}


def train_json(arm, ds, seed):
    rel = os.path.join(build_arm(ARMS[arm]).name, "models", f"{ds}_s{seed}.train.json")
    if rel not in _TJ:
        p = os.path.join(RUNS, rel); c = os.path.join(COST_RUNS, rel) if COST_RUNS else ""
        if c and os.path.exists(c) and not os.path.islink(c):          # rebuilt there (a symlink is the original)
            _TJ[rel] = json.load(open(c)); N_COST["build"] += 1
        else:
            _TJ[rel] = json.load(open(p)) if os.path.exists(p) else {}
    return _TJ[rel]


def keep(z):
    return z["true"] > 0


# ---------------------------------------------------------------------------------------------------- rows
def noise_bands(D):
    """Per (dataset, workload): the largest seed-to-seed change of the reference (three seeds, full keys)."""
    out = {}
    seeds = (REF_SEED,) + tuple(NOISE_SEEDS)
    for (ds, wl) in {(k[2], k[3]) for k in D if k[0] == "ref" and k[1] == ""}:
        have = [s for s in seeds if ("ref", "", ds, wl, s) in D]
        if len(have) < 2:
            continue
        dm, r95, r99 = [], [], []
        for i in range(len(have)):
            for j in range(i + 1, len(have)):
                a, b = D[("ref", "", ds, wl, have[i])]["z"], D[("ref", "", ds, wl, have[j])]["z"]
                m = keep(a)
                qa, qb = a["qerr"][m], b["qerr"][m]
                dm.append(abs(float((np.log(qa) - np.log(qb)).mean())))
                r95.append(abs(np.log(np.percentile(qa, 95) / np.percentile(qb, 95))))
                r99.append(abs(np.log(np.percentile(qa, 99) / np.percentile(qb, 99))))
        per = {s: stats.qsum(D[("ref", "", ds, wl, s)]["z"]["qerr"][keep(D[("ref", "", ds, wl, s)]["z"])]) for s in have}
        out[(ds, wl)] = dict(seeds=have, d_mlq=max(dm), p95_band=float(np.exp(max(r95))), p99_band=float(np.exp(max(r99))), per_seed=per)
    return out


def make_rows(D):
    noise = noise_bands(D)
    rows = []
    for (arm, ks, ds, wl, seed), c in sorted(D.items()):
        j, z = c["json"], c["z"]
        m = keep(z)
        A = ARMS[arm]
        r = dict(arm=arm, series=ks, dataset=ds, workload=wl, seed=seed, group=A.group, kind=A.kind, base=build_arm(A).name,
                 label=A.label, sweep=A.sweep, x=A.x)
        r.update(stats.qsum(z["qerr"][m]))
        r["under"] = float((z["est"][m] < z["true"][m]).mean())
        s = j["summary"]
        r.update(ms_p50=s["ms_p50"], ms_mean=s["ms_mean"], ms_p99=s["ms_p99"], setup_s=j["setup_s"], load_s=j["load_s"],
                 ckpt_mb=j["ckpt_mb"], key_mb=j.get("key_mb"), n_views=j["n_views"], gpu_peak_mb=j.get("gpu_peak_mb"),
                 commit=j.get("commit"), config_diff=json.dumps(j.get("config_diff", {}), sort_keys=True))
        t = train_json(arm, ds, seed)
        r.update(train_wall_s=t.get("train_wall_s"), build_s=t.get("build_s"), flow_train_s=t.get("flow_train_s"),
                 n_pairs=t.get("n_pairs"), n_nets=t.get("n_nets"), net_mb=t.get("net_mb"), seeds_in_call=len(t.get("seeds_in_call", [])) or None)
        nz = noise.get((ds, wl), {})
        r.update(noise_d_mlq=nz.get("d_mlq"), noise_p95_band=nz.get("p95_band"), noise_p99_band=nz.get("p99_band"))
        # an arm is compared with the reference of its own seed (seeds 1 and 2 exist for the seed check); the
        # reference's other seeds are compared with seed 1234, which is what the noise band is
        ref = (D.get(("ref", ks, ds, wl, seed)) if arm != "ref" else None) or D.get(("ref", ks, ds, wl, REF_SEED))
        ref0 = D.get(("ref", "", ds, wl, REF_SEED))
        act = (ref0["z"]["pairs_active"] > 0) & m if ref0 is not None and len(ref0["z"]["true"]) == len(z["true"]) else None
        r["n_active"] = int(act.sum()) if act is not None else None
        if ref is not None and not (arm == "ref" and seed == REF_SEED):
            zr = ref["z"]
            assert np.array_equal(zr["true"], z["true"]), (arm, ks, ds, wl)
            p = stats.paired(z["qerr"][m], zr["qerr"][m])
            r.update(p)
            r["verdict"] = stats.verdict(p, nz.get("d_mlq"))
            if act is not None and act.sum() >= 20:
                pa = stats.paired(z["qerr"][act], zr["qerr"][act])
                r.update({f"act_{k}": v for k, v in pa.items() if k.startswith(("d_mlq", "p95_ratio", "p99_ratio"))})
        if act is not None and act.sum() >= 20:
            r.update({f"act_{k}": v for k, v in stats.qsum(z["qerr"][act]).items() if k in ("p50", "p95", "p99", "max", "mlq")})
            r.update(act_ms_p50=float(np.median(z["ms"][act])), act_ms_mean=float(z["ms"][act].mean()))   # latency of the queries that decode a pair
        rows.append(r)
    return rows, noise


# ---------------------------------------------------------------------------------------------------- formatting
def fq(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.3f}" if x < 100 else (f"{x:,.0f}" if x < 1e6 else f"{x:.2e}")


def fr(x):
    return "–" if x is None else (f"{x:.3f}" if 0.01 <= x < 100 else f"{x:.3g}")


def table(hdr, rows):
    w = [max(len(str(x)) for x in col) for col in zip(hdr, *rows)] if rows else [len(h) for h in hdr]
    line = lambda r: "| " + " | ".join(str(x).ljust(k) for x, k in zip(r, w)) + " |"
    return "\n".join([line(hdr), "|" + "|".join("-" * (k + 2) for k in w) + "|"] + [line(r) for r in rows])


def gm(r, pre=""):
    """geometric-mean q-error ratio with its 95 % interval, from d_mlq."""
    if r.get(pre + "d_mlq") is None:
        return "–"
    e = lambda k: float(np.exp(r[pre + k]))
    return f"{e('d_mlq'):.3f} [{e('d_mlq_lo'):.3f}, {e('d_mlq_hi'):.3f}]"


class Index:
    def __init__(self, rows):
        self.rows = rows
        self.by = {(r["arm"], r["series"], r["dataset"], r["workload"], r["seed"]): r for r in rows}

    def get(self, arm, ds, wl, series="", seed=REF_SEED):
        return self.by.get((arm, series, ds, wl, seed))


# ---------------------------------------------------------------------------------------------------- tables
def t_components(I, series="", arms=CORE):
    out = []
    for ds, wl, name in CELLS:
        ref = I.get("ref", ds, wl, series)
        if ref is None:
            continue
        body = []
        for a in arms:
            r = I.get(a, ds, wl, series)
            if r is None:
                continue
            body.append([ARMS[a].label.replace("$", "").replace("{=}", "=").replace("\\tau", "tau"), fq(r["p50"]), fq(r["p95"]), fq(r["p99"]), fq(r["max"]),
                         gm(r), r.get("verdict", "reference"), "–" if r.get("moved_1pct") is None else f"{100 * r['moved_1pct']:.0f} %",
                         f"{100 * r['under']:.0f} %"])
        nz = f"; retraining noise: |d_mlq| <= {ref['noise_d_mlq']:.4f}, p95 x{ref['noise_p95_band']:.3f}, p99 x{ref['noise_p99_band']:.3f}" \
            if ref.get("noise_d_mlq") is not None else ""
        out.append(f"**{name}** (`{ds}` / `{wl}`, n = {ref['n']}{nz})\n\n" +
                   table(["variant", "p50", "p95", "p99", "max", "GM q-error ratio [95 % CI]", "verdict", "moved > 1 %", "under-est."], body))
    return "\n\n".join(out)


SUMMARY = (("uniform_sel", "key state", "table-level selectivity on every row"), ("K1", "key state", "one k-means cluster (K = 1)"),
           ("H0", "key state", "no heavy-key singletons"), ("K1H0", "key state", "no key state (K = 1, H = 0)"),
           ("atoms0", "marginals", "no atoms"), ("atoms0_cc", "marginals", "no atoms, equality as unit interval"),
           ("copula_off", "dependence", "no copula (independence)"), ("gauss", "dependence", "Gaussian copula"),
           ("pooled", "dependence", "flow copula not conditioned on the cluster"))


def _mark(r, k):
    """'x1.53 worse' style cell: the paired geometric-mean ratio, flagged by the verdict."""
    if r is None or r.get("d_mlq") is None:
        return "n/a"
    v = float(np.exp(r["d_mlq"]))
    t = f"{v:.2f}" if v < 100 else f"{v:,.0f}"
    return {"worse": f"**{t}**", "better": f"*{t}*"}.get(r["verdict"], t)


def t_summary(I, series=""):
    """Rows = one change, columns = workloads; cell = geometric-mean q-error ratio against the full model
    (bold: worse by the verdict rule, italic: better, plain: not distinguishable), then the p95 it gives."""
    hdr = ["component", "change"] + [n for _, _, n in CELLS]
    ref = ["", "full model: p50 / p95 / p99"] + [" / ".join(fq(I.get("ref", d, w, series)[k]) for k in ("p50", "p95", "p99"))
                                                 if I.get("ref", d, w, series) else "n/a" for d, w, _ in CELLS]
    body = [ref]
    for a, grp, lab in SUMMARY:
        if not any(I.get(a, d, w, series) for d, w, _ in CELLS):
            continue
        row = [grp, lab]
        for d, w, _ in CELLS:
            r = I.get(a, d, w, series)
            row.append("n/a" if r is None else f"{_mark(r, 0)} (p95 {fq(r['p95'])})")
        body.append(row)
    return table(hdr, body)


def tex_summary(I, path):
    """LaTeX twin of the summary matrix for the paper: ratio of geometric-mean q-error, bold where the arm is worse."""
    L = ["% generated by ablation/analyze.py from ablation/runs; do not edit by hand",
         "\\begin{tabular}{ll" + "r" * len(CELLS) + "}", "\\toprule",
         "Component & Change & " + " & ".join(n.replace("corr.", "corr") for _, _, n in CELLS) + " \\\\", "\\midrule"]
    for a, grp, lab in SUMMARY:
        if not any(I.get(a, d, w) for d, w, _ in CELLS):
            continue
        cells = []
        for d, w, _ in CELLS:
            r = I.get(a, d, w)
            if r is None or r.get("d_mlq") is None:
                cells.append("--"); continue
            v = float(np.exp(r["d_mlq"])); t = f"{v:.2f}" if v < 100 else f"{v:,.0f}".replace(",", "{,}")
            cells.append({"worse": f"\\textbf{{{t}}}", "better": f"\\textit{{{t}}}"}.get(r["verdict"], t))
        L.append(f"{grp} & {lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def t_interaction(I):
    combos = [("K1H0+copula_off", "–", "–", "–"), ("K1H0", "–", "–", "yes"), ("K1+copula_off", "–", "yes", "–"), ("K1", "–", "yes", "yes"),
              ("H0+copula_off", "yes", "–", "–"), ("H0", "yes", "–", "yes"), ("copula_off", "yes", "yes", "–"), ("ref", "yes", "yes", "yes")]
    out = []
    for ds, wl, name in CELLS:
        body = []
        for a, k, h, c in combos:
            r = I.get(a, ds, wl)
            if r is not None:
                body.append([k, h, c, fq(r["p50"]), fq(r["p95"]), fq(r["p99"]), fq(r["max"]), gm(r)])
        if body:
            out.append(f"**{name}**\n\n" + table(["k-means clusters", "heavy keys", "copula", "p50", "p95", "p99", "max", "GM ratio vs full [95 % CI]"], body))
    return "\n\n".join(out)


def t_dependence(I):
    body = []
    for ds, wl, name in CELLS:
        ref = I.get("ref", ds, wl)
        if ref is None:
            continue
        for a in ("ref", "copula_off", "gauss", "pooled"):
            r = I.get(a, ds, wl)
            if r is None:
                continue
            body.append([name, ARMS[a].label, ref["n"], ref["n_active"] if ref["n_active"] is not None else "–",
                         fq(r["p95"]), fq(r["p99"]), gm(r), r.get("verdict", "reference"),
                         fq(r.get("act_p50")), fq(r.get("act_p95")), fq(r.get("act_p99")), gm(r, "act_")])
    return table(["workload", "dependence model", "n", "n reading a pair", "p95 (all)", "p99 (all)", "GM ratio (all)", "verdict",
                  "p50 (pair)", "p95 (pair)", "p99 (pair)", "GM ratio (pair queries)"], body)


def sweep_points(I, axis, ds, wl):
    pts = [(a.x, a.name) for a in ARMS.values() if a.sweep == axis] + [(SWEEP_DEFAULT[axis], "ref")]
    return [(x, n, I.get(n, ds, wl)) for x, n in sorted(pts) if I.get(n, ds, wl) is not None]


def t_sweeps(I):
    out = []
    for axis, lab in SWEEP_LABEL.items():
        body = []
        for ds, wl, name in CELLS:
            for x, n, r in sweep_points(I, axis, ds, wl):
                body.append([name, f"{x:g}" + (" (default)" if n == "ref" else ""), fq(r["p50"]), fq(r["p95"]), fq(r["p99"]), fq(r["max"]), gm(r),
                             r.get("verdict", "reference"), fr(r["ms_p50"]), fr(r.get("train_wall_s")) if ARMS[n].kind == "build" else "–",
                             fr(r["ckpt_mb"]) if ARMS[n].kind == "build" else "–"])
        if len({b[1] for b in body}) > 1:
            out.append(f"**{lab.replace('$', '')}** (`{axis}`)\n\n" +
                       table(["workload", "value", "p50", "p95", "p99", "max", "GM ratio [95 % CI]", "verdict", "latency p50 (ms)", "build (s)", "ckpt (MB)"], body))
    return "\n\n".join(out)


def t_noise(noise):
    body = []
    for ds, wl, name in CELLS:
        nz = noise.get((ds, wl))
        if nz is None:
            continue
        for s, q in nz["per_seed"].items():
            body.append([name, s, q["n"], fq(q["p50"]), fq(q["p95"]), fq(q["p99"]), fq(q["max"]), f"{q['mlq']:.4f}"])
        body.append([name, "band", "", "", f"x{nz['p95_band']:.3f}", f"x{nz['p99_band']:.3f}", "", f"+-{nz['d_mlq']:.4f}"])
    return table(["workload", "seed", "n", "p50", "p95", "p99", "max", "mean log q"], body)


def t_cost(I):
    arms = [a for a in ARMS if a in CORE or ARMS[a].sweep]
    body = []
    for a in arms:
        for ds, wl, name in CELLS:
            r = I.get(a, ds, wl)
            if r is None:
                continue
            b = ARMS[a].kind == "build"
            body.append([a, name, fr(r.get("train_wall_s")) if b else "(reads " + r["base"] + ")",
                         r.get("n_pairs") if b else "–", fr(r["ms_p50"]), fr(r.get("act_ms_p50")), fr(r["ms_p99"]), fr(r["setup_s"]),
                         fr(r["ckpt_mb"]) if b else "–", fr(r.get("key_mb"))])
    return table(["arm", "workload", "build wall (s)", "pairs", "latency p50 (ms)", "latency p50, pair queries (ms)", "latency p99 (ms)", "setup (s)",
                  "checkpoint (MB)", "resident keys (MB)"], body)


def t_cyclic(I):
    body = []
    for ds in ("tpch_unif", "tpch_skew", "stats", "tpcds"):
        for a in CORE:
            r = I.get(a, ds, "cyclic")
            if r is not None:
                body.append([ds, ARMS[a].label, r["n"], fq(r["p50"]), fq(r["p95"]), fq(r["p99"]), fq(r["max"]), gm(r), fr(r["ms_p50"])])
    return table(["dataset", "variant", "n", "p50", "p95", "p99", "max", "GM ratio [95 % CI]", "latency p50 (ms)"], body)


def t_repro(D):
    """The reference against the recorded runs of the shipped recipe: RECORDED (full keys) and RECORDED_KS
    (key sample 0.5)."""
    body = []
    for arm, ks, old, what in (("ref", "", RECORDED, "full keys"), ("ks50", "", RECORDED_KS, "key sample 0.5")):
        if not old:
            continue
        for ds, wl, name in CELLS:
            c = D.get((arm, ks, ds, wl, REF_SEED))
            f = os.path.join(ROOT, old, "bench", f"{ds}_s{REF_SEED}__{wl}.npz")
            if c is None or not os.path.exists(f):
                continue
            o = np.load(f); e = c["z"]["est"]
            if len(o["est"]) != len(e):
                body.append([name, what, old, "different query count", "", "", ""]); continue
            rel = np.abs(e - o["est"]) / np.maximum(o["est"], 1.0)
            m = keep(c["z"])
            body.append([name, what, old, f"{int((e == o['est']).sum())} / {len(e)}", f"{rel.max():.2e}",
                         " / ".join(fq(float(np.percentile(o["qerr"][m], k))) for k in (50, 95, 99)),
                         " / ".join(fq(float(np.percentile(c["z"]["qerr"][m], k))) for k in (50, 95, 99))])
    if not body:
        return f"(no recorded run found: {RECORDED or '-'}, {RECORDED_KS or '-'})"
    return table(["workload", "keys", "recorded run", "bitwise-equal estimates", "max rel. diff", "recorded p50 / p95 / p99", "this study p50 / p95 / p99"], body)


def t_seedcheck(rows):
    """Arms that were also built on seeds 1 and 2 (the ones that beat the default at seed 1234), each against the
    reference of the same seed."""
    extra = sorted({(r["arm"], r["dataset"], r["workload"]) for r in rows if r["arm"] != "ref" and r["seed"] != REF_SEED and r["series"] == ""})
    body = []
    for a, ds, wl in extra:
        if wl == "cyclic":
            continue
        for r in sorted((r for r in rows if (r["arm"], r["dataset"], r["workload"], r["series"]) == (a, ds, wl, "")), key=lambda r: r["seed"] != REF_SEED):
            body.append([a, NAME.get((ds, wl), f"{ds}/{wl}"), r["seed"], fq(r["p50"]), fq(r["p95"]), fq(r["p99"]), fq(r["max"]), gm(r), r.get("verdict", "")])
    return table(["arm", "workload", "seed", "p50", "p95", "p99", "max", "GM ratio vs same-seed reference [95 % CI]", "verdict"], body) if body else "(not run yet)"


# ---------------------------------------------------------------------------------------------------- by join size
def t_by_tables(D, arms=("uniform_sel", "K1", "H0", "atoms0_cc", "copula_off", "gauss")):
    """Where each component acts: the paired geometric-mean q-error ratio against the full model, by the number of
    joined tables (cells with fewer than 15 queries are left out)."""
    out = []
    for ds, wl, name in CELLS:
        ref = D.get(("ref", "", ds, wl, REF_SEED))
        if ref is None:
            continue
        zr = ref["z"]; m = keep(zr); nt = zr["n_tables"]
        bins = [(k, (nt == k) & m) for k in sorted(set(nt[m].tolist())) if k < 5] + [("5+", (nt >= 5) & m)]
        bins = [(k, b) for k, b in bins if b.sum() >= 15]
        if not bins:
            continue
        body = [["full model: p50 / p95"] + [f"{np.percentile(zr['qerr'][b], 50):.3f} / {fq(float(np.percentile(zr['qerr'][b], 95)))}" for _, b in bins]]
        for a in arms:
            c = D.get((a, "", ds, wl, REF_SEED))
            if c is None:
                continue
            body.append([ARMS[a].label.replace("$", "").replace("{=}", "=")] +
                        [f"{float(np.exp((np.log(c['z']['qerr'][b]) - np.log(zr['qerr'][b])).mean())):.3f}" for _, b in bins])
        out.append(f"**{name}**\n\n" + table(["variant \\ joined tables"] + [f"{k} (n = {int(b.sum())})" for k, b in bins], body))
    return "\n\n".join(out)


# ---------------------------------------------------------------------------------------------------- copula-level fit
def box_q(z):
    m = z["true"] >= 1
    e, t = np.maximum(z["est"], 1.0), np.maximum(z["true"], 1.0)
    return np.maximum(e / t, t / e), m


def cfit_rows():
    """One row per (arm, dataset) from copula_fit.py: row-weighted L1 and its sampling floor, box q-error over all
    scored boxes and over the boxes of strongly dependent (pair, cluster) units (|rho_S| > 0.6), and the paired
    change against the reference when both were scored on identical rows and boxes (same pit_sha). Box files are
    read one at a time (TPC-DS has millions of boxes per arm); the interval is a cluster bootstrap over units."""
    files = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*", "copula_fit", "*.json"))):
        j = json.load(open(f))
        if j["arm"] in ARMS and j["pairs"]:
            files[(j["arm"], j["dataset"], j["seed"])] = (j, f[:-5] + ".npz")

    def load(path):
        z = np.load(path)
        return {k: z[k] for k in ("table", "pair", "cluster", "rho", "true", "est")}

    rows, ref_cache = [], {}
    for (arm, ds, seed), (j, path) in sorted(files.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        z = load(path)
        w = np.array([p["rows"] for p in j["pairs"]], np.float64)
        q, m = box_q(z)
        strong = m & (np.abs(z["rho"]) > 0.6)
        A = ARMS[arm]
        wmean = lambda key, jj=j, ww=w: float((np.array([p.get(key, np.nan) for p in jj["pairs"]]) * ww).sum() / ww.sum())
        r = dict(arm=arm, dataset=ds, seed=seed, label=A.label, sweep=A.sweep, x=A.x, pairs=len(j["pairs"]), units=int(sum(p["clusters"] for p in j["pairs"])),
                 held_out=wmean("held_out"), l1_e3=wmean("l1_e3"), l1_floor_e3=wmean("l1_floor_e3"),
                 n_boxes=int(m.sum()), q_p50=float(np.percentile(q[m], 50)), q_p95=float(np.percentile(q[m], 95)),
                 q_p99=float(np.percentile(q[m], 99)), q_max=float(q[m].max()), n_strong=int(strong.sum()), pit_sha=j["pit_sha"])
        if strong.sum() >= 200:
            r.update(strong_p50=float(np.percentile(q[strong], 50)), strong_p95=float(np.percentile(q[strong], 95)),
                     strong_p99=float(np.percentile(q[strong], 99)))
        if arm != "ref" and ("ref", ds, seed) in files:
            if ref_cache.get("key") != (ds, seed):                      # one reference in memory at a time
                rj, rp = files[("ref", ds, seed)]
                rz = load(rp); rq, rm = box_q(rz)
                ref_cache = dict(key=(ds, seed), j=rj, z=rz, q=rq, m=rm,
                                 l1=float((np.array([p["l1_e3"] for p in rj["pairs"]]) * np.array([p["rows"] for p in rj["pairs"]])).sum()
                                          / sum(p["rows"] for p in rj["pairs"])))
            R = ref_cache
            if R["j"]["pit_sha"] == j["pit_sha"] and len(R["z"]["true"]) == len(z["true"]) and np.array_equal(R["z"]["true"], z["true"]):
                unit = z["table"] * 1e9 + z["pair"] * 1e4 + z["cluster"]
                r.update(stats.paired_units((np.log(q) - np.log(R["q"]))[m], unit[m]))
                r["p95_ratio"] = r["q_p95"] / float(np.percentile(R["q"][m], 95)); r["p99_ratio"] = r["q_p99"] / float(np.percentile(R["q"][m], 99))
                r["l1_ratio"] = r["l1_e3"] / R["l1"]
                if strong.sum() >= 200:
                    r["strong_d_mlq"] = float((np.log(q) - np.log(R["q"]))[strong].mean())
                r["same_boxes"] = True
        rows.append(r)
        del z, q, m
    return rows


def t_cfit(rows):
    out = []
    for ds in ("tpch_unif", "tpch_skew", "stats", "tpcds"):
        body = []
        for r in rows:
            if r["dataset"] != ds:
                continue
            body.append([r["label"].replace("$", "").replace("{=}", "=").replace("\\tau", "tau"), f"{r['l1_e3']:.3f}", f"{r['l1_floor_e3']:.3f}",
                         "–" if r.get("l1_ratio") is None else f"{r['l1_ratio']:.3f}", fq(r["q_p50"]), fq(r["q_p95"]), fq(r["q_p99"]), gm(r),
                         fq(r.get("strong_p95")), fq(r.get("strong_p99")), r["n_strong"]])
        if body:
            r0 = next(r for r in rows if r["dataset"] == ds)
            out.append(f"**{ds}** ({r0['pairs']} pairs, {r0['units']} (pair, cluster) units, {r0['n_boxes']:,} boxes; "
                       f"{100 * r0['held_out']:.0f} % of the scored rows held out from copula training)\n\n" +
                       table(["arm", "L1 x1e3", "sampling floor", "L1 / reference", "box q p50", "box q p95", "box q p99", "box GM ratio [95 % CI]",
                              "strong-pair p95", "strong-pair p99", "strong boxes"], body))
    return "\n\n".join(out)


def main():
    os.makedirs(RES, exist_ok=True)
    D = load_all()
    if not D:
        raise SystemExit(f"no bench results under {RUNS}")
    rows, noise = make_rows(D)
    I = Index(rows)
    CF = cfit_rows()
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("arm", "series", "dataset", "workload", "seed"), k))
    with open(os.path.join(RES, "cells.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    prov = json.load(open(os.path.join(RUNS, "PROVENANCE.json"))) if os.path.exists(os.path.join(RUNS, "PROVENANCE.json")) else {}
    json.dump(dict(provenance=prov, cells=[list(c) for c in CELLS], sweep_default=SWEEP_DEFAULT, sweep_label=SWEEP_LABEL,
                   arms={n: dict(label=a.label, group=a.group, kind=a.kind, what=a.what, sweep=a.sweep, x=a.x, base=build_arm(a).name) for n, a in ARMS.items()},
                   noise={f"{d}/{w}": {k: v for k, v in z.items() if k != "per_seed"} for (d, w), z in noise.items()}, rows=rows, cfit=CF),
              open(os.path.join(RES, "ablation.json"), "w"), indent=1, default=float)
    n_arm = len({(r["arm"], r["series"]) for r in rows})
    md = [f"# FloCoRE v2 ablation: tables\n",
          f"Generated by `ablation/analyze.py` from `{os.path.relpath(RUNS, ROOT)}/` ({len(rows)} cells, {n_arm} arm series). "
          f"Code {prov.get('commit', '?')[:7]} (flocore clean: {not prov.get('flocore_dirty', True)}), seed {REF_SEED} "
          f"(reference also on seeds {list(NOISE_SEEDS)}), {prov.get('gpu', '?')}. Nothing below is typed in.\n",
          (f"Cost columns (latency, setup, build time) of {N_COST['bench']} bench files and {N_COST['build']} builds are re-measured on an "
           f"idle GPU in `{os.path.relpath(COST_RUNS, ROOT)}/` (rerun_cost.py; the first measurement overlapped another GPU job, see "
           f"`{os.path.relpath(RUNS, ROOT)}/NOTES.md`); their estimates are bitwise equal to the original run.\n") if COST_RUNS else "",
          "Q-error = max(est, true) / min(est, true), both clamped to >= 1 row, queries with true > 0 (decisions/0001). "
          "GM q-error ratio = geometric mean over the workload's queries of q_arm / q_reference (paired, 1 = no change, > 1 = the arm is worse), "
          f"with a 95 % bootstrap interval ({stats.B} resamples over queries). Verdict: `stats.verdict` "
          f"(interval excludes 1, and the change exceeds both the retraining-noise band and {100 * stats.PRACTICAL:.0f} %).\n",
          "## 0. Summary: geometric-mean q-error relative to the full model\n",
          "Cell = geometric-mean over the workload's queries of q_variant / q_full, then the variant's p95. **Bold**: worse by the verdict rule; "
          "*italic*: better; plain: not distinguishable from the full model. n/a: the arm is not defined on that dataset or not run yet.\n",
          t_summary(I),
          "\n## 1. Components: one change at a time\n", t_components(I),
          "\n## 2. Interaction of key-state conditioning and the copula (2 x 2 x 2)\n",
          t_interaction(I) if I.get("copula_off", "stats", "ins_heavy") else NOT_RUN,
          "\n## 3. Dependence model: flow copula vs independence vs Gaussian copula\n",
          "`pair` columns: only the queries that read at least one gated pair of the reference model (both columns of the pair predicated).\n",
          t_dependence(I) if I.get("copula_off", "stats", "ins_heavy") else NOT_RUN,
          "\n## 4. Sensitivity sweeps\n", t_sweeps(I),
          "\n## 5. Retraining noise: the reference on three seeds\n", t_noise(noise),
          "\n## 6. Cost\n", "Build wall = the whole build process (imports, data load, build, lzma save), one seed. Latency = per-query wall clock of the full "
          "estimate (median of 3 passes). Inference arms reuse a checkpoint, so they have no build cost of their own.\n", t_cost(I),
          "\n## 7. Robustness: the same components with half of the join keys stored (key sample 0.5)\n", t_components(I, "ks0.5", [a for a in CORE if I.get(a, "stats", "ins_heavy", "ks0.5") or a == "ref"]) or NOT_RUN,
          "\n## 8. Cyclic workloads (supplementary; small n)\n", t_cyclic(I),
          "\n## 9. Does the reference reproduce the recorded runs?\n", t_repro(D),
          "\n## 10. Where each component acts: effect by number of joined tables\n",
          "Cell = geometric-mean q-error ratio against the full model on the queries with that many joined tables (no interval: read with the n).\n",
          t_by_tables(D, [a for a in CORE if a not in ("ref", "atoms0", "pooled")]),
          "\n## 11. Seed check of the arms that beat the default\n",
          "Arms that came out better than the shipped setting on a workload at seed 1234, rebuilt on seeds 1 and 2 there.\n", t_seedcheck(rows),
          "\n## 12. Copula-level fit (copula_fit.py)\n",
          "Each gated pair of the reference against the rows themselves, in its own copula space: L1 = mean |C_model - C_empirical| on a 33 x 33 grid "
          "(row-weighted); sampling floor = the L1 an exact model would show on that many rows; box q-error on random rectangles with sides in "
          "[0.1, 0.5], true >= 1. Arms with the reference's clusters and marginals are scored on identical boxes (paired GM ratio). "
          "Strong = units with |rho_S| > 0.6.\n", t_cfit(CF) or "(not run yet)", ""]
    open(os.path.join(RES, "TABLES.md"), "w").write("\n".join(md))
    tex_summary(I, os.path.join(RES, "components.tex"))
    print(f"[analyze] {len(rows)} cells -> {os.path.relpath(RES, ROOT)}/cells.csv, ablation.json, TABLES.md")


if __name__ == "__main__":
    main()
