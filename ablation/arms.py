"""The ablation arms: the single source of truth for what is compared.

Every arm differs from the reference (``ref`` = the shipped recipe of ``flocore/config.py``) in exactly
one named respect, recorded here and copied into every result file.

* ``kind = "build"``: the arm needs its own model. It is built by the shipped ``flocore.build.build``
  under the arm's config overrides (``set`` = scalars of ``flocore.config``, ``flow`` = keys of
  ``config.FLOW``) and, where no config value expresses the change, a named build patch
  (``patches.BUILD``). The same overrides are re-applied at bench time.
* ``kind = "infer"``: the arm reads the checkpoint of ``base`` (default ``ref``) and changes only the
  read path, through a named transform (``patches.INFER``). Reference and arm then share every learned
  parameter bit for bit, so the difference is the component and nothing else.

``sweep`` / ``x`` place an arm on a one-dimensional sensitivity axis (the reference sits at the default
value of that axis). ``stage`` orders the work (see ``run_all.py``); ``datasets`` limits an arm to the
datasets where it is defined or affordable (the reason is in ``why``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

ALL = ("tpch_unif", "tpch_skew", "stats", "imdb", "tpcds")
NO_DS = ("tpch_unif", "tpch_skew", "stats", "imdb")           # sweeps: TPC-DS (12 min per build) runs in stage 4
TABLE_KIND = ("tpch_unif", "tpch_skew", "stats", "tpcds")     # CLUSTER_FEATS is not read on a key-domain schema (IMDB)

# Standard workloads per dataset (the ones of the paper's accuracy tables), then the cyclic one where it exists.
WORKLOADS = {
    "tpch_unif": ("tree_only",),
    "tpch_skew": ("template", "corrpair"),
    "stats": ("ins_heavy",),
    "imdb": ("job_light",),
    "tpcds": ("evaluated",),
}
CYCLIC = ("tpch_unif", "tpch_skew", "stats", "tpcds")
# (dataset, workload) in the order tables and figures use; the display name is the paper's.
CELLS = (("tpch_unif", "tree_only", "TPC-H-unif"), ("tpch_skew", "template", "TPC-H-skew"),
         ("tpch_skew", "corrpair", "TPC-H-skew corr."), ("stats", "ins_heavy", "STATS-CEB"),
         ("imdb", "job_light", "JOB-light"), ("tpcds", "evaluated", "TPC-DS"))

REF_SEED = 1234
NOISE_SEEDS = (1, 2)            # extra seeds of the reference: the retraining noise every arm is read against


@dataclass(frozen=True)
class Arm:
    name: str
    group: str                  # keystate | marginal | dependence | flow | readout | deploy
    kind: str                   # build | infer
    label: str                  # short label for tables and figures
    what: str                   # the one change relative to the reference
    set: dict = field(default_factory=dict)
    flow: dict = field(default_factory=dict)
    patch: str = ""             # patches.BUILD key
    infer: str = ""             # patches.INFER key
    infer_args: dict = field(default_factory=dict)
    base: str = "ref"           # infer arms: the build arm whose checkpoint is read
    datasets: tuple = ALL
    stage: int = 1
    sweep: str = ""
    x: float | None = None
    why: str = ""
    retired: str = ""           # non-empty: the arm cannot run on the current code (why, and where it still can)


def _b(name, group, label, what, stage, **kw):
    return Arm(name=name, group=group, kind="build", label=label, what=what, stage=stage, **kw)


def _i(name, group, label, what, stage, infer, **kw):
    return Arm(name=name, group=group, kind="infer", label=label, what=what, stage=stage, infer=infer, **kw)


# Shrinkage of cluster marginals toward the global one was removed from flocore in 518e3b2 (2026-11-20): config.KAPPA
# is gone and the reference is what `kappa0` was. The arms stay in the registry so that runs/ (built at d46b823) is
# still analysed; run_all.py does not plan them and run_arm.py refuses them.
KAPPA_GONE = "config.KAPPA was removed in 518e3b2; reproducible at d46b823"

_ARMS = [
    # ---------------------------------------------------------------- reference
    _b("ref", "reference", "FloCoRE (full)", "nothing: the shipped recipe of flocore/config.py", 1),

    # ---------------------------------------------------------------- A. key-state conditioning
    _b("K1", "keystate", "$K{=}1$", "one k-means cluster per table (heavy-key singletons kept)", 1, set=dict(K=1), sweep="K", x=1),
    _b("K4", "keystate", "$K{=}4$", "4 k-means clusters", 2, set=dict(K=4), sweep="K", x=4),
    _b("K16", "keystate", "$K{=}16$", "16 k-means clusters", 2, set=dict(K=16), sweep="K", x=16),
    _b("K256", "keystate", "$K{=}256$", "256 k-means clusters", 2, set=dict(K=256), sweep="K", x=256),
    _b("H0", "keystate", "no heavy keys", "no heavy-key singleton clusters (HEAVY_KEYS = 0)", 1, set=dict(HEAVY_KEYS=0), sweep="H", x=0),
    _b("H50", "keystate", "$H{=}50$", "50 heavy-key singletons", 2, set=dict(HEAVY_KEYS=50), sweep="H", x=50),
    _b("H2000", "keystate", "$H{=}2000$", "2000 heavy-key singletons", 2, set=dict(HEAVY_KEYS=2000), sweep="H", x=2000),
    _b("K1H0", "keystate", "no key state", "one cluster and no heavy keys: selectivity independent of the join key",
       1, set=dict(K=1, HEAVY_KEYS=0)),
    _b("feats_key", "keystate", "key features", "cluster features forced to the join keys on every table (CLUSTER_FEATS = key)",
       2, set=dict(CLUSTER_FEATS="key"), datasets=TABLE_KIND, why="CLUSTER_FEATS is not read on a key-domain schema"),
    _b("feats_rich", "keystate", "rich features", "cluster features forced to the rich set on every table (CLUSTER_FEATS = rich)",
       2, set=dict(CLUSTER_FEATS="rich"), datasets=TABLE_KIND, why="CLUSTER_FEATS is not read on a key-domain schema"),
    _i("uniform_sel", "keystate", "uniform selectivity",
       "every row of a table carries the table-level selectivity (the row-weighted mean of its cluster selectivities): "
       "single-table estimates unchanged, attribute-key correlation removed from the join", 1, "uniform_sel"),

    # ---------------------------------------------------------------- B. marginals
    _b("atoms0", "marginal", "no atoms", "no exact atoms on non-categorical columns (MAX_ATOMS = 0): quantile knots only",
       1, set=dict(MAX_ATOMS=0), sweep="A", x=0),
    _i("atoms0_cc", "marginal", "no atoms, eq. as unit interval",
       "atoms0 with every equality x = v read as [v - 0.5, v + 0.5]: the standard continuous treatment of an integer equality",
       1, "eq_cc", base="atoms0"),
    _b("atoms8", "marginal", "8 atoms", "atom budget 8", 2, set=dict(MAX_ATOMS=8), sweep="A", x=8),
    _b("atoms32", "marginal", "32 atoms", "atom budget 32", 2, set=dict(MAX_ATOMS=32), sweep="A", x=32),
    _b("knots8", "marginal", "$J{=}8$", "8 quantile knots", 2, set=dict(KNOTS=8), sweep="J", x=8),
    _b("knots16", "marginal", "$J{=}16$", "16 quantile knots", 2, set=dict(KNOTS=16), sweep="J", x=16),
    _b("knots32", "marginal", "$J{=}32$", "32 quantile knots", 2, set=dict(KNOTS=32), sweep="J", x=32),
    _b("knots128", "marginal", "$J{=}128$", "128 quantile knots", 2, set=dict(KNOTS=128), sweep="J", x=128),
    _b("knots_uniform", "marginal", "uniform knots", "64 knots at evenly spaced quantile levels instead of tail-dense ones",
       2, patch="levels_uniform"),
    _b("kappa0", "marginal", "no shrinkage", "cluster marginals not shrunk toward the table marginal (KAPPA = 0)",
       2, set=dict(KAPPA=0.0), sweep="kappa", x=0, retired=KAPPA_GONE),
    # added 2026-11-19 after stage 1 (K = 1 and atoms0 came out slightly better than the reference on TPC-H-unif, which
    # points at the variance of per-cluster marginals): does more shrinkage remove that cost without hurting the skewed data?
    _b("kappa50", "marginal", r"$\kappa{=}50$", "shrinkage constant 50 (KAPPA = 50)", 2, set=dict(KAPPA=50.0), sweep="kappa", x=50,
       retired=KAPPA_GONE),
    _b("kappa500", "marginal", r"$\kappa{=}500$", "shrinkage constant 500 (KAPPA = 500)", 2, set=dict(KAPPA=500.0), sweep="kappa", x=500,
       retired=KAPPA_GONE),

    # Diagnostic, added 2026-11-19: a candidate fix for the small-residual edge case of marginals.Marginal that this
    # study found (patches._residual_fix). Not part of the shipped recipe; it measures what the edge case costs.
    _b("resfix", "marginal", "residual fix", "a marginal's non-atom residual of fewer than 50 values gets its own quantile function "
       "instead of a uniform spread over the column's range (candidate fix, see patches._residual_fix)", 1, patch="residual_fix"),

    # ---------------------------------------------------------------- C. dependence model
    _i("copula_off", "dependence", "no copula", "gated pairs read as independent given the cluster (flow nets not loaded)", 1, "copula_off"),
    _i("dep_off", "dependence", "no dependence", "as `no copula`, and the Gaussian copula of the small global tables set to identity",
       1, "copula_off", infer_args=dict(small_tables=True)),
    _i("gauss", "dependence", "Gaussian copula",
       "every gated pair read from a per-cluster Gaussian copula fitted to the same training rows "
       "(the build's per-cluster rank correlation), flow nets not loaded", 1, "gauss"),
    _i("gate030", "dependence", r"$\tau{=}0.3$", "pairs with gate score < 0.30 read as independent", 1, "gate", infer_args=dict(tau=0.30), sweep="tau", x=0.30),
    _i("gate040", "dependence", r"$\tau{=}0.4$", "pairs with gate score < 0.40 read as independent", 1, "gate", infer_args=dict(tau=0.40), sweep="tau", x=0.40),
    _i("gate060", "dependence", r"$\tau{=}0.6$", "pairs with gate score < 0.60 read as independent", 1, "gate", infer_args=dict(tau=0.60), sweep="tau", x=0.60),
    _i("gate080", "dependence", r"$\tau{=}0.8$", "pairs with gate score < 0.80 read as independent", 1, "gate", infer_args=dict(tau=0.80), sweep="tau", x=0.80),
    _b("gate010", "dependence", r"$\tau{=}0.1$", "gate threshold 0.10: more pairs get a copula (rebuilt)", 2, set=dict(GATE_THRESH=0.10), sweep="tau", x=0.10),
    _b("pooled", "dependence", "cluster-free copula",
       "the velocity net is not conditioned on the cluster (all centroids zero): one copula per pair, shared by every cluster",
       2, patch="copula_pooled"),

    # ---------------------------------------------------------------- D. flow copula internals
    _i("steps1", "readout", "$n{=}1$", "1 Euler step", 1, "none", set=dict(FLOW_STEPS=1), sweep="n", x=1),
    _i("steps2", "readout", "$n{=}2$", "2 Euler steps", 1, "none", set=dict(FLOW_STEPS=2), sweep="n", x=2),
    _i("steps4", "readout", "$n{=}4$", "4 Euler steps", 1, "none", set=dict(FLOW_STEPS=4), sweep="n", x=4),
    _i("steps16", "readout", "$n{=}16$", "16 Euler steps", 1, "none", set=dict(FLOW_STEPS=16), sweep="n", x=16),
    _i("steps32", "readout", "$n{=}32$", "32 Euler steps", 1, "none", set=dict(FLOW_STEPS=32), sweep="n", x=32),
    _i("ns16", "readout", "$n_s{=}16$", "16 hat nodes in u (read-out)", 2, "none", flow=dict(n_s=16), sweep="ns", x=16),
    _i("ns64", "readout", "$n_s{=}64$", "64 hat nodes in u (read-out)", 2, "none", flow=dict(n_s=64), sweep="ns", x=64),
    _i("N64", "readout", "$N{=}64$", "64 inversion knots in v (read-out)", 2, "none", flow=dict(N=64), sweep="N", x=64),
    _i("N256", "readout", "$N{=}256$", "256 inversion knots in v (read-out)", 2, "none", flow=dict(N=256), sweep="N", x=256),
    _b("m4", "flow", "$m{=}4$", "Bernstein degree 4", 3, flow=dict(m=4), sweep="m", x=4),
    _b("m8", "flow", "$m{=}8$", "Bernstein degree 8", 3, flow=dict(m=8), sweep="m", x=8),
    _b("m16", "flow", "$m{=}16$", "Bernstein degree 16", 3, flow=dict(m=16), sweep="m", x=16),
    _b("m32", "flow", "$m{=}32$", "Bernstein degree 32", 3, flow=dict(m=32), sweep="m", x=32),
    _b("S1", "flow", "$S{=}1$", "chunk size 1: the OT pairing degenerates to the independent coupling", 3, flow=dict(S=1), sweep="S", x=1),
    _b("S2", "flow", "$S{=}2$", "chunk size 2", 3, flow=dict(S=2), sweep="S", x=2),
    _b("S32", "flow", "$S{=}32$", "chunk size 32", 3, flow=dict(S=32), sweep="S", x=32),
    _b("steps5k", "flow", "5k steps", "5,000 training steps", 3, flow=dict(steps=5_000), sweep="T", x=5_000),
    _b("steps10k", "flow", "10k steps", "10,000 training steps", 3, flow=dict(steps=10_000), sweep="T", x=10_000),
    _b("steps20k", "flow", "20k steps", "20,000 training steps", 3, flow=dict(steps=20_000), sweep="T", x=20_000),
    # added 2026-11-19 after stage 6: at copula level the fit was still improving at the default on TPC-H-skew for the
    # training steps and the net width, so each axis gets one point beyond its default.
    _b("steps80k", "flow", "80k steps", "80,000 training steps", 3, flow=dict(steps=80_000), sweep="T", x=80_000),
    _b("width64", "flow", "width 64", "velocity net width 64", 3, flow=dict(width=64), sweep="W", x=64),
    _b("width128", "flow", "width 128", "velocity net width 128", 3, flow=dict(width=128), sweep="W", x=128),
    _b("width512", "flow", "width 512", "velocity net width 512", 3, flow=dict(width=512), sweep="W", x=512),

    # ---------------------------------------------------------------- E. deployment: sampled join keys
    _i("ks50", "deploy", "keys 50%", "half of each fact-table cluster's join-key rows stored (flocore.sample)", 1, "none",
       infer_args=dict(keysample=0.5), sweep="ks", x=0.5),
    _i("ks25", "deploy", "keys 25%", "a quarter of each fact-table cluster's join-key rows stored", 1, "none",
       infer_args=dict(keysample=0.25), sweep="ks", x=0.25),
    _i("ks10", "deploy", "keys 10%", "a tenth of each fact-table cluster's join-key rows stored", 1, "none",
       infer_args=dict(keysample=0.10), sweep="ks", x=0.10),
    # added 2026-11-22 after the sweeps were read (user request): where the accuracy trade-off of key sampling sets in
    _i("ks05", "deploy", "keys 5%", "a twentieth of each fact-table cluster's join-key rows stored", 1, "none",
       infer_args=dict(keysample=0.05), sweep="ks", x=0.05),
    _i("ks02", "deploy", "keys 2%", "2 % of each fact-table cluster's join-key rows stored", 1, "none",
       infer_args=dict(keysample=0.02), sweep="ks", x=0.02),
    _i("ks01", "deploy", "keys 1%", "1 % of each fact-table cluster's join-key rows stored", 1, "none",
       infer_args=dict(keysample=0.01), sweep="ks", x=0.01),
    # added 2026-11-22 (user request): below 1 %. With the default floor (KEY_SAMPLE_MIN_ROWS = 1000 rows per sampled
    # cluster) these should store the same rows as ks01; the "_r1" series lowers the floor to 1 row, so the fraction is
    # the stored fraction (k_c = ceil(frac n_c) >= 1) and the limit of key sampling shows.
    _i("ks005", "deploy", "keys 0.5%", "0.5 % of each fact-table cluster's join-key rows stored (floor 1000 rows)", 1, "none",
       infer_args=dict(keysample=0.005), sweep="ks", x=0.005),
    _i("ks001", "deploy", "keys 0.1%", "0.1 % of each fact-table cluster's join-key rows stored (floor 1000 rows)", 1, "none",
       infer_args=dict(keysample=0.001), sweep="ks", x=0.001),
    *[_i(f"ks{tag}_r1", "deploy", f"keys {lab}, floor 1", f"{lab} of each fact-table cluster's join-key rows stored, at least 1 row "
         "per cluster (KEY_SAMPLE_MIN_ROWS = 1)", 1, "none", set=dict(KEY_SAMPLE_MIN_ROWS=1), infer_args=dict(keysample=f))
      for tag, lab, f in (("10", "10%", 0.10), ("01", "1%", 0.01), ("005", "0.5%", 0.005), ("001", "0.1%", 0.001),
                          ("0001", "0.01%", 0.0001), ("00001", "0.001%", 0.00001))],

    # ---------------------------------------------------------------- F. interactions: copula off on the key-state arms (2 x 2 x 2)
    _i("K1+copula_off", "interaction", "$K{=}1$, no copula", "K1 read without its copulas", 1, "copula_off", base="K1"),
    _i("H0+copula_off", "interaction", "no heavy keys, no copula", "H0 read without its copulas", 1, "copula_off", base="H0"),
    _i("K1H0+copula_off", "interaction", "no key state, no copula",
       "K1H0 read without its copulas: per-table independence, exact join over the stored keys", 1, "copula_off", base="K1H0"),
]

ARMS = {a.name: a for a in _ARMS}
assert len(ARMS) == len(_ARMS), "duplicate arm name"

# The reference's own value on every sweep axis (where the reference sits in a sensitivity panel).
SWEEP_DEFAULT = dict(K=64, H=500, A=128, J=64, kappa=5, tau=0.20, n=8, ns=32, N=128, m=24, S=8, T=40_000, W=256, ks=1.0)
SWEEP_LABEL = dict(K="k-means clusters $K$", H="heavy-key singletons $H$", A="atom budget", J="quantile knots $J$",
                   kappa=r"shrinkage constant $\kappa$",
                   tau=r"gate threshold $\tau$", n="Euler steps $n$", ns="hat nodes $n_s$", N="inversion knots $N$",
                   m="Bernstein degree $m$", S="OT chunk size $S$", T="training steps", W="net width", ks="stored key fraction")

# Stage 4 = TPC-DS for the sweep arms of stages 2 and 3 (TPC-DS is 60 % of a full-suite build). The extremes of
# every axis, so each TPC-DS curve has both ends and the default.
STAGE4_TPCDS = ("K16", "K256", "H50", "H2000", "knots8", "knots16", "knots32", "knots128", "knots_uniform", "atoms8", "atoms32",
                "kappa500", "gate010", "pooled",
                "feats_key", "feats_rich", "m8", "S1", "steps10k", "ns16", "ns64", "N64", "N256")

# Named selections of the registry (run_all.py --set): a study that runs part of it. The reference is always in.
SETS = {
    # 2026-11-21, on the shrinkage-free code: the sensitivity axes, one figure each (fig_single.py). See ABLATIONS.md.
    "sweeps": ("ref",
               "K1", "K4", "K16", "K256", "H0", "H50", "H2000", "K1H0",                                   # join-key state
               "atoms0", "atoms0_cc", "atoms8", "atoms32",                                                # marginals
               "knots8", "knots16", "knots32", "knots128", "knots_uniform",
               "steps1", "steps2", "steps4", "steps16", "steps32", "ns16", "ns64", "N64", "N256",         # flow, read time
               "m4", "m8", "m16", "m32", "S1", "S2", "S32",                                               # flow, rebuilt
               "steps5k", "steps10k", "steps20k", "steps80k", "width64", "width128", "width512",
               "ks50", "ks25", "ks10", "ks05", "ks02", "ks01", "ks005", "ks001"),                                                                   # stored key fraction
    # 2026-11-22: key sampling with the per-cluster floor lowered to 1 row (plots/key_floor.py; not in a fig_single figure)
    "keyfloor": ("ks10_r1", "ks01_r1", "ks005_r1", "ks001_r1", "ks0001_r1", "ks00001_r1"),
}
assert all(n in ARMS and not ARMS[n].retired for v in SETS.values() for n in v), "SETS names an unknown or retired arm"

# One figure per ablation of the "sweeps" set (fig_single.py draws figures_<tag>/abl_<name>.pdf; run_all.py --fig <name>
# runs only what that figure needs). ``axes``: sweep axes, every arm on them; ``arms``: named variants beside the
# reference. The reference and its two noise seeds are part of every figure.
FIGS = {
    # join-key state
    "clusters":     dict(axes=("K",), title="Number of key clusters $K$"),
    "heavy_keys":   dict(axes=("H",), title="Heavy-key singletons $H$"),
    "key_state":    dict(arms=("K1", "H0", "K1H0"), title="Join-key state removed"),
    # marginals
    "atoms":        dict(axes=("A",), arms=("atoms0_cc",), title="Atom budget"),
    "knots":        dict(axes=("J",), title="Quantile knots $J$"),
    "knot_levels":  dict(arms=("knots_uniform",), title="Knot placement: tail-dense or uniform levels"),
    # flow internals
    "euler_steps":  dict(axes=("n",), title="Euler steps $n$"),
    "readout_grid": dict(axes=("ns", "N"), title="Read-out grid: hat nodes $n_s$, inversion knots $N$"),
    "bernstein":    dict(axes=("m",), title="Bernstein degree $m$"),
    "ot_chunk":     dict(axes=("S",), title="OT chunk size $S$"),
    "train_steps":  dict(axes=("T",), title="Training steps"),
    "net_width":    dict(axes=("W",), title="Velocity-net width"),
    # interaction with the join engine
    "key_fraction": dict(axes=("ks",), title="Stored key fraction (join-engine key sampling)"),
}


def fig_arms(name: str) -> tuple:
    """The arms figure ``name`` needs, the reference first."""
    f = FIGS[name]
    out = ["ref"] + [a.name for a in _ARMS if a.sweep in f.get("axes", ()) and not a.retired] + list(f.get("arms", ()))
    return tuple(dict.fromkeys(out))


assert {n for f in FIGS for n in fig_arms(f)} == set(SETS["sweeps"]), "FIGS and SETS['sweeps'] name different arms"

# Stage 3 (flow internals) runs on the datasets where the copula is exercised: a pre-declared structural rule,
# evaluated on the reference's bench files (the share of a standard workload's queries that read >= 1 gated pair).
FLOW_MIN_ACTIVE = 0.10


def datasets_of(arm: Arm, stage: int | None = None):
    """Datasets an arm runs on in ``stage`` (default: its own stage)."""
    stage = arm.stage if stage is None else stage
    if stage == 4:
        return ("tpcds",) if arm.name in STAGE4_TPCDS and "tpcds" in arm.datasets else ()
    if arm.stage in (2, 3):
        return tuple(d for d in arm.datasets if d != "tpcds")
    return arm.datasets


def build_arm(arm: Arm) -> Arm:
    """The arm whose checkpoint ``arm`` reads."""
    return arm if arm.kind == "build" else ARMS[arm.base]
