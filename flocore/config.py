"""The fixed FloCoRE v2 recipe. Every value here is a methodological choice, not a knob.

Clusters, marginals and the dependence gate follow the production recipe (EXP-031..037);
the pair copula is the flow copula: one amortised velocity field per table trained by
OT flow matching (EXP-057/058), read at query time by FLOW_STEPS projected Euler steps
(EXP-065) on the clusters with more than one row (EXP-064, decision 0008), with the
endpoint decode captured as a CUDA graph (EXP-059/060). The drift dial is the "mix"
family calibrated at build (EXP-049, EXP-073). Changing a value is a new experiment.

What v2 fixed, where v1 had a switch: the copula (flow), the dial family (mix), the
integrator (Euler), the state projection (on), the read-out dtype (float32), the decode
set (clusters with > 1 row), the pool truncation (top), strict bounds (on), the join keys
(in the checkpoint).
"""
from __future__ import annotations

import os

# cuBLAS determinism must be configured before the first CUDA handle exists.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# ---- clustering -------------------------------------------------------------------
K = 64                       # k-means clusters per table (single-key-domain schemas: over the key domain)
HEAVY_KEYS = 500             # top fan-out keys carved into singleton clusters
KMEANS_SEED = 1234
KMEANS_N_INIT = 4
KMEANS_SAMPLE = 200_000      # rows the k-means is fit on (rng 0)
MIN_ROWS = 5_000             # smaller tables use one global model
MIN_CLUSTER_ROWS = 50        # per-cluster marginals need this many rows (heavy: always)
MASS_WEIGHT = 3.0            # rich clustering: weight of the mass features
CLUSTER_FEATS = "auto"       # per-table gate: rich iff rich_gate_score > RICH_GATE_THRESH (EXP-071); "key" / "rich" forces one
                             # set on every table (EXP-070). No per-dataset preset exists (removed 2026-11-08; STATS was "rich").
RICH_ATTR_MAX_FRAC = 0.2     # rich features / gate summarise the attributes with 1 < nunique <= this fraction of the rows
                             # (skips constants and near-unique ids / free text; 1.0 keeps every continuous attribute)
RICH_GATE_THRESH = 0.06      # rich_gate_score = mean |Spearman(attr, cross-table fan-out)| x log10(fan-out p99 / p50 + 1);
                             # ported from join-cardest-2 tpch_build.py (2026-07-11), threshold unchanged (EXP-071)

# ---- marginals --------------------------------------------------------------------
KNOTS = 64                   # quantile knots of the continuous residual (tail-dense levels)
ATOM_THRESH = 0.005          # values with frequency >= this are exact atoms (categoricals: all)
MAX_ATOMS = 128              # atom budget; a support of <= MAX_ATOMS distinct values is stored exactly (all atoms,
                             # whatever their frequencies: small integer domains are discrete; 2026-11-08)
EPSILON = 1e-10              # CDF clip

# ---- dependence gate ----------------------------------------------------------------
GATE_THRESH = 0.20           # within-cluster MI on the correlation scale (Linfoot)
GATE_SAMPLE = 200_000        # rows the gate is evaluated on (rng 0, after the k-means draw)
PIT_CLIP = 1e-6

# ---- flow copula ------------------------------------------------------------------------
# Bernstein degree m, OT-FM training (steps, batch, chunk S, net width / depth / lr, pair
# embedding) and the read-out (n_s hat nodes in u, N v-knots, NW-point w grid).
FLOW = dict(m=24, steps=40_000, batch=8192, S=8, width=256, depth=4, lr=1e-3, emb=16,
            n_s=32, N=128, NW=1025)
FLOW_STEPS = 8               # Euler steps of the flow decode (the read-out is part of the estimator: EXP-065)
STREAM_ROWS = 0              # > 0: tree queries stream each table in row chunks of this size (bounded per-query memory)
TRAIN_ROWS = 1_000_000       # rows per table the copula is trained on (rng 0)
JITTER_SEED = 1234           # randomised-PIT stream of the training rows
DECODE_CHUNK = 1024          # clusters decoded per batch
SEEDS = (1234,)              # default build seed; pass --seeds 1234,1,2 for a seed study
TRAIN_WORKERS = 4            # tables trained concurrently on one GPU (threads, own streams)

# ---- join keys stored in the checkpoint (flocore.sample) --------------------------------------
KEY_SAMPLE = ""              # "" = every row's keys; "0.5" / "cap=300000" = keep a uniform sample of the
                             # rows of the fact tables (key-domain models: of the domain keys) with per-cluster weights
KEY_SAMPLE_MIN_ROWS = 1000   # clusters of at most this many rows (keys) are kept whole
KEY_SAMPLE_SEED = 0          # rng / hash seed of the sample

# ---- drift dial (mix family: C_t = (1-t) uv + t C, t in [0, 2]; t > 1 toward the Frechet bound) ----
DIAL_GRID = 17               # t-grid of the Spearman curve per unit of t
DIAL_EMA = 0.25              # weight of a fresh observation in the per-cluster rank-correlation EMA

# ---- default data locations ------------------------------------------------------------
DATA = {
    "tpch_skew": "/datadrive500/cardinality-estimation-data/original_data/tpch_skewed",
    "tpch_unif": "/datadrive500/cardinality-estimation-data/original_data/tpch_uniform_sf1",
    "tpcds": "/datadrive500/TPCDS/cardinality-estimation-data/original_data/tpcds_uniform",
    "stats": "/datadrive500/JCE/ALECE/data/STATS/workload/ins_heavy/after_train",
    "imdb": "/datadrive500/cardinality-estimation-data/processed_data/imdb",
    "synth": "",                 # synthetic scalability cells: pass --data-dir <cell dir with manifest.json>
    "nestkeys": "",              # nested-composite-key cells (scalability/nested_keys): --data-dir <cell dir>
}
