# Preset vs detected clustering — 2026-11-08

Two full runs of the same recipe (seed 1234, 8 Euler steps, NVIDIA L40S-24Q, torch 2.7.0):

| | `runs_just` (preset) | `runs_auto` (detected) |
|---|---|---|
| cluster features | per-dataset string: rich on STATS, key elsewhere | per-table gate: rich iff `rich_gate_score` > 0.06 |
| heavy-key carve-out | on, except TPC-DS (empty FK edge map) | on wherever a table has child edges (TPC-DS edge map derived from its keys) |
| IMDB path | declared kind `imdb`, alias table, title-specific features, 300k gate sample | kind detected from the join graph (1 key domain, hub title.id), generic hub features, 200k gate sample |
| code | 916f35f | 916f35f + working tree (uncommitted) |

Every number is read from the run artifacts (`just report`, per-query `.npz`). Q-error per decisions/0001, queries with true > 0.
Where the preset run has no cyclic bench, the preset-side cyclic numbers come from `runs_v2` (same checkpoints, 14:19 today).

## Standard workloads

| Dataset | Workload | n | Q p50 | Q p90 | Q p95 | Q p99 | Q max | Train (s) | Infer p50 (ms) | Setup (s) | Model (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tpch_unif | tree_only | 323 | 1.002 / 1.002 | 1.116 / 1.116 | 1.218 / 1.218 | 1.587 / 1.587 | 2.2 / 2.2 | 132.4 / 133.5 | 0.89 / 0.94 | 2.06 / 1.99 | 38.8 / 38.8 |
| tpch_skew | template | 393 | 1.012 / 1.012 | 4.819 / 4.884 | 6.884 / 7.220 | 14.895 / 14.895 | 103.9 / 103.9 | 138.9 / 132.4 | 1.88 / 1.86 | 2.81 / 2.73 | 14.9 / 15.2 |
| tpch_skew | corrpair | 150 | 1.651 / 1.651 | 10.415 / 10.415 | 20.940 / 20.940 | 74.154 / 74.154 | 177.0 / 177.0 | 138.9 / 132.4 | 3.36 / 3.12 | 2.72 / 2.64 | 14.9 / 15.2 |
| stats | ins_heavy | 2603 | 1.185 / **1.204** | 1.787 / **1.981** | 2.581 / **3.276** | 7.190 / **11.940** | 3444 / **6.1e9** | 91.5 / 90.4 | 1.34 / 1.40 | 2.90 / 2.76 | 9.0 / 9.0 |
| imdb | job_light | 766 | 1.038 / 1.037 | 1.360 / 1.360 | 1.606 / 1.606 | 4.361 / 4.361 | 33.0 / 33.0 | 153.1 / 161.6 | 1.19 / 1.29 | 1.69 / 2.04 | 17.2 / 18.6 |
| tpcds | evaluated | 389 | 1.019 / 1.019 | 1.201 / **1.176** | 1.507 / **1.438** | 3.136 / 3.136 | 6.3 / **5.1** | 722.7 / 725.3 | 1.96 / 1.93 | 8.70 / **16.62** | 67.5 / 68.7 |

Cells are preset / detected. Bold marks a change beyond the third decimal in Q-error or a cost change above 10 %.

## Cyclic workloads (`--reps 3`)

| Dataset | n | Q p50 | Q p90 | Q p99 | Q max | Infer p50 (ms) | preset source |
|---|---|---|---|---|---|---|---|
| tpch_unif | 8 | 1.008 / 1.008 | 1.075 / 1.075 | 1.203 / 1.203 | 1.217 / 1.217 | 62.1 / 62.0 | runs_v2 |
| tpch_skew | 8 | 1.077 / 1.067 | 1.505 / 1.410 | 1.513 / 1.493 | 1.514 / 1.502 | 37.1 / 37.1 | runs_v2 |
| stats | 36 | – / 1.006 | – / 1.225 | – / 1.263 | – / 1.263 | – / 5.56 | none in v2 (v1 runs52: p50 1.006, p99 1.389) |
| tpcds | 103 | – / 1.066 | – / 2.040 | – / 37.1 | – / 1,044,000 | – / 13.8 | none in v2 (v1 runs52: p50 1.053, p99 45.6, max 1,044,000) |

## Per-query agreement

| Workload | n | identical estimates | changed | changed by > 1 % | better / worse | geo-mean Q ratio (new/old, changed queries) |
|---|---|---|---|---|---|---|
| tpch_unif tree_only | 323 | 323 | 0 | 0 | – | 1.000 |
| tpch_unif cyclic | 8 | 8 | 0 | 0 | – | 1.000 |
| tpch_skew corrpair | 150 | 150 | 0 | 0 | – | 1.000 |
| tpch_skew template | 393 | 232 | 161 | 73 | 113 / 48 | 0.989 |
| tpch_skew cyclic | 8 | 4 | 4 | 3 | 2 / 2 | 0.927 |
| imdb job_light | 766 | 689 | 77 | 21 | 41 / 27 | 0.994 |
| tpcds evaluated | 389 | 235 | 154 | 47 | 85 / 69 | 0.991 |
| stats ins_heavy | 2603 | 624 | 1979 | 1053 | 947 / 1032 | **1.100** |

## What the detection changed in each build

| Dataset | Decision changed | Effect |
|---|---|---|
| tpch_unif | nothing (all tables key, heavy keys as before) | bitwise identical estimates |
| tpch_skew | orders -> rich (gate 0.090) | 161 template estimates move, net slightly better (geo 0.989), p90/p95 slightly worse; corrpair untouched (its predicates are on lineitem/part) |
| imdb | generic builder; gate sample 300k -> 200k lets title's pair kind_id x production_year through at 0.203 | 77 estimates move, a wash (geo 0.994); percentiles identical to 3 decimals |
| tpcds | catalog_page and time_dim -> rich; 8 dimension tables gain 500 heavy-key singletons (K 64 -> 564); date_dim 137 -> 139 pairs, time_dim 19 -> 16 | p90 / p95 / max improve; setup time doubles (8.7 -> 16.6 s) from the dial calibration over 564 clusters on 8 dimensions |
| stats | badges, comments, posthistory, postlinks, votes: rich -> key (gate 0 on every table without child edges); posthistory gains a pair, votes loses one | **regression**, see below |

## The STATS regression

Two components.

**1. A rare categorical value collapses to zero selectivity (the tail).** The 9 worst queries all carry `posthistory.posthistorytypeid = 12`
and are estimated at exactly 1 row against true counts up to 6.1e9. The value has share 0.0015 of posthistory, under `ATOM_THRESH` = 0.005,
and the column is not in the STATS `CAT_COLS`, so it is treated as continuous: an equality on the continuous residual has (near) zero mass.
Under the rich preset the attribute ECDFs were clustering features, so three clusters happened to concentrate value 12 above the atom
threshold and the estimate survived (single-table est 34.9 vs true 324, itself a Q of 9.3). Under key clustering no cluster does (est 1.0).

| ins_heavy subset | n | preset | detected |
|---|---|---|---|
| queries with a `posthistorytypeid` predicate | 316 | p50 1.246, p95 6.567, p99 71.4, max 3444 | p50 1.472, p95 21.6, p99 3.0e6, max 6.1e9 |
| all other queries | 2287 | p50 1.182, p95 2.306, p99 5.18, max 24.4 | p50 1.191, p95 2.459, p99 6.33, max 31.4 |

This is a pre-existing weakness (a 25-valued integer type code modelled as a continuous attribute) that the rich clustering masked by
accident. The detection did not introduce it; it removed the accident.

**2. A broad mild degradation on the child tables.** Per predicated table, geo-mean Q ratio new/old: posthistory 1.32, comments 1.10,
badges 1.08, votes 1.05, users 1.04, posts 1.02, postlinks 1.01. The gate score is defined on cross-table fan-out and is zero for any
table without child edges, so it can only ever choose key features there. But rich features on a child table also carry the attribute
ECDFs, which make clusters homogeneous in the attributes and sharpen the per-cluster marginals. The gate measures one benefit of rich
clustering (join-mass smearing) and is blind to the other.

## Conclusions

- On four of five datasets the detected configuration is equal or slightly better, at equal cost except TPC-DS setup time.
- On STATS it is worse, and the two causes are both method findings rather than detection bugs:
  (a) integer type codes need to be categorical, either declared (STATS `CAT_COLS`, a DDL-level type fact like the other layers')
  or detected (integer column with few distinct values); (b) the rich/key gate needs a within-table term, or rich features should be
  the default when a table has attributes with concentrated values, before the detected configuration can replace the preset on STATS.
- Neither run should be recorded as "the" result yet: the preset run carries hand-set choices, the detected run carries the STATS regression.
  Resolve (a) first, since it is independent of the gate and affects both runs, then re-run `just sweep`.

## Artifacts

- `runs_just/` preset run; `runs_auto/` detected run (`runs_auto/reports/*.md` carry commit, config and the per-table build summary).
- `runs_v2/bench/*cyclic*` preset-side cyclic results for the two TPC-H variants.

---

# Update 2026-11-09: exact small supports (`runs_auto2`)

Third run, same recipe and seed, detected clustering as in `runs_auto` plus one marginal rule (working tree, uncommitted):
a support of at most `MAX_ATOMS` = 128 distinct values is stored exactly, every value an atom, whatever its frequency
(`flocore/marginals.py`). Before, a value under `ATOM_THRESH` = 0.005 went into the continuous residual, where an equality has no mass.
The rule is data-detected; the STATS layer still declares no categoricals. The clustering decisions of every build are identical to
`runs_auto` (build summaries diff clean; IMDB's title gate score moved 0.203 -> 0.204 from the changed PITs).

## Standard workloads: preset / detected / exact

| Dataset | Workload | n | Q p50 | Q p90 | Q p95 | Q p99 | Q max | Train (s) | Infer p50 (ms) | Setup (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| tpch_unif | tree_only | 323 | 1.002 / 1.002 / 1.002 | 1.116 / 1.116 / 1.116 | 1.218 / 1.218 / 1.218 | 1.587 / 1.587 / 1.587 | 2.2 / 2.2 / 2.2 | 132.4 / 133.5 / 139.1 | 0.89 / 0.94 / 0.92 | 2.06 / 1.99 / 1.98 |
| tpch_skew | template | 393 | 1.012 / 1.012 / 1.012 | 4.819 / 4.884 / 4.849 | 6.884 / 7.220 / 7.225 | 14.895 / 14.895 / **15.744** | 103.9 / 103.9 / 103.9 | 138.9 / 132.4 / 136.3 | 1.87 / 1.86 / 1.87 | 2.81 / 2.73 / 2.74 |
| tpch_skew | corrpair | 150 | 1.651 / 1.651 / **1.588** | 10.415 / 10.415 / 10.425 | 20.940 / 20.940 / 21.047 | 74.154 / 74.154 / 74.600 | 177 / 177 / 177 | 138.9 / 132.4 / 136.3 | 3.36 / 3.12 / 3.13 | 2.72 / 2.64 / 2.59 |
| stats | ins_heavy | 2603 | 1.185 / 1.204 / 1.202 | 1.787 / 1.981 / **1.926** | 2.581 / 3.276 / **2.854** | 7.190 / 11.940 / **8.663** | 3444 / 6.1e9 / **42.6** | 91.5 / 90.4 / 89.1 | 1.34 / 1.40 / 1.30 | 2.90 / 2.76 / 2.89 |
| imdb | job_light | 766 | 1.038 / 1.037 / 1.035 | 1.360 / 1.360 / 1.360 | 1.606 / 1.606 / **1.563** | 4.361 / 4.361 / **4.326** | 33.0 / 33.0 / 33.0 | 153.1 / 161.6 / 159.6 | 1.19 / 1.29 / 1.27 | 1.69 / 2.04 / 2.05 |
| tpcds | evaluated | 389 | 1.019 / 1.019 / 1.019 | 1.201 / 1.176 / 1.181 | 1.507 / 1.438 / 1.437 | 3.136 / 3.136 / 3.138 | 6.3 / 5.1 / 5.1 | 722.7 / 725.3 / 719.0 | 1.96 / 1.93 / 2.03 | 8.70 / 16.62 / 17.77 |

Bold marks a change beyond the third decimal between the detected and the exact run.

## Cyclic workloads (`--reps 3`): detected / exact

| Dataset | n | Q p50 | Q p90 | Q p99 | Q max | Infer p50 (ms) |
|---|---|---|---|---|---|---|
| tpch_unif | 8 | 1.008 / 1.008 | 1.075 / 1.075 | 1.203 / 1.203 | 1.217 / 1.217 | 62.0 / 62.1 |
| tpch_skew | 8 | 1.067 / 1.067 | 1.410 / 1.410 | 1.493 / 1.493 | 1.502 / 1.502 | 37.1 / 36.9 |
| stats | 36 | 1.006 / 1.006 | 1.225 / 1.224 | 1.263 / 1.259 | 1.263 / 1.261 | 5.56 / 5.02 |
| tpcds | 103 | 1.066 / 1.066 | 2.040 / 2.044 | 37.1 / 37.2 | 1,044,000 / 1,044,000 | 13.8 / 13.6 |

The TPC-DS cyclic max is one query estimated at 1 row in every run since v1 (`runs52`): its `store.s_state` literal is not in the
data's value map (encoded -1) and four of its `store_sales` predicates are point ranges on continuous columns with 20k-600k distinct
values. Not touched by the rule, not a small-support case.

## Per-query agreement, detected -> exact

| Workload | n | identical | changed | changed by > 1 % | better / worse | geo-mean Q ratio (changed) |
|---|---|---|---|---|---|---|
| tpch_unif tree_only | 323 | 323 | 0 | 0 | – | 1.000 |
| tpch_skew template | 393 | 120 | 326 | 33 | 140 / 186 | 1.003 |
| tpch_skew corrpair | 150 | 13 | 137 | 61 | 77 / 60 | 0.991 |
| tpch_skew cyclic | 8 | 3 | 5 | 0 | 1 / 4 | 1.000 |
| stats ins_heavy | 2603 | 772 | 1831 | 154 | 778 / 1053 | **0.929** |
| stats cyclic | 36 | 8 | 28 | 0 | 16 / 12 | 0.999 |
| imdb job_light | 766 | 355 | 411 | 36 | 230 / 181 | 0.996 |
| tpcds evaluated | 389 | 297 | 92 | 5 | 50 / 42 | 0.998 |
| tpcds cyclic | 103 | 91 | 12 | 1 | 7 / 5 | 1.002 |

Most moved estimates move by less than 1 %: the exact atoms change the PITs the copulas are trained on, so every table with a
small-support column retrains to a slightly different net. On STATS the few large moves are the fix; the many small ones are a
wash in count (778 better, 1053 worse) but a clear gain in magnitude (geo 0.929).

## STATS

| ins_heavy subset | n | preset | detected | exact |
|---|---|---|---|---|
| `posthistorytypeid = 12` | 15 | p50 37.5, p95 1191, max 3444 | p50 355, p95 1.9e9, max 6.1e9 | p50 1.30, p95 11.5, max 18.2 |
| any `posthistorytypeid` predicate | 316 | p50 1.246, p95 6.567, p99 71.4, max 3444 | p50 1.472, p95 21.6, p99 3.0e6, max 6.1e9 | p50 1.421, p95 8.32, p99 22.1, max 42.6 |
| all other queries | 2287 | p50 1.182, p95 2.306, p99 5.18, max 24.4 | p50 1.191, p95 2.459, p99 6.33, max 31.4 | p50 1.193, p95 2.431, p99 6.59, max 36.7 |

Component 1 of the regression (the zero-mass tail) is gone: the 15 queries on value 12 go from a max Q of 6.1e9 (detected) and 3444
(preset) to 18.2. Component 2 (the gate's blind spot on child tables) is unchanged and is now the whole gap to the preset:

| predicated table | n | geo Q ratio exact / detected | exact / preset |
|---|---|---|---|
| badges | 378 | 0.990 | 1.073 |
| votes | 784 | 1.001 | 1.047 |
| posthistory | 583 | 0.789 | 1.039 |
| posts | 1340 | 0.999 | 1.020 |
| users | 904 | 0.978 | 1.020 |
| comments | 982 | 0.918 | 1.014 |
| postlinks | 480 | 1.001 | 1.008 |

The exact run's worst queries (Q 18-43) are overestimates on `posthistorytypeid = 3` and `comments.score = 0` joined to filtered
`posts` / `votes`; the preset's rich clustering of those child tables had them at Q 3-7. That is the within-table homogeneity benefit
the fan-out gate cannot see.

## Conclusions

- The small-support rule removes the STATS tail on every run it could affect and is neutral to slightly positive elsewhere
  (IMDB p95/p99 and corrpair p50 improve; tpch_skew template p99 moves 14.9 -> 15.7 on one query).
- Against the preset, STATS is now p50 1.202 vs 1.185, p95 2.854 vs 2.581, p99 8.66 vs 7.19, max 42.6 vs 3444: better tail, mildly
  worse body, and the body gap is entirely the key-vs-rich choice on tables without child edges.
- The remaining decision is the gate: a within-table term (or rich as the default where a table has small-support attributes). Until
  that is settled, `runs_auto2` is the detected configuration's result and `runs_just` the preset's; neither replaces the other.

## Artifacts

- `runs_auto2/` exact-support run (`runs_auto2/reports/*.md`: commit 916f35f + working tree, config line, build summaries).
