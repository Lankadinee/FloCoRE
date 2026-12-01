# FloCoRE v2 results — 2026-11-08

Run: `just all <dataset>` for tpch_unif, tpch_skew, imdb, tpcds, stats (OUT=runs_just, SEED=1234, STEPS=8).
Code: commit 916f35f (v2 migration + ImdbSelector fix). Hardware: NVIDIA L40S-24Q (24 GB), torch 2.7.0.
Every number below is read from the run artifacts (`just report`); nothing is typed in.

## Standard workloads

| Dataset   | Workload  | n   | Q p50 | Q p90  | Q p95  | Q p99  | Q max | Train (s) | Infer p50 (ms) | Infer p99 (ms) | Setup (s) | Load (s) | Model (MB) |
|-----------|-----------|-----|-------|--------|--------|--------|-------|-----------|----------------|----------------|-----------|----------|------------|
| tpch_unif | tree_only | 323 | 1.002 | 1.116  | 1.218  | 1.587  | 2.2   | 132.4     | 0.89           | 4.62           | 2.06      | 3.79     | 38.8       |
| tpch_skew | template  | 393 | 1.012 | 4.819  | 6.884  | 14.895 | 103.9 | 138.9     | 1.88           | 9.04           | 2.81      | 1.90     | 14.9       |
| tpch_skew | corrpair  | 150 | 1.651 | 10.415 | 20.940 | 74.154 | 177.0 | 138.9     | 3.36           | 3.44           | 2.72      | 1.86     | 14.9       |
| imdb      | job_light | 766 | 1.038 | 1.360  | 1.606  | 4.361  | 33.0  | 153.1     | 1.19           | 3.48           | 1.69      | 2.14     | 17.2       |
| tpcds     | evaluated | 389 | 1.019 | 1.201  | 1.507  | 3.136  | 6.3   | 722.7     | 1.96           | 33.45          | 8.70      | 7.83     | 67.5       |
| stats     | ins_heavy | 2603 | 1.185 | 1.787  | 2.581  | 7.190  | 3444.0 | 91.5    | 1.34           | 18.22          | 2.90      | 0.80     | 9.0        |

- Q-error: max(est, true) / min(est, true), both clamped to >= 1 row (decisions/0001). Summaries cover
  queries with true > 0, so tpch_skew template reports 393 of its 500 queries.
- Infer = per-query wall clock of the full estimate call, no cache, graphed decode, reps = 1.
- Setup = copula construction (graph capture + dial calibration of every gated pair). Load = checkpoint load.
- Train = wall clock of `flocore build` for the seed (all tables, shared stage + flow nets). The tpcds
  build trains several flow nets concurrently, so per-net timings in the log overlap; 722.7 s is the total.
- Model = lzma checkpoint on disk.

## Cyclic workloads (earlier run, runs_v2, same checkpoints, `--reps 3`)

| Dataset   | n | Q p50 | Q p90 | Q p95 | Q p99 | Q max | Infer p50 (ms) |
|-----------|---|-------|-------|-------|-------|-------|----------------|
| tpch_skew | 8 | 1.077 | 1.505 | 1.509 | 1.513 | 1.514 | 37.1           |
| tpch_unif | 8 | 1.008 | 1.075 | 1.146 | 1.203 | 1.217 | 62.1           |

## Checks

- Reproducibility: tpch_skew template, tpch_skew corrpair and tpch_unif tree_only estimates are bitwise
  identical between runs_v2 (14:19) and runs_just (19:36); only latencies differ.
- tpch_skew corrpair is the weak spot. Every query with Q > 10 is an underestimate; worst cases
  (true -> est): 177 -> 1.0, 346 -> 4.1, 87 -> 1.4, 384 -> 6.7, 140 -> 3.2. To check: whether the gated
  pairs cover the predicate columns these queries hit.
- stats ins_heavy (dynamic data, `after_train` tables; 2209 pair views). 20 of 2603 queries have Q > 10,
  12 of them underestimates. The max (true 3,254,936 -> est 945) is the same outlier, to the same value, as the
  v1 ins_heavy run (FloCoRE/runs52): v1 p50 1.187 / p99 6.854 / max 3444.0 vs v2 1.185 / 7.190 / 3444.0.
  Not run: the `static` layout (`DATA_DIR=/datadrive500/JCE/ALECE/data/STATS/data`, use a separate OUT so
  the checkpoint is not overwritten) and `just bench-cyclic stats`.
- One failed build attempt logged under the name `tpch_uniform` (invalid dataset name); the `tpch_unif`
  build that followed succeeded.

## Artifacts

- `runs_just/bench/<dataset>_s1234__<workload>.{json,npz}` — summary and per-query est / true / qerr / ms
- `runs_just/models/<dataset>_s1234.pt`, `.train.json` — checkpoint and training wall clock
- `runs_just/logs/` — build and bench logs
