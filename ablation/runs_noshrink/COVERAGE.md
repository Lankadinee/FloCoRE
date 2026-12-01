# Second study: shrinkage removed (`ablation/runs_noshrink/`)

Coverage table as reported on 2026-11-21 08:15 (after the main pass, before the relaunch). Status updates are
appended below it; the table itself is not edited.

The reference was built on seeds 1234, 1 and 2 on all five datasets. On STATS-CEB its estimates are bitwise equal to
your `runs_noshrink` run (2603 of 2603); the other datasets get that check when the tables are generated.

| Ablation | Values tested (default in bold) | Done on | Missing (build crashed) |
|---|---|---|---|
| **Join-key state** | | | |
| Number of clusters K | 1, 4, 16, **64**, 256 | 1 and 16: all 5 datasets · 4: STATS only · 256: all but STATS | K = 4 on TPC-H-unif, TPC-H-skew, JOB-light · K = 256 on STATS |
| Heavy-key singletons H | 0, 50, **500**, 2000 | 0 and 2000: all 5 · 50: all but JOB-light | H = 50 on JOB-light |
| No key state | K = 1, H = 0, and both | all 5 | – |
| **Marginals** | | | |
| Atom budget | 0, 8, 32, **128**, plus 0 with equality read as a unit interval | all 5 | – |
| Quantile knots J | 8, 16, 32, **64**, 128 | all 5 | – |
| Uniform knot levels | uniform vs **tail-dense** | all 5 | – |
| **Flow internals** | | | |
| Euler steps n | 1, 2, 4, **8**, 16, 32 | all 5 | – |
| Read-out grid | hat nodes 16, **32**, 64 · inversion knots 64, **128**, 256 | all 5 | – |
| Bernstein degree m | 4, 8, 16, **24**, 32 | TPC-H-skew, STATS; TPC-DS at m = 8 | – |
| OT chunk size S | 1, 2, **8**, 32 | 1: TPC-H-skew, STATS, TPC-DS · 2: STATS · 32: TPC-H-skew | S = 2 on TPC-H-skew · S = 32 on STATS |
| Training steps | 5k, 10k, 20k, **40k**, 80k | TPC-H-skew, STATS; TPC-DS at 10k | – |
| Net width | 64, 128, **256**, 512 | TPC-H-skew, STATS | – |
| **Join engine** | | | |
| Stored key fraction | 0.1, 0.25, 0.5, **1** | all 5 | – |

TPC-H-skew covers two workloads, template and corrpair. Two gaps are by design, following the first study's rules:
- **Flow settings** run only on datasets where at least 10 % of a workload's queries read a copula pair: TPC-H-skew,
  STATS and TPC-DS.
- **TPC-DS** gets only selected sweep points, because one build there takes about 12 minutes.

The copula-level fit (how closely each copula matches the real rows) also ran for the flow and read-out arms on 4
datasets. JOB-light has no copula pairs to score.

## Status updates

- **2026-11-21 19:32** — the 7 crashed builds were relaunched (`runs_noshrink_driver2.log`: "done: 16 ok, 0 failed,
  436 already there, 17.6 min"). Checked 2026-11-21: each of the 7 cells in the "Missing" column now has its seed-1234
  model and bench files (K = 4 on TPC-H-unif, TPC-H-skew, JOB-light; K = 256 on STATS; H = 50 on JOB-light; S = 2 on
  TPC-H-skew; S = 32 on STATS). The "Missing" column is therefore empty as of this date.
- **2026-11-21 19:32 onward** — timings of jobs that ran during the shared-GPU window (02:58–08:08) are being
  re-measured on an idle GPU into `ablation/runs_noshrink_cost/` (`rerun_cost.py`, 168 jobs). Accuracy is unaffected.
- **Pending** — the bitwise check of the reference against the recorded run on the four datasets other than STATS-CEB
  runs when `just ablation-report noshrink` generates the tables.
- **2026-11-21 23:36 — cost re-measurement finished.** `rerun_cost.py` ran 19:32:57–23:36:04 on an idle GPU, one job at a
  time, into `ablation/runs_noshrink_cost/` (source and windows in its `SOURCE.txt`). Driver log:
  `runs_noshrink_cost_driver.log`: "done: 168 ok, 0 failed, 0 already there. Estimates of 204 re-run bench files: 204
  bitwise equal to the original". So accuracy is unchanged; only build time, latency, setup time and GPU peak are new.

  | | Count |
  |---|---|
  | Jobs re-measured (overlapping 02:58:14–08:08:10, or 00:45:00–00:48:30) | 168: 73 builds, 95 benches |
  | Failed | 0 |
  | Re-run bench files with bitwise-equal estimates | 204 of 204 |
  | Checkpoints not rebuilt, symlinked from `runs_noshrink/` | 104 files |

  What was re-measured, by arm (b = build, r = bench):

  | Arm | Datasets |
  |---|---|
  | `ref` | STATS (r) |
  | `K4` | STATS (b, r) |
  | `K16` | STATS, TPC-H-skew, TPC-H-unif, JOB-light (b, r); TPC-DS (b) |
  | `K256` | TPC-H-skew, TPC-H-unif, JOB-light (b, r) |
  | `H0`, `K1H0` | TPC-DS (b, r) |
  | `H50` | STATS, TPC-H-skew, TPC-H-unif (b, r) |
  | `H2000` | STATS, TPC-H-skew, TPC-H-unif, JOB-light (b, r) |
  | `atoms0` | TPC-DS (b, r) |
  | `atoms0_cc` | TPC-DS (r) |
  | `atoms8`, `atoms32`, `knots8`, `knots16`, `knots32`, `knots128`, `knots_uniform` | STATS, TPC-H-skew, TPC-H-unif, JOB-light (b, r) |
  | `steps1`, `steps2`, `steps4`, `steps16`, `steps32` | STATS (r) |
  | `ns16`, `ns64`, `N64`, `N256` | STATS, TPC-H-skew, TPC-H-unif, JOB-light (r) |
  | `m4`, `m8`, `m16`, `m32`, `S1`, `steps5k`, `steps10k`, `steps20k`, `steps80k`, `width64`, `width128`, `width512` | STATS, TPC-H-skew (b, r) |
  | `S2` | STATS (b, r) |
  | `S32` | TPC-H-skew (b, r) |

  Every other cell was timed outside the shared-GPU window and keeps its original timing.
- **2026-11-22 — per-ablation figures (PNG, under review).** Standalone scripts in `ablation/plots/` read the run
  folders directly; latency comes from `runs_noshrink_cost/` where it exists, after a bitwise check of the estimates.
  Output in `ablation/figures_noshrink/` (git-ignored; PDF with `--pdf` once a figure is approved).

  | Figure | Script | Panels |
  |---|---|---|
  | `atom_budget.png` | `plots/atom_budget.py` | p95 q-error, mean latency; six workloads |
  | `knots.png` | `plots/knots.py` | p95 q-error, mean latency; six workloads |
  | `knot_levels.png` | `plots/knot_levels.py` | p95 q-error, mean latency; six workloads |
  | `euler_steps.png` | `plots/euler_steps.py` | p95 q-error, mean latency of pair queries; four workloads |
  | `readout_grid.png` | `plots/readout_grid.py` | the same, for n_s and N (2 x 2) |
  | `bernstein.png` | `plots/bernstein.py` | p95 q-error; four workloads |
  | `ot_chunk.png` | `plots/ot_chunk.py` | p95 q-error; four workloads |
  | `train_steps.png` | `plots/train_steps.py` | p95 q-error; four workloads |

  Not drawn yet: number of clusters K, heavy-key singletons H, net width, stored key fraction. A No key state figure was
  drawn and then removed at the user's request.
- **2026-11-22 — TPC-DS points of the flow settings (by design, not missing runs).** TPC-DS runs only the arms in
  `arms.STAGE4_TPCDS`; for the flow settings that is one point each: Bernstein m = 8, OT chunk S = 1, training steps 10k
  (plus the default). Not run on TPC-DS: m = 4, 16, 32; S = 2, 32; training steps 5k, 20k, 80k. The comment above
  `STAGE4_TPCDS` ("the extremes of every axis") holds for K, H, knots and atoms but not for these three axes. Filling
  them would take 8 TPC-DS builds, about 2 h of GPU; not run.
- **2026-11-22 — still pending.** `just ablation-report noshrink` (`results_noshrink/TABLES.md`: p50/p95/p99/max,
  paired ratios with bootstrap intervals, verdicts; the bitwise check of the reference against the recorded run on the
  four datasets other than STATS-CEB). Nothing blocks it now that the cost rerun has finished.
- **2026-11-22 05:30 — gap filling finished (user request; deviations from the design recorded in NOTES.md, 00:45).**
  `fill_gaps_chain.sh` (detached), HEAD 9d3dc3a, flocore/ clean and identical to ed2b4fe. Log `fill_gaps_driver.log`;
  per job `runs_noshrink/FILL.tsv`.

  | Step | Result |
  |---|---|
  | Gap jobs (`fill_gaps.py`) 00:41–04:52 | 95 of 95 ok (40 builds, 55 benches), every job on its first attempt, no other GPU process seen during any job |
  | Copula-level fits (stage 6) 04:52–05:29 | 25 ok, 71 already there, 0 failed |
  | Tables (`analyze.py`) | `results_noshrink/TABLES.md`, `cells.csv`, `ablation.json` |
  | Figures | `figures_noshrink/` (plots/*.py, PNG), `figures_noshrink_all/` (fig_single.py, 13 x PDF + PNG) |

  Added: K = 4 on TPC-DS; Bernstein m (4, 8, 16, 32), OT chunk S (1, 2, 32), training steps (5k, 10k, 20k, 80k) and
  net width (64, 128, 512) on TPC-H-unif, JOB-light and TPC-DS (where missing); new arms ks05, ks02, ks01 on all five
  datasets. Every ablation of the table above now has every value on all five datasets.

  The reference reproduces the recorded run bitwise on all six workloads (TABLES.md section 9: 323/323, 500/500,
  150/150, 2603/2603, 766/766, 389/389 estimates equal). This closes the "Pending" item above; the remaining open item
  is the PDF export of the figures once approved.

  Note on ks05 / ks02 / ks01: the sampler keeps at least 1000 rows per sampled cluster (flocore/sample.py, `min_rows`),
  so below ~5 % most clusters are at that floor and 1 % and 2 % store nearly the same rows (resident keys: TPC-H
  45.2 / 46.4 / 50.6 MB at 1 / 2 / 5 %, against 186.4 MB with all keys). The nominal fraction is not the stored fraction
  there; read these points by resident key memory.

## Coverage as of 2026-11-22 10:12 (checked on disk)

Checked file by file (`run_all.done` on every arm of `arms.SETS["sweeps"]` x every dataset in its `Arm.datasets`): 47
arms, 245 arm x dataset x seed cells, 0 missing; `fill_gaps.py --dry-run` plans 0 jobs; copula-level fits of every flow
and read-out arm present (TPC-H-unif, TPC-H-skew, STATS, TPC-DS; JOB-light has no copula pairs to score).
Five datasets = six workloads (TPC-H-skew: template and corrpair), plus the cyclic workloads where defined.

| Ablation | Values tested (default in bold) | Done on | Missing |
|---|---|---|---|
| **Join-key state** | | | |
| Number of clusters K | 1, 4, 16, **64**, 256 | all 5 | – |
| Heavy-key singletons H | 0, 50, **500**, 2000 | all 5 | – |
| No key state | K = 1, H = 0, and both | all 5 | – |
| **Marginals** | | | |
| Atom budget | 0, 8, 32, **128**, plus 0 with equality read as a unit interval | all 5 | – |
| Quantile knots J | 8, 16, 32, **64**, 128 | all 5 | – |
| Uniform knot levels | uniform vs **tail-dense** | all 5 | – |
| **Flow internals** | | | |
| Euler steps n | 1, 2, 4, **8**, 16, 32 | all 5 | – |
| Read-out grid | hat nodes 16, **32**, 64 · inversion knots 64, **128**, 256 | all 5 | – |
| Bernstein degree m | 4, 8, 16, **24**, 32 | all 5 (TPC-H-unif, JOB-light, TPC-DS added 2026-11-22) | – |
| OT chunk size S | 1, 2, **8**, 32 | all 5 (added as above) | – |
| Training steps | 5k, 10k, 20k, **40k**, 80k | all 5 (added as above) | – |
| Net width | 64, 128, **256**, 512 | all 5 (added as above) | – |
| **Join engine** | | | |
| Stored key fraction | 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, **1** | all 5 (0.01, 0.02, 0.05 added 2026-11-22) | – |

Controls: the reference on seeds 1234, 1, 2 on all 5 datasets; it reproduces the recorded run bitwise on all six
workloads (TABLES.md section 9). Every changed setting is one seed (1234); key fractions are one key sample each.
- **2026-11-22 11:46 — key fractions below 1 % finished** (NOTES.md 11:25). 40 of 40 benches ok on the first attempt,
  no other GPU process seen (`keyfloor_driver.log`, FILL.tsv). Default floor (1000 rows per sampled cluster): ks005,
  ks001 on all 5 datasets; their estimates equal ks01's bitwise on STATS only (elsewhere clusters above 100,000 rows
  keep ceil(frac n) > 1000 rows). Floor lowered to 1 row (`arms.SETS["keyfloor"]`): 10 %, 1 %, 0.5 %, 0.1 %, 0.01 %,
  0.001 % on all 5 datasets. Figure: `figures_noshrink/key_floor.png` (plots/key_floor.py); worked example of per-key
  counts under sampling: `ablation/keyskew_demo.py`.
