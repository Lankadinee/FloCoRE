# FloCoRE v2 ablation study

Which parts of FloCoRE v2 carry its accuracy, what each costs, and how sensitive the result is to
every fixed value of `flocore/config.py`. Answers Q8 of the paper (Sec. 7.8, `fig:sens`), whose current
text and figure were produced by the pre-flow architecture.

Two studies live here; `ABLATIONS.md` lists every ablation and which study ran it. The first (2026-11-19, code
`d46b823`, `runs/`, `results/`, `figures/`, `REPORT.md`) is described from "Questions and arms" on. The second
(2026-11-21, code `ed2b4fe`, shrinkage removed) reruns the sensitivity sweeps and draws one figure per ablation; it
is described in the next section and reproduced by `just ablation`.

Design and protocol are below; they were written before the arms were run. Seven arms were added after the first
results were read (`kappa50` `kappa500` `resfix` `steps80k` `width512`, three TPC-DS sweep points, a seed check); each addition and
its reason is dated in `runs/NOTES.md`. Results: `REPORT.md` (findings), `results/TABLES.md` (generated), `figures/`.

## Second study: the sweeps on the shrinkage-free code (`just ablation`)

`flocore` lost the shrinkage of cluster marginals in `518e3b2` (the reference is now what the arm `kappa0` was; the
three `kappa*` arms are retired in `arms.py` and run only at `d46b823`). The sweeps are rerun on that code, with the
protocol, verdict rule and stage rules of the first study unchanged.

| | |
|---|---|
| Arms | `arms.SETS["sweeps"]`: the reference (seeds 1234, 1, 2) and 43 arms, grouped into the 13 figures of `arms.FIGS` |
| Not rerun | `uniform_sel`, cluster features, the dependence arms (`copula_off` `dep_off` `gauss` `pooled`, gate), `resfix`, the 2 x 2 x 2, the key-sample-0.5 repeat, the seed check |
| Output | `runs_noshrink/` (checkpoints, benches, logs, `PROVENANCE.json`, `config_embedded/`, `NOTES.md`), `results_noshrink/` (`TABLES.md`, `cells.csv`, `ablation.json`), `figures_noshrink/` |
| Reference check | section 9 of `results_noshrink/TABLES.md`: estimates bitwise equal to the recorded standard run of the same code (`runs_noshrink/` at the repo root) |
| Figures | `fig_single.py`: `abl_<name>.pdf`, one per ablation. Sweeps: accuracy relative to the default (GM ratio with interval, p95, p99) over the cost of the setting; flow settings add the copula-level fit. `key_state`, `knot_levels`: the box figure. `fig_ablation.py` draws the combined figures of the first study from the same data |

```bash
just ablation-list                 # the 13 ablations and their arms
just ablation                      # runs (about 10.5 h, one L40S, resumable), tables, figures -> *_noshrink
just ablation-plan                 # what is left to run
just ablation-report               # tables + figures from the run artifacts (idle machine)
just ablation-figs                 # figures only
just ablation-one clusters         # one ablation: its missing runs, tables, its figure
just ablation mytag runs_mystd     # a rerun on later code: *_mytag, reference checked against runs_mystd
```

Stored key fraction (`ks10` `ks25` `ks50`) is the join engine's key sampling (`flocore/sample.py`): the learned model
is untouched; the key rows the engine joins over are sampled per cluster and reweighted.

## Questions and arms

Reference `ref` = the shipped recipe, unchanged. Every arm changes one thing (`arms.py` is the registry;
`run_arm.py list` prints it).

| Paper claim under test | Arms | How |
|---|---|---|
| Conditioning on the join-key state carries cross-table dependence (Sec. 5.2) | `K1` `K4` `K16` `K256`; `H0` `H50` `H2000`; `K1H0`; `feats_key` `feats_rich`; `uniform_sel` | rebuild with `K`, `HEAVY_KEYS`, `CLUSTER_FEATS`; `uniform_sel` keeps the model and gives every row the table-level selectivity |
| Marginals with exact atoms + tail-dense quantile knots (Sec. 5.4) | `atoms0` `atoms0_cc` `atoms8` `atoms32`; `knots8/16/32/128` `knots_uniform`; `kappa0` `kappa50` `kappa500` | rebuild with `MAX_ATOMS`, `KNOTS`, even levels, `KAPPA` |
| A copula per gated pair is needed (Sec. 5.5) | `copula_off` `dep_off`; `gate030/040/060/080` (read time), `gate010` (rebuild) | pairs read as independent given the cluster |
| It has to be a flow copula | `gauss`; `pooled` | per-cluster Gaussian copula fitted to the same training rows; velocity net not conditioned on the cluster |
| Flow internals are at a sensible point (Sec. 5.5, 5.6) | `steps1..32`; `ns16/64` `N64/256`; `m4..32`; `S1` `S2` `S32`; `steps5k/10k/20k/80k`; `width64/128/512` | Euler steps and read-out grid at read time; the rest rebuilt. Also scored at copula level against held-out rows (`copula_fit.py`) |
| (diagnostic) the small-residual edge case of `marginals.Marginal` costs accuracy | `resfix` | candidate fix as a build patch; added after stage 1, see REPORT.md section 4 |
| Components interact | `K1+copula_off` `H0+copula_off` `K1H0+copula_off` | with `K1` `H0` `K1H0` `copula_off`: full 2 x 2 x 2 over clusters, heavy keys, copula |
| Storing a sample of the join keys does not change the conclusions | `ks50` `ks25` `ks10`; stage 5 | `flocore.sample` at load; stage 5 repeats the core arms at key sample 0.5 |

Not in this study: the drift dial and the retrain-free refresh (they need drifted data: `scripts/dial_check.py`,
EXP-073, `just drift-refresh`), the join engine's exactness (unit-tested against brute force,
`tests/test_engine.py`), the conditional path of the flow (EXP-063), plan quality.

## Two kinds of arm

- **build** arms get their own model from `flocore.build.build` under a config override. One value differs;
  the diff against the default recipe is computed and stored in every result (`config_diff`).
- **infer** arms read the reference checkpoint and change only the read path (`patches.INFER`). Reference and
  arm share every learned parameter bit for bit.

Nothing in `flocore/` is edited. `patches.py` says, per arm, which line of `flocore` makes the patch correct.

## Protocol

| | |
|---|---|
| Data, workloads | all five datasets, the six standard workloads of the accuracy tables (`arms.CELLS`); cyclic workloads benched too, reported separately (n = 8 / 8 / 36 / 103) |
| Query population | queries with true > 0 (`bench.summary`): 393 of the 500 TPC-H-skew template queries |
| Q-error | max(est, true) / min(est, true), both >= 1 row (decisions/0001); reported as p50 / p90 / p95 / p99 / max |
| Paired effect | `d_mlq` = mean over queries of log q_arm - log q_ref; exp = geometric-mean q-error ratio; 95 % percentile bootstrap over queries (2000 resamples); Wilcoxon signed-rank |
| Tail effect | p95 and p99 ratios with paired bootstrap intervals |
| Seeds | reference on 1234, 1, 2 (only the flow nets depend on the seed). Largest seed-to-seed change per workload = retraining-noise band. Arms on 1234 |
| Verdict | an arm is called better / worse on a workload only if the interval of `d_mlq` excludes 0 **and** \|d_mlq\| exceeds the noise band **and** \|d_mlq\| >= 0.01. Otherwise "=": not distinguishable here (`stats.verdict`) |
| Where a component acts | per query, structurally (no estimate involved): gated pairs read, tables, predicated columns, equalities (`run_arm.query_features`). Copula arms are also reported on the queries that read a pair |
| Cost | build wall clock of the whole process (one seed), flow-training seconds, latency p50 / p99 (median of 3 passes), setup, checkpoint size, resident key bytes |
| Isolation | one process per job, one job at a time on an idle GPU (timings are results) |
| Provenance | `runs/PROVENANCE.json` (commit, hardware) and `runs/config_embedded/` (config, arms, patches, lock file, copied when the run starts); commit, checkpoint hash and `config_diff` in every bench JSON |

## Threats to validity, and what is done about each

| Threat | Handling |
|---|---|
| A difference is seed noise | reference on three seeds; the verdict needs the effect to exceed the band |
| A difference is one or two queries (p99 of 150) | bootstrap intervals; paired geometric-mean ratio beside every percentile |
| The effect is diluted by queries the component never touches | structural subset (queries that read a pair) reported next to the whole workload |
| The ablated baseline is a strawman | components are also replaced, not only removed: Gaussian copula for the flow, a cluster-free flow, equalities as unit intervals for the atom-free marginal (`atoms0_cc`), table-level selectivity for the clusters (`uniform_sel`) |
| Several things changed at once | one config value per arm, diff recorded; infer arms share the checkpoint |
| Defaults tuned to the test workloads | every default sits inside a sweep; one recipe for all five datasets |
| The "full" row is not the paper's model | section 9 of `TABLES.md` compares the reference with the recorded runs estimate by estimate |
| Accuracy without cost | cost columns for every arm; `figures/ablation_cost.pdf` |
| The ablation's own code is wrong | `tests/test_patches.py`: Gaussian CDF against quadrature; `copula_off` two independent ways; `uniform_sel` keeps single-table estimates; an identity transform reproduces the reference bitwise |
| Conclusions depend on storing every key | stage 5: core arms again at key sample 0.5 |

Known limits: arms other than the reference are single-seed, except three re-checked on seeds 1 and 2 (the noise band is the reference's); three
seeds bound the noise roughly; STATS-CEB `ins_heavy` truths are taken along an insert stream, so its errors
include data drift; flow-internal arms run only where the copula is exercised (rule below).

## Stages (`run_all.py`)

| Stage | Content | Datasets |
|---|---|---|
| 1 | reference, all inference arms on it, reference on seeds 1 and 2, `K1` `H0` `K1H0` `atoms0` and the arms that read them | all |
| 5 | core arms at key sample 0.5 | all |
| 2 | sweeps: `K`, `H`, atoms, knots, `kappa0`, `gate010`, `pooled`, cluster features, read-out grid | all but TPC-DS |
| 3 | flow internals: `m`, `S`, training steps, width | datasets where a standard workload has >= 10 % of its queries reading a gated pair (`arms.FLOW_MIN_ACTIVE`, evaluated on the reference) |
| 4 | TPC-DS for the sweep arms in `arms.STAGE4_TPCDS` (TPC-DS is 60 % of a full-suite build) | TPC-DS |
| 6 | copula-level fit of the dependence, read-out and flow arms against held-out rows (`copula_fit.py`) | table-kind datasets |
| (scripts) | `runs/chain_s2.sh` ... `chain_s6.sh`: the order the stages and the later additions actually ran in; `chain_s6.sh` is the seed check | |

## Run

```bash
.venv/bin/python -m pytest ablation/tests -q                 # the patches (checkpoint tests need the reference)
.venv/bin/python ablation/run_all.py --stages 1 5 2 3 6 4 6  # resumable; existing outputs are kept (about 14 h on one L40S)
.venv/bin/python ablation/run_all.py --stages 2 --dry-run    # plan only
.venv/bin/python ablation/run_arm.py bench --arm gauss --dataset stats    # one arm, one dataset
.venv/bin/python ablation/copula_fit.py --arm ref gauss --dataset tpch_skew   # copula-level fit of single arms
.venv/bin/python ablation/analyze.py                         # -> results/cells.csv, ablation.json, TABLES.md, components.tex
                                                             #    (run it on an idle machine: it is CPU- and memory-heavy)
.venv/bin/python ablation/fig_ablation.py                    # -> figures/*.pdf (+ png); --metric p99 | gm | p50
```

A different run root: `ABL_RUNS=/path`. Recorded results are never overwritten; rerun into a fresh root.

## Files

| | |
|---|---|
| `arms.py` | the arms, stages, workloads |
| `patches.py` | config overrides, build patches, inference transforms; the Gaussian pair copula |
| `run_arm.py` | one arm on one dataset: build or bench |
| `run_all.py` | the staged plan |
| `copula_fit.py` | pair copulas against held-out rows: L1 to the empirical copula, box q-error |
| `stats.py` | paired statistics, noise band, verdict rule |
| `analyze.py` | tables from the run artifacts |
| `fig_ablation.py` | combined figures from `results/ablation.json` |
| `fig_single.py` | one figure per ablation (`arms.FIGS`) from an `ablation.json` |
| `ABLATIONS.md` | every ablation, one line each, and the study that ran it |
| `tests/` | checks of the patches |
| `runs/` | checkpoints, bench results, logs (git-ignored by the repo's `runs*/`) |
| `results/`, `figures/` | generated |
| `REPORT.md` | findings |

## Relation to the research record

New here (not ablated by any recorded experiment): `K`, the heavy-key carve-out, atoms, the gate threshold,
training steps, net width, the Gaussian replacement, the cluster-free copula, `uniform_sel`.
Revisited on v2 with all workloads and a noise band: copula vs independence (EXP-058 probe, EXP-062),
Euler steps (EXP-057/058), chunk size `S` (EXP-052), cluster features (EXP-070/071), knots (EXP-031/032,
decision 0006). Not registered as an EXP yet (`/experiment-new`).
