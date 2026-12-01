# FloCoRE

Learned cardinality estimation for join queries, with one model per table. FloCoRE never materializes a join at
training time. It captures cross-table dependence by conditioning each table's attribute distribution on a
fine-grained **join-key state**, and an exact join engine composes the per-table selectivities over the key values.

- **One model per table:** quantile marginals plus a pairwise **flow copula**, both conditioned on join-key clusters.
- **Tree, composite-key and cyclic joins**, on GPU with a CPU fallback.
- **Self-contained checkpoints:** inference reads the checkpoint and the queries, never the data.
- **Drift without retraining:** a calibrated dial re-positions each copula from fresh rows, and `flocore refresh`
  recounts the statistics of a single-key-domain model on changed data.

**Contents:** [How it works](#how-it-works) · [Installation](#installation) · [Datasets](#datasets-and-workloads) ·
[Quick start](#quick-start) · [Results](#results) · [Reproducing](#reproducing-the-experiments) ·
[Drift dial](#drift-dial-api) · [Layout](#repository-layout) · [Limitations](#known-limitations)

## How it works

| Stage | What happens | Code |
|---|---|---|
| Clusters | Rows are k-means clustered on their join-key state (64 clusters), and the 500 heaviest keys by cross-table fan-out become singleton clusters. A query-independent gate picks the features per table: join keys only, or a rich set (keys, key frequency, fan-out, attribute ECDFs). When the whole schema joins on one key domain (JOB-light: `title.id`), that domain is clustered once and shared by every table. No per-dataset preset selects any of this. | `clustering.py`, `data/joingraph.py` |
| Marginals | Per attribute and cluster: exact atoms for frequent values and small domains, plus the empirical quantile function at 64 tail-dense knots. | `marginals.py`, `keymarginal.py` |
| Dependence | Column pairs that pass a within-cluster mutual-information gate get the flow copula: one amortised velocity field per table, `v(u, x, t \| centroid, pair)`, in Bernstein form, trained by OT-coupled conditional flow matching. | `dependence.py`, `copula/` |
| Read-out | 8 projected Euler steps on a hat-node grid, then a tabulated inversion that gives the copula CDF with exact margins. Deterministic, no sampling. | `copula/flow.py`, `copula/bernstein.py` |
| Predicates | CoLSE combines a table's predicates into one selectivity per cluster. | `colse.py`, `selector.py` |
| Joins | Message passing on a spanning tree; variable elimination for cyclic queries. No index is kept across queries. | `engine.py` |

Every method constant is fixed in [`flocore/config.py`](flocore/config.py).

**Stored join keys.** By default a checkpoint carries every row's join keys. With *key sampling*
(`--key-sample 0.5`) it keeps half the rows of every large fact-table cluster and reweights the cluster; dimension
tables stay whole and the learned model is untouched. For a single-key-domain schema (JOB-light) the domain keys are
sampled instead.

## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/). A CUDA GPU is needed to reproduce the timings;
inference also runs on CPU. Dependencies are pinned (`uv.lock`; torch 2.7.0 from the CUDA 12.6 index).

```bash
git clone https://github.com/Lankadinee/FloCoRE.git
cd FloCoRE
uv sync --group dev
.venv/bin/python -m pytest tests -q
```

The tests need no dataset; those that need a GPU are skipped without one. [`just`](https://just.systems) is optional
and runs the experiment recipes below.

## Datasets and workloads

The datasets and their query workloads are on Figshare (private links). File lists and notes are in
[`DATASETS.md`](DATASETS.md), checksums in [`CHECKSUMS.md`](CHECKSUMS.md).

| Item | Download | Archive MB | Raw MB | `--dataset` | `--data-dir` | Workloads | Cyclic |
|---|---|--:|--:|---|---|---|---|
| IMDB | [link](https://figshare.com/s/34d6e0a5061b68264827) | 146.6 | 266.6 | `imdb` | `IMDB` | `job_light` | none |
| TPCH-skew | [link](https://figshare.com/s/17f9a291c5861251bbed) | 291.3 | 428.1 | `tpch_skew` | `TPCH-skew` | `template`, `corrpair` | yes |
| TPCH-unif | [link](https://figshare.com/s/b76bece3c6bd847f03e9) | 407.9 | 559.3 | `tpch_unif` | `TPCH-unif` | `tree_only` | yes |
| TPCDS | [link](https://figshare.com/s/157189a6587f74359a51) | 332.3 | 414.0 | `tpcds` | `TPCDS` | `evaluated` | yes |
| STATS | [link](https://figshare.com/s/3fd161ba3af711475dee) | 71.6 | 286.1 | `stats` | `STATS/<stream>/after_train` | `ins_heavy`, `upd_heavy` (one per stream) | `ins_heavy` only |
| IMDB-drift | [link](https://figshare.com/s/53bad46f5078e14b4499) | 786.9 | 1,278.7 | `imdb` | `IMDB-drift/<variant>` | `job_light` (four variants: `cardinality`, `outliers`, `scale`, `skew`) | none |

```bash
mkdir -p data && cd data                                   # put the downloaded archives here
sha256sum -c --ignore-missing ../datasets.sha256
for f in *.tar.gz; do tar -xzf "$f"; done
cd ..
```

- **Paths:** pass `--data-dir data/<folder>` to the CLI (`DATA_DIR=...` for `just`). The defaults in `flocore/config.py` (`DATA`)
  are those of the machine the experiments ran on. `just experiments` uses these defaults only: edit `DATA`
  and commit the edit before running it (it refuses uncommitted code changes; `ALLOW_DIRTY=1` runs anyway and stores the diff).
- **Not included:** STATS `static`, the TPC-H scale-factor sweep, the nested-key data and trained checkpoints. The join-chain
  queries are in this repository and their data is generated (see [below](#reproducing-the-experiments)).
- Two further dataset names, `synth` and `nestkeys`, load the synthetic scalability cells (`--data-dir <cell>`).

## Quick start

```bash
# build one dataset's models (seed 1234), storing half of the fact-table keys
.venv/bin/python -m flocore.cli build --dataset imdb --data-dir data/IMDB --out runs/models --key-sample 0.5

# benchmark: q-error distribution, latency and setup time
.venv/bin/python -m flocore.cli bench --dataset imdb --data-dir data/IMDB \
    --ckpt runs/models/imdb_s1234.pt --workload job_light --out runs/bench/imdb_s1234__job_light

# cyclic joins, per-query median latency over 3 passes / CPU inference (build these checkpoints first)
.venv/bin/python -m flocore.cli bench --dataset tpcds --data-dir data/TPCDS --ckpt runs/models/tpcds_s1234.pt --cyclic --reps 3
.venv/bin/python -m flocore.cli bench --dataset tpch_unif --data-dir data/TPCH-unif \
    --ckpt runs/models/tpch_unif_s1234.pt --workload tree_only --device cpu
```

| Command | Purpose |
|---|---|
| `build` | Train the models of one dataset from raw data |
| `bench` | Run a workload against a checkpoint |
| `refresh` | Retrain-free refresh of a single-key-domain checkpoint on changed data |
| `sample-keys` | Sample the stored join keys of an existing checkpoint |
| `embed-keys` | Store the join keys in a checkpoint of the earlier version, which did not carry them |

## Results

**Setting:** key sample 0.5, seed 1234, 8 Euler steps, one NVIDIA L40S-24Q with no other GPU job, run finished
2026-11-28 with the `flocore/` code of this repository.

**Q-error** is max(est, true) / min(est, true) with both clamped to at least 1 row, over queries with true > 0.

| Dataset | Workload | n | p50 | p90 | p95 | p99 | max | Train (s) | Inference (ms), mean / p99 | Setup (s) | Model (MB) |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| IMDB | `job_light` | 766 | 1.031 | 1.291 | 1.448 | 2.790 | 33.0 | 160.7 | 1.64 / 4.07 | 1.83 | 17.95 |
| STATS | `ins_heavy` | 2603 | 1.196 | 1.914 | 2.805 | 8.279 | 41.4 | 85.8 | 3.62 / 18.21 | 2.68 | 7.89 |
| STATS | cyclic | 36 | 1.012 | 1.235 | 1.242 | 1.260 | 1.3 | 85.8 | 5.09 / 5.31 | 2.48 | 7.89 |
| TPC-DS | `evaluated` | 389 | 1.020 | 1.188 | 1.444 | 3.141 | 5.2 | 665.0 | 4.42 / 31.23 | 16.51 | 58.48 |
| TPC-DS | cyclic | 103 | 1.151 | 2.500 | 3.433 | 1.02e6 | 7.05e6 | 665.0 | 15.55 / 42.98 | 17.43 | 58.48 |
| TPC-H skewed | `template` | 393 | 1.014 | 4.920 | 7.029 | 15.485 | 103.3 | 125.0 | 2.14 / 8.46 | 2.57 | 13.31 |
| TPC-H skewed | `corrpair` | 150 | 1.550 | 10.563 | 20.891 | 75.744 | 177.0 | 125.0 | 2.53 / 3.17 | 2.53 | 13.31 |
| TPC-H skewed | cyclic | 8 | 1.068 | 1.408 | 1.452 | 1.488 | 1.5 | 125.0 | 18.34 / 22.64 | 2.84 | 13.31 |
| TPC-H uniform | `tree_only` | 323 | 1.002 | 1.120 | 1.222 | 1.586 | 2.2 | 117.0 | 0.95 / 3.96 | 4.63 | 24.77 |
| TPC-H uniform | cyclic | 8 | 1.007 | 1.076 | 1.147 | 1.203 | 1.2 | 117.0 | 24.19 / 25.88 | 1.94 | 24.77 |

- **Train** is the wall clock of the whole `flocore build` command. **Inference** is the per-query wall clock of the
  full estimate call. **Setup** is the one-off copula construction after loading (graph capture and dial calibration).
  **Model** is the lzma-compressed checkpoint on disk, join keys included.
- **TPC-DS cyclic tail:** it comes from two of the 103 queries, both estimated at 1 row (true counts 7,047,000 and
  1,044,000). One other query exceeds 10 (69.5).
- The TPC-H uniform `tree_only` setup time (4.63 s, against 1.94 s for cyclic on the same checkpoint) is a single
  unexplained measurement.

Further reports (each states its own code version and setting, so their numbers differ from the table above):

| Report | Content |
|---|---|
| [`ablation/REPORT.md`](ablation/REPORT.md), [`ablation/ABLATIONS.md`](ablation/ABLATIONS.md) | Ablation findings (first study, with marginal shrinkage) and the list of every ablation |
| [`ablation/results_noshrink/TABLES.md`](ablation/results_noshrink/TABLES.md) | Sensitivity sweeps on the current, shrinkage-free code |
| [`RESULTS.md`](RESULTS.md), [`COMPARISON.md`](COMPARISON.md) | Earlier development runs (2026-11-08 and 2026-11-09): full keys, preset against detected clustering |
| `scalability/*/README.md` | Design and protocol of each scalability experiment |

## Reproducing the experiments

```bash
DATA_DIR=data/IMDB KEYSAMPLE=0.5 just all imdb                    # train + benchmark + report, one dataset
just streams runs_streams data/STATS                              # STATS live update streams
DATA_DIR=data/IMDB just drift runs_drift data/IMDB-drift          # IMDB drift: stale and refit arms
DATA_DIR=data/IMDB just drift-refresh runs_drift data/IMDB-drift  # IMDB drift: retrain-free arm

# set DATA in flocore/config.py first
just experiments runs_main "standard_ks"  # the results table above
just experiments runs_all                 # every experiment in sequence, about 6.5 h on the GPU above
just ablation                             # ablation sweeps, about 10.5 h
```

| Experiment | Recipe | Folder |
|---|---|---|
| Five datasets, standard and cyclic workloads | `just sweep` | `flocore/` |
| Live update streams (STATS) | `just streams` | `Justfile` recipe |
| Data drift on IMDB: stale / refit / retrain-free refresh | `just drift`, `just drift-refresh` | `scalability/drift/` |
| Join depth and fan-out | `just chain` | `scalability/chain_controlled/` |
| Composite-key width, nesting depth, key cardinality | `just nested` | `scalability/nested_keys/` |
| Table size, TPC-H SF 1 to 30 | `just size` | `scalability/large_tables/` |
| Key sampling | `just keysample` | `scalability/key_sampling/` |
| Checkpoint storage | see its README | `scalability/storage/` |
| Ablations | `just ablation`, `just ablation-list` | `ablation/` |

- Recipe arguments and knobs are documented at the top of the [`Justfile`](Justfile).
- Other experiment scripts, like `config.py`, contain absolute paths of the original machine (`/datadrive500/...`); set
  them before running.
- The join-chain data is generated, not downloaded. Run this once before `just chain`:
  `.venv/bin/python scalability/chain_controlled/gen_chain.py --length 20 --pair`.
- Run outputs (`runs*/`) and drawn figures are git-ignored. The data generators under `scalability/` also need
  DuckDB, in its own environment (`GEN_PY`).
- `EXP-NNN`, `decisions/NNNN`, commit hashes and "v1" in comments and reports refer to the internal experiment record
  and development history, which are not part of this repository.

## Drift dial API

The dial is the mixture family `C_t = (1 - t) uv + t C` for t ≤ 1, continued toward the Fréchet bound for t in (1, 2].
Spearman's ρ is linear in t, so the dial is re-positioned from fresh rows by a ratio against the reference stored at
build time. Undrifted rows give t = 1.

```python
sel = make_selector(model, ds, "cuda")        # one DialTracker per table, calibrated at build
t = sel.observe(table, pid, U, cl, X)         # fresh jittered-PIT rows (n, 2) of pair pid + cluster ids
sel.dials[table].t[pid]                       # current positions (1.0 = as trained)
```

`U` must be jittered PIT (`dependence.pit_rows(..., rng=...)`), the training convention. `X` (the raw values) lets the
tracker ignore clusters where a column is constant. `scripts/dial_check.py` is a worked example.

## Repository layout

```
flocore/
  config.py                   the fixed recipe and the default data paths
  data/                       schemas, loaders, workload parsers, join graph and key-domain detection
  clustering.py               row k-means + heavy-key singletons; key-domain clusters
  marginals.py keymarginal.py atoms + quantile-knot marginals, per row cluster / per key-domain cluster
  dependence.py               probability integral transform and the pair gate
  copula/                     velocity net, OT flow-matching training, Bernstein read-out, drift dial
  colse.py gaussian.py        predicate combination; Gaussian copula for small global tables
  selector.py engine.py       per-cluster selectivities; exact join engine
  sample.py refresh.py        key sampling; retrain-free refresh
  build.py bench.py checkpoint.py cli.py
ablation/                     ablation registry, runners, analysis, tables, plots
scalability/                  drift, join chains, nested keys, table size, key sampling, storage
graphs/                       paper figures (matplotlib and Ipe generators) and their data
scripts/                      full run, reports, model comparison, dial check
tests/                        engine vs brute force, copula, dial, training equivalence, checkpoints, key sampling
workloads/                    cyclic STATS workload
DATASETS.md CHECKSUMS.md      dataset contents, links and checksums (datasets.sha256: for sha256sum -c)
```

## Known limitations

- **Correlated predicates on skewed data are the hardest case:** TPC-H skewed `corrpair` reaches p95 20.9 and p99 75.7.
- **Near-empty estimates on cyclic queries:** see the TPC-DS cyclic tail above.
- **Retrain-free refresh** covers single-key-domain models (JOB-light) only.
