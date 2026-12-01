# Key sampling: bounded-memory checkpoints (sampled join-key rows with per-cluster weights)

A v2 checkpoint carries every row's join keys and cluster id, so the resident keys and every
per-query temporary grow linearly with the data (5.15 GB of keys at TPC-H SF30; the unstreamed
GPU bench ran out of the 24 GB card there, see `../large_tables`). This experiment keeps a
sample of those rows and reweights the clusters (`flocore/sample.py`, `flocore sample-keys`),
leaving the learned model untouched, and measures what the sampling alone costs in accuracy
against the full-key engine.

## Method

Per clustered table, a kept subset of rows; cluster `c` with `n_c` rows and `k_c` kept rows
gets weight `n_c / k_c`, folded into the cluster selectivity at inference
(`TableSelector.cluster_sel`), so single-table masses are exact and joins are
Horvitz-Thompson estimates over the kept rows. No per-row weight array: a kept row costs only
its keys and cluster id.

- `uniform`: `k_c = ceil(frac n_c)` rows per cluster chosen uniformly without replacement,
  tables independent (clusters of at most `--min-rows` 1000 rows kept whole: the exact small
  supports and heavy-key singletons). A PK-FK pair survives with probability p^2.
- `hash`: a row is kept iff `hash(key) < p` on the table's universe column, the same hash in
  every table of the universe (`flocore.sample.UNIVERSES`: TPC-H `orders` and `lineitem` on
  the order key; TPC-DS fact and returns tables on the customer-demographics key, 1.9M values
  so no clumping, and `inventory` on its item key; STATS `comments`, `posthistory`, `votes`,
  `postlinks` on the post id and `badges` on the user id), so a pair joined on that column
  survives with probability p and the join is exact on the kept universe; the engine multiplies
  a query by p once per spanning-tree edge whose two columns are universe columns of the same
  universe (`TableSelector.join_correction`); two universe tables joined on other columns
  pair independently (p^2) and need no correction. NULL keys hash on their row index. Tables
  outside every universe (the dimension tables, `users`, `posts`) are kept whole.
- `cap`: at most `cap` rows per cluster (hash: p = cap / largest cluster of the universe), so
  the resident keys stop growing with the scale factor.

## Protocol (`run_sampling.py`)

Per sweep arm (SF3, SF10; SF30 cap arms) the full checkpoint of `../large_tables` is loaded
once; in process, each variant is sampled and benched on the 323 tree queries with the GPU
engine (3 passes, per-query median latency): baseline (full keys, checked equal to the sweep's
recorded estimates), uniform and hash at frac 0.5 / 0.25 / 0.1 with 3 sample seeds, and the
cap-300k arms. `OUT/results/arms.csv` (append-only) holds per arm the q-error distribution
against the truths, the percentiles of the estimate ratio against the full-key estimates
(the sampling error alone), latency, bench peak GPU memory, resident key bytes, kept rows,
sampling time and the seed-0 lzma checkpoint size (`OUT/models/`). `analyze.py` writes
`OUT/results/TABLES.md` and `summary.json`.

Single-checkpoint mode benches any self-contained checkpoint on one of its workloads, the
in-process full-key pass being the reference (`--min-rows 50` for TPC-DS and STATS, whose
64-cluster tables have clusters of a few hundred rows):

```
just keysample [out=runs_key_sampling] [only="sf3 sf10"]
.venv/bin/python scalability/key_sampling/run_sampling.py --out runs_key_sampling --only sf30 --fracs 0.1 --seeds 0 --no-baseline-bench
.venv/bin/python scalability/key_sampling/run_sampling.py --out runs_key_sampling --dataset tpcds \
    --ckpt runs_auto2/models/tpcds_s1234.pt --workload evaluated --fracs 0.5,0.25 --cap 0 --min-rows 50
.venv/bin/python scalability/key_sampling/run_sampling.py --out runs_key_sampling --dataset stats \
    --ckpt runs_auto2/models/stats_s1234.pt --workload ins_heavy --fracs 0.5,0.25 --cap 0 --min-rows 50
```

Workload exposure: 153 of the 323 tree queries touch neither `lineitem` nor `orders`
and are bitwise unchanged under the hash scheme; the smallest true count among the other 170
is about 6k rows at SF3 and 20k at SF10, so the predicted relative sampling error at p = 0.5 is
a few percent for the smallest queries and negligible for the median one.

## Sampling at build (`run_build.sh`, `compare_build.py`)

`flocore build --key-sample 0.5` (`config.KEY_SAMPLE`; `KEYSAMPLE=0.5 just train <ds>`)
draws the sample on the freshly built model, before the checkpoint is written, so the file only ever
holds the kept rows and the build wall clock includes the sampling (seconds; the lzma save of fewer
keys is faster, so the sampled build is usually the quicker one). The learned model is unchanged, and
the keys stored are bitwise the keys `flocore sample-keys` draws from the full checkpoint with the same
seed (`compare_build.py` checks this). Which tables are sampled is read from the schema, not typed in:
`fact_tables` = the tables whose primary key is not a join key (TPC-H `lineitem`; the TPC-DS sales /
returns / inventory tables; the STATS activity tables), the many side of every join they take part in.
Tables that others join on their key are kept whole (first TPC-DS pass with the dimensions sampled:
deviation p95 4%; fact tables alone 0.4%).

Key-domain models (IMDB / JOB-light) store one row per distinct key and table and share one clustering
of the domain, so a key is kept or dropped in every table at once: key `k` is kept iff
`hash(k) < p_c` for its cluster (`p_c = 1` for clusters of at most `KEY_SAMPLE_MIN_ROWS` keys, which keeps
the heavy-key singletons), the clustering index is cut to the kept keys, each table's clusters are
reweighted `mass_c / kept mass_c`, and a j-table join is scaled per cluster by `p_c^(j-1)` at the root
(`KeyDomainSelector.cluster_factor`, applied by the engine to the root's cluster selectivities), which
is exact because every row of a join carries the same key, hence the same cluster, in every table.

```
scalability/key_sampling/run_build.sh runs_keybuild 0.5                   # full and sampled build + benches per dataset
.venv/bin/python scalability/key_sampling/compare_build.py --out runs_keybuild --arm uniform_0.5
```

`run_build.sh` runs, per dataset (tpch_unif tpch_skew imdb tpcds), a fresh full-key build and the
sampled build through the Justfile recipes (train wall clock, standard workloads, cyclic workload,
report file), one after the other on an idle GPU, into `<out>/full` and `<out>/uniform_0.5`.
`compare_build.py` writes `<out>/COMPARE.md`: q-error of both arms, the deviation of the sampled
estimates from the full ones, training and inference time, checkpoint size, resident key bytes.
