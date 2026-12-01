# Table size: TPC-H uniform scale-factor sweep (EXP-072 design on the v2 recipe)

Port of `/datadrive500/FloCoRE/scalability/large_tables` (EXP-072, Nov 2026, FloCoRE 65509ba; archived with its
results in the research-memory record) to FloCoRE-v2, so the paper figure `fig:scalesize` can be re-measured on the
v2 recipe and drawn from the run's own results.

## One axis

Rows grow with the scale factor; everything else is fixed: generator (DuckDB 1.5.2 dbgen, parquet under
`/datadrive500/cardinality-estimation-data/original_data/tpch_sweep/sf{1,3,10,30}`, 6M lineitem rows per unit of
scale factor; `gen_tpch.py` regenerates a missing one), schema, the 323 tree queries frozen from the
paper's SF1 workload (`queries/canonical_*.sql`, made by `make_canonical.py`; no literal on a key column, so each
query selects the same fraction of the join at every SF), the recipe (`flocore/config.py`, seed 1234) and the hardware.
Only the true counts are recomputed per SF (`truths_fast.py`: factorized counting in DuckDB, validated equal to the
direct count on SF1-10; the truth CSVs of EXP-072 are in `truths/`, and each
data dir already holds its `queries/join_workload*.sql`, so no truth is recomputed unless a data dir is regenerated).

## Protocol (`run_sweep.py`, strictly sequential, idle GPU)

Per arm: build under `/usr/bin/time -v` with `nvidia-smi` streamed at 100 ms (wall, peak RSS, peak GPU) -> GPU-engine
bench of tree_only (323 q; the cyclic workload is not part of this experiment), 3 passes, per-query median latency; a bench that runs out of GPU memory
is recorded in `OUT/results/oom/` and the arm continues -> CPU-engine bench of both workloads (`--device cpu`; copula
decode on the GPU) -> one row in `OUT/results/sweep.csv` and one in
`OUT/results/sweep_cpu.csv` (append-only; an arm already there is skipped, `--redo` appends). A crashed run resumes.

v2 vs EXP-072: the checkpoint is self-contained (join keys inside), so `ckpt_mb` is the whole model and the bench reads
no data; the old "model + resident keys" quantity is kept in `resident_keys_mb` for comparison only. The clustering
recipe is detected per table and small supports are stored exactly, so values need not match the record.

```
just size [out=runs_table_size] [stream=0]   run sf1 sf3 sf10 sf30, then tables + figure
just fig-size [out]                          redraw the figure from OUT/results/size.json
just fig-size-paper [out]                    same, and copy to $PAPER/figures/scale_size.pdf
```

Streaming (`stream` > 0, i.e. `run_sweep.py --stream-rows N` -> `flocore bench --stream-rows N`): the GPU-engine bench
walks each table in row chunks of N rows for tree queries, so per-query device memory is a few arrays of N elements
instead of table length (SF30 lineitem is 180M rows = 1.44 GB per int64 array, and the unstreamed tree bench ran out of
the 24 GB card there). Estimates agree with the unstreamed engine to float64 round-off (checked at SF1 and on the
nested-key cells: max relative difference 4e-16); each query re-sorts its chunks instead of reusing resident sort plans,
so latency rises (SF1 tree, GPU: 1.2 -> 4.9 ms mean with N = 1M). `--stream-cpu`
applies the same chunking to the CPU-engine bench; both CSVs record `stream_rows`. Use a fresh run root.

Expect hours, not minutes: EXP-072 built SF30 in about 22 min and its CPU-engine benches took 1-2 h at SF30 (tree 323 q
at 0.7 s each, 3 passes). The SF30 checkpoint now also carries 180M x 3 + 45M x 2 + ... join
keys, so its lzma save and its load are minutes each and the file is far larger than the 8.5 MB of the record.

## Outputs (run root, gitignored)

`OUT/models/<arm>/tpch_unif_s1234.pt` (+ `.train.json`: wall, peak RSS / GPU; `.build.json`: stage times, nets, sizes),
`OUT/results/bench/<arm>__tree[_cpu].{json,npz,probe.json}` (bench outputs and their RSS / GPU probes),
`OUT/logs/<arm>/`, `OUT/results/{sweep.csv, sweep_cpu.csv, oom/, TABLES.md, size.json, figures/scale_size.{pdf,png}}`.

## Figure (`fig_size.py`)

1 x 4, x = scale factor (log, ticks 1 3 10 30). (a) q-error p50 / p95 / p99 of the 323 tree queries (CPU-engine
estimates, the line that covers every arm; the two engines agree to float round-off). (b) mean latency per query, GPU
and CPU engines, dotted references linear in rows, the GPU engine marked out of memory where it did not run. (c) total
build wall clock in minutes. (d) build peak RAM, GPU peak at inference, checkpoint file, in GB. `--size <json>` draws
any file with the same `size` list, e.g. the paper repo's `figures/data/scale_data.json` (the EXP-072 numbers).
