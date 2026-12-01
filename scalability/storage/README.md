# Storage of the join engine's inputs, and self-contained checkpoints

**Question.** The join engine needs, for every row of every table, its join-key values and its
cluster id. Until now the checkpoint held only the cluster ids (`row_cl`), and `bench` read the
raw data tables (parquet / csv) to get the keys. How large are these inputs, what does the engine
keep in memory, and can the checkpoint carry the keys so inference never reads the data?

**Answer.** Yes, and the change is exact: the join keys stored in the checkpoint cost
3-42 MB per dataset (lzma), `bench` then reads only the checkpoint and the workload file, and the
estimates are bitwise identical to the data path on all 7 workloads checked (1,409 queries).

Measured 2026-11-07 on a Mac (CPU only, 24 GB RAM, no CUDA) with the data from the server mirror
(`unimelb:4180-cardtest/.../datadrive500`). Checkpoints were built for this measurement with
`--flow steps=100` (v1: `--fm steps=100`): net size does not depend on training steps, so every size below is the
size of a fully trained model, but the q-errors are those of under-trained nets and are only used
to compare the two paths with each other. No EXP number assigned.

## What the engine needs per row

Paper Figure (2), "Join Engine": lineitem's `l_orderkey` column, orders' `o_orderkey` and
`o_custkey`, customer's `c_custkey` and `c_nationkey`, and so on. The predicate factor ŝ of a row
is not computed from its attribute values (`l_quantity`, `l_discount` are not kept): it is
`sel_K[row_cl]`, the cluster's selectivity from the marginals and pair copulas. So per row the
engine needs exactly

- every join-key column of the table (`KEYS[t]`; lineitem 3, TPC-DS `catalog_sales` 17), one value
  per row, duplicates kept (μ is a group-sum over rows);
- the row's cluster id.

A self-contained checkpoint stores both, in the same row order. Packing is the checkpoint's own
(`checkpoint._pack`, exact and checked byte for byte): a strictly increasing int column becomes
first value + deltas (a primary key costs ~0 bits/row), other int columns are narrowed to the
smallest int type, then lzma.

## Results

### Before: what inference reads and holds (`measure_storage.py`, checkpoints without keys)

| dataset | rows | data files | checkpoint | of which `row_cl` | engine resident: keys / cluster ids / sort plans |
|---|---:|---:|---:|---:|---|
| tpch_skew | 8.7M | 408 MB | 7.95 MB | 2.20 MB | 176 / 66 / 214 MB = 456 MB |
| tpch_unif | 8.7M | 533 MB | 8.46 MB | 3.77 MB | 176 / 66 / 216 MB = 458 MB |
| tpcds | 19.6M | 395 MB | 24.96 MB | 2.93 MB | 813 / 149 / 1,738 MB = 2.7 GB |
| stats (ins_heavy) | 0.7M | 21 MB | 6.39 MB | 0.51 MB | 11 / 5 / 20 MB = 36 MB |
| imdb | 9.4M (2.5M keys) | (not read) | 17.34 MB | keys+counts 3.32 MB | 71 / 71 / 143 MB (+71 MB weights) |

Engine-resident sizes are int64 keys, int64 cluster ids and the cached segment-sum plans of
`JoinEngine._sorted`, built here for every key column (an upper bound: in a run a plan is built
only for the keys queries join on). IMDB was already self-contained (`keys` + `counts` per alias).

### After: self-contained checkpoints (`flocore embed-keys`, or any new `build`)

| dataset | checkpoint before -> after | ckpt load | data-table load | bench total startup |
|---|---:|---:|---:|---:|
| tpch_skew | 7.95 -> **14.89 MB** | 0.31 -> 0.72 s | 0.52 -> 0.03 s | 0.83 -> 0.75 s |
| tpch_unif | 8.46 -> **38.87 MB** | 0.37 -> 1.64 s | 0.54 -> 0.02 s | 0.91 -> 1.66 s |
| tpcds | 24.96 -> **67.19 MB** | 0.94 -> 3.21 s | 0.94 -> 0.00 s | 1.88 -> 3.21 s |
| stats | 6.39 -> **9.00 MB** | 0.25 -> 0.34 s | 0.12 -> 0.00 s | 0.37 -> 0.34 s |
| imdb | 17.34 MB (unchanged) | | | |

The data-table load "after" is reading the schema only (the dataset layer is built with the
checkpoint's `cat_map`, no table is opened). lzma decompression makes startup slower on the larger
checkpoints (tpcds 3.2 s); a faster codec would remove that, not pursued here.

### Equivalence

Each workload was run twice on CPU: the checkpoint without keys reading the data tables
(reference), and the self-contained checkpoint with `--data-dir` pointing at a directory that holds
**only** the `queries/` folder (no parquet / csv: any read of a table would have failed).

| workload | queries | estimates bitwise equal | p50 / p99 q-error (both) | ms/query data -> self-contained |
|---|---:|:---:|---|---|
| tpch_skew template | 500 | yes | 1.016 / 26.52 | 12.5 -> 12.2 |
| tpch_skew corrpair | 150 | yes | 2.902 / 269.98 | 6.2 -> 5.3 |
| tpch_skew cyclic | 8 | yes | 1.079 / 1.60 | 911 -> 919 |
| tpch_unif tree_only | 323 | yes | 1.002 / 1.73 | 7.5 -> 7.2 |
| stats cyclic | 36 | yes | 1.007 / 1.39 | 57.5 -> 56.8 |
| tpcds evaluated | 389 | yes | 1.021 / 4.93 | 29.6 -> 28.7 |
| tpcds cyclic | 103 | yes | 1.059 / 19.81 | 498 -> 466 |

A fresh `build` (stats) stores keys and `row_cl` identical to `embed-keys` on the same data.
`tests/test_self_contained.py` covers the selector without data, the round trip (NaN = NULL
keys), refusing data of another size, and the engine estimate from stored keys.

## How the key storage behaves

Per column, TPC-H SF1, after packing + lzma:

| column | rows | distinct | int64 | stored | bits/row |
|---|---:|---:|---:|---:|---:|
| `o_orderkey` (PK, strictly increasing -> deltas) | 1.5M | 1.5M | 11.4 MB | 0.00 MB | 0.01 |
| `l_orderkey` (FK, in key order) | 6.0M | 1.5M | 45.8 MB | 1.13 MB | 1.6 |
| `l_partkey`, uniform | 6.0M | 200k | 45.8 MB | 14.91 MB | 20.9 |
| `l_partkey`, skewed | 6.0M | 4.7k | 45.8 MB | 0.02 MB | 0.03 |
| `l_suppkey`, uniform | 6.0M | 10k | 45.8 MB | 10.09 MB | 14.1 |
| lineitem `row_cl` (K = 64) | 6.0M | 64 | 5.7 MB | 3.05 MB | 4.3 |

- Linear in rows x key columns; the cost of a column is its predictability. Primary keys and
  grid tables (TPC-DS `inventory`, 11.7M rows, 0.04 MB) are almost free, FKs stored in their
  parent's order are cheap, random FKs approach log2(distinct) bits/row (uniform `l_partkey` +
  `l_suppkey` are 25 of tpch_unif's 30 MB of keys), skew makes them cheap.
- Row order only affects compression (the estimate is a sum). Sorting STATS' rows by their
  primary key would shrink its keys from 3.1 to 1.2 MB; TPC-H is already in key order. Not done:
  the stored order is the build's row order, which `row_cl` follows.
- lzma is on disk only: loaded, the arrays are the same in-memory size as before, so the engine's
  resident memory (table above) is unchanged by this commit.

## Keys + counts (the IMDB layout) on TPC-DS (`dedup.py`)

IMDB stores one entry per distinct join key with a row count. On TPC-DS the same layout, distinct
(all join keys of a table, cluster) + count, gains nothing:

| | rows | distinct tuples | row store | keys + counts |
|---|---:|---:|---:|---:|
| TPC-DS, all tables | 19,557,335 | 19,557,282 | 45.14 MB | 45.56 MB |

With 9-17 join keys per fact table every row is a unique combination. IMDB compresses because each
of its tables has a single join key (`movie_id`). What does compress is the key subset a query
uses: in the `evaluated` workload a table is joined on one key column in 1,316 of 1,447 occurrences
(2 keys: 47, 3: 34, 4+: 50), and (that key, cluster) counts are small, e.g. `inventory` on
`inv_warehouse_sk` 11.7M rows -> 65 tuples, `catalog_sales` on `cs_warehouse_sk` 1.4M -> 384,
`store_sales` on `ss_hdemo_sk` 2.9M -> 317k. Count tables for every single key column of every
table total 17 MB (18.2M entries for 106.6M key cells). A table joined on one key needs only its
count table (message = counts @ sel_K); tables joined on 2+ keys still need the rows. This hybrid is
not implemented (decided 2026-11-07: not now).

## Reproduce

```bash
# sizes (use a checkpoint without stored keys for the "before" columns)
python scalability/storage/measure_storage.py tpcds <data_dir> <ckpt> <out.json>
python scalability/storage/dedup.py tpcds <data_dir> <ckpt> evaluated
# make an older checkpoint self-contained, then bench without the data
python -m flocore.cli embed-keys --dataset tpcds --data-dir <data_dir> --ckpt old.pt --out new.pt
python -m flocore.cli bench --dataset tpcds --data-dir <dir with only queries/> --ckpt new.pt --workload evaluated
python -m flocore.cli bench --dataset tpcds --data-dir <data_dir> --ckpt new.pt --workload evaluated   # (v1 only: --from-data reference path)
```

The raw outputs (measure_storage and bench JSON) are not committed; the tables above are their
numbers, and the commands regenerate them.

## Not covered

- GPU: not run (no CUDA on the measuring machine). The engine code path is unchanged; only where
  the key arrays come from changed, so the CUDA path is expected to be identical, not verified.
- Fully trained checkpoints: not rebuilt; the server's existing checkpoints can be converted with
  `embed-keys` without retraining.
- Engine memory (int64 keys and cluster ids, cached sort plans: 2.7 GB on TPC-DS) is not addressed.
