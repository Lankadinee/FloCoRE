# Datasets

The data and queries behind the experiments, as six Figshare items (private links). Each item has three files: `<item>.tar.gz`,
`<item>.tar.gz.sha256` and `README.md`. Sizes are decimal MB. Archive checksums: [`CHECKSUMS.md`](CHECKSUMS.md).

| Item | Download | Data files | Raw MB | Archive MB |
|---|---|--:|--:|--:|
| IMDB | [figshare.com/s/34d6e0a5061b68264827](https://figshare.com/s/34d6e0a5061b68264827) | 7 | 266.6 | 146.6 |
| TPCH-skew | [figshare.com/s/17f9a291c5861251bbed](https://figshare.com/s/17f9a291c5861251bbed) | 12 | 428.1 | 291.3 |
| TPCH-unif | [figshare.com/s/b76bece3c6bd847f03e9](https://figshare.com/s/b76bece3c6bd847f03e9) | 10 | 559.3 | 407.9 |
| TPCDS | [figshare.com/s/157189a6587f74359a51](https://figshare.com/s/157189a6587f74359a51) | 26 | 414.0 | 332.3 |
| STATS | [figshare.com/s/3fd161ba3af711475dee](https://figshare.com/s/3fd161ba3af711475dee) | 35 | 286.1 | 71.6 |
| IMDB-drift | [figshare.com/s/53bad46f5078e14b4499](https://figshare.com/s/53bad46f5078e14b4499) | 28 | 1,278.7 | 786.9 |
| **Total** | | **118** | **3,232.8** | **2,036.7** |

The first five items cover the results table of the [README](README.md#results); IMDB-drift is needed for the drift experiments only.

## Use

Open an item's link, download its `.tar.gz`, then:

```bash
sha256sum -c --ignore-missing /path/to/FloCoRE/datasets.sha256    # in the download folder
tar -xzf IMDB.tar.gz
(cd IMDB && sha256sum -c --quiet SHA256SUMS)
```

Pass the extracted folder to `flocore` with `--data-dir`, or set it in `DATA` of `flocore/config.py`:

| Item | `--dataset` | `--data-dir` (under the extraction folder) |
|---|---|---|
| IMDB | `imdb` | `IMDB` |
| TPCH-skew | `tpch_skew` | `TPCH-skew` |
| TPCH-unif | `tpch_unif` | `TPCH-unif` |
| TPCDS | `tpcds` | `TPCDS` |
| STATS | `stats` | `STATS/ins_heavy/after_train` or `STATS/upd_heavy/after_train` |
| IMDB-drift | `imdb` | `IMDB-drift/cardinality`, `outliers`, `scale` or `skew` |

`--data-dir` must keep its place inside the extracted folder: the loaders find the workload files relative to it (for STATS,
`workload.sql` in the parent directory).

The cyclic STATS workload (`cycles_stats_workload.sql`) is also in this repository (`workloads/`), and `bench --cyclic` reads that copy.

**Check (2026-12-02):** the extracted files are byte-identical to the ones the experiments used, the loaders read all ten directories,
and `flocore bench` on them with the checkpoints of the README's results table gives bitwise the recorded estimates on all ten of its rows.

## Contents

### IMDB

Six tables of the IMDB database used by the JOB-light workload (a column subset), as parquet, with the queries.

| File | Rows / lines | MB |
|---|---|---|
| `cast_info.parquet` | 36,244,344 rows | 168.72 |
| `movie_companies.parquet` | 2,609,129 rows | 14.14 |
| `movie_info.parquet` | 14,835,711 rows | 49.58 |
| `movie_info_idx.parquet` | 1,380,035 rows | 3.86 |
| `movie_keyword.parquet` | 4,523,930 rows | 14.93 |
| `title.parquet` | 2,528,312 rows | 15.16 |
| `workloads.sql` | 766 lines | 0.20 |

Queries: One query per line: `SQL||true cardinality||...` (4 `||`-separated fields; the second is the true cardinality).

### TPCH-skew

TPC-H schema with Zipfian skew, as parquet, with the queries.

| File | Rows / lines | MB |
|---|---|---|
| `customer.parquet` | 150,000 rows | 19.28 |
| `lineitem.parquet` | 6,000,003 rows | 200.44 |
| `nation.parquet` | 25 rows | 0.00 |
| `orders.parquet` | 1,500,000 rows | 90.61 |
| `part.parquet` | 200,000 rows | 7.90 |
| `partsupp.parquet` | 800,000 rows | 108.21 |
| `region.parquet` | 5 rows | 0.00 |
| `supplier.parquet` | 10,000 rows | 1.23 |
| `queries/tpch_template_workload.sql` | 500 lines | 0.12 |
| `queries/tpch_template_workload_filtered.sql` | 348 lines | 0.09 |
| `queries/corrpair_workload.sql` | 150 lines | 0.03 |
| `queries/join_workload.sql` | 500 lines | 0.14 |

Queries: One query per line: `SQL||true cardinality||tag`. `tpch_template_workload_filtered.sql` has no zero-cardinality query; `tpch_template_workload.sql` contains 107 of them (500 lines in total).

### TPCH-unif

TPC-H schema, uniform, as parquet, with the queries. These exact files are not what DuckDB's dbgen produces.

| File | Rows / lines | MB |
|---|---|---|
| `customer.parquet` | 150,000 rows | 20.72 |
| `lineitem.parquet` | 6,000,003 rows | 315.45 |
| `nation.parquet` | 25 rows | 0.01 |
| `orders.parquet` | 1,500,000 rows | 104.06 |
| `part.parquet` | 200,000 rows | 8.32 |
| `partsupp.parquet` | 800,000 rows | 109.24 |
| `region.parquet` | 5 rows | 0.00 |
| `supplier.parquet` | 10,000 rows | 1.33 |
| `queries/join_workload_tree_only.sql` | 323 lines | 0.07 |
| `queries/join_workload.sql` | 500 lines | 0.14 |

Queries: One query per line: `SQL||true cardinality||tag`.

### TPCDS

TPC-DS schema (24 tables), as parquet, with the queries.

| File | Rows / lines | MB |
|---|---|---|
| `call_center.parquet` | 6 rows | 0.02 |
| `catalog_page.parquet` | 11,718 rows | 0.76 |
| `catalog_returns.parquet` | 144,067 rows | 12.42 |
| `catalog_sales.parquet` | 1,441,548 rows | 118.87 |
| `customer.parquet` | 100,000 rows | 6.10 |
| `customer_address.parquet` | 50,000 rows | 1.26 |
| `customer_demographics.parquet` | 1,920,800 rows | 8.32 |
| `date_dim.parquet` | 73,049 rows | 2.82 |
| `household_demographics.parquet` | 7,200 rows | 0.04 |
| `income_band.parquet` | 20 rows | 0.00 |
| `inventory.parquet` | 11,745,000 rows | 36.06 |
| `item.parquet` | 18,000 rows | 1.83 |
| `promotion.parquet` | 300 rows | 0.03 |
| `reason.parquet` | 35 rows | 0.00 |
| `ship_mode.parquet` | 20 rows | 0.00 |
| `store.parquet` | 12 rows | 0.02 |
| `store_returns.parquet` | 287,514 rows | 16.61 |
| `store_sales.parquet` | 2,880,404 rows | 144.55 |
| `time_dim.parquet` | 86,400 rows | 1.61 |
| `warehouse.parquet` | 5 rows | 0.01 |
| `web_page.parquet` | 60 rows | 0.01 |
| `web_returns.parquet` | 71,763 rows | 6.74 |
| `web_sales.parquet` | 719,384 rows | 55.60 |
| `web_site.parquet` | 30 rows | 0.02 |
| `queries/join_workload_evaluated.sql` | 389 lines | 0.14 |
| `queries/join_workload.sql` | 500 lines | 0.19 |

Queries: One query per line: `SQL||true cardinality||tag`.

### STATS

STATS-CEB with the insert-heavy (`ins_heavy`) and update-heavy (`upd_heavy`) streams of the ALECE benchmark. `after_train/` is the database state after the training part of the stream and `init/` is the initial state the stream starts from, both as CSV.

| File | Rows / lines | MB |
|---|---|---|
| `ins_heavy/after_train/badges.csv` | 55,895 rows | 1.25 |
| `ins_heavy/after_train/comments.csv` | 122,013 rows | 3.73 |
| `ins_heavy/after_train/posthistory.csv` | 212,230 rows | 6.56 |
| `ins_heavy/after_train/postlinks.csv` | 7,771 rows | 0.25 |
| `ins_heavy/after_train/posts.csv` | 64,383 rows | 2.65 |
| `ins_heavy/after_train/tags.csv` | 722 rows | 0.01 |
| `ins_heavy/after_train/users.csv` | 28,227 rows | 0.73 |
| `ins_heavy/after_train/votes.csv` | 229,644 rows | 7.29 |
| `ins_heavy/init/badges.csv` | 51,704 rows | 1.16 |
| `ins_heavy/init/comments.csv` | 112,863 rows | 3.45 |
| `ins_heavy/init/posthistory.csv` | 196,315 rows | 6.06 |
| `ins_heavy/init/postlinks.csv` | 7,189 rows | 0.23 |
| `ins_heavy/init/posts.csv` | 59,556 rows | 2.45 |
| `ins_heavy/init/tags.csv` | 668 rows | 0.01 |
| `ins_heavy/init/users.csv` | 26,112 rows | 0.67 |
| `ins_heavy/init/votes.csv` | 212,421 rows | 6.75 |
| `ins_heavy/workload.sql` | 490,769 lines | 90.94 |
| `upd_heavy/after_train/badges.csv` | 54,705 rows | 1.22 |
| `upd_heavy/after_train/comments.csv` | 119,405 rows | 3.65 |
| `upd_heavy/after_train/posthistory.csv` | 207,685 rows | 6.42 |
| `upd_heavy/after_train/postlinks.csv` | 7,610 rows | 0.25 |
| `upd_heavy/after_train/posts.csv` | 63,002 rows | 2.59 |
| `upd_heavy/after_train/tags.csv` | 708 rows | 0.01 |
| `upd_heavy/after_train/users.csv` | 27,623 rows | 0.71 |
| `upd_heavy/after_train/votes.csv` | 224,726 rows | 7.14 |
| `upd_heavy/init/badges.csv` | 54,705 rows | 1.22 |
| `upd_heavy/init/comments.csv` | 119,405 rows | 3.65 |
| `upd_heavy/init/posthistory.csv` | 207,685 rows | 6.42 |
| `upd_heavy/init/postlinks.csv` | 7,610 rows | 0.25 |
| `upd_heavy/init/posts.csv` | 63,002 rows | 2.59 |
| `upd_heavy/init/tags.csv` | 708 rows | 0.01 |
| `upd_heavy/init/users.csv` | 27,623 rows | 0.71 |
| `upd_heavy/init/votes.csv` | 224,726 rows | 7.14 |
| `upd_heavy/workload.sql` | 481,926 lines | 107.97 |
| `cycles_stats_workload.sql` | 36 lines | 0.01 |

Queries: `workload.sql` interleaves DML with labelled queries. Evaluation queries are the lines that start with `test_sub_query:` (`SQL||group||index||true cardinality||`, 2,603 per stream); each true cardinality holds at that query's position in the stream. The COPY statements at the top of `workload.sql` name the CSV files of the initial state by an absolute path of the machine the stream was prepared on; those files are in `init/`, so edit the paths before replaying a stream. `cycles_stats_workload.sql` holds 36 cyclic queries in the same format; its true cardinalities are valid for `ins_heavy` only.

### IMDB-drift

Four drifted variants of the six IMDB tables, generated with DriftBench, each self-contained. Against the IMDB item: `cardinality` and `scale` change all six tables; `outliers` changes `title` only; `skew` changes `title` and `movie_companies` only.

| File | Rows / lines | MB |
|---|---|---|
| `cardinality/cast_info.parquet` | 36,244,344 rows | 174.72 |
| `cardinality/movie_companies.parquet` | 2,609,129 rows | 15.59 |
| `cardinality/movie_info.parquet` | 14,835,711 rows | 57.37 |
| `cardinality/movie_info_idx.parquet` | 1,380,035 rows | 4.87 |
| `cardinality/movie_keyword.parquet` | 4,523,930 rows | 21.29 |
| `cardinality/title.parquet` | 3,033,974 rows | 17.90 |
| `cardinality/workloads.sql` | 766 lines | 0.20 |
| `outliers/cast_info.parquet` | 36,244,344 rows | 168.72 |
| `outliers/movie_companies.parquet` | 2,609,129 rows | 14.14 |
| `outliers/movie_info.parquet` | 14,835,711 rows | 49.58 |
| `outliers/movie_info_idx.parquet` | 1,380,035 rows | 3.86 |
| `outliers/movie_keyword.parquet` | 4,523,930 rows | 14.93 |
| `outliers/title.parquet` | 2,528,512 rows | 15.16 |
| `outliers/workloads.sql` | 766 lines | 0.20 |
| `scale/cast_info.parquet` | 54,366,516 rows | 273.06 |
| `scale/movie_companies.parquet` | 3,913,694 rows | 25.23 |
| `scale/movie_info.parquet` | 22,253,567 rows | 94.96 |
| `scale/movie_info_idx.parquet` | 2,070,053 rows | 7.62 |
| `scale/movie_keyword.parquet` | 6,785,895 rows | 31.43 |
| `scale/title.parquet` | 3,792,468 rows | 22.21 |
| `scale/workloads.sql` | 766 lines | 0.20 |
| `skew/cast_info.parquet` | 36,244,344 rows | 168.72 |
| `skew/movie_companies.parquet` | 2,609,129 rows | 12.99 |
| `skew/movie_info.parquet` | 14,835,711 rows | 49.58 |
| `skew/movie_info_idx.parquet` | 1,380,035 rows | 3.86 |
| `skew/movie_keyword.parquet` | 4,523,930 rows | 14.93 |
| `skew/title.parquet` | 2,528,312 rows | 15.15 |
| `skew/workloads.sql` | 766 lines | 0.20 |

Queries: One query per line: `SQL||true cardinality||...` (4 `||`-separated fields; the second is the true cardinality). Every variant has 766 queries with the true cardinalities of that variant.

## Notes

- **Query counts with true > 0:** TPCH-skew `template` 393 of 500 (the filtered file keeps 348 queries); STATS `upd_heavy` 2,601 of 2,603;
  every other non-cyclic workload has all queries > 0.
- **STATS `upd_heavy` states:** `init/` and `after_train/` have equal row counts in every table but are different states: 77-78% of the
  rows are identical in each table (compared as whole lines). In `ins_heavy` every table grows.
- **STATS replay:** edit the absolute `COPY` paths in the first 8 lines of each `workload.sql` to point at `init/`.
- **Not uploaded:** STATS static, STATS `dist_shift`, the scalability data and queries, the TPC-H scale-factor sweep, the model
  checkpoints, and the baselines' training workloads.
- **Licences and citations of the source data:** not recorded.
