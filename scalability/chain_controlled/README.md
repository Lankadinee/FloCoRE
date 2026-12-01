# Scalability: join depth and fan-out with everything else fixed (v2 recipe)

The EXP-067 / EXP-068 design re-run on the v2 recipe (detected clustering, exact small supports, flow copula,
build-calibrated dial), reduced to two lines per family. Each family starts from a root table with a fixed
predicate set (24 sets, the same at every length) and adds one table per step along a fixed join path, so
only the number of joined tables changes.

| family | root | tables added in order | lengths | fan-out at the join |
|---|---|---|---|---|
| TPC-DS star | store_sales (2.9 M) | date_dim, item, customer, store, promotion, household_demographics, customer_demographics, customer_address, time_dim | 2-10 | fact rows per dimension row, from ~1,500 (date_dim) to ~30 (customer) |
| synthetic chain | t1 (2 M rows) | t2 .. t20 (100 k rows each, one FK per table, 5 % NULL FKs) | 2-20 | 20 at the first join, 1 after |

The two lines (variants):

- **A, no added predicate**: the added tables carry no predicate; a join can only drop rows whose foreign key is NULL.
- **B2, gated pair copula**: two fixed predicates per added table on an attribute pair that passed the MI gate in the
  model, each literal at cumulative selectivity sqrt(0.65) so the joint is ~0.65 under independence; the achieved
  joint differs by the pair's dependence, which the pair copula has to reproduce. Synthetic: the pair (v2, v3) of the
  `_pair` cell (v3 = log v2 + 0.5 N(0,1), Pearson 0.89 on the log scale, independent across tables). TPC-DS: the
  pairs listed in `queries/tpcds_manifest_B2.json`, gated in `runs_auto2/models/tpcds_s1234.pt`; tables without a
  numeric gated pair (customer, customer_address, store, promotion, income_band) keep their single EXP-067 predicate.

Dropped on 2026-11-09: the single-predicate families **B** (synthetic: on v1, correlated along the chain, judged a
rare case) and **C** (on v2, independent), TPC-DS **B**, and on 2026-11-10 the TPC-DS **snowflake** family
(store_sales -> customer -> household_demographics -> income_band, customer_address, customer_demographics, date_dim;
2-7 tables). Their query files stay: `VARIANTS="A B C"` runs the synthetic families, `TPCDS_SHAPES="star snowflake"`
adds the snowflake (analyse with `--shapes star,snowflake`); the plain cell's B / C results are in the side study below.

## Files

- `queries/`: workload files (`SQL||true||@r<root>-L<tables>-<shape><variant>@`), manifests (root sets, literals,
  achieved selectivities) and `survivors_t2.txt` (chain bottleneck of the plain cell). TPC-DS A and the plain
  synthetic cell's files are copied unchanged from the old repo; `tpcds_*_B2.sql` and the `_pair` cell's files were
  generated here (DuckDB 1.5.2, data venv).
- `data/`: two cells, manifests only (the parquet files are not in git): `chain_L20_f2e6_d1e5_null0.05_s1234` (plain, 84 MB) and
  `chain_L20_f2e6_d1e5_null0.05_s1234_pair` (116 MB), which equals it on every column and adds v3. Regenerate them with
  `gen_chain.py --length 20` and `gen_chain.py --length 20 --pair` (same data, about a second each); `gen_queries.py --cell <cell>`, `gen_queries_tpcds.py`, `gen_queries_tpcds_B2.py` regenerate the workloads.
- `just chain [out]` (default `runs_chain_auto`): `run.sh` then `analyze.py`. `run.sh [OUT] [TPCDS_CKPT]` trains the
  synthetic `_pair` cell with the v2 recipe (clustering detected per table), benches A and B2 on it and on the TPC-DS
  star with the existing checkpoint, 3 passes, per-query median latency. `VARIANTS`, `TPCDS_SHAPES`, `WITH_TPCDS=0` and
  `BUILD_SET=KEY=VAL,...` (a recorded config override) change the set.
- `analyze.py --out OUT [--variants A,B2] [--families synthetic,tpcds] [--shapes star]`: alignment-checked tables
  (`OUT/results/TABLES.md`, `groups.csv`, `slopes.csv`, `per_query.csv`), the figure
  (`OUT/results/figures/chain_controlled_paper.{png,pdf}`), the comparison with the old repo's flow_n8 arm where the
  queries are the same (`vs_exp067.csv`) and the write-up `OUT/results/REPORT.md`.

## Side study, 2026-11-09: does rich clustering capture the chain correlation of variant B?

On the plain cell `chain_L20_f2e6_d1e5_null0.05_s1234` (code a8fe112 + `RICH_ATTR_MAX_FRAC`), variants A, B, C, three builds:

| out | build override | clustering of every table | train s | ckpt MB | gated pairs |
|---|---|---|---|---|---|
| `runs_chain` | none (detected: gate 0.000 on all 20 tables -> key) | key features | 69 | 13.8 | 0 |
| `runs_chain_rich` | `CLUSTER_FEATS=rich` | keys + mass + ECDF(c1) (v1, v2 excluded by the 20 % near-unique rule) | 81 | 13.8 | 0 |
| `runs_chain_rich_all` | `CLUSTER_FEATS=rich,RICH_ATTR_MAX_FRAC=1.0` | keys + mass + ECDF(v1, v2, c1) | 345 | 30.2 | 12 (c1 x v1 on 12 tables) |

`runs_chain/bench_tpcds_partial/` holds the TPC-DS files of an aborted full run (not analysed). Each run has its own
`results/` (TABLES.md, groups.csv, slopes.csv, per_query.csv, vs_exp067.csv, figures/).

Findings of the side study:

- **`runs_chain` reproduces EXP-067 bitwise** (1368 estimates identical; latency within 4 %). The detected recipe makes
  the same choice as the old preset here: keys are assigned at random, so no attribute predicts fan-out and the gate
  scores 0.000 on every table; no pair passes the MI gate; no marginal has a support of <= 128 values except c1 (8 values,
  all atoms already). Depth stays free (A: median Q 1.001 -> 1.002 over 2 -> 20 tables), the correlated-predicate family B
  still returns the cross-table independence product (median Q 1.156 -> 47.9, est/true 0.021 at 20 tables), latency is
  linear (+0.11 ms per table without, +0.20 ms with a predicate on the added table).
- **Forcing rich features changes nothing** (`runs_chain_rich`: geo-mean Q ratio to key 0.999 on every variant). The
  attribute summary in the rich features only admits columns with at most 20 % distinct values, which was meant to skip
  ids and free text but also skips every continuous attribute: v1 and v2 are unique per row. The only ECDF added is c1's,
  which is independent of everything. Clusters stay as uninformative about v1 as before (R^2 of v1 on cluster id 0.000).
- **Rich features with the continuous attributes admitted do capture part of the chain dependence**
  (`runs_chain_rich_all`). Clusters become partly homogeneous in v1 (R^2 0.66 on t1, 0.42 on t2 and deeper tables; the
  root literal's per-cluster selectivity spreads from 0.24-0.27 to 0.00-0.55), and the join engine's product over actual
  key pairs recovers a share of the correlation: variant B median Q at 20 tables 47.9 -> 10.3 (est/true 0.021 -> 0.097),
  at 10 tables 5.77 -> 3.06, at 3 tables 1.231 -> 1.160. Per table the under-estimation factor drops from x0.82 to x0.89.
  It is a partial fix because 64 clusters over keys, mass (weight 3) and three ECDFs give v1 a coarse resolution.
- **Costs of the third arm.** Depth-only accuracy gets slightly worse (A p95 1.005 -> 1.09 at every length; the root
  predicates now fall inside clusters cut along v1 / v2, so each cluster marginal has fewer rows near the literal and the
  shrinkage toward the global marginal matters more). The MI gate admits a spurious pair c1 x v1 on 12 tables: the two are
  independent by construction, but clustering on both ECDFs induces within-cluster dependence (the cluster boundary is a
  function of both). Those 12 flow nets take training from 69 s to 345 s and the checkpoint from 13.8 MB to 30.2 MB; the
  per-query cost is unchanged (+0.20 ms per predicated table in both arms) because no query predicates c1. Variant C
  (independent predicate per table) is unchanged within noise (geo 0.999).
- **What this says about the gate.** The fan-out gate cannot see attribute-to-attribute dependence across a join; the
  within-table homogeneity benefit it is blind to (also the STATS body gap in `COMPARISON.md`) is real but costs
  depth-only precision and spurious pairs when the clustering features and the gate share the same attributes. A
  within-table term, if added, should score the attributes' predictive value for the predicates, not be a blanket switch.
