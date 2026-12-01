# FloCoRE v2 ablations: what has been run

Two studies share this folder and the arm registry (`arms.py`).

| Study | Code | Runs | Tables | Figures |
|---|---|---|---|---|
| 2026-11-19, full study (shrinkage constant 5) | `d46b823` | `runs/` | `results/TABLES.md` | `figures/` |
| 2026-11-21, sweeps on the shrinkage-free code | `ed2b4fe` | `runs_noshrink/` | `results_noshrink/TABLES.md` | `figures_noshrink/` |

The second study reruns the arms marked **rerun** below (`arms.SETS["sweeps"]`); `just ablation` reproduces it.
The others exist only in the first study. Six workloads throughout: TPC-H-unif, TPC-H-skew, TPC-H-skew corr.,
STATS-CEB, JOB-light, TPC-DS.

## Controls

- **Reference (`ref`)** (rerun): the shipped recipe, rebuilt unchanged and compared estimate by estimate with the recorded runs.
- **Retraining noise** (rerun): the reference rebuilt on seeds 1234, 1 and 2; the noise band every verdict must exceed.

## Join-key state

- **Number of clusters K** (rerun; `K1` `K4` `K16` `K256`): k-means clusters per key, swept over 1, 4, 16, 64 (default), 256.
- **Heavy-key singletons H** (rerun; `H0` `H50` `H2000`): heavy keys given their own cluster, swept over 0, 50, 500 (default), 2000.
- **No key state** (rerun; `K1H0`): one cluster and no heavy keys, which removes key-state conditioning.
- **Table-level selectivity** (`uniform_sel`): the model is kept, every row gets the table-level selectivity.
- **Cluster features** (`feats_key`, `feats_rich`): clustering forced to join keys only, or to the rich feature set, on every table.

## Marginals

- **Atom budget** (rerun; `atoms0` `atoms8` `atoms32`): exact atoms per column, swept over 0, 8, 32, 128 (default).
- **No atoms with a fair baseline** (rerun; `atoms0_cc`): atoms removed, an equality predicate read as a unit interval.
- **Quantile knots J** (rerun; `knots8` `knots16` `knots32` `knots128`): swept over 8, 16, 32, 64 (default), 128.
- **Uniform knots** (rerun; `knots_uniform`): the 64 knots at evenly spaced quantile levels instead of tail-dense ones.
- **Shrinkage constant** (`kappa0` `kappa50` `kappa500`): swept over 0, 5, 50, 500. Retired: shrinkage was removed from
  the code in `518e3b2`, so these arms run only at `d46b823`.
- **Residual fix** (`resfix`): diagnostic patch for the small-residual edge case of `flocore/marginals.py`.

## Dependence model

- **No copula** (`copula_off`): gated pairs read as independent given the cluster.
- **No dependence** (`dep_off`): as no copula, and the Gaussian copula of the small global tables set to identity.
- **Gaussian copula** (`gauss`): a per-cluster Gaussian copula fitted to the same training rows replaces the flow.
- **Cluster-free flow** (`pooled`): the velocity net is not conditioned on the cluster.
- **Gate threshold** (`gate010` ... `gate080`): which pairs get a copula, swept over 0.1, 0.2 (default), 0.3, 0.4, 0.6, 0.8.

## Flow internals

- **Euler steps n** (rerun; `steps1` `steps2` `steps4` `steps16` `steps32`): read-time integration steps, 1 to 32, default 8.
- **Read-out grid** (rerun; `ns16` `ns64` `N64` `N256`): hat nodes n_s (16, 32 default, 64) and inversion knots N (64, 128 default, 256).
- **Bernstein degree m** (rerun; `m4` `m8` `m16` `m32`): swept over 4, 8, 16, 24 (default), 32.
- **OT chunk size S** (rerun; `S1` `S2` `S32`): minibatch size of the optimal-transport pairing, 1, 2, 8 (default), 32.
- **Training steps** (rerun; `steps5k` `steps10k` `steps20k` `steps80k`): 5k, 10k, 20k, 40k (default), 80k.
- **Net width** (rerun; `width64` `width128` `width512`): 64, 128, 256 (default), 512.
- **Copula-level fit** (rerun for the flow arms): the arms scored against the rows themselves (L1 to the empirical copula, box q-error).

## Interactions and robustness

- **Stored key fraction** (rerun; `ks50` `ks25` `ks10`): the share of join-key rows the join engine keeps, 0.1, 0.25, 0.5, 1 (default).
  This is the join engine's key sampling (`flocore/sample.py`): the learned model is untouched, only the stored key rows are
  sampled and reweighted.
- **2 x 2 x 2 factorial** (`K1+copula_off` `H0+copula_off` `K1H0+copula_off`): clusters, heavy keys and copula in all eight combinations.
- **Core arms at key sample 0.5**: the component ablations repeated with half the keys stored.
- **Seed check of winners**: `K256`, `H2000`, `feats_rich` rebuilt on seeds 1 and 2.
- **Cyclic workloads**: every benched arm also runs the cyclic queries (small n, reported separately).
- **Cost**: build time, latency p50 and p99, setup time, checkpoint size and resident key memory for every arm.

## Not covered by either study

The drift dial, the retrain-free refresh, the join engine's exactness, the conditional path of the flow (EXP-063), plan quality.
