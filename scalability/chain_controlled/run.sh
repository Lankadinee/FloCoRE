#!/usr/bin/env bash
# Join depth and fan-out with everything else fixed (EXP-067/068 design) on the v2 recipe. Two lines per family:
# A = no predicate on the added tables, B2 = two predicates per added table on a gated attribute pair (copula evaluated).
# Synthetic chain (cell *_pair: within-table pair v2, v3): trained here, then benched; TPC-DS star: benched on an
# existing v2 checkpoint (the snowflake family is generated but not run: TPCDS_SHAPES="star snowflake"). 3 passes, per-query median latency. VARIANTS / WITH_TPCDS / BUILD_SET widen or narrow it.
# Run on an idle GPU: no latency run may share it with training.
#
#   scalability/chain_controlled/run.sh [OUT=runs_chain] [TPCDS_CKPT=runs_auto2/models/tpcds_s1234.pt]
#   WITH_TPCDS=0 scalability/chain_controlled/run.sh runs_chain_synth               # synthetic chain only
#   VARIANTS="A B C" scalability/chain_controlled/run.sh runs_chain_abc              # other synthetic families
#   BUILD_SET=CLUSTER_FEATS=rich scalability/chain_controlled/run.sh runs_chain_rich   # config override for the synthetic build
#   KEYSAMPLE=0.5 scalability/chain_controlled/run.sh runs_chain_ks runs_keysample_2/models/tpcds_s1234.pt   # sampled keys: the synthetic
#       build samples its fact table (t1) with --key-sample; the TPC-DS half is only as sampled as the checkpoint passed
#
# Writes OUT/models/synth_s1234.pt (+ build log, train.json), OUT/bench/<prefix>.{npz,json,log}; OUT must be fresh.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-runs_chain}; TPCDS_CKPT=${2:-runs_auto2/models/tpcds_s1234.pt}
D=scalability/chain_controlled; CELL=chain_L20_f2e6_d1e5_null0.05_s1234_pair; PY=.venv/bin/python
test ! -e $OUT/models && test ! -e $OUT/bench || { echo "$OUT exists: recorded results are never overwritten, pass a fresh out"; exit 1; }
WITH_TPCDS=${WITH_TPCDS:-1}; BUILD_SET=${BUILD_SET:-}; KEYSAMPLE=${KEYSAMPLE:-}; VARIANTS=${VARIANTS:-A B2}; TPCDS_SHAPES=${TPCDS_SHAPES:-star}
[ "$WITH_TPCDS" = 1 ] && { test -f $TPCDS_CKPT || { echo "no TPC-DS checkpoint $TPCDS_CKPT"; exit 1; }; }
mkdir -p $OUT/models $OUT/bench
echo "[run] out=$OUT variants='$VARIANTS' tpcds_shapes='$TPCDS_SHAPES' (with_tpcds=$WITH_TPCDS) build_set='$BUILD_SET' key_sample='${KEYSAMPLE:-none}' tpcds_ckpt=$TPCDS_CKPT commit=$(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty') $(date -u +%FT%TZ)"
echo "[train] synth $CELL seed=1234 $(date -u +%FT%TZ)"
t0=$(date +%s.%N)
$PY -m flocore.cli build --dataset synth --data-dir $D/data/$CELL --out $OUT/models --seeds 1234 ${BUILD_SET:+--set "$BUILD_SET"} ${KEYSAMPLE:+--key-sample "$KEYSAMPLE"} > $OUT/models/build_synth_s1234.log 2>&1
t1=$(date +%s.%N)
printf '{"dataset": "synth", "cell": "%s", "copula": "flow", "seed": 1234, "build_set": "%s", "key_sample": "%s", "train_wall_s": %.1f, "started": "%s"}\n' \
    $CELL "$BUILD_SET" "$KEYSAMPLE" "$(echo "$t1 - $t0" | bc)" "$(date -u -d @${t0%.*} +%FT%TZ)" > $OUT/models/synth_s1234.train.json
cat $OUT/models/synth_s1234.train.json; ls -la $OUT/models/synth_s1234.pt
for v in $VARIANTS; do
  echo "[bench] synth chain_$v $(date -u +%FT%TZ)"
  $PY -m flocore.cli bench --dataset synth --data-dir $D/data/$CELL --ckpt $OUT/models/synth_s1234.pt --reps 3 \
      --workload $D/queries/${CELL}_chain_$v.sql --out $OUT/bench/synth_s1234__chain_$v > $OUT/bench/synth_s1234__chain_$v.log 2>&1
  tail -n 14 $OUT/bench/synth_s1234__chain_$v.log | grep -E '"(n|p50|p95|p99|max|ms_mean|ms_p50)"' | tr -d '\n '; echo
done
for wl in $([ "$WITH_TPCDS" = 1 ] && for sh in $TPCDS_SHAPES; do for v in $VARIANTS; do echo ${sh}_$v; done; done); do
  echo "[bench] tpcds $wl $(date -u +%FT%TZ)"
  $PY -m flocore.cli bench --dataset tpcds --ckpt $TPCDS_CKPT --reps 3 \
      --workload $D/queries/tpcds_$wl.sql --out $OUT/bench/tpcds_s1234__$wl > $OUT/bench/tpcds_s1234__$wl.log 2>&1
  tail -n 14 $OUT/bench/tpcds_s1234__$wl.log | grep -E '"(n|p50|p95|p99|max|ms_mean|ms_p50)"' | tr -d '\n '; echo
done
echo "[run] done $(date -u +%FT%TZ)"
