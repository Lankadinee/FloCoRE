#!/usr/bin/env bash
# Build every dataset from raw data (seed 1234; SEEDS="1234 1 2" for more) and benchmark every workload.
#   scripts/run_all.sh [out_dir] [all|build|bench]      (default: runs/ all)
set -u
cd "$(dirname "$0")/.."
OUT=${1:-runs}; PHASE=${2:-all}; SEEDS=${SEEDS:-1234}; PY=.venv/bin/python; mkdir -p "$OUT/models" "$OUT/bench" "$OUT/logs"
declare -A WLS=([tpch_unif]="tree_only" [tpch_skew]="template corrpair" [stats]="ins_heavy" [tpcds]="evaluated" [imdb]="job_light")
for ds in tpch_unif tpch_skew stats imdb tpcds; do
  last=${SEEDS##* }
  if [ "$PHASE" != bench ] && [ ! -f "$OUT/models/${ds}_s$last.pt" ]; then
    echo "[build] $ds $(date -u +%T)"; t0=$(date +%s.%N)
    $PY -m flocore.cli build --dataset $ds --out "$OUT/models" --seeds "${SEEDS// /,}" > "$OUT/logs/build_$ds.log" 2>&1 || echo "[FAILED] build $ds"
    echo "[build-wall] $ds $(echo "$(date +%s.%N) - $t0" | bc) s"
  fi
  [ "$PHASE" = build ] && continue
  for s in $SEEDS; do
    for w in ${WLS[$ds]}; do
      $PY -m flocore.cli bench --dataset $ds --ckpt "$OUT/models/${ds}_s$s.pt" --workload $w \
        --out "$OUT/bench/${ds}_s${s}__$w" > "$OUT/logs/bench_${ds}_s${s}__$w.log" 2>&1 || echo "[FAILED] bench $ds $s $w"
    done
    if [ "$ds" != imdb ]; then
      $PY -m flocore.cli bench --dataset $ds --ckpt "$OUT/models/${ds}_s$s.pt" --cyclic --reps 3 \
        --out "$OUT/bench/${ds}_s${s}__cyclic" > "$OUT/logs/bench_${ds}_s${s}__cyclic.log" 2>&1 || echo "[FAILED] bench $ds $s cyclic"
    fi
  done
  echo "[done] $ds $(date -u +%T)"
done
# CPU fallback latency on a subset (first 100 queries, seed 1234)
[ "$PHASE" = build ] && { echo "BUILD_DONE $(date -u +%T)"; exit 0; }
for ds in tpch_unif imdb; do
  w=$([ $ds = imdb ] && echo job_light || echo tree_only)
  $PY -m flocore.cli bench --dataset $ds --ckpt "$OUT/models/${ds}_s1234.pt" --workload $w --limit 100 --device cpu \
    --out "$OUT/bench/${ds}_s1234__${w}__cpu100" > "$OUT/logs/bench_${ds}_cpu.log" 2>&1 || echo "[FAILED] cpu $ds"
done
echo "RUN_ALL_DONE $(date -u +%T)"
