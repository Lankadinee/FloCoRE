#!/usr/bin/env bash
# A post-hoc arm next to run_build.sh's: `flocore sample-keys` on <out>/full's checkpoints (bitwise what a build with the
# same spec would store, no retraining), then the standard and cyclic benches through the Justfile recipes.
#   scalability/key_sampling/run_posthoc_arm.sh <out root> <arm name> <sample-keys args...>   e.g.  uniform_0.5_m50 --frac 0.5 --min-rows 50
set -euo pipefail
cd "$(dirname "$0")/../.."
OUTROOT=${1:?out root}; ARM=${2:?arm}; shift 2
for d in tpch_unif tpch_skew imdb tpcds; do
  src="$OUTROOT/full/models/${d}_s1234.pt"; dst="$OUTROOT/$ARM/models/${d}_s1234.pt"
  [ -f "$src" ] || { echo "[posthoc] no $src, skipped"; continue; }
  [ -f "$dst" ] && { echo "[posthoc] $dst exists, skipped"; continue; }
  mkdir -p "$OUTROOT/$ARM/models" "$OUTROOT/$ARM/logs"
  echo "[posthoc] $d $ARM  $(date -u +%FT%TZ)"
  .venv/bin/python -m flocore.cli sample-keys --dataset "$d" --ckpt "$src" --out "$dst" "$@" 2>&1 | tee "$OUTROOT/$ARM/logs/sample_${d}.log" | grep -E "sample" || true
  OUT="$OUTROOT/$ARM" just bench "$d" || echo "[FAILED] $d bench"
  if [ "$d" != imdb ]; then OUT="$OUTROOT/$ARM" just bench-cyclic "$d" || echo "[FAILED] $d cyclic"; fi
done
echo "[posthoc] done  $(date -u +%FT%TZ)"
