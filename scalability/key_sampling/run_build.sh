#!/usr/bin/env bash
# Key sampling at build: for each dataset, a fresh full-key build (baseline, same code and hardware) and a build with
# --key-sample SPEC, each benched on its standard workloads and the cyclic workload (not imdb) through the Justfile
# recipes (train wall clock -> .train.json, bench JSON/npz, report-file per dataset). Strictly sequential, idle GPU.
#   scalability/key_sampling/run_build.sh <out root> [spec=0.5] [datasets="tpch_unif tpch_skew imdb tpcds"]
# -> <out>/full/{models,bench,logs,reports}  <out>/<arm>/...   (arm = uniform_<spec>, '=' dropped: uniform_0.5, uniform_cap300000)
# then: python scalability/key_sampling/compare_build.py --out <out> --arm <arm>
set -euo pipefail
cd "$(dirname "$0")/../.."
OUTROOT=${1:?out root}; SPEC=${2:-0.5}; DATASETS=${3:-"tpch_unif tpch_skew imdb tpcds"}
ARM="uniform_$(echo "$SPEC" | tr -d '=')"
for d in $DATASETS; do
  for arm in full "$ARM"; do
    out="$OUTROOT/$arm"; ks=""; [ "$arm" != full ] && ks="$SPEC"
    if [ -f "$out/models/${d}_s1234.pt" ]; then echo "[run_build] $out $d exists, skipped (recorded results are never overwritten)"; continue; fi
    echo "[run_build] $d $arm  $(date -u +%FT%TZ)"
    OUT="$out" KEYSAMPLE="$ks" just all "$d" || { echo "[FAILED] $d $arm"; continue; }
    if [ "$d" != imdb ]; then OUT="$out" KEYSAMPLE="$ks" just bench-cyclic "$d" || echo "[FAILED] $d $arm cyclic"; fi
    OUT="$out" KEYSAMPLE="$ks" just report-file "$d" || echo "[FAILED] $d $arm report"
  done
done
echo "[run_build] done  $(date -u +%FT%TZ)"
