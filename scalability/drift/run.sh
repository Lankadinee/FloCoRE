#!/usr/bin/env bash
# Data drift on IMDB (the four DriftBench variants: cardinality, outliers, scale, skew; 766 JOB-light queries each,
# truths of the drifted data). One base model built on the undrifted IMDB, then per scenario:
#   stale  the base checkpoint, unchanged, benched on the drifted workload
#   refit  a fresh build on the drifted data (the quality reference and the cost of a full retrain)
# The retrain-free refresh arm is scalability/drift/refresh.sh (just drift-refresh).
#   scalability/drift/run.sh <out root> [data root=/datadrive500/FloCoRE/runs56/data] [scenarios="cardinality outliers scale skew"]
# KEYSAMPLE is read from the environment and applied to every build. Existing checkpoints / bench files are never overwritten.
# -> <out>/base/{models,bench,logs}  <out>/<scenario>/stale/bench  <out>/<scenario>/refit/{models,bench,logs}  <out>/SUMMARY.md
set -euo pipefail
cd "$(dirname "$0")/../.."
OUTROOT=${1:?out root}; DATA=${2:-/datadrive500/FloCoRE/runs56/data}; SCEN=${3:-"cardinality outliers scale skew"}
KS=${KEYSAMPLE:-}; SEED=${SEED:-1234}; STEPS=${STEPS:-8}; PY=.venv/bin/python
CK="$OUTROOT/base/models/imdb_s${SEED}.pt"
if [ -f "$CK" ]; then echo "[drift] base model exists, kept"; else OUT="$OUTROOT/base" KEYSAMPLE="$KS" just all imdb; fi
for s in $SCEN; do
  d="$DATA/$s"; [ -f "$d/workloads.sql" ] || { echo "[FAILED] $s: no $d/workloads.sql"; continue; }
  st="$OUTROOT/$s/stale"; mkdir -p "$st/bench" "$st/logs"
  if [ -f "$st/bench/imdb_s${SEED}__job_light.json" ]; then echo "[drift] $s stale exists, kept"; else
    echo "[drift] $s stale  $(date -u +%FT%TZ)"
    $PY -m flocore.cli bench --dataset imdb --ckpt "$CK" --workload job_light --flow-steps "$STEPS" --data-dir "$d" \
        --out "$st/bench/imdb_s${SEED}__job_light" > "$st/logs/bench.log" 2>&1 || echo "[FAILED] $s stale"
  fi
  rf="$OUTROOT/$s/refit"
  if [ -f "$rf/models/imdb_s${SEED}.pt" ]; then echo "[drift] $s refit exists, kept"; else
    echo "[drift] $s refit  $(date -u +%FT%TZ)"
    OUT="$rf" DATA_DIR="$d" KEYSAMPLE="$KS" just all imdb || echo "[FAILED] $s refit"
  fi
done
$PY scalability/drift/summary.py --out "$OUTROOT" --scenarios "$SCEN" --seed "$SEED"
