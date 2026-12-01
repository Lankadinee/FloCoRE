#!/usr/bin/env bash
# Data drift on IMDB, retrain-free arm, on one base model. Per scenario (766 JOB-light queries, drifted truths):
#   stale    the base model, key-sampled, unchanged, benched on the drifted workload
#   refresh  the base model refreshed on the drifted data without training (flocore refresh: keys, counts and
#            marginals recounted; clusters and flow nets frozen), then key-sampled as a build would be
#   scalability/drift/refresh.sh <out root> [data root=/datadrive500/FloCoRE/runs56/data] [scenarios="cardinality outliers scale skew"]
# The refresh needs a FULL-key base checkpoint (a sampled one has lost half of the key -> cluster index), so
# <out>/base_full is built without KEYSAMPLE; KEYSAMPLE (environment) is applied to each refreshed model.
# Existing checkpoints / bench files are never overwritten.
# -> <out>/base_full/{models,logs}  <out>/base_sampled/  <out>/<scenario>/{stale,refresh}/...  <out>/SUMMARY.md
set -euo pipefail
cd "$(dirname "$0")/../.."
OUTROOT=${1:?out root}; DATA=${2:-/datadrive500/FloCoRE/runs56/data}; SCEN=${3:-"cardinality outliers scale skew"}
KS=${KEYSAMPLE:-}; SEED=${SEED:-1234}; STEPS=${STEPS:-8}; PY=.venv/bin/python
CK="$OUTROOT/base_full/models/imdb_s${SEED}.pt"
if [ -f "$CK" ]; then echo "[drift] full-key base model exists, kept"; else OUT="$OUTROOT/base_full" KEYSAMPLE= SEED="$SEED" just train imdb; fi
SK="$CK"                                                # the stale model: the base as it would be served
if [ -n "$KS" ]; then
  SK="$OUTROOT/base_sampled/imdb_s${SEED}.pt"; mkdir -p "$OUTROOT/base_sampled"
  if [ -f "$SK" ]; then echo "[drift] sampled base model exists, kept"; else
    case "$KS" in cap=*) arg="--cap ${KS#cap=}";; *) arg="--frac $KS";; esac
    $PY -m flocore.cli sample-keys --dataset imdb --ckpt "$CK" --out "$SK" $arg > "$OUTROOT/base_sampled/sample.log" 2>&1
  fi
fi
for s in $SCEN; do
  d="$DATA/$s"; [ -f "$d/workloads.sql" ] || { echo "[FAILED] $s: no $d/workloads.sql"; continue; }
  st="$OUTROOT/$s/stale"; mkdir -p "$st/bench" "$st/logs"
  if [ -f "$st/bench/imdb_s${SEED}__job_light.json" ]; then echo "[drift] $s stale exists, kept"; else
    echo "[drift] $s stale  $(date -u +%FT%TZ)"
    $PY -m flocore.cli bench --dataset imdb --ckpt "$SK" --workload job_light --flow-steps "$STEPS" --data-dir "$d" \
        --out "$st/bench/imdb_s${SEED}__job_light" > "$st/logs/bench.log" 2>&1 || echo "[FAILED] $s stale"
  fi
  rf="$OUTROOT/$s/refresh"; mkdir -p "$rf/models" "$rf/logs"
  if [ -f "$rf/models/imdb_s${SEED}.pt" ]; then echo "[drift] $s refresh exists, kept"; else
    echo "[drift] $s refresh  $(date -u +%FT%TZ)"
    t0=$(date +%s.%N)
    $PY -m flocore.cli refresh --dataset imdb --ckpt "$CK" --data-dir "$d" --out "$rf/models/imdb_s${SEED}.pt" \
        ${KS:+--key-sample "$KS"} > "$rf/logs/refresh.log" 2>&1 || { echo "[FAILED] $s refresh"; continue; }
    t1=$(date +%s.%N)                                   # wall clock of the whole command, python start-up included (as train_wall_s)
    printf '{"dataset": "imdb", "seed": %s, "refresh_wall_s": %.1f, "started": "%s"}\n' "$SEED" "$(echo "$t1 - $t0" | bc)" \
        "$(date -u -d @${t0%.*} +%FT%TZ)" > "$rf/models/imdb_s${SEED}.wall.json"
    tail -1 "$rf/logs/refresh.log"
  fi
  if [ -f "$rf/bench/imdb_s${SEED}__job_light.json" ]; then echo "[drift] $s refresh bench exists, kept"; else
    OUT="$rf" DATA_DIR="$d" SEED="$SEED" STEPS="$STEPS" just bench imdb > "$rf/logs/bench.out" 2>&1 || echo "[FAILED] $s refresh bench"
  fi
done
$PY scalability/drift/summary.py --out "$OUTROOT" --scenarios "$SCEN" --seed "$SEED"
