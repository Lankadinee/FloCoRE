#!/usr/bin/env bash
# Start the cost re-measurement once the relaunched sweep run (pid $1) has exited and no GPU compute process is left.
cd /datadrive500/FloCoRE-v2
while kill -0 "$1" 2>/dev/null; do sleep 20; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "[chain] $(date '+%T') GPU busy, waiting"; sleep 60; done
echo "[chain] $(date '+%F %T') GPU idle, starting rerun_cost.py"
exec .venv/bin/python ablation/rerun_cost.py --src ablation/runs_noshrink --dst ablation/runs_noshrink_cost \
    --window "2026-11-21 02:58:14" "2026-11-21 08:08:10" --window "2026-11-21 00:45:00" "2026-11-21 00:48:30"
