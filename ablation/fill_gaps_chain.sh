#!/usr/bin/env bash
# 2026-11-22: fill every gap of the sweep set on all datasets, then copula fits, tables and figures. Detached
# (setsid nohup) so it survives a lost connection; every step is resumable (existing outputs are skipped).
# Log: ablation/fill_gaps_driver.log. A line "[chain] ALL DONE" marks the end.
cd /datadrive500/FloCoRE-v2
export ABL_RUNS=/datadrive500/FloCoRE-v2/ablation/runs_noshrink
A=/datadrive500/FloCoRE-v2/ablation
PY=.venv/bin/python
echo "[chain] $(date '+%F %T') start, HEAD $(git rev-parse --short HEAD), flocore dirty: $(git status --porcelain -- flocore | wc -l) files"
for pass in 1 2; do                                   # pass 2 retries whatever still failed after pass 1's retries
    echo "[chain] $(date '+%F %T') fill_gaps pass $pass"
    $PY ablation/fill_gaps.py --retries 3
done
for pass in 1 2; do                                   # copula-level fit of the new flow checkpoints (skips existing)
    while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
    echo "[chain] $(date '+%F %T') copula fits (stage 6) pass $pass"
    $PY ablation/run_all.py --set sweeps --stages 6
done
echo "[chain] $(date '+%F %T') tables (analyze.py)"
ABL_RESULTS=$A/results_noshrink ABL_RECORDED=runs_noshrink ABL_COST_RUNS=$A/runs_noshrink_cost $PY ablation/analyze.py \
    || echo "[chain] analyze.py FAILED (exit $?)"
echo "[chain] $(date '+%F %T') figures"
$PY ablation/fig_single.py --data $A/results_noshrink/ablation.json --out $A/figures_noshrink_all || echo "[chain] fig_single FAILED"
for s in atom_budget knots knot_levels euler_steps readout_grid bernstein ot_chunk train_steps net_width key_fraction; do
    $PY ablation/plots/$s.py || echo "[chain] plots/$s.py FAILED"
done
echo "[chain] $(date '+%F %T') ALL DONE"
