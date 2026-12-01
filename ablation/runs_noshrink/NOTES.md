# Run notes: sweeps on the shrinkage-free code

- 2026-11-21 00:42:59 (local): `just ablation-run noshrink` started, commit ed2b4fe (branch no-shrinkage, flocore clean),
  NVIDIA L40S, stages 1 2 3 6 4 6, arm set `sweeps` (ablation/arms.py, copy in config_embedded/). Driver log:
  ablation/runs_noshrink_driver.log; job log: JOBS.tsv.
- 00:45: first reference bench (STATS-CEB) checked against the recorded standard run of the same code,
  /datadrive500/FloCoRE-v2/runs_noshrink: 2603 / 2603 and 36 / 36 (cyclic) estimates bitwise equal; also bitwise equal
  to the first study's `kappa0` arm.
- 00:45 to 00:48: while the benches `steps1` ... `steps16` on stats were running, figure scripts were test-drawn from
  the first study's results (single process, seconds each) and analyze.py was smoke-tested once on the 8 finished
  cells (nice 19, a few seconds). Latency of those four benches may carry that; estimates cannot (deterministic).
- 01:30: HEAD moved from ed2b4fe to 9d3dc3a during the run (the user asked for a commit of the Justfile and
  ablation/). The commit touches Justfile, .gitignore and ablation/ only; `git diff ed2b4fe 9d3dc3a -- flocore
  pyproject.toml uv.lock` is empty. Jobs after this time record 9d3dc3a in their JSON, PROVENANCE.json keeps ed2b4fe;
  the model code is the same.
- 2026-11-21 02:58 to 08:08 (local): `just experiments runs_all` (repo root) ran on the same GPU while this run was in
  stages 2-6. Seven builds crashed with SIGSEGV (exit -11), the known failure of two GPU jobs at once: K4 on tpch_skew,
  tpch_unif, imdb; K256 on stats; H50 on imdb; S2 on tpch_skew; S32 on stats. Their benches were skipped (no
  checkpoint). Of the jobs that finished in that window, benches took median x1.13 (p90 x1.72, max x2.73) and copula
  fits x1.16 of their first-study time, against x0.99 to x1.00 outside it: the latency, build time and setup of the
  242 jobs overlapping the window are not usable as cost numbers. Estimates are deterministic, so accuracy is not
  affected.
- 2026-11-21 19:15: GPU idle (no compute process); `just ablation-run noshrink` relaunched to run the seven failed
  builds and their benches (everything else exists and is skipped).
- 2026-11-21 19:25: cost re-measurement queued (user request): ablation/rerun_cost.py re-runs, into
  ablation/runs_noshrink_cost/, the 73 builds and 95 benches whose interval overlapped 02:58:14-08:08:10 (the clash)
  or 00:45:00-00:48:30 (my test draws). It starts when the relaunch above exits and the GPU is idle
  (runs_noshrink_cost_chain.sh, log runs_noshrink_cost_driver.log). analyze.py with ABL_COST_RUNS takes latency,
  setup and build time from there and asserts bitwise-equal estimates; `just ablation-report` sets it when the folder exists.
- 2026-11-22 00:45: gap filling (user request, after the sweep results and figures were read; the user is away and asked
  for an autonomous run with retries). Deviations from the pre-declared design, recorded here:
  1. Flow settings (Bernstein m, OT chunk S, training steps, net width) also on TPC-H-unif, JOB-light and TPC-DS. The
     design ran them only where >= 10 % of a workload's queries read a copula pair (arms.FLOW_MIN_ACTIVE: STATS,
     TPC-H-skew) and on TPC-DS only at arms.STAGE4_TPCDS (m = 8, S = 1, 10k steps). TPC-H-unif (2 %) and JOB-light (4 %)
     are below the rule: their points show the flow settings where the flow is barely read.
  2. K = 4 on TPC-DS (not in STAGE4_TPCDS).
  3. New arms ks05, ks02, ks01 (5 %, 2 %, 1 % of fact-table join-key rows stored), all five datasets: where the accuracy
     trade-off of key sampling sets in. Prompted by ks10's TPC-DS max q-error 6672 (vs 5.08 with all keys). One key
     sample per fraction, as for ks10..ks50.
  Driver: ablation/fill_gaps.py (95 jobs planned: 40 builds, 55 benches; one job at a time; waits for an idle GPU before
  every job; up to 3 attempts per job, two passes; any other GPU process seen during a job is recorded in FILL.tsv, so
  its timing can be discounted). Then copula fits (run_all.py stage 6), analyze.py -> results_noshrink/, fig_single.py
  -> figures_noshrink_all/, plots/*.py -> figures_noshrink/. Chain: ablation/fill_gaps_chain.sh, detached with setsid
  nohup, log ablation/fill_gaps_driver.log. Code: HEAD as logged by the chain; flocore/ unchanged since ed2b4fe.
- 2026-11-22 11:25: key fractions below 1 % (user request, after the key-fraction figure was read). Arms ks005, ks001
  (0.5 %, 0.1 %; default floor of 1000 rows per sampled cluster, expected to store what ks01 stores) and the series
  ks{10,01,005,001,0001,00001}_r1 (10 % ... 0.001 %, floor lowered to 1 row via KEY_SAMPLE_MIN_ROWS = 1, so the
  nominal fraction is the stored fraction; arms.SETS["keyfloor"]). 40 read-time benches on the existing seed-1234
  models, one key sample each (KEY_SAMPLE_SEED 0). Driver: fill_gaps.py --sets sweeps keyfloor, detached, log
  ablation/keyfloor_driver.log.
