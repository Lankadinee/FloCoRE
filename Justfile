# FloCoRE v2: train and benchmark one dataset, then report q-error / training time / inference time / model size.
#
#   just train tpch_skew            build the model (flow copula, 8-step decode, build-calibrated drift dial)
#   just bench tpch_skew            run every standard workload of the dataset against that model
#   just report tpch_skew           print the metrics table from the run artifacts
#   just all tpch_skew              the three above in order
#   just chain [out]                join depth and fan-out with everything else fixed (scalability/chain_controlled): build the
#                                   synthetic chain, bench A (depth only) and B2 (gated pair) on it and on the TPC-DS star
#                                   (existing checkpoint), 3 passes, analyse -> <out>/results/REPORT.md
#   just sweep [out]                every dataset one after another (train, standard workloads, cyclic) into a
#                                   fresh output root (default runs_auto), one report file per dataset + all.md
#   just stats-static [out]         STATS on the ALECE static layout, into its own output root
#   just report-file [dataset]      write the report (with commit, config and build summary) to OUT/reports/
#   just nested [out]               composite-key width, nesting depth and key cardinality (scalability/nested_keys, EXP-069
#                                   design): build + bench + oracle check on the ten figure cells, tables, figure
#   just fig-keys [out] [labels]    redraw the paper figure fig:scalekeys (2 x 3: p95, latency, build time + model size)
#                                   from <out>/results/cells.csv; labels = structure | isolates | short (legend wording)
#   just fig-keys-paper [out] [labels]   same, and copy it to $PAPER/figures/scale_keys.pdf
#   just size [out]                 table size: TPC-H uniform SF 1 / 3 / 10 / 30 (scalability/large_tables, EXP-072 design):
#                                   build + GPU and CPU benches per scale factor, tables, figure (hours)
#   just fig-size [out]             redraw the paper figure fig:scalesize (1 x 4: q-error, latency, build time, memory + size)
#   just fig-size-paper [out]       same, and copy it to $PAPER/figures/scale_size.pdf
#   just ablation [tag]             the ablation sweeps (ablation/ABLATIONS.md): run, tables, one figure per ablation, into
#                                   ablation/{runs,results,figures}_<tag> (default tag noshrink); about 10.5 h, resumable
#   just ablation-run [tag] [stages]    the runs only        just ablation-plan [tag]      what is left to run
#   just ablation-report [tag]      tables + every figure from the run artifacts (idle machine: timings are results)
#   just ablation-figs [tag]        redraw every figure      just ablation-list            the ablations by name
#   just ablation-one <name> [tag]  one ablation: its runs (what is missing), tables, its figure
#   just experiments [out] [stages] every experiment above in one command, one after another, into one run root
#                                   (<out>/<stage>/, <out>/status.tsv); about 6.5 h. Stages and rules: see the recipe
#
# Datasets: tpch_unif  tpch_skew  stats  imdb  tpcds       (just datasets)
# Knobs (environment variables):
#   OUT=runs_just   output root (models/, bench/, logs/)       SEED=1234   build seed
#   STEPS=8         Euler steps of the flow decode
#   DATA_DIR=...    override the dataset's data directory (stats static layout: /datadrive500/JCE/ALECE/data/STATS/data,
#                   then `just bench stats static`)
#   KEYSAMPLE=      "" (every row's join keys in the checkpoint) or e.g. 0.5 / cap=300000: sample the stored keys at build
#                   (flocore.sample; half the rows of every fact-table cluster, dimensions whole; IMDB: half the domain keys)
# Every number in the report is read from the files the run wrote (bench JSON, build timing, checkpoint size); nothing is typed in.

set shell := ["bash", "-euo", "pipefail", "-c"]

PY      := ".venv/bin/python"
OUT     := env_var_or_default("OUT", "runs_just")
SEED    := env_var_or_default("SEED", "1234")
STEPS   := env_var_or_default("STEPS", "8")
DATA_DIR := env_var_or_default("DATA_DIR", "")
KEYSAMPLE := env_var_or_default("KEYSAMPLE", "")
PAPER   := env_var_or_default("PAPER", "/datadrive500/Join-Cardinality-Estimation-SIGMOD")

# list recipes
default:
    @just --list --unsorted

# list datasets and their standard workloads
datasets:
    @echo "tpch_unif : tree_only"
    @echo "tpch_skew : template corrpair"
    @echo "stats     : ins_heavy   (static: DATA_DIR=/datadrive500/JCE/ALECE/data/STATS/data just train stats && just bench stats static)"
    @echo "imdb      : job_light"
    @echo "tpcds     : evaluated"

# train: build the per-table models of one dataset (wall-clock training time is recorded next to the checkpoint)
train dataset:
    @mkdir -p {{OUT}}/models {{OUT}}/logs
    @echo "[train] {{dataset}} seed={{SEED}} -> {{OUT}}/models/{{dataset}}_s{{SEED}}.pt  $(date -u +%FT%TZ)"
    @t0=$(date +%s.%N); \
    {{PY}} -m flocore.cli build --dataset {{dataset}} --out {{OUT}}/models --seeds {{SEED}} \
        {{ if DATA_DIR != "" { "--data-dir " + DATA_DIR } else { "" } }} \
        {{ if KEYSAMPLE != "" { "--key-sample " + KEYSAMPLE } else { "" } }} 2>&1 | tee {{OUT}}/logs/build_{{dataset}}_s{{SEED}}.log; \
    t1=$(date +%s.%N); \
    printf '{"dataset": "%s", "copula": "flow", "seed": %s, "train_wall_s": %.1f, "started": "%s"}\n' \
        {{dataset}} {{SEED}} "$(echo "$t1 - $t0" | bc)" "$(date -u -d @${t0%.*} +%FT%TZ)" \
        > {{OUT}}/models/{{dataset}}_s{{SEED}}.train.json
    @echo "[train] done: $(cat {{OUT}}/models/{{dataset}}_s{{SEED}}.train.json)"

# bench: run one workload (default: all standard workloads of the dataset) against the trained model
bench dataset workload="":
    @mkdir -p {{OUT}}/bench {{OUT}}/logs
    @test -f {{OUT}}/models/{{dataset}}_s{{SEED}}.pt || { echo "no model {{OUT}}/models/{{dataset}}_s{{SEED}}.pt: run 'just train {{dataset}}' first"; exit 1; }
    @wls="{{workload}}"; \
    if [ -z "$wls" ]; then case {{dataset}} in \
        tpch_unif) wls="tree_only";; tpch_skew) wls="template corrpair";; stats) wls="ins_heavy";; imdb) wls="job_light";; tpcds) wls="evaluated";; \
        *) echo "unknown dataset {{dataset}}"; exit 1;; esac; fi; \
    for w in $wls; do \
        echo "[bench] {{dataset}} $w  flow_steps={{STEPS}}  $(date -u +%FT%TZ)"; \
        {{PY}} -m flocore.cli bench --dataset {{dataset}} --ckpt {{OUT}}/models/{{dataset}}_s{{SEED}}.pt --workload $w \
            --flow-steps {{STEPS}} {{ if DATA_DIR != "" { "--data-dir " + DATA_DIR } else { "" } }} \
            --out {{OUT}}/bench/{{dataset}}_s{{SEED}}__$w 2>&1 | tee {{OUT}}/logs/bench_{{dataset}}_s{{SEED}}__$w.log | tail -1 >/dev/null; \
    done
    @just --justfile {{justfile()}} report {{dataset}}

# bench-cyclic: the dataset's cyclic-join workload (3 passes, per-query median latency); not for imdb
bench-cyclic dataset:
    @mkdir -p {{OUT}}/bench {{OUT}}/logs
    @{{PY}} -m flocore.cli bench --dataset {{dataset}} --ckpt {{OUT}}/models/{{dataset}}_s{{SEED}}.pt --cyclic --reps 3 \
        --flow-steps {{STEPS}} {{ if DATA_DIR != "" { "--data-dir " + DATA_DIR } else { "" } }} \
        --out {{OUT}}/bench/{{dataset}}_s{{SEED}}__cyclic 2>&1 | tee {{OUT}}/logs/bench_{{dataset}}_s{{SEED}}__cyclic.log >/dev/null
    @just --justfile {{justfile()}} report {{dataset}}

# report: q-error p50/p90/p95/p99/max, training time, inference time, model size from the run artifacts
report dataset="":
    @{{PY}} scripts/just_report.py --out {{OUT}} {{ if dataset != "" { "--dataset " + dataset } else { "" } }}

# all: train, bench every standard workload, report
all dataset: (train dataset) (bench dataset)

# report-file: the report of one dataset (default: every dataset under OUT) written to OUT/reports/<dataset|all>.md,
# headed by the commit, the clustering config and the per-table build summary (K, pairs, auto-gate decisions)
report-file dataset="":
    @mkdir -p {{OUT}}/reports
    @f={{OUT}}/reports/{{ if dataset != "" { dataset } else { "all" } }}.md; \
    { echo "# FloCoRE v2 results: {{ if dataset != "" { dataset } else { "all datasets" } }}"; echo; \
      echo "- written: $(date -u +%FT%TZ)"; \
      echo "- commit: $(git rev-parse --short HEAD)$(git diff --quiet -- flocore scripts Justfile || echo ' (uncommitted changes)')"; \
      echo "- out: {{OUT}}; seed: {{SEED}}; flow steps: {{STEPS}}; key sample: {{ if KEYSAMPLE != "" { KEYSAMPLE } else { "none (full keys)" } }}"; \
      echo "- cluster feats: $({{PY}} -c "from flocore import config as c; print(c.CLUSTER_FEATS or 'preset', '| rich gate thresh', c.RICH_GATE_THRESH, '| heavy keys', c.HEAVY_KEYS, '| K', c.K)")"; \
      echo "- gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo none)"; echo; \
      {{PY}} scripts/just_report.py --out {{OUT}} {{ if dataset != "" { "--dataset " + dataset } else { "" } }}; echo; \
      echo "## Build summary (from the build logs)"; echo; echo '```'; \
      grep -h '^\[build\]\|cluster gate\|gate:' {{OUT}}/logs/build_{{ if dataset != "" { dataset } else { "*" } }}_s{{SEED}}.log 2>/dev/null || echo "no build log"; \
      echo '```'; \
    } > "$f"; echo "[report] $f"

# sweep: every dataset one after another: train, every standard workload, the cyclic workload (not imdb), then
# its report file; finally the combined report. A fresh output root keeps earlier runs intact (runs_just = the
# 2026-11-08 preset run). A failing dataset is reported and the sweep moves on.
sweep out="runs_auto":
    @test ! -e {{out}}/models || { echo "[sweep] {{out}}/models exists: recorded results are never overwritten, pass a fresh out"; exit 1; }
    @mkdir -p {{out}}/reports
    @echo "[sweep] -> {{out}}  $(date -u +%FT%TZ)"
    @for d in tpch_unif tpch_skew stats imdb tpcds; do \
        OUT={{out}} KEYSAMPLE={{KEYSAMPLE}} just --justfile {{justfile()}} all $d || echo "[FAILED] $d"; \
        if [ "$d" != imdb ]; then OUT={{out}} just --justfile {{justfile()}} bench-cyclic $d || echo "[FAILED] $d cyclic"; fi; \
        OUT={{out}} just --justfile {{justfile()}} report-file $d || echo "[FAILED] $d report"; \
    done
    @OUT={{out}} just --justfile {{justfile()}} report-file || echo "[FAILED] combined report"
    @echo "[sweep] done  $(date -u +%FT%TZ)"

# stats-static: STATS on the ALECE static layout (full tables, `static` workload). Its own output root, since
# the checkpoint name is the same as the ins_heavy one. No cyclic bench: those truths belong to ins_heavy.
stats-static out="runs_auto_stats_static":
    @DATA_DIR=/datadrive500/JCE/ALECE/data/STATS/data OUT={{out}} just --justfile {{justfile()}} train stats
    @DATA_DIR=/datadrive500/JCE/ALECE/data/STATS/data OUT={{out}} just --justfile {{justfile()}} bench stats static
    @OUT={{out}} just --justfile {{justfile()}} report-file stats

# tests: the unit tests
test:
    {{PY}} -m pytest -q tests

# remove one dataset's artifacts under OUT
clean dataset:
    rm -f {{OUT}}/models/{{dataset}}_s{{SEED}}.pt {{OUT}}/models/{{dataset}}_s{{SEED}}.train.json {{OUT}}/bench/{{dataset}}_s{{SEED}}__* {{OUT}}/logs/*{{dataset}}_s{{SEED}}*

# chain: join depth and fan-out with everything else fixed (EXP-067/068 design; clustering detected per table). Two lines per
# family: A (no added predicate) and B2 (gated pair copula). Fresh out root. Synthetic only: WITH_TPCDS=0 just chain <out>.
# Key sampling: KEYSAMPLE=0.5 just chain <out> <sampled TPC-DS checkpoint> (the synthetic build samples its fact table t1; the
# TPC-DS star is benched on the checkpoint given, so pass one built with the same KEYSAMPLE).
chain out="runs_depth_fanout" tpcds_ckpt="runs_auto2/models/tpcds_s1234.pt":
    @KEYSAMPLE={{KEYSAMPLE}} scalability/chain_controlled/run.sh {{out}} {{tpcds_ckpt}}
    @{{PY}} scalability/chain_controlled/analyze.py --out {{out}}
    @echo "[chain] report: {{out}}/results/REPORT.md  figure: {{out}}/results/figures/chain_controlled_paper.png"


# streams: STATS-CEB live update streams (ALECE insert-heavy and update-heavy). Per stream one model built on the
#   stream's after_train state and frozen, benched on the stream's test sub-queries (truths at each query's stream
#   position); -> <out>/ins_heavy, <out>/upd_heavy (models, bench, logs, reports).
# Key sampling: KEYSAMPLE=0.5 just streams <fresh out>.
streams out="runs_streams" root="/datadrive500/JCE/ALECE/data/STATS/workload":
    @for w in ins_heavy upd_heavy; do \
        if [ -f {{out}}/$w/models/stats_s{{SEED}}.pt ]; then echo "[streams] $w exists, kept"; continue; fi; \
        DATA_DIR={{root}}/$w/after_train OUT={{out}}/$w just --justfile {{justfile()}} train stats && \
        DATA_DIR={{root}}/$w/after_train OUT={{out}}/$w just --justfile {{justfile()}} bench stats $w && \
        DATA_DIR={{root}}/$w/after_train OUT={{out}}/$w just --justfile {{justfile()}} report-file stats || echo "[FAILED] $w"; \
    done

# drift: IMDB data drift (cardinality, outliers, scale, skew variants; 766 JOB-light queries each with drifted truths).
#   One base model on the undrifted IMDB; per scenario the stale base model and a refit on the drifted data
#   (scalability/drift/run.sh; -> <out>/SUMMARY.md). The retrain-free arm is `just drift-refresh`.
# Key sampling: KEYSAMPLE=0.5 just drift <fresh out>.
drift out="runs_drift" data="/datadrive500/FloCoRE/runs56/data" scenarios="cardinality outliers scale skew":
    @KEYSAMPLE={{KEYSAMPLE}} SEED={{SEED}} STEPS={{STEPS}} scalability/drift/run.sh {{out}} {{data}} "{{scenarios}}"

# drift-refresh: the retrain-free arm of the drift experiment. The base model is refreshed on each drifted variant without
#   training (flocore refresh: keys, counts, marginals recounted; clusters and flow nets frozen), key-sampled, benched
#   (scalability/drift/refresh.sh; -> <out>/SUMMARY.md with the wall clock and its steps). The refresh starts from a
#   full-key base model, built once into <out>/base_full; KEYSAMPLE applies to the refreshed models only.
# Key sampling: KEYSAMPLE=0.5 just drift-refresh <out>. Same <out> as `just drift` puts all three arms in one SUMMARY.md.
drift-refresh out="runs_drift_refresh" data="/datadrive500/FloCoRE/runs56/data" scenarios="cardinality outliers scale skew":
    @KEYSAMPLE={{KEYSAMPLE}} SEED={{SEED}} STEPS={{STEPS}} scalability/drift/refresh.sh {{out}} {{data}} "{{scenarios}}"

# fig-drift: the drift / streams box figure. Copies the FloCoRE values of a drift-refresh run (stale + refresh arms;
#   arm=refit reads a `just drift` run instead) and of a streams run into graphs/data/drift_stats_box.json (baselines
#   untouched), then draws graphs/figures/drift_stats_box.pdf. streams="" leaves panel (b) as it is.
fig-drift drift="runs_drift_refresh" streams="" arm="refresh":
    @{{PY}} graphs/drift_stats_box_extract.py --drift {{drift}} --arm {{arm}} --seed {{SEED}} {{ if streams != "" { "--streams " + streams } else { "" } }}
    @{{PY}} graphs/drift_stats_box_fig.py

# composite-key width / nesting depth / key cardinality on the v2 recipe (EXP-069 design): ten cells, then tables + figure
# Key sampling: KEYSAMPLE=0.5 just nested <fresh out> (every cell's build samples its fact table).
nested out="runs_nested_keys":
    @{{PY}} scalability/nested_keys/run_cells.py --out {{out}} {{ if KEYSAMPLE != "" { "--key-sample " + KEYSAMPLE } else { "" } }}
    @{{PY}} scalability/nested_keys/analyze.py --out {{out}}
    @{{PY}} scalability/nested_keys/fig_keys.py --out {{out}}
    @echo "[nested] tables: {{out}}/results/TABLES.md  figure: {{out}}/results/figures/scale_keys.pdf"

# redraw fig:scalekeys from a run's cells.csv (labels: structure | isolates | short)
fig-keys out="runs_nested_keys" labels="structure":
    @{{PY}} scalability/nested_keys/fig_keys.py --out {{out}} --labels {{labels}}

# redraw fig:scalekeys and copy it into the paper repo ($PAPER/figures/scale_keys.pdf; the LaTeX caption must then read (a)-(c) / (d)-(f))
fig-keys-paper out="runs_nested_keys" labels="structure":
    @{{PY}} scalability/nested_keys/fig_keys.py --out {{out}} --labels {{labels}} --paper {{PAPER}}

# table size: TPC-H uniform scale-factor sweep on the v2 recipe (EXP-072 design): four arms, then tables + figure.
# stream > 0 runs the GPU-engine bench with tree queries streamed in row chunks of that size (bounded per-query
# memory; e.g. `just size runs_table_size_stream 16000000`), 0 = whole table per query (the engine's default)
# sweep = the full-key `just size` run whose checkpoints are sampled (its models/ and results/bench/)
# Key sampling (bounded-memory checkpoints): sampled join-key rows vs the full-key engine on the sweep arms
keysample out="runs_key_sampling" only="sf3 sf10" sweep="out=runs_table_size_arrow":
    {{PY}} scalability/key_sampling/run_sampling.py --out {{out}} --only {{only}} --models "{{sweep}}/models" --sweep-bench "{{sweep}}/results/bench"
    {{PY}} scalability/key_sampling/analyze.py --out {{out}}

# Key sampling: KEYSAMPLE=0.5 just size <fresh out> (every arm's build samples lineitem).
size out="runs_table_size" stream="0":
    @{{PY}} scalability/large_tables/run_sweep.py --out {{out}} --stream-rows {{stream}} {{ if KEYSAMPLE != "" { "--key-sample " + KEYSAMPLE } else { "" } }}
    @{{PY}} scalability/large_tables/analyze.py --out {{out}}
    @{{PY}} scalability/large_tables/fig_size.py --out {{out}}
    @echo "[size] tables: {{out}}/results/TABLES.md  figure: {{out}}/results/figures/scale_size.pdf"

# redraw fig:scalesize from a run's size.json
fig-size out="runs_table_size":
    @{{PY}} scalability/large_tables/fig_size.py --out {{out}}

# redraw fig:scalesize and copy it into the paper repo ($PAPER/figures/scale_size.pdf)
fig-size-paper out="runs_table_size":
    @{{PY}} scalability/large_tables/fig_size.py --out {{out}} --paper {{PAPER}}

# ---------------------------------------------------------------------------------------------------------------------
# Ablation sweeps (ablation/README.md, ablation/ABLATIONS.md). One job at a time on the GPU: build time and latency are
# results. Every recipe takes a tag: runs in ablation/runs_<tag>/ (git-ignored), tables in ablation/results_<tag>/,
# figures in ablation/figures_<tag>/. A job whose output exists is skipped, so every recipe is safe to repeat; nothing
# is overwritten, a new tag is a new run. Stages: 1 reference (3 seeds) + leave-one-out builds + read-time arms,
# 2 sweeps on four datasets, 3 flow internals where the copula is exercised, 4 TPC-DS sweep points, 6 copula-level fit.
ABL := justfile_directory() / "ablation"

# the ablations by name, with the arms each one runs
ablation-list:
    @{{PY}} -c "import sys; sys.path.insert(0, '{{ABL}}'); import arms; [print(f'{n:13s} {f[\"title\"]:52s} ' + ' '.join(arms.fig_arms(n)[1:])) for n, f in arms.FIGS.items()]"

# what is left to run for a tag (no job is started)
ablation-plan tag="noshrink" stages="1 2 3 6 4 6":
    @ABL_RUNS="{{ABL}}/runs_{{tag}}" {{PY}} ablation/run_all.py --set sweeps --stages {{stages}} --dry-run

# the runs of every ablation of the "sweeps" set (about 10.5 h on one L40S; resumable)
ablation-run tag="noshrink" stages="1 2 3 6 4 6":
    ABL_RUNS="{{ABL}}/runs_{{tag}}" {{PY}} ablation/run_all.py --set sweeps --stages {{stages}}

# tables (results_<tag>/TABLES.md, cells.csv, ablation.json) and every figure, from the run artifacts.
# recorded = the standard run of the same code that the reference must reproduce bitwise (TABLES.md, section 9)
ablation-report tag="noshrink" recorded="runs_noshrink":
    ABL_RUNS="{{ABL}}/runs_{{tag}}" ABL_RESULTS="{{ABL}}/results_{{tag}}" ABL_RECORDED="{{recorded}}" \
        ABL_COST_RUNS="$([ -d {{ABL}}/runs_{{tag}}_cost ] && echo {{ABL}}/runs_{{tag}}_cost || true)" {{PY}} ablation/analyze.py
    @just --justfile {{justfile()}} ablation-figs {{tag}}

# redraw the figures of a tag: one per ablation (abl_<name>.pdf) and the combined ones of the first study
ablation-figs tag="noshrink":
    {{PY}} ablation/fig_single.py --data "{{ABL}}/results_{{tag}}/ablation.json" --out "{{ABL}}/figures_{{tag}}"
    {{PY}} ablation/fig_ablation.py --data "{{ABL}}/results_{{tag}}/ablation.json" --out "{{ABL}}/figures_{{tag}}" --only components sensitivity cost copula

# one ablation by name (just ablation-list): run what it still needs, refresh the tables, draw its figure
ablation-one name tag="noshrink" recorded="runs_noshrink":
    ABL_RUNS="{{ABL}}/runs_{{tag}}" {{PY}} ablation/run_all.py --fig {{name}} --stages 1 2 3 6 4 6
    ABL_RUNS="{{ABL}}/runs_{{tag}}" ABL_RESULTS="{{ABL}}/results_{{tag}}" ABL_RECORDED="{{recorded}}" {{PY}} ablation/analyze.py
    {{PY}} ablation/fig_single.py --data "{{ABL}}/results_{{tag}}/ablation.json" --out "{{ABL}}/figures_{{tag}}" --only {{name}}

# every ablation: runs, tables, figures
ablation tag="noshrink" recorded="runs_noshrink": (ablation-run tag) (ablation-report tag recorded)

# experiments: every experiment of this file in one command. The stages run one after another on the one GPU (build
# time and latency are results, so nothing runs in parallel), each into its own folder of one run root:
#
#   stage          what                                                             recipe            recorded run
#   standard       five datasets, standard + cyclic workloads, full keys            sweep             runs_auto2
#   standard_ks    the same with key sample 0.5                                     sweep             runs_keysample_2
#   stats_static   STATS on the ALECE static layout, full keys                      stats-static      -
#   streams        STATS-CEB insert- / update-heavy streams, key sample 0.5         streams           runs_streams_k
#   drift_refresh  IMDB drift: stale + retrain-free refresh, key sample 0.5         drift-refresh     runs_drift_adapt_k
#   drift_refit    IMDB drift: stale + refit, key sample 0.5                        drift             runs_drift_ks
#   chain          join depth / fan-out, key sample 0.5 (TPC-DS: standard_ks model) chain             runs_depth_fanout_ks
#   nested         composite keys, the ten figure cells, key sample 0.5             nested            runs_nested_keys_ks
#   nested_pair    two-table builds of those cells and k1e6c, key sample 0.5        run_cells.py      runs_nested_keys_pair_ks
#   size           TPC-H SF 1 / 3 / 10 / 30, key sample 0.5                         size              runs_table_size_ks
#   size_full      the same with full keys                                          size              out=runs_table_size_arrow
#   keysample      post-hoc key sampling of size_full's SF 3 / SF 10 models         keysample         runs_key_sampling
#
#   just experiments runs_all                      everything (about 6.5 h; size + size_full + keysample are about 4 h of it)
#   just experiments runs_all "standard chain"     some stages (always run in the order of the table)
#
# Rules:
#   - Seed 1234 and 8 flow steps throughout (the scalability runners are fixed at both); SEED / STEPS / KEYSAMPLE /
#     DATA_DIR in the environment are refused.
#   - Uncommitted code changes are refused, so that the recorded commit describes the run. ALLOW_DIRTY=1 runs anyway
#     and stores the diff. Each invocation writes <out>/provenance/<UTC time>/ (commit, config.py, uv.lock, hardware).
#   - A stage is `ok` only if its command exited 0, its log has no [FAILED] line and every file it must produce is
#     there. One line per attempt is appended to <out>/status.tsv; logs are <out>/logs/<stage>.<UTC time>.log.
#   - A failed stage does not stop the later ones; a stage whose input is missing (chain, keysample) is `skipped`.
#     The recipe exits 1 unless every requested stage is ok.
#   - Run it again with the same <out> to continue: ok stages are kept. An unfinished stage resumes in place when its
#     runner supports that (nested, nested_pair, size, size_full, keysample); otherwise its folder is moved to
#     <out>/_incomplete/ and the stage starts again. Nothing is deleted or overwritten. A new <out> is a new run.
[doc('every experiment in one command: sequential on the one GPU, one run root, resumable (about 6.5 h)')]
experiments out="runs_all" stages="all":
    #!/usr/bin/env bash
    set -uo pipefail
    R="{{out}}"; KS=0.5; PY="{{PY}}"; J="just --justfile {{justfile()}}"
    ALL="standard standard_ks stats_static streams drift_refresh drift_refit chain nested nested_pair size size_full keysample"
    RESUME=" nested nested_pair size size_full keysample "        # runners that skip what is finished and overwrite nothing
    WANT="{{stages}}"; [ "$WANT" = all ] && WANT="$ALL"
    for s in $WANT; do [[ " $ALL " == *" $s "* ]] || { echo "[experiments] unknown stage '$s'. Stages: $ALL"; exit 2; }; done
    if [ "${SEED:-1234}" != 1234 ] || [ "${STEPS:-8}" != 8 ] || [ -n "${KEYSAMPLE:-}${DATA_DIR:-}" ]; then
        echo "[experiments] SEED / STEPS / KEYSAMPLE / DATA_DIR are fixed by this recipe (seed 1234, 8 steps, key sample per stage): unset them"; exit 2
    fi
    unset OUT SEED STEPS KEYSAMPLE DATA_DIR
    STAMP=$(date -u +%Y%m%dT%H%M%SZ)
    $PY scripts/provenance.py --out "$R/provenance/$STAMP" --stages "$WANT" --key-sample $KS || exit $?
    mkdir -p "$R/logs"
    [ -f "$R/status.tsv" ] || printf 'finished\tstage\tstatus\tseconds\tcommit\tgpu_other_at_start\tnote\n' > "$R/status.tsv"
    COMMIT=$(git rev-parse --short HEAD)$([ -f "$R/provenance/$STAMP/CHANGE.diff" ] && echo +dirty)

    cmd() { case $1 in                                            # the command of each stage
        standard)      KEYSAMPLE=    $J sweep "$R/standard";;
        standard_ks)   KEYSAMPLE=$KS $J sweep "$R/standard_ks";;
        stats_static)  KEYSAMPLE=    $J stats-static "$R/stats_static";;
        streams)       KEYSAMPLE=$KS $J streams "$R/streams";;
        drift_refresh) KEYSAMPLE=$KS $J drift-refresh "$R/drift_refresh";;
        drift_refit)   KEYSAMPLE=$KS $J drift "$R/drift_refit";;
        chain)         KEYSAMPLE=$KS $J chain "$R/chain" "$R/standard_ks/models/tpcds_s1234.pt";;
        nested)        KEYSAMPLE=$KS $J nested "$R/nested";;
        nested_pair)   $PY scalability/nested_keys/run_cells.py --out "$R/nested_pair" --pair-only --key-sample $KS \
                           --only w1 w2 w3 w4 w6 w8 k1e3 k1e4 k1e6 k1e6c k1e7;;
        size)          KEYSAMPLE=$KS $J size "$R/size";;
        size_full)     KEYSAMPLE=    $J size "$R/size_full";;
        keysample)     $J keysample "$R/keysample" "sf3 sf10" "$R/size_full";;
    esac; }
    jl=bench/imdb_s1234__job_light.json; scen="cardinality outliers scale skew"
    need() { case $1 in                                           # files a finished stage has written, under <out>/<stage>/
        standard|standard_ks) echo reports/all.md
                       for w in tpch_unif_s1234__tree_only tpch_unif_s1234__cyclic tpch_skew_s1234__template tpch_skew_s1234__corrpair \
                                tpch_skew_s1234__cyclic stats_s1234__ins_heavy stats_s1234__cyclic imdb_s1234__job_light \
                                tpcds_s1234__evaluated tpcds_s1234__cyclic; do echo bench/$w.json; done;;
        stats_static)  echo bench/stats_s1234__static.json reports/stats.md;;
        streams)       echo ins_heavy/bench/stats_s1234__ins_heavy.json upd_heavy/bench/stats_s1234__upd_heavy.json;;
        drift_refresh) echo SUMMARY.md; for x in $scen; do echo $x/stale/$jl $x/refresh/$jl; done;;
        drift_refit)   echo SUMMARY.md; for x in $scen; do echo $x/stale/$jl $x/refit/$jl; done;;
        chain)         echo results/REPORT.md bench/synth_s1234__chain_A.json bench/synth_s1234__chain_B2.json \
                            bench/tpcds_s1234__star_A.json bench/tpcds_s1234__star_B2.json;;
        nested)        echo results/cells.csv results/TABLES.md;;
        nested_pair)   echo results/cells.csv;;
        size|size_full) echo results/sweep.csv results/TABLES.md;;
        keysample)     echo results/arms.csv results/TABLES.md;;
    esac; }
    dep() { case $1 in                                            # files of an earlier stage this one reads, under <out>/
        chain)         echo standard_ks/models/tpcds_s1234.pt;;
        keysample)     for a in sf3 sf10; do echo size_full/models/$a/tpch_unif_s1234.pt size_full/results/bench/${a}__tree.npz; done;;
    esac; }
    last() { awk -F'\t' -v s="$1" '$2 == s { st = $3 } END { print st }' "$R/status.tsv"; }
    record() { printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" "$3" "$COMMIT" "$4" "$5" >> "$R/status.tsv"; }

    echo "[experiments] out=$R  commit $COMMIT  stages: $WANT  $(date -u +%FT%TZ)"
    for s in $ALL; do
        [[ " $WANT " == *" $s "* ]] || continue
        if [ "$(last $s)" = ok ]; then echo "[experiments] $s: ok in an earlier invocation, kept"; continue; fi
        miss=""; for f in $(dep $s); do [ -s "$R/$f" ] || miss="$miss $f"; done
        if [ -n "$miss" ]; then echo "[experiments] $s: skipped, needs$miss"; record $s skipped 0 - "needs$miss"; continue; fi
        note=""
        if [ -e "$R/$s" ] && [[ "$RESUME" != *" $s "* ]]; then
            mkdir -p "$R/_incomplete"; mv "$R/$s" "$R/_incomplete/$s.$STAMP"
            note="unfinished earlier attempt moved to _incomplete/$s.$STAMP"; echo "[experiments] $s: $note"
        fi
        g=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | tr '\n' ';'); t0=$(date +%s)
        echo "[experiments] $s: start $(date -u +%FT%TZ)  other GPU compute processes: ${g:-none}"
        cmd $s 2>&1 | tee "$R/logs/$s.$STAMP.log"; rc=${PIPESTATUS[0]}
        err=""; [ $rc -eq 0 ] || err="exit code $rc"
        n=$(grep -c '\[FAILED\]' "$R/logs/$s.$STAMP.log"); [ "$n" = 0 ] || err="$err; $n [FAILED] line(s) in the log"
        for f in $(need $s); do [ -s "$R/$s/$f" ] || err="$err; missing $f"; done
        err=${err#; }; st=ok; [ -z "$err" ] || st=failed
        msg="$err"; [ -z "$note" ] || msg="${msg:+$msg; }$note"
        record $s $st $(( $(date +%s) - t0 )) "${g:-none}" "$msg"
        echo "[experiments] $s: $st after $(( $(date +%s) - t0 )) s${err:+ ($err)}  log: $R/logs/$s.$STAMP.log"
    done

    echo; echo "[experiments] finished $(date -u +%FT%TZ). Last status of each requested stage (all attempts: $R/status.tsv):"
    bad=0
    for s in $ALL; do
        [[ " $WANT " == *" $s "* ]] || continue
        [ "$(last $s)" = ok ] || bad=1
        awk -F'\t' -v s="$s" '$2 == s { r = sprintf("  %-14s %-8s %6d s  %s", $2, $3, $4, $7) } END { print r }' "$R/status.tsv"
    done
    exit $bad
