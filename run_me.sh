#!/bin/bash
# run_me.sh: run this after every fix. It never deletes results.
#
#   bash run_me.sh                       # scifact msmarco nq fever msmarco-v2-25m msmarco-v2-50m
#                                        # msmarco-v2 (dbpedia-entity only if named), bins + pacmann + tree, SIMULATED low-RAM runs (SIMULATE=1
#                                        # NORAM=1, what run_sim_noram.sh submits); the default since 2026-11-10
#   REAL=1 bash run_me.sh                # real runs (hints, server timings): hundreds of GB and hours each. Also the
#                                        # REAL Tiptoe protocol and Coeus with its opt2 server time (stages tiptoe coeus,
#                                        # BASELINES_REAL=1; never on msmarco-v2*). One-off first: sbatch build_baselines.slurm
#   bash run_me.sh nq fever              # only these datasets
#   DRY_RUN=1 bash run_me.sh             # show what it would submit, change nothing
#   STAGES="bins tree" bash run_me.sh    # only some methods
#   BATCH_MODES=max bash run_me.sh       # override BatchPIR mode (default: drop only; max / bound still supported)
#   BATCH_MODE_DATASETS="scifact nq" bash run_me.sh   # limit drop/bound to some datasets (default: all)
#   LEAN_GRID=1 bash run_me.sh           # per-dataset pruned grids (default LEAN_GRID=union: one grid for all)
#   LEAN_GRID=0 bash run_me.sh           # full legacy sweep
#
# Union grid (LEAN_GRID=union, default since 2026-12-16): the same grid on every dataset, the union of the per-dataset
# lean values (bins: run_bins_*.slurm LEAN_GRID=union, no text/maxterms, skips cells with client storage >
# EMBED_DB_MB, scifact keeps its own vec0 sweep as an extra; tree: SWEEP=union, lowmrr fill on msmarco-v2 too;
# pacmann: PACMANN_GRID=g6). Every lean config is in it, so lean results are reused.
# Per-dataset lean grid (LEAN_GRID=1, 2026-12-15): drops parameter values that never appear on any Pareto frontier
# or Fixed-MRR/Recall/Storage/Fraction pick on that dataset (tree: SWEEP=lean; pacmann: PACMANN_GRID=g5).
# LEAN_GRID=0 for the full legacy sweep.
#
# BatchPIR modes (BATCH_MODES, pianopir/constant_work.go; slurm_common.sh PIR_BATCH_MODE): default is drop only
# (folders end in _drop, matching PACMANN's constant-work partial batch retrieval; old max runs stay untouched with
# no suffix). bound / max can still be run explicitly via BATCH_MODES="max" or BATCH_MODES="drop bound".
#
# What it does, in order:
#   1. git pull --ff-only (NO_PULL=1 skips it); if this script changed, it restarts itself
#   2. makes the *.sh / *.slurm scripts executable again (a checkout from a filesystem without exec bits drops them;
#      that is what made every tree run exit with 126)
#   3. rebuilds ./pir_app when it is missing, older than the Go code, or can't find its libraries (libngt.so.2 ...),
#      or REBUILD=1. It builds to pir_app.new and renames it, so running jobs keep their binary. Unlike build.sh it
#      deletes nothing (build.sh wipes ../results/bins_* and ../results/pacmann_*).
#   3b. deletes dead low-RAM run folders in temp_storage/ (their job is no longer running; noram_cleanup.sh)
#   4. resubmits every config that has no metadata.json and that no pending/running job covers ("crashed" and
#      "not started" in check_runs.sh), through datasets/run_all.sh, with fresh memory/time estimates: runs that
#      OOMed or hit the time limit are re-estimated bigger (resource_usage.tsv). Queued jobs are left alone.
#   4b. deletes caches nothing will use again (clean_caches.sh): a tree shape's Cuckoo tables once all its configs
#      have results, PACMANN graph files of configs not queued
#   5. moves check_runs.sh's "since" to now, so failures from before this fix stop being listed
#   6. prints a short check_runs.sh summary (section 3)
# Everything it prints is also saved in logs/run_me/<timestamp>.log.

# switch_pir_app <binary>: point ./pir_app at it without deleting the binary running jobs use. A plain-file pir_app
# (from before this, or from build.sh) is renamed into bin/ first: a rename keeps the file, a delete would not.
switch_pir_app() {
    mkdir -p bin
    if [[ -e pir_app && ! -L pir_app ]]; then mv pir_app "bin/pir_app.old_$(date +%Y%m%d_%H%M%S)" || return 1; fi
    rm -f pir_app.link_tmp
    ln -s "$1" pir_app.link_tmp && mv -T pir_app.link_tmp pir_app
}

main() {
    set -uo pipefail
    # Simulated low-RAM unless REAL=1: a plain run_me.sh once queued 1,400 real jobs by accident (2026-11-10)
    if [[ "${REAL:-0}" == 1 ]]; then
        export SIMULATE=0 NORAM="${NORAM:-0}" BASELINES_REAL=1
    else
        export SIMULATE=1 NORAM="${NORAM:-1}"
    fi
    # Union grid by default (LEAN_GRID=1: per-dataset lean grids, LEAN_GRID=0: the full legacy sweep). Any explicit
    # caller override of BINS_VECS, MAXTERMS_DATASETS, SWEEP or PACMANN_GRID still wins.
    export LEAN_GRID="${LEAN_GRID:-union}"
    if [[ "$LEAN_GRID" == 1 || "$LEAN_GRID" == union ]]; then
        export BINS_VECS="${BINS_VECS:-true false}"
        export MAXTERMS_DATASETS="${MAXTERMS_DATASETS-}"
        if [[ "$LEAN_GRID" == union ]]; then
            export SWEEP="${SWEEP:-union}" PACMANN_GRID="${PACMANN_GRID:-g6}"
        else
            export SWEEP="${SWEEP:-lean}" PACMANN_GRID="${PACMANN_GRID:-g5}"
        fi
    fi
    local self; self=$(readlink -f "$0")
    cd "$(dirname "$self")"

    # ---- 1. update (before the log starts, so a restart doesn't log twice)
    if [[ -z "${NO_PULL:-}" && -z "${DRY_RUN:-}" ]]; then
        local before f
        before=$(git hash-object "$self")
        echo "== git pull"
        # pir_app is built here, not taken from git; and files whose only change is the exec bit would block the pull
        if git ls-files --error-unmatch pir_app >/dev/null 2>&1; then git checkout -q -- pir_app; fi
        for f in $(git diff --name-only); do
            git -c core.fileMode=false diff --quiet -- "$f" && git checkout -q -- "$f"
        done
        git pull --ff-only || { echo "git pull failed (local changes? see git status). Fix it, or NO_PULL=1 bash run_me.sh"; exit 1; }
        if [[ "$before" != "$(git hash-object "$self")" ]]; then
            echo "run_me.sh changed, restarting it"
            NO_PULL=1 exec bash "$self" "$@"
        fi
    fi

    local ts; ts=$(date +%Y%m%d_%H%M%S)
    mkdir -p logs/run_me logs/check
    exec > >(tee -a "logs/run_me/$ts.log") 2>&1
    local started; started=$(date +%FT%T)
    local datasets="${*:-scifact msmarco nq fever msmarco-v2-25m msmarco-v2-50m msmarco-v2}"
    local stages="${STAGES:-bins pacmann tree}"
    local modes="${BATCH_MODES:-drop}"
    export BATCH_MODES="$modes"   # clean_caches.sh (here and at the end of every tree job) keeps tables until all are done
    [[ "${REAL:-0}" == 1 && -z "${STAGES:-}" ]] && stages+=" tiptoe coeus"   # real Tiptoe / Coeus (timed) with the real runs
    local mode="REAL runs (REAL=1)"
    [[ "$SIMULATE" == 1 ]] && mode="simulated$([[ "$NORAM" == 1 ]] && echo ", low-RAM (-noram)") (REAL=1 for real runs)"
    local grid_desc="full legacy (LEAN_GRID=0)"
    [[ "$LEAN_GRID" == 1 ]] && grid_desc="lean per-dataset (SWEEP=$SWEEP, PACMANN_GRID=$PACMANN_GRID, BINS_VECS='$BINS_VECS'; LEAN_GRID=0 for full)"
    [[ "$LEAN_GRID" == union ]] && grid_desc="union, same on every dataset (SWEEP=$SWEEP, PACMANN_GRID=$PACMANN_GRID, BINS_VECS='$BINS_VECS'; LEAN_GRID=1 per-dataset, 0 full)"
    echo "run_me.sh $started  datasets: $datasets  stages: $stages${DRY_RUN:+  (DRY_RUN: nothing is submitted)}"
    echo "   mode: $mode, BatchPIR modes: $modes"
    echo "   grid: $grid_desc"
    git log -1 --format='   code: %h %ci %s'

    # ---- 2. exec bits
    chmod u+x ./*.sh ./*.slurm datasets/*.sh datasets/*.slurm 2>/dev/null || true

    # ---- 3. pir_app
    echo "== pir_app"
    local why=""
    if [[ -n "${REBUILD:-}" ]]; then why="REBUILD=1"
    elif [[ ! -x ./pir_app ]]; then why="missing"
    elif ldd ./pir_app 2>/dev/null | grep -q 'not found'; then
        why="can't find $(ldd ./pir_app | awk '/not found/ {print $1}' | paste -sd' ')"
    elif [[ -n "$(find . -path ./third_party -prune -o \( -name '*.go' -o -name go.mod -o -name go.sum \) -newer ./pir_app -print -quit)" ]]; then
        why="older than the Go code"
    fi
    if [[ -z "$why" ]]; then
        echo "   up to date"
    elif [[ -n "${DRY_RUN:-}" ]]; then
        echo "   would rebuild ($why)"
    else
        echo "   rebuilding ($why)"
        # go_env.sh exits when it finds no Go, so build in a subshell.
        # /scratch is NFS: replacing pir_app (mv over it) deletes the old file on the server, and running jobs on other
        # nodes then die with SIGBUS (exit 135) when they page in more of it. So every build gets its own file in
        # bin/ and pir_app is a symlink switched atomically (rename); old binaries stay until you delete them.
        local newbin="bin/pir_app.$(date +%Y%m%d_%H%M%S)"
        mkdir -p bin
        if ( source ./go_env.sh && go build -o "$newbin" ./main.go ) && switch_pir_app "$newbin"; then
            if ldd ./pir_app | grep 'not found'; then
                echo "   pir_app still can't find the libraries above: run setup_pacmann.sh (builds them into ~/opt), then run_me.sh again"
                exit 1
            fi
            echo "   built: $(ls -l --time-style=+%F_%T pir_app | awk '{print $6}')"
        else
            rm -f "$newbin"
            echo "   build FAILED, nothing submitted"; exit 1
        fi
    fi

    # ---- 3b. dead -noram storage: run folders in temp_storage whose job is gone (killed runs can't delete their own;
    #      14 TB of them on 2026-11-10). The quota is per user, so this runs before anything new is queued.
    echo "== temp_storage (low-RAM run folders)"
    source ./noram_cleanup.sh
    noram_sweep_dead ${DRY_RUN:+dry}

    # ---- 4. resubmit
    # queued configs, worked out once and shared with run_all.sh and check_runs.sh
    source ./slurm_common.sh
    export QUEUED_FILE="logs/run_me/${ts}_queued.tsv"
    queued_dirs > "$QUEUED_FILE"
    echo "== resubmitting (jobs in the queue now cover $(grep -vc '^?' "$QUEUED_FILE") configs; those are skipped)"
    local bm mode_ds
    mode_datasets() {   # mode_datasets <mode> -> the datasets it runs on (all by default; BATCH_MODE_DATASETS filters non-max)
        local d out="" allow="${BATCH_MODE_DATASETS:-all}"
        for d in $datasets; do
            [[ $1 == max || "$allow" == all || " $allow " == *" $d "* ]] && out+="$d "
        done
        echo "$out"
    }
    for bm in $modes; do
        mode_ds=$(mode_datasets "$bm")
        echo "== BatchPIR mode $bm$([[ $bm == max ]] || echo " (folders end in _$bm)"): ${mode_ds:-no dataset}"
        [[ -n "$mode_ds" ]] || continue
        PIR_BATCH_MODE="$bm" STAGES="$stages" bash datasets/run_all.sh $mode_ds 2>&1 | grep -vE '^Queued\. Watch'
    done

    # ---- 4b. caches nothing will use again: tree Cuckoo shapes whose every config has results, PACMANN graph files
    #      of configs not queued (pir_app never reads them back). After the resubmit, so the new jobs count as users.
    echo "== caches (clean_caches.sh)"
    # FORCE=0: a FORCE=1 meant for run_all.sh (re-plan finished configs) must not turn this into a full wipe
    if [[ -n "${DRY_RUN:-}" ]]; then FORCE=0 bash clean_caches.sh; else FORCE=0 DO_IT=1 bash clean_caches.sh; fi

    # ---- 5. since
    if [[ -z "${DRY_RUN:-}" ]]; then
        echo "$started" > logs/check/since
        echo "== check_runs.sh now lists failures after $started only (logs/check/since)"
    fi

    # ---- 6. summary
    for bm in $modes; do
        mode_ds=$(mode_datasets "$bm")
        [[ -n "$mode_ds" ]] || continue
        echo
        echo "---- BatchPIR mode $bm: $mode_ds"
        env -u QUEUED_FILE PIR_BATCH_MODE="$bm" METHODS="$stages" bash check_runs.sh $mode_ds 2>/dev/null | awk '/^==== 3\./ { p = 1 } /^==== 4\./ { p = 0 } p'
    done
    echo
    echo "Saved to logs/run_me/$ts.log. Later: bash check_runs.sh"
}

# main is called on the last line, so bash has read the whole file before git pull can change it
main "$@"
