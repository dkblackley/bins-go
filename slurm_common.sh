#!/bin/bash
# Shared helpers for the tree and bins run scripts and datasets/run_all.sh: `source slurm_common.sh`.
#
#   * dataset sizes                     dataset_docs <name>
#   * measured usage log                record_usage / load_usage / measured_usage
#   * memory + time estimate per config estimate_resources <method> <dataset> <config> <fallback GB> <fallback min>
#   * bucket rounding                   mem_bucket <GB>, time_bucket <minutes>, slurm_time <minutes>
#
# Every finished run appends one line to $USAGE_FILE (default $RESULTS_DIR/resource_usage.tsv):
#   method  dataset  config  max_rss_gb  elapsed_s  date (YYYY-MM-DDTHH:MM:SS; just the day before 2026-11-10)  [failed:oom|timeout]
# so estimates become measurements as runs come back. Lookup order for a config:
#   1. measured on this dataset             -> peak RSS x MEM_HEADROOM, elapsed x TIME_HEADROOM
#   2. measured on another dataset          -> scaled by (docs ratio)^exp, with the larger headroom
#                                              (the closest measured dataset by size wins)
#   3. neither                              -> the method's model / fallback, passed in by the caller

# Go (pir_app) keeps garbage around until the heap doubles (GOGC=100), so a run whose live data fits can still be
# OOM-killed. A soft limit at 90% of the Slurm allocation makes the GC work harder near it instead (results unchanged).
# Sourced at job start, so queued jobs get it too.
if [[ -n "${SLURM_MEM_PER_NODE:-}" && -z "${GOMEMLIMIT:-}" ]]; then export GOMEMLIMIT="$(( SLURM_MEM_PER_NODE * 9 / 10 ))MiB"; fi

# Simulated PIR (SIMULATE=1, pir_app -simulate): same answers, MRR, bytes, LAN/WAN and client storage as a real run,
# no hints and no XOR, every timing -1 in metadata.json. These runs go to their own results folder (same folder
# names) and their own usage log, so they never mix with or skip the real runs. Until a simulated config has been
# measured, its estimate is the real-run model x SIM_MEM_FACTOR_<METHOD> / SIM_TIME_FACTOR (guesses: the bins hints are
# about as big as the DB, the tree's are small next to its Cuckoo tables, so the tree mostly saves time).
if [[ "${SIMULATE:-0}" == 1 ]]; then
    export RESULTS_DIR="${RESULTS_DIR:-/scratch/${USER:-$(id -un)}/results_simulated}"
fi
# BatchPIR mode (pianopir/constant_work.go, pir_app -pir-batch-mode): PIR_BATCH_MODE=max (default; every run before
# 2026-12-12), drop (PACMANN's partial batch retrieval) or bound (public bound, abort on overflow). drop / bound add
# _drop / _bound to the END of every result folder name (BATCH_SFX: bins, pacmann, tree, treeabl); max keeps the old
# names. run_me.sh runs every mode in BATCH_MODES. The same suffix rule is in queued_dirs (from the job name),
# check_runs.sh, run_pacmann.slurm, prune_results.sh, clean_caches.sh and plotting/load_results.py.
export PIR_BATCH_MODE="${PIR_BATCH_MODE:-max}"
case "$PIR_BATCH_MODE" in
    max|drop|bound) ;;
    *) echo "slurm_common.sh: PIR_BATCH_MODE=$PIR_BATCH_MODE, want max, drop or bound" >&2; exit 1 ;;
esac
BATCH_SFX=""; [[ "$PIR_BATCH_MODE" == max ]] || BATCH_SFX="_$PIR_BATCH_MODE"
# extra pir_app flags: -simulate (SIMULATE=1) and the BatchPIR mode
sim_args() { [[ "${SIMULATE:-0}" == 1 ]] && echo "-simulate"; echo "-pir-batch-mode $PIR_BATCH_MODE"; return 0; }
# tree 1.0 / 1.0 since 2026-11-10: simulated dbpedia tree runs peaked up to 47 GB at a 42 GB (x0.9) estimate, and
# at x0.5 time (30 min) 31 of 184 timed out, while successful ones took up to 27 min. The tree's hints are small, so
# simulating saves little of either.
# treeabl (tree ablation, tree_ablation_grid.sh): its fallback is already the tree's simulated estimate, so 1.0 / 1.0.
declare -A SIM_MEM_BY_METHOD=([bins]="${SIM_MEM_FACTOR_BINS:-0.6}" [tree]="${SIM_MEM_FACTOR_TREE:-1.0}" [treeabl]=1.0)
declare -A SIM_TIME_BY_METHOD=([bins]="${SIM_TIME_FACTOR_BINS:-${SIM_TIME_FACTOR:-0.5}}" [tree]="${SIM_TIME_FACTOR_TREE:-1.0}" [treeabl]=1.0)

# Simulated + low-RAM (SIMULATE=1 NORAM=1, run_sim_noram.sh): no hints, the PIR DB and embeddings on disk, so a run
# needs a few GB and minutes. It gets its own model (bins_sim_noram_model, measured, not the real model x a factor),
# a floor of SIM_MIN_GB / SIM_MIN_MIN, finer buckets near the floor, and only NORAM_CACHE_GB=2 of page-cache room.
sim_noram() { [[ "${SIMULATE:-0}" == 1 && "${NORAM:-0}" == 1 ]]; }
if sim_noram; then
    SIM_MIN_GB="${SIM_MIN_GB:-12}"; SIM_MIN_MIN="${SIM_MIN_MIN:-30}"
    MEM_BUCKETS="${MEM_BUCKETS:-12 $(seq -s' ' 16 4 48) $(seq -s' ' 56 8 96) 100 $(seq -s' ' 150 50 1500)}"
    TIME_BUCKETS="${TIME_BUCKETS:-30 60 90 120 180 240 360 720 1440 2880}"
    NORAM_CACHE_GB="${NORAM_CACHE_GB:-2}"
fi
sim_floor() {   # "GB minutes source" -> the same, raised to SIM_MIN_GB / SIM_MIN_MIN (sim_noram only)
    if sim_noram; then
        awk -v g="$SIM_MIN_GB" -v m="$SIM_MIN_MIN" '{ if ($1 < g) $1 = g; if ($2 < m) $2 = m; print }' <<< "$1"
    else echo "$1"; fi
}

USAGE_FILE="${USAGE_FILE:-${RESULTS_DIR:-/scratch/${USER:-$(id -un)}/results}/resource_usage.tsv}"
MEM_HEADROOM="${MEM_HEADROOM:-1.2}"      # measured on the same dataset
TIME_HEADROOM="${TIME_HEADROOM:-1.5}"
# scaled from another dataset. Checked 2026-11-10 on the 235 bins configs measured on both msmarco and msmarco-v2-25m
# (2.8x the docs): memory ~ docs^0.8 came out at 1.04x actual/scaled (median), 1.15x (p90), 1.38x (max); time ~ docs
# at 0.94x / 1.28x / 1.87x. So 1.25x memory (an OOM is retried at 1.5x) and 1.5x time.
SCALED_HEADROOM="${SCALED_HEADROOM:-1.5}"                 # time (and memory, unless SCALED_MEM_HEADROOM is set)
SCALED_MEM_HEADROOM="${SCALED_MEM_HEADROOM:-1.25}"
# how memory / time grow with corpus size, per method (1 = linear), when scaling UP from a smaller dataset.
# bins refit 2026-11-11 on the simulated -noram runs measured on 25m, 50m and msmarco-v2: time grows ~docs^1.3
# (median; 50m -> v2 1.2-1.4, p90 1.5-1.6), memory ~docs^0.95. The old linear time put the msmarco-v2 runs scaled from
# 50m at 2.8x its time when they needed ~3.9x: 52 of them hit 90/120/240 min limits. Replayed on every config measured
# on two datasets, 1.3 / 0.9 times out 1 msmarco-v2 config instead of 22, for ~7% more memory requested.
declare -A MEM_SCALE_EXP=([tree]=1.0 [bins]=0.9)
declare -A TIME_SCALE_EXP=([tree]=1.0 [bins]=1.3)
# scaling DOWN from a bigger dataset: the lower exponents give the larger (safe) estimate, since a superlinear
# exponent shrinks a big run's numbers faster than the small run really shrinks
declare -A MEM_SCALE_EXP_DOWN=([tree]=1.0 [bins]=0.8)
declare -A TIME_SCALE_EXP_DOWN=([tree]=1.0 [bins]=1.0)

# GB: 5G steps up to 100 (normal partition), then 50G steps up to 1500 (bigmem), so a request is at most 5G / 50G above
# its estimate (it used to round 260G up to 500G)
MEM_BUCKETS="${MEM_BUCKETS:-$(seq -s' ' 5 5 100) $(seq -s' ' 150 50 1500)}"
NORMAL_MAX_GB="${NORMAL_MAX_GB:-100}"
TIME_BUCKETS="${TIME_BUCKETS:-60 120 240 360 720 1440 2880}"  # minutes

#   name:docs:words_per_doc   (words/doc from the BEIR table in datasets/README.md; used by the tree model)
DATASET_SIZES="msmarco:8841823:56 scifact:5183:214 trec-covid:171332:160 nq:2681468:79 dbpedia-entity:4635922:50
fever:5416568:85 hotpotqa:5233329:46 miracl-en:32893221:100 msmarco-v2:138364198:70 msmarco-v2-25m:25000000:70
msmarco-v2-50m:50000000:70 msmarco-v2-100m:100000000:70"

declare -A _DOCS=()
dataset_docs() {   # name -> number of docs (num_docs.txt if it exists, else the table above)
    if [[ -z "${_DOCS[$1]:-}" ]]; then
        local f="${DATASET_DIR:-../../datasets}/$1/num_docs.txt" e n=0
        if [[ -s "$f" ]]; then n=$(<"$f")
        else for e in $DATASET_SIZES; do [[ "${e%%:*}" == "$1" ]] && { e=${e#*:}; n=${e%%:*}; break; }; done; fi
        _DOCS[$1]=$n
    fi
    echo "${_DOCS[$1]}"
}

mem_bucket() {   # GB (float ok) -> smallest bucket >= it, or "over"
    local b
    for b in $MEM_BUCKETS; do
        awk -v x="$1" -v b="$b" 'BEGIN { exit !(x <= b) }' && { echo "$b"; return; }
    done
    echo over
}

time_bucket() {   # minutes -> smallest bucket >= it (the largest bucket caps it)
    local b last
    for b in $TIME_BUCKETS; do
        last=$b
        awk -v x="$1" -v b="$b" 'BEGIN { exit !(x <= b) }' && { echo "$b"; return; }
    done
    echo "$last"
}

slurm_time() { printf '%d-%02d:%02d:00\n' $(( $1 / 1440 )) $(( $1 % 1440 / 60 )) $(( $1 % 60 )); }

partition_for() { (( $1 <= NORMAL_MAX_GB )) && echo normal || echo bigmem; }

# ------------------------------------------------------------------------------------------ usage log

# record_usage <method> <dataset> <config> <file written by measure_run.sh> <elapsed seconds>
record_usage() {
    local method=$1 dataset=$2 config=$3 tfile=$4 secs=$5 kb=""
    [[ -f "$tfile" ]] && kb=$(awk -F': ' '/Maximum resident set size/ {print $2}' "$tfile")
    # a -noram run's peak RSS counts resident mmap'd file pages (it just shows the memory limit); use the heap peak
    # pir_app measured instead
    local anon; anon=$(noram_peak_kb "$(dirname "$tfile")")
    # the tree mmaps its Cuckoo cache and Stage 3 embeddings (2026-11-10): same story, use its heap peak
    [[ -z "$anon" && ( $method == tree || $method == treeabl ) ]] && anon=$(meta_peak_kb "$(dirname "$tfile")" PeakAnonMB)
    [[ -n "$anon" ]] && kb=$anon
    [[ -n "$kb" && "$kb" -gt 0 ]] || { echo "record_usage: no peak RSS in $tfile, not recorded" >&2; return 0; }
    mkdir -p "$(dirname "$USAGE_FILE")"
    local line
    line=$(printf '%s\t%s\t%s\t%.2f\t%d\t%s' "$method" "$dataset" "$config" "$(awk -v k="$kb" 'BEGIN{print k/1048576}')" \
        "$secs" "$(date +%FT%T)")
    ( flock 9; echo "$line" >> "$USAGE_FILE" ) 9>>"${USAGE_FILE}.lock"
    echo "usage: $line"
}

noram_peak_kb() { meta_peak_kb "$1" NoRAMPeakAnonMB; }   # results dir -> NoRAMPeakAnonMB in KB, or nothing
meta_peak_kb() {   # results dir, metadata key (MB) -> its value in KB, or nothing
    local f="$1/metadata.json"
    [[ -s "$f" ]] || return 0
    grep -oE "\"$2\": *\"[0-9.]+" "$f" | grep -oE '[0-9.]+$' | awk '{printf "%d\n", $1 * 1024}'
}

# record_failure <method> <dataset> <config> <measure file> <exit code> <elapsed seconds> [timeout]
# A run killed for memory (exit 137/9, or peak RSS >= 90% of the request) or by the time limit is logged as needing
# 1.5x what it was given, so the next submission of that config lands in a bigger bucket instead of failing again.
record_failure() {
    local method=$1 dataset=$2 config=$3 tfile=$4 rc=$5 secs=$6 timeout=${7:-} kb=0
    local req_kb=$(( ${SLURM_MEM_PER_NODE:-0} * 1024 ))
    [[ -f "$tfile" ]] && kb=$(awk -F': ' '/Maximum resident set size/ {print $2}' "$tfile")
    kb=${kb:-0}
    local oom=""
    [[ "$rc" == 137 || "$rc" == 9 ]] && oom=1
    # a step killed by the cgroup doesn't always come back as 137 through srun (e.g. ExitCode 0:125), but slurmstepd
    # always logs it to the job's stderr; that's the only OOM signal a -noram run has (its peak RSS is meaningless)
    if [[ -z "$oom" && -n "${SLURM_ARRAY_JOB_ID:-}" ]] && \
       grep -qsiE 'oom[-_ ]kill|out of memory' logs/*_"${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:-}".err 2>/dev/null; then
        oom=1
    fi
    # (not for -noram runs, whose peak RSS always reaches the limit: resident mmap'd file pages count, but the kernel
    # drops them instead of killing the job)
    [[ "$config" != *_noram ]] && (( req_kb > 0 && kb * 10 >= req_kb * 9 )) && oom=1
    # scancel sends the same SIGTERM as the time limit (--signal=B:TERM@120 sends it 120 s before the limit). With
    # more than 5 min left it was a cancel, not a timeout: logging it would bump the next estimate for nothing.
    if [[ -n "$timeout" && -z "$oom" && -n "${SLURM_JOB_ID:-}" ]]; then
        local left
        left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null | head -1 | awk '
            /^[0-9]/ { d = 0; t = $1; if (index(t, "-")) { split(t, a, "-"); d = a[1]; t = a[2] }
                       n = split(t, p, ":"); s = 0; for (i = 1; i <= n; i++) s = s * 60 + p[i]; print d * 86400 + s }')
        if [[ -n "$left" ]] && (( left > 300 )); then
            echo "terminated with ${left}s of the time limit left: cancelled (scancel), not a timeout; usage not logged"
            return 0
        fi
    fi
    [[ -n "$oom" || -n "$timeout" ]] || return 0
    local gb sec
    gb=$(awk -v k="$kb" -v r="$req_kb" -v o="$oom" 'BEGIN { m = (k > r ? k : r); if (o) m *= 1.5; printf "%.2f", m / 1048576 }')
    # a tree or -noram bins run that timed out left its heap peak in peak_anon.txt (pir_app, PIR_PEAK_FILE): log that,
    # not the request (its RSS counts mmap'd pages), so a time-limit retry doesn't also ask for 1.2x more memory
    local pf; pf="$(dirname "$tfile")/peak_anon.txt"
    if [[ -z "$oom" && ( $method == tree || $method == treeabl || $config == *_noram ) && -s "$pf" ]]; then
        gb=$(awk '{ printf "%.2f", $1 / 1024 }' "$pf")
        echo "heap peak before the time limit: ${gb} GB (after $(awk '{print $2}' "$pf") s of pir_app)"
    elif [[ -n "$oom" && -s "$pf" ]]; then
        echo "heap peak before the OOM kill: $(awk '{ printf "%.2f", $1 / 1024 }' "$pf") GB (after $(awk '{print $2}' "$pf") s); logging 1.5x the request"
    fi
    if [[ -n "$timeout" ]]; then sec=$(( secs * 2 )); else sec=$secs; fi   # not $(( timeout ? .. )): bash would expand the word "timeout" recursively
    local line
    line=$(printf '%s\t%s\t%s\t%s\t%d\t%s\t%s' "$method" "$dataset" "$config" "$gb" "$sec" "$(date +%FT%T)" \
        "failed:${oom:+oom}${timeout:+timeout}")
    mkdir -p "$(dirname "$USAGE_FILE")"
    ( flock 9; echo "$line" >> "$USAGE_FILE" ) 9>>"${USAGE_FILE}.lock"
    echo "usage (failed run, next estimate is bumped): $line"
}

# The real runs' usage log, read by estimate_resources when SIMULATE=1 (the simulated runs have their own USAGE_FILE)
REAL_USAGE_FILE="${REAL_USAGE_FILE:-/scratch/${USER:-$(id -un)}/results/resource_usage.tsv}"
declare -A _REAL_MEM=() _REAL_SEC=() _REAL_FAIL=()
_REAL_LOADED=""
load_real_usage() {   # once; the latest line per (method, dataset, config) wins, like load_usage
    [[ -n "$_REAL_LOADED" ]] && return 0
    _REAL_LOADED=1
    [[ -f "$REAL_USAGE_FILE" && "$REAL_USAGE_FILE" != "$USAGE_FILE" ]] || return 0
    local m d c gb s _date st
    while IFS=$'\t' read -r m d c gb s _date st; do
        [[ -n "$c" && "$gb" != max_rss_gb ]] || continue
        _REAL_MEM["$m|$d|$c"]=$gb; _REAL_SEC["$m|$d|$c"]=$s
        case $st in   # failed:oom / failed:timeout (failed:oomtimeout counts as oom)
            failed:oom*) _REAL_FAIL["$m|$d|$c"]=oom ;;
            failed*)     _REAL_FAIL["$m|$d|$c"]=timeout ;;
            *)           unset '_REAL_FAIL["$m|$d|$c"]' ;;
        esac
    done < "$REAL_USAGE_FILE"
}

declare -A _USAGE_MEM=() _USAGE_SEC=() _USAGE_DS=() _USAGE_FAIL=() _USAGE_BSL=() _USAGE_SHAPE_MIN=()
load_usage() {   # read $USAGE_FILE once; the latest line per (method, dataset, config) wins
    [[ -f "$USAGE_FILE" ]] || return 0
    local m d c gb s _date st
    while IFS=$'\t' read -r m d c gb s _date st; do
        [[ -n "$c" && "$gb" != max_rss_gb ]] || continue
        [[ -z "${_USAGE_MEM["$m|$d|$c"]:-}" ]] && _USAGE_DS["$m|$c"]+="$d "
        # bins: the bin sizes measured for each (dataset, config minus its bs), for bins_bs_neighbor
        if [[ -z "${_USAGE_MEM["$m|$d|$c"]:-}" && $m == bins && $c =~ ^(.*_bs)([0-9]+)(_.*)$ ]]; then
            _USAGE_BSL["$d|${BASH_REMATCH[1]}|${BASH_REMATCH[3]}"]+="${BASH_REMATCH[2]} "
        fi
        _USAGE_MEM["$m|$d|$c"]=$gb; _USAGE_SEC["$m|$d|$c"]=$s
        if [[ "$st" == failed* ]]; then _USAGE_FAIL["$m|$d|$c"]=1; else unset '_USAGE_FAIL["$m|$d|$c"]'; fi
    done < "$USAGE_FILE"
    # tree: the smallest finished run of each shape (B, r, s) per dataset. The Cuckoo tables of the shape set a memory
    # floor that L / q / c only add to, so a config never measured on this dataset asks for at least that much (see
    # _estimate_resources). Without it a new config is scaled from the closest dataset that ran it, e.g. msmarco's
    # SWEEP=lowmrr configs from nq: 12 GB asked, ~20 GB used by every b32_r32_s8 run on msmarco -> 104 OOMs.
    local k
    for k in "${!_USAGE_MEM[@]}"; do
        [[ $k =~ ^tree\|([^|]+)\|(b[0-9]+_r[0-9]+_s[0-9]+)_ && -z "${_USAGE_FAIL[$k]:-}" ]] || continue
        local sk="${BASH_REMATCH[1]}|${BASH_REMATCH[2]}" v=${_USAGE_MEM[$k]}
        if [[ -z "${_USAGE_SHAPE_MIN[$sk]:-}" ]] || awk -v a="$v" -v b="${_USAGE_SHAPE_MIN[$sk]}" 'BEGIN { exit !(a < b) }'; then
            _USAGE_SHAPE_MIN[$sk]=$v
        fi
    done
}

# estimate_resources <method> <dataset> <config> <fallback GB> <fallback minutes> -> "GB minutes source"
# With SIMULATE=1 the fallback (the real-run model) is scaled down first; measured simulated runs are used as they are.
estimate_resources() {
    if [[ "${SIMULATE:-0}" == 1 ]]; then
        local f="${SIM_MEM_BY_METHOD[$1]:-1}" g m
        g=$(awk -v x="$4" -v f="$f" 'BEGIN { printf "%.1f", x * f }')
        m=$(awk -v x="$5" -v f="${SIM_TIME_BY_METHOD[$1]:-0.5}" 'BEGIN { x *= f; printf "%d", (x < 30 ? 30 : x) }')
        # tree: a simulated run only skips the (small) hints, so a real run of the same config is a safe upper bound
        # and a much better guess than the model, whose time ignores L/q/c (real nq runs: 9 min .. >115 min at the
        # same model estimate of 42 min). Used until the config has a simulated measurement of its own.
        if [[ $1 == tree && -z "${_USAGE_MEM["$1|$2|$3"]:-}" ]]; then
            load_real_usage
            local rk="$1|$2|$3"
            if [[ -n "${_REAL_MEM[$rk]:-}" ]]; then
                # A failed real run tells only one thing: a timeout logs the requested memory (not a peak), so only its
                # time is used, as a lower bound; an OOM logs 1.5x what it had, so only its memory is used.
                awk -v g="${_REAL_MEM[$rk]}" -v s="${_REAL_SEC[$rk]}" -v hm="$MEM_HEADROOM" -v ht="$TIME_HEADROOM" \
                    -v f="${_REAL_FAIL[$rk]:-}" -v fg="$g" -v fm="$m" '
                    BEGIN { mg = g * hm + 1; mt = s * ht / 60 + 10
                            if (f == "timeout") { g = fg; t = (mt > fm ? mt : fm) }
                            else if (f == "oom") { g = (mg > fg ? mg : fg); t = fm }
                            else { g = mg; t = mt }
                            printf "%.1f %d real-measured%s\n", g, t, (f ? "-" f : "") }'
                return
            fi
        fi
        _estimate_resources "$1" "$2" "$3" "$g" "$m"
    else
        _estimate_resources "$@"
    fi
}
_estimate_resources() {
    local m=$1 d=$2 c=$3 fb_gb=$4 fb_min=$5 key="$1|$2|$3" floor out
    # tree, no finished run of this exact config on this dataset (never run, or it failed): at least the shape's
    # smallest finished run here (x MEM_HEADROOM + 1). A failed run is bumped 1.5x from what it was given, which is
    # not enough when the first guess was far off (msmarco-v2-25m b32_r32_s8: 16 GB given, 57 GB needed)
    if [[ $m == tree && ( -z "${_USAGE_MEM[$key]:-}" || -n "${_USAGE_FAIL[$key]:-}" ) && $c =~ ^(b[0-9]+_r[0-9]+_s[0-9]+)_ ]]; then
        floor=${_USAGE_SHAPE_MIN["$d|${BASH_REMATCH[1]}"]:-}
        if [[ -n "$floor" ]]; then
            out=$(_estimate_resources_raw "$@")
            awk -v o="$out" -v f="$floor" -v hm="$MEM_HEADROOM" 'BEGIN {
                split(o, a, " "); g = f * hm + 1
                if (g > a[1] + 0) printf "%.1f %s %s+shape-floor\n", g, a[2], a[3]; else print o }'
            return
        fi
    fi
    _estimate_resources_raw "$@"
}
_estimate_resources_raw() {
    local m=$1 d=$2 c=$3 fb_gb=$4 fb_min=$5 key="$1|$2|$3"
    # A failed run (OOM / time limit) only tells us a lower bound: its elapsed time is how far it got before it was
    # killed, so it never lowers the estimate below the model (e.g. an OOM after 2 min must not ask for 13 min).
    if [[ -n "${_USAGE_MEM[$key]:-}" ]]; then
        awk -v g="${_USAGE_MEM[$key]}" -v s="${_USAGE_SEC[$key]}" -v hm="$MEM_HEADROOM" -v ht="$TIME_HEADROOM" \
            -v f="${_USAGE_FAIL[$key]:-}" -v fg="$fb_gb" -v fm="$fb_min" '
            BEGIN { g = g * hm + 1; t = s * ht / 60 + 10
                    if (f) { if (fg > g) g = fg; if (fm > t) t = fm; printf "%.1f %d failed-bumped\n", g, t }
                    else printf "%.1f %d measured\n", g, t }'
        return
    fi
    local cands="" od
    for od in ${_USAGE_DS["$m|$c"]:-}; do
        cands+="$od:$(dataset_docs "$od"):${_USAGE_MEM["$m|$od|$c"]}:${_USAGE_SEC["$m|$od|$c"]}:${_USAGE_FAIL["$m|$od|$c"]:-0} "
    done
    if [[ -n "$cands" && "$(dataset_docs "$d")" -gt 0 ]]; then
        # closest measured dataset by size, then scale by (docs ratio)^exp
        awk -v cands="$cands" -v n="$(dataset_docs "$d")" -v emu="${MEM_SCALE_EXP[$m]:-1}" \
            -v etu="${TIME_SCALE_EXP[$m]:-1}" -v emd="${MEM_SCALE_EXP_DOWN[$m]:-${MEM_SCALE_EXP[$m]:-1}}" \
            -v etd="${TIME_SCALE_EXP_DOWN[$m]:-${TIME_SCALE_EXP[$m]:-1}}" \
            -v h="$SCALED_HEADROOM" -v hm="$SCALED_MEM_HEADROOM" -v fg="$fb_gb" -v fm="$fb_min" '
        BEGIN {
            k = split(cands, C, " "); best = 0
            for (i = 1; i <= k; i++) {
                split(C[i], f, ":"); if (f[2] <= 0) continue
                r = n / f[2]; d = (r < 1) ? 1 / r : r
                if (!best || d < bd) { best = i; bd = d; bn = f[1]; br = r; bg = f[3]; bs = f[4]; bf = f[5] }
            }
            if (!best) { printf "%s %s model\n", fg, fm; exit }
            if (br >= 1) { em = emu; et = etu } else { em = emd; et = etd }
            g = bg * br ^ em * hm + 1; t = bs * br ^ et * h / 60 + 10
            if (bf + 0) { if (fg > g) g = fg; if (fm > t) t = fm }   # scaled from a failed run: a lower bound only
            printf "%.1f %d scaled-from-%s\n", g, t, bn
        }'
        return
    fi
    echo "$fb_gb $fb_min model"
}

# ------------------------------------------------------------------------------------------ tree msmarco layout
# msmarco's tree normally uses the collaborator's original files (data/msmarco_reordered, data/stage3_*). On a machine
# where they are incomplete (no data/stage3_query.npy), it is built like every new dataset instead, in data/msmarco_tree
# (datasets/prep_tree.sh: own Lucene index, stage 3 from ../datasets/msmarco's embeddings). TREE_MSMARCO=original|
# generic forces one. prep_tree.sh and tree_paths both use this, so they always agree.
tree_msmarco_layout() {
    case "${TREE_MSMARCO:-}" in original|generic) echo "$TREE_MSMARCO"; return ;; esac
    if [[ -e "${ROOT_DIR:-$PWD}/data/stage3_query.npy" ]]; then echo original; else echo generic; fi
}

# ------------------------------------------------------------------------------------------ tree doc order
# The tree's leaf blocks are runs of B consecutive docs, so the doc order decides which docs share a block. Since
# 2026-12-04 the main tree grid uses a two-level k-means order (tree/make_doc_order.py) on every dataset built with the
# generic layout (data/<d>_tree: msmarco, fever, nq, msmarco-v2*, ...): the tree ablation (tree_ablation_grid.sh,
# simulated) had it beat corpus order by +0.02..0.09 MRR@10 on FEVER at every L and on MS MARCO up to L=100, and
# random order everywhere. Its artifacts are <data>/abl/kmeans/ (the same doc_order.npy as the ablation's kmeans
# variant), built by prep_tree.sh. scifact and the original msmarco layout keep their own (clustered) order.
# TREE_ORDER=main gives back the old corpus order, TREE_ORDER=random a random one.
tree_main_order() {   # dataset -> main | kmeans | random: the main grid's doc order for this dataset
    local d=$1 o="${TREE_ORDER:-kmeans}"
    case $o in main|kmeans|random) ;; *) echo "TREE_ORDER=$o: want main, kmeans or random" >&2; o=kmeans ;; esac
    [[ $d == scifact || ( $d == msmarco && "$(tree_msmarco_layout)" == original ) ]] && o=main
    echo "$o"
}

# ------------------------------------------------------------------------------------------ tree Cuckoo settings
# msmarco-v2 (138M) needs the smaller Cuckoo tables (3 hashes, load factor 0.88, ~half of Stage 1/2), so that is its
# default; every other dataset uses 2 / 0.4. TREE_CUCKOO_HASHES / TREE_CUCKOO_LF override it for every dataset.
tree_cuckoo() {   # dataset -> "hashes load_factor"
    local h="${TREE_CUCKOO_HASHES:-}" lf="${TREE_CUCKOO_LF:-}"
    if [[ -z "$h" && -z "$lf" && "$1" == msmarco-v2 ]]; then h=3; lf=0.88; fi
    echo "${h:-2} ${lf:-0.4}"
}
tree_cuckoo_tag() {   # dataset -> "h3_lf0.88/" (results sub-folder) or nothing for the default 2 / 0.4
    local h lf; read -r h lf <<< "$(tree_cuckoo "$1")"
    if [[ "$h" != 2 || "$lf" != 0.4 ]]; then echo "h${h}_lf${lf}/"; fi
}

# ------------------------------------------------------------------------------------------ queued configs
# Which result folders a job in the queue (pending or running) will write, so datasets/run_all.sh and run_me.sh
# don't submit them a second time and check_runs.sh can tell "queued" apart from "crashed".
#   queued_dirs > file        one "folder<TAB>jobid_task" line per queued bins/tree/treeabl/pacmann task, plus
#                             "?<TAB>method<TAB>dataset<TAB>jobid" for an array whose config list can't be found
# A task of a run_all.sh array runs line ARRAY_OFFSET+task+1 of its CONFIG_LIST. Both come from logs/lists/submitted.tsv
# (run_all.sh appends "jobid list offset" for every array it submits) or, for older arrays, from sacct's SubmitLine.
# Pacmann arrays are one dataset's grid, task i = config i: line i+1 of PACMANN_GRID=<g> run_pacmann.slurm --list,
# <g> from the job name pacmann_<d>_<g>[_sim] (g1 for older jobs without a tag).
SUBMITTED_FILE="${SUBMITTED_FILE:-logs/lists/submitted.tsv}"
queued_dirs() {
    command -v squeue >/dev/null 2>&1 || return 0
    local res="${RESULTS_DIR:-/scratch/${USER:-$(id -un)}/results}" jid task name _st m d list off
    declare -A jl=() jo=() pg=()
    if [[ -f "$SUBMITTED_FILE" ]]; then
        while IFS=$'\t' read -r jid list off; do jl[$jid]=$list; jo[$jid]=$off; done < "$SUBMITTED_FILE"
    fi
    squeue -u "${USER:-$(id -un)}" -h -r -o '%F|%K|%j|%T' 2>/dev/null | while IFS='|' read -r jid task name _st; do
        m=${name%%_*}; d=${name#*_}; d=${d%%_*}
        [[ $m == bins || $m == tree || $m == treeabl || $m == pacmann ]] || continue
        # simulated jobs (name ends in _sim, see run_all.sh) write to results_simulated: only count the same kind
        if [[ $name == *_sim* ]]; then [[ "${SIMULATE:-0}" == 1 ]] || continue
        else [[ "${SIMULATE:-0}" != 1 ]] || continue; fi
        [[ $task =~ ^[0-9]+$ ]] || task=0
        local jsfx=""; [[ $name =~ _(drop|bound)(_|$) ]] && jsfx="_${BASH_REMATCH[1]}"   # the job's batch mode
        if [[ $m == pacmann ]]; then   # task i = line i+1 of run_pacmann.slurm --list for the job's grid (g1 if untagged)
            local grid=g1; [[ $name =~ _(g[0-9]+)(_|$) ]] && grid=${BASH_REMATCH[1]}
            if [[ -z "${pg[$grid/$d]+x}" ]]; then
                pg[$grid/$d]=$(PACMANN_GRID="$grid" PACMANN_DATASETS="$d" SLURM_SUBMIT_DIR="$PWD" bash run_pacmann.slurm --list 2>/dev/null |
                               awk -v res="$res" '{ printf "%s/pacmann_%s_k%s_steps%s_neighb%s ", res, $2, $3, $4, $5 }')
            fi
            local -a pl=(${pg[$grid/$d]})
            if [[ -n "${pl[$task]:-}" ]]; then echo "D	${pl[$task]}${jsfx}	${jid}_$task"; else echo "?	$m	$d	$jid"; fi
            continue
        fi
        if [[ -z "${jl[$jid]+x}" ]]; then   # not submitted by this version of run_all.sh: ask sacct how it was submitted
            local sl; sl=$(sacct -j "$jid" -X -n -P -o SubmitLine 2>/dev/null | head -1 || true)
            jl[$jid]=$(sed -nE 's/.*CONFIG_LIST=([^, ]+).*/\1/p' <<< "$sl")
            jo[$jid]=$(sed -nE 's/.*ARRAY_OFFSET=([0-9]+).*/\1/p' <<< "$sl")
        fi
        list=${jl[$jid]}; off=${jo[$jid]:-0}
        if [[ -z "$list" || ! -f "$list" ]]; then echo "?	$m	$d	$jid"; continue; fi
        echo "L	$m	$list	$(( off + task + 1 ))	${jid}_$task	$jsfx"
    done | awk -F'\t' -v res="$res" -v tf="${TEXT_FORMAT:-bow}" -v to="${TEXT_ORDER:-3}" \
                -v ch="${TREE_CUCKOO_HASHES:-}" -v clf="${TREE_CUCKOO_LF:-}" '
    function ttag(d,   h, l) {   # same rule as tree_cuckoo_tag
        h = ch; l = clf
        if (h == "" && l == "" && d == "msmarco-v2") { h = 3; l = 0.88 }
        if (h == "") h = 2; if (l == "") l = 0.4
        return (h != 2 || l != 0.4) ? "h" h "_lf" l "/" : "" }
    $1 == "?" { print; next }
    $1 == "D" { print $2 "\t" $3; next }
    $1 == "L" {
        if (!($3 in loaded)) { loaded[$3] = 1; n = 0; while ((getline l < $3) > 0) L[$3, ++n] = l; close($3) }
        l = L[$3, $4 + 0]; if (l == "") next
        split(l, f, " ")
        if ($2 == "bins") {
            t = (f[5] == "true") ? "_vec1" : (f[5] == "text") ? "_text" : "_vec0"
            sfx = (f[5] == "text" && (tf != "bow" || to != 3)) ? "_" tf "o" to : ""
            if (f[5] ~ /^vb[0-9]+r[0-9]+i[0-9]+(m[0-9]+)?$/) { v = substr(f[5], 3); m = split(v, a, /[rim]/)
                sfx = "_vb" a[1] "_vr" a[2] "_ib" a[3] (m > 3 ? "_mt" a[4] : "") }
            printf "%s/bins%s_%s_k%s_bs%s_dpb%s%s%s\t%s\n", res, t, f[1], f[2], f[3], f[4], sfx, $6, $5
        } else if ($2 == "treeabl")   # tree ablation list: variant in field 9 (tree_ablation_grid.sh treeabl_out_dir)
            printf "%s/%streeabl_%s_%s_b%s_r%s_s%s_L%s_q%s_c%s_k10%s\t%s\n", res, ttag(f[1]), f[9], f[1], f[2], f[3], f[4], f[5], f[6], f[7], $6, $5
        else
            printf "%s/%stree_grid_%s_b%s_r%s_s%s_L%s_q%s_c%s_k10%s\t%s\n", res, ttag(f[1]), f[1], f[2], f[3], f[4], f[5], f[6], f[7], $6, $5
    }'
}

# load_queued: fill _QUEUED[folder]=jobid_task and _QBLOCK[method|dataset]=jobid (arrays we can't map: everything of
# that method + dataset counts as queued, so nothing is submitted twice). Reads $QUEUED_FILE if set (written once by
# run_me.sh / run_all.sh), else asks squeue. QUEUED_CHECK=0 turns it off.
declare -A _QUEUED=() _QBLOCK=()
_QUEUED_LOADED=""
load_queued() {
    [[ -n "$_QUEUED_LOADED" || "${QUEUED_CHECK:-1}" == 0 ]] && return 0
    _QUEUED_LOADED=1
    local a b c dd
    while IFS=$'\t' read -r a b c dd; do
        if [[ "$a" == "?" ]]; then _QBLOCK["$b|$c"]=$dd; else _QUEUED["$a"]=$b; fi
    done < <(if [[ -n "${QUEUED_FILE:-}" && -f "$QUEUED_FILE" ]]; then cat "$QUEUED_FILE"; else queued_dirs; fi)
}
is_queued() {   # is_queued <method> <dataset> <folder>
    [[ -n "${_QUEUED[$3]:-}" || -n "${_QBLOCK["$1|$2"]:-}" ]]
}

# ------------------------------------------------------------------------------------------ bins

# vec is true (1 DB of embeddings), false (ID DB + embedding DB) or text (1 DB of compressed text, -text)
# A -noram run (see bins_noram) gets a "_noram" key, so its usage never mixes with the in-RAM runs' numbers.
bins_config_key() {   # vec k bs dpb [noram: 1 = -noram run]
    local sfx=""; [[ "${5:-0}" == 1 ]] && sfx="_noram"
    case $1 in
        text) echo "text_k$2_bs$3_dpb$4$sfx" ;;
        true) echo "vec1_k$2_bs$3_dpb$4$sfx" ;;
        *)    echo "vec0_k$2_bs$3_dpb$4$(vec0_sweep_suffix "$1")$sfx" ;;
    esac
}
# vec0 client-storage sweep (run_bins_low/high.slurm add_vec0_sweep): vec value vb<B>r<R>i<I> -> "_vb<B>_vr<R>_ib<I>",
# the results-folder / usage-key suffix; nothing for the plain layouts (true / false / text). The query-term sweep
# (add_maxterms_sweep) appends m<N> (-maxTerms N; m0 = every term) -> "..._mt<N>".
vec0_sweep_suffix() {
    [[ "$1" =~ ^vb([0-9]+)r([0-9]+)i([0-9]+)(m([0-9]+))?$ ]] &&
        echo "_vb${BASH_REMATCH[1]}_vr${BASH_REMATCH[2]}_ib${BASH_REMATCH[3]}${BASH_REMATCH[4]:+_mt${BASH_REMATCH[5]}}"
    return 0
}

# Low-RAM mode (README "Low-RAM mode"): pir_app -noram keeps the PIR DB, client hints and embeddings on disk.
#   NORAM=1                      every bins config runs with -noram
#   NORAM=1 NORAM_ABOVE_GB=200   only the configs whose in-RAM model is above 200 GB; the rest run normally, so
#                                their compute times stay comparable
# Decided from bins_model only (no usage log), so datasets/run_all.sh and the job itself always agree.
bins_noram() {   # dataset vec dpb bs -> exit 0 if this config runs with -noram
    [[ "${NORAM:-0}" == 1 ]] || return 1
    [[ -n "${NORAM_ABOVE_GB:-}" ]] || return 0
    local gb; gb=$(bins_model "$1" "$2" "$3" "$4" 0 | awk '{print $1}')
    (( gb > NORAM_ABOVE_GB ))
}

# A .npy file shorter than its header says (an interrupted copy), as "<file> (truncated: X of Y bytes)", or
# nothing. Reads only the header. pir_app reads the corpus embeddings in full only after the PIR, so a truncated copy
# made every msmarco run die at its very end (2026-12-04); main.go now checks this up front too.
npy_truncated() {   # file
    local f=$1 ver hl off shape dt n=1 x have
    [[ -f "$f" ]] || return 0
    [[ "$(head -c 6 "$f" | tail -c 5)" == NUMPY ]] || return 0
    ver=$(od -An -tu1 -j6 -N1 "$f" | tr -d ' ')
    if [[ $ver == 1 ]]; then hl=$(od -An -tu2 -j8 -N2 --endian=little "$f" | tr -d ' '); off=$((10 + hl))
    else hl=$(od -An -tu4 -j8 -N4 --endian=little "$f" | tr -d ' '); off=$((12 + hl)); fi
    local hdr; hdr=$(head -c "$off" "$f" | tail -c "$hl" | tr -d '\0')
    shape=$(grep -o "'shape': *([0-9, ]*)" <<<"$hdr" | grep -o '[0-9][0-9]*')
    dt=$(grep -o "'descr': *'[<>|][a-z][0-9]*'" <<<"$hdr" | grep -o '[0-9]*.$' | tr -d "'")
    [[ -n "$shape" && -n "$dt" ]] || return 0
    for x in $shape; do n=$((n * x)); done
    n=$((off + n * dt)); have=$(stat -Lc %s "$f")
    (( have >= n )) || echo "$f (truncated: $have of $n bytes)"
}

dataset_embeds() {   # dataset -> the corpus and query embeddings main.go GetDatasets reads (MakeLookup, CosineReRank)
    local d=$1 root="${DATASET_DIR:-../../datasets}"
    case $d in
        msmarco)    echo "$root/msmarco/msmarco_corpus_embed_f32.npy" "$root/msmarco/msmarco_query_embed_f32.npy" ;;
        trec-covid) echo "$root/trec-covid/trec_corpus_embed_f32.npy" "$root/trec-covid/trec_query_embed_f32.npy" ;;
        *)          echo "$root/$d/${d}_corpus_embed_f32.npy" "$root/$d/${d}_query_embed_f32.npy" ;;
    esac
}

dataset_qrels() {   # dataset -> the qrels main.go GetDatasets reads (MRR, Recall, CandidateRecall)
    local d=$1 root="${DATASET_DIR:-../../datasets}"
    case $d in
        msmarco) echo "$root/msmarco/qrels/qrels.dev.tsv" ;;
        *)       echo "$root/$d/qrels/test.tsv" ;;
    esac
}

bins_missing() {   # dataset [vec] -> the first missing input of pir_app -t bins (paths as in main.go GetDatasets), or nothing
    local d=$1 vec=${2:-} root="${DATASET_DIR:-../../datasets}" f
    local -a need embeds
    case $d in
        msmarco) need=("$root/index_marco" "$root/msmarco/corpus.jsonl" "$root/msmarco/queries.dev.small.jsonl"
                       "$root/msmarco/qrels/qrels.dev.tsv") ;;
        trec-covid) need=("$root/index_trec_covid" "$root/trec-covid/corpus.jsonl" "$root/trec-covid/queries.jsonl"
                       "$root/trec-covid/qrels/test.tsv") ;;
        *)       need=("$root/index_$d" "$root/$d/corpus.jsonl" "$root/$d/queries.jsonl" "$root/$d/qrels/test.tsv") ;;
    esac
    read -ra embeds <<<"$(dataset_embeds "$d")"
    [[ $vec == text ]] || need+=("${embeds[@]}")   # -text reads no embeddings
    [[ $d == msmarco || $d == scifact || $d == trec-covid ]] || need+=("$root/$d/num_docs.txt")
    for f in "${need[@]}"; do
        [[ -e "$f" ]] || { echo "$f"; return; }
    done
    [[ $vec == text ]] && return
    for f in "${embeds[@]}"; do
        f=$(npy_truncated "$f"); [[ -z "$f" ]] || { echo "$f"; return; }
    done
}

# Vocabulary size: VocabSize from any finished bins run of this dataset (every run writes it to metadata.json),
# else extrapolated from nq (824,171 words at 2.68M docs; msmarco has 1.16M at 8.8M, i.e. ~docs^0.3).
declare -A _VOCAB=()
bins_vocab() {   # dataset -> vocabulary size
    if [[ -z "${_VOCAB[$1]:-}" ]]; then
        local f v=""
        f=$(ls -d "${RESULTS_DIR:-/scratch/${USER:-$(id -un)}/results}"/bins_*_"$1"_k*/metadata.json 2>/dev/null | head -1)
        [[ -n "$f" ]] && v=$(grep -oE '"VocabSize": *"?[0-9]+' "$f" | grep -oE '[0-9]+$' | head -1)
        [[ -n "$v" ]] || v=$(awk -v n="$(dataset_docs "$1")" 'BEGIN { printf "%d", 824171 * (n / 2681468) ^ 0.3 }')
        _VOCAB[$1]=$v
    fi
    echo "${_VOCAB[$1]}"
}

# Model until measured, fitted to 427 nq + msmarco runs (2026-11-08; model/peak 0.8-2.1, median 1.2; with the 1.3x
# below it covers every successful run and 22 of the 23 OOMs of the old model). Peak RSS in GB:
#   base     2.3 + 1.4 KB/doc (corpus, index reader), + 1.15 KB/doc more with embeddings (vec0/vec1)
#   topdocs  every word's top-dpb doc IDs, ~27 B each: V x dpb x 27 B (x2 for text)
#   bins     ~1 KB per bin (bs)
#   vec1 DB  3.3x the PIR DB of 768 B entries. Entries = bs x dpb until the bins run out of distinct (word, doc) pairs,
#            T = 1.66 V sqrt(dpb) (x sqrt of docs-per-word relative to nq): E = S (1 - exp(-T/S)), S = bs x dpb.
#            This is what the old model missed: it ignored bs, so vec1 at bs >= 500k OOMed, while big dpb was ~6x over.
#   text     ~30 B per (bin, doc) slot (padded slices)
#   vec0     the ID DB is small; base + topdocs + bins covers it
# Time: measured runs took <= 18 s/GB (vec) and <= 42 s/GB (text) per GB of the estimate; 1x that, >= 30 min.
#
# -noram (5th argument 1): the embeddings, the PIR DB and the client hints are on disk, so only the base, topdocs,
# the bins and ~16 B per (bin, doc) slot of doc-ID strings stay; plus NORAM_CACHE_GB (default 8) of page cache for
# the hint blocks being filled and the DB pages being read. Time: the in-RAM model x NORAM_TIME_FACTOR (default 10;
# a local test was 8x slower to preprocess and 25x slower to answer). Both are guesses until the first runs are
# logged under the _noram keys.
bins_model() {   # dataset vec dpb [bs] [noram] -> "GB minutes"
    awk -v n="$(dataset_docs "$1")" -v V="$(bins_vocab "$1")" -v vec="$2" -v dpb="$3" -v bs="${4:-0}" \
        -v noram="${5:-0}" -v cache="${NORAM_CACHE_GB:-8}" -v tf="${NORAM_TIME_FACTOR:-10}" 'BEGIN {
        if (vec ~ /^vb/) vec = "false"   # vec0 client-storage sweep: the vec0 layout
        gb = 2.3 + n * 1.4e-6 + (vec != "text" ? n * 1.15e-6 : 0)
        gb += V * dpb * 27e-9 * (vec == "text" ? 2 : 1) + bs * 1e-6
        S = bs * dpb; dpw = (n / V) / 3.25; if (dpw < 1) dpw = 1
        T = 1.66 * V * sqrt(dpb) * sqrt(dpw)
        x = (S > 0) ? T / S : 0   # exp(-x) underflows past ~700 (gawk warns); E is S to double precision by then
        E = (S <= 0) ? 0 : (x > 700 ? S : S * (1 - exp(-x)))
        ram = gb
        if (vec == "true") ram += 3.3 * E * 768e-9
        if (vec == "text") ram += S * 30e-9
        ram *= 1.3
        m = ram * (vec == "text" ? 0.7 : 0.3); if (m < 30) m = 30   # halved 2026-11-09: runs took 6-32% of the old estimate
        if (noram == 1) {
            gb = (gb - (vec != "text" ? n * 1.15e-6 : 0) + (vec != "false" ? E * 16e-9 : 0)) * 1.3 + cache
            printf "%.0f %d\n", gb, m * tf
        } else printf "%.0f %d\n", ram, m }'
}

# Simulated -noram bins (SIMULATE=1 NORAM=1): no hints, PIR DB + embeddings on disk. Refit 2026-11-10 on the 1,500
# successful runs after the MakeUnigramDB memory fix (af0983d): trec-covid, dbpedia-entity, fever, msmarco and
# msmarco-v2-25m (nq/scifact ran before it, so they are left out; their own measurements still size their re-runs).
#   heap peak  0.45 GB + 1.05 KB/doc (+0.4 KB/doc for text's coded corpus) + ~18 B per distinct (word, doc) pair T
#              (as in bins_model) + ~40 B per bin; x1.6 covers 94% of the runs (x1.3 left 1 in 9 short; the rest of
#              the spread is per dataset, e.g. dbpedia's peaks are up to 3x the fit, fever's 1.6x)
#   minutes    0.2 + 0.43 per million docs + 0.03 per million T + 0.047 per GB of vec1 DB (E x 768 B, written to
#              temp_storage on NFS) + 0.075 per billion text slots; x2.5. Fitted on runs from before the parallel
#              decode and the no-copy -noram DB (2026-11-10), which cut the slowest phases, so it errs long.
# Only for configs never measured on any dataset: otherwise _estimate_resources scales the closest measured dataset.
# sim_floor raises both to SIM_MIN_GB / SIM_MIN_MIN.
bins_sim_noram_model() {   # dataset vec dpb bs -> "GB minutes"
    awk -v n="$(dataset_docs "$1")" -v V="$(bins_vocab "$1")" -v vec="$2" -v dpb="$3" -v bs="${4:-0}" 'BEGIN {
        if (vec ~ /^vb/) vec = "false"   # vec0 client-storage sweep: the vec0 layout
        dpw = (n / V) / 3.25; if (dpw < 1) dpw = 1
        T = 1.66 * V * sqrt(dpb) * sqrt(dpw)
        S = bs * dpb; x = (S > 0) ? T / S : 0
        E = (S <= 0) ? 0 : (x > 700 ? S : S * (1 - exp(-x)))
        gb = 0.45 + n * 1.05e-6 + (vec == "text" ? n * 0.4e-6 : 0) + T * 18e-9 + bs * 40e-9
        gb *= 1.6
        m = 0.2 + n * 0.43e-6 + T * 0.03e-6 + (vec == "true" ? E * 768e-9 * 0.047 : 0) + (vec == "text" ? S * 0.075e-9 : 0)
        m *= 2.5
        printf "%.0f %d\n", gb + 0.5, m + 0.5 }'
}

# Tree artifacts (datasets/tree_artifacts.slurm -> prep_tree.sh -> tree/build_tree_artifacts.py), until measured
# (method "treedb" in the usage log: the job's summed heap peak, see tree_artifacts.slurm). Heap, not RSS: Lucene
# mmaps the index, so RSS just fills the allocation (nq/fever/dbpedia all "peaked" at their 120 GB).
#   postings pass  per worker ~1.5 GB (JVM + Python) + ~20 B per doc: the arrays and BM25 temporaries of the longest
#                  postings lists, now streamed into numpy (2026-11-10; pyserini's Python objects took ~10 GB per
#                  worker on msmarco-v2, hence the old flat 1000 GB)
#   docmap/stage3  ~250 B per doc of id lists in the main process, after the workers are done
#   time           ~12 min per million docs (nq 23 min, fever 65, dbpedia 60, with the single-threaded index)
#   k-means order  (tree_main_order != main) make_doc_order.py holds all N x 192 float32 embeddings (~0.9 KB per doc
#                  with temporaries, + ~150 B per doc of ID dicts) and the postings pass runs twice (base order for
#                  the index / Stage 3, then every shape in the new order): x2 time, + ~3 min per million docs
# x1.25 memory, x1.5 time (max 2 days); a build that runs out is logged and asks for 1.5x / 2x next time.
treedb_model() {   # dataset workers -> "GB minutes"
    local ko=0; [[ $(tree_main_order "$1") != main ]] && ko=1
    awk -v n="$(dataset_docs "$1")" -v w="$2" -v ko="$ko" 'BEGIN {
        wk = w * (1.5 + 20e-9 * n) + 2; mn = 4 + 250e-9 * n; g = (wk > mn ? wk : mn)
        if (ko) { km = 4 + n * (768 * 1.15 + 150) / 1e9; if (km > g) g = km }
        if (g < 10) g = 10
        m = 12e-6 * n * 1.5; if (ko) m = m * 2 + 3e-6 * n; if (m < 60) m = 60; if (m > 2880) m = 2880
        printf "%.0f %d\n", g * 1.25, m }'
}

# Simulated pacmann (run_all.sh, SIMULATE=1): the real runs peaked at 33 GB / 26 min on nq and 62 GB / 46 min on
# fever (sacct); without hints a simulated run needs less, so ~9 KB/doc + 4 GB and ~8 min per million docs + 15.
pacmann_sim_model() {   # dataset -> "GB minutes"
    awk -v n="$(dataset_docs "$1")" -v g="${SIM_MIN_GB:-12}" -v mm="${SIM_MIN_MIN:-30}" 'BEGIN {
        gb = 4 + n * 9e-6; m = 15 + n * 8e-6
        if (gb < g) gb = g; if (m < mm) m = mm
        printf "%.0f %d\n", gb, m }'
}

# Real pacmann (run_all.sh, SIMULATE=0): fit to the real runs' peaks, 33 GB / 26 min on nq (2.68M docs) and
# 62 GB / 46 min on fever (5.42M): ~10.6 KB/doc + 5 GB and ~7.5 min per million docs + 6. Pacmann logs no usage,
# so there's no re-estimate after an OOM: x1.3 memory and x2.5 time (floor 1 h) of headroom instead.
# msmarco (8.84M docs): ~128 GB, ~3 h.
pacmann_real_model() {   # dataset -> "GB minutes"
    awk -v n="$(dataset_docs "$1")" 'BEGIN {
        gb = (5 + n * 10.6e-6) * 1.3; m = (6 + n * 7.5e-6) * 2.5
        if (gb < 16) gb = 16; if (m < 60) m = 60
        printf "%.0f %d\n", gb, m }'
}

# stdin: "dataset k bs dpb vec" per config -> stdout: the same + "GB minutes source missing" (missing = "-" if ready)
# results folder of a bins config: the same name run_bins_low/high.slurm use (a metadata.json there = done)
bins_out_dir() {   # dataset k bs dpb vec
    local t=_vec0 sfx=""
    case $5 in
        true) t=_vec1 ;;
        text) t=_text; [[ "${TEXT_FORMAT:-bow}" != bow || "${TEXT_ORDER:-3}" != 3 ]] && sfx="_${TEXT_FORMAT:-bow}o${TEXT_ORDER:-3}" ;;
        vb*)  sfx=$(vec0_sweep_suffix "$5") ;;
    esac
    echo "${RESULTS_DIR:-/scratch/${USER:-$(id -un)}/results}/bins${t}_$1_k$2_bs$3_dpb$4${sfx}${BATCH_SFX}"
}

# vec0_sweep_base <dataset> <config key> <vec> <k> <bs> <dpb> <noram> -> "GB minutes", or nothing
# A vec0 client-storage sweep config (vec vb<B>r<R>i<I>) not measured yet, sized from the plain vec0 run of the same
# dataset/k/bs/dpb when that one is measured: the same corpus, bins and DBs, only the batching differs. Time x the
# embedding lookups per query relative to the automatic batch (B x R / 3 dpb, between 1 and 4): a simulated lookup
# is cheap next to building the DBs, so this errs long. NORAM_CACHE_GB is added like for a measurement.
vec0_sweep_base() {
    local d=$1 key=$2 vec=$3 k=$4 bs=$5 dpb=$6 nr=$7
    [[ "$vec" =~ ^vb([0-9]+)r([0-9]+)i[0-9]+(m[0-9]+)?$ && -z "${_USAGE_MEM["bins|$d|$key"]:-}" ]] || return 0
    local b=${BASH_REMATCH[1]} r=${BASH_REMATCH[2]} bk
    bk=$(bins_config_key false "$k" "$bs" "$dpb" "$nr")
    [[ -n "${_USAGE_MEM["bins|$d|$bk"]:-}" ]] || return 0
    awk -v g="${_USAGE_MEM["bins|$d|$bk"]}" -v s="${_USAGE_SEC["bins|$d|$bk"]}" -v hm="$MEM_HEADROOM" -v ht="$TIME_HEADROOM" \
        -v c="$([[ $nr == 1 ]] && echo "${NORAM_CACHE_GB:-8}" || echo 0)" -v x="$(( b * r ))" -v dpb="$dpb" 'BEGIN {
        f = x / (3 * dpb); if (f < 1) f = 1; if (f > 4) f = 4
        printf "%.1f %d\n", g * hm + 1 + c, s / 60 * ht * f + 10 }'
}

# bins_bs_neighbor <dataset> <config key> <model fn> <vec> <dpb> <bs> [noram] -> "GB minutes", or nothing
# A bins config never measured on this dataset, sized from the same config (vec, k, dpb) at the closest measured bin
# size on the SAME dataset, times the model's own ratio between the two bin sizes (never below 1) and the
# same-dataset headroom. Better than the bare model for a new bin size (e.g. bs 20M/50M on msmarco-v2, where no
# dataset has that bs, so nothing can be scaled across datasets): measured time and memory barely change with bs
# above ~1M on the v2 sets (2026-11-11), while the model is ~2x over on their memory. A failed neighbour is only a
# lower bound, so the model is kept when it is bigger. -noram keys get NORAM_CACHE_GB added, like a measurement.
bins_bs_neighbor() {
    local d=$1 key=$2 fn=$3 vec=$4 dpb=$5 bs=$6 nr=${7:-}
    [[ -z "${_USAGE_MEM["bins|$d|$key"]:-}" && $key =~ ^(.*_bs)([0-9]+)(_.*)$ ]] || return 0
    local pre=${BASH_REMATCH[1]} suf=${BASH_REMATCH[3]}
    local best
    best=$(awk -v l="${_USAGE_BSL["$d|$pre|$suf"]:-}" -v t="$bs" 'BEGIN {
        n = split(l, B, " "); for (i = 1; i <= n; i++) { x = log(B[i] / t); if (x < 0) x = -x
            if (b == "" || x < bx) { b = B[i]; bx = x } }
        print b }')
    [[ -n "$best" ]] || return 0
    local k2="$pre$best$suf"
    awk -v g="${_USAGE_MEM["bins|$d|$k2"]}" -v s="${_USAGE_SEC["bins|$d|$k2"]}" -v f="${_USAGE_FAIL["bins|$d|$k2"]:-}" \
        -v hm="$MEM_HEADROOM" -v ht="$TIME_HEADROOM" -v c="$([[ $key == *_noram ]] && echo "${NORAM_CACHE_GB:-8}" || echo 0)" \
        -v mn="$($fn "$d" "$vec" "$dpb" "$bs" $nr)" -v mo="$($fn "$d" "$vec" "$dpb" "$best" $nr)" 'BEGIN {
        split(mn, N, " "); split(mo, O, " ")
        rg = (O[1] > 0 ? N[1] / O[1] : 1); rt = (O[2] > 0 ? N[2] / O[2] : 1); if (rg < 1) rg = 1; if (rt < 1) rt = 1
        g = g * rg * hm + 1 + c; t = s / 60 * rt * ht + 10
        if (f) { if (N[1] > g) g = N[1]; if (N[2] > t) t = N[2] }
        printf "%.1f %d\n", g, t }'
}

# Configs that already have a metadata.json come out as "... 0 0 - done" (group_plan counts them, nothing is
# submitted for them); FORCE=1 plans them again. Configs a queued job will run come out as "... 0 0 - queued".
bins_plan() {
    load_usage; load_queued
    declare -A model=() miss=()
    local d k bs dpb vec
    while read -r d k bs dpb vec; do
        [[ -n "$d" ]] || continue
        local od; od=$(bins_out_dir "$d" "$k" "$bs" "$dpb" "$vec")
        if [[ -z "${FORCE:-}" && -s "$od/metadata.json" ]]; then
            echo "$d $k $bs $dpb $vec 0 0 - done"; continue
        fi
        if is_queued bins "$d" "$od"; then echo "$d $k $bs $dpb $vec 0 0 - queued"; continue; fi
        local nr=0; bins_noram "$d" "$vec" "$dpb" "$bs" && nr=1
        local mk="$d.$vec.$dpb.$bs.$nr"   # the model depends on bs for every mode
        local est key; key=$(bins_config_key "$vec" "$k" "$bs" "$dpb" "$nr")
        if sim_noram && (( nr )); then
            # simulated -noram: its own measured model (already simulated, so not scaled by SIM_MEM_FACTOR)
            [[ -n "${model[$mk]:-}" ]] || model[$mk]=$(bins_sim_noram_model "$d" "$vec" "$dpb" "$bs")
            local fb=(${model[$mk]}) nb
            nb=$(bins_bs_neighbor "$d" "$key" bins_sim_noram_model "$vec" "$dpb" "$bs")
            [[ -n "$nb" ]] && fb=($nb)   # the same config at the closest measured bs, before the bare model
            nb=$(vec0_sweep_base "$d" "$key" "$vec" "$k" "$bs" "$dpb" "$nr")
            [[ -n "$nb" ]] && fb=($nb)   # a vec0 sweep config: its plain vec0 run, measured
            est=$(_estimate_resources bins "$d" "$key" "${fb[0]}" "${fb[1]}")
        else
            [[ -n "${model[$mk]:-}" ]] || model[$mk]=$(bins_model "$d" "$vec" "$dpb" "$bs" "$nr")
            local fb=(${model[$mk]})
            est=$(estimate_resources bins "$d" "$key" "${fb[0]}" "${fb[1]}")
        fi
        # a measured -noram run logs its heap peak only (record_usage): add back the page-cache room the model has
        (( nr )) && est=$(awk -v c="${NORAM_CACHE_GB:-8}" '{ if ($3 != "model") $1 += c; print }' <<< "$est")
        est=$(sim_floor "$est")
        local m="-"
        if [[ "${CHECK_INPUTS:-1}" == 1 ]]; then
            local mv="$d"; [[ $vec == text ]] && mv+=".text"
            [[ -n "${miss[$mv]+x}" ]] || miss[$mv]=$(bins_missing "$d" "$vec")
            m=${miss[$mv]:--}
        fi
        echo "$d $k $bs $dpb $vec $est $m"
    done
}

# group_plan <plan file> <out dir> <prefix>: split the ready configs into one list per (memory bucket, time bucket).
# Prints "GB minutes count list_file" per group, then "missing <count> <first missing file>", "over <count>",
# "done <count>" and "queued <count>".
group_plan() {
    awk -v out="$2" -v pre="$3" -v mb="$MEM_BUCKETS" -v tb="$TIME_BUCKETS" '
    BEGIN { nm = split(mb, M, " "); nt = split(tb, T, " ") }
    {
        if ($NF == "done") { done++; next }
        if ($NF == "queued") { queued++; next }
        if ($NF != "-") { miss++; if (!first) first = $NF; next }
        g = $(NF-3) + 0; t = $(NF-2) + 0; b = ""
        for (i = 1; i <= nm; i++) if (g <= M[i]) { b = M[i]; break }
        if (b == "") { over++; next }
        tt = T[nt]; for (i = 1; i <= nt; i++) if (t <= T[i]) { tt = T[i]; break }
        f = out "/" pre "_" b "G_" tt "min.tsv"
        if (!(f in n)) { printf "" > f; key[f] = b " " tt }
        line = $1; for (i = 2; i <= NF - 4; i++) line = line " " $i
        print line, $(NF-3), $(NF-2), $(NF-1) >> f; n[f]++
    }
    END {
        for (f in n) print key[f], n[f], f
        if (miss) print "missing", miss, first
        if (over) print "over", over, "-"
        if (done) print "done", done, "-"
        if (queued) print "queued", queued, "-"
    }' "$1" | sort -k1,1n -k2,2n
}
