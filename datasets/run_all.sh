#!/bin/bash
# Queue the whole pipeline for one or more datasets with a single command. Every job waits for the jobs it needs
# (sbatch --dependency=afterok), so you can submit everything now and walk away.
#
#   bash datasets/run_all.sh nq hotpotqa fever
#   bash datasets/run_all.sh msmarco-v2-all          # msmarco-v2, then the 25m/50m/100m subsamples once it's embedded
#   STAGES="bins pacmann" bash datasets/run_all.sh nq      # only some stages (data already prepared)
#   DRY_RUN=1 bash datasets/run_all.sh nq            # print the sbatch commands, submit nothing
#
# Stages, in order (default: all):
#   prep     download + convert                 datasets/prep_datasets.slurm
#   embed    e5 + PCA embeddings                 datasets/embed.slurm (msmarco-v2: PCA -> shards -> merge)
#   tree-db  Lucene index + tree artifacts       datasets/tree_artifacts.slurm          (after embed)
#   bins-index Bluge index the bins need         datasets/bins_index.slurm              (after prep)
#   bins     bins grid, high + low tiers         run_bins_high.slurm, run_bins_low.slurm (after embed + bins-index)
#   pacmann  pacmann grid                        run_pacmann.slurm                       (after embed)
#   tree     tree grid                           run_tree_pir_old.slurm                  (after tree-db)
#   tiptoe   Tiptoe baseline (simulated: quality + bytes, no server time)                     (after embed)
#            run_tiptoe.slurm, or run_tiptoe_msmarco_v2.slurm for msmarco-v2*. Not in the default STAGES.
#   coeus    Coeus baseline (quality + bytes, no server time) run_coeus.slurm               (after prep)
#            Not in the default STAGES. Both skip configs that already have a metadata.json.
#            BASELINES_REAL=1 (what run_me.sh REAL=1 sets): the REAL Tiptoe protocol (pir_app_tiptoe, MODE=real) and
#            Coeus with its opt2 server time (COEUS_TIMING=1), sized for that; never on msmarco-v2* (days per config).
#            Needs pir_app_tiptoe and Coeus' opt2 built once: sbatch build_baselines.slurm. A dataset whose configs all
#            have a (real) result is skipped (the scripts' --missing).
#   tree-abl-db  tree ablation artifacts: random / k-means doc orders, BM25 postings  datasets/tree_artifacts.slurm
#                with PREP_SCRIPT=datasets/prep_tree_ablation.sh                    (after tree-db). Not in the default STAGES.
#   tree-abl     tree ablation grid (tree_ablation_grid.sh: msmarco, scifact)       run_tree_pir_old.slurm (after tree-abl-db)
#                Not in the default STAGES:  STAGES="tree-abl" bash datasets/run_all.sh msmarco scifact
#            SWEEP=legacy|oat|grid|all picks the tree grid (tree_sweep_grid.sh, default all). msmarco/scifact
#            already have their data, so for them use STAGES="tree-db tree". Tree runs are split by estimated RAM:
#            <=100 GB on the normal partition, 250/500/1000/1500 GB on bigmem, one job array per bucket.
#
# SIMULATE=1 runs bins, pacmann and tree with pir_app -simulate (no hints, no XOR: same answers, MRR, bytes, LAN/WAN
# and client storage; every timing -1) into $RESULTS_DIR, default /scratch/$USER/results_simulated, with their own
# usage log and smaller first estimates (slurm_common.sh). The data stages and tiptoe/coeus are skipped then.
#   SIMULATE=1 STAGES=tree bash datasets/run_all.sh nq dbpedia-entity fever msmarco
# SIMULATE=1 NORAM=1 (what run_sim_noram.sh sets) also passes -noram and sizes the jobs for simulated low-RAM runs
# (a few GB, minutes; floor 12 GB / 30 min): see run_sim_noram.sh.
# MAX_GB=n skips every bins/tree group estimated above n GB (e.g. MAX_GB=100: only the normal partition).
#
# GPU=<profile> sends the embed jobs to another GPU queue instead of embed.slurm's DGX A100.40gb (fp16, short time
# limits, 32 GB RAM, so they backfill sooner; a job that hits its limit requeues itself and resumes). Run it next to a series that's already queued: whichever embed finishes
# first wins, the other one exits 3 and its dependants stay pending (DependencyNeverSatisfied) for you to scancel.
#   a100       A100.80gb on gpuq OR contrib-gpuq (96 GPUs; preemptible on contrib, jobs requeue + resume)   <- default pick
#   any        any GPU at all (--gres=gpu:1 on gpuq, contrib-gpuq, contrib-h100, incl. MIG slices), 4 h limit
#   a100-gpuq  A100.80gb on gpuq only (40 GPUs, never preempted)
#   mig40      MIG 3g.40gb slice on gpuq (24; ~0.4 of an A100)      mig20  MIG 2g.20gb (8; ~0.25 of an A100)
#   h100       H100.80gb on contrib-h100 (4, preemptible)           b200   B200.180gb on contrib-b200 (8, reserved)
#   dgx        A100.40gb on gpuq (what embed.slurm asks for), but fp16 + the shorter limits
# Job names get a _<profile> suffix (squeue -u $USER -o "%.10i %.9P %.28j %.2t %.10M %R" shows them in full).
# A stage you leave out is assumed to be done already. If a job fails, the jobs that depend on it stay pending
# with reason DependencyNeverSatisfied: fix it, scancel them and re-run with STAGES set to the remaining stages.
#
# Run from the repo root after build.sh (pir_app must exist). Array sizes are worked out with each script's --count.
set -euo pipefail
cd "$(dirname "$0")/.."

# One dataset folder for every stage (default ../datasets, i.e. run from the scratch copy of the repo). The run
# scripts on their own default to ../../datasets, so pin both here (override with DATASETS_ROOT=...).
export DATASETS_ROOT="${DATASETS_ROOT:-../datasets}"
export DATASET_DIR="$DATASETS_ROOT"

STAGES="${STAGES:-prep embed tree-db bins-index bins pacmann tree}"
# CPUs (= threads: GOMAXPROCS, tree --pir-threads) for every bins / pacmann / tree job; CPUS=n to change it
CPUS="${CPUS:-15}"
# Tree / tree-ablation runs, simulated or real, get TREE_CPUS (default 8) instead: they are mostly serial (Cuckoo
# builds, the search loop, BM25, mmap reads), and hopper's admins flagged ~9% use of 15 cores on bigmem (ticket
# #013136, 2026-12-03). Note for the paper: tree's real server times are measured with fewer threads than the other
# methods'. TREE_CPUS=n to change it.
TREE_CPUS="${TREE_CPUS:-8}"
# At most this many tree (+ tree ablation) tasks and this many PACMANN tasks run at once, in total over every dataset
# and every queued array (2026-12-03: ~100 concurrent tree/pacmann jobs reading big mmap'd tables and graphs went
# with /scratch slowing to a crawl for everyone). Done by giving each array a %N throttle and chaining the arrays
# (afterany): one array of the kind runs at a time, the next starts when it has ended, however it ended. A run of
# run_all.sh / run_me.sh chains onto the newest such array already in the queue. 0 = no limit.
# Since 2026-12-04 only the datasets matching THROTTLE_DATASETS (regex, default msmarco-v2 and its subsets: the
# multi-TB tables are what loads /scratch) are throttled and chained; every other dataset's arrays run unthrottled.
# Chaining one array after the next left 1-4 small-dataset tasks running at a time when the arrays were small.
TREE_MAX_RUNNING="${TREE_MAX_RUNNING:-8}"
PACMANN_MAX_RUNNING="${PACMANN_MAX_RUNNING:-8}"
THROTTLE_DATASETS="${THROTTLE_DATASETS:-^msmarco-v2}"
throttled() { [[ "$1" =~ $THROTTLE_DATASETS ]]; }   # dataset -> true if its tree / pacmann arrays get the limit
# chain_tail <name regex> -> id of our newest queued (pending or running) array/job whose name matches, or nothing
chain_tail() { squeue -u "$USER" -h -o '%F %j' 2>/dev/null | awk -v re="$1" '$2 ~ re { print $1 }' | sort -n | tail -1; }
TREE_TAIL=""; PACMANN_TAIL=""
if [[ -z "${DRY_RUN:-}" ]]; then   # job names are <method>_<dataset>_...: only the throttled datasets' arrays
    _tre="${THROTTLE_DATASETS#^}"
    (( TREE_MAX_RUNNING > 0 )) && TREE_TAIL=$(chain_tail "^(tree|treeabl)_$_tre")
    (( PACMANN_MAX_RUNNING > 0 )) && PACMANN_TAIL=$(chain_tail "^pacmann_$_tre")
fi
has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p logs

submit() {   # submit <dependency job ids, space separated, may be empty> <sbatch args...> -> prints job id
    # a job id prefixed "any:" is an afterany dependency (run once it ended, however), the rest afterok
    local deps="$1"; shift
    local dep_arg=() ok="" any="" j
    for j in $deps; do
        if [[ $j == any:* ]]; then any+="${any:+:}${j#any:}"; else ok+="${ok:+:}$j"; fi
    done
    local spec="${ok:+afterok:$ok}"
    [[ -n "$any" ]] && spec+="${spec:+,}afterany:$any"
    [[ -n "$spec" ]] && dep_arg=(--dependency="$spec" --kill-on-invalid-dep=no)
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "  sbatch ${dep_arg[*]} $*" >&2
        echo "DRY$RANDOM"
    else
        sbatch --parsable "${dep_arg[@]}" "$@"
    fi
}

count_of() {   # count_of <env assignment> <script> -> number of array tasks
    env "$1" SLURM_SUBMIT_DIR="$PWD" bash "$2" --count 2>/dev/null | grep -oE '^[0-9]+' || echo 0
}

# ---- GPU profile for the embed jobs (see header). Prints sbatch args for one embed MODE.
SFX="${GPU:+_$GPU}"     # job name suffix, so two series are told apart in squeue
[[ "${SIMULATE:-0}" == 1 ]] && SFX+="_sim"   # simulated jobs: queued_dirs keeps them apart from real ones
[[ "${PIR_BATCH_MODE:-max}" == max ]] || SFX+="_${PIR_BATCH_MODE}"   # drop / bound: queued_dirs maps them to *_drop / *_bound
# job_queued <job name> -> id of a pending or running job of ours with exactly that name, nothing if none. The artifact
# stages (tree-db, tree-abl-db) check it before submitting: their outputs only appear when the build ends, so a second
# run_me.sh while one is running used to submit another build into the same folders (2026-12-01: two tree-abl-db jobs
# per dataset ran at once, one truncated the other's term list and re-ran k-means, which broke fever's and msmarco's
# k-means artifacts). The existing job's id is used as the dependency instead.
job_queued() {
    command -v squeue >/dev/null 2>&1 || return 0
    squeue -u "${USER:-$(id -un)}" -h -n "$1" -o %A 2>/dev/null | head -1
}
gpu_args() {   # gpu_args <all|pca|shard|finish>
    [[ -z "${GPU:-}" ]] && return 0
    local part qos=gpu gres requeue="" cpus=16 t_all t_shard
    case "$GPU" in
        any)       part=gpuq,contrib-gpuq,contrib-h100; gres="";  cpus=4; requeue=1; t_all=4; t_shard=4 ;;
        a100)      part=gpuq,contrib-gpuq; gres=A100.80gb;  requeue=1; t_all=2;  t_shard=2 ;;
        a100-gpuq) part=gpuq;              gres=A100.80gb;             t_all=2;  t_shard=2 ;;
        dgx)       part=gpuq;              gres=A100.40gb;             t_all=2;  t_shard=2 ;;
        mig40)     part=gpuq;              gres=3g.40gb;    cpus=4;    t_all=6;  t_shard=6 ;;
        mig20)     part=gpuq;              gres=2g.20gb;    cpus=4;    t_all=10; t_shard=10 ;;
        h100)      part=contrib-h100;      gres=H100.80gb;  requeue=1; t_all=2;  t_shard=2 ;;
        b200)      part=contrib-b200;      gres=B200.180gb; requeue=1; t_all=2;  t_shard=2 ;;
        *) echo "Unknown GPU=$GPU (any a100 a100-gpuq dgx mig40 mig20 h100 b200)" >&2; exit 1 ;;
    esac
    part="${GPU_PARTITION:-$part}"; gres="${GPU_GRES:-$gres}"; qos="${GPU_QOS:-$qos}"
    local hours mem=32G
    case "$1" in
        all) hours=$t_all ;; shard) hours=$t_shard ;; pca) hours=1 ;; finish) hours=4; mem=64G ;;
    esac
    hours="${GPU_HOURS:-$hours}"
    echo "--partition=$part --qos=$qos --gres=gpu:${gres:+$gres:}1 --cpus-per-task=$cpus --mem=$mem --time=$(printf '0-%02d:00:00' "$hours") --open-mode=append ${requeue:+--requeue}"
}
# fp16 + a per-series resume key for the GPU= series (embed.slurm / collection_preproc.py read these)
EMB_ENV=""
[[ -n "${GPU:-}" ]] && EMB_ENV=",EMBED_FP16=${EMBED_FP16:-1},EMBED_TAG=${GPU}"

is_big() { [[ "$1" == msmarco-v2* || "$1" == miracl-en ]]; }

source ./slurm_common.sh
ONLY_IF_MISSING=""   # stages queued only when their outputs are missing (set for SIMULATE=1 below)
if [[ "${SIMULATE:-0}" == 1 ]]; then
    echo "SIMULATE=1: simulated PIR (pir_app -simulate, every timing -1), results in $RESULTS_DIR"
    for s in prep embed tiptoe coeus; do
        has "$s" && { echo "  (stage $s is not simulated; it is skipped here, run it without SIMULATE)"; STAGES=" ${STAGES/$s/} "; }
    done
    # The tree needs its artifacts (tree-db) and the bins their Bluge index (bins-index). Both are the same for real
    # and simulated runs, so they are queued here too, but only for a dataset where something is missing; the
    # simulated runs then wait for them (afterok). prep_tree.sh skips the B/r/s shapes that already exist.
    has tree && ! has tree-db && STAGES+=" tree-db"
    has bins && ! has bins-index && STAGES+=" bins-index"
    has tree-abl && ! has tree-abl-db && STAGES+=" tree-abl-db"
    ONLY_IF_MISSING=" tree-db bins-index tree-abl-db "
fi
only_if_missing() { [[ "$ONLY_IF_MISSING" == *" $1 "* ]]; }
# upstream_missing <file>: true if the file comes from prep/embed (which SIMULATE=1 never queues), not tree-db/bins-index
upstream_missing() { [[ "$1" == *_embed_f32.npy || "$1" == */num_docs.txt || "$1" == */corpus.jsonl || "$1" == */queries*.jsonl || "$1" == */qrels/* ]]; }
LIST_DIR="logs/lists/$(date +%Y%m%d_%H%M%S)"   # CONFIG_LIST files, kept so you can see what each array runs
mkdir -p "$LIST_DIR"
# Configs a job in the queue already covers are skipped (slurm_common.sh queued_dirs), so re-running this after a
# fix only submits what's missing. Worked out once here; run_me.sh passes its own QUEUED_FILE.
export QUEUED_FILE="${QUEUED_FILE:-$LIST_DIR/queued.tsv}"
[[ -f "$QUEUED_FILE" ]] || queued_dirs > "$QUEUED_FILE"
if grep -q '^?' "$QUEUED_FILE"; then
    echo "NOTE: can't tell which configs these queued arrays run (no CONFIG_LIST in sacct's SubmitLine), so nothing is"
    echo "      submitted for their method + dataset until they leave the queue:"
    awk -F'\t' '$1 == "?" { print "        " $2 " " $3 " (job " $4 ")" }' "$QUEUED_FILE" | sort -u
fi

# true if any of these upstream jobs is being queued now (their outputs don't exist yet, so don't check inputs)
inputs_pending() { [[ -n "$(echo $1)" ]]; }

# pacmann_todo <dataset> -> slurm --array list (e.g. "0-3,7,9-71") of the configs still to run; the grid and its
# order come from run_pacmann.slurm --list (task i = line i+1). FORCE=1 lists every config.
PACMANN_GRID="${PACMANN_GRID:-g4}"   # job-name tag of the run_pacmann.slurm grid (queued_dirs decodes tasks by it)
pacmann_todo() {
    local d=$1 i dd k st nb od res="${RESULTS_DIR:-/scratch/${USER:-$(id -un)}/results}" idx=()
    load_queued
    while read -r i dd k st nb; do
        od="$res/pacmann_${dd}_k${k}_steps${st}_neighb${nb}${BATCH_SFX}"
        [[ -z "${FORCE:-}" && -s "$od/metadata.json" ]] && continue
        is_queued pacmann "$dd" "$od" && continue
        idx+=("$i")
    done < <(PACMANN_GRID="$PACMANN_GRID" PACMANN_DATASETS="$d" SLURM_SUBMIT_DIR="$PWD" bash run_pacmann.slurm --list)
    printf '%s\n' "${idx[@]}" | awk 'NF { if ($1 == p + 1 && c) { p = $1; next }
        if (c) out = out (s == p ? s : s "-" p) ","; s = p = $1; c = 1 }
        END { if (c) out = out (s == p ? s : s "-" p); print out }'
}
pacmann_count() { awk -v a="$1" 'BEGIN { n = split(a, P, ","); for (i = 1; i <= n; i++) { split(P[i], r, "-"); t += (r[2] == "" ? 1 : r[2] - r[1] + 1) } print t }'; }

# submit_groups <method> <dataset> <plan file> <dependencies> <script for normal> <script for bigmem>
GROUP_JIDS=""   # the job ids the last submit_groups call submitted
declare -A SHAPE_JID=()   # tree: "B r s" -> <array>_<task> of the shape's first config this run (its table build)
submit_groups() {   # submit_groups method dataset plan deps normal_script big_script [list prefix]
    local method=$1 d=$2 plan=$3 deps=$4 s_normal=$5 s_big=$6 gb min n f chunk=${MAX_ARRAY:-1000} off
    local prefix="${7:-${method}_${d}}"
    local total; total=$(grep -c . "$plan" || true)
    GROUP_JIDS=""
    while read -r gb min n f; do
        case $gb in
            missing) echo "  $method  SKIPPED $min of $total configs: inputs not there yet (first missing: $n)"; continue ;;
            over)    echo "  $method  SKIPPED $min configs: estimated above ${MEM_BUCKETS##* } GB"; continue ;;
            done)    echo "  $method  SKIPPED $min of $total configs: already finished (metadata.json; FORCE=1 reruns them)"; continue ;;
            queued)  echo "  $method  SKIPPED $min of $total configs: a job in the queue already runs them"; continue ;;
        esac
        if [[ -n "${MAX_GB:-}" ]] && (( ${gb%.*} > MAX_GB )); then   # MAX_GB=n: leave the biggest configs for later
            echo "  $method  SKIPPED $n configs: estimated ${gb}G, above MAX_GB=$MAX_GB"; continue
        fi
        local part script cpus=$CPUS limit=0
        [[ $method == tree || $method == treeabl ]] && { cpus=$TREE_CPUS; throttled "$d" && limit=$TREE_MAX_RUNNING; }
        part=$(partition_for "$gb"); [[ $part == normal ]] && script=$s_normal || script=$s_big
        for (( off = 0; off < n; off += chunk )); do
            local m=$(( n - off < chunk ? n - off : chunk )) jid adeps="$deps" throttle=""
            if (( limit > 0 )); then   # TREE_MAX_RUNNING: %N, and wait for the previous tree array to end
                throttle="%$limit"; [[ -n "$TREE_TAIL" ]] && adeps+=" any:$TREE_TAIL"
            fi
            jid=$(submit "$adeps" --export=ALL,CONFIG_LIST="$f",ARRAY_OFFSET=$off --array=0-$((m - 1))$throttle \
                 --partition="$part" --mem="${gb}G" --time="$(slurm_time "$min")" --cpus-per-task="$cpus" \
                 --job-name="${method}_${d}_${gb}G$SFX" "$script")
            # which list + offset this array runs, so queued_dirs (slurm_common.sh) can map its tasks to configs
            [[ -n "${DRY_RUN:-}" ]] || printf '%s\t%s\t%s\n' "$jid" "$f" "$off" >> "$SUBMITTED_FILE"
            if [[ $method == tree ]]; then   # list lines: dataset B r s L q c ...
                local _d _b _r _s _x _t=0   # _t = array task index of the line
                while read -r _d _b _r _s _x; do
                    [[ -n "$_s" && -z "${SHAPE_JID["$_b $_r $_s"]:-}" ]] && SHAPE_JID["$_b $_r $_s"]="${jid}_$_t"
                    _t=$((_t + 1))
                done < <(sed -n "$((off + 1)),$((off + m))p" "$f")
            fi
            echo "  $method  $jid (${gb}G ${min}min $part: $m configs, $(basename "$f")${throttle:+, at most ${limit} at once, after ${TREE_TAIL:-nothing}})"
            (( limit > 0 )) && TREE_TAIL=$jid
            GROUP_JIDS+=" $jid"
        done
    done < <(group_plan "$plan" "$LIST_DIR" "$prefix")
}

# submit_dataset <name> [extra dependency] ; sets EMBED_JOB to the job the dataset's embeddings come from
submit_dataset() {
    local d="$1" extra="${2:-}" prep="" embed="" treedb="" binsidx="" abldb=""
    echo "== $d"

    # a msmarco-v2 subsample's "prep" copies the full set's embedding rows, so it's part of its embed stage too
    if has prep || { has embed && [[ "$d" =~ ^msmarco-v2-[0-9]+m$ ]]; }; then
        prep=$(submit "$extra" --export=ALL,DATASET="$d" --job-name="prep_$d$SFX" datasets/prep_datasets.slurm)
        echo "  prep     $prep"
    fi

    embed="$prep $extra"
    local pfx="$d"; [[ "$d" == trec-covid ]] && pfx=trec
    if has embed && [[ -f "$DATASETS_ROOT/$d/${pfx}_corpus_embed_f32.npy.done" ]]; then
        echo "  embed    already done ($d/${pfx}_corpus_embed_f32.npy.done), not queued"
    elif has embed && [[ ! "$d" =~ ^msmarco-v2-[0-9]+m$ ]]; then   # subsamples copy the full set's embeddings
        if [[ "$d" == "msmarco-v2" || "$d" == "miracl-en" ]]; then
            local n=${NUM_SHARDS:-$([[ "$d" == miracl-en ]] && echo 8 || echo 24)} pca shards
            pca=$(submit "$prep $extra" --export=ALL,DATASET="$d",MODE=pca,NUM_SHARDS=$n$EMB_ENV --time=0-02:00:00 \
                  $(gpu_args pca) --job-name="pca_$d$SFX" datasets/embed.slurm)
            shards=$(submit "$pca" --export=ALL,DATASET="$d",MODE=shard,NUM_SHARDS=$n$EMB_ENV --array=0-$((n - 1)) \
                  $(gpu_args shard) --job-name="emb_$d$SFX" datasets/embed.slurm)
            embed=$(submit "$shards" --export=ALL,DATASET="$d",MODE=finish,NUM_SHARDS=$n$EMB_ENV --time=0-06:00:00 \
                  $(gpu_args finish) --job-name="merge_$d$SFX" datasets/embed.slurm)
            echo "  embed    pca=$pca shards=$shards merge=$embed"
        else
            embed=$(submit "$prep $extra" --export=ALL,DATASET="$d"$EMB_ENV $(gpu_args all) --job-name="emb_$d$SFX" \
                  datasets/embed.slurm)
            echo "  embed    $embed"
        fi
    fi
    EMBED_JOB="$embed"

# True (return 0) if dataset $1 has at least one bins config still to run (no metadata.json and not queued).
# Prevents bins-index from rebuilding an auto-cleaned Bluge index when every bins run is already finished.
bins_has_todo() {
    local d=$1 ds k bs dpb vec od
    [[ -n "${FORCE:-}" ]] && return 0
    load_queued
    while read -r ds k bs dpb vec; do
        [[ -n "$ds" ]] || continue
        od=$(bins_out_dir "$ds" "$k" "$bs" "$dpb" "$vec")
        [[ -s "$od/metadata.json" ]] && continue
        is_queued bins "$ds" "$od" && continue
        return 0
    done < <({ BINS_DATASETS="$d" SLURM_SUBMIT_DIR="$PWD" bash run_bins_low.slurm --list-raw 2>/dev/null
               BINS_DATASETS="$d" SLURM_SUBMIT_DIR="$PWD" bash run_bins_high.slurm --list-raw 2>/dev/null; })
    return 1
}

# True (return 0) if dataset $1 has at least one tree config still to run (no metadata.json and not queued).
tree_has_todo() {
    local d=$1 _ ds B r s L q c od tag res="${RESULTS_DIR:-/scratch/${USER:-$(id -un)}/results}"
    [[ -n "${FORCE:-}" ]] && return 0
    load_queued
    tag=$(tree_cuckoo_tag "$d")
    while read -r _ ds B r s L q c; do
        [[ -n "$ds" ]] || continue
        B=${B#B=}; r=${r#r=}; s=${s#s=}; L=${L#L=}; q=${q#q=}; c=${c#c=}
        od="$res/${tag}tree_grid_${ds}_b${B}_r${r}_s${s}_L${L}_q${q}_c${c}_k10${BATCH_SFX}"
        [[ -s "$od/metadata.json" ]] && continue
        is_queued tree "$ds" "$od" && continue
        return 0
    done < <(DATASET="$d" SWEEP="${SWEEP:-all}" bash tree_sweep_grid.sh --list 2>/dev/null)
    return 1
}

    local tdb_miss="" bidx_miss=""
    if has tree-db && only_if_missing tree-db; then
        if has tree && ! tree_has_todo "$d"; then
            echo "  tree-db  skipped (all tree configs for $d are done or queued)"
        else
            tdb_miss=$(DATASET="$d" SWEEP="${SWEEP:-all}" bash tree_sweep_grid.sh --missing 2>/dev/null || true)
            if [[ -z "$tdb_miss" ]]; then
                echo "  tree-db  artifacts all there, not queued"
            elif upstream_missing "$tdb_miss"; then
                echo "  tree-db  NOT queued: $tdb_miss is missing, which comes from prep/embed (run those without SIMULATE)"
                tdb_miss=""
            fi
        fi
    fi
    if has bins-index && only_if_missing bins-index; then
        if has bins && ! bins_has_todo "$d"; then
            echo "  bins-index skipped (all bins configs for $d are done or queued)"
        else
            bidx_miss=$(bins_missing "$d")
            if [[ -z "$bidx_miss" ]]; then
                echo "  bins-index already built, not queued"
            elif upstream_missing "$bidx_miss"; then
                echo "  bins-index NOT queued: $bidx_miss is missing, which comes from prep/embed (run those without SIMULATE)"
                bidx_miss=""
            fi
        fi
    fi

    local qj=""
    if has tree-db && { ! only_if_missing tree-db || [[ -n "$tdb_miss" ]]; } && qj=$(job_queued "treedb_$d$SFX") && [[ -n "$qj" ]]; then
        treedb=$qj
        echo "  tree-db  job $qj (treedb_$d$SFX) is already queued or running: not queued again, later stages wait for it"
    elif has tree-db && { ! only_if_missing tree-db || [[ -n "$tdb_miss" ]]; }; then
        [[ -n "$tdb_miss" ]] && echo "  tree-db  queued because $tdb_miss is missing"
        # sized by treedb_model / the measured builds (slurm_common.sh), not the old flat 120 GB or 1000 GB
        # Keyed by workers + doc order (W12_kmeans): a k-means build (tree_main_order) holds every embedding and runs
        # the postings pass twice, so a corpus-order measurement says little about it. The model is a floor: a build
        # that only added a shape or two logs a short time, which must not size the next full rebuild.
        local tw="${WORKERS:-$(is_big "$d" && echo 12 || echo 16)}" te tg tm tsrc tmod ttag=""
        [[ $(tree_main_order "$d") != main ]] && ttag="_$(tree_main_order "$d")"
        load_usage
        tmod=$(treedb_model "$d" "$tw")
        te=$(_estimate_resources treedb "$d" "W$tw$ttag" $tmod)
        te=$(awk -v e="$te" -v m="$tmod" 'BEGIN { split(e, a, " "); split(m, b, " ")
            g = a[1] + 0; t = a[2] + 0; s = a[3]; if (b[1] + 0 > g) { g = b[1]; s = s "+model-floor" }
            if (b[2] + 0 > t) { t = b[2]; if (s !~ /floor/) s = s "+model-floor" }; printf "%s %d %s\n", g, t, s }')
        read -r tg tm tsrc <<< "$te"
        tg=$(mem_bucket "$tg"); [[ $tg == over ]] && tg=${MEM_BUCKETS##* }
        tm=$(time_bucket "$tm")
        treedb=$(submit "$embed" --export=ALL,DATASET="$d",SWEEP="${SWEEP:-all}",WORKERS="$tw",CFG_TAG="$ttag" \
                 --partition="$(partition_for "$tg")" --mem="${tg}G" --time="$(slurm_time "$tm")" \
                 --job-name="treedb_$d$SFX" datasets/tree_artifacts.slurm)
        echo "  tree-db  $treedb (${tg}G ${tm}min, $tsrc)"
    fi

    if has tree-abl-db; then
        local abl_n abl_miss
        abl_n=$(DATASET="$d" bash tree_ablation_grid.sh --count 2>/dev/null | grep -oE '^[0-9]+' || echo 0)
        abl_miss=$(DATASET="$d" bash tree_ablation_grid.sh --missing 2>/dev/null || true)
        if (( abl_n == 0 )); then
            echo "  tree-abl-db  $d is not in the tree ablation (tree_ablation_grid.sh), not queued"
        elif only_if_missing tree-abl-db && [[ -z "$abl_miss" ]]; then
            echo "  tree-abl-db  artifacts all there, not queued"
        elif qj=$(job_queued "treeabldb_$d$SFX") && [[ -n "$qj" ]]; then
            abldb=$qj
            echo "  tree-abl-db  job $qj (treeabldb_$d$SFX) is already queued or running: not queued again, tree-abl waits for it"
        else
            [[ -n "$abl_miss" ]] && echo "  tree-abl-db  queued because $abl_miss is missing"
            # a postings pass per reordered order (like tree-db) + k-means + BM25 postings: sized from the treedb model,
            # x3 time, at least 48 GB (k-means and the Stage 3 reorder hold msmarco's 8.8M x 192 float embeddings,
            # ~6.8 GB, a few times); measured builds (usage method treeabldb) replace it
            local aw="${WORKERS:-16}" ae ag am asrc ans
            # keyed by the number of reordered shapes to build: a build of 1 shape says little about one of 5
            ans=$(DATASET="$d" bash tree_ablation_grid.sh --needs 2>/dev/null | awk '$1 == "order" && $3 != "-"' | wc -l)
            load_usage
            ae=$(_estimate_resources treeabldb "$d" "W${aw}_n$ans" $(treedb_model "$d" "$aw" | awk '{ g = $1 < 48 ? 48 : $1; print g, $2 * 3 }'))
            read -r ag am asrc <<< "$ae"
            ag=$(mem_bucket "$ag"); [[ $ag == over ]] && ag=${MEM_BUCKETS##* }
            am=$(time_bucket "$am")
            abldb=$(submit "$treedb $embed" --export=ALL,DATASET="$d",WORKERS="$aw",PREP_SCRIPT=datasets/prep_tree_ablation.sh,USAGE_METHOD=treeabldb,CFG_TAG="_n$ans" \
                    --partition="$(partition_for "$ag")" --mem="${ag}G" --time="$(slurm_time "$am")" --cpus-per-task="$aw" \
                    --job-name="treeabldb_$d$SFX" datasets/tree_artifacts.slurm)
            echo "  tree-abl-db  $abldb (${ag}G ${am}min, $asrc)"
        fi
    fi

    if has bins-index && { ! only_if_missing bins-index || [[ -n "$bidx_miss" ]]; } && qj=$(job_queued "binsidx_$d$SFX") && [[ -n "$qj" ]]; then
        binsidx=$qj
        echo "  bins-index job $qj (binsidx_$d$SFX) is already queued or running: not queued again, bins waits for it"
    elif has bins-index && { ! only_if_missing bins-index || [[ -n "$bidx_miss" ]]; }; then
        [[ -n "$bidx_miss" ]] && echo "  bins-index queued because $bidx_miss is missing"
        local big=()
        is_big "$d" && big=(--partition=bigmem --mem=500G)
        binsidx=$(submit "$prep $extra" --export=ALL,DATASET="$d" "${big[@]}" --job-name="binsidx_$d$SFX" \
                  datasets/bins_index.slurm)
        echo "  bins-index $binsidx"
    fi

    if has bins; then
        # every config of both tiers, estimated (measured usage if any, else the model in slurm_common.sh), split
        # into one array per (memory, time) bucket: <=100 GB -> run_bins_low.slurm on normal, else run_bins_high on bigmem
        local plan="$LIST_DIR/bins_${d}.plan"
        { BINS_DATASETS="$d" SLURM_SUBMIT_DIR="$PWD" bash run_bins_low.slurm --list-raw
          BINS_DATASETS="$d" SLURM_SUBMIT_DIR="$PWD" bash run_bins_high.slurm --list-raw; } \
            | CHECK_INPUTS=$(inputs_pending "$prep $embed $binsidx" && echo 0 || echo 1) bins_plan > "$plan"
        submit_groups bins "$d" "$plan" "$embed $binsidx" run_bins_low.slurm run_bins_high.slurm
    fi

    if has pacmann; then
        # only the configs without a metadata.json that no queued job covers (task i = config i of the grid)
        local n big=() todo
        n=$(PACMANN_GRID="$PACMANN_GRID" count_of PACMANN_DATASETS="$d" run_pacmann.slurm)
        todo=$(pacmann_todo "$d")
        if [[ "${SIMULATE:-0}" == 1 ]]; then
            # simulated: no hints, sized from the dataset (slurm_common.sh pacmann_sim_model), not the 120 GB / 5 h default
            local pg pm; read -r pg pm <<< "$(pacmann_sim_model "$d")"
            pg=$(mem_bucket "$pg"); pm=$(time_bucket "$pm")
            big=(--partition="$(partition_for "$pg")" --mem="${pg}G" --time="$(slurm_time "$pm")")
        elif is_big "$d"; then
            big=(--partition=bigmem --mem=1500G)
        else
            # real: sized from the measured real runs (slurm_common.sh pacmann_real_model), not the flat 120 GB / 5 h
            local pg pm; read -r pg pm <<< "$(pacmann_real_model "$d")"
            pg=$(mem_bucket "$pg"); pm=$(time_bucket "$pm")
            big=(--partition="$(partition_for "$pg")" --mem="${pg}G" --time="$(slurm_time "$pm")")
        fi
        if [[ -z "$todo" ]]; then
            echo "  pacmann  SKIPPED: all $n configs finished or already queued"
        else
            local pdeps="$embed" pthrottle="" pjid
            if (( PACMANN_MAX_RUNNING > 0 )) && throttled "$d"; then   # %N, and wait for the previous throttled pacmann array
                pthrottle="%$PACMANN_MAX_RUNNING"; [[ -n "$PACMANN_TAIL" ]] && pdeps+=" any:$PACMANN_TAIL"
            fi
            pjid=$(submit "$pdeps" --export=ALL,PACMANN_DATASETS="$d",PACMANN_GRID="$PACMANN_GRID" --array="$todo$pthrottle" "${big[@]}" --cpus-per-task="$CPUS" \
                 --job-name="pacmann_${d}_$PACMANN_GRID$SFX" run_pacmann.slurm)
            echo "  pacmann  $pjid ($(pacmann_count "$todo") of $n tasks: $todo${pthrottle:+, at most $PACMANN_MAX_RUNNING at once, after ${PACMANN_TAIL:-nothing}})"
            (( PACMANN_MAX_RUNNING > 0 )) && throttled "$d" && PACMANN_TAIL=$pjid
        fi
    fi

    if has tree; then
        # every config of the sweep, estimated and split by (memory, time) like bins; one script for both partitions
        local plan="$LIST_DIR/tree_${d}.plan"
        ( DATASET="$d" SWEEP="${SWEEP:-all}" CHECK_INPUTS=$(inputs_pending "$prep $embed $treedb" && echo 0 || echo 1) \
            bash tree_sweep_grid.sh --plan ) > "$plan"
        # Shared Cuckoo cache (tree_plan): the configs that build a shape's tables, and those whose shape is already
        # cached, go first; the rest of each uncached shape are sized as cache hits and wait for the build jobs
        # (afterany). Different list prefixes: group_plan rewrites its list files, and queued jobs still read theirs.
        # Each waiting config depends only on ITS shape's build task (afterany:<array>_<task>; 2026-12-04: waiting on
        # every build array of the dataset held ~350 fever configs behind a few 2-day builds of other shapes).
        awk '$(NF-1) !~ /^after:/' "$plan" > "$plan.first"
        awk '$(NF-1) ~ /^after:/' "$plan" > "$plan.after"
        SHAPE_JID=()
        submit_groups tree "$d" "$plan.first" "$treedb $embed" run_tree_pir_old.slurm run_tree_pir_old.slurm "tree_${d}"
        if [[ -s "$plan.after" ]]; then
            echo "  tree     $(grep -c . "$plan.after") configs of shapes being built now: sized as cache hits, each after its own shape's build task"
            local sk j aline ab ar as
            rm -f "$plan.after".by_*
            while read -r aline; do   # split by the build array of the shape (none: its build wasn't submitted now)
                read -r _ ab ar as _ <<< "$aline"
                j=${SHAPE_JID["$ab $ar $as"]:-none}
                echo "$aline" >> "$plan.after.by_$j"
            done < "$plan.after"
            for sk in "$plan.after".by_*; do
                j=${sk##*.by_}
                local dep=""; [[ $j != none ]] && dep=" any:$j"
                submit_groups tree "$d" "$sk" "$treedb $embed$dep" run_tree_pir_old.slurm run_tree_pir_old.slurm "tree_${d}_after_$j"
            done
        fi
    fi

    if has tree-abl; then
        # the ablation grid (tree_ablation_grid.sh), planned and grouped like the tree; job names treeabl_<d>_...
        local aplan="$LIST_DIR/treeabl_${d}.plan"
        ( DATASET="$d" CHECK_INPUTS=$(inputs_pending "$prep $embed $treedb $abldb" && echo 0 || echo 1) \
            bash tree_ablation_grid.sh --plan ) > "$aplan"
        if [[ ! -s "$aplan" ]]; then
            echo "  tree-abl $d is not in the tree ablation (tree_ablation_grid.sh), nothing to run"
        else
            awk '$(NF-1) !~ /^after:/' "$aplan" > "$aplan.first"
            awk '$(NF-1) ~ /^after:/' "$aplan" > "$aplan.after"
            submit_groups treeabl "$d" "$aplan.first" "$treedb $abldb" run_tree_pir_old.slurm run_tree_pir_old.slurm "treeabl_${d}"
            local abl_build_jids="$GROUP_JIDS"
            if [[ -s "$aplan.after" ]]; then
                local aany="" j
                for j in $abl_build_jids; do aany+=" any:$j"; done
                echo "  treeabl  $(grep -c . "$aplan.after") configs of shapes being built now: sized as cache hits, after${aany:- (no build jobs submitted)}"
                submit_groups treeabl "$d" "$aplan.after" "$treedb $abldb$aany" run_tree_pir_old.slurm run_tree_pir_old.slurm "treeabl_${d}_after"
            fi
        fi
    fi

    local breal="${BASELINES_REAL:-0}"
    if [[ "$breal" == 1 ]] && { has tiptoe || has coeus; }; then
        if [[ "$d" == msmarco-v2* ]]; then
            echo "  tiptoe/coeus  real runs are never queued on $d (days per config); simulated results stay"
        else
            local nobin=""
            has tiptoe && [[ ! -x ./pir_app_tiptoe ]] && nobin+=" ./pir_app_tiptoe"
            has coeus && [[ ! -x "${COEUS_OPT2_BIN:-$HOME/opt/src/Coeus_artifact/matmult/bin/opt2}" ]] && nobin+=" Coeus' opt2"
            if [[ -n "$nobin" ]]; then
                echo "  tiptoe/coeus  NOT queued: missing$nobin (sbatch build_baselines.slurm once, then rerun)"
                breal=skip
            fi
        fi
    fi
    if has tiptoe && [[ "$breal" == 1 && "$d" != msmarco-v2* ]]; then
        # REAL Tiptoe: the kmeans/db stages as below (they skip DBs that exist), then pir_app_tiptoe per config. Each run
        # builds the SimplePIR hints (unsquished DB ~8 B x docs x 2 x 192, ~2.5x that at peak) and fetches one ~35 MB
        # token per query: ~3 s/query on scifact (all 1109 queries), more as the hint grows on the big sets (capped at
        # 1000 queries there, run_tiptoe.slurm MAXQ). Rough first estimates; a timeout shows up as crashed in check_runs.sh.
        local tk td n miss docs mem t
        miss=$(env MODE=real TIPTOE_DATASETS="$d" SLURM_SUBMIT_DIR="$PWD" bash run_tiptoe.slurm --missing 2>/dev/null || echo 1)
        if [[ "$miss" == 0 ]]; then
            echo "  tiptoe   every config has a real result, nothing queued"
        else
            docs=$(dataset_docs "$d")
            mem=$(( (8 + docs * 7680 / 1000000000 + 7) / 8 * 8 ))   # GB, rounded up to 8
            t=0-12:00:00; [[ "$d" == scifact ]] && t=0-03:00:00
            ttcount() { env MODE=real TIPTOE_DATASETS="$d" TIPTOE_STAGE=$1 SLURM_SUBMIT_DIR="$PWD" bash run_tiptoe.slurm --count 2>/dev/null | grep -oE '^[0-9]+' || echo 0; }
            tk=$(submit "$embed" --export=ALL,MODE=real,TIPTOE_DATASETS="$d",TIPTOE_STAGE=kmeans --array=0-$(( $(ttcount kmeans) - 1 )) \
                 --time=0-04:00:00 --job-name="tiptoekm_$d$SFX" run_tiptoe.slurm)
            td=$(submit "$tk" --export=ALL,MODE=real,TIPTOE_DATASETS="$d",TIPTOE_STAGE=db --array=0-$(( $(ttcount db) - 1 )) \
                 --time=0-03:00:00 --job-name="tiptoedb_$d$SFX" run_tiptoe.slurm)
            n=$(ttcount run)
            echo "  tiptoe   REAL: kmeans $tk, db $td, then $(submit "$td" --export=ALL,MODE=real,TIPTOE_DATASETS="$d",TIPTOE_STAGE=run \
                 --array=0-$((n - 1))%16 --mem=${mem}G --time=$t --constraint=amd --job-name="tiptoe_$d$SFX" run_tiptoe.slurm) ($miss of $n configs need a real run, ${mem}G, $t each)"
        fi
    elif has tiptoe && [[ "$breal" == 0 ]]; then
        # chained stages (each afterok on the one before), so no task holds an allocation waiting on another's lock:
        #   small sets: kmeans (1 per DPC) -> db (1 per DB) -> run (1 per config, simulation only)
        #   msmarco-v2*: kmeans (1 per cluster count) -> run (1 per DB: bundling + its 4 simulations)
        # Limits from the logs: one fever DB bundles in ~45 min, a simulation takes minutes.
        local tk td n
        if [[ "$d" == msmarco-v2* ]]; then
            local t=0-06:00:00; [[ "$d" == msmarco-v2 ]] && t=0-12:00:00   # 138M docs: assignment + bundling ~2-4 h+
            v2count() { env TIPTOE_V2_DATASETS="$d" TIPTOE_STAGE=$1 SLURM_SUBMIT_DIR="$PWD" bash run_tiptoe_msmarco_v2.slurm --count 2>/dev/null | grep -oE '^[0-9]+' || echo 0; }
            tk=$(submit "$embed" --export=ALL,TIPTOE_V2_DATASETS="$d",TIPTOE_STAGE=kmeans --array=0-$(( $(v2count kmeans) - 1 )) \
                 --time=$t --job-name="tiptoekm_$d$SFX" run_tiptoe_msmarco_v2.slurm)
            n=$(v2count run)
            echo "  tiptoe   kmeans $tk, then $(submit "$tk" --export=ALL,TIPTOE_V2_DATASETS="$d",TIPTOE_STAGE=run \
                 --array=0-$((n - 1))%8 --time=$t --job-name="tiptoe_$d$SFX" run_tiptoe_msmarco_v2.slurm) ($n DBs x 4 configs)"
        else
            ttcount() { env TIPTOE_DATASETS="$d" TIPTOE_STAGE=$1 SLURM_SUBMIT_DIR="$PWD" bash run_tiptoe.slurm --count 2>/dev/null | grep -oE '^[0-9]+' || echo 0; }
            tk=$(submit "$embed" --export=ALL,TIPTOE_DATASETS="$d",TIPTOE_STAGE=kmeans --array=0-$(( $(ttcount kmeans) - 1 )) \
                 --time=0-04:00:00 --job-name="tiptoekm_$d$SFX" run_tiptoe.slurm)
            td=$(submit "$tk" --export=ALL,TIPTOE_DATASETS="$d",TIPTOE_STAGE=db --array=0-$(( $(ttcount db) - 1 )) \
                 --time=0-03:00:00 --job-name="tiptoedb_$d$SFX" run_tiptoe.slurm)
            n=$(ttcount run)
            echo "  tiptoe   kmeans $tk, db $td, then $(submit "$td" --export=ALL,TIPTOE_DATASETS="$d",TIPTOE_STAGE=run \
                 --array=0-$((n - 1))%64 --time=0-01:00:00 --job-name="tiptoe_$d$SFX" run_tiptoe.slurm) ($n configs)"
        fi
    fi

    if has coeus && [[ "$breal" != 0 ]]; then
        if [[ "$breal" == 1 && "$d" != msmarco-v2* ]]; then
            # Coeus with server time: same answers/bytes + opt2 (single-threaded, ~16 s per 8192x8192 block). The prep job
            # also runs the opt2 calibration once; scifact runs opt2 at its real (R, C) (<= 4 GiB of NTT plaintexts).
            local n miss cprep
            miss=$(env COEUS_TIMING=1 COEUS_DATASETS="$d" SLURM_SUBMIT_DIR="$PWD" bash run_coeus.slurm --missing 2>/dev/null || echo 1)
            if [[ "$miss" == 0 ]]; then
                echo "  coeus    every config has a result with server time, nothing queued"
            else
                n=$(count_of COEUS_DATASETS="$d" run_coeus.slurm)
                cprep=$(submit "$embed" --export=ALL,COEUS_TIMING=1,COEUS_DATASETS="$d",COEUS_STAGE=prep --array=0 --time=0-04:00:00 --constraint=amd \
                        --job-name="coeusprep_$d$SFX" run_coeus.slurm)
                echo "  coeus    REAL (opt2 timing): prep $cprep, then $(submit "$cprep" --export=ALL,COEUS_TIMING=1,COEUS_DATASETS="$d" \
                     --array=0-$((n - 1)) --time=0-02:00:00 --constraint=amd --job-name="coeus_$d$SFX" run_coeus.slurm) ($miss of $n configs to do)"
            fi
        fi
    elif has coeus; then
        # A prep job tokenises the corpus once (COEUS_STAGE=prep, cached); every F/tf/k config then only builds its
        # postings (~12 B per (doc, term): ~5 GB on msmarco, ~50 GB on msmarco-v2) and fails if the cache is missing.
        local n prep_res=(--time=0-04:00:00) run_res=(--time=0-02:00:00) cprep
        n=$(count_of COEUS_DATASETS="$d" run_coeus.slurm)
        case $d in
            msmarco-v2)     prep_res=(--mem=120G --time=2-00:00:00); run_res=(--mem=120G --time=0-12:00:00) ;;
            msmarco-v2-*)   prep_res=(--mem=64G --time=1-00:00:00);  run_res=(--mem=64G --time=0-06:00:00) ;;
        esac
        cprep=$(submit "$embed" --export=ALL,COEUS_DATASETS="$d",COEUS_STAGE=prep --array=0 "${prep_res[@]}" \
                --job-name="coeusprep_$d$SFX" run_coeus.slurm)
        echo "  coeus    prep $cprep, then $(submit "$cprep" --export=ALL,COEUS_DATASETS="$d" --array=0-$((n - 1)) \
             "${run_res[@]}" --job-name="coeus_$d$SFX" run_coeus.slurm) ($n configs)"
    fi
}

[[ $# -gt 0 ]] || { sed -n 2,37p "$0"; exit 1; }
needs_app() { has bins-index || has bins || has pacmann || has tree || has tree-abl; }
[[ -x ./pir_app || -n "${DRY_RUN:-}" ]] || ! needs_app || echo "WARNING: ./pir_app not found, run build.sh before the run jobs start" >&2

for d in "$@"; do
    if [[ "$d" == "msmarco-v2-all" ]]; then
        submit_dataset msmarco-v2
        full="$EMBED_JOB"
        for sub in msmarco-v2-25m msmarco-v2-50m msmarco-v2-100m; do
            submit_dataset "$sub" "$full"
        done
    else
        submit_dataset "$d"
    fi
done
echo "Queued. Watch with: squeue -u \$USER"
