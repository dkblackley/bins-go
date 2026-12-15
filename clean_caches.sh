#!/bin/bash
# clean_caches.sh: delete caches nothing will use again. run_me.sh runs it (DO_IT=1) after it has resubmitted.
#
#   bash clean_caches.sh                 # dry run: what it would delete and how much (changes nothing)
#   DO_IT=1 bash clean_caches.sh         # delete finished/unused caches
#   FORCE=1 bash clean_caches.sh         # dry run: ALL program-built caches regardless of waiting configs
#   FORCE=1 DO_IT=1 bash clean_caches.sh # delete ALL program-built caches (cuckoo_cache*, pac, temp_storage);
#                                          NEVER touches results*, datasets/, data/, index_*, or indexes/
#   REAL=1 ...                           # judge "finished" by the real runs' results (default: the simulated ones)
#   CLEAN_ONLY=tree ...                  # only the tree caches (sections 1 and 1b), not the PACMANN graph files
#   CLEAN_SELF=<jobid>_<task> ...        # don't count this array task as queued/running (a tree job cleaning up as
#                                          it ends: its own config is finished, its metadata.json written)
# Every tree job (run_tree_pir_old.slurm) runs it at its end with DO_IT=1 CLEAN_ONLY=tree, REAL=1 for a real run.
#
# 1. Tree Cuckoo cache, cuckoo_cache/<dataset>/<shape>/shared/ (one per B/r/s, every config of the shape mmaps it):
#    deleted once EVERY config of that shape in the tree grid (tree_sweep_grid.sh --list, SWEEP=all) has a
#    metadata.json in this mode's results folder and no pending/running job covers any of them. Shapes no longer in the
#    grid count as finished. A dataset with a queued tree array whose configs can't be worked out keeps everything.
#    msmarco_original/ (the collaborator's layout) is judged like msmarco. <dataset>_kmeans/ holds the main grid's tables
#    on the k-means doc order (tree_main_order); <dataset>/ is then only kept for queued ablation configs on it. Other folders (scifact's ablation grid/,
#    old task_*/) are left alone: clean_cuckoo_cache.sh handles those.
#    The tree ablation (tree_ablation_grid.sh) counts too: a shape stays while a queued / running ablation config on the
#    main doc order (clustered, bm25final) uses it (an unsubmitted one doesn't keep it: its first job rebuilds it).
# 1b. Tree ablation Cuckoo cache of the reordered variants, cuckoo_cache_abl/<dataset>_<order>/<shape>/shared/: the
#    same rule over that order's ablation configs (random, kmeans, *-bm25final on them; centroid uses no tables).
#    The ablation artifacts themselves (<data>/abl/) are kept.
# 2. PACMANN graph files, /scratch/$USER/pac/<dataset>_corpus_embed_f32_<N>_192_<m>_neigh<m>_step<s>_k<k>{.ngt,
#    _graph.npy}: pir_app never reads them back (it rebuilds the graph every run, Pacmann/private-search.go), so they
#    are deleted unless a pending/running job covers that config. While any pacmann job of the dataset is running,
#    files written in the last 24 h are kept as well.
# "In use" means a queued/running job of EITHER kind (simulated *_sim or real): the caches are shared, and counting
# only one kind deleted the tables and graph files of running real jobs on 2026-12-03. REAL=1 only changes which
# results folder decides "finished".
set -uo pipefail
cd "$(dirname "$0")"
if [[ "${REAL:-0}" == 1 ]]; then export SIMULATE=0; else export SIMULATE=1; fi
source ./slurm_common.sh
RES="${RESULTS_DIR:-/scratch/$USER/results}"
DO="${DO_IT:-}"
FORCE="${FORCE:-0}"
PAC_DIR="${PACMANN_CACHE_DIR:-/scratch/$USER/pac}"
# BatchPIR modes being run (run_me.sh BATCH_MODES; slurm_common.sh PIR_BATCH_MODE): a tree shape's tables are only
# finished when every one of these modes has the config's results (drop / bound folders end in _drop / _bound)
MODE_SFXS=(); for m in ${BATCH_MODES:-drop}; do [[ $m == max ]] && MODE_SFXS+=("") || MODE_SFXS+=("_$m"); done
missing_any_mode() {   # missing_any_mode <folder path without the mode suffix> -> true if some mode has no results
    local x; for x in "${MODE_SFXS[@]}"; do [[ -s "$1$x/metadata.json" ]] || return 0; done; return 1
}
queued_any_mode() {    # queued_any_mode <folder name without the mode suffix>
    local x; for x in "${MODE_SFXS[@]}" _drop _bound ""; do [[ -n "${QNAME[$1$x]:-}" ]] && return 0; done; return 1
}

kb_total=0
del() {   # del <path>: count it and delete it (DO_IT=1)
    local kb; kb=$(du -sk "$1" 2>/dev/null | cut -f1); kb_total=$((kb_total + ${kb:-0}))
    [[ -n "$DO" ]] && rm -rf -- "$1"
    return 0
}

# ---- FORCE=1: wipe ALL program-built runtime caches (cuckoo_cache, cuckoo_cache_abl, pac, temp_storage),
#      regardless of waiting/queued configs or unfinished results. Never touches results*, datasets/, data/, indexes/.
if [[ "$FORCE" == 1 ]]; then
    if command -v squeue >/dev/null 2>&1; then
        n_run=$(squeue -u "$USER" -h -t RUNNING 2>/dev/null | wc -l)
        (( n_run > 0 )) && echo "   WARNING: $n_run job(s) are currently RUNNING in squeue (may be mmap'ing cuckoo_cache or temp_storage)"
    fi
    n_cc=0 n_abl=0 n_pac=0 n_tmp=0
    for ddir in cuckoo_cache/*; do
        [[ -e "$ddir" ]] || continue
        echo "   FORCE $([[ -n "$DO" ]] && echo deleting || echo "would delete"): $ddir"
        del "$ddir"; n_cc=$((n_cc + 1))
    done
    for ddir in cuckoo_cache_abl/*; do
        [[ -e "$ddir" ]] || continue
        echo "   FORCE $([[ -n "$DO" ]] && echo deleting || echo "would delete"): $ddir"
        del "$ddir"; n_abl=$((n_abl + 1))
    done
    if [[ "${CLEAN_ONLY:-}" != tree ]]; then
        if [[ -d "$PAC_DIR" ]]; then
            for f in "$PAC_DIR"/*; do
                [[ -e "$f" ]] || continue
                del "$f"; n_pac=$((n_pac + 1))
            done
        fi
        if [[ -d temp_storage ]]; then
            for f in temp_storage/*; do
                [[ -e "$f" ]] || continue
                del "$f"; n_tmp=$((n_tmp + 1))
            done
        fi
    fi
    verb=$([[ -n "$DO" ]] && echo deleted || echo "would be deleted")
    printf '   FORCE summary: cuckoo_cache=%d, cuckoo_cache_abl=%d, pac=%d, temp_storage=%d (%s)\n' \
        "$n_cc" "$n_abl" "$n_pac" "$n_tmp" "$verb"
    printf '   %s %d GB\n' "$([[ -n "$DO" ]] && echo freed || echo "would free")" $(( kb_total / 1048576 ))
    [[ -n "$DO" ]] || echo "   (dry run: FORCE=1 DO_IT=1 bash clean_caches.sh deletes them)"
    exit 0
fi

command -v squeue >/dev/null || { echo "   no squeue here, caches not checked"; exit 0; }

# folders queued jobs of this mode will write (compared by folder name) and method|dataset pairs we can't map
declare -A QNAME=() QBLOCK=() PACRUN=()
while IFS=$'\t' read -r a b c _; do
    if [[ "$a" == "?" ]]; then QBLOCK["$b|$c"]=1
    elif [[ -n "$a" && ( -z "${CLEAN_SELF:-}" || "$b" != "$CLEAN_SELF" ) ]]; then QNAME["$(basename "$a")"]=1; fi
done < <(RESULTS_DIR=/x SIMULATE=0 queued_dirs 2>/dev/null; RESULTS_DIR=/x SIMULATE=1 queued_dirs 2>/dev/null)
# every running pacmann job counts, simulated or real: the caches are shared by both kinds
while read -r name; do d=${name#pacmann_}; PACRUN["${d%%_*}"]=1; done \
    < <(squeue -u "$USER" -h -t RUNNING -o %j 2>/dev/null | grep '^pacmann_' | sort -u)

# ---- 1. tree Cuckoo cache
n_del=0 n_keep=0
for ddir in cuckoo_cache/*/; do
    [[ -d "$ddir" ]] || continue
    cname=$(basename "$ddir"); d=${cname%_original}
    # <dataset>_<order>/: the main grid on a doc order other than the index's (tree_main_order, slurm_common.sh)
    corder=main
    case $d in *_kmeans) corder=kmeans; d=${d%_kmeans} ;; *_random) corder=random; d=${d%_random} ;; esac
    if [[ -n "${QBLOCK["tree|$d"]:-}" || -n "${QBLOCK["treeabl|$d"]:-}" ]]; then
        echo "   cuckoo_cache/$cname: a queued tree array of $d has configs we can't map, all kept"
        n_keep=$((n_keep + $(ls -d "$ddir"*/shared 2>/dev/null | wc -l))); continue
    fi
    # the main grid uses this folder only if it is on this order; otherwise only the ablation's main-order configs
    # (below) can keep a shape
    grid_here=1; [[ $(tree_main_order "$d") == "$corder" ]] || grid_here=""
    # shape -> number of grid configs still to do (no metadata.json, or a queued job writes it)
    declare -A todo=()
    tag=$(tree_cuckoo_tag "$d")
    clean_sweep="${SWEEP:-all}"; [[ "$clean_sweep" == list ]] && clean_sweep=$([[ "${LEAN_GRID:-0}" == 1 ]] && echo lean || echo all)
    while read -r _ ds B r s L q c; do
        B=${B#B=}; r=${r#r=}; s=${s#s=}; L=${L#L=}; q=${q#q=}; c=${c#c=}
        name="tree_grid_${ds}_b${B}_r${r}_s${s}_L${L}_q${q}_c${c}_k10"
        key="B${B}_r${r}_s${s}"
        # a queued/running job always keeps it (one submitted before the order changed still reads these tables)
        if queued_any_mode "$name" || { [[ -n "$grid_here" ]] && missing_any_mode "$RES/${tag}${name}"; }; then
            todo[$key]=$(( ${todo[$key]:-0} + 1 ))
        else
            todo[$key]=${todo[$key]:-0}
        fi
    done < <(DATASET="$d" SWEEP="$clean_sweep" bash tree_sweep_grid.sh --list 2>/dev/null)
    # tree ablation configs on the main doc order with Round 1 / 2 use the same tables
    while read -r _ ds B r s L q c v; do
        B=${B#B=}; r=${r#r=}; s=${s#s=}; L=${L#L=}; q=${q#q=}; c=${c#c=}; v=${v#variant=}
        [[ $corder == main ]] || continue   # the ablation's reordered variants use cuckoo_cache_abl/ (1b)
        [[ $v == random* || $v == kmeans* || $v == *centroid ]] && continue
        name="treeabl_${v}_${ds}_b${B}_r${r}_s${s}_L${L}_q${q}_c${c}_k10"
        key="B${B}_r${r}_s${s}"
        queued_any_mode "$name" && todo[$key]=$(( ${todo[$key]:-0} + 1 ))
    done < <(DATASET="$d" bash tree_ablation_grid.sh --list 2>/dev/null)
    for sdir in "$ddir"*/; do
        sdir=${sdir%/}; shape=$(basename "$sdir")
        [[ -d "$sdir/shared" ]] || continue
        if (( ${todo[$shape]:-0} > 0 )); then n_keep=$((n_keep + 1)); continue; fi
        echo "   $sdir/shared: every config of the shape is finished$([[ -z "${todo[$shape]+x}" ]] && echo " (shape not in the grid)")"
        del "$sdir/shared"; n_del=$((n_del + 1))
        [[ -n "$DO" ]] && rmdir "$sdir" 2>/dev/null
    done
    unset todo
done
printf '   tree Cuckoo cache: %d shapes %s, %d kept (configs still to run)\n' "$n_del" \
    "$([[ -n "$DO" ]] && echo deleted || echo "would be deleted")" "$n_keep"

# ---- 1b. tree ablation Cuckoo cache (reordered variants)
a_del=0 a_keep=0
for ddir in cuckoo_cache_abl/*/; do
    [[ -d "$ddir" ]] || continue
    cname=$(basename "$ddir"); order=${cname##*_}; pre=${cname%_*}; d=${pre%_original}
    if [[ -n "${QBLOCK["treeabl|$d"]:-}" ]]; then
        echo "   cuckoo_cache_abl/$cname: a queued tree ablation array of $d has configs we can't map, all kept"
        a_keep=$((a_keep + $(ls -d "$ddir"*/shared 2>/dev/null | wc -l))); continue
    fi
    declare -A todo=()
    tag=$(tree_cuckoo_tag "$d")
    while read -r _ ds B r s L q c v; do
        B=${B#B=}; r=${r#r=}; s=${s#s=}; L=${L#L=}; q=${q#q=}; c=${c#c=}; v=${v#variant=}
        [[ $v == "$order" || $v == "$order-bm25final" ]] || continue
        name="treeabl_${v}_${ds}_b${B}_r${r}_s${s}_L${L}_q${q}_c${c}_k10"
        key="B${B}_r${r}_s${s}"
        if missing_any_mode "$RES/${tag}${name}" || queued_any_mode "$name"; then
            todo[$key]=$(( ${todo[$key]:-0} + 1 ))
        else
            todo[$key]=${todo[$key]:-0}
        fi
    done < <(DATASET="$d" bash tree_ablation_grid.sh --list 2>/dev/null)
    for sdir in "$ddir"*/; do
        sdir=${sdir%/}; shape=$(basename "$sdir")
        [[ -d "$sdir/shared" ]] || continue
        if (( ${todo[$shape]:-0} > 0 )); then a_keep=$((a_keep + 1)); continue; fi
        echo "   $sdir/shared: every ablation config of the shape is finished$([[ -z "${todo[$shape]+x}" ]] && echo " (shape not in the ablation)")"
        del "$sdir/shared"; a_del=$((a_del + 1))
        [[ -n "$DO" ]] && rmdir "$sdir" 2>/dev/null
    done
    [[ -n "$DO" ]] && rmdir "$ddir" 2>/dev/null
    unset todo
done
printf '   tree ablation Cuckoo cache: %d shapes %s, %d kept (configs still to run)\n' "$a_del" \
    "$([[ -n "$DO" ]] && echo deleted || echo "would be deleted")" "$a_keep"

# ---- 2. PACMANN graph files
p_del=0 p_keep=0
if [[ "${CLEAN_ONLY:-}" == tree ]]; then
    echo "   PACMANN graph files: not checked (CLEAN_ONLY=tree)"
elif [[ -d "$PAC_DIR" ]]; then
    now=$(date +%s)
    for f in "$PAC_DIR"/*_neigh*_step*_k*; do
        [[ -e "$f" ]] || continue
        b=$(basename "$f")
        [[ "$b" =~ ^(.+)_corpus_embed_f32_[0-9]+_[0-9]+_[0-9]+_neigh([0-9]+)_step([0-9]+)_k([0-9]+)(_drop|_bound)?(\.ngt|_graph\.npy)$ ]] || continue
        d=${BASH_REMATCH[1]} m=${BASH_REMATCH[2]} st=${BASH_REMATCH[3]} k=${BASH_REMATCH[4]} x=${BASH_REMATCH[5]}
        if [[ -n "${QNAME["pacmann_${d}_k${k}_steps${st}_neighb${m}${x}"]:-}" ]] ||
           { [[ -n "${PACRUN[$d]:-}" ]] && (( now - $(stat -c %Y "$f") < 86400 )); }; then
            p_keep=$((p_keep + 1)); continue
        fi
        del "$f"; p_del=$((p_del + 1))
    done
fi
[[ "${CLEAN_ONLY:-}" == tree ]] || printf '   PACMANN graph files (%s): %d %s, %d kept (their job is queued or running)\n' "$PAC_DIR" "$p_del" \
    "$([[ -n "$DO" ]] && echo deleted || echo "would be deleted")" "$p_keep"
printf '   %s %d GB\n' "$([[ -n "$DO" ]] && echo freed || echo "would free")" $(( kb_total / 1048576 ))
[[ -n "$DO" ]] || echo "   (dry run: DO_IT=1 bash clean_caches.sh deletes them)"
