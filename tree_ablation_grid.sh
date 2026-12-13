#!/bin/bash
# Tree ablation grid (PILLAR reviewer item 4): what each part of PILLAR-Tree adds, at equal WAN latency, on msmarco
# fever and scifact. Sourced by run_tree_pir_old.slurm, datasets/run_all.sh (STAGES=tree-abl), datasets/prep_tree_ablation.sh,
# check_runs.sh and clean_caches.sh; plotting/tree_ablation_table.py makes the LaTeX table from the results.
#
#   DATASET=msmarco bash tree_ablation_grid.sh --count|--list|--plan|--summary|--missing|--needs
#   ABL_VARIANTS="clustered centroid" ...   only these variants (default: abl_variants below)
#
# Variants (pir_app -t tree -treeVariant <v>, tree/cmd/tree_main.go); a name is [order-]mode:
#   clustered          the tree on the index's own doc order (data/<d>_tree/B*_r*_s*/): scifact's is the
#                      collaborator's clustered order, msmarco's / fever's (generic layout) corpus order, NOT clustered.
#                      (The main grid used that order until 2026-12-04; now it runs kmeans, see tree_main_order.)
#   random             the tree on artifacts rebuilt for a uniformly random doc order (tree/make_doc_order.py)
#   kmeans             the tree on artifacts rebuilt for a two-level k-means doc order (msmarco only by default, since
#                      its main-grid order is not clustered)
#   bm25final          the clustered tree, same Round 1 / 2 / Stage 3 fetches, but the candidates are ranked by their
#                      exact BM25 for the whole query instead of by cosine (tree/build_bm25_qterms.py)
#   centroid           no Round 1 / 2 (no lexical bounds): the client keeps the centroid of every run of B consecutive
#                      docs of the main order (B = the group size G here), picks the c nearest to the query, fetches
#                      their c*B docs' embeddings through the Stage 3 PIR and ranks them by cosine
#   kmeans-bm25final, kmeans-centroid   the same on the k-means order
# Every run also writes CandidateRecall (recall of the pool before the final ranking) and CandidatePoolSize.
#
# Results: $RESULTS_DIR/treeabl_<variant>_<dataset>_b<B>_r<r>_s<s>_L<L>_q<q>_c<c>_k10 (centroid: r0 s=B L0 q0), a
# prefix of their own so prune_results.sh / save_current_grid.sh / the main plots never touch them.
# Artifacts: <data>/abl/<order>/ (doc_order.npy, index/docmap.bin, stage3_doc.npy, B*_r*_s*/, bm25/), built by
# datasets/prep_tree_ablation.sh (STAGES=tree-abl-db). Reordered variants' Cuckoo tables: cuckoo_cache_abl/.
#
# Kept small on purpose: ONE good config per dataset, and only the knob that moves WAN varies, so every variant gets
# a 5-point latency curve to match at (main-grid numbers of the same configs, simulated):
#   msmarco B32 r32 s8 q4 c128, L = 16 32 100 400 800: WAN 0.38 / 0.42 / 0.50 / 0.79 / 1.15 s, MRR@10 0.17 .. 0.295
#                     (L16 runs with c64: c is clamped to L*B/s)
#   fever   the same config:                            WAN 0.40 / 0.46 / 0.56 / 0.92 / 1.41 s, MRR@10 0.47 .. 0.78
#   scifact B16 r8 s4 q8 c20,   L = 1 2 5 20 80:       WAN 0.256 .. 0.270 s, MRR@10 0.38 .. 0.64 (c clamped at L1/L2)
#   centroid: G = the tree's B (32 / 16), only the pool varies: c*G = 1k .. 32k docs (msmarco), 256 .. all 5183 (scifact)
# 30 msmarco + 30 fever + 20 scifact configs, plus the block-size sweep (build_treeabl_bsize, ABL_SWEEP=anchor|bsize|all,
# default all): 58 / 58 / 50 in all.

source "$(dirname "${BASH_SOURCE[0]}")/tree_sweep_grid.sh"

ABL_DATASETS="msmarco fever scifact"
abl_variants() {   # dataset -> the variants of its sweep
    if [[ -n "${ABL_VARIANTS:-}" ]]; then echo "$ABL_VARIANTS"; return; fi
    case $1 in
        # kmeans + kmeans-centroid: msmarco's main order is corpus order, so these are its truly clustered pair
        # (fever: the same, its data/fever_tree layout is corpus order too)
        msmarco|fever) echo "clustered random bm25final centroid kmeans kmeans-centroid" ;;
        scifact) echo "clustered random bm25final centroid" ;;
    esac
}
abl_order() { case $1 in random*) echo random ;; kmeans*) echo kmeans ;; *) echo main ;; esac; }
abl_mode() { case $1 in *bm25final) echo bm25final ;; *centroid) echo centroid ;; *) echo tree ;; esac; }

VAR_ARR=()
add_abl() {   # dataset B r s L q c max_q variant (tree modes: c clamped to L*B/s like add_cfg)
    local d=$1 B=$2 r=$3 s=$4 L=$5 q=$6 c=$7 mq=$8 v=$9
    if [[ $(abl_mode "$v") != centroid ]]; then
        (( s >= 1 && B % s == 0 && L >= 1 && q >= 1 && c >= 1 )) || return 0
        (( c > L * B / s )) && c=$(( L * B / s ))
    fi
    local key="$v|$d|$B|$r|$s|$L|$q|$c"
    [[ -n "${_TREE_SEEN[$key]:-}" ]] && return 0
    _TREE_SEEN[$key]=1
    DATA_ARR+=("$d"); B_ARR+=("$B"); R_ARR+=("$r"); S_ARR+=("$s"); L_ARR+=("$L"); QWORDS_ARR+=("$q")
    KCAND_ARR+=("$c"); MAX_Q_ARR+=("$mq"); VAR_ARR+=("$v")
}

build_treeabl_grid() {   # dataset
    local d=$1 MQ shape pools v B r s q c L G P Ls
    case $d in
        # shape "B r s", the fixed q and c, the L values; centroid group size G and pools (docs fetched)
        msmarco|fever)
                 MQ=$([[ $d == fever ]] && echo 6666 || echo 6980); shape="32 32 8"; q=4; c=128; Ls="16 32 100 400 800"
                 G=32; pools="1024 4096 8192 16384 32768" ;;
        scifact) MQ=300;  shape="16 8 4";  q=8; c=20;  Ls="1 2 5 20 80"
                 G=16; pools="256 1024 2048 4096 5184" ;;   # 5184 >= 5183 docs: the whole corpus
        *) return 0 ;;
    esac
    read -r B r s <<< "$shape"
    if [[ "${ABL_SWEEP:-all}" != bsize ]]; then
        for v in $(abl_variants "$d"); do
            if [[ $(abl_mode "$v") == centroid ]]; then
                for P in $pools; do add_abl "$d" "$G" 0 "$G" 0 0 $(( (P + G - 1) / G )) "$MQ" "$v"; done
            else
                for L in $Ls; do add_abl "$d" "$B" "$r" "$s" "$L" "$q" "$c" "$MQ" "$v"; done
            fi
        done
    fi
    [[ "${ABL_SWEEP:-all}" == anchor ]] || build_treeabl_bsize "$d" "$MQ" "$r" "$q"
}

# Block-size sweep (ABL_SWEEP=bsize|all): does the doc order matter once a block's other docs fill the pool?
# Tree modes take whole blocks (s = B, c = L), so the pool is L*B docs; per pool size P, B grows and L = P/B shrinks.
# Random order: the pool is L lexical hits plus random docs. k-means: L hits plus their nearest neighbours. Centroid
# (G = B, c = P/G groups) fetches the same P docs per query. Within a row all variants have the same shape, so the
# same Stage 3 cost; Round 1 gets cheaper as L drops. The main order is left out: its s = B shapes are not built
# (msmarco/fever's main order is corpus order, scifact's needs the collaborator's builder).
bsize_variants() { [[ -n "${ABL_VARIANTS:-}" ]] && { echo "$ABL_VARIANTS"; return; }; echo "random kmeans centroid kmeans-centroid"; }
build_treeabl_bsize() {   # dataset max_q r q
    local d=$1 MQ=$2 r=$3 q=$4 Bs Ps P B v
    case $d in
        msmarco|fever) Bs="8 32 128 512"; Ps="1024 4096" ;;
        scifact)       Bs="4 16 64 256";  Ps="256 1024" ;;
        *) return 0 ;;
    esac
    for v in $(bsize_variants "$d"); do
        for P in $Ps; do
            for B in $Bs; do
                (( P >= B )) || continue
                if [[ $(abl_mode "$v") == centroid ]]; then add_abl "$d" "$B" 0 "$B" 0 0 $(( P / B )) "$MQ" "$v"
                else add_abl "$d" "$B" "$r" "$B" $(( P / B )) "$q" $(( P / B )) "$MQ" "$v"; fi
            done
        done
    done
}

treeabl_out_dir() {   # dataset B r s L q c variant -> results folder (same rule in queued_dirs, check_runs.sh, load_results.py)
    echo "${RESULTS_DIR:-/scratch/${USER:-$(id -un)}/results}/$(tree_cuckoo_tag "$1")treeabl_${8}_${1}_b${2}_r${3}_s${4}_L${5}_q${6}_c${7}_k10${BATCH_SFX:-}"
}

# centroid runs: no Cuckoo tables, so the heap is the base (4 GB), ~250 B per doc of ID maps, the Stage 3 batch PIR's
# padded last partition (1/16 of the embeddings) and the centroids. x1.2, at least 30 min (msmarco: ~8 GB).
treeabl_centroid_gb() {   # dataset G -> GB
    awk -v n="$(dataset_docs "$1")" -v g="$2" 'BEGIN { printf "%d\n", (4e9 + n * 250 + n * 768 / 16 + n / g * 768) * 1.2 / 1e9 + 1 }'
}

# One line per config: "d B r s L q c max_q variant GB minutes role:source missing" (missing = first missing input,
# "-" if ready, or done / queued). Sized like tree_plan: the main grid's estimate of the same tree config (measured
# runs, shape floor, model) is the fallback, x1.5 memory for a reordered variant (its own, larger tables); a treeabl
# run measured before (usage method "treeabl") replaces it. Roles as in tree_plan, per variant's cache.
treeabl_plan() {
    load_usage; load_queued
    [[ "${SIMULATE:-0}" == 1 ]] && load_real_usage
    local i; declare -A miss=() ready=() builder=()
    for i in "${!DATA_ARR[@]}"; do
        local d=${DATA_ARR[$i]} B=${B_ARR[$i]} r=${R_ARR[$i]} s=${S_ARR[$i]} L=${L_ARR[$i]} q=${QWORDS_ARR[$i]}
        local c=${KCAND_ARR[$i]} mq=${MAX_Q_ARR[$i]} v=${VAR_ARR[$i]}
        local cfg="$d $B $r $s $L $q $c $mq $v" od; od=$(treeabl_out_dir "$d" "$B" "$r" "$s" "$L" "$q" "$c" "$v")
        if [[ -z "${FORCE:-}" && -s "$od/metadata.json" ]]; then echo "$cfg 0 0 - done"; continue; fi
        if is_queued treeabl "$d" "$od"; then echo "$cfg 0 0 - queued"; continue; fi
        local mode order; mode=$(abl_mode "$v"); order=$(abl_order "$v")
        local m="-" mk="$v|$d|$B|$r|$s"
        if [[ "${CHECK_INPUTS:-1}" == 1 ]]; then
            [[ -n "${miss[$mk]+x}" ]] || miss[$mk]=$(TREE_VARIANT="$v" tree_missing "$d" "$B" "$r" "$s")
            m=${miss[$mk]:--}
        fi
        local key role fb_gb fb_min tkey
        key="$(tree_config_key "$B" "$r" "$s" "$L" "$q" "$c" "$d")_abl$v"
        if [[ $mode == centroid ]]; then
            role=cached; fb_gb=$(treeabl_centroid_gb "$d" "$B"); fb_min=45
        else
            local shape="$order|$d|$B|$r|$s"
            [[ -n "${ready[$shape]+x}" ]] || { TREE_VARIANT="$v" tree_cache_ready "$d" "$B" "$r" "$s" && ready[$shape]=1 || ready[$shape]=0; }
            if (( ready[$shape] )); then role=cached
            elif [[ -z "${builder[$shape]:-}" && $m == "-" ]]; then role=build; builder[$shape]=1
            else role=after; fi
            tkey=$(tree_config_key "$B" "$r" "$s" "$L" "$q" "$c" "$d")
            if [[ $role == build ]]; then
                tkey+="_build"; fb_gb=$(tree_builder_gb "$d" "$B" "$r" "$s"); fb_min=$(tree_builder_minutes "$d" "$B" "$r" "$s")
            else
                tkey+="_cached"; fb_gb=$(tree_cached_gb "$d" "$B" "$r" "$s"); fb_min=$(tree_cached_minutes "$d" "$B" "$r" "$s")
            fi
            read -r fb_gb fb_min _ <<< "$(estimate_resources tree "$d" "$tkey" "$fb_gb" "$fb_min")"
            [[ $order != main ]] && fb_gb=$(awk -v g="$fb_gb" 'BEGIN { printf "%.1f", g * 1.5 }')
        fi
        key+="_$([[ $role == build ]] && echo build || echo cached)"
        local est; est=$(sim_floor "$(estimate_resources treeabl "$d" "$key" "$fb_gb" "$fb_min")")
        est=$(awk -v r="$role" '{ $3 = r ":" $3; print }' <<< "$est")
        echo "$cfg $est $m"
    done
}

# What datasets/prep_tree_ablation.sh has to build for the current arrays:
#   "order <random|kmeans> <B> <r> <s>"   a reordered tree's artifact dir (tree modes), or "order <o> - - -" if only
#                                         its docmap / Stage 3 are needed (a centroid-only use of the order)
#   "bm25 <main|random|kmeans>"            postings for a bm25final variant in that order
treeabl_needs() {
    local i
    for i in "${!DATA_ARR[@]}"; do
        local v=${VAR_ARR[$i]} o; o=$(abl_order "$v")
        [[ $(abl_mode "$v") == bm25final ]] && echo "bm25 $o"
        [[ $o == main ]] && continue
        if [[ $(abl_mode "$v") == centroid ]]; then echo "order $o - - -"
        else echo "order $o ${B_ARR[$i]} ${R_ARR[$i]} ${S_ARR[$i]}"; fi
    done | sort -u
}

# First missing ablation artifact (what tree-abl-db builds), nothing if all there. Inputs of the main grid
# (tree-db) are not checked here: tree_missing reports those per config.
treeabl_missing() {   # dataset
    local d=$1 kind o B r s x f
    while read -r kind o B r s; do
        if [[ $kind == bm25 ]]; then
            TREE_VARIANT="$o-bm25final" tree_paths "$d" 1 2 1
            f=("$BM25_DIR/meta.json")
        else
            TREE_VARIANT="$o" tree_paths "$d" "${B/-/1}" "${r/-/2}" "${s/-/1}"
            f=("$DOC_ORDER" "$INDEX/docmap.bin" "$DOC_EMBED" "$DOC_ID_MAP")
            [[ $B != - ]] && f+=("$LAYOUT_PATH" "$VOCAB" "$STAGE1_DATA" "$STAGE1_IDMAP" "$STAGE2_DATA" "$STAGE2_IDMAP")
        fi
        for x in "${f[@]}"; do [[ -e "$x" ]] || { echo "$x"; return; }; done
    done < <(treeabl_needs)
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    DATASET="${DATASET:?set DATASET ($ABL_DATASETS)}"
    build_treeabl_grid "$DATASET"
    case "${1:---count}" in
        --count)   echo "${#DATA_ARR[@]} ablation configs for $DATASET (variants: $(abl_variants "$DATASET"))" ;;
        --list)    for i in "${!DATA_ARR[@]}"; do echo "$i ${DATA_ARR[$i]} B=${B_ARR[$i]} r=${R_ARR[$i]} s=${S_ARR[$i]} L=${L_ARR[$i]} q=${QWORDS_ARR[$i]} c=${KCAND_ARR[$i]} variant=${VAR_ARR[$i]}"; done ;;
        --plan)    treeabl_plan ;;
        --needs)   treeabl_needs ;;
        --missing) treeabl_missing "$DATASET" ;;
        --summary) treeabl_plan | awk '{ st = ($NF == "-") ? "ready" : ($NF == "done" || $NF == "queued" ? $NF : "missing"); n[$9 " " st]++ }
                       END { for (k in n) print k, n[k] }' | sort ;;
        *) echo "usage: DATASET=<d> $0 [--count|--list|--plan|--needs|--missing|--summary]" >&2; exit 1 ;;
    esac
fi
