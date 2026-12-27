#!/bin/bash
# PILLAR-Tree ablation grid: isolates document ordering, lexical scoring, and final ranking
# on msmarco, fever, and scifact. Sourced by run_PILLAR.sh and datasets/prep_tree_ablation.sh;
# plotting/tree_ablation_table.py formats the resulting LaTeX table.
#
#   DATASET=msmarco bash tree_ablation_grid.sh --count|--list|--needs|--missing
#   ABL_VARIANTS="clustered centroid" ...   override the default variant list
#
# Variants (pir_app -t tree -treeVariant <v>, tree/cmd/tree_main.go):
#   clustered          the tree on the base index doc order
#   random             the tree on artifacts rebuilt for a uniformly random doc order (tree/make_doc_order.py)
#   kmeans             the tree on artifacts rebuilt for a two-level k-means doc order
#   bm25final          same Round 1 / 2 / Stage 3 fetches, candidates ranked by exact BM25 over the full query
#   centroid           no Round 1 / 2: client keeps centroids of blocks of B docs, fetches nearest c*B embeddings
#   kmeans-bm25final, kmeans-centroid   the same on the k-means order
#
# Results: $RESULTS_DIR/treeabl_<variant>_<dataset>_b<B>_r<r>_s<s>_L<L>_q<q>_c<c>_k10
# Artifacts: <data>/abl/<order>/ (built by datasets/prep_tree_ablation.sh).

source "$(dirname "${BASH_SOURCE[0]}")/tree_sweep_grid.sh"

ABL_DATASETS="msmarco fever scifact"
abl_variants() {
    if [[ -n "${ABL_VARIANTS:-}" ]]; then echo "$ABL_VARIANTS"; return; fi
    case $1 in
        msmarco|fever) echo "clustered random bm25final centroid kmeans kmeans-centroid" ;;
        scifact) echo "clustered random bm25final centroid" ;;
    esac
}
abl_order() { case $1 in random*) echo random ;; kmeans*) echo kmeans ;; *) echo main ;; esac; }
abl_mode() { case $1 in *bm25final) echo bm25final ;; *centroid) echo centroid ;; *) echo tree ;; esac; }

VAR_ARR=()
add_abl() {   # dataset B r s L q c max_q variant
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
    local d=$1 MQ shape pools v B r s q c L G P
    DATA_ARR=(); B_ARR=(); R_ARR=(); S_ARR=(); L_ARR=(); QWORDS_ARR=(); KCAND_ARR=(); MAX_Q_ARR=(); VAR_ARR=()
    _TREE_SEEN=()
    case $d in
        msmarco|fever)
            MQ=$([[ $d == fever ]] && echo 6666 || echo 6980); shape="32 32 8"; q=4; c=128; Ls="16 32 100 400 800"
            G=32; pools="1024 4096 8192 16384 32768" ;;
        scifact)
            # SciFact has only 5,183 docs, so it uses a smaller anchor and pool sweep.
            MQ=300; shape="16 8 4"; q=8; c=20; Ls="1 2 5 20 80"
            G=16; pools="256 1024 2048 4096 5184" ;;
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

treeabl_out_dir() {   # dataset B r s L q c variant -> results folder
    echo "${RESULTS_DIR:-../results}/$(tree_cuckoo_tag "$1")treeabl_${8}_${1}_b${2}_r${3}_s${4}_L${5}_q${6}_c${7}_k10"
}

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
        --needs)   treeabl_needs ;;
        --missing) treeabl_missing "$DATASET" ;;
        *) echo "usage: DATASET=<d> $0 [--count|--list|--needs|--missing]" >&2; exit 1 ;;
    esac
fi
