#!/bin/bash
# Shared PILLAR-Tree parameter grid and dataset path helpers.
# Sourced by run_PILLAR.sh, tree_ablation_grid.sh, datasets/prep_tree.sh, and datasets/prep_tree_ablation.sh.
#
#   DATASET=msmarco|scifact|nq|fever|msmarco-v2|msmarco-v2-25m|msmarco-v2-50m
#
#   bash tree_sweep_grid.sh --count    number of configs and unique (B, r, s) shapes
#   bash tree_sweep_grid.sh --list     every config
#   bash tree_sweep_grid.sh --shapes   unique (B, r, s) artifact dirs needed
#
# Parameters (one PIR stage each, see tree/internal/bm25/search.go):
#   B  docs per leaf block          r  tree arity (Round 1 rows are r bytes)
#   s  docs per sub-block (Round 2 rows are B/s bytes, B % s == 0)
#   L  beam width (leaves kept per level; Round 1 and 2 fetch L x q rows per level)
#   q  padded query terms           c  candidate sub-blocks kept for Stage 3 (c x s docs reranked)
#
# Every config enforces s | B, clamps c <= L*B/s, and deduplicates after clamping.
# Every dataset uses the exact same grid except scifact, which uses a smaller anchor and sweep
# because it contains only 5,183 documents (vs. 2.7M-138M for the other corpora).

TREE_DATASETS="msmarco scifact nq fever msmarco-v2 msmarco-v2-25m msmarco-v2-50m"
DATASET_SIZES="msmarco:8841823:56 scifact:5183:214 nq:2681468:79 fever:5416568:85 msmarco-v2:138364198:70 msmarco-v2-25m:25000000:70 msmarco-v2-50m:50000000:70"

declare -A _DOCS=()
dataset_docs() {   # name -> number of docs (num_docs.txt if present, else DATASET_SIZES)
    if [[ -z "${_DOCS[$1]:-}" ]]; then
        local root="${DATASET_DIR:-${DATASETS_ROOT:-../datasets}}"
        local f="$root/$1/num_docs.txt" e n=0
        if [[ -s "$f" ]]; then n=$(<"$f")
        else for e in $DATASET_SIZES; do [[ "${e%%:*}" == "$1" ]] && { e=${e#*:}; n=${e%%:*}; break; }; done; fi
        _DOCS[$1]=$n
    fi
    echo "${_DOCS[$1]}"
}

tree_msmarco_layout() {
    case "${TREE_MSMARCO:-}" in original|generic) echo "$TREE_MSMARCO"; return ;; esac
    if [[ -e "${ROOT_DIR:-$PWD}/data/stage3_query.npy" ]]; then echo original; else echo generic; fi
}

tree_main_order() {   # dataset -> main | kmeans | random (doc order for the main grid)
    local d=$1 o="${TREE_ORDER:-kmeans}"
    case $o in main|kmeans|random) ;; *) echo "TREE_ORDER=$o: want main, kmeans or random" >&2; o=kmeans ;; esac
    [[ $d == scifact || ( $d == msmarco && "$(tree_msmarco_layout)" == original ) ]] && o=main
    echo "$o"
}

tree_cuckoo() {   # dataset -> "hashes load_factor"
    local h="${TREE_CUCKOO_HASHES:-}" lf="${TREE_CUCKOO_LF:-}"
    if [[ -z "$h" && -z "$lf" && "$1" == msmarco-v2 ]]; then h=3; lf=0.88; fi
    echo "${h:-2} ${lf:-0.4}"
}

tree_cuckoo_tag() {   # dataset -> "h3_lf0.88/" or empty for default (2, 0.4)
    local h lf; read -r h lf <<< "$(tree_cuckoo "$1")"
    if [[ "$h" != 2 || "$lf" != 0.4 ]]; then echo "h${h}_lf${lf}/"; fi
}

# Resolve all paths for (dataset, B, r, s). Sets DB_SIZE, INDEX, QUERIES, QRELS, VOCAB, LAYOUT_PATH,
# STAGE1_DATA, STAGE1_IDMAP, STAGE2_DATA, STAGE2_IDMAP, DOC_EMBED, DOC_ID_MAP, QUERY_EMBED, BLOCK_PERMS,
# CACHE_SUBDIR, CACHE_ROOT, ABL_ROOT, ABL_ORDER, BM25_DIR, DOC_ORDER, BASE_*.
tree_paths() {   # dataset B r s
    local d=$1 shape="B$2_r$3_s$4" root="${ROOT_DIR:-$PWD}"
    local ds_root="${DATASET_DIR:-${DATASETS_ROOT:-../datasets}}"
    local layout="$d"
    [[ $d == msmarco && "$(tree_msmarco_layout)" == generic ]] && layout=generic
    case $layout in
    msmarco)
        DB_SIZE=8841823; local art="$root/data/msmarco/pir/$shape"
        INDEX="$root/data/msmarco_reordered"; QUERIES="$root/data/queries.dev.small.tsv"; QRELS="$root/data/qrels.dev.small.tsv"
        DOC_EMBED="$root/data/stage3_doc_aligned_shuffle.npy"; DOC_ID_MAP="$root/data/stage3_doc_aligned.npy.ids"
        QUERY_EMBED="$root/data/stage3_query.npy"; BLOCK_PERMS="$root/data/block_permutations.json"
        ABL_ROOT="$root/data/msmarco/abl"
        CACHE_SUBDIR="msmarco_original/$shape" ;;
    scifact)
        DB_SIZE=5183; local dr="$root/data/scifact"; local art="$dr/pir/$shape"
        INDEX="$root/indexes/scifact"; QUERIES="$dr/queries.qrels.tsv"; QRELS="$dr/qrels.trec"
        DOC_EMBED="$dr/clustered/stage3_e5_pca192_doc_embeddings.npy"
        DOC_ID_MAP="$dr/clustered/stage3_e5_pca192_doc_embeddings.npy.ids"
        QUERY_EMBED="$dr/stage3_e5_pca192_query_embeddings.npy"; BLOCK_PERMS="$dr/block_permutations.json"
        ABL_ROOT="$dr/abl"
        CACHE_SUBDIR="scifact/$shape" ;;
    *)
        DB_SIZE=$(dataset_docs "$d"); local dr="$root/data/${d}_tree"; local art="$dr/$shape"
        INDEX="$dr/index_$d"; QUERIES="$dr/queries.qrels.tsv"; QRELS="$dr/qrels.trec"
        DOC_EMBED="$dr/stage3_doc.npy"; DOC_ID_MAP="$dr/stage3_doc.npy.ids"
        QUERY_EMBED="$ds_root/$d/${d}_query_embed_f32.npy"; BLOCK_PERMS=""
        ABL_ROOT="$dr/abl"
        CACHE_SUBDIR="$d/$shape" ;;
    esac
    CACHE_ROOT="${root}/cuckoo_cache"
    BASE_INDEX="$INDEX"; BASE_DOC_EMBED="$DOC_EMBED"; BASE_DOC_ID_MAP="$DOC_ID_MAP"; BASE_BLOCK_PERMS="$BLOCK_PERMS"
    ABL_ORDER=main
    case "${TREE_VARIANT:-}" in
        "") ABL_ORDER=$(tree_main_order "$d") ;;
        random*) ABL_ORDER=random ;;
        kmeans*) ABL_ORDER=kmeans ;;
    esac
    BM25_DIR="$ABL_ROOT/$ABL_ORDER/bm25"; DOC_ORDER="$ABL_ROOT/$ABL_ORDER/doc_order.npy"
    if [[ $ABL_ORDER != main ]]; then
        art="$ABL_ROOT/$ABL_ORDER/$shape"; INDEX="$ABL_ROOT/$ABL_ORDER/index"
        DOC_EMBED="$ABL_ROOT/$ABL_ORDER/stage3_doc.npy"; DOC_ID_MAP="$DOC_EMBED.ids"; BLOCK_PERMS=""
        if [[ -z "${TREE_VARIANT:-}" ]]; then CACHE_SUBDIR="${CACHE_SUBDIR%%/*}_$ABL_ORDER/$shape"
        else CACHE_ROOT="${root}/cuckoo_cache_abl"; CACHE_SUBDIR="${CACHE_SUBDIR%%/*}_$ABL_ORDER/$shape"; fi
    fi
    LAYOUT_PATH="$art/layout.json"; VOCAB="$art/stage1_vocab.json"
    STAGE1_DATA="$art/stage1_data.bin"; STAGE1_IDMAP="$art/stage1_idmap.bin"
    STAGE2_DATA="$art/stage2/data.bin"; STAGE2_IDMAP="$art/stage2/idmap.bin"
}

tree_cache_dir() {   # dataset B r s -> shared Cuckoo cache folder for this shape
    tree_paths "$@"
    echo "${CACHE_ROOT}/${CACHE_SUBDIR}/shared"
}

tree_cache_marker() {
    local h lf; read -r h lf <<< "$(tree_cuckoo "$1")"
    echo "$(tree_cache_dir "$@")/.ready_h${h}_lf${lf}"
}

tree_mark_cache_ready() { touch "$(tree_cache_marker "$@")"; }

tree_cache_ready() {
    local m f; m=$(tree_cache_marker "$@")
    [[ -e "$m" ]] || return 1
    tree_paths "$@"
    for f in "$STAGE1_DATA" "$STAGE1_IDMAP" "$STAGE2_DATA" "$STAGE2_IDMAP"; do
        [[ -e "$f" && "$m" -nt "$f" ]] || return 1
    done
}

# ------------------------------------------------------------------------------------------ grid construction

DATA_ARR=(); L_ARR=(); KCAND_ARR=(); QWORDS_ARR=(); B_ARR=(); R_ARR=(); S_ARR=(); MAX_Q_ARR=()
declare -A _TREE_SEEN=()

add_cfg() {   # dataset B r s L q c max_q
    local d=$1 B=$2 r=$3 s=$4 L=$5 q=$6 c=$7 max_q=$8
    (( s >= 1 && s <= B && B % s == 0 && r >= 2 && L >= 1 && q >= 1 && c >= 1 )) || return 0
    local cmax=$(( L * B / s ))
    (( c > cmax )) && c=$cmax
    local key="$d|$B|$r|$s|$L|$q|$c"
    [[ -n "${_TREE_SEEN[$key]:-}" ]] && return 0
    _TREE_SEEN[$key]=1
    DATA_ARR+=("$d"); B_ARR+=("$B"); R_ARR+=("$r"); S_ARR+=("$s")
    L_ARR+=("$L"); QWORDS_ARR+=("$q"); KCAND_ARR+=("$c"); MAX_Q_ARR+=("$max_q")
}

add_pool_grid() {   # dataset max_q "B list" "r list" "s list" "L list" "q list" "P list"
    local d=$1 max_q=$2 B r s L q P
    for B in $3; do for r in $4; do for s in $5; do for L in $6; do for q in $7; do for P in $8; do
        (( P >= s )) || continue
        add_cfg "$d" "$B" "$r" "$s" "$L" "$q" $(( P / s )) "$max_q"
    done; done; done; done; done; done
}

add_oat() {   # dataset max_q anchor"B r s L q c" name "values"
    local d=$1 max_q=$2 name=$4 v
    local aB aR aS aL aQ aC
    read -r aB aR aS aL aQ aC <<< "$3"
    for v in $5; do
        local B=$aB R=$aR S=$aS L=$aL Q=$aQ C=$aC
        case $name in
            B) B=$v; (( S > B )) && S=$B ;;
            r) R=$v ;;
            s) S=$v ;;
            L) L=$v ;;
            q) Q=$v ;;
            c) C=$v ;;
        esac
        add_cfg "$d" "$B" "$R" "$S" "$L" "$Q" "$C" "$max_q"
    done
}

build_tree_grid() {   # dataset
    local dataset=$1
    local q L c
    DATA_ARR=(); L_ARR=(); KCAND_ARR=(); QWORDS_ARR=(); B_ARR=(); R_ARR=(); S_ARR=(); MAX_Q_ARR=()
    _TREE_SEEN=()
    case $dataset in
    msmarco|nq|fever|msmarco-v2|msmarco-v2-25m|msmarco-v2-50m)
        local MQ=10000
        [[ $dataset == msmarco ]] && MQ=6980
        local ANCHOR="32 32 8 100 4 128"
        add_oat "$dataset" "$MQ" "$ANCHOR" B "32 64 128"
        add_oat "$dataset" "$MQ" "$ANCHOR" L "1 4 16 32 64 100 400"
        add_oat "$dataset" "$MQ" "$ANCHOR" q "2 3 4 6 8"
        add_oat "$dataset" "$MQ" "$ANCHOR" c "1 4 16 32 64 128 256 400"
        add_pool_grid "$dataset" "$MQ" "8 32 64" "4 16 64" "2 8" "2 16 128 512" "2 8" "128 1024"
        # Anchor fill covering low-MRR/Recall regions for fixed-target comparisons.
        for q in 2 3; do for L in 1 2 3 4 6 8 12 16 24 32 48; do for c in 1 4 128; do
            add_cfg "$dataset" 32 32 8 "$L" "$q" "$c" "$MQ"
        done; done; done
        for L in 2 3 6 8 12 24 48; do add_cfg "$dataset" 32 32 8 "$L" 4 128 "$MQ"; done
        for L in 16 32 64; do add_cfg "$dataset" 32 32 8 "$L" 6 128 "$MQ"; done
        ;;
    scifact)
        # SciFact uses a smaller anchor and sweep because it has only 5,183 documents.
        local MQ=300 ANCHOR="16 8 4 20 8 20"
        add_oat scifact $MQ "$ANCHOR" B "16 32"
        add_oat scifact $MQ "$ANCHOR" L "1 2 5 10 20 80"
        add_oat scifact $MQ "$ANCHOR" q "1 2 3 4 8 16"
        add_oat scifact $MQ "$ANCHOR" c "1 2 4 8 16 20 40"
        add_pool_grid scifact $MQ "16 32" "4 16" "1 4 8" "1 10 30 100" "2 16" "16 64 256"
        for q in 1 2 3 4; do for L in 1 2 3 5 10; do for c in 1 2 4 8; do
            add_cfg scifact 16 8 4 "$L" "$q" "$c" "$MQ"
        done; done; done
        ;;
    *) echo "Unknown DATASET: $dataset (one of: $TREE_DATASETS)" >&2; return 1 ;;
    esac
}

tree_grid_shapes() {
    local i
    for i in "${!B_ARR[@]}"; do echo "${B_ARR[$i]} ${R_ARR[$i]} ${S_ARR[$i]}"; done | sort -n -k1,1 -k2,2 -k3,3 -u
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    build_tree_grid "${DATASET:?set DATASET (one of: $TREE_DATASETS)}"
    case "${1:---count}" in
        --count)  echo "${#DATA_ARR[@]} configs, $(tree_grid_shapes | wc -l) B/r/s artifact dirs for ${DATASET}" ;;
        --list)   for i in "${!DATA_ARR[@]}"; do echo "$i ${DATA_ARR[$i]} B=${B_ARR[$i]} r=${R_ARR[$i]} s=${S_ARR[$i]} L=${L_ARR[$i]} q=${QWORDS_ARR[$i]} c=${KCAND_ARR[$i]}"; done ;;
        --shapes) tree_grid_shapes ;;
        *) echo "usage: DATASET=<d> $0 [--count|--list|--shapes]" >&2; exit 1 ;;
    esac
fi
