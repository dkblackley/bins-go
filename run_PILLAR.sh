#!/bin/bash
# Local sequential end-to-end runner for PILLAR and baselines.
#
# Usage:
#   ./run_PILLAR.sh [options] [dataset ...]
#   ./run_PILLAR.sh --datasets "scifact" --stages bins,tree,pacmann --simulate 1
#   ./run_PILLAR.sh --list [bins|tree|pacmann|tiptoe|coeus|tree-abl] [dataset]
#
# Stages (default: build,prep,embed,index,tree-db,bins,tree,pacmann,tiptoe,coeus,baselines,docfetch,tree-abl-db,tree-abl,query-stats,plot):
#   build        compile pir_app, docfetch, and plain_baselines
#   prep         download and convert datasets into $DATASETS_ROOT/<d>
#   embed        encode corpus and query embeddings with intfloat/e5-base-v2 + PCA-192
#   index        build Bluge inverted index for PILLAR-Bin
#   tree-db      build Lucene index and PILLAR-Tree Stage 1/2/3 artifacts
#   bins         run the PILLAR-Bin sweep (vec1, vec0, and vec0 batch/round sweep)
#   tree         run the PILLAR-Tree sweep (from tree_sweep_grid.sh)
#   pacmann      run the PACMANN sweep
#   tiptoe       preprocess and evaluate the Tiptoe baseline sweep
#   coeus        run the Coeus baseline sweep
#   baselines    run non-private BM25 / dense / hybrid baselines
#   docfetch     measure plaintext document-fetch latency
#   tree-abl-db  build extra PILLAR-Tree ablation artifacts
#   tree-abl     run the PILLAR-Tree ablation sweep (from tree_ablation_grid.sh)
#   query-stats  compute per-query bootstrap CIs into metadata.json
#   plot         generate figures and summary tables
#
# Every dataset uses the exact same parameter grid except scifact, which uses a smaller
# sweep because it contains only 5,183 documents (vs. 2.7M-138M on the other corpora).
#
# Environment variables:
#   DATASETS_ROOT  root directory containing datasets and indexes (default: ../datasets)
#   RESULTS_DIR    output root for run directories (default: ../results)
#   WORKERS        CPU worker count (default: nproc)
#   PIR_APP        path to pir_app binary (default: ./pir_app)
#   OPT2_BIN       optional path to Coeus matmult/bin/opt2 benchmark
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

DATASETS_ROOT="${DATASETS_ROOT:-../datasets}"
RESULTS_DIR="${RESULTS_DIR:-../results}"
WORKERS="${WORKERS:-$(nproc)}"
PIR_APP="${PIR_APP:-./pir_app}"

DEFAULT_DATASETS=(msmarco scifact nq fever msmarco-v2-25m msmarco-v2-50m msmarco-v2)
ALL_STAGES="build,prep,embed,index,tree-db,bins,tree,pacmann,tiptoe,coeus,baselines,docfetch,tree-abl-db,tree-abl,query-stats,plot"

DATASETS=()
STAGES="$ALL_STAGES"
SIMULATE=0
NORAM=0
FORCE=0
DRY_RUN=0
MAX_CONFIGS=0
LIST_MODE=0
LIST_METHOD=""
LIST_DATASET=""

usage() {
    sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "Options:"
    echo "  --datasets \"d1 d2 ...\"   space- or comma-separated dataset list"
    echo "  --stages s1,s2,...       comma-separated stage list"
    echo "  --list [method] [ds]     print sweep configs without running"
    echo "  --max-configs N          cap configs executed per (stage, dataset) (0 = all)"
    echo "  --simulate 0|1           pass -simulate to pir_app (default: 0)"
    echo "  --noram 0|1              pass -noram to pir_app (default: 0)"
    echo "  --force                  rerun configs even when metadata.json exists"
    echo "  --dry-run                print commands instead of executing them"
    echo "  --help                   show this message"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --datasets)
            IFS=', ' read -ra _ds <<< "$2"
            DATASETS+=("${_ds[@]}")
            shift 2 ;;
        --stages)
            STAGES="$2"
            shift 2 ;;
        --list)
            LIST_MODE=1
            shift
            if [[ $# -gt 0 && "$1" != --* ]]; then LIST_METHOD="$1"; shift; fi
            if [[ $# -gt 0 && "$1" != --* ]]; then LIST_DATASET="$1"; shift; fi
            ;;
        --max-configs)
            MAX_CONFIGS="$2"
            shift 2 ;;
        --simulate)
            SIMULATE="$2"
            shift 2 ;;
        --noram)
            NORAM="$2"
            shift 2 ;;
        --force)
            FORCE=1
            shift ;;
        --dry-run)
            DRY_RUN=1
            shift ;;
        --help|-h)
            usage
            exit 0 ;;
        --*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1 ;;
        *)
            DATASETS+=("$1")
            shift ;;
    esac
done

if [[ ${#DATASETS[@]} -eq 0 ]]; then
    if [[ -n "$LIST_DATASET" ]]; then DATASETS=("$LIST_DATASET")
    else DATASETS=("${DEFAULT_DATASETS[@]}"); fi
fi

export ROOT_DIR="$REPO_ROOT"
export DATASET_DIR="$DATASETS_ROOT"
export DATASETS_ROOT
export RESULTS_DIR
export WORKERS

source "$REPO_ROOT/tree_sweep_grid.sh"

run_cmd() {
    if [[ "$DRY_RUN" == 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

has_stage() {
    [[ ",$STAGES," == *",$1,"* ]]
}

already_done() {
    local out_dir="$1"
    [[ "$FORCE" == 0 && -s "$out_dir/metadata.json" ]]
}

pir_flags() {
    PIR_COMMON_FLAGS=(-dataset "$DATASETS_ROOT" -pir-threads "$WORKERS")
    if [[ "$SIMULATE" == 1 ]]; then PIR_COMMON_FLAGS+=(-simulate); fi
    if [[ "$NORAM" == 1 ]]; then PIR_COMMON_FLAGS+=(-noram); fi
}

# ------------------------------------------------------------------------------------------ grid generators

# Emits one line per bins config: "<vec> <bs> <dpb> <ib> <vb> <vr> <out_name>"
# ib=0 means default vec0 auto batch/rounds (or vec1).
emit_bins_grid() {
    local d="$1" n
    n=$(dataset_docs "$d")
    local vec bs dpb ib vb vr
    local -a BS_MAIN DPB_MAIN BS_V0 VB_V0 VR_V0
    if [[ "$d" == scifact ]]; then
        # SciFact uses a smaller sweep because it has only 5,183 documents.
        BS_MAIN=(1000 10000 100000 500000 1000000 10000000)
        DPB_MAIN=(10 25 50 100 250)
        BS_V0=(1000 10000 100000)
        ib=2
        VB_V0=(4 16 50)
        VR_V0=(3 10 30)
    else
        BS_MAIN=(100000 500000 1000000 5000000 10000000 20000000 50000000)
        DPB_MAIN=(10 25 50 100 250 500 1000 2500)
        BS_V0=(100000 1000000 10000000)
        ib=24
        VB_V0=(10 50 100 2500)
        VR_V0=(1 3 10 30)
    fi

    for vec in true false; do
        local vtag="vec0"
        [[ "$vec" == true ]] && vtag="vec1"
        for bs in "${BS_MAIN[@]}"; do
            for dpb in "${DPB_MAIN[@]}"; do
                echo "$vec $bs $dpb 0 0 0 bins_${vtag}_${d}_k10_bs${bs}_dpb${dpb}"
            done
        done
    done

    for bs in "${BS_V0[@]}"; do
        for dpb in "${DPB_MAIN[@]}"; do
            for vb in "${VB_V0[@]}"; do
                for vr in "${VR_V0[@]}"; do
                    if (( vb <= 8 * dpb && vb * (vr - 1) < 8 * dpb && vb <= 2 * n / 16 )); then
                        echo "false $bs $dpb $ib $vb $vr bins_vec0_${d}_k10_bs${bs}_dpb${dpb}_vb${vb}_vr${vr}_ib${ib}"
                    fi
                done
            done
        done
    done
}

# Emits one line per pacmann config (76 identical configs on every dataset): "<steps> <neighb> <out_name>"
emit_pacmann_grid() {
    local d="$1" s nb pair
    for s in 3 5 10 15 20 25 30; do
        for nb in 2 4 8 16 24 32 40 48; do
            echo "$s $nb pacmann_${d}_k10_steps${s}_neighb${nb}"
        done
    done
    for pair in 4:4 5:3 6:4 7:4 8:4 9:4 12:4 13:4 4:8 4:16 8:8 6:16 4:32 7:16 8:16 6:24 4:40 12:8 4:48 17:8; do
        s="${pair%%:*}"; nb="${pair##*:}"
        echo "$s $nb pacmann_${d}_k10_steps${s}_neighb${nb}"
    done
}

# Emits one line per tiptoe config (identical on every dataset): "<dpc> <ma> <bundle> <hint> <prec>"
emit_tiptoe_grid() {
    local dpc ma bundle hint prec
    for dpc in 250 2500 40000; do
        for ma in 1 2; do
            for bundle in 40 320; do
                for hint in 125 500; do
                    for prec in fp32 fp8 fp1; do
                        echo "$dpc $ma $bundle $hint $prec"
                    done
                done
            done
        done
    done
}

# Emits one line per coeus config (12 identical configs on every dataset): "<F> <tf> <out_name>"
emit_coeus_grid() {
    local d="$1" F tf
    for F in 8192 32768 262144; do
        for tf in raw log lognorm bm25; do
            echo "$F $tf coeus_${d}_k10_f${F}_tf${tf}"
        done
    done
}

if [[ "$LIST_MODE" == 1 ]]; then
    methods=("${LIST_METHOD:-bins tree pacmann tiptoe coeus tree-abl}")
    [[ -z "$LIST_METHOD" ]] && methods=(bins tree pacmann tiptoe coeus tree-abl)
    for m in "${methods[@]}"; do
        for d in "${DATASETS[@]}"; do
            echo "=== $m ($d) ==="
            case "$m" in
                bins) emit_bins_grid "$d" ;;
                tree) build_tree_grid "$d"; for i in "${!DATA_ARR[@]}"; do
                        echo "B=${B_ARR[$i]} r=${R_ARR[$i]} s=${S_ARR[$i]} L=${L_ARR[$i]} q=${QWORDS_ARR[$i]} c=${KCAND_ARR[$i]}"
                      done ;;
                pacmann) emit_pacmann_grid "$d" ;;
                tiptoe) emit_tiptoe_grid ;;
                coeus) emit_coeus_grid "$d" ;;
                tree-abl)
                    source "$REPO_ROOT/tree_ablation_grid.sh"
                    build_treeabl_grid "$d"
                    for i in "${!DATA_ARR[@]}"; do
                        echo "variant=${VAR_ARR[$i]} B=${B_ARR[$i]} r=${R_ARR[$i]} s=${S_ARR[$i]} L=${L_ARR[$i]} q=${QWORDS_ARR[$i]} c=${KCAND_ARR[$i]}"
                    done ;;
                *) echo "Unknown method: $m" >&2; exit 1 ;;
            esac
        done
    done
    exit 0
fi

# ------------------------------------------------------------------------------------------ stages

if has_stage build; then
    echo "==> Stage: build"
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "[dry-run] source go_env.sh && go build -o pir_app ./main.go && go build ./cmd/docfetch ./cmd/plain_baselines"
    else
        # shellcheck disable=SC1091
        source "$REPO_ROOT/go_env.sh"
        go build -o pir_app ./main.go
        go build -o docfetch ./cmd/docfetch
        go build -o plain_baselines ./cmd/plain_baselines
    fi
fi

if has_stage prep; then
    echo "==> Stage: prep"
    raw_root="$DATASETS_ROOT/raw"
    for d in "${DATASETS[@]}"; do
        if [[ -s "$DATASETS_ROOT/$d/corpus.jsonl" ]]; then
            echo "  $d already prepared, skipping"
            continue
        fi
        case "$d" in
            msmarco)
                echo "  $d: prepare manually under $DATASETS_ROOT/msmarco/ (corpus.jsonl, queries.dev.small.jsonl, qrels/qrels.dev.tsv)" ;;
            scifact|nq|fever)
                run_cmd bash datasets/download.sh "$d" "$raw_root"
                run_cmd python3 datasets/prepare_dataset.py --format beir --src "$raw_root/$d" --out "$DATASETS_ROOT/$d" ;;
            msmarco-v2)
                run_cmd bash datasets/download.sh msmarco-v2 "$raw_root"
                run_cmd python3 datasets/prepare_dataset.py --format msmarco-v2 --src "$raw_root/msmarco-v2" --out "$DATASETS_ROOT/msmarco-v2" ;;
            msmarco-v2-25m|msmarco-v2-50m)
                maxd=$([[ "$d" == msmarco-v2-25m ]] && echo 25000000 || echo 50000000)
                run_cmd bash datasets/download.sh msmarco-v2 "$raw_root"
                run_cmd python3 datasets/prepare_dataset.py --format msmarco-v2 --src "$raw_root/msmarco-v2" --out "$DATASETS_ROOT/$d" --max-docs "$maxd" ;;
            *) echo "Unknown dataset: $d" >&2; exit 1 ;;
        esac
    done
fi

if has_stage embed; then
    echo "==> Stage: embed"
    for d in "${DATASETS[@]}"; do
        ddir="$DATASETS_ROOT/$d"
        qfile="$ddir/queries.jsonl"
        [[ "$d" == msmarco ]] && qfile="$ddir/queries.dev.small.jsonl"
        pca="$ddir/pca_e5_768_to_192.faiss"
        cvec="$ddir/${d}_corpus_embed_f32.npy"
        qvec="$ddir/${d}_query_embed_f32.npy"
        if [[ ! -s "$cvec" ]]; then
            run_cmd python3 collection_preproc.py --documents "$ddir/corpus.jsonl" --output "$cvec" --pca "$pca" --fp16
        fi
        if [[ ! -s "$qvec" ]]; then
            run_cmd python3 query_preproc.py --queries "$qfile" --output "$qvec" --pca "$pca"
        fi
    done
fi

if has_stage index; then
    echo "==> Stage: index"
    for d in "${DATASETS[@]}"; do
        n=$(dataset_docs "$d")
        run_cmd "$PIR_APP" -t index -name "$d" -n "$n" -dataset "$DATASETS_ROOT"
    done
fi

if has_stage tree-db; then
    echo "==> Stage: tree-db"
    for d in "${DATASETS[@]}"; do
        run_cmd bash datasets/prep_tree.sh "$d"
    done
fi

pir_flags

if has_stage bins; then
    echo "==> Stage: bins"
    for d in "${DATASETS[@]}"; do
        n=$(dataset_docs "$d")
        count=0
        while read -r vec bs dpb ib vb vr name; do
            out="$RESULTS_DIR/$name"
            if already_done "$out"; then continue; fi
            cmd=("$PIR_APP" "${PIR_COMMON_FLAGS[@]}" -t bins -name "$d" -n "$n" -k 10
                 -vectors="$vec" -binSize "$bs" -docsPerBin "$dpb" -outDir "$out")
            if [[ "$ib" -gt 0 ]]; then
                cmd+=(-idBatch "$ib" -vecBatch "$vb" -vecRounds "$vr")
            fi
            run_cmd "${cmd[@]}"
            count=$((count + 1))
            if (( MAX_CONFIGS > 0 && count >= MAX_CONFIGS )); then break; fi
        done < <(emit_bins_grid "$d")
    done
fi

if has_stage tree; then
    echo "==> Stage: tree"
    for d in "${DATASETS[@]}"; do
        build_tree_grid "$d"
        tag=$(tree_cuckoo_tag "$d")
        read -r ch clf <<< "$(tree_cuckoo "$d")"
        count=0
        for i in "${!DATA_ARR[@]}"; do
            B="${B_ARR[$i]}" r="${R_ARR[$i]}" s="${S_ARR[$i]}"
            L="${L_ARR[$i]}" q="${QWORDS_ARR[$i]}" c="${KCAND_ARR[$i]}" mq="${MAX_Q_ARR[$i]}"
            out="$RESULTS_DIR/${tag}tree_grid_${d}_b${B}_r${r}_s${s}_L${L}_q${q}_c${c}_k10"
            if already_done "$out"; then continue; fi
            TREE_VARIANT="" tree_paths "$d" "$B" "$r" "$s"
            cdir=$(TREE_VARIANT="" tree_cache_dir "$d" "$B" "$r" "$s")
            cmd=("$PIR_APP" "${PIR_COMMON_FLAGS[@]}" -t tree -name "$d" -n "$DB_SIZE" -k 10 -max-queries "$mq"
                 -precompute -index "$INDEX" -queries "$QUERIES" -layout-path "$LAYOUT_PATH" -vocab "$VOCAB"
                 -stage1-data-bin "$STAGE1_DATA" -stage1-idmap-bin "$STAGE1_IDMAP"
                 -stage2-data-bin "$STAGE2_DATA" -stage2-idmap-bin "$STAGE2_IDMAP"
                 -doc-embed "$DOC_EMBED" -doc-id-map "$DOC_ID_MAP" -query-embed "$QUERY_EMBED"
                 -B "$B" -r "$r" -s "$s" -L "$L" -query-words "$q" -k_candidates "$c"
                 -cuckoo-hashes "$ch" -cuckoo-load-factor "$clf" -cuckoo-cache-dir "$cdir"
                 -outDir "$out")
            if [[ -n "$BLOCK_PERMS" ]]; then cmd+=(-block-permutation "$BLOCK_PERMS"); fi
            run_cmd "${cmd[@]}"
            if [[ "$DRY_RUN" == 0 ]]; then
                mkdir -p "$cdir"
                TREE_VARIANT="" tree_mark_cache_ready "$d" "$B" "$r" "$s"
            fi
            count=$((count + 1))
            if (( MAX_CONFIGS > 0 && count >= MAX_CONFIGS )); then break; fi
        done
    done
fi

if has_stage pacmann; then
    echo "==> Stage: pacmann"
    for d in "${DATASETS[@]}"; do
        n=$(dataset_docs "$d")
        count=0
        while read -r steps neighb name; do
            out="$RESULTS_DIR/$name"
            if already_done "$out"; then continue; fi
            run_cmd "$PIR_APP" "${PIR_COMMON_FLAGS[@]}" -t pacmann -name "$d" -n "$n" -k 10 \
                -steps "$steps" -neighb "$neighb" -outDir "$out"
            count=$((count + 1))
            if (( MAX_CONFIGS > 0 && count >= MAX_CONFIGS )); then break; fi
        done < <(emit_pacmann_grid "$d")
    done
fi

if has_stage tiptoe; then
    echo "==> Stage: tiptoe"
    for d in "${DATASETS[@]}"; do
        n=$(dataset_docs "$d")
        fmt="txt"
        (( n >= 20000000 )) && fmt="npy"
        count=0
        while read -r dpc ma bundle hint prec; do
            tdir="$DATASETS_ROOT/tiptoe/${d}_dpc${dpc}_m${ma}_b${bundle}"
            if [[ ! -s "$tdir/tiptoe_meta.json" ]]; then
                run_cmd python3 baselines/tiptoe/preprocess_tiptoe.py \
                    --dataset "$DATASETS_ROOT" --name "$d" --out "$tdir" \
                    --docs-per-cluster "$dpc" --multi-assign "$ma" --bundle-size "$bundle" \
                    --format "$fmt" --workers "$WORKERS" \
                    --kmeans-cache "$DATASETS_ROOT/tiptoe/_kmeans_cache"
            fi
            if [[ -s "$tdir/tiptoe_meta.json" ]]; then
                C=$(python3 -c "import json; print(json.load(open('$tdir/tiptoe_meta.json'))['num_clusters'])")
                sfx=""
                [[ "$prec" != fp32 ]] && sfx="_$prec"
                if already_done "$RESULTS_DIR/tiptoe_${d}_c${C}_m${ma}_b${bundle}_h${hint}_k10${sfx}"; then
                    continue
                fi
            fi
            run_cmd python3 baselines/tiptoe/simulate_tiptoe.py \
                --dataset "$DATASETS_ROOT" --name "$d" --tiptoe-dir "$tdir" \
                --k 10 --emb-hint-mb "$hint" --precision "$prec" \
                --results-root "$RESULTS_DIR" --workers "$WORKERS"
            count=$((count + 1))
            if (( MAX_CONFIGS > 0 && count >= MAX_CONFIGS )); then break; fi
        done < <(emit_tiptoe_grid)
    done
fi

if has_stage coeus; then
    echo "==> Stage: coeus"
    for d in "${DATASETS[@]}"; do
        count=0
        while read -r F tf name; do
            out="$RESULTS_DIR/$name"
            if already_done "$out"; then continue; fi
            cmd=(python3 baselines/coeus/run_coeus.py --dataset "$DATASETS_ROOT" --name "$d"
                 --k 10 --features "$F" --tf "$tf" --results-root "$RESULTS_DIR"
                 --token-cache "$DATASETS_ROOT/coeus_tokens")
            if [[ -n "${OPT2_BIN:-}" ]]; then cmd+=(--opt2-bin "$OPT2_BIN" --parallelism "$WORKERS"); fi
            run_cmd "${cmd[@]}"
            count=$((count + 1))
            if (( MAX_CONFIGS > 0 && count >= MAX_CONFIGS )); then break; fi
        done < <(emit_coeus_grid "$d")
    done
fi

if has_stage baselines; then
    echo "==> Stage: baselines"
    run_cmd python3 baselines.py --dataset-root "$DATASETS_ROOT" --datasets "${DATASETS[@]}" --k 10 --out baselines_out --dump-ranks
fi

if has_stage docfetch; then
    echo "==> Stage: docfetch"
    for d in "${DATASETS[@]}"; do
        n=$(dataset_docs "$d")
        out="$RESULTS_DIR/docfetch_${d}"
        if already_done "$out"; then continue; fi
        run_cmd ./docfetch -name "$d" -dataset "$DATASETS_ROOT" -n "$n" -outDir "$out"
    done
fi

if has_stage tree-abl-db; then
    echo "==> Stage: tree-abl-db"
    for d in "${DATASETS[@]}"; do
        run_cmd bash datasets/prep_tree_ablation.sh "$d"
    done
fi

if has_stage tree-abl; then
    echo "==> Stage: tree-abl"
    source "$REPO_ROOT/tree_ablation_grid.sh"
    for d in "${DATASETS[@]}"; do
        build_treeabl_grid "$d"
        read -r ch clf <<< "$(tree_cuckoo "$d")"
        count=0
        for i in "${!DATA_ARR[@]}"; do
            B="${B_ARR[$i]}" r="${R_ARR[$i]}" s="${S_ARR[$i]}"
            L="${L_ARR[$i]}" q="${QWORDS_ARR[$i]}" c="${KCAND_ARR[$i]}" mq="${MAX_Q_ARR[$i]}" v="${VAR_ARR[$i]}"
            out=$(treeabl_out_dir "$d" "$B" "$r" "$s" "$L" "$q" "$c" "$v")
            if already_done "$out"; then continue; fi
            TREE_VARIANT="$v" tree_paths "$d" "$B" "$r" "$s"
            cdir=$(TREE_VARIANT="$v" tree_cache_dir "$d" "$B" "$r" "$s")
            cmd=("$PIR_APP" "${PIR_COMMON_FLAGS[@]}" -t tree -name "$d" -n "$DB_SIZE" -k 10 -max-queries "$mq"
                 -treeVariant "$v" -index "$INDEX" -queries "$QUERIES"
                 -doc-embed "$DOC_EMBED" -doc-id-map "$DOC_ID_MAP" -query-embed "$QUERY_EMBED"
                 -B "$B" -r "$r" -s "$s" -L "$L" -query-words "$q" -k_candidates "$c"
                 -cuckoo-hashes "$ch" -cuckoo-load-factor "$clf" -cuckoo-cache-dir "$cdir"
                 -outDir "$out")
            if [[ $(abl_mode "$v") != centroid ]]; then
                cmd+=(-precompute -layout-path "$LAYOUT_PATH" -vocab "$VOCAB"
                      -stage1-data-bin "$STAGE1_DATA" -stage1-idmap-bin "$STAGE1_IDMAP"
                      -stage2-data-bin "$STAGE2_DATA" -stage2-idmap-bin "$STAGE2_IDMAP")
            fi
            if [[ $(abl_mode "$v") == bm25final ]]; then cmd+=(-bm25-dir "$BM25_DIR"); fi
            if [[ -n "$BLOCK_PERMS" ]]; then cmd+=(-block-permutation "$BLOCK_PERMS"); fi
            run_cmd "${cmd[@]}"
            count=$((count + 1))
            if (( MAX_CONFIGS > 0 && count >= MAX_CONFIGS )); then break; fi
        done
    done
fi

if has_stage query-stats; then
    echo "==> Stage: query-stats"
    run_cmd python3 query_stats.py --roots "$RESULTS_DIR" --dataset-root "$DATASETS_ROOT" --datasets "${DATASETS[@]}" --workers "$WORKERS"
fi

if has_stage plot; then
    echo "==> Stage: plot"
    run_cmd env RESULTS_DIR="$RESULTS_DIR" DATASETS_ROOT="$DATASETS_ROOT" python3 plotting/main.py
    run_cmd env RESULTS_DIR="$RESULTS_DIR" DATASETS_ROOT="$DATASETS_ROOT" python3 plotting/tables.py
    run_cmd env RESULTS_DIR="$RESULTS_DIR" DATASETS_ROOT="$DATASETS_ROOT" python3 plotting/tree_ablation_table.py
fi

echo "==> Done."
