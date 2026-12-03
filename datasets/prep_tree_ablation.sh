#!/bin/bash
# Build what the tree ablation (tree_ablation_grid.sh) needs beyond the main grid's artifacts, for one dataset:
#   * per reordered variant (random, kmeans): <data>/abl/<order>/doc_order.npy (tree/make_doc_order.py), then the
#     Stage 1/2 DBs of the anchor shape, index/docmap.bin and stage3_doc.npy(.ids) in that order
#     (tree/build_tree_artifacts.py --doc-order)
#   * per bm25final variant: <data>/abl/<order>/bm25/ (tree/build_bm25_qterms.py)
#
#   bash datasets/prep_tree_ablation.sh scifact          # or: STAGES=tree-abl-db bash datasets/run_all.sh scifact
#   FORCE=1 ...                                          # rebuild what exists
#
# Needs the main grid's artifacts for the dataset (tree-db), Java 21 + pyserini, faiss (kmeans). Everything already
# there is skipped. Run from the repo root.
set -euo pipefail
name="${1:?dataset}"
ROOT="${DATASETS_ROOT:-../datasets}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"
export ROOT_DIR="${ROOT_DIR:-$PWD}" DATASET_DIR="${DATASET_DIR:-$ROOT}"
source ./tree_ablation_grid.sh
build_treeabl_grid "$name"
(( ${#DATA_ARR[@]} > 0 )) || { echo "$name is not in the tree ablation ($ABL_DATASETS)"; exit 0; }
jv="$(java -version 2>&1 | grep -oE 'version "[0-9]+' | grep -oE '[0-9]+$' || echo 0)"
[[ "$jv" -ge 21 ]] || { echo "pyserini needs Java 21+, found '$jv'" >&2; exit 1; }

mapfile -t NEEDS < <(treeabl_needs)
echo "$(date +%T) $name: ${NEEDS[*]:-nothing}"

# the main grid's files for this dataset (shape only matters for the artifact dir, not used here)
TREE_VARIANT="" tree_paths "$name" 32 32 8
BASE_IDX="$BASE_INDEX"
[[ -e "$BASE_IDX/docmap.bin" ]] || { echo "missing $BASE_IDX/docmap.bin: build the main grid's artifacts first (STAGES=tree-db)" >&2; exit 1; }
# one build per dataset at a time: two at once write the same files (one truncates the other's _terms.jsonl, k-means
# gives a different order each time). A second one waits here, then skips what the first built.
mkdir -p "$ABL_ROOT"
exec 9>"$ABL_ROOT/.prep.lock"
flock -n 9 || { echo "$(date +%T) another build holds $ABL_ROOT/.prep.lock, waiting"; flock 9; echo "$(date +%T) lock acquired"; }
QJSON="${QUERIES/.tsv/.analyzed.json}"

for order in $(printf '%s\n' "${NEEDS[@]}" | awk '$1 == "order" { print $2 }' | sort -u); do
    R="$ABL_ROOT/$order"
    mkdir -p "$R"
    echo "$(date +%T) == order $order -> $R"
    korder=()
    [[ $order == kmeans ]] && korder=(--embed "$BASE_DOC_EMBED" --embed-ids "$BASE_DOC_ID_MAP" ${BASE_BLOCK_PERMS:+--block-perm "$BASE_BLOCK_PERMS"})
    python3 tree/make_doc_order.py --mode "$order" --docmap "$BASE_IDX/docmap.bin" --out "$R" "${korder[@]}" ${FORCE:+--force}

    combos=$(printf '%s\n' "${NEEDS[@]}" | awk -v o="$order" '$1 == "order" && $2 == o && $3 != "-" { print $3 "," $4 "," $5 }')
    todo=""
    for c in $combos; do
        IFS=, read -r B r s <<< "$c"
        [[ -n "${FORCE:-}" || ! -e "$R/B${B}_r${r}_s${s}/stage2/idmap.bin" ]] && todo+=" $c"
    done
    if [[ -z "$todo" && -z "${FORCE:-}" && -s "$R/index/docmap.bin" && -s "$R/stage3_doc.npy.ids" && "$R/stage3_doc.npy.ids" -nt "$R/doc_order.npy" ]]; then
        echo "   artifacts there (${combos:-docmap / stage 3 only}), skipped"
        continue
    fi
    # without a tree mode the builder still needs one shape to run; the anchor's is cheap next to stage 3
    [[ -z "$combos" ]] && combos="32,32,8"
    python3 tree/build_tree_artifacts.py --dataset-dir "$ROOT/$name" --out "$R" --name "$name" --index "$BASE_IDX" \
        --combos $combos --workers "$WORKERS" --doc-order "$R/doc_order.npy" \
        --stage3-embed "$BASE_DOC_EMBED" --stage3-ids "$BASE_DOC_ID_MAP" ${BASE_BLOCK_PERMS:+--stage3-block-perm "$BASE_BLOCK_PERMS"} \
        ${FORCE:+--force}
done

for order in $(printf '%s\n' "${NEEDS[@]}" | awk '$1 == "bm25" { print $2 }' | sort -u); do
    out="$ABL_ROOT/$order/bm25"
    echo "$(date +%T) == bm25 postings, order $order -> $out"
    dord=()
    [[ $order != main ]] && dord=(--doc-order "$ABL_ROOT/$order/doc_order.npy")
    python3 tree/build_bm25_qterms.py --index "$BASE_IDX" --queries "$QJSON" --out "$out" --workers "$WORKERS" \
        "${dord[@]}" ${FORCE:+--force}
done
miss=$(treeabl_missing "$name")
[[ -z "$miss" ]] || { echo "still missing: $miss" >&2; exit 1; }
echo "$(date +%T) tree ablation artifacts ready for $name"
