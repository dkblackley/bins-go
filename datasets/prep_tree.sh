#!/bin/bash
# Build the PILLAR-Tree artifacts for a dataset.
#   bash datasets/prep_tree.sh nq                                  # every (B, r, s) in tree_sweep_grid.sh
#   TREE_B="16 32" TREE_R="8 32" TREE_S="4 8" bash datasets/prep_tree.sh nq
#
# Generic layout (data/<name>_tree/):
#   index_<name>/                     single-threaded pyserini index (+ docmap.bin)
#   B<B>_r<r>_s<s>/                   layout.json, stage1_*.bin, stage1_vocab.json, stage2/{data,idmap}.bin
#   stage3_doc.npy(.ids)              doc embeddings in index order
#   queries.qrels.tsv, queries.qrels.analyzed.json, qrels.trec
#   abl/<order>/                      reordered artifacts when tree_main_order selects kmeans/random (default: kmeans)
#
# Original msmarco / scifact layouts keep their existing index and stage-3 files and only add missing
# B<B>_r<r>_s<s>/ dirs under data/<name>/pir/ (--db-only).
# Needs Java 21 + pyserini (and faiss for kmeans). Set FORCE=1 to rebuild existing outputs.
set -euo pipefail
name="${1:?name}"
ROOT="${DATASETS_ROOT:-../datasets}"
D="$ROOT/$name"
WORKERS="${WORKERS:-8}"

jv="$(java -version 2>&1 | grep -oE 'version "[0-9]+' | grep -oE '[0-9]+$' || echo 0)"
[[ "$jv" -ge 21 ]] || { echo "pyserini needs Java 21+, found '$jv' ($(command -v java))" >&2; exit 1; }

if [[ -n "${TREE_B:-}${TREE_R:-}${TREE_S:-}" ]]; then
  SHAPE_ARGS=(--B ${TREE_B:-16 32 64} --r ${TREE_R:-8 32 128} --s ${TREE_S:-4 8 16})
else
  mapfile -t combos < <(DATASET="$name" bash tree_sweep_grid.sh --shapes | awk '{print $1","$2","$3}')
  [[ ${#combos[@]} -gt 0 ]] || { echo "tree_sweep_grid.sh has no shapes for $name" >&2; exit 1; }
  SHAPE_ARGS=(--combos "${combos[@]}")
  echo "${#combos[@]} (B, r, s) combos for $name"
fi

source "$(dirname "$0")/../tree_sweep_grid.sh"
original=""
[[ "$name" == scifact || ( "$name" == msmarco && "$(ROOT_DIR="$PWD" tree_msmarco_layout)" == original ) ]] && original=1
if [[ -n "$original" ]]; then
  if [[ "$name" == "msmarco" ]]; then IDX=data/msmarco_reordered; else IDX=indexes/scifact; fi
  T="${TREE_OUT:-data/${name}/pir}"
  python3 tree/build_tree_artifacts.py --dataset-dir "$D" --out "$T" --name "$name" --index "$IDX" --db-only \
    "${SHAPE_ARGS[@]}" --workers "$WORKERS" ${FORCE:+--force}
  echo "Tree artifacts ready in $T"
  exit 0
fi

T="${TREE_OUT:-data/${name}_tree}"
mkdir -p "$T"
if [[ ! -d "$T/index_${name}" ]]; then
  mkdir -p "$T/coll"
  python3 -c "
import json
with open('$T/coll/docs.jsonl', 'w') as o:
    for l in open('$D/corpus.jsonl'):
        d = json.loads(l); o.write(json.dumps({'id': d['_id'], 'contents': (d.get('title', '') + ' ' + d.get('text', '')).strip()}) + '\n')"
  # --threads 1 keeps Lucene internal docids in corpus order (tree blocks are runs of consecutive docids).
  echo "$(date +%T) indexing $name (single-threaded)"
  python3 -m pyserini.index.lucene --collection JsonCollection --input "$T/coll" --index "$T/index_${name}" \
    --generator DefaultLuceneDocumentGenerator --threads 1
  rm -rf "$T/coll"
  echo "$(date +%T) index done"
fi

echo "$(date +%T) building stage 1/2 DBs, docmap, stage 3, and queries"
order=$(ROOT_DIR="$PWD" tree_main_order "$name")
if [[ $order == main ]]; then
  python3 tree/build_tree_artifacts.py --dataset-dir "$D" --out "$T" --name "$name" \
    "${SHAPE_ARGS[@]}" --workers "$WORKERS" ${FORCE:+--force}
  echo "Tree artifacts ready in $T"
  exit 0
fi

# 1. Base order (corpus order): build docmap, Stage 3 embeddings, queries, and anchor shape B32_r32_s8.
if [[ -z "${FORCE:-}" && -s "$T/index_${name}/docmap.bin" && -s "$T/stage3_doc.npy.ids" && -s "$T/queries.qrels.tsv" \
      && -s "$T/queries.qrels.analyzed.json" && -s "$T/qrels.trec" && -e "$T/B32_r32_s8/stage2/idmap.bin" ]]; then
  echo "$(date +%T) base order already present, skipping"
else
  python3 tree/build_tree_artifacts.py --dataset-dir "$D" --out "$T" --name "$name" --combos 32,32,8 \
    --workers "$WORKERS" ${FORCE:+--force}
fi

# 2. Reordered artifacts (default: k-means) for every shape in the sweep.
R="$T/abl/$order"
mkdir -p "$R"
exec 9>"$T/abl/.prep.lock"
flock -n 9 || { echo "$(date +%T) waiting for $T/abl/.prep.lock"; flock 9; echo "$(date +%T) lock acquired"; }
korder=()
[[ $order == kmeans ]] && korder=(--embed "$T/stage3_doc.npy" --embed-ids "$T/stage3_doc.npy.ids")
echo "$(date +%T) doc order $order -> $R/doc_order.npy"
python3 tree/make_doc_order.py --mode "$order" --docmap "$T/index_${name}/docmap.bin" --out "$R" "${korder[@]}"
todo=0
if [[ ${#SHAPE_ARGS[@]} -gt 0 && "${SHAPE_ARGS[0]}" == --combos ]]; then
  for c in "${SHAPE_ARGS[@]:1}"; do
    IFS=, read -r B r s <<< "$c"
    [[ -e "$R/B${B}_r${r}_s${s}/stage2/idmap.bin" ]] || todo=$((todo + 1))
  done
else
  todo=1
fi
if [[ $todo == 0 && -z "${FORCE:-}" && -s "$R/index/docmap.bin" && -s "$R/stage3_doc.npy.ids" && "$R/stage3_doc.npy.ids" -nt "$R/doc_order.npy" ]]; then
  echo "$(date +%T) all shapes present in order $order ($R), skipped"
else
  echo "$(date +%T) building $todo missing shape(s) in order $order -> $R"
  python3 tree/build_tree_artifacts.py --dataset-dir "$D" --out "$R" --name "$name" --index "$T/index_${name}" \
    "${SHAPE_ARGS[@]}" --workers "$WORKERS" --doc-order "$R/doc_order.npy" \
    --stage3-embed "$T/stage3_doc.npy" --stage3-ids "$T/stage3_doc.npy.ids" ${FORCE:+--force}
fi
echo "Tree artifacts ready in $R (order $order; base index, Stage 3 source, and queries in $T)"
