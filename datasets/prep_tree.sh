#!/bin/bash
# Build the tree method's artifacts for a dataset.
#   bash datasets/prep_tree.sh nq                   # every (B, r, s) the tree sweep needs (tree_sweep_grid.sh, SWEEP=all)
#   SWEEP=oat bash datasets/prep_tree.sh nq         # only what SWEEP=oat needs
#   TREE_B="16 32" TREE_R="8 32" TREE_S="4 8" bash datasets/prep_tree.sh nq   # explicit B x r x s product instead
#   (or submit it: DATASET=nq sbatch datasets/tree_artifacts.slurm)
# New datasets (prepared by prep_datasets.slurm + embed.slurm), the layout run_tree_pir_old.slurm expects:
#   data/<name>_tree/index_<name>/            single-threaded pyserini index (+ docmap.bin)
#   data/<name>_tree/B<B>_r<r>_s<s>/          layout.json, stage1_*.bin, stage1_vocab.json, stage2/{data,idmap}.bin
#   data/<name>_tree/stage3_doc.npy(.ids)     doc embeddings in index order
#   data/<name>_tree/queries.qrels.tsv, queries.qrels.analyzed.json, qrels.trec
# Main grid doc order (tree_main_order, slurm_common.sh): on this generic layout the default is k-means, so after the
# base build above (index, docmap, stage 3, queries; one shape) every shape is built in that order in
#   data/<name>_tree/abl/kmeans/              doc_order.npy, index/docmap.bin, stage3_doc.npy(.ids), B<B>_r<r>_s<s>/
# (TREE_ORDER=main: the shapes in corpus order in data/<name>_tree/ as before). Needs faiss for k-means.
# msmarco / scifact keep their original index and stage-3 files; only the missing B<B>_r<r>_s<s>/ dirs are added
# to data/<name>/pir/ (--db-only). msmarco is built like a new dataset (data/msmarco_tree) when its original files
# are incomplete (tree_msmarco_layout in slurm_common.sh).
# Needs Java 21 + pyserini. Combos that already exist are skipped (pass FORCE=1 to rebuild).
set -euo pipefail
name="${1:?name}"
ROOT="${DATASETS_ROOT:-../datasets}"
D="$ROOT/$name"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}"

jv="$(java -version 2>&1 | grep -oE 'version "[0-9]+' | grep -oE '[0-9]+$' || echo 0)"
[[ "$jv" -ge 21 ]] || { echo "pyserini needs Java 21+, found '$jv' ($(command -v java)). In the conda env: conda install -c conda-forge openjdk=21" >&2; exit 1; }

# Which (B, r, s) to build
if [[ -n "${TREE_B:-}${TREE_R:-}${TREE_S:-}" ]]; then
  SHAPE_ARGS=(--B ${TREE_B:-16 32 64} --r ${TREE_R:-8 32 128} --s ${TREE_S:-4 8 16})
else
  mapfile -t combos < <(DATASET="$name" SWEEP="${SWEEP:-all}" bash tree_sweep_grid.sh --shapes | awk '{print $1","$2","$3}')
  [[ ${#combos[@]} -gt 0 ]] || { echo "tree_sweep_grid.sh has no shapes for $name" >&2; exit 1; }
  SHAPE_ARGS=(--combos "${combos[@]}")
  echo "SWEEP=${SWEEP:-all}: ${#combos[@]} (B, r, s) combos for $name"
fi

source "$(dirname "$0")/../slurm_common.sh"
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
  # pyserini JsonCollection input, title + text like the e5 embeddings
  python3 -c "
import json
with open('$T/coll/docs.jsonl', 'w') as o:
    for l in open('$D/corpus.jsonl'):
        d = json.loads(l); o.write(json.dumps({'id': d['_id'], 'contents': (d.get('title', '') + ' ' + d.get('text', '')).strip()}) + '\n')"
  # --threads 1 keeps Lucene internal docids in corpus order (the tree's blocks are runs of consecutive docids)
  echo "$(date +%T) indexing $name (single-threaded, keeps corpus order)"
  python3 -m pyserini.index.lucene --collection JsonCollection --input "$T/coll" --index "$T/index_${name}" \
    --generator DefaultLuceneDocumentGenerator --threads 1
  rm -rf "$T/coll"
  echo "$(date +%T) index done"
fi
echo "$(date +%T) building the stage 1/2 DBs, docmap, stage 3 and queries"

order=$(ROOT_DIR="$PWD" tree_main_order "$name")
if [[ $order == main ]]; then
  python3 tree/build_tree_artifacts.py --dataset-dir "$D" --out "$T" --name "$name" \
    "${SHAPE_ARGS[@]}" --workers "$WORKERS" ${FORCE:+--force}
  echo "Tree artifacts ready in $T"
  exit 0
fi

# ---- the main grid's doc order is not the index's (tree_main_order in slurm_common.sh, default k-means)
# 1. base order (corpus order, as indexed): only the docmap, Stage 3 embeddings and queries, which the reordered build
#    reads, plus one shape because the builder needs one (the tree ablation's "clustered" anchor, if missing).
#    Skipped when all of that is there: rerunning it rewrites the queries from ../datasets/<name> (msmarco's qrels
#    file there was deleted on 2026-12-04, which crashed this step) and the docmap (slow at 50M docs).
if [[ -z "${FORCE:-}" && -s "$T/index_${name}/docmap.bin" && -s "$T/stage3_doc.npy.ids" && -s "$T/queries.qrels.tsv" \
      && -s "$T/queries.qrels.analyzed.json" && -s "$T/qrels.trec" && -e "$T/B32_r32_s8/stage2/idmap.bin" ]]; then
  echo "$(date +%T) base order: index, docmap, Stage 3 ids, queries and B32_r32_s8 all there, not rebuilt"
else
  python3 tree/build_tree_artifacts.py --dataset-dir "$D" --out "$T" --name "$name" --combos 32,32,8 \
    --workers "$WORKERS" ${FORCE:+--force}
fi
# 2. the order (kept once built, also with FORCE=1: the tree ablation's kmeans variant uses the same doc_order.npy;
#    delete $T/abl/$order/doc_order.npy to get a new one), then every shape of the grid in it
R="$T/abl/$order"
mkdir -p "$R"
exec 9>"$T/abl/.prep.lock"   # prep_tree_ablation.sh writes the same folder
flock -n 9 || { echo "$(date +%T) another build holds $T/abl/.prep.lock, waiting"; flock 9; echo "$(date +%T) lock acquired"; }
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
  todo=1   # explicit TREE_B/TREE_R/TREE_S product: let the builder work out what is missing
fi
if [[ $todo == 0 && -z "${FORCE:-}" && -s "$R/index/docmap.bin" && -s "$R/stage3_doc.npy.ids" && "$R/stage3_doc.npy.ids" -nt "$R/doc_order.npy" ]]; then
  echo "$(date +%T) every shape is there in order $order ($R), skipped"
else
  echo "$(date +%T) building $todo missing shape(s) in order $order -> $R"
  python3 tree/build_tree_artifacts.py --dataset-dir "$D" --out "$R" --name "$name" --index "$T/index_${name}" \
    "${SHAPE_ARGS[@]}" --workers "$WORKERS" --doc-order "$R/doc_order.npy" \
    --stage3-embed "$T/stage3_doc.npy" --stage3-ids "$T/stage3_doc.npy.ids" ${FORCE:+--force}
fi
echo "Tree artifacts ready in $R (order $order; base index, Stage 3 source and queries in $T)"
