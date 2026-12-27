#!/bin/bash
# Download a raw dataset into <raw_dir>/<name>.
#
#   bash datasets/download.sh scifact    ../datasets/raw
#   bash datasets/download.sh nq         ../datasets/raw
#   bash datasets/download.sh fever      ../datasets/raw
#   bash datasets/download.sh msmarco-v2 ../datasets/raw     # ~20 GB tar (138,364,198 passages)
#
# Then convert with datasets/prepare_dataset.py (or run_PILLAR.sh --stages prep).
set -euo pipefail

name="${1:?dataset name}"
raw="${2:-../datasets/raw}"
mkdir -p "$raw"
cd "$raw"

BEIR_URL="https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
MARCO_URL="https://msmarco.z22.web.core.windows.net/msmarcoranking"

case "$name" in
  scifact|nq|fever)
    # BEIR zip -> <name>/corpus.jsonl, queries.jsonl, qrels/{train,dev,test}.tsv
    wget -c --progress=dot:giga -O "${name}.zip" "${BEIR_URL}/${name}.zip"
    unzip -n -q "${name}.zip"
    [[ -n "${DELETE_TAR:-}" ]] && rm -f "${name}.zip"
    ;;
  msmarco-v2)
    mkdir -p msmarco-v2 && cd msmarco-v2
    if [[ ! -f msmarco_v2_passage/msmarco_passage_69.gz ]]; then
      wget -c --progress=dot:giga -O msmarco_v2_passage.tar "${MARCO_URL}/msmarco_v2_passage.tar"
      tar -xf msmarco_v2_passage.tar        # -> msmarco_v2_passage/msmarco_passage_{00..69}.gz (keep them gzipped)
    fi
    [[ -n "${DELETE_TAR:-}" ]] && rm -f msmarco_v2_passage.tar
    for f in passv2_dev_queries.tsv passv2_dev_qrels.tsv passv2_dev2_queries.tsv passv2_dev2_qrels.tsv; do
      wget -c --progress=dot:giga -O "$f" "${MARCO_URL}/$f"
    done
    ;;
  *)
    echo "Unknown dataset $name (supported: scifact, nq, fever, msmarco-v2)" >&2
    exit 1 ;;
esac
echo "Downloaded $name into $raw"
