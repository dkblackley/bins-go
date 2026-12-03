#!/bin/bash -l
#SBATCH --job-name=QueryStats
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=0-06:00:00
#SBATCH --account=evgenios
#SBATCH --qos=normal
#SBATCH --output=logs/QueryStats_%j.out
#SBATCH --error=logs/QueryStats_%j.err
#
# query_stats.py on a compute node: per-query MRR / Recall CIs (and the BM25-rank buckets once
# baselines_out/<dataset>_bm25_gold_rank.tsv exist) written into every k10 run's metadata.json, plus
# query_scores.json for SciFact. Then only metadata.json + query_scores.json need syncing for reviewer_tables.py.
#
#   bash submit_query_stats.sh                     # waits for the PB_* (ranks) and any queued QueryStats jobs first
#   sbatch run_query_stats.slurm                   # right away
#   QS_ARGS="--datasets msmarco scifact --force" sbatch run_query_stats.slurm
#
# BM25-rank buckets (Table 6) first need the ranks, one job per dataset (adds -dump-ranks to the usual baselines run):
#   EXTRA_ARGS="-dump-ranks baselines_out" bash run_plain_baselines.sh msmarco
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
source datasets/env.sh     # conda env main, as run_coeus.slurm
export DATASETS_ROOT="${DATASETS_ROOT:-/scratch/dblackle/datasets}"
echo "$(date +%FT%T) query_stats on $(hostname), ${SLURM_CPUS_PER_TASK:-?} workers"
python query_stats.py --dataset-root "$DATASETS_ROOT" --workers "${SLURM_CPUS_PER_TASK:-16}" ${QS_ARGS:-}
echo "$(date +%FT%T) done"
