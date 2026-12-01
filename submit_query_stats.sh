#!/bin/bash
# Submits run_query_stats.slurm so that it starts only after every job it should wait for has ended:
#   PB_*        the plain-baselines jobs (run_plain_baselines.sh) that write baselines_out/<dataset>_bm25_gold_rank.tsv,
#               which query_stats.py turns into the BM25-rank buckets (reviewer Table 6)
#   QueryStats  a query_stats job already queued or running (two must not rewrite the same metadata.json at once)
# afterany: it still runs if a baselines job fails (CIs are written, the buckets of that dataset are not). It only
# recomputes runs that are new or still lack their buckets, so it is cheap after a first full pass.
#   bash submit_query_stats.sh
#   QS_ARGS="--datasets msmarco scifact" bash submit_query_stats.sh
#   DRY_RUN=1 bash submit_query_stats.sh        # print the sbatch command only
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
deps=$(squeue -u "$USER" -h -o '%i %j' | awk '$2 ~ /^(PB_|QueryStats)/ { sub(/_.*/, "", $1); print $1 }' | sort -u | paste -sd: -)
args=(--export=ALL)
[[ -n "$deps" ]] && args+=(--dependency="afterany:$deps")
echo "sbatch ${args[*]} run_query_stats.slurm   (waits for: ${deps:-nothing queued}; QS_ARGS='${QS_ARGS:-}')"
[[ -n "${DRY_RUN:-}" ]] && exit 0
sbatch "${args[@]}" run_query_stats.slurm
