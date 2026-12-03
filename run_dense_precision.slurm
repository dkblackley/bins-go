#!/bin/bash -l
#SBATCH --job-name=DensePrecision
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=0-12:00:00
#SBATCH --account=evgenios
#SBATCH --qos=normal
#SBATCH --output=logs/DensePrecision_%j.out
#SBATCH --error=logs/DensePrecision_%j.err
#
# Exact dense at float32 / float16 / int8 corpus embeddings (dense_precision.py): the quality the "download all
# embeddings" baseline keeps at int8. Writes baselines_out/<dataset>_dense_precision.json.
#   sbatch run_dense_precision.slurm                                   # msmarco + msmarco-v2
#   DP_DATASETS="msmarco msmarco-v2-25m msmarco-v2-50m msmarco-v2" sbatch run_dense_precision.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs baselines_out
source datasets/env.sh     # conda env main, as run_coeus.slurm
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
python dense_precision.py --dataset-root "${DATASETS_ROOT:-/scratch/dblackle/datasets}" \
    --datasets ${DP_DATASETS:-msmarco msmarco-v2} --out baselines_out
