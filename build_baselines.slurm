#!/bin/bash -l
#SBATCH --job-name=Baselines_Build
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --constraint=amd
#SBATCH --account=evgenios
#SBATCH --qos=normal
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/build_baselines_%j.log

# One-off build of what run_me.sh REAL=1 needs for the real Tiptoe / Coeus runs:
#   ./pir_app_tiptoe                                  SEAL 4.1 + pir_app with -tags tiptoe (run_tiptoe.slurm MODE=real)
#   ~/opt/src/Coeus_artifact/matmult/bin/opt2         SEAL 3.5 + Coeus' kernel (run_coeus.slurm COEUS_TIMING=1)
# On an amd compute node: Tiptoe compiles with -march=native, and the run jobs ask for --constraint=amd too.
# Compute nodes may have no internet, so download first, on the login node:
#   bash baselines/setup_baselines.sh fetch && sbatch build_baselines.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source ./go_env.sh   # Go + NGT/HNSW paths; it purges modules and loads gnu9, so the compiler is switched after it
module load gnu12 2>/dev/null || { echo "no gnu12 module: Tiptoe needs g++ >= 10 (module avail gnu)" >&2; exit 1; }
module load cmake 2>/dev/null || true
export CGO_CXXFLAGS=""   # go_env.sh's -std=c++11 would fight underhood's -std=c++20
export JOBS="${SLURM_CPUS_PER_TASK:-8}"
bash baselines/setup_baselines.sh tiptoe
bash baselines/setup_baselines.sh coeus
ls -la pir_app_tiptoe "$HOME/opt/src/Coeus_artifact/matmult/bin/opt2"
ldd pir_app_tiptoe | grep -E 'seal|not found' || true
echo "built; now: REAL=1 bash run_me.sh"
