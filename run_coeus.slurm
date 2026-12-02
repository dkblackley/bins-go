#!/bin/bash -l
#SBATCH --job-name=Coeus_Baseline
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=0-02:00:00              # a config only builds its postings from the cached tokens
#SBATCH --account=evgenios
#SBATCH --qos=normal
#SBATCH --array=0-23               # for the default scifact + msmarco; other datasets: see --count below
#SBATCH --output=logs/Coeus_%A_%a.out
#SBATCH --error=logs/Coeus_%A_%a.err

# Coeus baseline (see baselines/README.md): exact TF-IDF quality on the real corpus + server time from
# Coeus' own matmult/opt2 benchmark (calibrated once, cached next to the binary) + communication from
# the artifact's encryption parameters.
# Needs `baselines/setup_baselines.sh coeus` first.
#
# Sweep: keyword dictionary size F (multiples of 8192; the paper used 65,536) x tf weighting x k
#   2 datasets x 3 F x 4 tf (raw log lognorm bm25) x k 10 = 24 tasks. Configs with F past the vocabulary exit without writing anything
#   (they'd duplicate a smaller F with extra upload), so scifact produces fewer results.
#
# Default: quality + communication (bytes -> LAN/WAN time) only, no server time.
# COEUS_TIMING=1 (run_me.sh REAL=1, via run_all.sh BASELINES_REAL=1): also the real server time, from Coeus' own
#   single-machine kernel matmult/bin/opt2 (needs it built: sbatch build_baselines.slurm). The artifact never ranks real
#   documents (its distributed mode also runs on random matrices), so this IS what running Coeus means: same answers
#   and bytes as above + opt2's measured step-1 time at the real (R, C) when that matrix fits in COEUS_OPT2_DIRECT_GB
#   (scifact), else from a fit on small (R, C) runs (calibrated once, in the prep stage). Single-core time divided by
#   the job's cores (CoeusStep1SingleCoreSecondsPerQuery keeps the raw one). A simulated result in the folder is moved
#   to $SIM_ROOT (results_simulated) first, never deleted.
# Fits in 32G / 6 h
# up to msmarco (postings ~12 B per (doc, term): ~5 GB on msmarco); msmarco-v2 (~50 GB) needs --mem=120G
# --time=2-00:00:00.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Datasets, e.g.
#   COEUS_DATASETS="nq dbpedia-entity fever" bash run_coeus.slurm --count     # prints the --array range to use
#   COEUS_DATASETS="nq dbpedia-entity fever" sbatch --array=0-<N-1> run_coeus.slurm
# Any dataset in datasets/prepare_dataset.py's layout works. The corpus is streamed, so memory is the postings only
# (~12 B per (doc, term) pair: about 50 GB for msmarco-v2). Tokenising 138M docs takes hours, hence the 2-day limit.
#
# The tokenised corpus depends only on the dataset, so it is cached in $COEUS_TOKEN_CACHE (default
# <datasets>/coeus_cache; ~4 B per token, ~40 GB for msmarco-v2) and shared by every F/tf/k config.
# COEUS_STAGE=prep builds it, one task per dataset; datasets/run_all.sh submits that first and the configs with
# --dependency=afterok on it. A config task fails straight away if the cache isn't there (--require-token-cache)
# rather than tokenising itself, so submit Coeus through run_all.sh (STAGES=coeus).
#   COEUS_DATASETS=msmarco COEUS_STAGE=prep bash run_coeus.slurm --count      # 1 per dataset
DATASET_DIR="${DATASET_DIR:-../../datasets}"
COEUS_DATASETS="${COEUS_DATASETS:-scifact msmarco}"
COEUS_STAGE="${COEUS_STAGE:-run}"
COEUS_TOKEN_CACHE="${COEUS_TOKEN_CACHE:-${DATASET_DIR}/coeus_cache}"
PREP_ARR=($COEUS_DATASETS)
DATA_ARR=(); F_ARR=(); TF_ARR=(); K_ARR=()
for d in $COEUS_DATASETS; do
    for f in 8192 32768 262144; do   # 2026-11-09, was 8192 16384 32768 65536 131072 262144
        for tf in raw log lognorm bm25; do   # lognorm / bm25 added 2026-11-15 (length-normalised weightings)
            for k in 10; do   # k=100 dropped 2026-12-01: only k=10 is plotted
                DATA_ARR+=("$d"); F_ARR+=("$f"); TF_ARR+=("$tf"); K_ARR+=("$k")
            done
        done
    done
done

COEUS_TIMING="${COEUS_TIMING:-0}"
COEUS_OPT2_BIN="${COEUS_OPT2_BIN:-$HOME/opt/src/Coeus_artifact/matmult/bin/opt2}"
RESULTS_ROOT="${RESULTS_ROOT:-/scratch/dblackle/results}"
# coeus_done <folder>: has a result (with COEUS_TIMING=1: one with server time)
coeus_done() {
    # (timed = has TotalAnswerTime and CoeusTimingVersion >= 3: version 1 fitted opt2 on R <= 2 only, version 2 used R = ceil(N/8192) instead of ceil(N/(3*8192)), see run_coeus.py)
    python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1]+"/metadata.json")); sys.exit(0 if sys.argv[2]!="1" or ("TotalAnswerTime" in m and int(m.get("CoeusTimingVersion", 1)) >= 3) else 1)' "$1" "$COEUS_TIMING" 2>/dev/null
}
if [[ "${1:-}" == "--missing" ]]; then
    # configs still to do; run_all.sh skips the stage when 0. A config whose F is past the vocabulary writes nothing by
    # design (run_coeus.py): it counts as done once a smaller F of the same (dataset, tf, k) shows the vocabulary is
    # <= F - 8192 (CoeusKeywordsUsed).
    for i in "${!DATA_ARR[@]}"; do echo "${DATA_ARR[$i]} ${K_ARR[$i]} ${F_ARR[$i]} ${TF_ARR[$i]}"; done | python3 -I -c '
import json, sys
root, timing = sys.argv[1], sys.argv[2] == "1"
def meta(d, k, f, tf):
    try:
        return json.load(open(f"{root}/coeus_{d}_k{k}_f{f}_tf{tf}/metadata.json"))
    except (OSError, ValueError):
        return None
cfgs = [l.split() for l in sys.stdin]
vocab = {}
for d, k, f, tf in cfgs:
    m = meta(d, k, f, tf)
    if m and "CoeusKeywordsUsed" in m:
        vocab[(d, k, tf)] = int(m["CoeusKeywordsUsed"])
n = 0
for d, k, f, tf in cfgs:
    m = meta(d, k, f, tf)
    if m and (not timing or ("TotalAnswerTime" in m and int(m.get("CoeusTimingVersion", 1)) >= 3)):
        continue
    if not m and vocab.get((d, k, tf), 1 << 60) <= int(f) - 8192:
        continue
    n += 1
print(n)' "$RESULTS_ROOT" "$COEUS_TIMING"
    exit 0
fi
if [[ "${1:-}" == "--count" ]]; then
    if [[ "$COEUS_STAGE" == prep ]]; then echo "${#PREP_ARR[@]} prep tasks (use --array=0-$(( ${#PREP_ARR[@]} - 1 )))"
    else echo "${#DATA_ARR[@]} configs (use --array=0-$(( ${#DATA_ARR[@]} - 1 )))"; fi
    exit 0
fi

source datasets/env.sh     # conda env main (finds conda itself; CONDA_BASE/CONDA_ENV to override)

task_id=${SLURM_ARRAY_TASK_ID:-0}
if [[ "$COEUS_STAGE" == prep ]]; then   # tokenise this dataset's corpus into the shared cache, then done
    dataset=${PREP_ARR[$task_id]}
    echo "Coeus prep: tokenising $dataset into $COEUS_TOKEN_CACHE"
    python baselines/coeus/run_coeus.py --dataset "$DATASET_DIR" --name "$dataset" \
        --token-cache "$COEUS_TOKEN_CACHE" --tokenize-only
    if [[ "$COEUS_TIMING" == 1 ]]; then   # the opt2 fit, once (the config tasks wait on its lock otherwise)
        [[ -x "$COEUS_OPT2_BIN" ]] || { echo "ERROR: no $COEUS_OPT2_BIN: sbatch build_baselines.slurm first" >&2; exit 1; }
        python baselines/coeus/run_coeus.py --opt2-bin "$COEUS_OPT2_BIN" --opt2-calibrate-only
    fi
    exit 0
fi
dataset=${DATA_ARR[$task_id]}
features=${F_ARR[$task_id]}
tf=${TF_ARR[$task_id]}
k_val=${K_ARR[$task_id]}

OUT="${RESULTS_ROOT}/coeus_${dataset}_k${k_val}_f${features}_tf${tf}"
if coeus_done "$OUT" && [[ -z "${FORCE:-}" ]]; then echo "Already done: $OUT (FORCE=1 reruns)"; exit 0; fi
TIMING_ARGS=()
if [[ "$COEUS_TIMING" == 1 ]]; then
    [[ -x "$COEUS_OPT2_BIN" ]] || { echo "ERROR: no $COEUS_OPT2_BIN: sbatch build_baselines.slurm first" >&2; exit 1; }
    # opt2 at the real (R, C) needs ~1 GiB per block in RAM: only when that fits in the job (scifact), else the fit
    TIMING_ARGS=(--opt2-bin "$COEUS_OPT2_BIN" --opt2-direct-max-gb "${COEUS_OPT2_DIRECT_GB:-20}")
    # a result without server time: keep it in the simulated root (an older timed one is just overwritten below)
    if [[ -s "$OUT/metadata.json" ]] && ! grep -q '"TotalAnswerTime"' "$OUT/metadata.json"; then
        SIM_ROOT="${SIM_ROOT:-/scratch/dblackle/results_simulated}"
        dest="${SIM_ROOT}/$(basename "$OUT")"; [[ -e "$dest" ]] && dest="${dest}.sim_$(date +%Y%m%d_%H%M%S)"
        mkdir -p "$SIM_ROOT"; echo "moving the result without server time $OUT -> $dest"; mv "$OUT" "$dest"
    fi
fi
echo "Coeus: dataset=$dataset F=$features tf=$tf k=$k_val"
python baselines/coeus/run_coeus.py \
    --dataset "$DATASET_DIR" \
    --name "$dataset" \
    --k "$k_val" \
    --features "$features" \
    --tf "$tf" \
    --results-root "$RESULTS_ROOT" \
    --token-cache "$COEUS_TOKEN_CACHE" --require-token-cache \
    --parallelism "${SLURM_CPUS_PER_TASK:-1}" "${TIMING_ARGS[@]}"
