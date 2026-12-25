#!/bin/bash
# v3 part A, step 5 only: long-context SQuAD-C (~750 words per context) with the seed-0 models.
#SBATCH --job-name=conkeep_v3l
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm_%x_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
BASE=${CONKEEP_BASE:-/scratch/$USER/conkeep}
export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PATH="$BASE/env/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
find "$BASE/env" -exec touch -h {} + 2>/dev/null || true
echo "=== $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd src
PY="python -W ignore"
$PY -m ccc.fast_eval --phase compress --sets squad_long --seeds 0 --out ../results_long
$PY -m ccc.fast_eval --phase read --sets squad_long --out ../results_long --bs 16
echo "V3L_DONE $(date)"
