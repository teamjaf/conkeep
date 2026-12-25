#!/bin/bash
# v3 part B (energy study) on one V100-16GB: per method at r=0.2, compressor GPU time/energy and CPU latency;
# reader time/energy/peak memory at batch 32 (data order), batch 32 length-sorted and batch 1; prefill-only
# pass at batch 1; energy in total and above idle.  Run after slurm_v3_acc.slurm (needs its checkpoints):
#
#   sbatch --dependency=afterok:<jobA> scripts/slurm_v3_eff.slurm
#SBATCH --job-name=conkeep_v3e
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=results/slurm_%x_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
BASE=${CONKEEP_BASE:-/scratch/$USER/conkeep}
export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PATH="$BASE/env/bin:$PATH"
find "$BASE/env" -exec touch -h {} + 2>/dev/null || true
echo "=== $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv,noheader
lscpu | grep -E "Model name|^CPU\(s\)" || true
cd src
PY="python -W ignore"
$PY -m ccc.fast_eval --phase eff2 --eff_n 150 --cpu_threads 8                      # 4 test sets, 600 queries
$PY -m ccc.fast_eval --phase eff2 --eff_sets squad_long --eff_n 300 --cpu_threads 8 --eff_out efficiency_v100_long.csv
echo "V3E_DONE $(date)"
