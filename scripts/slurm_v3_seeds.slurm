#!/bin/bash
# v3 part C: seeds 1 and 2 of the question-aware retrained LLMLingua-2 (ll2q), so that the key comparison
# with ConKeep uses 3 seeds on both sides; 1.5B reads plus the 3B reader at r=0.1/0.2.
#SBATCH --job-name=conkeep_v3s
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
for s in 1 2; do
  [ -f ../checkpoints/conkeep_ll2q_s$s/model.pt ] || $PY -m ccc.train --variant ll2q --seed $s --accum 2
done
$PY -m ccc.fast_eval --phase compress --seeds 1,2          # appends llmlingua2_q_s1/s2 only
$PY -m ccc.fast_eval --phase read
$PY -m ccc.reread --reader Qwen/Qwen2.5-3B-Instruct --bits 4 --tag qwen3b --bs 32 --ratios 0.1,0.2 \
  --methods '^llmlingua2_q_s[12]$'
echo "V3S_DONE $(date)"
