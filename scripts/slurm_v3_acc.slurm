#!/bin/bash
# v3 additions on a SLURM GPU cluster, part A (accuracy): retrain seed-0 models here, lambda sweep, the new baselines
# (LongLLMLingua, question-aware LLMLingua-2, BM25 + constraint spans) on the four test sets with all readers,
# and the long-context SQuAD-C set.  Part B (slurm_v3_eff.slurm) runs the energy study afterwards.
#
#   sbatch scripts/slurm_v3_acc.slurm      (from the repo root; data/squad_long.jsonl built on the login node)
#
# Existing contexts in results/ctx_*.jsonl (laptop models) are never rewritten: fast_eval appends new methods only.
#SBATCH --job-name=conkeep_v3a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm_%x_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
BASE=${CONKEEP_BASE:-/scratch/$USER/conkeep}
export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PATH="$BASE/env/bin:$PATH" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
find "$BASE/env" -exec touch -h {} + 2>/dev/null || true
python -c "import torch, transformers, bitsandbytes, pandas, rank_bm25, pynvml" \
  || { echo "ENV BROKEN: rebuild with scripts/cluster_setup.sh"; exit 1; }
echo "=== $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd src
PY="python -W ignore"

# 1) seed-0 models trained on this machine (same code and data as the laptop models)
for v in base full ll2 ll2q; do
  ACC=1; case $v in ll2*) ACC=2;; esac   # mBERT-base: 2 x 16 = batch 32 within 16 GB
  [ -f ../checkpoints/conkeep_${v}_s0/model.pt ] || $PY -m ccc.train --variant $v --seed 0 --accum $ACC
done
# 2) lambda sweep with these models (reader-free CRR / recall, 4 test sets)
[ -f ../results/lam_sweep.csv ] || $PY -m ccc.lam_sweep

# 3) new baselines on the four test sets: compress (append) then read with the 1.5B reader
$PY -m ccc.fast_eval --phase compress --seeds 0
$PY -m ccc.fast_eval --phase read

# 4) the same new methods with the larger readers, and a non-Qwen reader (Phi-3.5-mini) for the main methods
NEW='^(bm25|bm25_tags|longllmlingua|llmlingua2_q_s0)$'
$PY -m ccc.reread --reader Qwen/Qwen2.5-3B-Instruct --bits 4 --tag qwen3b --bs 32 --ratios 0.1,0.2 --methods "$NEW"
$PY -m ccc.reread --reader Qwen/Qwen2.5-7B-Instruct --bits 4 --tag qwen7b --bs 16 --ratios 0.2 --methods "$NEW"
$PY -m ccc.reread --reader microsoft/Phi-3.5-mini-instruct --tag phi35 --bs 16 --ratios 0.1,0.2,1.0 \
  --methods '^(full|bm25|bm25_tags|llmlingua2|longllmlingua|llmlingua2_ft_s0|llmlingua2_q_s0|conkeep_base_s0|conkeep_full_s0)$'

# 5) long-context SQuAD-C (~750 words per context), seed-0 models
$PY -m ccc.fast_eval --phase compress --sets squad_long --seeds 0 --out ../results_long
$PY -m ccc.fast_eval --phase read --sets squad_long --out ../results_long --bs 16

echo "V3A_DONE $(date)"
