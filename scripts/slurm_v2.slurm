#!/bin/bash
# Finish the v2 evaluation on a SLURM GPU cluster: 1.5B reads for the remaining test sets, then the 3B / 7B re-reads.
#
#   bash scripts/cluster_setup.sh          # once, on the login node
#   sbatch scripts/slurm_v2.slurm        # from the repo root
#
# Uses the compressed contexts already in results/ctx_*.jsonl (made on the laptop), so no ConKeep
# checkpoints are needed and every reader sees exactly the laptop's compressed text. Reads already in
# results/readcache_*.jsonl are reused, and progress is saved, so a timed-out job can simply be resubmitted.
#
# Check partition / gres names with `sinfo` first and adjust below if your cluster calls them differently.
#SBATCH --job-name=conkeep_v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm_%x_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
BASE=${CONKEEP_BASE:-/scratch/$USER/conkeep}
export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

# Batch shells on our cluster have no `module` command, so use the env's python directly (no conda activate).
export PATH="$BASE/env/bin:$PATH"
# Scratch cleanup removes files with old modification times, and pip keeps the wheels' old dates; refresh them.
find "$BASE/env" -exec touch -h {} + 2>/dev/null || true
python -c "import torch, transformers, bitsandbytes, pandas, rank_bm25, pynvml" \
  || { echo "ENV BROKEN: rebuild with scripts/cluster_setup.sh"; exit 1; }

echo "=== $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd src

# 1) main reader (Qwen2.5-1.5B, fp16, greedy) on all four sets; Syn-ID is fully cached
python -W ignore -m ccc.fast_eval --phase read --bs "${BS:-64}"

# 2) larger readers on the same compressed contexts, 4-bit NF4 as stated in the paper
python -W ignore -m ccc.reread --reader Qwen/Qwen2.5-3B-Instruct --bits 4 --tag qwen3b --bs 32 --ratios 0.1,0.2,1.0 \
  --methods '^(full|llmlingua2|llmlingua2_ft_s0|conkeep_base_s0|conkeep_full_s0)$'
python -W ignore -m ccc.reread --reader Qwen/Qwen2.5-7B-Instruct --bits 4 --tag qwen7b --bs 16 --ratios 0.2,1.0 \
  --methods '^(full|llmlingua2_ft_s0|conkeep_base_s0|conkeep_full_s0)$'

echo "V2_DONE $(date)"
