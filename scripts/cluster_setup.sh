#!/bin/bash
# One-time setup on the cluster LOGIN node (it has internet; compute nodes may not).
# Run from the repo root:   bash scripts/cluster_setup.sh
# Creates the conda env and downloads the three reader models into $HF_HOME.
set -eo pipefail
# Home on the cluster has a small quota, so the env, pip/conda caches and models all live on scratch (~35 GB).
BASE=${CONKEEP_BASE:-/scratch/$USER/conkeep}
mkdir -p "$BASE"
export HF_HOME=$BASE/hf_cache PIP_CACHE_DIR=$BASE/pip_cache CONDA_PKGS_DIRS=$BASE/conda_pkgs TMPDIR=$BASE/tmp
mkdir -p "$TMPDIR"

module load Anaconda3/2024.06
source "$(conda info --base)/etc/profile.d/conda.sh"
[ -x "$BASE/env/bin/python" ] || conda create -y -p "$BASE/env" python=3.12
conda activate "$BASE/env"
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt bitsandbytes

python - <<'EOF'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
    print(snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
EOF
echo "SETUP_DONE  (HF_HOME=$HF_HOME)"
