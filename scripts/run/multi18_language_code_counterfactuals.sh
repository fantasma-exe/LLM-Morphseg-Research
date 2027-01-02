#!/bin/bash
#SBATCH --job-name=multi18-code-swaps
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --output=/userspace/fat/node_logs/%x-%j-%N.out
#SBATCH --error=/userspace/fat/node_logs/%x-%j-%N.err

set -euo pipefail

JOB_ID="${SLURM_JOB_ID:?Submit this script with sbatch}"
CLUSTER_ROOT="${MORPHSEG_CLUSTER_ROOT:-/userspace/fat}"
PROJECT_DIR="${CLUSTER_ROOT}/LLM-Morphseg-Research"
UV_PATH="${PROJECT_DIR}/tools/uv"
RUN_DIR="outputs/2026-12-31/18-21-42_multi18-language-code_140809"
OUT_DIR="${RUN_DIR}/interp/held_out_code_swaps_${JOB_ID}"

cd "$PROJECT_DIR"

export XDG_CACHE_HOME="${CLUSTER_ROOT}/.cache"
export XDG_CONFIG_HOME="${CLUSTER_ROOT}/.config"
export HF_HOME="${XDG_CACHE_HOME}/huggingface"
export UV_CACHE_DIR="${XDG_CACHE_HOME}/uv"
export UV_PYTHON_INSTALL_DIR="${CLUSTER_ROOT}/.local/share/uv/python"
export PYTHONPYCACHEPREFIX="${XDG_CACHE_HOME}/pycache"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

"$UV_PATH" run python analyzers/collect_counterfactuals.py held-out \
    --run-dir "$RUN_DIR" \
    --out-dir "$OUT_DIR" \
    --n-words 150 \
    --seed 42 \
    --batch-size 64 \
    "$@"
