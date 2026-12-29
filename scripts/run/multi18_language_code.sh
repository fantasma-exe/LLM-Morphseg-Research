#!/bin/bash
#SBATCH --job-name=multi18-language-code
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
RUN_ROOT="${PROJECT_DIR}/outputs/$(date +%Y-%m-%d/%H-%M-%S)_multi18-language-code_${JOB_ID}"
SEED=42
SFT_STAGE=sft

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

COMMON_ARGS=(
    "experiment.id=${JOB_ID}"
    "const.seed=${SEED}"
    logger=csv
    model.model_cfg.model_name=model/Qwen/Qwen3-4b
    model.model_cfg.clean_memory_every_nsteps=10000
    model.model_cfg.use_grad_checkpointing=false
    model.quantization_cfg.use_quantization=false
    model/generation=qwen3-4b-gt
    model.generation.max_retries=0
    trainer.devices=1
    trainer.callbacks.3.refresh_rate=20
    datamodule/data_paths=base
    datamodule.data_sizes=null
    datamodule.train_dataloader_cfg.batch_size=8
    datamodule.val_dataloader_cfg.batch_size=64
)

run_train() {
    local train_condition="$1"
    local train_dir="${RUN_ROOT}/train/${train_condition}"

    printf 'Training %s in %s\n' "$train_condition" "$train_dir"
    # Draw a full split's worth of examples per epoch with the same sampler seed in both arms.
    "$UV_PATH" run do-train "${COMMON_ARGS[@]}" \
        "experiment.name=multi18-sft-${train_condition}" \
        "stage.name=${SFT_STAGE}" stage.init_from=null \
        trainer.max_epochs=3 trainer.accumulate_grad_batches=1 \
        "datamodule/prompt=${train_condition}_char_like" \
        datamodule/train_sampler=temperature \
        datamodule.train_sampler.num_samples=null \
        "+datamodule.train_sampler.seed=${SEED}" \
        "run_info_dir=${train_dir}" "run.dir=${train_dir}"
}

run_test_cell() {
    local weights="$1"
    local test_condition="$2"
    local test_dir="${RUN_ROOT}/test/${weights}/${test_condition}"
    local -a checkpoint_args=(test.ckpt_path=null)

    if [[ "$weights" == base ]]; then
        checkpoint_args+=(test.init_from=null run_info_dir=null)
    else
        checkpoint_args+=(
            "test.init_from=${SFT_STAGE}" +test.ckpt_type=best
            "run_info_dir=${RUN_ROOT}/train/${weights#sft_}"
        )
    fi

    printf 'Evaluating %s %s in %s\n' "$weights" "$test_condition" "$test_dir"
    "$UV_PATH" run run-test "${COMMON_ARGS[@]}" "${checkpoint_args[@]}" \
        "experiment.name=multi18-${weights}-test-${test_condition}" \
        "datamodule/prompt=${test_condition}_char_like" \
        +trainer.limit_test_batches=1.0 "run.dir=${test_dir}"
}

printf 'Multi18 language-code experiment output: %s\n' "$RUN_ROOT"
for train_condition in with_code without_code; do
    run_train "$train_condition"
done

for weights in base sft_with_code sft_without_code; do
    for test_condition in with_code without_code; do
        run_test_cell "$weights" "$test_condition"
    done
done
