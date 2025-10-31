#!/usr/bin/env bash
# Script to run inference on a trained model and evaluate on a benchmark dataset
set -xeuo pipefail

# Parameters (can be overridden with environment variables)
MODEL_PATH=${MODEL_PATH:-"./checkpoints/deepseek_1.5b_deepscaler_3000/global_step_110/actor/huggingface"}  # Path to your trained model checkpoint
DATASET_PATH=${DATASET_PATH:-"./data/ms-swift/math.parquet"}  # Path to benchmark dataset
OUTPUT_PATH=${OUTPUT_PATH:-"./data/ms-swift/deepscaler3000_math_results.parquet"}  # Path to save inference results
BENCHMARK_NAME=${BENCHMARK_NAME:-"math"}  # Benchmark name (gsm8k, math, etc.)
PROMPT_KEY=${PROMPT_KEY:-"prompt"}  # Column name for prompt in dataset
NGPUS=${NGPUS:-8}  # Number of GPUs to use

# Create output directory if it doesn't exist
mkdir -p "$(dirname "$OUTPUT_PATH")"

# Step 1: Run inference to generate completions on benchmark dataset
echo "Running inference on $BENCHMARK_NAME using model $MODEL_PATH"
python -m verl.trainer.main_generation \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=$NGPUS \
    data.path="$DATASET_PATH" \
    data.prompt_key="$PROMPT_KEY" \
    data.n_samples=1 \
    data.output_path="$OUTPUT_PATH" \
    model.path="$MODEL_PATH" \
    rollout.temperature=1.0 \
    rollout.top_k=50 \
    rollout.top_p=0.7 \
    rollout.prompt_length=512 \
    rollout.response_length=8192 \
    rollout.max_model_len=8704 \
    rollout.max_num_batched_tokens=12288 \
    rollout.tensor_model_parallel_size=2 \
    rollout.gpu_memory_utilization=0.8

# # Step 2: Run evaluation to compute the performance against ground truth
# echo "Evaluating model performance on $BENCHMARK_NAME"
# python -m verl.trainer.main_eval \
#     data.path="$OUTPUT_PATH" \
#     data.response_key="responses" \
#     data.data_source_key="data_source" \
#     data.reward_model_key="reward_model"

# echo "Inference and evaluation completed. Results saved to $OUTPUT_PATH"


# python scripts/legacy_model_merger.py merge \
#     --backend fsdp \
#     --local_dir ./checkpoints/deepseek_1.5b_deepscaler_3000/global_step_110 \
#     --target_dir ./checkpoints/deepseek_1.5b_deepscaler_3000


# python -m verl.model_merger merge \
#     --backend fsdp \
#     --local_dir ./checkpoints/verl_grpo/deepseek_1.5b_deepmath/global_step_110/actor \
#     --target_dir ./checkpoints/verl_grpo/deepseek_1.5b_deepmath/global_step_110/actor/huggingface