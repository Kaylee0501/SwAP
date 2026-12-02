#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export CUDA_VISIBLE_DEVICES="${GPUS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
IFS=',' read -r -a SWAP_DEVICES <<< "$CUDA_VISIBLE_DEVICES"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_USE_V1=1
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1

exec python -m swap.train \
  "trainer.n_gpus_per_node=${#SWAP_DEVICES[@]}" \
  "actor_rollout_ref.rollout.tensor_model_parallel_size=${TP:-1}" \
  "$@"
