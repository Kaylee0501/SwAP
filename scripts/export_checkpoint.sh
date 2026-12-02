#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/export_checkpoint.sh <global_step_N/actor> <output_hf_directory>" >&2
  exit 2
fi
exec python -m verl.model_merger merge --backend fsdp --local_dir "$1" --target_dir "$2"
