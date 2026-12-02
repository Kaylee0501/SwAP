#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON_BIN="${PYTHON:-python}"

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install -r requirements/torch.txt
# Editable installation reads the pinned runtime dependencies in requirements.txt.
"$PYTHON_BIN" -m pip install -e . ninja packaging
# FlashAttention needs the installed PyTorch when building its extension.
MAX_JOBS="${MAX_JOBS:-4}" "$PYTHON_BIN" -m pip install \
  -r requirements/flash-attn.txt --no-build-isolation
