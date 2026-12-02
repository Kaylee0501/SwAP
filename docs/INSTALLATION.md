# Installation notes

Use Linux, a fresh Python 3.12 environment, and NVIDIA GPUs. The pinned package versions in [`requirements.txt`](../requirements.txt) match the reference training stack. Install this repository rather than a separate PyPI copy of `verl`, so the SwAP reward manager and advantage implementation are available.

## Install from source

```bash
git clone https://github.com/Kaylee0501/step-GRPO.git
cd step-GRPO

python3.12 -m venv .venv
source .venv/bin/activate
bash scripts/install.sh
```

The installer sets up the CUDA 12.8 PyTorch wheels, this repository and its runtime dependencies, then FlashAttention. Building FlashAttention requires a compatible local CUDA toolkit and a C++ compiler; if you prefer the prebuilt wheel below, use the manual installation steps instead. Set `MAX_JOBS=2 bash scripts/install.sh` to reduce build parallelism on a machine with limited RAM.

### Manual installation

With the environment activated and your working directory set to this repository:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements/torch.txt
python -m pip install -e . ninja packaging
MAX_JOBS=4 python -m pip install -r requirements/flash-attn.txt --no-build-isolation
```

The reference environment uses PyTorch 2.7.1 with CUDA 12.8, vLLM 0.10.0, Transformers 4.54.1, and FlashAttention 2.8.3. Version pins live in [`requirements.txt`](../requirements.txt), [`requirements/torch.txt`](../requirements/torch.txt), and [`requirements/flash-attn.txt`](../requirements/flash-attn.txt). FlashAttention is installed separately because it needs PyTorch during its build.

## CUDA and FlashAttention

The reference stack is Linux x86-64, PyTorch 2.7.1 + CUDA 12.8, and FlashAttention 2.8.3. The PyTorch wheel provides its CUDA runtime; compiling FlashAttention from source additionally requires a compatible local CUDA toolkit and a C++ compiler.

For this exact Python/PyTorch/platform combination, replace the last manual installation command with the upstream prebuilt wheel:

```bash
python -m pip install \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
```

For another supported platform, build after installing PyTorch:

```bash
python -m pip install ninja packaging
MAX_JOBS=4 python -m pip install -r requirements/flash-attn.txt --no-build-isolation
```

Check your environment:

```bash
python -m pip check
python -c 'import torch, vllm, flash_attn, transformers; print(torch.__version__, vllm.__version__, flash_attn.__version__, transformers.__version__)'
python -c 'import verl; print(verl.__file__)'
python -m swap.train --cfg job --resolve
```

The last command prints the resolved training configuration without launching training. `verl.__file__` should point into this checkout when using an editable installation.

## Inference only

If you only need the model, `swap.infer` uses Transformers and does not require vLLM, Ray, or FlashAttention. From this checkout, in a fresh environment with an appropriate PyTorch installation:

```bash
python -m pip install transformers==4.54.1 accelerate==1.15.0
CUDA_VISIBLE_DEVICES=0 python -m swap.infer --prompt "What is the sum of the first 100 positive integers?"
```

## GPU memory

The training recipe uses four GPUs, bf16, FSDP, FlashAttention, and gradient checkpointing. Memory needs depend on GPU capacity and generated sequence lengths. On a smaller GPU, reduce the scoring batch size and vLLM memory fraction, or increase rollout tensor parallelism; see [training notes](TRAINING.md). Smoke-test a short run before allocating a full training job.
