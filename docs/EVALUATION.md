# Evaluation

## One benchmark

Prepare MATH-500 and evaluate [SwAP-1.5B](https://huggingface.co/Kaylee0501/SwAP-1.5B):

```bash
python -m swap.prepare_data eval --datasets math500
CUDA_VISIBLE_DEVICES=0 python -m swap.evaluate \
  --datasets math500 --output-dir outputs/eval-math500
```

Supported names are `math500`, `amc23`, `aime2024`, `aime2025`, and `gpqa`. Use the same selection in both commands; comma-separated names such as `--datasets math500,aime2024` evaluate a subset.

## All five benchmarks

```bash
python -m swap.prepare_data eval
CUDA_VISIBLE_DEVICES=0 python -m swap.evaluate \
  --output-dir outputs/eval-swap-1.5b
```

GPQA requires [dataset access](https://huggingface.co/datasets/Idavidrein/gpqa) and `hf auth login`.

Sampling follows the paper: **16 samples per question, temperature 0.6, top-p 0.95, and a maximum of 32,768 tokens**. Accuracy and average response length are saved in `summary.json` under the output directory.

## Custom model and data paths

```bash
CUDA_VISIBLE_DEVICES=0 python -m swap.evaluate \
  --model /path/to/hf-model \
  --data-dir /path/to/prepared/eval \
  --datasets math500 \
  --output-dir outputs/eval-my-model
```

Use a Hugging Face model ID or a local model directory for `--model`. To prepare evaluation data in a custom location, add `--output-dir /path/to/prepared/eval` to `swap.prepare_data eval`.
