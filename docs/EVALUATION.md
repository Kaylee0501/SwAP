# Evaluation

## Benchmarks and data preparation

| Benchmark | Source | Split | Questions |
|---|---|---|---:|
| MATH-500 | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | test | 500 |
| AMC23 | [math-ai/amc23](https://huggingface.co/datasets/math-ai/amc23) | test | 40 |
| AIME24 | [HuggingFaceH4/aime_2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024) | train | 30 |
| AIME25 | [yentinglin/aime_2025](https://huggingface.co/datasets/yentinglin/aime_2025) | train | 30 |
| GPQA Diamond | [Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa) | gpqa_diamond / train | 198 |

Dataset split names above are the names on Hugging Face; all five datasets are used only for evaluation here. GPQA answer choices are shuffled with seed 42. Obtain GPQA access on Hugging Face and authenticate with `hf auth login` before preparing it.

```bash
python -m swap.prepare_data eval --output-dir data/eval
```

Each parquet file has a companion manifest with the source dataset, fingerprint, selected revision, and preparation settings. Existing files are kept unless `--overwrite` is supplied. Use `--revision <commit>` with one selected dataset to pin its exact source revision.

## Sampling and metrics

To run a single benchmark, use the same selection for preparation and evaluation:

```bash
python -m swap.prepare_data eval --datasets math500
CUDA_VISIBLE_DEVICES=0 python -m swap.evaluate \
  --datasets math500 --output-dir outputs/eval-math500
```

Supported names are `math500`, `amc23`, `aime2024`, `aime2025`, and `gpqa`. A comma-separated selection such as `--datasets math500,aime2024` runs just those benchmarks. To check the pipeline on a few questions before a full run, add `--limit 2 --n 1 --max-tokens 1024` and use a fresh output directory.

For the complete math and science suite:

```bash
CUDA_VISIBLE_DEVICES=0 python -m swap.evaluate \
  --model Kaylee0501/SwAP-1.5B-theta0.3 \
  --data-dir data/eval \
  --n 16 --temperature 0.8 --top-p 0.95 --max-tokens 16384 \
  --seed 0 --output-dir outputs/eval-swap-1.5b
```

The prompt uses the model's chat template. Math problems receive the same boxed-answer instruction as training; GPQA uses its multiple-choice prompt.

- **Pass@1** averages correctness over the 16 sampled responses for each question, then averages over questions. It is not the probability that at least one of 16 samples is correct.
- **Response length** counts all generated token IDs, including reasoning and final answer tokens.
- **Macro average** weights each selected benchmark equally. The default five-benchmark average excludes LiveCodeBench; the six-benchmark paper average includes it.
- **Truncation rate** is the fraction of responses whose generation ended at the token limit.

Math is graded with the same Math-Verify configuration as the training reward. GPQA uses the `Answer: A/B/C/D` format. Sampling seed, GPU layout, and dataset/model revisions affect results and should be recorded when comparing runs.

For tensor parallelism:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m swap.evaluate \
  --tensor-parallel-size 2 --output-dir outputs/eval-swap-tp2
```

To evaluate the base model, change `--model` to `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` and use a separate output directory with identical evaluation settings.

## Output files

| File | Contents |
|---|---|
| `config.json` | CLI settings and prepared-dataset SHA-256 hashes |
| `predictions.jsonl` | Generated text, token counts, question/sample IDs, and finish reasons |
| `scores.jsonl` | Predictions with per-response correctness scores |
| `summary.json` | Per-benchmark metrics and macro averages |

The evaluator rejects incomplete or duplicated sample sets. Regrade a saved prediction file without loading a model:

```bash
python -m swap.evaluate \
  --predictions outputs/eval-swap-1.5b/predictions.jsonl \
  --output-dir outputs/eval-regraded --score-workers 8
```

Use the same dataset selection, prompt settings, and `--n` as generation. Set `--score-workers 0` for serial grading. Existing output directories must be empty unless `--overwrite` is supplied.

## LiveCodeBench

LiveCodeBench evaluates generated programs with its own execution harness, separately from the math/GPQA grader. Follow the [official repository](https://github.com/LiveCodeBench/LiveCodeBench) for installation and benchmark releases.

For custom generations, the official evaluator accepts a JSON array:

```json
[
  {"question_id": "id1", "code_list": ["<first Python program>", "<second Python program>"]},
  {"question_id": "id2", "code_list": ["<first Python program>", "<second Python program>"]}
]
```

`code_list` contains extracted programs, not the full reasoning transcript. In the LiveCodeBench environment, use:

```bash
python -m lcb_runner.runner.custom_evaluator \
  --custom_output_file /path/to/custom_outputs.json
```

Pin the harness commit, benchmark release/date range, prompt format, and sampling configuration when reporting results. Use the harness's supported isolation for executing generated programs. The built-in `swap.evaluate` does not execute code submissions or compute LiveCodeBench scores.
