"""Evaluate sampled pass@1 and response length on math and GPQA benchmarks."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import time

from swap.prepare_data import EVAL_FILES, MATH_SUFFIX


def load_items(data_dir, names, limit=None, add_suffix=True):
    import pandas as pd

    items = []
    for name in names:
        if name not in EVAL_FILES:
            raise ValueError(f"Unknown benchmark {name!r}; choose from {', '.join(EVAL_FILES)}")
        frame = pd.read_parquet(Path(data_dir) / EVAL_FILES[name])
        rows = frame.to_dict("records")
        if limit is not None:
            rows = rows[:limit]
        for index, row in enumerate(rows):
            messages = row["prompt"]
            messages = ast.literal_eval(messages) if isinstance(messages, str) else list(messages)
            reward = row["reward_model"]
            reward = ast.literal_eval(reward) if isinstance(reward, str) else dict(reward)
            content = messages[-1]["content"]
            if add_suffix and name != "gpqa" and "boxed" not in content:
                content += MATH_SUFFIX
            items.append({"dataset": name, "idx": index, "content": content, "gt": str(reward["ground_truth"])})
    if not items:
        raise ValueError("No evaluation examples were loaded")
    return items


def generate(args, items, path):
    # vLLM V1 owns worker processes. Explicitly shut them down before grading.
    os.environ.setdefault("VLLM_USE_V1", "1")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": item["content"]}], tokenize=False, add_generation_prompt=True
        )
        for item in items
    ]
    llm = LLM(
        model=args.model,
        revision=args.revision,
        tokenizer_revision=args.revision,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_tokens + 2048,
        enable_prefix_caching=True,
        seed=args.seed,
        max_num_seqs=args.max_num_seqs,
        dtype="auto",
        compilation_config={"use_inductor": False},
    )
    try:
        sampling = SamplingParams(
            n=args.n, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, max_tokens=args.max_tokens
        )
        outputs = llm.generate(prompts, sampling)
        temporary = path.with_suffix(".jsonl.tmp")
        with temporary.open("w") as handle:
            for item, output in zip(items, outputs, strict=True):
                for sample, candidate in enumerate(output.outputs):
                    record = {
                        "dataset": item["dataset"],
                        "idx": item["idx"],
                        "k": sample,
                        "text": candidate.text,
                        "ntok": len(candidate.token_ids),
                        "finish": candidate.finish_reason,
                    }
                    handle.write(json.dumps(record) + "\n")
        os.replace(temporary, path)
    finally:
        core = getattr(llm.llm_engine, "engine_core", None)
        if core is not None:
            core.shutdown()


def grade_one(job):
    record, ground_truth = job
    if record["dataset"] == "gpqa":
        match = re.search(r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?", record["text"])
        return float(bool(match and match.group(1).upper() == ground_truth))
    from verl.utils.reward_score.math_verify import compute_score

    return float(compute_score(record["text"], ground_truth))


def score_records(records, items, expected_n, workers=0):
    ground_truth = {(item["dataset"], item["idx"]): item["gt"] for item in items}
    counts, seen, jobs = Counter(), set(), []
    for record in records:
        key = record["dataset"], record["idx"]
        sample_key = (*key, record["k"])
        if key not in ground_truth:
            raise ValueError(f"Prediction does not belong to the evaluation dataset: {key}")
        if sample_key in seen:
            raise ValueError(f"Duplicate prediction: {sample_key}")
        if not isinstance(record["ntok"], int) or record["ntok"] < 0:
            raise ValueError("Each prediction needs a nonnegative integer ntok")
        seen.add(sample_key)
        counts[key] += 1
        jobs.append((record, ground_truth[key]))
    if set(counts) != set(ground_truth) or any(count != expected_n for count in counts.values()):
        raise ValueError(f"Expected exactly {expected_n} samples for every evaluation question")
    if workers <= 0:
        return [grade_one(job) for job in jobs]
    # Spawn avoids inheriting GPU state from the generation process.
    pool = mp.get_context("spawn").Pool(workers)
    try:
        scores = pool.map(grade_one, jobs, chunksize=32)
    except BaseException:
        pool.terminate()
        raise
    else:
        pool.close()
        return scores
    finally:
        pool.join()


def summarize(records, scores):
    grouped = defaultdict(list)
    for record, score in zip(records, scores, strict=True):
        grouped[record["dataset"]].append((record, score))
    datasets = {}
    for name, values in grouped.items():
        per_question = defaultdict(list)
        for record, score in values:
            per_question[record["idx"]].append(score)
        accuracy = sum(sum(values) / len(values) for values in per_question.values()) / len(per_question)
        datasets[name] = {
            "accuracy": 100 * accuracy,
            "mean_tokens": sum(record["ntok"] for record, _ in values) / len(values),
            "num_questions": len(per_question),
            "num_samples": len(values),
            "truncation_rate": sum(record["finish"] == "length" for record, _ in values) / len(values),
        }
    return {
        "datasets": datasets,
        "macro_average": {
            key: sum(row[key] for row in datasets.values()) / len(datasets) for key in ("accuracy", "mean_tokens")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Kaylee0501/SwAP-1.5B-theta0.3")
    parser.add_argument("--revision", help="Optional Hugging Face model revision")
    parser.add_argument("--data-dir", default="data/eval")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--datasets", default=",".join(EVAL_FILES))
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Use the first N questions per benchmark for a smoke test")
    parser.add_argument("--no-suffix", action="store_true")
    parser.add_argument("--predictions", help="Grade an existing prediction JSONL without loading a model")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if min(args.n, args.tensor_parallel_size, args.max_tokens, args.max_num_seqs) < 1:
        parser.error("n, tensor-parallel-size, max-tokens, and max-num-seqs must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if not 0 < args.top_p <= 1 or args.temperature < 0 or args.score_workers < 0:
        parser.error("Invalid sampling or scoring settings")
    output = Path(args.output_dir).expanduser()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        parser.error(f"{output} is not empty; use a new output directory or --overwrite")
    names = args.datasets.split(",")
    if len(names) != len(set(names)):
        parser.error("Duplicate dataset names")
    items = load_items(args.data_dir, names, args.limit, not args.no_suffix)
    output.mkdir(parents=True, exist_ok=True)
    manifest = vars(args).copy()
    manifest["data_sha256"] = {
        name: hashlib.sha256((Path(args.data_dir) / EVAL_FILES[name]).read_bytes()).hexdigest() for name in names
    }
    (output / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    start = time.monotonic()
    predictions = Path(args.predictions) if args.predictions else output / "predictions.jsonl"
    if args.predictions is None:
        generate(args, items, predictions)
    with predictions.open() as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    scores = score_records(records, items, args.n, args.score_workers)
    summary = summarize(records, scores)
    summary["evaluation"] = manifest
    summary["seconds"] = time.monotonic() - start
    with (output / "scores.jsonl").open("w") as handle:
        for record, score in zip(records, scores, strict=True):
            handle.write(json.dumps({**record, "score": score}) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, metrics in summary["datasets"].items():
        print(f"{name:12s} pass@1={metrics['accuracy']:.2f}%  tokens={metrics['mean_tokens']:.0f}")
    average = summary["macro_average"]
    print(f"Macro average: pass@1={average['accuracy']:.2f}%  tokens={average['mean_tokens']:.0f}")


if __name__ == "__main__":
    main()
