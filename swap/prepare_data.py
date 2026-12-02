"""Create verl parquet files from DeepScaleR and the evaluation benchmarks."""

import argparse
import json
import random
from pathlib import Path

MATH_SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."
EVAL_SOURCES = {
    "math500": ("HuggingFaceH4/MATH-500", None, "test", "problem"),
    "amc23": ("math-ai/amc23", None, "test", "question"),
    "aime2024": ("HuggingFaceH4/aime_2024", None, "train", "problem"),
    "aime2025": ("yentinglin/aime_2025", None, "train", "problem"),
    "gpqa": ("Idavidrein/gpqa", "gpqa_diamond", "train", "Question"),
}
EVAL_FILES = {name: f"{name}_test.parquet" for name in EVAL_SOURCES}
EVAL_FILES["gpqa"] = "gpqa_diamond_test.parquet"
GPQA_TEMPLATE = (
    "Answer the following multiple choice question. The last line of your response should be of the following "
    "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before "
    "answering.\n\n{Question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)


def training_record(example, index, split):
    question, answer = str(example["problem"]), str(example["answer"])
    if not question.strip():
        raise ValueError(f"Empty question at row {index}")
    return {
        "data_source": "deepscaler-verify",
        "prompt": [{"role": "user", "content": question + MATH_SUFFIX}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"split": split, "index": index},
    }


def evaluation_record(name, example, index, rng):
    if name == "gpqa":
        choices = [example[f"Incorrect Answer {i}"] for i in (1, 2, 3)]
        rng.shuffle(choices)
        gold = rng.randint(0, 3)
        choices.insert(gold, example["Correct Answer"])
        content = GPQA_TEMPLATE.format(Question=example["Question"], **dict(zip("ABCD", choices)))
        answer = "ABCD"[gold]
    else:
        content = str(example[EVAL_SOURCES[name][3]])
        answer = str(example["answer"])
    return {"prompt": [{"role": "user", "content": content}], "reward_model": {"ground_truth": answer}, "index": index}


def read_json_records(path):
    path = Path(path).expanduser()
    with path.open(encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in handle if line.strip()]
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError("Input JSON must be a list of problem/answer records")
    return records


def write_parquet(records, path):
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(path, index=False)
    print(f"Wrote {len(records)} examples to {path}")


def prepare_train(args):
    if args.train_size < 1 or args.val_size < 1:
        raise ValueError("train-size and val-size must be positive")
    if args.input:
        rows = read_json_records(args.input)
        source = str(Path(args.input).expanduser().resolve())
        fingerprint = None
    else:
        from datasets import load_dataset

        rows = load_dataset(args.dataset, split="train", revision=args.revision)
        source = args.dataset
        fingerprint = rows._fingerprint
    count = args.train_size + args.val_size
    if len(rows) < count:
        raise ValueError(f"Need {count} rows, found {len(rows)}; adjust --train-size / --val-size")
    output = Path(args.output_dir).expanduser()
    if any((output / f).exists() for f in ("train.parquet", "test.parquet")) and not args.overwrite:
        raise FileExistsError(f"Prepared data already exists in {output}; use --overwrite to replace it")
    write_parquet([training_record(rows[i], i, "train") for i in range(args.train_size)], output / "train.parquet")
    write_parquet(
        [training_record(rows[args.train_size + i], i, "test") for i in range(args.val_size)], output / "test.parquet"
    )
    manifest = {
        "source": source,
        "requested_revision": args.revision,
        "dataset_fingerprint": fingerprint,
        "train_rows": args.train_size,
        "validation_rows": args.val_size,
        "split": "contiguous, no shuffle",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def prepare_eval(args):
    from datasets import load_dataset

    output = Path(args.output_dir).expanduser()
    names = args.datasets.split(",")
    unknown = set(names) - EVAL_SOURCES.keys()
    if unknown:
        raise ValueError(f"Unknown datasets: {sorted(unknown)}")
    for name in names:
        target = output / EVAL_FILES[name]
        if target.exists() and not args.overwrite:
            print(f"Keeping existing {target}")
            continue
        repo, config, split, _ = EVAL_SOURCES[name]
        data = load_dataset(repo, name=config, split=split, revision=args.revision)
        rng = random.Random(args.seed)
        records = [evaluation_record(name, row, i, rng) for i, row in enumerate(data)]
        write_parquet(records, target)
        manifest = {
            "dataset": repo,
            "config": config,
            "split": split,
            "rows": len(data),
            "requested_revision": args.revision,
            "dataset_fingerprint": data._fingerprint,
            "choice_shuffle_seed": args.seed if name == "gpqa" else None,
        }
        target.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    train = subs.add_parser("train", help="DeepScaleR: first 40,000 train rows, next 300 validation rows")
    train.add_argument("--dataset", default="agentica-org/DeepScaleR-Preview-Dataset")
    train.add_argument("--input", help="Use a local problem/answer JSON or JSONL file")
    train.add_argument("--train-size", type=int, default=40000)
    train.add_argument("--val-size", type=int, default=300)
    train.add_argument("--output-dir", default="data/deepscaler")
    train.set_defaults(func=prepare_train)
    evaluation = subs.add_parser("eval", help="Prepare math and GPQA evaluation prompts")
    evaluation.add_argument("--datasets", default=",".join(EVAL_SOURCES))
    evaluation.add_argument("--seed", type=int, default=42)
    evaluation.add_argument("--output-dir", default="data/eval")
    evaluation.set_defaults(func=prepare_eval)
    for sub in (train, evaluation):
        sub.add_argument("--revision", default=None, help="Optional Hugging Face dataset commit")
        sub.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
