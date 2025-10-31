# preprocess_gsm8k_dynamic.py
import argparse, os, re, datasets

def extract_solution(solution_str):
    solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
    assert solution is not None
    final_solution = solution.group(0)
    final_solution = final_solution.split("#### ")[1].replace(",", "")
    return final_solution

INSTRUCTIONS = [
    "Let's think step by step and put the final answer after '####'.",
    "First reason it out briefly, then give the final answer after '####'.",
    "Show key intermediate steps concisely; end with '#### final'.",
    "Be precise but terse; final numeric answer after '####'.",
    "Solve systematically; conclude with '#### <number>'.",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=os.path.expanduser("./data/gsm8k"))
    args = parser.parse_args()

    data_source = "openai/gsm8k"
    ds = datasets.load_dataset(data_source, "main")
    train, test = ds["train"], ds["test"]

    def make_map_fn(split):
        def process_fn(example, idx):
            q_raw = example["question"].strip()
            a_raw = example["answer"]
            y = extract_solution(a_raw)

            # default prompt uses the first variant (we will override during training)
            default_user = f"{q_raw} {INSTRUCTIONS[0]}"

            return {
                "data_source": data_source,
                "prompt": [{"role": "user", "content": default_user}],
                "prompt_variants": INSTRUCTIONS,     # K instructions you defined
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": y},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": a_raw,
                    "question": q_raw,
                },
            }
        return process_fn

    train = train.map(function=make_map_fn("train"), with_indices=True)
    test  = test.map(function=make_map_fn("test"),  with_indices=True)

    os.makedirs(args.local_dir, exist_ok=True)
    train.to_parquet(os.path.join(args.local_dir, "train.parquet"))
    test.to_parquet(os.path.join(args.local_dir, "test.parquet"))
