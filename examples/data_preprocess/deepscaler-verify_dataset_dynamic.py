#!/usr/bin/env python3
# Copyright 2024

"""
Preprocess the deepscaler.jsonl dataset to parquet format
"""

import argparse
import json
import os
from pathlib import Path

import datasets

try:
    from verl.verl.utils.reward_score.math_reward import last_boxed_only_string, remove_boxed
except ImportError:
    # If VERL utils are not available, define simplified versions
    def last_boxed_only_string(s):
        """Get the last boxed content from a string."""
        import re
        boxed = re.findall(r'\\boxed{(.*?)}', s, re.DOTALL)
        if not boxed:
            return s
        return '\\boxed{' + boxed[-1] + '}'
    
    def remove_boxed(s):
        """Remove boxed wrapper from a string."""
        import re
        boxed = re.findall(r'\\boxed{(.*?)}', s, re.DOTALL)
        if not boxed:
            return s
        return boxed[-1]


def extract_solution(solution_str):
    """Extract the solution from a string with possibly boxed content."""
    return remove_boxed(last_boxed_only_string(solution_str))

# # instructions 1
# INSTRUCTIONS = [
#     "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
#     "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
#     "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 1024 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 1024 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 2048 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 2048 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 4096 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 4096 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 8192 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nKeep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
#     "\n\nKeep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
#     "\n\nKeep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
#     "\n\nLet's think step by step. Output the final answer within \\boxed{}.",
#     "\n\nLet's think step by step. Output the final answer within \\boxed{}.",
#     "\n\nLet's think step by step. Output the final answer within \\boxed{}.",
# ]

# instructions 2
INSTRUCTIONS = [
    "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
    "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
    "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
    "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
    "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
    "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
    "\n\nKeep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
    "\n\nKeep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
    "\n\nKeep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
    "\n\nKeep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
    "\n\nKeep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
    "\n\nLet's think step by step. Output the final answer within \\boxed{}.",
    "\n\nLet's think step by step. Output the final answer within \\boxed{}.",
    "\n\nLet's think step by step. Output the final answer within \\boxed{}.",
    "\n\nLet's think step by step. Output the final answer within \\boxed{}.",
    "\n\nLet's think step by step. Output the final answer within \\boxed{}.",
]

# INSTRUCTIONS = [
#     "Let's think step by step. Output the final answer within \\boxed{}.",
#     "\n\nDon't think. Directly provide your answer and clearly indicate your final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 1024 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 2048 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 4096 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "\n\nUse a thinking process to analyze the problem step-by-step. You have a thinking token budget of about 8192 tokens. (YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). Output the final answer within \\boxed{}.",
#     "Keep your <think> as short as possible, don't repeat your thought again and again. Output the final answer within \\boxed{}.",
# ]

def process_jsonl(file_path, train_size=10000, test_start=10000, test_end=12000):
    """
    Process the jsonl file and split into train and test datasets.
    
    Args:
        file_path: Path to the jsonl file
        train_size: Number of examples for training
        test_start: Start index for test examples
        test_end: End index for test examples
    
    Returns:
        train_data, test_data: Lists of processed examples
    """
    data = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    train_data = []
    test_data = []
    
    for idx, example in enumerate(data):
        if idx < train_size:
            split = "train"
            processed = process_example(example, idx, split)
            train_data.append(processed)
        elif test_start <= idx < test_end:
            split = "test"
            processed = process_example(example, idx - test_start, split)
            test_data.append(processed)
        
        if idx >= test_end:
            break
    
    return train_data, test_data


def process_example(example, idx, split):
    """
    Process a single example to the format needed for VERL.
    
    Args:
        example: Dictionary containing the example data
        idx: Index of the example
        split: Either "train" or "test"
    
    Returns:
        Processed example dictionary
    """
    question = example.get("problem", "")
    answer = example.get("answer", "")
    
    # Add the instruction prompt to think step by step
    default_user = f"{question} {INSTRUCTIONS[0]}"
    
    data = {
        "data_source": "deepscaler-verify",
        "prompt": [{"role": "user", "content": default_user}],
        "prompt_variants": INSTRUCTIONS,     # K instructions you defined
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"split": split, "index": idx, "question": question, "answer": answer},
    }
    
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="./data/DeepScaleR/deepscaler.jsonl", 
                        help="Path to the input JSONL file")
    parser.add_argument("--output_dir", type=str, default="./data/DeepScaleR", 
                        help="Directory to save the output parquet files")
    parser.add_argument("--train_size", type=int, default=40000, 
                        help="Number of examples for training")
    parser.add_argument("--test_start", type=int, default=40000, 
                        help="Start index for test examples")
    parser.add_argument("--test_end", type=int, default=40300, 
                        help="End index for test examples")
    
    args = parser.parse_args()
    
    input_path = Path(os.path.expanduser(args.input_file))
    output_dir = Path(os.path.expanduser(args.output_dir))
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing {input_path}...", flush=True)
    train_data, test_data = process_jsonl(
        input_path, 
        args.train_size, 
        args.test_start, 
        args.test_end
    )
    
    print(f"Creating train dataset with {len(train_data)} examples...", flush=True)
    train_dataset = datasets.Dataset.from_list(train_data)
    
    print(f"Creating test dataset with {len(test_data)} examples...", flush=True)
    test_dataset = datasets.Dataset.from_list(test_data)
    
    train_output = output_dir / "train_dynamic2_verify.parquet"
    test_output = output_dir / "test_dynamic2_verify.parquet"
    
    print(f"Saving train dataset to {train_output}...", flush=True)
    train_dataset.to_parquet(str(train_output))
    
    print(f"Saving test dataset to {test_output}...", flush=True)
    test_dataset.to_parquet(str(test_output))
    
    print("Done!")