#!/usr/bin/env python
# Script to prepare benchmark datasets for inference and evaluation

import argparse
import os
import pandas as pd
from typing import List, Dict, Any

def prepare_gsm8k_dataset(input_file: str, output_file: str):
    """
    Prepare GSM8K dataset for inference and evaluation.
    
    Args:
        input_file: Path to input JSON file
        output_file: Path to output Parquet file
    """
    import json
    
    # Read the input file (adjust format as needed)
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    # Process data into the required format
    processed_data = []
    for item in data:
        # Adjust this based on your dataset format
        question = item.get('question', '')
        answer = item.get('answer', '')
        
        # Create a chat-formatted prompt
        chat = [{"role": "user", "content": f"Solve this math problem step by step:\n{question}"}]
        
        # Create an entry for the dataframe
        entry = {
            "prompt": chat,
            "ground_truth": answer,
            "data_source": "openai/gsm8k",  # Used by the evaluator to determine which metric to use
            "reward_model": {"ground_truth": answer}  # Required format for the evaluator
        }
        processed_data.append(entry)
    
    # Create dataframe and save as parquet
    df = pd.DataFrame(processed_data)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_parquet(output_file)
    print(f"Saved {len(df)} examples to {output_file}")

def prepare_math_dataset(input_file: str, output_file: str):
    """
    Prepare MATH dataset for inference and evaluation.
    
    Args:
        input_file: Path to input JSON file
        output_file: Path to output Parquet file
    """
    import json
    
    # Read the input file (adjust format as needed)
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    # Process data into the required format
    processed_data = []
    for item in data:
        # Adjust this based on your dataset format
        problem = item.get('problem', '')
        # solution = item.get('solution', '')
        answer = item.get('answer', '')
        
        # Create a chat-formatted prompt
        chat = [{"role": "user", "content": problem}]
        
        # Create an entry for the dataframe
        entry = {
            "prompt": chat,
            "ground_truth": answer,
            "data_source": "DigitalLearningGmbH/MATH-lighteval",  # Used by the evaluator to determine which metric to use
            "reward_model": {"ground_truth": answer}  # Required format for the evaluator
        }
        processed_data.append(entry)
    
    # Create dataframe and save as parquet
    df = pd.DataFrame(processed_data)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df.to_parquet(output_file)
    print(f"Saved {len(df)} examples to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Prepare benchmark datasets for inference and evaluation")
    parser.add_argument("--input", type=str, required=True, help="Path to input file")
    parser.add_argument("--output", type=str, required=True, help="Path to output Parquet file")
    parser.add_argument("--benchmark", type=str, required=True, choices=["gsm8k", "math"], 
                        help="Benchmark type")
    
    args = parser.parse_args()
    
    if args.benchmark == "gsm8k":
        prepare_gsm8k_dataset(args.input, args.output)
    elif args.benchmark == "math":
        prepare_math_dataset(args.input, args.output)
    else:
        print(f"Unsupported benchmark: {args.benchmark}")

if __name__ == "__main__":
    main()