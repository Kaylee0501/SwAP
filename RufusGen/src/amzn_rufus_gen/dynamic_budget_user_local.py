#!/usr/bin/env python
"""
Script to run DeepSeek-R1-Distill-Qwen-7B model with dynamic thinking budget in user prompt.
Optimized for multi-GPU inference with VLLM while maintaining batch-based approach.
"""
import argparse
import json
import logging
import os
import tempfile
from typing import Dict, List, Optional, Any, Tuple
import boto3
import glob
from tqdm import tqdm
from boto3.s3.transfer import TransferConfig

# Import required modules (adjust these imports based on your environment)
try:
    from transformers import AutoTokenizer
    import vllm
    from vllm import SamplingParams
except ImportError:
    print("Please install required packages: pip install -U vllm transformers boto3")
    exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
log = logging.getLogger(__name__)

def format_prompt_content(
    prompt_text: str, 
    possible_answers: Optional[List[str]], 
    reasoning_budget: int,
    prompt_use_all_budget: bool = True
) -> str:
    """
    Format prompt text with reasoning instructions, MC options and answer format.
    This version puts reasoning instructions in the user prompt.
    """
    # Start with the original prompt text
    content = prompt_text
    is_multiple_choice = bool(possible_answers)

    # Add multiple choice options if available
    if is_multiple_choice:
        content += "\n\n"
        for i, answer in enumerate(possible_answers):
            letter = chr(65 + i)  # A, B, C, D, etc.
            content += f"{letter}. {answer}\n"

    # Add reasoning instructions based on budget
    content += "\n\n"
    
    # Get answering instruction based on whether it's multiple choice
    if is_multiple_choice:
        answering_instruction = "select your answer from the provided options"
    else:
        answering_instruction = "provide your answer"
    
    # Add specific reasoning instructions based on budget
    if reasoning_budget == 0:
        content += f"Do not think. Just {answering_instruction}, and clearly indicate your final answer within \\boxed{{}} format."
    else:
        # Determine thinking intensity keyword based on budget
        if 0 < reasoning_budget < 2048:
            thinking_keyword = "think"
        elif 2048 <= reasoning_budget < 8192:
            thinking_keyword = "think harder"
        elif reasoning_budget >= 8192:
            thinking_keyword = "ultrathink"
        
        content += f"Use a thinking process to analyze the problem step-by-step. "
        
        if reasoning_budget > 0:
            content += f"You have a thinking token budget of about {reasoning_budget} tokens. "
            
            if prompt_use_all_budget:
                content += f"(IMPORTANT: {thinking_keyword.capitalize()}! YOU SHOULD AIM TO USE A SIGNIFICANT PORTION OF YOUR THINKING BUDGET BEFORE ANSWERING). "
            else:
                content += "(You don't need to use all of your thinking budget before answering). "
                
        content += f"After your thinking process, {answering_instruction}, and clearly indicate your final answer within \\boxed{{}} format."
    
    return content

def prepare_prompt(
    prompt_text: str,
    possible_answers: Optional[List[str]],
    reasoning_budget: int,
    system_prompt: str = "You are a helpful AI assistant that analyzes problems carefully and provides accurate answers.",
    prompt_use_all_budget: bool = True,
) -> List[Dict[str, str]]:
    """
    Prepare a prompt formatted as a list of message dictionaries.
    This version puts reasoning instructions in the user prompt.
    """
    messages = []
    
    # Add simple system prompt without reasoning instructions
    messages.append({"role": "system", "content": system_prompt})

    # Format the user question with reasoning instructions included
    final_task_prompt = format_prompt_content(
        prompt_text=prompt_text, 
        possible_answers=possible_answers,
        reasoning_budget=reasoning_budget,
        prompt_use_all_budget=prompt_use_all_budget
    )
    messages.append({"role": "user", "content": final_task_prompt})

    # Add assistant prefill if needed (for zero budget)
    if reasoning_budget == 0:
        # Useful for r1 models to avoid thinking when the budget is 0
        messages.append({"role": "assistant", "content": "<think></think>"})

    return messages

def calculate_max_tokens(reasoning_budget: int, base_tokens: int = 1024) -> int:
    """
    Calculate the maximum tokens for a response.
    """
    # Ensure budget is not negative for calculation
    if reasoning_budget < 0:
        return 16384 + base_tokens
    else:
        effective_budget = max(0, reasoning_budget)
        return effective_budget + base_tokens

def is_s3_path(path):
    """Check if a path is an S3 path."""
    return path.startswith("s3://")

def get_s3_bucket_key(s3_path):
    """Get the bucket name and key from an S3 path."""
    if not s3_path.startswith("s3://"):
        raise ValueError(f"Invalid S3 path: {s3_path}")
    parts = s3_path[5:].split("/", 1)
    bucket_name = parts[0]
    s3_key = parts[1] if len(parts) > 1 else ""
    return bucket_name, s3_key

def download_s3_folder(s3_path, local_dir=None):
    """Download a folder from S3 to a local directory."""
    s3 = boto3.resource("s3")
    bucket_name, s3_prefix = get_s3_bucket_key(s3_path)
    bucket = s3.Bucket(bucket_name)
    transfer_config = TransferConfig(
            multipart_chunksize=128 * 1024 * 1024,
            max_concurrency=20)
    for obj in bucket.objects.filter(Prefix=s3_prefix):
        target = (
            obj.key
            if local_dir is None
            else os.path.join(local_dir, os.path.relpath(obj.key, s3_prefix))
        )
        if not os.path.exists(os.path.dirname(target)):
            os.makedirs(os.path.dirname(target))
        if obj.key[-1] == "/":
            continue
        print("try to download {} to {}".format(str(obj.key), str(target)))
        bucket.download_file(obj.key, target, Config=transfer_config)
        print("try to download {} to {}. done".format(str(obj.key), str(target)))

def load_samples(jsonl_path: str):
    """Load samples from a JSONL file."""
    samples = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            try:
                sample = json.loads(line.strip())
                samples.append(sample)
            except json.JSONDecodeError:
                log.warning(f"Error parsing JSONL line: {line}")
                continue
    log.info(f"Loaded {len(samples)} samples from {jsonl_path}")
    return samples

def count_processed_examples(output_dir: str) -> Dict[int, int]:
    """
    Count how many examples have already been processed for each reasoning budget.
    Returns a dictionary mapping budget -> count of processed examples.
    """
    processed_counts = {}
    
    # Look for existing result files
    result_files = glob.glob(os.path.join(output_dir, "results_budget_*.jsonl"))
    
    for file_path in result_files:
        try:
            # Extract budget from filename
            budget = int(os.path.basename(file_path).split('_')[-1].split('.')[0])
            
            # Count lines in the file (each line is one processed example)
            count = 0
            with open(file_path, 'r') as f:
                for _ in f:
                    count += 1
            
            processed_counts[budget] = count
            log.info(f"Found {count} processed examples for budget {budget}")
        except Exception as e:
            log.warning(f"Error processing existing result file {file_path}: {e}")
    
    return processed_counts

def run_evaluation_with_dynamic_budget(
    model_name: str,
    samples: List[Dict],
    reasoning_budgets: List[int],
    output_dir: str,
    batch_size: int = 10,
    tensor_parallel_size: int = 1,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.97,
    temperature: float = 0.6,
    top_p: float = 0.95,
    resume: bool = True,
    swap_space: int = 4,
    trust_remote_code: bool = True,
    max_num_seqs: int = 64,
    enforce_eager: bool = True,
    models_dir: str = "./models",
    force_download: bool = False
):
    """
    Run evaluation with dynamic thinking budget using multi-GPU VLLM.
    Uses batch-based approach like the original script but with multi-GPU acceleration.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Check for already processed examples if resuming
    processed_counts = {}
    if resume:
        processed_counts = count_processed_examples(output_dir)
        if processed_counts:
            log.info(f"Found existing results. Will resume processing.")
    
    # Handle S3 model path if needed
    model_path = model_name
    if is_s3_path(model_path):
        # Extract model name from the path or use the last part of the S3 path
        model_dirname = os.path.basename(model_path.rstrip('/'))
        if not model_dirname:
            # If the path ends with a slash and basename is empty, get the parent directory name
            model_dirname = os.path.basename(os.path.dirname(model_path.rstrip('/')))
        
        # Create a permanent directory for models
        os.makedirs(models_dir, exist_ok=True)
        local_model_dir = os.path.join(models_dir, model_dirname)
        
        # Check if model already exists locally and if we need to download it
        if not os.path.exists(local_model_dir) or force_download:
            log.info(f"Downloading model from S3: {model_path} to {local_model_dir}")
            os.makedirs(local_model_dir, exist_ok=True)
            download_s3_folder(model_path, local_model_dir)
            log.info(f"Model downloaded to {local_model_dir}")
        else:
            log.info(f"Using existing model at {local_model_dir}")
            
        model_path = local_model_dir
    
    # Initialize VLLM with optimized multi-GPU parameters
    log.info(f"Initializing VLLM with model: {model_path}, tensor parallel size: {tensor_parallel_size}, max_model_len: {max_model_len}")
    llm = vllm.LLM(
        model=model_path,
        tokenizer=model_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        swap_space=swap_space,
        trust_remote_code=trust_remote_code,
        max_num_seqs=max_num_seqs,
        enforce_eager=enforce_eager
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    all_results = []
    
    for budget in reasoning_budgets:
        log.info(f"Processing with reasoning budget: {budget}")
        
        # Create or open the results file for this budget in append mode
        budget_output_file = os.path.join(output_dir, f"results_budget_{budget}.jsonl")
        
        # Get count of already processed examples for this budget
        processed_count = processed_counts.get(budget, 0) if resume else 0
        log.info(f"Skipping {processed_count} already processed examples for budget {budget}")
        
        # Skip already processed examples based on count, not IDs
        samples_to_process = samples[processed_count:] if processed_count > 0 else samples
        
        log.info(f"Processing {len(samples_to_process)} remaining examples for budget {budget}")
        
        for i in tqdm(range(0, len(samples_to_process), batch_size), desc=f"Budget {budget}"):
            batch = samples_to_process[i:i+batch_size]
            batch_prompts = []
            sub_results = []
            
            # Create prompts for each sample in the batch
            for sample in batch:
                question = sample.get("problem", "")  # Using 'problem' key instead of 'question'
                possible_answers = sample.get("choices", None)  # None for open-ended questions
                
                messages = prepare_prompt(
                    prompt_text=question,
                    possible_answers=possible_answers,
                    reasoning_budget=budget,
                    prompt_use_all_budget=True,
                )
                
                # Convert chat messages to a single prompt string and then to token IDs for VLLM
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False)
                batch_prompts.append(prompt_text)
            
            # Set sampling parameters
            max_tokens = calculate_max_tokens(budget)
            sampling_params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            
            # Run inference using VLLM's token_ids-based API
            try:
                # Extract just the token_ids for VLLM
                outputs = llm.generate(
                    prompts=batch_prompts,
                    sampling_params=sampling_params
                )
                
                # Process outputs
                for j, output in enumerate(outputs):
                    sample_index = i + j
                    if sample_index >= len(samples_to_process):
                        break
                        
                    sample = batch[j]
                    generated_text = output.outputs[0].text
                    
                    # Get token IDs directly from VLLM output
                    token_ids = output.outputs[0].token_ids
                    
                    result = {
                        "sample_id": sample.get("id", f"sample_{sample_index}"),
                        "problem": sample.get("problem", ""),
                        "reasoning_budget": budget,
                        "generated_text": generated_text,
                        "ground_truth": sample.get("answer", ""),  # Use 'answer' key as ground truth
                        "solution": sample.get("solution", ""),  # Store the explanation/solution
                        # "token_ids": token_ids,  # Add token IDs
                        "token_count": len(token_ids),  # Add token count
                        "full_prompt": batch_prompts[j],  # Store the full prompt
                    }
                    
                    
                    # Also collect for the final aggregated results
                    all_results.append(result)
                    sub_results.append(result)
                
                with open(budget_output_file, 'a') as f:
                    for res in sub_results:
                        f.write(json.dumps(res) + '\n')
                        
            except Exception as e:
                log.error(f"Error in batch processing: {e}")
                continue
    
    # Aggregate all results from individual JSONL files
    log.info("Aggregating all results...")
    aggregated_results = []
    for budget in reasoning_budgets:
        budget_file = os.path.join(output_dir, f"results_budget_{budget}.jsonl")
        if os.path.exists(budget_file):
            with open(budget_file, 'r') as f:
                for line in f:
                    try:
                        result = json.loads(line)
                        aggregated_results.append(result)
                    except json.JSONDecodeError as e:
                        log.warning(f"Error parsing result line: {e}")
    
    # # Save aggregated results
    # all_results_file = os.path.join(output_dir, "all_results.json")
    # with open(all_results_file, 'w') as f:
    #     json.dump(aggregated_results, f, indent=2)
    
    # log.info(f"All results saved to {all_results_file}")
    
    # No need to clean up since we're using a permanent directory
    
    return aggregated_results

def main():
    parser = argparse.ArgumentParser(description='Run DeepSeek model with multi-GPU and dynamic thinking budget in user prompt')
    parser.add_argument('--model', type=str, default="cognitivecomputations/DeepSeek-R1-Distill-Qwen-7B",
                        help='Model name or path')
    parser.add_argument('--input', type=str, default="/data/test_sample.jsonl",
                        help='Path to input JSONL file')
    parser.add_argument('--output', type=str, default="./results_user_prompt_multigpu",
                        help='Directory to save results')
    parser.add_argument('--models-dir', type=str, default="../models",
                        help='Directory to save downloaded models')
    parser.add_argument('--force-download', action='store_true',
                        help='Force re-download of the model even if it exists locally')
    parser.add_argument('--budgets', type=str, default="0,1024,2048,4096,8192",
                        help='Comma-separated list of reasoning budgets')
    parser.add_argument('--batch-size', type=int, default=10,
                        help='Batch size for inference')
    parser.add_argument('--temperature', type=float, default=0.6,
                        help='Temperature for sampling')
    parser.add_argument('--top-p', type=float, default=0.95,
                        help='Top-p for sampling')
    parser.add_argument('--no-resume', action='store_true',
                        help='Disable resumption from previous runs')
    parser.add_argument('--aggregate-only', action='store_true',
                        help='Only aggregate existing results without running inference')
    parser.add_argument('--tp', type=int, default=1,
                        help='Tensor parallel size (number of GPUs to use)')
    parser.add_argument('--max-model-len', type=int, default=8192,
                        help='Maximum sequence length')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.97,
                        help='GPU memory utilization (0.0-1.0)')
    parser.add_argument('--max-num-seqs', type=int, default=64,
                        help='Maximum number of sequences')
    parser.add_argument('--swap-space', type=int, default=4,
                        help='Swap space in GB')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of samples to process')
    
    args = parser.parse_args()
    
    # Convert budgets string to list of integers
    reasoning_budgets = [int(b.strip()) for b in args.budgets.split(",")]
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output, exist_ok=True)
    
    # If aggregate-only flag is set, only aggregate existing results
    if args.aggregate_only:
        log.info("Aggregation-only mode: collecting existing results...")
        aggregated_results = []
        for budget in reasoning_budgets:
            budget_file = os.path.join(args.output, f"results_budget_{budget}.jsonl")
            if os.path.exists(budget_file):
                log.info(f"Processing {budget_file}...")
                with open(budget_file, 'r') as f:
                    for line in f:
                        try:
                            result = json.loads(line)
                            aggregated_results.append(result)
                        except json.JSONDecodeError as e:
                            log.warning(f"Error parsing result line: {e}")
        
        # Save aggregated results
        all_results_file = os.path.join(args.output, "all_results.json")
        with open(all_results_file, 'w') as f:
            json.dump(aggregated_results, f, indent=2)
        
        log.info(f"All results saved to {all_results_file}")
        return
    
    # Otherwise, run the full evaluation
    # Load samples
    samples = load_samples(args.input)
    
    # Apply sample limit if specified
    if args.limit is not None and args.limit > 0:
        samples = samples[:args.limit]
        log.info(f"Limited to {len(samples)} samples")
    
    # Run evaluation
    run_evaluation_with_dynamic_budget(
        model_name=args.model,
        samples=samples,
        reasoning_budgets=reasoning_budgets,
        output_dir=args.output,
        batch_size=args.batch_size,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        temperature=args.temperature,
        top_p=args.top_p,
        resume=not args.no_resume,
        swap_space=args.swap_space,
        max_num_seqs=args.max_num_seqs,
        models_dir=args.models_dir,
        force_download=args.force_download
    )

if __name__ == "__main__":
    main()