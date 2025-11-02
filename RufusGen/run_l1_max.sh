#!/bin/bash

# List of datasets to process
datasets=("math500" "amc" "aime" "minerva" "olympiad_bench")

# List of instructions to process
instructions=(
    "\n\nLet's think step by step and output the final answer within \\boxed{}. Think for 512 tokens."
    "\n\nLet's think step by step and output the final answer within \\boxed{}. Think for 1024 tokens."
    "\n\nLet's think step by step and output the final answer within \\boxed{}. Think for 4096 tokens."
)

# Corresponding suffixes for output naming
instruction_suffixes=("512" "1024" "4096")

# Base configuration
MODEL="s3://shopqa-users/kayleexl/models/L1-Qwen-1.5B-Max/"
BATCH_SIZE=128
TEMPERATURE=1.0
TOP_P=0.7
MAX_MODEL_LEN=10000
MAX_RESPONSE_TOKENS=8192
CANDIDATES=16
TP=4
BASE_OUTPUT_DIR="./results/L1-Qwen-1.5B-Max"

# Loop through each dataset
for dataset in "${datasets[@]}"; do
    echo "Processing dataset: ${dataset}"
    
    # Set input file path
    INPUT_FILE="./data/math/${dataset}.jsonl"
    
    # Check if input file exists
    if [ ! -f "$INPUT_FILE" ]; then
        echo "Warning: Input file $INPUT_FILE not found. Skipping..."
        continue
    fi
    
    # Loop through each instruction
    for i in "${!instructions[@]}"; do
        instruction="${instructions[$i]}"
        suffix="${instruction_suffixes[$i]}"
        output_name="${dataset}_${suffix}"
        
        echo "  Processing with instruction: Think for ${suffix} tokens"
        
        # Run the command
        CUDA_VISIBLE_DEVICES=4,5,6,7 python3 src/amzn_rufus_gen/custom_prompt.py \
            --model "$MODEL" \
            --input "$INPUT_FILE" \
            --batch-size $BATCH_SIZE \
            --temperature $TEMPERATURE \
            --top-p $TOP_P \
            --output "$BASE_OUTPUT_DIR" \
            --max-model-len $MAX_MODEL_LEN \
            --max-response-tokens $MAX_RESPONSE_TOKENS \
            --instruction "$instruction" \
            --output-name "$output_name" \
            --candidates $CANDIDATES \
            --tp $TP
        
        # Check if the command was successful
        if [ $? -eq 0 ]; then
            echo "  Successfully processed: ${dataset} with ${suffix} tokens"
        else
            echo "  Error processing: ${dataset} with ${suffix} tokens"
            # Uncomment the next line if you want to stop on first error
            # exit 1
        fi
        
        echo "  ----------------------------------------"
    done
    
    echo "Completed all instructions for dataset: ${dataset}"
    echo "========================================"
done

echo "All datasets and instructions processed!"
