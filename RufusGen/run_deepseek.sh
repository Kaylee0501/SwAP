#!/bin/bash

# List of datasets to process
datasets=("math500" "amc" "aime" "minerva" "olympiad_bench")

# Base configuration
MODEL="../models/DeepSeek-R1-Distill-Qwen-1.5B/"
BATCH_SIZE=128
TEMPERATURE=1.0
TOP_P=0.7
MAX_MODEL_LEN=10000
MAX_RESPONSE_TOKENS=8192
INSTRUCTION="\n\nLet's think step by step. Output the final answer within \\boxed{}."
CANDIDATES=16
TP=4
BASE_OUTPUT_DIR="./results/DeepSeek-R1-Distill-Qwen-1.5B"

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
    
    # Run the command
    CUDA_VISIBLE_DEVICES=0,1,2,3 python3 src/amzn_rufus_gen/custom_prompt.py \
        --model "$MODEL" \
        --input "$INPUT_FILE" \
        --batch-size $BATCH_SIZE \
        --temperature $TEMPERATURE \
        --top-p $TOP_P \
        --output "$BASE_OUTPUT_DIR" \
        --max-model-len $MAX_MODEL_LEN \
        --max-response-tokens $MAX_RESPONSE_TOKENS \
        --instruction "$INSTRUCTION" \
        --output-name "$dataset" \
        --candidates $CANDIDATES \
        --tp $TP
    
    # Check if the command was successful
    if [ $? -eq 0 ]; then
        echo "Successfully processed: ${dataset}"
    else
        echo "Error processing: ${dataset}"
        # Uncomment the next line if you want to stop on first error
        # exit 1
    fi
    
    echo "----------------------------------------"
done

echo "All datasets processed!"