#!/bin/bash
# Training script for deepscaler dataset using GRPO with Qwen3-8B

# export WANDB_API_KEY=54dc8918b5c58b81ea9a501e6613217221dd300a
# export PYTHONPATH=/root/code/verl:${PYTHONPATH}

wandb login 54dc8918b5c58b81ea9a501e6613217221dd300a
export NCCL_IB_DISABLE=1
# export AWS_DEFAULT_REGION=us-east-1

# Must-Have
export RAY_DEDUP_LOGS=0
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_SOCKET_IFNAME=eth0

set -x

# Download model from S3 if not already present
MODEL_LOCAL_PATH="/root/code/verl/models/DeepScaleR-1.5B-Preview"
MODEL_S3_PATH="s3://shopqa-users/kayleexl/models/DeepScaleR-1.5B-Preview/"

echo "Checking if model exists locally at: $MODEL_LOCAL_PATH"
if [ ! -d "$MODEL_LOCAL_PATH" ]; then
    echo "Model not found locally. Downloading from S3..."
    mkdir -p "/root/code/verl/models"
    
    # Download model from S3
    aws s3 sync "$MODEL_S3_PATH" "$MODEL_LOCAL_PATH" --region us-east-1 --no-progress
    
    if [ $? -eq 0 ]; then
        echo "Model downloaded successfully to $MODEL_LOCAL_PATH"
    else
        echo "ERROR: Failed to download model from S3"
        exit 1
    fi
else
    echo "Model already exists locally at: $MODEL_LOCAL_PATH"
fi

# Define paths and experiment details
PROJECT_NAME="verl_grpo_run"
EXPERIMENT_NAME="dyc2_step_0.5_0.7_1.3_g1_w0.1_beta1_theta0.5_verify"
CHECKPOINT_BASE_DIR="/root/code/verl/checkpoints"
S3_CHECKPOINT_BASE="s3://shopqa-users/kayleexl/budget_results/checkpoints"

LOCAL_EXPERIMENT_DIR="${CHECKPOINT_BASE_DIR}/${PROJECT_NAME}/${EXPERIMENT_NAME}"
S3_EXPERIMENT_PATH="${S3_CHECKPOINT_BASE}/${PROJECT_NAME}/${EXPERIMENT_NAME}"

echo "Checking for existing checkpoints in S3..."
echo "S3 path: $S3_EXPERIMENT_PATH"

# Function to find the latest checkpoint
find_latest_checkpoint() {
    echo "Looking for checkpoints in S3 at: $S3_EXPERIMENT_PATH"
    
    # List all global_step_* directories and extract step numbers
    CHECKPOINT_LIST=$(aws s3 ls "$S3_EXPERIMENT_PATH/" --region us-east-1 2>/dev/null | grep "PRE global_step_" | awk '{print $2}' | sed 's/global_step_//' | sed 's/\///' | sort -n)
    
    if [ -z "$CHECKPOINT_LIST" ]; then
        echo "No checkpoints found in S3"
        return 1
    fi
    
    # Get the highest step number
    LATEST_STEP=$(echo "$CHECKPOINT_LIST" | tail -1)
    LATEST_CHECKPOINT="global_step_${LATEST_STEP}"
    
    echo "Found checkpoints: $(echo $CHECKPOINT_LIST | tr '\n' ' ')"
    echo "Latest checkpoint: $LATEST_CHECKPOINT"
    
    return 0
}

# Check for and download latest checkpoint
RESUME_FROM=""
if find_latest_checkpoint; then
    LATEST_S3_CHECKPOINT_PATH="${S3_EXPERIMENT_PATH}/${LATEST_CHECKPOINT}/"
    LATEST_LOCAL_CHECKPOINT_PATH="${LOCAL_EXPERIMENT_DIR}/${LATEST_CHECKPOINT}"
    
    echo "Latest checkpoint found: $LATEST_CHECKPOINT"
    echo "S3 path: $LATEST_S3_CHECKPOINT_PATH"
    echo "Local path: $LATEST_LOCAL_CHECKPOINT_PATH"
    
    # Check if checkpoint already exists locally
    if [ -d "$LATEST_LOCAL_CHECKPOINT_PATH" ]; then
        echo "Checkpoint already exists locally. Checking if it's complete..."
        # You can add additional validation here if needed
        LOCAL_FILES=$(find "$LATEST_LOCAL_CHECKPOINT_PATH" -type f | wc -l)
        if [ $LOCAL_FILES -gt 0 ]; then
            echo "Local checkpoint appears complete ($LOCAL_FILES files found)"
            RESUME_FROM="$LATEST_LOCAL_CHECKPOINT_PATH"
        else
            echo "Local checkpoint appears incomplete. Re-downloading..."
            rm -rf "$LATEST_LOCAL_CHECKPOINT_PATH"
        fi
    fi
    
    # Download checkpoint if not available locally or incomplete
    if [ ! -d "$LATEST_LOCAL_CHECKPOINT_PATH" ]; then
        echo "Downloading latest checkpoint from S3..."
        mkdir -p "$LOCAL_EXPERIMENT_DIR"
        
        aws s3 sync "$LATEST_S3_CHECKPOINT_PATH" "$LATEST_LOCAL_CHECKPOINT_PATH" --region us-east-1 --no-progress
        
        if [ $? -eq 0 ]; then
            echo "Checkpoint downloaded successfully to $LATEST_LOCAL_CHECKPOINT_PATH"
            RESUME_FROM="$LATEST_LOCAL_CHECKPOINT_PATH"
        else
            echo "ERROR: Failed to download checkpoint from S3"
            echo "Continuing without resuming from checkpoint..."
            RESUME_FROM=""
        fi
    fi
else
    echo "No existing checkpoints found in S3. Starting fresh training."
    RESUME_FROM=""
fi

# Define dataset paths
deepscaler_train_path=/root/code/verl/data/DeepScaleR/train_dynamic2_verify.parquet
deepscaler_test_path=/root/code/verl/data/DeepScaleR/test_dynamic2_verify.parquet


nohup bash /root/code/verl/sync_checkpoints_loop.sh --dir /root/code/verl/checkpoints --s3 s3://shopqa-users/kayleexl/budget_results/checkpoints --verbose --manifest-each >"sync_s3.out" 2>&1 | tee sync_s3.out &


python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo_step \
    algorithm.beta=1.0 \
    algorithm.theta=0.5 \
    data.train_files=$deepscaler_train_path \
    data.val_files=$deepscaler_test_path \
    data.train_batch_size=128 \
    data.max_prompt_length=512 \
    data.max_response_length=8192 \
    data.filter_overlong_prompts=True \
    data.truncation='right' \
    data.return_raw_chat=False \
    actor_rollout_ref.model.path=/root/code/verl/models/DeepScaleR-1.5B-Preview \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
    actor_rollout_ref.rollout.max_num_batched_tokens=10000 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    reward_model.reward_manager=combine_reward_batch \
    +reward_model.reward_kwargs.enable_step_reward=True \
    +reward_model.reward_kwargs.step_reward_weight=0.1 \
    +reward_model.reward_kwargs.length_penalty_coef=0.5 \
    +reward_model.reward_kwargs.min_reward_scale=0.7 \
    +reward_model.reward_kwargs.max_reward_scale=1.3 \
    +reward_model.reward_kwargs.gamma=1 \
    +reward_model.reward_kwargs.step_scoring_batch_size=1024 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=20 \
    trainer.total_epochs=3 $@


    # reward_model.reward_manager=step_reward \
    # +reward_model.reward_kwargs.enable_step_reward=True \
    # +reward_model.reward_kwargs.step_reward_weight=0.5 \
    # +reward_model.reward_kwargs.step_scoring_batch_size=32 \
    # +reward_model.reward_kwargs.enable_step_reward=True \
    # +reward_model.reward_kwargs.step_reward_weight=0.5 \
    # +reward_model.reward_kwargs.step_scoring_batch_size=32 \

    # reward_model.reward_manager=length_repetition_penalty \
    # +reward_model.reward_kwargs.length_penalty_coef=0.5 \
    # +reward_model.reward_kwargs.min_reward_scale=0.5 \
    # +reward_model.reward_kwargs.max_reward_scale=1.5 \
    # +reward_model.reward_kwargs.gamma=1 \
    # +reward_model.reward_kwargs.repetition_penalty_type=uniqueness \
    # +reward_model.reward_kwargs.repetition_penalty_coef=0.0 \


    # trainer.resume_mode=resume_path \
    # trainer.resume_from_path=$RESUME_FROM \


