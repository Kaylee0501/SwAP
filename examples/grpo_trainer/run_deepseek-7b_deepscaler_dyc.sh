#!/bin/bash
# Training script for deepscaler dataset using GRPO with Qwen3-8B

export WANDB_API_KEY=54dc8918b5c58b81ea9a501e6613217221dd300a
export NCCL_IB_DISABLE=1

set -x

# Define dataset paths
deepscaler_train_path=data/DeepScaleR/train_dynamic.parquet
deepscaler_test_path=data/DeepScaleR/test_dynamic.parquet

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$deepscaler_train_path \
    data.val_files=$deepscaler_test_path \
    data.train_batch_size=128 \
    data.max_prompt_length=512 \
    data.max_response_length=8192 \
    data.filter_overlong_prompts=True \
    data.truncation='right' \
    data.return_raw_chat=False \
    actor_rollout_ref.model.path=./models/DeepScaleR-1.5B-Preview \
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
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_num_batched_tokens=10000 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name='verl_grpo' \
    trainer.experiment_name='full_dyc_n16_Lpeny0.5_0.5_1.5_gamma1_verify' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path=./checkpoints/verl_grpo/deepscaleR_1.5b_dycSame_n16/global_step_155 \
    trainer.save_freq=20 \
    trainer.test_freq=15 \
    trainer.total_epochs=15 $@