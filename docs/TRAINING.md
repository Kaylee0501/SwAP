# Training SwAP

## Algorithm

For each prompt, sample a group of responses. Split the reasoning into token-length steps and score the ground-truth answer after each cumulative prefix. The change in answer log-probability estimates the contribution of the next step.

For an overlong correct response, distribute its excess-length penalty according to these step contributions. Combine the normalized outcome advantage with the correctness-gated process advantage:

$$A_{i,t} = \beta A_i^{\mathrm{outcome}} + \theta\,\mathbb{1}[\mathrm{correct}_i] A_{i,t}^{\mathrm{process}}.$$

The process advantage accumulates future step rewards backward over response tokens. The actor also uses the KL-to-reference loss specified by the recipe.

### Adjusting compression with θ

`algorithm.theta` scales the complete process advantage: progress rewards and adaptive length penalties. The supplied recipe uses `0.3`. Larger values generally increase compression pressure and may sacrifice accuracy, so compare both accuracy and response length when tuning it.

```bash
SWAP_OUTPUT_DIR=outputs/swap-theta0.2 GPUS=0,1,2,3,4,5,6,7 \
  bash scripts/train_1.5b.sh algorithm.theta=0.2
```

Use a new output directory for a new θ experiment so automatic resuming does not mix training configurations. For direct control of the penalty before advantage normalization, `reward_model.reward_kwargs.step_len_penalty_coef` is the length-penalty coefficient λ; θ controls the weight of the entire process term. Both are training parameters.

## Configuration

The executable recipe is [`swap/configs/swap_1_5b.yaml`](../swap/configs/swap_1_5b.yaml). Its published settings follow Section 4.1 of the paper:

| Setting | Paper configuration |
|---|---|
| Training batch size | 128 prompts |
| Rollouts per prompt | 16 |
| Training sampling temperature | 0.6 |
| Maximum training response length | 12,000 tokens |
| Training duration | 2 epochs, with a 623-step budget |
| Step segmentation | Approximately 350 tokens per step, at most 25 steps |
| Length penalty coefficient λ | 1.0 |
| Outcome / process advantage weights | β = 1.0, θ = 0.3 |
| Training hardware (1.5B) | One node with 8 × H100 GPUs |
| Evaluation | 16 samples per question, T = 0.6, top-p = 0.95, at most 32,768 tokens |

The training-step budget is explicit in `trainer.total_training_steps=623`. Dataset size and prompt filtering determine the number of batches available in two epochs; use the same data and filtering when comparing runs. PPO mini-batches, scoring micro-batches, and memory settings are specified in the YAML as implementation defaults.

Important overrides:

| Override | Purpose |
|---|---|
| `algorithm.theta=0.3` | Weight of the process advantage |
| `reward_model.reward_kwargs.tokens_per_step=350` | Approximate tokens per reasoning step |
| `reward_model.reward_kwargs.max_steps=25` | Maximum number of steps |
| `reward_model.reward_kwargs.step_len_penalty_coef=1.0` | Excess-length penalty coefficient |
| `reward_model.reward_kwargs.step_len_penalty_max_per_step=0.15` | Per-step penalty cap |
| `reward_model.reward_kwargs.num_cpu_workers=8` | Parallel scoring/tokenization workers; 0 uses serial processing |
| `reward_model.reward_kwargs.step_scoring_batch_size=4096` | Number of prefixes sent to the step scorer per batch |
| `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2` | Actor update micro-batch size |
| `trainer.save_freq=10` | Save a checkpoint every N steps |
| `trainer.max_actor_ckpt_to_keep=3` | Retained FSDP checkpoints |

The token-based splitter extends a chunk to a newline when possible and increases its target chunk size for long responses to respect the maximum step count.

## Launch and resume

Prepare DeepScaleR before the first run:

```bash
python -m swap.prepare_data train
```

This downloads DeepScaleR-Preview from Hugging Face and uses the first 40,000 examples for training and the next 300 for validation. To preserve the order and membership of an existing source export, pass `--input /path/to/deepscaler.jsonl --output-dir data/deepscaler`. Keep the generated data manifest with the run; different source exports need not produce the same split.

Run from the repository root:

```bash
SWAP_OUTPUT_DIR=outputs/swap-1.5b GPUS=0,1,2,3,4,5,6,7 bash scripts/train_1.5b.sh
```

The script runs in the foreground. The Python entry point starts a local Ray runtime and disconnects in `finally`; it does not call `ray stop` or terminate other jobs. Use your cluster's scheduler for long jobs.

`trainer.resume_mode=auto` resumes the latest checkpoint in the output directory. Use the same GPU count when restoring an FSDP checkpoint. To start a separate run, choose a new `SWAP_OUTPUT_DIR`. To explicitly disable resuming, pass `trainer.resume_mode=disable`.

Hydra stores the resolved run configuration under the output directory's `hydra/` subdirectory. Keep it with the exported model and record the repository commit for reproducibility.

To exercise a short training run:

```bash
SWAP_OUTPUT_DIR=outputs/train-smoke GPUS=0,1,2,3,4,5,6,7 bash scripts/train_1.5b.sh \
  trainer.total_training_steps=2 trainer.save_freq=1 trainer.test_freq=-1
```

This is a smoke test, not a benchmark recipe.

## Paths and logging

Set data, model, and output locations without editing the code:

```bash
SWAP_MODEL=/path/to/DeepSeek-R1-Distill-Qwen-1.5B \
SWAP_DATA_DIR=/path/to/prepared/data \
SWAP_OUTPUT_DIR=outputs/my-swap-run \
GPUS=0,1,2,3,4,5,6,7 bash scripts/train_1.5b.sh
```

Pass Hydra overrides after the script name, for example `reward_model.reward_kwargs.num_cpu_workers=16` or `trainer.experiment_name=my-swap-run`.

Logging defaults to the console. To use Weights & Biases, run `wandb login` and add `'trainer.logger=[console,wandb]'` to the launch command.

## Memory and throughput

The paper trains the 1.5B model on a single node with eight H100 GPUs. For less GPU memory, start by reducing `reward_model.reward_kwargs.step_scoring_batch_size`, `actor_rollout_ref.rollout.gpu_memory_utilization`, and log-probability batch/token limits. You can set `TP=2` in the launcher to shard each rollout engine over two GPUs. Keep GPU count divisible by TP and the PPO mini-batch compatible with the data-parallel layout.

Changing the response cap, rollout temperature, PPO batch sizes, or gradient aggregation can change training behavior. Treat these as recipe changes and record them in your configuration.

CPU workers perform splitting, tokenization, and rule-based verification; GPU workers compute answer log-probabilities. The CPU pool is closed and joined after each reward batch, including failures. `TOKENIZERS_PARALLELISM=false` and one torch thread per scoring worker avoid nested CPU parallelism. Set `num_cpu_workers=0` for serial execution.

## vLLM compilation

The recipe keeps CUDA graphs enabled and sets:

```yaml
actor_rollout_ref:
  rollout:
    enforce_eager: false
    engine_kwargs:
      vllm:
        compilation_config:
          use_inductor: false
```

This disables the vLLM Inductor compilation path while retaining CUDA graphs. `actor_rollout_ref.rollout.enforce_eager=true` is an alternative for debugging. `rollout.calculate_log_probs=true` records rollout/trainer probability differences during training.

## Checkpoints

FSDP checkpoints contain training state; export the `actor/` directory with `scripts/export_checkpoint.sh` for inference. Each `global_step_N` checkpoint is a training step, not an epoch. Only the latest three FSDP checkpoints are retained by default, so export or retain a chosen step before it is pruned.

```bash
bash scripts/export_checkpoint.sh \
  outputs/swap-1.5b/global_step_623/actor \
  models/SwAP-1.5B
```

Replace `623` with another saved step to export an intermediate checkpoint. The exported Hugging Face directory can be passed as `--model models/SwAP-1.5B` to `swap.infer` or `swap.evaluate`.

## Implementation and tests

The reward manager is in [`step_pos_reward.py`](../verl/workers/reward_manager/step_pos_reward.py). The outcome-process advantage is `compute_grpo_outcome_plus_process_advantage` in [`core_algos.py`](../verl/trainer/ppo/core_algos.py), integrated through [`ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py).

Run CPU regression tests, including serial-versus-parallel reward equivalence:

```bash
python -m unittest discover -s tests -v
```

Set `SWAP_TEST_TOKENIZER=/path/to/model` to also run the comparison with a locally downloaded model tokenizer.
