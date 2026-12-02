# Training SwAP

Follow the [setup instructions](../README.md#setup--quick-start), then run the paper's 1.5B recipe:

```bash
python -m swap.prepare_data train
GPUS=0,1,2,3,4,5,6,7 bash scripts/train_1.5b.sh algorithm.theta=0.3
```

## SwAP settings

- **θ — compression strength.** `algorithm.theta` weights the step-wise objective, including progress rewards and adaptive length penalties. The paper uses **0.3**. Larger values generally encourage stronger compression and can trade off accuracy.
- **λ — length penalty.** `reward_model.reward_kwargs.step_len_penalty_coef` sets the excess-length penalty coefficient, **1.0** in the paper.
- **Step segmentation.** The paper uses approximately **350 tokens per step**, up to **25 steps**. These are `tokens_per_step` and `max_steps` under `reward_model.reward_kwargs`.

Pass changes after the script name, for example `algorithm.theta=0.2`. All remaining settings are in [the training recipe](../swap/configs/swap_1_5b.yaml).

## Custom data and model paths

To prepare a local DeepScaleR JSON or JSONL export:

```bash
python -m swap.prepare_data train \
  --input /path/to/deepscaler.jsonl \
  --output-dir /path/to/prepared/data
```

Point the SwAP launcher to your base model, prepared data, and a new output directory:

```bash
SWAP_MODEL=/path/to/DeepSeek-R1-Distill-Qwen-1.5B \
SWAP_DATA_DIR=/path/to/prepared/data \
SWAP_OUTPUT_DIR=outputs/my-swap-run \
GPUS=0,1,2,3,4,5,6,7 bash scripts/train_1.5b.sh algorithm.theta=0.3
```

`SWAP_DATA_DIR` contains the generated `train.parquet` and `test.parquet` files. Without overrides, the launcher uses the Hugging Face base model, `data/deepscaler`, and `outputs/swap-1.5b`.

## Implementation

[Step rewards and penalty allocation](../verl/workers/reward_manager/step_pos_reward.py) · [Outcome-process advantage](../verl/trainer/ppo/core_algos.py) · [Training recipe](../swap/configs/swap_1_5b.yaml).
