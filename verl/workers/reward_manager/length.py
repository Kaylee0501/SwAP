# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("length_penalty")
class LengthPenaltyRewardManager(AbstractRewardManager):
    """The reward manager with length penalty for correct answers."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", 
                 length_penalty_coef=0.1, min_reward_scale=0.5, max_reward_scale=1.5) -> None:
        """
        Initialize the LengthPenaltyRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
            length_penalty_coef: Coefficient for length penalty adjustment. Higher values = stronger penalty.
            min_reward_scale: Minimum scaling factor for rewards after length adjustment.
            max_reward_scale: Maximum scaling factor for rewards after length adjustment.
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.length_penalty_coef = length_penalty_coef
        self.min_reward_scale = min_reward_scale
        self.max_reward_scale = max_reward_scale

        print(f"Initialized LengthPenaltyRewardManager with length_penalty_coef={length_penalty_coef}, ")

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """Compute rewards with length penalty for correct answers."""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # First pass: compute base scores and group by uid (same as GRPO)
        uid_groups = defaultdict(list)
        base_scores = []
        response_lengths = []
        decoded_responses = []
        
        for i in range(len(data)):
            data_item = data[i]
            
            # Decode prompt and response
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum().item()
            valid_response_ids = response_ids[:valid_response_length]
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            
            # Get metadata
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            extra_info["num_turns"] = num_turns
            uid = data_item.non_tensor_batch.get("uid", str(i))
            
            # Compute base score
            base_score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )
            
            if isinstance(base_score, dict):
                score = base_score["score"]
            else:
                score = base_score
            
            # Store results
            base_scores.append(base_score)
            response_lengths.append(valid_response_length)
            decoded_responses.append((prompt_str, response_str))
            
            # Group by uid (same as GRPO grouping logic)
            uid_groups[uid].append((i, score, valid_response_length))

        # Second pass: calculate average length for correct answers per uid group
        uid_avg_lengths = {}
        print(f"Length Reward Manager - Group counts: {len(uid_groups)} groups with sizes: {[len(items) for _, items in list(uid_groups.items())[:10]]}")
        
        for uid, group_data in uid_groups.items():
            # Only consider correct answers (score > 0) for average length calculation
            correct_lengths = [length for _, score, length in group_data if score > 0]
            if correct_lengths:
                uid_avg_lengths[uid] = sum(correct_lengths) / len(correct_lengths)
            else:
                # If no correct answers, use all lengths as fallback
                all_lengths = [length for _, _, length in group_data]
                uid_avg_lengths[uid] = sum(all_lengths) / len(all_lengths) if all_lengths else 0

        # Third pass: apply length penalty and populate reward tensor
        already_print_data_sources = {}
        
        for i in range(len(data)):
            data_item = data[i]
            prompt_str, response_str = decoded_responses[i]
            base_score = base_scores[i]
            valid_response_length = response_lengths[i]
            
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            uid = data_item.non_tensor_batch.get("uid", str(i))
            
            # Extract base reward
            if isinstance(base_score, dict):
                reward = base_score["score"]
                for key, value in base_score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = base_score
            
            # Apply length penalty only for correct answers
            length_adjustment = 0.0
            adjusted_reward = reward
            
            if reward > 0:  # Only for correct answers
                avg_length = uid_avg_lengths[uid]
                
                if avg_length > 0:
                    # Length factor: negative for longer responses, positive for shorter
                    length_factor = self.length_penalty_coef * (avg_length - valid_response_length) / avg_length
                    adjusted_reward = reward * (1.0 + length_factor)
                    
                    # Clamp to reasonable range
                    adjusted_reward = max(
                        reward * self.min_reward_scale, 
                        min(reward * self.max_reward_scale, adjusted_reward)
                    )
                    
                    length_adjustment = length_factor
            
            # Store additional info
            reward_extra_info["length_adjustment"].append(length_adjustment)
            reward_extra_info["response_length"].append(valid_response_length)
            reward_extra_info["original_reward"].append(reward)
            
            if reward > 0:
                reward_extra_info["avg_correct_length"].append(uid_avg_lengths[uid])
            else:
                reward_extra_info["avg_correct_length"].append(0.0)
            
            # Set reward at last token position
            reward_tensor[i, valid_response_length - 1] = adjusted_reward

            # Debug printing
            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(f"[prompt] {prompt_str}")
                print(f"[response] {response_str}")
                print(f"[ground_truth] {ground_truth}")
                print(f"[uid] {uid}")
                print(f"[original_reward] {reward}")
                print(f"[response_length] {valid_response_length}")
                
                if reward > 0:
                    avg_length = uid_avg_lengths[uid]
                    print(f"[avg_correct_length] {avg_length}")
                    print(f"[length_adjustment] {length_adjustment:.4f}")
                    print(f"[adjusted_reward] {adjusted_reward:.4f}")
                print("---")

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor