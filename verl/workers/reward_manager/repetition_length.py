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

from collections import defaultdict, Counter
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("length_repetition_penalty")
class LengthRepetitionPenaltyRewardManager(AbstractRewardManager):
    """The reward manager with length penalty and repetition penalty for correct answers."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", 
                 length_penalty_coef=0.1, min_reward_scale=0.5, max_reward_scale=1.5, gamma = 1.0,
                 repetition_penalty_type="uniqueness", repetition_penalty_coef=0.0) -> None:
        """
        Initialize the LengthRepetitionPenaltyRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
            length_penalty_coef: Coefficient for length penalty adjustment. Higher values = stronger penalty. Set to 0 to disable.
            min_reward_scale: Minimum scaling factor for rewards after penalty adjustment.
            max_reward_scale: Maximum scaling factor for rewards after penalty adjustment.
            repetition_penalty_type: Type of repetition penalty to use. Options:
                - "uniqueness": Based on unique token ratio (recommended, balanced approach)
                - "presence": Based on number of repeated tokens (binary: appears or not)
                - "frequency": Based on average frequency of repeated tokens (severity-aware)
            repetition_penalty_coef: Coefficient for repetition penalty. Higher values = stronger penalty. Set to 0 to disable.
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.length_penalty_coef = length_penalty_coef
        self.min_reward_scale = min_reward_scale
        self.max_reward_scale = max_reward_scale
        self.gamma = gamma
        self.repetition_penalty_type = repetition_penalty_type
        self.repetition_penalty_coef = repetition_penalty_coef

        print(f"Initialized LengthRepetitionPenaltyRewardManager with:")
        print(f"  length_penalty_coef={length_penalty_coef}")
        print(f"  repetition_penalty_type={repetition_penalty_type}")
        print(f"  repetition_penalty_coef={repetition_penalty_coef}")

    def calculate_repetition_penalty(self, response_ids):
        """
        Calculate repetition penalty based on selected penalty type.
        
        Args:
            response_ids: Tensor of response token IDs
            
        Returns:
            tuple: (penalty_score, metrics_dict)
                penalty_score: float between 0-1 (0 = no penalty, higher = more repetitive)
                metrics_dict: dict with detailed metrics for logging
        """
        if len(response_ids) == 0:
            return 0.0, {}
        
        # Convert to list for easier processing
        token_ids = response_ids.tolist()
        token_counts = Counter(token_ids)
        total_tokens = len(token_ids)
        unique_tokens = len(token_counts)
        
        # Calculate different repetition metrics for logging
        metrics = {}
        
        # 1. Uniqueness-based (recommended): penalizes lack of diversity
        uniqueness_ratio = unique_tokens / total_tokens if total_tokens > 0 else 1.0
        uniqueness_penalty = 1.0 - uniqueness_ratio  # 0 = all unique, 1 = all same token
        metrics['uniqueness_ratio'] = uniqueness_ratio
        metrics['uniqueness_penalty'] = uniqueness_penalty
        
        # 2. Presence-based: penalizes having repeated tokens
        repeated_tokens = sum(1 for count in token_counts.values() if count > 1)
        presence_penalty = repeated_tokens / unique_tokens if unique_tokens > 0 else 0.0
        metrics['repeated_tokens'] = repeated_tokens
        metrics['presence_penalty'] = presence_penalty
        
        # 3. Frequency-based: penalizes high frequency repetitions
        if repeated_tokens > 0:
            repeated_frequencies = [count for count in token_counts.values() if count > 1]
            avg_frequency = sum(repeated_frequencies) / len(repeated_frequencies)
            frequency_penalty = (avg_frequency - 1) / total_tokens  # Normalize by total length
        else:
            frequency_penalty = 0.0
        metrics['avg_repeat_frequency'] = avg_frequency if repeated_tokens > 0 else 1.0
        metrics['frequency_penalty'] = frequency_penalty
        
        # Select penalty based on type
        if self.repetition_penalty_type == "uniqueness":
            penalty_score = uniqueness_penalty
        elif self.repetition_penalty_type == "presence":
            penalty_score = presence_penalty
        elif self.repetition_penalty_type == "frequency":
            penalty_score = frequency_penalty
        else:
            raise ValueError(f"Unknown repetition_penalty_type: {self.repetition_penalty_type}")
        
        metrics['selected_penalty'] = penalty_score
        metrics['penalty_type'] = self.repetition_penalty_type
        
        return penalty_score, metrics

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """Compute rewards with length penalty and repetition penalty for correct answers."""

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
        response_token_ids = []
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
            response_token_ids.append(valid_response_ids)
            decoded_responses.append((prompt_str, response_str))
            
            # Group by uid (same as GRPO grouping logic)
            uid_groups[uid].append((i, score, valid_response_length))

        # Second pass: calculate average length for correct answers per uid group (only if length penalty is enabled)
        uid_stats = {}
        
        if self.length_penalty_coef > 0:
            print(f"Length Reward Manager - Group counts: {len(uid_groups)} groups with sizes: {[len(items) for _, items in list(uid_groups.items())[:10]]}")
            
            for uid, group_data in uid_groups.items():
                n = len(group_data)
                correct_flags = [int(score > 0) for _, score, _ in group_data]
                n_correct = sum(correct_flags)
                
                # difficulty proxy: empirical solve rate
                p_solved = n_correct / max(1, n)
                # clip like the paper so even unsolved prompts get a small penalty
                p_solved_clipped = max(p_solved, 1/n)
                
                # Only consider correct answers (score > 0) for average length calculation
                correct_lengths = [length for _, score, length in group_data if score > 0]
                if correct_lengths:
                    avg_len = sum(correct_lengths) / len(correct_lengths)
                else:
                    # If no correct answers, use all lengths as fallback
                    all_lengths = [length for _, _, length in group_data]
                    avg_len = sum(all_lengths) / len(all_lengths) if all_lengths else 0
                    
                uid_stats[uid] = {
                    "p_solved": p_solved,
                    "p_solved_clipped": p_solved_clipped,
                    "avg_len": avg_len,
                    "n": n,
                }

        # Third pass: apply penalties and populate reward tensor
        already_print_data_sources = {}
        
        for i in range(len(data)):
            data_item = data[i]
            prompt_str, response_str = decoded_responses[i]
            base_score = base_scores[i]
            valid_response_len = response_lengths[i]
            valid_response_ids = response_token_ids[i]
            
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
            
            # Initialize penalty values
            length_adjustment = 0.0
            repetition_penalty = 0.0
            repetition_metrics = {}
            adjusted_reward = reward
            
            # Apply penalties only for correct answers
            if reward > 0:
                penalty_multiplier = 1.0
                
                # 1. Length penalty (if enabled)
                if self.length_penalty_coef > 0:
                    stats = uid_stats[uid]
                    avg_length = stats["avg_len"]
                    if avg_length > 0:
                        coef_eff = self.length_penalty_coef * (stats["p_solved_clipped"] ** self.gamma)
                        length_factor = coef_eff * (avg_length - valid_response_len) / avg_length
                        penalty_multiplier *= (1.0 + length_factor)
                        length_adjustment = length_factor
                
                # 2. Repetition penalty (if enabled)
                if self.repetition_penalty_coef > 0:
                    repetition_penalty_score, repetition_metrics = self.calculate_repetition_penalty(valid_response_ids)
                    repetition_penalty = self.repetition_penalty_coef * repetition_penalty_score
                    penalty_multiplier *= (1.0 - repetition_penalty)  # Subtract penalty from multiplier
                
                # Apply combined penalty
                adjusted_reward = reward * penalty_multiplier
                
                # Clamp to reasonable range
                adjusted_reward = max(
                    reward * self.min_reward_scale, 
                    min(reward * self.max_reward_scale, adjusted_reward)
                )
            
            # Always calculate repetition metrics for consistency (even if not used for penalty)
            if not repetition_metrics:  # Only if not already calculated above
                _, repetition_metrics = self.calculate_repetition_penalty(valid_response_ids)
            
            # Store additional info - ALWAYS store values for every sample
            reward_extra_info["length_adjustment"].append(length_adjustment)
            reward_extra_info["repetition_penalty"].append(repetition_penalty)
            reward_extra_info["response_length"].append(valid_response_len)
            reward_extra_info["original_reward"].append(reward)
            
            # Store repetition metrics - ensure all samples have entries
            for metric_name in ["uniqueness_ratio", "uniqueness_penalty", "repeated_tokens", 
                              "presence_penalty", "avg_repeat_frequency", "frequency_penalty", 
                              "selected_penalty", "penalty_type"]:
                metric_value = repetition_metrics.get(metric_name, 0.0 if metric_name != "penalty_type" else "none")
                reward_extra_info[metric_name].append(metric_value)
            
            if reward > 0 and self.length_penalty_coef > 0:
                reward_extra_info["avg_correct_length"].append(uid_stats[uid]["avg_len"])
                reward_extra_info["solved_correctness"].append(uid_stats[uid]["p_solved"])
            else:
                reward_extra_info["avg_correct_length"].append(0.0)
                reward_extra_info["solved_correctness"].append(0.0)
            
            # Set reward at last token position
            reward_tensor[i, valid_response_len - 1] = adjusted_reward

            # # Debug printing
            # if data_source not in already_print_data_sources:
            #     already_print_data_sources[data_source] = 0

            # if already_print_data_sources[data_source] < self.num_examine:
            #     already_print_data_sources[data_source] += 1
            #     print(f"[prompt] {prompt_str}")
            #     print(f"[response] {response_str}")
            #     print(f"[ground_truth] {ground_truth}")
            #     print(f"[uid] {uid}")
            #     print(f"[original_reward] {reward}")
            #     print(f"[response_length] {valid_response_length}")
                
            #     if reward > 0:
            #         if self.length_penalty_coef > 0:
            #             avg_length = uid_stats[uid]["avg_len"]
            #             print(f"[avg_correct_length] {avg_length}")
            #             print(f"[length_adjustment] {length_adjustment:.4f}")
                    
            #         if repetition_penalty > 0:
            #             print(f"[repetition_penalty] {repetition_penalty:.4f}")
            #             for metric_name, metric_value in repetition_metrics.items():
            #                 if isinstance(metric_value, (int, float)):
            #                     print(f"[{metric_name}] {metric_value:.4f}")
            #                 else:
            #                     print(f"[{metric_name}] {metric_value}")
                    
            #         print(f"[adjusted_reward] {adjusted_reward:.4f}")
            #     print("---")

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor