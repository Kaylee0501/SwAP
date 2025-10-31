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

import re
from collections import defaultdict, Counter
from typing import Any

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("length_pattern_penalty")
class LengthPatternPenaltyRewardManager(AbstractRewardManager):
    """The reward manager with length penalty and pattern-based penalty for correct answers."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source", 
                 length_penalty_coef=0.1, min_reward_scale=0.5, max_reward_scale=1.5,
                 pattern_penalty_coef=0.0) -> None:
        """
        Initialize the LengthPatternPenaltyRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
            length_penalty_coef: Coefficient for length penalty adjustment. Higher values = stronger penalty. Set to 0 to disable.
            min_reward_scale: Minimum scaling factor for rewards after penalty adjustment.
            max_reward_scale: Maximum scaling factor for rewards after penalty adjustment.
            pattern_penalty_coef: Coefficient for pattern-based penalty. Higher values = stronger penalty. Set to 0 to disable.
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.length_penalty_coef = length_penalty_coef
        self.min_reward_scale = min_reward_scale
        self.max_reward_scale = max_reward_scale
        self.pattern_penalty_coef = pattern_penalty_coef

        # Define the specific patterns to penalize
        self.penalty_patterns = [
            # Extended verification chains
            r'\b(?:let me|I should|I need to)\s+(?:check|verify|make sure|see)\s+(?:if|that|whether)',
            r'\blet me\s+(?:compute|calculate|work out)\s+(?:this|that)',
            r'\bbut\s+let me\s+(?:think|check|verify)\s+again',
            # Mathematical hesitation
            r'\bhmm[,.]?\s*(?:I need to|let me)',
            r'\bwait[,.]?\s*(?:so|that means|that would be)',
            r'\blet me\s+(?:see if|check if|make sure)',
            # Redundant reformulation
            r'\bso[,.]?\s*(?:the|that)\s+(?:means|would be|is)',
            r'\btherefore[,.]?\s*(?:the|we)',
            r'\bactually[,.]?\s*(?:the|that|this)',
            # Extended uncertainty
            r'\b(?:I think|I believe)\s+(?:I|we)\s+(?:made|have)',
            r'\blet me\s+(?:try to|attempt to)\s+(?:figure|work)',
        ]

        # Compile patterns for efficiency
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) for pattern in self.penalty_patterns]

        print(f"Initialized LengthPatternPenaltyRewardManager with:")
        print(f"  length_penalty_coef={length_penalty_coef}")
        print(f"  pattern_penalty_coef={pattern_penalty_coef}")
        print(f"  Number of penalty patterns={len(self.penalty_patterns)}")

    def calculate_pattern_penalty(self, response_text):
        """
        Calculate pattern-based penalty by counting occurrences of specific unwanted patterns.
        
        Args:
            response_text: String containing the response text
            
        Returns:
            tuple: (penalty_score, metrics_dict)
                penalty_score: float (0 = no penalty, higher = more pattern matches)
                metrics_dict: dict with detailed metrics for logging
        """
        if not response_text:
            return 0.0, {}
        
        pattern_matches = []
        pattern_counts = {}
        total_matches = 0
        
        # Check each pattern
        for i, pattern in enumerate(self.compiled_patterns):
            matches = list(pattern.finditer(response_text))
            match_count = len(matches)
            pattern_name = f"pattern_{i+1}"
            
            pattern_counts[pattern_name] = match_count
            total_matches += match_count
            
            # Store actual matched text for debugging
            if matches:
                matched_texts = [match.group() for match in matches]
                pattern_matches.extend([(pattern_name, text) for text in matched_texts])
        
        # Calculate penalty score
        # You can adjust this formula based on your needs
        # Current approach: linear scaling with total matches
        penalty_score = min(total_matches * 0.02, 1.0)  # Cap at 1.0
        
        # Prepare metrics
        metrics = {
            'total_pattern_matches': total_matches,
            'unique_patterns_matched': sum(1 for count in pattern_counts.values() if count > 0),
            'pattern_penalty_score': penalty_score,
            'pattern_counts': pattern_counts,
            'matched_texts': pattern_matches[:10]  # Limit for logging
        }
        
        return penalty_score, metrics

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        """Compute rewards with length penalty and pattern-based penalty for correct answers."""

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
        response_texts = []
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
            response_texts.append(response_str)
            decoded_responses.append((prompt_str, response_str))
            
            # Group by uid (same as GRPO grouping logic)
            uid_groups[uid].append((i, score, valid_response_length))

        # Second pass: calculate average length for correct answers per uid group (only if length penalty is enabled)
        uid_avg_lengths = {}
        if self.length_penalty_coef > 0:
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

        # Third pass: apply penalties and populate reward tensor
        already_print_data_sources = {}
        
        for i in range(len(data)):
            data_item = data[i]
            prompt_str, response_str = decoded_responses[i]
            base_score = base_scores[i]
            valid_response_length = response_lengths[i]
            response_text = response_texts[i]
            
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
            pattern_penalty = 0.0
            pattern_metrics = {}
            adjusted_reward = reward
            
            # Apply penalties only for correct answers
            if reward > 0:
                penalty_multiplier = 1.0
                
                # 1. Length penalty (if enabled)
                if self.length_penalty_coef > 0:
                    avg_length = uid_avg_lengths[uid]
                    if avg_length > 0:
                        length_factor = self.length_penalty_coef * (avg_length - valid_response_length) / avg_length
                        penalty_multiplier *= (1.0 + length_factor)
                        length_adjustment = length_factor
                
                # 2. Pattern penalty (if enabled)
                if self.pattern_penalty_coef > 0:
                    pattern_penalty_score, pattern_metrics = self.calculate_pattern_penalty(response_text)
                    pattern_penalty = self.pattern_penalty_coef * pattern_penalty_score
                    penalty_multiplier *= (1.0 - pattern_penalty)  # Subtract penalty from multiplier
                
                # Apply combined penalty
                adjusted_reward = reward * penalty_multiplier
                
                # Clamp to reasonable range
                adjusted_reward = max(
                    reward * self.min_reward_scale, 
                    min(reward * self.max_reward_scale, adjusted_reward)
                )
            
            # Always calculate pattern metrics for consistency (even if not used for penalty)
            if not pattern_metrics:  # Only if not already calculated above
                _, pattern_metrics = self.calculate_pattern_penalty(response_text)
            
            # Store additional info - ALWAYS store values for every sample
            reward_extra_info["length_adjustment"].append(length_adjustment)
            reward_extra_info["pattern_penalty"].append(pattern_penalty)
            reward_extra_info["response_length"].append(valid_response_length)
            reward_extra_info["original_reward"].append(reward)
            
            # Store pattern metrics
            reward_extra_info["total_pattern_matches"].append(pattern_metrics.get("total_pattern_matches", 0))
            reward_extra_info["unique_patterns_matched"].append(pattern_metrics.get("unique_patterns_matched", 0))
            reward_extra_info["pattern_penalty_score"].append(pattern_metrics.get("pattern_penalty_score", 0.0))
            
            if reward > 0 and self.length_penalty_coef > 0:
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
                    if self.length_penalty_coef > 0:
                        avg_length = uid_avg_lengths[uid]
                        print(f"[avg_correct_length] {avg_length}")
                        print(f"[length_adjustment] {length_adjustment:.4f}")
                    
                    if pattern_penalty > 0:
                        print(f"[pattern_penalty] {pattern_penalty:.4f}")
                        print(f"[total_pattern_matches] {pattern_metrics.get('total_pattern_matches', 0)}")
                        print(f"[unique_patterns_matched] {pattern_metrics.get('unique_patterns_matched', 0)}")
                        if pattern_metrics.get('matched_texts'):
                            print(f"[matched_patterns] {pattern_metrics['matched_texts']}")
                    
                    print(f"[adjusted_reward] {adjusted_reward:.4f}")
                print("---")

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor