# naive.py
import re
from collections import defaultdict
from typing import List, Optional, Tuple, Dict

import torch
import numpy as np

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager
from verl.utils.model import compute_position_id_with_mask  # for position_ids


def _ensure_pad_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        return tokenizer.eos_token_id
    return 0


@register("step_pos_reward")
class StepPositiveRewardManager(AbstractRewardManager):
    """Reward manager with batched step-wise information-gain rewards (delta of answer logprob)."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        reward_fn_key: str = "data_source",
        enable_step_reward: bool = False,
        step_reward_weight: float = 0.5,
        step_penalty_weight: float = 0.3,
        step_len_penalty_coef: float = 1.0,  # total penalty strength when too long
        step_len_penalty_max_per_step: float = 0.1,  # cap per-step penalty magnitude
        max_token_len: int = 1024,
        length_penalty_coef=0.5,
        step_scoring_batch_size: int = 32,  # NEW: batch size for step likelihood scoring
        max_prompt_len: int = 8832,  # safety truncation
        max_answer_len: int = 128,  # safety truncation
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.enable_step_reward = bool(enable_step_reward)
        self.step_scoring_batch_size = int(step_scoring_batch_size)
        self.max_prompt_len = int(max_prompt_len)
        self.max_answer_len = int(max_answer_len)
        self.max_token_len = int(max_token_len)
        self.step_reward_weight = float(step_reward_weight)
        self.step_penalty_weight = float(step_penalty_weight)
        self.step_len_penalty_coef = float(step_len_penalty_coef)
        self.step_len_penalty_max_per_step = float(step_len_penalty_max_per_step)

        self.length_penalty_coef = length_penalty_coef

        print(f"Initialized CombinationRewardManager with:")
        print(f"  length_penalty_coef={length_penalty_coef}")

        # Will be injected by trainer
        self.actor_rollout_wg = None

        self._pad_id = _ensure_pad_id(self.tokenizer)

    # --- injected by trainer -------------------------------------------------
    def set_actor_rollout_wg(self, actor_rollout_wg):
        self.actor_rollout_wg = actor_rollout_wg

    # -------------------------------------------------------------------------

    def _segment_reasoning_steps(self, txt: str) -> List[str]:
        """Fallback splitter: use coarse word-count chunks for stability."""
        return self._split_by_token_count(txt)

    def _split_by_token_count(self, txt: str, tokens_per_step: int = 350, max_steps: int = 20) -> List[str]:
        if not txt:
            return []

        # Only process text before </think>
        think_end = txt.find("</think>")
        if think_end != -1:
            processable_text = txt[:think_end]
        else:
            processable_text = txt

        # If no processable text, return the original text as-is
        if not processable_text:
            return [txt] if txt else []

        # Get total token count for the processable text
        total_tokens = len(
            self.tokenizer(
                processable_text, return_tensors="pt", padding=False, truncation=False, add_special_tokens=False
            )["input_ids"][0]
        )

        if total_tokens == 0:
            return [txt] if txt else []

        min_tokens_per_step = (total_tokens + max_steps - 1) // max_steps
        if min_tokens_per_step > tokens_per_step:
            tokens_per_step = min_tokens_per_step

        steps = []
        current_pos = 0

        while current_pos < len(processable_text) and len(steps) < max_steps:
            # Binary search to find the position that gives us at least tokens_per_step tokens
            left = current_pos
            right = len(processable_text)
            best_pos = right  # Position where we have at least tokens_per_step tokens

            while left < right:
                mid = (left + right + 1) // 2  # Bias towards right
                chunk_text = processable_text[current_pos:mid]

                if not chunk_text:
                    left = mid + 1
                    continue

                token_count = len(
                    self.tokenizer(
                        chunk_text, return_tensors="pt", padding=False, truncation=False, add_special_tokens=False
                    )["input_ids"][0]
                )

                if token_count < tokens_per_step:
                    left = mid
                else:
                    best_pos = mid
                    right = mid - 1

            # Now best_pos is the minimum position with at least tokens_per_step tokens
            # Find the next newline after best_pos for a clean boundary
            if best_pos < len(processable_text):
                newline_pos = processable_text.find("\n", best_pos)
                if newline_pos != -1:
                    # Include the newline character
                    chunk_end = newline_pos + 1
                else:
                    # No newline found, take the rest
                    chunk_end = len(processable_text)
            else:
                # We're at the end
                chunk_end = len(processable_text)

            # Extract the chunk
            chunk = processable_text[current_pos:chunk_end]

            if chunk:
                steps.append(chunk)
                current_pos = chunk_end
            else:
                # Prevent infinite loop if no progress is made
                break

        # Handle any remaining processable text (shouldn't happen with correct logic, but safety)
        if current_pos < len(processable_text) and len(steps) < max_steps:
            steps.append(processable_text[current_pos:])

        return steps

    def _split_by_word_count(self, txt: str, words_per_step: int = 200, max_steps: int = 15) -> List[str]:
        if not txt:
            return []

        # Find all word boundaries while preserving positions
        words = re.finditer(r"\S+", txt)
        word_positions = [(m.start(), m.end()) for m in words]

        total_words = len(word_positions)
        if total_words == 0:
            return [txt] if txt else []

        # Adjust chunk size if needed
        num_chunks = (total_words + words_per_step - 1) // words_per_step
        if num_chunks > max_steps:
            words_per_step = (total_words + max_steps - 1) // max_steps

        steps = []
        for i in range(0, total_words, words_per_step):
            start_word_idx = i
            end_word_idx = min(i + words_per_step, total_words)

            start_pos = word_positions[start_word_idx][0]
            end_pos = word_positions[end_word_idx - 1][1] if end_word_idx <= total_words else len(txt)

            # Extend to include trailing whitespace until next word or end
            while end_pos < len(txt) and txt[end_pos].isspace():
                end_pos += 1

            chunk = txt[start_pos:end_pos]
            if chunk:
                steps.append(chunk)

        return steps[:max_steps]

    def _tok_1d(self, text: str, max_len: int) -> torch.Tensor:
        enc = self.tokenizer(
            text,
            return_tensors=None,  # return raw lists (variable length)
            padding=False,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        # HF returns dict with "input_ids" as list[int]; wrap as tensor
        return torch.tensor(enc["input_ids"], dtype=torch.long)

    def _build_batched_step_dataproto(
        self,
        prompt_ids_list: List[torch.Tensor],  # each [Lp_i]
        answer_ids_list: List[torch.Tensor],  # each [La_i]
    ) -> Tuple[DataProto, List[int]]:
        """Create a batched DataProto for compute_log_prob over answers.
        Returns (DataProto, answer_lengths). All tensors on CPU; worker moves to device.
        """
        assert len(prompt_ids_list) == len(answer_ids_list)
        B = len(prompt_ids_list)

        ans_lens = [int(a.numel()) for a in answer_ids_list]
        prom_lens = [int(p.numel()) for p in prompt_ids_list]

        # Find max lengths
        max_p = max(prom_lens)
        max_a = max(ans_lens)
        max_concat = max_p + max_a  # Total sequence length

        # Initialize tensors
        input_ids = torch.full((B, max_concat), self._pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, max_concat), dtype=torch.long)
        prompts = torch.full((B, max_p), self._pad_id, dtype=torch.long)
        responses = torch.full((B, max_a), self._pad_id, dtype=torch.long)

        for i, (p, a) in enumerate(zip(prompt_ids_list, answer_ids_list)):
            Lp = p.numel()
            La = a.numel()

            # LEFT-PAD the prompt (padding goes at the beginning)
            prompt_start = max_p - Lp
            prompts[i, prompt_start:] = p

            # Place the left-padded prompt in input_ids
            input_ids[i, prompt_start:max_p] = p

            # RIGHT-PAD the response (padding goes at the end)
            input_ids[i, max_p : max_p + La] = a
            responses[i, :La] = a

            # Set attention mask (1 for actual tokens, 0 for padding)
            attention_mask[i, prompt_start : max_p + La] = 1

        # Compute position_ids based on attention_mask
        position_ids = compute_position_id_with_mask(attention_mask)

        # Create response_mask to mark which tokens are responses
        response_mask = torch.zeros((B, max_concat), dtype=torch.long)
        for i in range(B):
            # Response tokens are at positions [max_p, max_p + ans_lens[i])
            response_mask[i, max_p : max_p + ans_lens[i]] = 1

        dp = DataProto.from_single_dict(
            {
                "input_ids": input_ids,  # [B, max_p + max_a]
                "attention_mask": attention_mask,  # [B, max_p + max_a]
                "position_ids": position_ids,  # [B, max_p + max_a]
                "prompts": prompts,  # [B, max_p] - left-padded
                "responses": responses,  # [B, max_a] - right-padded
                "response_mask": response_mask,  # [B, max_p + max_a]
            }
        )

        # Add meta_info for proper processing
        dp.meta_info = {
            "micro_batch_size": B,
            "temperature": 1.0,  # You might want to make this configurable
            "use_dynamic_bsz": False,
        }

        return dp, ans_lens

    def _batched_answer_logprobs_with_policy(
        self,
        prefix_texts: List[str],
        answer_texts: List[str],
        batch_size: int,
    ) -> List[float]:
        """Compute avg per-token log-probs of answers in batches using actor_rollout_wg.compute_log_prob."""
        assert self.actor_rollout_wg is not None, "actor_rollout_wg must be set."

        all_means: List[float] = []
        N = len(prefix_texts)

        # Get the expected chunk size from the worker group
        # This might be available as a property, or you might need to configure it
        expected_chunks = self.actor_rollout_wg.world_size

        i = 0
        while i < N:
            j = min(i + batch_size, N)
            current_batch_size = j - i

            # Calculate how many padding samples we need
            remainder = current_batch_size % expected_chunks
            if remainder != 0:
                padding_needed = expected_chunks - remainder
            else:
                padding_needed = 0

            # Create padded batch
            padded_prefixes = prefix_texts[i:j]
            padded_answers = answer_texts[i:j]

            # Add padding samples if needed (just repeat the last sample)
            if padding_needed > 0 and len(padded_prefixes) > 0:
                for _ in range(padding_needed):
                    padded_prefixes.append(padded_prefixes[-1])
                    padded_answers.append(padded_answers[-1])

            # tokenize each sample individually to keep variable lengths
            p_ids = [self._tok_1d(text, self.max_prompt_len) for text in padded_prefixes]
            a_ids = [self._tok_1d(text, self.max_answer_len) for text in padded_answers]
            step_dp, ans_lens = self._build_batched_step_dataproto(p_ids, a_ids)

            with torch.no_grad():
                out = self.actor_rollout_wg.compute_log_prob(step_dp)
                lp = out.batch["old_log_probs"]  # float tensor

                # Only take the results for the original (non-padded) samples
                for idx, (row, L) in enumerate(zip(lp[:current_batch_size], ans_lens[:current_batch_size])):
                    if L <= 0:
                        all_means.append(float("-inf"))
                    else:
                        all_means.append(row[:L].mean().item())
            i = j
        return all_means

    def _assign_step_rewards(
        self,
        response_str: str,
        response_ids: torch.Tensor,  # [L_resp]
        valid_response_length: int,
        reasoning_steps: List[str],
        step_deltas: List[float],  # len = K steps (delta logprob)
        step_penalties: Optional[List[float]] = None,
    ) -> torch.Tensor:
        """Put each step delta on the last token of that step."""

        rewards = torch.zeros_like(response_ids, dtype=torch.float32)
        if not reasoning_steps or not step_deltas:
            return rewards

        if step_penalties is None:
            step_penalties = [0.0] * len(step_deltas)

        # Find the byte position of each step's end in the original response
        step_end_positions = []
        for k in range(1, len(reasoning_steps) + 1):
            # Reconstruct the cumulative text as it appears in response_str
            cum_text = "".join(reasoning_steps[:k])

            # Find where this cumulative text ends in the response
            # This assumes steps appear consecutively in response_str
            end_pos = response_str.find(cum_text)
            if end_pos != -1:
                end_pos += len(cum_text)
                step_end_positions.append(end_pos)
            else:
                print(f"*****ERROR: step {k} not found in response.*****")

        # Now map character positions to token positions
        # We need to tokenize progressively to maintain alignment
        for k, (char_end_pos, delta, pen) in enumerate(zip(step_end_positions, step_deltas, step_penalties)):
            if char_end_pos == -1:
                continue

            # Tokenize up to this character position
            partial_response = response_str[:char_end_pos]
            partial_tok = self.tokenizer(
                partial_response,
                return_tensors="pt",
                padding=False,
                truncation=False,  # Don't truncate
                add_special_tokens=False,
            )

            # The second-last token of this partial tokenization is where we place the reward
            token_end_idx = partial_tok["input_ids"].shape[-1] - 2

            # Ensure we're within bounds
            if 0 <= token_end_idx < valid_response_length:
                rewards[token_end_idx] = self.step_reward_weight * float(delta) + self.step_penalty_weight * float(pen)

        return rewards

    # ------------------ Main entry ------------------

    def __call__(self, data: DataProto, return_dict: bool = False):
        """
        If enable_step_reward=False: original behavior (only last token gets outcome reward).
        If enable_step_reward=True: add per-step info-gain deltas (lp_k - lp_{k-1}) to the end of each step,
        and still put the final outcome reward on the last token.
        """
        # Pass through precomputed RM scores if present
        if "rm_scores" in data.batch:
            return {"reward_tensor": data.batch["rm_scores"]} if return_dict else data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # First pass: compute base scores and group by uid (same as GRPO)
        uid_groups = defaultdict(list)
        base_scores = []
        response_lengths = []
        response_token_ids = []
        decoded_responses = []

        all_prefix_texts = []
        all_answer_texts = []
        # Track which prefixes belong to which response
        response_to_prefix_indices: Dict[int, List[int]] = {}
        global_idx = 0

        # Store data needed for later processing
        response_data = []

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

            # Store for later processing
            response_data.append(
                {
                    "prompt_str": prompt_str,
                    "response_str": response_str,
                    "valid_response_ids": valid_response_ids,
                    "valid_response_len": valid_response_length,
                    "gt": ground_truth,
                    "data_source": data_source,
                    "extra_info": extra_info,
                    "uid": uid,
                }
            )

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

            # ---- Step rewards (batched) ----
            if self.enable_step_reward and self.actor_rollout_wg is not None:
                steps = self._segment_reasoning_steps(response_str)
                response_data[-1]["steps"] = steps

                # Build step prefixes plus a baseline (no steps)
                answer_prefix = "</think>\nFinal answer:"
                prefix_indices = []

                # Baseline context (k=0)
                all_prefix_texts.append(f"{prompt_str}\n{answer_prefix}")
                all_answer_texts.append(" " + ground_truth)
                prefix_indices.append(global_idx)
                global_idx += 1

                # k=1..K: append cumulative steps
                cum = []
                for s in steps:
                    cum.append(s)
                    all_prefix_texts.append(f"{prompt_str}\n{' '.join(cum)}\n{answer_prefix}")
                    all_answer_texts.append(" " + ground_truth)
                    prefix_indices.append(global_idx)
                    global_idx += 1

                response_to_prefix_indices[i] = prefix_indices

        # Second pass: calculate average length for correct answers per uid group (only if length penalty is enabled)
        uid_stats = {}

        if self.length_penalty_coef > 0:
            for uid, group_data in uid_groups.items():
                n = len(group_data)
                correct_flags = [int(score > 0) for _, score, _ in group_data]
                n_correct = sum(correct_flags)

                # difficulty proxy: empirical solve rate
                p_solved = n_correct / max(1, n)
                # clip like the paper so even unsolved prompts get a small penalty
                p_solved_clipped = max(p_solved, 1 / n)

                # Only consider correct answers (score > 0) for average length calculation
                correct_lengths = [length for _, score, length in group_data if score > 0]
                if correct_lengths:
                    avg_len = np.median(correct_lengths)
                else:
                    # If no correct answers, use all lengths as fallback
                    # maximum of the lengths in the group
                    all_lengths = [length for _, _, length in group_data]
                    avg_len = max(all_lengths)  # or

                avg_len = max(avg_len, self.max_token_len)  # cap to max_answer_len

                uid_stats[uid] = {
                    "p_solved": p_solved,
                    "p_solved_clipped": p_solved_clipped,
                    "avg_len": avg_len,
                    "n": n,
                }

        # Compute all logprobs in batches
        if all_prefix_texts:
            all_lps = self._batched_answer_logprobs_with_policy(
                all_prefix_texts, all_answer_texts, self.step_scoring_batch_size
            )
        else:
            all_lps = []

        # Third pass: apply penalties and populate reward tensor

        for i, resp_data in enumerate(response_data):
            base_score = base_scores[i]

            # Extract base reward
            if isinstance(base_score, dict):
                reward = base_score["score"]
                for key, value in base_score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = base_score

            reward_extra_info["response_length"].append(resp_data["valid_response_len"])
            reward_extra_info["solved_correctness"].append(reward)

            if reward > 0 and self.length_penalty_coef > 0:
                reward_extra_info["avg_correct_length"].append(uid_stats[resp_data["uid"]]["avg_len"])
            else:
                reward_extra_info["avg_correct_length"].append(0.0)

            # Set reward at last token position
            reward_tensor[i, resp_data["valid_response_len"] - 1] = reward

            # ---- Step rewards (batched) ----
            if self.enable_step_reward and i in response_to_prefix_indices:
                indices = response_to_prefix_indices[i]
                lps = [all_lps[idx] for idx in indices]

                # Deltas: lp_k - lp_{k-1}, for k=1..K
                step_deltas = []
                max_prev_lp = lps[0]
                for k in range(1, len(lps)):
                    gain = lps[k] - max_prev_lp
                    step_deltas.append(max(0.0, gain))  # Only positive gains
                    max_prev_lp = max(max_prev_lp, lps[k])

                # (B) "importance" proxy for distributing length penalty (smooth)
                # use local improvements, not record-breaking
                local_gains = []
                for k in range(1, len(lps)):
                    local_gains.append(lps[k] - lps[k - 1])  # len = K

                # ---- Option B: distribute a negative penalty more on low-importance steps if too long ----
                step_penalties = [0.0] * len(step_deltas)

                if self.step_len_penalty_coef > 0 and len(step_deltas) > 0:
                    # pick target length
                    target_len = int(max(1.0, uid_stats[resp_data["uid"]]["avg_len"]))

                    L = int(resp_data["valid_response_len"])
                    if L > target_len:
                        excess_ratio = (L - target_len) / float(target_len)  # how much too long
                        total_penalty = self.step_len_penalty_coef * excess_ratio  # total negative mass

                        tau = 0.3
                        gains_arr = np.array(local_gains)

                        # Calculate unnormalized weights: exp(-gain/tau)
                        # High gain -> exp(-large) -> close to 0 weight (safe)
                        # Low gain  -> exp(-small) -> close to 1 weight (penalized)
                        weights = np.exp(-gains_arr / tau)
                        w_sum = weights.sum()
                        if w_sum > 1e-9:
                            weights = weights / w_sum
                        else:
                            weights = np.ones_like(weights) / len(weights)

                        # Assign penalties
                        for k in range(len(step_penalties)):
                            pen = -total_penalty * weights[k]
                            if self.step_len_penalty_max_per_step > 0:
                                pen = max(pen, -self.step_len_penalty_max_per_step)

                            step_penalties[k] = pen

                # Lay them on response tokens
                step_rewards = self._assign_step_rewards(
                    response_str=resp_data["response_str"],
                    response_ids=resp_data["valid_response_ids"],
                    valid_response_length=resp_data["valid_response_len"],
                    reasoning_steps=resp_data["steps"],
                    step_deltas=step_deltas,
                    step_penalties=step_penalties,
                )

                reward_tensor[i, : resp_data["valid_response_len"]] += step_rewards[: resp_data["valid_response_len"]]

                if step_deltas:
                    reward_extra_info["avg_step_delta"].append(sum(step_deltas) / len(step_deltas))
                    reward_extra_info["max_step_delta"].append(max(step_deltas))
                    reward_extra_info["min_step_delta"].append(min(step_deltas))
                else:
                    reward_extra_info["avg_step_delta"].append(0.0)
                    reward_extra_info["max_step_delta"].append(0.0)
                    reward_extra_info["min_step_delta"].append(0.0)

                reward_extra_info["num_steps"].append(len(resp_data["steps"]))

            else:
                reward_extra_info["avg_step_delta"].append(0.0)
                reward_extra_info["max_step_delta"].append(0.0)
                reward_extra_info["min_step_delta"].append(0.0)
                reward_extra_info["num_steps"].append(0)

        return (
            {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info} if return_dict else reward_tensor
        )
