"""SwAP rewards: answer correctness, step information gains, and adaptive length penalties."""

import multiprocessing as mp
import os
import time
import logging
from collections import defaultdict
from typing import Any, List, Optional, Tuple, Dict

import torch
import numpy as np

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager
from verl.utils.model import compute_position_id_with_mask

logger = logging.getLogger(__name__)


def _ensure_pad_id(tokenizer) -> int:
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    if tokenizer.eos_token_id is not None:
        return tokenizer.eos_token_id
    return 0


# ---- CPU-side step preparation, run in a forked pool ----------------------
# The tokenizer calls below are the same ones the manager used to make serially;
# running them per response in worker processes gives identical outputs.
_POOL_TOKENIZER = None
_ANSWER_PREFIX = "</think>\nFinal answer:"


def _count_tokens(tokenizer, text: str) -> int:
    return len(
        tokenizer(text, return_tensors="pt", padding=False, truncation=False, add_special_tokens=False)["input_ids"][0]
    )


def split_by_token_count(tokenizer, txt: str, tokens_per_step: int = 350, max_steps: int = 20) -> List[str]:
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

    total_tokens = _count_tokens(tokenizer, processable_text)
    if total_tokens == 0:
        return [txt] if txt else []

    # Adjust tokens_per_step so that ceil(total_tokens / tokens_per_step) <= max_steps
    min_tokens_per_step = (total_tokens + max_steps - 1) // max_steps
    if min_tokens_per_step > tokens_per_step:
        tokens_per_step = min_tokens_per_step

    steps = []
    current_pos = 0
    while current_pos < len(processable_text) and len(steps) < max_steps:
        # Binary search for the minimum position with at least tokens_per_step tokens
        left = current_pos
        right = len(processable_text)
        best_pos = right
        while left < right:
            mid = (left + right + 1) // 2  # Bias towards right
            chunk_text = processable_text[current_pos:mid]
            if not chunk_text:
                left = mid + 1
                continue
            if _count_tokens(tokenizer, chunk_text) < tokens_per_step:
                left = mid
            else:
                best_pos = mid
                right = mid - 1

        # Extend to the next newline after best_pos for a clean boundary
        if best_pos < len(processable_text):
            newline_pos = processable_text.find("\n", best_pos)
            chunk_end = newline_pos + 1 if newline_pos != -1 else len(processable_text)
        else:
            chunk_end = len(processable_text)

        chunk = processable_text[current_pos:chunk_end]
        if chunk:
            steps.append(chunk)
            current_pos = chunk_end
        else:
            break

    if current_pos < len(processable_text) and len(steps) < max_steps:
        steps.append(processable_text[current_pos:])
    return steps


def step_end_token_indices(tokenizer, response_str: str, reasoning_steps: List[str]) -> List[int]:
    """Token index (2nd-last token of the re-tokenized prefix) where each step's reward goes."""
    idxs = []
    for k in range(1, len(reasoning_steps) + 1):
        cum_text = "".join(reasoning_steps[:k])
        end_pos = response_str.find(cum_text)
        if end_pos == -1:
            logger.warning("Step %s was not found in its response", k)
            continue
        partial_tok = tokenizer(
            response_str[: end_pos + len(cum_text)],
            return_tensors="pt",
            padding=False,
            truncation=False,
            add_special_tokens=False,
        )
        idxs.append(partial_tok["input_ids"].shape[-1] - 2)
    return idxs


def _tok_ids(tokenizer, text: str, max_len: int) -> np.ndarray:
    enc = tokenizer(
        text, return_tensors=None, padding=False, truncation=True, max_length=max_len, add_special_tokens=False
    )
    return np.asarray(enc["input_ids"], dtype=np.int64)


def _prepare_response(args):
    """Split one response into steps and tokenize everything the step scorer needs."""
    prompt_str, response_str, ground_truth, tokens_per_step, max_steps, max_prompt_len, max_answer_len = args
    tok = _POOL_TOKENIZER
    steps = split_by_token_count(tok, response_str, tokens_per_step, max_steps)
    end_idxs = step_end_token_indices(tok, response_str, steps)

    # Prefix k=0 is the bare prompt; k=1..K append the cumulative steps.
    prefix_texts = [f"{prompt_str}\n{_ANSWER_PREFIX}"]
    cum = []
    for s in steps:
        cum.append(s)
        prefix_texts.append(f"{prompt_str}\n{' '.join(cum)}\n{_ANSWER_PREFIX}")
    prefix_ids = [_tok_ids(tok, t, max_prompt_len) for t in prefix_texts]
    answer_ids = _tok_ids(tok, " " + ground_truth, max_answer_len)
    return steps, end_idxs, prefix_ids, answer_ids


_POOL_SCORE_FN = None


def _score_response(args):
    data_source, solution_str, ground_truth, extra_info = args
    return _POOL_SCORE_FN(
        data_source=data_source, solution_str=solution_str, ground_truth=ground_truth, extra_info=extra_info
    )


def _pool_worker_init():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)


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
        step_scoring_batch_size: int = 32,  # batch size for step likelihood scoring
        max_prompt_len: int = 8832,  # safety truncation
        max_answer_len: int = 128,  # safety truncation
        tokens_per_step: int = 350,  # step segmentation granularity
        max_steps: int = 20,  # cap on reasoning steps per response
        num_cpu_workers: int = 8,  # processes for step splitting/tokenization (0 = serial)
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
        self.tokens_per_step = int(tokens_per_step)
        self.max_steps = int(max_steps)
        self.num_cpu_workers = int(num_cpu_workers)
        self._pool = None

        self.length_penalty_coef = length_penalty_coef

        logger.info("Initialized StepPositiveRewardManager")
        logger.info("length_penalty_coef=%s", length_penalty_coef)
        logger.info(
            "tokens_per_step=%s max_steps=%s num_cpu_workers=%s",
            self.tokens_per_step,
            self.max_steps,
            self.num_cpu_workers,
        )

        # Will be injected by trainer
        self.actor_rollout_wg = None

        self._pad_id = _ensure_pad_id(self.tokenizer)

    # --- injected by trainer -------------------------------------------------
    def set_actor_rollout_wg(self, actor_rollout_wg):
        self.actor_rollout_wg = actor_rollout_wg

    # -------------------------------------------------------------------------

    def _get_pool(self):
        global _POOL_TOKENIZER, _POOL_SCORE_FN
        _POOL_TOKENIZER = self.tokenizer
        _POOL_SCORE_FN = self.compute_score
        if self._pool is None:
            # fork: children inherit the tokenizer and score fn through module globals
            self._pool = mp.get_context("fork").Pool(self.num_cpu_workers, initializer=_pool_worker_init)
        return self._pool

    def close(self, terminate: bool = False):
        """Reap every scoring worker before releasing the pool."""
        pool, self._pool = self._pool, None
        if pool is not None:
            try:
                if terminate:
                    pool.terminate()
                else:
                    pool.close()
            finally:
                pool.join()

    def _score_all(self, jobs: List[tuple]) -> List[Any]:
        if self.num_cpu_workers <= 0 or len(jobs) < 2:
            return [
                self.compute_score(data_source=a, solution_str=b, ground_truth=c, extra_info=d) for a, b, c, d in jobs
            ]
        chunk = max(1, len(jobs) // (self.num_cpu_workers * 4))
        return self._get_pool().map(_score_response, jobs, chunksize=chunk)

    def _prepare_all(self, jobs: List[tuple]) -> List[tuple]:
        """Run _prepare_response for every response, in a forked pool when enabled."""
        global _POOL_TOKENIZER
        _POOL_TOKENIZER = self.tokenizer
        if self.num_cpu_workers <= 0 or len(jobs) < 2:
            return [_prepare_response(j) for j in jobs]
        chunk = max(1, len(jobs) // (self.num_cpu_workers * 4))
        return self._get_pool().map(_prepare_response, jobs, chunksize=chunk)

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
            "temperature": 1.0,  # reference temperature for answer scoring
            "use_dynamic_bsz": False,
            "calculate_entropy": False,  # only answer log-probs are used
        }

        return dp, ans_lens

    def _batched_answer_logprobs_with_policy(
        self,
        prefix_ids_all: List[np.ndarray],
        answer_ids_all: List[np.ndarray],
        batch_size: int,
    ) -> List[float]:
        """Compute avg per-token log-probs of answers in batches using actor_rollout_wg.compute_log_prob.

        Inputs are tokenized and truncated by _prepare_response.
        """
        assert self.actor_rollout_wg is not None, "actor_rollout_wg must be set."

        all_means: List[float] = []
        N = len(prefix_ids_all)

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
            padded_prefixes = prefix_ids_all[i:j]
            padded_answers = answer_ids_all[i:j]

            # Add padding samples if needed (just repeat the last sample)
            if padding_needed > 0 and len(padded_prefixes) > 0:
                for _ in range(padding_needed):
                    padded_prefixes.append(padded_prefixes[-1])
                    padded_answers.append(padded_answers[-1])

            p_ids = [torch.from_numpy(x) for x in padded_prefixes]
            a_ids = [torch.from_numpy(x) for x in padded_answers]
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
        response_ids: torch.Tensor,  # [L_resp]
        valid_response_length: int,
        step_end_idxs: List[int],  # from step_end_token_indices
        step_deltas: List[float],  # len = K steps (delta logprob)
        step_penalties: Optional[List[float]] = None,
    ) -> torch.Tensor:
        """Put each step delta on the last token of that step."""

        rewards = torch.zeros_like(response_ids, dtype=torch.float32)
        if not step_end_idxs or not step_deltas:
            return rewards

        if step_penalties is None:
            step_penalties = [0.0] * len(step_deltas)

        for token_end_idx, delta, pen in zip(step_end_idxs, step_deltas, step_penalties):
            # Ensure we're within bounds
            if 0 <= token_end_idx < valid_response_length:
                rewards[token_end_idx] = self.step_reward_weight * float(delta) + self.step_penalty_weight * float(pen)

        return rewards

    # ------------------ Main entry ------------------

    def __call__(self, data: DataProto, return_dict: bool = False):
        # A pool is shared by scoring and tokenization within this batch. Closing it
        # here also handles validation managers and exceptions without relying on GC.
        try:
            result = self._compute_rewards(data, return_dict=return_dict)
        except BaseException:
            self.close(terminate=True)
            raise
        else:
            self.close()
            return result

    def _compute_rewards(self, data: DataProto, return_dict: bool = False):
        """
        If enable_step_reward=False: original behavior (only last token gets outcome reward).
        If enable_step_reward=True: add positive gains over the best preceding answer log-probability and adaptive penalties,
        and still put the final outcome reward on the last token.
        """
        # Pass through precomputed RM scores if present
        if "rm_scores" in data.batch:
            return {"reward_tensor": data.batch["rm_scores"]} if return_dict else data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        _t = [time.time()]

        # First pass: compute base scores and group by uid (same as GRPO)
        uid_groups = defaultdict(list)
        base_scores = []

        all_prefix_ids = []
        all_answer_ids = []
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

        _t.append(time.time())  # decode
        # Compute base scores (same compute_score calls, run in the pool)
        base_scores = self._score_all(
            [(d["data_source"], d["response_str"], d["gt"], d["extra_info"]) for d in response_data]
        )

        for i, d in enumerate(response_data):
            base_score = base_scores[i]
            score = base_score["score"] if isinstance(base_score, dict) else base_score
            # Group by uid (same as GRPO grouping logic)
            uid_groups[d["uid"]].append((i, score, d["valid_response_len"]))

        _t.append(time.time())  # score
        # ---- Step rewards (batched) ----
        if self.enable_step_reward and self.actor_rollout_wg is not None:
            prepared = self._prepare_all(
                [
                    (
                        d["prompt_str"],
                        d["response_str"],
                        d["gt"],
                        self.tokens_per_step,
                        self.max_steps,
                        self.max_prompt_len,
                        self.max_answer_len,
                    )
                    for d in response_data
                ]
            )
            for i, (steps, end_idxs, prefix_ids, answer_ids) in enumerate(prepared):
                response_data[i]["steps"] = steps
                response_data[i]["step_end_idxs"] = end_idxs
                # k=0 baseline prefix plus k=1..K cumulative-step prefixes
                prefix_indices = []
                for p_ids in prefix_ids:
                    all_prefix_ids.append(p_ids)
                    all_answer_ids.append(answer_ids)
                    prefix_indices.append(global_idx)
                    global_idx += 1
                response_to_prefix_indices[i] = prefix_indices

        # Second pass: calculate average length for correct answers per uid group (only if length penalty is enabled)
        uid_stats = {}

        if self.length_penalty_coef > 0:
            for uid, group_data in uid_groups.items():
                # Only consider correct answers (score > 0) for average length calculation
                correct_lengths = [length for _, score, length in group_data if score > 0]
                if correct_lengths:
                    avg_len = np.median(correct_lengths)
                else:
                    # If no correct answers, use all lengths as fallback
                    # maximum of the lengths in the group
                    all_lengths = [length for _, _, length in group_data]
                    avg_len = max(all_lengths)

                avg_len = max(avg_len, self.max_token_len)  # floor on the reference length

                uid_stats[uid] = {
                    "avg_len": avg_len,
                }

        _t.append(time.time())  # prepare
        # Compute all logprobs in batches
        if all_prefix_ids:
            all_lps = self._batched_answer_logprobs_with_policy(
                all_prefix_ids, all_answer_ids, self.step_scoring_batch_size
            )
        else:
            all_lps = []

        _t.append(time.time())  # gpu scoring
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

                # Positive gain over the best preceding answer log-probability.
                step_deltas = []
                max_prev_lp = lps[0]
                for k in range(1, len(lps)):
                    gain = lps[k] - max_prev_lp
                    step_deltas.append(max(0.0, gain))  # Only positive gains
                    max_prev_lp = max(max_prev_lp, lps[k])

                # Local gains determine how to distribute the length penalty.
                # use local improvements, not record-breaking
                local_gains = []
                for k in range(1, len(lps)):
                    local_gains.append(lps[k] - lps[k - 1])  # len = K

                # Penalize less informative steps more when the response exceeds its target length.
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
                    response_ids=resp_data["valid_response_ids"],
                    valid_response_length=resp_data["valid_response_len"],
                    step_end_idxs=resp_data["step_end_idxs"],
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

        _t.append(time.time())
        n_tok = sum(int(x.size) for x in all_prefix_ids)
        logger.info(
            f"[step_pos_reward] n={len(data)} prefixes={len(all_prefix_ids)} prefix_tokens={n_tok} "
            f"decode={_t[1] - _t[0]:.1f}s score={_t[2] - _t[1]:.1f}s prepare={_t[3] - _t[2]:.1f}s "
            f"gpu_score={_t[4] - _t[3]:.1f}s assign={_t[5] - _t[4]:.1f}s"
        )
        return (
            {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info} if return_dict else reward_tensor
        )
