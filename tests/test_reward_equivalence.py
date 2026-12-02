"""Compare the parallel implementation against the original serial reward manager."""

import contextlib
import io
import multiprocessing as mp
import os
from pathlib import Path
import types
import unittest

import numpy as np
import torch

from verl import DataProto
from verl.workers.reward_manager.step_pos_reward import StepPositiveRewardManager


class CharacterTokenizer:
    """Deterministic tokenizer for offline reward-pipeline regression tests."""

    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None, **kwargs):
        ids = [ord(char) + 2 for char in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids}

    def decode(self, ids, **kwargs):
        return "".join(chr(int(value) - 2) for value in ids if int(value) > 1)


def score(data_source, solution_str, ground_truth, extra_info=None):
    return float("\\boxed{" + ground_truth + "}" in solution_str)


class FakeWorkers:
    world_size = 2

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def compute_log_prob(self, data):
        self.calls += 1
        if self.fail:
            raise RuntimeError("Injected scoring failure")
        ids, responses = data.batch["input_ids"], data.batch["responses"]
        digest = (ids * torch.arange(1, ids.shape[1] + 1)).sum(-1, keepdim=True).double()
        values = -((digest % 9973) / 1000 + 0.01) * torch.ones_like(responses, dtype=torch.float64)
        return DataProto.from_dict(tensors={"old_log_probs": values.float()})


def original_manager():
    path = Path(__file__).parent / "fixtures/original_step_reward.py"
    source = path.read_text().replace('@register("step_pos_reward")', "")
    module = types.ModuleType("original_step_reward")
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.StepPositiveRewardManager


def make_batch(tokenizer):
    rows = []
    for group in range(3):
        for sample in range(4):
            # Mixed, all-correct, and all-wrong prompt groups; varying lengths.
            correct = group == 1 or (group == 0 and sample % 2 == 0)
            answer = "4" if correct else "9"
            text = "Compute x. Check this step.\n" * (8 + sample * 35)
            if sample != 2:
                text += "</think>\n"
            text += "The answer is \\boxed{" + answer + "}."
            prompt = tokenizer("What is 2+2?", add_special_tokens=False)["input_ids"]
            response = tokenizer(text, add_special_tokens=False)["input_ids"]
            rows.append((prompt, response, str(group)))
    prompt_size = max(len(row[0]) for row in rows) + 4
    response_size = max(len(row[1]) for row in rows) + 5
    batch_size = len(rows)
    prompts = torch.full((batch_size, prompt_size), tokenizer.pad_token_id, dtype=torch.long)
    responses = torch.full((batch_size, response_size), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros(batch_size, prompt_size + response_size, dtype=torch.long)
    for i, (prompt, response, _) in enumerate(rows):
        prompts[i, -len(prompt) :] = torch.tensor(prompt)
        responses[i, : len(response)] = torch.tensor(response)
        mask[i, prompt_size - len(prompt) : prompt_size + len(response)] = 1
    return DataProto.from_dict(
        tensors={"prompts": prompts, "responses": responses, "attention_mask": mask},
        non_tensors={
            "reward_model": np.array([{"ground_truth": "4"}] * batch_size, dtype=object),
            "data_source": np.array(["deepscaler-verify"] * batch_size, dtype=object),
            "uid": np.array([row[2] for row in rows], dtype=object),
            "extra_info": np.array([{} for _ in rows], dtype=object),
        },
    )


class RewardEquivalenceTest(unittest.TestCase):
    def compare(self, tokenizer):
        batch = make_batch(tokenizer)
        kwargs = dict(
            compute_score=score,
            enable_step_reward=True,
            step_reward_weight=0.5,
            step_penalty_weight=0.3,
            step_len_penalty_coef=1.0,
            step_len_penalty_max_per_step=0.15,
            max_token_len=1024,
            step_scoring_batch_size=7,
        )
        before = {process.pid for process in mp.active_children()}
        with contextlib.redirect_stdout(io.StringIO()):
            reference = original_manager()(tokenizer, 0, **kwargs)
            reference.set_actor_rollout_wg(FakeWorkers())
            expected = reference(batch, return_dict=True)
            for workers in (0, 2):
                manager = StepPositiveRewardManager(tokenizer, 0, num_cpu_workers=workers, **kwargs)
                manager.set_actor_rollout_wg(FakeWorkers())
                actual = manager(batch, return_dict=True)
                self.assertTrue(torch.equal(expected["reward_tensor"], actual["reward_tensor"]))
                self.assertEqual(set(expected["reward_extra_info"]), set(actual["reward_extra_info"]))
                for key in expected["reward_extra_info"]:
                    np.testing.assert_array_equal(expected["reward_extra_info"][key], actual["reward_extra_info"][key])
                self.assertIsNone(manager._pool)
        self.assertEqual(before, {process.pid for process in mp.active_children()})

    def test_serial_and_parallel_match_original(self):
        self.compare(CharacterTokenizer())

    @unittest.skipUnless(os.environ.get("SWAP_TEST_TOKENIZER"), "Set SWAP_TEST_TOKENIZER to test a local HF tokenizer")
    def test_real_tokenizer_matches_original(self):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(os.environ["SWAP_TEST_TOKENIZER"], local_files_only=True)
        self.compare(tokenizer)

    def test_scoring_exception_reaps_workers(self):
        tokenizer = CharacterTokenizer()
        before = {process.pid for process in mp.active_children()}
        with contextlib.redirect_stdout(io.StringIO()):
            manager = StepPositiveRewardManager(
                tokenizer, 0, compute_score=score, enable_step_reward=True, num_cpu_workers=2
            )
            manager.set_actor_rollout_wg(FakeWorkers(fail=True))
            with self.assertRaisesRegex(RuntimeError, "Injected"):
                manager(make_batch(tokenizer))
        self.assertIsNone(manager._pool)
        self.assertEqual(before, {process.pid for process in mp.active_children()})

    def test_validation_without_actor_matches_original(self):
        tokenizer = CharacterTokenizer()
        batch = make_batch(tokenizer)
        with contextlib.redirect_stdout(io.StringIO()):
            reference = original_manager()(tokenizer, 0, compute_score=score)
            manager = StepPositiveRewardManager(tokenizer, 0, compute_score=score, num_cpu_workers=2)
            self.assertTrue(torch.equal(reference(batch), manager(batch)))
        self.assertIsNone(manager._pool)


if __name__ == "__main__":
    unittest.main()
