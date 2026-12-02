"""CPU tests for data, configuration and evaluation semantics."""

import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from swap.evaluate import grade_one, load_items, score_records, summarize
from swap.evaluate import main as evaluate_main
from swap.prepare_data import evaluation_record, training_record, write_parquet


class WorkflowTest(unittest.TestCase):
    def test_training_recipe_composes(self):
        with initialize_config_module(config_module="swap.configs", version_base=None):
            config = compose(config_name="swap_1_5b", overrides=["reward_model.reward_kwargs.num_cpu_workers=0"])
        OmegaConf.resolve(config)
        self.assertEqual(config.algorithm.adv_estimator, "grpo_step")
        self.assertEqual(config.algorithm.theta, 0.3)
        self.assertEqual(config.data.train_batch_size, 128)
        self.assertEqual(config.actor_rollout_ref.rollout.n, 16)
        self.assertEqual(config.actor_rollout_ref.rollout.temperature, 0.6)
        self.assertEqual(config.data.max_response_length, 12000)
        self.assertEqual(config.trainer.total_epochs, 2)
        self.assertEqual(config.trainer.total_training_steps, 623)
        self.assertEqual(config.trainer.n_gpus_per_node, 8)
        self.assertEqual(config.algorithm.beta, 1.0)
        self.assertEqual(config.reward_model.reward_kwargs.step_len_penalty_coef, 1.0)
        self.assertEqual(config.reward_model.reward_kwargs.tokens_per_step, 350)
        self.assertFalse(config.actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.use_inductor)
        self.assertEqual(config.reward_model.reward_kwargs.max_steps, 25)
        self.assertEqual(config.reward_model.reward_kwargs.num_cpu_workers, 0)

    def test_evaluation_cli_records_paper_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_parquet(
                [{"prompt": [{"role": "user", "content": "Choose A."}], "reward_model": {"ground_truth": "A"}}],
                root / "gpqa_diamond_test.parquet",
            )
            predictions = root / "predictions.jsonl"
            predictions.write_text(
                "".join(
                    json.dumps({"dataset": "gpqa", "idx": 0, "k": i, "text": "Answer: A", "ntok": 3, "finish": "stop"})
                    + "\n"
                    for i in range(16)
                )
            )
            argv = [
                "swap.evaluate",
                "--datasets",
                "gpqa",
                "--data-dir",
                str(root),
                "--predictions",
                str(predictions),
                "--output-dir",
                str(root / "results"),
                "--score-workers",
                "0",
            ]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                evaluate_main()
            summary = json.loads((root / "results/summary.json").read_text())
            self.assertEqual(summary["evaluation"]["temperature"], 0.6)
            self.assertEqual(summary["evaluation"]["top_p"], 0.95)
            self.assertEqual(summary["evaluation"]["max_tokens"], 32768)
            self.assertEqual(summary["evaluation"]["n"], 16)
            self.assertEqual(summary["datasets"]["gpqa"]["accuracy"], 100.0)

    def test_data_roundtrip_and_prompt_suffix(self):
        row = training_record({"problem": "Compute 2+2.", "answer": "4"}, 0, "train")
        self.assertEqual(row["data_source"], "deepscaler-verify")
        self.assertEqual(row["reward_model"]["ground_truth"], "4")
        with tempfile.TemporaryDirectory() as tmp:
            write_parquet([row], Path(tmp) / "math500_test.parquet")
            item = load_items(tmp, ["math500"])[0]
        self.assertEqual(item["content"].count("Let's think step by step"), 1)
        self.assertEqual(item["gt"], "4")

    def test_gpqa_shuffle_preserves_answer(self):
        row = {
            "Question": "Choose the correct word.",
            "Correct Answer": "gold",
            "Incorrect Answer 1": "one",
            "Incorrect Answer 2": "two",
            "Incorrect Answer 3": "three",
        }
        record = evaluation_record("gpqa", row, 0, random.Random(42))
        answer = record["reward_model"]["ground_truth"]
        self.assertIn(f"{answer}) gold", record["prompt"][0]["content"])
        self.assertEqual(grade_one(({"dataset": "gpqa", "text": f"Answer: {answer}"}, answer)), 1.0)

    def test_math_grading(self):
        self.assertEqual(grade_one(({"dataset": "math500", "text": r"The answer is \boxed{4}."}, "4")), 1.0)
        self.assertEqual(grade_one(({"dataset": "math500", "text": r"The answer is \boxed{5}."}, "4")), 0.0)

    def test_sample_average_is_not_pass_at_k(self):
        records = [
            {"dataset": "math500", "idx": i // 2, "k": i % 2, "text": "", "ntok": 10 * (i + 1), "finish": "stop"}
            for i in range(4)
        ]
        summary = summarize(records, [1, 0, 1, 1])
        self.assertEqual(summary["datasets"]["math500"]["accuracy"], 75)
        self.assertEqual(summary["datasets"]["math500"]["mean_tokens"], 25)

    def test_incomplete_predictions_rejected(self):
        item = {"dataset": "gpqa", "idx": 0, "gt": "A"}
        record = {"dataset": "gpqa", "idx": 0, "k": 0, "text": "Answer: A", "ntok": 10, "finish": "stop"}
        with self.assertRaisesRegex(ValueError, "exactly 2"):
            score_records([record], [item], 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            score_records([record, record], [item], 2)
        self.assertEqual(score_records([record], [item], 1), [1.0])


if __name__ == "__main__":
    unittest.main()
