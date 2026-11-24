"""--discard-grad-norm-above on a real trainer (SPEC-discard-updates.md).

Builds trlx's trainer class (diagnostics.trainer_class over TRL's SFTTrainer)
on Qwen/Qwen3-0.6B with LoRA and the default fused AdamW, on CPU so it never
competes with a training run for a GPU. Each test trains real optimizer steps
and inspects the adapter weights and optimizer state between them, which is the
silent failure this guards: an update reported as discarded that still moved
the weights or Adam's moments.
"""

import math
import tempfile
import unittest
from unittest.mock import patch

import datasets
import torch
from transformers import Trainer, TrainerCallback

from trlx import config, diagnostics

MODEL = "Qwen/Qwen3-0.6B"
ROWS = [{"text": f"Passage {i}: the river bends twice before the town of {i}."} for i in range(8)]


# Captures the trainable weights and optimizer state after each optimizer step,
# and optionally changes the threshold before the next one.
class Snapshots(TrainerCallback):
    def __init__(self, trainer, thresholds):
        self.trainer = trainer
        self.thresholds = thresholds
        self.steps = []

    def on_step_end(self, args, state, control, **kwargs):
        model = self.trainer.model
        weights = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        optimizer = self.trainer.optimizer.optimizer if hasattr(self.trainer.optimizer, "optimizer") else self.trainer.optimizer
        moments = {id(p): {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in s.items()}
                   for p, s in optimizer.state.items()}
        self.steps.append({"weights": weights, "moments": moments, "discarded": self.trainer.step_discarded,
                           "global_step": state.global_step, "lr_steps": self.trainer.lr_scheduler.last_epoch})
        if state.global_step in self.thresholds:
            self.trainer.discard_grad_norm_above = self.thresholds[state.global_step]


class DiscardTest(unittest.TestCase):
    def setUp(self):
        from peft import LoraConfig
        from trl import SFTConfig, SFTTrainer

        from trlx import model as model_mod

        self._tmp = tempfile.TemporaryDirectory()
        spec = config.ModelSpec(path=MODEL, dtype="float32", trust_remote_code=None, attn_implementation=None)
        args = SFTConfig(
            output_dir=self._tmp.name, per_device_train_batch_size=2, max_steps=3, logging_steps=1,
            report_to="none", use_cpu=True, learning_rate=1e-3, disable_tqdm=True, max_length=32,
            save_strategy="no",
        )
        self.trainer = diagnostics.trainer_class(SFTTrainer)(
            model=model_mod.load_model(spec, model_mod.CAUSAL), args=args,
            train_dataset=datasets.Dataset.from_list(ROWS), processing_class=model_mod.load_processor(spec),
            peft_config=LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"),
        )

    def tearDown(self):
        self._tmp.cleanup()

    # Trains with per-step threshold changes; returns the per-step snapshots.
    def train(self, thresholds):
        snapshots = Snapshots(self.trainer, thresholds)
        self.trainer.add_callback(snapshots)
        self.trainer.train()
        return snapshots.steps

    def assertUnchanged(self, before, after):
        for name, value in before["weights"].items():
            self.assertTrue(torch.equal(value, after["weights"][name]), name)
        self.assertEqual(before["moments"].keys(), after["moments"].keys())
        for key, state in before["moments"].items():
            for name, value in state.items():
                other = after["moments"][key][name]
                self.assertTrue(torch.equal(value, other) if torch.is_tensor(value) else value == other, name)

    # Step 1 applies (no threshold) and creates Adam state; step 2 is above a
    # tiny threshold; step 3 applies again under a huge one.
    def test_discarded_update_leaves_weights_and_optimizer_state_unchanged(self):
        steps = self.train({1: 1e-12, 2: 1e12})
        self.assertEqual([s["discarded"] for s in steps], [False, True, False])
        self.assertTrue(steps[0]["moments"], "the applied step must have created Adam state")
        self.assertUnchanged(steps[0], steps[1])
        # The discarded step still counts and the schedule still advances.
        self.assertEqual([s["global_step"] for s in steps], [1, 2, 3])
        self.assertEqual([s["lr_steps"] for s in steps], [1, 2, 3])
        # The update after a discard is applied normally.
        changed = any(not torch.equal(v, steps[2]["weights"][n]) for n, v in steps[1]["weights"].items())
        self.assertTrue(changed)

    # A non-finite norm is outside any threshold and is discarded, not fatal.
    def test_nan_norm_is_discarded(self):
        original = Trainer._get_grad_norm

        def nan_on_second_step(trainer, model, grad_norm=None):
            norm = original(trainer, model, grad_norm=grad_norm)
            return float("nan") if trainer.state.global_step == 1 else norm

        self.trainer.discard_grad_norm_above = 1e12
        with patch.object(Trainer, "_get_grad_norm", nan_on_second_step):
            steps = self.train({})
        self.assertEqual([s["discarded"] for s in steps], [False, True, False])
        self.assertUnchanged(steps[0], steps[1])

    # Without a threshold every update is applied and nothing is marked.
    def test_disabled_applies_every_update(self):
        steps = self.train({})
        self.assertEqual([s["discarded"] for s in steps], [False, False, False])
        changed = any(not torch.equal(v, steps[1]["weights"][n]) for n, v in steps[0]["weights"].items())
        self.assertTrue(changed)
        self.assertTrue(math.isfinite(self.trainer.state.log_history[0]["grad_norm"]))


if __name__ == "__main__":
    unittest.main()
