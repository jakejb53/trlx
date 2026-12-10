"""masked_loss_weight: the weighted SFT loss and its normalisation (SPEC 2.2).

WeightedFunctionTest needs no model: it checks the weighted chunked loss against
TRL's own function at the two endpoints and against a direct computation between
them, the collator's weights, the library-hook check, and the config refusals.

WeightedTrainerTest builds trlx's trainer class on Qwen/Qwen3-0.6B on CPU, so it
never competes with a training run for a GPU, and drives the trainer's own
dataloader, counting method, loss, and evaluation step. The silent failure this
guards is a loss divided by a count that does not match its weights.
"""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import datasets
import torch
import torch.nn.functional as F
from trl.trainer import sft_trainer

from trlx import TrlxError, config, diagnostics, weighted_loss

MODEL = "Qwen/Qwen3-0.6B"
WEIGHT = 0.2
ROWS = [{"messages": [{"role": "user", "content": f"What follows {i} in counting?"},
                      {"role": "assistant", "content": f"The number {i + 1} follows {i}."}]} for i in range(4)]


# TRL's own chunked loss, whether or not the dispatcher is installed in this process.
def trl_chunked_loss(*args, **kwargs):
    current = sft_trainer._chunked_cross_entropy_loss
    return getattr(current, "_trlx_original", current)(*args, **kwargs)


class WeightedFunctionTest(unittest.TestCase):
    # Small random tensors stand in for a model's hidden states and output projection.
    def setUp(self):
        torch.manual_seed(0)
        # Chunk size 4 over 2 x 7 tokens forces several chunks and a padded tail.
        self.hidden = torch.randn(2, 7, 5, requires_grad=True)
        self.head = torch.randn(11, 5, requires_grad=True)
        self.labels = torch.randint(0, 11, (2, 7))
        self.labels[1, 5:] = -100
        self.chunk = 4

    # The weighted loss on the fixture tensors; returns (loss, correct, entropy sum, weight sum).
    def weighted(self, weights, **kwargs):
        return weighted_loss._weighted_chunked_loss(weights, self.hidden, self.head, self.chunk,
                                                    labels=self.labels, **kwargs)

    # Weight 1 on every trained token is TRL's loss, accuracy numerator, entropy, and count.
    def test_unit_weights_equal_trl(self):
        ours = self.weighted(torch.ones(self.labels.shape))
        theirs = trl_chunked_loss(self.hidden, self.head, self.chunk, labels=self.labels)
        for mine, reference in zip(ours, theirs, strict=True):
            self.assertTrue(torch.allclose(mine, reference.float(), atol=1e-5))

    # Mixed weights give the weighted mean of the per-token cross-entropy, with gradients to match.
    def test_mixed_weights_equal_direct_computation(self):
        weights = torch.where(torch.arange(7) < 3, WEIGHT, 1.0).expand(2, 7).clone()
        loss, correct, entropy, weight_sum = self.weighted(weights)
        logits = self.hidden[:, :-1] @ self.head.t()
        targets, valid = self.labels[:, 1:], self.labels[:, 1:] != -100
        token_weights = weights[:, 1:] * valid
        token_loss = F.cross_entropy(logits.reshape(-1, 11), targets.clamp(min=0).reshape(-1),
                                     reduction="none").view(2, 6)
        expected = (token_loss * token_weights).sum() / token_weights.sum()
        self.assertTrue(torch.allclose(loss, expected, atol=1e-5))
        self.assertTrue(torch.allclose(weight_sum, token_weights.sum()))
        self.assertTrue(torch.allclose(correct, ((logits.argmax(-1) == targets) * token_weights).sum()))
        log_p = F.log_softmax(logits, dim=-1)
        self.assertTrue(torch.allclose(entropy, (-(log_p.exp() * log_p).sum(-1) * token_weights).sum(), atol=1e-5))
        ours = torch.autograd.grad(loss, [self.hidden, self.head], retain_graph=True)
        direct = torch.autograd.grad(expected, [self.hidden, self.head])
        for mine, reference in zip(ours, direct, strict=True):
            self.assertTrue(torch.allclose(mine, reference, atol=1e-5))

    # A supplied count replaces the local weight sum as the divisor (gradient accumulation).
    def test_supplied_count_is_the_divisor(self):
        weights = torch.full(self.labels.shape, WEIGHT)
        local, _, _, weight_sum = self.weighted(weights)
        counted, _, _, _ = self.weighted(weights, num_items_in_batch=torch.tensor(50.0))
        self.assertTrue(torch.allclose(counted * 50.0, local * weight_sum, atol=1e-5))

    # Masked real tokens get the weight and their label back; kept tokens 1; padding stays excluded.
    def test_collator_weights(self):
        base = lambda examples: {"input_ids": torch.tensor([[5, 6, 7, 8], [9, 3, 0, 0]]),
                                 "labels": torch.tensor([[-100, -100, 7, 8], [-100, 3, -100, -100]]),
                                 "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])}
        batch = weighted_loss.WeightedCollator(base, WEIGHT)([])
        self.assertEqual(batch["labels"].tolist(), [[5, 6, 7, 8], [9, 3, -100, -100]])
        expected = torch.tensor([[WEIGHT, WEIGHT, 1, 1], [WEIGHT, 1, 0, 0]])
        self.assertTrue(torch.allclose(batch[weighted_loss.WEIGHT_KEY], expected))
        # Failure evidence shows the split the restored labels no longer show.
        counts = diagnostics.batch_summary(batch)[weighted_loss.WEIGHT_KEY + "_counts"]
        self.assertEqual(counts, {"full_weight_positions": 3, "reduced_weight_positions": 3})
        with self.assertRaisesRegex(ValueError, "attention mask"):
            weighted_loss.WeightedCollator(lambda examples: {"input_ids": 0, "labels": 0}, WEIGHT)([])

    # A non-finite hidden state at an excluded position must not reach the loss, as with TRL's ignore_index.
    def test_excluded_position_cannot_poison_the_loss(self):
        hidden = self.hidden.detach().clone()
        hidden[1, 4:] = float("nan")  # positions whose targets (labels[1, 5:]) are -100
        loss, _, _, _ = weighted_loss._weighted_chunked_loss(
            torch.full(self.labels.shape, WEIGHT), hidden, self.head, self.chunk, labels=self.labels)
        self.assertTrue(torch.isfinite(loss))

    # A library whose private hook changed shape refuses to start; the installed pins pass.
    def test_hook_check(self):
        from transformers import Trainer

        weighted_loss.check_hooks()
        with patch.object(sft_trainer, "_chunked_cross_entropy_loss", lambda hidden_states: None):
            with self.assertRaisesRegex(TrlxError, "_chunked_cross_entropy_loss"):
                weighted_loss.check_hooks()
        with patch.object(Trainer, "_get_num_items_in_batch", lambda self, batch_samples: None):
            with self.assertRaisesRegex(TrlxError, "_get_num_items_in_batch"):
                weighted_loss.check_hooks()

    # The setting is refused wherever the weighted loss cannot run, and outside (0, 1).
    def test_config_refusals(self):
        # The trainer settings the check reads, in their accepted state unless changed.
        def args(**changes):
            return SimpleNamespace(**{"loss_type": "chunked_nll", "packing": False, "eval_packing": None,
                                      "padding_free": False, **changes})

        check = config._masked_loss_weight_settings
        check("run.toml", "sft", args(), None, False)
        for expected, call in (
            ("only for sft", lambda: check("run.toml", "dpo", args(), None, False)),
            ("kl_coef", lambda: check("run.toml", "sft", args(loss_type="nll"), SimpleNamespace(kl_coef=0.5), False)),
            ("model-parallel", lambda: check("run.toml", "sft", args(loss_type="nll"), None, True)),
            ("chunked_nll", lambda: check("run.toml", "sft", args(loss_type="nll"), None, False)),
            ("with packing", lambda: check("run.toml", "sft", args(packing=True), None, False)),
            ("eval_packing", lambda: check("run.toml", "sft", args(eval_packing=True), None, False)),
            ("padding_free", lambda: check("run.toml", "sft", args(padding_free=True), None, False)),
            ("cp_size = 2", lambda: check("run.toml", "sft", args(parallelism_config={"cp_size": 2}), None, False)),
            ("sp_size = 4", lambda: check("run.toml", "sft",
                                          args(parallelism_config=SimpleNamespace(cp_size=1, sp_size=4)), None, False)),
        ):
            with self.subTest(expected=expected), self.assertRaisesRegex(TrlxError, expected):
                call()
        table = {"split": False, "dataset_train": "rows.jsonl"}
        self.assertEqual(config._dataset("run.toml", {**table, "masked_loss_weight": WEIGHT}).masked_loss_weight, WEIGHT)
        self.assertIsNone(config._dataset("run.toml", {**table, "masked_loss_weight": "None"}).masked_loss_weight)
        for value in (0, 1, 1.5, -0.1):
            with self.subTest(value=value), self.assertRaisesRegex(TrlxError, "between 0 and 1"):
                config._dataset("run.toml", {**table, "masked_loss_weight": value})


class WeightedTrainerTest(unittest.TestCase):
    # One model load serves every test: no test trains, so the weights never change.
    @classmethod
    def setUpClass(cls):
        from trl import SFTConfig, SFTTrainer

        from trlx import model as model_mod

        cls._tmp = tempfile.TemporaryDirectory()
        spec = config.ModelSpec(path=MODEL, dtype="float32", trust_remote_code=None, attn_implementation=None)
        args = SFTConfig(
            output_dir=cls._tmp.name, per_device_train_batch_size=2, per_device_eval_batch_size=2, max_steps=1,
            report_to="none", use_cpu=True, disable_tqdm=True, max_length=64, save_strategy="no",
            assistant_only_loss=True, gradient_accumulation_steps=2, shuffle_dataset=False,
        )
        rows = datasets.Dataset.from_list(ROWS)
        # The class build_trainer selects: the weighted subclass under the diagnostics mixins.
        trainer_cls = diagnostics.trainer_class(weighted_loss.trainer_class(SFTTrainer, WEIGHT))
        cls.trainer = trainer_cls(model=model_mod.load_model(spec, model_mod.CAUSAL), args=args,
                                  train_dataset=rows, eval_dataset=rows,
                                  processing_class=model_mod.load_processor(spec))
        # A GPU may be fully occupied by a training run; this test must never allocate on one.
        assert next(cls.trainer.model.parameters()).device.type == "cpu"
        cls.batches = list(cls.trainer.get_eval_dataloader())

    # Removes the trainer's output directory.
    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # Weighted loss, accuracy, and weight sum of one batch, computed from the model's plain logits.
    def reference(self, batch):
        model = self.trainer.model
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].float()
        targets = batch["labels"][:, 1:]
        weights = batch[weighted_loss.WEIGHT_KEY][:, 1:] * (targets != -100)
        token_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.clamp(min=0).reshape(-1),
                                     reduction="none").view(targets.shape)
        correct = ((logits.argmax(-1) == targets) * weights).sum()
        return (token_loss * weights).sum(), correct, weights.sum()

    # The collated batch carries both weights: the mask is assistant-only, so prompts are reduced.
    def test_batch_has_both_weights(self):
        weights = self.batches[0][weighted_loss.WEIGHT_KEY]
        real = self.batches[0]["attention_mask"].bool()
        self.assertEqual(sorted(set(weights[real].tolist())), sorted({torch.tensor(WEIGHT).item(), 1.0}))
        self.assertTrue((self.batches[0]["labels"][real] != -100).all())

    # The count the trainer divides by is the weight sum, for one batch and for an accumulation window.
    def test_count_is_the_weight_sum(self):
        self.assertTrue(self.trainer._loss_shifts_labels)
        device = self.trainer.args.device
        sums = [self.reference(batch)[2] for batch in self.batches]
        one = self.trainer._get_num_items_in_batch([self.batches[0]], device)
        window = self.trainer._get_num_items_in_batch(self.batches, device)
        self.assertTrue(torch.allclose(torch.as_tensor(one, dtype=torch.float32), sums[0], atol=1e-4))
        self.assertTrue(torch.allclose(torch.as_tensor(window, dtype=torch.float32), sum(sums), atol=1e-4))

    # compute_loss with a window count returns this batch's weighted sum over that count,
    # logs the weighted accuracy, and leaves the batch reusable.
    def test_training_loss_and_accuracy(self):
        self.trainer.model.train()
        batch = dict(self.batches[0])
        loss_sum, correct, weight_sum = self.reference(batch)
        window = self.trainer._get_num_items_in_batch(self.batches, self.trainer.args.device)
        loss = self.trainer.compute_loss(self.trainer.model, batch, num_items_in_batch=window)
        self.assertTrue(torch.allclose(loss.detach(), loss_sum / window, rtol=1e-3))
        accuracy = self.trainer._metrics["train"]["mean_token_accuracy"][-1]
        self.assertAlmostEqual(accuracy, (correct / weight_sum).item(), places=4)
        self.assertNotIn(weighted_loss.WEIGHT_KEY, batch)
        self.assertIsNone(weighted_loss._ACTIVE_WEIGHTS.get())

    # A batch without weights is an error in the weighted trainer, never an unweighted step.
    def test_batch_without_weights_is_an_error(self):
        batch = {key: value for key, value in self.batches[0].items() if key != weighted_loss.WEIGHT_KEY}
        with self.assertRaisesRegex(ValueError, "without 'masked_loss_weights'"):
            self.trainer.compute_loss(self.trainer.model, dict(batch))
        with self.assertRaisesRegex(ValueError, "without 'masked_loss_weights'"):
            self.trainer._get_num_items_in_batch([batch], self.trainer.args.device)

    # Evaluation uses the same weights: one batch's eval loss is its weighted mean.
    def test_evaluation_loss_is_weighted(self):
        batch = dict(self.batches[1])
        loss_sum, _, weight_sum = self.reference(batch)
        loss, _, _ = self.trainer.prediction_step(self.trainer.model, batch, prediction_loss_only=True)
        self.assertTrue(torch.allclose(loss, loss_sum / weight_sum, rtol=1e-3))


if __name__ == "__main__":
    unittest.main()
