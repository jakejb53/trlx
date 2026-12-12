"""masked_loss_weight: the weighted SFT loss and its normalisation (SPEC 2.2).

WeightedFunctionTest needs no model: it checks the weighted chunked loss against
TRL's own function at the two endpoints and against a direct computation between
them, the collator's weights, the library-hook check, and the config refusals.

WeightedTrainerTest builds trlx's trainer class on Qwen/Qwen3-0.6B on CPU, so it
never competes with a training run for a GPU, and drives the trainer's own
dataloader, counting method, loss, and evaluation step. The silent failure this
guards is a loss divided by a count that does not match its weights.

DecayTest drives a weight that decays during the run (masked_loss_weight_end_value) on a
random GPT-2: the loss and its divisor at steps before, inside, and after the decay.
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


# A collated batch's per-token weights with the collator's mark replaced by `weight`,
# as the trainer resolves them for a step at that weight.
def resolved(batch, weight=WEIGHT):
    marks = batch[weighted_loss.WEIGHT_KEY]
    return torch.where(marks == weighted_loss.MASKED, torch.tensor(weight), marks)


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

    # Masked real tokens get the mark and their label back; kept tokens 1; padding stays excluded.
    def test_collator_weights(self):
        base = lambda examples: {"input_ids": torch.tensor([[5, 6, 7, 8], [9, 3, 0, 0]]),
                                 "labels": torch.tensor([[-100, -100, 7, 8], [-100, 3, -100, -100]]),
                                 "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])}
        batch = weighted_loss.WeightedCollator(base)([])
        self.assertEqual(batch["labels"].tolist(), [[5, 6, 7, 8], [9, 3, -100, -100]])
        mark = weighted_loss.MASKED
        expected = torch.tensor([[mark, mark, 1, 1], [mark, 1, 0, 0]])
        self.assertTrue(torch.equal(batch[weighted_loss.WEIGHT_KEY], expected))
        # Failure evidence shows the split the restored labels no longer show.
        counts = diagnostics.batch_summary(batch)[weighted_loss.WEIGHT_KEY + "_counts"]
        self.assertEqual(counts, {"full_weight_positions": 3, "reduced_weight_positions": 3})
        with self.assertRaisesRegex(ValueError, "attention mask"):
            weighted_loss.WeightedCollator(lambda examples: {"input_ids": 0, "labels": 0})([])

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

    # The setting is refused wherever the weighted loss cannot run, and outside (0, 1].
    def test_config_refusals(self):
        # The trainer settings the check reads, in their accepted state unless changed.
        def args(**changes):
            return SimpleNamespace(**{"loss_type": "chunked_nll", "packing": False, "eval_packing": None,
                                      "padding_free": False, **changes})

        check = config._masked_loss_weight_settings
        check("run.toml", "sft", args(), None)
        for expected, call in (
            ("only for sft", lambda: check("run.toml", "dpo", args(), None)),
            ("kl_coef", lambda: check("run.toml", "sft", args(loss_type="nll"), SimpleNamespace(kl_coef=0.5))),
            ("chunked_nll", lambda: check("run.toml", "sft", args(loss_type="nll"), None)),
            ("with packing", lambda: check("run.toml", "sft", args(packing=True), None)),
            ("eval_packing", lambda: check("run.toml", "sft", args(eval_packing=True), None)),
            ("padding_free", lambda: check("run.toml", "sft", args(padding_free=True), None)),
            ("cp_size = 2", lambda: check("run.toml", "sft", args(parallelism_config={"cp_size": 2}), None)),
            ("sp_size = 4", lambda: check("run.toml", "sft",
                                          args(parallelism_config=SimpleNamespace(cp_size=1, sp_size=4)), None)),
        ):
            with self.subTest(expected=expected), self.assertRaisesRegex(TrlxError, expected):
                call()
        table = {"split": False, "dataset_train": "rows.jsonl"}
        self.assertEqual(config._dataset("run.toml", {**table, "masked_loss_weight": WEIGHT}).masked_loss_weight, WEIGHT)
        self.assertIsNone(config._dataset("run.toml", {**table, "masked_loss_weight": "None"}).masked_loss_weight)
        # 1 trains masked tokens fully and is valid. A constant 0 is the mask itself; 0 is
        # valid only as the start of a transition (test_decay_config).
        self.assertEqual(config._dataset("run.toml", {**table, "masked_loss_weight": 1}).masked_loss_weight, 1.0)
        with self.assertRaisesRegex(TrlxError, "requires masked_loss_weight_end_value"):
            config._dataset("run.toml", {**table, "masked_loss_weight": 0})
        for value in (1.5, -0.1):
            with self.subTest(value=value), self.assertRaisesRegex(TrlxError, "at least 0 and at most 1"):
                config._dataset("run.toml", {**table, "masked_loss_weight": value})

    # Linear from the start weight at step 0 to the end value at the fraction of the run, then held.
    def test_schedule(self):
        at = weighted_loss.weight_at
        self.assertEqual(at(WEIGHT, None, None, 7, 0), WEIGHT)  # No end value: constant, no step count needed.
        self.assertEqual(at(WEIGHT, 0.0, 0.5, 0, 100), WEIGHT)
        self.assertAlmostEqual(at(WEIGHT, 0.0, 0.5, 25, 100), WEIGHT / 2)
        self.assertAlmostEqual(at(0.8, 0.2, 0.5, 25, 100), 0.5)
        # The end value itself from the end of the decay on, not a rounded sum.
        for step in (50, 51, 100):
            self.assertEqual(at(WEIGHT, 0.0, 0.5, step, 100), 0.0)
            self.assertEqual(at(0.3, 0.1, 0.5, step, 100), 0.1)
        # An absent fraction is the whole run: the end value is reached at the final step.
        self.assertAlmostEqual(at(WEIGHT, 0.0, None, 50, 100), WEIGHT / 2)
        self.assertEqual(at(WEIGHT, 0.0, None, 100, 100), 0.0)
        # A higher end value: the same line upwards, from a start that may be 0.
        self.assertEqual(at(0.0, WEIGHT, 0.5, 0, 100), 0.0)
        self.assertAlmostEqual(at(0.0, WEIGHT, 0.5, 25, 100), WEIGHT / 2)
        self.assertEqual(at(0.0, WEIGHT, 0.5, 50, 100), WEIGHT)
        self.assertEqual(at(0.0, WEIGHT, 0.5, 100, 100), WEIGHT)
        with self.assertRaisesRegex(ValueError, "total step count"):
            at(WEIGHT, 0.0, None, 0, 0)

    # Each decay setting needs the setting it refines and has its own interval.
    def test_decay_config(self):
        table = {"split": False, "dataset_train": "rows.jsonl", "masked_loss_weight": WEIGHT}
        spec = config._dataset("run.toml", {**table, "masked_loss_weight_end_value": 0,
                                            "masked_loss_weight_end_decay": 0.5})
        self.assertEqual((spec.masked_loss_weight_end_value, spec.masked_loss_weight_end_decay), (0.0, 0.5))
        spec = config._dataset("run.toml", {**table, "masked_loss_weight_end_value": "None",
                                            "masked_loss_weight_end_decay": "None"})
        self.assertEqual((spec.masked_loss_weight_end_value, spec.masked_loss_weight_end_decay), (None, None))
        self.assertEqual(config._dataset("run.toml", {**table, "masked_loss_weight_end_value": 0.1,
                                                      "masked_loss_weight_end_decay": 1}
                                         ).masked_loss_weight_end_decay, 1.0)
        # A decay may start at full weight.
        self.assertEqual(config._dataset("run.toml", {**table, "masked_loss_weight": 1,
                                                      "masked_loss_weight_end_value": 0}).masked_loss_weight, 1.0)
        # The end value may be above the start, and such a run may start at 0.
        spec = config._dataset("run.toml", {**table, "masked_loss_weight": 0, "masked_loss_weight_end_value": 1})
        self.assertEqual((spec.masked_loss_weight, spec.masked_loss_weight_end_value), (0.0, 1.0))
        for expected, changes in (
            ("requires masked_loss_weight:", {"masked_loss_weight": "None", "masked_loss_weight_end_value": 0}),
            ("must differ from masked_loss_weight", {"masked_loss_weight_end_value": WEIGHT}),
            ("at least 0 and at most 1", {"masked_loss_weight_end_value": -0.1}),
            ("at least 0 and at most 1", {"masked_loss_weight_end_value": 1.5}),
            ("requires masked_loss_weight_end_value", {"masked_loss_weight_end_decay": 0.5}),
            ("at most 1", {"masked_loss_weight_end_value": 0, "masked_loss_weight_end_decay": 0}),
            ("at most 1", {"masked_loss_weight_end_value": 0, "masked_loss_weight_end_decay": 1.5}),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(TrlxError, expected):
                config._dataset("run.toml", {**table, **changes})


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
        weights = resolved(batch)[:, 1:] * (targets != -100)
        token_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.clamp(min=0).reshape(-1),
                                     reduction="none").view(targets.shape)
        correct = ((logits.argmax(-1) == targets) * weights).sum()
        return (token_loss * weights).sum(), correct, weights.sum()

    # The collated batch carries both groups: the mask is assistant-only, so prompts hold the mark.
    def test_batch_has_both_weights(self):
        weights = self.batches[0][weighted_loss.WEIGHT_KEY]
        real = self.batches[0]["attention_mask"].bool()
        self.assertEqual(sorted(set(weights[real].tolist())), sorted({weighted_loss.MASKED, 1.0}))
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


# The weighted trainer on a random-weight GPT-2 with a character tokenizer, on CPU:
# no download. `decay` holds the decay settings of weighted_loss.trainer_class. The
# model is seeded, so every trainer built here has the same weights.
def gpt2_trainer(output_dir, weight=WEIGHT, **decay):
    import string

    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from trl import SFTConfig, SFTTrainer

    vocab = {token: index for index, token in enumerate(dict.fromkeys(["<pad>", "<unk>", "<eos>", *string.printable]))}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(BPE(vocab, [], unk_token="<unk>")),
                                        pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
    torch.manual_seed(0)
    # Dropout off: the tests' references are plain forwards and must match in any mode.
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=32, n_layer=2, n_head=2,
                                       bos_token_id=2, eos_token_id=2, pad_token_id=0,
                                       resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0))
    args = SFTConfig(output_dir=output_dir, per_device_eval_batch_size=4, max_steps=1, report_to="none",
                     use_cpu=True, disable_tqdm=True, max_length=64, save_strategy="no", shuffle_dataset=False)
    # prompt/completion rows: TRL masks the prompt, so position 0 of every row is a masked real token.
    rows = datasets.Dataset.from_list([{"prompt": f"question {i}: ", "completion": f"answer {i}."} for i in range(4)])
    trainer = weighted_loss.trainer_class(SFTTrainer, weight, **decay)(
        model=model, args=args, train_dataset=rows, eval_dataset=rows, processing_class=tokenizer)
    assert next(trainer.model.parameters()).device.type == "cpu"
    return trainer


# A model whose loss type transformers does not recognise as label-shifting, so the
# stock count would include position 0 of every row.
class UnrecognisedLossTest(unittest.TestCase):
    # Builds the weighted trainer and one evaluation batch.
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.trainer = gpt2_trainer(cls._tmp.name)
        cls.batch = next(iter(cls.trainer.get_eval_dataloader()))

    # Removes the trainer's output directory.
    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # The divisor is the weight sum of the trained positions, although the parent would count position 0.
    def test_count_excludes_position_zero(self):
        self.assertFalse(self.trainer._loss_shifts_labels)
        self.assertTrue((self.batch[weighted_loss.WEIGHT_KEY][:, 0] == weighted_loss.MASKED).all())
        weights = resolved(self.batch)
        trained = (weights[:, 1:] * (self.batch["labels"][:, 1:] != -100)).sum()
        count = self.trainer._get_num_items_in_batch([self.batch], self.trainer.args.device)
        self.assertTrue(torch.allclose(torch.as_tensor(count, dtype=torch.float32), trained, atol=1e-4))

    # With that divisor the evaluation loss is the weighted mean of the per-token loss.
    def test_evaluation_loss_is_the_weighted_mean(self):
        batch = dict(self.batch)
        self.trainer.model.eval()
        with torch.no_grad():
            logits = self.trainer.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        targets = batch["labels"][:, 1:]
        weights = resolved(batch)[:, 1:] * (targets != -100)
        token_loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), targets.clamp(min=0).reshape(-1),
                                     reduction="none").view(targets.shape)
        loss, _, _ = self.trainer.prediction_step(self.trainer.model, batch, prediction_loss_only=True)
        self.assertTrue(torch.allclose(loss, (token_loss * weights).sum() / weights.sum(), rtol=1e-4))


# A weight that decays from WEIGHT to 0 over the first half of a 10-step run. The
# tests set the trainer state's step, as training does, and never train. The silent
# failure this guards is a loss and a divisor that use different weights.
class DecayTest(unittest.TestCase):
    # Builds the decay trainer and one evaluation batch.
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.trainer = gpt2_trainer(cls._tmp.name, end_value=0.0, end_decay=0.5)
        cls.trainer.state.max_steps = 10
        cls.batch = next(iter(cls.trainer.get_eval_dataloader()))
        cls.trainer.model.eval()
        with torch.no_grad():
            logits = cls.trainer.model(input_ids=cls.batch["input_ids"],
                                       attention_mask=cls.batch["attention_mask"]).logits[:, :-1]
        # The collated labels are restored at every real token; the mark separates the two groups.
        targets = cls.batch["labels"][:, 1:]
        mark = cls.batch[weighted_loss.WEIGHT_KEY][:, 1:]
        cls.token_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.clamp(min=0).reshape(-1),
                                         reduction="none").view(targets.shape)
        cls.kept = (mark == 1.0).float()
        cls.masked = (mark == weighted_loss.MASKED).float()

    # Removes the trainer's output directory.
    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # Evaluation loss and divisor of the batch at `step`, from the trainer's own methods.
    def measured(self, step):
        self.trainer.state.global_step = step
        count = self.trainer._get_num_items_in_batch([self.batch], self.trainer.args.device)
        loss, _, _ = self.trainer.prediction_step(self.trainer.model, dict(self.batch), prediction_loss_only=True)
        return loss, torch.as_tensor(count, dtype=torch.float32)

    # At each step the loss is the weighted mean under that step's weight, the divisor is
    # that weight sum, and the trainer exposes the weight for the metric record.
    def test_loss_follows_the_schedule(self):
        for step, weight in ((0, WEIGHT), (2, WEIGHT * 0.6), (4, WEIGHT * 0.2)):
            with self.subTest(step=step):
                weights = self.kept + weight * self.masked
                loss, count = self.measured(step)
                self.assertTrue(torch.allclose(count, weights.sum(), atol=1e-4))
                self.assertTrue(torch.allclose(loss, (self.token_loss * weights).sum() / weights.sum(), rtol=1e-4))
                self.assertAlmostEqual(self.trainer.applied_masked_loss_weight, weight)

    # From the end of the decay the step is a plain masked step: the mean over the kept
    # tokens alone, with their count as the divisor. The batch itself keeps its labels.
    def test_zero_weight_is_the_masked_loss(self):
        for step in (5, 10):
            with self.subTest(step=step):
                loss, count = self.measured(step)
                self.assertEqual(self.trainer.applied_masked_loss_weight, 0.0)
                self.assertTrue(torch.allclose(count, self.kept.sum()))
                self.assertTrue(torch.allclose(loss, (self.token_loss * self.kept).sum() / self.kept.sum(), rtol=1e-4))
        self.assertTrue((self.batch["labels"][self.batch["attention_mask"].bool()] != -100).all())

    # A start weight of 1 gives masked tokens the weight of kept tokens; only the collator's
    # mark tells them apart. Step 0 counts every real token fully, and the end of the decay
    # counts the kept tokens alone.
    def test_start_weight_of_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = gpt2_trainer(tmp, weight=1.0, end_value=0.0, end_decay=0.5)
            trainer.state.max_steps = 10
            for step, weights in ((0, self.kept + self.masked), (5, self.kept)):
                with self.subTest(step=step):
                    trainer.state.global_step = step
                    count = trainer._get_num_items_in_batch([self.batch], trainer.args.device)
                    loss, _, _ = trainer.prediction_step(trainer.model, dict(self.batch), prediction_loss_only=True)
                    self.assertTrue(torch.allclose(torch.as_tensor(count, dtype=torch.float32), weights.sum()))
                    self.assertTrue(torch.allclose(loss, (self.token_loss * weights).sum() / weights.sum(), rtol=1e-4))

    # The reverse order: a run that starts as a plain masked run and adds the masked tokens.
    # Step 0 counts the kept tokens alone, and the end of the transition counts the masked
    # ones at the end value.
    def test_rising_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = gpt2_trainer(tmp, weight=0.0, end_value=WEIGHT, end_decay=0.5)
            trainer.state.max_steps = 10
            for step, weights in ((0, self.kept), (5, self.kept + WEIGHT * self.masked)):
                with self.subTest(step=step):
                    trainer.state.global_step = step
                    count = trainer._get_num_items_in_batch([self.batch], trainer.args.device)
                    loss, _, _ = trainer.prediction_step(trainer.model, dict(self.batch), prediction_loss_only=True)
                    self.assertTrue(torch.allclose(torch.as_tensor(count, dtype=torch.float32), weights.sum(), atol=1e-4))
                    self.assertTrue(torch.allclose(loss, (self.token_loss * weights).sum() / weights.sum(), rtol=1e-4))

    # A trainer state without a total step count cannot place the step in the run.
    def test_missing_total_is_an_error(self):
        self.trainer.state.max_steps = 0
        try:
            with self.assertRaisesRegex(ValueError, "total step count"):
                self.trainer._get_num_items_in_batch([self.batch], self.trainer.args.device)
        finally:
            self.trainer.state.max_steps = 10


# A model accelerate placed over devices: its root hook hides the forward TRL
# patches. One device suffices to show the preparation and the dispatcher.
class PlacedModelTest(unittest.TestCase):
    # While the trainer is built the root has its own method for TRL to patch; afterwards the
    # same root hook is back, because it returns the loss to the device of the inputs.
    def test_root_hook_is_lifted_only_for_the_patch(self):
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module

        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        hook = AlignDevicesHook(io_same_device=True)
        add_hook_to_module(model, hook)
        add_hook_to_module(model[0], AlignDevicesHook(execution_device="cpu"))
        self.assertFalse(hasattr(model.forward, "__func__"))
        with weighted_loss.placed_chunked_loss(model, weighted_loss.SUPPORTED_LOSS):
            self.assertTrue(hasattr(model.forward, "__func__"))
            self.assertFalse(hasattr(model, "_hf_hook"))
            self.assertTrue(hasattr(model[0], "_hf_hook"))
        self.assertIs(model._hf_hook, hook)
        self.assertFalse(hasattr(model.forward, "__func__"))
        # Another loss type, or a model without a root hook, is left alone.
        with weighted_loss.placed_chunked_loss(model, "nll"):
            self.assertIs(model._hf_hook, hook)
        plain = torch.nn.Linear(2, 2)
        with weighted_loss.placed_chunked_loss(plain, weighted_loss.SUPPORTED_LOSS):
            self.assertFalse(hasattr(plain, "_hf_hook"))

    # Without weights the installed dispatcher returns exactly TRL's own values.
    def test_dispatcher_without_weights_is_trl(self):
        weighted_loss._install_dispatcher()
        torch.manual_seed(0)
        hidden, head = torch.randn(2, 7, 5), torch.randn(11, 5)
        labels = torch.randint(0, 11, (2, 7))
        ours = sft_trainer._chunked_cross_entropy_loss(hidden, head, 4, labels=labels)
        theirs = trl_chunked_loss(hidden, head, 4, labels=labels)
        for mine, reference in zip(ours, theirs, strict=True):
            self.assertTrue(torch.equal(mine, reference))


if __name__ == "__main__":
    unittest.main()
