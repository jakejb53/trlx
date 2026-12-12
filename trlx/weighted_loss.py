"""SFT loss with a reduced weight on mask-excluded tokens (SPEC 2.2, masked_loss_weight).

A loss mask (assistant-only, completion-only, reasoning-only, or operator labels)
normally removes a token from the loss by giving it the label -100. With
[dataset].masked_loss_weight = X, every real token a mask excluded is trained at
weight X instead, and every other trained token keeps weight 1. Padding stays
excluded. The loss, mean_token_accuracy, and entropy are weighted means with the
same weights, in training and in evaluation.

Datasets and their preparation are unchanged: the weights are derived per batch
from the collated `labels` and `attention_mask` (WeightedCollator). Three hooks
carry them to the loss:

- compute_loss removes the weight tensor from the model inputs and exposes it for
  the duration of that forward (_ACTIVE_WEIGHTS).
- TRL's chunked cross-entropy, `sft_trainer._chunked_cross_entropy_loss`, is
  replaced by a dispatcher that runs the weighted form while weights are exposed
  and TRL's own function otherwise. TRL's patched model forward looks that name
  up at call time, so the rest of its forward (backbone call, MoE auxiliary
  loss, FSDP handling) is reused as is.
- Trainer._get_num_items_in_batch returns the sum of the weights, so the loss is
  divided by the weight sum of the whole accumulation window across ranks, as
  the unweighted loss is divided by its token count.

With [dataset].masked_loss_weight_end_value the weight moves during the run, down or up
(`weight_at`).
The collator runs ahead of the optimizer step and cannot know it, so it only marks
a mask-excluded token (MASKED); the trainer replaces that mark with the weight of the
current step (`_WeightedLoss._step_weights`) for the loss and uses the same weight
for the item count. Evaluation uses the weight of the step at which it runs.

Both library hooks are private. `check_hooks` refuses to build the trainer when
either has changed shape; a pin bump must re-check them against this module.

The same dispatcher also serves a model-parallel run with the chunked loss,
weighted or not (SPEC 2.5): it aligns devices for the loss, and
`placed_chunked_loss` gives TRL the forward it needs to patch.
"""

import contextlib
import contextvars
import inspect

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import Trainer
from trl.trainer import sft_trainer

from trlx import TrlxError

# Batch key of the per-token weight tensor, same shape as `labels`.
WEIGHT_KEY = "masked_loss_weights"
# In that tensor as the collator writes it, the place of a mask-excluded token: not
# a weight, and no weight can equal it. The trainer puts the step's weight there
# (`_WeightedLoss._step_weights`), so every weight in (0, 1] is usable and the
# collator needs none. diagnostics.batch_summary counts these positions.
MASKED = -1.0
# The only SFT loss this module weights; config.py rejects the setting with any other.
SUPPORTED_LOSS = "chunked_nll"

# Weights of the forward in progress, or None. Read once per forward by the
# dispatcher; never read inside a chunk (see _weighted_chunk).
_ACTIVE_WEIGHTS = contextvars.ContextVar("trlx_masked_loss_weights", default=None)

_CHUNKED_PARAMETERS = ("hidden_states", "lm_head_weight", "chunk_size", "labels", "shift_labels",
                       "num_items_in_batch", "logit_scale", "final_logit_softcapping", "lm_head_bias")
_COUNT_PARAMETERS = ("self", "batch_samples", "device")


# The weight of mask-excluded tokens for the update or evaluation that follows
# `step` completed optimizer steps (SPEC 2.2). Without `end` the weight is the
# constant `start`. With it, the weight moves linearly, down or up, from `start` at
# step 0 to `end` at `fraction` of `max_steps` and stays there; an absent fraction is the
# whole run. `end` is returned itself once reached, never a rounded sum, so an end
# of 0 is exactly 0. A pure function of the step: resume needs no saved state.
def weight_at(start, end, fraction, step, max_steps):
    if end is None:
        return start
    if not max_steps or max_steps <= 0:
        raise ValueError("masked_loss_weight_end_value needs the total step count of the run, and the trainer state "
                         "has none; the weight decays only inside training")
    progress = step / ((1.0 if fraction is None else fraction) * max_steps)
    if progress >= 1:
        return end
    return start + (end - start) * progress


# Refuse a library whose private hooks have another signature than the one this
# module was written for. config.py calls this during config validation, before
# any model work. The check covers names and parameters only: a pin bump must
# still re-read the three library functions named in the module docstring.
def check_hooks():
    problems = []
    original = getattr(sft_trainer, "_chunked_cross_entropy_loss", None)
    original = getattr(original, "_trlx_original", original)
    if original is None or tuple(inspect.signature(original).parameters) != _CHUNKED_PARAMETERS:
        problems.append("trl.trainer.sft_trainer._chunked_cross_entropy_loss")
    if not callable(getattr(sft_trainer, "maybe_gather_lm_head_ctx", None)):
        problems.append("trl.trainer.sft_trainer.maybe_gather_lm_head_ctx")
    count = getattr(Trainer, "_get_num_items_in_batch", None)
    if count is None or tuple(inspect.signature(count).parameters) != _COUNT_PARAMETERS:
        problems.append("transformers.Trainer._get_num_items_in_batch")
    if problems:
        raise TrlxError("masked_loss_weight is not available with the installed libraries: "
                        f"{', '.join(problems)} is missing or has a different signature than the one "
                        "trlx/weighted_loss.py was written for. Remove --masked-loss-weight, or install "
                        "the pinned trl and transformers versions.")


# One chunk of tokens: the same projection and softmax as TRL's `_chunk`, with
# each token's loss, correct flag, and entropy multiplied by its weight. It runs
# under torch.utils.checkpoint, which calls it again during backward, after the
# forward's context is gone: the weights must arrive as the tensor argument.
def _weighted_chunk(hidden, weight, bias, labels, token_weights, logit_scale, final_logit_softcapping):
    with sft_trainer.maybe_gather_lm_head_ctx(weight, bias):
        logits = (hidden @ weight.to(hidden.dtype).t()).float()
        if bias is not None:
            logits = logits + bias.float()
    if logit_scale != 1.0:
        logits = logits * logit_scale
    if final_logit_softcapping is not None:
        logits = final_logit_softcapping * torch.tanh(logits / final_logit_softcapping)
    log_p = F.log_softmax(logits, dim=-1)
    # A chunk's tail may be -100 padding. The clamp only keeps the gather index
    # legal, and the fill removes those rows before the weighting: a non-finite
    # value at an excluded position must not reach the loss (nan * 0 is nan),
    # as TRL's ignore_index never reads such a row.
    valid = labels != -100
    token_loss = -log_p.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    token_loss = token_loss.masked_fill(~valid, 0.0)
    chunk_loss = (token_loss * token_weights).sum()
    chunk_correct = ((logits.argmax(dim=-1) == labels) * token_weights).sum()
    chunk_entropy = (-(log_p.exp() * log_p).sum(dim=-1) * token_weights).sum()
    return chunk_loss, chunk_correct, chunk_entropy


# Weighted form of TRL's chunked cross-entropy, with the same arguments and the
# same four returns. The fourth return is the weight sum, not a token count, so
# TRL's accuracy and entropy (sum / that return) become weighted means.
def _weighted_chunked_loss(weights, hidden_states, lm_head_weight, chunk_size, labels=None, shift_labels=None,
                           num_items_in_batch=None, logit_scale=1.0, final_logit_softcapping=None,
                           lm_head_bias=None):
    if shift_labels is not None or labels is None:
        raise ValueError("masked_loss_weight does not support pre-shifted labels (context or sequence parallelism)")
    if weights.shape != labels.shape:
        # Prompt-learning PEFT pads the labels with virtual tokens the weights do not cover.
        raise ValueError(f"masked_loss_weight: weights of shape {tuple(weights.shape)} do not match labels of "
                         f"shape {tuple(labels.shape)}")
    hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.size(-1))
    labels = labels[..., 1:].reshape(-1)
    valid = labels != -100
    token_weights = weights[..., 1:].reshape(-1).to(device=hidden.device, dtype=torch.float32) * valid
    n_valid = valid.sum()
    # Valid tokens first, so masked positions form whole trailing chunks that are skipped.
    order = valid.to(torch.int8).argsort(descending=True, stable=True)
    hidden, labels, token_weights = hidden[order], labels[order], token_weights[order]
    # At least one chunk always runs, so a zero loss still reaches every trainable parameter.
    n_padded = int((n_valid / chunk_size).ceil().clamp(min=1).item()) * chunk_size
    loss = hidden.new_zeros((), dtype=torch.float32)
    correct = hidden.new_zeros((), dtype=torch.float32)
    entropy_sum = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_padded, chunk_size):
        chunk_loss, chunk_correct, chunk_entropy = torch.utils.checkpoint.checkpoint(
            _weighted_chunk, hidden[start:start + chunk_size], lm_head_weight, lm_head_bias,
            labels[start:start + chunk_size], token_weights[start:start + chunk_size],
            logit_scale, final_logit_softcapping, use_reentrant=False)
        loss = loss + chunk_loss
        correct = correct + chunk_correct
        entropy_sum = entropy_sum + chunk_entropy
    weight_sum = token_weights.sum()
    if num_items_in_batch is None:
        # A batch with no trained token reduces to a finite zero, not 0 / 0.
        loss = loss / torch.where(weight_sum > 0, weight_sum, torch.ones_like(weight_sum))
    else:
        if isinstance(num_items_in_batch, torch.Tensor):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss, correct, entropy_sum, weight_sum


# Replaces TRL's module-level function once per process. Idempotent.
def _install_dispatcher():
    if getattr(sft_trainer._chunked_cross_entropy_loss, "_trlx_original", None) is not None:
        return
    original = sft_trainer._chunked_cross_entropy_loss

    # Two duties. Device alignment: with a model placed over several GPUs the
    # hidden states come from the last block and the output projection may be on
    # another GPU; TRL's function aligns nothing. The hidden states and labels
    # move to the projection, never the (much larger) projection to them. On one
    # device the moves return the same tensors. Weighting: weights are exposed
    # only inside the weighted trainer's compute_loss; every other forward in
    # the process (another trainer, a quality check) gets TRL's own function.
    def dispatch(hidden_states, lm_head_weight, chunk_size, labels=None, shift_labels=None, **kwargs):
        device = lm_head_weight.device
        hidden_states = hidden_states.to(device)
        labels = None if labels is None else labels.to(device)
        shift_labels = None if shift_labels is None else shift_labels.to(device)
        weights = _ACTIVE_WEIGHTS.get()
        if weights is None:
            return original(hidden_states, lm_head_weight, chunk_size, labels=labels,
                            shift_labels=shift_labels, **kwargs)
        return _weighted_chunked_loss(weights, hidden_states, lm_head_weight, chunk_size, labels=labels,
                                      shift_labels=shift_labels, **kwargs)

    dispatch._trlx_original = original
    sft_trainer._chunked_cross_entropy_loss = dispatch


# Lets TRL patch the forward of a model that accelerate placed over several
# GPUs (SPEC 2.5). Wrap the construction of the trainer in it. A model without
# a root hook, or a loss other than the chunked one, passes through unchanged.
#
# accelerate's hook on the root module replaces `forward` with a partial, which
# TRL's forward patch cannot inspect. The hook is lifted only while the trainer
# is built and the same hook is put back over the patched forward. It must be
# back for training: it moves the model output, the loss included, to the device
# of the inputs, and the trainer refuses a step loss on any other device. The
# output projection of an untied model is on the last GPU, so without the hook
# the loss stays there.
@contextlib.contextmanager
def placed_chunked_loss(model, loss_type):
    from accelerate.hooks import add_hook_to_module, remove_hook_from_module

    hook = getattr(model, "_hf_hook", None)
    if hook is None or loss_type != SUPPORTED_LOSS:
        yield
        return
    check_hooks()
    _install_dispatcher()
    remove_hook_from_module(model, recurse=False)
    try:
        yield
    finally:
        add_hook_to_module(model, hook)


# Wraps the trainer's collator. A real token (attention 1) whose label is -100
# was excluded by a loss mask: it gets the MASKED mark and its label back. Tokens
# the masks kept get weight 1. Padding keeps label -100 and gets weight 0. The
# collator runs ahead of the optimizer step, so it holds no weight of its own.
class WeightedCollator:
    # `base` is the trainer's own collator.
    def __init__(self, base):
        self.base = base

    # Collates with the base, then derives the weights. A batch without an
    # attention mask cannot separate masked tokens from padding and is refused.
    def __call__(self, examples):
        batch = self.base(examples)
        if "attention_mask" not in batch:
            raise ValueError("masked_loss_weight needs an attention mask to separate masked tokens from "
                             "padding; the collator returned none (padding-free batches are not supported)")
        labels = batch["labels"]
        real = batch["attention_mask"].bool()
        masked = (labels == -100) & real
        weights = torch.zeros(labels.shape, dtype=torch.float32)
        weights[labels != -100] = 1.0
        weights[masked] = MASKED
        batch["labels"] = torch.where(masked, batch["input_ids"], labels)
        batch[WEIGHT_KEY] = weights
        return batch


# Inside the weighted trainer every batch carries weights. A batch without them
# means the collator wrapper was replaced; training it unweighted would be a
# silent change of objective, so it is an error.
def _require_weights(batches):
    if not all(WEIGHT_KEY in batch for batch in batches):
        raise ValueError(f"masked_loss_weight: a batch reached the trainer without {WEIGHT_KEY!r}; "
                         "the weighted collator was replaced or bypassed")


# Methods added to the SFT trainer class by `trainer_class`.
class _WeightedLoss:
    # The weight of mask-excluded tokens, or its start value when it decays.
    masked_loss_weight = None
    # Decay settings (`weight_at`); None keeps the weight constant.
    masked_loss_weight_end_value = None
    masked_loss_weight_end_decay = None
    # The weight most recently applied, for the metric record of that step
    # (metrics.py). Set only in a decay run; None means the weight is constant.
    applied_masked_loss_weight = None

    # The weight for the current trainer step. One gradient-accumulation window
    # and one evaluation pass each run at a single global_step, so the item count
    # and every forward of that window or pass get the same weight. Every rank
    # derives it from its own trainer state, which holds the same step.
    def _current_weight(self):
        if self.masked_loss_weight_end_value is None:
            return self.masked_loss_weight
        weight = weight_at(self.masked_loss_weight, self.masked_loss_weight_end_value,
                           self.masked_loss_weight_end_decay, self.state.global_step, self.state.max_steps)
        self.applied_masked_loss_weight = weight
        return weight

    # config.py refuses unsupported settings and checks the hooks at startup; both
    # checks here guard direct construction. The collator is wrapped after the
    # parent has chosen and inspected its own.
    def __init__(self, *args, **kwargs):
        check_hooks()
        super().__init__(*args, **kwargs)
        if self.args.loss_type != SUPPORTED_LOSS:
            raise TrlxError(f"masked_loss_weight requires loss_type = {SUPPORTED_LOSS!r}, got {self.args.loss_type!r}")
        _install_dispatcher()
        self.data_collator = WeightedCollator(self.data_collator)

    # The weight sum of the batches, through the parent's own counting, gather,
    # and parallelism division. With weight X: sum = X * (all trained tokens) +
    # (1 - X) * (full-weight tokens), and both terms are plain label counts, so
    # the parent's rule is applied twice and never copied. Serves training
    # (get_batch_samples) and evaluation (prediction_step).
    #
    # The parent counts position 0 of a row only when it does not recognise the
    # model's loss as one that shifts labels. The chunked loss always shifts, so
    # position 0 is never trained; it is excluded from the copies the parent
    # counts, which makes the result the exact weight sum under either rule.
    def _get_num_items_in_batch(self, batch_samples, device):
        if not batch_samples or "labels" not in batch_samples[0]:
            return super()._get_num_items_in_batch(batch_samples, device)
        _require_weights(batch_samples)
        trained, full_weight = [], []
        for batch in batch_samples:
            labels = batch["labels"].clone()
            labels[..., 0] = -100
            trained.append({"labels": labels})
            full_weight.append({"labels": torch.where(batch[WEIGHT_KEY].to(labels.device) == 1.0,
                                                      labels, torch.full_like(labels, -100))})
        total = super()._get_num_items_in_batch(trained, device)
        if total is None:
            return total
        full = super()._get_num_items_in_batch(full_weight, device)
        # The step's weight: at a decayed weight of 0 this is the count of full-weight
        # tokens, the divisor of the unweighted masked loss.
        weight = self._current_weight()
        return weight * total + (1 - weight) * full

    # Replaces the collator's MASKED mark with the weight of the current step. At
    # weight 0 those tokens also get label -100 back: the loss then skips them as
    # TRL's own loss does, and the step is the same computation as a run without
    # the setting. Returns the weights and labels to use; the batch tensors are
    # not modified.
    def _step_weights(self, weights, labels):
        weight = self._current_weight()
        marked = weights == MASKED
        weights = weights.masked_fill(marked, weight)
        if weight == 0:
            labels = labels.masked_fill(marked.to(labels.device), -100)
        return weights, labels

    # The weights never reach the model forward; they are exposed only while the
    # parent's forward runs, so any other forward in the process stays unweighted.
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        _require_weights([inputs])
        weights, inputs["labels"] = self._step_weights(inputs.pop(WEIGHT_KEY), inputs["labels"])
        token = _ACTIVE_WEIGHTS.set(weights)
        try:
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)
        finally:
            _ACTIVE_WEIGHTS.reset(token)


# The weighted trainer class over `base` (TRL's SFTTrainer or a subclass of it).
# `end_value` and `end_decay` are the decay settings of `weight_at` (its `end` and
# `fraction`); None is no decay.
def trainer_class(base, weight, end_value=None, end_decay=None):
    return type(f"Weighted{base.__name__}", (_WeightedLoss, base),
                {"__module__": __name__, "masked_loss_weight": weight, "masked_loss_weight_end_value": end_value,
                 "masked_loss_weight_end_decay": end_decay})
