# Gemma 4 31B gradient-norm spikes under LoRA

Findings from diagnosing intermittent gradient-norm spikes during LoRA training of
`google/gemma-4-31B`, as of 2026-11-23. Measurements are from this project's runs
unless attributed to an outside source.

## Summary

- Some optimizer steps report a pre-clip `grad_norm` 10–50x the typical value while
  the step's loss is ordinary.
- Each spike is **deterministic**: replaying a step from its checkpoint reproduces the
  logged loss and `grad_norm` bit for bit.
- For the one spike examined in depth, the BF16 gradient was **almost entirely
  numerical error**: BF16 gave 26.67 where an FP32 reference gave 0.179 for the same
  micro-batch and weights. At least 99.3% of the computed gradient's norm was error.
- The error **enters in the query and key gradients of attention** (first seen in
  layer 33, a sliding-window layer) and **compounds through the lower layers** of the
  backward pass.
- BF16 gradients on steps that do not spike also differ from FP32 in norm by tens of
  percent, so spikes are the visible tail of a broader inaccuracy.
- **Full FP32 training still spiked** (operator observation on 2x H200). Whether those
  FP32 spikes are true gradients or amplified FP32 rounding is not yet known.
- Spike rate depends strongly on row length: about 25% of steps at ~2048-token rows,
  about 2% at ~1024-token rows. 1024 is the model's sliding-window size.
- The same symptom is publicly reported on Gemma 4 31B across trainers and attention
  kernels, with no confirmed root cause.
- Mitigation implemented: `--discard-grad-norm-above` skips spiking updates
  ([SPEC-discard-updates.md](SPEC-discard-updates.md)). It does not correct error on
  steps below the threshold.

## Setup

| Item | Value |
|---|---|
| Model | `google/gemma-4-31B` (base), loaded as `Gemma4ForConditionalGeneration` |
| Libraries | transformers 5.17.0, TRL 1.13.0 `SFTTrainer`, peft 0.21.0, accelerate 1.15.0, torch 2.13.0+cu130 |
| Hardware | 2x NVIDIA RTX PRO 6000 Blackwell (95 GB), DDP; also 2x H200 for the FP32 run |
| Precision | BF16 weights, BF16 mixed precision (autocast), TF32 not set |
| Attention | SDPA |
| LoRA | r 16, alpha 32, dropout 0, targets `.*\.language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj\|mlp\.(gate\|up\|down)_proj)` |
| Batch | per-device 4, gradient accumulation 2, 2 GPUs: 16 rows per update |
| Optimizer | fused AdamW, LR 1e-4, 40 warmup steps, `max_grad_norm` 1.0 |
| Other | gradient checkpointing on; TRL default loss (`chunked_nll`); `max_length` 2048 |
| Data | plain-text CPT rows in a column named `passage`, ~2048 tokens |

Relevant model config: `sliding_window` 1024; 60 layers, every 6th (5, 11, …, 59) full
attention with head_dim 512, 4 KV heads, `attention_k_eq_v` true; sliding layers
head_dim 256, 16 KV heads; `q_norm`/`k_norm`/`v_norm`; `final_logit_softcapping` 30;
proportional RoPE (partial rotary factor 0.25) on full-attention layers; tied
embeddings; 262,144-token vocabulary; `num_kv_shared_layers` 0.

Token facts measured on the training path: every row starts with `<bos>` (id 2). Rows do
**not** end with `<eos>` (id 1). TRL 1.13.0 appends EOS only to a column literally named
`text`, so `passage` rows train without it, by design.

## Observations

### The symptom

Run `runs/sft/20261122-1--google-gemma-4-31b--current`, steps 1–12 (logged `grad_norm`,
loss): 0.238, 0.900, 0.544, 0.346, **3.426**, 0.252, 0.360, **13.956** (loss 2.316),
0.371, 0.492, **1.227**, 0.546. Spikes appear from the first steps, at warmup learning
rates as low as 1.75e-5.

Spike rate by row length, as observed by the operator:

| Rows | Text column | Spike rate |
|---|---|---|
| ~2048 tokens | `passage` (no EOS) | about 25% of steps; bursty: up to ~100 quiet steps, runs of several spikes |
| ~1024 tokens (`max_length` 2048) | `passage` (no EOS) | 3 in 147 steps |
| ~2048 tokens | `text` (EOS appended) | 1 in 40 steps; too short to conclude |

Full FP32 training (`--dtype float32 --no-bf16 --no-tf32`, 2x H200) also spiked. No
checkpoints were saved from that run.

### Replay is exact

Step 8 was replayed from `checkpoint-7` under the same 2-GPU DDP path, using Trainer's
own resume. It reproduced loss `2.3161585330963135` and `grad_norm`
`13.956476211547852`, identical to the logged values. A gradient depends only on the
weights and the batch, so optimizer state, nondeterministic kernels, and RNG are
excluded.

### One micro-batch carries the spike

Step 8's four micro-batches (2 ranks x 2 accumulation passes) had local gradient norms:
rank 0 first micro-batch **26.67**, the others about 0.29. After averaging across
ranks, that gives the logged 13.96.

Replaying rank 0's micro-batch alone on one GPU reproduced loss `1.098506` and norm
`26.6721` exactly, **provided the model was passed through `accelerator.prepare`**,
which enables BF16 autocast. Without autocast the same micro-batch gave 1.54 with a
slightly different loss. DDP is therefore not involved, but autocast is part of the
faithful path.

### The batch gradient exceeds every row's gradient

| Input (step 8, rank 0, first micro-batch) | Loss | `grad_norm` |
|---|---|---|
| Row 0 alone (1,368 tokens) | 1.0669 | 0.29 |
| Row 1 alone (1,543 tokens) | 1.0295 | 0.27 |
| Row 2 alone (1,472 tokens) | 1.1727 | 0.44 |
| Row 3 alone (1,628 tokens) | 1.1228 | 1.99 |
| All four, right-padded to 1,628 | 1.0985 | **26.67** |

A batch gradient is a token-weighted average of the per-row gradients, so its norm
cannot exceed the largest per-row norm (1.99). The forward pass is consistent: the
token-weighted mean of the row losses is 1.09834, against 1.09851 for the batch.

### Padding is not leaking gradient

Gradient at pad positions is exactly zero at the output of every hooked module (decoder
layers, attention, MLP, all norms). Padding changes kernel shapes and rounding, not the
math.

### Where the error enters

Within the batch, only row 2 blows up. Its per-module gradient norms were compared
between BF16 SDPA (spiking) and BF16 eager attention, which gave a normal batch norm of
0.22:

- Layers 59 down to 34: every module agrees within about 1%.
- **Layer 33** (sliding window): the gradient at the attention output agrees (x1.02)
  and the value gradient nearly agrees (`v_norm` x1.06). The **query and key gradients
  diverge** (`q_norm` x4.5, `k_norm` x5.5).
- Below: the divergence compounds, about x1.5–2 per layer. `k_norm` reaches x28 at
  layer 32, about x190 at layer 29, and about x650 by layer 24.

Per-layer energy for the whole step shows the same shape: layers 29–59 carry normal,
tiny gradients (0.01–0.07); layers 0–28 carry 1–5 each.

The value gradient comes directly from the attention weights. Query and key gradients
pass through the softmax backward, `dS = P ∘ (dP − rowsum(dO ∘ O))`, which is a
near-cancellation when attention is sharply peaked. That fits the published accounts of
BF16 attention-backward error (below). It is an inference from which gradients diverge,
not a direct measurement of the cancellation.

### Precision experiments

`grad_norm` on the trainer's scale (divided by the 2 accumulation passes). "FP32 truth":
whole model in FP32 with TF32 off, split across both GPUs, the model's own token-mean
loss, gradient checkpointing on.

| Case | FP32 truth | BF16 SDPA (training) | FP32 attention core | BF16 eager |
|---|---|---|---|---|
| Whole batch | **0.179** | 26.67 | 0.281 | 0.219 |
| Row 0 unpadded / padded | **0.267 / 0.267** | 0.295 / 0.669 | 0.270 / 0.711 | 0.293 / 0.266 |
| Row 1 unpadded / padded | **0.258 / 0.258** | 0.281 / 0.278 | 4.388 / 0.288 | 3.938 / 1.464 |
| Row 2 unpadded / padded | **0.317 / 0.317** | 0.433 / 0.318 | 0.466 / 0.339 | 0.351 / 0.539 |
| Row 3 | **0.500** | 1.987 | 0.295 | 0.284 |

- The FP32 reference is self-consistent: padded and unpadded rows agree to every printed
  digit, and its loss (2.196) is exactly twice the trainer's per-pass 1.0985.
- Every BF16 configuration is wrong on some input. Eager and SDPA fail on different
  inputs.
- "FP32 attention core" upcasts q/k/v to FP32 with autocast off inside SDPA, and leaves
  everything else in BF16. It removed the training-configuration spike at no measured
  cost (10.2 s per whole-batch pass against 10.9 s for BF16 SDPA). It did not fix row 1
  unpadded, so error also enters elsewhere.
- Non-spiking BF16 values are also off by tens of percent (row 3 0.29 against 0.50;
  batch 0.22–0.28 against 0.18).
- Full FP32 on this hardware took 32 s per whole-batch pass split sequentially across
  two GPUs, against 10 s for BF16 on one GPU.

### Ruled out

| Candidate | Evidence |
|---|---|
| Nondeterministic kernels, RNG | Bit-exact replay; 20 bit-identical repeated passes on one batch |
| Optimizer state | Replay reproduces the gradient; gradients do not depend on it |
| DDP, gradient accumulation | Reproduced inside one micro-batch on one GPU |
| Padding | Zero pad-position gradient; FP32 padded equals unpadded |
| Batching alone | Single unpadded rows also spike (row 3 BF16 SDPA; row 1 eager) |
| Missing BOS | BOS present in every row |
| Gradient checkpointing | On in the FP32 reference, which is exact |
| Cross-layer KV sharing bugs | `num_kv_shared_layers` is 0 |
| Loss-normalisation spikes | `num_items_in_batch` is `None`; per-micro-batch mean reweights tokens but cannot create single-row spikes |
| TF32 RoPE truncation (transformers 5.19.0 fix) | FP32 run used `--no-tf32`; BF16 runs do not enable TF32 |

## Interpretation

Working hypothesis, consistent with the measurements but not proven:

1. Gemma 4's attention is sharply peaked in places. Its text attention applies
   `scaling = 1.0` to RMS-normalised queries and keys (confirmed in the 5.17.0 source);
   community analysis argues this leaves softmax near-saturated.
2. In that regime the softmax backward is a near-cancellation, and BF16 rounding
   dominates the true query/key gradient.
3. The lower layers' backward pass amplifies any injected error by a per-layer gain that
   depends on the input and weights. A product of ~30 such gains is extremely sensitive,
   so error size across steps is heavy-tailed. Most steps carry moderate error; a
   minority carry enormous error. Those are the visible spikes.
4. Longer rows raise the injection or the gain: more keys per softmax row, more
   positions beyond the 1024-token window, more chances for a saturated row. In
   transformers 5.17.0, sliding layers also switch at 1024 tokens from mask-free
   `is_causal` SDPA to an explicit boolean mask, which selects a different SDPA kernel.
5. Bursts over training would follow from the per-layer gains drifting as the adapter
   changes the weights.

This explains the ordinary loss (the forward pass is not amplified), the
same-row-different-result behaviour (batch composition changes rounding), and the
length dependence. It does not yet explain the FP32 spikes. Those are either FP32
rounding amplified by the same ill-conditioned backward, or genuine large gradients on
unusual rows.

Consequences:

- **Clipping does not make spikes harmless.** At step 8, clipping to 1.0 applies an
  update 5.6x the true gradient's norm, in a direction that is almost entirely error.
  The spike also enters Adam's moment estimates: the first moment carries it into
  roughly the next 10 updates, and the inflated second moment damps the affected
  parameters for a long time (β₂ = 0.999).
- **A larger effective batch dilutes only random error.** If the error is systematic,
  as both published mechanisms are, averaging does not cancel it.
- **Upgrading libraries is not expected to help.** No transformers release through
  5.24.0 claims a gradient or stability fix for dense text-only Gemma 4 training.

## Outside evidence

From the research report; see it for full citations.

- **transformers#45676** (Apr–May 2026): the same symptom on `gemma-4-31B-it` with the
  same LoRA configuration, under HF Trainer + PEFT, Unsloth, and custom FSDP-2 with FA2,
  FA3, and SDPA. Qwen3-32B and Llama-3.3-70B on the same data stayed below 1.0.
  Per-layer hooks flagged sliding-attention layers 27, 32, and 33. Closed as "might just
  be normal" with clipping; no code change.
- **prime-rl#2362**: pre-clip norms up to ~1.7M on 31B-it, sample-dependent, with
  backward error compounding through layers 7–17.
- **arXiv 2611.27243** (2026-11-20): on Gemma 4 12B, 31B, and E4B, BF16 and FP32
  gradients in the lowest layers are essentially uncorrelated at ~2,260 tokens and agree
  better at ~730 tokens. Spikes persist in FP32. A backward-only detach of certain
  mid-layer MLP outputs improved norms and validation loss on a multimodal task.
- **arXiv 2609.34272**: BF16 rounding breaks the zero row-sum of the softmax score
  gradient in FlashAttention-3, leaking the mean key into the query gradient, with a
  correction (GProj) at +4.7% step time. **arXiv 2510.04212**: a related biased error in
  `rowsum(dO ∘ O)` when a row's maximum repeats.
- **Published mitigations**: Axolotl's 31B configs use LR 5e-5 with `max_grad_norm` 0.1.
  Google's LoRA continued-pretraining guidance is LR 5e-5 with an effective batch of
  64–256 packed sequences. Neither has published quality evidence against spikes.

## Mitigation in this project

`trlx <method> --discard-grad-norm-above VALUE` skips any update whose pre-clip
`grad_norm` is above VALUE, NaN, or infinite. Weights and optimizer state are unchanged,
the step still counts, and `metrics.jsonl` marks the record `"discarded": true`. Contract:
SPEC-discard-updates.md.

It removes the worst updates and keeps them out of Adam's state. It leaves any
systematic error on steps below the threshold. Retrying a spiking step is pointless:
spikes are deterministic, so a recomputation reproduces the same spike.

## Open questions

Each can be answered with the replay approach described below.

1. **Are FP32 spikes true gradients or amplified noise?** Capture an FP32 spike with
   per-step checkpoints, then compute it two ways in FP32 (for example the SDPA math and
   memory-efficient kernels). Close agreement means a true gradient; large disagreement
   means amplified noise.
2. **Is the 1024 threshold the kernel-path switch or length itself?** Sweep row length
   just below and just above 1024 tokens.
3. **Where do FP32 spikes localise?** Attention, as in the BF16 case and
   transformers#45676, or mid-depth MLPs, as in arXiv 2611.27243.
4. **How wrong are normal steps in direction?** Cosine between BF16 and FP32 LoRA
   gradients on non-spiking steps.
5. **Does appending EOS change the spike rate?** Needs a long 2048-token `text` run.
6. **Is the norm distribution continuous-heavy-tailed or bimodal?** The distribution of
   log `grad_norm` over a long run would support or contradict the amplification
   hypothesis.

## Reproduction method

The probes were scratch scripts and are not kept in this repository. Each step below
is enough to recreate one:

1. **Capture**: train with `--save-strategy steps --save-steps 1 --save-only-model
   --save-total-limit 20`. Stop once spikes appear, so `checkpoint-(N-1)` exists for
   each spike step N.
2. **Exact replay**: under `torchrun --nproc_per_node 2`, build the trainer through
   trlx's worker functions (`config.load(<run>/config.toml, "sft", resolved=True)`,
   `model.load_model`, `model.load_processor`, `data_load.load`, `reasoning.prepare`,
   `train.build_trainer`). Redirect `output_dir`, set `max_steps = N` and saving and
   evaluation off, and call `trainer.train(resume_from_checkpoint=checkpoint-(N-1))`.
   Trainer's resume skips the consumed batches. Wrap `training_step` to save each
   micro-batch at step N.
3. **Single-GPU probe**: build the same trainer, load the checkpoint with
   `trainer._load_from_checkpoint`, set `trainer.current_gradient_accumulation_steps`,
   and **pass the model through `trainer.accelerator.prepare`** before calling
   `trainer.training_step` on a saved micro-batch. Without `prepare`, autocast is off
   and results differ.
4. **Localisation**: `register_full_backward_hook` on decoder layers, attention, MLP,
   and norm modules, recording per-token gradient energy at real and pad positions.
5. **FP32 attention core**: register an attention function through
   `transformers.AttentionInterface` (plus `AttentionMaskInterface` with `sdpa_mask`)
   that upcasts q/k/v to FP32 and calls `sdpa_attention_forward` under
   `torch.autocast(enabled=False)`.
6. **FP32 reference**: load the base model in FP32 with
   `device_map="auto"` across both GPUs, attach the adapter with
   `PeftModel.from_pretrained(..., is_trainable=True)`, enable gradient checkpointing,
   disable TF32, and use the model's own loss. Divide the norm by the accumulation count
   to match the trainer's scale. Loading this way stays within 128 GB of host RAM;
   trlx's own FP32 training load did not.
