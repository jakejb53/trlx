# Language Model Engineering Toolkit

LMET is a command-line toolkit for language model post-training and evaluation.

- `trlx` extends Hugging Face TRL with weighted token supervision, replay
  regularization, and distributed training controls. Training runs are
  configured in TOML or on the command line, without a Python training script.
- `dataset` builds training examples from source documents and model output.
  It can sample a model, score text, and apply a judge to saved responses
  independently of TRL.

## Features

**[Weighted token supervision](#weighted-loss).** A binary loss mask gives
prompt tokens either the same weight as the answer or no weight at all.
In this supervised fine-tuning (SFT) run, each prompt token starts at one
fifth the weight of an answer token. Its weight falls to zero over the first
half of training:

```sh
trlx sft --model MODEL --dataset DATA --assistant-only-loss \
  --masked-loss-weight 0.2 --masked-loss-weight-end-value 0 --masked-loss-weight-end-decay 0.5
```

Loss, token accuracy, and entropy use the same weights in training and evaluation.

**[Reasoning supervision](#reasoning-supervision).** Train on the reasoning
and answer together, or only on the reasoning and its native delimiters.
The trainer checks the selected token spans against the model's rendered
conversation and loss mask.

**[Replay regularization](#sft-replay).** SFT replay trains on answers
recorded before fine-tuning. An optional forward KL penalty also constrains
the full next-token distribution at each supervised replay position, including
probabilities for tokens the original model did not select.

**[Preference data from model output](#kto-data-generation).** Sample responses,
apply rules and repeated judge verdicts, and inspect the labels before training.
A completion cut to length and one that ended naturally can contain identical
text. The dataset records the difference so KTO does not teach the model to
stop at an artificial cut.

**[Parameter placement](#cpu-parameter-placement).** A 38.15 GiB embedding
table prevented data-parallel training of Qwen4-35B-A3B on two 95 GiB GPUs.
Running its sparse lookups on the CPU reduced GPU-resident weights from
104.24 to 66.09 GiB per worker without quantization.

**[Training controls](#live-settings).** Change the learning rate or evaluation
interval across all workers during a run. A [gradient norm threshold](#optimizer-updates)
can reject an update before it changes either the weights or the optimizer's
moment estimates.

**[Independent evaluation](#quality-checks).** Compare task scores before and
after training on the same benchmark. When enabled, checks retain individual
inputs, outputs, scores, and failures alongside the aggregate results.

## Contents

| Area | Reference |
|---|---|
| Setup | [Installation and quick start](#installation-and-quick-start) · [Supported training methods](#supported-training-methods) · [Configuration](#configuration) |
| Training | [Training objectives and supervision](#training-objectives-and-supervision) · [KTO data generation](#kto-data-generation) · [Reinforcement learning](#reinforcement-learning) |
| Data | [Dataset engineering](#dataset-engineering) · [Sampling and scoring](#sampling-and-scoring) · [Dataset authoring](#dataset-authoring) |
| Operations | [Memory and distributed training](#memory-and-distributed-training) · [Experiment management](#experiment-management) · [Evaluation and verification](#evaluation-and-verification) · [Checkpoints and publication](#checkpoints-and-publication) |
| Examples and reference | [Case studies](#case-studies) · [Tutorials](#tutorials) · [Command reference](#command-reference) · [Technical documentation](#technical-documentation) |

## Case studies

### Qwen4 MoE: memory use during the forward pass

Sharding the BF16 model appeared sufficient: each GPU held 54.00 GiB of
shards. The first forward pass failed when FSDP had to gather 39.78 GiB for
layer 2 alongside the shards and other allocations. Splitting the model by
layer worked, but used one training worker across both GPUs.

Most of layer 2 was a single n-gram embedding table. Each token position
reads 16 rows. With `--cpu-params`, each worker kept its own copy in system
memory and transferred only the lookup results. The two-worker DDP run
completed. The two copies cost about 76 GiB of system memory.

Single-worker measurements with rank-16 LoRA, `all-linear` targets, gradient
checkpointing, `chunked_nll`, and 2,048 tokens per example:

| Examples per GPU | Peak GPU memory |
|---:|---:|
| 1 | 75.36 GiB |
| 2 | 81.83 GiB |
| 4 | Out of memory |

A lookup took about 10 ms for a 2,048-token sequence.
[Architecture, measurements, and training configuration](QWEN4-MOE.md)

### Granite: the first token of a completion

In a KTO experiment with Granite 4.1 30B, prompts often ended inside a word.
Before one training stage, the model continued the unfinished word in 66% of
samples. After training, that figure fell to 44%.

The trainer tokenized the concatenated text and removed as many tokens as
the prompt contained on its own. A token could span the join. The resulting
slice lost the beginning of the completion in 71% of human continuations
but only 1.5% of model samples in the file examined. The two classes were
teaching different behavior at the boundary.

After `trlx kto` began [tokenizing the parts separately](#completion-boundaries),
the model continued the word in 91% of samples from the repeated run.

A separate experiment paired each generated response with a copy edited by
one cleanup rule. On the same 4,000 prompts, the share of samples triggering
any of five formatting rules fell from 34.57% to 0.42%. That measures
conformity to the rules. Three consecutive periods became more frequent, and
a later audit found incorrect repairs in 282 of 400 quote-spacing pairs.
[Training recipes, checkpoint lineage, and experiment log](KTO-PIPELINE.md)

### Gemma 4: gradient spikes during LoRA training

Replaying step 8 from the preceding checkpoint reproduced an ordinary loss
and a pre-clip gradient norm of 13.96. One of four microbatches accounted
for the spike. On that microbatch, with the same weights and inputs:

| Computation | Gradient norm |
|---|---:|
| BF16, scaled dot-product attention | 26.67 |
| BF16, eager attention | 0.219 |
| BF16 with an FP32 attention core | 0.281 |
| Full FP32 reference | 0.179 |

The two BF16 attention paths first diverged substantially in the query and
key gradients of layer 33. The difference grew through the lower layers.
Other inputs produced errors under different attention paths. A separate
FP32 run also showed spikes of undetermined origin.

Clipping a gradient changes its magnitude but preserves its direction.
[`--discard-grad-norm-above`](#optimizer-updates) skips the entire update.
It leaves errors below the threshold untouched.
[Investigation and instructions for recreating the diagnostic probes](GEMMA4-GRADIENT-SPIKES.md)

## Installation and quick start

Use Python 3.11 or later. Training requires a visible CUDA GPU and a compatible
PyTorch build. Initialization, help, and file transformations work without
a GPU. Run the installation command in the directory containing `pyproject.toml`:

```sh
python -m pip install .
trlx --help
dataset --help
```

For an existing installation, updating the checkout alone does not replace
the installed code. If dependency requirements changed, run the normal
installation first. To refresh the code without reinstalling dependencies:

```sh
python -m pip install --force-reinstall --no-deps .
```

### First run

In your working directory, initialize the configuration once with the intended
GPUs visible:

```sh
trlx init
```

This writes `run.toml` and editable files in `prompts/`. **`trlx init --force`
resets the configuration and generated prompts, including edits.** Other
files, including a user-written judge rubric, are preserved.

Save these records as `first.jsonl`, one per line:

```jsonl
{"text":"A nautical mile is 1,852 metres. A speed of one nautical mile per hour is one knot."}
{"text":"A vessel travelling at ten knots covers ten nautical miles in one hour."}
```

Replace `MODEL` with a local model directory or a Hugging Face ID for a causal
language model that fits on one GPU. Run the command beside `run.toml`:

```sh
trlx sft --model MODEL --dataset first.jsonl --gpus 0 --gradient-accumulation-steps 1
```

At the settings review, press Enter to load the weights and continue, or
`q` to quit. The generated configuration reserves the last 10% of rows for
evaluation, rounded up. With two rows, the trainer uses the first for one epoch
and evaluates on the second before and after the update. This
checks the procedure, not generalization.

Use the directory printed at startup in place of `RUN_DIR`:

```sh
trlx show RUN_DIR
```

Look for the step-zero measurement, the final evaluation, and `verify.json`.
The default LoRA checkpoint requires the base model.

### Dataset commands

Neither command below needs model weights or `run.toml`:

```sh
dataset stats first.jsonl
dataset sample first.jsonl --head --n 1 --out preview.jsonl
```

`stats` estimates token lengths. `sample` writes the first record to a new
file. For training on conversations instead of plain text, see
[Conversational SFT](#conversational-sft).

## Supported training methods

Hugging Face TRL implements the seven training methods. The input records
depend on the objective.

| Method | Input columns | Training objective |
|---|---|---|
| `sft` | `text`, `messages`, or `prompt` + `completion` | Supervised fine-tuning or continued pretraining on a corpus |
| `dpo` | `chosen`, `rejected`, and an explicit `prompt` if separate | Direct Preference Optimization: favor the preferred response over the alternative |
| `kto` | `prompt`, `completion`, boolean `label` | Kahneman–Tversky Optimization: encourage or discourage individual responses |
| `reward` | The same pairs as DPO | Train a sequence classifier to score responses |
| `grpo` | `prompt` and any fields read by the rewards | Group Relative Policy Optimization: compare a response with the group for its prompt |
| `rloo` | Same as GRPO | REINFORCE Leave-One-Out: compare a response with the other responses for its prompt |
| `distillation` | `prompt` and a teacher supplied separately | Match the teacher's next-token distribution on student-generated responses |

DPO and KTO compare the policy with a frozen reference. With LoRA the
reference is the same model with adapters disabled. A larger preference
margin can result entirely from making rejected answers less likely.
Inspect both [reward series](#metric-reports).

For KTO, `true` means desirable, `false` means undesirable, and a null label
excludes the row. A split without labeled rows fails. The
[Granite runs](KTO-PIPELINE.md) required a per-device batch size above one.

```sh
trlx dpo --model MODEL --dataset pairs.jsonl
trlx kto --model MODEL --dataset labeled.jsonl --per-device-train-batch-size 2
trlx reward --model MODEL --dataset pairs.jsonl
trlx distillation --model MODEL --dataset prompts.jsonl --teacher TEACHER
```

Reward modeling trains a scorer rather than a generator. Distillation loads
the teacher alongside the student; both must fit in memory. Only GRPO and
RLOO require a [generation server with weight synchronization](#generation-server).

### Conversational SFT

Save one conversation per line in `chat.jsonl`. The model must be able to render the messages:

```jsonl
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}]}
{"messages":[{"role":"user","content":"What is 3 + 4?"},{"role":"assistant","content":"7"}]}
```

```sh
trlx check sft --model MODEL --dataset chat.jsonl
trlx sft --model MODEL --dataset chat.jsonl
```

`check` loads the model on the first GPU without starting training. For a model
that fits only across GPUs, use [preflight during training](#startup-and-preflight).

## Configuration

### Defaults and overrides

For a new run, **command line > selected method > shared settings**.
Training reads `./run.toml` unless you specify another file. It writes
resolved settings to the run directory, never back to the source configuration.

```sh
# Try three epochs at a lower learning rate without changing future runs.
trlx sft --model MODEL --dataset DATA --num-train-epochs 3 --learning-rate 5e-5
trlx init --out NEW_DIR/experiment.toml
trlx sft --config NEW_DIR/experiment.toml --model MODEL --dataset DATA
```

Use an existing empty directory for `NEW_DIR`. To make settings persistent,
edit the corresponding fields in the generated file. This is an excerpt,
not a replacement for the file:

```toml
# Shared trainer settings go before any [section] heading.
num_train_epochs = 3                     # Passes through the training data.
max_steps = -1                           # A positive value overrides the epoch count.
per_device_train_batch_size = 1          # Examples processed at once on each GPU.
gradient_accumulation_steps = 8          # Batches accumulated before a weight update.

[model]
path = "models/base"                     # Optional: avoids repeating --model.

[dataset]
split = true
dataset = "data.jsonl"                   # Optional: avoids repeating --dataset.
eval_fraction = 0.1                     # Fraction held out for evaluation.

[methods.sft]
output_dir = "runs/three-epochs"
learning_rate = 5e-5                     # Update scale; larger values change weights faster.
```

With the model and dataset configured, `trlx sft` is sufficient. Put shared
trainer settings above the first table heading. Trainer keys use TRL names
in TOML and hyphens on the CLI. Unset trainer fields generally follow the
installed trainer's defaults. Unknown keys fail validation.

| To change one run | Example | Effect |
|---|---|---|
| Disable a configured option | `--no-verify` | Skip automatic verification |
| Clear a nullable field | `--tf32 None` | Remove the explicit true or false setting |
| Replace a list | `--lora-target-modules MODULE_A --lora-target-modules MODULE_B` | Target only the specified modules |
| Override one table entry | `--gradient-checkpointing-kwargs use_reentrant false` | Keep the other entries |

Nested method tables merge by key. In TOML use `"None"` to clear a nullable
trainer or LoRA field. On the CLI repeat a flag for each list element. A table
argument takes a key and a value; `None` removes the key. Pass a JSON file
path for `--deepspeed`, `--fsdp-config`, or `--accelerator-config`. Use
`--no-lora` or `--no-replay` to disable a configured feature for one run.

| Table | Purpose |
|---|---|
| `[run]` | GPU selection, strategy, display, automatic verification |
| `[model]`, `[teacher]` | Checkpoint, dtype, attention implementation, model code and parameter placement; teacher only for distillation |
| `[dataset]` | Sources, splits, truncation, and supervision |
| `[peft]` | LoRA settings; absent for full fine-tuning |
| `[ranges]` | Required display metrics and expected intervals |
| `[assessment]` | Required [quality-check settings](#quality-checks), even when disabled |
| `[prompts]` | Paths to templates used during training and evaluation |

### Model classes and message encoding

`trlx` selects the model class from checkpoint metadata. Reward training
requires a sequence-classification class. An architecture can provide its
own message encoder instead of a Jinja chat template. For example, DeepSeek-V4
uses native encoding for SFT, DPO, KTO, GRPO, RLOO, and distillation. The base
DeepSeek-V4-Flash-0731 checkpoint lacks a sequence-classification class.
An explicit `chat_template_path` overrides automatic encoding.

For models that supply training labels, the labels must agree with the
processor's token IDs. A substitute tokenizer can change those IDs even when
the displayed conversation looks identical. For models requiring custom
Python code, use `--trust-remote-code` only if you trust that code. This
also applies to a later merge.

### Endpoints and credentials

For remote generation and judging, `ENDPOINT` denotes an OpenAI-compatible
base URL, including `/v1` where required. GRPO and RLOO policy generation
use a separate [TRL server](#generation-server).

`--api-key API_KEY` names an environment variable, not its value. CLI commands
other than `dataset ui` read optional `KEY=value` entries from `.env` in the
working directory. Exported variables take precedence. The browser UI stores
credentials in local storage for its origin.

`dataset chat`, `eval-build`, `judge`, and `responses` default to four concurrent
requests, a 120-second socket timeout, and two retries. Override these with
`--concurrency`, `--timeout`, and `--retries`. The timeout is not a total
deadline. The client retries transport failures, selected HTTP errors, malformed
replies, and replies rejected by a command's validation. A batch can finish
with fewer rows than requested. Check the reported drop count. A single request
outside a batch fails after exhausting its retries.

### Prompt files

`trlx init` writes UTF-8 templates beside the configuration in `prompts/`.
Training resolves relative prompt paths against the configuration directory.
Dataset commands resolve them against the working directory.

| File | Training config key / dataset option | Required placeholders |
| --- | --- | --- |
| `chat-questions.prompt` | `--questions-prompt` | `{chunk}`, `{n}` |
| `chat-answers.prompt` | `--answers-prompt` | `{chunk}`, `{question}` |
| `eval-build-summary.prompt` | `--summary-prompt` | None |
| `synthetic-eval-summary.prompt` | `synthetic_eval_summary` | `{text}` |
| `quality-qa.prompt` | `quality_qa` | None |
| `quality-classification.prompt` | `quality_classification` | `{labels}` |
| `quality-multiple-choice.prompt` | `quality_multiple_choice` | `{choices}` |
| `quality-json.prompt` | `quality_json` | `{required_fields}` |
| `quality-instruction-following-judge.prompt` | `quality_instruction_following_judge` | None |
| `quality-writing-judge.prompt` | `quality_writing_judge` | None |

Substitution runs once. Inserting source text never interprets it as a new
template. `[[...]]` encloses an optional block. For example, the JSON preset
omits the required-fields sentence if the row has no `required_fields`.

Only enabled features load prompts. Missing or invalid files stop the
operation. Installed templates are not runtime fallbacks. Supply your own
Yes/No prompt for KTO and numeric rubric for the `llm_judge` reward.
`llm-judge.prompt.example` contains guidance only.

### Output replacement and staging

**`--force` authorizes replacement. `--no-staging` selects direct writes.**
Neither implies the other.

| Operation | What replacement can remove |
|---|---|
| `trlx init` | Existing configuration and edits to generated prompt files |
| `trlx merge` | The entire destination, including unrelated files and any inputs it contains |
| `trlx replay-build` and dataset transforms | Existing output files, even when they are also inputs |
| `trlx verify` | The previous verification report |

Replacement acts on the symlink itself, except that `dataset heal` follows
links to repair their targets. Authoring saves always stage the append and
preserve existing examples.

By default, writers prepare complete outputs before publication. Direct writes
save staging space but can destroy the original and leave incomplete output.
A merge replacing its base, adapter, or a parent of either requires staging.
Neither replacing a nonempty directory nor publishing both outputs of a split
is atomic. Training writes checkpoints directly in both modes.

```sh
# Replace a separate old merge directly; MERGED must not contain BASE or ADAPTER.
trlx merge --base BASE --adapter ADAPTER --out MERGED --force --no-staging

# Replace the base model using default disk staging.
trlx merge --base BASE --adapter ADAPTER --out BASE --force
```

[Checkpoint resume](#resuming-training) rewinds history without `--force`.

## Training objectives and supervision

### Weighted loss

In SFT, `--assistant-only-loss` masks non-assistant tokens in a conversation.
`--completion-only-loss` masks the prompt in a prompt/completion example.
The model still sees masked tokens as context.

`--masked-loss-weight X` gives every real token excluded by a mask or explicit
labels a weight of X. Other targets retain weight 1. Padding remains excluded.

```sh
trlx sft --model MODEL --dataset DATA --assistant-only-loss --masked-loss-weight 0.2
```

At 0.2, a prompt token has one fifth the weight of an assistant token.
For 100 prompt tokens and 20 assistant tokens, the two groups have equal
total weight. The weighted mean divides by 40, not 120 or 20. The trainer
adjusts both chunked cross-entropy and the item count used for normalization.
If the installed library signatures differ from the expected ones, validation
fails rather than silently using a different denominator.

The constant weight must be greater than 0 and at most 1. Set
`[dataset].masked_loss_weight` to persist it, or use `--masked-loss-weight None`
to return to the ordinary mask for one run.

### Weight schedules

Set a different end value between 0 and 1 to change the weight linearly,
once per optimizer step. The fraction of the run used for the change must
be greater than 0 and at most 1. It defaults to the entire run. The starting
weight may be zero when an end value is set.

```sh
# 1 → 0 linearly over the first 50% of steps, then 0 for the rest.
trlx sft --model MODEL --dataset DATA --assistant-only-loss \
  --masked-loss-weight 1 --masked-loss-weight-end-value 0 --masked-loss-weight-end-decay 0.5

# Reverse decay: 0 → 0.2 linearly over the first 50% of steps, then 0.2 for the rest.
trlx sft --model MODEL --dataset DATA --assistant-only-loss \
  --masked-loss-weight 0 --masked-loss-weight-end-value 0.2 --masked-loss-weight-end-decay 0.5
```

Each evaluation uses the weight at that step. During a transition,
`eval_loss`, token accuracy, and entropy reflect changes in both the model
and the objective. Compare measurements at the same `mask_weight` or use
a [fixed benchmark](#quality-checks).

### Reasoning supervision

For SFT, store reasoning separately from the final assistant response.
Save both records in `reasoning.jsonl` so the default split has a training
row and an evaluation row. Use a model with native reasoning support.

```jsonl
{"messages":[{"role":"user","content":"How many minutes are in 2 hours?"},{"role":"assistant","content":"120"}],"reasoning":"Two hours at 60 minutes per hour gives 2 × 60 = 120."}
{"messages":[{"role":"user","content":"How many minutes are in 3 hours?"},{"role":"assistant","content":"180"}],"reasoning":"Three hours at 60 minutes per hour gives 3 × 60 = 180."}
```

```sh
# Reasoning and answer, excluding user and system tokens.
trlx sft --model MODEL --dataset reasoning.jsonl --include-reasoning --assistant-only-loss

# Reasoning and its native delimiters only.
trlx sft --model MODEL --dataset reasoning.jsonl --reasoning-only-loss
```

`--include-reasoning` places the reasoning in the assistant's native field.
It does not select a mask. `--reasoning-only-loss` implies inclusion and
masks the user and system text, final answer, and answer termination tokens
in training, evaluation, and replay. Token accuracy then measures reasoning
and its delimiters. A positive masked-token weight would bring the excluded
tokens, including the answer, back into the objective.

- **SFT:** Each training, evaluation, and replay row needs nonempty reasoning.
  Conflicting native reasoning is an error. For an oversized row, the template
  structure and reasoning take priority, then the answer, then user and system
  prefixes. Excess reasoning is cut at the end without a truncation notice.
  Reasoning-only fitting omits masked answer content. An empty answer is valid
  if the template supports it.
- **Conversational KTO:** With `--include-reasoning`, provide a `reasoning`
  column and one assistant message in `completion`. A nonempty value must
  appear exactly once in the rendered conversation. Empty or null values
  leave the row unchanged. KTO does not use SFT's length-fitting procedure.
  Plain-text KTO does not accept reasoning inclusion.

The source dataset remains unchanged. The corresponding TOML fields are
`[dataset].include_reasoning`, `[dataset].reasoning_only_loss`, and
`[dataset].response_template`. Use `--no-include-reasoning` and
`--no-reasoning-only-loss` to override configured settings. Disabling inclusion
while requiring reasoning-only loss is an error.

### Response templates

The chat encoder renders a conversation. A response template identifies
fields within the assistant's turn. Resolution order is `--response-template FILE`,
the tokenizer's response metadata, then TRL's schema for a recognized chat
template. For a model whose actual delimiters match this example:

```json
{
  "defaults": {"role": "assistant"},
  "start_anchor": "<|im_start|>assistant\n",
  "fields": {
    "reasoning": {"open": "<think>", "close": "</think>", "content": "text"},
    "content": {"close": "<|im_end|>", "content": "text"}
  }
}
```

Use the model's field name and boundaries. The file requires reasoning
inclusion. Relative paths start at the configuration directory. The run
keeps a copy for resume; checkpoints and merged models do not. Supply the
template again for a new run. `--response-template None` clears a configured
path.

For tokenizers without character offsets, `trlx` derives offsets from token IDs
and rejects a row if they do not reproduce the rendered text. Reasoning-only
loss requires unambiguous opening and closing boundaries. A token crossing
a boundary or a mask that removes a required target fails validation.
For example, Qwen4 MoE's native assistant mask excludes the opening
`<think>` required by reasoning-only loss.

### SFT replay

Specialization can change responses to prompts outside the training set.
Generate examples of the behavior to retain from the starting model, then
mix them into training.

`replay-build` reads `prompt` or `messages` rows and writes a `messages`
dataset. `--max-tokens` limits the completion. The replay and primary datasets
must have the same columns. For `DATA` below, use conversations such as
[`chat.jsonl`](#conversational-sft), not the quick start’s `text` rows.

```sh
trlx replay-build --model MODEL --prompts prompts.jsonl --out replay.jsonl --max-tokens 256
trlx sft --model MODEL --dataset DATA \
  --replay-dataset replay.jsonl --replay-fraction 0.2 --replay-kl-coef 0
```

For remote generation, add `--endpoint ENDPOINT` and specify the served model,
timeout, retries, and concurrency:

```sh
trlx replay-build --model MODEL --endpoint ENDPOINT \
  --prompts prompts.jsonl --out replay.jsonl --max-tokens 256 \
  --timeout 120 --retries 2 --concurrency 4 --api-key API_KEY
```

`--replay-fraction 0.2` targets one replay example in five **after mixing**.
The fraction must be strictly between 0 and 1. Rows come from the beginning
of the replay file and never enter evaluation. Excluding overlength rows
after mixing can change the final proportion.

Set `dataset`, `fraction`, and `kl_coef` under `[methods.sft.replay]` to reuse
the settings. With `--replay-kl-coef 0`, replay adds only the ordinary SFT
loss on recorded examples. A positive coefficient adds the forward KL
divergence from the original model to the training model over the full
vocabulary at each replay assistant position.
The trainer selects those positions before converting logits to float32.
It normalizes the penalty per trained token in the optimizer step and reports
`replay_kl` per replay token.

LoRA uses the same model with adapters disabled as the reference. A full
fine-tune requires a second frozen, unsharded copy on **each** rank, even
if the training model is sharded.

### Compatibility

| Feature | Required settings and exclusions |
|---|---|
| SFT reasoning inclusion | Requires dataset preparation. Excludes synthetic CPT evaluation. The template and at least one reasoning token must fit. |
| Reasoning-only loss | SFT only. Any other mask or packing must preserve all selected targets. |
| Weighted supervision | SFT with `chunked_nll`. Excludes training and evaluation packing, padding-free execution, context or sequence parallelism, and positive replay KL. |
| Replay without KL | SFT. Adds no loss restrictions. |
| Positive replay KL | Omit `loss_type`; the trainer selects `nll` to obtain logits. Disable `use_liger_kernel`, `packing`, and `padding_free`. |

The packing settings correspond to `--packing`, `--eval-packing`, and
`--padding-free`. For Qwen4 MoE (`qwen4_moe`), neither packing nor
padding-free execution isolates conversations on the documented training
path. Restarting position IDs alone lets later rows see earlier rows.

## Dataset engineering

The file extension selects JSONL, JSON array, CSV, or Parquet. CSV cells are
strings. Use JSONL or Parquet for nested messages. Training also accepts Hub
datasets as `org/name:split`. The split may be omitted for a single-split
repository. A multi-split repository requires an explicit selection.

### Conversion and inspection

```sh
dataset convert data.json --out data.jsonl
dataset convert prompts.jsonl --to messages --out chat.jsonl
dataset convert chat.jsonl --to prompt-completion --out completions.jsonl
dataset stats data.jsonl
dataset stats pairs.jsonl --columns chosen,rejected --model MODEL
```

The first conversion changes only the file format. `--to` changes the record
structure. Plain `stats` estimates token counts using 3.5 characters per
token. With `--model` it loads weights for exact token counts and response
log-probabilities. See [Scoring text](#scoring-text).

### Field and row operations

```sh
dataset sample data.jsonl --n 20 --seed 42 --out sample.jsonl
dataset sample data.jsonl --n 10 --head --out preview.jsonl
dataset fields data.jsonl --add 'length=len(text)' --out sized.jsonl
dataset filter sized.jsonl --where 'length <= 4000' --out short.jsonl
dataset fields data.jsonl --remove unused --rename answer=completion --out edited.jsonl
dataset fields pairs.jsonl --swap chosen=rejected --out swapped.jsonl
```

Expressions accept column names, `row["column-name"]`, `len`, `str`, `int`,
and `float`. Field operations run in the order add, remove, rename, swap.
All filter conditions must pass. Length limits count characters or list
items, not tokens. `--exclude FILE --key COLUMN` removes every row whose key
occurs in another file.

### Mixing and splitting

```sh
dataset mix a.jsonl b.jsonl --fractions 1,0.25 --seed 42 --out mixed.jsonl
dataset shuffle mixed.jsonl --seed 42 --out shuffled.jsonl
dataset split shuffled.jsonl --fraction 0.9 --out train.jsonl --rest eval.jsonl
```

The mix takes all of A and one quarter of B. Fractions refer to each input,
not its share of the result. The selected rows are concatenated. Shuffle
to interleave them. `split` takes the first fraction or `--n` rows for
`--out` and writes the remainder to `--rest`.

When several responses share a prompt, split by prompt to prevent leakage:

```sh
dataset shuffle labeled.jsonl --key prompt --seed 42 --out grouped.jsonl
dataset split grouped.jsonl --key prompt --fraction 0.9 --out train.jsonl --rest eval.jsonl
```

`shuffle --key` reorders groups but preserves row order inside each group.
`split --key` keeps equal keys on the same side even when this exceeds the
requested count.

### Corpus preparation

```sh
dataset cpt source.txt --max-tokens 1024 --out chunks.jsonl
dataset cpt source.txt --max-tokens 1024 --tokenizer MODEL --out exact.jsonl
```

`cpt` keeps paragraphs together where possible. The first command estimates
length from character count. The second uses the specified tokenizer to
enforce the limit, including special tokens. Use exact counts when the
character estimate is unreliable.

To compare a model's continuation with the original author's, cut consecutive
prompts and completions from the source and sample the model on those prompts:

```sh
dataset continuations source.txt --prompt-tokens 256 --completion-tokens 512 --out human.jsonl
dataset fields human.jsonl --remove completion --out prompts.jsonl
```

`continuations` preserves the separator between prompt and continuation.
No text appears in two rows. The command uses character estimates, reports
unused text at the end, and respects file boundaries. It cannot detect the
boundary between works concatenated in the same file.

`dataset cut samples.jsonl --max-tokens 512 --out cut.jsonl` applies the
[same cut rule](#raw-text-sampling) to an existing column (`completion` by
default). It preserves other fields and row count. It does **not** set
the KTO `ended` field.

### Question and answer generation

`dataset chat` generates questions from each source chunk and answers them
using that chunk. The question and answer passes can use different models.

```sh
dataset chat source.txt --out chat.jsonl \
  --questions-endpoint ENDPOINT --questions-model MODEL \
  --n 3 --max-tokens 1024 --concurrency 4 --timeout 120 --retries 2 \
  --api-key API_KEY
```

Here `--max-tokens` limits the source chunk, not the generated answer. Supply
both `--answers-endpoint` and `--answers-model` for a separate answer model.
Exact duplicate questions are removed across the run before answer requests.
The comparison ignores list markers and surrounding whitespace but preserves
case, internal whitespace, and punctuation.

To reserve one of ten questions per chunk for evaluation, use `--n 10`,
`--eval-n 1`, `--out training.jsonl`, and `--eval-out eval.jsonl`. The last
retained question in each chunk goes to evaluation. Skipped answers do not
cause reassignment. For evaluation on unseen sources, split the documents
before question generation instead.

Output contains `messages` and separate `reasoning`. Configure the server's
reasoning parser. `--exclude-reasoning` omits that column without disabling
reasoning. `--strip-reasoning-tags` removes a complete leading inline block.
An unclosed block is an error.

### Preference pairs

```sh
dataset pairs chosen.jsonl rejected.jsonl --strict --out pairs.jsonl
dataset pairs messages.jsonl --out completions.jsonl
```

Each input conversation must end with an assistant turn. With two files,
`pairs` aligns by user-turn content, ignoring system messages. Unmatched rows
are reported and dropped unless `--strict` makes them fatal. A single input
produces `prompt` and `completion` rather than preference pairs.

### Repairs and selection rules

```sh
dataset heal broken.jsonl --out repaired.jsonl
dataset clean samples.jsonl --rule quote-char --rule whitespace --out cleaned.jsonl
```

`heal` repairs JSON and JSONL syntax, reports each repair, and may drop a
truncated final JSONL record. It can write a result and still exit nonzero
for unresolved errors. Check the exit status before using the result.

`clean` edits one column without dropping rows or lines. The default column
is `completion`. Use `--column` to select another. The beginning and end of
a sample can be cuts through a longer passage, so the repairs do not assume
they are line boundaries.

The following scripts run from the source checkout:

| Script | Selection |
|---|---|
| `scripts/select_cleanup_rows.py` | Rows changed by just one cleanup rule |
| `scripts/rule_gate.py` | Rows that pass reward rules and an optional `--reject` pattern |
| `scripts/balance_forms.py` | Prompts chosen to control the frequency of named forms in reference text |
| `scripts/match_pairs.py` | A sample per prompt matching the reference on specified forms and, with `--start`, the kind of first character |
| `scripts/flaw_pairs.py` | A flawed sample and a clean sample from the same model and prompt |

For example, select up to 128 pairs per flaw from a file containing multiple
samples of each prompt. Here every sample was cut before its natural end,
so `ended=False` is appropriate for both rows.

```sh
# Pairs of a flawed and a clean sample: 128 per flaw, clean rows must also pass a rule.
python scripts/flaw_pairs.py samples.jsonl --key prompt --per-flaw 128 --seed 1 \
  --flaw 'double-hyphen=(?<!-)--(?!-)' --flaw 'brackets=\[[^\]\n]*\]' \
  --reward ./rewards.py:markup --out selected.jsonl
dataset fields selected.jsonl --add 'ended=False' --remove flaw --out pairs.jsonl
dataset shuffle pairs.jsonl --key prompt --seed 1 --out train.jsonl
```

Inspect both sides of the pairs. A difference in punctuation, length, or
termination that consistently predicts the label can become the training signal.

## Sampling and scoring

### Batch generation

`dataset sample` selects existing rows. `dataset responses` generates answers.
Each input row must have a nonempty string `prompt`. This requests four chat
responses per row:

```sh
dataset responses prompts.jsonl --out responses.jsonl --endpoint ENDPOINT \
  --n 4 --max-tokens 2048 --context-file context.json
```

Omit `--context-file` for a single user turn. Otherwise the
[context messages](#conversation-contexts) precede every user message.
The command sends one request per reply to `/chat/completions` without naming
a model. The endpoint selects the model. Reasoning and answer share the
token budget.

Each output row contains `prompt`, `completion`, `reasoning` (empty string if
absent), and `finish_reason` (null if absent). Other input columns and context
are not copied. The final file groups replies in prompt order. A blank answer
is rejected. Dropped requests produce no row; losing every request fails
the command without publishing a dataset.

While requests run, `responses.jsonl.partial.jsonl` receives completed replies
in completion order. It survives interruption or failure but is removed on
successful publication. Preserve the file before using `--force` to replace it.
It contains completed work, not a queue of requests to resume.

### Scoring text

`dataset stats pairs.jsonl --columns chosen,rejected --model MODEL` measures
how likely both classes are under the starting model. Low per-token
log-probability identifies surprising text. It does not distinguish a factual
error from an unusual but correct answer. Inspect examples from both ends of
the distribution.

For an objectively identifiable property, such as an unwanted URL, test
a rule on saved responses before using it in training. In KTO, a negative
score rejects an example before judging. In GRPO and RLOO, the score
contributes to the combined reward.

### Repeated judgments

`dataset judge` applies a Yes/No question to a text column. Put `{text}` in
the prompt file where the completion belongs. The default column is
`completion`; use `--column` for another. To rejudge existing KTO examples
without resampling:

```sh
dataset filter kto-labelled.jsonl --where 'label == True' --out candidates.jsonl
dataset judge candidates.jsonl --out judged.jsonl --name strict \
  --prompt strict.prompt --endpoint ENDPOINT --n 8 --max-tokens 2048
dataset filter judged.jsonl --where 'strict_yes == 1' --out best.jsonl
```

This retains previously accepted rows that receive eight Yes votes under a
second rubric. The judge itself does not filter by verdict. It adds five
columns named from `--name`:

| Column | Contents |
|---|---|
| `strict` | Yes, No, or Split |
| `strict_yes` | Fraction of votes that were Yes |
| `strict_votes`, `strict_reply`, `strict_reasoning` | Individual verdicts, replies, and reasoning in request order |

A split measures disagreement across calls, not defect severity. Existing
column names cannot be overwritten. A dropped judge request omits that row
and increments the drop count. The running tally shows unanimous and split
verdicts. Completed rows remain in `judged.jsonl.partial.jsonl` if interrupted.

## KTO data generation

`trlx kto` can sample the model, assign labels, split by prompt, and train in
one invocation. Samples are generated **once**, before training. Serve the
intended checkpoint at the sampling endpoint; the command does not check its
weights. `trlx check kto` validates settings without sampling.

### Raw text sampling

For unformatted text, send each string `prompt` to `/completions`. This
example uses two penalties from the repository's `rewards.py` and a judge:

```sh
trlx kto --model MODEL --prompt-file prompts.jsonl --eval-fraction 0.1 --max-length 2048 \
  --per-device-train-batch-size 2 \
  --sample-endpoint http://HOST:8000/v1 \
  --n-samples-per-prompt 8 --sample-min-tokens 512 --sample-max-tokens 1024 \
  --sample-concurrency 32 --sample-timeout 120 --sample-retries 2 \
  --judge --judge-endpoint http://JUDGE_HOST:8000/v1 \
  --judge-prompt judge.prompt --judge-max-tokens 2048 \
  --judge-concurrency 4 --judge-timeout 120 --judge-retries 2 \
  --reward ./rewards.py:tags --reward ./rewards.py:urls
```

`--sample-min-tokens` has two roles. It sets the minimum accepted length for
nonblank samples and the upper bound for the subsequent cut, estimated at
3.5 characters per token. Short nonblank responses are retried. Blank
responses are undesirable. The generation limit must exceed the minimum.

The cut favors a sentence end in the last 20% of the window, preferably
outside a quotation that closes later. Otherwise it uses a word boundary.
Matching lengths reduces the chance that length alone predicts the label.
Allow space in `--max-length` for both prompt and cut completion. The
assessment reports actual truncation after labeling.

### Chat sampling

```sh
trlx kto --model MODEL --prompt-file prompts.jsonl --eval-fraction 0.1 \
  --sample-chat --context-file context.json --sample-endpoint ENDPOINT \
  --n-samples-per-prompt 4 --sample-max-tokens 2048 \
  --sample-concurrency 4 --sample-timeout 120 --sample-retries 2 \
  --judge --judge-endpoint JUDGE_ENDPOINT --judge-prompt judge.prompt \
  --judge-max-tokens 256 --judge-concurrency 4 --judge-timeout 120 --judge-retries 2 \
  --per-device-train-batch-size 2
```

`--sample-chat` sends the prompt as a user message to `/chat/completions`.
The optional context precedes the prompt but is excluded from both the
training data and judge requests. Answers are not cut. Blank answers are
rejected and `--sample-min-tokens` is invalid. Rules and judges read the
answer only. Training rows contain message lists and a separate `reasoning`
field. See [Reasoning supervision](#reasoning-supervision).

In both modes, `--sample-model`, `--sample-temperature`, `--sample-top-p`,
and `--judge-model` are sent only when specified.

### Completion boundaries

A token in the concatenated prompt and completion may cross the boundary,
especially after a space or inside a word. For plain-text KTO, `trlx`
tokenizes the two strings separately and joins their IDs. This applies to
supplied datasets too. TRL may log a tokenization mismatch before the
trainer replaces the completion tokens.

| Ending | What the trainer does |
|---|---|
| Cut plain-text completion, `ended=false` | Removes the end-of-text token appended by TRL |
| Unfinished assistant turn, `ended=false` | Trains through the last answer token without the assistant turn terminator |
| `ended=true`, null, or no `ended` column | Keeps the normal ending |

For raw samples, `ended` is true for blanks and for uncut responses reported
as stopped. For chat samples it follows `finish_reason = "stop"`. If the
processor cannot render a required unfinished turn, training stops.

### Labels and class weights

1. Any negative rule score marks the completion undesirable and bypasses
   the judge. KTO rules reject weights, reward-model paths, `fluency`, and
   `empty_completion`.
2. With `--judge`, write a prompt containing `{text}` and request Yes or No.
   The first standalone verdict counts. Use `--n-judges-per-sample N` to
   require unanimity. A split verdict leaves the label null and the example
   enters neither split. A dropped judge request omits the completion.
   `--judge-pause` lets you swap models on a shared server before judging.
3. Without a judge, supply at least one rule. Nonblank completions that
   pass all rules are desirable. Use `--no-judge` to disable a configured
   judge for one run.
4. Evaluation takes the last fraction of prompts, rounded up, or a random
   selection with `--shuffle-eval-data`. Completions of the same prompt stay
   together. The rows on each side are then shuffled.
5. If neither `--desirable-weight` nor `--undesirable-weight` is set, the
   minority weight is the majority count divided by the minority count on
   the training side. Both classes must be present.

### Generated files and reuse

Generated KTO allocates the run directory before sampling. At review, press
Enter to train or `q` to keep the data without training.

| Run file | Contents |
|---|---|
| `kto-samples.jsonl` | Accepted responses before cutting or labeling |
| `kto-labelled.jsonl` | Text, endings, labels, rule hits, and judge evidence |
| `kto-labelled.txt` | Readable decisions, flagged spans, and judge replies as they arrive |
| `kto-train.jsonl`, `kto-eval.jsonl` | The two labeled datasets |
| `resume-run.txt` | Command to train on those files with the derived weights |

`kto-labelled.txt` grows as decisions arrive. With multiple judgments, the
labeled JSONL records include `judge_votes`, `judge_yes`, and lists of
`judge_reply` and `judge_reasoning`. Interrupted stages retain completed work
in `kto-samples.jsonl.partial.jsonl` or `kto-labelled.jsonl.partial.jsonl` in
completion order.

To change the labeling criterion without resampling, supply
`--samples-file RUN_DIR/kto-samples.jsonl` or its partial file. Omit the
prompt file, sampling endpoint, request settings, and context. Each row needs
string fields `prompt` and `completion`, and a string or null `finish_reason`.

- **Raw text:** Keep `--sample-min-tokens`. A nonblank response shorter than
  the minimum stops the run.
- **Chat:** Keep `--sample-chat` and supply a string `reasoning` field, which
  can be empty. The answer cannot be blank. No minimum length applies.

The command in `resume-run.txt` starts a **new run** on the saved training
and evaluation files with the derived weights. [Checkpoint resume](#resuming-training) continues the original run
without regenerating data. The corresponding TOML blocks are
`[methods.kto.sampling]`, `[methods.kto.rewards]`, and `[methods.kto.judge]`.

In the [Granite experiments](KTO-PIPELINE.md), unanimous approval at eight
verdicts per response fell from 70.8% to 0.5% of judged samples when the
sampling temperature changed from 1.0 to 1.3. Inspect the class distribution
at the sampling settings you intend to use.

## Reinforcement learning

### Generation server

GRPO and RLOO sample from the current policy. The trainer synchronizes weights
after each optimizer step. Install vLLM separately and start the TRL server in
another terminal using the same model:

```sh
trl vllm-serve --model MODEL
```

Use `CUDA_VISIBLE_DEVICES` to give the trainer and server disjoint GPU sets.
A standard chat or completions endpoint lacks the per-step weight transfer.

### Rewards and advantages

For each prompt the policy generates `num_generations` responses. Reward
functions score them and the trainer combines the weighted scores. With
default group normalization, GRPO subtracts the group's mean and scales by
its standard deviation. RLOO subtracts the mean of the other responses.
Neither requires a separate value network. A nonzero `beta` adds a KL
penalty toward the starting model.

A reward that assigns every response to a prompt the same score gives no
preference signal for that group. Check `reward_std` alongside `reward`,
`kl`, `completions/mean_length`, and each `rewards/<name>` series. A rising
score with shrinking answers can indicate a shortcut in the reward.

### Built-in rewards

| Reward | What it measures | Configuration |
|---|---|---|
| `reference_match` | Normalized answer against a reference column | `--reward-match COL --reward-mode equals`; also `contains` or `fuzzy` (only fuzzy requires `--reward-threshold T`) |
| `regex` | Pattern match or captured value against a column | `--reward-regex PATTERN`; optional `--reward-group N` and `--reward-column COL` together |
| `phrases` | Required and forbidden phrases | `--reward-phrases` with repeatable `--reward-required TEXT` or `--reward-forbidden TEXT` |
| `json_valid` | Parseable JSON and optional required keys | `--reward-json` with repeatable `--reward-key KEY` |
| `length_window` | Target interval with linear falloff outside it | `--reward-length LOW HIGH --reward-unit words`; `tokens` also needs `--reward-tokenizer PATH` |
| `llm_judge` | Numeric judgment from a remote model | `--reward-judge RUBRIC_FILE` with the judge endpoint settings |
| `fluency` | Pass/fail test from a frozen local chat model | `--reward-fluency MODEL`; configure dtype, batch size, and a prompt file containing `{text}` |
| `empty_completion` | Tie a blank answer with the worst scorable nonblank answer in its group | `--reward empty_completion` |

- **Numeric judge:** `--reward-judge RUBRIC_FILE` uses the file as the system
  message. Supply `--reward-judge-url`, `--reward-judge-model`,
  `--reward-judge-timeout`, `--reward-judge-retries`, and
  `--reward-judge-concurrency`. Optional settings include
  `--reward-judge-api-key` and `--reward-judge-max-tokens`.
  The first number in the reply is the score, without clamping. A missing
  number triggers retries. Exhaustion leaves the completion unscored.
- **Fluency:** Each worker loads a frozen local scorer. A first-token
  preference for Yes over No yields 0, otherwise −1. Blanks are unscored.
- **Empty completions:** Apply once, after the other scores, without a weight.
  If no nonblank response can be scored, blanks receive 0. Incompatible with
  nonzero `beta` in RLOO or `multi_objective_aggregation = "normalize_then_sum"`
  in GRPO.

### Reward configuration

Each modifier applies to the nearest preceding reward declaration. A CLI
reward list replaces the configured list. `--reward-weight` defaults to 1;
a negative value turns a match into a penalty. The trainer derives
`reward_weights` from `[rewards].funcs`. Do not set it separately.

```toml
[methods.grpo.rewards]
funcs = [{name = "reference_match", args = {column = "answer", mode = "equals"}, weight = 1.0}]
```

Use `--reward` with a trained reward-model checkpoint, a function from
`trl.rewards`, or a Python function in the form `module:function` or
`path.py:function`. For example, `--reward ./rewards.py:urls` uses the
repository's URL penalty. TRL factories that take arguments require TOML.

For a structural JSON objective, run either command:

```sh
trlx grpo --model MODEL --dataset prompts.jsonl --vllm-server-base-url http://localhost:8000 \
  --reward-json --reward-key answer
trlx rloo --model MODEL --dataset prompts.jsonl --vllm-server-base-url http://localhost:8000 \
  --reward-json --reward-key answer
```

These rewards check for the key, not the correctness of its value. Use
`--log-completions` to inspect prompts, responses, individual scores, total
reward, advantage, and text flagged by reward functions. Limit the display
with `--num-completions-to-print N`.

## Memory and distributed training

### Precision and trainable parameters

`trlx init` selects BF16 when all visible GPUs support it natively, otherwise
FP32. It enables gradient checkpointing and LoRA with rank 8, alpha 16,
dropout 0.05, and `all-linear` targets. Increasing the rank adds trainable
parameters. Full fine-tuning also needs gradients and optimizer state for
the base weights.

```sh
trlx sft --model MODEL --dataset DATA --lora-r 16 --lora-alpha 32
trlx sft --model MODEL --dataset DATA --no-lora
```

Inspect the resolved targets in `preflight.json`. On Qwen4 MoE, `all-linear`
includes the vision tower but misses routed experts stored as parameter tensors.
Text-only full fine-tuning of a multimodal model under DDP can leave vision
parameters without gradients and require `--ddp-find-unused-parameters`.

### Batch size and memory

The nominal number of examples per full optimizer step is:

```text
per_device_train_batch_size × gradient_accumulation_steps × training workers
```

The generated settings use one example per worker and eight accumulation
steps. Two DDP workers process 16 examples per full update. One worker
spanning two GPUs processes eight.

| Memory consumer | What changes it |
|---|---|
| Model weights | Checkpoint architecture, loaded dtype, and parameter placement |
| Gradients and optimizer state | Trainable parameters and sharding |
| Activations and temporary tensors | Sequence length, padding, microbatch size, and checkpointing |
| Output projection and loss | Vocabulary size, number of token positions, and whether the loss needs logits |
| Other models | Distillation teacher, replay reference, local reward scorers, and generation server placement |

Gradient checkpointing recomputes activations during backward to reduce peak
memory. **Preflight warns if `use_cache` is also enabled.** The default SFT
loss, `chunked_nll`, computes cross-entropy from chunks of hidden states
without returning full logits. [Replay KL](#sft-replay) needs those logits.

### GPU selection and placement

GPU indices refer to the devices visible to the command. Training uses all
visible GPUs by default. The following are alternative launches:

```sh
trlx sft --model MODEL --dataset DATA --gpus 0
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy ddp
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy fsdp
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy model-parallel
```

| Strategy | Placement | Memory constraint |
|---|---|---|
| `auto` | Data parallel when a replica fits with headroom; sharded otherwise | Estimates training state, including any unsharded replay reference, against the smallest selected GPU |
| `ddp` | One replica per GPU | Each GPU must hold its own replica |
| `fsdp` | Sharded training state, one worker per GPU | Each worker still gathers layer weights during computation |
| `model-parallel` | One worker across GPUs, SFT only | Each assigned group of modules must fit its GPU |

Explicit distributed strategies require multiple GPUs. For one GPU, retain
`auto`. Forcing sharding does not override a failed capacity check. Estimates
exclude some runtime allocations, so passing the check does not guarantee
that the longest batch will fit.

`model-parallel` is explicit only. The device map assigns whole units in
module order and keeps tied weights together. Startup reports bytes per GPU.
The default chunked loss runs on the device holding the output projection.

### CPU parameter placement

`--cpu-params` keeps the tensors named in the model class's
`_no_placement_params` in system memory during training and `check`. Each worker
holds its own copy. Other weights must fit the worker's GPU. With multiple
GPUs, `auto` selects DDP. This mode requires LoRA and a model that declares
eligible parameters. It excludes FSDP and model parallelism.

For Qwen4-35B-A3B with Transformers 5.27.0, the checkpoint's tokenizer code,
and conversations with separate reasoning:

```sh
trlx sft --model MODEL --dataset DATA --gpus 0,1 --trust-remote-code --cpu-params \
  --include-reasoning --response-template qwen4-response.json
```

PyTorch DDP rejects registered parameters on both CPU and GPU, even if the
CPU parameter is frozen. The worker holds the table as a plain tensor outside
its state dictionary. Only the adapter is saved. Merging reloads the complete
base, including the table. See the [Qwen4 case study](#qwen4-moe-memory-use-during-the-forward-pass).

### Allocation failures

Check the rank, device, and operation in `log.txt`. If the weights cannot load,
a smaller batch will not help. For a forward-pass failure, compare the largest
gathered layer, sequence lengths, and measured padding overhead. Allocator
counters taken after an exception can differ from the original allocation
failure figures. The report distinguishes them.

For a [two-GPU example](#training-under-a-memory-limit), compare placement
strategies at the same effective batch size.

### GPU recovery

If a failed run has exited and a GPU still reports high utilization with no
compute processes, `recover-gpu` can create and release a temporary CUDA
context to restore idle operation. It requires an NVIDIA driver and an
Ampere-or-newer GPU. It does not reset hardware or stop other processes.

List the GPUs, identify the device by its `nvidia-smi` number, then check again:

```sh
recover-gpu
timeout --signal=TERM --kill-after=5s 45s recover-gpu GPU
recover-gpu
```

## Experiment management

### Startup and preflight

| Stage | Evidence | Timing |
|---|---|---|
| Inspection and review | Effective settings, model metadata, tokenizer, and all selected training, evaluation, and replay rows | Before loading weights |
| Preflight | Loaded model, resolved LoRA targets, trainable parameters, prepared examples, and token masks | Before training, or separately with `trlx check` |
| [Verification](#checkpoint-verification) | Saved weights, adapter integrity, and chat template | After successful training or with `trlx verify` |

The review separates measured facts from projections and heuristics.
`assessment.json` retains the full scan. The terminal shows problems and
relevant settings. Findings do not change settings or select a checkpoint.
If rows will lose tokens, enter `v` to list them or `v N` to inspect the
prepared text with the cut marked. Press Enter to continue, or `q` to quit
and relaunch with different options. `--force` does not bypass review.

Ordinary review precedes run allocation or resume rewind. Downloads and
cache writes can occur earlier. Generated KTO data already exists at review;
synthetic evaluation rows do not. Standalone `check` does not prompt.
It uses one GPU and does not select a distributed strategy.

```sh
trlx check sft --model MODEL --dataset DATA
```

No matching adapter targets, no trainable parameters, or an incompatible
generation server stop training. Advisory warnings include response
truncation, a first example with no supervised tokens, a missing padding
token, and a padding token shared with EOS. For DPO and KTO, `[preflight].rows`
selects the initial sample for response scoring. A mean per-token log-probability
below `[preflight].offpolicy_logp_per_token` flags potentially off-policy examples.
`preflight.json` retains the prepared example, supervised text, and warnings.

### Run directories

New runs go under `runs/METHOD/YYYYMMDD-N--model--dataset/` by default.
`--output-dir` selects the parent. The number advances across all models and
datasets under that parent for the local date. `run_name` changes the display
label only.

| Artifact | Contents |
| --- | --- |
| `config.toml` | Resolved method, trainer settings, selected GPUs, and launch strategy. |
| `prompts/` | Copies of active prompt files referenced by the snapshot. |
| `metrics.jsonl` | Authoritative training/evaluation history and aggregate quality metrics. |
| `log.txt` | Complete operational and library diagnostics with source attribution. |
| `assessment.json` | Pre-run data inspection and tuning findings with evidence. |
| `preflight.json` | Model/data checks, resolved LoRA targets, warnings, and prepared-example details. |
| `quality.jsonl` | Individual quality-check results and partial failure evidence when enabled. |
| `synthetic-eval.jsonl` | Generated CPT summaries when enabled; retained for evaluation and resume. |
| `checkpoint-N/` | Trainer checkpoint at the recorded optimizer step. |
| `verify.json` | Artifact loading, adapter-integrity, and chat-template checks when verification runs. |

The supervisor resolves inputs once and starts the workers without a separate
`accelerate launch` command. Workers read the run snapshot. Rank zero records
metrics and preflight results. The snapshot preserves settings and prompt
contents; retain the referenced model, datasets, and software environment
to reproduce the experiment. [Generated KTO data](#generated-files-and-reuse)
has additional run files.

### Monitoring

```sh
trlx sft --model MODEL --dataset DATA --tui
trlx show RUN_DIR
trlx show RUN_DIR --tui
```

`--no-tui` selects line mode, which prints progress and measurements in tables suitable for piping.
`--tui` shows recent measurements, checkpoints, diagnostics, and validation
results. Press `q` to close the full-screen display without stopping training.
A display failure is logged and supervision continues.

| Method | Training | Evaluation |
|---|---|---|
| KTO | `rewards/margins` | `eval_rewards/margins` |
| GRPO, RLOO | `reward` | `eval_reward` |
| SFT, DPO, reward modeling, distillation | `train_loss` | `eval_loss` |

A training row retains the last measured evaluation result. Check `eval_step`
for its age. A blank field means no evaluation has been recorded yet.
`Change` compares successive measurements. `Baseline Δ` in line mode compares
with the first finite value. `(w)` marks warmup rates and `tok_acc` denotes
mean token accuracy. KTO includes entropy. Additional columns and their
expected intervals come from `[ranges]` or `[methods.METHOD.ranges]`.

### Metric reports

An intermediate report compares the latest two measurements; the final
report compares the initial and latest measurements. Training starts at its
first logged value, not the whole-run average. Evaluation starts at step zero.
Accuracy changes are in percentage points. The charts have independent
vertical scales. A non-finite value breaks the plotted line. Reports reuse
`metrics.jsonl` and require no additional evaluation.

<details>
<summary>SFT: loss and token accuracy at step 320 of 658</summary>

Evaluation loss fell by 0.008 since step 280 and by 0.138 since step zero.

```
Metrics — step 320/658
  Metric                     Previous            Latest              Change
  Training loss              2.92542 (step 280)  2.89273 (step 320)  -0.0326884 (-1.12%)
  Evaluation loss            2.91785 (step 280)  2.9102 (step 320)   -0.00765133 (-0.262%)
  Training token accuracy    41.86% (step 280)   41.95% (step 320)   +0.10 pp
  Evaluation token accuracy  41.94% (step 280)   42.03% (step 320)   +0.08 pp

Evaluation history
  eval   loss  Change  Baseline Δ  mean_token_accuracy  Baseline Δ
     0  3.048              +0.000               40.55%    +0.00 pp
    40  2.950  -0.098      -0.099               41.59%    +1.05 pp
    80  2.954  +0.004      -0.094               41.53%    +0.98 pp
   120  2.953  -0.001      -0.096               41.52%    +0.97 pp
   160  2.946  -0.007      -0.103               41.53%    +0.98 pp
   200  2.937  -0.009      -0.111               41.67%    +1.13 pp
   240  2.928  -0.009      -0.120               41.76%    +1.21 pp
   280  2.918  -0.010      -0.130               41.94%    +1.40 pp
   320  2.910  -0.008      -0.138               42.03%    +1.48 pp

                  TRAINING LOSS                                     EVALUATION LOSS
  3.077 |* *          *             *           |    3.048 |*                                      |
  3.056 |.*.*   *     .             .           |    3.037 | .                                     |
  3.035 |.*.. * .  *  .*       *    .*          |    3.025 | .                                     |
  3.013 |**** . ** .**..** **  .    ..          |    3.014 |  .                                    |
  2.992 | *** *****.***..***** **  *.. *     *  |    3.002 |  .                                    |
  2.971 | *** .**.*************** **.****** **  |    2.991 |   .                                   |
  2.950 | **.***.***.*******.***.*****..*.******|    2.979 |   .                                   |
  2.928 |   ********.*...**..**.*.******.******.|    2.968 |    .                                  |
  2.907 |   **.*.************..*******.**.****.*|    2.956 |    .   ..*...*..                      |
  2.886 |     * . * * .*    ***** ***.***** **.*|    2.945 |     *..         ..*..                 |
  2.865 |       *     *     . *     ** *.** * *.|    2.933 |                      ..*...*..        |
  2.843 |                   .        *  **  *  *|    2.922 |                               ..*..   |
  2.822 |                   *           *       |    2.910 |                                    ..*|
        +---------------------------------------+          +---------------------------------------+
         0                  160              320            0                  160              320
                                           Optimizer step
* recorded value; dots connect observations; independent Y scales.
```

</details>

<details>
<summary>KTO: chosen and rejected rewards at step 160 of 178</summary>

Between steps 140 and 160 the evaluation margin rose from 1.782 to 2.379.
The chosen reward fell from −0.828 to −0.991. The margin widened because
the rejected reward fell further.

```
Metrics — step 160/178
  Metric                      Previous             Latest                Change
  Training reward margin      1.41101 (step 140)   1.65533 (step 160)    +0.244318 (+17.3%)
  Evaluation reward margin    1.78232 (step 140)   2.37943 (step 160)    +0.597112 (+33.5%)
  Evaluation chosen reward    -0.82764 (step 140)  -0.990722 (step 160)  -0.163082 (-19.7%)
  Evaluation rejected reward  -2.60996 (step 140)  -3.37016 (step 160)   -0.760194 (-29.1%)
  Training chosen reward      -2.38788 (step 140)  -1.51706 (step 160)   +0.870814 (+36.5%)
  Training rejected reward    -3.79888 (step 140)  -3.17239 (step 160)   +0.626496 (+16.5%)
  KL                          0 (step 140)         0 (step 160)          +0
  loss                        0.571937 (step 140)  0.60045 (step 160)    +0.0285128 (+4.99%)
  eval_loss                   0.437214 (step 140)  0.43373 (step 160)    -0.00348377 (-0.797%)

Evaluation history
  eval  rewards/margins  Baseline Δ  rewards/chosen  Baseline Δ  rewards/rejected  Baseline Δ   loss  Change  Baseline Δ
     0            0.000      +0.000           0.000      +0.000             0.000      +0.000  0.542              +0.000
    20            0.374      +0.374          -1.184      -1.184            -1.558      -1.558  0.515  -0.027      -0.027
    40            2.086      +2.086          -3.783      -3.783            -5.869      -5.869  0.524  +0.009      -0.019
    60            1.241      +1.241          -1.223      -1.223            -2.465      -2.465  0.476  -0.048      -0.067
    80            1.775      +1.775          -1.327      -1.327            -3.102      -3.102  0.472  -0.004      -0.070
   100            2.056      +2.056          -1.369      -1.369            -3.426      -3.426  0.463  -0.009      -0.080
   120            1.948      +1.948          -1.202      -1.202            -3.150      -3.150  0.456  -0.007      -0.086
   140            1.782      +1.782          -0.828      -0.828            -2.610      -2.610  0.437  -0.019      -0.105
   160            2.379      +2.379          -0.991      -0.991            -3.370      -3.370  0.434  -0.003      -0.109

              TRAINING REWARD MARGIN                            EVALUATION REWARD MARGIN
  6.664 |                      *                |    2.379 |                                      *|
  5.809 |         *         *  . *              |    2.181 |          *                         .. |
  4.955 |         *         .  . .*             |    1.983 |         . .          ..*...*..   ..   |
  4.100 |         **        .  . ..       *     |    1.785 |         .  .      *..         ..*     |
  3.245 |        **.  *   * . *. .. **   *.  *  |    1.586 |        .   .    ..                    |
  2.391 |        * .***  *.*. *. ***** ****  ***|    1.388 |        .    . ..                      |
  1.536 |     **** ***********.***.*.***..****.*|    1.190 |       .      *                        |
  0.681 |   *****  *..** ..**.*  .***** ** ***.*|    0.991 |       .                               |
 -0.173 |*****..*  .**    * **   *            * |    0.793 |      .                                |
 -1.028 |     **   *.                         . |    0.595 |      .                                |
 -1.883 |           *                         . |    0.397 |    .*                                 |
 -2.738 |                                     . |    0.198 |  ..                                   |
 -3.592 |                                     * |    0.000 |*.                                     |
        +---------------------------------------+          +---------------------------------------+
         0                  80               160            0                  80               160
                                           Optimizer step
* recorded value; dots connect observations; independent Y scales.
```

</details>

### Live settings

Changing the evaluation interval requires step-based evaluation. The generated
default is epoch-based. Start the run with `--eval-strategy steps --eval-steps 200`,
for example, then issue either request from a second terminal:

```sh
trlx set RUN_DIR --eval-steps 100
trlx set RUN_DIR --eval-steps 50 --learning-rate 0.00002
```

The running job accepts or refuses the entire request across all ranks at the
end of a step. The command waits for the outcome. Changes do not pause training.
The terminal and `log.txt` report old and new values or the reason for refusal.

- **Evaluation:** Step-based intervals use absolute step numbers. A change to
  50 at step 120 makes step 150 the next multiple, subject to evaluation delay
  and the final step. Derived checkpoint intervals follow the change. With
  `load_best_model_at_end`, an explicit `save_steps` must remain a multiple
  of the evaluation interval.
- **Learning rate:** The new value replaces the scheduler's base rate. Warmup
  or decay still applies. Parameter groups must share a base rate and the
  scheduler must apply a multiplicative factor.

The last step refuses changes. The supervisor saves applied values to the
run's `config.toml`. A failed write does not stop training, but resume uses
the values on disk. The source `run.toml` never changes.

### Optimizer updates

```sh
trlx sft --model MODEL --dataset DATA --discard-grad-norm-above 2.0
```

In this example, a pre-clip `grad_norm` above 2.0, NaN, or infinity discards
the update. Weights and optimizer state stay unchanged. The step still
counts. The display marks the row `discarded` and `metrics.jsonl` records
`"discarded": true`.

The threshold applies to this invocation only. **Pass it again on resume.**
It cannot be combined with DeepSpeed. See the [Gemma 4 investigation](GEMMA4-GRADIENT-SPIKES.md)
for the distinction between rejecting and clipping a gradient.

### Cancellation and failures

The first Ctrl+C in the training terminal requests shutdown at a shared
worker boundary. Coordinated GPU work can take a minute or more to finish.
There is no automatic escalation for cancellation. A second Ctrl+C forces
termination of the run's process groups. Cancellation skips completion-only
tasks and verification and exits with status 130.

A fatal worker error stops the other workers and requests NCCL communicator
abort. Cleanup escalates to termination signals after 30 seconds. Diagnostics
preserve the original failure. Read the exception chain in `log.txt` before
investigating cleanup messages. [GPU recovery](#gpu-recovery) is manual.

## Evaluation and verification

| Measurement | Data | Interpretation |
|---|---|---|
| Ordinary evaluation | Held-out training rows or a separate file | Change in the training objective on examples excluded from updates |
| Synthetic evaluation | Summaries of the training material | Change in the likelihood of those summaries |
| Independent quality checks | Separate benchmark | Change in performance on a defined task |
| Checkpoint verification | Saved checkpoint and base | Loading and artifact integrity |

### Evaluation data

Fresh runs with ordinary evaluation enabled measure the starting model at
step zero, before any update. `trlx` manages `eval_on_start`. Resume retains
the original baseline.

```sh
# Reserve the last 20% of rows.
trlx sft --model MODEL --dataset DATA --eval-fraction 0.2

# Select the same number of rows randomly.
trlx sft --model MODEL --dataset DATA --eval-fraction 0.2 --shuffle-eval-data

# Use a fixed evaluation file.
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl
```

With `--dataset DATA`, the generated default holds out the last 10% of rows,
rounded up. Both partitions must remain nonempty. Random selection uses
`--data-seed` when supplied, otherwise `--seed`, and preserves relative order
within each partition. [Split by key](#mixing-and-splitting) before training
when related rows must remain together.

`--dataset-train` or `--dataset-eval` selects separate-file mode and conflicts
with explicit `--split`. To persist it, set `split = false` with
`dataset_train` and optionally `dataset_eval` in `[dataset]`. Remove `dataset`
and `eval_fraction`. Without separate or synthetic evaluation data, remove
`eval_*` settings too. For a single run, `--no-split --dataset DATA` handles
that removal.

`--exclude-truncated-rows` removes examples that preparation would truncate.
Exclusion happens after splitting and replay mixing, so it can change the
replay fraction but cannot move rows between sets. Removing all primary
training rows or all evaluation rows stops startup. `assessment.json`
records the excluded indices.

### Synthetic evaluation

For continued pretraining on SFT `text` rows, the loaded model can summarize
every retained primary row before the first update. All primary rows remain
available for training. Replay examples are excluded from summarization.

```sh
trlx sft --model MODEL --dataset train.jsonl --synthetic-dataset-eval --max-length 1024
```

This replaces the configured split. Explicit `--split`, `--eval-fraction`,
and `--dataset-eval` conflict with it. The positive `--max-length` value also
limits generated tokens per summary. Prompts must fit. Empty summaries,
unparsed reasoning tags, or exhausting the generation limit without EOS
stop the run. `check` validates settings without generating summaries.
Resume reuses `synthetic-eval.jsonl` and fails before rewind if it is missing.

To compare several runs against one set of summaries, generate a file once
using an endpoint:

```sh
dataset eval-build train.jsonl --out eval.jsonl --endpoint ENDPOINT --model MODEL --max-tokens 1024
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl
```

The first `MODEL` names the served model. The second identifies the training
checkpoint. The endpoint must return a complete summary with `finish_reason`
set to `stop`. These summaries derive from the training data. To test
generalization to other sources, [hold out documents](#continued-pretraining).

### Quality checks

```sh
trlx sft --model MODEL --dataset DATA --quality-checks \
  --quality-preset qa --quality-dataset HELDOUT
```

Checks run before training, at ordinary evaluation events, and at completion.
With ordinary evaluation disabled, the initial and final checks still run.
The ordinary step-zero evaluation does not duplicate the benchmark baseline.
`--no-quality-checks` disables the additional work for one run.

Training and `check` require an explicit `[assessment]` block. New configurations
include it. For older files, add missing keys rather than resetting the whole
configuration:

```toml
[assessment]
quality_checks = false
quality_preset = "None"
quality_dataset = "None"
quality_max_length = 2048
quality_max_new_tokens = 256
quality_batch_size = 1
```

Use a separate benchmark file or Hub dataset. A `prompt` can be text or a
list of text messages. Generative presets also accept `messages` instead.

| Preset | Evaluation rows | Reported evidence |
| --- | --- | --- |
| `language_modeling` | `text`, `messages`, or `prompt` + `completion` | Full-sequence loss and token-weighted perplexity |
| `qa` | `prompt` + `answer` string or `answers` list | Normalized exact match and whitespace-token F1 |
| `classification` | `prompt`, `labels` list, correct `label` | Accuracy, per-class counts/results, invalid/ambiguous answers |
| `multiple_choice` | `prompt`, `choices` mapping labels to text, correct `answer` label | Accuracy, per-class results, invalid/ambiguous answers |
| `json` | `prompt`; optional `required_fields` list and `reference` object | JSON validity, required fields, supplied reference-value correctness |
| `preference` | `chosen`, `rejected`; optional `prompt` | Reward-model ranking accuracy, ties, and margins; reward trainer only |
| `instruction_following`, `writing` | `prompt` | File-defined rubric ratings and rationale from a configured judge |

The judging presets require `[assessment.judge]` with `url`, `model`,
`api_key`, `timeout`, `retries`, and `max_tokens`, or the corresponding
`--quality-judge-*` flags. Specify the credential variable name or `"None"`
for an unauthenticated endpoint. A judge rating depends on the model and rubric.

All benchmark rows are assessed. Language modeling uses token-weighted loss
and windows overlapping by one token. Oversized generation and preference
inputs fail visibly rather than being silently truncated. Generation is greedy.
`--quality-max-length` sets the input or window limit, `--quality-max-new-tokens`
bounds the answer, and `--quality-batch-size` controls generation batches.
These presets evaluate text only.

QA uses normalized exact match and token F1. Classification requires a
complete permitted label. Multiple choice also accepts forms such as `(A)`
and `Answer: A`. JSON scoring rejects incomplete responses, duplicate keys,
and non-finite numbers. It compares supplied reference fields recursively
and permits extra top-level fields.

Read the `quality/` series in `metrics.jsonl` for aggregate results. In
`quality.jsonl`, inspect individual inputs, outputs, scores, and failures.
A scoring failure leaves the score unavailable rather than assigning zero.
Expected scorer failures do not change training control.

### Checkpoint verification

After successful training, a separate process verifies the final checkpoint
unless `--no-verify` was set. To inspect a saved checkpoint independently:

```sh
trlx verify CHECKPOINT --base BASE
```

For LoRA, the verifier compares the count and maximum magnitude of
`lora_B` tensors in `adapter_model.safetensors` with the loaded adapter.
Full checkpoints must load. The saved chat template must match the base.
These checks do not generate answers or compare reward scores. Older settings
`[verify].prompts`, `--verify-prompts`, and `verify --prompts` are no longer accepted.

The report is `verify.json` in the run directory, or in the checkpoint
directory for a standalone checkpoint. Standalone verification requires
`--force` to replace an existing report. Failure returns a nonzero exit status.

## Checkpoints and publication

### Checkpoint schedule

The generated configuration logs every optimizer update, evaluates and
saves at the end of each epoch, and retains two checkpoints. By default
saving follows evaluation. With evaluation disabled, only the final checkpoint
is saved. Explicit `--save-strategy` and `--save-steps` settings override
the corresponding defaults. `save_strategy = "no"` is rejected.

```sh
trlx sft --model MODEL --dataset DATA --eval-strategy steps --eval-steps 100
```

`checkpoint-N/` names the optimizer step. A LoRA checkpoint holds the
adapter, not the base. A full fine-tune saves the trained model.

### Resuming training

**Resuming an earlier checkpoint removes later checkpoints, metrics, and
quality rounds from that run without `--force`.** Preserve any later results
you need before continuing.

```sh
# Validate the resume inputs without rewinding the run.
trlx check sft --resume-from-checkpoint RUN_DIR/checkpoint-100

# Continue in the original run directory.
trlx sft --resume-from-checkpoint RUN_DIR/checkpoint-100
```

Explicit resume uses the run's `config.toml` and saved prompt copies, not
the current `run.toml`. Only the current snapshot schema is supported. CLI
overrides still apply. The method and effective training settings must match.
GPU selection, display controls, and assessment settings may change, but
switching between sharded and unsharded training is rejected.

A missing required prompt or synthetic evaluation file stops resume before
rewind. A quality baseline is reusable only when its data, tokenizer semantics,
scorer, prompts, and evaluation conditions match.

After validation, the global step in `trainer_state.json` determines the
rewind point. The selected checkpoint and measurements through its step
remain. Stale preflight, assessment, and verification reports are cleared.
Logs retain the earlier history and append a resume marker. Live line output
starts at the continuation; `show` and the TUI include retained history.

### Adapter merging

```sh
trlx merge --base MODEL --adapter RUN_DIR/checkpoint-100 --out merged-model
```

Use the actual base on which the adapter was trained. For a second-stage
adapter this may be an earlier merge. `trlx merge` selects the base class from
metadata, checks that the adapter loaded, and writes a standalone model.
Use `--trust-remote-code` or `--no-trust-remote-code` to override the library
default. Keep the run directory for resumption and diagnostics.

A small adapter update can round away on a 16-bit grid. Merging successive
adapters into 16-bit checkpoints repeats that rounding. The merge computes
the sum in float32. The saved dtype determines the precision retained for
the next stage.

| `--save-dtype` | Output | Use |
|---|---|---|
| `auto` (default) | The immediate base checkpoint's dtype | A single merge, or another float32 stage on a float32 base |
| `float32` | Float32 | Keep an intermediate result for subsequent merges |
| `bfloat16` | BF16 | Produce a 16-bit serving model from a float32 chain |

Float32 uses twice the storage per weight of a 16-bit model. Allow for
the larger base in GPU memory and the output on disk. For an SFT adapter followed
by KTO, use the selected checkpoint from each run:

```sh
trlx merge --base MODEL --adapter RUN_1/checkpoint-N --out merged-1 --save-dtype float32
trlx kto --model merged-1 --dtype bfloat16 --dataset labeled.jsonl --per-device-train-batch-size 2
trlx merge --base merged-1 --adapter RUN_2/checkpoint-N --out final --save-dtype bfloat16
```

The KTO run loads BF16 weights without changing the float32 file. Its
adapter is merged into `merged-1`, not the initial base. For another stage,
omit `--save-dtype bfloat16`: the default follows the immediate base. See
[Successive adapters](#successive-adapters) for a complete SFT and DPO example.

**`--force` replaces the entire output directory.** If it contains an input,
staging is mandatory. See [Output replacement and staging](#output-replacement-and-staging).

## Dataset authoring

### Browser interface

From the repository root:

```sh
python -m dataset.cli ui --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Host and port are required. The server process
determines which files the UI can access.

1. Enter a user prompt and optional system prompt. Configure at least two
   cards with their own endpoints, models, and optional API keys. Enable
   only the sampling overrides to send. Each card defaults to a 120-second
   timeout and two retries.
2. Select **Generate**. Compare the replies and edit reasoning and answers
   independently.
3. Select reasoning, answer, or both and choose **Add to dataset**. This
   captures the user prompt as it reads **when added**, including edits made
   since generation. Later edits do not change pending examples.
4. **Save dataset** appends unique examples to a server-side JSONL file.
   Relative paths start in the server's working directory. The parent must
   exist. A successful save clears submitted rows; failure retains them.

Prompts, edits, pending examples, endpoint settings, and API keys persist
in the browser's local storage for that origin. Serialize all saves to a
destination, including CLI saves.

### Conversation contexts

`dataset context` edits a UTF-8 JSON array of messages. The file itself is
the reusable conversation. No export step is necessary.

```sh
dataset context create context.json
dataset context add context.json --role user < research-question.txt
dataset context add context.json --role assistant --content-file analysis.txt
dataset context add context.json --role user --text "Check that against the manual."
dataset context tool context.json --name read_file --arg 'path=manual.md' --content-file manual.md
dataset context outline context.json
dataset context show context.json 3 --count 2
dataset context validate context.json
```

A tool exchange records a call and a supplied result. The command above
reads the result from `--content-file`. The tool name and `--arg` values
describe the message; they do not execute a tool or retrieve content.
Edits use staged replacement. Serialize changes to one context file.

Pass `--context-file PATH` to `dataset generate`, `dataset responses`, or
`trlx kto --sample-chat`. The context precedes the user prompt. It is not
part of the saved example.

### Stateless CLI

`generate` and `save` each read one JSON object from stdin and return JSON
on stdout. Diagnostics go to stderr. Neither requires a web server or retains
a pending collection.

```sh
python -m dataset.cli generate --context-file context.json <<'JSON'
{"endpoint":"http://localhost:8000/v1","model":"served-model","user":"Explain this.","system":"","sampling":{},"timeout":3600,"retries":0}
JSON
```

Replace the endpoint and model with your own. `system` is optional;
`endpoint`, `model`, `user`, `sampling`, `timeout`, and `retries` are required.
`"sampling":{}` sends no overrides. For authentication add
`"api_key":"API_KEY"` with the name of a credential variable. Supply context
by file only. Its messages go between the system and user messages.

Generation returns `answer` and `reasoning` without saving either. The caller
can issue independent requests concurrently. Select and edit responses before
saving:

```sh
python -m dataset.cli save <<'JSON'
{"path":"examples.jsonl","examples":[{"messages":[{"role":"user","content":"Explain this."},{"role":"assistant","content":"Edited answer"}],"reasoning":"Edited reasoning"}]}
JSON
```

Each saved example contains exactly one user message and one assistant
message, without the system prompt or context. Omit `reasoning` for answer-only
examples. For reasoning-only examples, keep the assistant message with empty
content. Store reasoning separately without adding delimiters.

`save` reports `added` and `duplicates`. Exact duplicate detection includes
the presence and text of reasoning. The parent directory must exist. Staged
publication preserves earlier bytes and requires no `--force` for appends.

### Agent-assisted authoring

The repository workflow uses the target model to generate its own reasoning
and answer, then checks proposed repairs against the original response.
In a full source checkout, direct the agent to `DATASET-AUTHORING.md`.
It reads `dataset-authoring.toml` for the endpoint, model, destination,
sequence limit, and tokenizer and scoring probes.

Agree on the topic, batch size, likelihood acceptance policy, context use,
and reviewer arrangement. Approval of the scenarios authorizes generation
and editing. Saving still requires approval of each completed row.

1. **Prepare sources.** For context-assisted generation, trace each supplied
   tool result to an actual retrieval or execution. Record its location.
   State the case for and against sufficiency and resolve it as `READY` or
   `NOT READY`. Proceed only when ready. Check that the rendered conversation,
   prompt, and generation reserve fit the context window. Reusable contexts
   have a `contexts/NAME.json` file and a `contexts/NAME.txt` description.
2. **Generate and edit.** Keep the original response. Correct factual errors,
   contradictions, grammar, drafting residue, and references to material
   absent from the saved example. Apply literal replacements once against
   the original. Preserve sound reasoning.
3. **Validate.** Count the full example with the training template. If the
   reasoning misses the point or the prompt asks too much, improve the context
   or narrow the prompt and regenerate. Otherwise fit an oversized example
   by shortening the end of the answer. Compare mean log-probabilities for
   reasoning and answer before and after editing. A fixed-context comparison
   isolates changes in answer wording. Apply the agreed acceptance threshold.
4. **Review.** An adversarial reviewer compares the original and edited
   reasoning. A `REVISE` ruling requires revision. After `ACCEPT`, present
   the completed row for approval.
5. **Save and verify.** Confirm that saved fields match the scored candidate
   byte for byte and that earlier rows are unchanged.

The scoring probes describe the training example only when the endpoint's
rendering matches the training template. See [Reasoning supervision](#reasoning-supervision).

<details>
<summary>Source extraction, scoring, and review scripts</summary>

Run these scripts from the source checkout. Source extraction requires the
optional dependencies:

```sh
python -m pip install '.[authoring]'
```

| Script | Step | Example |
| --- | --- | --- |
| `extract.py` | Structural excerpts from RFC HTML, HTML ids, definition entries, clauses minus subclauses, Markdown headings, and PDF pages | `python authoring/extract.py rfchtml rfc6960.html out.txt section-2.2 section-3.2` |
| `reuse.py` | Copy a hash-verified tool result out of an existing Context for reuse | `python authoring/reuse.py contexts/TOPIC.json 6 out.txt` |
| `ctxbuild.py` | Build a Context from a script, with provenance headers | imported by a build script; see its docstring |
| `render_check.py` | Mandatory rendering and budget check | `python authoring/render_check.py contexts/TOPIC.json prompt.txt` |
| `gen.py` | One generation with the saved settings | `python authoring/gen.py --prompt-file prompt.txt --context-file contexts/TOPIC.json --out-dir gen --label row1` |
| `count_score.py` | Token count and span log-probabilities | `python authoring/count_score.py prompt.txt reasoning.txt answer.txt --score` |
| `shift_report.py` | Likelihood shifts of a repaired row against the saved row, never absolutes | `python authoring/shift_report.py prompt.txt raw.reasoning.txt raw.answer.txt edited/reasoning.txt edited/answer.txt` |
| `span_report.py` | Validate waste labels, report waste tokens and the remaining reasoning against its budget, and write the removal edits | `python authoring/span_report.py prompt.txt gen/row1.out labels.json --edits-out edits.json` |
| `edit.py` | Exact literal edits with uniqueness checks and a diff; `derive` builds the edit list from an edited copy | `python authoring/edit.py gen/row1.out edits.json edited/` |
| `make_review_prompt.py` | Assemble the reviewer prompt | `python authoring/make_review_prompt.py gen/row1.out edited/ justifications.txt review.prompt --prompt-file prompt.txt` |
| `review.sh` | Run the tool-call reviewer and read its ruling | `authoring/review.sh review.prompt review1` |
| `save.py` | Save one validated row and verify earlier rows and the saved fields | `python authoring/save.py prompt.txt edited/reasoning.txt edited/answer.txt` |

</details>

## Tutorials

| Input | Procedure |
|---|---|
| Corpus and held-out documents | [Continued pretraining](#continued-pretraining) |
| Preferred and rejected conversations | [Paired preference training](#paired-preference-training) |
| Prompts and a judge rubric | [KTO from saved responses](#kto-from-saved-responses) |
| Model near the GPU memory limit | [Training under a memory limit](#training-under-a-memory-limit) |
| Two training stages | [Successive adapters](#successive-adapters) |
| Fixed training and benchmark files | [Comparing runs](#comparing-runs) |

### Continued pretraining

For one corpus with the default held-out split:

```sh
trlx init
dataset cpt corpus.txt --tokenizer MODEL --max-tokens 1024 --out chunks.jsonl
trlx sft --model MODEL --dataset chunks.jsonl --max-length 1024
```

Run `trlx init` only for a new configuration. For a comparison across runs,
reserve whole documents in `heldout.txt` before chunking. A split after
chunking can put adjacent passages from the same document in both sets.

```sh
dataset cpt train.txt --tokenizer MODEL --max-tokens 1024 --out train.jsonl
dataset cpt heldout.txt --tokenizer MODEL --max-tokens 1024 --out eval.jsonl
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl --max-length 1024
```

Compare the final evaluation loss with step zero. Keep `eval.jsonl` for the
next run. If all documents must train, [synthetic evaluation](#synthetic-evaluation)
provides a different measurement.

### Paired preference training

Prepare four conversation files: preferred and rejected answers to the same
training prompts, and a separate pair of files for the evaluation prompts.
Use the same system instructions on both sides. Pairing matches user turns.

```sh
dataset pairs chosen.jsonl rejected.jsonl --strict --out train-pairs.jsonl
dataset pairs eval-chosen.jsonl eval-rejected.jsonl --strict --out eval-pairs.jsonl
dataset sample train-pairs.jsonl --n 5 --seed 42 --out inspect-pairs.jsonl
```

Check the five sampled pairs in `inspect-pairs.jsonl`. Strict matching catches
missing partners, not reversed preferences.

```sh
trlx dpo --model MODEL --dataset-train train-pairs.jsonl --dataset-eval eval-pairs.jsonl
```

Compare chosen and rejected rewards separately and sample new answers to
check whether the preference carries over.

### KTO from saved responses

For a support model, one criterion might be that a reply gives the reader a
concrete action. Put varied requests in `prompts.jsonl`, one string `prompt`
per row. Serve the training checkpoint at `ENDPOINT` and save the following
as `actionable.prompt` beside `run.toml`:

```text
Does this reply give the reader a specific action they can take?
Answer Yes or No.

{text}
```

```sh
dataset responses prompts.jsonl --out replies.jsonl --endpoint ENDPOINT --n 4 --max-tokens 512
trlx kto --model MODEL --sample-chat --samples-file replies.jsonl --eval-fraction 0.1 \
  --per-device-train-batch-size 2 --judge --judge-endpoint JUDGE_ENDPOINT \
  --judge-prompt actionable.prompt --n-judges-per-sample 3 --judge-max-tokens 256 \
  --judge-concurrency 4 --judge-timeout 120 --judge-retries 2
```

The judge sees the answer, not the original request. It can assess whether
the reply proposes an action, not whether the action solves the user's
problem. Inspect both labels and disagreements in `kto-labelled.txt`.
Press Enter to train, or `q` to retain the data without training.

To compare rubrics, change the judge prompt and repeat only the second
command. This keeps the responses fixed. After training, check the proposed
actions against new requests.

### Training under a memory limit

Start with one example per worker on two visible GPUs:

```sh
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy auto \
  --per-device-train-batch-size 1 --gradient-accumulation-steps 8
```

Read the reported placement and preflight results. The following changes
address different causes of an allocation failure:

| Failure | Next check |
|---|---|
| A replica cannot load | For LoRA, check whether the model declares [CPU parameters](#cpu-parameter-placement) and the host has space for both copies. |
| Shards fit, but a layer gather fails | For SFT, inspect the [model-parallel placement](#gpu-selection-and-placement). Each indivisible unit must still fit. |
| A long batch fails | Inspect padding and sequence lengths in `log.txt`. Review what a smaller `--max-length` would remove before accepting the run. |

The example processes 16 examples per full update with two workers. Switching
to one model-parallel worker halves that number. To retain 16 with the same
microbatch size, specify `--gradient-accumulation-steps 16`.

### Successive adapters

Train a response format with SFT, then refine preferences with DPO. The
example assumes LoRA, BF16 training support, and space for a float32
intermediate model.

```sh
trlx sft --model MODEL --dataset conversations.jsonl
trlx merge --base MODEL --adapter SFT_CHECKPOINT --out stage-one --save-dtype float32
```

Replace `SFT_CHECKPOINT` with the selected `checkpoint-N/` directory from the
first run. Evaluate the intermediate model and prepare preference pairs for
the behavior that still needs work.

```sh
trlx dpo --model stage-one --dtype bfloat16 --dataset pairs.jsonl
trlx merge --base stage-one --adapter DPO_CHECKPOINT --out serving-model --save-dtype bfloat16
```

The second adapter belongs to `stage-one`, not `MODEL`. Merge it into the
float32 base on disk. Test `serving-model` against both the format requirement
and the preference task. Keep both run directories and the intermediate
base if you may need to resume or select another checkpoint.

### Comparing runs

Start both runs from the same model. Hold the training rows, evaluation rows,
and QA benchmark fixed. Use a separate `qa.jsonl` with `prompt` and `answer`
fields.

```sh
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl \
  --quality-checks --quality-preset qa --quality-dataset qa.jsonl --learning-rate 5e-5
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl \
  --quality-checks --quality-preset qa --quality-dataset qa.jsonl --learning-rate 1e-4
```

Compare the two `config.toml` snapshots and step-zero measurements. Use
`trlx show RUN_A` and `trlx show RUN_B` to compare at the same optimizer step.
Check held-out loss alongside QA exact match and token F1. In `quality.jsonl`,
look for questions where the runs disagree and separate incorrect answers
from cutoffs or scoring failures. Repeat small differences before attributing
them to the learning rate.

## Command reference

Replace uppercase placeholders with your own paths, IDs, or values.
Use `trlx COMMAND --help`, `trlx check METHOD --help`, or
`dataset COMMAND --help` for defaults and option constraints. Help requires
no configuration, model, dataset, or GPU. From a checkout with dependencies
installed, `python -m trlx.cli` and `python -m dataset.cli` replace the command
names.

```sh
dataset --help
dataset stats --help
trlx --help
trlx sft --help
```

### Training

| Task | Command |
|---|---|
| Supervised fine-tuning or continued pretraining | `trlx sft --model MODEL --dataset DATA` |
| Paired preferences | `trlx dpo --model MODEL --dataset PAIRS` |
| Labeled responses | `trlx kto --model MODEL --dataset LABELED --per-device-train-batch-size 2` |
| Reward model | `trlx reward --model MODEL --dataset PAIRS` |
| Group-relative rewards | `trlx grpo --model MODEL --dataset PROMPTS --reward-json --vllm-server-base-url SERVER` |
| Leave-one-out rewards | `trlx rloo --model MODEL --dataset PROMPTS --reward-json --vllm-server-base-url SERVER` |
| Distillation | `trlx distillation --model MODEL --dataset PROMPTS --teacher TEACHER` |

The GRPO and RLOO examples use a JSON reward. Select the
[reward function](#built-in-rewards) appropriate for your task.

### Configuration and inspection

| Task | Command |
|---|---|
| Create defaults and prompt files | `trlx init` |
| Initialize a named configuration | `trlx init --out experiment.toml` |
| Inspect a setup without training | `trlx check sft --model MODEL --dataset DATA` |
| Check another configuration | `trlx check sft --config experiment.toml --model MODEL --dataset DATA` |
| List trainer options without loading a model | `trlx sft --help` |

### Run management

| Task | Command |
|---|---|
| Start with a full-screen display | `trlx sft --model MODEL --dataset DATA --tui` |
| Inspect a running or completed job | `trlx show RUN_DIR` |
| Open the full-screen view | `trlx show RUN_DIR --tui` |
| Change evaluation frequency and base learning rate ([step-based evaluation](#live-settings) required) | `trlx set RUN_DIR --eval-steps 50 --learning-rate 2e-5` |
| Check resume inputs without rewinding | `trlx check METHOD --resume-from-checkpoint CHECKPOINT` |
| Resume and remove later run history | `trlx METHOD --resume-from-checkpoint CHECKPOINT` |

Read [Resuming training](#resuming-training) before rewinding a run.

### Evaluation and verification commands

| Task | Command |
|---|---|
| Use a fixed evaluation file | `trlx sft --model MODEL --dataset-train TRAIN --dataset-eval EVAL` |
| Evaluate on summaries generated at startup | `trlx sft --model MODEL --dataset CORPUS --synthetic-dataset-eval --max-length 1024` |
| Generate reusable summaries from text rows | `dataset eval-build CORPUS --out eval.jsonl --endpoint ENDPOINT --model MODEL --max-tokens 1024` |
| Add a QA benchmark | `trlx sft --model MODEL --dataset DATA --quality-checks --quality-preset qa --quality-dataset HELDOUT` |
| Verify a checkpoint against its base | `trlx verify CHECKPOINT --base BASE` |

### Models and adapters

| Task | Command |
|---|---|
| Full fine-tuning instead of LoRA | `trlx sft --model MODEL --dataset DATA --no-lora` |
| Select two visible GPUs | `trlx sft --model MODEL --dataset DATA --gpus 0,1` |
| Generate replay examples locally | `trlx replay-build --model MODEL --prompts PROMPTS --out replay.jsonl --max-tokens 256` |
| Merge in the base checkpoint's dtype | `trlx merge --base BASE --adapter ADAPTER --out merged` |
| Keep a float32 intermediate model | `trlx merge --base BASE --adapter ADAPTER --out intermediate --save-dtype float32` |
| Export BF16 weights | `trlx merge --base BASE --adapter ADAPTER --out final --save-dtype bfloat16` |

### Dataset transformations

| Task | Command |
|---|---|
| Convert a JSON array to JSONL | `dataset convert data.json --out data.jsonl` |
| Convert prompt/completion rows to conversations | `dataset convert DATA --to messages --out chat.jsonl` |
| Inspect lengths | `dataset stats DATA` |
| Select existing rows | `dataset sample DATA --n 20 --seed 42 --out sample.jsonl` |
| Add a derived field | `dataset fields DATA --add 'length=len(text)' --out sized.jsonl` |
| Keep positive labels | `dataset filter DATA --where 'label == True' --out positive.jsonl` |
| Exclude prompts found in another file | `dataset filter DATA --exclude OTHER --key prompt --out kept.jsonl` |
| Combine two inputs | `dataset mix A B --fractions 1,1 --out mixed.jsonl` |
| Shuffle prompt groups | `dataset shuffle DATA --key prompt --seed 42 --out shuffled.jsonl` |
| Split without separating prompt groups | `dataset split DATA --key prompt --fraction 0.9 --out train.jsonl --rest eval.jsonl` |
| Chunk a text file with an exact token limit | `dataset cpt source.txt --tokenizer MODEL --max-tokens 1024 --out chunks.jsonl` |
| Cut prompts and continuations from source text | `dataset continuations source.txt --prompt-tokens 256 --completion-tokens 512 --out human.jsonl` |
| Shorten completions | `dataset cut DATA --max-tokens 512 --out cut.jsonl` |
| Build paired responses | `dataset pairs CHOSEN REJECTED --strict --out pairs.jsonl` |
| Extract prompts and completions from conversations | `dataset pairs MESSAGES --out completions.jsonl` |
| Repair JSON or JSONL syntax | `dataset heal broken.jsonl --out repaired.jsonl` |
| Correct whitespace in a text column | `dataset clean DATA --column text --rule whitespace --out cleaned.jsonl` |

### Generation and scoring

| Task | Command |
|---|---|
| Generate questions and answers from a document | `dataset chat source.txt --questions-endpoint ENDPOINT --questions-model MODEL --n 3 --max-tokens 1024 --out chat.jsonl` |
| Generate four chat responses per prompt | `dataset responses PROMPTS --endpoint ENDPOINT --n 4 --max-tokens 2048 --out replies.jsonl` |
| Apply a Yes/No rubric to saved completions | `dataset judge DATA --name strict --prompt strict.prompt --endpoint ENDPOINT --n 3 --max-tokens 256 --out judged.jsonl` |
| Score preferred and rejected text | `dataset stats PAIRS --columns chosen,rejected --model MODEL` |

### Interactive and scripted authoring

| Task | Command |
|---|---|
| Start the browser interface locally | `dataset ui --host 127.0.0.1 --port 8000` |
| Create a context | `dataset context create context.json` |
| Add a user message from a file | `dataset context add context.json --role user --content-file question.txt` |
| Record a supplied tool result | `dataset context tool context.json --name read_file --arg 'path=manual.md' --content-file manual.md` |
| Inspect the message structure | `dataset context outline context.json` |
| Show a range of messages | `dataset context show context.json 3 --count 2` |
| Validate the conversation | `dataset context validate context.json` |
| Request an answer | `dataset generate --context-file context.json < request.json` |
| Append reviewed examples | `dataset save < save-request.json` |

See [Stateless CLI](#stateless-cli) for the two JSON request formats.

### Utilities and repository scripts

| Task | Entry point |
|---|---|
| Inspect GPU utilization and compute processes | [`recover-gpu`](#gpu-recovery) |
| Preview corpus repairs | `python scripts/clean_text.py source.txt --min-line-chars 10 --dry-run` |
| Select examples by rule, form, or defect | [Selection scripts](#repairs-and-selection-rules) |
| Score prose defects | [Python reward functions](#reward-configuration) in `rewards.py` |
| Extract sources, score edits, and review examples | [Authoring scripts](#agent-assisted-authoring) |

## Technical documentation

| Document | Scope |
|---|---|
| [Functional specification](SPEC.md) | Command contracts, configuration, data formats, distributed execution, error handling, and output replacement |
| [Qwen4 MoE](QWEN4-MOE.md) | Memory measurements, tokenizer behavior, assistant masks, LoRA targets, and limits on packing |
| [Granite KTO pipeline](KTO-PIPELINE.md) | Dataset construction, judge agreement, checkpoint lineage, unsuccessful experiments, and gaps in the run records |
| [Gemma 4 gradient spikes](GEMMA4-GRADIENT-SPIKES.md) | Replay procedure, precision comparisons, layer probes, and unresolved questions. The diagnostic probes are not packaged tools. |

### DeepSeek quantization-aware training

The [DeepSeek-V4-Flash-0731 specification](SPEC-deepseek.md) describes a
separate project using NeMo AutoModel. It specifies training selected weights
on the source FP4 and FP8 grids, preserving frozen tensors, and checking the
export against the source and recorded probe outputs.

The [native DeepSeek-V4 encoder](#model-classes-and-message-encoding) in
`trlx` handles conversation formatting. The NeMo quantization-aware training
implementation is not a `trlx` method.
