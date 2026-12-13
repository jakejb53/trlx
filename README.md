# Language Model Engineering Toolkit

**Build training data, post-train language models, and measure how their behavior changes.**

The Language Model Engineering Toolkit (LMET) lets you run experiments without
writing a training script. Use its two command-line applications together or
independently:

- **`dataset`** prepares training and evaluation data, samples model responses,
  and scores or judges existing examples.
- **`trlx`** trains and evaluates models, manages experiments, verifies
  checkpoints, and merges adapters into standalone models.

For example, to continue pretraining on a text corpus, replace `MODEL` with a
local model directory or Hugging Face model ID:

```sh
trlx init
dataset cpt corpus.txt --tokenizer MODEL --max-tokens 1024 --out chunks.jsonl
trlx sft --model MODEL --dataset chunks.jsonl --max-length 1024
```

With the generated defaults, the trainer holds out 10% of the chunks for
evaluation and trains a LoRA adapter on the rest. Use a corpus that yields
at least two chunks.

[Get started](#getting-started) · [Follow a workflow](#practical-workflows) · [Find a command](#command-reference)

1. [Why LMET exists](#why-lmet-exists)
2. [What LMET can do](#what-lmet-can-do)
3. [LMET in practice](#lmet-in-practice)
4. [Getting started](#getting-started)
5. [Working with LMET](#working-with-lmet)
6. [Choosing a training method](#choosing-a-training-method)
7. [Controlling what the model learns](#controlling-what-the-model-learns)
8. [Dataset engineering](#dataset-engineering)
9. [Sampling, scoring, and judging model output](#sampling-scoring-and-judging-model-output)
10. [Reinforcement learning with rewards](#reinforcement-learning-with-rewards)
11. [Hardware, memory, and distributed execution](#hardware-memory-and-distributed-execution)
12. [Running and controlling experiments](#running-and-controlling-experiments)
13. [Evaluation and verification](#evaluation-and-verification)
14. [Checkpoints, resumption, and publication](#checkpoints-resumption-and-publication)
15. [Interactive and agent-assisted dataset authoring](#interactive-and-agent-assisted-dataset-authoring)
16. [Practical workflows](#practical-workflows)
17. [Command reference](#command-reference)
18. [Technical documentation and research](#technical-documentation-and-research)

## Why LMET exists

LMET started with a question: if the training method is already implemented,
why write a Python program just to run it?

Hugging Face TRL supplies the trainers. LMET brings model loading, dataset
preparation, distributed execution, evaluation, and checkpoint management
together so you can configure an experiment in a file or on the command line.

But a run can finish successfully and teach the wrong behavior. Suppose you
cut a response to fit a dataset's length limit. Appending an end-of-text
token to that example teaches the model to stop where you made the cut.

When `trlx kto` generates preference data, it records how each response ended.
For a cut completion, the trainer learns from the text without treating the
cut as a signal to stop. That distinction requires the dataset tools and the
trainer to agree on what the example means.

## What LMET can do

You can start with source documents, examples of the behavior you want,
or just a set of prompts and a way to evaluate the answers.

### Dataset engineering tools

Turn documents into passages or conversations. Pair preferred and rejected
answers to the same prompt.
[Keep related examples together](#keeping-related-rows-together) when splitting
data, or [compare and edit responses](#interactive-and-agent-assisted-dataset-authoring)
from several models before saving the examples you want.

### Model training

[Choose a training method](#choosing-a-training-method) to match your data.
Use SFT for examples or raw text, DPO for paired preferences, and KTO for
individually labeled responses. Train a reward model, optimize against rewards
with GRPO or RLOO, or distill a teacher's next-token probabilities into a
student.

### Training objective engineering

[Control which tokens contribute to loss](#controlling-what-the-model-learns).
For example, give prompt tokens one fifth the weight of answer tokens, then
reduce their weight to zero during training. You can also supervise reasoning
separately or use [replay](#preserving-existing-behavior) to limit changes
to behavior you want to keep.

### Model behavior and evaluation

[Sample several answers per prompt](#sampling-scoring-and-judging-model-output)
and compare judgments under different rubrics without regenerating the answers.
During training, use [independent quality checks](#independent-quality-checks)
to compare task performance against the starting model and inspect individual
answers behind a score.

### Hardware and memory optimization

Let `trlx` choose between data parallelism and sharding, or select a
[placement strategy](#distributed-execution-strategies) yourself. When a model
declares that a large lookup table can stay on the CPU, keep it in system
memory while training adapters on the GPU.

### Experiment management

Inspect the prepared example and its token mask before the first update.
Follow live metrics in the terminal and [change the learning rate or evaluation interval](#changing-a-running-job) without restarting. Compare runs using their
saved settings, measurements, and diagnostics.

### Model publication

[Verify a checkpoint](#verifying-saved-artifacts) against its base model.
For successive LoRA stages, [keep intermediate merges in float32](#precision-preserving-staged-training)
to avoid rounding the weights to 16 bits after every stage. Export a standalone
BF16 model for serving when training is complete.

## LMET in practice

Three experiments show how model architecture, training data, and numerical
precision can each change the outcome of a run.

### Qwen4 MoE: Fitting a 104 GiB model on two 95 GiB GPUs

The BF16 weights of Qwen4-35B-A3B occupied **104.24 GiB**. A full replica
would not fit on either 95 GiB GPU. Sharding the weights failed on the first
forward pass: each GPU already held 54.00 GiB of shards when it had to gather another
39.78 GiB for layer 2.

One tensor accounted for most of that layer: a 38.15 GiB n-gram table. Each
token position reads just 16 rows. With [`--cpu-params`](#architecture-aware-parameter-placement),
each worker kept the table in system memory and sent only the lookup results
to its GPU. That left **66.09 GiB of weights per GPU**, and the two-GPU
data-parallel LoRA run completed without quantizing the weights.

The tradeoff was a separate copy of the table in system memory for each worker.
In a single-worker test, the CPU lookup took about 0.01 seconds for a 2,048-token
sequence. [Qwen4 MoE measurements and setup](QWEN4-MOE.md)

### Granite: Changing prose generation through targeted preference training

In one Granite 4.1 30B experiment, each training pair came from a single
model response. The original received a negative label. A copy edited by
one cleanup rule received a positive label. After KTO training, the share of samples that triggered any of five formatting rules fell from
**34.57% to 0.42%** on the same 4,000 prompts.

That result measures conformity to the rules, not writing quality. The model
also used three consecutive periods more often, and a later audit found
incorrect repairs in 282 of the 400 quote-spacing pairs.

A separate experiment exposed a problem at the prompt boundary. When a prompt
ended inside a word, the model continued that word **66%** of the time before
training but only **44%** afterward. A token spanning the boundary could cause
the trainer to drop the start of the intended completion. After `trlx kto`
began [tokenizing the two parts separately](#preserving-completion-tokens-at-the-prompt-boundary),
the model continued the word **91%** of the time in samples from the rerun.
[Granite recipes, results, and experiment log](KTO-PIPELINE.md)

### Gemma 4: Investigating gradient spikes during LoRA training

During LoRA training of Gemma 4 31B, an ordinary loss accompanied a spike in
gradient norm. Replaying the step from the preceding checkpoint reproduced both
values exactly. The investigation isolated the spike to one microbatch. With
the same weights and inputs, its gradient norm was **26.67 in BF16** with
scaled dot-product attention and **0.179 in the FP32 reference**.

Clipping would still apply an update and change the optimizer's state.
[`--discard-grad-norm-above`](#rejecting-anomalous-optimizer-updates) lets
you skip the update instead. It does not correct smaller numerical errors.
A separate FP32 training run also showed spikes; their cause remains unresolved.
[Gemma 4 investigation and reproduction method](GEMMA4-GRADIENT-SPIKES.md)

## Getting started

The first run trains a LoRA adapter on two lines of text. It exercises model
loading, training, evaluation, checkpointing, and verification without a chat
template or generation server. To work with data alone, install the tools and
skip to [Your first dataset operation](#your-first-dataset-operation).

### Requirements

Use Python 3.11 or later. For training, install a PyTorch build compatible
with your CUDA environment and make at least one CUDA GPU visible. You can
initialize a configuration, inspect command help, and transform dataset files
without a GPU.

### Installation and updates

Activate your Python environment. From the source directory containing
`pyproject.toml`, install the tools and check that both commands are available:

```sh
python -m pip install .
trlx --help
dataset --help
```

After updating the source, refresh an existing installation in the same
environment. If the dependency requirements changed, run the normal installation
command above first. Otherwise, to replace the installed code without changing
dependencies or `run.toml`:

```sh
python -m pip install --force-reinstall --no-deps .
```

### Initialize the environment

In the directory where you want to work, run:

```sh
trlx init
```

This writes `run.toml` and a `prompts/` directory. It inspects the visible
hardware and sets defaults for all seven training methods. It does not load a
model or test whether one fits. Make the intended training GPUs visible
before initialization.

Reuse these files across runs. **`trlx init --force` resets the configuration
and generated prompt files, including edits.** To try one setting without
changing the defaults, pass it on the [command line](#configuration-and-per-run-overrides).

### Your first training run

Save these two records as `first.jsonl`, one per line:

```jsonl
{"text":"A nautical mile is 1,852 metres. A speed of one nautical mile per hour is one knot."}
{"text":"A vessel travelling at ten knots covers ten nautical miles in one hour."}
```

Replace `MODEL` with the path or Hugging Face ID of a causal language model
that fits on one GPU. Run this beside `run.toml`:

```sh
trlx sft --model MODEL --dataset first.jsonl --gpus 0 --gradient-accumulation-steps 1
```

Read the settings and the dataset assessment. Press Enter to load the model
and continue, or `q` to quit. With the generated defaults, the 10% evaluation
split rounds up to one row. The trainer uses the first row for one epoch and
evaluates on the second before and after the update.

This is a check of the training procedure. One evaluation row cannot establish
that the model improved.

### Inspect the results

Copy the run directory printed at startup, including its name under `runs/sft/`.
Substitute that path for `RUN_DIR`:

```sh
trlx show RUN_DIR
```

Look for the step-zero evaluation and the evaluation after training. The
`checkpoint-N/` directory holds the adapter, so keep the base model. Check
`verify.json` for the result of loading the saved checkpoint. See
[Evaluation and verification](#evaluation-and-verification) for what each
measurement establishes.

### Your first dataset operation

Use `first.jsonl` above or another file with a `text` column. These commands
need neither `trlx init` nor a model:

```sh
dataset stats first.jsonl
dataset sample first.jsonl --head --n 1 --out preview.jsonl
```

`stats` reports estimated token lengths. `sample` writes the first record to
`preview.jsonl` and leaves the source unchanged. For larger inputs, see
[Dataset engineering](#dataset-engineering).

## Working with LMET

Use `dataset` to prepare or examine data and `trlx` to train and evaluate a model.
The two applications exchange ordinary dataset files. You can use either one without
running the other.

### Applications and commands

Replace uppercase names in the examples with your own values. `MODEL` is a local
model directory or a Hugging Face model ID. `DATA` is a dataset source. `RUN_DIR`
is the directory printed when a run starts.

```sh
dataset --help
dataset stats --help
trlx --help
trlx sft --help
```

Command help lists inputs, options, defaults, constraints, and examples. It works
without a configuration, model, dataset, or GPU. Training help reflects the installed
trainer versions. From a checkout with dependencies installed, use
`python -m dataset.cli` and `python -m trlx.cli` in place of the installed commands.

### Configuration and per-run overrides

For a new run, **command-line options override method settings, which override
shared settings**. Training reads `./run.toml` by default and never rewrites it.

```sh
# Try three epochs at a lower learning rate without changing future runs.
trlx sft --model MODEL --dataset DATA --num-train-epochs 3 --learning-rate 5e-5
```

To keep the learning rate for SFT only, set it in the existing `[methods.sft]` table:

```toml
[methods.sft]
learning_rate = 5e-5
```

Put shared trainer fields before the first table heading. Keep the rest of the
generated file, including the required metric ranges and assessment settings.
Use `--config FILE` to select another configuration. A trainer field uses its
TRL name in TOML and hyphens on the CLI. Unknown fields are errors.

| To change one run | Example | Effect |
|---|---|---|
| Disable a configured option | `--no-verify` | Skip automatic verification |
| Clear a nullable field | `--tf32 None` | Remove the explicit true or false setting |
| Replace a list | `--lora-target-modules MODULE_A --lora-target-modules MODULE_B` | Target only the specified modules |
| Override one table entry | `--gradient-checkpointing-kwargs use_reentrant false` | Keep the other entries |

Nested method tables merge by key. Use the string `"None"` for a nullable trainer or
LoRA field in TOML. Use `--no-lora` or `--no-replay` to remove the corresponding
feature for one run.

### Models, tokenizers, and processors

The checkpoint's configuration identifies the model class. The tokenizer or processor
determines how a conversation becomes tokens. A model that needs its own Python
code requires `--trust-remote-code` on loads that use that code, including a later
`trlx merge`. Enable it only for code you trust.

#### Model compatibility and native message encoding

A model can supply a native message encoder instead of a Jinja chat template.
For example, `trlx` uses DeepSeek-V4's native encoding automatically for SFT, DPO,
KTO, GRPO, RLOO, and distillation. An explicit `chat_template_path` overrides that
selection. Message encoding alone does not make a checkpoint suitable for reward
modeling: the base DeepSeek-V4-Flash-0731 checkpoint lacks the required
sequence-classification class.

For an encoder that supplies assistant labels, the labels must match the processor's
token IDs. See [Qwen4 MoE](QWEN4-MOE.md) for a model where changing the tokenizer
can change the training examples.

#### Response templates

A chat template renders the conversation. A response template identifies fields
within an assistant response, such as reasoning and the final answer.
For [reasoning supervision](#reasoning-supervision), `trlx` looks first at
`--response-template FILE`, then at the tokenizer's response metadata, then at
TRL's schema for a recognized template.

Supply a Transformers JSON response template when the model needs one. The file
must describe the model's actual delimiters. For example, Qwen4 MoE uses
`--include-reasoning --response-template qwen4-response.json`.

A relative path starts at the configuration directory. The run keeps a copy for
resume. Checkpoints and merged models do not contain that copy, so supply the file
again for a new run. Use `--response-template None` to clear a configured path.

### Dataset sources and representations

Pass a local file or a Hub reference such as `org/name:train` to a trainer.
You can omit the split name for a single-split repository. For a repository with
multiple splits, `trlx` lists them and requires a choice.

With the generated configuration, `--dataset DATA` reserves the last 10% of rows
for evaluation, rounded up. Both sets must contain rows. For a fixed comparison
across runs, pass `--dataset-train TRAIN --dataset-eval EVAL`. To train on every
row without ordinary evaluation, use `--no-split --dataset DATA`.

Choose the [record format](#file-formats-and-training-records) by objective.
A dataset of prompts alone is enough for some methods; others need target answers,
labels, or paired responses.

### Run directories and snapshots

A fresh run gets a directory under `runs/METHOD/` by default. `--output-dir`
changes the parent, not the individual run name. The supervisor saves the resolved
settings in `config.toml` and copies active prompts into the run. Workers read those
copies. Keep the referenced model and datasets available as well.

```sh
trlx show RUN_DIR
trlx show RUN_DIR --tui
```

Both displays read `metrics.jsonl`. For diagnostics from individual workers, use
`log.txt`. [Resuming training](#resuming-training) reads the run's snapshot rather
than the current `run.toml`. `trlx set` saves applied changes to the
run snapshot, not the defaults for future runs. If the write fails, the run reports
it and continues. Check the saved values before resuming.

### Endpoints and credentials

Use an OpenAI-compatible base URL for remote sampling and judging. Include `/v1`
when the server requires it. GRPO and RLOO policy generation instead require a
[TRL weight-transfer server](#configuring-the-generation-server).

`--api-key API_KEY` names an environment variable, not the secret itself. CLI
commands other than `dataset ui` read optional `KEY=value` entries from `.env` in the
working directory. Exported values take precedence. The web UI stores its endpoint
credentials in the browser's local storage for that origin.

`dataset chat`, `eval-build`, `judge`, and `responses` default to four concurrent
requests, a 120-second socket timeout, and two retries per request. Set
`--concurrency`, `--timeout`, and `--retries` to change them. The timeout is not a
deadline for the entire operation. The client retries eligible failures without
repeating successful requests. A batch can finish with fewer results than requested:
check the reported drop count.

### Prompt files and customization

`trlx init` writes editable UTF-8 templates into `prompts/` beside the configuration.
Training resolves `[prompts]` paths relative to that configuration. Dataset commands
resolve prompt paths relative to the working directory.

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

Substitution runs once. Text inserted into a prompt is never interpreted as another
template. `[[...]]` marks an optional block: the JSON preset omits the required-fields
sentence when a row has no `required_fields`.

Only enabled features require their prompt files. An invalid or missing file stops
the operation; there is no runtime fallback to an installed copy.
Write your own Yes/No prompt for KTO and your own numeric rubric for the
`llm_judge` reward. `llm-judge.prompt.example` is guidance, not an active rubric.

### Reusable conversation contexts

A context is a UTF-8 JSON array of messages. Build it once with
[`dataset context`](#building-reusable-conversation-contexts), then pass the file
to `dataset generate`, `dataset responses`, or `trlx kto --sample-chat` with
`--context-file PATH`.

For batch responses and chat KTO, the endpoint sees the context before each user
message. The output rows do not include the context. KTO judges do not see it either.
If an answer depends on facts in the context, account for that when designing the
judge prompt.

### Output replacement and staging

**`--force` authorizes replacement. `--no-staging` controls how the write happens.**
Neither implies the other.

| Operation | What replacement can remove |
|---|---|
| `trlx init` | Existing configuration and edits to generated prompt files |
| `trlx merge` | The entire destination, including unrelated files and any inputs it contains |
| `trlx replay-build` and dataset transforms | Existing output files, even when they are also inputs |
| `trlx verify` | The previous verification report |

Replacement acts on a symlink itself. `dataset heal` follows the link to repair its
target. Authoring saves append unique examples using mandatory staging.

By default, these commands prepare the output before replacing the destination.
Direct writes save disk space but can lose the original and leave incomplete output.
A merge that replaces its base, adapter, or a parent of either requires staging.
Replacing a nonempty directory and publishing both outputs of a split are not
atomic transactions.

Training writes checkpoints directly in either mode. **Resuming an earlier checkpoint
rewinds the run without `--force`.** Read [Resuming training](#resuming-training)
before selecting a checkpoint.

## Choosing a training method

Start with the evidence you can supply for each prompt.

| What you have | What you want to teach | Method |
|---|---|---|
| Examples of the output you want | Produce similar responses | `sft` |
| A corpus of text | Predict the next token in that domain | `sft` |
| A preferred and a rejected answer | Prefer one answer over another | `dpo` |
| Individual answers labeled desirable or undesirable | Encourage or discourage those responses | `kto` |
| Ranked pairs of answers | Score new answers | `reward` |
| Prompts and a way to score generated answers | Favor higher-scoring behavior | `grpo` or `rloo` |
| Prompts and a teacher model | Match the teacher's next-token probabilities | `distillation` |

The same data can serve different goals. For example, DPO changes how a model
answers. Reward modeling uses the same preference pairs to train a scorer.

### Supervised fine-tuning and continued pretraining (SFT)

SFT trains the model to predict the target tokens in each example. Use
`messages` for conversations, `prompt` and `completion` for input/output examples,
or `text` for continued pretraining. The [loss mask](#token-level-supervision)
determines which tokens contribute to the objective. Compare `eval_loss` and
`mean_token_accuracy` across evaluations with the same supervision settings.

#### Example: Fine-tune a model on conversational data

Save one conversation per line in `chat.jsonl`. These two rows are enough to
exercise the default split, not to measure generalization.

```jsonl
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}]}
{"messages":[{"role":"user","content":"What is 3 + 4?"},{"role":"assistant","content":"7"}]}
```

Use a checkpoint that can render these messages:

```sh
trlx check sft --model MODEL --dataset chat.jsonl
trlx sft --model MODEL --dataset chat.jsonl
```

The first command checks the setup on one GPU. The second starts a run with
the configured GPU strategy. If the model only fits across GPUs, use the
preflight inside the training run.

### Direct Preference Optimization (DPO)

Use `chosen` and `rejected` for alternative responses to the same prompt.
Include `prompt` when the input is separate. DPO compares the relative likelihoods
of the two responses against a frozen reference. Watch `rewards/accuracies` and
`rewards/margins`. A wider margin can result from making the rejected answer
less likely without making the chosen answer more likely.

```sh
trlx dpo --model MODEL --dataset pairs.jsonl
```

### Kahneman–Tversky Optimization (KTO)

KTO takes a `prompt`, a `completion`, and a boolean `label` for each row.
You do not need two responses to the same prompt. Use `true` for a desirable
response and `false` for an undesirable one. A null label excludes the row.

```sh
trlx kto --model MODEL --dataset labeled.jsonl --per-device-train-batch-size 2
```

The [Granite runs](KTO-PIPELINE.md) required more than one row per device
for KTO. The example uses two. Inspect `eval_rewards/chosen` and `eval_rewards/rejected` separately as well as
their margin. If you have prompts but no labels, [generate a preference dataset](#building-preference-datasets-from-generated-responses)
from the model's own responses.

### Reward modeling

Use a checkpoint with a sequence-classification class and the same preference
records as DPO. The result scores responses. Use the `preference` quality preset
to check how often it ranks a held-out pair correctly, including ties and margins.

```sh
trlx reward --model MODEL --dataset pairs.jsonl
```

### Group Relative Policy Optimization (GRPO)

Use GRPO when you can score an answer more easily than you can write one.
The model generates several completions for each prompt. With the default group
normalization, the advantage measures how far a completion's reward lies above
or below its group's mean in units of the group's standard deviation.
[Configure the server and rewards](#reinforcement-learning-with-rewards) before training.

### REINFORCE Leave-One-Out (RLOO)

RLOO uses the same prompts, generation server, and reward functions as GRPO.
For each completion, the comparison is the mean reward of the *other* completions
for that prompt. Choose it when you want this leave-one-out baseline rather than
a group-standardized advantage. Both methods need variation within each group.

### Distillation

The student generates responses to the prompts. At each position, the teacher's
next-token distribution supplies the target, rather than a single recorded token.
The student and teacher must fit in memory together. Configure the teacher under
`[teacher]` or supply its checkpoint explicitly:

```sh
trlx distillation --model MODEL --dataset prompts.jsonl --teacher TEACHER
```

### Combining training methods

Give each stage a measurable goal. For example, use SFT to teach a response
format, then sample the resulting model and use KTO to discourage a recurring
defect. Sample again after a stage changes the model: earlier examples may no
longer represent the errors it makes. Keep a common evaluation set to detect
regressions. See [Precision-preserving staged training](#precision-preserving-staged-training)
when merging successive adapters.

## Controlling what the model learns

Two runs can read the same conversations and teach different behavior.
The message encoder determines the token sequence. The loss mask and token
weights determine which predictions influence the update.

### Token-level supervision

For SFT, use `--assistant-only-loss` to exclude non-assistant tokens in a
conversation, or `--completion-only-loss` to target the completion of a
prompt/completion example. A masked prompt still supplies context. The model
does not have to predict its tokens unless you give them a positive weight.
Padding never contributes to the loss.

### Reasoning supervision

Keep reasoning in a separate column when you want to choose how to supervise it.
For a model whose template supports reasoning, an SFT row can look like this:

```json
{"messages":[{"role":"user","content":"How many minutes are in 2 hours?"},{"role":"assistant","content":"120"}],"reasoning":"Two hours at 60 minutes per hour gives 2 × 60 = 120."}
```

#### Including reasoning in SFT and conversational KTO

`--include-reasoning` puts the separate text into the assistant's native
reasoning field. The [response template](#response-templates) identifies the field.
It does not select a loss mask. For SFT on both reasoning and the answer, excluding
user and system tokens:

```sh
trlx sft --model MODEL --dataset reasoning.jsonl --include-reasoning --assistant-only-loss
```

- **SFT:** Each training, evaluation, and replay row needs nonempty reasoning and
  one assistant message at the end of a text conversation. Conflicting native
  reasoning is an error. For an oversized row, the template structure is retained.
  Reasoning gets space first, then the answer, then user and system prefixes.
  Reasoning that still does not fit is cut at its end without a truncation notice.
- **Conversational KTO:** Supply a `reasoning` column and one assistant message in
  `completion`. A nonempty value must appear exactly once in the rendered
  conversation. Empty or null values leave that row unchanged. KTO does not use
  SFT's length-fitting procedure. Plain-text KTO rows do not accept this option.

Source files stay unchanged. If token offsets are unavailable, `trlx` derives
them from token IDs and rejects a row if those IDs cannot reproduce the rendered
conversation.

#### Example: Train exclusively on reasoning with SFT

```sh
trlx sft --model MODEL --dataset reasoning.jsonl --reasoning-only-loss
```

This implies `--include-reasoning`. The targets are the reasoning and its native
opening and closing boundaries. User and system text, the final answer, and its
termination tokens are masked in training, evaluation, and replay. The loss and
token accuracy therefore measure reasoning, not answer correctness.

The boundaries must be identifiable. A token that straddles a boundary is an
error. An assistant mask that excludes a required boundary also fails validation,
as it does for the opening `<think>` on [Qwen4 MoE](QWEN4-MOE.md).

### Weighted token supervision

TRL's ordinary loss masks include or exclude a token. In SFT, `--masked-loss-weight`
lets an excluded token contribute a fraction of the weight of an included token.

```sh
trlx sft --model MODEL --dataset DATA --assistant-only-loss --masked-loss-weight 0.2
```

Here five non-assistant tokens together have the weight of one assistant token.
The same rule applies to completion masks, reasoning masks, and explicit labels.
For example, a positive weight with reasoning-only loss brings the masked answer
back into the objective.

Loss, token accuracy, and entropy use the same weights in training and evaluation.
Where an ordinary mean divides by the trained-token count, the weighted mean
divides by the sum of the weights. Padding stays excluded. A constant weight must
be greater than zero and at most one. Use `--masked-loss-weight None` to restore
the ordinary mask for one run.

### Dynamic supervision schedules

Set `--masked-loss-weight-end-value` to a different value between 0 and 1.
The weight changes linearly once per optimizer step. The optional
`--masked-loss-weight-end-decay` specifies the fraction of the run over which
it changes, greater than 0 and at most 1. The default is the whole run.
A schedule can start at zero and increase.

#### Example: Decay prompt-token weights during training

```sh
trlx sft --model MODEL --dataset DATA --assistant-only-loss \
  --masked-loss-weight 1 --masked-loss-weight-end-value 0 --masked-loss-weight-end-decay 0.5
```

Initially every real token has equal weight. Halfway through training only the
assistant tokens contribute, and that remains true until the end. Check
`mask_weight` alongside `eval_loss`: during the transition both the model and the
measurement change. Compare later evaluations at the same weight.

### Preserving existing behavior

A narrow fine-tune can change answers to unrelated prompts. Replay gives SFT
examples of the behavior to keep. Use a separate evaluation set to check whether
that behavior survives.

#### Replay datasets and mixing

`trlx replay-build` generates a `messages` dataset from prompts you select.
Supply the same columns as the primary training data. `--replay-fraction 0.2`
targets one replay row in five in the mixed training set, not one for every five
primary rows. Rows come from the start of the replay file and never enter
evaluation. Excluding overlength rows after mixing can change the final share.

#### Forward KL regularization

Replay alone trains on the recorded answer. A positive `--replay-kl-coef` also
penalizes changes to the entire next-token distribution at replay assistant
positions. The direction is KL(original ‖ training). The loss normalizes the
penalty over trained tokens in the step; `replay_kl` reports the mean per replay
token.

LoRA uses the same model with adapters disabled as the reference. Full fine-tuning
keeps a second frozen, unsharded copy on each rank. Account for that copy even
when the training model is sharded.

#### Example: Specialize a model with SFT replay

```sh
trlx replay-build --model MODEL --prompts prompts.jsonl --out replay.jsonl --max-tokens 256
trlx sft --model MODEL --dataset DATA \
  --replay-dataset replay.jsonl --replay-fraction 0.2 --replay-kl-coef 0
```

This mixes examples without computing KL. For a remote model, add `--endpoint ENDPOINT`
to `replay-build` and supply `--timeout`, `--retries`, and `--concurrency`.
In that mode `--model` names the served model.

### Completion and token boundary correctness

For KTO, review both the first token of a completion and the way the completion
ends. A dataset can look correct as text while teaching an unintended boundary.

#### Preserving completion tokens at the prompt boundary

If a prompt ends inside a word or with a space, a token in the combined text
can span the boundary. Slicing the combined sequence at the length of the
separately tokenized prompt can then discard part of the completion.

For plain-text KTO, `trlx` tokenizes the prompt and completion separately before
joining their token IDs. This also applies to supplied datasets. TRL may log a
boundary mismatch before `trlx` replaces the tokens. The
[Granite experiment](KTO-PIPELINE.md) records the effect on word continuation.

#### Cut completions and unfinished assistant turns

A length limit is not a decision by the model to stop. Set `ended` to `false`
on a cut KTO row. For plain text, `trlx` removes the appended end-of-text token.
For chat, it trains through the last answer token without teaching the assistant
turn terminator. The processor must support rendering an unfinished turn.
True, null, or an absent column keeps the normal ending.

### Compatible objectives and optimizations

| Feature | Required settings and exclusions |
|---|---|
| SFT reasoning inclusion | Requires dataset preparation. Excludes synthetic CPT evaluation. The template and at least one reasoning token must fit. |
| Reasoning-only loss | SFT only. Any other mask or packing must preserve all selected targets. |
| Weighted supervision | SFT with `chunked_nll`. Excludes training and evaluation packing, padding-free execution, context or sequence parallelism, and positive replay KL. |
| Replay without KL | SFT. Adds no loss restrictions. |
| Positive replay KL | Omit `loss_type`; the trainer selects `nll` to obtain logits. Disable `use_liger_kernel`, `packing`, and `padding_free`. |

Model-specific limits also apply. For example, avoid packing and padding-free
execution on [Qwen4 MoE](QWEN4-MOE.md): restarted position IDs alone do not
isolate the rows on the documented training path.

## Dataset engineering

Use `dataset` independently of a training run. Each transformation reads one or
more files and writes its result to a named destination. Keep the source and
intermediate files when you want to inspect how a selection changed the data.

### File formats and training records

The extension selects the file format: JSONL, a JSON array, CSV, or Parquet.
The columns determine how the trainer interprets each record.

| Record | Required fields | Typical use |
|---|---|---|
| Passage | `text` | Continued pretraining |
| Conversation | `messages` | Conversational SFT |
| Completion | `prompt`, `completion` | SFT on responses |
| Preference pair | `chosen`, `rejected`; `prompt` for an explicit prompt | DPO or reward modeling |
| Labeled response | `prompt`, `completion`, boolean `label` | KTO |
| Prompt | `prompt`, plus any fields used by the reward | GRPO, RLOO, distillation, or sampling |

Conversational fields contain lists of messages with `role` and `content`.
For reasoning stored outside a message, see [Reasoning supervision](#reasoning-supervision).

### Importing and converting data

Change the container format by naming an output with another extension.
Add `--to` to change the representation as well.

```sh
dataset convert data.json --out data.jsonl
dataset convert prompts.jsonl --to messages --out chat.jsonl
dataset convert chat.jsonl --to prompt-completion --out completions.jsonl
```

### Inspecting and validating data

```sh
dataset stats data.jsonl
dataset stats pairs.jsonl --columns chosen,rejected --model MODEL
```

Plain `stats` estimates token counts from character lengths. With `--model`
it loads weights, counts tokens with the model's tokenizer, and scores response
columns. Use the length distribution to choose a limit, then inspect actual
truncation with `trlx check METHOD --model MODEL --dataset DATA`.

### Transforming datasets

Use column operations to change a record, row operations to change the population,
and a grouping key when related examples must travel together.

#### Filtering, sampling, and editing fields

```sh
dataset sample data.jsonl --n 20 --seed 42 --out sample.jsonl
dataset sample data.jsonl --n 10 --head --out preview.jsonl
dataset fields data.jsonl --add 'length=len(text)' --out sized.jsonl
dataset filter sized.jsonl --where 'length <= 4000' --out short.jsonl
```

Expressions accept column names, `row["column-name"]`, and `len`, `str`, `int`,
and `float`. Field operations run in this order: add, remove, rename, swap.
All filter conditions must pass. Length filters count characters or list items,
not tokens. `--exclude FILE --key COLUMN` removes rows whose key occurs in FILE.

#### Shuffling, splitting, and mixing datasets

```sh
dataset mix a.jsonl b.jsonl --fractions 1,0.25 --seed 42 --out mixed.jsonl
dataset shuffle mixed.jsonl --seed 42 --out shuffled.jsonl
dataset split shuffled.jsonl --fraction 0.9 --out train.jsonl --rest eval.jsonl
```

The mix takes all of A and a quarter of B. The fractions refer to each input,
not to the final mixture. Mixing concatenates the selected rows. Shuffle to
interleave them. The split writes the first fraction to `--out` and the rest to
`--rest`.

#### Keeping related rows together

When several responses share a prompt, split by prompt to prevent the same
input appearing in training and evaluation.

```sh
dataset shuffle labeled.jsonl --key prompt --seed 42 --out grouped.jsonl
dataset split grouped.jsonl --key prompt --fraction 0.9 --out train.jsonl --rest eval.jsonl
```

Shuffling reorders groups and preserves row order inside each group. Splitting
keeps equal keys on the same side, even when that exceeds the requested count.

### Preparing source material

Start with a text file. Use `cpt` for passages or `continuations` when the model
should complete the beginning of a passage. For extraction from source documents,
see [Source extraction and authoring tools](#source-extraction-and-authoring-tools).

#### Cleaning and chunking a corpus

The repository script `scripts/clean_text.py` can inspect a corpus with
`--dry-run` before you apply repairs. For a cleaned text file:

```sh
dataset cpt source.txt --max-tokens 1024 --out chunks.jsonl
dataset cpt source.txt --max-tokens 1024 --tokenizer MODEL --out exact.jsonl
```

The first command estimates one token per 3.5 characters. The second enforces the
limit with the supplied tokenizer, including special tokens. Use the tokenizer
when dense punctuation or another writing system makes the estimate unreliable.

#### Constructing prompts and human continuations

```sh
dataset continuations source.txt --prompt-tokens 256 --completion-tokens 512 --out human.jsonl
dataset fields human.jsonl --remove completion --out prompts.jsonl
```

Each completion is the text immediately following its prompt, including the
separator. No passage appears in two rows. The limits use character estimates.
The command reports unused text at the end. It respects file boundaries but
cannot detect boundaries between works concatenated in a single file.

To shorten sampled responses using the same ending rule, use
`dataset cut samples.jsonl --max-tokens 512 --out cut.jsonl`. This preserves
the row count and other fields. It does not add the KTO `ended` field.

### Constructing training examples

Use `dataset chat` when the source is a document and you need the questions as
well as the answers. For prompts you already have, use
[`dataset responses`](#sampling-model-responses-with-dataset-responses).

#### Example: Generate questions and answers from source documents

```sh
dataset chat source.txt --out chat.jsonl \
  --questions-endpoint ENDPOINT --questions-model MODEL \
  --n 3 --max-tokens 1024 --concurrency 4 --timeout 120 --retries 2 \
  --api-key API_KEY
```

The first pass generates up to three questions per chunk. The second answers
each question using its source chunk. Here `--max-tokens` limits the input
chunk, not the generated answer. Supply both `--answers-endpoint` and
`--answers-model` to use a separate answer model.

The command removes duplicate questions across the run after stripping list
markers and surrounding whitespace. It keeps the first occurrence. Case,
punctuation, and internal whitespace remain significant. To reserve the last
retained question per chunk for evaluation, add `--eval-n 1 --eval-out eval.jsonl`.
A skipped answer does not reassign a question.

Output includes `messages` and separate `reasoning`. Configure the endpoint's
reasoning parser. `--exclude-reasoning` omits the column but does not disable
reasoning. `--strip-reasoning-tags` removes a complete leading inline block;
an unclosed block is an error.

#### Building preference pairs

```sh
dataset pairs chosen.jsonl rejected.jsonl --strict --out pairs.jsonl
dataset pairs messages.jsonl --out completions.jsonl
```

Both inputs must contain conversations ending in an assistant turn. With two
files, `pairs` matches user-turn content, ignoring system messages. Unmatched
rows are reported and dropped unless `--strict` makes them fatal. With one file,
the command extracts prompts and completions.

### Detecting and repairing defects

A broken record and an unwanted feature of its text are different problems.
Repair the file structure before applying rules to the contents.

#### Repairing malformed JSON and JSONL

```sh
dataset heal broken.jsonl --out repaired.jsonl
```

`heal` reports its repairs and can drop a truncated final JSONL row. It can also
write output while reporting unresolved errors. Check the exit status before
using the result. Ambiguous errors include the line and column.

#### Identifying and correcting prose defects

```sh
dataset clean samples.jsonl --rule quote-char --rule whitespace --out cleaned.jsonl
```

`clean` applies the named repairs to one column without dropping rows or lines.
Keep the originals to construct before/after examples. The repository provides
additional selection scripts:

| Script | Selection |
|---|---|
| `scripts/select_cleanup_rows.py` | Rows changed by just one cleanup rule |
| `scripts/rule_gate.py` | Rows that pass reward rules and an optional exclusion pattern |
| `scripts/balance_forms.py` | Prompts chosen to control the frequency of named forms in reference text |
| `scripts/match_pairs.py` | A sample per prompt that matches the reference on specified forms |
| `scripts/flaw_pairs.py` | A flawed sample and a clean sample from the same model and prompt |

### Composing dataset operations

For a targeted correction, use the model's own output on both sides of a preference.
The following example uses the repository scripts and a file with multiple samples
per prompt, all cut before the natural end so that `ended=False` is correct.
It requests up to 128 pairs per flaw, then keeps each pair together.

```sh
# Pairs of a flawed and a clean sample: 128 per flaw, clean rows must also pass a rule.
python scripts/flaw_pairs.py samples.jsonl --key prompt --per-flaw 128 --seed 1 \
  --flaw 'double-hyphen=(?<!-)--(?!-)' --flaw 'brackets=\[[^\]\n]*\]' \
  --reward ./rewards.py:markup --out selected.jsonl
dataset fields selected.jsonl --add 'ended=False' --remove flaw --out pairs.jsonl
dataset shuffle pairs.jsonl --key prompt --seed 1 --out train.jsonl
```

Inspect the pairs before training. A label that also predicts length or formatting
can teach a different behavior from the one the rule names.

## Sampling, scoring, and judging model output

Keep sampling and judging separate when comparing rubrics. You can then change the
judge without changing the responses it sees.

### Sampling rows versus generating responses

| Task | Command |
|---|---|
| Select existing records | `dataset sample` |
| Request several chat answers per prompt | `dataset responses` |
| Generate one answer from an authoring request | `dataset generate` |
| Score the likelihood of existing text | `dataset stats --model MODEL` |
| Ask a judge about saved text | `dataset judge` |
| Generate examples for SFT replay | `trlx replay-build` |
| Generate, label, split, and train on preferences | `trlx kto --prompt-file FILE` |
| Label saved samples in a new KTO run | `trlx kto --samples-file FILE` |

### Sampling model responses with `dataset responses`

Supply a nonempty string `prompt` on every row. The command validates the input
before sending requests. It sends one request per reply to `/chat/completions`
without a model name. The endpoint determines which model responds.

#### Sampling multiple responses with a shared context

```sh
dataset responses prompts.jsonl --out responses.jsonl --endpoint ENDPOINT \
  --n 4 --max-tokens 2048 --context-file context.json
```

This requests four answers per prompt. Omit `--context-file` to send only the
user message. The token budget covers reasoning and answer together.

#### Preserving reasoning and termination information

The final dataset groups replies in prompt order. Each row contains `prompt`,
`completion`, `reasoning`, and `finish_reason`. Missing reasoning becomes an empty
string; a missing finish reason becomes null. Other input columns and the shared
context are not copied. A blank answer is rejected. Dropped requests produce no
row; if all are dropped, the command fails without publishing the dataset.

#### Recovering partial results

While the command runs, `responses.jsonl.partial.jsonl` receives replies in
completion order. It survives interruption or failure. Successful publication
removes it. Preserve it before using `--force` to replace it. A partial file
contains completed work, not a queue of requests to resume.

### Scoring text with a model

Use `dataset stats pairs.jsonl --columns chosen,rejected --model MODEL` to
compare response log-probabilities under the starting model. A low per-token
log-probability means the text is surprising to that model. It does not tell
you whether the text is wrong, original, or simply unlike the model's usual
output. Inspect examples from both ends of the distribution.

### Rule-based evaluation

Use a rule for a property you can identify directly, such as a URL in prose
or a missing JSON key. Check both matches and misses on saved examples before
using a rule for training. In generated KTO data, any negative rule score
rejects the completion before it reaches the judge. In GRPO and RLOO, scores
contribute to a [combined reward](#combining-and-weighting-rewards).

### LLM judges

Use `dataset judge` to apply a Yes/No question to a text column. The prompt
file must contain `{text}`. The default column is `completion`. Use `--column` to
select another. The command adds verdict columns without selecting a class. If a judge request
exhausts its retries, the command omits that row and counts the omission. If every
request is dropped, no dataset is published.

#### Repeated judgments and split verdicts

With `--name strict --n 8`, the result includes `strict` (Yes, No, or Split),
`strict_yes` (the fraction of Yes votes), and `strict_votes`, `strict_reply`,
and `strict_reasoning` in request order. A split tells you the verdict varied
across calls. It does not measure how severe a defect is.

#### Example: Rejudge saved responses without resampling

```sh
dataset filter kto-labelled.jsonl --where 'label == True' --out candidates.jsonl
dataset judge candidates.jsonl --out judged.jsonl --name strict \
  --prompt strict.prompt --endpoint ENDPOINT --n 8 --max-tokens 2048
dataset filter judged.jsonl --where 'strict_yes == 1' --out best.jsonl
```

This takes previously accepted rows and retains only those that receive eight
Yes votes under a second rubric. The running tally reports unanimous and split
verdicts. Completed rows remain in `judged.jsonl.partial.jsonl` if you stop early.

### Building preference datasets from generated responses

Use `trlx kto --prompt-file` to sample before training. Unlike GRPO and RLOO,
KTO generates its dataset once. Use the model you intend to train on the sampling
endpoint. The command does not verify the served weights.

Generated KTO allocates a run directory before sampling. Review comes after
labeling and splitting. Press `q` at that point to keep the data without training.
`trlx check kto` validates settings without sampling.

#### Raw completion sampling for KTO

The default sends the prompt unchanged to `/completions`. For example, from a
checkout with the prose rules in `rewards.py`:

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

The endpoint limit must exceed `--sample-min-tokens`. Short nonblank answers are
retried. Blanks count as undesirable. The same estimate then sets
the upper limit for the cut text (3.5 characters per token). The command cuts
at a sentence ending in the final 20% of that window when possible,
otherwise at a word boundary. This limits the extent to which length predicts
the label. Leave enough room in `--max-length` for the prompt and the cut text;
review the actual tokens before training.

Use `--sample-temperature` and `--sample-top-p` to request explicit values.
Omit them to leave those choices to the endpoint.

#### Conversational KTO sampling with optional context

For chat, use `--sample-chat` without `--sample-min-tokens`.
This example uses a judge without a rule gate:

```sh
trlx kto --model MODEL --prompt-file prompts.jsonl --eval-fraction 0.1 \
  --sample-chat --context-file context.json --sample-endpoint ENDPOINT \
  --n-samples-per-prompt 4 --sample-max-tokens 2048 \
  --sample-concurrency 4 --sample-timeout 120 --sample-retries 2 \
  --judge --judge-endpoint JUDGE_ENDPOINT --judge-prompt judge.prompt \
  --judge-max-tokens 256 --judge-concurrency 4 --judge-timeout 120 --judge-retries 2 \
  --per-device-train-batch-size 2
```

The endpoint receives the optional context and a user message. Chat answers are
not cut; `--sample-min-tokens` is an error. Blank answers are rejected.
The rules and judge see only the answer. Training rows keep reasoning separately
and use message lists for the prompt and completion. `finish_reason = "stop"`
marks the turn as ended. See [KTO reasoning supervision](#including-reasoning-in-sft-and-conversational-kto).

#### Labeling, splitting by prompt, and balancing classes

1. A negative rule score makes a completion undesirable. KTO rules do not accept
   weights, reward-model paths, `fluency`, or `empty_completion`.
2. With `--judge`, the judge receives the remaining nonblank answers. Write a
   prompt containing `{text}` and ask for Yes or No. The first standalone verdict
   counts. Use `--n-judges-per-sample N` to require agreement. A split gives a null
   label and enters neither dataset. A dropped judge request omits the completion.
   Use `--judge-pause` to swap models on a shared host before judging.
3. Without a judge, at least one rule is required. Every nonblank completion
   that passes the rules is desirable.
4. The split keeps every completion of a prompt on one side. The final fraction
   of prompts evaluates unless `--shuffle-eval-data` selects them randomly.
   Each side is then shuffled.
5. If neither class weight is set, the minority weight is the majority count
   divided by the minority count on the training side. Both classes must be present.

#### Reusing saved samples and labels

| Run file | Contents |
|---|---|
| `kto-samples.jsonl` | Accepted responses before cutting or labeling |
| `kto-labelled.jsonl` | Text, endings, labels, rule hits, and judge evidence |
| `kto-labelled.txt` | Readable decisions, flagged spans, and judge replies as they arrive |
| `kto-train.jsonl`, `kto-eval.jsonl` | The two labeled datasets |
| `resume-run.txt` | Command to train on those files with the derived weights |

Sampling and labeling each keep an unfinished `.partial.jsonl` file in completion
order. To change the rules or judge without sampling again, replace the sampling
requests with `--samples-file RUN_DIR/kto-samples.jsonl`. The samples partial file
also works. Keep the minimum length for raw text. For chat, keep `--sample-chat`
and supply rows with a string `reasoning` field. Do not pass the sampling context.

To train afresh on the existing labels, use `--dataset-train` and `--dataset-eval`
with the saved class weights. This differs from resuming a checkpoint, which
continues the original run without regenerating its datasets.

### Understanding selection effects

Before training, look for properties that predict the label without measuring
the intended behavior. For example, if only the human text has straight quotes,
the model can distinguish the classes by punctuation alone.

In the [Granite prose experiments](KTO-PIPELINE.md), changing sampling temperature
from 1.0 to 1.3 changed unanimous judge approval from 70.8% to 0.5% on the tested
prompts. Those percentages describe the judged samples under that rubric, not
general writing ability. Check fresh outputs at the intended sampling settings
after each intervention.

## Reinforcement learning with rewards

Use GRPO or RLOO when a prompt can have several good answers and you can
score them without supplying a target response. A useful reward distinguishes
better and worse completions **of the same prompt**.

### The training and generation cycle

1. The current policy samples `num_generations` completions for each prompt.
2. Reward functions score the completions. The trainer records their individual
   contributions as `rewards/<name>`.
3. The trainer compares each completion with its group. GRPO normally uses
   the group mean and standard deviation. RLOO compares each response with
   the mean of the others.
4. The policy update favors completions with positive advantage and discourages
   those with negative advantage. A nonzero `beta` adds a KL penalty toward
   the starting model.
5. The trainer sends the updated weights to the generation server.

KTO uses a different cycle: [generate and label a dataset](#building-preference-datasets-from-generated-responses)
before training, then train on those fixed examples.

### Configuring the generation server

Install vLLM separately and reserve GPUs for the TRL server. Start the server
in a separate terminal with the same policy model:

```sh
trl vllm-serve --model MODEL
```

Use `CUDA_VISIBLE_DEVICES` to give the server and trainer disjoint sets of
GPUs. Supply the server's base URL to the training command. An ordinary
OpenAI-compatible endpoint cannot perform TRL's per-step weight synchronization.

### Built-in reward functions

| Reward | What it measures | Configuration |
|---|---|---|
| `reference_match` | Normalized answer against a reference column | `--reward-match COL --reward-mode equals`; also `contains` or `fuzzy` with `--reward-threshold T` |
| `regex` | Pattern match or captured value against a column | `--reward-regex PATTERN`; optional `--reward-group N` and `--reward-column COL` together |
| `phrases` | Required and forbidden phrases | `--reward-phrases` with repeatable `--reward-required TEXT` or `--reward-forbidden TEXT` |
| `json_valid` | Parseable JSON and optional required keys | `--reward-json` with repeatable `--reward-key KEY` |
| `length_window` | Target interval with linear falloff outside it | `--reward-length LOW HIGH --reward-unit words`; `tokens` also needs `--reward-tokenizer PATH` |
| `llm_judge` | Numeric judgment from a remote model | `--reward-judge RUBRIC_FILE` with the judge endpoint settings |
| `fluency` | Pass/fail test from a frozen local chat model | `--reward-fluency MODEL`; configure dtype, batch size, and a prompt file containing `{text}` |
| `empty_completion` | Tie a blank answer with the worst scorable nonblank answer in its group | `--reward empty_completion` |

The numeric judge receives your rubric as its system message and the prompt and
response as data. The first number in its reply is the score, without clamping.
A reply with no number is retried. An exhausted request leaves the response
unscored, not scored zero. This differs from a [Yes/No dataset judge](#llm-judges).

The fluency check returns 0 when the local model favors Yes over No on the first
token and −1 otherwise. Each rank loads a scorer. Blank completions are unscored
by this check.

### Combining and weighting rewards

Each reward modifier applies to the nearest preceding reward declaration.
A CLI reward list replaces the configured list. The default weight is 1.
A negative `--reward-weight` turns a match into a penalty. To persist a weighted
reward, use the entry's `weight` field rather than setting `reward_weights`:

```toml
[methods.grpo.rewards]
funcs = [{name = "reference_match", args = {column = "answer", mode = "equals"}, weight = 1.0}]
```

`empty_completion` applies after the other scores. It takes no weight and may
appear only once. When no nonblank completion can be scored, blanks receive 0.
Do not combine it with nonzero `beta` in RLOO or with
`multi_objective_aggregation = "normalize_then_sum"` in GRPO.

### Using trained reward models

Pass a reward-model checkpoint to `--reward` to score responses with a learned
preference model. This checkpoint supplies scores; `--model` still identifies the
policy being trained. See [Reward modeling](#reward-modeling) for the data needed
to train the scorer.

### Implementing custom rewards

Use `--reward module:function` or `--reward path.py:function` to load a Python
reward. For example, `--reward ./rewards.py:urls` uses the repository's URL
penalty. Functions from `trl.rewards` can be named directly. Configure TRL
factories that take arguments in TOML.

Add `--log-completions` to inspect sampled text and individual scores. Use
`--num-completions-to-print N` to limit the number displayed.

### Diagnosing ineffective rewards

If every answer to a prompt earns the same score, the reward gives no preference
signal for that group. Try the rules on several answers from the starting model
before committing to a run. Include prompts where it sometimes succeeds.

Read `reward_std` alongside `reward`, `kl`, and `completions/mean_length`.
If reward rises as answers shrink, inspect actual outputs. A model can avoid a
forbidden phrase by saying nothing. A JSON check can verify structure without
verifying a single value.

### Example: Train against configurable rewards

For a dataset with a `prompt` column, require a JSON response with an
`answer` key. Run one of these commands against the server:

```sh
trlx grpo --model MODEL --dataset prompts.jsonl --vllm-server-base-url http://localhost:8000 \
  --reward-json --reward-key answer
trlx rloo --model MODEL --dataset prompts.jsonl --vllm-server-base-url http://localhost:8000 \
  --reward-json --reward-key answer
```

These commands reward the presence of `answer`, not its correctness. Check the
values separately or add a reward that evaluates the answer.

## Hardware, memory, and distributed execution

Start with the memory needed by the model and its training state. If those fit
but the first batch does not, check sequence length, padding, and batch size before
changing the placement strategy.

### Understanding training memory

| Memory consumer | What changes it |
|---|---|
| Model weights | Checkpoint architecture, loaded dtype, and parameter placement |
| Gradients and optimizer state | Trainable parameters and sharding |
| Activations and temporary tensors | Sequence length, padding, microbatch size, and checkpointing |
| Output projection and loss | Vocabulary size, number of token positions, and whether the loss needs logits |
| Other models | Distillation teacher, replay reference, local reward scorers, and generation server placement |

The launch estimate can reject a configuration whose weights already exceed
capacity. It cannot guarantee that the largest training batch will fit.

### Numerical precision

`trlx init` selects BF16 when all visible GPUs support it natively, otherwise
FP32. Initialization inspects hardware, not the model or data. At the same
parameter count, FP32 weights occupy twice the bytes of BF16 weights. The
precision used for training and the [precision used for merging](#precision-preserving-staged-training)
are separate decisions.

### LoRA and full-parameter fine-tuning

The generated configuration enables LoRA with rank 8, alpha 16, dropout 0.05,
and `all-linear` targets. LoRA trains adapters while retaining the base weights.
A higher rank adds trainable parameters. For full fine-tuning, disable LoRA:

```sh
trlx sft --model MODEL --dataset DATA --lora-r 16 --lora-alpha 32
trlx sft --model MODEL --dataset DATA --no-lora
```

Inspect the actual target modules. On Qwen4 MoE, `all-linear` includes vision
layers but misses routed experts stored as parameter tensors. For text-only
full fine-tuning of a multimodal model under DDP, unused vision parameters
can require `--ddp-find-unused-parameters`.

### Batch size and gradient accumulation

Nominal examples per optimizer update = examples per worker × accumulation
steps × training workers. The generated defaults use one example per GPU and
accumulate eight batches. Two DDP workers therefore process 16 examples per
full update. A model split across two GPUs in one worker processes eight.

If activations exhaust memory, reduce `--per-device-train-batch-size` where the
method permits it. Increase `--gradient-accumulation-steps` to keep the same
nominal batch size. Longer examples can still change the token count per update.

### Memory-efficient computation

Gradient checkpointing saves activation memory by recomputing parts of the
forward pass during backward. It cannot be combined with `use_cache`.

The default SFT loss, `chunked_nll`, computes cross-entropy from chunks of hidden
states without returning a full logits tensor. Positive replay KL needs the
logits and uses `nll` instead. Check [loss compatibility](#compatible-objectives-and-optimizations)
before enabling optimized kernels or packing.

### Distributed execution strategies

| Situation | Strategy | Workers |
|---|---|---|
| Model and training state fit each GPU | `ddp` | One per GPU |
| Training state needs sharding | `fsdp` | One per GPU |
| A large layer cannot be gathered alongside the shards | `model-parallel` for SFT, if each assigned group of layers fits | One total |

These explicit strategies require multiple selected GPUs. For one GPU, select
the device and leave the strategy on `auto`.

#### Automatic strategy selection

`auto` selects data parallelism when the model fits a selected GPU with headroom
and sharding otherwise. The estimate accounts for the smallest selected GPU
and any unsharded replay reference. Forcing sharding does not bypass the
capacity check. Startup reports the strategy and the run snapshot records it.

#### Distributed data parallelism (DDP)

Every worker holds a model replica and processes its own batch. Adding GPUs
increases the number of examples processed together. It does not pool their
memory for a single replica.

#### Fully sharded data parallelism (FSDP)

FSDP divides training state across ranks, then gathers weights for computation.
A layer can still exceed the available memory when gathered alongside the local
shards. Check the largest layer, not just total bytes divided by GPU count.

#### Model parallelism

For SFT, `--strategy model-parallel` places whole units of the model across
the selected GPUs in module order. Indivisible modules stay intact and tied
weights stay together. The startup report lists weight bytes per GPU. The
default chunked loss runs on the GPU holding the output projection.
`auto` never selects this strategy.

#### Selecting GPUs explicitly

Device indices refer to GPUs visible to the command. By default, training
uses all visible GPUs. These are alternative launches:

```sh
trlx sft --model MODEL --dataset DATA --gpus 0
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy ddp
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy fsdp
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy model-parallel
```

### Architecture-aware parameter placement

When the model class declares parameters in `_no_placement_params`,
`--cpu-params` keeps those tensors in system memory for training and
`trlx check`. The remaining weights must fit each worker's GPU. On multiple
GPUs, `auto` selects DDP. Allow for one CPU copy per worker.

This option requires LoRA. It is an error for a model with no declared CPU
parameters, full fine-tuning, FSDP, or model parallelism.

#### Example: Keep model-declared parameters in CPU memory

For Qwen4-35B-A3B, replace `MODEL` with the checkpoint and `DATA` with reasoning
conversations. With the model's tokenizer code and response template:

```sh
trlx sft --model MODEL --dataset DATA --gpus 0,1 --trust-remote-code --cpu-params \
  --include-reasoning --response-template qwen4-response.json
```

The [Qwen4 MoE measurements](QWEN4-MOE.md) put 38.15 GiB of n-gram embeddings
in CPU memory per worker. The lookup runs there; only its result moves to the
GPU. That leaves 66.09 GiB of BF16 weights per GPU. The training checkpoint
holds the adapter. Merging reloads the complete base, including the table.

### Distributed process management

Launch `trlx` once. Its supervisor starts the workers without a separate
`accelerate launch` command or Accelerate configuration. The supervisor owns the
run directory, display, and logs. Rank zero handles preflight and metric
recording. Automatic verification runs in a separate process after all workers
exit. See [Cancellation, interruption, and recovery](#cancellation-interruption-and-recovery).

### Diagnosing memory and execution failures

Find the failing rank, GPU, and operation in the terminal report. For a batch
failure, compare shapes, token counts, and measured padding overhead. For an
allocation failure, distinguish the original allocation figures from allocator
counters collected after the exception. The run's `log.txt` contains the exception
chain and traceback. If standalone `check` cannot load a sharded model on one GPU,
use the preflight in the distributed training run.

#### Recovering stuck GPU activity

If a failed run has exited but a GPU still reports high utilization with no compute
processes, the installed `recover-gpu` command can restore idle operation by running
a tiny CUDA kernel, synchronizing, and explicitly destroying its temporary context.
It requires an NVIDIA driver with an Ampere-or-newer GPU; it does not reset hardware
or stop monitoring services.

Run it without arguments to list every GPU with its utilization, memory use, and
running compute processes. The stuck GPU is the one at high utilization with zero
processes. Pass its number, the same number `nvidia-smi` and monitoring tools show,
then list again to confirm it returned to idle:

```sh
recover-gpu
timeout --signal=TERM --kill-after=5s 45s recover-gpu GPU
recover-gpu
```

## Running and controlling experiments

Before the first update, check which examples and tokens the trainer will use.
During training, compare the measurements with the starting model and inspect
the examples behind unexpected results. You can change the learning rate and
evaluation interval without restarting the run.

### Startup inspection and preflight validation

Startup inspection and preflight answer different questions.

| Stage | What you can inspect | When |
|---|---|---|
| Startup review | Effective tuning settings, model metadata, tokenizer, and all selected training, evaluation, and replay rows | Before loading weights |
| Preflight | The loaded model, prepared examples, label masks, resolved LoRA targets, and trainable parameter count | Before training starts |

At the review, press Enter to continue or `q` to stop. If rows will lose tokens,
enter `v` to list them or `v N` to see entry N with the cut marked. To change a
setting, quit and relaunch with the override. `--force` does not skip review.

For ordinary runs, review precedes run allocation or a [rewind of the run history](#snapshot-compatibility-and-run-history-rewind).
Metadata and data downloads can occur first. Generated KTO runs create the run
directory and [prepare the preference data](#building-preference-datasets-from-generated-responses)
before review. Synthetic evaluation rows are generated later.

To check a setup without training or prompting for review:

```sh
trlx check sft --model MODEL --dataset DATA
```

Standalone `check` uses the first GPU. If the model only fits across GPUs, use
the training run's preflight. For generated KTO and synthetic evaluation,
`check` validates settings without generating data.

A model with no matching LoRA targets or no trainable parameters stops the run.
GRPO and RLOO also require a reachable TRL generation server. Warnings do not
stop training. Examples include response truncation, no trained tokens in the
first prepared example, a missing padding token or one shared with EOS, and
gradient checkpointing with caching enabled.

For DPO and KTO, `[preflight].rows` controls how many initial training rows the
starting model scores. A mean response log-probability below
`offpolicy_logp_per_token` flags text the model was unlikely to produce.
Inspect the prepared example, trained-token text, and warnings in `preflight.json`.

### Settings assessment

Read `assessment.json` for the full scan. The terminal shows warnings and
errors with the relevant settings. The assessment distinguishes measurements
from projections about dataset preparation and from heuristics. For example,
a projected truncation count describes what preparation is expected to do.
Preflight checks the prepared data.

The assessment never changes settings or selects a checkpoint. Disabled
ordinary evaluation produces a warning even when you disabled it deliberately.

### Monitoring training

Use line mode for a terminal or pipe, or start a full-screen display with
`--tui`. To inspect a run from another terminal, use `show`:

```sh
trlx sft --model MODEL --dataset DATA --tui
trlx show RUN_DIR
trlx show RUN_DIR --tui
```

The full-screen view shows progress, recent measurements, checkpoints, the log
tail, and validation results. **Press `q` to close the display while training
continues. Ctrl+C in the training terminal requests cancellation.** A display
failure stops presentation, not supervision.

Both views read the metric history in `metrics.jsonl`. For the full diagnostics
and the worker that reported each event, read `log.txt`.

### Understanding training metrics

The line display keeps a training measurement beside the most recent evaluation
measurement. Check `eval_step` before comparing them: a new training row does
not mean another evaluation ran. A blank evaluation field means no measurement
is available yet.

| Method | Training | Evaluation |
|---|---|---|
| KTO | `rewards/margins` | `eval_rewards/margins` |
| GRPO, RLOO | `reward` | `eval_reward` |
| SFT, DPO, reward modeling, distillation | `train_loss` | `eval_loss` |

- `Change` compares a metric with its previous measurement. `Baseline Δ` in
  the line display compares it with its first finite value, normally the first
  training log or the step-zero evaluation.
- `(w)` marks a learning rate during warmup. `tok_acc` is mean token accuracy.
  With a [supervision schedule](#dynamic-supervision-schedules), `mask_weight`
  records the weight used for that loss.
- `[ranges]` selects additional metrics and marks values outside their configured
  intervals. KTO also shows entropy even without a configured interval.

Reports at evaluation and completion use the existing measurements. They add
no evaluation passes. Intermediate reports compare the two latest measurements;
the final report compares the initial and latest values. Accuracy changes are
in percentage points. The charts share the optimizer-step axis but scale their
vertical axes independently. Non-finite values break the lines.

#### Sample metric reports

At step 320, SFT evaluation loss fell by 0.008 since the previous evaluation
and by 0.138 since step zero. The history separates the two comparisons.

<details>
<summary>SFT: loss and token accuracy at step 320 of 658</summary>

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

In the KTO report below, the evaluation margin rose from 1.782 to 2.379
between steps 140 and 160. The chosen reward **fell** from −0.828 to −0.991.
The margin widened because the rejected reward fell further. To find out
whether the model now writes better answers, inspect fresh responses.

<details>
<summary>KTO: chosen and rejected rewards at step 160 of 178</summary>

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

### Changing a running job

Run `trlx set` in a second terminal. The command waits for the active run to
apply the request or explain why it refused it. Training continues. All ranks
apply the changes together at the end of a step, or none do.

The command, training terminal, and `log.txt` report the outcome. Applied values
are saved in the run's `config.toml`. If that write fails, training continues
with the new values, but resume uses the values on disk.

#### Changing the learning rate and evaluation interval

```sh
trlx set RUN_DIR --eval-steps 100
trlx set RUN_DIR --eval-steps 50 --learning-rate 0.00002
```

The evaluation interval applies to absolute step numbers. A change to 50 at
step 120 schedules the next evaluation at step 150, not 170, if the evaluation
delay has passed and training continues that far. Checkpoints follow the change
when their interval derives from evaluation. An explicit save interval stays
in effect.

The learning rate replaces the scheduler's **base** rate. Warmup or decay still
applies. Rate changes require a scheduler that multiplies the base rate by a
factor and parameter groups with a common base rate.

Changing the interval requires step-based evaluation. With `load_best_model_at_end`,
an explicit `save_steps` must remain a multiple of the new interval. The run
refuses changes at its final step.

### Rejecting anomalous optimizer updates

Clipping reduces a gradient's magnitude but still applies an update. To skip an
update entirely when its pre-clip norm exceeds a threshold:

```sh
trlx sft --model MODEL --dataset DATA --discard-grad-norm-above 2.0
```

Here a norm above 2.0, NaN, or infinity leaves both weights and optimizer state
unchanged. The step still counts. The display marks it `discarded`, and the
metric record contains `"discarded": true`.

The threshold applies only to this invocation. Pass it again on resume. It
cannot be used with DeepSpeed. The [Gemma 4 investigation](GEMMA4-GRADIENT-SPIKES.md)
explains why an ordinary loss can accompany a large gradient error. Rejecting
spikes does not correct errors below the threshold.

### Cancellation, interruption, and recovery

The first Ctrl+C asks workers to finish coordinated GPU work and shut down at a
shared boundary. This can take a minute or more. There is no automatic escalation
for a cancellation. A second Ctrl+C forces termination of the run's process
groups. Cancellation skips completion-only work and verification and exits with
status 130.

A fatal worker failure follows a different path. The supervisor stops the other
workers and requests communicator abort. If cleanup exceeds 30 seconds, the
supervisor escalates to termination signals. Read the original error in
`log.txt` before investigating cleanup messages. GPU recovery is
[a separate manual operation](#recovering-stuck-gpu-activity).

To continue interrupted training, select a saved [checkpoint](#resuming-training).
If KTO stopped during data generation, see [Reusing saved samples and labels](#reusing-saved-samples-and-labels).

## Evaluation and verification

| Question | Measurement | Evidence |
|---|---|---|
| Did the model improve on the training objective outside the training rows? | Ordinary evaluation on held-out examples | `metrics.jsonl` |
| Does the model assign higher likelihood to summaries of the source material? | Synthetic evaluation for continued pretraining | `synthetic-eval.jsonl` and `metrics.jsonl` |
| Did performance change on a specific task? | Independent quality checks on a separate benchmark | `quality.jsonl` and `metrics.jsonl` |
| Can the saved checkpoint be loaded as intended? | Artifact verification | `verify.json` |

### Establishing a baseline

With ordinary evaluation enabled, a fresh run evaluates the starting model
before its first optimizer update. Step zero uses the same evaluation data and
scoring as later evaluations. It costs one evaluation pass. `trlx` manages
`eval_on_start` and retains the original baseline on resume.

Independent checks have their own baseline. Ordinary step-zero evaluation does
not trigger a second benchmark run.

### Evaluation datasets

Use a held-out split to measure performance on unseen rows. For comparisons
between runs, keep the evaluation examples fixed. For a corpus whose entire
content should be available to training, consider summaries instead.

#### Held-out splits and separate evaluation files

```sh
# Reserve the last 20% of rows.
trlx sft --model MODEL --dataset DATA --eval-fraction 0.2

# Select the same number of rows randomly.
trlx sft --model MODEL --dataset DATA --eval-fraction 0.2 --shuffle-eval-data

# Use a fixed evaluation file.
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl
```

Fractional splits round the evaluation count up. Random selection uses
`--data-seed` when supplied, otherwise `--seed`, and preserves relative order
within each set. To prevent related rows from crossing the split, [group by key](#keeping-related-rows-together) before supplying separate files.

Either file override selects separate-file mode. Do not combine it with
`--split`. To persist this mode, set `split = false` in `[dataset]`, use
`dataset_train` and optionally `dataset_eval`, and remove `dataset` and
`eval_fraction`. With no separate or synthetic evaluation data, remove
`eval_*` settings too. For a single run, `--no-split --dataset DATA` handles
that removal.

Use `--exclude-truncated-rows` to drop examples that preparation would truncate.
Exclusion happens after splitting and replay mixing. It does not move rows
between sets and can change the replay fraction. Removing all primary training
rows or all evaluation rows stops startup. See `assessment.json` for the
excluded indices.

#### Synthetic evaluation for continued pretraining

For SFT on `text` rows, the loaded model can generate one factual summary of
each retained primary row before training. Replay rows are excluded.

```sh
trlx sft --model MODEL --dataset train.jsonl --synthetic-dataset-eval --max-length 1024
```

This replaces the configured split. Do not also pass `--split`, `--eval-fraction`,
or `--dataset-eval`. The positive `--max-length` also limits generated tokens per
summary. Prompts must fit. Empty summaries, unparsed reasoning tags, or hitting
the generation limit without EOS stop the run. Resume reuses
`synthetic-eval.jsonl`; a missing file stops resume before it changes the run history.

To compare several runs against the same summaries, generate a separate file
once through an endpoint:

```sh
dataset eval-build train.jsonl --out eval.jsonl --endpoint ENDPOINT --model MODEL --max-tokens 1024
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl
```

Here `MODEL` on the first line names the served model; on the second it identifies
the training checkpoint. The endpoint must return a complete summary with
`finish_reason` set to `stop`. In both workflows the summaries derive from
training material. They do not measure generalization to unseen sources.

### Independent quality checks

Choose a benchmark that measures the behavior you want. For example, to
check answers against a set of reference answers:

```sh
trlx sft --model MODEL --dataset DATA --quality-checks \
  --quality-preset qa --quality-dataset HELDOUT
```

Checks run before the first update, at ordinary evaluation events, and at
completion. Even without ordinary evaluation, the initial and final checks
run. They add inference and scoring work. Use `--no-quality-checks` to disable
them for one run.

Training and `check` require an explicit `[assessment]` block. New configurations
already contain it. For an older file, add the missing settings rather than
resetting the entire configuration with `init --force`:

```toml
[assessment]
quality_checks = false
quality_preset = "None"
quality_dataset = "None"
quality_max_length = 2048
quality_max_new_tokens = 256
quality_batch_size = 1
```

#### Benchmark presets and required data

Supply a local file or Hub dataset. A `prompt` may be text or a list of text
messages. Generative presets also accept `messages` instead. Only reward-model
training uses `preference`. The other presets evaluate generative models.

| Preset | Evaluation rows | Reported evidence |
| --- | --- | --- |
| `language_modeling` | `text`, `messages`, or `prompt` + `completion` | Full-sequence loss and token-weighted perplexity |
| `qa` | `prompt` + `answer` string or `answers` list | Normalized exact match and whitespace-token F1 |
| `classification` | `prompt`, `labels` list, correct `label` | Accuracy, per-class counts/results, invalid/ambiguous answers |
| `multiple_choice` | `prompt`, `choices` mapping labels to text, correct `answer` label | Accuracy, per-class results, invalid/ambiguous answers |
| `json` | `prompt`; optional `required_fields` list and `reference` object | JSON validity, required fields, supplied reference-value correctness |
| `preference` | `chosen`, `rejected`; optional `prompt` | Reward-model ranking accuracy, ties, and margins; reward trainer only |
| `instruction_following`, `writing` | `prompt` | File-defined rubric ratings and rationale from a configured judge |

The two judging presets require `[assessment.judge]` with `url`, `model`,
`api_key`, `timeout`, `retries`, and `max_tokens`. Use an environment variable
name for `api_key`, or `"None"` without authentication. The timeout and token
budget must be positive; retries can be zero. A judge rating reflects the
model and rubric used.

#### Per-example evidence and scoring failures

Read the `quality/` metrics in `metrics.jsonl` for the aggregate result. Inspect
`quality.jsonl` for individual inputs, outputs, scores, and failed checks. A
scoring failure is unavailable evidence, not a score of zero. Expected scoring
failures do not change training control.

Checks cover the full benchmark. `--quality-max-length` sets the input or window
limit. Language modeling uses windows with a one-token overlap. Oversized
generation and preference inputs fail visibly instead of being silently cut.
Generation is greedy; `--quality-max-new-tokens` limits each answer and
`--quality-batch-size` controls the batch size. The model sees the format
instructions and allowed choices, not the expected answer.

### Interpreting results

Compare results only under comparable conditions. For example, a higher JSON
validity rate says nothing about field values unless you also supplied a
reference. The JSON check rejects duplicate keys, non-finite numbers, and
incomplete responses. It compares reference fields recursively and permits
extra top-level fields.

For QA, inspect exact match alongside token F1. Classification requires a
complete permitted label. Multiple choice also accepts forms such as `(A)`
and `Answer: A`. Look at invalid responses and cutoffs before attributing a
score change to knowledge. The text presets do not assess images or audio.

### Verifying saved artifacts

After successful training, verification runs in a separate process on the
final checkpoint unless you passed `--no-verify`. To check a checkpoint
independently:

```sh
trlx verify CHECKPOINT --base BASE
```

A full checkpoint must load. For LoRA, the verifier compares the number and
maximum magnitude of `lora_B` tensors in `adapter_model.safetensors` with those
in the loaded adapter. It also compares the saved chat template with the base.
It does not generate answers or compare reward scores.

The report is `verify.json` in the run directory, or in the checkpoint directory
for a standalone checkpoint. Standalone verification requires `--force` to
replace a report. Verification failure returns a nonzero exit status.

## Checkpoints, resumption, and publication

| Goal | Operation | Result |
|---|---|---|
| Continue training from a saved step | `trlx METHOD --resume-from-checkpoint PATH` | The original run, rewound to that step |
| Try a new configuration on the same generated KTO examples | [Reuse saved files](#reusing-saved-samples-and-labels) | A new run with the same labels |
| Use a LoRA result without loading its adapter separately | `trlx merge` | A standalone model, not a resumable training run |

### Checkpoint contents

A run can contain several `checkpoint-N/` directories. N is the optimizer step.
For LoRA, keep the base checkpoint as well as the adapter. A full fine-tune
saves the trained model.

With the generated configuration, training logs every optimizer update,
evaluates and saves at each epoch's end, and retains two checkpoints.
To evaluate and save every 100 steps instead:

```sh
trlx sft --model MODEL --dataset DATA --eval-strategy steps --eval-steps 100
```

By default saving follows evaluation. Without evaluation, the trainer saves at
completion. Explicit `save_strategy` or `save_steps` settings can override that
coupling. Check older configurations before relying on it.
`save_strategy = "no"` is rejected.

Keep the parent run directory for the settings and evidence that accompany
the checkpoints:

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

Runs with [generated KTO data](#reusing-saved-samples-and-labels) also retain
the samples, labeling evidence, split files, and command for training on those
files again.

### Resuming training

**Resuming an earlier checkpoint removes later checkpoints and measurements
from the same run.** Preserve any later results you need before continuing.
Use the original method and select an existing checkpoint.

```sh
# Validate the resume inputs without rewinding the run.
trlx check sft --resume-from-checkpoint RUN_DIR/checkpoint-100

# Continue in the original run directory.
trlx sft --resume-from-checkpoint RUN_DIR/checkpoint-100
```

Standalone `check` still requires the model to fit one GPU and does not select a
distributed strategy. If you used [update rejection](#rejecting-anomalous-optimizer-updates),
pass the threshold again on the training command.

#### Snapshot compatibility and run history rewind

An explicit resume reads the run's `config.toml` and saved prompt copies, not
today's `run.toml` or the original prompts. Only the current snapshot schema
is supported. Explicit CLI overrides still apply. The method and effective
training settings must match. You may change the GPU selection, display controls,
and assessment settings, but not switch between sharded and unsharded training.

Missing required prompt copies or synthetic evaluation data stop resume before
rewind. An independent quality baseline is reusable only when its data, tokenizer
semantics, scorer, prompts, and evaluation conditions match.

After validation, the saved global step in `trainer_state.json` determines what
stays. No `--force` is required.

- The selected checkpoint and measurements through its step remain.
- Later checkpoints, metrics, and quality rounds are removed. Stale assessment,
  preflight, and verification reports are cleared.
- `log.txt` retains earlier diagnostics and appends a resume marker. The live
  line display starts at the continuation; `trlx show RUN_DIR` and the TUI
  include the retained history.

### Working with adapters

Use the base on which the adapter was trained. For an adapter trained on a
previous merge, that merge is the base. Loading a different model class can
leave adapter weights unattached even if the checkpoint opens successfully.
[Verify the checkpoint](#verifying-saved-artifacts) before relying on it.

### Merging adapters into standalone models

```sh
trlx merge --base MODEL --adapter RUN_DIR/checkpoint-100 --out merged-model
```

The command selects the base class from model metadata, checks the loaded
adapter, and writes the merged weights. For a base that needs its own model
code, pass `--trust-remote-code` if you trust that code. Use
`--no-trust-remote-code` to forbid it. Omitting both uses the library default.
Keep the original run for metrics, diagnostic evidence, and resumption.

### Precision-preserving staged training

A small adapter update can round away when added to a 16-bit weight. Saving
each intermediate merge at 16 bits repeats that rounding at every stage.
`trlx merge` computes the sum in float32. The output dtype controls which
precision survives on disk.

| `--save-dtype` | Output | Use |
|---|---|---|
| `auto` (default) | The immediate base checkpoint's dtype | A single merge, or another float32 stage on a float32 base |
| `float32` | Float32 | Keep an intermediate result for subsequent merges |
| `bfloat16` | BF16 | Produce a 16-bit serving model from a float32 chain |

Merge the first adapter in float32. Train the next adapter on that model in
BF16, then merge it into the float32 copy on disk:

```sh
trlx merge --base MODEL --adapter RUN_1/checkpoint-N --out merged-1 --save-dtype float32
trlx kto --model merged-1 --dtype bfloat16 --dataset labeled.jsonl --per-device-train-batch-size 2
trlx merge --base merged-1 --adapter RUN_2/checkpoint-N --out final --save-dtype bfloat16
```

Replace each checkpoint path with the one selected from that run. Loading
`merged-1` in BF16 for training rounds the in-memory weights, not the saved
base. For another intermediate merge, omit `--save-dtype bfloat16` on the
last command: `merged-1` is float32, so the default output is also float32.

Float32 takes twice the storage per weight of a 16-bit model. Allow for the
larger base in GPU memory during a float32 merge and for the output on disk.

### Safe publication and replacement

Use a separate destination when you still need the base or adapter.
**`--force` replaces the entire destination**, including unrelated files.
If the output replaces either input or a directory containing it, the merge
requires disk staging. A separate destination can use `--no-staging` to save
space at the cost of leaving an incomplete model if writing fails.

Review [Output replacement and staging](#output-replacement-and-staging)
before overwriting an existing model.

## Interactive and agent-assisted dataset authoring

Use the browser to compare candidate answers side by side. Use the stateless
CLI to generate and save examples from scripts. For source-backed examples
that need editing and review, the repository provides an agent-assisted workflow.

In all three workflows, generation and saving are separate decisions. The model
can see more material while generating an answer than the training row will
contain.

### Interactive authoring environment

From the repository root:

```sh
python -m dataset.cli ui --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser. Both host and port are required.
You control access to the server and the files it can write.

1. Enter a user prompt and, optionally, a system prompt. Configure at least two
   output cards with their own endpoint, model, and optional API key.
2. Enable only the sampling overrides you want to send. Each card starts with
   a 120-second timeout and two retries. Select **Generate** to compare replies.
3. Edit the reasoning or answer as needed. Choose reasoning, answer, or both,
   then select **Add to dataset** on each card you want to keep.
4. Review the pending collection and select **Save dataset**. A relative
   `.jsonl` path resolves on the server, not on the browser's machine.
   The parent directory must exist.

Adding a candidate captures the user prompt **as it reads when you add it**.
Later edits do not change pending rows. The system prompt is excluded.
Omitting reasoning leaves out its field. Omitting the answer leaves an empty
assistant message.

The browser stores the prompts, edited responses, pending rows, endpoint settings,
and API keys in local storage for that origin. A successful save clears submitted
rows. A failed save leaves them pending. Use one writer per destination, including
saves from scripts.

### Building reusable conversation contexts

Build the conversation once, in the same JSON messages format used by
[`--context-file`](#reusable-conversation-contexts). The file itself is the
workspace. Add messages from stdin, a file, or inline text:

```sh
dataset context create context.json
dataset context add context.json --role user < research-question.txt
dataset context add context.json --role assistant --content-file analysis.txt
dataset context add context.json --role user --text "Check that against the manual."
```

#### Constructing tool calls and supplying results

To represent a tool exchange, supply the tool name, its arguments, and the
result you already obtained:

```sh
dataset context tool context.json --name read_file --arg 'path=manual.md' --content-file manual.md
```

The builder records the call and the supplied result as messages. It does not
execute the named tool, retrieve the file named by `--arg`, or query an endpoint.
Here `--content-file` supplies the result. For source-backed authoring, keep the
provenance of that result.

#### Inspecting and validating a context

```sh
dataset context outline context.json
dataset context show context.json 3 --count 2
dataset context validate context.json
```

Use the outline to locate the messages you want to inspect without printing
the whole conversation. Validate the file before reusing it. Edits use staged
replacement; serialize changes to the same file.

### Stateless command-line authoring

`generate` and `save` work without the web server. Each reads one JSON object
from stdin, writes JSON to stdout, and sends progress and errors to stderr.
Keep those streams separate when capturing results.

```sh
python -m dataset.cli generate --context-file context.json <<'JSON'
{"endpoint":"http://localhost:8000/v1","model":"served-model","user":"Explain this.","system":"","sampling":{},"timeout":3600,"retries":0}
JSON
```

Replace the endpoint and model with your own. Omit `--context-file` for an
independent prompt. When supplied, the file's messages go between the optional
system prompt and the user prompt. The context must be a file, not a field in
the input JSON.

`endpoint`, `model`, `user`, `sampling`, `timeout`, and `retries` are required.
An empty `sampling` object sends no overrides. For authentication,
`"api_key":"API_KEY"` names an environment variable.

Generation returns `answer` and `reasoning` without saving either. After review,
send the selected text to `save`:

```sh
python -m dataset.cli save <<'JSON'
{"path":"examples.jsonl","examples":[{"messages":[{"role":"user","content":"Explain this."},{"role":"assistant","content":"Edited answer"}],"reasoning":"Edited reasoning"}]}
JSON
```

Save exactly one user message followed by one assistant message. Exclude the
system prompt and context. Put reasoning in a separate top-level string with
no added delimiters. Omit it for answer-only rows. For reasoning-only rows,
keep the assistant message with empty content.

The result reports `added` and `duplicates`. Exact duplicate detection includes
the presence and content of reasoning. Saves preserve existing bytes and append
unique examples through staged publication without `--force`. The parent
directory must exist. The caller can run independent generations concurrently
but must serialize saves to the same file.

### Agent-assisted authoring

The goal is a self-contained example in the target model's own words.
Ask the agent to follow `DATASET-AUTHORING.md` in the source checkout. It reads
`dataset-authoring.toml` and confirms the endpoint, model, destination, sequence
limit, and tokenizer and scoring probes.

Agree on the topic, batch size, likelihood acceptance policy, use of context,
and reviewer arrangement. Approving the scenarios authorizes generation and
editing for the batch. Saving still requires approval of each finished row.

#### Source extraction and authoring tools

The `authoring/` scripts run from the checkout. Source extraction requires the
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

The scoring probes use the endpoint's tokenizer and completions API. Their token
counts and scores describe the training example only when the rendering matches
the training template.

#### Context-assisted generation

Use a research conversation to give the target model the material it needs
without placing that material in the saved user prompt. Store reusable messages
in `contexts/NAME.json` with a description in `contexts/NAME.txt`.

Before generation:

1. Trace every supplied tool result to an actual retrieval or execution and
   record its location.
2. State the case for and against the material being sufficient. Resolve the
   challenge as `READY` or `NOT READY`. Proceed only when ready.
3. Render the conversation and prompt with the generation reserve. Check that
   they fit the model's context window.

Keep the original response unchanged for comparison. The saved example must
make sense without the research conversation.

#### Editing, likelihood scoring, and adversarial review

Repair defects such as factual errors, contradictions, grammar problems,
drafting residue, and references to context the reader will not have. Apply
each literal edit once against the untouched text. Preserve sound reasoning.

Count the complete rendered training example, not just the answer. If the
reasoning misses the point or the prompt asks too much, improve the context
or narrow the prompt and regenerate. Otherwise, if the row exceeds the budget,
shorten the end of the answer rather than cutting sound reasoning.

Compare mean token log-probabilities for reasoning and answer before and after
editing. A second comparison holds the preceding context fixed to isolate the
effect of changing the answer's wording. Enforce the agreed acceptance threshold.
An adversarial reviewer compares the original and edited reasoning against
the editing rules. A `REVISE` ruling requires another revision.

#### Verifying and saving examples

After an `ACCEPT` ruling, present the completed example for approval.
Save only the approved row. Verify that each saved field matches the scored
candidate byte for byte and that all earlier rows remain unchanged. To train
on the separate reasoning field, see [Reasoning supervision](#reasoning-supervision).

## Practical workflows

These workflows combine commands across the toolkit. Start with the
[generated configuration](#initialize-the-environment) unless you already
have one. Replace uppercase names with your inputs and use new output paths.
For a command's options, see the [command reference](#command-reference).

### Tutorial index

| Start with | Goal | Workflow |
|---|---|---|
| A text corpus | Continue pretraining and measure held-out loss | [Corpus to checkpoint](#continue-pretraining-on-a-text-corpus-and-evaluate-the-result) |
| Two sets of answers to the same prompts | Train on paired preferences | [DPO](#build-a-preference-dataset-and-train-on-it) |
| Prompts and a criterion for good answers | Train on the model's own responses | [Generated KTO](#improve-model-behavior-with-generated-kto-data) |
| A model near the GPU memory limit | Find a viable placement and batch size | [Constrained memory](#configure-and-validate-a-training-run-on-constrained-gpu-memory) |
| Two training stages | Keep intermediate precision and export a serving model | [Successive adapters](#train-successive-adapters-and-publish-a-standalone-model) |
| Two configurations | Compare them on the same examples | [Run comparison](#evaluate-and-compare-training-results) |

For a single operation, go directly to [conversational SFT](#example-fine-tune-a-model-on-conversational-data),
[reasoning-only loss](#example-train-exclusively-on-reasoning-with-sft),
[scheduled token weights](#example-decay-prompt-token-weights-during-training),
[SFT replay](#example-specialize-a-model-with-sft-replay),
[question and answer generation](#example-generate-questions-and-answers-from-source-documents),
[rejudging saved responses](#example-rejudge-saved-responses-without-resampling),
or [configurable rewards](#example-train-against-configurable-rewards).

### Continue pretraining on a text corpus and evaluate the result

Start with two text files. Put the documents you want to hold out in
`heldout.txt` **before** chunking. Splitting after chunking can put adjacent
passages from the same document on both sides.

```sh
dataset cpt train.txt --tokenizer MODEL --max-tokens 1024 --out train.jsonl
dataset cpt heldout.txt --tokenizer MODEL --max-tokens 1024 --out eval.jsonl
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl --max-length 1024
```

Both files use the training tokenizer to enforce the same chunk limit. At review, inspect
any rows that will lose tokens. Compare the final `eval_loss` with step zero.
Reuse `eval.jsonl` for later runs.

If you need every document for training, use [summary-based evaluation](#synthetic-evaluation-for-continued-pretraining)
instead. It measures likelihood on summaries of the training material, not
on unseen documents.

### Build a preference dataset and train on it

Prepare `chosen.jsonl` and `rejected.jsonl` as conversations ending in assistant
answers. Each prompt should have one answer in each file. Use the same system
instructions on both sides: `pairs` matches on user turns, not system messages.
Reserve separate prompts in `eval-chosen.jsonl` and `eval-rejected.jsonl`.
The example samples five training pairs for inspection.

```sh
dataset pairs chosen.jsonl rejected.jsonl --strict --out train-pairs.jsonl
dataset pairs eval-chosen.jsonl eval-rejected.jsonl --strict --out eval-pairs.jsonl
dataset sample train-pairs.jsonl --n 5 --seed 42 --out inspect-pairs.jsonl
```

Inspect `inspect-pairs.jsonl`. Check that the answers address the same request
and that `chosen` is consistently the preferred one. `--strict` catches unmatched
rows, not reversed preferences.

```sh
trlx dpo --model MODEL --dataset-train train-pairs.jsonl --dataset-eval eval-pairs.jsonl
```

Compare the chosen and rejected rewards as well as their margin. Then sample
the resulting model on new prompts to see whether the preference carries over.

### Improve model behavior with generated KTO data

Suppose you want support replies that give the reader a concrete next step.
Start with varied requests in `prompts.jsonl`, one string `prompt` per row.
Serve the training checkpoint at `ENDPOINT`. Save this Yes/No question as
`actionable.prompt` beside `run.toml`:

```text
Does this reply give the reader a specific action they can take?
Answer Yes or No.

{text}
```

The judge sees the answer, not the original request. This tests whether the
reply gives an action, not whether the action solves the user's problem.

```sh
dataset responses prompts.jsonl --out replies.jsonl --endpoint ENDPOINT --n 4 --max-tokens 512
trlx kto --model MODEL --sample-chat --samples-file replies.jsonl --eval-fraction 0.1 \
  --per-device-train-batch-size 2 --judge --judge-endpoint JUDGE_ENDPOINT \
  --judge-prompt actionable.prompt --n-judges-per-sample 3 --judge-max-tokens 256 \
  --judge-concurrency 4 --judge-timeout 120 --judge-retries 2
```

At review, inspect `kto-labelled.txt` in the run directory. Check examples of
both labels and look for disagreements. Split verdicts enter neither dataset.
The training split needs both desirable and undesirable responses.

Press Enter to train or `q` to keep the data without training. If the rubric
needs work, edit it and repeat **only the second command**. That keeps the
responses fixed while you compare labels. After training, test on new requests
and inspect whether the proposed actions are actually useful.

### Configure and validate a training run on constrained GPU memory

First determine whether memory runs out while loading weights or while
processing a batch. Reducing the batch size cannot make a model's weights
fit. For two visible GPUs, start with one example per worker:

```sh
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy auto \
  --per-device-train-batch-size 1 --gradient-accumulation-steps 8
```

Read the reported strategy and the preflight results. Standalone `trlx check`
loads on one GPU, so it cannot validate a model that only fits across both.

| Observation | What to check next |
|---|---|
| Weights exceed one GPU and the model declares CPU parameters | For LoRA, check whether [CPU placement](#architecture-aware-parameter-placement) leaves room on each GPU and enough host RAM for both copies. |
| FSDP fits its shards but fails gathering a large layer | For SFT, inspect the per-GPU assignments with [model parallelism](#model-parallelism). Each indivisible unit must still fit. |
| Weights load, but a long batch fails | Check sequence lengths and padding in `log.txt`. At the next startup review, inspect what a shorter `--max-length` would remove. |

The command above gives 16 examples per full update with two workers. Moving
to one model-parallel worker gives eight. To retain 16 at the same microbatch
size, set `--gradient-accumulation-steps 16` on that launch.

### Train successive adapters and publish a standalone model

Use SFT to teach a response format, then DPO to refine preferences between
answers in that format. This example assumes LoRA, BF16 training support, and
enough memory and disk space for a float32 intermediate model.

```sh
trlx sft --model MODEL --dataset conversations.jsonl
trlx merge --base MODEL --adapter SFT_CHECKPOINT --out stage-one --save-dtype float32
```

Replace `SFT_CHECKPOINT` with the selected `checkpoint-N/` directory from the
first run. Evaluate the merged model and prepare preference pairs for the
behavior you still want to change.

```sh
trlx dpo --model stage-one --dtype bfloat16 --dataset pairs.jsonl
trlx merge --base stage-one --adapter DPO_CHECKPOINT --out serving-model --save-dtype bfloat16
```

Use the second run's adapter for `DPO_CHECKPOINT`. Its base is `stage-one`,
not `MODEL`. The second training run uses BF16 in memory but leaves the
float32 base on disk for the final merge. Test `serving-model` against both
the format requirement and the preference task. Keep both run directories
if you need to resume or select a different checkpoint.

### Evaluate and compare training results

To compare two learning rates, hold the starting model, training rows,
evaluation rows, and benchmark fixed. Use a separate QA benchmark with
`prompt` and `answer` fields. Start both runs from the same base:

```sh
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl \
  --quality-checks --quality-preset qa --quality-dataset qa.jsonl --learning-rate 5e-5
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl \
  --quality-checks --quality-preset qa --quality-dataset qa.jsonl --learning-rate 1e-4
```

Record the two directories printed at startup. Use `trlx show RUN_A` and
`trlx show RUN_B` to compare results at the same optimizer step.

1. Check the step-zero measurements and both `config.toml` snapshots. Investigate
   unexpected baseline differences before attributing a change to the learning rate.
2. Compare held-out loss with QA exact match and token F1. They answer different
   questions: did the examples become more likely, and did the answers improve?
3. Inspect `quality.jsonl` for questions where the runs disagree. Separate
   incorrect answers from cutoffs and scoring failures.

A single comparison tells you what happened in these runs. If the difference
is small, repeat the comparison before treating it as a reliable effect.

## Command reference

Replace uppercase names with your inputs. For all options, defaults, and
constraints, use `trlx COMMAND --help` or `dataset COMMAND --help`. For
method-specific validation options, use `trlx check METHOD --help`.
Each example is a separate invocation. Change output paths before reusing them.

### Training commands

| Task | Command |
|---|---|
| [Supervised fine-tuning or continued pretraining](#supervised-fine-tuning-and-continued-pretraining-sft) | `trlx sft --model MODEL --dataset DATA` |
| [Paired preferences](#direct-preference-optimization-dpo) | `trlx dpo --model MODEL --dataset PAIRS` |
| [Labeled responses](#kahnemantversky-optimization-kto) | `trlx kto --model MODEL --dataset LABELED --per-device-train-batch-size 2` |
| [Reward model](#reward-modeling) | `trlx reward --model MODEL --dataset PAIRS` |
| [Group-relative rewards](#group-relative-policy-optimization-grpo) | `trlx grpo --model MODEL --dataset PROMPTS --reward-json --vllm-server-base-url SERVER` |
| [Leave-one-out rewards](#reinforce-leave-one-out-rloo) | `trlx rloo --model MODEL --dataset PROMPTS --reward-json --vllm-server-base-url SERVER` |
| [Distillation](#distillation) | `trlx distillation --model MODEL --dataset PROMPTS --teacher TEACHER` |

The GRPO and RLOO examples reward valid JSON. Choose a [reward](#built-in-reward-functions)
for your task and start the [TRL server](#configuring-the-generation-server)
on separate GPUs.

### Configuration and inspection

| Task | Command |
|---|---|
| Create defaults and prompt files | `trlx init` |
| Initialize a named configuration | `trlx init --out experiment.toml` |
| Inspect a setup without training | `trlx check sft --model MODEL --dataset DATA` |
| Check another configuration | `trlx check sft --config experiment.toml --model MODEL --dataset DATA` |
| List trainer options without loading a model | `trlx sft --help` |

See [Configuration and per-run overrides](#configuration-and-per-run-overrides)
for precedence and [Output replacement and staging](#output-replacement-and-staging)
before replacing edited files.

### Run management

| Task | Command |
|---|---|
| Start with a full-screen display | `trlx sft --model MODEL --dataset DATA --tui` |
| Inspect a running or completed job | `trlx show RUN_DIR` |
| Open the full-screen view | `trlx show RUN_DIR --tui` |
| Change evaluation frequency and base learning rate | `trlx set RUN_DIR --eval-steps 50 --learning-rate 2e-5` |
| Check resume inputs without rewinding | `trlx check METHOD --resume-from-checkpoint CHECKPOINT` |
| [Resume and remove later run history](#resuming-training) | `trlx METHOD --resume-from-checkpoint CHECKPOINT` |

### Evaluation and verification commands

| Task | Command |
|---|---|
| Use a fixed evaluation file | `trlx sft --model MODEL --dataset-train TRAIN --dataset-eval EVAL` |
| Evaluate on summaries generated at startup | `trlx sft --model MODEL --dataset CORPUS --synthetic-dataset-eval --max-length 1024` |
| Generate reusable summaries from text rows | `dataset eval-build CORPUS --out eval.jsonl --endpoint ENDPOINT --model MODEL --max-tokens 1024` |
| Add a QA benchmark | `trlx sft --model MODEL --dataset DATA --quality-checks --quality-preset qa --quality-dataset HELDOUT` |
| Verify a checkpoint against its base | `trlx verify CHECKPOINT --base BASE` |

See [Benchmark presets and required data](#benchmark-presets-and-required-data)
for the other tasks. Verification checks artifacts, not answer quality.

### Model and adapter operations

| Task | Command |
|---|---|
| Full fine-tuning instead of LoRA | `trlx sft --model MODEL --dataset DATA --no-lora` |
| Select two visible GPUs | `trlx sft --model MODEL --dataset DATA --gpus 0,1` |
| Generate replay examples locally | `trlx replay-build --model MODEL --prompts PROMPTS --out replay.jsonl --max-tokens 256` |
| Merge in the base checkpoint's dtype | `trlx merge --base BASE --adapter ADAPTER --out merged` |
| Keep a float32 intermediate model | `trlx merge --base BASE --adapter ADAPTER --out intermediate --save-dtype float32` |
| Export BF16 weights | `trlx merge --base BASE --adapter ADAPTER --out final --save-dtype bfloat16` |

### Dataset preparation and transformation

File extensions select JSONL, JSON array, CSV, or Parquet. CSV cells are
strings. Use JSONL or Parquet for nested messages.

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

### Sampling, judging, and scoring commands

| Task | Command |
|---|---|
| Generate questions and answers from a document | `dataset chat source.txt --questions-endpoint ENDPOINT --questions-model MODEL --n 3 --max-tokens 1024 --out chat.jsonl` |
| Generate four chat responses per prompt | `dataset responses PROMPTS --endpoint ENDPOINT --n 4 --max-tokens 2048 --out replies.jsonl` |
| Apply a Yes/No rubric to saved completions | `dataset judge DATA --name strict --prompt strict.prompt --endpoint ENDPOINT --n 3 --max-tokens 256 --out judged.jsonl` |
| Score preferred and rejected text | `dataset stats PAIRS --columns chosen,rejected --model MODEL` |

To use generated responses for training, see [Generated KTO data](#improve-model-behavior-with-generated-kto-data).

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

The two stdin requests have [different JSON formats](#stateless-command-line-authoring).
Generation does not save a row.

### Supporting utilities and repository scripts

| Task | Where to start |
|---|---|
| Inspect GPU utilization and running processes | Run `recover-gpu` without arguments. See [Recovering stuck GPU activity](#recovering-stuck-gpu-activity) before targeting a device. |
| Inspect proposed corpus repairs | `python scripts/clean_text.py source.txt --min-line-chars 10 --dry-run` |
| Select examples by rule, form, or defect | [Dataset selection scripts](#identifying-and-correcting-prose-defects) |
| Load a custom prose penalty | [Python reward functions and rewards.py](#implementing-custom-rewards) |
| Extract sources, score edits, review, and save examples | [Authoring scripts](#source-extraction-and-authoring-tools) |

`recover-gpu` is an installed command. Run the repository scripts from the
source checkout.

## Technical documentation and research

Use the specifications to check required behavior and the experiment reports
to see how particular models behaved under the recorded conditions.

### Functional specification

[LMET functional specification](SPEC.md) defines the behavior of `trlx`,
`dataset`, and `recover-gpu`, including configuration precedence, data formats,
distributed execution, error handling, and output replacement.

### Model-specific engineering and experimental findings

| Document | What to look for |
|---|---|
| [Qwen4 MoE](QWEN4-MOE.md) | GPU placement measurements, native tokenization, assistant masks, LoRA targets, and limits on sequence packing |
| [Granite KTO pipeline](KTO-PIPELINE.md) | Checkpoint lineage, dataset construction, judge agreement, unsuccessful experiments, and gaps in the run records |
| [Gemma 4 gradient spikes](GEMMA4-GRADIENT-SPIKES.md) | Checkpoint replay, layer-by-layer comparisons, precision tests, and unresolved questions. The report describes how to recreate the diagnostic probes; they are not packaged tools. |

### DeepSeek full-parameter quantization-aware training with NeMo AutoModel

[DeepSeek-V4-Flash-0731 QAT specification](SPEC-deepseek.md) describes a
separate project built on NeMo AutoModel. It specifies how to train selected
weights on the source model's FP4 and FP8 quantization grids, preserve frozen
tensors, and verify the exported checkpoint against the source and saved
probe outputs.

This is not a `trlx` training method. The
[native DeepSeek-V4 message encoder](#model-compatibility-and-native-message-encoding)
in `trlx` handles conversation formatting, not quantization-aware training.
