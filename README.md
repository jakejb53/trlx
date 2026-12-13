# Language Model Engineering Toolkit

**Fine-tune language models from the command line without writing a Python training script.**

`trlx` runs [seven Hugging Face TRL trainers](#supported-training-methods) from a
common configuration. After [setup](#start-here), a supervised fine-tune takes
one command:

```sh
trlx sft --model MODEL --dataset examples.jsonl
```

That command checks the examples, shows you which ones will be truncated,
selects a training strategy for the available GPUs, and evaluates the starting
model on held-out data before the first update. By default it trains a LoRA
adapter and checks that the saved adapter loads back onto the base model.

The companion `dataset` command works independently of TRL. Use it to build
examples from documents, [compare answers from different models](#interactive-dataset-authoring),
or [sample and judge responses](#sampling-and-judging-saved-responses) without
starting a training job.

## Features

### Preference training from a file of prompts

You may have thousands of questions your users asked and no collection of
good answers. [`trlx kto`](#tutorial-generated-kto-data) can sample several
answers per question, apply rules you specify, and send the remaining answers
to a judge. You can inspect every label, change the rules, and try again on
the same answers. When you train, all answers to a question stay on the same
side of the training/evaluation split.

### Fine-tuning one skill while retaining another

Suppose you're teaching a model to write SQL and want to keep its ability
to explain code. [Replay](#preserving-behavior-replay) lets you record its
explanations before training and mix them into the SQL examples. You can
also penalize changes to the full next-token distribution, including the
probabilities of alternatives the model didn't choose.

### When the model fits but the first forward pass fails

Sharding the 104.24 GiB of BF16 weights of [Qwen4-35B-A3B](#qwen4-moe-on-two-95-gib-gpus)
across two 95 GiB GPUs left too little room to gather a single layer.
Most of that layer was a lookup table. Running the lookup on the CPU left
66.09 GiB of weights on each GPU, enough to train with two data-parallel
workers without quantizing the model.

## Contents

- [Start here](#start-here) and [installing updates](#installing-updates)
- [Supported training methods](#supported-training-methods) and [reinforcement learning with rewards](#reinforcement-learning-with-rewards)
- [Concepts](#concepts): [preserving behavior](#preserving-behavior-replay), [what evaluation measures](#evaluation-what-each-option-measures), [the run lifecycle](#the-run-lifecycle)
- [Start the web UI and author datasets interactively](#interactive-dataset-authoring)
- [Author through the CLI](#stateless-cli-authoring) and [author datasets with an agent](#agent-assisted-dataset-authoring)
- [Prepare datasets](#dataset-cheat-sheet), [generate examples](#tutorial-endpoint-generation-and-credentials), or [sample and judge responses](#sampling-and-judging-saved-responses)
- [Choose a trainer](#training-cheat-sheet) and [configure runs](#tutorial-temporary-and-persistent-settings)
- [Train on reasoning](#sft-reasoning-supervision), [weight prompt and response tokens](#weighted-loss), [use rewards](#tutorial-rewards), [generate KTO data](#tutorial-generated-kto-data), and [mix replay data](#tutorial-sft-replay)
- [Configure LoRA and GPUs](#tutorial-lora-memory-and-gpus) and [fine-tune Qwen4 MoE](#qwen4-moe-on-two-95-gib-gpus)
- [Choose evaluation data](#tutorial-evaluation-and-data-sources) and [run quality checks](#settings-assessment-and-independent-quality-checks)
- [Validate a setup](#validation-before-and-after-training) and [monitor or stop training](#monitoring-cancellation-and-failures)
- [Resume, inspect, and merge results](#tutorial-checkpoints-resume-and-results)
- [Customize prompt files](#prompt-files) and [control output replacement](#output-replacement-and-staging)
- [Further reference and technical reports](#further-reference)

## Start here

Activate the Python environment you intend to use. It needs Python 3.11+ and a
PyTorch build suitable for your CUDA setup; training needs a visible CUDA GPU.
From the repository root, install and start:

```sh
python -m pip install .
trlx init
trlx sft --model MODEL --dataset DATA
```

`init` also creates `prompts/` beside its output config. Existing config or generated
prompt files require `--force`, which resets their contents, including edited prompts.
Other files, including an operator-authored `llm-judge.prompt`, are preserved.
For an existing installation, see "Installing updates" below.

Replace `MODEL` with your model directory or model ID, and `DATA` with a dataset file
or `org/name:split`. For SFT, data needs `messages`, `text`, or `prompt` + `completion`.
The default split requires at least two rows. See the method/data cheat sheet below.

`init` writes `run.toml` once for your environment and all seven training methods.
It enables LoRA, holds out 10% of the data for evaluation, and supplies training
defaults. No config editing is required. Training reads `./run.toml` automatically,
runs one epoch by default, and saves each run in its own directory under `runs/METHOD`.
For example: `runs/sft/20260920-1--qwen-qwen3.8-27b--chunks/`. Training prints the actual
directory at startup; use that path wherever `RUN_DIR` appears below.

For a new run on an existing dataset, training first inspects the model metadata and tokenizer
and scans every effective dataset row. It prints tuning settings and an assessment with
supporting evidence. Press Enter to load weights and continue, or `q` to quit before run files
change. [Generated KTO data](#tutorial-generated-kto-data) is saved before this review, so
you can quit and keep the samples and labels. When the assessment reports rows that will lose tokens,
the prompt also offers `v` to list them and `v N` to print one in full with the truncation point
marked. Metadata/data downloads and library cache writes can occur first.
This review also applies to `--tui` and resume. EOF or failed review I/O stops startup with an error;
`--force` does not skip the review. Quit and relaunch with different overrides to change settings.

**CLI options change one run. Editing `run.toml` changes future runs.**
For example, add `--learning-rate 5e-5` for one run or edit `learning_rate` under
`[methods.sft]` to keep that value. Use `--output-dir runs/experiment` to change the parent
directory for new runs.

```sh
trlx show RUN_DIR
trlx --help
trlx sft --help
dataset --help
```

Help lists commands, options, defaults, constraints, and examples; it needs no
config, model, dataset, or GPU. The next section explains what the methods and tools
do; the sections after it are reference and optional tuning.

## Concepts

### Supported training methods

Hugging Face TRL supplies the trainers. Choose the method by the data you have and
the feedback you can give the model. The same `run.toml` holds shared defaults and
method-specific settings; command-line overrides apply to one run.

| Method | Learns from | Row columns | Producing the data |
| --- | --- | --- | --- |
| `sft` | Example answers | `messages`; or `text`; or `prompt` + `completion` | `dataset chat` from documents, `dataset cpt` from raw text, the authoring UI or agent, `dataset convert` from existing data |
| `dpo` | Which of two answers to a prompt is better | `prompt`, `chosen`, `rejected` | `dataset pairs` from two `messages` datasets, for example `trlx replay-build` from two models |
| `kto` | Whether a single answer is acceptable | `prompt`, `completion`, boolean `label` | `dataset fields --add 'label=True'` on existing rows, or [generated by `trlx kto`](#tutorial-generated-kto-data) from prompts |
| `reward` | Same preferences as `dpo` | `prompt`, `chosen`, `rejected` | Same as `dpo` |
| `grpo`, `rloo` | A score for each answer the model generates | `prompt`, plus any column a reward reads (e.g. `answer`) | Prompts only; `dataset sample` from a larger set, or `dataset pairs` on one input and keep the prompt |
| `distillation` | A teacher model's token probabilities | `prompt` | Any prompt dataset, plus `--teacher` |

**SFT** teaches the model to reproduce the target tokens in your examples.
Choose it when you have the answers you want. You can [train on reasoning](#sft-reasoning-supervision)
without training on the final answer, or [give prompts less weight](#weighted-loss)
than responses. A narrow fine-tune can also change how the model answers unrelated
prompts; see
[preserving behavior](#preserving-behavior-replay). Watch `loss`, `eval_loss`, and
`mean_token_accuracy`.

**DPO and KTO** teach from judgments instead of answers. DPO needs pairs for the same
prompt and learns from the contrast between them; KTO needs single answers labelled
desirable or not and needs no pairing. Both compare the training model against a frozen
reference copy of itself (with LoRA, the same model with adapters disabled), so no
reward model is involved. They work best when the answers are close to what the model
already produces: preflight warns when the mean per-token log-probability of the data
under the starting model is below `[preflight].offpolicy_logp_per_token`, which means
the model is being asked to prefer text it would not have written. For DPO, watch
`rewards/accuracies` (how often chosen beats rejected) and `rewards/margins`. For KTO,
watch `eval_rewards/margins`, the gap between the implied rewards of desirable and
undesirable rows, with `eval_rewards/chosen` and `eval_rewards/rejected`. The KTO loss
stays near half the class weights while the model is close to the reference, so it
shows little.

Read the two rewards separately. A widening margin can mean the model is less
likely to give the rejected answer without being any more likely to give
the preferred one. In one [Granite training phase](KTO-PIPELINE.md), the
preferred continuations gained 5 nats per row while the rejected samples
lost 44. To check what changed in practice, [sample the model](#sampling-and-judging-saved-responses)
on prompts it didn't train on.

**Reward** trains a scorer, not a chatbot: the model's sequence-classification head
learns to give `chosen` a higher score than `rejected`. The checkpoint must provide
that class. Use the result as a learned reward for `grpo`/`rloo` by passing its path to
`--reward`, or to rank candidate answers.

**GRPO and RLOO** improve the model against reward functions you choose, with no
example answers. These trainers need a generation server throughout training.
The next section explains how they work and what makes them succeed or stall.

**Distillation** is on-policy: the student generates completions to the prompts, and
at every position is trained toward the teacher's next-token distribution rather than
toward one sampled answer. That carries much more signal per token than SFT on
teacher outputs. The teacher is loaded alongside the student with the `[teacher]`
settings and must fit in memory with it.

### Reinforcement learning with rewards

One GRPO or RLOO step:

1. For each prompt in the batch, the model samples `num_generations` completions
   through the TRL vLLM server. The trainer pushes its updated weights to the server
   after every optimizer step, so sampling is always from the current policy. That
   per-step weight sync is why stock vLLM cannot be used.
2. Every function in `[rewards].funcs` scores every completion. Scores are combined
   with each entry's weight (`--reward-weight`, 1.0 unless set) into one reward per completion.
   Each function is also logged separately as `rewards/<name>`.
3. Rewards become advantages within each prompt's group. GRPO subtracts the group mean
   and divides by the group standard deviation; RLOO subtracts the mean of the other
   completions. There is no separate value network.
4. A clipped policy-gradient loss reinforces completions with positive advantage and
   suppresses those with negative advantage. `beta` adds a KL penalty toward the
   starting model (`0` for GRPO and `0.05` for RLOO in TRL's defaults).

What follows from step 3 is the thing to design around: **the reward has to distinguish
completions of the same prompt.** If all score alike, the group supplies no preference
signal for that step. A separate KL penalty can still contribute to the gradient.
Consequences:

- Under the GRPO normalization above, multiplying every reward by the same positive
  factor has little effect. The relative weights of different rewards matter.
- Build the prompt set from prompts near the model's current ability. Sample the base
  model with `trlx replay-build`, run your scoring offline, and keep prompts with
  mixed outcomes. For this purpose a hundred diverse prompts beats a thousand from one
  domain: prompts are revisited across epochs with fresh samples, so repetition is not
  the memorization risk it is in SFT, but prompts that never trigger the behavior you
  are shaping contribute nothing.
- A negative `--reward-weight` turns a match into a penalty. Because a
  constant reward across a group is inert, a single penalty reward is surgical: it
  pushes only on prompts where the behavior appears and leaves everything else to the
  KL and clipping constraints. The model learns to avoid the pattern as written, so
  expect paraphrases and broaden the pattern between runs.

  ```sh
  trlx grpo --model MODEL --dataset prompts.jsonl --vllm-server-base-url http://localhost:8000 \
    --reward-regex '(?i)\b(as an ai|it depends|great question)\b' --reward-weight -1.0
  ```

- Budget for generation. Each step needs several completions per prompt and
  gives one scalar reward per completion. SFT gets a target at each supervised
  token. Even a short RL run can spend most of its time generating answers.
- The model optimizes the literal function. If a reward can be satisfied by a shortcut
  (empty answers for a length window, keyword stuffing for `phrases`), the model will
  find it. Combine a quality reward with the constraint reward so groups keep variance
  after the constraint is met.

Watch `reward` (rising), `reward_std` (nonzero: the signal is present),
`kl` (bounded: the policy has not run away), `completions/mean_length` (not collapsing),
and the per-function `rewards/<name>` series to see which objective is moving.
The available reward functions and their arguments are in [Tutorial: rewards](#tutorial-rewards).

### Preserving behavior (replay)

A fine-tune changes the weights, and the weights serve every prompt. Training on a
narrow dataset therefore shifts answers to prompts that were never in it. Replay
counters this with the model's own earlier answers:

1. `trlx replay-build` samples the base model, greedily, on prompts representative of
   the behavior you want kept, and writes them as a `messages` dataset.
2. `trlx sft --replay-dataset replay.jsonl --replay-fraction 0.2` mixes those rows into
   training so that the given share of each epoch is the model being trained toward
   what it already said. Replay rows must have the same columns as the training data
   and never enter evaluation.
3. With ordinary replay, the target at each position is the token the model chose.
   Suppose it originally gave two alternatives almost equal probability. It can
   still produce the same answer after training while assigning almost no probability
   to the alternative. A positive `--replay-kl-coef` penalizes that change too.

The penalty is the exact forward KL divergence from the original model to the
training model over the full vocabulary at each supervised assistant position
in replay rows. The trainer logs it as `replay_kl`. With LoRA it gets the original
distribution by disabling the adapters. A full fine-tune keeps a second, frozen,
unsharded model on each rank.

This requires logits. Omit `loss_type` so `trlx` can select `nll` instead of
the default `chunked_nll`, and disable `use_liger_kernel`, `packing`, and
`padding_free`. With a coefficient of zero, replay just mixes rows.

In `grpo`/`rloo`, `beta` plays the same role toward the starting model; there is no
separate replay mechanism because RL already samples from the policy itself.

### Evaluation: what each option measures

| Option | Measures | Use when |
| --- | --- | --- |
| Held-out split (`eval_fraction`, default 10%) | Loss on rows of the same distribution the model did not train on | Default; you have one dataset and want to see generalization and over-fitting |
| Separate file (`--dataset-eval`, built with `dataset split`) | Same, with a fixed file reused across runs and comparable between them | Comparing runs, or grouping by `--key` so near-duplicates do not leak |
| `dataset eval-build` summaries | Loss on fixed, model-written summaries of the training chunks | Continued pretraining (`text` rows), when you want to train on every source document and evaluate on different wording |
| Synthetic evaluation (`--synthetic-dataset-eval`) | The same as `eval-build`, generated by the model being trained at run start and saved in the run directory | CPT without a separate endpoint step; costs generation time inside the run |
| Independent quality checks (`[assessment]`) | Task scores on a separate benchmark: QA accuracy, classification, multiple choice, JSON validity, judged instruction following or writing | You need to know whether the model got better at a task, not only whether loss fell |
| Checkpoint verification (`trlx verify`) | Artifact integrity: loads, adapter attached, chat template unchanged | Always; it is automatic after training |

Every fresh run with evaluation enabled evaluates at step zero before any update, so
every later number has a baseline. The line display shows each loss with its change
from the previous row and from that baseline. Lower loss on a summary tells you
the model assigns higher probability to that wording. To check whether it can
answer questions about the source, use a separate QA benchmark. To inspect its
answers on your own prompts, run `trlx replay-build` against the merged model.

### The run lifecycle

`trlx init` runs once per host. It inspects the GPUs and writes `run.toml` with
dtype, batching, LoRA, and evaluation defaults for every method, and `prompts/` with
the templates other commands read. It writes no model, dataset, or reward objective.
Edit `run.toml` only for settings every future run on this host should share.

A training command takes everything run-specific on the command line: model, dataset,
rewards, teacher, and trainer overrides. For a supplied dataset, the settings review
comes before run allocation. When KTO generates the dataset, it needs a place to
save the samples and labels, so it allocates the directory first.

Each run gets `runs/METHOD/YYYYMMDD-N--model--dataset/` with a resolved `config.toml`,
including the chosen GPUs and strategy, and copies of the active prompt files.
Workers read this snapshot, not your `run.toml`. Keep the referenced model and
dataset available for resume.

During training, rank zero appends one record per log step to `metrics.jsonl`, the
only metric source; `log.txt` holds every diagnostic with its source rank; checkpoints
follow the evaluation schedule. `trlx show RUN_DIR` renders the same tables from those
files at any time, from any terminal.

Resume with `--resume-from-checkpoint RUN_DIR/checkpoint-N`. It loads the saved
snapshot and checks any CLI overrides for compatibility. **Resume automatically
removes metrics, checkpoints, and quality rounds after the selected step.**
See [checkpoints and resume](#tutorial-checkpoints-resume-and-results). After training,
verification runs on the final checkpoint; `trlx merge` folds a LoRA adapter into
the base when you need a standalone model.

## Installing updates

Editing or updating the checkout does not update an installed copy of the tools.
With the same Python environment active, run this from the repository root to
refresh the installed code and both commands:

```sh
python -m pip install --force-reinstall --no-deps .
```

This keeps installed runtime dependencies and `run.toml` unchanged. If the dependency
requirements in `pyproject.toml` changed, run the normal installation command first
to update them.

## Dataset cheat sheet

`dataset` works independently of TRL. Files may be JSONL (one object per line), JSON
(an array of objects), CSV, or Parquet. The output extension selects the file format.
CSV cells are strings; use JSONL or Parquet for nested messages. Replacing an existing
output or input requires `--force`. File-transform commands support `--no-staging`
for direct writes. Authoring saves append unique JSONL examples without `--force`
and always stage publication; see [CLI authoring](#stateless-cli-authoring).

```sh
# Convert the file format, or reshape prompt/completion rows into messages.
dataset convert data.json --out data.jsonl
dataset convert prompts.jsonl --to messages --out chat.jsonl
dataset convert chat.jsonl --to prompt-completion --out prompts.jsonl

# Reorder, divide, combine, or sample rows.
dataset shuffle data.jsonl --seed 42 --out shuffled.jsonl
dataset split shuffled.jsonl --fraction 0.9 --out train.jsonl --rest eval.jsonl
dataset mix a.jsonl b.jsonl --fractions 1,0.25 --seed 42 --out mixed.jsonl
dataset sample data.jsonl --n 20 --seed 42 --out sample.jsonl
dataset sample data.jsonl --n 10 --head --out preview.jsonl

# Edit columns or select rows.
dataset fields data.jsonl --add 'length=len(text)' --out sized.jsonl
dataset fields data.jsonl --add 'source="manual"' --out tagged.jsonl
dataset fields data.jsonl --remove unused --rename answer=completion --out edited.jsonl
dataset fields pairs.jsonl --swap chosen=rejected --out swapped.jsonl
dataset filter data.jsonl --where 'label == True' --out positive.jsonl
dataset filter data.jsonl --max-length text=4000 --out short.jsonl

# Chunk plain text, cut prompts with their continuations, build preference pairs, or extract
# prompt/completion rows.
dataset cpt source.txt --max-tokens 1024 --out chunks.jsonl
dataset cpt source.txt --max-tokens 4096 --tokenizer MODEL --out chunks.jsonl
dataset continuations source.txt --prompt-tokens 256 --completion-tokens 512 --out human.jsonl
dataset cut samples.jsonl --max-tokens 512 --out cut.jsonl
dataset clean samples.jsonl --rule quote-char --rule whitespace --out cleaned.jsonl
dataset pairs chosen.jsonl rejected.jsonl --strict --out pairs.jsonl
dataset pairs messages.jsonl --out prompts.jsonl

# Repair syntax, inspect lengths, or score responses with a model.
dataset heal broken.jsonl --out repaired.jsonl
dataset stats data.jsonl
dataset stats pairs.jsonl --columns chosen,rejected --model MODEL

# Sample four new replies per prompt. "dataset sample" selects rows that already exist.
dataset responses prompts.jsonl --out replies.jsonl --endpoint ENDPOINT --n 4 --max-tokens 2048

# Generate question/answer data from text: complete example in the endpoint tutorial.
dataset chat --help
dataset fields --help
```

- `split` takes either `--n` or `--fraction`; `--key COLUMN` keeps groups together
  and may exceed the requested count. It preserves input order.
- `mix` fractions select a share of each input, not a share of the output.
  Sources are concatenated; shuffle afterward to interleave.
- `shuffle --key COLUMN` reorders groups of rows with equal values in that column and keeps
  each group's rows adjacent, in input order: after `mix A B`, the `A` row of a key comes
  directly before its `B` row.
- `fields` and `filter` expressions use column names or `row["column-name"]`;
  `len`, `str`, `int`, and `float` are available. Field operations run in the order
  add, remove, rename, swap. Flags may repeat; all filter conditions must pass.
- Length limits count characters or list items. `cpt`, `chat`, and plain `stats`
  estimate tokens as characters / 3.5; dense text (other scripts, heavy punctuation)
  can run near 2 characters per token and exceed the limit. `cpt --tokenizer MODEL`
  enforces `--max-tokens` exactly with that model's tokenizer, special tokens included.
  `stats --model` loads weights for exact token counts and response log-probabilities.
- `continuations` cuts a text into consecutive `prompt`/`completion` rows; the completion is
  the text that follows the prompt, cut by the rule `trlx kto` applies to sampled completions,
  so human and sampled completions have the same length window and ending. No text is in two
  rows. Add `label` and `ended` with `fields --add`; remove `completion` for a prompt file.
- `cut` shortens the text in `--column` (default `completion`) to at most `--max-tokens` at
  a sentence end, by the rule `trlx kto` applies to sampled completions. Shorter text is
  unchanged and no row is dropped. It adds no column; for KTO data, `trlx kto --samples-file`
  cuts and also sets `ended`.
- `pairs` requires `messages` ending in an assistant turn. Two inputs align by
  user-turn content; unmatched rows are omitted unless `--strict` makes them fatal.
- `heal` reports every repair, may drop a truncated final JSONL row, and writes
  output even when errors remain; remaining errors produce a nonzero exit.
- `clean` applies named cleanup repairs of `scripts/clean_text.py` to one column, for example
  `--rule quote-char --rule whitespace`; it drops no row and no line. `filter --exclude FILE
  --key COLUMN` removes the rows whose key occurs in another file.
  `scripts/select_cleanup_rows.py` picks rows that each have a defect of exactly one of those
  rules, a set number per rule, for a dataset of before/after pairs.
- `scripts/clean_text.py` cleans a plain text corpus before `dataset cpt`: it repairs or
  removes prose defects and has a `--dry-run` that shows every change. See [CPT.md](CPT.md).
- When building preference pairs, look for differences besides the one you intend to
  teach. In the [Granite experiments](KTO-PIPELINE.md), curly quotes appeared in
  30% of the model samples and never in the cleaned human text. A curly quote alone
  identified the sample, regardless of the quality of the writing.
  Four scripts control which differences reach training. Each has `--help`, reports
  counts on stderr, and refuses to replace an output without `--force`.
  - `scripts/rule_gate.py` keeps the rows of a saved file that pass a set of reward rules
    and an optional `--reject` pattern: the rule gate of `trlx kto` for a file.
  - `scripts/balance_forms.py` reduces a prompt file so that reference rows (for example
    human text) hold each named form in a set fraction of the share that model samples
    hold it in.
  - `scripts/match_pairs.py` takes several samples per prompt and keeps, for each prompt,
    the first sample that agrees with the reference row in every named form and, with
    `--start`, in the kind of its first character.
  - `scripts/flaw_pairs.py` takes several samples per prompt and writes pairs of a sample
    with exactly one named flaw and a clean sample of the same prompt, a set number per
    flaw. Both rows are the model's own text, so authorship cannot identify the label.

```sh
# Pairs of a flawed and a clean sample: 128 per flaw, clean rows must also pass a rule.
python scripts/flaw_pairs.py samples.jsonl --key prompt --per-flaw 128 --seed 1 \
  --flaw 'double-hyphen=(?<!-)--(?!-)' --flaw 'brackets=\[[^\]\n]*\]' \
  --reward ./rewards.py:markup --out selected.jsonl
dataset fields selected.jsonl --add 'ended=False' --remove flaw --out pairs.jsonl
dataset shuffle pairs.jsonl --key prompt --seed 1 --out train.jsonl
```

## Training cheat sheet

Choose the method on the training command; there is no method-specific initialization.
[Supported training methods](#supported-training-methods) lists the columns for each.

Conversational columns contain lists of `{role, content}` messages. An SFT JSONL row:

```json
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}]}
```

Models whose architecture registers a bundled Python message encoder do not need a Jinja chat template.
DeepSeek-V4 is detected from its model metadata and uses its native encoding automatically across SFT,
DPO, KTO, GRPO, RLOO, and distillation. Its default training encoding adds no reasoning-effort instruction;
explicit chat-template kwargs remain available for generation requests. `reward` additionally requires the
selected checkpoint to provide a sequence-classification model class, which the base DeepSeek-V4-Flash-0731
checkpoint does not provide. An explicit `chat_template_path` overrides automatic encoding.
This encoder handles messages. The [DeepSeek quantization-aware training project](SPEC-deepseek.md)
uses NeMo AutoModel and is separate from the `trlx` trainers.

For prepared datasets:

```sh
trlx sft --model MODEL --dataset DATA
trlx dpo --model MODEL --dataset DATA
trlx kto --model MODEL --dataset DATA
trlx reward --model MODEL --dataset DATA
trlx distillation --model MODEL --dataset DATA --teacher TEACHER
```

GRPO and RLOO also need an explicit reward and a running generation server;
see "Rewards" below. KTO can generate and label its own data from prompts; see
[generated KTO data](#tutorial-generated-kto-data). Each method creates run subdirectories
under `runs/METHOD` unless overridden.

```sh
# Check the setup without training; accepts the same model/data/trainer overrides.
trlx check sft --model MODEL --dataset DATA

# Live full-screen training, or inspect an existing run.
trlx sft --model MODEL --dataset DATA --tui
trlx show RUN_DIR --tui

# Verify a checkpoint or produce a merged model from an adapter.
trlx verify CHECKPOINT --base BASE
trlx merge --base BASE --adapter ADAPTER --out merged-model

# Merge onto a base that needs its own model code.
trlx merge --base BASE --adapter ADAPTER --out merged-model --trust-remote-code

# Keep the float32 merge result for the next adapter.
trlx merge --base BASE --adapter ADAPTER --out merged-f32 --save-dtype float32

# Last merge on a float32 model: write a 16-bit model to serve.
trlx merge --base merged-f32 --adapter ADAPTER --out final-model --save-dtype bfloat16

# Generate replay data locally.
trlx replay-build --model MODEL --prompts prompts.jsonl --out replay.jsonl --max-tokens 256

# Discover method-specific options and utility commands.
trlx check dpo --help
trlx replay-build --help
```

## SFT reasoning supervision

Reasoning datasets can retain a model's explanation separately from its final answer.
trlx maps that explanation into the model's native chat format and validates which
tokens contribute to loss. Choose whether to train on the answer as well:

```sh
# Include reasoning and the answer; exclude user/system tokens from loss.
trlx sft --model MODEL --dataset reasoning.jsonl --include-reasoning --assistant-only-loss

# Train only on reasoning and its native boundaries.
trlx sft --model MODEL --dataset reasoning.jsonl --reasoning-only-loss

# A model that ships no response template: supply one.
trlx sft --model MODEL --dataset reasoning.jsonl --include-reasoning --response-template TEMPLATE.json
```

`reasoning.jsonl` must contain raw text `messages` rows with a separate nonempty
`reasoning` string. For example, with a model whose template supports reasoning:

```json
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}],"reasoning":"Adding two to two gives four."}
```

For SFT datasets with a separate `reasoning` column, add `--include-reasoning` to train on it.
Each train/evaluation/replay row must contain nonempty reasoning and exactly one assistant response,
at the end of its text conversation. A response template determines the native field. trlx takes
it from `--response-template FILE` when given, else from the tokenizer's response metadata, else
from TRL's schema for a recognized chat template; unsupported templates, conflicting fields, or
selected reasoning lost to masks/packing are errors. Validation uses the tokenizer's offset
mappings. For a tokenizer that returns none, trlx derives the offsets from the token ids and fails
the row when they do not reproduce the rendered conversation. Source datasets are not rewritten.
When a row exceeds `--max-length`, native template structure is preserved and reasoning gets the
token budget first, followed by the final answer, then the beginning of user/system content.
Reasoning that cannot fit is truncated at its end. This happens automatically without truncation notices.
The option defaults off, persists as `[dataset].include_reasoning`, and can be overridden with
`--no-include-reasoning`. Use `--assistant-only-loss` independently to exclude user tokens from loss.
Already embedded native reasoning continues through the normal template path without this option.

`--response-template FILE` names a JSON response template in the Transformers form, for a model
whose tokenizer has none and whose chat template TRL does not recognize. It must identify exactly
one text field for reasoning beside `content`. For a model that writes its reasoning between
`<think>` and `</think>` and ends its turn with `<|im_end|>`:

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

The option requires `--include-reasoning` and persists as `[dataset].response_template`;
`--response-template None` removes a configured value. A relative path resolves against the
directory of the config file. The file is copied into the run directory, and resume uses that copy.
It is not written to checkpoints or merged models, so a later run on a merged model needs the
option again.

Use `--reasoning-only-loss` to score only the reasoning and its native opening/closing boundaries.
It implies `--include-reasoning`; user/system text, the final answer, and final-answer termination
tokens are masked. The same mask applies to evaluation and replay, so loss and token accuracy now
measure reasoning tokens. When fitting oversized rows, masked final-answer content is omitted.
Explicit, nonempty boundaries must be verifiable from the template metadata;
unsupported boundaries and tokens crossing into the answer are errors. The dataset format is unchanged;
the final answer may be empty if the template supports it. The option defaults off and persists as
`[dataset].reasoning_only_loss`; `--no-reasoning-only-loss` disables it. Explicitly disabling reasoning
inclusion while enabling reasoning-only loss is an error. With `--assistant-only-loss`, the
assistant mask must include the reasoning boundaries. For example, the [Qwen4 MoE
encoder](QWEN4-MOE.md) excludes the opening `<think>`, so the two masks conflict.

Reasoning inclusion is incompatible with synthetic CPT evaluation and skipped dataset
preparation. The length limit must fit the native template structure and a reasoning token.

### Weighted loss

For a long prompt and a short answer, training on every token can give the prompt
most of the weight. `--assistant-only-loss` takes it out of the loss altogether.
To give it a smaller share instead:

```sh
trlx sft --model MODEL --dataset DATA --assistant-only-loss --masked-loss-weight 0.2
```

With 100 prompt tokens at weight 0.2 and 20 answer tokens at weight 1, each group
contributes half the total weight. The loss divides by 40, not by 120 or 20.
`trlx` changes both TRL's chunked cross-entropy and the token count the trainer
uses to normalize the loss. Training and evaluation use the same weights for
loss, token accuracy, and entropy.

`--masked-loss-weight X` applies to real tokens excluded by `--assistant-only-loss`,
`--completion-only-loss`, `--reasoning-only-loss`, or your own `labels`. Other targets
keep weight 1. Padding never counts. A constant weight must be above 0 and at most
1. A schedule can start at 0, the ordinary mask, or end there.

Use the default `chunked_nll` loss. Packing (training or evaluation), `padding_free`,
context or sequence parallelism, and replay with `kl_coef > 0` are incompatible.
The setting persists as `[dataset].masked_loss_weight`; `--masked-loss-weight None`
removes it for one run.

The weight can decay during a run:

- `--masked-loss-weight-end-value Y`: change the weight linearly once per optimizer
  step to a different value between 0 and 1 inclusive. A higher end value raises
  the weight over time.
- `--masked-loss-weight-end-decay F`: fraction of the total training steps used for that decay,
  starting at step 0. The weight is held at Y for the remaining steps. Default: 1.

```sh
# 1 → 0 linearly over the first 50% of steps, then 0 for the rest.
trlx sft --model MODEL --dataset DATA --assistant-only-loss \
  --masked-loss-weight 1 --masked-loss-weight-end-value 0 --masked-loss-weight-end-decay 0.5

# Reverse decay: 0 → 0.2 linearly over the first 50% of steps, then 0.2 for the rest.
trlx sft --model MODEL --dataset DATA --assistant-only-loss \
  --masked-loss-weight 0 --masked-loss-weight-end-value 0.2 --masked-loss-weight-end-decay 0.5
```

Each evaluation uses the weight of its own step. During the decay, `eval_loss` therefore changes with
the weight as well as with training; evaluations after the decay all use Y and are comparable with
each other. The line display shows the weight of each row as `mask_weight`.

## Output replacement and staging

Uppercase names are placeholders; replace them with your own inputs. Paths are
relative to the working directory. Every command accepts `--force`. Without it,
destructive operations are refused with their consequences and the flag needed to proceed.
With it, the requested replacement proceeds without another confirmation, including replacing
inputs or directories containing unrelated files. Destructive replacement replaces symlinks
themselves and leaves their targets alone; healing follows symlinks to repair their targets.

| Command                  | Replacement authorized by --force                         |
| ------------------------ | --------------------------------------------------------- |
| trlx init                | Config and named generated prompt files, reset to defaults |
| trlx merge               | Entire output path, including base/adapter input paths    |
| trlx replay-build        | Existing output dataset, including an input path          |
| trlx verify              | Existing verify.json report                               |
| dataset writers          | Existing outputs, including inputs; heal repairs them     |
| Training                 | Auto verify report; new runs and resume rewind unchanged  |
| check/show/dataset stats | No destructive output                                     |

`init`, `merge`, `replay-build`, `verify`, and dataset writers prepare complete outputs in
staging space by default. Add `--no-staging` to write directly after required inputs are read.
It saves staging disk space but a write failure can lose the original and leave incomplete output.
Existing destinations still require `--force`; `--no-staging` does not grant replacement permission.
Merge requires disk staging when replacing its base, adapter, or a directory containing either.
For those in-place merges, omit `--no-staging`; an incompatible request is rejected before loading inputs.
Directory replacement and publishing both split outputs are not atomic transactions.
Training also accepts `--no-staging` for its config snapshot, resume evidence rewrites, assessment,
quality, preflight, and verification reports. Trainer checkpoints are saved directly in either mode.

```sh
# Replace a separate old merge directly; MERGED must not contain BASE or ADAPTER.
trlx merge --base BASE --adapter ADAPTER --out MERGED --force --no-staging

# Replace the base model using default disk staging.
trlx merge --base BASE --adapter ADAPTER --out BASE --force
```

## Validation before and after training

Validation happens at several stages, with different inputs and costs:

| Stage | What it checks | When it runs |
| --- | --- | --- |
| Startup inspection and review | Configuration, model metadata/tokenizers, and all effective train/evaluation/replay rows; tuning findings include measured evidence and preparation projections. | Before weight loading and run allocation or resume rewind; synthetic evaluation rows are generated later. |
| Preflight | Loaded model and prepared data, resolved LoRA targets, trainable parameters, label masks, truncation, and method-specific compatibility. | Before training, or by running `trlx check METHOD`. |
| Checkpoint verification | Model loading, adapter integrity, and chat-template consistency with the base. | After successful training unless disabled, or by running `trlx verify`. |

```sh
# Load and check a setup without training or prompting for review.
trlx check sft --model MODEL --dataset DATA

# Inspect a saved checkpoint; --force is needed only to replace an existing report.
trlx verify CHECKPOINT --base BASE
```

Preflight reports resolved LoRA targets and the trainable parameter count. It warns
about response truncation, an empty trained-token mask in the first prepared example,
missing/EOS padding tokens, and gradient checkpointing combined with caching.
DPO and KTO also score starting-model response log-probabilities on the configured
preflight sample to flag potentially off-policy data. GRPO and RLOO check for the
TRL vLLM server needed for weight synchronization.

Fatal checks stop the job with a contextual error; advisory warnings remain visible
and allow training to continue. `preflight.json` retains the findings, example text,
and trained-token information. Standalone `check` uses one GPU and requires the model
to fit there; larger sharded models receive preflight inside their training run.

Verification runs in a separate process after the training workers exit. For adapters,
it compares the count and maximum magnitude of saved `lora_B` tensors with the loaded
adapter. Full checkpoints must load successfully, and the saved chat template must
match the base. Results go to `verify.json`; a failed verification makes the command
exit nonzero. Generation quality is measured by evaluation and quality checks below.

## Monitoring, cancellation, and failures

Line mode displays training and evaluation tables with step/epoch progress, metric
values, and changes from prior measurements. Headings repeat after interruptions;
narrow terminals use column groups so values remain visible. `[ranges]` selects
additional metrics and marks values outside configured intervals.

Use `--tui` for a full-screen view of progress, recent metrics, checkpoints, diagnostics,
and validation results. Inspect saved results with `trlx show RUN_DIR` or add `--tui`.
`metrics.jsonl` is the authoritative metric history; `log.txt` retains full diagnostics
with their sources. Display failure stops presentation while supervision continues.

### Clipping and discarding updates

During [LoRA training on Gemma 4 31B](GEMMA4-GRADIENT-SPIKES.md), four examples
processed separately had gradient norms of 0.29, 0.27, 0.44, and 1.99. Together
they gave **26.67**. The loss looked ordinary. With the same weights and examples,
an FP32 reference gave **0.179** for the microbatch.

Clipping shortens a gradient without changing its direction. Adam still uses it
to update its moment estimates. To keep an update out of the optimizer entirely,
set a threshold on the norm before clipping:

```sh
trlx sft --model MODEL --dataset DATA --discard-grad-norm-above 2.0
```

An update whose pre-clip `grad_norm` is above the threshold, NaN, or infinite leaves
the weights and optimizer state unchanged; the step still counts. Its `metrics.jsonl`
record carries `"discarded": true` and its row is tagged `discarded`. The threshold is
not saved in the run config, so pass it again on resume. It cannot be combined with
`deepspeed`. The threshold cannot distinguish numerical error from a legitimate
large gradient, and it does nothing about errors below the threshold.

### Changing settings during a run

Use `trlx set` in a second terminal. For interval changes, start the job with
`--eval-strategy steps --eval-steps N`. The run does not pause:

```sh
trlx set RUN_DIR --eval-steps 100
trlx set RUN_DIR --eval-steps 50 --learning-rate 0.00002
```

The run takes the request at the end of a training step and applies it on every rank at
that step, or refuses it with the reason. The console of the run, `log.txt`, and the
command show the old and new values and the outcome. The trainer evaluates at step numbers
that are multiples of the interval, so the notice names the next evaluation step.
Checkpoints follow the new interval unless the run set `save_steps` itself. A new learning
rate replaces the scheduler's base rate; a warmup or decay factor continues to apply to it.
With `load_best_model_at_end`, an explicit `save_steps` must be a multiple of the
new interval. Rate changes need a common base rate across parameter groups and
a scheduler that multiplies it by a factor. A combined request applies in full
or not at all. The supervisor records applied changes in the run's `config.toml`;
resume uses the values saved there.

### Progress and cancellation

Both tools report current operations, measured counts when available, retries, and
final outcome with elapsed time. Opaque operations have no inferred percentage.
After ten seconds without feedback, ordinary command waiting notices show elapsed
time and the last measured progress. Training's supervisor uses 30-second terminal
notices outside training; while workers train, waiting notices remain in the log.
Repeated warnings and rank progress are consolidated in terminal output.

The first Ctrl+C requests clean shutdown at a shared worker boundary. Workers finish
their current coordinated GPU work before releasing resources; this may take 60 seconds
or longer without automatic timeout escalation. A second Ctrl+C forces termination
of owned process groups. Cancellation skips completion-only work and verification,
reports shutdown progress, and exits with status 130.

A fatal worker failure stops the other workers and requests NCCL communicator abort.
Cleanup preserves the original error, reports a 30-second abort/exit limit, and escalates
to termination signals if cleanup cannot complete. GPU recovery is a separate manual
operation, described [below](#recovering-stuck-gpu-activity).

## Settings assessment and independent quality checks

Choose the measurement that answers your question:

| Measurement | Data | What it tells you |
| --- | --- | --- |
| Ordinary evaluation | A held-out split or a separate evaluation dataset | The trainer's loss and available method-specific metrics, including a step-zero baseline. |
| Synthetic CPT evaluation | One generated summary per trained primary `text` row | Ordinary evaluation on summaries while all original rows train, less any removed by `--exclude-truncated-rows`; these summaries derive from training material. |
| Independent quality checks | A separate benchmark dataset and a built-in preset | Task scores such as QA accuracy, JSON validity, or judged writing quality, with individual evidence. |
| Checkpoint verification | Saved checkpoint and base model | Whether the artifacts load and pass integrity/template checks. |

All seven trainers provide a full pre-run scan. Startup findings distinguish
measurements, preparation projections, and heuristics, and include their evidence. They never change
training settings or select a checkpoint. Complete pre-run evidence is in `assessment.json`;
training metrics remain in `metrics.jsonl`. Startup shows only problems, including disabled evaluation.
Every evaluation and completion shows factual metric comparisons, an evaluation history, and
training/evaluation charts of the method's headline pair, without assessment prose or tuning advice.
The evaluation history has one row per evaluation: its step, then each evaluation metric of the
comparison with its `Baseline Δ` from step zero. The `loss` column also has `Change`, its difference
from the previous evaluation. It is up to 120 columns wide, and further metrics
continue in a second group. The two charts occupy 100 columns with 13 plot rows;
each uses its own observed Y range and the complete run through the current optimizer step, including
resume history. Missing data is explicit; non-finite measurements break chart lines.
Intermediate reports compare previous and latest values; final reports compare initial and latest values.
Training starts at the first logged loss, not the whole-run average. Accuracy changes use percentage points.
Reports appear inline and in `log.txt` and add no evaluation passes. Ordinary terminal output omits rank
prefixes; explicit diagnostics and log lines retain source attribution.
Line-mode metric tables retain their column headers, use `Change` for differences, and omit repeated legend sentences.
They show the method's headline pair (`train_loss` and the latest measured `eval_loss`; `reward` and
`eval_reward` for `grpo` and `rloo`; `rewards/margins` and `eval_rewards/margins` for `kto`), its `eval_step`, and `learning_rate`
(seven decimals, led by `(w)` during warmup) together, including on
resume and in `trlx show`. Blank evaluation fields mean no evaluation has been recorded yet.

When ordinary evaluation is enabled, fresh runs measure the starting model at step zero using the
same evaluation data as later evaluations. This adds one evaluation pass; resume keeps the original
baseline. No extra flag or quality benchmark is needed. Final evaluation comparisons use that baseline;
missing baselines and measurements before the final step are identified by their recorded steps.

### Sample metric reports

An SFT run at the evaluation of step 320 of 658:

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

A KTO run at the evaluation of step 160 of 178. A GRPO or RLOO report has the same form, with
`reward` and `eval_reward` as the headline pair:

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

Training and `check` require the following explicit block, supplied by new `trlx init` configurations.
Add it to older configs; initialization with `--force` replaces the entire file.

```toml
[assessment]
quality_checks = false
quality_preset = "None"
quality_dataset = "None"
quality_max_length = 2048
quality_max_new_tokens = 256
quality_batch_size = 1
```

Evaluation frequency controls metric-report timing; reports use the recorded history without
minimum observation counts. Ordinary evaluation and metric reports do not require `--quality-checks`.

Independent checks are optional and require a separate evaluation dataset and a built-in preset:

```sh
trlx sft --model MODEL --dataset DATA --quality-checks \
  --quality-preset qa --quality-dataset HELDOUT
```

`HELDOUT` is a supported dataset file or Hub reference with the columns below. `prompt` accepts text
or text messages; generative presets also accept `messages` instead. No custom scorer is needed;
generation and judge presets use the editable prompt files created by `init`.

| Preset | Evaluation rows | Reported evidence |
| --- | --- | --- |
| `language_modeling` | `text`, `messages`, or `prompt` + `completion` | Full-sequence loss and token-weighted perplexity |
| `qa` | `prompt` + `answer` string or `answers` list | Normalized exact match and whitespace-token F1 |
| `classification` | `prompt`, `labels` list, correct `label` | Accuracy, per-class counts/results, invalid/ambiguous answers |
| `multiple_choice` | `prompt`, `choices` mapping labels to text, correct `answer` label | Accuracy, per-class results, invalid/ambiguous answers |
| `json` | `prompt`; optional `required_fields` list and `reference` object | JSON validity, required fields, supplied reference-value correctness |
| `preference` | `chosen`, `rejected`; optional `prompt` | Reward-model ranking accuracy, ties, and margins; reward trainer only |
| `instruction_following`, `writing` | `prompt` | File-defined rubric ratings and rationale from a configured judge |

QA normalization uses Unicode normalization, case folding, punctuation boundaries, and whitespace.
Classification requires a complete permitted label; multiple choice also permits label-only forms such
as `(A)` or `Answer: A`. JSON parsing requires a complete JSON response, with no duplicate keys or
non-finite numbers; supplied reference fields must match recursively. Extra top-level fields are allowed.
Generation adds preset format instructions and supplied choices/labels, never the expected answer.
These text presets do not assess image/audio content. Repetition, empty outputs, and token-limit cutoffs
are diagnostics, not universal quality scores.

Checks run at baseline, ordinary evaluation points, and completion—even with ordinary evaluation disabled.
All evaluation rows are used. `--quality-max-length` controls input/window size; LM uses one-token-overlap
windows, while generation/preference inputs exceeding the limit fail visibly instead of being truncated.
`--quality-max-new-tokens` bounds greedy generation and `--quality-batch-size` controls generation batches.
Individual observations and failed-check evidence are retained in `quality.jsonl`; aggregate metrics use
the `quality/` prefix in `metrics.jsonl`. Scorer failures remain unavailable evidence, not zero scores.
Resume reuses a baseline only for matching data, tokenizer semantics, scorer, and evaluation settings.

Judging presets additionally require `[assessment.judge]` with explicit `url`, `model`, `api_key`,
`timeout`, `retries`, and `max_tokens`, or their `--quality-judge-*` CLI forms. `api_key` names a credential
environment variable; use `"None"` for an unauthenticated endpoint. Timeout must be positive, retries
nonnegative, and the response token budget positive. Judge ratings are model judgments, not ground truth.
Quality checks add inference/scoring work; `--no-quality-checks` disables them for one run.

## Tutorial: temporary and persistent settings

`trlx init` writes host-wide defaults once; everything specific to a run goes on the
command line and is snapshotted into the run directory
([The run lifecycle](#the-run-lifecycle)). This section shows how the two combine.

Settings resolve in this order: **CLI > selected method section > shared config**.
For example, `[methods.sft]` applies to SFT only; shared settings apply across methods.
Training saves its resolved settings with the run and never rewrites `run.toml`.

```sh
# Try a lower learning rate and three epochs for one new run.
trlx sft --model MODEL --dataset DATA \
  --learning-rate 5e-5 --num-train-epochs 3 --output-dir runs/three-epochs

# Use another persistent config; NEW_DIR must be an existing empty directory.
trlx init --out NEW_DIR/experiment.toml
trlx sft --config NEW_DIR/experiment.toml --model MODEL --dataset DATA

# Booleans have positive/negative forms; lists repeat the flag, one value per occurrence;
# tables take KEY VALUE per occurrence and merge over the configured table.
trlx sft --model MODEL --dataset DATA --no-verify
trlx sft --model MODEL --dataset DATA --lora-target-modules MODULE_A --lora-target-modules MODULE_B
trlx sft --model MODEL --dataset DATA --gradient-checkpointing-kwargs use_reentrant false

# Nullable booleans also accept None to clear a configured true/false value.
trlx sft --model MODEL --dataset DATA --tf32 None
```

Replace `MODULE_A` and `MODULE_B` with module names from your model.

To persist settings, edit the existing entries in the generated file. This excerpt
shows where they belong; keep the other generated settings and avoid duplicate keys.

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

With model and dataset saved, `trlx sft` is sufficient. Trainer fields use their TRL
names in TOML and hyphenated names on the CLI. Omitted trainer fields use TRL defaults;
unknown keys are errors. Nullable trainer and LoRA fields accept the string `"None"`.

Other useful sections: `[run]` controls `gpus`, `strategy`, `tui`, and `verify`;
`[peft]` controls LoRA. `[methods.METHOD.ranges]` selects displayed metrics and expected
intervals. DPO/KTO `preflight` sections control off-policy warnings. Distillation's
`teacher` section holds its teacher model. Verification checks loading, adapter integrity, and chat-template
consistency. Prompt comparison is removed; delete `[verify].prompts`, `--verify-prompts`, or `verify --prompts` if present.

## Tutorial: evaluation and data sources

Evaluation measures the model on rows it does not train on, so it is the first sign that
training is improving the model or over-fitting it.
[Evaluation: what each option measures](#evaluation-what-each-option-measures) compares the
options; this section configures the held-out split and separate evaluation files.

The generated `eval_fraction = 0.1` reserves the final 10% of rows for evaluation.
The count is rounded up when loading the actual data; both partitions must remain
nonempty. Evaluation measures held-out performance without updating model weights.
Add `--shuffle-eval-data` to select the same number of evaluation rows randomly from
the whole source, excluding them from training. Both sets retain their original relative
row order. The selection uses `--data-seed` when set, otherwise `--seed`, and repeats for
the same source and seed. This option requires percentage-split mode and works for all trainers.
To persist it, set `shuffle_eval_data = true` in `[dataset]`.

Rows longer than `--max-length` are truncated by default, and the pre-run assessment
reports them. Add `--exclude-truncated-rows` to remove those rows from training and
evaluation instead. Exclusion happens after the split, so it never moves rows between
the two sets. Startup reports the excluded rows and source tokens, and `assessment.json`
records their indices. Removing every primary training row or every evaluation row stops
startup. With `[replay]`, over-length replay rows are removed too, so the replay share
can differ from `fraction`. To persist it, set `exclude_truncated_rows = true` in `[dataset]`.

```sh
# Change the held-out share for one run.
trlx sft --model MODEL --dataset DATA --eval-fraction 0.2

# Randomly hold out the same share instead of taking rows from the end.
trlx sft --model MODEL --dataset DATA --eval-fraction 0.2 --shuffle-eval-data

# Remove rows longer than --max-length instead of truncating them.
trlx sft --model MODEL --dataset DATA --max-length 4096 --exclude-truncated-rows

# Use separate training/evaluation files.
trlx sft --model MODEL --dataset-train train.jsonl --dataset-eval eval.jsonl

# Train on all rows, without evaluation.
trlx sft --model MODEL --no-split --dataset data.jsonl
```

Either `--dataset-train` or `--dataset-eval` selects separate-file mode, overriding
the configured split default and removing inherited split-only settings. Explicit
`--split` conflicts with these options. Training-only mode also removes the configured
evaluation schedule when no separate or synthetic evaluation source is available.

To persist separate files, use `split = false` with `dataset_train` and optional
`dataset_eval` in `[dataset]`; remove `dataset` and `eval_fraction`.
Without a separate or synthetic evaluation dataset, also remove top-level `eval_*`
settings. The CLI's `--no-split` handles that removal automatically.
The old `train = N` setting is rejected. Dataset IDs use `org/name:split`;
a dataset with multiple splits requires an explicit split name.

For SFT with CPT `text` rows, generate evaluation summaries with the model already
loaded for training:

```sh
trlx sft --model MODEL --dataset train.jsonl --synthetic-dataset-eval --max-length 1024
```

This trains on all primary source rows and generates one factual prose summary per
row before the step-zero evaluation. The positive `--max-length` value also limits
generated tokens per summary. The flag replaces configured splitting or evaluation
sources; explicit `--split`, `--eval-fraction`, and `--dataset-eval` conflict with it.
The ordinary evaluation schedule is retained. Startup skips evaluation-data inspection;
`trlx check sft` validates the setup without generating summaries.

Summaries are saved only in this run as `synthetic-eval.jsonl` and reused unchanged
on resume. A missing file prevents resume before rewind. Replay rows are not summarized.
Generation failures stop training; source prompts are not silently truncated. Model
response templates separate reasoning from summary content; unparsed tagged responses
are errors. No endpoint, separate model load, or cross-run cache is involved.

## Tutorial: LoRA, memory, and GPUs

LoRA is enabled by default: rank 8, alpha 16, dropout 0.05, and `all-linear` targets.
It trains small adapters instead of all base weights. Higher rank adds trainable
capacity and memory use. `all-linear` may include vision layers in multimodal models.
A full fine-tune (`--no-lora`) of a multimodal model on text-only data leaves those
layers without gradients; under `ddp`, which `auto` selects when the model fits one
GPU, add `--ddp-find-unused-parameters` or the second step fails.

```sh
trlx sft --model MODEL --dataset DATA --lora-r 16 --lora-alpha 32
trlx sft --model MODEL --dataset DATA --no-lora
trlx sft --model MODEL --dataset DATA --gpus 0
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy fsdp
trlx sft --model MODEL --dataset DATA --gpus 0,1 --strategy model-parallel
trlx sft --model MODEL --dataset DATA --gpus 0,1 --cpu-params
```

`init` detects the visible hardware; it does not inspect models/data or run calibration.
It selects native BF16 when every visible GPU supports it, otherwise FP32. Small
batches and gradient checkpointing are conservative starting settings, not a fit or
throughput guarantee. Default training uses one example per GPU and accumulates eight
batches per update. Nominal effective batch = per-GPU batch x accumulation x worker count: one worker per
GPU, or one worker in total under `model-parallel`.

Training uses all visible GPUs by default and estimates whether to use data parallelism
or sharding. `--strategy auto` retains that choice; `ddp`, `fsdp`, or `model-parallel`
forces a strategy and requires multiple GPUs. `--gpus` indexes the currently visible
devices. No separate Accelerate configuration or launcher is needed.

`--cpu-params` keeps in CPU memory the parameters that a model declares as not placed on an
accelerator, and puts all other weights on each worker's GPU. Some models hold a very large
lookup table of this kind: the lookup runs on the CPU, and only its result moves to the GPU.
The setting requires LoRA, cannot be combined with `fsdp` or `model-parallel`, and is an
error for a model that declares no such parameters. With it, `auto` selects `ddp` on several
GPUs, and every worker holds its own copy of those parameters in system memory. The
`strategy:` startup line states the weight bytes per GPU, the bytes held in CPU memory, and
the GPU memory that remains; a run whose weights alone do not fit one GPU is refused at
startup. Activation memory is not checked, so choose a batch size that fits what remains.
The option persists as `[model].cpu_params` and also applies to `check`. When a model
supports it, prefer it to `model-parallel`: it keeps one worker per GPU and the default
loss, and it does not restrict the training method.

`--strategy model-parallel` (`sft` only) runs one process that holds the whole model
across the selected GPUs. `auto` never selects it. Use it when a model larger than one
GPU does not fit under `fsdp`: `fsdp` gathers the full weights of each layer on every
GPU during the forward pass, so a model with one very large layer can exceed a GPU even
when its shards fit. trlx places whole layers on each GPU up to an even share of the
weights, puts the remainder on the last GPU, and keeps tied weights on one GPU. The
`strategy:` startup line shows the weights per GPU, and the run is refused before
loading when they do not fit. The default `chunked_nll` loss is computed on the GPU that
holds the output projection.

`check` loads the model on the first selected GPU, so it must fit there. Larger
sharded or model-parallel runs receive preflight during training. If moving the config to different
hardware, review precision settings or run `init --out NEW_CONFIG` on that host.

### Qwen4 MoE on two 95 GiB GPUs

For Qwen4-35B-A3B, a data-parallel replica needed 104.24 GiB just for BF16
weights. FSDP reduced that to 54.00 GiB of shards per GPU, but had to gather
another 39.78 GiB for layer 2. The first forward pass ran out of memory.

One tensor accounted for 38.15 GiB of that layer: an n-gram table. Each token
position reads just 16 rows. With `--cpu-params`, each worker looked up those
rows on the CPU and sent the result to its GPU. A lookup took about 10 ms for
a 2,048-token sequence. That left 66.09 GiB of weights on each GPU at the
cost of about 76 GiB of system memory for the two copies of the table.

The two-worker LoRA run completed. In separate single-worker measurements at
2,048 tokens, rank 16, `all-linear` targets, gradient checkpointing and
`chunked_nll`, peak GPU memory was 75.36 GiB at batch 1 and 81.83 GiB at
batch 2. Batch 4 ran out of memory.

```sh
trlx sft --model MODEL --dataset DATA --trust-remote-code --cpu-params \
    --include-reasoning --response-template qwen4-response.json
```

This example uses the model's reference tokenizer and the supplied response
template for reasoning data. **Do not use packing or padding-free training with
this setup.** Later rows can see earlier rows as context. See [Qwen4 MoE](QWEN4-MOE.md)
for the tokenizer, assistant masks, LoRA targets, and the measurements.

### Understanding failures

Failures report the original cause, the operation in progress, and relevant evidence. Training errors
identify the rank and visible GPU; batch failures include available shapes and token counts. OOM
reports add parameter dtypes, allocator memory, and measured padding overhead. Allocator counters
collected after an exception are labelled separately from the original allocation-failure figures.
Unavailable measurements are identified rather than estimated.

Training `log.txt` retains the complete evidence, exception chain, and traceback. Terminal reports
lead with the failure, explain relevant facts, and summarize successful cleanup in one line. Internal
field trees and routine peer-abort messages stay in the log; cleanup problems remain visible. Startup and standalone
commands report on stderr, including a traceback for unexpected errors. Reports exclude tensor
contents and frame locals and retain credential redaction.

### Recovering stuck GPU activity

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

## Tutorial: checkpoints, resume, and results

Every run saves checkpoints you can resume from, verify, and merge into a standalone model
to serve or sample with `trlx replay-build`; the run directory layout is in
[The run lifecycle](#the-run-lifecycle). This section covers the schedule and the commands.

The defaults evaluate and save at each epoch's end, retain two checkpoints, and log
every optimizer update. Generated configs omit explicit save strategy/interval settings:
saving follows the evaluation schedule, or saves only at completion when evaluation
is disabled. Set `--eval-strategy steps --eval-steps N` for evaluation and checkpoints
every N optimizer steps, where N is a positive integer. Explicit `--save-strategy` and
`--save-steps` settings override this coupling, including settings retained in an older
config. `save_strategy = "no"` is rejected.

Every fresh run uses `output_dir/YYYYMMDD-N--model--dataset/`. The number advances across
all models and datasets under that parent for the local date, starting above existing numbers.
Model IDs are lowercased with `/` replaced by `-`; local models use their directory name.
Dataset files use their filename stem. `run_name` changes only the display label.

```sh
# RUN_DIR is the generated directory printed at startup; select an existing checkpoint.
trlx sft --resume-from-checkpoint RUN_DIR/checkpoint-100

# Verify saved artifacts against the base, or merge the LoRA adapter.
trlx verify RUN_DIR/checkpoint-100 --base MODEL
trlx merge --base MODEL --adapter RUN_DIR/checkpoint-100 --out merged-model
```

Resume loads the run's saved `config.toml`, not today's `run.toml`; model and dataset
arguments need not be repeated. Explicit CLI overrides still apply. Only the current
snapshot schema is supported. Training settings must match; GPU selection and display
controls may change, but switching between sharded and unsharded training is rejected.
Assessment settings may also change; independent quality baselines are reused only
when their data, tokenizer, scorer, prompts, and evaluation conditions match.
Active prompts are copied into the run's `prompts/` directory and referenced by its
saved config. Workers and resume use those copies. Missing required copies fail before
resume cleanup; changes to quality prompt contents invalidate baseline reuse.

Resume continues in the original directory. After validation it automatically removes
metrics, checkpoints, and quality rounds beyond the selected saved step and clears stale
assessment, preflight, and verification reports. No `--force` is needed. Earlier metrics
remain; logs append a resume marker and new output. The live line display prints the
continuation; `trlx show RUN_DIR` includes
the retained history. `trlx check` validates resume inputs without performing cleanup.

Each run retains the inputs and evidence needed to inspect its results:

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

`trlx merge` loads the base using its model metadata, checks the loaded adapter, and
writes a merged model to `--out`. An existing destination requires `--force`; replacing
the base or adapter requires staging. `--trust-remote-code` allows a base that needs its
own model code and `--no-trust-remote-code` forbids it; without either, the library
default applies. Keep the original run to retain its metrics and diagnostics alongside
the exported model.

### Full-precision merges

A LoRA update can be smaller than the distance between two adjacent 16-bit
weights. Merging it directly into a 16-bit checkpoint can round it away.
If you train and merge several adapters in succession, keep the intermediate
checkpoints in float32 so you don't repeat that rounding at each stage.

`trlx merge` always computes the sum in float32. `--save-dtype` sets the dtype it is saved in:

| Option | Saved model | Use it for |
| --- | --- | --- |
| none | The base checkpoint's dtype, whatever that is | A single merge on a 16-bit base |
| `--save-dtype float32` | float32 merge result | A model that later adapters are trained on and merged into |
| `--save-dtype bfloat16` | Merge result rounded to bfloat16 | The final model of a float32 chain, for 16-bit serving |

**The default follows the base, not the original model.** A merge without `--save-dtype`
on a float32 base writes another float32 model, also when it is the last stage. That model
is twice the size, and a 16-bit server reports a dtype mismatch for every tensor when it
loads it. The last merge of a float32 chain needs `--save-dtype bfloat16`.

For example, to stack two adapters:

```sh
# Stage 1: merge the first adapter and keep the float32 result.
trlx merge --base MODEL --adapter RUN_1/checkpoint-N --out merged-1 --save-dtype float32

# Stage 2: train the next adapter on that model. Name the training dtype explicitly,
# because the merged model's config now says float32.
trlx kto --model merged-1 --dtype bfloat16 ...

# More stages to come: merge the second adapter. A float32 base stays float32 without an option.
trlx merge --base merged-1 --adapter RUN_2/checkpoint-N --out merged-2

# Last stage: write the 16-bit model to serve.
trlx merge --base merged-1 --adapter RUN_2/checkpoint-N --out final --save-dtype bfloat16
```

A 16-bit training run rounds the intermediate weights when it loads them.
It does not change the float32 checkpoint on disk. Use that checkpoint as
the base for the next merge.

`--save-dtype float32` loads the base as float32, which needs twice the GPU memory of a
16-bit model, and writes a model twice the size. A float32 model's
`config.json` states float32: a server or training run that should use 16-bit weights
must name that dtype when it loads the model.

`--tui` enables the full-screen display; `--no-tui` prints lines. Press `q` to close
the display while training continues; Ctrl-C cancels. Display failures are recorded
in `log.txt` and stop presentation without abandoning supervision.

## Tutorial: rewards

A reward function scores each completion the model generates; `grpo` and `rloo` reinforce
completions that score above the others sampled for the same prompt. How scores become a
training signal, and why within-group variance decides whether anything is learned, is in
[Reinforcement learning with rewards](#reinforcement-learning-with-rewards). This section
covers the syntax.

GRPO/RLOO require a reward objective and a TRL-compatible vLLM weight-transfer server.
Install vLLM separately and run `trl vllm-serve --model MODEL` on dedicated GPUs.
Use `CUDA_VISIBLE_DEVICES` to select the server GPUs and exclude them from training.
For a task whose objective is producing valid JSON:

```sh
trlx grpo --model MODEL --dataset DATA --reward json_valid \
  --vllm-server-base-url http://localhost:8000
trlx rloo --model MODEL --dataset DATA --reward json_valid \
  --vllm-server-base-url http://localhost:8000
```

The following built-in rewards take command-line arguments. Modifiers apply to the
nearest preceding reward flag. Give several reward flags to combine rewards; any
reward flag on the CLI replaces the configured list:

```sh
trlx grpo --model MODEL --dataset DATA \
  --reward-match answer --reward-mode equals \
  --vllm-server-base-url http://localhost:8000
```

| Built-in reward | Flag and modifiers                                                                                                                                                                                       |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| reference_match | `--reward-match COL`; `--reward-mode equals` / `contains` / `fuzzy`; fuzzy also needs `--reward-threshold T` (0..1)                                                                                      |
| regex           | `--reward-regex PATTERN`; optional `--reward-group N` and `--reward-column COL` together                                                                                                                 |
| phrases         | `--reward-phrases`; `--reward-required PHRASE` and/or `--reward-forbidden PHRASE`, each repeatable                                                                                                       |
| json_valid      | `--reward-json`; optional `--reward-key KEY`, repeatable                                                                                                                                                 |
| length_window   | `--reward-length LOW HIGH`; `--reward-unit words` / `tokens`; tokens also needs `--reward-tokenizer PATH`                                                                                                |
| llm_judge       | `--reward-judge RUBRIC_FILE`; `--reward-judge-url`, `--reward-judge-model`, `--reward-judge-timeout`, `--reward-judge-retries`, `--reward-judge-concurrency`; optional `--reward-judge-api-key ENVVAR`, `--reward-judge-max-tokens N` |

In config, the same values are `args` keys named after the modifier without its prefix
(`--reward-mode` is `mode`, `--reward-judge-url` is `url`); the declaring flag's value is
`column` (reference_match), `pattern` (regex), `low` and `high` (length_window), or
`rubric_file` (llm_judge), and the repeatable modifiers are arrays (`required`, `forbidden`;
`--reward-key` is `keys`).

`llm_judge` requires your own `.prompt` file. `prompts/llm-judge.prompt.example`
contains authoring guidance and example rubrics; it is never loaded automatically.
Give `--reward-judge RUBRIC_FILE` (config: `rubric_file`) your authored file, relative to
the config directory (absolute paths also work). The former inline `rubric` argument is rejected.

`--reward NAME` also accepts a `trl.rewards` function, reward model, or
`module:function` / `path.py:function`; `trl.rewards` factories that take arguments are
config-only. `--reward-weight W` after a reward flag weights that reward (1.0 when
omitted). Persist factories under the selected method; the `weight` key is optional:

```toml
[methods.grpo.rewards]
funcs = [{name = "reference_match", args = {column = "answer", mode = "equals"}, weight = 1.0}]
```

Two other rewards handle cases where the score alone can be misleading:

- `fluency` uses a frozen local chat model as a pass/fail test. It gives 0 when
  the first answer token favors Yes over No and −1 otherwise. Supply `model`,
  `dtype`, `batch_size`, and a `prompt_file` with `{text}` for the completion.
  Each training rank loads a copy of the scorer.
- `empty_completion` gives a blank answer the lowest weighted total of the
  group's scorable nonblank answers, or 0 if there are none. It takes no weight.
  Use it at most once. It is incompatible with RLOO when `beta` is nonzero and
  GRPO with `multi_objective_aggregation = "normalize_then_sum"`.

Add `--log-completions` to see generations at each log step, with each reward's score and
the text a reward function flagged; `--num-completions-to-print N` limits the count.

`rewards.py` in the repository root provides penalties for prose defects (tags, stray
numbers, URLs, and similar), loaded as `--reward ./rewards.py:NAME`. See [RL.md](RL.md).

## Tutorial: generated KTO data

`trlx kto` can build a preference dataset from prompts, or use responses you
already have. Sampling and labelling finish before training starts. At the review,
inspect the examples and labels, then press Enter to train or `q` to keep the
data without training.

### Raw text completions

Give `--prompt-file` instead of `--dataset` and point `--sample-endpoint` at an
OpenAI-compatible `/v1/completions` endpoint serving the model. The trainer
does not need the server once sampling is complete.

```sh
trlx kto --model MODEL --prompt-file prompts.jsonl --eval-fraction 0.1 --max-length 2048 \
  --sample-endpoint http://HOST:8000/v1 \
  --n-samples-per-prompt 8 --sample-min-tokens 512 --sample-max-tokens 1024 \
  --sample-concurrency 32 --sample-timeout 120 --sample-retries 2 \
  --judge --judge-endpoint http://JUDGE_HOST:8000/v1 \
  --judge-prompt judge.prompt --judge-max-tokens 2048 \
  --judge-concurrency 4 --judge-timeout 120 --judge-retries 2 \
  --reward ./rewards.py:tags --reward ./rewards.py:urls
```

`prompts.jsonl` holds one string column, `prompt`. Each prompt is sent as raw text,
without a chat template.

To reduce length differences between the two classes, the sampler applies a common length window:

- `--sample-min-tokens` is the minimum length of each sampled completion, in estimated
  tokens (characters / 3.5). A completion that stops before it is retried.
- `--sample-max-tokens` is the generation limit and must exceed the minimum, for example
  twice its value. The extra text lets each completion be cut back to the minimum at a
  sentence end: outside a quotation when one is within the last 20%, else any sentence
  end within the last 20%, else a word boundary.
- Each completion is its own request, so `--sample-concurrency` counts completions in
  flight. `--sample-retries` covers both a failed request and a completion that stops
  short; a completion still missing afterwards is dropped and counted in the summary.
- A blank completion is kept as it is and labelled undesirable.

Set `--max-length` from the prompts and the minimum:

```
--max-length >= tokens in the longest prompt + --sample-min-tokens
```

Each training row is one prompt followed by one cut completion, and `--max-length`
limits the two together. The example leaves 2048 − 512 = 1536 tokens for each prompt.
A longer row is truncated after it was labelled. The review reports such rows as rows
that "will lose tokens", and it appears only after sampling and judging are finished.

`--sample-model` and `--judge-model` are optional. Without one, the request names no
model and the endpoint answers with the model it serves.

### Chat responses

Use `--sample-chat` for `/chat/completions`. Omit `--sample-min-tokens`: chat
answers are not cut, and a blank answer is rejected. An optional `--context-file`
supplies a JSON array of messages before each user prompt during sampling only.
The judge and the training data do not get those messages.

For example, suppose you want support replies to include a concrete action.
[Sample the replies once](#sampling-and-judging-saved-responses) and save this
question in `actionable.prompt`:

```text
Does this reply give the reader a specific action they can take?
Answer Yes or No.

{text}
```

```sh
trlx kto --model MODEL --sample-chat --samples-file replies.jsonl --eval-fraction 0.1 \
  --judge --judge-endpoint JUDGE_ENDPOINT --judge-prompt actionable.prompt \
  --n-judges-per-sample 3 --judge-max-tokens 256 \
  --judge-concurrency 4 --judge-timeout 120 --judge-retries 2
```

The judge sees the answer, not the user's request. It can assess whether the reply
proposes an action, not whether that action solves the problem. Change the question
and rerun against the same file to see which labels change.

### Labels and class weights

A completion is labelled desirable only when it passes the gates you configure:

1. **Rules.** A score below zero from any rule makes the completion undesirable
   without consulting the judge. Rules are optional when the judge is on. KTO
   does not accept reward weights, reward-model paths, `fluency`, or `empty_completion`.
2. **Judge.** Off unless you give `--judge`, which requires the `--judge-*` options;
   those options without `--judge` are an error. Without a judge, a non-blank completion
   that no rule flags is desirable, and at least one `--reward` is required.
   Every remaining non-blank completion is sent once to the judge endpoint, or N times
   with `--n-judges-per-sample N` (config: `n` under `[methods.kto.judge]`). With N above 1
   a completion is labelled only when all N verdicts agree; one with mixed verdicts is
   recorded without a label and left out of training and evaluation.
   `judge.prompt` is a file you write, with `{text}` where the completion goes, asking
   for a Yes or No. The first standalone Yes or No in the reply is the verdict; a reply
   with neither is retried.

When one endpoint serves both models but cannot hold them at the same time, add
`--judge-pause` (config: `pause = true` under `[methods.kto.judge]`). The run then stops
after sampling and the rule gate, before the first judge request:

```
Sampling is complete: 1,200 completions; 310 decided by the rule gate or blank; 890 to judge.
  sampled from: http://HOST:8000/v1 (MODEL)
  judge:        http://HOST:8000/v1 (JUDGE_MODEL)
Load the judge model, then press Enter to judge or q to quit:
```

Unload the sampled model, load the judge, and press Enter. trlx does not check which
model the endpoint serves. Without `--judge-model` the request names no model, so a
server that still holds the sampled model answers as the judge. `q` stops the run
and keeps `kto-samples.jsonl`. The pause is skipped when no completion remains to judge.

For saved raw completions, give `--samples-file` in place of the prompt file and
sampling request options. Keep `--sample-min-tokens`:

```bash
trlx kto --samples-file RUN_DIR/kto-samples.jsonl --sample-min-tokens 512 --no-judge \
  --reward ./rewards.py:tags --eval-fraction 0.1 --model MODEL
```

The run cuts, labels, and splits those completions as it does sampled ones, in a new run
directory, with the judge on or off and with any judge prompt. The file is a
`kto-samples.jsonl` or a `kto-samples.jsonl.partial.jsonl` from a stopped run. A non-blank
completion shorter than `--sample-min-tokens` stops the run.

Blank raw completions are undesirable. The split keeps all completions of a prompt
together, then shuffles each side. Both splits must be nonempty and the training
split must contain both classes.

The settings review appears after labelling, with a summary above it: how many
completions each rule flagged, how many the judge refused, the label counts on each
side, and the class weights. KTO wants the two classes to contribute about equally, so
unless you set `--desirable-weight` or `--undesirable-weight`, trlx raises the minority
class's weight to the count ratio and shows the result. Press Enter to train or `q` to
stop; either way the run directory keeps the data:

| File | Contents |
| --- | --- |
| `kto-samples.jsonl` | `prompt`, `completion` as received, `finish_reason` for every accepted sample |
| `kto-labelled.jsonl` | The same rows, after cutting raw text only, with `ended`, `label`, `rules` (those that fired), `judge`, `judge_reply`, and `judge_reasoning`. With `--n-judges-per-sample` above 1: `judge_votes` (each verdict), `judge_yes` (share of Yes verdicts, 0 to 1), `judge_reply` and `judge_reasoning` as lists, and for mixed verdicts `judge` "Split" with a null `label` |
| `kto-labelled.txt` | The labelled rows for reading: prompt beside completion, flagged text between `⟦ ⟧`, then the label, the fired rules, and the judge's full reasoning and reply |
| `kto-train.jsonl`, `kto-eval.jsonl` | `prompt`, `completion`, `label`, `ended` (false when the completion was cut, so training adds no end-of-text token to it) |

For chat, all four JSONL files also include `reasoning`. The train and evaluation
files hold `prompt` and `completion` as user and assistant message lists. Use
`--include-reasoning` to train on separately recorded reasoning. Rules and the
judge score only the answer.

`kto-labelled.txt` grows while the run labels: each completion is appended when its label
is decided, so `tail -f RUN_DIR/kto-labelled.txt` follows the rule gate and the judge live.

Both long stages also keep their finished rows on disk while they run. Sampling appends
each completion to `kto-samples.jsonl.partial.jsonl`, and labelling appends each labelled
row to `kto-labelled.jsonl.partial.jsonl`, in the same form as the final files but in
completion order. A partial file is removed when its stage's file is written. After a
stopped or failed stage it remains: the labelled one is a usable labelled dataset for
`dataset filter`, and `--samples-file` labels the samples one in a new run.

A `kto` run leaves out any dataset row whose `label` is null and reports the count at
startup, so a dataset built from rows with mixed verdicts still trains.

### Completion boundaries

The first and last tokens of a completion carry information that the text alone
can obscure.

**The first token.** A tokenizer can encode the end of a prompt and the beginning
of its continuation as one token. In TRL 1.13, counting the prompt's tokens in
isolation and removing that many from the joint encoding can drop the beginning
of the answer. `trlx kto` instead tokenizes the two strings separately and joins
the IDs, for supplied as well as generated plain-text data. TRL's mismatch warning
can still appear before `trlx` replaces the tokens.

In a [Granite prose experiment](KTO-PIPELINE.md), prompts often ended in the
middle of a word. Before training, the model finished the word in 66% of
samples. After training on human continuations, that fell to 44%.

The missing letters were in the training file. The token boundary problem
affected 71% of the human continuations but only 1.5% of the model's own
samples. The model had generated those samples one token at a time after
the prompt was already encoded. With the two strings tokenized separately,
the repeated training phase reached 91% on the same measure.

**The last token.** A passage cut at a sentence boundary can look complete even
when the model would have continued. Adding an end-of-text token teaches it to
stop there. In one [early Granite run](KTO-PIPELINE.md), 112 of 701 samples
were blank. The generated dataset now records how each response ended:

- Raw text: `ended` is true for blanks and for uncut completions the endpoint
  reported as stopped. Chat: it is true when `finish_reason` is `stop`.
- With `ended=false`, the trainer removes TRL's appended end-of-text token from
  plain text or omits the assistant turn terminator in chat. If the processor
  cannot render an unfinished assistant turn, training stops.
- A true or null value, or no `ended` column, keeps the normal ending.

### Reusing a labelled dataset

To train again on data already generated, with different settings or after editing
labels, name the files instead of the prompt file:

```sh
trlx kto --model MODEL --dataset-train RUN_DIR/kto-train.jsonl --dataset-eval RUN_DIR/kto-eval.jsonl \
  --desirable-weight 2.0
```

The same settings can live in `run.toml` under `[methods.kto.sampling]`,
`[methods.kto.judge]`, and `[methods.kto.rewards]`; `trlx kto --help` lists each flag's
config key. `trlx check kto` validates the settings without sampling. A sampling or
judge request that exhausts its retries is dropped and the run continues without that
completion; the summary counts the drops.

## Tutorial: SFT replay

Replay mixes the base model's own answers into training to limit changes in
behavior you want to keep. [Preserving behavior](#preserving-behavior-replay)
explains the two objectives. Generate `replay.jsonl` with `replay-build` on
representative prompts, then supply:

```sh
trlx sft --model MODEL --dataset DATA \
  --replay-dataset replay.jsonl --replay-fraction 0.2 --replay-kl-coef 0
```

The fraction requests a share of the final training mixture, strictly between 0 and 1.
Rounding and a minimum of one replay row can change that share for small datasets.
Replay must match training columns and never enters evaluation. `--no-replay` disables
configured replay for one run. Persist these values in `[methods.sft.replay]` as
`dataset`, `fraction`, and `kl_coef`.

A positive `kl_coef` additionally penalizes drift from the original model. It requires
omitting `loss_type` and disabling `use_liger_kernel`, `packing`, and `padding_free`.
Add `replay_kl` to `[methods.sft.ranges]` to display that metric.

## Interactive dataset authoring

From the repository root, start the FastAPI interface:

```sh
python -m dataset.cli ui --host 127.0.0.1 --port 8000
```

Both arguments are required; `--port` accepts 1..65535. Open the chosen address
in your browser. Deployment and access controls are the operator's responsibility.

Enter a user prompt and optional system prompt, then configure at least two
output cards with their own endpoint URL, model, and optional API key. Enable
only the sampling overrides you want sent. Each card has editable timeout and
retry settings, initially 120 seconds and 2 retries. Generate compares independent
responses; reasoning and answers can both be edited. Prompts remain populated,
with separate clear buttons for user, system, or both.

Choose reasoning, answer, or both and use each card's **Add to dataset** button.
Any number of candidates can be added. The user is always saved; the system
prompt is excluded. Excluding reasoning omits its field; excluding the answer
leaves an empty assistant message. Adding captures the current user prompt, including
edits made after generation. Later edits do not change examples already pending.

The pending collection, prompts, edited responses, endpoint settings, and API keys
persist in this browser's localStorage for the same origin. **Save dataset** appends
unique examples to the selected `.jsonl` path on the server. Relative paths use the
server's working directory; the parent must exist. Existing contents are preserved
through staged publication. Exact duplicates include reasoning presence and text.
Successful saves clear submitted examples; failures retain them for retry. Use one
UI process for a destination and avoid concurrent writes from other applications.

### Reusable Context builder

`dataset context` incrementally builds the exact messages array accepted by
`generate --context-file`. The JSON file is the durable state; no separate
workspace or export step exists.

```sh
dataset context create security-context.json

# Add ordinary messages from stdin, a file, or short inline text.
dataset context add security-context.json --role user < research-question.txt
dataset context add security-context.json --role assistant --content-file analysis.txt
dataset context add security-context.json --role user --text "Apply those findings."

# Represent supplied data as fabricated retrieval without executing that tool.
dataset context tool security-context.json \
  --name web_search \
  --arg 'query=JWT verification requirements' \
  --content-file search-results.txt
dataset context tool security-context.json \
  --name read_file \
  --arg 'path=manual.md' \
  --content-file manual.md

# Inspect structure without printing the full content, then validate it.
dataset context outline security-context.json
dataset context show security-context.json 3 --count 2
dataset context validate security-context.json
```

Content ingestion and message representation are independent: a result read
from any local file or stdin may be represented using any caller-selected tool
name and arguments. The builder only creates messages; it does not fetch URLs,
run commands, query services, or generate responses. Mutations use staged
replacement and must be serialized for one Context file. See
[SPEC-context-packages.md](SPEC-context-packages.md) for insertion, replacement,
range editing, raw-message, validation, and formatting contracts.

### Stateless CLI authoring

Use `generate` and `save` independently of the web server. Each reads one JSON
object from stdin and returns JSON on stdout; progress/errors go to stderr.
Keep those streams separate when capturing responses. Run these commands from the
repository root with your project environment's Python executable:

```sh
python -m dataset.cli generate --context-file context.json <<'JSON'
{"endpoint":"http://localhost:8000/v1","model":"served-model","user":"Explain this.","system":"","sampling":{},"timeout":3600,"retries":0}
JSON
```

Replace endpoint/model with your served model. `--context-file` is optional;
when supplied it must name a UTF-8 JSON array of message objects. Its entries
are sent unchanged between system and user. Relative paths use the working
directory. Context is not accepted in stdin JSON.

`endpoint`, `model`, `user`, `sampling`, `timeout`, and `retries` are required.
`system` is optional and defaults to empty. For authentication, add
`"api_key":"ENVIRONMENT_VARIABLE"`; the CLI resolves it from the environment or
`.env`, with existing environment values taking precedence. Omission means no
authentication. `sampling: {}` sends no overrides. The example allows one hour
and disables automatic retries so long reasoning runs can finish. Supported
controls and constraints are in `python -m dataset.cli generate --help`.

Generation returns `{"answer":"...","reasoning":"..."}` without saving it.
Repeat for other candidates, edit/select responses, then explicitly save:

```sh
python -m dataset.cli save <<'JSON'
{"path":"examples.jsonl","examples":[{"messages":[{"role":"user","content":"Explain this."},{"role":"assistant","content":"Edited answer"}],"reasoning":"Edited reasoning"}]}
JSON
```

Store reasoning as a separate top-level string, without manually added reasoning
delimiters. Omit `reasoning` for answer-only examples; use empty assistant content
for reasoning-only examples. Save accepts exactly one user turn followed by one
assistant turn, without system or Context, and returns `{"added":N,"duplicates":N}`.
Exact duplicates include reasoning presence and text. Existing bytes are preserved
through staged publication; no `--force` is needed. The destination parent must
exist. Run saves to the same destination sequentially, including browser saves.
The CLI retains no workspace or pending collection.

## Agent-assisted dataset authoring

The authoring workflow produces supervised examples in the target model's own
voice: each row is a self-contained user prompt, the model's reasoning, and its
answer, generated by the target model and repaired only where defective. An
agent runs the workflow by following [DATASET-AUTHORING.md](DATASET-AUTHORING.md);
invoke that file explicitly to start a session. The agent reads the saved
session settings from `dataset-authoring.toml` (endpoint, model, destination,
full-sequence token limit, and the tokenizer and scoring probes for the model),
confirms them, and asks for the topic, the batch size, the likelihood acceptance
policy, whether to use Context-assisted generation, and how to dispatch the
reviewer. Approval of the scenario list then authorizes generating and editing
the whole batch; each finished row is shown to the user and saved only after the
user approves it.

### How a row is made

1. **Generate.** The agent sends the prompt, and optionally a Context, through
   `dataset generate` and keeps the untouched response.
2. **Edit under contract.** Only defects are repaired: false claims, grammar,
   contradictions, drafting residue, and references to material that will not be
   in the saved row. Edits are exact literal replacements applied once to the
   untouched text; sound reasoning is preserved verbatim.
3. **Validate.** The complete example is rendered with the training tokenizer
   and template and counted against the limit. The reasoning and answer spans
   are scored for mean log-probability before and after editing, including a
   fixed-context comparison that isolates answer wording changes; candidates
   must stay within the agreed threshold.
4. **Review.** An adversarial reviewer compares the untouched and edited
   reasoning against the contract and rules `ACCEPT` or `REVISE`. The ruling is
   binding.
5. **Save and verify.** After the user approves the row, `dataset save` appends
   it; the agent confirms the saved fields match the scored candidate byte for
   byte and that earlier rows are unchanged.

When an edited example still exceeds the token limit, the "Fitting the token
limit" rule in DATASET-AUTHORING.md applies: regenerate with a better Context or a
narrower prompt when the reasoning does not demonstrate understanding or the
prompt asked too much; otherwise cut the answer from the end, never good
reasoning.

### Context-assisted generation

Rather than packing facts into the saved prompt, the agent builds a Context: a
research conversation, in the exact messages format `generate --context-file`
accepts, in which user questions motivate retrieval, fabricated tool calls return
verified source passages, and assistant turns analyze them. The Context teaches
the target model the topic so that its own reasoning demonstrates understanding;
the Context itself is excluded from the saved row. Three gates precede
generation: a provenance gate (every tool result comes from a retrieval or
execution that actually happened, with its location recorded), a printed
sufficiency challenge (the case for, the case against, and a `READY` or
`NOT READY` adjudication), and a rendering check that the Context, the prompt,
and the generation reserve fit the model's context window. Saved Contexts live in
`contexts/NAME.json` with a `contexts/NAME.txt` description and are reused across
scenarios on the same topic.

### Authoring tools

`authoring/` holds the scripts that perform the mechanical steps. They read
`dataset-authoring.toml`; source extraction needs the `authoring` extra:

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

Each script's `--help` documents its inputs, and `tests/test_authoring.py`
covers their silent-failure points. Token counting and likelihood scoring use the
endpoint's tokenizer and completions API as recorded in `[probes]`; they apply to
training only when that rendering matches the training template. See
[SFT reasoning supervision](#sft-reasoning-supervision) for training on the
saved reasoning field.

Independent generations can run concurrently within the endpoint's capacity and
are processed as each one completes; the agent launches separate `generate` requests, and concurrency is orchestrated
by the caller, not a batch option on `generate`. Keep saves to the same
destination sequential, including saves from other processes or the browser.

## Tutorial: endpoint generation and credentials

`ENDPOINT` is an OpenAI-compatible API base URL, including `/v1` when required;
`MODEL` is the served model name. CLI commands other than `dataset ui` load optional `KEY=value` entries from
`.env` in the working directory. Exported environment values take precedence.
`--api-key API_KEY` names the variable holding the key; it never takes the secret value.
Reward factories use `api_key = "API_KEY"`. Omit the option for unauthenticated servers.

```sh
dataset chat source.txt --out chat.jsonl \
  --questions-endpoint ENDPOINT --questions-model MODEL \
  --n 3 --max-tokens 1024 --concurrency 4 --timeout 120 --retries 2 \
  --api-key API_KEY
```

This generates questions from chunks, then answers each question using its source.
Exact duplicate questions are always removed across the run after list-marker and
surrounding-whitespace cleanup, before answer requests. The first occurrence is kept;
each removal is reported. Case, internal whitespace, and punctuation remain significant.
Here `--max-tokens` limits input chunks; the server controls answer length. Provide
both `--answers-endpoint` and `--answers-model` to use a different answer model.
`--questions-prompt FILE` defaults to `./prompts/chat-questions.prompt` and requires
`{chunk}` and `{n}`; `--answers-prompt FILE` defaults to `./prompts/chat-answers.prompt`
and requires `{chunk}` and `{question}`. Paths are relative to the working directory.

Output contains `messages` and separate `reasoning` by default. `--exclude-reasoning`
omits the reasoning column; it does not disable model reasoning. Configure the server's reasoning
parser; inline reasoning is rejected unless `--strip-reasoning-tags` removes a complete
leading block. An unclosed block is always an error. The two flags are independent;
use both to strip inline tags and omit the separate reasoning column.

To reserve one of ten questions per chunk for evaluation, add
`--n 10 --eval-n 1 --out training.jsonl --eval-out eval.jsonl` to `dataset chat`.
`--eval-n` defaults to zero; a positive value must be smaller than `--n` and requires
`--eval-out`. After deduplication, the last requested number of retained questions
per chunk goes to evaluation and the rest to training. Short chunks contribute up
to that number; skipped answers reduce counts without reassigning questions.
Both destinations are validated before requests and staged before either is published
unless `--no-staging` is set. Existing outputs require `--force`.

For a synthetic CPT evaluation dataset:

```sh
dataset eval-build train.jsonl --out eval.jsonl \
  --endpoint ENDPOINT --model MODEL --max-tokens 1024

trlx sft --model MODEL --no-split \
  --dataset train.jsonl --dataset-eval eval.jsonl \
  --eval-strategy steps --eval-steps 5
```

For best results, generate summaries using the same model you'll use this data set to train.

Each input row must contain nonempty string `text`; output contains one factual prose
summary in `text` per input row, in the same order. JSONL, JSON, CSV, and Parquet are
supported. `--max-tokens` is a positive completion-token limit, not a source chunk limit.
`--summary-prompt FILE` defaults to `./prompts/eval-build-summary.prompt`; its contents
are the system message, with each source row supplied separately as the user message.
Train on all original chunks; generate summaries once and reuse them for the step-zero
baseline and subsequent ordinary evaluations through `--dataset-eval`.

Inputs and destination are validated before requests. Empty or malformed replies and
any `finish_reason` other than `"stop"` (including missing metadata) fail with the source
row number, without publishing an incomplete dataset. Separate reasoning is excluded;
inline reasoning follows the same `--strip-reasoning-tags` policy as `chat`.
Existing outputs require `--force`; `--no-staging` controls publication only.

### Sampling and judging saved responses

`dataset sample` selects existing rows. `dataset responses` generates new answers.
Put one nonempty string `prompt` per row in `prompts.jsonl`. To collect four
chat replies per prompt from the model served at `ENDPOINT`:

```sh
dataset responses prompts.jsonl --out replies.jsonl --endpoint ENDPOINT --n 4 --max-tokens 2048
```

Each request sends one user message to `/chat/completions` without naming a model.
Use `--context-file FILE` to prepend a JSON array of messages. The token budget
covers reasoning and answer together. The output groups replies by prompt and
contains only `prompt`, `completion`, `reasoning` (empty string if absent), and
`finish_reason` (null if absent). You can [use the file for KTO](#chat-responses)
or evaluate the replies without training.

Blank answers are rejected. A dropped request produces no row; if every request
is dropped, the command fails. During generation, `replies.jsonl.partial.jsonl`
holds completed replies in completion order. It survives interruption or failure
and is removed on success. Replacing an existing partial file requires `--force`.

To apply a second, stricter test to previously accepted KTO examples, without resampling:

```sh
dataset filter kto-labelled.jsonl --where 'label == True' --out candidates.jsonl
dataset judge candidates.jsonl --out judged.jsonl --name strict \
  --prompt strict.prompt --endpoint ENDPOINT --n 8 --max-tokens 2048
dataset filter judged.jsonl --where 'strict_yes == 1' --out best.jsonl
```

`judge` fills each row's `--column` text (default `completion`) into the `{text}`
placeholder of the prompt file and asks the endpoint `--n` times. It keeps every input
column and adds five named after `--name`: `strict` (Yes, No, or Split when the verdicts
differ), `strict_yes` (the share of Yes verdicts, 0 to 1), and `strict_votes`,
`strict_reply`, `strict_reasoning` (lists in request order). It changes no existing
column, so the selection is a separate `filter` step. `--model` is optional.

In one [Granite experiment](KTO-PIPELINE.md), about a third of the negative
single judgments at sampling temperature 1.0 were on passages the judge usually
accepted. Repeating the judgment measures agreement, not the severity of a defect.

While it runs, stderr shows a tally such as
`judged 480 of 2,069 rows: 171 all Yes (35.6%), 96 all No, 213 split; Yes verdicts 61.2%`,
and each completed row is appended at once to `judged.jsonl.partial.jsonl`. Stop the run
when the ratio is clearly off: the partial file keeps the verdicts received so far. It is
removed when the run finishes and the complete output is written.

`dataset chat`, `dataset eval-build`, `dataset judge`, and `dataset responses` share optional request settings:
`--concurrency` defaults to 4 (positive integer), `--timeout` to 120 seconds (finite and
positive), and `--retries` to 2 (nonnegative integer). All accept `--api-key ENVVAR`.
Retries apply per request to transport failures, retryable HTTP statuses, and malformed
response encoding, JSON, or message fields. Successful requests remain in memory and
are not repeated. Retry notices name the failed request, cause, attempt, and backoff.
A request that exhausts the retry budget is dropped: the command continues, leaves that
item out of its output, and reports it. Partial files retain completed rows, not a request queue.
Explicit incomplete-generation results remain errors rather than automatic retries.
Waiting notices identify every active request by number, elapsed request/attempt time,
retry attempt, and whether it is awaiting the endpoint or backing off. They report queued
requests and completed responses retained in memory. Server-side progress is unavailable;
the socket timeout is not a total request deadline.

For replay generation through an endpoint:

```sh
trlx replay-build --model MODEL --endpoint ENDPOINT \
  --prompts prompts.jsonl --out replay.jsonl --max-tokens 256 \
  --timeout 120 --retries 2 --concurrency 4 --api-key API_KEY
```

Prompts need `prompt` or `messages`. Here `--max-tokens` limits the completion.
Endpoint mode requires `--timeout` (seconds per request), `--retries` (after the first
attempt), and `--concurrency` (simultaneous requests). Without `--endpoint`, generation
is local and endpoint-only options are rejected.

## Prompt files

`trlx init` copies these editable UTF-8 files into `prompts/` beside `--out`.
Training paths in `[prompts]` are relative to the config directory; dataset CLI
paths are relative to the working directory. Absolute paths are accepted.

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

For example, `[prompts]` contains
`quality_qa = "prompts/quality-qa.prompt"`. Only enabled features require their
files. Missing, unreadable, empty, invalid UTF-8, or invalid templates fail before
requests or model loading. Installed templates are used only by `init`; runtime
never falls back to them. The additional `llm-judge.prompt.example` is guidance,
not an active prompt. The judge prompt for [generated KTO data](#tutorial-generated-kto-data)
is a file you write, named by `--judge-prompt` or `[judge].prompt`, with a required
`{text}` placeholder; `init` does not create it.

Substitution is one pass: inserted source text is never interpreted as a template.
`{labels}` is a JSON list; `{choices}` is one `label: text` line per choice.
The JSON preset uses `[[ The JSON object must contain these top-level keys: {required_fields}.]]`:
the optional block is omitted when the row has no required fields, otherwise the
placeholder receives their JSON list. Keep each template's required placeholders.

For an existing configuration, create a fresh scratch directory and run
`trlx init --out SCRATCH/run.toml`, where `SCRATCH` already exists and contains
neither that config nor generated prompt files. Copy the needed prompt files and
`[prompts]` entries into your existing setup; author a separate judge rubric if
using `llm_judge`. Existing runs need their required prompt files and saved paths
before they can resume.

## Further reference

Run `trlx COMMAND --help` or `dataset COMMAND --help` for complete option references.
With dependencies installed, you can use the checkout directly:
`python -m trlx.cli` and `python -m dataset.cli` replace the installed command names.

[SPEC.md](SPEC.md) describes the command and training contracts.
[PLAN.md](PLAN.md#second-pass-review-of-phases-4-and-5) tracks known issues,
including reward scoring, distillation memory estimates, and display limitations.

- [Qwen4 MoE](QWEN4-MOE.md): memory measurements, native message encoding, and limits on packing.
- [Granite KTO experiments](KTO-PIPELINE.md): training data, checkpoint lineage, judge agreement, and unintended changes in the model's prose.
- [Gemma 4 gradient spikes](GEMMA4-GRADIENT-SPIKES.md): checkpoint replay, precision comparisons, and instructions for recreating the diagnostic probes.
- [DeepSeek-V4-Flash quantization-aware training](SPEC-deepseek.md): a separate NeMo AutoModel project. Its specification requires the training and publication paths to use the same FP4 and FP8 quantizers and the exported checkpoint to preserve the source layout.
