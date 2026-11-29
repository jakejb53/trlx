# Continued pretraining with trlx

How `trlx sft` trains a model on raw text, how to turn a corpus into rows, how to
evaluate and size a run, and how to read one. Mechanism statements below were checked
against the installed TRL 1.13.0 SFT trainer and config, PEFT, and the trlx source;
figures labelled "experience" are not from the code.

Contents

1. [What CPT changes and when to use it](#1-what-cpt-changes-and-when-to-use-it)
2. [One training row, exactly](#2-one-training-row-exactly)
3. [Preparing the corpus](#3-preparing-the-corpus)
4. [Evaluation](#4-evaluation)
5. [Worked example: literary style on a base model](#5-worked-example-literary-style-on-a-base-model)
6. [Sizing a run](#6-sizing-a-run)
7. [Reading a run](#7-reading-a-run)
8. [Settings reference](#8-settings-reference)

## 1. What CPT changes and when to use it

Continued pretraining (CPT) is next-token prediction on plain text. There is no prompt,
no answer, and no chat template: a row is a passage, and every token of it is a
training target. In trlx it is `trlx sft` on a dataset whose rows have one text column.

SFT on `messages` teaches a model how to respond to a request. CPT teaches it what
text looks like: its vocabulary, rhythm, and register, and to a lesser degree the facts
it contains. That makes CPT the right tool when:

- You have text but no question/answer pairs, and the goal is for the model to write
  like the corpus or be at home in its domain.
- The model will be used through a completions endpoint (`/v1/completions`), where it
  continues text rather than answering a turn. A base (non-chat) model is the natural
  starting point.
- You want domain text absorbed before a later instruction-tuning run.

Two goals pull the settings in different directions, and the rest of this guide refers
to them:

- **Style or domain adaptation.** The model should write like the corpus. Held-out text
  is the right test, and a small adapter and few epochs are usually enough.
- **Knowledge absorption.** The model should recall what the corpus says. Holding out
  chunks hides the very facts you want learned, so evaluation uses summaries of the
  training text instead (section 4), and capacity and epochs go up.

CPT is the wrong tool when you need the model to follow instructions about the
material; raw text does not teach a request/response format. Build `messages` rows
(`dataset chat`) and use SFT for that.

## 2. One training row, exactly

For a row with a text column and no `messages`, `prompt`, or `completion`, TRL's SFT
preparation does the following, in order.

1. **EOS.** If the row has a column literally named `text` and its value does not
   already end with the tokenizer's EOS token, the EOS token is appended. The rule is
   keyed on the column name, not on `dataset_text_field`: text in a column with any
   other name is never given an EOS. Section 3 uses this.
2. **Tokenization.** The column named by `dataset_text_field` (default `text`) is
   tokenized with the tokenizer's own special tokens. For many tokenizers that adds a
   BOS token at the start of every row.
3. **Labels.** Every token is a target: labels equal the input ids. Nothing is masked,
   because a text row has no prompt or assistant span to exclude.
   `completion_only_loss` and `assistant_only_loss` do not apply.
4. **Truncation.** Without packing, a row longer than `max_length` is cut to its first
   `max_length` tokens (`truncation_mode = "keep_start"`; `keep_end` is deprecated in
   TRL). The default `max_length` is 1024, so a corpus chunked larger than that is
   silently cut unless you set it. An EOS appended in step 1 is the last token and is
   the first thing truncation removes.
5. **Batching.** Rows in a batch are right-padded to the longest row. Padding positions
   are excluded from the loss.
6. **Loss.** Cross-entropy of each token given the tokens before it, averaged over the
   non-padding tokens of the batch. TRL's default `loss_type` (`chunked_nll`) computes
   the same value as plain negative log-likelihood in memory-bounded chunks.

Two consequences matter for CPT:

- **A row is a unit.** Nothing carries over between rows. The model never sees the end
  of one chunk followed by the start of the next, so context longer than a row is not
  learned from this data.
- **EOS teaches stopping.** With an EOS on every row, the model learns that text ends
  where a row ends. That is correct when a row is a whole document. When rows are
  arbitrary chunks cut from longer works, it teaches the model to stop after about one
  chunk's length, which shows up at inference as completions that end early.

Packing (`--packing`) changes steps 4 and 5: rows are grouped into blocks of
`max_length` tokens instead of being truncated and padded individually. The strategies
differ in what they do with a row longer than `max_length`: `bfd` truncates it,
`bfd_split` splits it into further pieces, and `wrapped` concatenates everything and
cuts at block boundaries regardless of row boundaries. `bfd` and `bfd_split` also turn
on padding-free batching, which TRL documents as supported only with FlashAttention.
When rows are already chunked to fit `max_length`, packing has little to gain.

## 3. Preparing the corpus

### Cleaning

The model reproduces what the corpus contains, including its defects: footnote numbers
left in the text, markup, web addresses, stray symbols. Clean the text file before
chunking. From the repository root:

```sh
python scripts/clean_text.py corpus.txt --min-line-chars 40 --dry-run | less
python scripts/clean_text.py corpus.txt --min-line-chars 40 --out clean.txt
```

- `--min-line-chars N` drops a line shorter than N characters unless it ends a sentence;
  headings and page furniture go this way.
- Repairs are made in place: mis-decoded characters, footnote numbers, ellipses written
  as `…` or `. . .` (both become `...`), bullets, web addresses, markup tags, a missing
  space after a comma, curly quotes and primes (they become `"` and `'`), whitespace
  inside quotation marks (`that.’ ”`), and irregular spacing.
- A line holding a defect with no repair is dropped whole: a malformed word, a figure
  reference, or a run of three or more capitalised words.
- Clean a text once. The footnote repair misreads text whose quotes are already
  converted (`5'9"`), so a second run over cleaned output makes wrong repairs.
- `--dry-run` writes nothing and prints each change as the line number and rule, the
  text as it was, and the text as it will be. Read it before writing the output.

The same defect definitions drive the prose rewards in [RL.md](RL.md), so a later RL
stage penalizes what cleanup removes.

### Chunking

`dataset cpt` turns a UTF-8 text file into rows with one `text` column, each holding
one chunk of at most `--max-tokens`.

```sh
dataset cpt corpus.txt --max-tokens 4096 --tokenizer MODEL --out chunks.jsonl
```

- Paragraphs (separated by a blank line) are kept whole and packed into a chunk while
  they fit. A paragraph over the limit is split at sentence ends; a single sentence
  over the limit is cut into the longest pieces that fit, without regard to words.
- **Without `--tokenizer`**, tokens are estimated as characters / 3.5. That is close
  for English prose and an undercount for dense text: other scripts, heavy punctuation,
  or symbol-laden passages can run near 2 characters per token, so a chunk estimated at
  4096 tokens can be more than 7,000.
- **With `--tokenizer MODEL`**, the limit is enforced with that model's tokenizer, and
  the count includes the special tokens the tokenizer adds. A chunk at the limit then
  fits a trainer `--max-length` of the same value. The one exception is a column named
  `text`, where the EOS that TRL appends makes a full chunk one token over; use the
  rename below or chunk to one token less.

Use `--tokenizer` whenever the corpus is going to one known model. The estimate remains
useful for a quick pass or when the same chunks will serve several models.

### Choosing a chunk size

A chunk can be no longer than the `max_length` you can afford in memory (section 6),
and nothing longer than a chunk is learned as a continuous passage (section 2). Within
that bound, longer chunks carry more context per row and fewer row boundaries. Chunk
size and `--max-length` should be the same number.

### EOS and mid-work chunks

`dataset cpt` writes a column named `text`, so by default every chunk gets an EOS. For
chunks cut from longer works, rename the column and tell the trainer which column holds
the text:

```sh
dataset fields chunks.jsonl --rename text=passage --out passages.jsonl
trlx sft --model MODEL --dataset passages.jsonl --dataset-text-field passage ...
```

No EOS is then appended to any row (section 2, step 1). This relies on TRL's rule being
tied to the column name, and holds for the pinned TRL 1.13.0.

Keep the `text` name, and the EOS, when each row is a complete document.

`--synthetic-dataset-eval` requires the column to be named `text`, so it cannot be
combined with the rename. A separate evaluation file must use the same column name as
the training file.

### Rows that do not fit

Before loading weights, trlx scans every row with the model's tokenizer and warns when
rows will lose tokens, with their count, their indices, and the tokens discarded:

```
Training: 120 of 4,800 rows (2.5%) will lose tokens. (projected)
```

At the review prompt, `v` lists those rows with their token count, tokens lost, and
characters per token, and `v N` prints one in full as the trainer would see it, with
the truncation point marked. A characters-per-token figure far below the rest of the
corpus identifies dense rows, which are often noise: tables, markup, encoding damage.

There are three ways to respond:

- **Re-chunk with `--tokenizer`.** Every chunk then fits, and nothing is lost. This is
  the fix when the over-length rows are good text.
- **`--exclude-truncated-rows`.** Removes exactly the rows the warning reports from
  training and evaluation instead of truncating them. This is the fix when those rows
  are noise you would rather not train on at all.
- **Accept truncation.** Each affected row still contributes its first `max_length`
  tokens; only the tail is lost.

Raising `--max-length` to cover a few long rows makes every batch that contains one
cost that much memory, and is rarely the right answer.

## 4. Evaluation

A CPT run's evaluation set decides what `eval_loss` means. Every fresh run with
evaluation enabled measures the starting model at step zero, so later values have a
baseline.

| Option | Evaluation rows | `eval_loss` measures |
| --- | --- | --- |
| End split (`eval_fraction`, the `init` default of 0.1) | The final `ceil(rows × eval_fraction)` rows of the file | Loss on text the model did not train on, from the end of the corpus |
| `--shuffle-eval-data` | The same number of rows, chosen at random from the whole file | Loss on unseen text drawn from across the corpus |
| `--synthetic-dataset-eval` | One model-written summary per training row, generated at run start | Whether the content of the training text was absorbed |
| `dataset eval-build`, passed as `--dataset-eval` | The same kind of summaries, generated once through an endpoint and reused across runs | The same, comparable between runs |

Choosing:

- **Style or domain adaptation: a held-out split.** Unseen passages in the same style
  are exactly the test. When the file is ordered by work or author, the end split holds
  out only the last one; `--shuffle-eval-data` gives a set that represents the whole
  corpus. Neighbouring chunks of one work then land on both sides of the split, which
  is fine for a style measurement and makes the number optimistic as a measure of
  generalization to unseen works.
- **Knowledge absorption: summaries.** With a held-out split, the held-out chunks'
  facts are never trained on. Summary evaluation trains on every row and asks whether
  the model now finds a restatement of that content more predictable. The summaries
  derive from training material, so this measures absorption, not generalization.

Both summary options need `text` rows. `--synthetic-dataset-eval` uses the positive
`--max-length` as the generation limit for each summary and saves the result in the
run directory as `synthetic-eval.jsonl`, which resume reuses.

## 5. Worked example: literary style on a base model

Goal: a base model that continues text in the style of a corpus of literary prose,
served through `/v1/completions`. The corpus is one text file of whole works.

### Chunk and rename

```sh
# Exact 4096-token chunks for this model's tokenizer.
dataset cpt corpus.txt --max-tokens 4096 --tokenizer MODEL --out chunks.jsonl

# Chunks are cut from longer works: rename the column so no EOS is appended.
dataset fields chunks.jsonl --rename text=passage --out passages.jsonl
```

### Train

`run.toml` is the host's file: `trlx init` wrote dtype, batching, LoRA, and evaluation
defaults. Everything specific to this run goes on the command line and is recorded in
the run directory's `config.toml`.

```sh
trlx sft --model MODEL --dataset passages.jsonl \
  --dataset-text-field passage --max-length 4096 --shuffle-eval-data \
  --num-train-epochs 3 --lr-scheduler-type cosine --warmup-steps 45 \
  --per-device-train-batch-size 2 --gradient-accumulation-steps 4 \
  --per-device-eval-batch-size 2 \
  --eval-strategy steps --eval-steps 50 --save-total-limit 18 \
  --lora-r 16 --lora-alpha 32 \
  --lora-target-modules '.*\.language_model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)'
```

Notes on that command:

- `--dataset-text-field passage` names the renamed column. `--max-length 4096` matches
  the chunk size; without it TRL's default of 1024 would discard three quarters of
  every chunk.
- `--shuffle-eval-data` holds out a random 10% (`eval_fraction = 0.1` from `init`)
  because the file is ordered by work.
- The step numbers come from section 6's arithmetic for 4,800 training rows on two
  GPUs: 16 rows per optimizer step, 300 steps per epoch, 900 in total. Warmup is 5% of
  that, evaluation runs six times per epoch, and `--save-total-limit 18` keeps every
  checkpoint, since checkpoints follow evaluation and `init` writes a limit of 2.
- `--lora-r 16 --lora-alpha 32` replace `init`'s rank 8 and alpha 16. The learning rate
  is `init`'s SFT value of 1e-4.
- `--lora-target-modules` restricts the adapter to the language model. `init` writes
  `all-linear`, which on a multimodal checkpoint also adapts the vision tower. A single
  value is a string, which PEFT matches as a regular expression that must match each full
  module name; repeat the flag to give a list of name suffixes instead. Module names
  are the model's own. Preflight reports the resolved targets per submodule path; check
  that only the intended paths appear.

Before loading weights, trlx prints the settings and the assessment. With exact chunks
and a renamed column there should be no truncation warning; if there is one, section 3
covers the choices. Enter continues, `q` quits.

### Pick a checkpoint and merge

```sh
# RUN_DIR is the directory printed at startup. N is the step with the lowest eval_loss.
trlx merge --base MODEL --adapter RUN_DIR/checkpoint-N --out merged
```

The merged directory is a plain model. Serve it with any OpenAI-compatible server and
call `/v1/completions` with the opening of a passage as the prompt.

### What to expect

- `eval_loss` at step zero is the base model's loss on the held-out passages. It falls
  quickly in the first epoch and then flattens.
- `train_loss` keeps falling after `eval_loss` stops. The step where `eval_loss`
  turns upward is where the adapter starts memorizing passages; take the checkpoint at
  the minimum, not the last one.
- Experience, not code: on a few thousand passages, a style adapter usually reaches its
  `eval_loss` minimum between the first and third epoch, and the drop from the baseline
  is small, often only a few hundredths of a nat for a strong base model. The change
  in generated text is much more visible than the change in loss.
- No EOS was trained, so a completion runs to the server's `max_tokens`. Set that, or
  stop strings, on the request.

## 6. Sizing a run

### Step arithmetic

Terms: B is `per_device_train_batch_size`, W is the number of training GPUs, A is
`gradient_accumulation_steps`.

| Quantity | Value |
| --- | --- |
| Evaluation rows (split) | `ceil(rows × eval_fraction)` |
| Training rows | rows minus evaluation rows, minus any excluded rows |
| Rows per optimizer step | B × W × A |
| Optimizer steps per epoch | training rows / (B × W × A), rounded up |
| Total steps | steps per epoch × `num_train_epochs` |

Example: 5,334 rows with `eval_fraction = 0.1` give 534 evaluation and 4,800 training
rows. With B = 2, W = 2, A = 4, that is 16 rows per step, 300 steps per epoch, and 900
steps for three epochs. The run's `assessment.json` records the projected update count.

Checkpoints follow the evaluation schedule. With `--eval-strategy steps --eval-steps N`
there is one checkpoint every N steps, and `save_total_limit` (2 from `init`) keeps
only the most recent ones. To choose a checkpoint by `eval_loss` afterwards, set
`--save-total-limit` to at least total steps / N.

### Memory

Activation memory scales with B × `max_length`; weights and optimizer state do not
depend on either. `init` enables gradient checkpointing, which stores one set of layer
inputs instead of every intermediate activation. A costs no memory: raising it enlarges
the effective batch at the same peak usage. It does cost optimizer steps: each doubling
of A halves the steps per epoch, and on a small corpus the number of steps is usually
the scarcer resource.

trlx chooses data-parallel training when the model at its dtype fits one GPU with
headroom, and sharded training otherwise; the choice is printed at startup. If a run
exhausts memory, halve B and double A to keep the same rows per step.

A full fine-tune of a multimodal checkpoint on text rows leaves the vision tower
without gradients. Under data-parallel training, add `--ddp-find-unused-parameters`,
or the run fails at its second step.

### LoRA or full fine-tuning

Experience, not code.

- **Style or domain adaptation.** A LoRA of rank 16 to 64 on the attention and MLP
  projections is enough; the change being learned is low-dimensional. Learning rate
  around 1e-4, 1 to 3 epochs.
- **Knowledge absorption.** Facts need capacity. Use a higher rank (64 and up) or full
  fine-tuning (`--no-lora`), and more epochs; expect the training text to be seen
  several times before recall is reliable. A full fine-tune wants a much lower learning
  rate, on the order of 1e-5.

TRL's own `learning_rate` default is 2e-5, sized for full fine-tuning; `init` writes
1e-4 for SFT because it also writes a LoRA.

### Warmup and schedule

Experience, not code. A warmup of about 5% of total steps and a cosine schedule are a
safe default. Gradients are clipped to `max_grad_norm` (1.0 by default), which bounds
the occasional outlier batch.

When the right length is not known in advance, use `--lr-scheduler-type
constant_with_warmup` with a generous `--num-train-epochs` instead. A decaying schedule
is a function of the total step count, so it fixes the run's length at launch and its
intermediate checkpoints are saved mid-decay. At a constant rate every checkpoint is a
valid stopping point: cancel the run when one is good enough, and resume from the last
checkpoint to continue. A cancelled run writes no final checkpoint, so the evaluation
interval sets how much work a stop can lose.

## 7. Reading a run

Metrics are in `metrics.jsonl`; `[ranges]` picks the display columns and marks
out-of-range values. The ones that matter for CPT:

| Metric | Meaning | Healthy | Failure signature |
| --- | --- | --- | --- |
| `loss` (shown as `train_loss`) | Mean negative log-likelihood per token over the step, in nats | Noisy, trending down | Rising steadily after warmup: learning rate too high |
| `eval_loss` | The same on the evaluation set | Falls from the step-zero baseline, then flattens | Rising while `loss` falls: memorization; stop and take the earlier checkpoint. Above the baseline at the first evaluation: the run is damaging the model |
| `mean_token_accuracy` (shown as `tok_acc`) | Fraction of tokens where the top prediction is the actual next token | Rising slowly | Flat with falling `loss` is normal; prose has many acceptable next tokens |
| `entropy` | Mean entropy of the predicted distribution | Gradual change | Sharp drop: the model is becoming overconfident on memorized text |
| `grad_norm` | Gradient norm before clipping | Mostly near or below 1 after warmup | Rising steadily together with `loss`: learning rate too high. Isolated spikes with an ordinary `loss` are clipped and cost one update each; see "Spikes: data or not" below |

Reading the numbers:

- `exp(loss)` is perplexity. A fall in `eval_loss` from 2.15 to 2.05 is about a 10% drop in
  perplexity on unseen text.
- Each logged step averages only B × W × A rows. With 16 rows per step, a single
  step's `loss` moves by a tenth or two from batch content alone; read the trend, and
  read `eval_loss` for decisions.
- The line display's `Baseline Δ` column is the change from the first logged value of
  each loss, which for `eval_loss` is the step-zero measurement.
- An `!` beside a value means it left the interval in `[ranges]`; it is a display
  marker, not a judgment.

**Spikes: data or not.** A spike can come from an unusual row or from the computation
itself, and the two need different responses. To tell them apart, measure one row per
step against weights that do not move, using the run's own model, dataset, and LoRA flags:

```sh
trlx sft --model MODEL --dataset FILE --no-split --gpus 0 --no-verify \
  --per-device-train-batch-size 1 --gradient-accumulation-steps 1 \
  --train-sampling-strategy sequential --lr-scheduler-type constant \
  --learning-rate 1e-9 --max-steps N
```

Step k is row k of the file. Run it twice. Rows that spike both times are the cause:
inspect or remove them. If different rows spike each time, the data is not at fault and
neither filtering it nor lowering the learning rate will help. Keep the rows per
optimizer step small in that case, because a spike spends the whole step it lands in.

Every evaluation and the completion produce a factual recap with loss charts.
`trlx show RUN_DIR` renders the same tables from any terminal.

Loss cannot tell you whether the output reads the way you want. After picking a
checkpoint, merge it and sample: give it the opening lines of passages that were held
out and read what it writes.

## 8. Settings reference

**Dataset shape.** One text column per row. Any other column is carried along and
ignored. A row with `messages`, or with `prompt` and `completion`, is not a CPT row.

**trlx flags and `[dataset]` keys used in this guide:**

| Flag | Config | Effect |
| --- | --- | --- |
| `--dataset-text-field NAME` | `dataset_text_field` (top level) | Column holding the text; default `text`. Only a column named `text` receives an EOS |
| `--max-length N` | `max_length` (top level) | Token limit per row |
| `--eval-fraction F` | `[dataset] eval_fraction` | Share of rows held out for evaluation |
| `--shuffle-eval-data` | `[dataset] shuffle_eval_data` | Hold out a random sample instead of the final rows |
| `--exclude-truncated-rows` | `[dataset] exclude_truncated_rows` | Remove rows that would be truncated instead of truncating them |
| `--synthetic-dataset-eval` | `[dataset] synthetic_dataset_eval` | Evaluate on model-written summaries of the training rows; requires a `text` column |
| `--dataset-eval FILE` | `[dataset] dataset_eval` | A separate evaluation file, for example from `dataset eval-build` |
| `--lora-r`, `--lora-alpha`, `--lora-target-modules` | `[peft]` | Adapter rank, scale, and target modules |
| `--no-lora` | no `[peft]` block | Full fine-tuning |
| `--ddp-find-unused-parameters` | `ddp_find_unused_parameters` (top level) | Allow parameters without gradients under data-parallel training; required for a full fine-tune of a multimodal checkpoint |

**Dataset commands:** `dataset cpt INPUT --max-tokens N [--tokenizer MODEL] --out FILE`;
`dataset fields FILE --rename text=NAME --out FILE`;
`dataset eval-build FILE --out FILE --endpoint URL --model NAME --max-tokens N`.

Installed TRL 1.13.0 defaults for the fields this document discusses, and what
`trlx init` writes in their place:

| Field | TRL default | `init` writes |
| --- | --- | --- |
| `dataset_text_field` | `"text"` | not written |
| `max_length` | 1024 | not written |
| `truncation_mode` | `"keep_start"` | not written |
| `packing` | false | not written |
| `packing_strategy` | `"bfd"` | not written |
| `loss_type` | `"chunked_nll"` | not written |
| `learning_rate` | 2e-5 | 1e-4 (in `[methods.sft]`) |
| `num_train_epochs` | 3 | 1 |
| `per_device_train_batch_size` | 8 | 1 |
| `gradient_accumulation_steps` | 1 | 8 |
| `lr_scheduler_type` | `"linear"` | not written |
| `warmup_steps` | 0 | not written |
| `max_grad_norm` | 1.0 | not written |
| `save_total_limit` | none | 2 |
| `eval_fraction` | n/a | 0.1 |
| LoRA | n/a | rank 8, alpha 16, dropout 0.05, `all-linear` |

`trlx sft --help` lists every field with its installed default and type.
