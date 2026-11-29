# Reinforcement learning with trlx

How `trlx grpo` and `trlx rloo` train a model against reward functions, what the
rewards have to look like, how to size a run, and how to read one. Algorithmic
statements below were checked against the installed TRL 1.13.0 trainers and
config dataclasses; figures labelled "experience" are not from the code.

Contents

1. [What RL changes and when to use it](#1-what-rl-changes-and-when-to-use-it)
2. [One optimizer step, exactly](#2-one-optimizer-step-exactly)
3. [Rewards](#3-rewards)
4. [Worked example: a surgical penalty](#4-worked-example-a-surgical-penalty)
5. [GRPO versus RLOO](#5-grpo-versus-rloo)
6. [Sizing a run](#6-sizing-a-run)
7. [Reading a run](#7-reading-a-run)
8. [Settings reference](#8-settings-reference)

## 1. What RL changes and when to use it

SFT gives the model a target sequence and every token of it carries gradient. The
model moves toward the examples, and because the weights serve every prompt, it moves
on prompts that were never in the data too. DPO and KTO give judgments about answers
you already have. RL gives neither: the model writes its own answers, a function
scores them, and the policy is pushed toward what scored higher than its siblings.

That makes RL the right tool when:

- You can check an answer but cannot write the one you want. Correctness against a
  reference, valid JSON, a regex-extractable field, a judge's score.
- You want to remove or strengthen one behavior and leave everything else alone. A
  reward that only fires on that behavior produces gradient only where it fires
  (section 4).
- You want to improve beyond what demonstrations show. SFT caps at imitating the
  data; RL optimizes the score.

It is the wrong tool when you have the answers you want. SFT on a hundred rows for a
few epochs is cheaper and more direct. It is also the only method here that needs a
second process: a TRL vLLM server generating completions on GPUs the trainer does not
use.

When the reward is a pass/fail gate rather than a graded score, there is an offline
alternative: `trlx kto` with `--prompt-file` samples completions once, labels each as
desirable or undesirable using the same `--reward` functions plus an LLM judge, and
trains on those labels. It needs no TRL vLLM server, weight sync, or importance
sampling, and any `/v1/completions` endpoint can do the sampling. The cost is that the
samples come from the starting model only: the policy does not see its own improved
output until you sample again from the trained model and run another round. Each
training row is a prompt plus its sampled completion, so set `--max-length` to at least
the token count of the longest prompt plus `--sample-min-tokens`; a smaller value
truncates rows after they were labelled. See
[generated KTO data](README.md#tutorial-generated-kto-data).

Two methods are available, `grpo` and `rloo`. Both are critic-free policy gradients
that use a group of sampled completions per prompt as the baseline. Section 5 covers
the differences; the rest of this document applies to both.

## 2. One optimizer step, exactly

Terms used throughout: B is `per_device_train_batch_size`, W is the number of
training GPUs, A is `gradient_accumulation_steps`, G is `num_generations`.

1. **Generation batch.** The trainer takes `generation_batch_size` rows from the
   dataloader. By default that is B × W × A, with `steps_per_generation` = A. It must
   be divisible by G, and G must be at least 2. The batch therefore holds
   `generation_batch_size / G` distinct prompts, each repeated G times. Rows left over
   after the last full generation batch are dropped for that epoch; the startup assessment
   reports the prompts-per-group figure and how many rows are dropped.
2. **Sampling.** Each repeated prompt is sent to the TRL vLLM server, which returns one
   completion per copy at `temperature` (default 1.0) up to `max_completion_length`
   tokens (default 512). Before generating, if the model has changed since the last
   sync, the trainer streams its weights to the server. With LoRA the adapters are
   merged into the base weights for the transfer and unmerged afterward, so the
   server always holds plain base-architecture weights. With the defaults above,
   generation and sync happen once per optimizer step.
3. **Scoring.** Every function in `[rewards].funcs` is called once with the whole
   generation batch and returns one number per completion. Weighted by
   `reward_weights` (equal unless set) and summed, that is the completion's reward.
   Each function's mean and std are also logged separately.
4. **Advantages.** Rewards are reshaped into groups of G. GRPO subtracts the group
   mean and, by default, divides by the group std. RLOO subtracts the mean of the
   other G−1 completions. The advantage is the only place reward enters training.
   A group whose rewards are all equal has advantage zero for every member and
   contributes nothing.
5. **Loss.** For each completion, the ratio of the current policy's probability to
   the sampling policy's probability is clipped to [1−ε, 1+ε] (ε = 0.2) and
   multiplied by the advantage. Positive advantage raises the completion's
   probability, negative lowers it; the clip caps how far one step can move.
   When `beta` is nonzero a KL term toward the starting model is added (section 5
   says where). With LoRA, "the starting model" is the same model with adapters
   disabled, so no second copy is loaded.
6. **Update.** One optimizer step over the accumulated micro-batches. The next
   generation batch samples from the updated policy.

`num_iterations` (default 1) reuses one generation batch for that many optimizer
steps before resampling; the clipped ratio is what makes the reuse safe.

## 3. Rewards

### The contract

A reward function is a Python callable:

```python
def reward(prompts, completions, completion_ids, **kwargs) -> list[float | None]
```

- `completions` are strings for a plain `prompt` column, or message lists when the
  prompt column is conversational. `prompts` match. `completion_ids` are token ids.
- Every other dataset column arrives in `kwargs` as a list aligned with
  `completions`, under the column's name. A gold answer column called `answer` is
  `kwargs["answer"]`. TRL also passes `trainer_state`, `log_extra`, and `log_metric`;
  accept `**kwargs` and ignore what you do not use.
- `log_extra(column, values)` adds one value per completion to the generation display
  (section 7). A column named `<function name>.spans`, holding a list of `[start, end]`
  character ranges per completion, marks those ranges in the displayed completion.
- Return exactly one value per completion. `None` means "this function does not
  score this completion": the completion is excluded from the baseline and gets zero
  advantage if every function returned `None` for it. A wrong length is an error.
- The function's `__name__` is the metric label: `rewards/<name>/mean` and
  `rewards/<name>/std`.
- An `async def` function is awaited concurrently with other async rewards.

Higher is better. Absolute scale never reaches the loss directly, only differences
within a group do, so a reward only needs to rank one prompt's completions
consistently. Under GRPO's default scaling the group is normalized to unit variance;
under RLOO and GRPO with `scale_rewards = "none"` the scale sets the step size.

### Supplying rewards

Rewards are a flag family. A declaring flag starts one entry of `[rewards].funcs`;
the modifier flags that follow it, up to the next declaring flag, belong to that
entry. Adjacency is the only grouping: a modifier before any declaring flag, or one
the preceding reward does not accept, is an error naming both flags and the
accepted modifiers, and a missing required modifier is an error at parse time. Any
reward flag on the command line replaces the configured list rather than extending
it. Every value is literal; the shell is the only quoting layer, so a regex is
written once, as it is, inside shell quotes.

| Declaring flag | Entry | Modifiers |
| --- | --- | --- |
| `--reward NAME` | `NAME` (resolved below) | `--reward-weight` only |
| `--reward-regex PATTERN` | `regex` | `--reward-group N` and `--reward-column COL`, both or neither |
| `--reward-match COL` | `reference_match` | `--reward-mode equals\|contains\|fuzzy` (required); `--reward-threshold T` with `fuzzy` |
| `--reward-phrases` | `phrases` | `--reward-required PHRASE`, `--reward-forbidden PHRASE`, each repeatable; at least one |
| `--reward-json` | `json_valid` | `--reward-key KEY`, repeatable |
| `--reward-length LOW HIGH` | `length_window` | `--reward-unit words\|tokens` (required); `--reward-tokenizer PATH` with `tokens` |
| `--reward-judge RUBRIC_FILE` | `llm_judge` | `--reward-judge-url`, `--reward-judge-model`, `--reward-judge-timeout`, `--reward-judge-retries`, `--reward-judge-concurrency` (all required); `--reward-judge-api-key ENVVAR`, `--reward-judge-max-tokens N` |
| `--reward-fluency MODEL` | `fluency` | `--reward-fluency-prompt-file PROMPT_FILE`, `--reward-fluency-dtype DTYPE`, `--reward-fluency-batch-size N` (all required) |

`--reward-weight W` applies to any of them (next subsection).

```sh
--reward-match answer --reward-mode equals
--reward-regex '<answer>(.*?)</answer>' --reward-group 1 --reward-column answer
--reward-phrases --reward-required therefore --reward-forbidden 'as an ai'
--reward-json --reward-key id --reward-key score
--reward-length 20 200 --reward-unit words
--reward-judge prompts/judge.prompt --reward-judge-url http://judge:8000/v1 \
  --reward-judge-model judge --reward-judge-timeout 60 --reward-judge-retries 2 \
  --reward-judge-concurrency 4 --reward-judge-api-key JUDGE_KEY --reward-judge-max-tokens 64
```

**`--reward NAME`** is resolved in this order:

| Form | Resolution |
| --- | --- |
| trlx built-in name | Factory with no arguments; only `json_valid` is usable this way, the others are declared by their own flag above |
| Name in `trl.rewards` | Used directly |
| `module:function` | Imported through `sys.path` |
| `path/to/file.py:function` | Loaded from the file |
| Anything else | Passed to TRL as a reward-model path or HF id; the model's sequence-classification head scores prompt plus completion |

In a config file the same entries are written as `[rewards].funcs = ["NAME",
{name = "regex", args = {pattern = "..."}, weight = -1.0}]`; `args` and `weight`
are optional. A `trl.rewards` factory that takes arguments has only this form.
Argument names are checked at startup, so a typo in a config entry fails before the
first generation.

### Built-in factories

All return 0 or 1 unless stated. `column` always names a dataset column; the
completion is the implicit thing being scored.

| Name | Flags | Scores 1 when |
| --- | --- | --- |
| `reference_match` | `--reward-match COL --reward-mode equals\|contains\|fuzzy`, `--reward-threshold T` (fuzzy only, 0..1) | The normalized completion equals, contains, or is at least `T` similar to the normalized column value. Normalization lowercases, strips punctuation, collapses whitespace |
| `regex` | `--reward-regex PATTERN`; `--reward-group N` and `--reward-column COL` together or neither | `PATTERN` is found in the completion (`re.search`, DOTALL). With a group, that capture must equal the column value after normalization, so the model may reason freely and only the extracted field is judged |
| `phrases` | `--reward-phrases` with `--reward-required PHRASE` and/or `--reward-forbidden PHRASE`, repeatable | Fraction of required phrases present minus fraction of forbidden present, case-insensitive; range [−1, 1] |
| `json_valid` | `--reward-json`; optional `--reward-key KEY`, repeatable | The whole stripped completion parses as JSON and, with keys, is an object holding every key. No extraction from prose; use `regex` for that |
| `length_window` | `--reward-length LOW HIGH --reward-unit words\|tokens`, integers LOW < HIGH; `--reward-tokenizer PATH` (tokens only) | Length inside [LOW, HIGH]; outside, linear falloff reaching 0 one window-width away |
| `llm_judge` | `--reward-judge RUBRIC_FILE` with `--reward-judge-url`, `--reward-judge-model`, `--reward-judge-timeout`, `--reward-judge-retries`, `--reward-judge-concurrency`; optional `--reward-judge-api-key ENVVAR`, `--reward-judge-max-tokens N` | The first number in the judge's reply, unclamped. Rubric file is the system message; prompt and completion are the user message. A reply with no number is retried, then fails the run with the reply text. Inline `rubric` is rejected |
| `fluency` | `--reward-fluency MODEL --reward-fluency-prompt-file PROMPT_FILE --reward-fluency-dtype DTYPE --reward-fluency-batch-size N` | A pass/fail gate: 0 when the frozen local chat model `MODEL`, asked the question in `PROMPT_FILE` (one `{text}` placeholder for the completion), answers Yes (first answer token, `Yes` vs `No`), else −1. An additional gate beside the rule rewards; fluency is never graded. A failed completion is marked whole in the completions display. One scorer copy per training GPU. Empty completions are unscored. Test a text with `scripts/score_prose.py` |
| `empty_completion` | `--reward empty_completion`; no `--reward-weight`; at most once; `rloo` needs `--beta 0`; `grpo` needs `sum_then_normalize` aggregation | Never scores 1. A completion blank after stripping takes the lowest weighted total among the non-empty completions of its group, so it ties the worst and never gains a positive advantage; a group with no non-empty completion scores its empty ones 0. The trainer sets the value once every reward is known |

For a conversational completion, every built-in scores the content of the last
assistant message.

### Weights and penalties

`--reward-weight W` follows the reward it weights; a reward without one weighs 1.0.
Rewards are summed as `Σ wᵢ rᵢ` before the group baseline. TRL's `reward_weights`
is derived from these per-reward weights and is rejected if set directly; in a
config file the weight is the entry's `weight` key. Two uses:

- **Priority.** `--reward-match answer --reward-mode equals --reward-json
  --reward-weight 0.2` keeps a format constraint from outweighing correctness.
- **Penalty.** A negative weight turns a match into a cost. `--reward-regex PATTERN
  --reward-weight -1` gives −1 to completions containing the pattern and 0 to the
  rest. Within a group, the matching completions now have negative advantage
  relative to their siblings.

Because a reward that is constant across a group is inert, a single penalty reward
is surgical: prompts where the pattern never appears produce no gradient at all, and
prompts where it appears push on that one axis only. Nothing anchors the rest of the
behavior except the clipped ratio and, if `beta` is set, the KL. Section 4 builds a
complete run on this.

### A custom reward file

```python
# rewards.py: beside the dataset, loaded with --reward ./rewards.py:no_hedge
import re

_HEDGE = re.compile(r"(?i)\b(as an ai|i cannot|i can't|i'm sorry|it depends|great question)\b")

# One float per completion. Return the *cost* as a negative number so --reward-weight
# can stay at its default of 1.0 and the display shows the penalty directly.
def no_hedge(prompts, completions, **kwargs):
    out = []
    for c in completions:
        text = c if isinstance(c, str) else c[-1]["content"]
        out.append(-1.0 if _HEDGE.search(text) else 0.0)
    return out
```

Unlike the `regex` built-in, a custom function can do anything Python can: call a
tool, compare against several columns, return `None` for rows it cannot judge, or
read `trainer_state.global_step` to anneal a penalty.

### Prose-defect rewards

`rewards.py` in the repository root holds penalties for a model that should write plain
prose. Each returns 0 for a clean completion and falls to −1 at three hits, so
completions in one group stay distinguishable when all of them contain the defect. Each
marks what it matched in the generation display.

| Function | Penalizes |
| --- | --- |
| `tags` | Markup tags and `<<<` / `>>>` |
| `malformed_words` | Seven or more of one letter in a row; letter runs over 30 |
| `stray_numbers` | Footnote digits fused to text (`others.8.`) |
| `punctuation` | Adjacent straight and curly quotes, runs of 3+ quotes, a comma with no space after it, a clause mark (`,;:`) followed by another, by `?`/`!`, or by a lone `.` (not an ellipsis) |
| `spaced_dots` | `. . .` |
| `non_prose_chars` | Bullets, ©, emoji, and similar symbols, one hit per visible symbol |
| `markup` | Runs of `*` `#` `_` `\|` `~` `\`, one hit per run (`* * *` is one); `#` directly before a digit is not counted |
| `ellipsis_char` | The `…` character |
| `bare_numbers` | A line holding only a number |
| `urls` | Web addresses |
| `figures` | `Figure 3`, `Fig. 2` |
| `caps_run` | Three or more consecutive words in capitals |
| `quotes` | Quotation characters other than the ASCII `"` and `'`, guillemets, and whitespace inside quotation marks (`that.’ ”`) |

```sh
--reward ./rewards.py:tags --reward ./rewards.py:stray_numbers --reward ./rewards.py:ellipsis_char --reward-weight 0.3
```

The defects are defined in `dataset/prose.py`, which `scripts/clean_text.py` also uses to
clean a corpus, so what is removed from training text and what is penalized in
generations stay the same.

The same functions serve as the rule gate of
[generated KTO data](README.md#tutorial-generated-kto-data). There only the sign of the
score matters: any hit makes the completion undesirable, and `--reward-weight` is
rejected.

## 4. Worked example: a surgical penalty

Goal: stop the model from opening with hedging phrases, change nothing else.

### Dataset

A GRPO or RLOO dataset is prompts only. Completions are generated during training,
and the only extra columns needed are the ones a reward reads. The hedging regex
reads none, so one column suffices:

```json
{"prompt": "Is it safe to eat eggs past their best-before date?"}
{"prompt": "Which is better for a small team, monorepo or polyrepo?"}
```

Conversational form, when deployment uses a system prompt or prior turns:

```json
{"prompt": [{"role": "system", "content": "You are a concise assistant."}, {"role": "user", "content": "Tabs or spaces?"}]}
```

Use the conversational form if the deployed model will see a system prompt. The
hedging disposition is conditioned on it, and the training signal should see the
same context.

**What makes a good prompt set.** Gradient flows only through prompts the model saw,
and only through prompts where the pattern fires for some completions and not
others. So:

- Diversity over count. A hundred prompts spread across the contexts where the base
  model hedges (medical, legal, opinion, comparison, advice) beat a thousand from one
  domain. A prompt that never triggers hedging contributes nothing; a domain never
  represented is never trained on, and whether suppression transfers there is a
  property of the model, not a guarantee.
- Each row distinct. Prompts are revisited every epoch with fresh samples, so
  repetition is not the memorization risk it is in SFT, and duplicate rows add
  nothing.
- Near the policy's current behavior. A prompt where the base model hedges in most
  samples but not all is ideal: every group has both kinds.

To find such prompts, sample the base model on a candidate set and keep the hits.
`trlx replay-build` decodes greedily, one completion per prompt, so it finds prompts
where hedging is the model's most likely response; at temperature 1.0 in training
those will still produce some clean samples. `dataset` expressions are Python with
`len`, `str`, `int`, `float` available, so substring tests work and regex does not.

```sh
# 1. Greedy sample the base model on candidate prompts.
trlx replay-build --model MODEL --prompts candidates.jsonl --out samples.jsonl --max-tokens 256

# 2. Flag rows whose greedy answer hedges and reduce each row to its prompt.
#    messages[-1] is the assistant turn; messages[:-1] is the full prompt prefix.
#    Operations run add, remove, rename, swap, so the new columns exist before
#    messages is removed.
dataset fields samples.jsonl --out flagged.jsonl \
  --add "hedged='as an ai' in messages[-1]['content'].lower() or 'it depends' in messages[-1]['content'].lower() or 'great question' in messages[-1]['content'].lower()" \
  --add "prompt=messages[:-1]" --remove messages

# 3. Keep the hedging prompts. The flag column is dropped so the training file
#    carries only prompt.
dataset filter flagged.jsonl --where hedged --out hedged.jsonl
dataset fields hedged.jsonl --remove hedged --out prompts.jsonl

# 4. Optionally keep a sample of clean prompts as well, so the policy also sees
#    groups where the clean answer is the norm, and concatenate with dataset mix.
dataset filter flagged.jsonl --where "not hedged" --out clean.jsonl
dataset sample clean.jsonl --n 40 --seed 1 --out clean-40.jsonl
```

For a plain string prompt column use `--add "prompt=messages[0]['content']"` in
step 2 instead of the slice.

### Server

The TRL vLLM server runs on GPUs the trainer does not use. It is not stock vLLM: it
accepts weight updates from the trainer over its HTTP API, and preflight fails if the
address answers but is not this server.

```sh
CUDA_VISIBLE_DEVICES=1 trl vllm-serve --model MODEL --port 8000
```

Useful server flags: `--tensor-parallel-size N` to span GPUs for one copy,
`--gpu-memory-utilization 0.9`, `--max-model-len` to cap KV cache for the actual
prompt plus `max_completion_length`, `--dtype`, `--trust-remote-code`. The server
holds model weights and KV cache but no optimizer state, so it needs less memory
than a training GPU.

### Run

`run.toml` is the host's file: `trlx init` wrote dtype, batching, LoRA, and
evaluation defaults for every method and no model, dataset, or reward. Everything
run-specific goes on the command line and lands in the run directory's
`config.toml`, which is the reproducible record.

```sh
trlx grpo --model MODEL --dataset prompts.jsonl \
  --reward-regex "(?i)\b(as an ai|i cannot|i can't|i'm sorry|it depends|great question)\b" \
  --reward-weight -1 \
  --vllm-server-base-url http://localhost:8000 \
  --gpus 0 --num-generations 8 --beta 0.02 \
  --ranges reward -1 0 --ranges reward_std 0 1 --ranges frac_reward_zero_std 0 1 \
  --ranges kl 0 0.5 --ranges completions/mean_length 0 512 --ranges grad_norm 0 10 \
  --output-dir runs/no-hedge
```

Notes on that command:

- The pattern is written once, exactly as `re` reads it. The shell is the only
  quoting layer: double quotes here because the pattern contains apostrophes, and
  bash leaves `\b` alone inside double quotes.
- `--reward-weight -1` applies to the preceding `--reward-regex`; it is the only
  reward, so `reward` is −1 for a hedging completion and 0 otherwise.
- `--beta 0.02` turns the KL on. GRPO's default is 0, which means no reference
  forward pass and no anchor; for a run whose only reward is a penalty, the KL is the
  only force saying "and otherwise stay where you were." The reference costs one
  extra forward per completion, not a second model, under LoRA.
- `--ranges METRIC LOW HIGH` chooses the display columns, one metric per flag, merged
  by metric over the `[ranges]` table `init` wrote (`reward`, `reward_std`, `kl`,
  `completions/mean_length`, `grad_norm`, with wide intervals). The five are
  repeated here to tighten them for a penalty run; `frac_reward_zero_std` is added
  because for a penalty run it is the primary health signal (section 7). Under
  GRPO's default `beta = 0` the `kl` column stays blank because the metric is only
  logged when the KL is computed.
- `trlx check grpo` with the same options runs preflight only, including the server
  probe, and never prompts.

Before loading weights, trlx prints the effective settings and an assessment that
includes prompts per group and dropped rows. Enter continues, `q` quits.

### What to expect

- `reward` starts near −(fraction of completions that hedge) and rises toward 0.
- `frac_reward_zero_std` rises as groups stop containing any hedged sample. When
  it reaches 1, every group is uniform and learning has stopped. That is the natural
  end of a penalty-only run, not a failure.
- The held-out split (`eval_fraction = 0.1` from `init`, evaluated with
  `num_generations_eval = 1`) logs `reward` on prompts never trained on. That is the
  generalization measure: the training reward can reach 0 by memorizing training
  prompts, the eval reward only by changing the disposition.
- The model learns to avoid the pattern as written. Expect paraphrases
  ("I'm not able to", "it varies") and broaden the pattern between runs, or add a
  cheap `llm_judge` reward asking whether the response hedges, so the signal targets
  the behavior rather than the wording.
- Experience, not code: a narrow pattern penalty on a LoRA usually shows a clear
  shift within 50 to 300 optimizer steps. With 100 prompts and the default 8
  generations in groups of 8 per step, that is 50 to 300 generation batches.

## 5. GRPO versus RLOO

Both trainers share one implementation in TRL 1.13 and differ in four places.

| | GRPO | RLOO |
| --- | --- | --- |
| Baseline | Group mean | Mean of the other G−1 completions (leave-one-out) |
| Scaling | Divide by group std (`scale_rewards = "group"`); `"batch"` uses batch std; `"none"` disables | None by default; `normalize_advantages = true` z-scores the whole generation batch |
| KL (`beta`) | Per-token estimator `exp(ref−π) − (ref−π) − 1`, always ≥ 0, added to the loss | Per-token log ratio summed over the sequence, subtracted from the reward before the baseline, so it flows through the advantage |
| Importance ratio | Per token by default (`importance_sampling_level = "token"`); loss normalized by active tokens in the accumulated batch (`loss_type = "dapo"`) | One ratio per sequence (sum of token log-probs), one clipped term per completion |
| `beta` default | 0.0 (no reference pass) | 0.05 |
| `num_generations` default | 8 | 2 |
| Extra knobs | `loss_type`, `scale_rewards`, `importance_sampling_level`, `entropy_coef`, `multi_objective_aggregation` | `reward_clip_range` |

Consequences:

- **GRPO's std division is scale-free and amplifies small gaps.** A group where one
  completion scores 0.01 above the rest gets the same push as a group with a large
  gap. For binary rewards that keeps rare successes informative; for noisy continuous
  rewards (a judge varying by a point) it treats noise as signal. The documented
  bias: prompts the policy almost always gets right or wrong have tiny std, so their
  one outlier is scaled up heavily. `scale_rewards = "none"` removes it, at which
  point GRPO's advantage differs from RLOO's by the 1/G versus 1/(G−1) baseline.
- **RLOO's advantage is proportional to how much better a completion was.**
  Near-identical rewards give near-zero updates. Reward scale sets the step size,
  so choose it deliberately or set `normalize_advantages`.
- **RLOO's `num_generations` default of 2** means each completion's baseline is a
  single sibling. `trlx init` writes each trainer's default into its method section,
  so an RLOO run inherits 2 unless you pass `--num-generations`. Raise it; the
  estimator is unbiased at any G but the variance at G = 2 is high.
- **KL placement.** GRPO's KL is a separate loss term with its own gradient at
  every token; RLOO's enters through the reward and is subject to the baseline, so a
  group whose completions all drift equally is not penalized relative to each other.

Choosing:

- Binary or sparse verifiable rewards, correctness on hard problems: GRPO.
- Continuous or noisy rewards, judge scores, several rewards with different scales:
  RLOO, or GRPO with `--scale-rewards none`.
- A single binary penalty like section 4: nearly identical behavior; GRPO is the
  better-trodden path.

## 6. Sizing a run

### Batch arithmetic

| Quantity | Value |
| --- | --- |
| Generation batch | B × W × A rows (`steps_per_generation` defaults to A) |
| Prompts per generation batch | B × W × A / G; must be a whole number |
| Completions scored per optimizer step | B × W × A |
| Eval constraint | `per_device_eval_batch_size` × W divisible by `num_generations_eval` |
| Rows dropped per epoch | rows mod (prompts per generation batch); shown in the assessment |

Example: 1 training GPU, B = 8, A = 1, G = 8 gives 1 prompt per step and 8 scored
completions. Raising A to 4 gives 4 prompts per step at the same memory. Lowering G
to 4 doubles prompts per step but halves the baseline's precision.

### Steps and epochs

Experience, not code. RL needs roughly an order of magnitude more optimizer steps
than an SFT run with a comparable goal, for three reasons visible in section 2:

- Each completion yields one scalar, not a target sequence.
- Groups with uniform reward contribute zero gradient, so the effective batch is
  smaller than the nominal one, often much smaller early on.
- The clip and KL deliberately cap each step.

Typical: narrow format or style objectives, 50 to 300 steps; accuracy on verifiable
tasks, hundreds to low thousands. Generation dominates wall time, so a step is many
times an SFT step. Dataset size matters less than in SFT: with 100 prompts, G = 8,
and 20 epochs you have scored 16,000 completions. `--num-train-epochs` or
`--max-steps` sets the budget; checkpoints follow the evaluation schedule.

### Learning rate, LoRA, and the reference

Both configs default `learning_rate` to 1e-6, two orders below `init`'s SFT value,
because every step applies a policy gradient from noisy advantages. `init`'s LoRA
(rank 8, alpha 16, `all-linear`) applies to RL as to SFT, and the low rank also
limits how context-specific a learned change can be, which helps a surgical penalty
generalize. With LoRA and `beta > 0`, the reference is the same model with adapters
disabled; a full fine-tune with `beta > 0` loads a second frozen copy.

### GPUs

The vLLM server and the trainer must not share a GPU. Preflight checks the model
fits the training GPUs under the chosen strategy and refuses runs that would not;
`trlx check grpo` runs that check and the server probe without training. The server
needs weights plus KV cache for `generation_batch_size` concurrent sequences of
prompt plus `max_completion_length`; `--max-model-len` on the server bounds that.

## 7. Reading a run

Metrics are in `metrics.jsonl`; `[ranges]` picks the display columns and marks
out-of-range values. The ones that matter for RL:

| Metric | Meaning | Healthy | Failure signature |
| --- | --- | --- | --- |
| `reward` | Mean weighted reward over the batch | Rising toward the attainable maximum | Flat from step zero: no group has variance (check the next row). Rising then collapsing: the policy found a shortcut the reward accepts |
| `reward_std` | Std of weighted reward across the batch | Nonzero | Zero means every completion scores alike; nothing trains |
| `frac_reward_zero_std` | Fraction of groups with identical rewards | Falling, or rising toward 1 only as the objective is met | Near 1 from the start: prompts are too easy or too hard for the policy, or the reward cannot distinguish its samples |
| `rewards/<name>/mean` | Per-function mean | Each objective moving as intended | One function dominating because of scale: adjust `reward_weights` |
| `kl` | Mean per-token KL to the reference (only when `beta` ≠ 0) | Bounded and slowly growing | Fast growth: the policy is running away; raise `beta` or lower the learning rate |
| `completions/mean_length` | Mean completion tokens | Stable or moving for a reason | Collapsing toward zero: empty answers satisfy the reward. Pinned at `max_completion_length`: see next row |
| `completions/clipped_ratio` | Fraction truncated at `max_completion_length` | Near zero | High: raise the limit or set `--mask-truncated-completions` so cut-off completions are excluded from the loss |
| `clip_ratio/region_mean` | Fraction of tokens where the policy ratio was clipped | Small | Large: too many steps per generation or too high a learning rate |
| `entropy` | Policy entropy over completion tokens | Gradual change | Sharp drop: mode collapse |

`--log-completions` shows the generations themselves at each log step: prompt and
completion side by side, then a line with each reward's score, the weighted total, and
the advantage. `--num-completions-to-print N` limits how many are shown. Text a reward
function marked (section 3) is highlighted. Read these before trusting `reward`: they
show whether a penalty fires on what you meant it to.

Every evaluation and the completion produce a factual recap, an evaluation history with
one row per evaluation, and charts of the headline pair; for RL
the evaluation `reward` is the figure to watch, because it is measured on prompts
the policy never trained on. `trlx show RUN_DIR` renders the same tables from any
terminal.

## 8. Settings reference

**Forced by trlx, rejected in config and CLI:** `use_vllm = true`, `vllm_mode =
"server"`, `eval_on_start` (trlx manages the step-zero evaluation).

**Host settings (`run.toml`, written once by `init`):** dtype, batching, LoRA,
`eval_fraction`, `num_generations` (TRL default per method), `num_generations_eval =
1`, `[ranges]`, `output_dir = runs/<method>`. Edit only for values every future run
on this host should share. `vllm_server_base_url` belongs here only if the server
address is a fixed property of the host.

**Run settings (command line, recorded in the run's `config.toml`):** `--model`,
`--dataset`, the reward flags (`--reward NAME`, `--reward-regex`, `--reward-match`,
`--reward-phrases`, `--reward-json`, `--reward-length`, `--reward-judge`, each
followed by its modifiers and optional `--reward-weight`; any reward flag replaces
the configured list), `--vllm-server-base-url`, and any trainer field by its
hyphenated name.

Installed TRL 1.13.0 defaults for the fields this document discusses:

| Field | GRPO | RLOO |
| --- | --- | --- |
| `learning_rate` | 1e-6 | 1e-6 |
| `num_generations` | 8 | 2 |
| `max_completion_length` | 512 | 512 |
| `temperature` | 1.0 | 1.0 |
| `beta` | 0.0 | 0.05 |
| `epsilon` / `epsilon_high` | 0.2 / same as `epsilon` | 0.2 / same |
| `num_iterations` | 1 | 1 |
| `steps_per_generation` | `gradient_accumulation_steps` | same |
| `scale_rewards` | `"group"` | n/a |
| `loss_type` | `"dapo"` | n/a |
| `importance_sampling_level` | `"token"` | n/a |
| `normalize_advantages` | n/a | false |
| `reward_clip_range` | n/a | none |
| `mask_truncated_completions` | false | false |
| `per_device_train_batch_size` | 8 | 8 |
| `num_train_epochs` | 3 | 3 |

`trlx grpo --help` and `trlx rloo --help` list every field with its installed
default and type.
