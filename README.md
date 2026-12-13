# Language Model Engineering Toolkit

I built this toolkit to prepare training data, run experiments on language
models, and measure the effects of training without writing a new program for
each experiment. I wanted to know what I'd taught the model and, in particular,
what I'd taught it by accident.

[Start here](#start-here) · [Guide and tutorials](#guide) · [Training commands](#training-cheat-sheet) · [Dataset commands](#dataset-cheat-sheet)

There are two principal tools. **`dataset`** prepares, generates, scores, and
edits training material. It works independently of TRL. **`trlx`** runs the
training, records the experiment, and checks the resulting model.

The training tools build on Hugging Face TRL, Transformers, PEFT, Accelerate,
and Datasets. TRL supplies the [seven trainers](#choosing-a-method): SFT, DPO,
KTO, reward modeling, GRPO, RLOO, and distillation. The separate DeepSeek work
described below uses NVIDIA NeMo AutoModel.

## Notable features

- **[Supervise reasoning separately](#sft-reasoning-supervision).** Train on
  reasoning alone or include the answer. Verify the boundaries and loss
  masks against the tokens the model actually receives.
- **[Weight prompt and response tokens differently](#sft-reasoning-supervision).** Give a prompt
  token a fifth the weight of an answer token, for example, or gradually reduce
  its contribution to zero over the first half of a run.
- **[Train on the model's own mistakes](#tutorial-generated-kto-data).** Give
  `trlx kto` a file of prompts. It samples the model, applies rules and an optional
  judge, splits the data by prompt, sets the class weights, and trains.
- **[Judge the same answers again](#tutorial-endpoint-generation-and-credentials).**
  Change the rubric without resampling. Collect several verdicts per answer,
  inspect disagreements, or train only on unanimous decisions.
- **[Build controlled comparisons](#dataset-cheat-sheet).** Match examples on
  features you don't want to teach, balance their frequency, or pair a flawed
  response with a clean one the same model wrote for the same prompt.
- **[Prepare a corpus](#dataset-cheat-sheet).** Repair text, cut prompts with
  their original continuations, and apply the same length and sentence-ending
  rules to human and model-written passages. Keep related rows together when
  shuffling or splitting.
- **[Generate questions and answers from documents](#tutorial-endpoint-generation-and-credentials).**
  Use one model to ask the questions and another to answer them with the source
  in front of it. Remove duplicate questions before paying for the answers.
- **[Compare and edit responses](#interactive-dataset-authoring).** Put the same
  question to several models in the browser. Save the reasoning, the answer,
  or both. Scripts and agents can [generate and save independently](#stateless-cli-authoring).
- **[Supply context without putting it in the question](#context-assisted-generation).**
  Build a [reusable conversation](#reusable-context-builder) from verified sources.
  Let the model consult it, then leave it out of the training example.
- **[Check an editor's work](#agent-assisted-dataset-authoring).** Repair only defects
  in the target model's own work. Check the effect on likelihood, including a
  comparison with the context held fixed. A second agent reviews the edits
  before you approve the row.
- **[Score data before training](#validation-before-and-after-training).** Compare
  response log-probabilities with `dataset stats --model`. DPO and KTO can warn
  about unlikely responses before the first update.
- **[Preserve completion boundaries](#tutorial-generated-kto-data).**
  Preserve the prompt tokens the model saw when it started writing. If you cut
  the answer short, don't teach the model that it chose to stop there.
- **[Watch and steer a run](#monitoring-cancellation-and-failures).** Follow it
  in a terminal, change the learning rate or evaluation interval while it runs,
  and reopen the recorded history later without loading the model.
- **[Inspect individual rewards](#tutorial-rewards).** See what each function
  paid for each answer, down to the passage that triggered a penalty.
- **[Evaluate continued pretraining](#tutorial-evaluation-and-data-sources).**
  Train on the original documents and measure loss on summaries made before
  the first update. Reuse the same summaries throughout the experiment.
- **[Fit the model to the hardware](#tutorial-lora-memory-and-gpus).** Spread
  whole layers across GPUs when sharding won't work, or leave a model-declared
  lookup table in CPU memory and keep one training worker per GPU.
- **[Train in stages](#full-precision-merges).** Merge successive LoRA adapters
  into float32 intermediate models so you don't round away small changes at
  every stage.

## Why trlx exists

It is a curious feature of experimental work that, having gone to considerable
trouble to arrange matters so that you can vary one thing at a time, you spend
the rest of the afternoon trying to find out what else you varied.

Suppose you write a little Python program to try one of TRL's trainers. It loads
a model and a dataset, sets up the trainer, and starts it. Soon you want to use
the other three GPUs, take readings at intervals, stop for the night, and resume
in the morning. And it would be rather nice to know, before taking the whole
thing apart, whether anybody can load the model you just saved.

By this time the little program has acquired quite a bit of machinery, very
little of which has anything to do with the experiment. I had no more desire
to build it all over again for the next experiment than I had to build a new
kitchen for each meal.

Here's an experiment I can now set up with one command. What happens if I start by
training on the whole conversation and gradually stop paying the model to
predict my half of it?

```sh
trlx sft --model MODEL --dataset DATA --assistant-only-loss \
  --masked-loss-weight 1 --masked-loss-weight-end-value 0 --masked-loss-weight-end-decay 0.5
```

Halfway through the run the prompt tokens have dropped out of the loss
altogether. The second half trains on the assistant's part alone. The model
still gets to read the question.

`trlx init` writes the settings common to my experiments in `run.toml`. I can
change one method's defaults there, try something once on the command line,
and find out a month later what I actually did by reading the run's own
[`config.toml`](#the-run-lifecycle). The workers use that copy and the run's
own prompt files. This is a considerable improvement over relying on my memory,
particularly when the experiment was a success.

## What else was in the training data?

*Data creates context, and context is identity.*

One of my interests is getting language models to write like people. In one
experiment with Granite 4.1 30B, I cut passages out of books, gave the model
the beginning of each passage, and let it go on from there. This gave me two
continuations of the same prompt, one by the author and one by Granite.

The idea was to mark the author's continuation desirable and Granite's
undesirable. Before starting the run I looked through the pairs.

I had cleaned the books. Among other things, the cleanup program had converted
curly quotation marks to straight ones. About 30% of Granite's answers contained
curly quotes. Wherever I saw one I could mark the passage undesirable
without reading a word of it. I had gone to some trouble to put the answer
key in the punctuation.

### One lesson at a time

I put that dataset aside and taught the model the formatting conventions of
the corpus first. I took a sample of Granite's prose that needed one kind of
repair, made the repair, and kept the original and the corrected copy as a
pair. Whatever I thought of the prose, I had to concede that the two authors
were equally good.

On the same 4,000 prompts before and after training, the share of samples
that any of five cleanup rules would change fell from **34.57% to 0.42%**.
One rule changed the single character `…` to three periods. The share of
samples containing three periods went from 2.44% to 12.88%. I had been quite
explicit about how to write an ellipsis. I hadn't said a word about how often.

There was another catch. My cleanup program mistook a quotation mark at the
start of a sample for the beginning of a quotation. The sample could just as
well have started at the *end* of one. Of the 400 pairs meant to teach spacing
around quotation marks, 282 contained a wrong correction. I fixed the program.
Those figures are from the run I made before I fixed it.

The [dataset tools and companion scripts](#dataset-cheat-sheet) let you select
examples by defect, match two continuations on punctuation and the way they
start, and measure the probability the starting model assigns to each.
It's worth doing that last measurement before spending a day teaching the
model to prefer the answer it already prefers.

### From a piece of text to a training run

The useful thing about automating this work is being able to do *part* of it
over again. In an earlier experiment I wanted to see how far I could get using
only Granite's own writing. Here's how I made up one training set:

1. Cut the corpus into prompts with `dataset cpt`, remove duplicates, shuffle,
   and set aside fresh prompts for testing.
2. Use `trlx kto` to sample Granite at a temperature of 1.1, once on 1,000
   prompts and again on 4,000 others. Apply rules for such things as markup
   and broken words, then ask a judge for eight verdicts on each surviving
   passage. Stop at the review, before training.
3. Pool the two runs with `dataset mix`. Of 5,000 samples, 811 failed the
   rules or got eight No votes. Another 2,069 got eight Yes votes. Set aside
   the 2,120 on which the judge disagreed with itself.
4. Give the 2,069 candidates a second examination with `dataset judge` and a
   stricter prompt. Keep the 820 unanimous approvals, mix them with the 811
   rejections, shuffle, and train with `trlx kto`.

I could change the second examination as often as I liked. Granite had finished
its part of the work some time ago.

### Half a word

A later experiment turned up a much less conspicuous difference. A prompt
could end in the middle of a word. Tokenizing the whole word and then slicing
off the number of tokens in the prompt sometimes took the beginning of the
completion with it. This affected **71% of the human rows** in one training
file and **1.5% of the model's**. Granite, after all, had started with the
prompt tokens it was given.

Before that phase of training, the model continued a word left unfinished by
the prompt 66% of the time. After training, it managed 44%. I [tokenized the
prompt and continuation separately](#tutorial-generated-kto-data), joined the
two lists of tokens, and ran the phase again. This time it managed **91%**.

The [Granite experiment log](KTO-PIPELINE.md) gives the commands, the checkpoint
history, and the results, including the runs I decided not to keep.

## Watching and steering an experiment

At step 140 of one KTO run, the evaluation reward for the desirable answers
was −0.83. At step 160 it was −0.99. In the same interval the reward for the
undesirable answers went from −2.61 to −3.37. The margin had improved nicely.
Both classes of answers had become less likely.

I'd have had quite a different impression of the proceedings if I'd plotted
only the margin. You can [see the actual report](#sample-metric-reports).
For a run of your own, `trlx show RUN_DIR --tui` displays the history, whether
the run is still going or ended last Tuesday.

If the experiment is still running, you can do something about it. For example,
to change the evaluation interval and the base learning rate, use a second
terminal:

```sh
trlx set RUN_DIR --eval-steps 50 --learning-rate 0.00002
```

The workers apply the changes together at the end of a step or report why they
can't. The scheduler keeps its place. You can also run [independent checks](#settings-assessment-and-independent-quality-checks)
on a task you care about. An improvement in the training objective doesn't
settle the question of whether the model has got any better at the job.

### The four examples that didn't add up

During a LoRA run on Gemma 4 31B, the loss at step 8 looked ordinary. The
gradient norm didn't. I went back to checkpoint 7 and ran the step again.
Both numbers came back, bit for bit.

One microbatch accounted for the spike. Run separately, its four examples
gave gradient norms of 0.29, 0.27, 0.44, and 1.99. Put them together and
the answer was **26.67**.

A weighted average of four vectors can't be longer than the longest of them.
There seemed to be little point in adjusting the learning rate until I found
out what arithmetic we were using.

On the same microbatch and weights, the float32 reference gave **0.179**.
In the backward pass, the first large disagreement I found between two BF16
attention implementations was in the query and key gradients at layer 33.
It grew as it travelled down through the model.

Clipping a bad gradient gives you a shorter bad gradient. With
`--discard-grad-norm-above` you can instead skip the update and keep it out of
the optimizer's running averages. The step still counts. This leaves errors
below the threshold untouched. I also saw spikes in a full float32 run, and
I don't know yet what caused those. The [Gemma investigation](GEMMA4-GRADIENT-SPIKES.md)
separates the measurements from the proposed explanation.

## When the architecture matters

### Qwen4 MoE: where to keep a table

I had two GPUs with 95 GiB apiece and a model with 104.24 GiB of BF16 weights.
It seemed a reasonable proposition to put half on each.

With fully sharded data parallelism the weights did fit. The trouble began
when I tried to use them. Each GPU already held 54 GiB of shards when it had
to gather the 39.78 GiB of layer 2 for the forward pass.
That left very little room for anything else. The first pass ran out of memory.

Spreading whole layers across the two cards with `--strategy model-parallel`
worked, but gave me one training worker. Then there was the question of what
this enormous layer was doing. **38.15 GiB of it was a single lookup table.**
For each token the model wanted 16 rows.

Qwen's model class identifies the table as a candidate for CPU placement and
can do the lookup there. The difficulty was persuading distributed training
to leave it there. Even a frozen CPU parameter among the registered GPU
parameters was enough for PyTorch's DistributedDataParallel to object.

With `--cpu-params`, `trlx` keeps the frozen table as an ordinary tensor on the
CPU during LoRA training. Each worker gets its own copy in system memory.
The lookup took about 0.01 seconds for 2,048 tokens. That left **66.09 GiB of
weights per GPU**, and I could run a training worker on each. The adapter
needn't contain the table. The original is still on disk when it's time to
merge.

The [Qwen4 MoE notes](QWEN4-MOE.md) cover the measurements, the native tokenizer,
and what happens to the model's own training masks at reasoning boundaries.

### DeepSeek: what survives the trip to disk?

Suppose an adapter changes a weight by just enough to improve the answer, but
not enough to round to the next value the checkpoint can store. You can spend
a considerable sum of money improving that weight and get it back from disk
in its original condition.

For DeepSeek-V4-Flash-0731 I want a standalone checkpoint in the original FP8
and FP4 formats, with the same tensor names, shapes, and shard layout. The
[DeepSeek quantization-aware training project](SPEC-deepseek.md) is separate
work built on NVIDIA NeMo AutoModel. It isn't a `trlx` training method.

The design keeps higher-precision weights for accumulating updates, but every
forward pass used to compute the loss sees the values that would go into the
checkpoint. It also lets the training data determine which routed experts to
update. The others stay frozen in their original packed FP4 representation.

Before publication I want every changed tensor accounted for. Reloading the
checkpoint must reproduce the logits recorded just before export on fixed test
inputs, bit for bit. After all, the model I intend to use is the one on disk.

## Guide

- [Start here](#start-here) and [installing updates](#installing-updates)
- [Fine-tune Qwen4 MoE models](QWEN4-MOE.md)
- [Concepts](#concepts): [choosing a method](#choosing-a-method), [RL with rewards](#reinforcement-learning-with-rewards), [preserving behavior](#preserving-behavior-replay), [what evaluation measures](#evaluation-what-each-option-measures), [the run lifecycle](#the-run-lifecycle)
- [Start the web UI and author datasets interactively](#interactive-dataset-authoring)
- [Author through the CLI](#stateless-cli-authoring) and [author datasets with an agent](#agent-assisted-dataset-authoring)
- [Prepare datasets](#dataset-cheat-sheet) and [generate data through endpoints](#tutorial-endpoint-generation-and-credentials)
- [Choose a trainer](#training-cheat-sheet) and [configure runs](#tutorial-temporary-and-persistent-settings)
- [Train on reasoning](#sft-reasoning-supervision), [use rewards](#tutorial-rewards), [generate KTO data](#tutorial-generated-kto-data), and [mix replay data](#tutorial-sft-replay)
- [Configure LoRA and GPUs](#tutorial-lora-memory-and-gpus)
- [Choose evaluation data](#tutorial-evaluation-and-data-sources) and [run quality checks](#settings-assessment-and-independent-quality-checks)
- [Validate a setup](#validation-before-and-after-training) and [monitor or stop training](#monitoring-cancellation-and-failures)
- [Resume, inspect, and merge results](#tutorial-checkpoints-resume-and-results)
- [Customize prompt files](#prompt-files) and [control output replacement](#output-replacement-and-staging)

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
or `org/name:split`. For SFT, supply `messages`, `text`, or `prompt` and `completion`.

The default split requires at least two rows. It reserves some of the material for
an examination, and with one row you can conduct either the course or the examination,
but hardly both. See the method/data cheat sheet below.

`init` writes `run.toml` once for your environment and all seven training methods.
It enables LoRA, holds out 10% of the data for evaluation, and supplies training
defaults. No config editing is required. Training reads `./run.toml` automatically,
runs one epoch by default, and saves each run in its own directory under `runs/METHOD`.
For example: `runs/sft/20260920-1--qwen-qwen3.8-27b--chunks/`. Training prints the actual
directory at startup; use that path wherever `RUN_DIR` appears below.

Before loading the weights, `trlx` examines the model metadata and tokenizers, goes
through every row it proposes to use, prints the effective tuning settings and an
assessment with supporting evidence, and stops. This is intentional.

- Press Enter to load the weights and continue.
- If rows will lose tokens, type `v` to list them or `v N` to see one in full,
  with the truncation point marked.
- Type `q` to quit before changing the run files. To change a setting, quit and
  give the command again with the appropriate override.

Downloads of data and metadata and writes to library caches can precede this stop.
The same review applies on resume and with `--tui`. EOF or a failure of the review
I/O stops startup with an error. `--force` doesn't answer the question for you.

**The command line changes one run. Editing `run.toml` changes future runs.**

Try `--learning-rate 5e-5` once. If you like it, set `learning_rate` under
`[methods.sft]`. To put new run directories under a different parent, use
`--output-dir runs/experiment`.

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

### Choosing a method

| Method | Learns from | Row columns | Producing the data |
| --- | --- | --- | --- |
| `sft` | Example answers | `messages`; or `text`; or `prompt` + `completion` | `dataset chat` from documents, `dataset cpt` from raw text, the authoring UI or agent, `dataset convert` from existing data |
| `dpo` | Which of two answers to a prompt is better | `prompt`, `chosen`, `rejected` | `dataset pairs` from two `messages` datasets, for example `trlx replay-build` from two models |
| `kto` | Whether a single answer is acceptable | `prompt`, `completion`, boolean `label` | `dataset fields --add 'label=True'` on existing rows, or [generated by `trlx kto`](#tutorial-generated-kto-data) from prompts |
| `reward` | Same preferences as `dpo` | `prompt`, `chosen`, `rejected` | Same as `dpo` |
| `grpo`, `rloo` | A score for each answer the model generates | `prompt`, plus any column a reward reads (e.g. `answer`) | Prompts only; `dataset sample` from a larger set, or `dataset pairs` on one input and keep the prompt |
| `distillation` | A teacher model's token probabilities | `prompt` | Any prompt dataset, plus `--teacher` |

**SFT.** If you know what the answer ought to be, there's a good deal to be said
for telling the model. At every position in the target you supply the next token.
This is an extraordinarily economical use of an example. A few hundred good rows
over three to five epochs with LoRA will often make a conspicuous difference.
Unfortunately you haven't specified all the places where you *don't* want a
difference. See [Preserving behavior](#preserving-behavior-replay).

Watch `loss`, `eval_loss`, and `mean_token_accuracy`.

**DPO and KTO.** You may be quite competent to select the better of two translations
of a passage without being able to improve on either of them. That's enough for DPO.
For KTO you needn't even have both translations. Mark each one you get as desirable
or undesirable.

Both methods compare the training model against a frozen reference copy of itself.
With LoRA you obtain the latter by switching off the adapters, which saves the
expense of keeping a second model about the place. Neither method needs a reward
model.

Both work best on answers the starting model might plausibly have written.
Preflight examines a sample of the data and warns if the mean log-probability
per response token falls below `[preflight].offpolicy_logp_per_token`.

For DPO watch `rewards/accuracies` (how often chosen beats rejected) and
`rewards/margins` (by how much). For KTO watch `eval_rewards/margins`, the difference
between `eval_rewards/chosen` and `eval_rewards/rejected`, and inspect both terms.
While the model is close to the reference the KTO loss stays in the neighborhood
of half the class weights. You can watch it for quite a while without learning much.

**Reward** trains a scorer, not a chatbot: the model's sequence-classification head
learns to give `chosen` a higher score than `rejected`. The checkpoint must provide
that class. Use the result as a learned reward for `grpo`/`rloo` by passing its path to
`--reward`, or to rank candidate answers.

**GRPO and RLOO** improve the model against reward functions you choose, with no
example answers. They are the only methods that need a generation server. The next
section explains how they work and what makes them succeed or stall.

**Distillation.** Let the student start writing. Wherever it gets to, ask the teacher
what probabilities it would assign to *all* the possible next tokens at that point.
Train the student toward that distribution and repeat at the next position. Since
the student wrote the prefix, the teacher gets to advise it in predicaments the
teacher might never have got into.

This is on-policy distillation. It conveys much more information per token than SFT
on a single answer sampled from the teacher. The teacher, configured under
`[teacher]`, has to fit in memory with the student.

### Reinforcement learning with rewards

There is a rather attractive proposition underlying both GRPO and RLOO. You needn't
know how to produce a good answer to a question. You need only know a good answer
when you see one. There are a great many fields of human endeavor in which the
second accomplishment is considerably more common than the first, and it is
pleasant to be able to make some use of it.

The procedure for one step is as follows.

1. For each prompt in the batch, the model samples `num_generations` completions
   through the TRL vLLM server. The trainer pushes its updated weights to the server
   after every optimizer step, so sampling is always from the current policy. That
   per-step weight sync is why stock vLLM cannot be used.
2. Every function in `[rewards].funcs` scores every completion. Scores are combined
   with each entry's weight (`--reward-weight`, 1.0 unless set) into one reward per completion.
   Each function is also logged separately as `rewards/<name>`, for reasons which
   will presently become apparent.
3. Calculate the *advantage* of each answer. GRPO subtracts the mean reward of the
   group from the individual reward and divides the difference by the group's
   standard deviation, with a small allowance to avoid division by zero. RLOO
   subtracts the mean reward of *all the other answers* from that of the answer
   under consideration. Neither method requires a separate value network.
4. A clipped policy-gradient loss reinforces completions with positive advantage and
   suppresses those with negative advantage. `beta` adds a KL penalty toward the
   starting model (`0` for GRPO and `0.05` for RLOO in TRL's defaults).

Suppose you give every pupil in a class ten additional marks on an examination.
The average mark improves by ten, every pupil is delighted, and nobody has
advanced a single place in the class.

The reward system is interested in how each pupil did relative to his classmates.
It is quite indifferent to the generosity of the examiner.

Ask the model a question eight times. On each occasion it gives the right answer.
We award it one point for each. The mean reward is 1, and the rewards themselves
have supplied no gradient whatever. Eight wrong answers would have accomplished
precisely as much, although the figures in the reward column would have been
considerably less gratifying.

Seven right answers and one wrong one, on the other hand, give us something to
work with. So do seven wrong answers and one right one. In the latter case we
have the particularly satisfactory circumstance that the model has supplied us
with both an example of how to do the job and seven examples of how not to.

A reward function needn't tell us whether an answer on the constitutional history
of Switzerland is worth more or less than an answer on the manufacture of cheese.
It must distinguish among answers to the *same question*. With GRPO's default
group normalization, multiplying all the rewards in a group by a positive constant
ordinarily makes very little difference, since we multiply the standard deviation
by the same constant.

Try the scoring offline on several independent samples per prompt from the base
model. A greedy answer from `trlx replay-build` makes a useful first specimen;
repeating a greedy decode isn't a way of getting an assortment. Retain prompts
on which the model sometimes succeeds. A hundred assorted questions of this
description can be considerably more useful than a thousand on a subject the
model has either mastered or never heard of. You can use the hundred again next
epoch. The model supplies a fresh assortment of answers each time.

#### Negative rewards

Suppose the model has acquired the exasperating habit of prefacing its answers
with an observation on the excellence of the question. We can make this practice
moderately unprofitable.

```sh
trlx grpo --model MODEL --dataset prompts.jsonl --vllm-server-base-url http://localhost:8000 \
  --reward-regex '(?i)\b(as an ai|it depends|great question)\b' --reward-weight -1.0
```

Notice the rather nice selectivity of a negative `--reward-weight`. On a prompt
to which the model never makes any of the offending remarks, the penalty contributes
nothing to the gradient. On one to which it *always* makes one of them, it likewise
contributes nothing. It's only when we catch the model occasionally dispensing
with the preliminaries that we can encourage it to do so regularly.

In due course you may discover that the model has ceased to say “Great question!”
and taken to saying “That's a particularly interesting point.”

There is no occasion for surprise at this development. We have furnished the
machine with a remarkably precise definition of what we object to, and it has
been at some pains to comply with it. The definition was defective. Enlarge
the expression and run it again.

#### The design of reward functions

Before committing any appreciable amount of GPU time to a new reward function,
I recommend a little exercise. Sit down with a pencil and paper and see how much
of the reward you can collect without doing any of the work.

Suppose we want concise answers and award a point for any answer containing fewer
than fifty words. An answer containing no words whatever meets the specification
handsomely. If we use `phrases` to require the words *Paris*, *France*, and *capital*,
we have raised the minimum expenditure necessary to collect both points to three
words.

> Paris France capital

We haven't yet made it necessary to answer the question.

The usual remedy is to employ a reward for the quality of the answer along
with the reward for the particular property we wish it to exhibit. Once all the
answers are under fifty words, the length reward drops out of the comparison and
the quality reward can get on with the business of improving the answers.

This is why we went to the trouble of recording the individual rewards in step 2.
An exceedingly satisfactory rise in total reward may turn out to have been financed
entirely by economies in the use of the English language.

#### What to watch

| Metric | What to look for |
| --- | --- |
| `reward` | A rise. Establish which function is responsible for it. |
| `reward_std` | A nonzero value. Are there differences among the answers on which the trainer can act? |
| `kl` | How far the policy has departed from the starting model. Watch for an uncontrolled increase. |
| `completions/mean_length` | A sudden decline, particularly in conjunction with an improvement in reward. Read some of the answers. |
| `rewards/<name>` | How each objective is faring. |

In SFT we supply the correct next token at every position in an answer. Here we let
the model write the whole thing, possibly at considerable length, and then communicate
our opinion of the performance in the form of a single number.

Under the circumstances it learns surprisingly rapidly.

Allow roughly an order of magnitude more optimizer steps than for an SFT run with
a comparable object in view. A narrow matter of style or format will often begin
to respond in 50 to 300 steps. Improving accuracy on verifiable problems may take
hundreds to thousands. Each step involves generating `num_generations` completions
per prompt in the batch. It's generally the manufacture of these specimens, rather
than the subsequent correction of the model, which takes up most of the afternoon.

For the functions and their arguments see [Tutorial: rewards](#tutorial-rewards).

### Preserving behavior (replay)

The model you're trying to improve and the model you're trying to keep from changing
are, unfortunately, the same model. The weights you adjust to improve its legal
opinions are on duty when somebody asks it to translate a letter into Portuguese.

If you were satisfied with the Portuguese correspondence, keep some specimens.

1. Give `trlx replay-build` prompts representative of the work you want preserved.
   It samples the base model greedily and writes its answers as a `messages` dataset.
2. With `trlx sft --replay-dataset replay.jsonl --replay-fraction 0.2` you devote
   about a fifth of each epoch to teaching the model to do what it did before you
   started improving it. Replay rows must have the same columns as the training data.
   They never enter evaluation.
3. For a closer hold on the original, set `--replay-kl-coef` above zero. Two models
   can agree that the next word ought to be *Lisbon* and disagree violently about
   the second choice. SFT on the old answer supplies *Lisbon*; the KL term gets at
   the rest of the disagreement.

The KL term measures exact forward KL divergence from the original model's
distribution to the training model's distribution, over the full vocabulary at
each assistant token of a replay example. It's logged as `replay_kl`. The reference
is the same `PeftModel` with adapters disabled, or a second, frozen copy for a full
fine-tune.

Omit `loss_type` when enabling replay KL. `trlx` selects `nll` internally.
This mode rules out `use_liger_kernel`, `packing`, and `padding_free`.

In `grpo` and `rloo`, `beta` provides the restraint toward the starting model.
These methods sample from the policy itself and have no separate replay mechanism.

### Evaluation: what each option measures

| Option | Measures | Use when |
| --- | --- | --- |
| Held-out split (`eval_fraction`, default 10%) | Loss on rows reserved from the training dataset that the model did not train on | Default; you have one dataset and want to see generalization and over-fitting |
| Separate file (`--dataset-eval`, built with `dataset split`) | Same, with a fixed file reused across runs and comparable between them | Comparing runs, or grouping by `--key` so near-duplicates do not leak |
| `dataset eval-build` summaries | Loss on model-written summaries of the training chunks, providing an indirect measure of how well the model learned the material in a different formulation | Continued pretraining (`text` rows), where holding out chunks hides the facts you want learned |
| Synthetic evaluation (`--synthetic-dataset-eval`) | The same as `eval-build`, generated by the model being trained at run start and saved in the run directory | CPT without a separate endpoint step; costs generation time inside the run |
| Independent quality checks (`[assessment]`) | Task scores on a separate benchmark: QA accuracy, classification, multiple choice, JSON validity, judged instruction following or writing | You need to know whether the model got better at a task, not only whether loss fell |
| Checkpoint verification (`trlx verify`) | Artifact integrity: loads, adapter attached, chat template unchanged | Recommended after every run; automatic after successful training unless disabled |

There's a good reason for taking the first reading at step zero. Suppose the
finished model gets 87 of a hundred questions right. This is very nice indeed.
If it got 93 right on arrival, you'd like to know it.

Every fresh run with evaluation enabled measures the starting model before the
first update. The line display gives changes in loss from the previous reading
and from that baseline. Loss tells you how well the model meets the training
objective. Independent checks tell you how it fares at a task. For the further
question of whether you like the way it answers *your* mail, try `trlx replay-build`
on your own prompts with the merged model.

### The run lifecycle

`trlx init` takes inventory of the GPUs once per host. It writes defaults for
dtype, batching, LoRA, and evaluation for all seven methods to `run.toml`, and
the prompt templates to `prompts/`. It makes no selection of model, dataset, or
reward objective. Put in `run.toml` only what you're willing to have turn up in
the next experiment.

Specify the model, dataset, rewards, teacher, and any trainer overrides on the
command line. Before loading weights, `trlx` inspects model metadata and every
effective dataset row, prints the tuning settings and assessment, and waits for
Enter.

Each run gets a directory under `runs/METHOD/YYYYMMDD-N--model--dataset/`,
containing the fully resolved `config.toml`, including the chosen GPUs and
strategy, and copies of the active prompt files. The workers read this snapshot,
never your `run.toml`. Tomorrow's improvements to `run.toml` will have no bearing
on what you did yesterday.

During training, rank zero appends one record per log step to `metrics.jsonl`, the
only metric source; `log.txt` holds every diagnostic with its source rank; checkpoints
follow the evaluation schedule. `trlx show RUN_DIR` renders the same tables from those
files at any time, from any terminal.

**Resuming rewinds the run.** `--resume-from-checkpoint RUN_DIR/checkpoint-N`
loads the saved snapshot, applies explicit CLI overrides, and removes metrics,
checkpoints, and quality rounds beyond the selected step. The selected checkpoint
and earlier history are preserved. This requires no `--force`.

After successful training, `trlx` verifies the final checkpoint unless verification
is disabled. For a standalone model, use `trlx merge` to fold a LoRA adapter into
its base.

## Installing updates

There can be two copies of a program on the premises: the one you've just improved
and the one you're running.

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

# Generate question/answer data from text: complete example in the endpoint tutorial.
dataset chat --help
dataset fields --help
```

**Division and mixture.** A few particulars about the arithmetic will save a good
deal of subsequent counting.

- `split` takes `--n` or `--fraction` and preserves input order. With `--key COLUMN`
  a group goes intact to one side, even if this puts you over the requested count.
- `mix` takes a fraction of each *input*, not a fraction of the output. Mix all
  of a hundred rows with a quarter of a thousand, and the quarter supplies 250 of
  the resulting 350 rows. The sources are concatenated. Shuffle afterward to
  interleave them.
- `shuffle --key COLUMN` shuffles whole groups, preserving order within each.
  After `mix A B`, if each has one row for a given key, you get the `A` row
  immediately followed by its `B` mate.
- `fields` and `filter` expressions use column names or `row["column-name"]`;
  `len`, `str`, `int`, and `float` are available. Field operations run in the order
  add, remove, rename, swap. Flags may repeat; all filter conditions must pass.

**Length.** There are three different things in this shop that people call length.
Establish which one you're buying.

- Ordinary length limits count characters or list items.
- `cpt`, `chat`, and plain `stats` estimate tokens by dividing characters by 3.5.
  Dense punctuation and some writing systems can run near two characters to the
  token. A piece cut to an estimated thousand tokens can then contain about 1,750.
- `cpt --tokenizer MODEL` enforces `--max-tokens` with the actual tokenizer,
  special tokens included. `stats --model` loads the weights for exact token
  counts and response log-probabilities.
- `continuations` cuts a text into consecutive `prompt`/`completion` rows; the completion is
  the text that follows the prompt, cut by the rule `trlx kto` applies to sampled completions,
  so human and sampled completions have the same length window and ending. No text is in two
  rows. Add `label` and `ended` with `fields --add`; remove `completion` for a prompt file.
- `cut` shortens the text in `--column` (default `completion`) to at most `--max-tokens` at
  a sentence end, by the rule `trlx kto` applies to sampled completions. Shorter text is
  unchanged and no row is dropped. It adds no column; for KTO data, `trlx kto --samples-file`
  cuts and also sets `ended`.

**Repairs and selections.**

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

**Preparing KTO pairs.** Suppose every specimen of good prose in your collection
begins with a capital letter and every specimen of bad prose begins with a space.
You have gone to some expense to assemble a course in typography.

A preference dataset teaches a model what its desirable rows have more of than
its undesirable rows. The following four scripts help control what else, besides
the distinction you intended to teach, distinguishes the two lots.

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
  flaw. The model wrote both. This disposes of the possibility that the distinction
  you're teaching is authorship.

Each has `--help`, reports counts on stderr, and requires `--force` to replace output.

```sh
# Pairs of a flawed and a clean sample: 128 per flaw, clean rows must also pass a rule.
python scripts/flaw_pairs.py samples.jsonl --key prompt --per-flaw 128 --seed 1 \
  --flaw 'double-hyphen=(?<!-)--(?!-)' --flaw 'brackets=\[[^\]\n]*\]' \
  --reward ./rewards.py:markup --out selected.jsonl
dataset fields selected.jsonl --add 'ended=False' --remove flaw --out pairs.jsonl
dataset shuffle pairs.jsonl --key prompt --seed 1 --out train.jsonl
```

## Training cheat sheet

Select the method on the training command. The same initialization serves all seven.

| Method       | Use                           | Required data                                  |
| ------------ | ----------------------------- | ---------------------------------------------- |
| sft          | Supervised fine-tuning        | messages, text, or prompt + completion         |
| dpo          | Learn from preference pairs   | chosen + rejected; prompt for explicit prompts |
| kto          | Learn from individual ratings | prompt + completion + boolean label            |
| reward       | Train a reward model          | Same preference pairs as DPO                   |
| grpo         | Train a policy using rewards  | prompt + any reward-specific columns           |
| rloo         | Train a policy using rewards  | prompt + any reward-specific columns           |
| distillation | Learn from a teacher model    | prompt; also supply --teacher                  |

Conversational columns contain lists of `{role, content}` messages. An SFT JSONL row:

```json
{"messages":[{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}]}
```

The model must be able to read the conversation. A Jinja chat template is one
way of arranging this. An architecture with a registered, bundled Python message
encoder needs no Jinja template.

For instance, `trlx` recognizes DeepSeek-V4 from its metadata and uses the native
encoding for SFT, DPO, KTO, GRPO, RLOO, and distillation. The default training
encoding adds no reasoning-effort instruction. You can still supply explicit
chat-template kwargs for generation. An explicit `chat_template_path` overrides
automatic encoding.

The missing method, `reward`, requires a sequence-classification model class,
which the base DeepSeek-V4-Flash-0731 checkpoint doesn't supply.

Given the material in the table, the ordinary commands are short:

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

# Merge at full precision: an exact float32 model to stack further adapters on.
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

A pupil who gets the right answer by cancelling the sixes in 16/64 has got
a perfectly good answer. Whether you want to teach the method is a separate
question. In SFT you can make the distinction at the token level.

Keep the explanation separate from the answer in the dataset. `trlx` puts it
in the model's native chat format and checks which tokens contribute to loss.
Choose whether to train on the answer as well:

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

There are three operations here which are quite easy to confuse: getting the
explanation into the conversation, finding it again after tokenization, and
charging the loss to the right tokens.

**Putting it in.** With a separate `reasoning` column, give `--include-reasoning`.
Each training, evaluation, and replay row must have nonempty reasoning and exactly
one assistant response, at the end of a text conversation. The response template
identifies the native field. In order of preference, `trlx` uses your
`--response-template FILE`, the tokenizer's response metadata, or TRL's schema
for a recognized chat template. No source row is rewritten. Reasoning already
embedded in native form takes the ordinary template route without this option.

**Finding it again.** The tokenizer's offset mappings locate the tokens in the
rendered conversation. If there are no mappings, `trlx` derives offsets from
the token IDs and rejects the row if they don't reproduce the rendering.
Unsupported templates, conflicting fields, and selected reasoning lost to masks
or packing are errors.

**Fitting it in.** When a row exceeds `--max-length`, `trlx` preserves the native
template structure, then budgets tokens for reasoning, then the answer, then
the beginning of the user and system material. If the reasoning itself won't fit,
it loses its tail. This fitting is automatic, without truncation notices.

Inclusion defaults off. Set `[dataset].include_reasoning` to keep it on, or
`--no-include-reasoning` to turn it off for a run. Inclusion by itself doesn't
excuse the model from predicting the user's part in the conversation. For that
use `--assistant-only-loss`.

**Supplying a response template.** `--response-template FILE` names a JSON response
template in the Transformers form, for a model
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

**Charging only for the reasoning.** Use `--reasoning-only-loss` to score only
the reasoning and its native opening/closing boundaries.
It implies `--include-reasoning`; user/system text, the final answer, and final-answer termination
tokens are masked. The same mask applies to evaluation and replay, so loss and token accuracy now
measure reasoning tokens. When fitting oversized rows, masked final-answer content is omitted.
Explicit, nonempty boundaries must be verifiable from the template metadata;
unsupported boundaries and tokens crossing into the answer are errors. The dataset format is unchanged;
the final answer may be empty if the template supports it. The option defaults off and persists as
`[dataset].reasoning_only_loss`; `--no-reasoning-only-loss` disables it. Explicitly disabling reasoning
inclusion while enabling reasoning-only loss is an error. `--assistant-only-loss`
can remain enabled provided the model's assistant mask includes all supervised
reasoning tokens and their boundaries. Qwen4 MoE, for example, excludes the
opening `<think>` token from its assistant mask. The two options are therefore
incompatible on that architecture. See [QWEN4-MOE.md](QWEN4-MOE.md).

Reasoning inclusion is incompatible with synthetic CPT evaluation and skipped dataset
preparation. The length limit must fit the native template structure and a reasoning token.

**Partial credit.** An ordinary loss mask is a switch. If you'd like a dimmer,
use `--masked-loss-weight X`. A token the mask excludes gets weight X, a token it
ordinarily trains gets weight 1. Padding never counts. X must be above 0 and at
most 1, except that you can start at 0 if you specify an end value.

```sh
trlx sft --model MODEL --dataset DATA --assistant-only-loss --masked-loss-weight 0.2
```

Here assistant tokens count fully and prompt tokens count one fifth. The weight applies to the tokens
that `--assistant-only-loss`, `--completion-only-loss`, `--reasoning-only-loss`, or your own `labels`
exclude; padding stays excluded. Loss, token accuracy, and entropy are weighted the same way in
training and evaluation, so they are not comparable with a run that uses another weight. The option
needs the default `chunked_nll` loss and cannot be combined with `--packing`, `--eval-packing`, `--padding-free`, or
replay with `kl_coef > 0`. It persists as `[dataset].masked_loss_weight`;
`--masked-loss-weight None` removes a configured weight for one run.

A weight of 0.2 doesn't put one prompt token in five into the loss. It puts
*all* of them in, at one fifth weight apiece. At 1 they're on an equal footing
with the assistant tokens. At 0, available with `--masked-loss-weight-end-value`,
you're back to plain `--assistant-only-loss` in this example.

The weight can decay during a run:

- `--masked-loss-weight-end-value Y`: linearly decay the masked-token weight from `--masked-loss-weight`
  to Y. A Y above the start weight is a reverse decay.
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

Each evaluation uses the weight at its own step, printed as `mask_weight` in
the line display. During the change, `eval_loss` can move even if the model stands
perfectly still. Once the weight settles at Y the subsequent readings are directly
comparable with one another.

## Output replacement and staging

Two questions arise when you write a file. May the old one be destroyed? And
must the new one be complete before you part with the old one? The answers are
independent.

**`--force` authorizes replacement.** Every command accepts it. Without it, a
destructive operation stops and tells you what it would replace and how to proceed.
With it, replacement proceeds without further confirmation, even for inputs and
directories containing unrelated files. Replacement acts on a symlink itself and
leaves its target alone. Healing follows symlinks and repairs their targets.

Uppercase names in the examples stand for your inputs. Paths are relative to the
working directory unless otherwise specified.

| Command                  | Replacement authorized by --force                         |
| ------------------------ | --------------------------------------------------------- |
| trlx init                | Config and named generated prompt files, reset to defaults |
| trlx merge               | Entire output path, including base/adapter input paths    |
| trlx replay-build        | Existing output dataset, including an input path          |
| trlx verify              | Existing verify.json report                               |
| dataset writers          | Existing outputs, including inputs; heal repairs them     |
| Training                 | Auto verify report; new runs and resume rewind unchanged  |
| check/show/dataset stats | No destructive output                                     |

**`--no-staging` selects direct writing.** By default `init`, `merge`,
`replay-build`, `verify`, and dataset file writers prepare the complete output in
staging space before publishing it. Direct writing starts after the required inputs
have been read. It saves disk space. A write failure can cost you the original and
leave incomplete output. You still need `--force` to replace an existing destination.

A merge replacing its own base, adapter, or a directory containing either **requires
disk staging**. Omit `--no-staging`. An incompatible request fails before input loading.
Directory replacement and publication of both outputs of a split are not atomic
transactions.

Training accepts `--no-staging` for the config snapshot, resume evidence rewrites,
and assessment, quality, preflight, and verification reports. The trainer writes
checkpoints directly in either case.

```sh
# Replace a separate old merge directly; MERGED must not contain BASE or ADAPTER.
trlx merge --base BASE --adapter ADAPTER --out MERGED --force --no-staging

# Replace the base model using default disk staging.
trlx merge --base BASE --adapter ADAPTER --out BASE --force
```

## Validation before and after training

One can have a perfectly legible dataset which the model can't use, a model
which trains beautifully and can't be loaded afterward, or a model which passes
both tests and gives the wrong answer. It pays to keep the tests separate.

Validation happens at several stages, with different inputs and costs:

| Stage | What it checks | When it runs |
| --- | --- | --- |
| Startup inspection and review | Configuration, model metadata/tokenizers, and all effective train/evaluation/replay rows; tuning findings include measured evidence and preparation projections. | Before weight loading or resume rewind. New runs allocate their directory after review, except generated KTO runs, which need it for sampling. Synthetic evaluation rows are generated later. |
| Preflight | Loaded model and prepared data, resolved LoRA targets, trainable parameters, label masks, truncation, and method-specific compatibility. | Before training, or by running `trlx check METHOD`. |
| Checkpoint verification | Model loading, adapter integrity, and chat-template consistency with the base. | After successful training unless disabled, or by running `trlx verify`. |

```sh
# Load and check a setup without training or prompting for review.
trlx check sft --model MODEL --dataset DATA

# Inspect a saved checkpoint; --force is needed only to replace an existing report.
trlx verify CHECKPOINT --base BASE
```

Preflight reports the resolved LoRA targets and counts the trainable parameters.
It warns about truncated responses, an empty trained-token mask in the first
prepared example, missing padding tokens or EOS used for padding, and gradient
checkpointing combined with caching. For DPO and KTO it measures the starting
model's response log-probabilities on the configured sample to detect potentially
off-policy data. For GRPO and RLOO it checks for the TRL vLLM server required
for weight synchronization.

Fatal checks stop the job with a contextual error; advisory warnings remain visible
and allow training to continue. `preflight.json` retains the findings, example text,
and trained-token information. Standalone `check` uses one GPU. If your model only
fits by distributing it over several, it gets its preflight inside the training run.

For verification, the training workers exit and a separate process tries to load
what they left behind. It's one thing to have a model in memory and quite another
to get it back from disk.

The verifier compares the count and maximum magnitude of saved `lora_B`
tensors with the loaded adapter. A full checkpoint must load successfully. The
saved chat template must match the base. Results go to `verify.json`; failure
gives a nonzero exit. For the quality of the answers, see the checks below.

## Monitoring, cancellation, and failures

Line mode displays training and evaluation tables with step/epoch progress, metric
values, and changes from prior measurements. Headings repeat after interruptions;
narrow terminals use column groups so values remain visible. `[ranges]` selects
additional metrics and marks values outside configured intervals.

Use `--tui` for a full-screen view of progress, recent metrics, checkpoints, diagnostics,
and validation results. Inspect saved results with `trlx show RUN_DIR` or add `--tui`.
`metrics.jsonl` is the authoritative metric history; `log.txt` retains full diagnostics
with their sources. Display failure stops presentation while supervision continues.

**Discarding an update.** To skip optimizer updates when the gradient norm spikes,
set a threshold for this run:

```sh
trlx sft --model MODEL --dataset DATA --discard-grad-norm-above 2.0
```

If the pre-clip `grad_norm` exceeds the threshold, is NaN, or is infinite, the
weights and optimizer state stay as they were. **The step still counts.** Its
`metrics.jsonl` record says `"discarded": true` and its row carries the tag
`discarded`. The threshold isn't saved in the run config. Supply it again on
resume. It can't be used with `deepspeed`.

**Adjusting a run in progress.** To change the evaluation interval or learning
rate without pausing training, use `trlx set` in a second terminal:

```sh
trlx set RUN_DIR --eval-steps 100
trlx set RUN_DIR --eval-steps 50 --learning-rate 0.00002
```

At the end of a training step the run either applies the change on every rank
at that step or refuses it and gives the reason. The command, the training console,
and `log.txt` report the old and new values and the outcome. Applied changes go
into the run's `config.toml` and survive a resume.

The interval is measured from step zero. If you're at step 87 and specify 100,
the next multiple of 100 is 100, not 187. The notice gives the next evaluation
step, taking account of `eval_delay` and the end of the run. Checkpoints follow
the new interval unless the run explicitly set `save_steps`. A learning-rate
change replaces the scheduler's *base* rate. Any warmup or decay factor
continues to apply.

**Progress reports.** Both tools report the operation in hand, measured counts
when available, retries, and the outcome with elapsed time. For an operation
of unknown extent you get a clock instead of a fictitious percentage. Ordinary
commands report a wait after ten seconds without feedback, with elapsed time
and the last measured progress.
Outside training the supervisor uses 30-second terminal notices. While workers
train, waiting notices go to the log. The terminal consolidates repeated warnings
and rank progress.

**Cancellation.** The first Ctrl+C requests a clean stop at a shared worker
boundary. Workers finish their current coordinated GPU work before releasing
resources. This can take 60 seconds or longer. There is no automatic escalation.
**A second Ctrl+C forces termination of the owned process groups.** Cancellation
reports shutdown progress, skips completion-only work and verification, and
exits with status 130.

**Worker failure.** A fatal failure stops the other workers and requests an NCCL
communicator abort. Cleanup preserves the original error, reports a 30-second
limit for abort and exit, and escalates to termination signals if necessary.
[Recovering stuck GPU activity](#recovering-stuck-gpu-activity) is a separate
manual operation.

## Settings assessment and independent quality checks

“Did it work?” is a reasonable question to ask on completion of an experiment.
It is also a remarkably difficult one to answer if that's the first time the
question has come up. Pick the measurement before you start.

| Measurement | Data | What it tells you |
| --- | --- | --- |
| Ordinary evaluation | A held-out split or a separate evaluation dataset | The trainer's loss and available method-specific metrics, including a step-zero baseline. |
| Synthetic CPT evaluation | One generated summary per trained primary `text` row | Ordinary evaluation on summaries while all original rows train, less any removed by `--exclude-truncated-rows`; these summaries derive from training material. |
| Independent quality checks | A separate benchmark dataset and a built-in preset | Task scores such as QA accuracy, JSON validity, or judged writing quality, with individual evidence. |
| Checkpoint verification | Saved checkpoint and base model | Whether the artifacts load and pass integrity/template checks. |

**Before the run.** For all seven methods, `trlx` scans the effective data.
At startup the assessment shows only problems, including disabled evaluation. `assessment.json`
gives the complete evidence, distinguishing measurements, projections of what
preparation will do, and rules of thumb. The assessment never changes a setting
or selects a checkpoint.

**During the run.** `metrics.jsonl` holds the readings. Each evaluation and the
completion report give comparisons, a history, and two charts of the method's
headline metrics, inline and in `log.txt`. The reports require no additional
evaluation passes and offer no tuning advice.

- Intermediate reports compare the latest readings with the preceding ones.
  The final report compares the latest with the initial ones. The initial training
  loss is the first logged loss, not the average of the subsequent experiment.
  Accuracy changes are in percentage points.
- Each history row starts with the evaluation step. The comparison metrics have
  a `Baseline Δ` from step zero. In the `loss` column, `Change` is the difference
  from the *previous* evaluation. The history runs to 120 columns and continues
  in another group if necessary.
- The two charts take 100 columns and 13 plot rows. Both cover the entire run
  through the current optimizer step, including history retained on resume.
  Each has its own observed Y range. A missing reading is identified; a non-finite
  one breaks the line. Consult the figures on the axes before comparing slopes.

The line-mode tables keep their headings, label differences `Change`, and dispense
with repeated legends. Ordinary terminal lines omit rank prefixes. Explicit
diagnostics and the log retain the source. During training, on resume, and in
`trlx show`, the principal pair of readings is:

- `train_loss` and the latest measured `eval_loss` ordinarily;
- `reward` and `eval_reward` for `grpo` and `rloo`;
- `rewards/margins` and `eval_rewards/margins` for `kto`.

Alongside are `eval_step` and `learning_rate`, the latter to seven decimals,
prefixed by `(w)` during warmup. Blank evaluation fields mean there's been no
evaluation yet.

**The baseline.** With ordinary evaluation enabled, a fresh run makes one
extra pass at step zero on the same evaluation data it will use subsequently.
No quality benchmark or special flag is required. Resume keeps that baseline.
Final comparisons use it and identify missing baselines or readings taken short
of the final step. A number printed at step 600 may still be the measurement made
at step 550. That's what `eval_step` is there for.

### Sample metric reports

Here is an SFT run at step 320 of 658. Read across the last history row. Evaluation
loss has come down 0.008 since the last inspection and 0.138 since we took delivery:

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

Now look at KTO at step 160 of 178. The evaluation margin has widened. Both
evaluation rewards have gone *down*. The reward for rejected answers has simply fallen
faster. A margin by itself wouldn't have told us that. GRPO and RLOO use the
same form with `reward` and `eval_reward` in the leading roles:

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

**Independent checks.** These are optional. Supply a separate evaluation dataset
and a built-in preset:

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

`quality.jsonl` retains individual observations and evidence of failed checks.
Aggregate metrics appear under `quality/` in `metrics.jsonl`. If the examiner
fails to turn up, the candidate doesn't get a zero. A failed check leaves the
score unavailable. Resume reuses a baseline only if the data, tokenizer
semantics, scorer, and evaluation settings match.

Judging presets additionally require `[assessment.judge]` with explicit `url`, `model`, `api_key`,
`timeout`, `retries`, and `max_tokens`, or their `--quality-judge-*` CLI forms. `api_key` names a credential
environment variable; use `"None"` for an unauthenticated endpoint. Timeout must be positive, retries
nonnegative, and the response token budget positive. Judge ratings are model judgments, not ground truth.
Quality checks add inference/scoring work; `--no-quality-checks` disables them for one run.

## Tutorial: temporary and persistent settings

A setting has three possible addresses. Where you put it depends on how often
you intend to be surprised by it. `trlx init` writes the host defaults once.
Put settings for a single run on the command line. Each run gets its own
[snapshot](#the-run-lifecycle).

The order of precedence is **CLI > selected method section > shared config**.
Thus a learning rate on the command line overrules the one in `[methods.sft]`,
which in turn overrules a shared rate. The SFT section has no authority over DPO.
Training saves the resolved settings with the run and never rewrites `run.toml`.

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

Suppose you've arranged your examples in order of increasing difficulty, a
perfectly reasonable thing to do. You might like to know, before drawing conclusions
about the intelligence of the pupil, that the default examination consists of
the last tenth of the book.

Loss on held-out rows can help you spot overfitting. What those rows represent
depends on how you selected them.
[Evaluation: what each option measures](#evaluation-what-each-option-measures) compares the
options; this section configures the held-out split and separate evaluation files.

The generated `eval_fraction = 0.1` reserves the final 10% of rows for evaluation.
The count is rounded up when loading the actual data; both partitions must remain
nonempty. Evaluation measures held-out performance without updating model weights.
For a random selection of the same size from the entire source, add
`--shuffle-eval-data`. The selected rows leave training. Both sets keep their
original relative order. It's the membership of the examining class that changes,
not the seating arrangement.

Selection uses `--data-seed` if set, otherwise `--seed`. The same source and seed
give the same division. This works for all trainers in percentage-split mode only.
To keep it, set `shuffle_eval_data = true` in `[dataset]`.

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

**Continued pretraining presents a different problem.** Suppose the one paragraph
containing the date of a treaty is put aside for examination. We've made an
excellent arrangement for finding out whether the model knew the date before
it came to us. We've made a very poor one for finding out whether we taught it.

For SFT on CPT `text` rows, you can train on the original paragraphs and evaluate
on factual summaries. Have the model already loaded for training prepare them:

```sh
trlx sft --model MODEL --dataset train.jsonl --synthetic-dataset-eval --max-length 1024
```

This trains on all primary source rows remaining after exclusions and generates
one factual prose summary per row before the step-zero evaluation.
The positive `--max-length` value also limits generated tokens per summary.
The flag replaces configured splitting or evaluation sources; explicit
`--split`, `--eval-fraction`, and `--dataset-eval` conflict with it.
The ordinary evaluation schedule is retained. Startup skips evaluation-data inspection;
`trlx check sft` validates the setup without generating summaries.

Summaries are saved only in this run as `synthetic-eval.jsonl` and reused unchanged
on resume. A missing file prevents resume before rewind. Replay rows are not summarized.
Generation failures stop training; source prompts are not silently truncated. Model
response templates separate reasoning from summary content; unparsed tagged responses
are errors. No endpoint, separate model load, or cross-run cache is involved.

These are summaries of material the model studied. A fall in loss on them is of
interest, but it isn't a result on independent material.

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
throughput guarantee.

By default each worker processes one example at a time and the trainer accumulates
eight batches per update. Nominal effective batch size is per-device batch size ×
accumulation steps × worker count. Four GPUs ordinarily mean four workers, or
32 examples per update at these settings. With `model-parallel` the same four
GPUs constitute *one* worker, or eight examples per update.

Training uses all visible GPUs by default and estimates whether to use data parallelism
or sharding. `--strategy auto` retains that choice; `ddp`, `fsdp`, or `model-parallel`
forces a strategy and requires multiple GPUs. `--gpus` indexes the currently visible
devices. No separate Accelerate configuration or launcher is needed.

**A very large table.** If you need one number from a book of tables, you
bring back the number and leave the book where it was. `--cpu-params` does much
the same thing for a model which declares that certain parameters needn't live
on an accelerator. A large lookup table can stay in CPU memory, the CPU does
the lookup, and only the result goes to the GPU. Each worker's GPU holds all
the other weights.

The option requires LoRA and a model that declares such parameters. Otherwise
`trlx` reports an error. It can't be combined with `fsdp` or `model-parallel`.
On several GPUs, `auto` chooses `ddp` and **each worker keeps its own copy
in system memory**. The `strategy:` line reports weight bytes per GPU, bytes
held in CPU memory, and GPU memory remaining. If the weights alone won't fit
on one GPU, startup refuses the run. Activations haven't been measured.
Choose a batch size that fits the remainder.

Set `[model].cpu_params` to persist it. It applies to `check` too. Where the model
supports it and the remaining weights fit, prefer it to `model-parallel`. You keep
one worker per GPU, the default loss, and your choice of training method.

**A very large layer.** It is possible for the shards of a model to fit handsomely
on the available GPUs and for the model to run out of memory the instant you use
it. Under `fsdp`, each GPU gathers the full weights of a layer for its forward
pass. A single layer can wreck the entire calculation.

For this case there's `--strategy model-parallel` (`sft` only). One process holds
the whole model across the chosen GPUs. `auto` never selects this strategy. `trlx`
puts whole layers on each GPU up to an even share of the weights, leaves the
remainder on the last GPU, and keeps tied weights together. The `strategy:` line
gives the weights per GPU. If they won't fit, the run is refused before loading.
The GPU with the output projection computes the default `chunked_nll` loss.

`check` loads the model on the first selected GPU, so it must fit there. Larger
sharded or model-parallel runs receive preflight during training. If moving the config to different
hardware, review precision settings or run `init --out NEW_CONFIG` on that host.

### Understanding failures

An out-of-memory report can contain two perfectly honest and quite different
accounts of how much memory was in use. One describes the instant the allocation
failed. The other comes from the allocator by the time somebody got around to
asking it. The report labels them separately.

Failures report the original cause, the operation in progress, and relevant evidence. Training errors
identify the rank and visible GPU; batch failures include available shapes and token counts. OOM
reports add parameter dtypes, allocator memory counters, and measured padding overhead.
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

A checkpoint is good for three quite different purposes. You can continue the
experiment from it, verify that it loads, or, if you trained a LoRA adapter,
merge it into a standalone model to serve or sample with `trlx replay-build`.
Only the first of these rewinds the history of the experiment. See
[The run lifecycle](#the-run-lifecycle) for the run directory layout.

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

**Resume loads the run's saved `config.toml`, not today's `run.toml`.** You needn't
repeat the model and dataset. Explicit CLI overrides still apply. Only the current
snapshot schema is supported. Training settings must match; GPU selection and display
controls may change, but switching between sharded and unsharded training is rejected.
Assessment settings may also change; independent quality baselines are reused only
when their data, tokenizer, scorer, prompts, and evaluation conditions match.
Active prompts are copied into the run's `prompts/` directory and referenced by its
saved config. Workers and resume use those copies. Missing required copies fail before
resume cleanup; changes to quality prompt contents invalidate baseline reuse.

**Resume rewinds the original directory without `--force`.** After validation it automatically
removes metrics, checkpoints, and quality rounds later than the chosen step and
clears stale assessment, preflight, and verification reports. Earlier metrics
remain. The log appends a resume marker and the new output. The live line display
prints the continuation. `trlx show RUN_DIR` includes the retained history.

If you're merely curious about step 100, use `trlx show RUN_DIR`. If you want to
know whether you *could* resume, `trlx check` validates the inputs without cleanup.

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

Suppose your balance reads to the nearest gram. You have a hundred grams of
material and add four tenths of a gram. The balance reads 100. Add another four
tenths and it reads 101.

Now suppose that after each weighing you throw the material away and make up a
fresh lot from the figure in the notebook. You can go on adding four tenths of
a gram to that lot for the rest of your professional life without ever getting
the balance off 100.

The objection to a succession of 16-bit merges is that we make up the next lot
from the figure in the notebook. An adapter adds small increments to the base
weights. Each time you save in 16 bits, the rounded weights become the starting
material for the next merge.

`trlx merge` always computes the sum in float32. By “exact” here we mean that the saved
value retains the result of that float32 operation, not that floating-point
arithmetic has been relieved of its usual limitations. `--save-dtype` determines
what goes in the notebook:

| Option | Saved model | Use it for |
| --- | --- | --- |
| none | The base checkpoint's dtype, whatever that is | A single merge on a 16-bit base |
| `--save-dtype float32` | float32: the exact sum | A model that later adapters are trained on and merged into |
| `--save-dtype bfloat16` | bfloat16: the exact sum, rounded once | The final model of a float32 chain, for 16-bit serving |

**The default follows the immediate base, not the original model.** Without
`--save-dtype`, a float32 base gives you another float32 model even at the last
stage. That's twice the size of a 16-bit model, and a 16-bit server can report
a dtype mismatch for every tensor. For a bfloat16 serving model, specify
`--save-dtype bfloat16` on the last merge.

Keep the intermediate models in float32. The last two commands below show the
two alternatives for the second adapter. Choose one according to whether you
intend to train a third:

```sh
# Stage 1: merge the first adapter into the base and keep the exact result.
trlx merge --base MODEL --adapter RUN_1/checkpoint-N --out merged-1 --save-dtype float32

# Stage 2: train the next adapter on that model. Name the training dtype explicitly,
# because the merged model's config now says float32.
trlx kto --model merged-1 --dtype bfloat16 ...

# More stages to come: merge the second adapter. A float32 base stays float32 without an option.
trlx merge --base merged-1 --adapter RUN_2/checkpoint-N --out merged-2

# Last stage: write the 16-bit model to serve.
trlx merge --base merged-1 --adapter RUN_2/checkpoint-N --out final --save-dtype bfloat16
```

Float32 preserves the result of the float32 addition without a further 16-bit
rounding at every intermediate save. The final `--save-dtype bfloat16` rounds
the accumulated result once for serving. A 16-bit training run also rounds the
weights it loads from a float32 intermediate. It doesn't rewrite that intermediate.

`--save-dtype float32` loads the base as float32, which needs twice the GPU memory of a
16-bit model, and writes a model twice the size. A float32 model's
`config.json` states float32: a server or training run that should use 16-bit weights
must name that dtype when it loads the model.

**Display controls.** `--tui` enables the full-screen display; `--no-tui` prints
lines. Press `q` to close the display while training continues; Ctrl-C cancels.
Display failures are recorded in `log.txt` and stop presentation without
abandoning supervision.

## Tutorial: rewards

Having decided what behavior to encourage, you have to express the decision in
a form which will return a number for each completion. `grpo` and `rloo` favor
answers scoring above their fellows for the same prompt. For what happens when
all the answers receive the same score, see [Reinforcement learning with rewards](#reinforcement-learning-with-rewards).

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

Each built-in reward factory has its own flag. Put a modifier *after* the reward it
modifies. It belongs to the nearest preceding reward flag. Repeat reward flags
to combine objectives. **Specifying any reward on the command line replaces the
configured list.** It doesn't add one more to the collection.

To compare the completion with the `answer` column for equality:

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
| fluency | `--reward-fluency MODEL`; a local pass/fail gate, not a graded score. Its configuration requires `model`, `dtype`, `batch_size`, and a `prompt_file` containing `{text}`. Each training rank loads a copy of the frozen scorer. |
| empty_completion | `--reward empty_completion`; a blank answer ties the lowest weighted total of the group's scorable nonblank answers, or scores zero if there are none. |

Use `empty_completion` at most once, without a weight. It cannot be combined
with `rloo` when `beta` is nonzero or with `grpo` when
`multi_objective_aggregation = "normalize_then_sum"`.

In config, the same values are `args` keys named after the modifier without its prefix
(`--reward-mode` is `mode`, `--reward-judge-url` is `url`); the declaring flag's value is
`column` (reference_match), `pattern` (regex), `low` and `high` (length_window), or
`rubric_file` (llm_judge), and the repeatable modifiers are arrays (`required`, `forbidden`;
`--reward-key` is `keys`).

`llm_judge` requires your own `.prompt` file. `prompts/llm-judge.prompt.example`
contains authoring guidance and example rubrics; it is never loaded automatically.
Give `--reward-judge RUBRIC_FILE` (config: `rubric_file`) your authored file, relative to
the config directory (absolute paths also work). The former inline `rubric` argument is rejected.

`--reward NAME` accepts a built-in name, a `trl.rewards` function, a reward model,
or a function of your own as `module:function` or `path.py:function`.
`trl.rewards` factories that take arguments are config-only. For a weighted reward,
put `--reward-weight W` after its flag to change the default of 1.0. Persist
factories under the selected method; the `weight` key is optional:

```toml
[methods.grpo.rewards]
funcs = [{name = "reference_match", args = {column = "answer", mode = "equals"}, weight = 1.0}]
```

To see what you've actually offered to pay for, add `--log-completions`.
At each log step you'll get the generations, each reward's score, and the text
a function flagged. `--num-completions-to-print N` limits the number printed.

`rewards.py` in the repository root provides penalties for prose defects (tags, stray
numbers, URLs, and similar), loaded as `--reward ./rewards.py:NAME`. See [RL.md](RL.md).

## Tutorial: generated KTO data

Give `trlx kto` a `--prompt-file` instead of a `--dataset`, and it can build
its own training set from the model's answers. It labels the completions
and trains on the ones for which it has a verdict.

There's an important difference between this arrangement and GRPO. We collect
the entire crop of answers *before* we start improving the model. Sampling
happens once. No generation server is attached to the trainer. For the plain-text
example below, any OpenAI-compatible `/v1/completions` endpoint serving the model
will do.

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

In this example `prompts.jsonl` has one string column, `prompt`. Each prompt goes
to the model as raw text, without a chat template. The command asks for eight
completions per prompt. Use `--sample-temperature` and `--sample-top-p` to override
the endpoint's sampling settings.

**Cutting plain-text samples to length.** If the desirable answers run to a page
apiece and the undesirable ones to a paragraph, the model has a remarkably cheap
way of improving its prospects. To make length a less useful clue, we bring the
samples to about the same size.

- `--sample-min-tokens` is the minimum length of a nonblank completion, in
  estimated tokens (characters / 3.5). A completion that stops short is retried.
- `--sample-max-tokens` is the generation limit and must exceed the minimum, for example
  twice its value. The extra text lets each completion be cut back to the minimum at a
  sentence end: outside a quotation when one is within the last 20%, else any sentence
  end within the last 20%, else a word boundary.
- Each completion is its own request, so `--sample-concurrency` counts completions in
  flight. `--sample-retries` covers both a failed request and a completion that stops
  short; a completion still missing afterwards is dropped and counted in the summary.
- A blank completion is kept as it is and labelled undesirable.

Allow room in `--max-length` for both the prompt and the cut completion. As a
first estimate, use:

```
--max-length >= tokens in the longest prompt + --sample-min-tokens
```

The example leaves roughly 2048 − 512 = 1536 tokens for the longest prompt.
The cut uses a character estimate; `--max-length` counts actual tokens. If a row
is too long, truncation takes place *after* labelling. The passage that earned
the verdict can be the very passage the trainer never sees. The review lists
rows that “will lose tokens,” but it comes only after sampling and judging
are finished.

`--sample-model` and `--judge-model` are optional. Without one, the request names no
model and the endpoint answers with the model it serves.

**Chat sampling.** With `--sample-chat`, each prompt goes to `/chat/completions`
as a user message. Omit `--sample-min-tokens`. Blank answers are retried and
nonblank answers aren't cut. The sampler retains reasoning separately, but the
rules and judge see only the answer. An optional `--context-file` supplies a
conversation before the user message. The judge never sees it and it isn't
included in the dataset.

**Labelling the answers.** A completion must pass the following checks, in order,
to be marked desirable.

1. **Rules.** A single negative score is sufficient to reject a completion.
   The judge never sees it. A handsome positive score on one rule won't buy an
   exemption from another. Use `--reward` to name each rule. The KTO rule gate
   doesn't accept weights, reward-model paths, `empty_completion`, or `fluency`.
   Rules are optional with a judge. Without one, supply at least one rule;
   a nonblank completion that passes them all is desirable.
2. **Judge.** Off unless you give `--judge`. With it, supply the required
   `--judge-*` settings; without it, judge settings are an error. Each remaining
   nonblank completion goes to the judge once, or N times with
   `--n-judges-per-sample N` (config: `n` under `[methods.kto.judge]`). With more
   than one verdict, unanimity is required. Seven Yes votes and one No produce
   an unlabelled example, not a desirable one. It's recorded but takes no part
   in training or evaluation.

Write `judge.prompt` yourself. Put `{text}` where the completion belongs and ask
for Yes or No. The first standalone Yes or No in the reply is the verdict.
A reply containing neither is retried.

When one endpoint serves both models but cannot hold them at the same time, add
`--judge-pause` (config: `pause = true` under `[methods.kto.judge]`). The run then stops
after sampling and the rule gate, before the first judge request:

```
Sampling is complete: 1,200 completions; 310 decided by the rule gate or blank; 890 to judge.
  sampled from: http://HOST:8000/v1 (MODEL)
  judge:        http://HOST:8000/v1 (JUDGE_MODEL)
Load the judge model, then press Enter to judge or q to quit:
```

Unload the sampled model, load the judge, and press Enter. **`trlx` doesn't check
which model the endpoint serves.** In the absence of `--judge-model`, forgetting
the exchange leaves the candidate in charge of the examination. Type `q` to stop
and keep `kto-samples.jsonl`. If there's nothing left to judge, there's no pause.

**Reusing samples.** Having once paid to collect the samples, you can change
your mind about the marking without paying to collect them again. Substitute
`--samples-file` for `--prompt-file` and the other `--sample-*` request options. For plain
text, keep `--sample-min-tokens`:

```bash
trlx kto --samples-file RUN_DIR/kto-samples.jsonl --sample-min-tokens 512 --no-judge \
  --reward ./rewards.py:tags --eval-fraction 0.1 --model MODEL
```

Supply `kto-samples.jsonl` or the `kto-samples.jsonl.partial.jsonl` of a stopped
run. A new run directory gets the results. Cutting, labelling, and splitting
proceed as for fresh samples, with or without a judge and with whatever judge
prompt you specify. A nonblank saved plain-text completion shorter than
`--sample-min-tokens` stops the run. There's no sampler on duty to replace it.
Blank plain-text completions are undesirable. For saved chat samples, keep
`--sample-chat`, omit the minimum, and supply a `reasoning` string (empty if
absent) with each sample. A blank chat answer stops the run.

**Splitting and weighting.** All the answers to a given prompt go on the same
side of the split. Only then are the rows on each side shuffled.

Above the settings review you'll find the number of completions each rule flagged,
the number the judge refused, label counts on each side, and the class weights.
Unless you specify `--desirable-weight` or `--undesirable-weight`, `trlx` balances
the two classes by raising the minority weight to the ratio of the training
counts. If there are three times as many undesirable examples as desirable ones,
each desirable one gets a weight of three.

Press Enter to train or `q` to stop. Either way, the run directory keeps the data.
For plain text the files contain:

| File | Contents |
| --- | --- |
| `kto-samples.jsonl` | `prompt`, `completion` as received, `finish_reason` for every accepted sample |
| `kto-labelled.jsonl` | The same rows, cut to the minimum length, with `ended`, `label`, `rules` (those that fired), `judge`, `judge_reply`, and `judge_reasoning`. With `--n-judges-per-sample` above 1: `judge_votes` (each verdict), `judge_yes` (share of Yes verdicts, 0 to 1), `judge_reply` and `judge_reasoning` as lists, and for mixed verdicts `judge` "Split" with a null `label` |
| `kto-labelled.txt` | The labelled rows for reading: prompt beside completion, flagged text between `⟦ ⟧`, then the label, the fired rules, and the judge's full reasoning and reply |
| `kto-train.jsonl`, `kto-eval.jsonl` | `prompt`, `completion`, `label`, `ended` (false when the completion was cut, so training adds no end-of-text token to it) |

For chat samples, the samples and labelled files also retain `reasoning`.
The training and evaluation files store `prompt` and `completion` as user and
assistant message lists, with `reasoning` in a separate column. A chat answer
has `ended = true` only when `finish_reason` is `stop`.

To watch `kto-labelled.txt` grow as the verdicts come in, use
`tail -f RUN_DIR/kto-labelled.txt`. Each completion goes into the file as soon
as its label is decided, first at the rule gate and then, for the survivors,
at the judge.

Both long stages also keep their finished rows on disk while they run. Sampling appends
each completion to `kto-samples.jsonl.partial.jsonl`, and labelling appends each labelled
row to `kto-labelled.jsonl.partial.jsonl`, in the same form as the final files but in
completion order. A partial file is removed when its stage's file is written. After a
stopped or failed stage it remains: the labelled one is a usable labelled dataset for
`dataset filter`, and `--samples-file` labels the samples one in a new run.

A `kto` run leaves out any dataset row whose `label` is null and reports the count at
startup, so a dataset built from rows with mixed verdicts still trains.

**Where the prompt ends.** Suppose the prompt ends halfway through a word.
The tokenizer, given the whole word, may make one token of it. Now slice the
token list at the length of the separately tokenized prompt. Which piece of
that one token did you intend to put in the completion?

For plain-text rows, `kto` tokenizes the prompt and completion separately,
then joins the two lists of tokens. The model starts with exactly the prompt
tokens it will have at inference. The completion keeps its first tokens, even
when the prompt ends inside a word or in a space. TRL 1.13's joint tokenization
can lose them. You may still see its warning “Mismatch between tokenized prompt
and the start of tokenized prompt+completion” in the log. `trlx` replaces the
tokens afterwards.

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

For [replay](#preserving-behavior-replay), collect examples of the behavior you
want to preserve *before* altering the model. Use `replay-build` on representative
prompts to make `replay.jsonl`. Then give the trainer both datasets:

```sh
trlx sft --model MODEL --dataset DATA \
  --replay-dataset replay.jsonl --replay-fraction 0.2 --replay-kl-coef 0
```

The fraction is a share of the **finished mixture**. To make replay a fifth of
a mixture containing 80 primary rows, you want 20 replay rows, not 16. Specify
a fraction strictly between 0 and 1. Rounding and a minimum of one replay row
can appreciably alter the proportions of a very small batch of material.

Replay must match training columns and never enters evaluation. `--no-replay` disables
configured replay for one run. Persist these values in `[methods.sft.replay]` as
`dataset`, `fraction`, and `kl_coef`.

A positive `kl_coef` additionally penalizes drift from the original model. It requires
omitting `loss_type` and disabling `use_liger_kernel`, `packing`, and `padding_free`.
Add `replay_kl` to `[methods.sft.ranges]` to display that metric.

## Interactive dataset authoring

One convenient way of obtaining a good answer is to put the same question to
several models and reserve the right to edit the winner. From the repository
root, start the FastAPI interface:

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

Select reasoning, answer, or both on a card and click **Add to dataset**.
You can add as many candidates as you like. The user turn always goes in;
the system prompt never does. Omit reasoning and there's no reasoning field.
Omit the answer and there's an assistant message with empty content.

The instant of record is **Add to dataset**, not **Generate** or **Save dataset**.
Edit the question after generation but before adding, and you've changed the
question to which the answer will be attached. Edit it after adding, and the
pending example is unaffected.

**The browser stores the pending collection, prompts, edited responses, endpoint
settings, and API keys in localStorage for this origin.** The file, on the other
hand, is on the server. **Save dataset** appends unique examples to the selected
`.jsonl` path. Relative paths start at the server's working directory. The parent
must exist. Publication is staged and preserves existing contents. Exact duplicates
must agree even as to the presence and text of the reasoning.

Success clears the submitted examples. Failure leaves them for another try.
Use one UI process per destination and keep other applications from writing
to it concurrently.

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

You may wonder how long `web_search` took. We didn't call it. We supplied the
results in `search-results.txt` and asked the builder to represent them as the
return from a tool of that name.

Where you get the material and how you represent its arrival in the conversation
are independent. Read from a local file or stdin and supply the tool name and
arguments of your choice. The builder creates messages. It doesn't fetch URLs,
run commands, query services, or generate answers. Changes use staged replacement.
Make them one at a time for any one Context file. For insertion, replacement,
range editing, raw messages, validation, and formatting see
[SPEC-context-packages.md](SPEC-context-packages.md).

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

A good editor can improve a model's prose until scarcely a word of the model's
remains. If the object of the exercise was to obtain supervised examples in the
model's own voice, this constitutes a rather expensive way of obtaining examples
in the editor's.

Here each row consists of a self-contained user prompt and the target model's
own reasoning and answer, repaired only where defective. To start a session,
explicitly ask the agent to follow [DATASET-AUTHORING.md](DATASET-AUTHORING.md).
The agent reads back the settings in `dataset-authoring.toml` for confirmation:
endpoint, model, destination, full-sequence token limit, and tokenizer and
scoring probes. It asks for the topic, batch size, likelihood acceptance policy,
whether to use Context-assisted generation, and how to dispatch the reviewer.

Approving the scenario list authorizes generation and editing of the batch.
**Each finished row is shown to you and requires your approval before saving.**

### How a row is made

1. **Generate.** The agent sends the prompt, and optionally a Context, through
   `dataset generate` and keeps the untouched response.
2. **Edit under contract.** Only defects are repaired: false claims, grammar,
   contradictions, drafting residue, and references to material that will not be
   in the saved row. Edits are exact literal replacements applied once to the
   untouched text; sound reasoning is preserved verbatim.
3. **Validate.** Render the whole example with the training tokenizer and template
   and count it against the limit. Measure mean log-probability over reasoning
   and answer spans before and after editing. Changing the reasoning changes
   the conditions under which the answer is scored, even if you leave every
   word of the answer alone. A further comparison holds the context fixed to
   isolate changes in the wording of the answer. The candidate must stay within
   the agreed threshold.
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

There's no great trick to getting a model to give the date of a treaty if you
put the date in the question. The difficulty comes when you remove it again.

The agent prepares a research conversation in the exact messages format accepted
by `generate --context-file`. User questions supply a reason to look things up.
Simulated tool calls return verified passages. Assistant turns work through
their significance. The target model has this conversation before it when it
answers. **The conversation itself is left out of the saved row.** The reasoning
has to demonstrate understanding and the prompt has to stand on its own.

Before generation there are three checks:

1. **Provenance.** The call in the conversation may be fabricated. The evidence
   may not. Every result must come from a retrieval or execution that actually
   took place, and its location must be recorded.
2. **Sufficiency.** Print the case for proceeding, the case against, and a
   ruling of `READY` or `NOT READY`.
3. **Room.** Render the Context and prompt and allow for generation. The sum
   must fit the model's context window.

Keep a reusable Context in `contexts/NAME.json` with its description in
`contexts/NAME.txt`. The same research can serve several scenarios on the topic.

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

`ENDPOINT` is the base URL of an OpenAI-compatible API, including `/v1` where
required. `MODEL` is the name under which the server offers the model.

**Give `--api-key API_KEY` the name of an environment variable, never the secret
itself.** The corresponding reward-factory setting is `api_key = "API_KEY"`.
For an unauthenticated server omit the option. CLI commands other than `dataset ui`
read optional `KEY=value` entries from `.env` in the working directory. An exported
value takes precedence.

```sh
dataset chat source.txt --out chat.jsonl \
  --questions-endpoint ENDPOINT --questions-model MODEL \
  --n 3 --max-tokens 1024 --concurrency 4 --timeout 120 --retries 2 \
  --api-key API_KEY
```

`dataset chat` cuts the text into chunks, has questions made up about each chunk,
and supplies the source with each question when it asks for the answer. In this
command `--max-tokens` governs the size of the *input chunks*. The server governs
the length of the answers. To employ a different model for answering, supply
both `--answers-endpoint` and `--answers-model`.

Before paying for the answers, the command removes duplicate questions across
the entire run. It strips list markers and surrounding whitespace, keeps the
first occurrence, and reports each removal. Case, internal whitespace, and
punctuation still count. A second question mark makes it a different question
for these purposes.

The two prompt paths are relative to the working directory:

- `--questions-prompt FILE` defaults to `./prompts/chat-questions.prompt` and
  requires `{chunk}` and `{n}`.
- `--answers-prompt FILE` defaults to `./prompts/chat-answers.prompt` and requires
  `{chunk}` and `{question}`.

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

**Preparing a CPT evaluation dataset.** If you'd like to give several runs
the same examination, make the summaries once and keep them:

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

**Asking for a second opinion.** You can have a saved dataset judged again
without sampling another word. Here we take the desirable KTO rows, obtain
eight verdicts on each under a stricter rubric, and keep only the unanimous
approvals:

```sh
dataset filter kto-labelled.jsonl --where 'label == True' --out candidates.jsonl
dataset judge candidates.jsonl --out judged.jsonl --name strict \
  --prompt strict.prompt --endpoint ENDPOINT --n 8 --max-tokens 2048
dataset filter judged.jsonl --where 'strict_yes == 1' --out best.jsonl
```

`judge` inserts the text of `--column` (default `completion`) at `{text}` in
the prompt file and asks the endpoint `--n` times. `--model` is optional.
Every original column survives. `--name` sets the prefix for five new columns.
With `--name strict` they are:

- `strict`: Yes, No, or Split if the verdicts differ;
- `strict_yes`: the share voting Yes, from 0 to 1;
- `strict_votes`, `strict_reply`, and `strict_reasoning`: lists in request order.

The second examiner isn't allowed to alter the first examiner's marks.
Selecting the rows is a separate `filter` operation.

As the verdicts come in, stderr gives a running account, for example
`judged 480 of 2,069 rows: 171 all Yes (35.6%), 96 all No, 213 split; Yes verdicts 61.2%`.
The two percentages answer different questions. The first counts rows with
unanimous approval. The second counts individual Yes votes.

Each finished row goes straight into `judged.jsonl.partial.jsonl`. If the
proportions are plainly wrong you can stop now and inspect the evidence already
paid for. Once the complete output is written the partial file is removed.

**Requests, retries, and waits.**

`dataset chat`, `dataset eval-build`, and `dataset judge` share optional request settings:
`--concurrency` defaults to 4 (positive integer), `--timeout` to 120 seconds (finite and
positive), and `--retries` to 2 (nonnegative integer). All three accept `--api-key ENVVAR`.
Retries apply per request to transport failures, retryable HTTP statuses, and malformed
response encoding, JSON, or message fields. Successful requests remain in memory and
are not repeated. Retry notices name the failed request, cause, attempt, and backoff.
A request that exhausts the retry budget is dropped: the command continues, leaves that
item out of its output, and reports it. Results are not saved for a later run.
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

A prompt is as much a part of the specification of an experiment as a learning
rate. An alteration of three words in the instructions to the judge can effect
a most gratifying improvement in the ratings without the slightest alteration
in the model.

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

Substitution takes one pass. If you're teaching a model how to write prompt
templates and your source happens to contain `{question}`, it stays `{question}`.
Inserted text is never interpreted as a template.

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

[SPEC.md](SPEC.md) describes the behavior; [PLAN.md](PLAN.md#second-pass-review-of-phases-4-and-5)
tracks known issues, including reward scoring, distillation memory estimates, and display limitations.
