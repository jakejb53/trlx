"""Generated KTO data (SPEC 2.12): sample completions, label them, split them.

`trlx kto` with a [sampling] block has no dataset to read. This module builds
one inside the run directory, in stages that each publish a file when they
finish:

  kto-samples.jsonl    up to n completions per prompt from the /completions endpoint, as received
  kto-labelled.jsonl   the samples, cut to the minimum length, plus label, the rules that fired, the judge
                       verdict, reply, and reasoning
  kto-labelled.txt     the same rows rendered prompt beside completion, appended as each label is decided
  kto-train.jsonl      prompt/completion/label/ended rows for training
  kto-eval.jsonl       the same for evaluation; no prompt is on both sides

A completion is desirable only when no [rewards] rule scores it below zero and,
when the judge is on ([sampling].judge), the judge answers Yes. Rule-flagged and
blank completions are never judged. With the judge off, a non-blank completion
that no rule flags is desirable.

Every non-blank completion reaches the minimum length before it is kept and is
then cut back to it, so the gates and the trainer see rows of about equal
length and the label cannot follow length. A completion the endpoint client
dropped after its retries is absent from every file.

With [sampling].chat the samples come from /chat/completions instead: each
prompt is one user message, and a row also holds the reply's reasoning. Such a
reply is kept as received, with no minimum and no cut, and the training and
evaluation files hold conversational rows, which the trainer tokenizes through
the chat template. Both gates still read the answer text alone.

train.py owns the ordering around this (validation before, review after); the
functions here read no run config and never start training.
"""

import copy
import dataclasses
import inspect
import json
import math
import pathlib
import random
from fractions import Fraction

from dataset import prompts as prompt_files
# Chat sampling and its row form are defined once, with `dataset responses`.
from dataset import responses
from dataset.cpt import estimate_tokens
# The cut is defined once, with `dataset continuations` (dataset/cut.py), so sampled
# and human completions end by the same rule.
from dataset.cut import cut_completion
from dataset.endpoint import Endpoint
from dataset.io import DatasetError, write_rows
# How a judge reply is read is defined once, with `dataset judge` (dataset/judge.py).
from dataset.judge import accept as _accept, verdict
from dataset.progress import stage
from trlx import TrlxError, completions, config as config_mod, data_load

SAMPLES = "kto-samples.jsonl"
LABELLED = "kto-labelled.jsonl"
RENDERED = "kto-labelled.txt"
TRAIN = "kto-train.jsonl"
EVAL = "kto-eval.jsonl"
# The command that trains on the generated files again (train._resume_command).
RESUME = "resume-run.txt"
# Added to a stage file's name for its partial file, as `dataset judge` names its own.
PARTIAL_SUFFIX = ".partial.jsonl"


# Operator [dataset] settings that generation consumes; they describe a split
# trlx performs itself, so they leave the document once the files exist.
@dataclasses.dataclass(frozen=True)
class Plan:
    eval_fraction: float
    shuffle_eval_data: bool


# What a finished build produced, for the review and the weight derivation.
# Counts describe completions unless named otherwise.
@dataclasses.dataclass(frozen=True)
class Summary:
    directory: pathlib.Path
    prompts: int
    completions: int    # accepted samples, blank ones included
    sample_dropped: int  # sampling requests the client dropped after their retries
    unsampled: int      # prompts left with no completion at all
    cut_sentence: int   # completions cut at a sentence end
    cut_word: int       # completions cut at a word boundary: no sentence end near the limit
    blank: int
    rule_flagged: int
    rule_counts: dict   # rule spec -> completions it flagged
    judge_on: bool      # False when [sampling].judge is off: no completion was judged
    judged: int
    judged_no: int
    judge_dropped: int  # judge requests dropped after retries; those completions have no label
    train: dict       # {"prompts", "desirable", "undesirable"}
    eval: dict
    judge_votes: int = 1  # judge requests per completion ([judge].n)
    judge_split: int = 0  # completions whose verdicts differed; they have no label and are in neither split
    chat: bool = False    # [sampling].chat: chat replies, never cut; cut_sentence and cut_word are 0
    unfinished: int = 0   # chat replies stopped inside their answer; trained without the end of the turn

    # The file a later run names with --dataset-train.
    @property
    def train_path(self):
        return self.directory / TRAIN

    # The file a later run names with --dataset-eval.
    @property
    def eval_path(self):
        return self.directory / EVAL


# True when this run must generate its dataset: [sampling] is present and the
# run is not a resume. A resumed run's snapshot keeps [sampling] as a record
# beside the files it produced, and nothing regenerates from it.
def requested(document):
    return "sampling" in document and document.get("resume_from_checkpoint") in (None, "None", "")


# Rules that hold only for operator input, before any data exists: no dataset
# source may be named beside [sampling], and the evaluation share is required.
def plan(document, path):
    dataset = document.get("dataset")
    if not isinstance(dataset, dict):
        raise TrlxError(f"{path}: generated data requires --eval-fraction FRACTION (0 < FRACTION < 1), "
                        "or eval_fraction under [dataset]")
    sources = [key for key in config_mod.DATASET_SOURCE_KEYS if key in dataset]
    if sources:
        flags = ", ".join("--" + key.replace("_", "-") for key in sources)
        raise TrlxError(f"{path}: [sampling] generates the dataset and cannot be combined with [dataset] "
                        f"{', '.join(sources)} ({flags}). Remove those sources to generate data from --prompt-file, "
                        "or remove [sampling], [judge], and [rewards] to train on the named files.")
    fraction = dataset.get("eval_fraction")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise TrlxError(f"{path}: generated data requires --eval-fraction / [dataset].eval_fraction strictly between "
                        f"0 and 1, got {fraction!r}; it is the share of prompts held out for evaluation.")
    shuffle = dataset.get("shuffle_eval_data", False)
    if not isinstance(shuffle, bool):
        raise TrlxError(f"{path}: [dataset].shuffle_eval_data must be bool, got {type(shuffle).__name__}")
    return Plan(float(fraction), shuffle)


# A copy of `document` whose [dataset] names already-separated files. Used twice:
# with the planned file names to validate every setting before the first request,
# then with the real paths once the files exist. That second form is the snapshot,
# so workers and resume read the files and nothing regenerates.
def training_document(document, train_path, eval_path):
    result = copy.deepcopy(document)
    dataset = result["dataset"]
    for consumed in ("dataset", "eval_fraction", "shuffle_eval_data"):
        dataset.pop(consumed, None)
    dataset.update(split=False, dataset_train=str(train_path), dataset_eval=str(eval_path))
    return result


# KTO wants the two classes to contribute about equally (TRL warns outside a
# 1 to 1.33 weighted ratio). Raise the minority class's weight to the count
# ratio and leave the other at 1.0. Both counts must be positive.
def derive_weights(desirable, undesirable):
    if desirable < undesirable:
        return undesirable / desirable, 1.0
    if undesirable < desirable:
        return 1.0, desirable / undesirable
    return 1.0, 1.0


# Sets the derived weights on the training document unless the operator set
# either one, and returns them (None when the operator's values stand). The
# values land in the snapshot, so the run records the weights it used.
def apply_weights(document, summary):
    if "desirable_weight" in document or "undesirable_weight" in document:
        return None
    weights = derive_weights(summary.train["desirable"], summary.train["undesirable"])
    document["desirable_weight"], document["undesirable_weight"] = weights
    return weights


# The prompt strings of the [sampling].prompts dataset, in order. A row without
# a nonempty string `prompt` is an error naming the row, never skipped. The
# caller loads them before it allocates the run directory and passes them to build.
def load_prompts(ref, progress):
    dataset = data_load.load_ref(ref, progress=progress)
    if "prompt" not in dataset.column_names:
        raise TrlxError(f"{ref.source}: --prompt-file needs a 'prompt' column; columns: "
                        f"{', '.join(dataset.column_names)}")
    prompts = list(dataset["prompt"])
    for number, prompt in enumerate(prompts, 1):
        if not isinstance(prompt, str) or not prompt:
            raise TrlxError(f"{ref.source}: row {number}: 'prompt' must be a nonempty string; "
                            "generated data sends each prompt as raw text")
    return prompts


# The rows of a [sampling].samples dataset (--samples-file), in order, each
# reduced to the columns of kto-samples.jsonl; other columns are not read. A
# kto-samples.jsonl or its partial file from an earlier run has this form.
# Sampling accepts a non-blank completion only when it reaches `min_tokens`, so
# that every row is cut to one length window. A shorter one here would differ
# from the other rows in length, and is an error and never skipped.
# With `chat` the rows are saved chat replies (the output of `dataset responses`):
# each also needs a string `reasoning`, `min_tokens` is None, and no length is checked.
def load_samples(ref, min_tokens, progress, chat=False):
    dataset = data_load.load_ref(ref, progress=progress)
    needed = ("prompt", "completion", "reasoning", "finish_reason") if chat else ("prompt", "completion",
                                                                                 "finish_reason")
    missing = [name for name in needed if name not in dataset.column_names]
    if missing:
        raise TrlxError(f"{ref.source}: --samples-file needs the columns of kto-samples.jsonl"
                        f"{' for chat replies (' + ', '.join(needed) + ')' if chat else ''}; missing: "
                        f"{', '.join(missing)}; columns: {', '.join(dataset.column_names)}")
    reasonings = dataset["reasoning"] if chat else [None] * dataset.num_rows
    rows, short = [], []
    with stage(progress, f"checking samples from {ref.source}", total=dataset.num_rows, unit="rows") as activity:
        for number, (prompt, completion, finish_reason, reasoning) in enumerate(
                zip(dataset["prompt"], dataset["completion"], dataset["finish_reason"], reasonings), 1):
            if not isinstance(prompt, str) or not prompt:
                raise TrlxError(f"{ref.source}: row {number}: 'prompt' must be a nonempty string")
            if not isinstance(completion, str):
                raise TrlxError(f"{ref.source}: row {number}: 'completion' must be a string, got "
                                f"{type(completion).__name__}")
            if finish_reason is not None and not isinstance(finish_reason, str):
                raise TrlxError(f"{ref.source}: row {number}: 'finish_reason' must be a string or null, got "
                                f"{type(finish_reason).__name__}")
            if chat:
                if not isinstance(reasoning, str):
                    raise TrlxError(f"{ref.source}: row {number}: 'reasoning' must be a string, got "
                                    f"{type(reasoning).__name__}; a reply without reasoning has the empty string")
                # Sampling rejects a reply with a blank answer, so a saved one is refused too (SPEC 2.12).
                if not completion.strip():
                    raise TrlxError(f"{ref.source}: row {number}: 'completion' is blank; a chat reply without an "
                                    "answer is not a sample. Remove such rows, for example with dataset filter")
                rows.append({"prompt": prompt, "completion": completion, "reasoning": reasoning,
                             "finish_reason": finish_reason})
                activity.advance()
                continue
            if completion.strip() and estimate_tokens(completion) < min_tokens:
                short.append((number, estimate_tokens(completion)))
            rows.append({"prompt": prompt, "completion": completion, "finish_reason": finish_reason})
            activity.advance()
    if short:
        number, tokens = short[0]
        raise TrlxError(f"{ref.source}: {len(short)} of {len(rows)} completions are below --sample-min-tokens "
                        f"{min_tokens}, the first in row {number} with {tokens} estimated tokens. Every completion "
                        "is cut to that length, so a shorter one would stand out by its length. Lower "
                        "--sample-min-tokens to the value the samples were made with, or remove those rows.")
    if not rows:
        raise TrlxError(f"{ref.source}: --samples-file holds no rows")
    return rows


# What a generated-data run starts from, read before the run directory exists so
# a bad file leaves none: (prompts, samples). With a samples file, `samples` is
# load_samples' result and `prompts` its prompts in first-occurrence order;
# otherwise `samples` is None and `prompts` is load_prompts' result.
def load_source(spec, progress):
    if spec.samples is None:
        return load_prompts(spec.prompts, progress), None
    samples = load_samples(spec.samples, spec.min_tokens, progress, spec.chat)
    return list(dict.fromkeys(row["prompt"] for row in samples)), samples


# The (prompt number, sample number) of each saved sample, for display: prompts
# numbered by first occurrence, a prompt's samples in file order.
def _places(samples):
    numbers, counts, places = {}, {}, []
    for row in samples:
        number = numbers.setdefault(row["prompt"], len(numbers) + 1)
        counts[number] = counts.get(number, 0) + 1
        places.append((number, counts[number]))
    return places


# Stage 1: up to `n` completions per prompt, one row per completion in prompt
# order. Each completion is its own request, so the client's retry count applies
# to one completion: a failed request and a completion that stops before the
# minimum use the same attempts, and exhausting them drops that completion alone.
# A blank completion is accepted as it is, because it is kept as an undesirable
# example. Returns (rows, places, dropped): `places` holds each row's
# (prompt number, sample number) for display, `dropped` counts lost requests.
# `partial`, when given, receives each row as its completion arrives.
# With spec.chat each request is one chat completion with the prompt as its only
# user message. A reply with a blank answer is rejected and retried like a failed
# request (responses.sample); every other reply is accepted, and a row also holds
# the reply's reasoning (the row form of `dataset responses`).
def _sample(spec, prompts, progress, partial=None):
    requests = [(number, sample, prompt) for number, prompt in enumerate(prompts, 1)
                for sample in range(1, spec.n + 1)]
    if spec.chat:
        # kto-samples.jsonl is the record of every reply, so the client keeps no per-response files.
        endpoint = Endpoint(spec.sampler.url, spec.sampler.model, None, spec.sampler.timeout, spec.sampler.retries,
                            save_responses=False)
        received = responses.sample([prompt for _, _, prompt in requests], endpoint,
                                    max_tokens=spec.sampler.max_tokens, concurrency=spec.sampler.concurrency,
                                    # The Context goes before the prompt in each request and into no row or file.
                                    context=spec.context or (), sampling=spec.sampling or None, progress=progress,
                                    on_row=None if partial is None else partial.append,
                                    label="sampling chat replies")
        kept = [(number, sample, row) for (number, sample, _), row in zip(requests, received) if row is not None]
        return ([row for _, _, row in kept], [(number, sample) for number, sample, _ in kept],
                len(requests) - len(kept))
    # kto-samples.jsonl is the record of every reply, so the client keeps no per-response files.
    endpoint = Endpoint(spec.sampler.url, spec.sampler.model, None, spec.sampler.timeout, spec.sampler.retries,
                        route="completions", save_responses=False)

    # Reply check for the shared client; `samples` is the one-element reply.
    def accept(samples):
        text = samples[0].text
        if not text.strip() or estimate_tokens(text) >= spec.min_tokens:
            return None
        return (f"completion stopped at {estimate_tokens(text)} estimated tokens, below "
                f"--sample-min-tokens {spec.min_tokens}")

    # One row of kto-samples.jsonl.
    def row(prompt, samples):
        return {"prompt": prompt, "completion": samples[0].text, "finish_reason": samples[0].finish_reason}

    on_complete = None
    if partial is not None:
        def on_complete(position, samples):
            partial.append(row(requests[position][2], samples))

    replies = endpoint.sample_many([prompt for _, _, prompt in requests], spec.sampler.concurrency, 1,
                                   spec.sampler.max_tokens, sampling=spec.sampling or None, progress=progress,
                                   label="sampling completions", accept=accept, on_complete=on_complete)
    rows, places = [], []
    for (number, sample, prompt), samples in zip(requests, replies):
        if samples is None:
            continue
        rows.append(row(prompt, samples))
        places.append((number, sample))
    return rows, places, len(requests) - len(rows)


# Resolves the rule gate's entries to callables before any request is sent, so
# an unknown name or bad arguments cost no sampling. `resolver` is
# trlx.rewards.resolve, passed in so this module stays importable without the
# reward built-ins' dependencies. A reward-model path resolves to a string,
# which the gate cannot call.
def resolve_rules(rules, resolver, progress=None):
    functions = resolver(rules, progress=progress)
    for entry, function in zip(rules, functions):
        if not callable(function):
            raise TrlxError(f"[rewards] '{entry.spec}' resolves to a reward-model path, which the rule gate cannot "
                            "call; give a function (a built-in, a trl.rewards name, module:function, or "
                            "path.py:function)")
    return functions


# True when `function` can be called with log_extra=: it names the parameter or
# takes **kwargs. A callable whose signature cannot be read is not given it.
def _takes_log_extra(function):
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "log_extra" or p.kind is p.VAR_KEYWORD for p in parameters)


# Stage 2a: for each row, the specs of the rules scoring its completion below
# zero. `functions` is resolve_rules' result, one callable per rule. A rule sees
# all prompts and completions in one call, as a reward function does in
# training; None (unscored) and non-negative scores pass. `spans`, when given,
# is one list per row and receives the character ranges the rules report through
# log_extra("<name>.spans", ranges), as the grpo display does (SPEC 2.4). Only a
# rule whose signature takes log_extra is given it; other log_extra columns are unused.
def fired_rules(rules, functions, rows, spans=None):
    prompts = [row["prompt"] for row in rows]
    texts = [row["completion"] for row in rows]
    fired = [[] for _ in rows]

    # The log_extra a rule calls: keeps span columns, one list of ranges per completion.
    def collect(name, values):
        if spans is not None and name.endswith(completions.SPAN_SUFFIX):
            for row_spans, ranges in zip(spans, values):
                row_spans.extend(ranges)

    for entry, function in zip(rules, functions):
        extra = {"log_extra": collect} if _takes_log_extra(function) else {}
        try:
            scores = list(function(prompts=prompts, completions=texts, **extra))
        except TrlxError:
            raise
        except Exception as error:  # noqa: BLE001 - operator code; report, do not trace
            raise TrlxError(f"[rewards] '{entry.spec}' failed on the sampled completions: "
                            f"{type(error).__name__}: {error}") from error
        if len(scores) != len(rows):
            raise TrlxError(f"[rewards] '{entry.spec}' returned {len(scores)} scores for {len(rows)} completions; "
                            "a rule returns one score per completion")
        for index, score in enumerate(scores):
            if score is None:
                continue
            # A reward may return numpy or tensor scalars, as it can under grpo. A bool stays
            # refused: neither value is below zero, so a true/false rule could never fire.
            try:
                value = math.nan if isinstance(score, bool) else float(score)
            except (TypeError, ValueError, RuntimeError):
                value = math.nan
            if math.isnan(value):
                raise TrlxError(f"[rewards] '{entry.spec}' returned {score!r} for completion {index + 1}; "
                                "a rule returns a number or None per completion")
            if value < 0:
                fired[index].append(entry.spec)
    return fired


# The rows the judge decides: rule-clean and non-blank, as row indices in order.
def _judge_indices(rows, fired):
    return [index for index, row in enumerate(rows) if not fired[index] and row["completion"].strip()]


# Stage 2b: spec.judge_n judge requests per rule-clean, non-blank completion,
# each with the same prompt. Returns ({row index: [Reply, ...]}, dropped row
# indices); a row's replies are in request order and number spec.judge_n. Every
# returned reply holds a verdict, because _accept rejected those without one. A
# dropped row is one with a request the client gave up on (SPEC 2.10): it lacks
# a verdict, so it must leave the data rather than be read as "not judged",
# which means undesirable, or be labelled from fewer verdicts than were asked for.
# `on_reply(row index, [Reply, ...])` runs once per row, when its last reply arrives.
def _judge(spec, rows, fired, progress, on_reply=None):
    indices = _judge_indices(rows, fired)
    if not indices:
        return {}, set()
    # kto-labelled.jsonl keeps each reply in judge_reply, so the client keeps no per-response files.
    endpoint = Endpoint(spec.judge.url, spec.judge.model, None, spec.judge.timeout, spec.judge.retries,
                        save_responses=False)
    # One entry per request: the row it judges. A row's requests are adjacent.
    owners = [index for index in indices for _ in range(spec.judge_n)]
    messages = [[{"role": "user", "content": prompt_files.fill(spec.judge_prompt, text=rows[index]["completion"])}]
                for index in owners]
    on_complete = None
    if on_reply is not None:
        # The client numbers requests by position in `messages` and calls back serially.
        # Replies arrive in any order, so they are kept by position until the row is complete.
        arrived = {index: {} for index in indices}

        def on_complete(position, reply):
            votes = arrived[owners[position]]
            votes[position] = reply
            if len(votes) == spec.judge_n:
                on_reply(owners[position], [votes[key] for key in sorted(votes)])

    replies = endpoint.complete_many_full(messages, spec.judge.concurrency, spec.judge.max_tokens, progress=progress,
                                          label="judging completions", accept=_accept, on_complete=on_complete)
    judged = {}
    for number, index in enumerate(indices):
        votes = replies[number * spec.judge_n:(number + 1) * spec.judge_n]
        if all(reply is not None for reply in votes):
            judged[index] = votes
    return judged, set(indices) - set(judged)


# The label rule: desirable only when no rule fired and the judge answered Yes.
# A blank or rule-flagged completion was not judged and is undesirable. With the
# judge off (`judge_on` false) no row has a reply, and a non-blank completion
# that no rule flagged is desirable.
# `fired` is the row's fired rule specs and `replies` its judge Replies in
# request order, None when not judged. `votes` is the number of judge requests
# per completion (spec.judge_n). The verdicts must agree: `judge` holds the
# agreed verdict, or "Split" when they differ, and a split row has the label
# None, because the judge did not decide it; the caller keeps such a row out of
# training and evaluation.
# With one vote the row keeps the judge's whole reply in `judge_reply` and the
# endpoint's reasoning field in `judge_reasoning` (both None when not judged;
# reasoning "" when the endpoint returned none), so a doubtful verdict can be
# checked against what the judge actually wrote. With more votes both are lists
# in request order, `judge_votes` lists the verdicts, and `judge_yes` is the
# share of Yes verdicts, 0 to 1 (all None when not judged).
def label_row(row, fired, replies, judge_on=True, votes=1):
    answers = None if replies is None else [verdict(reply.content) for reply in replies]
    answer = None if answers is None else answers[0] if len(set(answers)) == 1 else "Split"
    if not judge_on:
        label = not fired and bool(row["completion"].strip())
    else:
        label = None if answer == "Split" else answer == "Yes"
    labelled = {**row, "label": label, "rules": fired, "judge": answer}
    if votes == 1:
        reply = None if replies is None else replies[0]
        return {**labelled, "judge_reply": None if reply is None else reply.content,
                "judge_reasoning": None if reply is None else reply.reasoning}
    return {**labelled,
            "judge_votes": answers,
            "judge_yes": None if answers is None else round(answers.count("Yes") / len(answers), 3),
            "judge_reply": None if replies is None else [reply.content for reply in replies],
            "judge_reasoning": None if replies is None else [reply.reasoning for reply in replies]}


# label_row over every row except those in `omit`. `replies` and `omit` are
# _judge's results: an omitted row was sent to the judge and lacks a verdict.
def label_rows(rows, fired, replies, omit=(), judge_on=True, votes=1):
    return [label_row(row, fired[index], replies.get(index), judge_on, votes) for index, row in enumerate(rows)
            if index not in omit]


# How many of `count` distinct prompts evaluate: ceil(count * eval_fraction).
# Both sides need a prompt, and the fraction is never adjusted. The caller checks
# this before the first request, and split_by_prompt uses the same number.
def held_out(count, eval_fraction):
    # Decimal spelling avoids binary noise such as 100 * 0.07 rounding up to 8 (as data_load).
    held = math.ceil(count * Fraction(str(eval_fraction)))
    if held < 1 or held >= count:
        raise TrlxError(f"--eval-fraction {eval_fraction} leaves {count - held} training prompts and {held} "
                        f"evaluation prompts of {count}; both sides need at least one prompt")
    return held


# Stage 3: split by prompt, then shuffle each side. Equal prompt strings are
# one prompt, so every completion of a prompt lands on one side. The final
# ceil(prompts * eval_fraction) prompts evaluate, or a random set of that size
# under `shuffle`. Rows are shuffled afterwards because KTO pairs each row with
# its neighbour in file order for the KL term, and siblings of one prompt would
# otherwise be each other's "mismatched" pair. Returns (train, eval) rows.
# A chat row keeps its `reasoning`; prompt and completion stay strings here, and
# build turns them into message lists when it writes the files.
def split_by_prompt(rows, eval_fraction, shuffle, seed):
    order = list(dict.fromkeys(row["prompt"] for row in rows))
    held = held_out(len(order), eval_fraction)
    if shuffle:
        chosen = set(random.Random(seed).sample(range(len(order)), held))
        eval_prompts = {prompt for index, prompt in enumerate(order) if index in chosen}
    else:
        eval_prompts = set(order[-held:])
    sides = ([], [])
    for row in rows:
        sides[row["prompt"] in eval_prompts].append(
            {"prompt": row["prompt"], "completion": row["completion"], "label": row["label"],
             "ended": row["ended"], **({"reasoning": row["reasoning"]} if "reasoning" in row else {})})
    for side in sides:
        random.Random(seed).shuffle(side)
    return sides


# One split row of chat-sampled data in the form the trainer reads as a
# conversation: the prompt as one user message and the answer as one assistant
# message. `reasoning` stays a separate column; --include-reasoning maps it into
# the assistant message at data preparation, for the model in use (SPEC 2.2).
def _conversational(row):
    return {**row, "prompt": [{"role": "user", "content": row["prompt"]}],
            "completion": [{"role": "assistant", "content": row["completion"]}]}


# Prompt and label counts of one side.
def _counts(rows):
    desirable = sum(row["label"] for row in rows)
    return {"prompts": len({row["prompt"] for row in rows}), "desirable": desirable,
            "undesirable": len(rows) - desirable}


# Opens kto-labelled.txt for the labelling stage; the run directory is new, so nothing is replaced.
def _open_rendered(path):
    try:
        return open(path, "w", encoding="utf-8")
    except OSError as error:
        raise TrlxError(f"{path}: cannot create the labelled-completions file: {error}") from error


# A stage's partial file: every finished row is appended and flushed at once,
# unstaged and in completion order, so the work of a stage that is stopped or
# fails stays on disk. The stage's own file is published only when the stage
# completes; `discard` then removes the partial file, and nothing else does.
class _Partial:
    def __init__(self, final):
        self.path = final.with_name(final.name + PARTIAL_SUFFIX)
        try:
            self._file = open(self.path, "w", encoding="utf-8")
        except OSError as error:
            raise TrlxError(f"{self.path}: cannot create the file for finished rows: {error}") from error

    # Called from the endpoint client's collecting thread, serially.
    def append(self, row):
        try:
            self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._file.flush()
        except OSError as error:
            raise TrlxError(f"{self.path}: cannot write a finished row: {error}") from error

    def close(self):
        self._file.close()

    def discard(self):
        self.close()
        try:
            self.path.unlink()
        except OSError as error:
            raise TrlxError(f"{self.path}: cannot remove the partial file after its stage completed: {error}") from error


# Publishes one stage's rows; the run directory is new, so nothing is replaced.
def _write(path, rows, no_staging, progress):
    try:
        write_rows(path, rows, no_staging=no_staging, progress=progress)
    except DatasetError as error:
        raise TrlxError(str(error)) from error


# Runs every stage into `directory` and returns the Summary. `spec` is the
# config.GenerationSpec, `plan` the Plan, `seed` the split seed. `functions`
# is resolve_rules' result for spec.rules; the caller resolves before it
# allocates the run directory, so a bad rule stops the job before any request.
# `prompts` and `samples` are load_source's result, loaded then for the same reason.
# With `samples` (--samples-file) the sampling stage sends no request: the rows read
# become this run's kto-samples.jsonl, and every later stage is unchanged.
# A failed stage leaves the files of the stages before it, and its own partial
# file (_Partial) with the rows it finished.
# `before_judge(completions, to judge)`, when given, runs once after the rule gate
# and before the first judge request, and only when a completion remains to judge
# (the --judge-pause prompt; this module does no terminal I/O itself). A false
# result cancels: build returns None, with the samples file and the rule-gate
# decisions (rendered, and as rows in the labelled partial file) as the only outputs.
def build(spec, plan, directory, seed, functions, prompts, *, samples=None, no_staging=False, progress=None,
          before_judge=None):
    directory = pathlib.Path(directory)
    sampled = None
    if samples is not None:
        places, sample_dropped = _places(samples), 0
    else:
        with stage(progress, "preparing the samples file", visible=True) as activity:
            sampled = _Partial(directory / SAMPLES)
            activity.note(f"each completion is written to {sampled.path} as it arrives")
        try:
            samples, places, sample_dropped = _sample(spec, prompts, progress, sampled)
        except DatasetError as error:
            # No stage is complete; the partial file holds what arrived.
            raise TrlxError(f"{error}; the completions received remain in {sampled.path}") from error
        finally:
            sampled.close()
    # The client drops single requests and continues (SPEC 2.10); with nothing left
    # there is no data to build, and the later stages would fail for unrelated reasons.
    if not samples:
        raise TrlxError(f"sampling produced no completions: all {sample_dropped} requests to "
                        f"{spec.sampler.url} were dropped after {spec.sampler.retries + 1} attempts each; the "
                        "notices above give each request's last error. Check the endpoint, or raise "
                        "--sample-retries" + ("." if spec.chat else
                                              ", or lower --sample-min-tokens if completions stop before it."))
    # The samples file keeps the text as received; every later file holds the cut text.
    _write(directory / SAMPLES, samples, no_staging, progress)
    if sampled is not None:
        sampled.discard()
    # The cut comes before both gates, so the rules, the judge, and the trainer see
    # the same text, and a defect in the discarded excess cannot decide a label.
    rows, cuts = [], {"whole": 0, "sentence": 0, "word": 0}
    for sample in samples:
        if spec.chat:
            # A chat reply is never cut, so it ended exactly when the endpoint reported a
            # stop. No chat row has a blank answer: sampling rejects one and load_samples refuses it.
            rows.append({**sample, "ended": sample["finish_reason"] == "stop"})
            continue
        text, kind = sample["completion"], "whole"
        if text.strip():
            text, kind = cut_completion(text, spec.min_tokens)
        cuts[kind] += 1
        # `ended` tells the trainer whether an end-of-text token after this text is true
        # (kto_trainer): a blank completion ended at once, a whole one ended when the
        # endpoint reported a stop, and a cut one did not end.
        ended = not text.strip() or (kind == "whole" and sample["finish_reason"] == "stop")
        rows.append({**sample, "completion": text, "ended": ended})
    rendered_path = directory / RENDERED
    spans = [[] for _ in rows]
    judge_on = spec.judge is not None
    decided_rows = _Partial(directory / LABELLED)
    try:
        with stage(progress, "applying rule gate", visible=True) as activity:
            fired = fired_rules(spec.rules, functions, rows, spans)
            activity.note(f"{sum(map(bool, fired))} of {len(rows)} completions flagged by {len(spec.rules)} rules")
            activity.note(f"each completion is written to {rendered_path} and, as a row, to "
                          f"{decided_rows.path} when its label is decided")
        # kto-labelled.txt is appended directly, never staged: it exists to be read
        # while judging runs. The partial file gets the same rows at the same moment in
        # the form of kto-labelled.jsonl, which is published only on completion; after a
        # stopped or failed judge stage these two are the record of the replies received.
        with _open_rendered(rendered_path) as rendered:

            # Appends the block of row `index`; `reply` is its judge Reply, None when not judged.
            def show(index, reply=None):
                # A prompt can hold fewer than spec.n rows, so the numbers come from _sample.
                heading = (f"Completion {index + 1} of {len(rows)} "
                           f"(prompt {places[index][0]}, sample {places[index][1]})")
                labelled_row = label_row(rows[index], fired[index], reply, judge_on, spec.judge_n)
                try:
                    rendered.write(completions.render_labelled(heading, labelled_row, spans[index]))
                    rendered.flush()
                except OSError as error:
                    raise TrlxError(f"{rendered_path}: cannot write labelled completions: {error}") from error
                decided_rows.append(labelled_row)

            # Rule-flagged and blank completions are decided now; the rest when judged,
            # or now as well when the judge is off and the rule gate alone decides.
            for index, row in enumerate(rows):
                if not judge_on or fired[index] or not row["completion"].strip():
                    show(index)
            # No request has gone out since sampling ended, so the operator can swap
            # the served model here. The rule-gate blocks above are already readable.
            if judge_on and before_judge is not None:
                pending = len(_judge_indices(rows, fired))
                if pending and not before_judge(len(rows), pending):
                    return None
            replies, judge_dropped = _judge(spec, rows, fired, progress, show) if judge_on else ({}, set())
    except DatasetError as error:
        raise TrlxError(f"{error}; the sampled completions remain in {directory / SAMPLES} and the rows "
                        f"labelled so far in {decided_rows.path}") from error
    finally:
        decided_rows.close()
    labelled = label_rows(rows, fired, replies, judge_dropped, judge_on, spec.judge_n)
    _write(directory / LABELLED, labelled, no_staging, progress)
    decided_rows.discard()
    # A completion whose verdicts differed has no label: it stays in kto-labelled.jsonl
    # as a record and enters neither split.
    decided = [row for row in labelled if row["label"] is not None]
    train, evaluation = split_by_prompt(decided, plan.eval_fraction, plan.shuffle_eval_data, seed)
    summary = Summary(
        directory=directory,
        prompts=len(set(prompts)),
        completions=len(rows),
        sample_dropped=sample_dropped,
        unsampled=len(set(prompts) - {row["prompt"] for row in rows}),
        cut_sentence=cuts["sentence"],
        cut_word=cuts["word"],
        blank=sum(not row["completion"].strip() for row in rows),
        rule_flagged=sum(map(bool, fired)),
        rule_counts={entry.spec: sum(entry.spec in names for names in fired) for entry in spec.rules},
        judge_on=judge_on,
        judged=len(replies),
        judged_no=sum(row["judge"] == "No" for row in labelled),
        judge_dropped=len(judge_dropped),
        train=_counts(train),
        eval=_counts(evaluation),
        judge_votes=spec.judge_n,
        judge_split=sum(row["judge"] == "Split" for row in labelled),
        chat=spec.chat,
        unfinished=sum(not row["ended"] for row in rows) if spec.chat else 0,
    )
    # KTO cannot train on one class, and no weight can balance an empty one.
    for label in ("desirable", "undesirable"):
        if not summary.train[label]:
            raise TrlxError(f"generated data has no {label} training completions "
                            f"({summary.train['desirable']} desirable, {summary.train['undesirable']} undesirable); "
                            f"inspect {directory / LABELLED} for the rules and verdicts that decided each label")
    # The counts above use the string rows; chat rows become conversations only in the files.
    if spec.chat:
        train, evaluation = [list(map(_conversational, side)) for side in (train, evaluation)]
    _write(directory / TRAIN, train, no_staging, progress)
    _write(directory / EVAL, evaluation, no_staging, progress)
    return summary


# The generated-data section shown above the settings review. `weights` is
# the pair in use, or None when the operator set them. `retained` is given when
# preparation removed training rows and the weights were derived from the label
# counts that remain, {"desirable", "undesirable"}, instead of the file's counts.
def render_summary(summary, weights, retained=None):
    lines = [
        "Generated data:",
        "",
        f"  {summary.completions:,} completions for {summary.prompts:,} prompts; {summary.blank:,} blank; "
        f"{summary.sample_dropped:,} dropped after sampling retries; "
        f"{summary.unsampled:,} prompts without a completion",
        (f"  chat replies, not cut: {summary.unfinished:,} stopped inside the answer and trained without the end "
         "of the turn" if summary.chat else
         f"  cut to the minimum length: {summary.cut_sentence:,} at a sentence end, "
         f"{summary.cut_word:,} at a word boundary"),
        f"  rule gate: {summary.rule_flagged:,} flagged",
    ]
    lines.extend(f"    {count:,}  {spec}" for spec, count in summary.rule_counts.items())
    if summary.judge_on and summary.judge_votes > 1:
        agreed_yes = summary.judged - summary.judged_no - summary.judge_split
        lines.append(f"  judge: {summary.judged:,} judged {summary.judge_votes} times each; {agreed_yes:,} all Yes, "
                     f"{summary.judged_no:,} all No, {summary.judge_split:,} split and left out; "
                     f"{summary.judge_dropped:,} dropped after judge retries and left out")
    elif summary.judge_on:
        lines.append(f"  judge: {summary.judged:,} judged, {summary.judged_no:,} answered No; "
                     f"{summary.judge_dropped:,} dropped after judge retries and left out")
    else:
        lines.append("  judge: off; labels come from the rule gate alone")
    for name, side in (("training", summary.train), ("evaluation", summary.eval)):
        lines.append(f"  {name}: {side['prompts']:,} prompts; {side['desirable']:,} desirable, "
                     f"{side['undesirable']:,} undesirable completions")
    if weights is None:
        lines.append("  class weights: as configured; not derived")
    else:
        basis = ("the training counts" if retained is None else
                 f"the {retained['desirable']:,} desirable and {retained['undesirable']:,} undesirable training "
                 "completions that remain after preparation")
        lines.append(f"  class weights derived from {basis}: --desirable-weight {weights[0]:g} "
                     f"--undesirable-weight {weights[1]:g}")
    lines.extend([f"  labelled rows: {summary.directory / LABELLED}", ""])
    return "\n".join(lines) + "\n"
