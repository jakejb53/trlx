"""Generated KTO data (SPEC 2.12): sample completions, label them, split them.

`trlx kto` with a [sampling] block has no dataset to read. This module builds
one inside the run directory, in stages that each publish a file when they
finish:

  kto-samples.jsonl    n completions per prompt from the /completions endpoint
  kto-labelled.jsonl   the samples plus label, the rules that fired, the judge verdict, reply, and reasoning
  kto-labelled.txt     the same rows rendered prompt beside completion, appended as each label is decided
  kto-train.jsonl      prompt/completion/label rows for training
  kto-eval.jsonl       the same for evaluation; no prompt is on both sides

A completion is desirable only when no [rewards] rule scores it below zero and
the judge answers Yes. Rule-flagged and blank completions are never judged.

train.py owns the ordering around this (validation before, review after); the
functions here read no run config and never start training.
"""

import copy
import dataclasses
import inspect
import math
import pathlib
import random
import re
from fractions import Fraction

from dataset import prompts as prompt_files
from dataset.endpoint import Endpoint
from dataset.io import DatasetError, write_rows
from dataset.progress import stage
from trlx import TrlxError, completions, config as config_mod, data_load

SAMPLES = "kto-samples.jsonl"
LABELLED = "kto-labelled.jsonl"
RENDERED = "kto-labelled.txt"
TRAIN = "kto-train.jsonl"
EVAL = "kto-eval.jsonl"

# A verdict is a standalone word, so "No" inside "Nothing" or "Know" does not count.
_VERDICT = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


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
    completions: int
    cut: int            # finish_reason "length": ended by the token limit, not the model
    blank: int
    rule_flagged: int
    rule_counts: dict   # rule spec -> completions it flagged
    judged: int
    judged_no: int
    train: dict         # {"prompts", "desirable", "undesirable"}
    eval: dict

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


# The judge's verdict in a reply's content, "Yes" or "No", or None when it holds neither.
def verdict(content):
    match = _VERDICT.search(content)
    return match[1].capitalize() if match else None


# Reply check for the shared client: a reply without a verdict is rejected,
# which makes the client retry it and fail with this reason when retries run out.
def _accept(reply):
    if verdict(reply.content) is None:
        return f"judge reply holds neither Yes nor No: {reply.content[:200]!r}"
    return None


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


# Stage 1: `n` completions per prompt, one row per completion in prompt order.
def _sample(spec, prompts, progress):
    # kto-samples.jsonl is the record of every reply, so the client keeps no per-response files.
    endpoint = Endpoint(spec.sampler.url, spec.sampler.model, None, spec.sampler.timeout, spec.sampler.retries,
                        route="completions", save_responses=False)
    replies = endpoint.sample_many(prompts, spec.sampler.concurrency, spec.n, spec.sampler.max_tokens,
                                   sampling=spec.sampling or None, progress=progress, label="sampling completions")
    return [{"prompt": prompt, "completion": sample.text, "finish_reason": sample.finish_reason}
            for prompt, samples in zip(prompts, replies) for sample in samples]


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


# Stage 2b: one judge request per rule-clean, non-blank completion. Returns
# {row index: Reply}; rows absent from it were not judged. Every returned
# reply holds a verdict, because _accept rejected those without one.
# `on_reply(row index, Reply)` runs once per accepted reply, as replies arrive.
def _judge(spec, rows, fired, progress, on_reply=None):
    indices = [index for index, row in enumerate(rows) if not fired[index] and row["completion"].strip()]
    if not indices:
        return {}
    # kto-labelled.jsonl keeps each reply in judge_reply, so the client keeps no per-response files.
    endpoint = Endpoint(spec.judge.url, spec.judge.model, None, spec.judge.timeout, spec.judge.retries,
                        save_responses=False)
    messages = [[{"role": "user", "content": prompt_files.fill(spec.judge_prompt, text=rows[index]["completion"])}]
                for index in indices]
    # The client numbers requests by position in `messages`; on_reply takes the row index.
    on_complete = None if on_reply is None else lambda position, reply: on_reply(indices[position], reply)
    replies = endpoint.complete_many_full(messages, spec.judge.concurrency, spec.judge.max_tokens, progress=progress,
                                          label="judging completions", accept=_accept, on_complete=on_complete)
    return dict(zip(indices, replies))


# The label rule: desirable only when no rule fired and the judge answered Yes.
# A blank or rule-flagged completion was not judged and is undesirable.
# `fired` is the row's fired rule specs and `reply` its judge Reply, None when
# not judged. The row keeps the verdict in `judge`, the judge's whole reply in
# `judge_reply`, and the endpoint's reasoning field in `judge_reasoning` (all
# None when not judged; reasoning "" when the endpoint returned none), so a
# doubtful verdict can be checked against what the judge actually wrote.
def label_row(row, fired, reply):
    answer = None if reply is None else verdict(reply.content)
    return {**row, "label": answer == "Yes", "rules": fired, "judge": answer,
            "judge_reply": None if reply is None else reply.content,
            "judge_reasoning": None if reply is None else reply.reasoning}


# label_row over every row. `replies` is _judge's result.
def label_rows(rows, fired, replies):
    return [label_row(row, fired[index], replies.get(index)) for index, row in enumerate(rows)]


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
            {"prompt": row["prompt"], "completion": row["completion"], "label": row["label"]})
    for side in sides:
        random.Random(seed).shuffle(side)
    return sides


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
# `prompts` is load_prompts' result for spec.prompts, loaded then for the same reason.
# A failed stage leaves the files of the stages before it.
def build(spec, plan, directory, seed, functions, prompts, *, no_staging=False, progress=None):
    directory = pathlib.Path(directory)
    try:
        rows = _sample(spec, prompts, progress)
    except DatasetError as error:
        # No stage is complete, so the error names no files.
        raise TrlxError(str(error)) from error
    _write(directory / SAMPLES, rows, no_staging, progress)
    rendered_path = directory / RENDERED
    spans = [[] for _ in rows]
    try:
        with stage(progress, "applying rule gate", visible=True) as activity:
            fired = fired_rules(spec.rules, functions, rows, spans)
            activity.note(f"{sum(map(bool, fired))} of {len(rows)} completions flagged by {len(spec.rules)} rules")
            activity.note(f"each completion is written to {rendered_path} when its label is decided")
        # kto-labelled.txt is appended directly, never staged: it exists to be read
        # while judging runs. After a failed judge stage it is the only record of the
        # replies received, because kto-labelled.jsonl is published only on completion.
        with _open_rendered(rendered_path) as rendered:

            # Appends the block of row `index`; `reply` is its judge Reply, None when not judged.
            def show(index, reply=None):
                # Rows are in prompt-file order with spec.n samples per prompt (_sample).
                heading = (f"Completion {index + 1} of {len(rows)} "
                           f"(prompt {index // spec.n + 1}, sample {index % spec.n + 1})")
                try:
                    rendered.write(completions.render_labelled(
                        heading, label_row(rows[index], fired[index], reply), spans[index]))
                    rendered.flush()
                except OSError as error:
                    raise TrlxError(f"{rendered_path}: cannot write labelled completions: {error}") from error

            # Rule-flagged and blank completions are decided now; the rest when judged.
            for index, row in enumerate(rows):
                if fired[index] or not row["completion"].strip():
                    show(index)
            replies = _judge(spec, rows, fired, progress, show)
    except DatasetError as error:
        raise TrlxError(f"{error}; the sampled completions remain in {directory / SAMPLES}") from error
    labelled = label_rows(rows, fired, replies)
    _write(directory / LABELLED, labelled, no_staging, progress)
    train, evaluation = split_by_prompt(labelled, plan.eval_fraction, plan.shuffle_eval_data, seed)
    summary = Summary(
        directory=directory,
        prompts=len(set(prompts)),
        completions=len(rows),
        cut=sum(row["finish_reason"] == "length" for row in rows),
        blank=sum(not row["completion"].strip() for row in rows),
        rule_flagged=sum(map(bool, fired)),
        rule_counts={entry.spec: sum(entry.spec in names for names in fired) for entry in spec.rules},
        judged=len(replies),
        judged_no=sum(row["judge"] == "No" for row in labelled),
        train=_counts(train),
        eval=_counts(evaluation),
    )
    # KTO cannot train on one class, and no weight can balance an empty one.
    for label in ("desirable", "undesirable"):
        if not summary.train[label]:
            raise TrlxError(f"generated data has no {label} training completions "
                            f"({summary.train['desirable']} desirable, {summary.train['undesirable']} undesirable); "
                            f"inspect {directory / LABELLED} for the rules and verdicts that decided each label")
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
        f"  {summary.completions:,} completions for {summary.prompts:,} prompts; "
        f"{summary.cut:,} cut by the sampling token limit; {summary.blank:,} blank",
        f"  rule gate: {summary.rule_flagged:,} flagged",
    ]
    lines.extend(f"    {count:,}  {spec}" for spec, count in summary.rule_counts.items())
    lines.append(f"  judge: {summary.judged:,} judged, {summary.judged_no:,} answered No")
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
