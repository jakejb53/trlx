"""metrics.jsonl: the callback that writes it and the reader that parses it.

The file is the only metric source (SPEC 2.3). One JSON object per line, one
line per Trainer.log call or completed independent quality round:

    {"step": 10, "max_steps": 100, "epoch": 0.5, "num_train_epochs": 2.0,
     "eval": false, "time": 1758200000.0, "log": {"loss": 1.234, ...}}

`log` is the trainer's dict verbatim; trlx never renames or drops its keys.
The top-level fields are trlx's, taken from TrainerState. `eval` is true when
the call carried eval_-prefixed keys, which is how transformers reports an
evaluation pass. Independent quality records also set `eval`, carry a `quality`
context (phase, preset, series, status), and use `quality/` metric names; they do
not call Trainer.log or change its scheduling. `time` correlates with log.txt.
A training record whose own step's update was discarded by
--discard-grad-norm-above also carries `"discarded": true`; `log` still holds
that step's measured grad_norm. A training record whose logged learning_rate
was applied inside the scheduler's warmup carries `"warmup": true`. In a run whose
masked_loss_weight decays, a record with `loss` or `eval_loss` carries
`"masked_loss_weight"`: the weight that record's loss was computed with.

The callback imports transformers lazily so `show` never pays for it.
"""

import json
import pathlib
import time

from dataset.progress import stage
from trlx import TrlxError

FILENAME = "metrics.jsonl"

# Top-level keys every record carries. The reader rejects a record missing any
# of them so a renderer never has to guess at a partial record.
RECORD_KEYS = ("step", "max_steps", "epoch", "num_train_epochs", "eval", "log")


# Observe actual trainer callbacks without altering its control flags or metric records.
def activity_callback_class():
    from transformers import TrainerCallback

    class ActivityCallback(TrainerCallback):
        # The caller owns the enclosing trainer stage and closes us on failure too.
        def __init__(self, activity):
            self.activity = activity
            self.evaluation = None

        # Resume's completed count is read from the trainer, never guessed from the path.
        def on_train_begin(self, args, state, control, **kwargs):
            self.activity.update(state.global_step, state.max_steps)

        # A finished optimizer step is measured progress, even between metric log steps.
        def on_step_end(self, args, state, control, **kwargs):
            self.activity.update(state.global_step, state.max_steps)
            if control.should_evaluate:
                self.activity.note(f"evaluation scheduled after step {state.global_step}")
            if control.should_save:
                self.activity.note(f"checkpoint save scheduled after step {state.global_step}")

        # There is no evaluation-start callback; the first completed prediction batch
        # is our first evidence of evaluation. Never infer a batch total from the train set.
        def on_prediction_step(self, args, state, control, **kwargs):
            if self.evaluation is None:
                self.evaluation = stage(self.activity, "evaluating", unit="batches", visible=True)
                self.evaluation.__enter__()
            self.evaluation.advance()

        # Evaluation end is explicit even when an empty evaluation produced no batches.
        def on_evaluate(self, args, state, control, **kwargs):
            self.close()
            self.activity.note(f"evaluation completed at step {state.global_step}")

        # on_save runs after the trainer saved; it is not evidence that saving has begun.
        def on_save(self, args, state, control, **kwargs):
            if not state.is_world_process_zero:
                return
            # The callback proves saving finished; verify the actual directory rather
            # than labelling the run parent as the saved checkpoint.
            checkpoint = pathlib.Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if not checkpoint.is_dir():
                raise TrlxError(f"checkpoint save completed but {checkpoint} is missing")
            self.activity.note(f"checkpoint saved: {checkpoint}")

        # Close an outstanding evaluation stage on normal completion or trainer failure.
        def close(self, exc_info=(None, None, None)):
            if self.evaluation is not None:
                self.evaluation.__exit__(*exc_info)
                self.evaluation = None

    return ActivityCallback


# Builds one record from a Trainer.log call. Separated from the callback so it
# can be tested with a fabricated state and without transformers. `discarded`
# and `warmup` appear only when true, and `masked_loss_weight` only when given, so
# records without them are unchanged.
def record(state, logs, now, *, discarded=False, warmup=False, masked_loss_weight=None):
    item = {
        "step": state.global_step,
        "max_steps": state.max_steps,
        # Trainer reports epoch as a float fraction; the state value is the
        # authoritative one, logs["epoch"] is a rounded copy.
        "epoch": state.epoch if state.epoch is not None else 0.0,
        "num_train_epochs": state.num_train_epochs,
        "eval": any(k.startswith("eval_") for k in logs),
        "time": now,
        "log": logs,
    }
    if discarded:
        item["discarded"] = True
    if warmup:
        item["warmup"] = True
    if masked_loss_weight is not None:
        item["masked_loss_weight"] = masked_loss_weight
    return item


# Whether the update about to run uses a warmup learning rate. The scheduler's
# own counter is authoritative: LambdaLR evaluates its schedule at last_epoch,
# which advances only when the scheduler steps (skipped fp16 updates do not
# advance it) and which resume restores. Schedule functions without a
# num_warmup_steps parameter (constant, reduce_lr_on_plateau, greedy) ignore
# warmup; the rest warm up while the counter is below the count
# Trainer.create_scheduler passes, args.get_warmup_steps(max_steps).
def in_warmup(args, max_steps, lr_scheduler):
    import inspect
    from transformers.optimization import TYPE_TO_SCHEDULER_FUNCTION
    from transformers.trainer_utils import SchedulerType

    schedule = TYPE_TO_SCHEDULER_FUNCTION[SchedulerType(args.lr_scheduler_type)]
    if "num_warmup_steps" not in inspect.signature(schedule).parameters:
        return False
    return lr_scheduler.last_epoch < args.get_warmup_steps(max_steps)


# Returns the TrainerCallback class. A function rather than a module-level
# class so importing this module does not import transformers or torch.
def callback_class():
    import torch
    from transformers import TrainerCallback

    # Rank 0 owns this file (SPEC 2.5): train.py attaches the callback on
    # rank 0 only, so it needs no rank check of its own. Each line is
    # flushed as written so a concurrent `show` sees complete lines plus at
    # most one partial line, which the reader skips.
    class MetricsCallback(TrainerCallback):
        # Delay opening until the first record; rank zero owns this run's metric stream.
        def __init__(self, run_dir, assessment_settings=None, method=None, ranges=None, *, events=None):
            self.path = pathlib.Path(run_dir) / FILENAME
            self._file = None
            self.assessment_settings = assessment_settings
            self.method = method
            self.ranges = ranges
            self.events = events
            self.records = read(self.path) if assessment_settings is not None and self.path.exists() else []
            self._final_metrics_reported = False
            self._trainer = None
            self._warmup = False
            self._warmup_unknown_reported = False

        # The trainer owns the per-step discard decision; callbacks receive no
        # trainer reference, so the worker binds it once the trainer exists.
        def bind(self, trainer):
            self._trainer = trainer

        # Runs before every optimizer and scheduler step. The Trainer logs the
        # learning rate read between those two steps, so the scheduler state
        # seen here selects the rate the next training record reports.
        # Transformers' warmup rules describe only its own torch schedulers; a
        # scheduler owned elsewhere (a DeepSpeed config's "scheduler") follows
        # its own settings, so its records carry no flag and the run says so once.
        def on_pre_optimizer_step(self, args, state, control, lr_scheduler=None, **kwargs):
            if isinstance(lr_scheduler, torch.optim.lr_scheduler.LRScheduler):
                self._warmup = in_warmup(args, state.max_steps, lr_scheduler)
                return
            self._warmup = False
            if not self._warmup_unknown_reported:
                self._warmup_unknown_reported = True
                message = (f"learning-rate warmup is not marked: the scheduler ({type(lr_scheduler).__name__}) "
                           "is not a Transformers torch scheduler")
                if self.events is not None:
                    self.events({"kind": "note", "message": message, "visible": True})
                else:
                    print(message, flush=True)

        # Persist and flush each trainer record so live readers see progress immediately.
        # Trainer.log follows the optimizer step in the same iteration, so the
        # trainer's flags describe the step this training record logs. Only
        # training records carry grad_norm and learning_rate; evaluation and
        # summary records never describe an update.
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is None:
                return
            discarded = (self._trainer is not None and "grad_norm" in logs
                         and getattr(self._trainer, "step_discarded", False))
            warmup = "learning_rate" in logs and self._warmup
            # A decay run's trainer holds the weight it applied last (weighted_loss.py):
            # the update this training record logs, or the evaluation pass that just
            # ended. Other trainers have no such attribute and their records no field.
            weight = None
            if self._trainer is not None and ("loss" in logs or "eval_loss" in logs):
                weight = getattr(self._trainer, "applied_masked_loss_weight", None)
            self._append(record(state, logs, time.time(), discarded=discarded, warmup=warmup,
                                masked_loss_weight=weight))

        # Training registers the quality callback first, so its scheduled evidence
        # is already durable when this evaluation-level report runs.
        def on_evaluate(self, args, state, control, **kwargs):
            self._report_metrics(args, state)

        # Quality results share this writer without calling Trainer.log or changing its counters.
        def quality(self, args, state, logs, context):
            item = record(state, logs, time.time())
            item["eval"] = True
            item["quality"] = dict(context)
            self._append(item)

        # Resume comparisons require the same dataset/scorer series, not merely the same metric name.
        def has_baseline(self, series):
            return any(item.get("quality", {}).get("series") == series
                       and item["quality"].get("phase") == "baseline"
                       and item["quality"].get("status") == "complete" for item in self.records)

        # Publish first, then expose the record to reports; evidence always points at durable metrics.
        def _append(self, item):
            if self._file is None:
                try:
                    self._file = open(self.path, "a", encoding="utf-8")
                except OSError as e:
                    raise TrlxError(f"{self.path}: cannot open for writing: {e.strerror or e}")
            try:
                serialized = json.dumps(item)
                self._file.write(serialized + "\n")
                self._file.flush()
            except OSError as e:
                raise TrlxError(f"{self.path}: cannot append metrics: {e}; check available space and permissions") from e
            if self.assessment_settings is not None:
                # Later trainer callbacks may mutate logs; reports must match the durable evidence.
                self.records.append(json.loads(serialized))

        # Reports use durable history; display failures never change trainer controls.
        def _report_metrics(self, args, state, *, final=False):
            if self.assessment_settings is None:
                return
            from trlx import assessment, review

            try:
                result = assessment.run_metrics_report(self.method, self.records,
                    completed_steps=state.global_step, planned_steps=state.max_steps, ranges=self.ranges)
                text = review.render_metrics_report(result, final=final)
                # Keep the full block on one structured event so other ranks cannot split its charts.
                if self.events is not None:
                    self.events({"kind": "metric_report", "message": text.rstrip("\n")})
                else:
                    print(text, flush=True)
            except Exception as error:
                print(f"metrics report unavailable: {type(error).__name__}: {error}; training metrics remain in {self.path}",
                      flush=True)

        # Surface final flush/close failures before reporting a completed metrics stream.
        def on_train_end(self, args, state, control, **kwargs):
            if self._file is not None:
                try:
                    self._file.close()
                except OSError as e:
                    raise TrlxError(f"{self.path}: cannot finish metrics: {e}; check available space") from e
                self._file = None
            # Rank zero runs this after completion quality callbacks. Close the
            # authoritative stream first; reporting cannot alter training control.
            if self.assessment_settings is not None and not self._final_metrics_reported:
                self._final_metrics_reported = True
                self._report_metrics(args, state, final=True)

    return MetricsCallback


# Reads every record in `path`. A final line that lacks a newline and does not
# parse is the job mid-write and is skipped; any other unparseable or
# incomplete line is corrupt and is an error naming the line. Returns a list.
def read(path):
    path = pathlib.Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise TrlxError(f"{path}: no such file")
    except (OSError, UnicodeError) as e:
        raise TrlxError(f"{path}: cannot read: {e}")

    lines = text.split("\n")
    # split leaves "" after a trailing newline; a non-empty tail is partial.
    tail = lines.pop()
    records = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        records.append(_parse(path, number, line))
    if tail.strip():
        try:
            json.loads(tail)
        except json.JSONDecodeError:
            pass  # Only unfinished JSON can be a writer's partial last record.
        else:
            records.append(_parse(path, len(lines) + 1, tail))
    return records


# Validate complete records even at EOF; resume must not silently erase corrupt data.
def _parse(path, number, line):
    try:
        rec = json.loads(line)
    except json.JSONDecodeError as e:
        raise TrlxError(f"{path}: line {number}: invalid JSON: {e.msg}")
    if not isinstance(rec, dict):
        raise TrlxError(f"{path}: line {number}: record is not an object")
    missing = [k for k in RECORD_KEYS if k not in rec]
    if missing:
        raise TrlxError(f"{path}: line {number}: record missing {', '.join(missing)}")
    if not isinstance(rec["log"], dict):
        raise TrlxError(f"{path}: line {number}: 'log' is not an object")
    # The writer emits these keys only as true; anything else is not ours.
    for flag in ("discarded", "warmup"):
        if flag in rec and rec[flag] is not True:
            raise TrlxError(f"{path}: line {number}: '{flag}' must be true when present")
    # The display formats this value as a number; a bool is an int in Python and is not one here.
    weight = rec.get("masked_loss_weight")
    if "masked_loss_weight" in rec and (isinstance(weight, bool) or not isinstance(weight, (int, float))):
        raise TrlxError(f"{path}: line {number}: 'masked_loss_weight' must be a number when present")
    if "quality" in rec:
        context = rec["quality"]
        if not isinstance(context, dict):
            raise TrlxError(f"{path}: line {number}: 'quality' is not an object")
        if context.get("phase") not in ("baseline", "scheduled", "completion"):
            raise TrlxError(f"{path}: line {number}: quality.phase must be baseline, scheduled, or completion")
        if not isinstance(context.get("preset"), str) or not context["preset"]:
            raise TrlxError(f"{path}: line {number}: quality.preset must name the evaluation preset")
    return rec
