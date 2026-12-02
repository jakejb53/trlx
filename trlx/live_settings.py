"""Setting changes for a running job (SPEC 2.13).

`trlx set` leaves a request file in the run directory and waits for the
outcome. Rank zero takes the file at the end of a training step and broadcasts
its values, so every rank holds the same request at the same step. Each rank
checks it against its own trainer state, which is identical across ranks, and
applies or refuses it there: no rank can apply a change another rank refuses.
"""

import decimal
import fcntl
import json
import math
import os
import pathlib
import time

from trlx import TrlxError, run_dirs, show

REQUEST = "set-request.json"
# Rank zero renames the request to this name to take it; `trlx set` withdraws by
# removing REQUEST. Whichever happens first wins, so a request is never both.
TAKEN = "set-request.taken.json"
RESULT = "set-result.json"
POLL_SECONDS = 0.5

# Bits of the first broadcast value: which settings the request holds.
_EVAL, _RATE = 1, 2


# A rate as plain decimal text: 5e-05 reads as 0.00005, with no digits lost.
def rate_text(value):
    return format(decimal.Decimal(repr(float(value))), "f")


# "eval_steps 20 -> 100, learning_rate 0.00005 -> 0.00002" for the settings present in `new`.
def _changes(old, new):
    parts = []
    if "eval_steps" in new:
        parts.append(f"eval_steps {old['eval_steps']} -> {new['eval_steps']}")
    if "learning_rate" in new:
        parts.append(f"learning_rate {rate_text(old['learning_rate'])} -> {rate_text(new['learning_rate'])}")
    return ", ".join(parts)


# "eval_steps stays 20, learning_rate stays 0.00005" for the settings present in `new`.
def _stays(old, new):
    parts = []
    if "eval_steps" in new:
        parts.append(f"eval_steps stays {old['eval_steps']}")
    if "learning_rate" in new:
        parts.append(f"learning_rate stays {rate_text(old['learning_rate'])}")
    return ", ".join(parts)


# The step of the first evaluation after `step` with interval `interval`: the trainer
# evaluates at multiples of the interval from `delay` on, and always at the final step.
def next_evaluation(step, interval, delay, max_steps):
    following = (step // interval + 1) * interval
    if following < delay:
        following = math.ceil(delay / interval) * interval
    return min(following, max_steps)


# True while a training supervisor holds the run's directory lock (run_dirs.locked).
# The shared lock taken for the test is released at once.
def owned(run_dir):
    try:
        descriptor = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as error:
        raise TrlxError(f"{run_dir}: cannot open run directory: {error.strerror or error}") from error
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError as error:
        raise TrlxError(f"{run_dir}: cannot test the run lock: {error}") from error
    finally:
        os.close(descriptor)
    return False


# Removes a request the run has not taken. False when the run took it first.
def _withdraw(run_dir):
    try:
        os.unlink(run_dir / REQUEST)
    except FileNotFoundError:
        return False
    return True


# The run's answer to the request `identity`, or None while there is none.
def _result(run_dir, identity):
    try:
        result = json.loads((run_dir / RESULT).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None  # Absent, or rank zero has not finished publishing it.
    return result if isinstance(result, dict) and result.get("id") == identity else None


# `trlx set`: validates, leaves the request for the active run, and waits for its
# answer. Returns 0 when the run applied the change and 1 when it refused it.
# Ctrl+C withdraws a request the run has not taken.
def request(run, eval_steps, learning_rate, *, force=False, emit=print):
    run_dir = pathlib.Path(run)
    if eval_steps is None and learning_rate is None:
        raise TrlxError("trlx set: no setting given; pass --eval-steps N, --learning-rate X, or both")
    if eval_steps is not None and eval_steps < 1:
        raise TrlxError(f"--eval-steps must be a positive integer, got {eval_steps}")
    if learning_rate is not None and not (math.isfinite(learning_rate) and learning_rate >= 0):
        raise TrlxError(f"--learning-rate must be a finite number, zero or above, got {learning_rate}")
    if not (run_dir / show.CONFIG_FILENAME).is_file():
        raise TrlxError(f"{run_dir}: not a run directory (no {show.CONFIG_FILENAME})")
    if not owned(run_dir):
        raise TrlxError(f"{run_dir}: no training process owns this run; "
                        "a setting can change only while the run is active")
    if (run_dir / REQUEST).exists() and not force:
        raise TrlxError(f"{run_dir / REQUEST}: a setting request is already pending; "
                        "it would be replaced. Pass --force to replace it.")
    identity = f"{os.getpid()}-{time.time_ns()}"
    settings = {}
    if eval_steps is not None:
        settings["eval_steps"] = eval_steps
    if learning_rate is not None:
        settings["learning_rate"] = learning_rate
    try:
        (run_dir / RESULT).unlink(missing_ok=True)  # An answer nobody read; ours has a new id.
        run_dirs.write_atomic(run_dir / REQUEST, json.dumps({"id": identity, **settings}) + "\n")
    except OSError as error:
        raise TrlxError(f"{run_dir / REQUEST}: cannot write the request: {error.strerror or error}") from error
    emit(f"request written: {run_dir / REQUEST}; the run takes it at the end of a training step")
    try:
        while True:
            result = _result(run_dir, identity)
            if result is not None:
                for line in result["lines"]:
                    emit(line)
                (run_dir / RESULT).unlink(missing_ok=True)
                return 0 if result["applied"] else 1
            if not owned(run_dir):
                if _withdraw(run_dir):
                    raise TrlxError(f"{run_dir}: the run ended before it took the request; nothing changed")
                raise TrlxError(f"{run_dir}: the run ended before it reported the outcome; "
                                f"see {run_dir / show.LOG_FILENAME}")
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        if _withdraw(run_dir):
            emit("request withdrawn; nothing changed")
        else:
            emit(f"the run already took the request; its console and {run_dir / show.LOG_FILENAME} show the outcome")
        raise


# Supervisor side: writes applied settings into the run's snapshot, so `config.toml`
# states what the run uses and a resume starts with it. A present key keeps its TOML
# type (the CLI records eval_steps as a float).
def record(snapshot_path, settings):
    from trlx import config as config_mod, toml_write

    document = config_mod._read_toml(snapshot_path)
    for key, value in settings.items():
        kind = type(document[key]) if isinstance(document.get(key), (int, float)) else float
        document[key] = kind(value)
    run_dirs.write_atomic(snapshot_path, toml_write.dumps(document))


# The torch scheduler whose rate is base rate x factor(step), or None. Only this
# form can take a new base rate: the next step computes its rate from the base again.
def _closed_form(lr_scheduler):
    import torch

    inner = getattr(lr_scheduler, "scheduler", lr_scheduler)  # accelerate wraps the torch scheduler
    return inner if type(inner) is torch.optim.lr_scheduler.LambdaLR else None


# Sets the base rate of every parameter group and the rate in effect now, as
# LambdaLR.get_lr computes it, so the next optimizer step already uses the new base.
def _set_rate(scheduler, value):
    groups = scheduler.optimizer.param_groups
    for index, group in enumerate(groups):
        scheduler.base_lrs[index] = value
        group["initial_lr"] = value
        group["lr"] = value * scheduler.lr_lambdas[index](scheduler.last_epoch)
    scheduler._last_lr = [group["lr"] for group in groups]


# Returns the TrainerCallback class. A function so that importing this module for
# `trlx set` loads no training library.
def callback_class():
    from transformers import TrainerCallback

    class LiveSettingsCallback(TrainerCallback):
        # `save_follows_eval`: the run's save interval was derived from eval_steps
        # (SPEC 2.2), so it changes with it. `events` is the rank's feedback client.
        def __init__(self, run_dir, rank, events, save_follows_eval):
            self.run_dir = pathlib.Path(run_dir)
            self.rank = rank
            self.events = events
            self.save_follows_eval = save_follows_eval
            self.notices = 0

        # One console and log line; rank zero only, so a notice appears once.
        def _say(self, message, settings=None):
            if self.rank != 0:
                return
            # The console shows equal notes once; the sequence keeps a repeated
            # outcome (the same refusal twice) visible each time.
            self.notices += 1
            event = {"kind": "note", "message": message, "visible": True, "sequence": self.notices}
            if settings is not None:
                # The supervisor records these values in the snapshot (feedback.Collector).
                event.update(kind="setting_change", settings=settings)
            if self.events is not None:
                self.events(event)
            else:
                print(message, flush=True)

        # Publishes the outcome for the waiting `trlx set`. A failure to write it
        # must not stop training: the console and log already hold the outcome.
        def _answer(self, identity, applied, lines):
            if identity is None:
                return
            try:
                run_dirs.write_atomic(self.run_dir / RESULT,
                                      json.dumps({"id": identity, "applied": applied, "lines": lines}) + "\n")
            except (OSError, TrlxError) as error:
                self._say(f"cannot write {self.run_dir / RESULT}: {error}")

        # Rank zero: takes a pending request. Returns (identity, settings) or None;
        # a request that cannot be used is answered and refused here.
        def _take(self):
            taken = self.run_dir / TAKEN
            try:
                os.rename(self.run_dir / REQUEST, taken)
            except FileNotFoundError:
                return None
            except OSError as error:
                self._say(f"Setting change refused: cannot take {self.run_dir / REQUEST}: {error}.")
                return None
            identity = None
            try:
                data = json.loads(taken.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                identity = data.get("id")
                settings = {key: data[key] for key in ("eval_steps", "learning_rate") if data.get(key) is not None}
                steps, rate = settings.get("eval_steps"), settings.get("learning_rate")
                if not settings:
                    raise ValueError("no setting")
                if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int) or steps < 1):
                    raise ValueError(f"eval_steps must be a positive integer, got {steps!r}")
                if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float))
                                         or not math.isfinite(rate) or rate < 0):
                    raise ValueError(f"learning_rate must be a finite number, zero or above, got {rate!r}")
            except (OSError, ValueError) as error:
                line = f"Setting change refused: the request file is not usable: {error}. Nothing changed."
                self._say(line)
                self._answer(identity, False, [line])
                return None
            finally:
                taken.unlink(missing_ok=True)
            return identity, settings

        # Every rank calls this at the same step end. Rank zero sends its request;
        # the others receive it. One collective per step, like the cancellation vote.
        def _share(self, settings):
            import torch
            import torch.distributed as distributed

            values = [0.0, 0.0, 0.0]
            if settings:
                values = [float((_EVAL if "eval_steps" in settings else 0) | (_RATE if "learning_rate" in settings else 0)),
                          float(settings.get("eval_steps", 0)), float(settings.get("learning_rate", 0.0))]
            if distributed.is_available() and distributed.is_initialized():
                device = (torch.device("cuda", torch.cuda.current_device())
                          if "nccl" in str(distributed.get_backend()) else torch.device("cpu"))
                # float64 carries the rate exactly and any step count below 2**53.
                payload = torch.tensor(values, dtype=torch.float64, device=device)
                distributed.broadcast(payload, src=0)
                values = payload.tolist()
            flags = int(values[0])
            shared = {}
            if flags & _EVAL:
                shared["eval_steps"] = int(values[1])
            if flags & _RATE:
                shared["learning_rate"] = values[2]
            return shared

        # The values in effect, for the notices.
        def _current(self, args, state, scheduler):
            return {"eval_steps": state.eval_steps,
                    "learning_rate": scheduler.base_lrs[0] if scheduler is not None else args.learning_rate}

        # Why this run cannot take `settings`, or None. Depends only on state that
        # is the same on every rank, so every rank reaches the same verdict.
        def _refusal(self, args, state, lr_scheduler, scheduler, settings):
            if state.global_step >= state.max_steps:
                return "the run is at its final step"
            if "eval_steps" in settings:
                if args.eval_strategy != "steps":
                    strategy = getattr(args.eval_strategy, "value", args.eval_strategy)
                    return f"evaluation is not step-based in this run (eval_strategy is {strategy!r})"
                if (args.load_best_model_at_end and not self.save_follows_eval
                        and state.save_steps % settings["eval_steps"] != 0):
                    return (f"load_best_model_at_end needs save_steps ({state.save_steps}) to be a multiple "
                            f"of eval_steps ({settings['eval_steps']})")
            if "learning_rate" in settings:
                if scheduler is None:
                    inner = getattr(lr_scheduler, "scheduler", lr_scheduler)
                    return (f"the scheduler ({type(inner).__name__}) does not compute its rate from a base rate, "
                            "so a new base rate cannot be set")
                if len(set(scheduler.base_lrs)) > 1:
                    return "the optimizer's parameter groups have different base rates"
            return None

        # Sets the new values on this rank. The flow callback has already decided
        # this step's evaluation and checkpoint, so they hold from the next step.
        def _apply(self, args, state, scheduler, settings):
            if "eval_steps" in settings:
                state.eval_steps = args.eval_steps = settings["eval_steps"]
                if self.save_follows_eval:
                    state.save_steps = args.save_steps = settings["eval_steps"]
            if "learning_rate" in settings:
                _set_rate(scheduler, settings["learning_rate"])
                args.learning_rate = settings["learning_rate"]

        # A request left before training started is answered, not applied: its
        # sender did not address this training start. A resume then takes the
        # snapshot's values over those stored in the checkpoint, so `config.toml`
        # is what the run uses (a checkpoint saved before a change holds older ones).
        def on_train_begin(self, args, state, control, lr_scheduler=None, **kwargs):
            if self.rank == 0:
                pending = self._take()
                if pending is not None:
                    line = "Setting change refused: the request was made before training started. Nothing changed."
                    self._say(line)
                    self._answer(pending[0], False, [line])
            if state.global_step == 0:
                return
            scheduler = _closed_form(lr_scheduler)
            old = self._current(args, state, scheduler)
            state.compute_steps(args, state.max_steps)
            new = {}
            if state.eval_steps != old["eval_steps"]:
                new["eval_steps"] = state.eval_steps
            if (scheduler is not None and len(set(scheduler.base_lrs)) == 1
                    and scheduler.base_lrs[0] != args.learning_rate):
                _set_rate(scheduler, args.learning_rate)
                new["learning_rate"] = args.learning_rate
            if new:
                self._say(f"Resume uses the settings of {show.CONFIG_FILENAME}, not those stored in the checkpoint: "
                          f"{_changes(old, new)}.")

        def on_step_end(self, args, state, control, lr_scheduler=None, **kwargs):
            pending = self._take() if self.rank == 0 else None
            identity = pending[0] if pending is not None else None
            scheduler = _closed_form(lr_scheduler)
            old = self._current(args, state, scheduler)
            lines = []
            if pending is not None:
                lines.append(f"Setting change received at step {state.global_step}: {_changes(old, pending[1])}.")
                self._say(lines[-1])
            settings = self._share(pending[1] if pending is not None else None)
            if not settings:
                return
            reason = self._refusal(args, state, lr_scheduler, scheduler, settings)
            if reason is not None:
                lines.append(f"Setting change refused: {reason}. {_stays(old, settings)}.")
                self._say(lines[-1])
                self._answer(identity, False, lines)
                return
            self._apply(args, state, scheduler, settings)
            line = f"Setting change applied from step {state.global_step + 1}: {_changes(old, settings)}."
            if "eval_steps" in settings:
                following = next_evaluation(state.global_step, state.eval_steps, args.eval_delay, state.max_steps)
                line += (f" Next evaluation is at step {following}"
                         f"{', the final step' if following >= state.max_steps else ''}.")
            lines.append(line)
            self._say(line, settings)
            self._answer(identity, True, lines)

    return LiveSettingsCallback
