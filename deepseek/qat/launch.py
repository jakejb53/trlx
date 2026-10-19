"""Launch a training run into a run directory.

The recipe holds the persistent settings; the command line names only what
changes between runs, after the trlx CLI: ``--dataset`` and ``--dataset-eval``
select the data, options are named after the fields they set, booleans have a
negative form, and ``--set`` reaches any other recipe key. ``--help`` documents
every option with its type, default, and constraint, and ends with examples.
Launch from the repository root in a plain terminal; over SSH,
``nohup ... > /dev/null &`` lets a run outlive the session. Not from an agent
session: the report phase can drive host memory low enough that its reaper
kills the run.

Run directory ``deepseek/runs/YYYYMMDD-N--<recipe stem>--<dataset stem>/``: N is one
above the highest number for that date in the parent, whatever the recipe or
dataset, allocated under a directory lock; labels are lowercase with characters
outside letters, digits, ``.``, ``_``, ``-`` replaced by ``-``. Contents:
``config.yaml`` (the recipe with every option and ``--set`` applied; the run
reads this file, never the source recipe), ``expert-selection.json`` (which
routed experts train), ``command.txt`` (the exact commands and the environment
they ran under), ``log.txt`` (every child's complete output), and what
``proxy_step --run-dir`` writes: ``report.json``, ``progress.jsonl``,
``progress.txt``, and with ``--export`` the ``step-N`` exports with ``latest``
and the per-step replaced lists and probe logits.

Expert selection is derived, never typed: the recipe's ``expert_selection``
policy (``per_rank``, ``hash_per_rank``, ``score_function``) applied to the
training rows at the run's rank count. The launcher keys a cache
(``deepseek/selections/<key>.json``) on the training file's digest, the data
split, the rank count, the layer count, and the policy; on a miss it runs
``deepseek.qat.route_scores`` first, with an all-packed bootstrap so the model
loads without dequantizing anything, and caches the result. The run's
``config.yaml`` points ``model.expert_split.scores`` at the run's copy.

The terminal shows phases, measured progress, and the outcome, as trlx's
supervisor does: the launcher's own phases (selection, launch), every line the
run prints to ``progress.txt`` (setup, baselines, the step table, eval lines,
exports, the outcome), a waiting notice when nothing has been printed for
``QUIET_SECONDS`` with the last phase and its elapsed time, and on failure the
last traceback or out-of-memory block from the log. Everything else the
children print goes to ``log.txt`` only.

Named options map onto recipe keys through the same ``--set`` path the raw
entry uses, so ``config.yaml`` shows them uniformly; ``--set`` and ``--unset``
apply after the named options. The global batch is always the per-device batch
times the rank count: update-in-backward takes one microbatch per step and
rejects anything else, so it is derived, not chosen.
"""

import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

import yaml

from deepseek.qat.overrides import apply_overrides

RUNS_DIR = "deepseek/runs"
SELECTIONS_DIR = "deepseek/selections"
DEFAULT_CONFIG = "deepseek/qat/full-train.yaml"
TORCHRUN = "deepseek/venv/bin/torchrun"
EXPERT_SPLIT_TARGET = "deepseek.qat.split_experts.ExpertSplit"
DATASET_TARGET = "deepseek.qat.data.build_dataset"
# Environment the launcher adds: no tqdm (its carriage returns glue the table's
# lines together in a log) and the allocator setting every run has used.
ENVIRONMENT = {"TQDM_DISABLE": "1", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
# Terminal feedback: a waiting notice after this long without output, repeated
# at the same interval. Longer than a full-model step (about 30 s) so the table
# is not interleaved with notices.
QUIET_SECONDS = 60
POLL_SECONDS = 1.0
# A waiting notice names the phase by its first characters only.
NOTICE_CHARS = 60

EXAMPLES = """\
examples:
  # experts-only control on the full model (every other setting from the recipe)
  deepseek/venv/bin/python -m deepseek.qat.launch --experts-only --learning-rate 1e-4 \\
      --max-steps 100 --eval-steps 5 --warmup-steps 10
  # delayed dense at 1e-6 with experts at 1e-4, exporting at every validation
  deepseek/venv/bin/python -m deepseek.qat.launch --learning-rate 1e-6 --expert-learning-rate 1e-4 \\
      --dense-start-step 34 --max-steps 100 --eval-steps 5 --warmup-steps 10 --export --keep-exports 1
  # 4-layer proxy smoke on two GPUs with a separate ood file
  deepseek/venv/bin/python -m deepseek.qat.launch --config deepseek/qat/proxy-train.yaml --gpus 0,1 \\
      --per-device-batch-size 1 --learning-rate 1e-4 --max-steps 3 --eval-steps 1 --export --keep-exports 1 \\
      --dataset-ood data/ood.jsonl
"""


class LaunchError(Exception):
    """A launch precondition failure with operator context."""


# Names are labels only: config.yaml retains the exact inputs.
def slug(value: str) -> str:
    name = re.sub(r"[^\w.-]+", "-", value.lower()).strip("-._")
    if not name:
        raise LaunchError(f"{value!r}: cannot derive a run-directory label")
    return name


# Directory lock held while the parent is scanned and the directory created, so
# two launches cannot take one number (mkdir alone cannot protect a number that
# appears in different names).
@contextlib.contextmanager
def _locked(directory: str):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def allocate(parent: str, recipe_label: str, dataset_label: str, today: datetime.date | None = None) -> str:
    """Create and return the next run directory under `parent` for today."""
    os.makedirs(parent, exist_ok=True)
    date = (today or datetime.date.today()).strftime("%Y%m%d")
    pattern = re.compile(rf"^{date}-(\d+)--")
    with _locked(parent):
        numbers = [int(m[1]) for entry in os.listdir(parent) if (m := pattern.match(entry))]
        path = os.path.join(parent, f"{date}-{max(numbers, default=0) + 1}--{slug(recipe_label)}--{slug(dataset_label)}")
        os.mkdir(path)
    return path


# `--gpus all|i,j,...` -> (CUDA_VISIBLE_DEVICES value or None, rank count).
def parse_gpus(value: str, visible: int) -> tuple[str | None, int]:
    if value == "all":
        if visible < 1:
            raise LaunchError("--gpus all: no CUDA device is visible")
        return None, visible
    try:
        ids = [int(x) for x in value.split(",")]
    except ValueError:
        raise LaunchError(f"--gpus must be 'all' or comma-separated device indices, got {value!r}") from None
    if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= visible for i in ids):
        raise LaunchError(f"--gpus {value}: indices must be distinct and in [0, {visible})")
    return ",".join(str(i) for i in ids), len(ids)


# The `--set` strings the named options stand for, in a fixed order, applied
# before the operator's own --set/--unset. Values are YAML scalars, as --set takes.
def option_sets(args, cfg, ranks: int) -> list[str]:
    sets: list[str] = []
    # Data. The recipe's dataset block carries the snapshot and max_tokens; a
    # separate eval file means training uses every row of --dataset.
    if args.dataset_eval is not None and args.holdout is not None:
        raise LaunchError("--holdout applies to the split of --dataset; it conflicts with --dataset-eval")
    for path, flag in ((args.dataset, "--dataset"), (args.dataset_eval, "--dataset-eval"), (args.dataset_ood, "--dataset-ood")):
        if path is not None and not os.path.isfile(path):
            raise LaunchError(f"{flag}: {path} is not a file")
    if args.dataset is not None:
        sets.append(f"dataset.path={args.dataset}")
        if args.dataset_eval is None:
            sets.append(f"validation_dataset.path={args.dataset}")
    if args.holdout is not None:
        if args.holdout < 1:
            raise LaunchError(f"--holdout must be at least 1, got {args.holdout}")
        sets += [f"dataset.holdout={args.holdout}", f"validation_dataset.holdout={args.holdout}"]
    if args.dataset_eval is not None:
        sets += ["dataset.split=all", f"validation_dataset.path={args.dataset_eval}", "validation_dataset.split=all"]
    if args.dataset_ood is not None:
        held_out = cfg.get("validation_dataset", None)
        if held_out is None:
            raise LaunchError("--dataset-ood needs a recipe with a validation_dataset block to take snapshot and max_tokens from")
        sets += [
            f"validation_dataset_ood._target_={DATASET_TARGET}",
            f"validation_dataset_ood.path={args.dataset_ood}",
            f"validation_dataset_ood.snapshot={held_out.snapshot}",
            f"validation_dataset_ood.max_tokens={int(held_out.max_tokens)}",
            "validation_dataset_ood.split=all",
        ]
    # Rates and schedule.
    if args.learning_rate is not None:
        if args.learning_rate <= 0:
            raise LaunchError(f"--learning-rate must be positive, got {args.learning_rate}")
        sets.append(f"optimizer.lr={args.learning_rate!r}")
    if args.expert_learning_rate is not None:
        if args.learning_rate is None:
            raise LaunchError("--expert-learning-rate needs --learning-rate: the expert rate is a multiple of the base rate")
        if args.expert_learning_rate <= 0:
            raise LaunchError(f"--expert-learning-rate must be positive, got {args.expert_learning_rate}")
        groups = cfg.optimizer.get("param_group_overrides", None)
        if not groups or len(groups) != 1:
            raise LaunchError("--expert-learning-rate needs a recipe with exactly one optimizer.param_group_overrides entry (the experts group)")
        # 12 significant digits: 1e-4 / 1e-6 is 100.00000000000001 in binary.
        mult = float(f"{args.expert_learning_rate / args.learning_rate:.12g}")
        sets.append(f"optimizer.param_group_overrides=[{{pattern: '{groups[0].pattern}', lr_mult: {mult!r}}}]")
    for value, key, flag in ((args.max_steps, "step_scheduler.max_steps", "--max-steps"),
                             (args.eval_steps, "step_scheduler.val_every_steps", "--eval-steps"),
                             (args.warmup_steps, "lr_scheduler.lr_warmup_steps", "--warmup-steps")):
        if value is not None:
            if value < 0 or (value == 0 and flag != "--warmup-steps"):
                raise LaunchError(f"{flag} must be {'nonnegative' if flag == '--warmup-steps' else 'positive'}, got {value}")
            sets.append(f"{key}={value}")
    # Batch: per-device from the option or the recipe; global derived from the ranks.
    local = args.per_device_batch_size if args.per_device_batch_size is not None else int(cfg.step_scheduler.local_batch_size)
    if local < 1:
        raise LaunchError(f"--per-device-batch-size must be at least 1, got {local}")
    sets += [f"step_scheduler.local_batch_size={local}", f"step_scheduler.global_batch_size={local * ranks}"]
    if args.experts_only:
        sets.append('freeze_config.unfreeze_modules=[{glob: "model.layers.*.mlp.experts"}]')
    return sets


# The policy block, validated: the three route_scores settings.
def selection_policy(cfg) -> dict:
    block = cfg.get("expert_selection", None)
    if block is None:
        raise LaunchError("the recipe has no expert_selection block (per_rank, hash_per_rank, score_function)")
    try:
        policy = {"per_rank": int(block.per_rank), "hash_per_rank": int(block.hash_per_rank), "score_function": str(block.score_function)}
    except AttributeError as e:
        raise LaunchError(f"expert_selection block is missing {e}") from None
    if policy["per_rank"] < 1 or policy["hash_per_rank"] < 0 or policy["score_function"] not in ("token", "gate"):
        raise LaunchError(f"expert_selection must have per_rank >= 1, hash_per_rank >= 0, score_function token|gate; got {policy}")
    return policy


def _file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# Everything the selection depends on, as the cache key and its record.
def selection_identity(cfg, ranks: int, policy: dict) -> dict:
    ds = cfg.dataset
    return {
        "dataset_sha256": _file_digest(str(ds.path)),
        "split": str(ds.get("split", "train")),
        "holdout": int(ds.get("holdout", 0)) if str(ds.get("split", "train")) != "all" else 0,
        "ranks": ranks,
        "num_hidden_layers": int(cfg.model.config.num_hidden_layers),
        "snapshot": os.path.basename(os.path.normpath(str(cfg.model.config.pretrained_model_name_or_path))),
        "policy": policy,
    }


def selection_key(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


# The all-packed bootstrap: a selection with no selected experts, so the scoring
# run loads every expert packed and dequantizes nothing.
def bootstrap_selection(cfg, ranks: int) -> dict:
    snapshot = str(cfg.model.config.pretrained_model_name_or_path)
    with open(os.path.join(snapshot, "config.json"), encoding="utf-8") as f:
        n_experts = int(json.load(f)["n_routed_experts"])
    layers = int(cfg.model.config.num_hidden_layers)
    return {"ranks": ranks, "n_routed_experts": n_experts, "per_rank": 0, "layers": {str(i): {"selected": []} for i in range(layers)}}


def scoring_command(ranks: int, config: str, bootstrap: str, policy: dict, out: str) -> list[str]:
    return [TORCHRUN, "--nproc-per-node", str(ranks), "-m", "deepseek.qat.route_scores", "--config", config,
            "--per-rank", str(policy["per_rank"]), "--hash-per-rank", str(policy["hash_per_rank"]),
            "--score-function", policy["score_function"], "--set", f"model.expert_split.scores={bootstrap}", "--out", out]


# proxy_step arguments the launcher passes through, after the run directory.
def step_arguments(args, run_dir: str) -> list[str]:
    out = ["--config", os.path.join(run_dir, "config.yaml"), "--in-backward", "--run-dir", run_dir]
    if args.export:
        out += ["--export-steps", "--keep-exports", str(args.keep_exports)]
    if args.run_name is not None:
        out += ["--run-name", args.run_name]
    if args.experts_only:
        out += ["--trainable-subset", "experts"]
    if args.dense_every != 1:
        out += ["--dense-every", str(args.dense_every)]
    if args.dense_start_step:
        out += ["--dense-start-step", str(args.dense_start_step)]
    return out


def command(ranks: int, step_args: list[str]) -> list[str]:
    return [TORCHRUN, "--nproc-per-node", str(ranks), "-m", "deepseek.qat.proxy_step", *step_args]


def _elapsed(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s"


class Console:
    """Terminal presentation: phase lines, a run's progress lines, waiting notices."""

    def __init__(self, out=None, quiet_seconds: float = QUIET_SECONDS, clock=time.monotonic):
        self.out = out or sys.stdout
        self.quiet = quiet_seconds
        self.clock = clock
        self.phase = ""
        self.phase_started = clock()
        self.last_output = clock()
        self.last_notice = clock()

    def say(self, line: str, phase: bool = False) -> None:
        print(line, file=self.out, flush=True)
        now = self.clock()
        self.last_output = now
        self.last_notice = now
        if phase:
            self.phase = line
            self.phase_started = now

    # Called on every poll: one notice after `quiet` seconds of silence, then
    # one per further `quiet` seconds, naming the phase and its elapsed time.
    def tick(self) -> None:
        now = self.clock()
        if now - self.last_output >= self.quiet and now - self.last_notice >= self.quiet:
            phase = self.phase or "working"
            if len(phase) > NOTICE_CHARS:
                phase = phase[: NOTICE_CHARS - 3] + "..."
            print(f"  ... {phase} ({_elapsed(now - self.phase_started)} elapsed)", file=self.out, flush=True)
            self.last_notice = now


# The last traceback or out-of-memory block in a log, for the terminal on failure.
def failure_excerpt(log_path: str, lines: int = 25) -> str:
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            text = f.read().splitlines()
    except OSError:
        return ""
    starts = [i for i, l in enumerate(text) if l.startswith("Traceback") or "out of memory" in l or "CUDA error" in l]
    if not starts:
        return "\n".join(text[-lines:])
    i = starts[-1]
    return "\n".join(text[i : i + lines])


# Run a child with its complete output in `log`, showing `follow` (a file the
# child appends to, or None) on the console with waiting notices. Returns the
# exit code.
def run_child(cmd: list[str], env: dict, log, console: Console, follow: str | None = None) -> int:
    child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    seen = 0
    while True:
        code = child.poll()
        if follow is not None and os.path.exists(follow):
            with open(follow, encoding="utf-8", errors="replace") as f:
                f.seek(seen)
                chunk = f.read()
                seen = f.tell()
            for line in chunk.splitlines():
                console.say(line, phase=not line.startswith(" ") and "|" not in line)
        if code is not None:
            return code
        console.tick()
        time.sleep(POLL_SECONDS)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m deepseek.qat.launch",
        description="Launch a QAT training run into a run directory under deepseek/runs/. The recipe holds every "
                    "persistent setting; options below override it for this run only and are recorded in the run's config.yaml. "
                    "Which routed experts train is computed from the training rows and cached; nothing about it is specified here.",
        epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("recipe and data")
    g.add_argument("--config", default=DEFAULT_CONFIG, metavar="PATH",
                   help=f"recipe YAML (default {DEFAULT_CONFIG}); the run reads its resolved copy, config.yaml, in the run directory")
    g.add_argument("--dataset", default=None, metavar="PATH",
                   help="training rows (JSONL in the training contract: one user turn, one assistant turn, a reasoning string); "
                        "without --dataset-eval the last --holdout rows are held out (default: the recipe's dataset.path)")
    g.add_argument("--dataset-eval", default=None, metavar="PATH",
                   help="separate held-out rows, same contract; training then uses every row of --dataset (default: none, split)")
    g.add_argument("--dataset-ood", default=None, metavar="PATH",
                   help="rows outside the training distribution, same contract, scored as `ood` at every validation (default: none)")
    g.add_argument("--holdout", type=int, default=None, metavar="N",
                   help="rows held out from the end of --dataset, at least 1 (default: the recipe's, 16); conflicts with --dataset-eval")
    g = p.add_argument_group("rates and schedule")
    g.add_argument("--learning-rate", type=float, default=None, metavar="R",
                   help="base rate, the dense (attention and shared expert) rate, positive (default: the recipe's optimizer.lr)")
    g.add_argument("--expert-learning-rate", type=float, default=None, metavar="R",
                   help="routed experts' rate, positive, written as lr_mult = R / --learning-rate on the experts group (needs --learning-rate; "
                        "default: the recipe's lr_mult times the base rate)")
    g.add_argument("--max-steps", type=int, default=None, metavar="N", help="optimizer steps, positive (default: the recipe's)")
    g.add_argument("--eval-steps", type=int, default=None, metavar="N",
                   help="validate (and export, with --export) every N steps, positive; NeMo also validates at each epoch end (default: the recipe's)")
    g.add_argument("--warmup-steps", type=int, default=None, metavar="N",
                   help="linear warmup from 0.1x each rate over N steps, nonnegative, below --max-steps (default: the recipe's)")
    g.add_argument("--per-device-batch-size", type=int, default=None, metavar="N",
                   help="rows per rank per step, at least 1 (default: the recipe's local_batch_size); the global batch is N times the ranks")
    g = p.add_argument_group("trainable set")
    g.add_argument("--experts-only", action="store_true",
                   help="freeze every dense tensor (attention and shared expert) and train the selected experts only; the ESFT recipe")
    g.add_argument("--dense-start-step", type=int, default=0, metavar="S",
                   help="dense tensors get no update before step S, nonnegative; experts train from step 0 (default 0)")
    g.add_argument("--dense-every", type=int, default=1, metavar="N",
                   help="dense tensors update on 1 step in N, positive; gradients on other steps are discarded (default 1)")
    g = p.add_argument_group("artifacts")
    g.add_argument("--export", dest="export", action="store_true", default=False,
                   help="export a complete checkpoint at every validation and at the end into the run directory (default: no export)")
    g.add_argument("--no-export", dest="export", action="store_false", help="no exports (the default)")
    g.add_argument("--keep-exports", type=int, default=3, metavar="K", help="with --export: keep the newest K step exports, at least 1 (default 3)")
    g.add_argument("--run-name", default=None, metavar="LABEL", help="display label recorded in the report; the run directory is the identity")
    g.add_argument("--runs-dir", default=RUNS_DIR, metavar="DIR", help=f"parent of run directories (default {RUNS_DIR})")
    g.add_argument("--selections-dir", default=SELECTIONS_DIR, metavar="DIR", help=f"expert-selection cache (default {SELECTIONS_DIR})")
    g = p.add_argument_group("launch")
    g.add_argument("--gpus", default="all", metavar="all|i,j,...",
                   help="GPUs to use, as 'all' or comma-separated device indices; one rank per GPU (default all)")
    g.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any other recipe key with a YAML scalar, after the named options (repeatable)")
    g.add_argument("--unset", action="append", default=[], metavar="KEY", help="delete a recipe key (repeatable)")
    g.add_argument("--dry-run", action="store_true",
                   help="write the run directory (config.yaml, command.txt, the cached selection if any) and exit without scoring or training")
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.keep_exports < 1:
        parser.error(f"--keep-exports must be at least 1, got {args.keep_exports}")
    if args.dense_start_step < 0:
        parser.error(f"--dense-start-step must be nonnegative, got {args.dense_start_step}")
    if args.dense_every < 1:
        parser.error(f"--dense-every must be positive, got {args.dense_every}")

    # Library import chatter (torchao's skipped C++ extensions, the missing
    # Transformer Engine) belongs in the log, not on the terminal; it is held
    # until the run directory exists.
    import io
    import warnings

    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import torch
        from nemo_automodel.components.config.loader import load_yaml_config
    import_output = captured.getvalue() + "".join(warnings.formatwarning(w.message, w.category, w.filename, w.lineno) for w in caught)

    console = Console()
    t0 = time.monotonic()
    try:
        if not os.path.isfile(args.config):
            raise LaunchError(f"--config: {args.config} is not a file")
        if not os.path.isfile(TORCHRUN):
            raise LaunchError(f"{TORCHRUN} not found; launch from the repository root with the venv built")
        devices, ranks = parse_gpus(args.gpus, torch.cuda.device_count())
        cfg = load_yaml_config(args.config)
        sets = option_sets(args, cfg, ranks) + list(args.set)
        apply_overrides(cfg, sets, args.unset)
        policy = selection_policy(cfg)
        identity = selection_identity(cfg, ranks, policy)
        key = selection_key(identity)
        dataset_label = os.path.splitext(os.path.basename(str(cfg.dataset.path)))[0]
        recipe_label = os.path.splitext(os.path.basename(args.config))[0]
        run_dir = allocate(args.runs_dir, recipe_label, dataset_label)
        # The run's selection file: config.yaml names it before it exists; the
        # scoring job overrides the path with the bootstrap.
        selection_path = os.path.join(run_dir, "expert-selection.json")
        split_sets = [f"model.expert_split.scores={selection_path}"]
        if cfg.model.get("expert_split", None) is None:
            split_sets.insert(0, f"model.expert_split._target_={EXPERT_SPLIT_TARGET}")
        apply_overrides(cfg, split_sets, [])
        sets += split_sets
    except LaunchError as e:
        print(f"launch: {e}", file=sys.stderr)
        return 2

    console.say(f"run directory {run_dir}", phase=True)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        f.write(f"# resolved from {args.config} by deepseek.qat.launch; overrides: {sets} unset: {list(args.unset)}\n")
        yaml.safe_dump(cfg.to_yaml_dict(use_orig_values=True), f, sort_keys=False)
    environment = dict(ENVIRONMENT)
    if devices is not None:
        environment["CUDA_VISIBLE_DEVICES"] = devices
    env = dict(os.environ, **environment)
    env_text = "".join(f"{k}={v} " for k, v in environment.items())

    # Expert selection: cache hit, or a scoring job first.
    os.makedirs(args.selections_dir, exist_ok=True)
    cached = os.path.join(args.selections_dir, f"{key}.json")
    bootstrap_path = os.path.join(run_dir, "expert-selection-bootstrap.json")
    scoring = scoring_command(ranks, os.path.join(run_dir, "config.yaml"), bootstrap_path, policy, cached + ".tmp")
    train = command(ranks, step_arguments(args, run_dir))
    with open(os.path.join(run_dir, "command.txt"), "w", encoding="utf-8") as f:
        f.write(f"# expert selection key {key}: {json.dumps(identity, sort_keys=True)}\n")
        f.write(f"# scoring (on a cache miss): {env_text}{shlex.join(scoring)}\n")
        f.write(env_text + shlex.join(train) + "\n")
    hit = os.path.isfile(cached)
    console.say(f"expert selection {key}: {'cached' if hit else 'not cached; scoring ' + str(cfg.dataset.path) + ' at ' + str(ranks) + ' ranks'}"
                f" ({policy['per_rank']} per rank per layer, hash layers {policy['hash_per_rank']}, {policy['score_function']} score)", phase=True)
    if hit:
        shutil.copyfile(cached, selection_path)
    if args.dry_run:
        console.say(shlex.join(train))
        return 0
    log_path = os.path.join(run_dir, "log.txt")
    with open(log_path, "ab") as log:
        if import_output:
            log.write(f"# launcher import output\n{import_output}# end\n".encode())
            log.flush()
        if not hit:
            with open(bootstrap_path, "w", encoding="utf-8") as f:
                json.dump(bootstrap_selection(cfg, ranks), f)
            t1 = time.monotonic()
            code = run_child(scoring, env, log, console)
            if code != 0 or not os.path.isfile(cached + ".tmp"):
                console.say(f"expert selection FAILED (exit {code}); see {log_path}")
                console.say(failure_excerpt(log_path))
                return code or 1
            os.replace(cached + ".tmp", cached)
            shutil.copyfile(cached, selection_path)
            with open(cached, encoding="utf-8") as f:
                total = json.load(f).get("selected_total")
            console.say(f"expert selection done in {_elapsed(time.monotonic() - t1)}: {total} experts selected, cached as {cached}", phase=True)
        console.say(f"training: {shlex.join(train)}", phase=True)
        code = run_child(train, env, log, console, follow=os.path.join(run_dir, "progress.txt"))
    if code != 0:
        console.say(f"run FAILED (exit {code}) after {_elapsed(time.monotonic() - t0)}; see {log_path}")
        console.say(failure_excerpt(log_path))
    else:
        console.say(f"run complete in {_elapsed(time.monotonic() - t0)}: {run_dir}")
    return code


if __name__ == "__main__":
    sys.exit(main())
