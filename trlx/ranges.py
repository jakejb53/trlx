"""[ranges]: parsing, and the per-row cells both renderers display.

Stdlib only. `trlx show` reads [ranges] from a run's config.toml snapshot
through this module with tomllib alone, so it must not import config.py
(which imports torch and peft). config.py imports `parse` from here instead;
this is the one place the [ranges] shape is validated.
"""

import dataclasses

from trlx import TrlxError


# Validates a [ranges] table into {metric: (low, high)} in file order. The key
# order is the display column order, so a dict (insertion-ordered) is the
# right container.
def parse(path, table):
    if not table:
        raise TrlxError(f"{path}: [ranges] must name at least one metric")
    ranges = {}
    for metric, bounds in table.items():
        ok = isinstance(bounds, list) and len(bounds) == 2 and all(_is_number(b) for b in bounds)
        if not ok:
            raise TrlxError(f"{path}: [ranges].{metric} must be [low, high], got {bounds!r}")
        low, high = bounds
        if not low < high:
            raise TrlxError(f"{path}: [ranges].{metric} needs low < high, got [{low}, {high}]")
        ranges[metric] = (float(low), float(high))
    return ranges


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# Each method's (training, evaluation) headline pair, each as (metric key, recap
# label): line displays always show it with Baseline Δ, and evaluation reports
# chart it. RL losses are mostly beta × KL and rise as the policy moves, so grpo
# and rloo report reward instead. The kto loss is a sigmoid of beta × log-ratio:
# near the reference it stays at half the class weights, so it shows the class
# mix, not learning; kto reports the reward margin (chosen minus rejected implied
# reward) instead. That margin is implied by the policy on labelled rows, not a
# measured reward, hence its own label. Kept here, not on trainers.Method,
# because `trlx show` must not import trl.
_LOSS_HEADLINE = (("loss", "Training loss"), ("eval_loss", "Evaluation loss"))
_REWARD_HEADLINE = (("reward", "Training reward"), ("eval_reward", "Evaluation reward"))
_MARGIN_HEADLINE = (("rewards/margins", "Training reward margin"),
                    ("eval_rewards/margins", "Evaluation reward margin"))
_HEADLINES = {"grpo": _REWARD_HEADLINE, "rloo": _REWARD_HEADLINE, "kto": _MARGIN_HEADLINE}


def headline(method):
    return _HEADLINES.get(method, _LOSS_HEADLINE)


# The headline pair's metric keys alone, as render_lines.Stream takes them.
def headline_keys(method):
    return tuple(key for key, _ in headline(method))


# Metrics a method's line display shows without a [ranges] entry, besides its
# headline pair. The kto margin shows the two classes moving apart; entropy is
# the logged value that shows the model changing as a whole, so a kto run must
# not depend on configuration to show it.
_ALWAYS_SHOWN = {"kto": ("entropy", "eval_entropy")}


# The [ranges] table the line display uses: the method's always-shown metrics
# first, then the configured ones. An always-shown metric the operator did not
# configure has no bounds, so it is never marked out of range; a configured one
# keeps its bounds and its place.
def line_table(method, range_table):
    unbounded = (float("-inf"), float("inf"))
    return {**{name: unbounded for name in _ALWAYS_SHOWN.get(method, ()) if name not in range_table},
            **range_table}


# One metric's display cell for one record. `value` is None when the record
# does not carry the metric (an eval record has no `loss`, a train record no
# `eval_loss`). `change` is the difference from the previous record that
# carried the metric, None for the first occurrence. `out_of_range` is judged
# against [ranges] only when a value is present.
@dataclasses.dataclass(frozen=True)
class Cell:
    value: float | None
    change: float | None
    out_of_range: bool


# One displayed row: the record's progress fields plus a Cell per [ranges]
# metric, in [ranges] order. `discarded` and `warmup` mirror the record's
# optional flags: this step's update was skipped by --discard-grad-norm-above,
# or its logged learning rate was a warmup rate.
@dataclasses.dataclass(frozen=True)
class Row:
    step: int
    max_steps: int
    epoch: float
    num_train_epochs: float
    eval: bool
    cells: dict
    discarded: bool = False
    warmup: bool = False
    # The record's masked_loss_weight: the weight its loss was computed with, in a
    # run whose weight decays. None for every other record.
    masked_loss_weight: float | None = None


# Turns metric records (metrics.read) into Rows. The change column compares
# against the previous *logged* value of the metric across rows, not the
# previous row, so a train metric's change is never computed against an eval
# row that lacks it. Values are read from the record's `log` dict, which is
# the trainer's own output; a metric absent from [ranges] is not displayed.
def evaluate(records, ranges):
    previous = {}
    rows = []
    for rec in records:
        cells = {}
        for metric, (low, high) in ranges.items():
            raw = rec["log"].get(metric)
            if raw is None:
                cells[metric] = Cell(None, None, False)
                continue
            value = float(raw)
            change = value - previous[metric] if metric in previous else None
            previous[metric] = value
            cells[metric] = Cell(value, change, not low <= value <= high)
        rows.append(Row(rec["step"], rec["max_steps"], rec["epoch"], rec["num_train_epochs"], rec["eval"], cells,
                        rec.get("discarded", False), rec.get("warmup", False), rec.get("masked_loss_weight")))
    return rows
