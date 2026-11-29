"""Generation samples for RL runs: collected on the worker, rendered by the supervisor.

TRL keeps the latest generation batch (prompts, completions, per-function rewards,
advantages, and columns supplied by reward functions) in trainer buffers and can
print them as a table. trlx reads the same buffers and sends them as one typed
event, so the supervisor owns the layout and knows the terminal width.
"""

import math
import textwrap

from trlx import TrlxError

# A reward function reports the character ranges it matched by passing
# log_extra("<its name>.spans", ranges), one list of [start, end] per completion.
SPAN_SUFFIX = ".spans"
# Width of the plain rendering kept in log.txt, where no terminal exists to measure.
LOG_WIDTH = 160
# What replaces the placeholders where reverse video is unavailable.
_BRACKETS = ("⟦", "⟧")
# Private-use placeholders for a flagged range. Each occupies one column while
# wrapping, exactly like the brackets that replace it when colour is unavailable.
_OPEN, _CLOSE = "", ""


# Inserts the placeholders around the union of `spans` so overlapping reports
# from several reward functions mark the text once.
def _mark(text, spans):
    merged = []
    for start, end in sorted((max(0, int(s)), min(len(text), int(e))) for s, e in spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    for start, end in reversed(merged):
        text = text[:start] + _OPEN + text[start:end] + _CLOSE + text[end:]
    return text


# Wraps to `width` keeping the text's own line breaks. A flagged range that
# crosses a wrap is closed at the line end and reopened on the next line, so a
# highlight never spills into the other column.
def _wrap(text, width):
    lines, flagged = [], False
    for paragraph in text.split("\n"):
        for line in textwrap.wrap(paragraph, width, replace_whitespace=False, drop_whitespace=True) or [""]:
            opened = flagged
            flagged = line.rfind(_OPEN) > line.rfind(_CLOSE) if (_OPEN in line or _CLOSE in line) else flagged
            lines.append((_OPEN if opened else "") + line + (_CLOSE if flagged else ""))
    return lines


# The side-by-side body of one sample: a heading row, then the prompt and the
# completion wrapped into two columns sharing `width`. `marks` is the pair of
# strings that open and close a flagged range of the completion.
def _columns(prompt, completion, spans, heading, width, marks):
    left = max(20, (width - 3) // 2)
    right = max(20, width - 3 - left)
    prompt = _wrap(prompt, left)
    completion = _wrap(_mark(completion, spans), right)
    out = [f"{'Prompt':<{left}} | {heading}"]
    # Both columns are bottom-aligned: the shorter one is padded with blank lines
    # at the top, so the prompt's ending sits beside the completion it leads into
    # and the completion's last line sits just above the result line.
    height = max(len(prompt), len(completion))
    prompt = [""] * (height - len(prompt)) + prompt
    completion = [""] * (height - len(completion)) + completion
    for a, b in zip(prompt, completion):
        out.append(f"{a:<{left}} | {b}".replace(_OPEN, marks[0]).replace(_CLOSE, marks[1]).rstrip())
    return out


# One generated-KTO completion (SPEC 2.12) once its label is decided, as plain
# text for kto-labelled.txt: the two columns, one line with the gate results,
# then the judge's whole reasoning and reply. `row` is a kto-labelled.jsonl row;
# `spans` are the ranges the rules reported for its completion. A row judged
# more than once (it has `judge_votes`) shows the share of Yes verdicts, then
# every reasoning and reply numbered in request order; a row with differing
# verdicts has no label.
def render_labelled(heading, row, spans, width=LOG_WIDTH):
    out = ["-" * width]
    out.extend(_columns(row["prompt"], row["completion"], spans, heading, width, _BRACKETS))
    label = "none (left out)" if row["label"] is None else "desirable" if row["label"] else "undesirable"
    judge = row["judge"] or "not asked"
    votes = row.get("judge_votes")
    if votes:
        judge = f"{judge} {row['judge_yes']:.3f} ({votes.count('Yes')} of {len(votes)} Yes)"
    out.append(f"label {label}  finish {row['finish_reason']}  "
               f"rules {', '.join(row['rules']) or 'none'}  judge {judge}")
    # One (reasoning, reply) pair per judge request; a single-vote row holds plain strings.
    pairs = (list(zip(row["judge_reasoning"], row["judge_reply"])) if votes
             else [(row["judge_reasoning"], row["judge_reply"])])
    for number, pair in enumerate(pairs, 1):
        suffix = f" {number}" if votes else ""
        for name, text in zip(("Judge reasoning", "Judge reply"), pair):
            if text:
                out.append(f"{name}{suffix}:")
                out.extend("  " + line for line in _wrap(text, width - 2))
    return "\n".join(out) + "\n"


# Two text columns sharing `width`, then one line of scores, for each sample.
# Flagged ranges are reverse video with `color`, bracketed without it. A batch
# not shown again (`skipped`, the step that showed it) renders as one line saying so.
def render(step, samples, width, *, color, skipped=None):
    if skipped is not None:
        return f"Generations at step {step}: not shown; identical to the batch shown at step {skipped}"
    marks = ("\x1b[7m", "\x1b[27m") if color else _BRACKETS
    out = [f"Generations at step {step}: {len(samples)} shown"]
    for number, sample in enumerate(samples, 1):
        out.append("-" * width)
        out.extend(_columns(sample["prompt"], sample["completion"], sample["spans"], f"Completion {number}",
                            width, marks))
        scores = [f"{name} {value:+.2f}" if value is not None else f"{name} n/a" for name, value in sample["scores"].items()]
        for key in ("total", "advantage"):
            if sample.get(key) is not None:
                scores.append(f"{key} {sample[key]:+.2f}")
        scores += [f"{name}={value}" for name, value in sample["extra"].items()]
        out.append("  ".join(scores))
    out.append("-" * width)
    return "\n".join(out)


# None for a missing or non-finite number: JSON cannot carry NaN to the supervisor.
def _number(value):
    return float(value) if value is not None and math.isfinite(value) else None


# The callback is created lazily so help and config commands do not import transformers.
def callback_class():
    from transformers import TrainerCallback

    class CompletionsCallback(TrainerCallback):
        # `limit` is num_completions_to_print; None shows the whole generation batch.
        def __init__(self, events, limit):
            self.events = events
            self.limit = limit
            self.trainer = None
            # The last batch shown, as (prompts, completions), and the step it was shown at.
            self.sent = None
            self.sent_step = None

        # trlx takes over from TRL's own table. The buffers are trainer internals,
        # not a public interface, so their absence is reported here, by name.
        def bind(self, trainer):
            logs = getattr(trainer, "_logs", None)
            needed = {"prompt", "completion", "rewards", "advantages", "extra"}
            if not isinstance(logs, dict) or not needed <= set(logs):
                raise TrlxError("--log-completions: this trainer does not expose generation buffers "
                                f"({', '.join(sorted(needed))}); the installed TRL differs from the one trlx "
                                "was written against. Run without --log-completions.")
            trainer.log_completions = False
            self.trainer = trainer

        # Runs inside Trainer.log, while the buffers still hold the batch just scored.
        # A batch is shown once, identified by its prompts and completions together:
        # a collapsed policy can repeat identical completions for new prompts, and
        # those are new batches. A repeat (the final summary log, or a batch reused
        # across steps) is reported as not shown, so the gap is never silent.
        def on_log(self, args, state, control, logs=None, **kwargs):
            buffers = self.trainer._logs
            completions = list(buffers["completion"])
            if not completions:
                return
            prompts, advantages = list(buffers["prompt"]), list(buffers["advantages"])
            if (prompts, completions) == self.sent:
                self._send({"kind": "completions", "step": state.global_step, "samples": [],
                            "skipped": self.sent_step,
                            "message": render(state.global_step, [], LOG_WIDTH, color=False, skipped=self.sent_step)})
                return
            self.sent, self.sent_step = (prompts, completions), state.global_step
            rewards = {name: list(values) for name, values in buffers["rewards"].items()}
            extra = {name: list(values) for name, values in buffers["extra"].items()}
            weights = getattr(self.trainer, "reward_weights", None)
            names = list(getattr(self.trainer, "reward_func_names", []))
            samples = []
            for index in range(len(completions) if self.limit is None else min(self.limit, len(completions))):
                scores = {name: _number(values[index]) for name, values in rewards.items() if index < len(values)}
                total = None
                if weights is not None and names and all(name in scores for name in names):
                    total = sum(float(weight) * scores[name] for weight, name in zip(weights, names)
                                if scores[name] is not None)
                samples.append({
                    "prompt": prompts[index] if isinstance(prompts[index], str) else str(prompts[index]),
                    "completion": completions[index] if isinstance(completions[index], str) else str(completions[index]),
                    "scores": scores, "total": total,
                    "advantage": _number(advantages[index]) if index < len(advantages) else None,
                    "spans": [span for name, values in extra.items() if name.endswith(SPAN_SUFFIX) and index < len(values)
                              for span in values[index]],
                    "extra": {name: str(values[index]) for name, values in extra.items()
                              if not name.endswith(SPAN_SUFFIX) and index < len(values)},
                })
            self._send({"kind": "completions", "step": state.global_step, "samples": samples,
                        "message": render(state.global_step, samples, LOG_WIDTH, color=False)})

        # Typed event to the supervisor, or plain text when running without one.
        def _send(self, event):
            if self.events is not None:
                self.events(event)
            else:
                print(event["message"], flush=True)

    return CompletionsCallback
