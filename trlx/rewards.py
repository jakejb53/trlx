"""Built-in reward functions (SPEC 2.8) and the resolver for [rewards] entries.

Every reward has TRL's signature: `reward(completions, **kwargs) -> list of
float`, one score per completion. `completions` are strings (prompt-only
datasets) or conversational lists; `kwargs` carries `prompts` and every other
dataset column as lists aligned with `completions`. A built-in is a factory
`(where, args) -> reward`; `where` labels the config entry in errors and
`args` is the [rewards] table. Argument names are checked here so a typo
fails at startup, not on the first training step.

The function name is what TRL logs the per-reward mean under
(`rewards/<name>/mean`), so each factory names its closure after the entry.
"""

import difflib
import importlib
import importlib.util
import json
import os
import pathlib
import re
import string

from dataset.endpoint import DatasetError, Endpoint
from dataset.prompts import load as load_prompt
from trlx import TrlxError

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_PUNCTUATION = str.maketrans("", "", string.punctuation)


# Assistant text of one completion. A conversational completion is the list
# of messages the policy produced; its last assistant turn is the answer.
def completion_text(completion):
    if isinstance(completion, str):
        return completion
    for message in reversed(completion):
        if message.get("role") == "assistant":
            return message.get("content", "")
    return ""


# Text of one prompt, for judges. Conversational prompts are flattened to
# "role: content" lines so a rubric sees the whole exchange.
def prompt_text(prompt):
    if isinstance(prompt, str):
        return prompt
    return "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in prompt)


# Lowercase, punctuation removed, whitespace collapsed: the comparison form
# for reference_match so "42." and "42" agree.
def normalise(text):
    return " ".join(text.lower().translate(_PUNCTUATION).split())


# Argument check shared by the factories. `spec` maps each accepted name to
# True when required. Values are validated by the factory itself.
def _args(where, args, spec):
    if not isinstance(args, dict):
        raise TrlxError(f"{where}: args must be a table")
    unknown = sorted(set(args) - set(spec))
    if unknown:
        raise TrlxError(f"{where}: unknown args {', '.join(unknown)}; accepted: {', '.join(spec)}")
    missing = sorted(k for k, required in spec.items() if required and k not in args)
    if missing:
        raise TrlxError(f"{where}: missing args {', '.join(missing)}")


def _column(where, kwargs, column):
    if column not in kwargs:
        raise TrlxError(f"{where}: dataset has no column '{column}'; columns seen: {', '.join(sorted(kwargs))}")
    return kwargs[column]


# equals, contains, or fuzzy match against a dataset column after
# normalisation. fuzzy uses difflib's ratio against `threshold`.
def reference_match(where, args):
    _args(where, args, {"column": True, "mode": True, "threshold": False})
    column, mode = args["column"], args["mode"]
    if not isinstance(column, str):
        raise TrlxError(f"{where}: column must be a dataset column name")
    if mode not in ("equals", "contains", "fuzzy"):
        raise TrlxError(f"{where}: mode must be equals, contains, or fuzzy, got {mode!r}")
    threshold = args.get("threshold")
    if mode == "fuzzy" and not isinstance(threshold, (int, float)):
        raise TrlxError(f"{where}: fuzzy mode requires a numeric threshold in [0, 1]")

    def reward(completions, **kwargs):
        references = _column(where, kwargs, column)
        scores = []
        for completion, reference in zip(completions, references):
            got, want = normalise(completion_text(completion)), normalise(str(reference))
            if mode == "equals":
                hit = got == want
            elif mode == "contains":
                hit = want in got
            else:
                hit = difflib.SequenceMatcher(None, got, want).ratio() >= threshold
            scores.append(1.0 if hit else 0.0)
        return scores

    reward.__name__ = "reference_match"
    return reward


# Pattern match on the completion. With `group` and `column`, that capture
# group must equal the column value (after normalisation) for a score of 1.
def regex(where, args):
    _args(where, args, {"pattern": True, "group": False, "column": False})
    try:
        pattern = re.compile(args["pattern"], re.DOTALL)
    except (re.error, TypeError) as e:
        raise TrlxError(f"{where}: invalid pattern: {e}")
    group, column = args.get("group"), args.get("column")
    if (group is None) != (column is None):
        raise TrlxError(f"{where}: group and column must be supplied together to compare a regex "
                        "capture with a dataset column; add the missing argument, or omit both "
                        "to reward any pattern match")
    if group is not None and (type(group) is not int or group < 0):
        raise TrlxError(f"{where}: group must be a nonnegative integer")
    if column is not None and not isinstance(column, str):
        raise TrlxError(f"{where}: column must be a dataset column name")
    if group is not None and group > pattern.groups:
        raise TrlxError(f"{where}: pattern has {pattern.groups} groups, group {group} does not exist")

    def reward(completions, **kwargs):
        references = _column(where, kwargs, column) if column is not None else [None] * len(completions)
        scores = []
        for completion, reference in zip(completions, references):
            m = pattern.search(completion_text(completion))
            if m is None:
                scores.append(0.0)
            elif group is None:
                scores.append(1.0)
            else:
                scores.append(1.0 if normalise(m.group(group) or "") == normalise(str(reference)) else 0.0)
        return scores

    reward.__name__ = "regex"
    return reward


# Fraction of required phrases present minus fraction of forbidden phrases
# present, case-insensitive; in [-1, 1]. An empty list contributes 0.
def phrases(where, args):
    _args(where, args, {"required": False, "forbidden": False})
    for key in ("required", "forbidden"):
        values = args.get(key, [])
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise TrlxError(f"{where}: {key} must be a list of strings")
    required = [p.lower() for p in args.get("required", [])]
    forbidden = [p.lower() for p in args.get("forbidden", [])]
    if not required and not forbidden:
        raise TrlxError(f"{where}: give required or forbidden phrases")

    def reward(completions, **kwargs):
        scores = []
        for completion in completions:
            text = completion_text(completion).lower()
            good = sum(p in text for p in required) / len(required) if required else 0.0
            bad = sum(p in text for p in forbidden) / len(forbidden) if forbidden else 0.0
            scores.append(good - bad)
        return scores

    reward.__name__ = "phrases"
    return reward


# 1 when the whole stripped completion parses as JSON and, with `keys`, is
# an object carrying every listed key. No extraction from surrounding prose:
# a model that wraps JSON in text can be scored with `regex` instead.
def json_valid(where, args):
    _args(where, args, {"keys": False})
    keys = args.get("keys", [])

    def reward(completions, **kwargs):
        scores = []
        for completion in completions:
            try:
                value = json.loads(completion_text(completion).strip())
            except ValueError:
                scores.append(0.0)
                continue
            if keys and not (isinstance(value, dict) and all(k in value for k in keys)):
                scores.append(0.0)
            else:
                scores.append(1.0)
        return scores

    reward.__name__ = "json_valid"
    return reward


# 1 inside [low, high] in tokens or words; outside, a linear falloff that
# reaches 0 one window width away. `tokens` needs `tokenizer`, a path.
def length_window(where, args):
    _args(where, args, {"unit": True, "low": True, "high": True, "tokenizer": False})
    unit, low, high = args["unit"], args["low"], args["high"]
    if unit not in ("tokens", "words"):
        raise TrlxError(f"{where}: unit must be tokens or words, got {unit!r}")
    if not (isinstance(low, int) and isinstance(high, int) and 0 <= low < high):
        raise TrlxError(f"{where}: need integers 0 <= low < high, got low={low!r} high={high!r}")
    if (unit == "tokens") != ("tokenizer" in args):
        raise TrlxError(f"{where}: tokenizer is required with unit = tokens and not accepted otherwise")
    width = high - low
    if unit == "tokens":
        from transformers import AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(args["tokenizer"])
        except OSError as e:
            raise TrlxError(f"{where}: cannot load tokenizer '{args['tokenizer']}': {e}")
        count = lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])  # noqa: E731
    else:
        count = lambda text: len(text.split())  # noqa: E731

    def reward(completions, **kwargs):
        scores = []
        for completion in completions:
            n = count(completion_text(completion))
            distance = low - n if n < low else n - high if n > high else 0
            scores.append(max(0.0, 1.0 - distance / width))
        return scores

    reward.__name__ = "length_window"
    return reward


# Scores from an OpenAI-compatible endpoint. The rubric is the system
# message; the user message carries the prompt and the completion. The first
# number in the reply is the score. A reply with no number is rejected by the
# endpoint client and retried; when its retries are exhausted the request is
# dropped and the completion is unscored (None) (SPEC 2.8). No substitute score is used.
def llm_judge(where, args, *, progress=None, rubric_text=None):
    if "rubric" in args:
        raise TrlxError(f"{where}: rubric was removed; save it in a .prompt file and set rubric_file")
    _args(
        where,
        args,
        {"url": True, "model": True, "rubric_file": True, "timeout": True, "retries": True, "concurrency": True,
         "api_key": False, "max_tokens": False},
    )
    # api_key names an environment variable, never holds the key: the run
    # config is snapshotted into every run directory and is the operator's to
    # commit. The variable may come from .env (dataset/env.py) or the real
    # environment.
    api_key = None
    if "api_key" in args and not isinstance(args["api_key"], str):
        raise TrlxError(f"{where}: api_key must name an environment variable")
    if not isinstance(args["rubric_file"], str) or not args["rubric_file"].strip():
        raise TrlxError(f"{where}: rubric_file must name an operator-authored .prompt file")
    # Config preparation supplies the reviewed contents; direct factory callers must load a file too.
    if rubric_text is None:
        try:
            rubric_text = load_prompt(args["rubric_file"], allowed=None)
        except DatasetError as error:
            raise TrlxError(f"{where}: {error}; use llm-judge.prompt.example as authoring guidance") from error
    if args.get("api_key"):
        api_key = os.environ.get(args["api_key"])
        if not api_key:
            raise TrlxError(f"{where}: api_key names an unset or empty environment variable; "
                            "set that variable to the credential, or supply the name of a populated "
                            "variable; do not supply the credential itself")
    try:
        endpoint = Endpoint(args["url"], args["model"], api_key, args["timeout"], args["retries"])
    except DatasetError as e:
        raise TrlxError(f"{where}: {e}")
    rubric, concurrency, max_tokens = rubric_text, args["concurrency"], args.get("max_tokens")
    if not isinstance(concurrency, int) or concurrency < 1:
        raise TrlxError(f"{where}: concurrency must be a positive integer")

    # Keep the worker's reporter for later training batches; resolution finishes
    # before this callable performs any judge requests.
    def reward(completions, prompts=None, **kwargs):
        prompts = prompts if prompts is not None else [""] * len(completions)
        requests = [
            [
                {"role": "system", "content": rubric},
                {"role": "user", "content": f"Prompt:\n{prompt_text(p)}\n\nResponse:\n{completion_text(c)}"},
            ]
            for p, c in zip(prompts, completions)
        ]
        try:
            replies = endpoint.complete_many(requests, concurrency, max_tokens, progress=progress,
                                             label=f"{where} judge requests", accept=_judge_number)
        except DatasetError as e:
            raise TrlxError(f"{where}: {e}")
        # Every reply that arrived passed _judge_number, so it holds a number. None is a
        # request the client dropped after its retries: that completion is unscored.
        return [None if reply is None else float(_NUMBER.search(reply).group()) for reply in replies]

    reward.__name__ = "llm_judge"
    return reward


# Prose judgement by a frozen local chat model: the operator's prompt (a
# .prompt file with one {text} placeholder) goes in a user message, and the
# model's answer, read from the first assistant token over its single "Yes" and
# "No" tokens, is a pass/fail gate: 0 for Yes (P(Yes) >= P(No)), -1 for No. A
# gate, not a grade, so fluency never outweighs the rule rewards' defects.
# Deterministic, no endpoint.
# Weights load at resolution, on CPU, so a bad model fails at startup; they move
# to the calling rank's GPU on first use. An empty completion is unscored (None).
def fluency(where, args, *, prompt_text=None):
    _args(where, args, {"model": True, "prompt_file": True, "dtype": True, "batch_size": True})
    from collections.abc import Mapping

    import torch
    from transformers import AutoTokenizer

    from dataset.prompts import fill
    from trlx import model as model_mod
    from trlx.config import ModelSpec

    if not isinstance(args["model"], str):
        raise TrlxError(f"{where}: model must be a chat model path or HF id")
    if not isinstance(args["prompt_file"], str) or not args["prompt_file"].strip():
        raise TrlxError(f"{where}: prompt_file must name an operator-authored .prompt file with a {{text}} placeholder")
    if not isinstance(args["dtype"], str) or not isinstance(getattr(torch, args["dtype"], None), torch.dtype):
        raise TrlxError(f"{where}: dtype '{args['dtype']}' is not a torch dtype name (e.g. bfloat16, float32)")
    batch_size = args["batch_size"]
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise TrlxError(f"{where}: batch_size must be a positive integer")
    # Config preparation supplies the reviewed contents; direct callers load the file.
    if prompt_text is None:
        try:
            prompt_text = load_prompt(args["prompt_file"], required=("text",), allowed=("text",))
        except DatasetError as error:
            raise TrlxError(f"{where}: {error}") from error
    try:
        tokenizer = AutoTokenizer.from_pretrained(args["model"])
        scorer = model_mod.load_model(ModelSpec(args["model"], args["dtype"], None, None), model_mod.CAUSAL)
    except (OSError, ValueError) as e:
        raise TrlxError(f"{where}: cannot load scorer model '{args['model']}': {e}")
    except TrlxError as e:
        raise TrlxError(f"{where}: {e}")
    if not tokenizer.chat_template:
        raise TrlxError(f"{where}: scorer '{args['model']}' has no chat template; choose an instruction-tuned chat model")
    answers = [tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No")]
    if any(len(ids) != 1 for ids in answers) or answers[0] == answers[1]:
        raise TrlxError(f"{where}: scorer tokenizer must encode Yes and No as single distinct tokens, got {answers}")
    answer_ids = [ids[0] for ids in answers]
    # Only the answer position's logits are needed: run the decoder for hidden
    # states and apply the output head to that one position per row, instead of
    # materialising batch x length x vocabulary logits.
    decoder, head = scorer.get_decoder(), scorer.get_output_embeddings()
    if decoder is None or head is None:
        raise TrlxError(f"{where}: scorer '{args['model']}' exposes no decoder and output head; "
                        "choose a causal chat model")
    scorer.eval().requires_grad_(False)

    # Token ids of the chat-templated question, ending where the answer starts.
    def question_ids(text):
        encoded = tokenizer.apply_chat_template([{"role": "user", "content": fill(prompt_text, text=text)}],
                                                add_generation_prompt=True, tokenize=True)
        return list(encoded["input_ids"] if isinstance(encoded, Mapping) else encoded)

    # P(Yes) for each text, one right-padded batch at a time; each row's answer
    # distribution is read at its own last real position.
    def p_yes(texts):
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        if next(scorer.parameters()).device != device:
            scorer.to(device)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else answer_ids[1]
        results = []
        for offset in range(0, len(texts), batch_size):
            ids = [question_ids(text) for text in texts[offset:offset + batch_size]]
            width = max(len(row) for row in ids)
            input_ids = torch.tensor([row + [pad] * (width - len(row)) for row in ids], device=device)
            mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids], device=device)
            last = torch.tensor([len(row) - 1 for row in ids], device=device)
            with torch.inference_mode():
                hidden = decoder(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state
                logits = head(hidden[torch.arange(len(ids), device=device), last])
                # Any final logit transform a model applies (scaling, softcapping) is
                # monotonic, so it cannot change which of Yes and No is larger.
                pair = logits[:, answer_ids].float()
                results.extend(torch.softmax(pair, dim=1)[:, 0].tolist())
        return results

    def reward(completions, **kwargs):
        texts = [completion_text(c) for c in completions]
        scored = [i for i, text in enumerate(texts) if text.strip()]
        scores = [None] * len(texts)
        for i, p in zip(scored, p_yes([texts[i] for i in scored])):
            scores[i] = 0.0 if p >= 0.5 else -1.0
        # A failed gate marks the whole completion in the completions display (SPEC 2.4).
        report = kwargs.get("log_extra")
        if report is not None:
            report("fluency.spans", [[[0, len(text)]] if score == -1.0 else [] for text, score in zip(texts, scores)])
        return scores

    reward.__name__ = "fluency"
    return reward


EMPTY_COMPLETION = "empty_completion"


# Placeholder column for the empty-completion rule. The function itself scores
# 0.0 everywhere; EmptyCompletionRule overwrites the column once every reward in
# the group is known, so the value TRL logs and sums is the penalty applied.
def empty_completion(where, args):
    _args(where, args, {})

    def reward(completions, **kwargs):
        return [0.0] * len(completions)

    reward.__name__ = EMPTY_COMPLETION
    return reward


# Trainer mixin for GRPO and RLOO. An empty completion (blank after stripping)
# takes the lowest weighted total among the scorable non-empty completions of
# its group, so its advantage is never positive and it never scores below that
# worst sibling. A group with no such sibling puts its empty completions at 0,
# giving them equal totals. Exactness depends on the advantage being computed
# from these weighted totals with nothing added afterwards; config rejects the
# settings where TRL adds a term later (RLOO beta, normalize_then_sum).
class EmptyCompletionRule:
    # Position of the empty_completion entry in reward_funcs, set by with_empty_completion_rule.
    _empty_completion_index = None

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        import torch
        from accelerate.utils import gather

        # TRL returns rewards gathered from every process, so whole groups are
        # present; gathering the local empty flags the same way keeps rows aligned.
        rewards_per_func = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
        device = rewards_per_func.device
        local = torch.tensor([not completion_text(c).strip() for c in completions], dtype=torch.int32, device=device)
        empty = gather(local).bool()

        column = self._empty_completion_index
        weights = self.reward_weights.to(device)
        group_size = self.num_generations if self.model.training else self.num_generations_eval
        # Every other reward's weighted total, formed as TRL forms it (nansum: a
        # None score counts 0). A row is scorable when some other reward scored
        # it; the placeholder column must not make TRL's unscorable rows scorable.
        others = [i for i in range(rewards_per_func.shape[1]) if i != column]
        scores = rewards_per_func[:, others]
        totals = (scores * weights[others].unsqueeze(0)).nansum(dim=1)
        unscorable = torch.isnan(scores).all(dim=1)
        candidates = (~unscorable & ~empty).view(-1, group_size)
        lowest = torch.where(candidates, totals.view(-1, group_size), torch.inf).min(dim=1).values
        target = torch.where(torch.isinf(lowest), 0.0, lowest).repeat_interleave(group_size)
        # Empty rows: the value that brings their total to the target. Other rows:
        # 0, or NaN where TRL would treat the row as unscorable (zero advantage).
        rest = torch.where(unscorable, torch.nan, 0.0)
        rewards_per_func[:, column] = torch.where(empty, (target - totals) / weights[column], rest)
        return rewards_per_func


# `trainer_cls` with the empty-completion rule when `entries` declare it.
# Config admits at most one such entry, at its default weight.
def with_empty_completion_rule(trainer_cls, entries):
    positions = [i for i, entry in enumerate(entries) if entry.spec == EMPTY_COMPLETION]
    if not positions:
        return trainer_cls
    return type(f"EmptyCompletion{trainer_cls.__name__}", (EmptyCompletionRule, trainer_cls),
                {"__module__": __name__, "_empty_completion_index": positions[0]})


# Endpoint reply check for llm_judge: a reply must contain a number to score.
def _judge_number(reply):
    if _NUMBER.search(reply.content) is None:
        return f"judge reply has no number: {reply.content[:200]!r}"
    return None


BUILTINS = {
    "reference_match": reference_match,
    "regex": regex,
    "phrases": phrases,
    "json_valid": json_valid,
    "length_window": length_window,
    "llm_judge": llm_judge,
    "fluency": fluency,
    EMPTY_COMPLETION: empty_completion,
}


# Turns config.RewardEntry values into what GRPOTrainer/RLOOTrainer accept:
# callables, or a model path string for TRL to load. Resolution order for a
# bare string: trlx built-in, trl.rewards name, module:function or
# path.py:function, else a model path. trl.rewards factories (get_*) take
# their keyword arguments from the {name, args} form.
def resolve(entries, *, progress=None):
    import trl.rewards

    funcs = []
    for i, entry in enumerate(entries):
        where = f"[rewards].funcs[{i}] '{entry.spec}'"
        name, args = entry.spec, entry.args
        # Only the endpoint-backed factory needs the worker's progress reporter.
        if name == "llm_judge":
            funcs.append(llm_judge(where, args or {}, progress=progress, rubric_text=entry.prompt_text))
        elif name == "fluency":
            funcs.append(fluency(where, args or {}, prompt_text=entry.prompt_text))
        elif name in BUILTINS:
            funcs.append(BUILTINS[name](where, args or {}))
        elif hasattr(trl.rewards, name):
            target = getattr(trl.rewards, name)
            if args is None:
                funcs.append(target)
            else:
                try:
                    funcs.append(target(**args))
                except TypeError as e:
                    raise TrlxError(f"{where}: trl.rewards.{name} rejected args: {e}")
        elif args is not None:
            raise TrlxError(f"{where}: args are only for trlx built-ins or trl.rewards factories")
        elif ":" in name:
            funcs.append(_import_function(where, name))
        else:
            funcs.append(name)
    return funcs


# `module:function` via the import system, `path.py:function` from a file.
def _import_function(where, spec):
    target, _, attr = spec.rpartition(":")
    if target.endswith(".py"):
        path = pathlib.Path(target)
        if not path.is_file():
            raise TrlxError(f"{where}: no such file {target}")
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(module_spec)
        try:
            module_spec.loader.exec_module(module)
        except Exception as e:  # noqa: BLE001 - operator code; report, do not trace
            raise TrlxError(f"{where}: {target} failed to import: {type(e).__name__}: {e}")
    else:
        try:
            module = importlib.import_module(target)
        except Exception as e:  # noqa: BLE001 - operator code; report, do not trace
            raise TrlxError(f"{where}: cannot import module {target}: {type(e).__name__}: {e}")
    func = getattr(module, attr, None)
    if not callable(func):
        raise TrlxError(f"{where}: {target} has no function {attr}")
    return func
