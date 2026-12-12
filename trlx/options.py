"""Typed, discoverable CLI overrides; absent options never replace config values."""

import argparse
import dataclasses
import enum
import math
import re
import textwrap
import types
import typing

from dataset.cli_parser import ArgumentParser


# Parser and startup review share override names, types, descriptions, and the
# CLI shape (see shape()) so the review can render a value back as a valid fragment.
@dataclasses.dataclass(frozen=True)
class Setting:
    flag: str
    key: str
    hint: object
    description: str
    shape: str = "scalar"


# Transformers fields holding nested structures that natively accept a JSON
# file path: the CLI carries that path; the table form stays available in run.toml.
PATH_FIELDS = frozenset({"deepspeed", "fsdp_config", "accelerator_config"})

# Integer and float literals as typed on the command line; any other token is text.
_INT = re.compile(r"[+-]?\d+\Z")
_FLOAT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\Z")


# Preserve paragraphs/examples while bounding help to a normal terminal width.
class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    # Long option names get their own line instead of squeezing descriptions.
    def __init__(self, prog):
        super().__init__(prog, max_help_position=34, width=100)

    # Preserve example indentation while wrapping prose paragraphs for terminals.
    # Hyphens never break: prose names options like --replay-fraction, which must stay copyable.
    def _fill_text(self, text, width, indent):
        return "\n".join(indent + line if line.startswith("  ") else
                         textwrap.fill(line, width, initial_indent=indent, subsequent_indent=indent,
                                       break_on_hyphens=False)
                         for line in text.splitlines())


# argparse checks an option's token count before its action runs, so a fixed-form
# option (KEY VALUE, METRIC LOW HIGH, LOW HIGH) given an old TOML table or array as
# its only token, or any other wrong count, would get the generic "expected N
# arguments". Actions defining form() get that form named instead. Subparsers
# inherit this class through add_subparsers, like the shared help-on-error parser.
class Parser(ArgumentParser):
    def _match_argument(self, action, arg_strings_pattern):
        try:
            return super()._match_argument(action, arg_strings_pattern)
        except argparse.ArgumentError:
            form = getattr(action, "form", None)
            if form is None:
                raise
            # The pattern marks the remaining tokens A (value-like) or O (option-like); a
            # fixed-count option may take either, so both count as given, up to a "--".
            given = len(re.match("[AO]*", arg_strings_pattern).group())
            raise argparse.ArgumentError(action, f"{form()}; got {given}") from None


# The type's alternatives decide how a token is typed and how the option is shaped.
def _alternatives(hint):
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        return typing.get_args(hint)
    return (hint,)


# Alternatives other than None: the input to the shape decision.
def _non_null(hint):
    return [item for item in _alternatives(hint) if item is not type(None)]


# Alternatives whose tokens are taken literally: str, enums (the library maps
# names to members), Literal choices, and untyped Any.
def _literal(item):
    return (item is str or item is typing.Any or typing.get_origin(item) is typing.Literal
            or isinstance(item, type) and issubclass(item, enum.Enum))


# One token typed by a field's alternatives. The shell is the only quoting
# layer: a string alternative takes the token literally, including a leading
# double quote. Bool, int, and float alternatives are tried first so a union
# such as int | str still yields the number the config loader would produce.
# "None" retains the config loader's explicit spelling for nullable fields.
def _typed(raw, alternatives, label):
    if raw == "None" and type(None) in alternatives:
        return raw
    if bool in alternatives and raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    if int in alternatives and _INT.match(raw):
        return int(raw)
    if float in alternatives and _FLOAT.match(raw):
        return float(raw)
    if any(_literal(item) for item in alternatives):
        return raw
    raise argparse.ArgumentTypeError(f"expected {label}, got {raw!r}")


# Scalar option type: the token typed by the whole field hint.
def parse_value(raw, hint):
    return _typed(raw, _alternatives(hint), type_label(hint))


# A table's value types are not declared, so a KEY VALUE value is typed from its
# spelling alone: true/false, integer and float literals, None (delete KEY), else text.
def table_value(raw):
    if raw == "None":
        return None
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    if _INT.match(raw):
        return int(raw)
    if _FLOAT.match(raw):
        return float(raw)
    return raw


# A number token for --ranges bounds; text is an error naming the flag's form.
def _number(action, raw):
    if _INT.match(raw):
        return int(raw)
    if _FLOAT.match(raw):
        return float(raw)
    raise argparse.ArgumentError(action, f"LOW and HIGH must be numbers, got {raw!r}; form: --ranges METRIC LOW HIGH")


# How the CLI carries a field, decided by its type hint. "bool": --flag/--no-flag;
# "scalar": one typed token; "list": repeatable, one element per occurrence;
# "pairs": repeatable fixed tuples; "tuple": fixed positional tokens on one flag;
# "table": KEY VALUE, repeatable. A table alternative wins over a list one
# (trainable_token_indices), as the approved help contract lists that field as
# a table. PATH_FIELDS carry a JSON path, so they are scalar strings.
def shape(name, hint):
    if name in PATH_FIELDS:
        return "scalar"
    items = _non_null(hint)
    if items == [bool]:
        return "bool"
    if any((typing.get_origin(item) or item) is dict for item in items):
        return "table"
    if any(typing.get_origin(item) is tuple and Ellipsis not in typing.get_args(item) for item in items):
        return "tuple"
    for item in items:
        origin = typing.get_origin(item)
        if origin is list or origin is tuple:
            element = typing.get_args(item)[0]
            return "pairs" if typing.get_origin(element) is tuple else "list"
    return "scalar"


# The hint the option actually carries: PATH_FIELDS drop their table alternative.
def cli_hint(name, hint):
    if name in PATH_FIELDS:
        return str | None if type(None) in _alternatives(hint) else str
    return hint


# Element hint of the first list/variadic-tuple alternative.
def _element(hint):
    for item in _non_null(hint):
        if typing.get_origin(item) in (list, tuple):
            return typing.get_args(item)[0]
    raise TypeError(f"{hint!r} has no list alternative")


# Fixed tuple alternative's element hints, for "tuple" and "pairs" shapes.
def _tuple_elements(hint):
    for item in _non_null(hint):
        if typing.get_origin(item) is tuple:
            return typing.get_args(item)
        if typing.get_origin(item) is list and typing.get_origin(typing.get_args(item)[0]) is tuple:
            return typing.get_args(typing.get_args(item)[0])
    raise TypeError(f"{hint!r} has no fixed tuple alternative")


# Scalar alternatives of a list union (the str of str | list[str]); a lone
# occurrence collapses to one of these when any exist.
def _scalars(hint):
    return [item for item in _non_null(hint) if typing.get_origin(item) not in (list, tuple)]


# Repeatable element option: one typed element per occurrence, replacing the
# configured list. The first occurrence on a union with a scalar alternative
# (str | list[str], int | list[int]) is that scalar, so --lora-target-modules
# all-linear stays a string; a second occurrence turns it into a list. "None"
# alone resets a nullable field. A TOML array is refused, naming the flat form.
class _ListAction(argparse.Action):
    def __init__(self, option_strings, dest, hint, **kwargs):
        super().__init__(option_strings, dest, **kwargs)
        self.hint = hint
        self.element = _alternatives(_element(hint))
        scalars = _scalars(hint)
        # A lone occurrence is typed by the scalar alternatives when the union has
        # any, else as one element; None stays admissible for nullable fields.
        self.single = tuple(scalars or self.element) + ((type(None),) if type(None) in _alternatives(hint) else ())
        self.collapses = bool(scalars)

    def __call__(self, parser, namespace, raw, option_string=None):
        if raw.startswith("["):
            raise argparse.ArgumentError(
                self, f"takes one value per occurrence; repeat the flag, for example "
                      f"{option_string} A {option_string} B, instead of a TOML array")
        previous = getattr(namespace, self.dest, argparse.SUPPRESS)
        if previous == "None" or raw == "None" and previous is not argparse.SUPPRESS:
            raise argparse.ArgumentError(self, "None resets the whole field and cannot be combined with elements")
        try:
            if previous is argparse.SUPPRESS:
                value = _typed(raw, self.single, type_label(self.hint))
                setattr(namespace, self.dest, value if self.collapses or value == "None" else [value])
                return
            items = previous if isinstance(previous, list) else [previous]
            setattr(namespace, self.dest, items + [_typed(raw, self.element, type_label(_element(self.hint)))])
        except argparse.ArgumentTypeError as error:
            raise argparse.ArgumentError(self, str(error)) from error


# Fixed positional tokens on one flag (tuple[float, float]); each token is
# typed by its position. A TOML array or a wrong token count (Parser) is
# refused, naming the flat form.
class _TupleAction(argparse.Action):
    def __init__(self, option_strings, dest, hint, **kwargs):
        self.elements = _tuple_elements(hint)
        super().__init__(option_strings, dest, nargs=len(self.elements), **kwargs)

    # The flat syntax, named by every error about this option.
    def form(self, option_string=None):
        flag = option_string or self.option_strings[0]
        return f"takes {self.nargs} values on one flag: {flag} {' '.join(self.metavar)}"

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, _positional(self, values, option_string))


# Repeatable fixed tuples (list[tuple[int, int]]): one tuple per occurrence,
# replacing the configured list.
class _PairsAction(_TupleAction):
    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest, argparse.SUPPRESS)
        items = [] if previous is argparse.SUPPRESS else previous
        setattr(namespace, self.dest, items + [_positional(self, values, option_string)])


# Type each token of a fixed tuple; the result is a list because TOML has no tuple.
def _positional(action, values, option_string):
    if any(raw.startswith("[") for raw in values):
        raise argparse.ArgumentError(action, f"{action.form(option_string)}; not a TOML array")
    try:
        return [_typed(raw, _alternatives(hint), type_label(hint)) for raw, hint in zip(values, action.elements)]
    except argparse.ArgumentTypeError as error:
        raise argparse.ArgumentError(action, f"{error}; {action.form(option_string)}") from error


# KEY VALUE, repeatable; the values collect into one table that config merges
# over the configured table for this run (a None value deletes its key). A
# TOML table or a wrong token count (Parser) is refused, naming the flat form.
class _TableAction(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=2, metavar=("KEY", "VALUE"), **kwargs)

    # The flat syntax, named by every error about this option.
    def form(self, option_string=None):
        flag = option_string or self.option_strings[0]
        return f"takes KEY VALUE, repeated per key, for example {flag} top_k 50 {flag} top_p 0.9"

    def __call__(self, parser, namespace, values, option_string=None):
        key, raw = values
        if key.startswith("{"):
            raise argparse.ArgumentError(self, f"{self.form(option_string)}, instead of a TOML table")
        previous = getattr(namespace, self.dest, argparse.SUPPRESS)
        table = dict({} if previous is argparse.SUPPRESS else previous)
        table[key] = table_value(raw)
        setattr(namespace, self.dest, table)


# --ranges METRIC LOW HIGH, repeatable; entries are the [low, high] arrays
# ranges.parse validates, merged by metric over the configured [ranges] table.
# A TOML table or a wrong token count (Parser) is refused, naming the flat form.
class _RangesAction(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=3, metavar=("METRIC", "LOW", "HIGH"), **kwargs)

    # The flat syntax, named by every error about this option.
    def form(self, option_string=None):
        return ("takes METRIC LOW HIGH, repeated per metric, for example "
                "--ranges loss 0 5 --ranges eval_loss 0 5")

    def __call__(self, parser, namespace, values, option_string=None):
        metric, low, high = values
        if metric.startswith("{"):
            raise argparse.ArgumentError(self, f"{self.form()}, instead of a TOML table")
        previous = getattr(namespace, self.dest, argparse.SUPPRESS)
        table = dict({} if previous is argparse.SUPPRESS else previous)
        table[metric] = [_number(self, low), _number(self, high)]
        setattr(namespace, self.dest, table)


# The reward flag family (grpo, rloo). A declaring flag starts one
# [rewards].funcs entry; the modifier flags that follow it, up to the next
# declaring flag, set that entry's factory args, so command-line adjacency is
# the only grouping. `positional` names the args keys the declaring flag's own
# tokens fill, in order; `modifiers` maps each accepted modifier flag to its
# args key; `repeatable` modifiers collect lists; `required` modifiers must
# appear. name None is --reward NAME: the token is the entry's spec (trl.rewards
# name, model path, module:function) and only --reward-weight applies.
@dataclasses.dataclass(frozen=True)
class RewardFlag:
    flag: str
    name: str | None
    positional: tuple = ()
    modifiers: dict = dataclasses.field(default_factory=dict)
    repeatable: frozenset = frozenset()
    required: tuple = ()


WEIGHT_FLAG = "--reward-weight"

REWARD_FLAGS = (
    RewardFlag("--reward", None),
    RewardFlag("--reward-regex", "regex", ("pattern",),
               {"--reward-group": "group", "--reward-column": "column"}),
    RewardFlag("--reward-match", "reference_match", ("column",),
               {"--reward-mode": "mode", "--reward-threshold": "threshold"}, required=("--reward-mode",)),
    RewardFlag("--reward-phrases", "phrases", (),
               {"--reward-required": "required", "--reward-forbidden": "forbidden"},
               repeatable=frozenset({"--reward-required", "--reward-forbidden"})),
    RewardFlag("--reward-json", "json_valid", (), {"--reward-key": "keys"}, repeatable=frozenset({"--reward-key"})),
    RewardFlag("--reward-length", "length_window", ("low", "high"),
               {"--reward-unit": "unit", "--reward-tokenizer": "tokenizer"}, required=("--reward-unit",)),
    RewardFlag("--reward-judge", "llm_judge", ("rubric_file",),
               {"--reward-judge-url": "url", "--reward-judge-model": "model", "--reward-judge-timeout": "timeout",
                "--reward-judge-retries": "retries", "--reward-judge-concurrency": "concurrency",
                "--reward-judge-api-key": "api_key", "--reward-judge-max-tokens": "max_tokens"},
               required=("--reward-judge-url", "--reward-judge-model", "--reward-judge-timeout",
                         "--reward-judge-retries", "--reward-judge-concurrency")),
    RewardFlag("--reward-fluency", "fluency", ("model",),
               {"--reward-fluency-prompt-file": "prompt_file", "--reward-fluency-dtype": "dtype",
                "--reward-fluency-batch-size": "batch_size"},
               required=("--reward-fluency-prompt-file", "--reward-fluency-dtype", "--reward-fluency-batch-size")),
)
REWARD_DECLARING = {kind.flag: kind for kind in REWARD_FLAGS}
# Built-in factory name -> its declaring flag, for rendering an entry back.
REWARD_BY_NAME = {kind.name: kind for kind in REWARD_FLAGS if kind.name is not None}

# Declaring flags' own tokens: (type per token, metavar per token, help).
_REWARD_DECLARATIONS = {
    "--reward": ((str,), ("NAME",),
                 "A reward by name: a trl.rewards name, reward-model path, module:function, or path.py:function. "
                 "Modifier: --reward-weight only; trl.rewards factories needing arguments are config-only. "
                 "Any reward flag on the CLI replaces the configured [rewards].funcs list. Required unless "
                 "configured; a running TRL vLLM weight-transfer server is also required (--vllm-server-base-url)."),
    "--reward-regex": ((str,), ("PATTERN",),
                       "regex built-in: 1 when PATTERN matches the completion. With --reward-group N "
                       "--reward-column COL (both or neither), 1 when capture group N equals the row's COL value."),
    "--reward-match": ((str,), ("COL",),
                       "reference_match built-in: compare the normalized completion with column COL. "
                       "Requires --reward-mode equals, contains, or fuzzy; fuzzy takes --reward-threshold T."),
    "--reward-phrases": ((), (),
                         "phrases built-in: fraction of --reward-required phrases present minus fraction of "
                         "--reward-forbidden phrases present, case-insensitive; give at least one phrase."),
    "--reward-json": ((), (),
                      "json_valid built-in: 1 when the whole completion parses as JSON; with --reward-key K "
                      "(repeatable) the object must carry every key."),
    "--reward-length": ((int, int), ("LOW", "HIGH"),
                        "length_window built-in: 1 inside [LOW, HIGH] in --reward-unit words or tokens "
                        "(required), falling linearly to 0 one window width away; tokens needs --reward-tokenizer PATH."),
    "--reward-judge": ((str,), ("RUBRIC_FILE",),
                       "llm_judge built-in: score from an OpenAI-compatible endpoint with the authored .prompt rubric "
                       "at RUBRIC_FILE, relative to the config directory. Requires --reward-judge-url, "
                       "--reward-judge-model, --reward-judge-timeout, --reward-judge-retries, "
                       "--reward-judge-concurrency; optional --reward-judge-api-key and --reward-judge-max-tokens."),
    "--reward-fluency": ((str,), ("MODEL",),
                         "fluency built-in: pass/fail gate, 0 when the frozen local chat model at MODEL (path or HF id), "
                         "asked the question in --reward-fluency-prompt-file about the completion text, answers Yes "
                         "(first answer token, Yes vs No), else -1. Requires --reward-fluency-prompt-file, "
                         "--reward-fluency-dtype, --reward-fluency-batch-size."),
}

# Modifier flag -> (type, choices, metavar, help). Typed here so a malformed
# token fails in argparse naming the flag; which reward a modifier belongs to
# is decided in reward_entries(), where adjacency is known.
_REWARD_MODIFIERS = {
    "--reward-group": (int, None, "N", "Capture group of the preceding --reward-regex compared with --reward-column."),
    "--reward-column": (str, None, "COL", "Dataset column the preceding --reward-regex group must equal."),
    "--reward-mode": (str, ("equals", "contains", "fuzzy"), None, "Comparison for the preceding --reward-match."),
    "--reward-threshold": (float, None, "T", "Similarity ratio in [0, 1] for the preceding --reward-match in fuzzy mode."),
    "--reward-required": (str, None, "PHRASE", "Phrase the preceding --reward-phrases rewards; repeatable."),
    "--reward-forbidden": (str, None, "PHRASE", "Phrase the preceding --reward-phrases penalizes; repeatable."),
    "--reward-key": (str, None, "KEY", "Object key the preceding --reward-json requires; repeatable."),
    "--reward-unit": (str, ("words", "tokens"), None, "Length unit of the preceding --reward-length."),
    "--reward-tokenizer": (str, None, "PATH", "Tokenizer path for the preceding --reward-length with --reward-unit tokens."),
    "--reward-judge-url": (str, None, "URL", "OpenAI-compatible API base of the preceding --reward-judge."),
    "--reward-judge-model": (str, None, "MODEL", "Served model name of the preceding --reward-judge."),
    "--reward-judge-timeout": (float, None, "SECONDS", "Positive timeout per request of the preceding --reward-judge."),
    "--reward-judge-retries": (int, None, "N", "Nonnegative retry count of the preceding --reward-judge."),
    "--reward-judge-concurrency": (int, None, "N", "Positive concurrent request limit of the preceding --reward-judge."),
    "--reward-judge-api-key": (str, None, "ENVVAR",
                               "Environment variable holding the credential of the preceding --reward-judge; "
                               "never the key itself."),
    "--reward-judge-max-tokens": (int, None, "N", "Positive response token budget of the preceding --reward-judge."),
    "--reward-fluency-prompt-file": (str, None, "PROMPT_FILE",
                                     "Operator-authored .prompt file with one {text} placeholder for the completion, "
                                     "relative to the config directory, for the preceding --reward-fluency."),
    "--reward-fluency-dtype": (str, None, "DTYPE", "Torch dtype name of the preceding --reward-fluency's scorer model."),
    "--reward-fluency-batch-size": (int, None, "N",
                                    "Positive number of completions per scorer forward pass of the preceding "
                                    "--reward-fluency."),
    WEIGHT_FLAG: (float, None, "W",
                  "Weight of the preceding reward in TRL's reward_weights; 1.0 when omitted; negative turns the "
                  "reward into a penalty. Config: the weight key of a [rewards].funcs table entry."),
}


# Every reward-family flag appends (flag, value) to one list in command-line
# order; reward_entries() groups the tokens, because a modifier's meaning
# depends on the declaring flag before it, which argparse cannot see.
class _RewardAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if option_string == "--reward" and values.startswith("{"):
            raise argparse.ArgumentError(
                self, "takes a reward name, model path, or module:function; a built-in factory is declared by "
                      "its own flag followed by its modifiers, for example --reward-match answer --reward-mode "
                      "equals, instead of a TOML table")
        previous = getattr(namespace, self.dest, argparse.SUPPRESS)
        tokens = [] if previous is argparse.SUPPRESS else previous
        setattr(namespace, self.dest, tokens + [(option_string, values)])


# One entry under construction while its modifiers are still being read.
@dataclasses.dataclass
class _PendingReward:
    kind: RewardFlag
    spec: str | None
    args: dict
    weight: float | None = None
    seen: set = dataclasses.field(default_factory=set)


# The modifiers a declaring flag accepts, for error messages.
def _accepted_modifiers(kind):
    return ", ".join([*kind.modifiers, WEIGHT_FLAG])


# Argument couplings the factories enforce (rewards.py), checked here as well
# so a CLI mistake is reported against its flags before anything loads.
def _reward_rule(kind, args):
    if kind.name == "regex" and ("group" in args) != ("column" in args):
        return (f"{kind.flag}: --reward-group N and --reward-column COL go together, to compare capture "
                "group N with column COL; give both or neither")
    if kind.name == "reference_match" and args["mode"] == "fuzzy" and "threshold" not in args:
        return f"{kind.flag} with --reward-mode fuzzy requires --reward-threshold T, with T in [0, 1]"
    if kind.name == "length_window" and (args["unit"] == "tokens") != ("tokenizer" in args):
        return f"{kind.flag}: --reward-unit tokens requires --reward-tokenizer PATH; --reward-unit words does not accept it"
    if kind.name == "phrases" and not args:
        return f"{kind.flag} needs at least one --reward-required PHRASE or --reward-forbidden PHRASE"
    return None


# A finished entry in the config shape: a bare string for --reward NAME, else
# {name, args}; weight is added only when --reward-weight was given, so the
# snapshot records what was typed and config.py supplies the 1.0 default.
def _finish_reward(pending):
    from trlx import TrlxError

    kind = pending.kind
    missing = [flag for flag in kind.required if flag not in pending.seen]
    if missing:
        raise TrlxError(f"{kind.flag} requires {', '.join(missing)}; {kind.flag} accepts {_accepted_modifiers(kind)}")
    problem = _reward_rule(kind, pending.args)
    if problem is not None:
        raise TrlxError(problem)
    if kind.name is None:
        return pending.spec if pending.weight is None else {"name": pending.spec, "weight": pending.weight}
    entry = {"name": kind.name, "args": pending.args}
    if pending.weight is not None:
        entry["weight"] = pending.weight
    return entry


# Group reward-family tokens into [rewards].funcs entries. Each modifier
# attaches to the nearest preceding declaring flag; it must be one that flag
# accepts (or --reward-weight), given once unless repeatable, and the entry
# must end with every required modifier present. Errors name both flags and
# the reward's accepted modifiers.
def reward_entries(tokens):
    from trlx import TrlxError

    entries, current = [], None
    for flag, value in tokens:
        if flag in REWARD_DECLARING:
            if current is not None:
                entries.append(_finish_reward(current))
            kind = REWARD_DECLARING[flag]
            values = value if isinstance(value, list) else [value]
            current = _PendingReward(kind, value if kind.name is None else None,
                                     {} if kind.name is None else dict(zip(kind.positional, values)))
            continue
        if current is None:
            raise TrlxError(f"{flag} must follow the reward it modifies; declare the reward first with one of "
                            f"{', '.join(REWARD_DECLARING)}, then its modifiers")
        kind = current.kind
        if flag == WEIGHT_FLAG:
            if current.weight is not None:
                raise TrlxError(f"{WEIGHT_FLAG} is given twice for the reward declared by {kind.flag}; "
                                "give one weight per reward")
            current.weight = value
        elif flag not in kind.modifiers:
            raise TrlxError(f"{flag} does not apply to the reward declared by {kind.flag}, which accepts "
                            f"{_accepted_modifiers(kind)}; place {flag} after the reward flag it modifies")
        elif flag in kind.repeatable:
            current.args.setdefault(kind.modifiers[flag], []).append(value)
        elif flag in current.seen:
            raise TrlxError(f"{flag} is given twice for the reward declared by {kind.flag}; "
                            "give each modifier once per reward")
        else:
            current.args[kind.modifiers[flag]] = value
        current.seen.add(flag)
    if current is not None:
        entries.append(_finish_reward(current))
    return entries


# Compact type guidance accompanies the upstream field description in --help.
def type_label(hint):
    labels = []
    for item in _alternatives(hint):
        if item is type(None):
            labels.append("None")
        elif typing.get_origin(item) is typing.Literal:
            labels.append("/".join(str(value) for value in typing.get_args(item)))
        else:
            base = typing.get_origin(item) or item
            labels.append(getattr(base, "__name__", str(base)))
    return " or ".join(labels)


# Nullable booleans retain an explicit reset to the library's automatic behavior.
def _boolean_or_none(raw):
    if raw == "None":
        return raw
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    raise argparse.ArgumentTypeError("expected true, false, or None")


def removed_verification_prompts(value):
    raise argparse.ArgumentTypeError("prompt-based verification was removed; remove this option")


# --discard-grad-norm-above threshold (SPEC-discard-updates.md). A norm is only
# ever compared against a finite positive limit; NaN and infinity are what the
# limit rejects, never a limit themselves.
def discard_threshold(raw):
    try:
        value = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a finite positive number, got {raw!r}")
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"expected a finite positive number, got {raw!r}")
    return value


# Metavars for fixed tuples whose positions have conventional names.
_TUPLE_METAVARS = {"reward_clip_range": ("LOW", "HIGH"), "layer_replication": ("START", "END")}


# One field maps its CLI spelling directly to an effective-config key. The
# field's type hint selects the option's shape (see shape()), and the help text
# states that shape, so --help is the one reference for the flat CLI grammar.
def _option(group, flag, key, hint, help_text, *, choices=None):
    name = key.rsplit(".", 1)[-1]
    hint = cli_hint(name, hint)
    kind = shape(name, hint)
    # --dataset addresses the primary source in either split mode, not a TOML alias.
    setting = "dataset.dataset or dataset.dataset_train, according to split" if key == "dataset.source" else key
    if name in PATH_FIELDS:
        help_text += " On the CLI, the path of a JSON file holding the settings; the table form is config-only."
    text = f"{help_text} Config: {setting}; omitted CLI options retain the config value."
    kwargs = {"dest": "override:" + key, "default": argparse.SUPPRESS, "help": text.replace("%", "%%")}
    if choices is not None:
        kwargs["choices"] = choices
    if kind == "bool" and type(None) in _alternatives(hint):
        action = group.add_argument(flag, nargs="?", const=True, type=_boolean_or_none,
                                    metavar="{true,false,None}", **kwargs)
        action.setting = Setting(flag, key, hint, help_text, kind)
        negative = dict(kwargs, help=f"Set {key} to false for this run.")
        group.add_argument("--no-" + flag[2:], action="store_false", **negative)
        return
    if kind == "bool":
        kwargs["action"] = argparse.BooleanOptionalAction
    elif kind == "list":
        kwargs.update(action=_ListAction, hint=hint, metavar="VALUE")
        kwargs["help"] += (f" Repeatable, one {type_label(_element(hint))} per occurrence; replaces the configured list."
                           + (" A single occurrence is passed as a plain value." if _scalars(hint) else "")
                           + f" Type: {type_label(hint)}.")
    elif kind in ("tuple", "pairs"):
        elements = _tuple_elements(hint)
        metavar = _TUPLE_METAVARS.get(name, tuple(f"VALUE{i + 1}" for i in range(len(elements))))
        kwargs.update(action=_PairsAction if kind == "pairs" else _TupleAction, hint=hint, metavar=metavar)
        kwargs["help"] += (f" Takes {len(elements)} values on one flag: {' '.join(metavar)}."
                           + (" Repeatable, one pair per occurrence; replaces the configured list." if kind == "pairs" else "")
                           + f" Type: {type_label(hint)}.")
    elif kind == "table":
        kwargs["action"] = _TableAction
        kwargs["help"] += (" KEY VALUE, repeatable, merged over the configured table for this run; VALUE is typed "
                           f"as true/false, integer, float, None (delete KEY), otherwise text. Type: {type_label(hint)}.")
    else:
        kwargs.update(type=lambda raw, hint=hint: parse_value(raw, hint), metavar="VALUE")
        kwargs["help"] += f" Type: {type_label(hint)}."
    action = group.add_argument(flag, **kwargs)
    action.setting = Setting(flag, key, hint, help_text, kind)


# The reward flag family as one argparse group. All flags share one action and
# one destination so reward_entries() sees them in command-line order; the
# review's Setting hangs on --reward, the one option that stands for the
# [rewards].funcs list as a whole.
def _add_reward_options(parser, method):
    # kto does not train on rewards: there the same flags declare the rule gate of generated data.
    # argparse does not wrap a group title, so the kto explanation is the group's description.
    if method.trains_on_rewards:
        group = parser.add_argument_group(
            "Rewards (grpo, rloo; any reward flag replaces the configured [rewards].funcs list)")
    else:
        group = parser.add_argument_group(
            "Rule gate for generated data (optional)",
            "A completion any of these rewards scores below zero is undesirable and is not judged. "
            "--reward-weight, empty_completion, and --reward-fluency are rejected. Any reward flag replaces the configured "
            "[rewards].funcs list.")
    kwargs = {"action": _RewardAction, "dest": "reward_tokens", "default": argparse.SUPPRESS}
    for kind in REWARD_FLAGS:
        types_, metavar, help_text = _REWARD_DECLARATIONS[kind.flag]
        # argparse applies one type to every token of a flag; --reward-length's tokens are both int.
        if len(types_) == 1:
            extra = {"type": types_[0], "metavar": metavar[0]}
        elif types_:
            extra = {"nargs": len(types_), "type": types_[0], "metavar": metavar}
        else:
            extra = {"nargs": 0}
        text = help_text + (" Config: rewards.funcs; omitted CLI options retain the config value." if kind.flag == "--reward"
                            else f" Modifiers: {_accepted_modifiers(kind)}.")
        action = group.add_argument(kind.flag, help=text.replace("%", "%%"), **kwargs, **extra)
        if kind.flag == "--reward":
            action.setting = Setting(kind.flag, "rewards.funcs", str | dict, help_text, "rewards")
    for flag, (type_, choices, metavar, help_text) in _REWARD_MODIFIERS.items():
        extra = {"choices": choices} if choices is not None else {"metavar": metavar}
        group.add_argument(flag, type=type_, help=help_text.replace("%", "%%"), **kwargs, **extra)


# Generated KTO data (SPEC 2.12): [sampling] and [judge] as flat options. Giving
# --prompt-file instead of a dataset makes trlx sample, label, and split the data
# before the settings review.
def _add_generation_options(parser):
    group = parser.add_argument_group(
        "Generated data",
        "Give --prompt-file instead of a dataset: trlx samples completions, labels them with the rule gate and, "
        "with --judge, the judge, splits them by prompt, then shows the review. Requires --eval-fraction and "
        "every --sample option except --sample-model, --sample-temperature, and --sample-top-p. --judge requires "
        "every --judge option except --judge-model. --samples-file in place of --prompt-file labels saved "
        "completions without sampling; it requires --sample-min-tokens, or --sample-chat for saved chat replies, "
        "and takes no other sampling option.")
    for flag, key, hint, description in (
        ("--prompt-file", "sampling.prompts", str,
         "Dataset with a string prompt column; each prompt is sent raw, without a chat template, or with "
         "--sample-chat as the only user message. Conflicts with every dataset source option."),
        ("--samples-file", "sampling.samples", str,
         "Dataset of saved completions with the columns of kto-samples.jsonl (prompt, completion, finish_reason), "
         "for example that file or its partial file from an earlier run. They are cut, labelled, and split as "
         "sampled completions are, and no sampling request is sent. Requires --sample-min-tokens; conflicts with "
         "--prompt-file and every other --sample option. With --sample-chat the rows are saved chat replies with "
         "a reasoning column too, such as the output of dataset responses, and --sample-min-tokens is not used."),
        ("--sample-endpoint", "sampling.endpoint", str,
         "OpenAI-compatible API base serving the model being trained, e.g. http://host:8000/v1; /completions is appended, "
         "or /chat/completions with --sample-chat."),
        ("--sample-model", "sampling.model", str,
         "Served model name; sent only when set, otherwise the endpoint answers with the model it serves."),
        ("--n-samples-per-prompt", "sampling.n", int, "Completions requested per prompt; positive."),
        ("--sample-max-tokens", "sampling.max_tokens", int,
         "Token limit of each sampled completion; positive and above --sample-min-tokens, for example twice it."),
        ("--sample-min-tokens", "sampling.min_tokens", int,
         "Minimum length of each sampled completion, in estimated tokens (characters / 3.5); positive. "
         "A completion that stops before it is retried; one that reaches it is cut back to it at a sentence end. "
         "Not used with --sample-chat."),
        ("--sample-chat", "sampling.chat", bool,
         "Sample through /chat/completions: each prompt is the only user message, and a reply is kept "
         "as received with its reasoning and finish reason, without a minimum length or a cut. A reply with a "
         "blank answer is retried and then dropped. The gates read the answer only. Rows train as "
         "conversations; a reply the token limit stopped trains without the tokens that end the assistant turn. Add "
         "--include-reasoning to train the reasoning. Conflicts with --sample-min-tokens. Off unless given."),
        ("--context-file", "sampling.context", str,
         "UTF-8 JSON array of message objects, sent unchanged before the prompt in every chat sampling request, "
         "relative to the config directory; build one with dataset context. Judge requests, training rows, and "
         "the data files are without it. Requires --sample-chat; conflicts with --samples-file."),
        ("--sample-concurrency", "sampling.concurrency", int,
         "Sampling requests in flight at once, one completion per request; positive."),
        ("--sample-timeout", "sampling.timeout", float, "Seconds allowed per sampling request; positive."),
        ("--sample-retries", "sampling.retries", int,
         "Extra attempts per completion, for a failed request or a completion that stops before the minimum; "
         "0 or more. A completion still missing afterwards is dropped."),
        ("--sample-temperature", "sampling.temperature", float,
         "Sampling temperature; sent only when set, otherwise the server's default applies."),
        ("--sample-top-p", "sampling.top_p", float,
         "Nucleus sampling mass in (0, 1]; sent only when set, otherwise the server's default applies."),
        ("--judge", "sampling.judge", bool,
         "Label with the judge as well as the rule gate: a completion is desirable only when no rule fires and "
         "the judge answers Yes. Off unless given; then a non-blank completion is desirable when no rule fires, "
         "and at least one --reward rule is required. --judge-* options without --judge are an error."),
        ("--judge-endpoint", "judge.endpoint", str,
         "OpenAI-compatible chat API base of the judge, e.g. http://host:8000/v1."),
        ("--judge-model", "judge.model", str,
         "Served judge model name; sent only when set, otherwise the endpoint answers with the model it serves."),
        ("--judge-prompt", "judge.prompt", str,
         "Operator-authored .prompt file with one {text} placeholder for the completion, relative to the config "
         "directory; sent as the only user message. The verdict is the first standalone Yes or No in the reply."),
        ("--judge-max-tokens", "judge.max_tokens", int, "Token limit of each judge reply, reasoning included; positive."),
        ("--judge-concurrency", "judge.concurrency", int, "Judge requests in flight at once; positive."),
        ("--judge-timeout", "judge.timeout", float, "Seconds allowed per judge request; positive."),
        ("--judge-retries", "judge.retries", int,
         "Extra attempts per judge request, including replies with no verdict; 0 or more."),
        ("--n-judges-per-sample", "judge.n", int,
         "Judge requests per completion, each with the same prompt; positive, 1 unless given. Above 1, a "
         "completion is labelled only when every verdict agrees; one with mixed verdicts is recorded in "
         "kto-labelled.jsonl without a label and left out of training and evaluation."),
        ("--judge-pause", "judge.pause", bool,
         "Wait for Enter after sampling and the rule gate, before the first judge request, so the judge model "
         "can be loaded on an endpoint that cannot serve it beside the sampled model. Off unless given. q at "
         "the prompt cancels the run and keeps the sampled completions; no pause when nothing remains to judge."),
    ):
        _option(group, flag, key, hint, description)


# `argv` without the options that only drive data generation (SPEC 2.12): the
# [sampling] and [judge] flags, the rule-gate reward family, and the split
# settings generation consumes. A parser holding only those options takes them
# with their values, whatever their arity or spelling (--flag=value, --no-flag),
# and returns every other token untouched and in order. The option tables above
# are the only list of generation flags.
def without_generation_options(argv, method_name):
    from trlx import trainers

    parser = argparse.ArgumentParser(add_help=False)
    _add_generation_options(parser)
    _add_reward_options(parser, trainers.get(method_name))
    _option(parser, "--eval-fraction", "dataset.eval_fraction", float, "")
    _option(parser, "--shuffle-eval-data", "dataset.shuffle_eval_data", bool, "")
    return parser.parse_known_args(argv)[1]


# These controls are shared by the launch parser and its pre-launch review.
def add_run_settings(parser, training):
    _option(parser, "--gpus", "run.gpus", str, "Visible device indices, e.g. 0,1, or all.")
    if training:
        _option(parser, "--strategy", "run.strategy", str,
                "Launch strategy; auto is selected after this review and chooses ddp or fsdp; "
                "ddp/fsdp/model-parallel require multiple GPUs. model-parallel (sft only) holds the "
                "model in one process across the selected GPUs.",
                # config.RUN_STRATEGIES as literals: help must not import torch through trlx.config.
                choices=["auto", "ddp", "fsdp", "model-parallel"])
        _option(parser, "--tui", "run.tui", bool, "Use the full-screen training display.")
        _option(parser, "--verify", "run.verify", bool, "Verify the final checkpoint after training.")


# Build only the selected method's option metadata; no config or model is loaded.
def settings(method_name):
    parser = argparse.ArgumentParser(add_help=False)
    add_run_settings(parser, training=True)
    add_training_options(parser, method_name)
    return [action.setting for action in parser._actions if hasattr(action, "setting")]


# The original field remains authoritative for defaults not specified in config.
def _field_help(field):
    text = field.metadata.get("help", field.name)
    if field.default is not dataclasses.MISSING:
        return f"{text} Library default when absent from config: {field.default!r}."
    return text


# Build method help from field metadata without constructing a trainer/config,
# querying GPUs, reading run.toml, or opening a model/dataset.
def add_training_options(parser, method_name):
    from peft import LoraConfig
    from transformers import TrainingArguments
    from trlx import config, trainers

    method = trainers.get(method_name)
    model = parser.add_argument_group("Model and dataset (CLI values override run.toml)")
    wrapper = [
        ("--model", "model.path", str, "Base model directory or model ID; required unless saved in config."),
        ("--dtype", "model.dtype", str, "Weight dtype: bfloat16, float16, or float32; training precision flags are separate."),
        ("--trust-remote-code", "model.trust_remote_code", bool, "Allow model-provided Python code."),
        ("--attn-implementation", "model.attn_implementation", str, "Attention backend, for example sdpa or eager."),
        ("--cpu-params", "model.cpu_params", bool,
         "Keep in CPU memory the parameters the model declares as not placed on an accelerator, and put "
         "all other weights on the GPU. Requires LoRA; not with --strategy fsdp or model-parallel. "
         "Default: disabled."),
        ("--dataset", "dataset.source", str, "Source: .jsonl/.json/.csv/.parquet or org/name:split. To hold out evaluation rows, use --dataset PATH --split --eval-fraction 0.1."),
        ("--eval-fraction", "dataset.eval_fraction", float, "Evaluation share, strictly between 0 and 1; use with --dataset PATH --split, not --dataset-train or --dataset-eval."),
        ("--shuffle-eval-data", "dataset.shuffle_eval_data", bool,
         "Randomly select the evaluation share instead of the final rows; requires --split. "
         "Uses data_seed when set, otherwise seed; preserves row order within each set. Default: disabled."),
        ("--exclude-truncated-rows", "dataset.exclude_truncated_rows", bool,
         "Remove training and evaluation rows that preparation would truncate, instead of truncating them. "
         "These are the rows the assessment reports as losing tokens. Default: disabled."),
        ("--split", "dataset.split", bool, "Split one source; --no-split uses separate files and removes eval_fraction."),
        ("--dataset-train", "dataset.dataset_train", str, "Already-separated training source; implies --no-split. To split this source instead, use --dataset PATH --split --eval-fraction 0.1."),
        ("--dataset-eval", "dataset.dataset_eval", str, "Evaluation source; implies --no-split and conflicts with explicit --split; omit for training only."),
    ]
    if method_name == "sft":
        wrapper.append(("--reasoning-only-loss", "dataset.reasoning_only_loss", bool,
                        "Train and evaluate only reasoning and its validated native boundaries; "
                        "exclude final answers and their termination tokens from loss and accuracy. "
                        "Implies --include-reasoning; conflicts with --no-include-reasoning. "
                        "Requires the same reasoning/messages rows for training, evaluation, and replay. "
                        "Default: disabled."))
        wrapper.append(("--masked-loss-weight", "dataset.masked_loss_weight", float | None,
                        "Loss weight, above 0 and at most 1 (0 is valid with --masked-loss-weight-end-value), "
                        "of every real token a loss mask excludes "
                        "(--assistant-only-loss, --completion-only-loss, --reasoning-only-loss, or supplied "
                        "labels); other trained tokens keep weight 1. Loss, token accuracy, and entropy are "
                        "weighted in training and evaluation. Requires the chunked_nll loss; not with "
                        "--packing, --eval-packing, --padding-free, or replay kl_coef > 0. "
                        "None removes a configured weight. Default: unset, masked tokens stay excluded."))
        wrapper.append(("--masked-loss-weight-end-value", "dataset.masked_loss_weight_end_value", float | None,
                        "Decay --masked-loss-weight linearly during the run to this value; a value above that "
                        "weight is a reverse decay. At least 0, at most 1, and not that weight itself. 0 ends "
                        "the run with masked tokens excluded. The weight changes once per "
                        "optimizer step, and each evaluation uses the weight of its step. Requires "
                        "--masked-loss-weight. None removes a configured value. Default: unset, constant weight."))
        wrapper.append(("--masked-loss-weight-end-decay", "dataset.masked_loss_weight_end_decay",
                        float | None,
                        "Fraction of the total training steps used for the decay to "
                        "--masked-loss-weight-end-value, starting at step 0; the weight is held at that value "
                        "for the remaining steps. Above 0, at most 1. Requires --masked-loss-weight-end-value. "
                        "None removes a configured value. Default: unset, the whole run."))
        wrapper.append(("--include-reasoning", "dataset.include_reasoning", bool,
                        "Include a nonempty separate reasoning column in raw messages rows with exactly "
                        "one assistant response. Map in memory to the validated template's native field "
                        "for training, evaluation, and replay. Missing or conflicting reasoning, rendering "
                        "failures, and reasoning excluded by the loss mask are errors. Default: disabled."))
        wrapper.append(("--response-template", "dataset.response_template", str,
                        "JSON file with a Transformers response template that identifies the reasoning field "
                        "and its boundaries for --include-reasoning. Use it for a model whose tokenizer has no "
                        "response template and whose chat template TRL does not recognize. Replaces both for "
                        "this run; not written to checkpoints. Requires --include-reasoning."))
        wrapper.append(("--synthetic-dataset-eval", "dataset.synthetic_dataset_eval", bool,
                        "CPT text only: generate one summary per trained source row with the starting model; "
                        "use --max-length as the generation limit. Train on all source rows, less any removed "
                        "by --exclude-truncated-rows; skip startup "
                        "eval inspection, and save synthetic-eval.jsonl in this run for evaluation and resume. "
                        "Replaces configured eval sources; conflicts with explicit --split, --eval-fraction, "
                        "or --dataset-eval. Default: disabled. check validates without generating. "
                        "Requires [prompts].synthetic_eval_summary relative to the config directory; "
                        "init writes prompts/synthetic-eval-summary.prompt with required {text}. No fallback."))
    if method_name == "kto":
        # The same [dataset] keys as sft; kto maps the reasoning and applies no loss mask or fitting (SPEC 2.2).
        wrapper.append(("--include-reasoning", "dataset.include_reasoning", bool,
                        "Train the separate reasoning column of conversational rows: map it in memory into the "
                        "reasoning field of the one assistant message of each completion. A row with empty "
                        "reasoning is unchanged. Plain-text rows and reasoning the rendered conversation does "
                        "not hold exactly once are errors. Default: disabled."))
        wrapper.append(("--response-template", "dataset.response_template", str,
                        "JSON file with a Transformers response template that identifies the reasoning field "
                        "for --include-reasoning. Use it for a model whose tokenizer has no response template "
                        "and whose chat template TRL does not recognize. Not written to checkpoints. "
                        "Requires --include-reasoning."))
    if "teacher" in method.blocks:
        wrapper += [
            ("--teacher", "teacher.path", str, "Teacher model directory or ID; required for distillation."),
            ("--teacher-dtype", "teacher.dtype", str, "Dtype for the teacher's weights."),
            ("--teacher-trust-remote-code", "teacher.trust_remote_code", bool, "Allow teacher-provided Python code."),
            ("--teacher-attn-implementation", "teacher.attn_implementation", str, "Teacher attention backend."),
        ]
    for flag, key, hint, description in wrapper:
        _option(model, flag, key, hint, description)
    # Recognize retired syntax only to explain its removal; never advertise or apply it.
    model.add_argument("--verify-prompts", type=removed_verification_prompts, help=argparse.SUPPRESS)

    common = parser.add_argument_group("Training settings")
    # CLI only, never a config override: it is absent from config resolution and
    # the snapshot, and the supervisor hands it to workers on their command line.
    common.add_argument(
        "--discard-grad-norm-above", type=discard_threshold, default=None, metavar="VALUE",
        help="Discard any optimizer update whose pre-clip gradient norm (the logged grad_norm) is above VALUE, "
             "NaN, or infinite: weights and optimizer state stay unchanged, the step still counts, and "
             "metrics.jsonl marks it discarded. VALUE is a finite positive number. This run only; not saved "
             "in the run config, so pass it again on resume. Default: disabled.")
    specific = parser.add_argument_group(f"{method_name} settings")
    shared_names = {field.name for field in dataclasses.fields(TrainingArguments)}
    hints = typing.get_type_hints(method.config_cls)
    owned = set(config.MODEL_LOADING_FIELDS) | config.STRATEGY_FIELDS | config.BASELINE_FIELDS
    if method.trains_on_rewards:
        # reward_weights is derived from the entries' weights (--reward-weight), not an option.
        owned |= set(config.VLLM_FORCED) | config.REWARD_DERIVED
    # These fields are resolved by the supervisor before TRL sees their values.
    run_help = {
        "output_dir": "Parent for fresh run directories YYYYMMDD-N--model--dataset; resume keeps its existing run.",
        "run_name": "Display label; defaults to the generated run-directory name. Does not select a directory.",
        "resume_from_checkpoint": "Checkpoint directory: load saved settings and resume in place, automatically "
                                  "discarding later metrics/checkpoints and stale reports. Logs are preserved. "
                                  "None disables a configured resume.",
    }
    for field in dataclasses.fields(method.config_cls):
        if not field.init or field.name.startswith("_") or field.name in owned:
            continue
        group = common if field.name in shared_names else specific
        _option(group, "--" + field.name.replace("_", "-"), field.name,
                hints.get(field.name, typing.Any), run_help.get(field.name, _field_help(field)))

    peft = parser.add_argument_group("LoRA adapters")
    peft.add_argument("--no-lora", action="store_true", help="Full fine-tuning for this run; remove the effective [peft] block.")
    hints = typing.get_type_hints(LoraConfig)
    for field in dataclasses.fields(LoraConfig):
        if not field.init or field.name.startswith("_") or field.name in config.PEFT_OWNED_FIELDS:
            continue
        # PEFT has both base-model bias policy and an adapter-bias switch.
        name = "adapter_bias" if field.name == "lora_bias" else field.name.removeprefix("lora_")
        flag = "--lora-" + name.replace("_", "-")
        _option(peft, flag, "peft." + field.name,
                hints.get(field.name, typing.Any), _field_help(field))

    extra = parser.add_argument_group("Metrics and method-specific inputs")
    action = extra.add_argument(
        "--ranges", action=_RangesAction, dest="override:ranges", default=argparse.SUPPRESS,
        help="Metric display range: METRIC LOW HIGH, repeatable, merged by metric over the configured [ranges] "
             "table for this run, for example --ranges loss 0 5 --ranges eval_loss 0 5. "
             "Config: ranges; omitted CLI options retain the config value.")
    action.setting = Setting("--ranges", "ranges", dict, action.help, "ranges")
    if "preflight" in method.blocks:
        _option(extra, "--preflight-rows", "preflight.rows", int, "Train rows to score for off-policy warnings; positive integer.")
        _option(extra, "--offpolicy-logp-per-token", "preflight.offpolicy_logp_per_token", float, "Off-policy warning threshold.")
    if "sampling" in method.blocks:
        _add_generation_options(parser)
    if "rewards" in method.blocks:
        _add_reward_options(parser, method)
    if "replay" in method.blocks:
        _option(extra, "--replay-dataset", "replay.dataset", str, "Replay source with the same columns as training data.")
        _option(extra, "--replay-fraction", "replay.fraction", float, "Replay share of mixed training rows, strictly between 0 and 1.")
        _option(extra, "--replay-kl-coef", "replay.kl_coef", float, "Nonnegative KL coefficient; zero is plain mixing.")
        extra.add_argument("--no-replay", action="store_true", help="Disable configured replay for this run.")

    assessment = parser.add_argument_group("Advisory assessment and built-in independent quality checks")
    fields = [
        ("--quality-checks", "quality_checks", bool,
         "Run built-in quality checks at baseline, evaluation points, and completion, even with evaluation disabled; advisory only."),
        ("--quality-preset", "quality_preset", str | None,
         "Built-in preset: language_modeling, qa, classification, multiple_choice, json, preference, instruction_following, or writing. "
         "Generative presets require their [prompts].quality_PRESET file (judging presets append _judge), "
         "relative to the config directory. init writes prompts/quality-PRESET.prompt (underscores become hyphens; "
         "judges append -judge). No fallback. Classification requires {labels}, multiple choice {choices}, JSON "
         "{required_fields}; JSON [[...]] prose is omitted when required_fields is absent. Other quality prompts use no placeholders."),
        ("--quality-dataset", "quality_dataset", str | None, "Separate evaluation dataset; required when quality checks are enabled."),
        ("--quality-max-length", "quality_max_length", int, "Quality input/window token limit; at least 2. LM windows overlap by one token; generation prompts are not silently truncated."),
        ("--quality-max-new-tokens", "quality_max_new_tokens", int, "Positive generation token budget per quality example."),
        ("--quality-batch-size", "quality_batch_size", int, "Positive quality generation batch size; LM/preference rows are scored individually."),
    ]
    for flag, key, hint, description in fields:
        _option(assessment, flag, "assessment." + key, hint, description)
    for key, hint, description in (
        ("url", str | None, "OpenAI-compatible judge API base; judging presets only."),
        ("model", str | None, "Served judge model name; judging presets only."),
        ("api_key", str | None, "Judge credential environment-variable name, or None for no authentication; never a literal key."),
        ("timeout", float, "Positive timeout seconds per judge request."),
        ("retries", int, "Nonnegative retry count for transient judge request failures and malformed responses."),
        ("max_tokens", int, "Positive judge response token budget."),
    ):
        _option(assessment, "--quality-judge-" + key.replace("_", "-"), "assessment.judge." + key, hint, description)


# Namespace -> explicit overrides; parser defaults are deliberately excluded.
def overrides(args):
    from trlx import TrlxError

    result = {key.removeprefix("override:"): value for key, value in vars(args).items() if key.startswith("override:")}
    if getattr(args, "no_lora", False):
        if any(key.startswith("peft.") for key in result):
            raise TrlxError("--no-lora cannot be combined with --lora-* settings; "
                            "remove --no-lora to use the adapter settings, or remove "
                            "the --lora-* flags for full fine-tuning")
        result["peft"] = None
    if getattr(args, "no_replay", False):
        if any(key.startswith("replay.") for key in result):
            raise TrlxError("--no-replay cannot be combined with --replay-* settings; "
                            "remove --no-replay to configure replay, or remove "
                            "the --replay-* flags to disable it")
        result["replay"] = None
    # Any reward-family flag replaces the configured [rewards].funcs list.
    tokens = getattr(args, "reward_tokens", None)
    if tokens:
        result["rewards.funcs"] = reward_entries(tokens)
    return result
