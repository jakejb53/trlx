"""Typed, discoverable CLI overrides; absent options never replace config values."""

import argparse
import dataclasses
import enum
import functools
import textwrap
import tomllib
import types
import typing


# Parser and startup review share override names, types, and descriptions.
@dataclasses.dataclass(frozen=True)
class Setting:
    flag: str
    key: str
    hint: object
    description: str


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


# The type's alternatives decide whether an unquoted value is literal text.
def _alternatives(hint):
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        return typing.get_args(hint)
    return (hint,)


# Parse scalar strings naturally and structured values with TOML, not eval.
# "None" retains the config loader's explicit spelling for nullable fields.
def parse_value(raw, hint):
    alternatives = _alternatives(hint)
    if raw == "None" and type(None) in alternatives:
        return raw
    for item in alternatives:
        if typing.get_origin(item) is typing.Literal and raw in typing.get_args(item):
            return raw
    scalar_string = all(
        item is str or item is type(None) or isinstance(item, type) and issubclass(item, enum.Enum)
        for item in alternatives
    )
    if scalar_string:
        if raw.startswith('"'):
            try:
                return tomllib.loads("value = " + raw)["value"]
            except tomllib.TOMLDecodeError as error:
                raise argparse.ArgumentTypeError(
                    f"invalid quoted string: {error}; pass plain text using shell quotes, "
                    "for example 'text with spaces', without embedding unmatched double quotes"
                ) from error
        return raw
    try:
        return tomllib.loads("value = " + raw)["value"]
    except tomllib.TOMLDecodeError as error:
        # Union fields such as str|list accept a bare name as well as a TOML array.
        if str in alternatives and not raw.startswith(('[', '{', '"', "'")):
            return raw
        raise argparse.ArgumentTypeError(
            f"expected a {type_label(hint)} value: {error}; use TOML syntax and shell-quote "
            "structured values, for example '[1, 2]' or '{name = \"value\"}'; "
            "use lowercase true/false for booleans"
        ) from error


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


# One field maps its CLI spelling directly to an effective-config key.
def _option(group, flag, key, hint, help_text, *, choices=None):
    # --dataset addresses the primary source in either split mode, not a TOML alias.
    setting = "dataset.dataset or dataset.dataset_train, according to split" if key == "dataset.source" else key
    text = f"{help_text} Config: {setting}; omitted CLI options retain the config value."
    kwargs = {"dest": "override:" + key, "default": argparse.SUPPRESS, "help": text.replace("%", "%%")}
    if choices is not None:
        kwargs["choices"] = choices
    non_null = [item for item in _alternatives(hint) if item is not type(None)]
    if non_null == [bool] and type(None) in _alternatives(hint):
        action = group.add_argument(flag, nargs="?", const=True, type=_boolean_or_none,
                                    metavar="{true,false,None}", **kwargs)
        action.setting = Setting(flag, key, hint, help_text)
        negative = dict(kwargs, help=f"Set {key} to false for this run.")
        group.add_argument("--no-" + flag[2:], action="store_false", **negative)
        return
    if non_null == [bool]:
        kwargs["action"] = argparse.BooleanOptionalAction
    else:
        kwargs["type"] = functools.partial(parse_value, hint=hint)
        kwargs["metavar"] = "VALUE"
        kwargs["help"] += f" Type: {type_label(hint)}."
    action = group.add_argument(flag, **kwargs)
    action.setting = Setting(flag, key, hint, help_text)


# These controls are shared by the launch parser and its pre-launch review.
def add_run_settings(parser, training):
    _option(parser, "--gpus", "run.gpus", str, "Visible device indices, e.g. 0,1, or all.")
    if training:
        _option(parser, "--strategy", "run.strategy", str,
                "Launch strategy; auto is selected after this review; ddp/fsdp require multiple GPUs.",
                choices=["auto", "ddp", "fsdp"])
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
        ("--dataset", "dataset.source", str, "Source: .jsonl/.json/.csv/.parquet or org/name:split. To hold out evaluation rows, use --dataset PATH --split --eval-fraction 0.1."),
        ("--eval-fraction", "dataset.eval_fraction", float, "Evaluation share, strictly between 0 and 1; use with --dataset PATH --split, not --dataset-train or --dataset-eval."),
        ("--shuffle-eval-data", "dataset.shuffle_eval_data", bool,
         "Randomly select the evaluation share instead of the final rows; requires --split. "
         "Uses data_seed when set, otherwise seed; preserves row order within each set. Default: disabled."),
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
        wrapper.append(("--include-reasoning", "dataset.include_reasoning", bool,
                        "Include a nonempty separate reasoning column in raw messages rows with exactly "
                        "one assistant response. Map in memory to the validated template's native field "
                        "for training, evaluation, and replay. Missing or conflicting reasoning, rendering "
                        "failures, and reasoning excluded by the loss mask are errors. Default: disabled."))
        wrapper.append(("--synthetic-dataset-eval", "dataset.synthetic_dataset_eval", bool,
                        "CPT text only: generate one summary per source row with the starting model; "
                        "use --max-length as the generation limit. Train on all source rows, skip startup "
                        "eval inspection, and save synthetic-eval.jsonl in this run for evaluation and resume. "
                        "Replaces configured eval sources; conflicts with explicit --split, --eval-fraction, "
                        "or --dataset-eval. Default: disabled. check validates without generating. "
                        "Requires [prompts].synthetic_eval_summary relative to the config directory; "
                        "init writes prompts/synthetic-eval-summary.prompt with required {text}. No fallback."))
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
    specific = parser.add_argument_group(f"{method_name} settings")
    shared_names = {field.name for field in dataclasses.fields(TrainingArguments)}
    hints = typing.get_type_hints(method.config_cls)
    owned = set(config.MODEL_LOADING_FIELDS) | config.STRATEGY_FIELDS | config.BASELINE_FIELDS
    if "rewards" in method.blocks:
        owned |= set(config.VLLM_FORCED)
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
    _option(extra, "--ranges", "ranges", dict, 'Metric ranges as a TOML table, e.g. \'{loss=[0,5], eval_loss=[0,5]}\'.')
    if "preflight" in method.blocks:
        _option(extra, "--preflight-rows", "preflight.rows", int, "Train rows to score for off-policy warnings; positive integer.")
        _option(extra, "--offpolicy-logp-per-token", "preflight.offpolicy_logp_per_token", float, "Off-policy warning threshold.")
    if "rewards" in method.blocks:
        action = extra.add_argument(
            "--reward", action="append", metavar="NAME_OR_TABLE",
            help="Required unless configured. Repeat for multiple rewards; replaces the configured list. "
                 "Use a name, model ID, module:function, or a TOML factory table. "
                 "llm_judge requires args.rubric_file: an authored .prompt path relative to the config directory; "
                 "inline rubric is removed. init creates only llm-judge.prompt.example guidance. "
                 "Example: --reward '{name=\"reference_match\",args={column=\"answer\",mode=\"equals\"}}'. "
                 "A running TRL-compatible vLLM weight-transfer server is also required; set --vllm-server-base-url.",
        )
        action.setting = Setting("--reward", "rewards.funcs", str | dict, action.help)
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
    if getattr(args, "reward", None):
        entries = []
        for raw in args.reward:
            try:
                entry = tomllib.loads("value = " + raw)["value"] if raw.lstrip().startswith("{") else raw
            except tomllib.TOMLDecodeError as error:
                raise TrlxError(f"--reward: invalid TOML factory: {error}; "
                                "shell-quote the complete table, for example "
                                "--reward '{name=\"reference_match\",args={column=\"answer\",mode=\"equals\"}}'; "
                                "for a reward without arguments, pass its name instead") from error
            entries.append(entry)
        result["rewards.funcs"] = entries
    return result
