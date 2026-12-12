"""Review tuning settings and full-scan evidence before weights load or run files change."""

import contextlib
import dataclasses
import enum
import json
import math
import re
import shlex
import shutil
import sys
import textwrap
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from trlx import TrlxError, config, options, toml_write


# These lists select presentation only. Values and types always come from the
# resolved configuration and installed libraries, never a second defaults table.
_COMMON = frozenset("""
    num_train_epochs max_steps learning_rate optim lr_scheduler_type warmup_steps
    weight_decay max_grad_norm per_device_train_batch_size gradient_accumulation_steps
    bf16 fp16 gradient_checkpointing seed train_sampling_strategy
    eval_strategy eval_steps per_device_eval_batch_size
    load_best_model_at_end metric_for_best_model greater_is_better
""".split())
# Advanced tuning is shown only when configured; merely appearing in the input
# document never makes an operational setting eligible for the review.
_EXPLICIT_TUNING = frozenset("""
    adam_beta1 adam_beta2 adam_epsilon optim_args lr_scheduler_kwargs
    gradient_checkpointing_kwargs data_seed eos_token pad_token generation_kwargs
    peft.init_lora_weights
""".split())
_GENERATION = frozenset("""
    max_completion_length temperature top_p top_k min_p repetition_penalty
""".split())
_POLICY = frozenset("""
    num_generations num_generations_eval generation_batch_size steps_per_generation
    beta num_iterations epsilon epsilon_high mask_truncated_completions
    disable_dropout sync_ref_model shuffle_dataset
""".split())
_METHOD = {
    "sft": frozenset("max_length truncation_mode packing padding_free completion_only_loss assistant_only_loss loss_type shuffle_dataset".split()),
    "dpo": frozenset("max_length truncation_mode loss_type beta label_smoothing f_divergence_type use_weighting disable_dropout precompute_ref_log_probs sync_ref_model".split()),
    "kto": frozenset("max_length loss_type beta desirable_weight undesirable_weight disable_dropout precompute_ref_log_probs sync_ref_model".split()),
    "reward": frozenset("max_length center_rewards_coefficient disable_dropout".split()),
    "grpo": _GENERATION | _POLICY | frozenset("loss_type scale_rewards multi_objective_aggregation importance_sampling_level vllm_importance_sampling_correction entropy_coef".split()),
    "rloo": _GENERATION | _POLICY | {"normalize_advantages", "reward_clip_range"},
    "distillation": _GENERATION | {"beta", "disable_dropout", "shuffle_dataset"},
}
_LORA = {"r", "lora_alpha", "lora_dropout", "target_modules"}
_LOSS_FEATURES = {
    "discopop": {"discopop_tau"},
    "sapo": {"sapo_temperature_neg", "sapo_temperature_pos"},
    "vespo": {"vespo_k_pos", "vespo_lambda_pos", "vespo_k_neg", "vespo_lambda_neg"},
}

# Feature details appear only with the feature that consumes them. Explicit
# settings still pass through _applicable so disabled features cannot look active.
_FEATURES = {
    "packing": {"packing_strategy", "eval_packing"},
    "precompute_ref_log_probs": {"precompute_ref_batch_size"},
    "sync_ref_model": {"ref_model_mixup_alpha", "ref_model_sync_steps"},
    "use_liger_kernel": {"use_liger_kernel", "liger_kernel_config"},
    "torch_compile": {"torch_compile", "torch_compile_backend", "torch_compile_mode"},
    "activation_offloading": {"activation_offloading"},
    "use_adaptive_entropy": {"use_adaptive_entropy", "entropy_coef_min", "entropy_coef_max", "entropy_coef_delta", "entropy_target"},
    "vllm_importance_sampling_correction": {"vllm_importance_sampling_mode", "vllm_importance_sampling_clip_max", "vllm_importance_sampling_clip_min"},
}
_SECRET = re.compile(r"^(?:token|hub_token|push_to_hub_token|api_token)$|(?:^|_)(?:api_key|access_token|refresh_token|password|secret|authorization|credential)$", re.I)
_AUTO_NOTES = {
    "completion_only_loss": "Automatic: completion-only for prompt/completion data; full sequence for language-modeling data.",
    "generation_batch_size": "Automatic: derived in each worker from batch size, GPU count, and steps per generation.",
    "steps_per_generation": "Automatic: follows gradient accumulation unless generation batch size is set.",
    "eval_packing": "Inherits packing.",
    "num_generations_eval": "Inherits num-generations.",
    "epsilon_high": "Inherits epsilon.",
    "peft.target_modules": "Inferred from the model architecture after loading.",
}


# Flatten only config sections; nested trainer dictionaries remain one CLI value.
def _explicit_keys(document):
    blocks = {"model", "teacher", "dataset", "peft", "run", "preflight", "replay", "verify", "rewards"}
    keys = set()
    for key, value in document.items():
        if key in blocks and isinstance(value, dict):
            keys.update(f"{key}.{name}" for name in value)
        else:
            keys.add(key)
    return keys


# Selection follows tuning relevance, the chosen trainer, and enabled features.
# Explicit config/CLI values cannot bypass these presentation allowlists.
def _selected(cfg):
    selected = set(_COMMON | _METHOD[cfg.method.name])
    selected.update(_explicit_keys(cfg.document) & _EXPLICIT_TUNING)
    selected.update({"model.dtype", "dataset.eval_fraction", "dataset.shuffle_eval_data", "rewards.funcs"})
    if cfg.dataset.shuffle_eval_data:
        selected.add("data_seed")
    if cfg.dataset.exclude_truncated_rows:
        selected.add("dataset.exclude_truncated_rows")
    if cfg.method.name == "sft":
        selected.add("dataset.synthetic_dataset_eval")
        if cfg.dataset.include_reasoning:
            selected.add("dataset.include_reasoning")
        if cfg.dataset.reasoning_only_loss:
            selected.add("dataset.reasoning_only_loss")
        if cfg.dataset.masked_loss_weight is not None:
            selected.add("dataset.masked_loss_weight")
        # The decay settings exist only beside the weight (config.py).
        if cfg.dataset.masked_loss_weight_end_value is not None:
            selected.add("dataset.masked_loss_weight_end_value")
        if cfg.dataset.masked_loss_weight_end_decay is not None:
            selected.add("dataset.masked_loss_weight_end_decay")
    for feature, details in _FEATURES.items():
        if getattr(cfg.args, feature, False):
            selected.update(details)
    if cfg.peft is not None:
        selected.update("peft." + name for name in _LORA)
    if cfg.teacher is not None:
        selected.add("teacher.dtype")
    if cfg.replay is not None:
        selected.update({"replay.fraction", "replay.kl_coef"})
    loss = getattr(cfg.args, "loss_type", None)
    losses = [loss] if isinstance(loss, str) else loss or []
    if len(losses) > 1:
        selected.add("loss_weights")
    for loss, details in _LOSS_FEATURES.items():
        if loss in losses:
            selected.update(details)
    if getattr(cfg.args, "f_divergence_type", None) == "alpha_divergence":
        selected.add("f_alpha_divergence_coef")
    return selected


# Omit controls known to be unused even when present in the input document.
def _applicable(key, cfg, controls):
    args = cfg.args
    evaluation = cfg.dataset.eval_enabled and args.eval_strategy != "no"
    if key.startswith("run."):
        return True
    if key.startswith("peft."):
        return cfg.peft is not None
    if key.startswith("teacher."):
        return cfg.teacher is not None
    if key.startswith("replay."):
        return cfg.replay is not None
    if key.startswith("preflight."):
        return cfg.preflight is not None
    if key.startswith("rewards."):
        # For kto the [rewards] block is the rule gate of generated data (SPEC 2.12).
        return cfg.rewards is not None or (cfg.generation is not None and bool(cfg.generation.rules))
    if key == "dataset.dataset_train":
        return False  # --dataset already addresses the primary source in either mode.
    if key in {"dataset.eval_fraction", "dataset.shuffle_eval_data"}:
        return cfg.dataset.split
    if key == "dataset.dataset_eval":
        return not cfg.dataset.split and cfg.dataset.eval_source is not None
    if key == "num_train_epochs":
        return args.max_steps <= 0
    if key == "max_steps":
        return args.max_steps > 0
    if key == "data_seed":
        return args.data_seed is not None
    if key == "gradient_checkpointing_kwargs":
        return args.gradient_checkpointing
    if (key.startswith("eval_") and key != "eval_strategy") or key in {"per_device_eval_batch_size", "num_generations_eval"}:
        if not evaluation:
            return False
    if key == "eval_steps":
        return args.eval_strategy == "steps"
    if key == "save_steps":
        return args.save_strategy == "steps"
    if key == "save_total_limit":
        return args.save_strategy != "no"
    if key == "logging_steps":
        return args.logging_strategy == "steps"
    if key in {"metric_for_best_model", "greater_is_better"}:
        return args.load_best_model_at_end or args.lr_scheduler_type in {"reduce_lr_on_plateau", "greedy"}
    if key in {"resume_from_checkpoint", "ignore_data_skip", "restore_callback_states_from_checkpoint"}:
        return bool(args.resume_from_checkpoint)
    if key == "run_name":
        return cfg.document.get("run_name") not in (None, "None")
    loss = getattr(args, "loss_type", None)
    losses = [loss] if isinstance(loss, str) else loss or []
    for loss, details in _LOSS_FEATURES.items():
        if key in details and loss not in losses:
            return False
    if key == "f_alpha_divergence_coef":
        return args.f_divergence_type == "alpha_divergence"
    # Generation dictionaries override sampling-only controls. Temperature and
    # completion length also affect training, so their separate roles are explained.
    generation = getattr(args, "generation_kwargs", None) or {}
    if key in {"top_p", "top_k", "min_p", "repetition_penalty", "cache_implementation"} and key in generation:
        return False
    for feature, details in _FEATURES.items():
        if key in details and key != feature and not getattr(args, feature, False):
            return False
    if key.startswith("vllm_"):
        if not getattr(args, "use_vllm", False):
            return False
        server = args.vllm_mode == "server"
        if key in {"vllm_gpu_memory_utilization", "vllm_max_model_length", "vllm_tensor_parallel_size", "vllm_enable_sleep_mode"}:
            return not server
        if key.startswith("vllm_server_"):
            if not server:
                return False
            if key in {"vllm_server_host", "vllm_server_port"}:
                return args.vllm_server_base_url is None
            if key == "vllm_server_base_url":
                return args.vllm_server_base_url is not None
    if key == "truncation_mode" and getattr(args, "packing", False):
        return False
    return True


# Convert dataset references back to the syntax accepted by the public CLI.
def _reference(value):
    if isinstance(value, config.DatasetRef):
        return value.source if value.split is None else f"{value.source}:{value.split}"
    return value


# Worker-dependent automatic inputs must not masquerade as supervisor-derived facts.
def _value(key, cfg, controls):
    if key == "ranges":
        return cfg.ranges
    if key in {"generation_batch_size", "steps_per_generation"}:
        value = cfg.document.get(key)
        return None if value == "None" else value
    if "." not in key:
        if key == "output_dir" and cfg.args.resume_from_checkpoint:
            from pathlib import Path

            return str(Path(cfg.args.output_dir).parent)
        return getattr(cfg.args, key)
    block, name = key.split(".", 1)
    if block == "run":
        return controls[name]
    if block == "dataset":
        name = {"dataset_eval": "eval_source"}.get(name, name)
        return _reference(getattr(cfg.dataset, name))
    if block == "rewards":
        return cfg.document["rewards"]["funcs"]
    return _reference(getattr(getattr(cfg, block), name))


# Normalize instantiated library values without mistaking representation changes for redaction.
def _plain(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {name: _plain(item) for name, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(item) for item in (sorted(value) if isinstance(value, set) else value)]
    return value


# Redact credential fields recursively, including credentials embedded in URLs.
# api_key names an environment variable in trlx, but is still withheld here so
# custom reward arguments cannot accidentally print a literal secret.
def _redact(value, key=""):
    if _SECRET.search(key) and value is not None:
        return "<redacted>"
    if isinstance(value, dict):
        return {name: _redact(item, name) for name, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_redact(item) for item in (sorted(value) if isinstance(value, set) else value)]
    if isinstance(value, str) and "://" in value:
        try:
            parts = urlsplit(value)
            host = parts.netloc.rsplit("@", 1)[-1]
            netloc = "<redacted>@" + host if "@" in parts.netloc else host
            pairs = parse_qsl(parts.query, keep_blank_values=True)
            safe_pairs = [(name, _redact(item, name)) for name, item in pairs]
            if netloc == parts.netloc and safe_pairs == pairs:
                return value
            query = urlencode(safe_pairs)
            return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
        except ValueError:
            return "<redacted URL>"
    return value


# Nested nulls introduced by library dataclasses have no faithful TOML spelling.
def _contains_none(value):
    if isinstance(value, dict):
        return any(_contains_none(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_none(item) for item in value)
    return value is None


# One shell token for a scalar in the flat CLI grammar: text is literal, numbers
# and booleans use their CLI spelling. Nested values have no token (None).
def _token(value):
    if isinstance(value, enum.Enum):
        value = value.value
    if isinstance(value, str):
        return shlex.quote(value)
    if isinstance(value, (bool, int, float)):
        return toml_write.format_value(value)
    return None


# Join one flag occurrence per group of tokens; any inexpressible token voids the fragment.
def _occurrences(flag, groups):
    fragments = []
    for tokens in groups:
        if not tokens or any(token is None for token in tokens):
            return None
        fragments.append(f"{flag} {' '.join(tokens)}")
    return " ".join(fragments) if fragments else None


# One [rewards].funcs entry in the reward flag family (options.REWARD_FLAGS):
# --reward NAME for a bare string; for a table, the built-in's declaring flag
# with its positional args, then one modifier occurrence per args value, then
# --reward-weight when the entry carries a weight. An args key with no
# modifier (a trl.rewards factory's arguments) has no CLI form: None.
def _reward_fragment(entry):
    if isinstance(entry, str):
        return f"--reward {shlex.quote(entry)}"
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
        return None
    args, weight = dict(entry.get("args") or {}), entry.get("weight")
    kind = options.REWARD_BY_NAME.get(entry["name"])
    if kind is None:
        if entry.get("args") is not None:
            return None
        pieces = [f"--reward {shlex.quote(entry['name'])}"]
    else:
        tokens = [_token(args.pop(key, None)) for key in kind.positional]
        if any(token is None for token in tokens):
            return None
        pieces = [" ".join([kind.flag, *tokens])]
        for flag, key in kind.modifiers.items():
            if key not in args:
                continue
            value = args.pop(key)
            if flag in kind.repeatable and not isinstance(value, list):
                return None
            for item in value if flag in kind.repeatable else [value]:
                token = _token(item)
                if token is None:
                    return None
                pieces.append(f"{flag} {token}")
        if args:
            return None
    if weight is not None:
        token = _token(weight)
        if token is None:
            return None
        pieces.append(f"{options.WEIGHT_FLAG} {token}")
    return " ".join(pieces)


# Render one valid override fragment in the flat CLI grammar (options.shape):
# repeated flags for lists, positional tokens for tuples, KEY VALUE per key for
# tables, METRIC LOW HIGH per metric for ranges, literal text for strings. None
# is legal only where a lone None token is accepted (scalars and lists); tables,
# tuples, nested values, and empty collections have no spelling and return None
# so the caller shows them as comments.
def _argument(setting, value):
    kind = setting.shape
    if value is None:
        return f"{setting.flag} None" if kind in ("scalar", "list", "bool") and config.admits_none(setting.hint) else None
    if isinstance(value, bool) and kind == "bool":
        return setting.flag if value else "--no-" + setting.flag[2:]
    if _contains_none(value):
        return None
    if kind == "rewards":
        return _reward_fragment(value)
    if kind == "list":
        items = value if isinstance(value, list) else [value]
        return _occurrences(setting.flag, [[_token(item)] for item in items])
    if kind == "pairs":
        return _occurrences(setting.flag, [[_token(item) for item in pair] for pair in value]) \
            if isinstance(value, list) and all(isinstance(pair, list) for pair in value) else None
    if kind == "tuple":
        return _occurrences(setting.flag, [[_token(item) for item in value]]) if isinstance(value, list) else None
    if kind == "table":
        return _occurrences(setting.flag, [[shlex.quote(name), _token(item)] for name, item in value.items()]) \
            if isinstance(value, dict) else None
    if kind == "ranges":
        return _occurrences(setting.flag, [[shlex.quote(metric), _token(low), _token(high)]
                                           for metric, (low, high) in value.items()])
    # Scalar: a configured table on a PATH_FIELDS option (deepspeed) is config-only.
    token = _token(value)
    return f"{setting.flag} {token}" if token is not None else None


# The first help sentence identifies the control; full reference help stays in --help.
# Automatic and precedence notes take priority over brevity because they affect meaning.
def _description(setting, value, cfg):
    description = setting.description.split(" Library default when absent from config:", 1)[0]
    description = " ".join(description.replace("%%", "%").split())
    description = re.split(r"(?<=[.!?])\s+(?=[A-Z])", description, maxsplit=1)[0]
    if value is None and setting.key in _AUTO_NOTES:
        description = _AUTO_NOTES[setting.key]
    generation = getattr(cfg.args, "generation_kwargs", None) or {}
    if setting.key == "temperature" and "temperature" in generation:
        description = "Training/scoring temperature; generation temperature is overridden by --generation-kwargs."
    if setting.key == "max_completion_length" and any(name in generation for name in ("max_new_tokens", "max_tokens")):
        description = "Trainer completion-length setting; generation length is overridden by --generation-kwargs."
    return f"{description} Type: {options.type_label(setting.hint)}."


# Every row is constructed before column sizing, so long values cannot misalign comments.
def render(cfg, *, width=None):
    controls = config.run_settings(cfg.document)
    selected = _selected(cfg)
    rows = []
    # Only forced tuning controls belong here; launch/display policy is omitted.
    forced = {}
    if cfg.method.name == "sft" and cfg.args.packing and cfg.args.packing_strategy in {"bfd", "bfd_split"}:
        forced["padding_free"] = True
    if cfg.replay is not None and cfg.replay.kl_coef > 0:
        forced.update(config.REPLAY_KL_FORCED)
    for setting in options.settings(cfg.method.name):
        key = setting.key
        if key not in selected or not _applicable(key, cfg, controls):
            continue
        if key in forced:
            continue
        value = _value(key, cfg, controls)
        values = value if key == "rewards.funcs" else [value]
        for item in map(_plain, values):
            safe = _redact(item, key.rsplit(".", 1)[-1])
            # Redacted or non-nullable automatic values are explanatory comments,
            # never plausible override commands containing placeholders.
            redacted = safe != item
            argument = None if redacted else _argument(setting, safe)
            description = _description(setting, item, cfg)
            if argument is None:
                detail = "automatic/unset" if item is None else repr(safe)
                description = f"{setting.flag}: {detail}. {description}"
            rows.append((argument or "", description))
    if cfg.peft is None:
        rows.append(("--no-lora", "Full fine-tuning; LoRA is disabled. Type: bool."))
    for key, value in forced.items():
        source = "TRL packing" if key == "padding_free" else "trlx"
        rows.append(("", f"{key} = {value!r}; set by {source} and cannot be overridden for this run."))

    terminal_width = width if width is not None else shutil.get_terminal_size().columns
    # The comment column follows the longest argument within a fixed limit, which
    # covers every option with a short value. A longer argument (a path, a model
    # name, a pattern) must not push the comments of all other rows away from their
    # arguments, so it gets its own line and its comment starts on the next one, in
    # the shared column. The limit does not depend on the terminal width: the gap is
    # the defect, and a wide terminal does not remove it. Values are never shortened
    # or split: an argument wider than the terminal is wrapped by the terminal alone,
    # and no data is hidden.
    limit = 40
    column =max((len(argument) for argument, _ in rows if len(argument) <= limit), default=0) + 3
    comment_width = max(40, terminal_width - column - 2)
    lines = ["Training tuning settings:", ""]
    for argument, description in rows:
        pieces = textwrap.wrap(description, width=comment_width, break_long_words=False, break_on_hyphens=False)
        if len(argument) > limit:
            lines.append(argument)
            argument = ""
        for index, piece in enumerate(pieces):
            lines.append(f"{argument if index == 0 else '':<{column}}# {piece}")
    return "\n".join(lines) + "\n"


# Large row-index lists remain in the report; terminal previews state their full size.
def _evidence_preview(value):
    if isinstance(value, dict):
        return {key: _evidence_preview(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        preview = [_evidence_preview(item) for item in value[:5]]
        return {"count": len(value), "first": preview} if len(value) > 5 else preview
    return value


# Each notice carries its basis and evidence, without turning a heuristic into a verdict.
def format_finding(finding):
    text = f"assessment [{finding['basis']}]: {finding['summary']}"
    if finding.get("evidence"):
        text += "\n  Evidence: " + json.dumps(_evidence_preview(finding["evidence"]), ensure_ascii=False)
    if finding.get("recommendation"):
        text += "\n  Recommendation: " + finding["recommendation"]
    return text


# Associations select presentation only; CLI definitions and resolved config own names and values.
_ASSESSMENT_SETTINGS = {
    "effective_batch": "per_device_train_batch_size gradient_accumulation_steps",
    "training_budget": "num_train_epochs max_steps warmup_steps dataloader_drop_last",
    "warmup_entire_run": "warmup_steps num_train_epochs max_steps",
    "generation_schedule_incompatible": "per_device_train_batch_size generation_batch_size steps_per_generation num_generations",
    "prompt_groups": "per_device_train_batch_size gradient_accumulation_steps generation_batch_size steps_per_generation num_generations num_iterations",
    "empty_training_batches": "per_device_train_batch_size gradient_accumulation_steps generation_batch_size steps_per_generation num_generations dataloader_drop_last",
    "kto_kl_batch": "loss_type per_device_train_batch_size train_sampling_strategy gradient_accumulation_steps",
    "kto_parallel_kl_groups": "per_device_train_batch_size dataset_num_proc",
    "kto_singleton_kl": "per_device_train_batch_size",
    "kto_weighted_balance": "desirable_weight undesirable_weight",
    "dpo_aot_batch": "loss_type per_device_train_batch_size gradient_accumulation_steps",
    "dpo_inactive_smoothing": "loss_type label_smoothing",
    "reward_filtered_pairs": "max_length",
    "replay_exposure": "replay.dataset replay.fraction replay.kl_coef",
    "evaluation_coverage": "dataset.split dataset.eval_fraction dataset.dataset_eval eval_strategy eval_steps",
    "lora_scale": "peft.r peft.lora_alpha peft.use_rslora peft.rank_pattern peft.alpha_pattern",
    "model_context_budget": "max_length max_prompt_length max_completion_length generation_kwargs",
    "distillation_vocab_size": "model.path teacher.path",
    "distillation_token_ids": "model.path teacher.path",
    "quality_input_limits": "assessment.quality_dataset assessment.quality_max_length",
    "quality_context_budget": "assessment.quality_max_length assessment.quality_max_new_tokens",
    "quality_overlap": "assessment.quality_dataset",
}


# Null evidence is unknown, not zero; enum implementation names are not operator terminology.
def _assessment_value(value):
    value = _plain(value)
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,}"
    return str(value).removeprefix("IntervalStrategy.")


# Wrap prose without splitting CLI flags, paths, or identifiers; no value is truncated.
def _assessment_paragraph(text, width, indent="  "):
    return textwrap.wrap(text, width=max(width, len(indent) + 20), initial_indent=indent,
                         subsequent_indent=indent, break_long_words=False, break_on_hyphens=False)


# Retain nested field names and explicitly count previews; full evidence stays in the report.
def _assessment_evidence(evidence, width, indent="    ", *, literal_keys=False):
    lines = []
    for key, value in evidence.items():
        label = {"limitation": "Limits of this estimate", "eval_loss_tokens": "Evaluation tokens contributing to loss",
                 "train_rows": "Prepared training rows", "eval_rows": "Prepared evaluation rows",
                 "eval_strategy": "Evaluation schedule"}.get(key, key.replace("_", " ").capitalize())
        if literal_keys:
            label = key
        if isinstance(value, dict) and value:
            lines.extend(_assessment_paragraph(label + ":", width, indent))
            # Module patterns are executable matching expressions, not prose labels.
            lines.extend(_assessment_evidence(value, width, indent + "  ",
                         literal_keys=literal_keys or key in {"rank_pattern", "alpha_pattern"}))
        elif isinstance(value, (list, tuple)):
            suffix = f"{len(value):,} entries; first 5 shown" if len(value) > 5 else f"{len(value):,} entries"
            if any(isinstance(item, (dict, list, tuple)) for item in value[:5]):
                lines.extend(_assessment_paragraph(f"{label}: {suffix}", width, indent))
                for index, item in enumerate(value[:5]):
                    lines.extend(_assessment_evidence({f"entry {index}": item}, width, indent + "  "))
            else:
                preview = ", ".join(_assessment_value(item) for item in value[:5])
                lines.extend(_assessment_paragraph(f"{label}: {suffix}" + (f" ({preview})" if preview else ""), width, indent))
        else:
            text = "none" if isinstance(value, dict) and not value else _assessment_value(value)
            if key == "eval_strategy":
                text = {"epoch": "at the end of each epoch", "steps": "at the configured step interval",
                        "no": "disabled"}.get(text.lower(), text)
            elif key == "max_steps" and isinstance(value, (int, float)) and value <= 0:
                text += " (inactive; epoch count determines the budget)"
            elif key == "budget_source":
                text = {"num_train_epochs": "epoch count (--num-train-epochs)",
                        "max_steps": "update limit (--max-steps)"}.get(value, text)
            lines.extend(_assessment_paragraph(f"{label}: {text}", width, indent))
    return lines


# Source-row percentages use source rows, never packed-block or retained-row denominators.
def _assessment_finding(finding, profile):
    code = finding["code"]
    evidence = dict(finding.get("evidence") or {})
    summary = finding["summary"]
    if code in {"data.train.truncated_rows", "data.eval.truncated_rows"}:
        split = code.split(".")[1]
        indices = evidence.get("truncated_rows")
        source = profile.get(split) or {}
        rows = source.get("rows")
        if indices is not None and rows:
            name = "Training" if split == "train" else "Evaluation"
            summary = f"{name}: {len(indices):,} of {rows:,} rows ({len(indices) / rows:.1%}) will lose tokens."
            evidence.pop("split", None)
            evidence.pop("truncated_rows")
            evidence = {"affected_row_indices (zero-based, within this split)": indices, **evidence}
        # These totals cover ALL preparation losses, including dropped rows; do not
        # attribute them solely to truncation or fabricate counts after scan errors.
        evidence.update({"total_source_tokens": source.get("raw_tokens"),
                         "tokens_retained_after_preparation": source.get("retained_tokens"),
                         "tokens_discarded_by_all_preparation": source.get("discarded_tokens")})
    elif code == "effective_batch":
        summary = f"Batch per optimizer update: {_assessment_value(evidence['effective_batch'])} entries."
        evidence.pop("effective_batch")
    elif code == "training_budget":
        summary = f"Training duration: approximately {_assessment_value(evidence['updates'])} optimizer updates."
        evidence.pop("updates")
    elif code == "evaluation_coverage" and finding["severity"] == "info":
        summary = "Evaluation coverage"
    elif code == "lora_scale":
        divisor = "sqrt(rank)" if evidence.get("use_rslora") else "rank"
        summary = f"LoRA scaling: {_assessment_value(evidence['default_scale'])} (alpha / {divisor})."
        evidence.pop("default_scale")
    return summary, evidence


# Data repair has no tuning cure. Sequence findings show only the selected method's controls.
def _assessment_setting_keys(finding, cfg):
    code = finding["code"]
    if code.startswith("data.overlap."):
        return "dataset.source dataset.split dataset.eval_fraction dataset.dataset_eval".split()
    if code.startswith("data."):
        split, issue = code.split(".")[1:]
        if issue not in {"truncated_rows", "dropped_rows", "zero_loss_rows", "boundary_mismatch_rows", "errors"}:
            return []
        keys = ["max_length"]
        if cfg.method.name == "sft":
            # Evaluation may override packing independently. Only inherit the
            # training switch when eval_packing is unset, as the profiler does.
            packing = cfg.args.packing
            if split == "eval" and cfg.args.eval_packing is not None:
                packing = cfg.args.eval_packing
                keys.append("eval_packing")
            else:
                keys.append("packing")
                if split == "eval":
                    keys.append("eval_packing")
            keys.append("packing_strategy" if packing else "truncation_mode")
            keys.append("dataset_kwargs")
        elif cfg.method.name == "dpo":
            keys.append("truncation_mode")
        if issue in {"zero_loss_rows", "boundary_mismatch_rows", "errors"}:
            keys += ["completion_only_loss", "assistant_only_loss", "chat_template_path"]
        if issue == "truncated_rows":
            # Truncated rows exist only while exclusion is off, so this always presents the alternative.
            keys.append("dataset.exclude_truncated_rows")
        return keys
    return _ASSESSMENT_SETTINGS.get(code, "").split()


# Explain each displayed current value using shared metadata, with context for inherited controls.
def _assessment_setting_lines(finding, cfg, profile, settings, controls, width):
    lines = []
    for key in _assessment_setting_keys(finding, cfg):
        setting = settings.get(key)
        # Split-specific selection above already resolved packing applicability;
        # the tuning-list filter only knows the TRAIN packing configuration.
        split_specific = finding["code"].startswith("data.") and key in {"packing", "eval_packing", "packing_strategy", "truncation_mode"}
        if setting is None or not split_specific and not _applicable(key, cfg, controls):
            continue
        if key == "assessment.quality_max_new_tokens" and cfg.assessment.quality_preset in {"language_modeling", "preference"}:
            continue  # These presets score existing tokens and never generate responses.
        value = _plain(_value(key, cfg, controls))
        # Empty optional dictionaries and absent template overrides have no effect here.
        if key in {"dataset_kwargs", "generation_kwargs", "chat_template_path"} and not value:
            continue
        safe = _redact(value, key.rsplit(".", 1)[-1])
        argument = _argument(setting, safe) if safe == value else None
        if argument is None:
            argument = f"{setting.flag}: {'automatic/unset' if safe is None else safe}"
        description = _description(setting, value, cfg).rsplit(" Type:", 1)[0]
        if key == "max_length":
            description = "Sequence token limit; increasing it can retain more content and requires more memory."
        elif key == "truncation_mode":
            description = {"keep_start": "Keeps the beginning; excess tokens at the end are discarded.",
                           "keep_end": "Keeps the end; excess tokens at the beginning are discarded."}.get(value, description)
        elif key == "dataset.exclude_truncated_rows":
            description = ("Currently truncating; --exclude-truncated-rows removes these rows from training "
                           "and evaluation instead.")
        elif key == "packing":
            description = ("Combines sequences into blocks; --packing-strategy determines how long sequences are handled."
                           if value else "Prepares sequences individually. If enabling --packing, also review --packing-strategy; some strategies truncate long sequences.")
        elif key == "eval_packing" and value is None:
            description = f"Inherits --packing ({'enabled' if cfg.args.packing else 'disabled'}) for evaluation."
        elif key == "gradient_accumulation_steps":
            description = "Batches accumulated per optimizer update; this does not enlarge each device's individual batch."
        elif key.startswith("peft."):
            description = {
                "peft.r": "Default adapter rank; changes adapter capacity and the scaling denominator.",
                "peft.lora_alpha": "Adapter scaling numerator; changing it changes the adapter contribution.",
                "peft.use_rslora": "Uses alpha / sqrt(rank) when enabled; otherwise alpha / rank.",
                "peft.rank_pattern": "Per-layer rank overrides; an empty table uses the default rank everywhere.",
                "peft.alpha_pattern": "Per-layer alpha overrides; an empty table uses the default alpha everywhere.",
            }[key]
        lines.extend(_assessment_paragraph(argument, width, "      "))
        lines.extend(_assessment_paragraph(description, width, "        "))
    if lines:
        return ["    Relevant settings (current values):", *lines]
    return ["    Action applies to the data; no tuning setting repairs this finding."] if finding["code"].startswith("data.") else []


# Pre-run presentation is separate from runtime notices; neither may mutate persisted evidence.
def render_assessment(report, cfg, *, will_publish=True, width=None):
    # Routine estimates stay in the complete report; only problems warrant review.
    problems = [item for item in report["findings"] if item["severity"] in {"error", "warning"}]
    if not problems:
        return ""
    profile = report["profile"]
    train, evaluation = profile["train"], profile.get("eval")
    width = width if width is not None else shutil.get_terminal_size().columns
    settings = {setting.key: setting for setting in options.settings(cfg.method.name)}
    controls = config.run_settings(cfg.document)
    lines = ["", "Settings assessment:"]
    lines.extend(_assessment_paragraph(
        f"Scanned all {train['rows']:,} training rows and {evaluation['rows'] if evaluation else 0:,} evaluation rows.", width))
    lines.extend(_assessment_paragraph(
        "Measured = observed in the inputs; projected = estimated preparation or training behavior; heuristic = advisory interpretation.", width))
    for severity, heading in (("error", "Errors"), ("warning", "Warnings")):
        findings = [item for item in problems if item["severity"] == severity]
        if not findings:
            continue
        lines.extend(["", heading + ":"])
        for finding in findings:
            summary, evidence = _assessment_finding(finding, profile)
            lines.extend(_assessment_paragraph(f"{summary} ({finding['basis']})", width))
            # Evidence can contain vocabulary items named "token"; these are not
            # credentials. Redaction belongs to the resolved setting values below.
            lines.extend(_assessment_evidence(evidence, width))
            lines.extend(_assessment_setting_lines(finding, cfg, profile, settings, controls, width))
            if finding.get("recommendation"):
                lines.extend(_assessment_paragraph("Recommendation: " + finding["recommendation"], width, "    "))
            lines.append("")
    lines.extend(_assessment_paragraph("Advisory only." + (" Complete evidence will be saved in assessment.json after confirmation." if will_publish else ""), width))
    return "\n".join(lines) + "\n"


# Render the same recorded endpoints in a wide table or lossless labelled rows.
def _recap_lines(rows, *, final, width):
    headers = ("Metric", "Initial" if final else "Previous", "Latest", "Change")
    cells = []
    for row in rows:
        percentage = row["percentage"]
        # Labels retain the measured step even when the recorded value is unavailable.
        def endpoint(value, step, kind=None):
            text = "unavailable" if value is None else f"{100 * value:.2f}%" if percentage else f"{value:.6g}"
            if step is not None:
                text += f" (step {step}" + (f", {kind}" if kind else "") + ")"
            return text

        initial = endpoint(row["initial"], row["initial_step"], row["initial_kind"] if final else None)
        latest = endpoint(row["latest"], row["latest_step"])
        delta = row["delta"]
        if delta is None:
            change = "unavailable"
        elif percentage:
            change = f"{100 * delta:+.2f} pp"
        else:
            change = f"{delta:+.6g}"
            if row["relative_change"] is not None:
                change += f" ({100 * row['relative_change']:+.3g}%)"
        cells.append((row["label"], initial, latest, change))
    widths = [max(len(header), *(len(row[i]) for row in cells)) for i, header in enumerate(headers)]
    if sum(widths) + 8 <= width:
        return ["  " + "  ".join(cell.ljust(size) for cell, size in zip(row, widths)).rstrip()
                for row in [headers, *cells]]
    lines = []
    for label, initial, latest, change in cells:
        lines.extend(_assessment_paragraph(label + ":", width))
        for header, value in zip(headers[1:], (initial, latest, change)):
            lines.extend(_assessment_paragraph(f"{header}: {value}", width, "    "))
    return lines


# Fixed display geometry: both panels together occupy 100 columns, including axes and gutter.
_CHART_ROWS = 13
_CHART_COLUMNS = 39
_AXIS_COLUMNS = 7


# Axis rounding must neither expand the panel nor turn tiny nonzero losses into zero.
def _axis_label(value, resolution=None):
    # Precision follows the tick interval, so a tightly fitted range is not labelled as one value.
    decimals = max(3, math.ceil(-math.log10(resolution))) if resolution else 3
    text = f"{value:.{decimals}f}"
    if len(text) > _AXIS_COLUMNS or (value != 0 and float(text) == 0):
        for precision in range(7, 0, -1):
            text = f"{value:.{precision}g}".replace("e+", "e")
            if len(text) <= _AXIS_COLUMNS:
                break
    return text.rjust(_AXIS_COLUMNS)


# Rasterize every observation with actual step spacing; invalid values break connecting segments.
def _loss_panel(points, completed_steps):
    grid = [[" "] * _CHART_COLUMNS for _ in range(_CHART_ROWS)]
    points = [(step, value) for step, value in points if 0 <= step <= completed_steps]
    finite = [value for _, value in points if isinstance(value, (int, float))
              and not isinstance(value, bool) and math.isfinite(value)]
    low, high = (min(finite), max(finite)) if finite else (None, None)
    # Normalize before subtracting: finite opposite-sign extremes can overflow high - low.
    scale = (max(abs(low), abs(high)) or 1.0) if finite else 1.0
    lower, upper = (low / scale, high / scale) if finite else (0., 0.)
    span = upper - lower
    previous = None
    marks = []
    for step, value in points:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            previous = None
            continue
        x = round(step / max(completed_steps, 1) * (_CHART_COLUMNS - 1))
        y = round((upper - value / scale) / span * (_CHART_ROWS - 1)) if span else _CHART_ROWS // 2
        y = min(_CHART_ROWS - 1, max(0, y))
        if previous is not None:
            x0, y0 = previous
            distance = max(abs(x - x0), abs(y - y0))
            # Multiple measurements sharing a column retain their vertical extent.
            for offset in range(1, distance):
                column = round(x0 + (x - x0) * offset / distance)
                row = round(y0 + (y - y0) * offset / distance)
                grid[row][column] = "."
        marks.append((x, y))
        previous = (x, y)
    # Draw points last so connecting segments can never erase a recorded observation.
    for x, y in marks:
        grid[y][x] = "*"
    if not finite:
        label = "No finite measurements" if points else "No measurements"
        start = (_CHART_COLUMNS - len(label)) // 2
        grid[_CHART_ROWS // 2][start:start + len(label)] = label
    lines = []
    for row, cells in enumerate(grid):
        if not finite or (not span and row != _CHART_ROWS // 2):
            label = " " * _AXIS_COLUMNS
        else:
            fraction = row / (_CHART_ROWS - 1)
            value = ((1 - fraction) * upper + fraction * lower) * scale if span else low
            label = _axis_label(value, span / (_CHART_ROWS - 1) * scale if span else None)
        lines.append(label + " |" + "".join(cells) + "|")
    lines.append(" " * (_AXIS_COLUMNS + 1) + "+" + "-" * _CHART_COLUMNS + "+")
    ticks = [" "] * _CHART_COLUMNS
    for step in sorted({0, completed_steps // 2, completed_steps}):
        text = str(step)
        x = min(round(step / max(completed_steps, 1) * (_CHART_COLUMNS - 1)), _CHART_COLUMNS - len(text))
        ticks[x:x + len(text)] = text
    lines.append(" " * (_AXIS_COLUMNS + 2) + "".join(ticks) + " ")
    return lines


# Both panels retain the full run; each Y axis spans only that curve's observed finite range.
# `labels` titles the method's headline pair (training, evaluation).
def _loss_charts(curves, completed_steps, labels):
    left = _loss_panel(curves["training"], completed_steps)
    right = _loss_panel(curves["evaluation"], completed_steps)
    panel_width = _AXIS_COLUMNS + _CHART_COLUMNS + 3
    lines = [labels[0].upper().center(panel_width) + "  " + labels[1].upper().center(panel_width)]
    lines.extend(a + "  " + b for a, b in zip(left, right))
    lines.append("Optimizer step".center(100))
    lines.append("* recorded value; dots connect observations; independent Y scales.")
    return lines


# The evaluation history is wider than the rest of the report (SPEC 2.11): one
# line per evaluation is only readable when the metrics sit side by side.
_HISTORY_WIDTH = 120


# One row per evaluation: its step, then each selected metric with its Baseline Δ
# (difference from step zero). A metric the history marks with `change` also
# has a Change column (difference from the previous evaluation row) between the
# two. Headers drop the `eval_` prefix because every column is an evaluation
# metric. A metric's columns stay together; those that do not fit _HISTORY_WIDTH
# continue in further column groups, each repeating the step column. Returns no
# lines when the run has no evaluation or no selected evaluation metric.
def _history_lines(history):
    if not history or not history["metrics"] or not history["rows"]:
        return []

    def cell(number, percentage, signed):
        if number is None:
            return "unavailable"
        if percentage:
            return f"{100 * number:+.2f} pp" if signed else f"{100 * number:.2f}%"
        return f"{number:+.3f}" if signed else f"{number:.3f}"

    steps = ["eval", *(str(row["step"]) for row in history["rows"])]
    pairs = []
    for metric in history["metrics"]:
        key, percentage = metric["key"], metric["percentage"]
        columns = [[key.removeprefix("eval_"), *(cell(row["values"][key], percentage, False)
                                                 for row in history["rows"])]]
        if metric["change"]:
            # The first row has no previous evaluation, so its cell is blank;
            # a later row with a missing side says so.
            columns.append(["Change", *("" if index == 0 else cell(row["changes"][key], percentage, True)
                                        for index, row in enumerate(history["rows"]))])
        columns.append(["Baseline Δ", *(cell(row["deltas"][key], percentage, True) for row in history["rows"])])
        pairs.append(columns)

    def width(column):
        return max(map(len, column))

    # Greedy grouping keeps a metric beside its own Change and Baseline Δ.
    groups, current, used = [], [], 2 + width(steps)
    for pair in pairs:
        needed = sum(2 + width(column) for column in pair)
        if current and used + needed > _HISTORY_WIDTH:
            groups.append(current)
            current, used = [], 2 + width(steps)
        current.append(pair)
        used += needed
    groups.append(current)
    lines = []
    for number, group in enumerate(groups, 1):
        if lines:
            lines.append("")
        lines.append("Evaluation history" + (f" ({number}/{len(groups)})" if len(groups) > 1 else ""))
        columns = [steps, *(column for pair in group for column in pair)]
        sizes = [width(column) for column in columns]
        lines.extend("  " + "  ".join(column[index].rjust(size) for column, size in zip(columns, sizes))
                     for index in range(len(steps)))
    return lines


# Every evaluation and completion shows factual comparisons, the evaluation history, and
# full-history headline charts.
def render_metrics_report(report, *, final=False):
    title = "Final metrics" if final else "Metrics"
    lines = [f"{title} — step {report['completed_steps']}/{report['planned_steps']}"]
    rows = report["recap"] if final else report["recent_recap"]
    lines.extend(_recap_lines(rows, final=final, width=100))
    lines.append("")
    history = _history_lines(report.get("history"))
    if history:
        lines.extend([*history, ""])
    lines.extend(_loss_charts(report["curves"], report["completed_steps"], report["curve_labels"]))
    for notice in report["notices"]:
        lines.extend(_assessment_paragraph(notice, 100))
    return "\n".join(lines) + "\n"


# What a tokenizer raises for ids it cannot decode (out of range, wrong type).
# A display problem for one entry; it must not stop startup or discard the scan.
_DECODE_ERRORS = (ValueError, TypeError, OverflowError, IndexError, KeyError)


# Writes row text for the review prompt. Characters the terminal's encoding
# cannot represent are written as backslash escapes, and a note says so, rather
# than failing the write: a strict write would abort startup over a display limit.
def _write_view(text):
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(encoding)
    except UnicodeEncodeError:
        text = text.encode(encoding, errors="backslashreplace").decode(encoding)
        text += f"Note: characters this terminal ({encoding}) cannot show are written as backslash escapes.\n"
    sys.stdout.write(text)


# One line of measured facts per row that will lose tokens. The entry number is
# the handle for `v N`; row indices are zero-based within their split, as in the
# warning. Characters and tokens are those of the prepared sequences.
def _truncated_list(entries):
    lines = [f"{'#':>5}  {'split':<5}  {'row':>9}  {'tokens':>9}  {'lost':>9}  chars/token"]
    for number, entry in enumerate(entries, 1):
        tokens = sum(view["tokens"] for view in entry["sequences"])
        kept = sum(view["kept_tokens"] for view in entry["sequences"])
        try:
            density = f"{sum(len(part) for view in entry['sequences'] for part in view['text']()) / tokens:>11.2f}"
        except _DECODE_ERRORS:
            # Token counts are still facts; only the character count needs the text.
            density = f"{'undecodable':>11}"
        lines.append(f"{number:>5}  {entry['split']:<5}  {entry['row']:>9,}  {tokens:>9,}  {tokens - kept:>9,}  {density}")
    lines.append("Enter v N to print entry N in full.")
    return "\n".join(lines) + "\n"


# Complete prepared text of one entry, in reading order, with the truncation
# point marked. Nothing is abbreviated: this is what the trainer would tokenize.
def _truncated_entry(entries, selector):
    if not selector.isdecimal() or not 1 <= int(selector) <= len(entries):
        return f"No entry {selector!r}; enter v N with N from 1 to {len(entries):,}.\n"
    number = int(selector)
    entry = entries[number - 1]
    lines = []
    for position, view in enumerate(entry["sequences"], 1):
        sequence = f"; sequence {position} of {len(entry['sequences'])}" if len(entry["sequences"]) > 1 else ""
        lines.append(f"Entry {number}: {entry['split']} row {entry['row']:,}{sequence}; {view['tokens']:,} tokens; "
                     f"{view['kept_tokens']:,} kept, {view['tokens'] - view['kept_tokens']:,} discarded")
        # Views decode on demand; see data_profile._truncation_view.
        try:
            kept, discarded = view["text"]()
        except _DECODE_ERRORS as error:
            return (f"Entry {number} ({entry['split']} row {entry['row']:,}) cannot be decoded by the tokenizer: "
                    f"{type(error).__name__}: {error}\n")
        if view["kept_tokens"] == view["tokens"]:
            # An untruncated branch of a multi-sequence row has no cut to mark.
            lines.append(kept)
        elif view["discarded_first"]:
            lines += [discarded, "---- truncation point: everything above is discarded ----", kept]
        else:
            lines += [kept, "---- truncation point: everything below is discarded ----", discarded]
    lines.append(f"---- end of entry {number} ----")
    return "\n".join(lines) + "\n"


# The --judge-pause prompt (SPEC 2.12): shown after sampling and the rule gate, before
# the first judge request, so the operator can replace the sampled model with the judge
# on an endpoint that cannot serve both. `spec` is the config.GenerationSpec, `total`
# the sampled completions, `pending` those the judge will decide. Returns True to judge
# and False when the operator quits. Which model the endpoint serves is not checked.
# The samples file exists by now, so every stop names it, unlike confirm below.
def confirm_judge(spec, samples_path, total, pending, *, progress=None):
    # A request without a model name is answered by whatever the endpoint serves.
    def served(endpoint):
        return f"{endpoint.url} ({endpoint.model if endpoint.model is not None else 'no model name sent'})"

    kept = f"the sampled completions remain in {samples_path}"
    suspended = progress.suspended() if progress is not None else contextlib.nullcontext()
    with suspended:
        try:
            if sys.stdout is None or sys.stdin is None:
                raise TrlxError(f"judge pause requires readable stdin and writable stdout; no completion was judged; {kept}")
            # With [judge].n above 1 each completion costs that many requests.
            requests = "" if spec.judge_n == 1 else (f" {spec.judge_n} times each "
                                                     f"({pending * spec.judge_n:,} requests)")
            sys.stdout.write(
                f"\n{'Sampling is complete' if spec.sampler is not None else 'Saved samples are read'}: "
                f"{total:,} completions; {total - pending:,} decided by the rule gate "
                f"or blank; {pending:,} to judge{requests}.\n"
                f"  sampled from: {served(spec.sampler) if spec.sampler is not None else spec.samples.source}\n"
                f"  judge:        {served(spec.judge)}\n")
            while True:
                sys.stdout.write("Load the judge model, then press Enter to judge or q to quit: ")
                sys.stdout.flush()
                response = sys.stdin.readline()
                if response == "":
                    raise TrlxError("judge pause reached EOF; press Enter to judge or q to quit; "
                                    f"no completion was judged; {kept}")
                answer = response.rstrip("\r\n")
                if answer == "":
                    return True
                if answer.lower() == "q":
                    sys.stdout.write(f"Judging cancelled; {kept}. --samples-file with that file labels them "
                                     "in a new run without sampling again.\n")
                    sys.stdout.flush()
                    return False
                sys.stdout.write("Enter an empty line to judge or q to quit.\n")
        except (OSError, ValueError) as error:
            raise TrlxError(f"judge pause could not read stdin or write stdout; no completion was judged; {kept}") from error


# No durable run state exists yet. Missing consent or failed review I/O must stop
# startup, unlike a display failure after workers are already owned by the supervisor.
# `truncated` holds the scan's display entries for rows that will lose tokens; when
# present the prompt offers to list and print them, which never starts the run.
# `preface` is text shown above the settings, for facts the review depends on
# that are not settings (the generated-data summary).
# `notice`, when given, is written directly above the prompt, after the settings and
# the assessment, for information the operator needs at the moment of the decision.
def confirm(cfg, *, progress=None, assessment=None, truncated=(), preface=None, notice=None):
    suspended = progress.suspended() if progress is not None else contextlib.nullcontext()
    with suspended:
        try:
            if sys.stdout is None or sys.stdin is None:
                raise TrlxError("settings review requires readable stdin and writable stdout; training was not started")
            # Generated data (SPEC 2.12) is summarised first: its counts explain the weights below.
            if preface is not None:
                sys.stdout.write(preface)
            sys.stdout.write(render(cfg))
            if assessment is not None:
                sys.stdout.write(render_assessment(assessment, cfg))
            if notice is not None:
                sys.stdout.write(notice)
            view = (f", v to list the {len(truncated):,} rows that will lose tokens," if truncated else "")
            while True:
                sys.stdout.write(f"\nPress Enter to continue{view} or q to quit: ")
                sys.stdout.flush()
                response = sys.stdin.readline()
                if response == "":
                    raise TrlxError("settings review reached EOF; press Enter to continue or q to quit; training was not started")
                answer = response.rstrip("\r\n")
                if answer == "":
                    return True
                if answer.lower() == "q":
                    sys.stdout.write("Training cancelled.\n")
                    sys.stdout.flush()
                    return False
                if truncated and answer.lower() == "v":
                    _write_view(_truncated_list(truncated))
                    continue
                if truncated and answer.lower().startswith("v "):
                    _write_view(_truncated_entry(truncated, answer[2:].strip()))
                    continue
                sys.stdout.write("Enter an empty line to continue or q to quit.\n")
        except (OSError, ValueError) as error:
            raise TrlxError("settings review could not read stdin or write stdout; training was not started") from error
