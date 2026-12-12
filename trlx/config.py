"""Run config loader: TOML file -> RunConfig.

Top-level keys map onto the method's TRL config dataclass; the named blocks
are trlx's own. Every rule in SPEC.md 2.2 is enforced here, at load time, so
train, check, and init round-trips all see one validated object. Nothing in
this module touches a model, a dataset file, or the network; those are
preflight and data_load concerns.

Errors are TrlxError with the config path and the key involved.
"""

import copy
import dataclasses
import enum
import json
import pathlib
import re
import tomllib
import types
import typing

import torch
from peft import LoraConfig, PeftConfig

from dataset.io import FORMATS, DatasetError
from dataset.prompts import load as load_prompt
from trlx import TrlxError, ranges, trainers

# TRL fields whose only effect is when the trainer loads the model from a path
# itself. trlx loads the model from [model] and [teacher] and passes objects,
# so a value here would be dead config. Rejected, naming the owning block.
MODEL_LOADING_FIELDS = {
    "model_init_kwargs": "model",
    "trust_remote_code": "model",
    "teacher_model_name_or_path": "teacher",
    "teacher_model_revision": "teacher",
    "teacher_model_init_kwargs": "teacher",
}

# The sharding strategy is trlx's decision (SPEC 2.5: automatic, or
# --strategy). An operator value for the field it is set through would fight
# that choice, so it is rejected. fsdp_config stays accepted: it tunes the
# sharding trlx chose.
STRATEGY_FIELDS = {"fsdp"}

# Baseline measurement is part of trlx's training lifecycle, not an operator toggle.
BASELINE_FIELDS = {"eval_on_start"}

# grpo and rloo generate through the TRL vLLM server, always (SPEC 2.10), so
# these two are forced and an operator value is rejected. The server's
# address (vllm_server_host, vllm_server_port, vllm_server_base_url) stays
# operator config.
VLLM_FORCED = {"use_vllm": True, "vllm_mode": "server"}

# TRL's reward_weights is derived from the [rewards].funcs entries' weight
# keys (--reward-weight), one source of truth for which weight belongs to
# which reward; an operator value is rejected, the same pattern as VLLM_FORCED.
REWARD_DERIVED = frozenset({"reward_weights"})

# The replay KL term needs the training model's logits, and TRL's default
# SFT loss ("chunked_nll") never materialises them (SPEC 5). So [replay] with
# kl_coef > 0 forces the one loss type that does, and an operator value is
# rejected, the same pattern as VLLM_FORCED.
REPLAY_KL_FORCED = {"loss_type": "nll"}

# One worker holds the whole model across the selected GPUs (SPEC 2.5).
# Explicit only: `auto` never resolves to it, so [run].strategy alone
# identifies such a run at config time, in the supervisor and in the worker.
MODEL_PARALLEL = "model-parallel"
RUN_STRATEGIES = ("auto", "ddp", "fsdp", MODEL_PARALLEL)

# Device handling is verified for the SFT loss path only; every other
# method is refused under model-parallel.
MODEL_PARALLEL_METHODS = frozenset({"sft"})

MODEL_KEYS = ("path", "dtype", "trust_remote_code", "attn_implementation", "cpu_params")

# cpu_params keeps parameters in CPU memory, so the strategies that place
# parameters themselves are refused with it (SPEC 2.5).
CPU_PARAMS_REFUSED_STRATEGIES = frozenset({"fsdp", MODEL_PARALLEL})

# PeftConfig-level fields are set by trlx (task_type) or by peft on save; an
# operator value in [peft] would be overridden or meaningless.
PEFT_OWNED_FIELDS = frozenset(f.name for f in dataclasses.fields(PeftConfig))

# HF dataset id: org/name with an optional :split.
_HF_ID = re.compile(r"^([\w.-]+/[\w.-]+)(?::([\w.-]+))?$")


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    path: str
    dtype: str
    # None means the key was absent and transformers' own default applies.
    trust_remote_code: bool | None
    attn_implementation: str | None
    # True keeps the parameters the model class declares as not placed on an
    # accelerator (_no_placement_params) in CPU memory (SPEC 2.5). False when absent.
    cpu_params: bool = False


# One dataset reference. A file is any path with a dataset.io extension; anything
# else must parse as an HF id. `split` is only ever set for hub ids.
@dataclasses.dataclass(frozen=True)
class DatasetRef:
    source: str
    is_file: bool
    split: str | None


# Mirrors the [dataset] block. A split's evaluation share is resolved against
# the actual row count by data_load, never frozen to a count during init.
@dataclasses.dataclass(frozen=True)
class DatasetSpec:
    split: bool
    source: DatasetRef
    eval_fraction: float | None
    eval_source: DatasetRef | None
    synthetic_dataset_eval: bool = False
    shuffle_eval_data: bool = False
    include_reasoning: bool = False
    reasoning_only_loss: bool = False
    # Path of an operator-supplied JSON response template for reasoning inclusion
    # (SPEC 2.2), as configured; its text is Config.prompts["response_template"].
    response_template: str | None = None
    # Remove rows preparation would truncate instead of truncating them (train.py applies it).
    exclude_truncated_rows: bool = False
    # Loss weight of real tokens a loss mask excludes, above 0 and at most 1 (0 is valid
    # as the start of a transition); None leaves them excluded (weighted_loss.py applies
    # it, sft only).
    masked_loss_weight: float | None = None
    # Transition of that weight during the run: it moves linearly from masked_loss_weight
    # to this end value, down or up, 0 <= end <= 1 and not the weight itself. None keeps
    # the weight constant.
    masked_loss_weight_end_value: float | None = None
    # Share of the run's optimizer steps the transition takes, 0 < fraction <= 1; the weight
    # then stays at the end value. None with an end value is the whole run.
    masked_loss_weight_end_decay: float | None = None

    # Synthetic rows are generated after model placement, but evaluation is enabled now.
    @property
    def eval_enabled(self):
        return self.synthetic_dataset_eval or self.split or self.eval_source is not None


# [preflight] block. `rows` is how many train rows the off-policy check scores
# from the head of the set; a required key, because the check is a forward
# pass per response and its cost is the operator's to bound (PRINCIPLES:
# no runtime defaults).
@dataclasses.dataclass(frozen=True)
class PreflightSpec:
    offpolicy_logp_per_token: float
    rows: int


# One [rewards].funcs entry. `spec` is the string form (bare name, model path,
# or module:function); `args` is set only for a table entry carrying args.
# `weight` is this reward's factor in TRL's reward_weights (1.0 unless the
# table entry's weight key says otherwise); it is not a factory argument.
# `prompt_text` holds the reviewed contents of the entry's prompt file, for the
# built-ins in REWARD_PROMPT_ARGS.
@dataclasses.dataclass(frozen=True)
class RewardEntry:
    spec: str
    args: dict | None
    prompt_text: str | None = None
    weight: float = 1.0


# Built-in rewards that read an operator prompt file: name -> (args key naming the
# file, required/allowed placeholders, or None for literal text). The snapshot
# rewrites that key to the run's copy.
REWARD_PROMPT_ARGS = {"llm_judge": ("rubric_file", None), "fluency": ("prompt_file", ("text",))}


# [dataset] keys that name data to read. Generated KTO data (SPEC 2.12) excludes
# them in operator input; trlx writes dataset_train and dataset_eval once built.
DATASET_SOURCE_KEYS = ("dataset", "dataset_train", "dataset_eval")


# One endpoint's connection settings, as [sampling] and [judge] both carry them.
@dataclasses.dataclass(frozen=True)
class EndpointSpec:
    url: str
    model: str | None   # None: requests carry no model name (SPEC 2.12)
    max_tokens: int
    concurrency: int
    timeout: float
    retries: int


# Generated KTO data (SPEC 2.12): the [sampling] and [judge] blocks plus the
# [rewards] entries used as the rule gate. In a run snapshot these blocks are the
# record of how the run's dataset files were built; nothing regenerates from them.
@dataclasses.dataclass(frozen=True)
class GenerationSpec:
    # [sampling].samples (--samples-file): saved completions to label in place of
    # sampling. When set, no sampling request is sent, and `prompts`, `sampler`, and
    # `n` are None; otherwise this is None and those three are set.
    samples: DatasetRef | None
    prompts: DatasetRef | None
    sampler: EndpointSpec | None
    # Completions requested per prompt.
    n: int | None
    # Longest completion after the cut, in estimated tokens (dataset.cpt.estimate_tokens);
    # always below sampler.max_tokens, so generation runs past the cut point. With
    # `samples`, every non-blank completion read must reach it. None with `chat`.
    min_tokens: int | None
    # [sampling].chat (--sample-chat): sample through /chat/completions and build
    # conversational rows with reasoning; no minimum length and no cut. False when absent.
    chat: bool
    # [sampling].context (--context-file): the messages sent before the user message of
    # every chat sampling request, and nowhere else. None when the key is absent.
    context: list | None
    # Optional temperature/top_p; only keys the operator set, so the server's
    # own defaults apply to the rest.
    sampling: dict
    # The judge gate is opt-in ([sampling].judge, --judge): both are None when it is off,
    # and the label then comes from the rule gate alone.
    judge: EndpointSpec | None
    # Reviewed contents of [judge].prompt, with its {text} placeholder.
    judge_prompt: str | None
    # [judge].pause (--judge-pause): wait for the operator before the first judge request,
    # for an endpoint that cannot serve the judge beside the sampled model. False when the
    # key is absent or the judge is off.
    judge_pause: bool
    # [judge].n (--n-judges-per-sample): judge requests per completion. Above 1, only a
    # unanimous verdict labels a completion. 1 when the key is absent or the judge is off.
    judge_n: int
    # RewardEntry list; empty when no [rewards] block was given.
    rules: list


@dataclasses.dataclass(frozen=True)
class ReplaySpec:
    dataset: DatasetRef
    fraction: float
    kl_coef: float


# Independent quality checks have explicit settings; metric interpretation is owned by the assessor.
@dataclasses.dataclass(frozen=True)
class AssessmentSpec:
    quality_checks: bool
    quality_preset: str | None
    quality_dataset: DatasetRef | None
    quality_max_length: int
    quality_max_new_tokens: int
    quality_batch_size: int
    judge: dict | None
    prompts: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class RunConfig:
    method: trainers.Method
    # The instantiated TRL config, with trlx's defaults for run_name and
    # save_steps already applied.
    args: object
    model: ModelSpec
    teacher: ModelSpec | None
    dataset: DatasetSpec
    peft: LoraConfig | None
    # metric name -> (low, high). Also the display column list, in file order.
    ranges: dict
    preflight: PreflightSpec | None
    rewards: list | None
    replay: ReplaySpec | None
    # Selected method plus explicit CLI overrides, before launch-only fields.
    # Workers, resume comparison, and the run snapshot share these inputs.
    document: dict
    # Library-only config inspection can omit the block; training/check enforce it before startup work.
    assessment: AssessmentSpec | None = None
    # Loaded once before review; publication uses these contents, never a second source read.
    prompts: dict = dataclasses.field(default_factory=dict)
    # kto only: how this run's dataset was generated, or None for a dataset that was supplied.
    generation: GenerationSpec | None = None


# Loads and validates a run config for `method_name`. `fsdp` is the value for
# the TRL config's fsdp field when the launcher chose sharding; it goes in
# through the constructor because transformers configures FSDP in
# __post_init__, not on attribute assignment.
def load(path, method_name, fsdp=None, overrides=None, resolved=False):
    doc = resolve(path, method_name, overrides, resolved)
    return from_document(doc, method_name, fsdp=fsdp, path=path if resolved else source_path(doc, path))


# Instantiate once the supervisor has applied the resolved GPU visibility.
def from_document(doc, method_name, fsdp=None, path="run.toml"):
    method = trainers.get(method_name)
    # Refused before any other validation: no other setting can make the
    # strategy valid for this method.
    model_parallel = run_settings(doc, path)["strategy"] == MODEL_PARALLEL
    if model_parallel and method_name not in MODEL_PARALLEL_METHODS:
        raise TrlxError(f"{path}: [run].strategy {MODEL_PARALLEL} supports only "
                        f"{', '.join(sorted(MODEL_PARALLEL_METHODS))}, not {method_name}. "
                        f"Use --strategy auto, ddp, or fsdp for trlx {method_name}.")

    allowed_blocks = trainers.UNIVERSAL_BLOCKS | method.blocks
    all_blocks = trainers.UNIVERSAL_BLOCKS.union(*(m.blocks for m in trainers.METHODS.values()))
    blocks, top = {}, {}
    for key, value in doc.items():
        if key == "run":
            continue
        if key in all_blocks:
            if key not in allowed_blocks:
                owners = sorted(m.name for m in trainers.METHODS.values() if key in m.blocks)
                raise TrlxError(f"{path}: block [{key}] applies to {', '.join(owners)}, not {method.name}. "
                                f"Remove it from this method's settings, or move it under the appropriate "
                                f"[methods.NAME.{key}] section so it is not applied to every method.")
            if not isinstance(value, dict):
                raise TrlxError(f"{path}: [{key}] must be a TOML table; put its settings below a [{key}] heading, "
                                f"rather than assigning {key} a scalar value.")
            blocks[key] = value
        else:
            top[key] = value

    for required in ("model", "dataset", "ranges"):
        if required not in blocks:
            raise TrlxError(f"{path}: missing required block [{required}]. " + {
                "model": "Supply --model MODEL --dtype DTYPE (for example float32), or add [model] with path and dtype.",
                "dataset": "For one file, use --dataset FILE --split --eval-fraction FRACTION (0 < FRACTION < 1). "
                           "For already-separated data, use --dataset-train TRAIN and optionally --dataset-eval EVAL.",
                "ranges": "Supply --ranges loss 0 5 (example bounds; choose bounds for your metrics; repeat "
                          "--ranges METRIC LOW HIGH per metric), or add the metric bounds in a [ranges] table.",
            }[required])
    if "verify" in blocks:
        _verify(path, blocks["verify"])
    # Blocks a method cannot run without: the trainer needs the teacher and
    # the reward functions as constructor arguments.
    for needed in ("teacher", "rewards"):
        required = method.trains_on_rewards if needed == "rewards" else needed in method.blocks
        if required and needed not in blocks:
            raise TrlxError(f"{path}: {method.name} requires a [{needed}] block; "
                            + ("supply --teacher MODEL --teacher-dtype DTYPE (for example float32), "
                               "or configure [teacher] with path and dtype."
                               if needed == "teacher" else
                               "supply at least one --reward entry or configure [rewards].funcs with the reward objective."))

    if "sampling" in blocks and not set(blocks["dataset"]) & set(DATASET_SOURCE_KEYS):
        # train.py builds the data and records its files before any config is instantiated.
        raise TrlxError(f"{path}: [sampling] is set but its data has not been generated; "
                        f"generated data is built by trlx {method_name}, which then records dataset_train and dataset_eval")
    dataset = _dataset(path, blocks["dataset"])
    if dataset.include_reasoning and method_name not in ("sft", "kto"):
        raise TrlxError(f"{path}: include_reasoning is supported only for sft and kto. "
                        "Use one of them to train the supplied reasoning, or disable include_reasoning and "
                        "reasoning_only_loss in this method's [dataset] settings.")
    # kto maps reasoning into conversational rows only; it has no loss mask to narrow (SPEC 2.2).
    if dataset.reasoning_only_loss and method_name != "sft":
        raise TrlxError(f"{path}: reasoning_only_loss is supported only for sft. "
                        "For kto, use --include-reasoning without --reasoning-only-loss.")
    if dataset.include_reasoning and dataset.synthetic_dataset_eval:
        raise TrlxError(f"{path}: include_reasoning cannot be combined with synthetic_dataset_eval. "
                        "Reasoning uses messages rows; synthetic evaluation uses raw text rows. "
                        "For reasoning data, pass --no-synthetic-dataset-eval. For synthetic CPT evaluation, "
                        "use --no-reasoning-only-loss --no-include-reasoning with a text dataset.")
    if dataset.synthetic_dataset_eval and method_name != "sft":
        raise TrlxError(f"{path}: synthetic_dataset_eval is supported only for sft with CPT text data. "
                        "Use trlx sft for this feature, or disable synthetic_dataset_eval in [dataset] "
                        "and provide evaluation data supported by the selected method.")
    # Parsed before the TRL config: the KL term decides a forced field there,
    # and the reward entries' weights become its reward_weights.
    replay = _replay(path, blocks["replay"]) if "replay" in blocks else None
    reward_entries = _rewards(path, blocks["rewards"]) if "rewards" in blocks else None
    # Only grpo and rloo hand rewards to the trainer; kto's entries are its rule gate.
    objective = reward_entries if method.trains_on_rewards else None
    args = _build_args(path, method, top, dataset.eval_enabled, fsdp, replay, objective)
    if objective:
        _empty_completion_settings(path, method_name, args, objective)
    # Only sft has dataset_kwargs; kto always prepares its rows.
    if dataset.include_reasoning and (getattr(args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise TrlxError(f"{path}: include_reasoning requires preparation of raw messages rows. "
                        "Set skip_prepare_dataset = false in dataset_kwargs so trlx can insert reasoning "
                        "and validate its loss mask; supply messages plus a nonempty reasoning string per row.")
    if dataset.masked_loss_weight is not None:
        _masked_loss_weight_settings(path, method_name, args, replay)
    if dataset.synthetic_dataset_eval:
        if isinstance(args.max_length, bool) or not isinstance(args.max_length, int) or args.max_length < 1:
            raise TrlxError(f"{path}: --synthetic-dataset-eval requires a positive --max-length. "
                            "Supply --max-length N with integer N >= 1; this also limits generated summary tokens.")
        if args.dataset_text_field != "text" or args.assistant_only_loss or args.completion_only_loss:
            raise TrlxError(f"{path}: --synthetic-dataset-eval requires CPT text rows with full-sequence loss. "
                            "Use a text-column dataset with --dataset-text-field text --no-assistant-only-loss "
                            "--no-completion-only-loss. For conversational data, use --no-synthetic-dataset-eval "
                            "and supply ordinary evaluation data.")
        if (args.dataset_kwargs or {}).get("skip_prepare_dataset"):
            raise TrlxError(f"{path}: --synthetic-dataset-eval requires preparation of raw CPT text rows. "
                            "Set skip_prepare_dataset = false in dataset_kwargs and supply rows with a text column.")
    assessment = _assessment(path, blocks["assessment"], method_name) if "assessment" in blocks else None
    prompt_texts = _prompts(path, blocks.get("prompts", {}), dataset, assessment)
    if dataset.response_template is not None:
        # Carried with the prompt texts so the snapshot copies it into the run (train._write_snapshot).
        prompt_texts["response_template"] = _read_response_template(path, dataset.response_template)
    if assessment is not None:
        assessment = dataclasses.replace(assessment, prompts={
            key: text for key, text in prompt_texts.items() if key.startswith("quality_")
        })
    if reward_entries:
        for index, entry in enumerate(reward_entries):
            if entry.spec in REWARD_PROMPT_ARGS:
                key, placeholders = REWARD_PROMPT_ARGS[entry.spec]
                values = dict(entry.args or {})
                if entry.spec == "llm_judge" and "rubric" in values:
                    raise TrlxError(f"{path}: llm_judge rubric was removed; save it in a .prompt file and set rubric_file")
                name = _require(path, f"[rewards].funcs[{index}].args", values, key, str)
                text = (_read_prompt(path, name, allowed=None) if placeholders is None
                        else _read_prompt(path, name, required=placeholders, allowed=placeholders))
                prompt_texts[f"reward_{index}"] = text
                reward_entries[index] = dataclasses.replace(entry, prompt_text=text)
    generation = None if method.trains_on_rewards else _generation(path, blocks, reward_entries)
    # Raw-completion sampling builds plain-text rows, which have no assistant message for the
    # reasoning (SPEC 2.2). Refused here, from the settings alone, so the contradiction is
    # not first found by data preparation after sampling and judging are paid for.
    if generation is not None and not generation.chat and dataset.include_reasoning:
        raise TrlxError(f"{path}: include_reasoning needs conversational rows, but [sampling] without chat builds "
                        "plain-text rows. Add --sample-chat to sample chat replies with reasoning, or remove "
                        "--include-reasoning.")
    if generation is not None and generation.judge_prompt is not None:
        prompt_texts["judge"] = generation.judge_prompt
    if generation is not None and generation.context is not None:
        # Carried with the prompt texts so the snapshot copies it into the run (train._write_snapshot).
        prompt_texts["sampling_context"] = json.dumps(generation.context, ensure_ascii=False, indent=2) + "\n"
    model = model_spec(path, "model", blocks["model"])
    peft = _peft(path, method, blocks["peft"]) if "peft" in blocks else None
    if model.cpu_params:
        # A parameter held in CPU memory cannot be trained on the GPU, and the strategies
        # below place parameters themselves. Whether the model declares such parameters
        # is known only from its class: launch.choose_strategy and model.load_model check it.
        if peft is None:
            raise TrlxError(f"{path}: [model].cpu_params requires LoRA; a full fine-tune trains every parameter, "
                            "so none can stay in CPU memory. Remove --no-lora, or use --no-cpu-params.")
        strategy = run_settings(doc, path)["strategy"]
        if strategy in CPU_PARAMS_REFUSED_STRATEGIES:
            raise TrlxError(f"{path}: [model].cpu_params cannot be used with [run].strategy {strategy}; "
                            "that strategy places every parameter itself. Use --strategy auto or ddp, "
                            "or --no-cpu-params.")
    return RunConfig(
        method=method,
        args=args,
        model=model,
        teacher=model_spec(path, "teacher", blocks["teacher"]) if "teacher" in blocks else None,
        dataset=dataset,
        peft=peft,
        ranges=ranges.parse(path, blocks["ranges"]),
        preflight=_preflight(path, blocks["preflight"]) if "preflight" in blocks else None,
        rewards=objective,
        replay=replay,
        document=doc,
        assessment=assessment,
        prompts=prompt_texts,
        generation=generation,
    )


# Paths belong to the config that supplied them, including saved worker/resume configs.
def _read_prompt(config_path, name, required=(), allowed=()):
    if not name.strip():
        raise TrlxError(f"{config_path}: prompt path must not be empty")
    target = pathlib.Path(name)
    if not target.is_absolute():
        target = pathlib.Path(config_path).absolute().parent / target
    try:
        return load_prompt(target, required=required, allowed=allowed)
    except DatasetError as error:
        raise TrlxError(f"{config_path}: {error}") from error


# The text of an operator-supplied response template (SPEC 2.2): a JSON object in
# the Transformers response-template form. The path resolves like a prompt path.
# Only the JSON shape is checked here; reasoning.py decides if it identifies the
# reasoning field. Failing here stops the run before weights load.
def _read_response_template(config_path, name):
    if not name.strip():
        raise TrlxError(f"{config_path}: response_template path must not be empty")
    target = pathlib.Path(name)
    if not target.is_absolute():
        target = pathlib.Path(config_path).absolute().parent / target
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise TrlxError(f"{config_path}: response_template {target}: cannot read file: {error}") from error
    try:
        value = json.loads(text)
    except ValueError as error:
        raise TrlxError(f"{config_path}: response_template {target}: invalid JSON: {error}") from error
    if not isinstance(value, dict):
        raise TrlxError(f"{config_path}: response_template {target}: must be a JSON object, "
                        f"got {type(value).__name__}")
    return text


# The messages of a [sampling].context file (SPEC 2.12). The path resolves like a
# prompt path. The file form has one definition, shared with the dataset commands
# that take --context-file; that module is imported only when the key is set.
def _read_context(config_path, name):
    from dataset import authoring

    if not name.strip():
        raise TrlxError(f"{config_path}: [sampling].context path must not be empty")
    target = pathlib.Path(name)
    if not target.is_absolute():
        target = pathlib.Path(config_path).absolute().parent / target
    try:
        return authoring.read_context_file(target)
    except DatasetError as error:
        raise TrlxError(f"{config_path}: [sampling].context (--context-file): {error}") from error


# Inactive features require no files; active features have no implicit path or text defaults.
def _prompts(path, table, dataset, assessment):
    fields = {
        "synthetic_eval_summary": ("text",),
        "quality_qa": (), "quality_classification": ("labels",),
        "quality_multiple_choice": ("choices",), "quality_json": ("required_fields",),
        "quality_instruction_following_judge": (), "quality_writing_judge": (),
    }
    _check_keys(path, "[prompts]", table, fields)
    for key in table:
        _require(path, "[prompts]", table, key, str)
    active = []
    if dataset.synthetic_dataset_eval:
        active.append("synthetic_eval_summary")
    if assessment is not None and assessment.quality_checks:
        preset = assessment.quality_preset
        if preset in ("qa", "classification", "multiple_choice", "json"):
            active.append(f"quality_{preset}")
        elif preset in ("instruction_following", "writing"):
            active.append(f"quality_{preset}_judge")
    result = {}
    for key in active:
        name = _require(path, "[prompts]", table, key, str)
        result[key] = _read_prompt(path, name, fields[key], allowed=() if fields[key] else None)
    return result


# Launch controls were CLI defaults before [run] became persistently editable.
# Flat per-run configs may omit the block; when present all four keys are required.
def run_settings(doc, path="run.toml"):
    table = doc.get("run", {"gpus": "all", "strategy": "auto", "tui": False, "verify": True})
    if not isinstance(table, dict):
        raise TrlxError(f"{path}: [run] must be a table")
    _check_keys(path, "[run]", table, ("gpus", "strategy", "tui", "verify"))
    gpus = _require(path, "[run]", table, "gpus", str)
    strategy = _require(path, "[run]", table, "strategy", str)
    if not gpus.strip():
        raise TrlxError(f"{path}: [run].gpus must be all or comma-separated visible device indices. "
                        "Use --gpus all or --gpus 0,1 for devices visible to this process; do not supply an empty value.")
    if strategy not in RUN_STRATEGIES:
        raise TrlxError(f"{path}: [run].strategy must be auto, ddp, fsdp, or {MODEL_PARALLEL}. "
                        "Use --strategy auto to let trlx choose, or select --strategy ddp / --strategy fsdp / "
                        f"--strategy {MODEL_PARALLEL} with multiple visible GPUs.")
    return {"gpus": gpus, "strategy": strategy,
            "tui": _require(path, "[run]", table, "tui", bool),
            "verify": _require(path, "[run]", table, "verify", bool)}


# Merge nested method settings without mutating the operator's document.
def _merge(shared, selected):
    result = copy.deepcopy(shared)
    for key, value in selected.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# Resolve persistent settings or the selected checkpoint's snapshot, then CLI values.
# An explicit resume never reads today's run.toml; workers cannot resolve inputs again.
def resolve(path, method_name, overrides=None, resolved=False):
    overrides = dict(overrides or {})
    if resolved:
        if overrides:
            raise TrlxError(f"{path}: workers cannot override a resolved snapshot")
        return _snapshot(path, method_name)
    resume = overrides.get("resume_from_checkpoint")
    if resume not in (None, "None", ""):
        doc = {}
    else:
        doc = _method_document(path, method_name)
        resume = overrides.get("resume_from_checkpoint", doc.get("resume_from_checkpoint"))
    if resume not in (None, "None", ""):
        if not isinstance(resume, str):
            raise TrlxError(f"{path}: resume_from_checkpoint must be a checkpoint path, got {resume!r}. "
                            "Use --resume-from-checkpoint RUN/checkpoint-N with an existing checkpoint directory, "
                            "not a boolean or the run's parent directory. Use None to disable a configured resume.")
        checkpoint = pathlib.Path(resume).resolve()
        path = checkpoint.parent / "config.toml"
        doc = _snapshot(path, method_name)
        # output_dir in operator inputs is a parent; a snapshot names the actual run.
        parent = overrides.pop("output_dir", None)
        if parent is not None and pathlib.Path(parent).resolve() != checkpoint.parent.parent:
            raise TrlxError(
                f"--output-dir {parent}: resume continues in {checkpoint.parent}; "
                "omit --output-dir when using --resume-from-checkpoint"
            )
        doc["output_dir"] = str(checkpoint.parent)
        overrides["resume_from_checkpoint"] = str(checkpoint)
    # An explicit CLI training source selects file mode for a fresh run (SPEC 2.12).
    # The configured generation blocks are not used, and they leave the document so
    # the snapshot does not record them as the origin of the named files.
    blocks = ("sampling", "judge", "rewards")
    explicit_source = any(key in overrides for key in ("dataset.source", "dataset.dataset_train"))
    explicit_generation = any(key.split(".")[0] in blocks for key in overrides)
    if resume in (None, "None", "") and "sampling" in doc and explicit_source and not explicit_generation:
        for block in blocks:
            doc.pop(block, None)
    # --no-judge switches a configured judge off for this run, as --no-lora removes [peft]:
    # the configured [judge] block leaves the document. Explicit --judge-* options beside
    # --no-judge stay, and _generation reports that contradiction.
    if overrides.get("sampling.judge") is False and not any(key.startswith("judge.") for key in overrides):
        doc.pop("judge", None)
    # Saved samples replace sampling (SPEC 2.12). Configured request settings are
    # not used and leave the document, as the blocks above do for --dataset. An
    # explicit request option beside the samples file is a contradiction.
    sampling = doc.get("sampling") if isinstance(doc.get("sampling"), dict) else {}
    if "sampling.samples" in overrides or "samples" in sampling:
        given = [SAMPLE_REQUEST_FLAGS[key] for key in SAMPLE_REQUEST_FLAGS if f"sampling.{key}" in overrides]
        if given:
            raise TrlxError(f"{path}: --samples-file ([sampling].samples) labels saved completions and sends no "
                            f"sampling request, so it conflicts with {', '.join(given)}. Remove those options, or "
                            "remove the samples file to sample again.")
        for key in SAMPLE_REQUEST_FLAGS:
            sampling.pop(key, None)
    return _apply_overrides(doc, overrides, path)


# The [sampling] keys that describe sampling requests, with their CLI flags. A
# samples file ([sampling].samples) replaces all of them.
SAMPLE_REQUEST_FLAGS = {
    "prompts": "--prompt-file", "endpoint": "--sample-endpoint", "model": "--sample-model",
    "n": "--n-samples-per-prompt", "max_tokens": "--sample-max-tokens", "concurrency": "--sample-concurrency",
    "timeout": "--sample-timeout", "retries": "--sample-retries", "temperature": "--sample-temperature",
    "top_p": "--sample-top-p", "context": "--context-file",
}


# The snapshot's method is mandatory; historical schemas receive no implicit conversion.
def _snapshot(path, method_name):
    doc = copy.deepcopy(_read_toml(path))
    launch = doc.pop("launch", None)
    if not isinstance(launch, dict) or launch.get("method") != method_name:
        raise TrlxError(f"{path}: resolved snapshot does not describe method '{method_name}'")
    return doc


# Diagnostics name the snapshot that supplied resume settings, not an unused source file.
def source_path(document, default):
    resume = document.get("resume_from_checkpoint")
    if resume not in (None, "None", ""):
        return pathlib.Path(resume).resolve().parent / "config.toml"
    return default


# Select method settings before looking for a resume configured in the operator's file.
def _method_document(path, method_name):
    doc = copy.deepcopy(_read_toml(path))
    methods = doc.pop("methods", {})
    if not isinstance(methods, dict):
        raise TrlxError(f"{path}: [methods] must be a table")
    unknown = sorted(set(methods) - set(trainers.METHODS))
    if unknown:
        raise TrlxError(f"{path}: unknown methods: {', '.join(unknown)}")
    for name, settings in methods.items():
        if not isinstance(settings, dict):
            raise TrlxError(f"{path}: [methods.{name}] must be a table")
        if "methods" in settings or "launch" in settings:
            raise TrlxError(f"{path}: [methods.{name}] cannot contain methods or launch")
    return _merge(doc, methods.get(method_name, {}))


# One override path serves fresh runs and resumes; absent CLI values change nothing.
def _apply_overrides(doc, overrides, path):
    # An explicit narrower objective enables reasoning even over an inherited
    # disabled setting; an explicit CLI contradiction must never be hidden.
    if overrides.get("dataset.reasoning_only_loss") is True:
        if overrides.get("dataset.include_reasoning") is False:
            raise TrlxError(f"{path}: --reasoning-only-loss conflicts with --no-include-reasoning: "
                            "reasoning must be included to score its tokens. Remove --no-include-reasoning "
                            "to train reasoning only, or use --no-reasoning-only-loss to train without that objective.")
        overrides["dataset.include_reasoning"] = True
    source = overrides.pop("dataset.source", None)
    if source is not None and any(key in overrides for key in ("dataset.dataset", "dataset.dataset_train")):
        raise TrlxError(f"{path}: --dataset cannot be combined with another explicit training source. "
                        "For one file to split, use --dataset FILE --split --eval-fraction FRACTION "
                        "(0 < FRACTION < 1) and remove --dataset-train. For already-separated files, "
                        "use --dataset-train TRAIN --dataset-eval EVAL and remove --dataset.")
    separate_sources = ["--" + key.replace("_", "-") for key in ("dataset_train", "dataset_eval")
                        if "dataset." + key in overrides]
    if separate_sources:
        if overrides.get("dataset.split") is True:
            raise TrlxError(f"{path}: --split conflicts with {', '.join(separate_sources)}; "
                            "--dataset-train and --dataset-eval declare already-separated sources and disable splitting. "
                            "To split one file, replace --dataset-train with --dataset, remove --dataset-eval if present, "
                            "and keep --split with --eval-fraction FRACTION (0 < FRACTION < 1). "
                            "To use separate files instead, remove --split, --eval-fraction, and --shuffle-eval-data.")
        # Explicit file roles select the same mode and cleanup as --no-split.
        overrides["dataset.split"] = False
    if "run" not in doc and any(key.startswith("run.") for key in overrides):
        doc["run"] = run_settings(doc, path)
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        table = doc
        for part in parts[:-1]:
            table = table.setdefault(part, {})
            if not isinstance(table, dict):
                raise TrlxError(f"{path}: cannot override '{dotted}': parent is not a table")
        if value is None and dotted in ("peft", "replay"):
            table.pop(parts[-1], None)
        elif isinstance(value, dict):
            # KEY VALUE options and --ranges merge over the configured table for
            # this run, key by key; a None value deletes its key. Lists replace.
            # A configured "None" (null table) is an empty starting table.
            current = table.get(parts[-1])
            if current in (None, "None"):
                current = {}
            elif not isinstance(current, dict):
                raise TrlxError(f"{path}: --{parts[-1].replace('_', '-')} KEY VALUE merges over '{dotted}', "
                                f"but its configured value {current!r} is not a table; change the config entry "
                                "to a table or remove it.")
            merged = dict(current)
            for name, item in value.items():
                if item is None:
                    merged.pop(name, None)
                else:
                    merged[name] = item
            table[parts[-1]] = merged
        else:
            table[parts[-1]] = value
    # Changing split mode explicitly replaces its incompatible source keys.
    # A CLI source is applied afterwards, in the selected mode's vocabulary.
    dataset = doc.get("dataset", {})
    if isinstance(dataset, dict) and dataset.get("synthetic_dataset_eval") is True:
        conflicts = [key for key in ("dataset.dataset_eval", "dataset.eval_fraction") if key in overrides]
        if overrides.get("dataset.split") is True:
            conflicts.append("dataset.split")
        if conflicts:
            raise TrlxError(f"{path}: --synthetic-dataset-eval conflicts with "
                            f"{', '.join('--' + key.removeprefix('dataset.').replace('_', '-') for key in conflicts)}. "
                            "Synthetic evaluation generates its own evaluation data from all training rows. "
                            "Remove the conflicting split/evaluation-source options to use it, or pass "
                            "--no-synthetic-dataset-eval to use your split or separate evaluation file.")
        # The synthetic mode replaces configured evaluation sources and holds out no
        # primary rows for evaluation. Persist the resolved form so workers and resume agree.
        previous = dataset.pop("dataset", None)
        if previous is not None:
            dataset.setdefault("dataset_train", previous)
        dataset["split"] = False
        dataset.pop("eval_fraction", None)
        dataset.pop("dataset_eval", None)
    if "dataset.split" in overrides and isinstance(dataset, dict):
        incompatible = ("dataset_train", "dataset_eval") if dataset["split"] else ("dataset", "eval_fraction")
        conflicts = [key for key in incompatible if "dataset." + key in overrides]
        if conflicts:
            raise TrlxError(f"{path}: dataset split mode conflicts with "
                            f"{', '.join('--' + key.replace('_', '-') for key in conflicts)}. "
                            "--dataset-train/--dataset-eval select already-separated sources and imply --no-split. "
                            "To reserve part of one file for evaluation, use --dataset FILE --split "
                            "--eval-fraction FRACTION (0 < FRACTION < 1), replacing --dataset-train and "
                            "removing --dataset-eval or --no-split. For already-separated files, "
                            "remove --eval-fraction and --shuffle-eval-data instead.")
        if dataset["split"]:
            previous = dataset.pop("dataset_train", None)
            dataset.pop("dataset_eval", None)
            if previous is not None:
                dataset.setdefault("dataset", previous)
        else:
            previous = dataset.pop("dataset", None)
            dataset.pop("eval_fraction", None)
            # A configured membership shuffle belongs to the replaced split mode;
            # keep explicit CLI input so validation still rejects a contradiction.
            if "dataset.shuffle_eval_data" not in overrides:
                dataset.pop("shuffle_eval_data", None)
            if previous is not None:
                dataset.setdefault("dataset_train", previous)
    if source is not None:
        dataset = doc.setdefault("dataset", {})
        if not isinstance(dataset, dict):
            raise TrlxError(f"{path}: [dataset] must be a table")
        key = "dataset" if dataset.get("split") else "dataset_train"
        dataset[key] = source
    if (overrides.get("dataset.split") is False and not dataset.get("dataset_eval")
            and not dataset.get("synthetic_dataset_eval")):
        # --no-split without a separate eval source explicitly requests training
        # only. Remove the generated eval schedule, but reject contradictory CLI input.
        conflicts = [key for key in overrides if key.startswith("eval_") and
                     not (key == "eval_strategy" and overrides[key] == "no")]
        if conflicts:
            raise TrlxError(f"{path}: evaluation is disabled but CLI sets "
                            f"{', '.join('--' + key.replace('_', '-') for key in conflicts)}. "
                            "An evaluation schedule does not supply evaluation data. Add --dataset-eval FILE "
                            "for separate data, or use --dataset FILE --split --eval-fraction FRACTION "
                            "(0 < FRACTION < 1), replacing --dataset-train/--no-split. "
                            "For training without evaluation, remove the listed options.")
        for key in list(doc):
            if key.startswith("eval_"):
                del doc[key]
    return doc


# Read the operator config or a resolved snapshot; callers own interpretation.
def _read_toml(path):
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError as e:
        raise TrlxError(
            f"{path}: no such config file; check --config or create defaults with trlx init. "
            "For resume, restore the run's original config.toml snapshot."
        ) from e
    except OSError as e:
        raise TrlxError(f"{path}: cannot read config: {e.strerror or e}") from e
    except UnicodeDecodeError as e:
        raise TrlxError(f"{path}: config is not valid UTF-8; save the TOML file as UTF-8") from e
    except tomllib.TOMLDecodeError as e:
        raise TrlxError(f"{path}: invalid TOML: {e}") from e


# True when a type hint admits None: Optional, X | None, or Any.
def admits_none(hint):
    if hint is typing.Any or hint is type(None):
        return True
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        return any(admits_none(a) for a in typing.get_args(hint))
    return False


# Maps top-level keys onto the method's TRL config class and instantiates it.
# Order matters: the "None" rule and rejections run on the raw keys, trlx's
# defaults are filled in, then the dataclass's own __post_init__ validates.
# `replay` is the parsed [replay] block or None; its KL term forces a field.
# `rewards` is the parsed [rewards].funcs list (methods with a rewards block)
# or None; its entries' weights become reward_weights.
def _build_args(path, method, top, eval_enabled, fsdp, replay, rewards):
    cls = method.config_cls
    fields = {f.name: f for f in dataclasses.fields(cls)}
    hints = typing.get_type_hints(cls)
    kl_forced = replay is not None and replay.kl_coef > 0
    kwargs = {}
    for key, value in top.items():
        if key in MODEL_LOADING_FIELDS:
            raise TrlxError(
                f"{path}: '{key}' is not accepted at top level; the model is described by the "
                f"[{MODEL_LOADING_FIELDS[key]}] block"
            )
        if key in STRATEGY_FIELDS:
            raise TrlxError(f"{path}: '{key}' is not accepted at top level; the strategy is chosen by trlx or --strategy. "
                            f"Remove '{key}' from the config and use --strategy auto, ddp, or fsdp instead.")
        if key in BASELINE_FIELDS:
            raise TrlxError(f"{path}: '{key}' is managed by trlx; fresh runs automatically evaluate the starting model "
                            f"when evaluation is enabled. Remove '{key}' from the config; use --eval-strategy "
                            "to control subsequent evaluations.")
        if key in VLLM_FORCED and method.trains_on_rewards:
            raise TrlxError(f"{path}: '{key}' is not accepted at top level; {method.name} always uses the TRL vLLM server. "
                            f"Remove '{key}' from the config and use --vllm-server-base-url to select the TRL server.")
        if key in REWARD_DERIVED and method.trains_on_rewards:
            raise TrlxError(f"{path}: '{key}' is not accepted at top level; trlx derives it from each reward's weight. "
                            f"Remove '{key}' and give the weight with the reward: --reward-weight W after the reward's "
                            "flag on the CLI, or a weight key on the [rewards].funcs table entry "
                            "({name = \"...\", args = {...}, weight = W}).")
        if key in REPLAY_KL_FORCED and kl_forced:
            raise TrlxError(
                f"{path}: '{key}' is not accepted at top level when [replay].kl_coef > 0; the KL term needs "
                f"logits, so trlx sets {key} = {REPLAY_KL_FORCED[key]!r}. "
                f"Remove --{key.replace('_', '-')} and the '{key}' config entry to keep replay KL, "
                "or use --replay-kl-coef 0 for plain replay mixing."
            )
        if key not in fields:
            raise TrlxError(f"{path}: unknown key '{key}'; not a setting for {method.name} or a trlx block. "
                            f"Use trlx {method.name} --help to find the supported option and its config key; "
                            "TOML keys use underscores, while CLI flags use hyphens.")
        # TOML has no null; the string "None" stands in, only where the field's
        # type admits None.
        if value == "None":
            if not admits_none(hints[key]):
                raise TrlxError(f"{path}: '{key}' does not accept \"None\" (type {_type_name(hints[key])})")
            value = None
        # TOML and the CLI have no tuple; a fixed-length array stands in for a
        # tuple-typed field (reward_clip_range) and is handed to TRL as a tuple.
        value = _tuple_value(path, key, value, hints[key])
        if value is not None and not _matches(value, hints[key]):
            # Even malformed credential values stay out of operator diagnostics.
            detail = "" if key in ("hub_token", "push_to_hub_token") else f" {value!r}"
            raise TrlxError(
                f"{path}: '{key}' must be {_type_name(hints[key])}, got {type(value).__name__}{detail}"
            )
        kwargs[key] = value

    if "output_dir" not in kwargs or kwargs["output_dir"] is None:
        raise TrlxError(f"{path}: 'output_dir' is required; supply --output-dir DIR or set output_dir in the config. "
                        "DIR is the parent under which fresh run directories are created.")
    if not eval_enabled:
        eval_keys = sorted(k for k in kwargs if k.startswith("eval_"))
        if eval_keys:
            raise TrlxError(
                f"{path}: evaluation is disabled (no eval dataset) but eval keys are set: {', '.join(eval_keys)}. "
                "Supply --dataset-eval FILE for separate evaluation data, or use --dataset FILE --split "
                "--eval-fraction FRACTION (0 < FRACTION < 1). For training only, use --no-split "
                "and remove explicit evaluation options."
            )
    # trlx defaults from SPEC 2.2. These are the only values filled in here;
    # every other absent key takes the dataclass default.
    if kwargs.get("run_name") is None:
        kwargs["run_name"] = pathlib.Path(kwargs["output_dir"]).name
    if fsdp is not None:
        kwargs["fsdp"] = fsdp
    if method.trains_on_rewards:
        kwargs.update(VLLM_FORCED)
        # One weight per entry, in entry order: TRL pairs reward_weights with reward_funcs by position.
        kwargs["reward_weights"] = [entry.weight for entry in rewards]
    if kl_forced:
        kwargs.update(REPLAY_KL_FORCED)
    # Resolve save defaults before the dataclass validates coupled save/eval settings.
    # Explicit strategies retain their library defaults when evaluation is disabled.
    save_strategy_given = "save_strategy" in kwargs
    eval_strategy = kwargs.get("eval_strategy", fields["eval_strategy"].default)
    kwargs.setdefault("save_strategy", eval_strategy if eval_strategy != "no" else "steps")
    if "save_steps" not in kwargs and kwargs["save_strategy"] == "steps":
        if eval_strategy == "steps":
            kwargs["save_steps"] = (kwargs.get("eval_steps") or kwargs.get(
                "logging_steps", fields["logging_steps"].default))
        elif not save_strategy_given and eval_strategy == "no":
            # Transformers skips periodic saves at zero but still saves the final step.
            # Keep the steps strategy: "no" would also suppress the final checkpoint.
            kwargs["save_steps"] = 0

    try:
        args = cls(**kwargs)
    except (ValueError, TypeError) as e:
        # TRL and transformers validate field combinations in __post_init__.
        raise TrlxError(f"{path}: {cls.__name__} rejected the config: {e}")
    # The trainer's own startup evaluation runs after distributed preparation and
    # before its first update. Resume keeps the original step-zero measurements.
    args.eval_on_start = bool(eval_enabled and args.eval_strategy != "no" and not args.resume_from_checkpoint)
    return args


# Python types a TOML value may have for a hint. Unions are flattened; an int
# is accepted for float; a str enum (SchedulerType, OptimizerNames) accepts
# str. An empty result means the hint is not a TOML-expressible shape trlx
# recognises (Any, a class, a forward ref), and the value is passed through
# unchecked for the dataclass to judge.
def accepted_types(hint):
    if hint is typing.Any:
        return set()
    origin = typing.get_origin(hint)
    if origin is typing.Union or origin is types.UnionType:
        accepted = set()
        for arg in typing.get_args(hint):
            accepted |= accepted_types(arg)
        return accepted
    if origin is typing.Literal:
        return {type(a) for a in typing.get_args(hint)}
    base = origin or hint
    if base is bool:
        return {bool}
    if base is float:
        return {int, float}
    if base in (int, str, list, dict, tuple):
        return {base}
    if isinstance(base, type) and issubclass(base, enum.Enum):
        return {str}
    return set()


# Type check of a TOML value against a hint. TOML bools are Python bools,
# which are ints, so a bool only matches when bool is itself accepted.
def _matches(value, hint):
    accepted = accepted_types(hint)
    if not accepted:
        return True
    if isinstance(value, bool):
        return bool in accepted
    return isinstance(value, tuple(accepted))


# A list for a field typed as a fixed tuple (and not also as a list) becomes
# that tuple; the wrong length is an error naming the key. Other values pass through.
def _tuple_value(path, key, value, hint):
    if not isinstance(value, list):
        return value
    alternatives = typing.get_args(hint) if typing.get_origin(hint) in (typing.Union, types.UnionType) else (hint,)
    fixed = [item for item in alternatives
             if typing.get_origin(item) is tuple and Ellipsis not in typing.get_args(item)]
    if not fixed or list in accepted_types(hint):
        return value
    size = len(typing.get_args(fixed[0]))
    if len(value) != size:
        raise TrlxError(f"{path}: '{key}' needs exactly {size} values, got {len(value)}: {value!r}")
    return tuple(value)


# Short spelling of a type hint for error messages: "float", "int | None".
def _type_name(hint):
    if isinstance(hint, type):
        return hint.__name__
    return str(hint).replace("typing.", "").replace("transformers.", "").replace("trainer_utils.", "")


# Block helpers. `where` is the display label of the table being checked,
# e.g. "[model]" or "[rewards].funcs[2]", used verbatim in messages.


# Rejects keys outside `allowed`.
def _check_keys(path, where, table, allowed):
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise TrlxError(f"{path}: {where} has unknown keys: {', '.join(unknown)}; allowed: {', '.join(allowed)}")


# Missing settings name their owning table; split inputs also explain their CLI forms.
def _require(path, where, table, key, kind):
    if key not in table:
        raise TrlxError(f"{path}: {where} requires '{key}'. " + (
            "Supply --eval-fraction FRACTION with 0 < FRACTION < 1 (0.1 holds out 10%); "
            "use --dataset FILE for the source being split."
            if where == "[dataset]" and key == "eval_fraction" else
            "Use --dataset FILE --split --eval-fraction FRACTION (0 < FRACTION < 1) for one source, "
            "or --dataset-train TRAIN with optional --dataset-eval EVAL for already-separated data."
            if where == "[dataset]" and key == "split" else
            f"Add the '{key}' entry to {where} in the configuration; it has no implicit default."
        ))
    return _typed(path, where, table, key, kind)


# Type check for a block value. `kind` is a type or tuple of types as for
# isinstance. bool is an int subclass in Python, so a bool only passes when
# bool itself is the kind asked for; `train = true` must not count as an int.
def _typed(path, where, table, key, kind):
    value = table[key]
    bool_where_not_wanted = isinstance(value, bool) and kind is not bool
    if bool_where_not_wanted or not isinstance(value, kind):
        if isinstance(kind, tuple):
            want = "a number" if kind == (int, float) else " or ".join(item.__name__ for item in kind)
        else:
            want = kind.__name__
        raise TrlxError(f"{path}: {where}.{key} must be {want}, got {type(value).__name__}")
    return value


# Shared by [model] and [teacher]; `block` is the block name.
def model_spec(path, block, table):
    where = f"[{block}]"
    _check_keys(path, where, table, MODEL_KEYS)
    if "path" not in table:
        raise TrlxError(f"{path}: {where}.path is required; supply --{block} or save its path in the config")
    dtype = _require(path, where, table, "dtype", str)
    # The dtype is used as getattr(torch, dtype) at load time; check it now so
    # the error names the config key rather than surfacing from transformers.
    if not isinstance(getattr(torch, dtype, None), torch.dtype):
        raise TrlxError(f"{path}: {where}.dtype '{dtype}' is not a torch dtype name (e.g. bfloat16, float16, float32)")
    return ModelSpec(
        path=_require(path, where, table, "path", str),
        dtype=dtype,
        trust_remote_code=_typed(path, where, table, "trust_remote_code", bool) if "trust_remote_code" in table else None,
        attn_implementation=_typed(path, where, table, "attn_implementation", str) if "attn_implementation" in table else None,
        cpu_params=_typed(path, where, table, "cpu_params", bool) if "cpu_params" in table else False,
    )


# A dataset value is a file when its extension is one dataset.io reads; the
# extension is the only signal, so an HF id can never be mistaken for a file.
def dataset_ref(path, where, value):
    if not isinstance(value, str):
        raise TrlxError(f"{path}: {where} must be a string, got {type(value).__name__}")
    if pathlib.Path(value).suffix.lower() in FORMATS:
        return DatasetRef(source=value, is_file=True, split=None)
    m = _HF_ID.match(value)
    if not m:
        known = ", ".join(sorted(FORMATS))
        raise TrlxError(f"{path}: {where} '{value}' is neither a dataset file ({known}) nor an HF id org/name[:split]")
    return DatasetRef(source=m.group(1), is_file=False, split=m.group(2))


# masked_loss_weight is implemented for the SFT chunked loss on padded batches only
# (weighted_loss.py). Each refusal names the setting that excludes it; replay with a KL
# term forces another loss and is named before the generic loss_type message.
def _masked_loss_weight_settings(path, method_name, args, replay):
    flag = "--masked-loss-weight / [dataset].masked_loss_weight"
    remove = "Remove masked_loss_weight, or"
    if method_name != "sft":
        raise TrlxError(f"{path}: {flag} is supported only for sft. {remove} use trlx sft.")
    if replay is not None and replay.kl_coef > 0:
        raise TrlxError(f"{path}: {flag} cannot be combined with [replay].kl_coef > 0, which needs the nll loss. "
                        f"{remove} set kl_coef = 0 for plain replay mixing.")
    # Imported here: the module needs torch and trl, which only a run with this setting pays for.
    from trlx import weighted_loss

    if args.loss_type != weighted_loss.SUPPORTED_LOSS:
        raise TrlxError(f"{path}: {flag} requires loss_type = {weighted_loss.SUPPORTED_LOSS!r}, got "
                        f"{args.loss_type!r}. {remove} remove --loss-type and the 'loss_type' config entry.")
    for name in ("packing", "eval_packing", "padding_free"):
        if getattr(args, name):
            raise TrlxError(f"{path}: {flag} cannot be combined with {name}: packed and padding-free batches "
                            f"carry no attention mask to separate masked tokens from padding. {remove} "
                            f"disable {name}.")
    # Context and sequence parallelism hand the loss pre-shifted labels, which the weighted
    # loss does not align its weights to. The value is a table from config or a library object.
    parallelism = getattr(args, "parallelism_config", None)
    for name in ("cp_size", "sp_size"):
        size = parallelism.get(name, 1) if isinstance(parallelism, dict) else getattr(parallelism, name, 1)
        if size and size > 1:
            raise TrlxError(f"{path}: {flag} cannot be combined with parallelism_config {name} = {size}: "
                            f"context and sequence parallelism are not supported by the weighted loss. "
                            f"{remove} remove {name} from parallelism_config.")
    # Last, so a setting conflict is reported before a library mismatch. This runs during
    # config validation, in the supervisor, before any model is loaded.
    weighted_loss.check_hooks()


# The decay settings of masked_loss_weight (SPEC 2.2): the end value turns on a linear
# transition of the weight, down or up, and the fraction is the share of the run it takes. Each needs the setting it refines,
# so a key without it is an error and never ignored. "None" is the CLI's reset of a
# configured value. Returns (end, fraction), each None when absent.
def _masked_loss_weight_decay(path, block, table, weight):
    end = table.get("masked_loss_weight_end_value")
    if end == "None":
        end = None
    if end is not None:
        end = float(_require(path, block, table, "masked_loss_weight_end_value", (int, float)))
        if weight is None:
            raise TrlxError(f"{path}: --masked-loss-weight-end-value / [dataset].masked_loss_weight_end_value requires "
                            "masked_loss_weight: it is the value that weight moves to. Set --masked-loss-weight, "
                            "or remove --masked-loss-weight-end-value and the 'masked_loss_weight_end_value' config entry.")
        if not 0 <= end <= 1:
            raise TrlxError(f"{path}: --masked-loss-weight-end-value / [dataset].masked_loss_weight_end_value must be at "
                            f"least 0 and at most 1, got {end}. The weight moves from masked_loss_weight to this "
                            "value, down or up; 0 ends the run with masked tokens excluded.")
        # Either direction is a transition; equal values are a constant weight spelled twice.
        if end == weight:
            raise TrlxError(f"{path}: --masked-loss-weight-end-value / [dataset].masked_loss_weight_end_value must "
                            f"differ from masked_loss_weight ({weight}). Remove --masked-loss-weight-end-value and "
                            "the 'masked_loss_weight_end_value' config entry for a constant weight.")
    fraction = table.get("masked_loss_weight_end_decay")
    if fraction == "None":
        fraction = None
    if fraction is not None:
        fraction = float(_require(path, block, table, "masked_loss_weight_end_decay", (int, float)))
        if end is None:
            raise TrlxError(f"{path}: --masked-loss-weight-end-decay / "
                            "[dataset].masked_loss_weight_end_decay requires masked_loss_weight_end_value: it is "
                            "the share of the run the decay to that value takes. Set --masked-loss-weight-end-value, or "
                            "remove --masked-loss-weight-end-decay and its config entry.")
        if not 0 < fraction <= 1:
            raise TrlxError(f"{path}: --masked-loss-weight-end-decay / "
                            "[dataset].masked_loss_weight_end_decay must be above 0 and at most 1, got "
                            f"{fraction}. It is the share of the run's steps over which the weight decays; "
                            "1 is the whole run.")
    return end, fraction


# Validate the split contract without reading data or guessing its size.
def _dataset(path, table):
    block = "[dataset]"
    if "train" in table:
        raise TrlxError(f"{path}: [dataset].train is no longer supported; use eval_fraction (for example 0.1)")
    _check_keys(path, block, table, ("split", "dataset", "eval_fraction", "dataset_train", "dataset_eval",
                                    "synthetic_dataset_eval", "shuffle_eval_data", "include_reasoning",
                                    "reasoning_only_loss", "response_template", "exclude_truncated_rows",
                                    "masked_loss_weight", "masked_loss_weight_end_value",
                                    "masked_loss_weight_end_decay"))
    split =_require(path, block, table, "split", bool)
    reasoning_only_loss = (_require(path, block, table, "reasoning_only_loss", bool)
                           if "reasoning_only_loss" in table else False)
    include_reasoning = (_require(path, block, table, "include_reasoning", bool)
                         if "include_reasoning" in table else False)
    if reasoning_only_loss:
        if "include_reasoning" in table and not include_reasoning:
            raise TrlxError(f"{path}: reasoning_only_loss requires include_reasoning; "
                            "cannot combine with include_reasoning = false. Use --include-reasoning "
                            "to supply reasoning to the loss, or --no-reasoning-only-loss to disable that objective.")
        # Persist the implication so workers and resume compare the same inputs.
        table["include_reasoning"] = include_reasoning = True
    # "None" is the CLI's reset of a configured value.
    response_template = table.get("response_template")
    if response_template == "None":
        response_template = None
    if response_template is not None:
        response_template = _require(path, block, table, "response_template", str)
        if not include_reasoning:
            raise TrlxError(f"{path}: response_template requires include_reasoning; it only identifies the "
                            "reasoning field for that feature. Use --include-reasoning, or remove "
                            "--response-template and the 'response_template' config entry.")
    shuffle =_require(path, block, table, "shuffle_eval_data", bool) if "shuffle_eval_data" in table else False
    exclude_truncated = (_require(path, block, table, "exclude_truncated_rows", bool)
                         if "exclude_truncated_rows" in table else False)
    # "None" is the CLI's reset of a configured value.
    masked_loss_weight = table.get("masked_loss_weight")
    if masked_loss_weight == "None":
        masked_loss_weight = None
    if masked_loss_weight is not None:
        masked_loss_weight = float(_require(path, block, table, "masked_loss_weight", (int, float)))
        if not 0 <= masked_loss_weight <= 1:
            raise TrlxError(f"{path}: --masked-loss-weight / [dataset].masked_loss_weight must be at least 0 and at "
                            f"most 1, got {masked_loss_weight}. It is the loss weight of tokens a loss mask "
                            "excludes; 1 trains them as fully as other tokens.")
    weight_end, weight_decay_fraction = _masked_loss_weight_decay(path, block, table, masked_loss_weight)
    # A constant 0 is the mask itself and has a plain spelling: no weight. A weight that
    # moves may start at 0, so the run starts as a plain masked run.
    if masked_loss_weight == 0 and weight_end is None:
        raise TrlxError(f"{path}: --masked-loss-weight 0 / [dataset].masked_loss_weight = 0 requires "
                        "masked_loss_weight_end_value: a constant 0 is the loss mask itself. Set "
                        "--masked-loss-weight-end-value for the weight to move to, or remove masked_loss_weight "
                        "to keep masked tokens excluded.")
    if shuffle and not split:
        raise TrlxError(f"{path}: --shuffle-eval-data requires splitting one dataset; it selects which rows "
                        "are held out, rather than shuffling separate training/evaluation files. "
                        "Use --dataset FILE --split --eval-fraction FRACTION (0 < FRACTION < 1), replacing "
                        "--dataset-train and removing --dataset-eval/--no-split. To keep separate sources, "
                        "use --no-shuffle-eval-data or set shuffle_eval_data = false in [dataset].")
    synthetic = (_require(path, block, table, "synthetic_dataset_eval", bool)
                 if "synthetic_dataset_eval" in table else False)
    if synthetic and (split or "dataset_eval" in table):
        raise TrlxError(f"{path}: synthetic_dataset_eval requires split = false without dataset_eval: "
                        "it generates evaluation summaries from dataset_train. Set those [dataset] keys "
                        "accordingly, or disable synthetic_dataset_eval to use your existing evaluation source.")
    # The two forms are exclusive; a key from the other form is an error rather
    # than silently ignored.
    if split:
        for wrong in ("dataset_train", "dataset_eval"):
            if wrong in table:
                raise TrlxError(f"{path}: [dataset] split = true uses 'dataset' and 'eval_fraction'; '{wrong}' is for split = false. "
                                "For one source, use dataset = \"FILE\" and remove dataset_train/dataset_eval. "
                                "For separate files, set split = false, remove dataset/eval_fraction, "
                                "and supply dataset_train and optionally dataset_eval.")
        fraction = _require(path, block, table, "eval_fraction", (int, float))
        if not 0 < fraction < 1:
            raise TrlxError(f"{path}: --eval-fraction / [dataset].eval_fraction must be between 0 and 1, "
                            f"exclusive, got {fraction}. Use a fraction, such as --eval-fraction 0.1 for 10%. "
                            "For no evaluation split, use --no-split and omit --eval-fraction.")
        if "dataset" not in table:
            raise TrlxError(f"{path}: [dataset] requires 'dataset' when splitting. "
                            "Supply --dataset FILE, not --dataset-train, or set dataset = \"FILE\" under [dataset].")
        return DatasetSpec(True, dataset_ref(path, "[dataset].dataset", table["dataset"]), float(fraction), None,
                           shuffle_eval_data=shuffle, include_reasoning=include_reasoning,
                           reasoning_only_loss=reasoning_only_loss, response_template=response_template,
                           exclude_truncated_rows=exclude_truncated,
                           masked_loss_weight=masked_loss_weight, masked_loss_weight_end_value=weight_end,
                           masked_loss_weight_end_decay=weight_decay_fraction)
    for wrong in ("dataset", "eval_fraction"):
        if wrong in table:
            raise TrlxError(f"{path}: [dataset] split = false uses 'dataset_train' and 'dataset_eval'; '{wrong}' is for split = true. "
                            "Use dataset_train = \"FILE\" and remove dataset/eval_fraction for separate data, "
                            "or remove dataset_train/dataset_eval and set split = true with dataset = \"FILE\" "
                            "and 0 < eval_fraction < 1 for a split.")
    if "dataset_train" not in table:
        raise TrlxError(f"{path}: [dataset] requires 'dataset_train'; supply --dataset or --dataset-train")
    eval_ref = dataset_ref(path, "[dataset].dataset_eval", table["dataset_eval"]) if "dataset_eval" in table else None
    return DatasetSpec(False, dataset_ref(path, "[dataset].dataset_train", table["dataset_train"]),
                       None, eval_ref, synthetic, include_reasoning=include_reasoning,
                       reasoning_only_loss=reasoning_only_loss, response_template=response_template,
                       exclude_truncated_rows=exclude_truncated,
                       masked_loss_weight=masked_loss_weight, masked_loss_weight_end_value=weight_end,
                       masked_loss_weight_end_decay=weight_decay_fraction)


# PEFT validates field combinations after nullable CLI/config values are decoded.
# trlx owns task_type and translates failures into a message naming the config.
def _peft(path, method, table):
    owned = sorted(set(table) & PEFT_OWNED_FIELDS)
    if owned:
        raise TrlxError(f"{path}: [peft] keys {', '.join(owned)} are set by trlx for the selected trainer; "
                        "remove these entries from [peft] rather than overriding them.")
    hints = typing.get_type_hints(LoraConfig)
    values = {key: None if value == "None" and admits_none(hints.get(key)) else value
              for key, value in table.items()}
    try:
        return LoraConfig(task_type=method.peft_task_type, **values)
    except TypeError as e:
        # dataclass __init__ names the offending keyword in its message.
        raise TrlxError(f"{path}: [peft] {e}. Check the LoRA option's config key and type in "
                        f"trlx {method.name} --help; for example, --lora-r maps to [peft].r.")
    except ValueError as e:
        raise TrlxError(f"{path}: [peft] rejected by peft: {e}. Correct the named LoRA values in [peft] "
                        f"or their --lora-* overrides; trlx {method.name} --help lists their constraints.")


# [preflight]: both keys required; the block itself is optional (SPEC 2.2).
def _preflight(path, table):
    _check_keys(path, "[preflight]", table, ("offpolicy_logp_per_token", "rows"))
    value = _require(path, "[preflight]", table, "offpolicy_logp_per_token", (int, float))
    rows = _require(path, "[preflight]", table, "rows", int)
    if rows <= 0:
        raise TrlxError(f"{path}: [preflight].rows must be a positive row count, got {rows}; "
                        "set rows to an integer >= 1 for the off-policy data check.")
    return PreflightSpec(float(value), rows)


# Shape check only: each entry is a string or a {name, args, weight} table,
# args and weight optional. A table without args is a named reward with a
# weight (--reward NAME --reward-weight W): args stays None so a trl.rewards
# function is not mistaken for a factory. What a string means (built-in,
# trl.rewards, model path, module:function) is resolved by rewards.py, which
# can report it against the real registries.
def _rewards(path, table):
    _check_keys(path, "[rewards]", table, ("funcs",))
    if "funcs" not in table:
        raise TrlxError(f"{path}: [rewards].funcs is required; supply --reward or configure the reward objective")
    funcs = _require(path, "[rewards]", table, "funcs", list)
    if not funcs:
        raise TrlxError(f"{path}: [rewards].funcs must list at least one reward. "
                        "Add a reward name, model path, or module:function using --reward; "
                        "repeat --reward for multiple objectives, or populate funcs in [rewards].")
    entries = []
    for i, entry in enumerate(funcs):
        if isinstance(entry, str):
            entries.append(RewardEntry(entry, None))
        elif isinstance(entry, dict):
            where = f"[rewards].funcs[{i}]"
            _check_keys(path, where, entry, ("name", "args", "weight"))
            name = _require(path, where, entry, "name", str)
            args = _require(path, where, entry, "args", dict) if "args" in entry else None
            # The group, not a weight, defines empty_completion's value (SPEC 2.8).
            if name == "empty_completion" and "weight" in entry:
                raise TrlxError(f"{path}: {where} empty_completion takes no weight; its score is set so an "
                                "empty completion ties the worst completion in its group. Remove --reward-weight "
                                "after --reward empty_completion, or the weight key from this entry.")
            weight = float(_require(path, where, entry, "weight", (int, float))) if "weight" in entry else 1.0
            entries.append(RewardEntry(name, args, weight=weight))
        else:
            raise TrlxError(f"{path}: [rewards].funcs[{i}] must be a string or {{name, args, weight}}, "
                            f"got {type(entry).__name__}")
    if sum(entry.spec == "empty_completion" for entry in entries) > 1:
        raise TrlxError(f"{path}: [rewards].funcs declares empty_completion more than once; "
                        "keep one --reward empty_completion entry.")
    return entries


# A positive integer setting of [sampling] or [judge]; the error names its CLI flag.
def _positive(path, where, table, key, flag):
    value = _require(path, where, table, key, int)
    if value <= 0:
        raise TrlxError(f"{path}: {where}.{key} ({flag}) must be a positive integer, got {value}")
    return value


# The connection settings shared by [sampling] and [judge]. `prefix` is the CLI
# flag prefix, used so errors name the option the operator typed.
def _endpoint_spec(path, where, table, prefix):
    from dataset.endpoint import Endpoint

    timeout = _require(path, where, table, "timeout", (int, float))
    if not 0 < timeout < float("inf"):
        raise TrlxError(f"{path}: {where}.timeout ({prefix}-timeout) must be finite positive seconds, got {timeout}")
    retries = _require(path, where, table, "retries", int)
    if retries < 0:
        raise TrlxError(f"{path}: {where}.retries ({prefix}-retries) must be 0 or more, got {retries}")
    url = _require(path, where, table, "endpoint", str)
    # Optional: without a name the requests carry no `model` field (SPEC 2.12).
    model = _typed(path, where, table, "model", str) if "model" in table else None
    # Examine the URL now, without a request, as [assessment.judge] does: a
    # malformed URL must not stop the job after sampling.
    try:
        Endpoint(url, model, None, timeout, retries)
    except DatasetError as error:
        raise TrlxError(f"{path}: {where}.endpoint ({prefix}-endpoint): {error}") from error
    return EndpointSpec(
        url=url,
        model=model,
        max_tokens=_positive(path, where, table, "max_tokens", f"{prefix}-max-tokens"),
        concurrency=_positive(path, where, table, "concurrency", f"{prefix}-concurrency"),
        timeout=float(timeout),
        retries=retries,
    )


# [sampling], [judge], and the [rewards] rule gate (SPEC 2.12). Returns None when
# the run reads a supplied dataset. `rules` is the parsed [rewards] list or None.
# The judge prompt is read here so a missing or malformed file fails before any request.
def _generation(path, blocks, rules):
    if "sampling" not in blocks:
        for block in ("judge", "rewards"):
            if block in blocks:
                raise TrlxError(f"{path}: [{block}] applies only to generated data and requires [sampling]. "
                                f"Supply --prompt-file and the --sample-* settings, or remove [{block}].")
        return None
    sampling = blocks["sampling"]
    _check_keys(path, "[sampling]", sampling, ("prompts", "endpoint", "model", "n", "max_tokens", "min_tokens",
                                               "concurrency", "timeout", "retries", "temperature", "top_p", "judge",
                                               "samples", "chat", "context"))
    # Optional like [sampling].judge: an absent key means the /completions route.
    chat = _typed(path, "[sampling]", sampling, "chat", bool) if "chat" in sampling else False
    # A Context is a list of chat messages, so only a chat request can carry one.
    if "context" in sampling and not chat:
        raise TrlxError(f"{path}: [sampling].context (--context-file) requires [sampling].chat (--sample-chat): "
                        "a raw completion request has no messages to put the Context before. Add --sample-chat, "
                        "or remove --context-file.")
    # Saved samples: no request is sent, so a request setting beside them is dead config.
    saved = "samples" in sampling
    if saved:
        unused = [key for key in SAMPLE_REQUEST_FLAGS if key in sampling]
        if unused:
            raise TrlxError(f"{path}: [sampling].samples (--samples-file) labels saved completions and sends no "
                            f"sampling request; remove [sampling] {', '.join(unused)}, or remove samples to sample.")
    # The judge gate is opt-in and stated, never inferred from the presence of its
    # settings: an absent key means no judge, and settings without the key are an
    # error so a configured judge cannot be dropped silently.
    judged = _typed(path, "[sampling]", sampling, "judge", bool) if "judge" in sampling else False
    if judged and "judge" not in blocks:
        raise TrlxError(f"{path}: [sampling].judge (--judge) is on and requires [judge]; supply --judge-endpoint, "
                        "--judge-prompt, --judge-max-tokens, --judge-concurrency, --judge-timeout, and "
                        "--judge-retries, or use --no-judge.")
    if not judged and "judge" in blocks:
        raise TrlxError(f"{path}: [judge] settings are present but the judge is off. Add --judge "
                        "([sampling].judge = true) to label with the judge, or remove the [judge] settings "
                        "(--judge-* options) to label with the rule gate alone.")
    if not judged and not rules:
        raise TrlxError(f"{path}: generated data has no gate: the judge is off and [rewards] names no rule, so "
                        "every non-blank completion would be desirable. Add --judge with the --judge-* options, "
                        "or at least one --reward rule.")
    judge = blocks.get("judge")
    if judged:
        _check_keys(path, "[judge]", judge, ("endpoint", "model", "prompt", "max_tokens", "concurrency", "timeout",
                                             "retries", "pause", "n"))
    # Optional like [sampling].judge: an absent key means no pause.
    judge_pause = _typed(path, "[judge]", judge, "pause", bool) if judged and "pause" in judge else False
    # Optional: an absent key means one judgement per completion.
    judge_n = _positive(path, "[judge]", judge, "n", "--n-judges-per-sample") if judged and "n" in judge else 1
    optional = {}
    if "temperature" in sampling:
        optional["temperature"] = _typed(path, "[sampling]", sampling, "temperature", (int, float))
        if not 0 <= optional["temperature"] < float("inf"):
            raise TrlxError(f"{path}: [sampling].temperature (--sample-temperature) must be finite and 0 or more, "
                            f"got {optional['temperature']}")
    if "top_p" in sampling:
        optional["top_p"] = _typed(path, "[sampling]", sampling, "top_p", (int, float))
        if not 0 < optional["top_p"] <= 1:
            raise TrlxError(f"{path}: [sampling].top_p (--sample-top-p) must be above 0 and at most 1, "
                            f"got {optional['top_p']}")
    # The gate reads only the sign of each score, so a weight would be dead config,
    # and empty_completion is defined by a trainer's generation groups (SPEC 2.8).
    for index, entry in enumerate(blocks.get("rewards", {}).get("funcs", [])):
        if isinstance(entry, dict) and "weight" in entry:
            raise TrlxError(f"{path}: [rewards].funcs[{index}] sets a weight, which the rule gate does not use: "
                            "a completion fails when any rule scores below zero. Remove --reward-weight or the weight key.")
    for index, entry in enumerate(rules or []):
        if entry.spec == "empty_completion":
            raise TrlxError(f"{path}: [rewards].funcs[{index}] empty_completion is a grpo/rloo rule; generated data "
                            "always labels a blank completion undesirable. Remove this entry.")
        # fluency loads a local scorer model. Generation runs in the supervisor, which
        # loads no model (SPEC 2.5); model judgement here goes through an endpoint.
        if entry.spec == "fluency":
            raise TrlxError(f"{path}: [rewards].funcs[{index}] fluency loads a local scorer model, which generated "
                            "data does not use; the [judge] gate asks a model about each completion through an "
                            "endpoint. Remove this entry (--reward-fluency).")
    prompt_name = _require(path, "[judge]", judge, "prompt", str) if judged else None
    sampler = None if saved else _endpoint_spec(path, "[sampling]", sampling, "--sample")
    # Each completion is cut back to min_tokens at a sentence end, so generation
    # must continue past the minimum: a completion that only reaches it has no text
    # beyond the cut to confirm a boundary with (SPEC 2.12).
    # A chat reply is kept as received: no minimum and no cut, so the key would be dead config.
    if chat and "min_tokens" in sampling:
        raise TrlxError(f"{path}: [sampling].min_tokens (--sample-min-tokens) is not used with [sampling].chat "
                        "(--sample-chat): a chat reply is kept as received, without a minimum length or a cut. "
                        "Remove --sample-min-tokens, or remove --sample-chat to sample raw completions.")
    min_tokens = None if chat else _positive(path, "[sampling]", sampling, "min_tokens", "--sample-min-tokens")
    if sampler is not None and min_tokens is not None and min_tokens >= sampler.max_tokens:
        raise TrlxError(f"{path}: [sampling].min_tokens (--sample-min-tokens) is {min_tokens}, but "
                        f"[sampling].max_tokens (--sample-max-tokens) is {sampler.max_tokens}; max_tokens must "
                        "exceed min_tokens, for example twice its value, so each completion runs past the cut.")
    return GenerationSpec(
        samples=(dataset_ref(path, "[sampling].samples", _require(path, "[sampling]", sampling, "samples", str))
                 if saved else None),
        prompts=(None if saved else
                 dataset_ref(path, "[sampling].prompts", _require(path, "[sampling]", sampling, "prompts", str))),
        sampler=sampler,
        n=None if saved else _positive(path, "[sampling]", sampling, "n", "--n-samples-per-prompt"),
        min_tokens=min_tokens,
        chat=chat,
        # Read here so a missing or malformed file fails before any request. With saved
        # samples the key was refused above.
        context=(_read_context(path, _require(path, "[sampling]", sampling, "context", str))
                 if "context" in sampling else None),
        sampling=optional,
        judge=_endpoint_spec(path, "[judge]", judge, "--judge") if judged else None,
        judge_prompt=_read_prompt(path, prompt_name, required=("text",), allowed=("text",)) if judged else None,
        judge_pause=judge_pause,
        judge_n=judge_n,
        rules=list(rules or []),
    )


# Settings under which TRL adds to the reward after empty_completion's value is
# set, so an empty completion could regain a positive advantage (SPEC 2.8).
def _empty_completion_settings(path, method_name, args, entries):
    if not any(entry.spec == "empty_completion" for entry in entries):
        return
    if method_name == "rloo" and args.beta != 0:
        raise TrlxError(f"{path}: empty_completion requires --beta 0 with rloo; RLOO subtracts its KL penalty "
                        f"from the reward after empty_completion is applied (beta is {args.beta}). "
                        "Pass --beta 0, or remove --reward empty_completion.")
    # Only GRPOConfig has this field; RLOO always sums weighted rewards.
    if method_name == "grpo" and args.multi_objective_aggregation != "sum_then_normalize":
        raise TrlxError(f"{path}: empty_completion requires multi_objective_aggregation = sum_then_normalize; "
                        "normalize_then_sum rescales each reward separately, so the empty completion no longer "
                        "ties the worst completion. Pass --multi-objective-aggregation sum_then_normalize, "
                        "or remove --reward empty_completion.")


# [replay]: `fraction` is the replay share of the mixed training set (SPEC
# 2.9), so 1 has no finite row count and the interval is open at both ends.
def _replay(path, table):
    _check_keys(path, "[replay]", table, ("dataset", "fraction", "kl_coef"))
    if "dataset" not in table:
        raise TrlxError(f"{path}: [replay] requires 'dataset'; supply --replay-dataset FILE "
                        "or set dataset in [replay]. Use --no-replay if replay mixing is not intended.")
    fraction = float(_require(path, "[replay]", table, "fraction", (int, float)))
    if not 0 < fraction < 1:
        raise TrlxError(f"{path}: --replay-fraction / [replay].fraction must be in (0, 1), got {fraction}. "
                        "This is replay's share of the mixed training set; 0.2 means 20%. "
                        "Use --no-replay to disable replay rather than setting its fraction to zero.")
    kl_coef = float(_require(path, "[replay]", table, "kl_coef", (int, float)))
    if kl_coef < 0:
        raise TrlxError(f"{path}: --replay-kl-coef / [replay].kl_coef must be >= 0, got {kl_coef}. "
                        "Use 0 for plain replay mixing, or a positive value to add KL regularization.")
    return ReplaySpec(dataset_ref(path, "[replay].dataset", table["dataset"]), fraction, kl_coef)


# Keep empty legacy tables readable, but never silently ignore retired behavior.
def _verify(path, table):
    if "prompts" in table:
        raise TrlxError(f"{path}: [verify].prompts was removed with prompt-based verification; remove this setting")
    _check_keys(path, "[verify]", table, ())


# Inspection can represent a missing block, but executable training/check paths cannot invent defaults.
def require_assessment(cfg, path):
    if cfg.assessment is None:
        raise TrlxError(f"{path}: training and check require [assessment]; add its explicit settings. "
                        "Use trlx init --out <unused-path> to generate an example without replacing this file")
    return cfg.assessment


# Nullable wrapper strings use the same visible 'None' spelling as trainer overrides.
def _assessment_string(path, where, table, key):
    value = _require(path, where, table, key, (str, type(None)))
    return None if value in (None, "None") else value


# Every operational assessment setting is required explicitly, even while independent checks are disabled.
def _assessment(path, table, method):
    from trlx.quality_scorers import PRESETS

    where = "[assessment]"
    _check_keys(path, where, table, {field.name for field in dataclasses.fields(AssessmentSpec)})
    values = {"quality_checks": _require(path, where, table, "quality_checks", bool)}
    minimums = {"quality_max_length": 2,
                "quality_max_new_tokens": 1, "quality_batch_size": 1}
    for key, minimum in minimums.items():
        value = _require(path, where, table, key, int)
        if value < minimum:
            raise TrlxError(f"{path}: --{key.replace('_', '-')} / {where}.{key} must be an integer "
                            f">= {minimum}, got {value}; set this token/batch limit to a valid positive value.")
        values[key] = value
    preset = _assessment_string(path, where, table, "quality_preset")
    if preset is not None and preset not in PRESETS:
        raise TrlxError(f"{path}: --quality-preset / {where}.quality_preset must be None or one of "
                        f"{', '.join(PRESETS)}. Select a preset matching the evaluation data; "
                        "use --no-quality-checks to disable the checks and --quality-preset None to clear an invalid preset.")
    source = _assessment_string(path, where, table, "quality_dataset")
    values["quality_preset"] = preset
    values["quality_dataset"] = dataset_ref(path, where + ".quality_dataset", source) if source is not None else None
    values["judge"] = _assessment_judge(path, table["judge"]) if "judge" in table else None
    if values["quality_checks"]:
        if preset is None or source is None:
            raise TrlxError(f"{path}: --quality-checks requires both --quality-preset PRESET and "
                            "--quality-dataset FILE (or quality_preset/quality_dataset in [assessment]). "
                            "Supply a built-in preset and its matching data, or use --no-quality-checks "
                            "to run without independent quality checks.")
        if (method == "reward") != (preset == "preference"):
            raise TrlxError(f"{path}: the reward trainer requires the preference quality preset; "
                            "generative trainers require a generative or language_modeling preset. "
                            "For trlx reward, use --quality-preset preference with preference data. "
                            "For other trainers, choose another --quality-preset with matching data, "
                            "or disable these checks with --no-quality-checks.")
        if preset in {"instruction_following", "writing"}:
            judge = values["judge"]
            if judge is None or not judge["url"] or not judge["model"]:
                raise TrlxError(f"{path}: {preset} quality checks require a judge endpoint URL and served model name. "
                                "Configure [assessment.judge] with url, model, api_key (environment-variable name or \"None\"), "
                                "timeout > 0, retries >= 0, and max_tokens >= 1. The corresponding CLI flags "
                                "are --quality-judge-url, --quality-judge-model, --quality-judge-api-key, "
                                "--quality-judge-timeout, --quality-judge-retries, and --quality-judge-max-tokens. "
                                "Use --no-quality-checks if no judge is intended.")
            # Validate connection/credential input without contacting the service or running a judge.
            import os
            from dataset.endpoint import Endpoint
            from dataset.io import DatasetError

            name = judge["api_key"]
            key = os.environ.get(name) if name is not None else None
            if name is not None and not key:
                # The name is operator configuration, not the credential, so it is safe to print.
                raise TrlxError(f"{path}: [assessment.judge].api_key environment variable {name} is not set or is empty. "
                                "Set that variable in the environment or working-directory .env file. "
                                "--quality-judge-api-key takes its name, not the credential; use None for an unauthenticated endpoint.")
            try:
                Endpoint(judge["url"], judge["model"], key, judge["timeout"], judge["retries"])
            except DatasetError as error:
                raise TrlxError(f"{path}: [assessment.judge]: {error}") from error
    return AssessmentSpec(**values)


# Judge connection values are operator inputs; built-in rubric definitions live with the scorers.
def _assessment_judge(path, table):
    import math

    where = "[assessment.judge]"
    if not isinstance(table, dict):
        raise TrlxError(f"{path}: {where} must be a table")
    _check_keys(path, where, table, {"url", "model", "api_key", "timeout", "retries", "max_tokens"})
    values = {key: _assessment_string(path, where, table, key) for key in ("url", "model", "api_key")}
    if values["api_key"] is not None and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", values["api_key"]) is None:
        raise TrlxError(f"{path}: {where}.api_key must name an environment variable, never contain a credential. "
                        "Store the credential in the environment or .env, then pass its variable name with "
                        "--quality-judge-api-key; use None if the endpoint needs no authentication.")
    timeout = _require(path, where, table, "timeout", (int, float))
    if not math.isfinite(timeout) or timeout <= 0:
        raise TrlxError(f"{path}: --quality-judge-timeout / {where}.timeout must be finite positive seconds; "
                        "choose a number greater than zero for each judge request's timeout.")
    values["timeout"] = float(timeout)
    for key, minimum in (("retries", 0), ("max_tokens", 1)):
        value = _require(path, where, table, key, int)
        if value < minimum:
            raise TrlxError(f"{path}: --quality-judge-{key.replace('_', '-')} / {where}.{key} "
                            f"must be an integer >= {minimum}, got {value}.")
        values[key] = value
    return values
