"""Model loading by the class the model's own config names.

Never AutoModelForCausalLM: the auto classes pick a class by config type and
task, which for a multimodal checkpoint selects the text-only class and
silently loads a model whose module tree does not match the adapter (SPEC
section 5). The class named in `architectures` is the one the checkpoint was
saved from, so it is the one loaded.

The reward method is the exception: a sequence-classification head is a
different class from the saved one by design, and transformers' own
config-keyed mapping is the authority on which class that is.
"""

import itertools

import torch
import transformers
from transformers import AutoConfig, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.auto.modeling_auto import MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING

from dataset.progress import stage
from dataset import failures
from trlx import TrlxError
from trlx import chat_encoding, diagnostics

SEQUENCE_CLASSIFICATION = "sequence_classification"
CAUSAL = "causal"


# from_pretrained kwargs that a [model] block contributes. Keys the block left
# absent are not passed, so transformers' own defaults apply unchanged.
def _pretrained_kwargs(spec):
    kwargs = {}
    if spec.trust_remote_code is not None:
        kwargs["trust_remote_code"] = spec.trust_remote_code
    return kwargs


# The model's own config. A missing path or unreachable hub id surfaces here
# first, so this is where that error is made readable.
def load_config(spec, *, progress=None):
    try:
        with failures.context(model=spec.path, operation="loading model configuration"), stage(progress, f"loading model configuration {spec.path}"):
            return AutoConfig.from_pretrained(spec.path, **_pretrained_kwargs(spec))
    except (OSError, ValueError, ImportError) as e:
        raise TrlxError(f"[model].path '{spec.path}': cannot load model config: {e}")


# Resolves the class to load for `kind`, given the model's config.
def model_class(spec, config, kind):
    if kind == SEQUENCE_CLASSIFICATION:
        return _sequence_classification_class(spec, config)
    if kind != CAUSAL:
        raise ValueError(f"unknown model kind {kind!r}")
    architectures = getattr(config, "architectures", None) or []
    if not architectures:
        raise TrlxError(f"[model].path '{spec.path}': config names no architecture; cannot choose a model class")
    name = architectures[0]
    cls = getattr(transformers, name, None)
    if cls is not None:
        return cls
    # A remote-code model's classes are not in transformers; its config lists
    # them in auto_map as "module.Class" and the class is fetched from the
    # checkpoint's own code.
    for ref in (getattr(config, "auto_map", None) or {}).values():
        if ref.rsplit(".", 1)[-1] == name:
            return get_class_from_dynamic_module(ref, spec.path, **_pretrained_kwargs(spec))
    raise TrlxError(
        f"[model].path '{spec.path}': architecture '{name}' is not a transformers class and not in the "
        "config's auto_map"
    )


def _sequence_classification_class(spec, config):
    config_cls = type(config)
    if config_cls in MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING:
        return MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING[config_cls]
    ref = (getattr(config, "auto_map", None) or {}).get("AutoModelForSequenceClassification")
    if ref:
        return get_class_from_dynamic_module(ref, spec.path, **_pretrained_kwargs(spec))
    raise TrlxError(
        f"[model].path '{spec.path}': transformers has no sequence-classification class for "
        f"{config_cls.__name__}; this model cannot be trained as a reward model"
    )


# Loads the model described by a [model] or [teacher] block. `kind` is
# Method.model_kind. device_map is passed through when given (merge and
# verify use "auto"); training leaves it None so each rank loads onto its
# own device.
def load_model(spec, kind, device_map=None, *, progress=None):
    config = load_config(spec, progress=progress)
    with stage(progress, f"resolving model class {spec.path}"):
        cls = model_class(spec, config, kind)
    kwargs = _pretrained_kwargs(spec)
    # "auto" is transformers' own "use the checkpoint's dtype"; config.py never
    # accepts it from a run config, merge constructs it directly.
    kwargs["dtype"] = "auto" if spec.dtype == "auto" else getattr(torch, spec.dtype)
    if spec.attn_implementation is not None:
        kwargs["attn_implementation"] = spec.attn_implementation
    if device_map is not None:
        kwargs["device_map"] = device_map
    if kind == SEQUENCE_CLASSIFICATION:
        # A reward model outputs one scalar; TRL's RewardTrainer requires it.
        kwargs["num_labels"] = 1
    try:
        with failures.context(model=spec.path, weight_dtype=spec.dtype, operation="loading model weights"), stage(progress, f"loading model weights {spec.path}", visible=True):
            model = cls.from_pretrained(spec.path, **kwargs)
        # Without a device map the weights are in CPU memory here and the caller (the
        # Trainer) moves the model to its GPU later; the pin must be in place before that.
        if spec.cpu_params and device_map is None:
            keep_unplaced_on_cpu(model, spec.path)
        return model
    except torch.cuda.OutOfMemoryError as e:
        diagnostics.capture_resources(e)
        raise TrlxError(f"[model].path '{spec.path}': CUDA memory exhausted while loading weights; "
                        "free GPU memory or select a smaller model") from e
    except (OSError, ValueError, ImportError) as e:
        raise TrlxError(f"[model].path '{spec.path}': cannot load weights: {e}")


# The parameters a model class declares as not placed on an accelerator, as
# {qualified name: parameter}. transformers names them in `_no_placement_params`,
# relative to the module that owns them. Empty when the class declares none.
def unplaced_params(model):
    suffixes = tuple(getattr(model, "_no_placement_params", None) or ())
    return {name: parameter for name, parameter in model.named_parameters()
            if any(name == suffix or name.endswith("." + suffix) for suffix in suffixes)}


# [model].cpu_params is an error for a model whose class declares nothing to keep in CPU memory.
def _require_unplaced(found, path):
    if not found:
        raise TrlxError(f"[model].path '{path}': [model].cpu_params is set, but this model declares no "
                        "parameters to keep in CPU memory; use --no-cpu-params")
    return found


# The attribute, on the loaded model, that records the tensors [model].cpu_params holds.
_CPU_PARAMS_ATTRIBUTE = "_trlx_cpu_params"


# [model].cpu_params (SPEC 2.5): each declared parameter stops being a registered
# parameter of its module and becomes a plain tensor attribute of the same name, in
# CPU memory. Two consequences are the purpose:
#   - .to()/.cuda() move only registered tensors, so the Trainer moves the rest of the
#     model to its GPU and leaves these where they are. No accelerate hook is involved,
#     so forward is unchanged; the model's own code moves the lookup's inputs and
#     result between the devices.
#   - DistributedDataParallel rejects a module whose registered parameters, frozen or
#     not, are on more than one device type. An unregistered tensor is not in
#     parameters(), so ddp accepts the model.
# The cost: the tensors are also absent from state_dict(), so the in-memory model
# must not be saved whole. LoRA checkpoints hold the adapter only, and config.py
# refuses a full fine-tune with this setting. Counts taken from parameters() exclude
# them; cpu_params() returns them so reports can state them separately.
def keep_unplaced_on_cpu(model, path):
    declared = _require_unplaced(unplaced_params(model), path)
    held = {}
    for module_name, module in model.named_modules():
        for name, parameter in list(module._parameters.items()):
            if parameter is None or not any(parameter is other for other in declared.values()):
                continue
            del module._parameters[name]
            # Directly in __dict__: Module.__setattr__ would register a Parameter again.
            module.__dict__[name] = parameter.detach()
            held[f"{module_name}.{name}" if module_name else name] = module.__dict__[name]
    setattr(model, _CPU_PARAMS_ATTRIBUTE, held)
    return held


# The tensors keep_unplaced_on_cpu holds for `model`, as {qualified name: tensor};
# empty without [model].cpu_params. `model` can be a wrapper (PeftModel) around the
# loaded model, so every module is searched for the record.
def cpu_params(model):
    for module in model.modules():
        held = module.__dict__.get(_CPU_PARAMS_ATTRIBUTE)
        if held is not None:
            return held
    return {}


# Weight bytes of the model at [model].dtype, from its structure on the meta device,
# without weights: (bytes that go to a GPU, bytes kept in CPU memory). The second
# is zero unless [model].cpu_params is set. Exact quantities, not estimates.
def placement_bytes(spec, kind):
    config = load_config(spec)
    cls = model_class(spec, config, kind)
    with torch.device("meta"):
        model = cls(config)
    itemsize = getattr(torch, spec.dtype).itemsize

    # Floating tensors load at [model].dtype; integer buffers keep their own width.
    def nbytes(tensor):
        return tensor.numel() * (itemsize if tensor.is_floating_point() else tensor.element_size())

    total = sum(nbytes(tensor) for tensor in itertools.chain(model.parameters(), model.buffers()))
    held = 0
    if spec.cpu_params:
        held = sum(nbytes(parameter) for parameter in _require_unplaced(unplaced_params(model), spec.path).values())
    return total - held, held


# The device map of a model-parallel run (SPEC 2.5) and the weight bytes it
# puts on each device: (map, bytes per device). Devices are positions in the
# selected GPU set. Computed from the model's structure on the meta device,
# without weights, so the supervisor and the worker derive the same map.
#
# trlx owns this placement because accelerate's "balanced" and "sequential"
# modes both reserve the largest indivisible module on top of a GPU's budget;
# with one very large module that fills the first GPU with weights and leaves
# it no room for activations.
#
# Rule, in module order: every device except the last has an even share of the
# bytes as its budget and the last takes the remainder. A module that fits the
# current device is placed whole. One that does not fit is divided into its own
# tensors and its children, unless the model declares its class indivisible
# (_no_split_modules) or it has no children; such a unit starts the next
# device, or stays when the current device is still empty. Placement does not
# return to an earlier device, so the forward pass crosses each device boundary
# once. The exception is tied weights, which are one tensor object on the meta
# device: a unit that shares a tensor with a placed unit goes to that unit's
# device, because one tensor cannot serve modules on two devices; a shared
# tensor is counted once. An indivisible unit larger than the even share
# exceeds its device's budget; the caller compares the returned bytes with real
# device memory.
def even_device_map(spec, kind, device_count):
    config = load_config(spec)
    cls = model_class(spec, config, kind)
    with torch.device("meta"):
        model = cls(config)
    itemsize = getattr(torch, spec.dtype).itemsize
    indivisible = set(getattr(model, "_no_split_modules", None) or ())

    # Floating tensors load at [model].dtype; integer buffers keep their own width.
    def tensor_bytes(tensor):
        return tensor.numel() * (itemsize if tensor.is_floating_point() else tensor.element_size())

    placement, used = {}, [0] * device_count
    device = 0
    # id(tensor) -> device of the unit that holds it. Identifies tied weights
    # and keeps a shared tensor from being counted twice.
    owner = {}

    def tensors(module):
        return list(itertools.chain(module.parameters(), module.buffers()))

    def unplaced_bytes(unit):
        return sum(tensor_bytes(t) for t in unit if id(t) not in owner)

    share = unplaced_bytes(tensors(model)) / device_count

    # The last device accepts everything that remains.
    def fits(size):
        return device == device_count - 1 or used[device] + size <= share

    # Place `unit` (the tensors of one map entry) whole.
    def assign(name, unit):
        nonlocal device
        size = unplaced_bytes(unit)
        tied = {owner[id(t)] for t in unit if id(t) in owner}
        if tied:
            target = min(tied)
        else:
            # An empty device takes a unit of any size; skipping it would waste the device.
            if not fits(size) and used[device] > 0:
                device += 1
            target = device
        placement[name] = target
        used[target] += size
        for tensor in unit:
            owner.setdefault(id(tensor), target)

    def place(name, module):
        unit = tensors(module)
        children = list(module.named_children())
        if fits(unplaced_bytes(unit)) or type(module).__name__ in indivisible or not children:
            return assign(name, unit)
        prefix = f"{name}." if name else ""
        # A divided module's own tensors are units of their own, placed before its children.
        for own, tensor in itertools.chain(module.named_parameters(recurse=False), module.named_buffers(recurse=False)):
            assign(prefix + own, [tensor])
        for child_name, child in children:
            place(prefix + child_name, child)

    place("", model)
    return placement, used


# Tokenizer or processor for the model. Architecture metadata selects any
# registered Python encoder before the processor reaches trainers or utilities.
# `config_path` names the model whose config describes the architecture, when
# spec.path has no config.json: a LoRA checkpoint holds tokenizer files only,
# and its base model has the config.
def load_processor(spec, *, config_path=None, progress=None):
    try:
        with failures.context(model=spec.path, operation="loading tokenizer/processor"), stage(progress, f"loading processor {spec.path}", visible=True):
            kwargs = _pretrained_kwargs(spec)
            config = AutoConfig.from_pretrained(config_path or spec.path, **kwargs)
            # AutoProcessor reads config.json itself unless it is given the config.
            processor = AutoProcessor.from_pretrained(spec.path, config=config, **kwargs)
            return chat_encoding.adapt_processor(processor, config)
    except (OSError, ValueError, TypeError, ImportError) as e:
        raise TrlxError(f"[model].path '{spec.path}': cannot load tokenizer or processor: {e}")


# Project tokenizer-side SFT overrides before weights load; the trainer still owns actual preparation.
def assessment_processor(cfg, *, progress=None):
    import inspect
    import pathlib

    processor = load_processor(cfg.model, progress=progress)
    tokenizer = getattr(processor, "tokenizer", processor)
    eos = getattr(cfg.args, "eos_token", None)
    if eos is not None:
        if eos not in tokenizer.get_vocab():
            raise TrlxError(f"eos_token {eos!r} does not exist in the selected tokenizer")
        tokenizer.eos_token = eos
    template = getattr(cfg.args, "chat_template_path", None)
    if template is None:
        return processor
    try:
        with stage(progress, "resolving assessment chat template"):
            path = pathlib.Path(template)
            if path.is_file() and path.suffix in {".jinja", ".j2"}:
                processor.chat_template = path.read_text(encoding="utf-8")
                # A replacement renderer cannot inherit parser metadata from the automatic encoder.
                tokenizer.response_template = None
            else:
                from transformers import AddedToken, AutoTokenizer
                from trl.chat_template_utils import clone_chat_template

                source = AutoTokenizer.from_pretrained(template)
                processor.chat_template = source.get_chat_template()
                tokenizer.response_template = getattr(source, "response_template", None)
                tokenizer.add_tokens([token for token in source.added_tokens_decoder.values()
                                      if token.content not in tokenizer.get_vocab()])
                tokenizer.eos_token = source.eos_token
                # Match the pinned helper's declared padding rule without instantiating or resizing a model.
                multiple = inspect.signature(clone_chat_template).parameters["resize_to_multiple_of"].default
                size = len(tokenizer.get_vocab())
                projected_size = ((size + multiple - 1) // multiple) * multiple if multiple is not None else size
                index = 0
                while len(tokenizer.get_vocab()) < projected_size:
                    tokenizer.add_tokens([AddedToken(f"<extra_id_{index}>")])
                    index += 1
    except (OSError, UnicodeError, ValueError, ImportError) as error:
        raise TrlxError(f"chat_template_path {template}: cannot prepare assessment tokenizer: {error}") from error
    return processor
