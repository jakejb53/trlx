"""`trlx merge --base <model> --adapter <dir> --out <dir>`.

Loads the base with the class its own config names, attaches the adapter,
runs the adapter-load check, and only then merges. A merge that passed the
check is a merge of the trained weights; one that failed would have written
the base model unchanged, so failure is fatal before anything is written.

Precision. PEFT computes the adapter update and adds it in the dtype of the
loaded weights, and on a GPU it does not upcast a half-precision model. By
default that dtype is the base checkpoint's own. `--compute-dtype float32`
loads the base as float32, so the update and the sum are exact in float32 and
are rounded once when the result is cast back to the checkpoint's dtype.
`--save-dtype float32` keeps the float32 result instead, so a later merge on
top of this one adds to an exact sum.
"""

import pathlib

import torch
from peft import PeftModel

from dataset.io import DatasetError, publish_output, validate_output
from dataset.progress import stage
from trlx import TrlxError, adapter_check, model
from trlx.config import ModelSpec


# Saving may reopen input assets. Detect both physical containment and paths that
# traverse an output symlink: replacing that link can break reads even if its target survives.
def _check_direct_inputs(target, base, adapter):
    for label, source in (("--base", base), ("--adapter", adapter)):
        path = pathlib.Path(source)
        try:
            if not path.exists():
                continue  # Remote model IDs are resolved by the model loader, not as local directories.
            resolved = path.resolve()
            overlaps = not target.is_symlink() and (target == resolved or target in resolved.parents)
            pending = [path, *path.parents]
            seen = set()
            while pending:
                entry = pending.pop()
                accessed = (entry.resolve() if entry.name in ("", "..")
                            else entry.parent.resolve() / entry.name)
                if accessed in seen:
                    continue
                seen.add(accessed)
                overlaps = overlaps or accessed == target
                # An input can traverse an output link indirectly through another link.
                # Following each link's spelling retains entries that resolve() would hide.
                if accessed.is_symlink():
                    linked = accessed.readlink()
                    if not linked.is_absolute():
                        linked = accessed.parent / linked
                    pending.extend((linked, *linked.parents))
        except (OSError, RuntimeError) as e:
            raise TrlxError(f"{label} {source}: cannot inspect input path: {e}; check the path and permissions") from e
        if overlaps:
            raise TrlxError(
                f"{target}: --no-staging cannot replace {label} {source} or a directory containing it; "
                "saving may still read input files. Omit --no-staging to merge in place with --force, "
                "or choose a separate output directory"
            )


# Validate trained adapter weights before publishing the model and its processor together.
# `compute_dtype` and `save_dtype` are None (option absent), "auto" (the base
# checkpoint's dtype), or "float32". Saving float32 implies computing in it.
def merge(base, adapter, out, *, force=False, no_staging=False, compute_dtype=None, save_dtype=None, progress=None):
    for flag, value in (("--compute-dtype", compute_dtype), ("--save-dtype", save_dtype)):
        if value not in (None, "auto", "float32"):
            raise TrlxError(f"{flag} must be auto or float32, got {value!r}")
    keep_float32 = save_dtype == "float32"
    if keep_float32 and compute_dtype == "auto":
        raise TrlxError("--save-dtype float32 stores a float32 computation, but --compute-dtype auto computes in the "
                        "base checkpoint's dtype; remove --compute-dtype or set it to float32")
    in_float32 = keep_float32 or compute_dtype == "float32"
    try:
        target = validate_output(out, force, directory=True)
    except DatasetError as e:
        raise TrlxError(str(e)) from e
    if no_staging:
        _check_direct_inputs(target, base, adapter)
    # A GPU is a baseline requirement of trlx; there is no CPU path.
    if not torch.cuda.is_available():
        raise TrlxError("merge needs a CUDA device and none is available")
    with stage(progress, f"reading adapter configuration {adapter}"):
        task_type = adapter_check.task_type(adapter)
    kind = model.SEQUENCE_CLASSIFICATION if task_type == "SEQ_CLS" else model.CAUSAL
    # dtype "auto" keeps the base checkpoint's own dtype. A merge never lowers the
    # weights' precision below the checkpoint's; float32 is the only other choice.
    spec = ModelSpec(path=base, dtype="float32" if in_float32 else "auto", trust_remote_code=None,
                     attn_implementation=None)
    restore_dtype = None
    if in_float32 and not keep_float32:
        # The loaded model will report float32, so the dtype to return to is read from the checkpoint's config.
        stored = getattr(model.load_config(spec, progress=progress), "dtype", None)
        restore_dtype = getattr(torch, stored, None) if isinstance(stored, str) else stored
        if not isinstance(restore_dtype, torch.dtype):
            raise TrlxError(f"{base}: the model config does not state the checkpoint's dtype, so the float32 result "
                            "cannot be cast back to it; use --save-dtype float32 to keep the float32 result")
    base_model = model.load_model(spec, kind, device_map="auto", progress=progress)
    print(f"loaded {type(base_model).__name__} from {base}")

    try:
        with stage(progress, f"loading adapter {adapter}"):
            peft_model = PeftModel.from_pretrained(base_model, adapter)
    except torch.cuda.OutOfMemoryError as e:
        raise TrlxError(f"{adapter}: CUDA memory exhausted loading adapter; free GPU memory") from e
    except (OSError, ValueError) as e:
        raise TrlxError(f"{adapter}: cannot load adapter: {e}")

    with stage(progress, f"checking loaded adapter {adapter}"):
        result = adapter_check.check(adapter, peft_model)
    print(result.message())
    if not result.ok:
        raise TrlxError("adapter check failed; nothing written")

    try:
        with stage(progress, "merging adapter weights"):
            merged = peft_model.merge_and_unload()
        if restore_dtype is not None and restore_dtype != torch.float32:
            # The one rounding of this merge: the exact float32 sum to the checkpoint's dtype.
            with stage(progress, f"casting merged weights to {str(restore_dtype).removeprefix('torch.')}"):
                merged = merged.to(dtype=restore_dtype)
    except torch.cuda.OutOfMemoryError as e:
        raise TrlxError(f"{adapter}: CUDA memory exhausted merging adapter; free GPU memory") from e
    # In-place replacement is staged, so save_pretrained can still read input assets.
    processor = model.load_processor(spec, progress=progress)

    # Both artifacts share one publication boundary, so staging protects either failure.
    def save(destination):
        try:
            with stage(progress, f"saving merged model {out}"):
                merged.save_pretrained(destination)
            with stage(progress, f"saving processor {out}"):
                processor.save_pretrained(destination)
        except torch.cuda.OutOfMemoryError as e:
            raise DatasetError(f"{out}: CUDA memory exhausted saving merged model; free GPU memory") from e
        except ValueError as e:
            raise DatasetError(f"{out}: cannot serialize merged model or processor: {e}; "
                               "check the model and processor configuration") from e

    try:
        publish_output(out, save, force=force, no_staging=no_staging, directory=True, progress=progress)
    except DatasetError as e:
        raise TrlxError(str(e)) from e
    print(f"merged model written to {out}")
