"""Verify one of a run's exports and publish it as a standalone checkpoint.

  deepseek/venv/bin/python -m deepseek.qat.publish RUN_DIR (--step N | --latest) --out DIR [--force] [--skip-probe]

The run directory is one written by ``deepseek.qat.launch`` (``proxy_step
--run-dir``): ``config.yaml`` names the source checkpoint the run trained on,
``step-N`` is the export, ``step-N-replaced.txt`` the tensors it replaced, and
``step-N-logits-rank{r}.pt`` the probe logits recorded before it was written.
Three checks, in order, each stopping on failure so nothing is published from
an export that did not pass:

1. ``verify_export`` of the export against the source with the replaced list:
   exactly those tensors differ, and nothing else (header, file list, non-weight
   files).
2. The reload probe: ``deepseek.qat.proxy`` on the export (its own fixed-point,
   source-parity, and packed checks) with ``--expect-logits``, so the hooked
   logits on the fixed probe ids equal the saved ones bit for bit. A torchrun
   job on the recipe's ``ep_size`` ranks; ``--skip-probe`` records it as not run.
3. Publication: every file of the export tree into ``DIR``, staged in
   ``DIR.staging`` and renamed into place; shards hard-linked when the
   filesystem allows, non-weight files copied (an edit inside the publication
   never reaches the export or the source). An existing ``DIR`` needs
   ``--force``. No weights change; there is no merge.

``RUN_DIR/verify.json`` records the step, export, source, replaced count, each
check's result, the published path, and elapsed time. The terminal shows each
check as a phase with its result and a waiting notice during the probe; the
checks' full output and the probe's child output go to ``RUN_DIR/publish-log.txt``.
Exit nonzero on any failure.
"""

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import time

import yaml

from deepseek.qat import verify_export
from deepseek.qat.export import _link_or_copy
from deepseek.qat.launch import TORCHRUN, Console, failure_excerpt, run_child
from deepseek.qat.proxy import logits_path

PROBE_MODULE = "deepseek.qat.proxy"


class PublishError(Exception):
    """A publish precondition or check failure with operator context."""


# Resolve the export to publish and the files the checks need. The `latest`
# link names the newest export; an explicit step must exist as a directory.
def resolve(run_dir: str, step: int | None, latest: bool) -> dict:
    run_dir = os.path.abspath(run_dir)
    if not os.path.isdir(run_dir):
        raise PublishError(f"{run_dir} is not a run directory")
    if latest:
        link = os.path.join(run_dir, "latest")
        if not os.path.islink(link):
            raise PublishError(f"{run_dir} has no latest export")
        name = os.readlink(link)
        if not name.startswith("step-") or not name[5:].isdigit():
            raise PublishError(f"{link} points at {name!r}, not a step export")
        step = int(name[5:])
    export = os.path.join(run_dir, f"step-{step}")
    if not os.path.isdir(export) or os.path.islink(export):
        raise PublishError(f"{export} is not an export directory")
    config = os.path.join(run_dir, "config.yaml")
    replaced = os.path.join(run_dir, f"step-{step}-replaced.txt")
    for path in (config, replaced, os.path.join(export, "model.safetensors.index.json")):
        if not os.path.isfile(path):
            raise PublishError(f"missing {path}")
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    try:
        source = cfg["model"]["config"]["pretrained_model_name_or_path"]
        nproc = int(cfg["distributed"]["ep_size"])
    except (KeyError, TypeError) as e:
        raise PublishError(f"{config}: cannot read the source checkpoint path or ep_size: {e}") from None
    if not os.path.isfile(os.path.join(source, "model.safetensors.index.json")):
        raise PublishError(f"source checkpoint {source} (from {config}) has no index")
    with open(replaced, encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    return {"run_dir": run_dir, "step": step, "export": export, "config": config, "source": os.path.abspath(source),
            "replaced_file": replaced, "replaced": names, "logits_prefix": os.path.join(run_dir, f"step-{step}"), "nproc": nproc}


def probe_command(info: dict) -> list[str]:
    export = info["export"]
    return [TORCHRUN, "--nproc-per-node", str(info["nproc"]), "-m", PROBE_MODULE, "--config", info["config"], "--snapshot", export,
            "--set", f"model.config.pretrained_model_name_or_path={export}", "--set", f"model.config.name_or_path={export}",
            "--expect-logits", info["logits_prefix"]]


# Copy the export tree into `out` by staging: shards hard-linked (or copied
# across filesystems), everything else copied. Returns link/copy counts.
def publish_tree(export: str, out: str, force: bool) -> dict[str, int]:
    out = os.path.abspath(out)
    export = os.path.abspath(export)
    if os.path.commonpath([export, out]) in (export, out):
        raise PublishError(f"output {out} overlaps the export {export}")
    if os.path.lexists(out) and not force:
        raise PublishError(f"output {out} exists; pass --force to replace it")
    staging = out + ".staging"
    if os.path.lexists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)
    counts = {"linked": 0, "copied": 0, "files": 0}
    try:
        for entry in sorted(os.listdir(export)):
            src = os.path.join(export, entry)
            dst = os.path.join(staging, entry)
            if entry.endswith(".safetensors"):
                counts[_link_or_copy(src, dst)] += 1
            elif os.path.isdir(src):
                shutil.copytree(src, dst, symlinks=False)
                counts["files"] += sum(len(files) for _, _, files in os.walk(src))
            else:
                shutil.copyfile(src, dst)
                counts["files"] += 1
        if os.path.lexists(out):
            if os.path.isdir(out) and not os.path.islink(out):
                shutil.rmtree(out)
            else:
                os.remove(out)
        os.rename(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return counts


def main(argv=None, run_probe=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--step", type=int, default=None, help="export step to publish")
    which.add_argument("--latest", action="store_true", help="the newest export")
    parser.add_argument("--out", required=True, help="destination directory for the published checkpoint")
    parser.add_argument("--force", action="store_true", help="replace an existing destination")
    parser.add_argument("--skip-probe", action="store_true", help="do not run the reload probe (recorded as not run)")
    args = parser.parse_args(argv)
    if args.step is not None and args.step < 0:
        parser.error(f"--step must be nonnegative, got {args.step}")

    t0 = time.monotonic()
    console = Console()
    report: dict = {}
    log_path = os.path.join(os.path.abspath(args.run_dir), "publish-log.txt")
    try:
        info = resolve(args.run_dir, args.step, args.latest)
        report.update({k: info[k] for k in ("step", "export", "source", "config", "replaced_file")})
        report["replaced_count"] = len(info["replaced"])
        out = os.path.abspath(args.out)
        if os.path.lexists(out) and not args.force:
            raise PublishError(f"output {out} exists; pass --force to replace it")
        console.say(f"publishing step {info['step']} of {info['run_dir']} ({len(info['replaced'])} replaced tensors)", phase=True)

        # 1. The export differs from the source in exactly the replaced tensors.
        # verify_export prints every differing tensor; that listing goes to the log.
        console.say(f"verify_export against {info['source']}", phase=True)
        listing = io.StringIO()
        with contextlib.redirect_stdout(listing):
            code = verify_export.main([info["source"], info["export"], "--expect", *info["replaced"]])
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"# verify_export (exit {code})\n{listing.getvalue()}")
        report["verify_export_ok"] = code == 0
        if code != 0:
            raise PublishError(f"verify_export failed: the export does not differ from the source in exactly the replaced tensors; see {log_path}")
        console.say(f"verify_export ok: exactly the {len(info['replaced'])} replaced tensors differ")

        # 2. The export reloads and reproduces the probe logits bit for bit.
        cmd = probe_command(info)
        report["probe_command"] = cmd
        if args.skip_probe:
            report["probe_ok"] = None
            console.say("reload probe skipped")
        else:
            missing = [p for p in (logits_path(info["logits_prefix"], r) for r in range(info["nproc"])) if not os.path.isfile(p)]
            if missing:
                raise PublishError(f"probe logits missing: {missing[0]}" + (f" and {len(missing) - 1} more" if len(missing) > 1 else ""))
            console.say(f"reload probe on {info['nproc']} ranks: fixed-point, source-parity, packed checks and saved logits", phase=True)
            if run_probe is not None:
                code = run_probe(cmd)
            else:
                with open(log_path, "ab") as log:
                    log.write(f"# reload probe: {' '.join(cmd)}\n".encode())
                    code = run_child(cmd, dict(os.environ, TQDM_DISABLE="1"), log, console)
            report["probe_ok"] = code == 0
            if code != 0:
                raise PublishError(f"reload probe exited {code}; see {log_path}")
            console.say("reload probe ok: the export reproduces the saved logits bit for bit")

        # 3. Publish.
        console.say(f"publishing to {out}", phase=True)
        report["published"] = out
        report["copy"] = publish_tree(info["export"], out, args.force)
        report["ok"] = True
    except PublishError as e:
        report["ok"] = False
        report["error"] = str(e)
        console.say(f"publish FAILED: {e}")
        if "probe exited" in str(e):
            console.say(failure_excerpt(log_path))
    report["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    if os.path.isdir(args.run_dir):
        with open(os.path.join(os.path.abspath(args.run_dir), "verify.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
    if report["ok"]:
        c = report["copy"]
        console.say(f"published {report['published']} in {report['elapsed_seconds']} s "
                    f"({c['linked']} shards linked, {c['copied']} copied, {c['files']} other files); verify.json in {args.run_dir}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
