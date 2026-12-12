"""`trlx <method> [options]`: supervisor and worker sides of a training run.

Supervisor (no --_rank): select GPUs -> validate configuration -> inspect metadata
and scan source datasets (synthetic eval inspection is skipped) -> review and consent -> choose
strategy -> allocate or rewind -> write snapshot/assessment -> spawn workers.
The supervisor owns the directory through verification; workers never allocate it.
It never loads model weights. It does hold a CUDA context on the first selected
device, because transformers validates bf16 against a real device when the
config is instantiated.

Worker (--_rank r): load the config, the model, the datasets, and train.
Rank 0 owns metrics.jsonl, quality evidence, synthetic summaries, and the preflight report. The supervisor drains
raw output and typed feedback separately, recording both in log.txt.

Preflight runs in stages where its inputs exist: the config-only checks in
the supervisor before the run directory is made, the trainer checks on rank
0 before training, and the forward-pass check on every rank at train begin
(preflight.py). Verify runs once every worker has exited, as its own process
on all selected GPUs (launch.Job), so the trained checkpoint is loaded from
disk the way an operator would load it.

metrics.jsonl is the single metric source (SPEC 2.3). Live line mode presents
useful feedback; complete diagnostics remain in log.txt for the TUI and inspection.
"""

import collections
import contextlib
import copy
import json
import logging
import os
import pathlib
import shutil
import sys

from dataset.progress import Progress, stage
from dataset.io import DatasetError, write_many_text
from dataset import failures
from trlx import (
    TrlxError,
    assessment,
    cancellation,
    chat_encoding,
    completions,
    config as config_mod,
    data_load,
    data_profile,
    diagnostics,
    feedback,
    kto_data,
    launch,
    live_settings,
    metrics,
    model as model_mod,
    preflight,
    quality,
    ranges,
    reasoning,
    render_lines,
    review,
    run_dirs,
    show,
    synthetic_eval,
    toml_write,
    worker_control,
)

# Lines of log.txt shown after a worker failure in TUI mode, where the log was
# not mirrored while the display was up.
_FAILURE_TAIL_LINES = 30


# Entry point for the method subcommands. `args` is the argparse namespace.
# Returns the process exit code.
def run(args):
    if args._rank is not None:
        return _worker(args)
    return _supervise(args)


# Supervisor side.
def _supervise(args):
    progress = getattr(args, "progress", None)
    with stage(progress, "resolving training configuration"):
        document = config_mod.resolve(args.config, args.command, getattr(args, "overrides", None))
    source = config_mod.source_path(document, args.config)
    controls = config_mod.run_settings(document, source)
    args.tui = controls["tui"]
    args.no_verify = not controls["verify"]
    gpu_flag = None if controls["gpus"] == "all" else controls["gpus"]
    strategy_flag = None if controls["strategy"] == "auto" else controls["strategy"]
    with stage(progress, "inspecting selected GPUs"):
        gpus, count = launch.select_gpus(gpu_flag)
        physical = launch.physical_ids(gpus, count)
    # From here the supervisor sees only the selected devices: config.load
    # initializes CUDA, and the memory query in choose_strategy indexes them.
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(physical)
    if kto_data.requested(document):
        return _supervise_generated(args, document, source, physical, strategy_flag)
    with stage(progress, "validating trainer settings"):
        cfg = config_mod.from_document(document, args.command, path=source)
    config_mod.require_assessment(cfg, source)
    _check_discard_supported(args, cfg)
    truncated = []
    # The assessment projects batches per data-parallel worker. Only an explicit
    # strategy changes that count from one per GPU, so the flag is enough here.
    assessment_report = _assess(cfg, len(launch.worker_devices(strategy_flag, physical)),
                                truncated=truncated, progress=progress)
    # Metadata and full data scans inform consent; weights and run mutation still wait.
    # Workers consume the saved snapshot later and never repeat this prompt.
    if not review.confirm(cfg, progress=progress, assessment=assessment_report, truncated=truncated):
        if progress is not None:
            progress.finish("cancelled")
        return 0
    with stage(progress, "estimating model memory and selecting strategy"):
        strategy, why = launch.choose_strategy(strategy_flag, cfg, physical)
    # Config-only preflight (SPEC 2.6) before anything is written: a fatal
    # check must not leave a half-made run directory behind.
    preflight.check_config(cfg, source, strategy, progress=progress)
    startup = f"strategy: {strategy} ({why}); GPUs {','.join(physical)}"

    with stage(progress, "allocating run directory"):
        run_dir = _create_run_dir(cfg)
    # Retain exclusive ownership through verification; another supervisor must not
    # rewind files while this job's workers or verification are still using them.
    with stage(progress, f"acquiring run ownership: {run_dir}"), run_dirs.locked(run_dir):
        try:
            return _run_job(args, cfg, run_dir, physical, strategy, startup, assessment_report=assessment_report)
        except OSError as e:
            raise TrlxError(f"{e.filename or run_dir}: training supervisor I/O failed: {e}; "
                            "check available space and permissions") from e


# Generated KTO data (SPEC 2.12). The usual order is review, then run directory;
# here the rows do not exist until sampling and judging finish, and their files
# need the run directory. So: validate every setting against the planned file
# names, allocate, generate, then assess and review the real data before any
# weights load. Cancelling at the review keeps the directory and its data.
def _supervise_generated(args, document, source, physical, strategy_flag):
    from trlx import rewards

    progress = getattr(args, "progress", None)
    no_staging = getattr(args, "no_staging", False)
    plan = kto_data.plan(document, source)
    with stage(progress, "validating trainer settings"):
        planned = config_mod.from_document(
            kto_data.training_document(document, kto_data.TRAIN, kto_data.EVAL), args.command, path=source)
    config_mod.require_assessment(planned, source)
    _check_discard_supported(args, planned)
    # Config-only fatal checks run now as well as after the review: a setting that
    # would stop the job must not be discovered after hours of sampling and judging.
    preflight.check_config(planned, source, None, progress=progress)
    # Rules resolve and the prompts or saved samples load before allocation, so a bad
    # rule or file leaves no run directory.
    functions = kto_data.resolve_rules(planned.generation.rules, rewards.resolve, progress=progress)
    prompts, samples = kto_data.load_source(planned.generation, progress)
    # A fraction that empties one side of the split is refused before any request.
    kto_data.held_out(len(set(prompts)), plan.eval_fraction)
    # The fit rule reads the model, the adapter setting, and the GPUs. Generation changes
    # none of them, so a model that cannot fit is refused before any request is sent.
    with stage(progress, "estimating model memory and selecting strategy"):
        strategy, why = launch.choose_strategy(strategy_flag, planned, physical)
    with stage(progress, "allocating run directory"):
        # The run is labelled by its prompt or samples file, the only dataset the operator named.
        run_dir = run_dirs.allocate(planned.args.output_dir, planned.model.path,
                                    planned.generation.samples or planned.generation.prompts)
    with stage(progress, f"acquiring run ownership: {run_dir}"), run_dirs.locked(run_dir):
        try:
            seed = planned.args.data_seed if planned.args.data_seed is not None else planned.args.seed
            generation = planned.generation
            # --judge-pause: the prompt lives in review.py, which owns terminal dialogue.
            before_judge = None
            if generation.judge_pause:
                before_judge = lambda total, pending: review.confirm_judge(  # noqa: E731
                    generation, run_dir / kto_data.SAMPLES, total, pending, progress=progress)
            summary = kto_data.build(generation, plan, run_dir, seed, functions, prompts, samples=samples,
                                     no_staging=no_staging, progress=progress, before_judge=before_judge)
            # The operator quit at the judge pause: no labelled data exists, so there is
            # no resume command, and the prompt already named the samples file.
            if summary is None:
                if progress is not None:
                    progress.finish("cancelled")
                return 0
            # From here the data files exist, so every stop names the command that trains on them.
            resume = {"weights": None, "cancelled": False}
            try:
                code = _train_on_generated(args, document, source, physical, strategy, why, run_dir, summary,
                                           resume, progress)
            except KeyboardInterrupt:
                _print_resume(progress, _resume_notice(args, summary, resume["weights"]))
                raise
            except Exception as error:
                # A note is part of the failure report, which is printed after this function unwinds.
                error.add_note(_resume_notice(args, summary, resume["weights"]))
                raise
            if code:
                _print_resume(progress, _resume_notice(args, summary, resume["weights"]))
            elif not resume["cancelled"]:
                # A completed run points at the file; a cancelled review already printed the command.
                _print_resume(progress, _resume_pointer(run_dir / kto_data.RESUME))
            return code
        except OSError as e:
            raise TrlxError(f"{e.filename or run_dir}: training supervisor I/O failed: {e}; "
                            "check available space and permissions") from e


# The part of a generated-data run that follows publication of its data files:
# assessment, review, and training. `resume["weights"]` receives the class weights
# as soon as they are derived (None while unknown or when the operator set them),
# so the caller can name them in the resume command after any stop, and
# `resume["cancelled"]` becomes True when the operator quits at the review.
def _train_on_generated(args, document, source, physical, strategy, why, run_dir, summary, resume, progress):
    final = kto_data.training_document(document, summary.train_path, summary.eval_path)
    weights = kto_data.apply_weights(final, summary)
    resume["weights"] = weights
    # The resume command is complete once the weights are known. It is kept in the run
    # directory because the review scrolls away during training, and a run that succeeds
    # can still need the command to train again with other settings.
    resume_path = _write_resume(args, summary, weights)
    # As _create_run_dir: the snapshot's output_dir is the run, not the operator's parent.
    final["output_dir"] = str(run_dir)
    cfg = config_mod.from_document(final, args.command, path=source)
    truncated = []
    assessment_report = _assess(cfg, len(physical), truncated=truncated, progress=progress)
    # The weights must balance the rows that train. Preparation can remove rows
    # (--exclude-truncated-rows, a prompt at or over max_length), so when the
    # assessment's retained label counts differ from the file's, derive again
    # from them and assess once more: the report then describes the weights used.
    # Operator weights, an empty class, or scan errors leave the first weights.
    profile = assessment_report["profile"]["train"]
    retained = profile.get("label_counts")
    file_counts = {label: summary.train[label] for label in ("desirable", "undesirable")}
    if weights is not None and retained and not profile.get("errors") and all(retained.values()) \
            and retained != file_counts:
        weights = kto_data.derive_weights(retained["desirable"], retained["undesirable"])
        final["desirable_weight"], final["undesirable_weight"] = weights
        resume["weights"] = weights
        resume_path = _write_resume(args, summary, weights)
        cfg = config_mod.from_document(final, args.command, path=source)
        truncated = []
        assessment_report = _assess(cfg, len(physical), truncated=truncated, progress=progress)
    else:
        retained = None
    if not review.confirm(cfg, progress=progress, assessment=assessment_report, truncated=truncated,
                          preface=kto_data.render_summary(summary, weights, retained),
                          notice=f"\n{_resume_pointer(resume_path)}\n"):
        _print_resume(progress, _resume_notice(args, summary, resume["weights"]))
        resume["cancelled"] = True
        if progress is not None:
            progress.finish("cancelled")
        return 0
    preflight.check_config(cfg, source, strategy, progress=progress)
    startup = f"strategy: {strategy} ({why}); GPUs {','.join(physical)}"
    return _run_job(args, cfg, run_dir, physical, strategy, startup, assessment_report=assessment_report)


# The command that trains on a stopped run's generated files (SPEC 2.12): the
# original command line with its generation options replaced by the two files.
# Every other option is repeated as given, including one that caused the stop;
# the operator corrects it. Derived weights are named because a run on named
# files does not derive them; operator-set weights are already in the options
# or the config. Shell-quoted, so the line can be pasted.
def _resume_command(args, summary, weights):
    import shlex

    from trlx import options

    command = ["trlx", args.command, "--dataset-train", str(summary.train_path),
               "--dataset-eval", str(summary.eval_path)]
    if weights is not None:
        command += ["--desirable-weight", repr(weights[0]), "--undesirable-weight", repr(weights[1])]
    # argv[0] is the method name, already in `command`.
    command += options.without_generation_options(args.argv[1:], args.command)
    return shlex.join(command)


# What a stopped run prints: where the data is and the command itself.
def _resume_notice(args, summary, weights):
    return f"generated data kept in {summary.directory}; resume with:\n{_resume_command(args, summary, weights)}"


# Publishes the resume command as RESUME in the run directory, one line, and returns its path.
def _write_resume(args, summary, weights):
    path = summary.directory / kto_data.RESUME
    run_dirs.write_atomic(path, _resume_command(args, summary, weights) + "\n",
                          no_staging=getattr(args, "no_staging", False))
    return path


# The line that points the operator at the saved resume command.
def _resume_pointer(path):
    return f"The command that trains on this generated data again is saved in {path}"


# Prints the resume command as the last output of a run that ends without a failure report.
def _print_resume(progress, text):
    # The reporter must not write while this message is printed (as review.confirm).
    with progress.suspended() if progress is not None else contextlib.nullcontext():
        print(text, file=sys.stderr, flush=True)


# The discard hook skips an update by clearing parameter gradients. DeepSpeed
# keeps gradients inside its engine and steps from there, so under DeepSpeed a
# "discarded" update would still be applied. Refuse before anything loads.
def _check_discard_supported(args, cfg):
    if getattr(args, "discard_grad_norm_above", None) is not None and getattr(cfg.args, "deepspeed", None):
        raise TrlxError("--discard-grad-norm-above cannot be used with deepspeed: DeepSpeed applies updates from "
                        "its own gradient copies, so discarded updates would still change the weights; remove "
                        "--discard-grad-norm-above or the deepspeed setting")


# Text-config facts are explicit metadata, not inferred capabilities or estimates of learning quality.
def _assessment_metadata(model_config):
    text = model_config.get_text_config()
    names = ("model_type", "vocab_size", "max_position_embeddings", "rope_scaling")
    return {name: getattr(text, name, None) for name in names}


# Profile source rows before confirmation; synthetic evaluation inspection is deferred.
# `truncated`, when given, receives the review prompt's display entries for rows
# that will lose tokens; they are not part of the returned report.
def _assess(cfg, gpu_count, *, truncated=None, progress=None):
    if cfg.dataset.synthetic_dataset_eval and cfg.args.resume_from_checkpoint:
        synthetic_eval.require_saved(pathlib.Path(cfg.args.resume_from_checkpoint).resolve().parent)
    metadata = _assessment_metadata(model_mod.load_config(cfg.model, progress=progress))
    processor = model_mod.assessment_processor(cfg, progress=progress)
    train_set, eval_set = data_load.load(cfg.dataset, cfg.method.dataset_format, progress=progress,
                                        text_field=getattr(cfg.args, "dataset_text_field", None),
                                        seed=cfg.args.data_seed if cfg.args.data_seed is not None else cfg.args.seed)
    train_set, eval_set, unlabelled = _exclude_unlabelled(cfg, train_set, eval_set, progress=progress)
    if cfg.dataset.synthetic_dataset_eval:
        with stage(progress, "validating CPT source rows", visible=True) as activity:
            synthetic_eval.validate_source(train_set)
            activity.note("synthetic evaluation: startup eval-data inspection skipped; summaries belong to this run")
    primary_rows = train_set.num_rows
    train_set = _mix_replay(cfg, train_set, progress=progress)
    train_set, eval_set = reasoning.prepare(cfg, processor, train_set, eval_set, progress=progress)
    train_set, eval_set, excluded = _exclude_truncated(cfg, train_set, eval_set, primary_rows, progress=progress)
    if excluded is not None:
        # Primary rows are the prefix of the mixed set; keep the count on the retained rows.
        primary_rows -= sum(index < primary_rows for index in excluded["train"]["rows"])
    profile = data_profile.scan(cfg, processor, train_set, eval_set, primary_rows=primary_rows,
                                inspect=truncated, progress=progress)
    teacher_metadata = None
    teacher_findings = []
    if cfg.teacher is not None:
        teacher_metadata = _assessment_metadata(model_mod.load_config(cfg.teacher, progress=progress))
        teacher_processor = model_mod.load_processor(cfg.teacher, progress=progress)
        student = getattr(processor, "tokenizer", processor).get_vocab()
        teacher = getattr(teacher_processor, "tokenizer", teacher_processor).get_vocab()
        mismatches = [{"token": token, "student_id": student.get(token), "teacher_id": teacher.get(token)}
                      for token in sorted(student.keys() | teacher.keys()) if student.get(token) != teacher.get(token)]
        if mismatches:
            teacher_findings.append({"code": "distillation_token_ids", "severity": "warning", "basis": "measured",
                                     "summary": "Teacher and student token-to-ID mappings differ.",
                                     "evidence": {"mismatches": mismatches},
                                     "recommendation": "Use compatible token-ID meanings for token-level distillation; equal vocabulary sizes are insufficient."})
    findings = assessment.static_findings(cfg, profile, gpu_count, model_metadata=metadata,
                                         teacher_metadata=teacher_metadata) + teacher_findings
    # Indices are positions in the prepared split before exclusion; the profile and
    # every finding describe the retained rows only.
    report = {"version": 1, "method": cfg.method.name, "profile": profile, "excluded_truncated_rows": excluded,
              # Positions in the loaded split, before any other preparation; None when no row lacked a label.
              "excluded_unlabelled_rows": unlabelled,
              "model": metadata, "teacher": teacher_metadata, "findings": findings, "quality": None}
    if cfg.assessment.quality_checks:
        independent = quality.load_data(cfg.assessment, progress=progress)
        report["quality"] = {"preset": cfg.assessment.quality_preset, "rows": independent.num_rows,
                             "fingerprint": data_profile.fingerprint(independent),
                             "overlap": data_profile.compare_sources(train_set, independent, cfg.method.name,
                                                                       train_exclude_columns=("replay",) if _replay_kl_on(cfg) else ())}
        inputs = quality.inspect_inputs(cfg.assessment, processor, independent, metadata, progress=progress)
        findings.extend(inputs.pop("findings"))
        report["quality"].update(inputs)
        overlap = report["quality"]["overlap"]
        if overlap["identical_examples"] or overlap["prompts"]:
            findings.append({"code": "quality_overlap", "severity": "warning", "basis": "measured",
                             "summary": "Independent evaluation data overlaps the training inputs.",
                             "evidence": overlap,
                             "recommendation": "Use held-out task examples; exact prompt overlap and identical examples are reported separately."})
    return report


# Startup feedback reaches the terminal until the supervisor starts its display.
# The inner reporter stops before log_file closes; child processes own their reporters.
@contextlib.contextmanager
def _job_feedback(args, collector):
    parent = getattr(args, "progress", None)
    if parent is None:
        yield None
        return

    startup = parent.events if isinstance(parent.events, feedback.Startup) else None
    if startup is not None:
        startup.attach(collector)
    try:
        with parent.suspended(), Progress(f"trlx {args.command} supervisor",
                events=lambda event: collector.accept("supervisor", event)) as progress:
            yield progress
    finally:
        if startup is not None:
            startup.detach()


# The directory is owned and config preflight has passed before history is changed.
def _run_job(args, cfg, run_dir, physical, strategy, startup, *, assessment_report=None):
    log_path = run_dir / show.LOG_FILENAME
    with open(log_path, "ab") as log_file, \
            feedback.Collector(log_file, log_path, display=not args.tui) as collector, \
            _job_feedback(args, collector) as progress:
        retained = 0
        startup = f"run directory: {run_dir}\n{startup}"
        if cfg.args.resume_from_checkpoint:
            with stage(progress, "validating and rewinding checkpoint resume"):
                resume = run_dirs.inspect_checkpoint(cfg.args.resume_from_checkpoint)
                retained, marker = run_dirs.rewind(resume, no_staging=getattr(args, "no_staging", False))
            startup = f"{marker}\n{startup}"
        with stage(progress, "writing resolved configuration snapshot"):
            snapshot = _write_snapshot(cfg, run_dir, physical, strategy,
                                       no_staging=getattr(args, "no_staging", False))
        if assessment_report is not None:
            # Publication follows confirmation and resume rewind; workers see exactly the reviewed evidence.
            run_dirs.write_atomic(run_dir / show.ASSESSMENT_FILENAME,
                                  json.dumps(assessment_report, ensure_ascii=False, indent=1) + "\n",
                                  no_staging=getattr(args, "no_staging", False))
        # The supervisor owns the snapshot: a setting changed in the running job
        # (SPEC 2.13) is written to it when rank zero reports the change as applied.
        collector.setting_change = lambda settings: live_settings.record(snapshot, settings)
        try:
            log_file.write((startup + "\n").encode("utf-8"))
            log_file.flush()
        except OSError as e:
            raise TrlxError(f"{log_path}: cannot write startup log: {e}; check available space and permissions") from e
        display_failed = False

        # The log remains authoritative after presentation stops. A failure to
        # record this notice is a supervisor error, not another display error.
        def on_display_error(error):
            nonlocal display_failed
            display_failed = True
            collector.disable_display()
            with collector.lock:
                _report_display_error(error, log_file, log_path)

        parent_progress = getattr(args, "progress", None)
        if parent_progress is not None and parent_progress.error is not None:
            on_display_error(parent_progress.error)
        try:
            if sys.stderr is not None:
                print(startup, file=sys.stderr, flush=True)
        except Exception as error:
            on_display_error(error)
        with stage(progress, "starting training workers", total=len(launch.worker_devices(strategy, physical)),
                   unit="workers") as activity:
            workers = launch.spawn(args.command, str(snapshot), strategy, physical, collector,
                                   force=getattr(args, "force", False), no_staging=getattr(args, "no_staging", False),
                                   discard_grad_norm_above=getattr(args, "discard_grad_norm_above", None))
            activity.update(len(workers))
        start_verify = None
        if not args.no_verify:
            # Called by the Job once the workers are done: the checkpoint to
            # verify exists only then.
            def start_verify():
                with stage(progress, "starting post-training verification", visible=True):
                    checkpoint = _final_checkpoint(run_dir)
                    return launch.spawn_verify(checkpoint, cfg.model.path, physical, collector,
                                               force=getattr(args, "force", False),
                                               no_staging=getattr(args, "no_staging", False))

        job = launch.Job(workers, start_verify, progress=progress, feedback=collector)
        try:
            with stage(progress, "supervising training workers and verification"):
                if display_failed:
                    failure = job.wait(lambda: None)
                elif args.tui:
                    failure = _supervise_tui(run_dir, job, on_display_error)
                else:
                    failure = _supervise_lines(run_dir, ranges.line_table(cfg.method.name, cfg.ranges),
                                               ranges.headline_keys(cfg.method.name),
                                               log_path, job, on_display_error, printed=retained,
                                               hide_offline_trust_notice=getattr(args, "hide_offline_trust_notice", False))
            if failure is not None:
                label, code = failure
                # Final diagnostics are display work too: a broken stream or
                # unreadable report must not replace the job's exit status.
                try:
                    if sys.stderr is not None:
                        print(f"{label} exited with code {code}; see {log_path}", file=sys.stderr, flush=True)
                    if args.tui and not display_failed:
                        state = show.load(run_dir, cfg.args.run_name, cfg.ranges, _FAILURE_TAIL_LINES)
                        for line in state.log_tail:
                            print(line, file=sys.stderr, flush=True)
                except Exception as error:
                    on_display_error(error)
        except BaseException as error:
            # Cancellation and supervisor failures still own process cleanup.
            # Display exceptions have already been handled at their boundary.
            try:
                failures = job.terminate(terminal=True, cancelled=isinstance(error, KeyboardInterrupt))
                if failures:
                    error.add_note("; ".join(failures))
            except Exception as cleanup_error:
                error.add_note(f"shutdown also failed: {cleanup_error}")
            raise
        if progress is not None:
            progress.finish("completed" if failure is None else f"failed: {failure[0]} exited with code {failure[1]}")
    return 0 if failure is None else failure[1]


# Records loss of presentation before disabling unusable standard streams.
# Log I/O failures propagate: supervision requires the authoritative run log.
def _report_display_error(error, log_file, log_path):
    message = (
        f"display stopped: {type(error).__name__}: {error}; "
        f"training and verification remain supervised; see {log_path}"
    )
    try:
        log_file.write((message + "\n").encode("utf-8"))
        log_file.flush()
    except OSError as exc:
        raise TrlxError(f"{log_path}: cannot record display failure: {exc}") from exc

    # Python flushes standard streams at shutdown; a retained broken pipe
    # would replace even a successful job exit with status 120. None disables
    # that stream without closing a descriptor owned by the caller.
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None:
            try:
                stream.flush()
            except Exception:
                setattr(sys, name, None)
    if sys.stderr is not None:
        try:
            print(message, file=sys.stderr, flush=True)
        except Exception:
            sys.stderr = None


# Line mode: render failures disable only this callback. Job.wait and its
# process polling stay outside the presentation exception boundary. The collector
# supplies only current output; retained metrics still supply resume change columns.
# `hide_offline_trust_notice` is the per-run display choice handed to the View (SPEC 1.2).
def _supervise_lines(run_dir, range_table, headline, log_path, job, on_display_error, printed=0,
                     hide_offline_trust_notice=False):
    metrics_path = run_dir / metrics.FILENAME
    active = True
    primed = False

    # Metric output remains stdout; diagnostic interruptions restore the next header.
    def metric_line(text):
        print(text, flush=True)

    stream = render_lines.Stream(range_table, metric_line, headline, width=shutil.get_terminal_size().columns)

    # One renderer owns both streams, so messages cannot bisect a metric row.
    def message(text):
        stream.interrupt()
        if sys.stderr is None:
            raise BrokenPipeError("training stderr is unavailable")
        print(text, file=sys.stderr, flush=True)

    view = feedback.View(message, hide_offline_trust_notice=hide_offline_trust_notice)

    # Once a read or render fails, do not retry it on subsequent job polls.
    def tick():
        nonlocal printed, active, primed
        if not active:
            return
        try:
            for event in job.feedback.take():
                view.consume(event)
            if metrics_path.exists():
                records = metrics.read(metrics_path)
                if not primed:
                    # Retained evaluation measurements remain visible on resume,
                    # but earlier metric rows must not be printed a second time.
                    for record in records[:printed]:
                        stream.observe(record)
                    primed = True
                rows = ranges.evaluate(records, range_table)
                stream.width = shutil.get_terminal_size().columns
                for record, row in zip(records[printed:], rows[printed:]):
                    stream.record(record, row)
                    view.last_feedback = view.clock()
                printed = len(rows)
            view.waiting()
        except Exception as error:
            active = False
            job.feedback.disable_display()
            on_display_error(error)

    failure = job.wait(tick)
    if active:
        try:
            view.warning_summary()
            message(f"run artifacts: {run_dir}; diagnostics: {log_path}")
        except Exception as error:
            on_display_error(error)
    return failure


# TUI mode: the same display as `trlx show --tui`, polling the run directory.
# Process failure is checked on every poll and surfaces as an exception from
# `load`, which ends the display with the terminal restored. On a normal
# finish the display stays until quit; if the user quits early the job keeps
# going and the supervisor waits for it. Display errors also end only the
# display; process-polling errors retain their supervisor semantics.
def _supervise_tui(run_dir, job, on_display_error):
    failure = None
    poll_error = None
    last_log = None

    # Polling is embedded in the TUI callback. Remember its error separately
    # so the outer curses error boundary cannot classify it as presentation.
    def load(log_lines):
        nonlocal failure, poll_error, last_log
        try:
            failure = job.poll()
        except Exception as error:
            poll_error = error
            raise
        if failure is not None:
            raise TrlxError(f"{failure[0]} exited with code {failure[1]}")
        state = show.load(run_dir, name, range_table, log_lines)
        if state.log_tail != last_log and job.progress is not None:
            job.progress.output_seen()
        last_log = state.log_tail
        return state

    try:
        from trlx import render_tui

        name, range_table, _ = show.load_config(run_dir)
        render_tui.run(load)
    except Exception as error:
        if poll_error is not None:
            raise poll_error
        if failure is not None:
            return failure
        on_display_error(error)
    else:
        if not job.done():
            try:
                print(f"display closed; the job continues, follow with: trlx show {run_dir}", file=sys.stderr, flush=True)
            except Exception as error:
                on_display_error(error)
    return job.wait(lambda: None)


# Verify the latest saved checkpoint by step number, after training has exited.
# Preflight refuses save_strategy = "no" so a run must leave an artifact.
def _final_checkpoint(run_dir):
    steps = []
    for entry in run_dir.iterdir():
        m = show.CHECKPOINT_DIR.match(entry.name)
        if m and entry.is_dir():
            steps.append((int(m.group(1)), entry))
    if not steps:
        raise TrlxError(f"{run_dir}: training finished but wrote no checkpoint; nothing to verify")
    return max(steps)[1]


# Worker side. Everything printed here lands in log.txt.
def _worker(args):
    events = args.progress.events
    with worker_control.Control(events) as control:
        args.worker_control = control
        return _train_worker(args)


# Load and train inside the process-group lifetime owned by _worker.
def _train_worker(args):
    import torch

    rank = args._rank
    progress = getattr(args, "progress", None)
    fsdp = "full_shard" if args._strategy == "fsdp" else None
    with stage(progress, "loading resolved worker configuration"):
        cfg = config_mod.load(args.config, args.command, fsdp=fsdp,
                              overrides=getattr(args, "overrides", None), resolved=True)
    args.worker_control.ready()
    settings = config_mod.require_assessment(cfg, args.config)
    run_dir = pathlib.Path(cfg.args.output_dir)
    _attach_logging(progress)
    feedback.configure_worker_progress(rank)

    # model-parallel: this one worker sees every selected GPU and loads with the
    # even placement the supervisor already checked (model.even_device_map). The
    # Trainer detects the placement and neither moves the model nor wraps it for
    # data parallelism.
    model_parallel = args._strategy == config_mod.MODEL_PARALLEL
    device_map = None
    if model_parallel:
        with stage(progress, "computing model placement"):
            device_map, _ = model_mod.even_device_map(cfg.model, cfg.method.model_kind, torch.cuda.device_count())
    model = model_mod.load_model(cfg.model, cfg.method.model_kind, device_map=device_map, progress=progress)
    if model_parallel:
        _check_placement(model, cfg.model.path)
    processor = model_mod.load_processor(cfg.model, progress=progress)
    train_set, eval_set = data_load.load(cfg.dataset, cfg.method.dataset_format, progress=progress,
                                        text_field=getattr(cfg.args, "dataset_text_field", None),
                                        seed=cfg.args.data_seed if cfg.args.data_seed is not None else cfg.args.seed)
    train_set, eval_set, _ = _exclude_unlabelled(cfg, train_set, eval_set, progress=progress)
    synthetic_callback = None
    if cfg.dataset.synthetic_dataset_eval:
        synthetic_eval.validate_source(train_set)
    primary = train_set
    train_set = _mix_replay(cfg, train_set, progress=progress)
    train_set, eval_set = reasoning.prepare(cfg, processor, train_set, eval_set, progress=progress)
    train_set, eval_set, excluded = _exclude_truncated(cfg, train_set, eval_set, primary.num_rows, progress=progress)
    # Synthetic evaluation follows exclusion: summaries are generated only for
    # primary rows that train, and saved summaries are never themselves filtered.
    if cfg.dataset.synthetic_dataset_eval:
        if cfg.args.resume_from_checkpoint:
            eval_set = synthetic_eval.load_saved(run_dir, progress=progress)
        else:
            if excluded is not None:
                # Primary rows are the prefix of the mixed set, so their indices are unchanged by mixing.
                dropped = set(excluded["train"]["rows"])
                primary = primary.select([index for index in range(primary.num_rows) if index not in dropped])
            synthetic_callback = synthetic_eval.callback_class()(
                primary, run_dir, template=cfg.prompts["synthetic_eval_summary"],
                no_staging=getattr(args, "no_staging", False), progress=progress,
            )
    if rank == 0:
        evaluation = ("synthetic evaluation rows pending generation" if synthetic_callback is not None
                      else f"{eval_set.num_rows if eval_set is not None else 0} evaluation rows")
        print(f"dataset: {train_set.num_rows} training rows; "
              f"{evaluation}", flush=True)

    # Preflight (SPEC 2.6): rank 0 holds the report; every rank carries the
    # callback because the forward-pass check is a collective under FSDP.
    # Other ranks' reports are discarded.
    report = preflight.Report()
    # The save interval follows a changed evaluation interval when it was derived
    # from it (config.from_document) and not given by the operator.
    save_follows_eval = ("save_steps" not in cfg.document and cfg.args.save_strategy == "steps"
                         and cfg.args.eval_strategy == "steps")
    callbacks = [worker_control.callback_class()(args.worker_control), cancellation.callback_class()(),
                 live_settings.callback_class()(run_dir, rank, progress.events if progress is not None else None,
                                                save_follows_eval),
                 preflight.callback_class()(cfg, processor, train_set, report, run_dir, rank,
                                            no_staging=getattr(args, "no_staging", False), progress=progress)]
    if synthetic_callback is not None:
        callbacks.append(synthetic_callback)
    writer = metrics.callback_class()(run_dir, settings, cfg.method.name, cfg.ranges,
                                      events=progress.events if progress is not None else None) if rank == 0 else None
    quality_callback = None
    if settings.quality_checks:
        quality_callback = quality.callback_class()(settings, run_dir, writer, rank,
                                                    no_staging=getattr(args, "no_staging", False), progress=progress)
        callbacks.append(quality_callback)
    completions_callback = None
    if rank == 0 and getattr(cfg.args, "log_completions", False):
        # trlx renders generation samples itself, in place of TRL's table (completions.py).
        completions_callback = completions.callback_class()(
            progress.events if progress is not None else None, cfg.args.num_completions_to_print)
        callbacks.append(completions_callback)
    if rank == 0:
        # Completion quality must publish before this callback closes the sole metrics writer.
        callbacks.append(writer)
    trainer = build_trainer(cfg, model, processor, train_set, eval_set, callbacks, progress=progress,
                            discard_grad_norm_above=getattr(args, "discard_grad_norm_above", None))
    # Constructor-internal rank ordering must finish before any worker can leave.
    cancellation.checkpoint("trainer preparation end")
    if cfg.model.cpu_params and rank == 0:
        # The Trainer has moved the model by now, so this measures the real placement.
        _report_cpu_params(trainer.model)
    if writer is not None:
        writer.bind(trainer)
    if completions_callback is not None:
        completions_callback.bind(trainer)
    if synthetic_callback is not None:
        synthetic_callback.bind(trainer)
    if quality_callback is not None:
        quality_callback.bind(trainer)
    if rank == 0:
        # Flushed even when a check is fatal: the lines already noted (the
        # LoRA breakdown, say) are the context for the failure.
        try:
            preview = show._read_json(run_dir / show.ASSESSMENT_FILENAME)
            preflight.check_trainer(cfg, trainer, train_set, report, progress=progress,
                                    profile=preview["profile"] if preview is not None else None)
        finally:
            report.flush()
        report.write(run_dir, no_staging=getattr(args, "no_staging", False), progress=progress)
    # Rank-zero inspection is complete; every worker reaches this before train().
    cancellation.checkpoint("preflight inspection end")
    try:
        with stage(progress, "trainer running", unit="steps", visible=True) as activity:
            activity_callback = metrics.activity_callback_class()(activity)
            trainer.add_callback(activity_callback)
            try:
                trainer.train(resume_from_checkpoint=cfg.args.resume_from_checkpoint)
            finally:
                activity_callback.close(sys.exc_info())
    except torch.cuda.OutOfMemoryError as e:
        raise TrlxError("CUDA memory exhausted during the training run") from e
    except OSError as e:
        raise TrlxError(f"{e.filename or run_dir}: training I/O failed: {e}; "
                        "check available space and permissions") from e
    return 0


# Placement under [model].cpu_params (SPEC 2.5), measured after the Trainer placed
# the model: weight bytes per device. The held tensors are not registered parameters
# (model.keep_unplaced_on_cpu), so they are counted from the model's own record.
def _report_cpu_params(model):
    import itertools

    sizes = collections.Counter()
    for tensor in itertools.chain(model.parameters(), model.buffers(), model_mod.cpu_params(model).values()):
        sizes[str(tensor.device)] += tensor.numel() * tensor.element_size()
    print("placement: " + "; ".join(f"{'CPU memory' if device == 'cpu' else device}: {size / 2**30:.2f} GiB of weights"
                                    for device, size in sorted(sizes.items())), flush=True)


# Placement of a loaded model-parallel model (SPEC 2.5), measured from the
# parameters and buffers themselves rather than from the requested map. Any
# tensor outside a GPU (CPU, or the meta device of disk offload) would train
# through silent offload, so it is fatal. Device indices are positions in the
# selected GPU set. Reports the weight bytes on each GPU.
def _check_placement(model, path):
    import itertools

    sizes = collections.Counter()
    for tensor in itertools.chain(model.parameters(), model.buffers()):
        sizes[tensor.device] += tensor.numel() * tensor.element_size()
    outside = {str(device): size for device, size in sizes.items() if device.type != "cuda"}
    if outside:
        shown = ", ".join(f"{device} {size / 2**30:.2f} GiB" for device, size in sorted(outside.items()))
        raise TrlxError(f"[model].path '{path}': --strategy {config_mod.MODEL_PARALLEL} left weights outside "
                        f"the selected GPUs ({shown}); select more GPUs with --gpus or free GPU memory",
                        context={"model": path, "bytes_outside_gpus": outside})
    print("placement: " + "; ".join(f"selected GPU {device.index}: {sizes[device] / 2**30:.2f} GiB of weights"
                                    for device in sorted(sizes, key=lambda device: device.index)), flush=True)


# `trlx check <method> [--config <path>]`: preflight alone (SPEC 2.6).
# One process on the first selected GPU, loading and building the trainer as a
# single-GPU worker does, so the checks see what training would see; the
# Trainer places the model. Not device_map="auto": accelerate's dispatch
# hooks replace `forward` with a partial, which TRL's SFTTrainer cannot
# patch for its default loss_type "chunked_nll" (a model-parallel run lifts
# the root hook for that patch, weighted_loss.placed_chunked_loss). A model too large for one GPU is refused with a message; its
# preflight runs inside the training run under the chosen strategy. No
# strategy is chosen here, so the resume check compares sharding only in a
# run. Nothing is written; the run directory belongs to a training run.
def check(args):
    import torch

    progress = getattr(args, "progress", None)
    with stage(progress, "resolving check configuration"):
        document = config_mod.resolve(args.config, args.method, getattr(args, "overrides", None))
    source = config_mod.source_path(document, args.config)
    controls = config_mod.run_settings(document, source)
    gpu_flag = None if controls["gpus"] == "all" else controls["gpus"]
    with stage(progress, "inspecting selected GPU"):
        gpus, count = launch.select_gpus(gpu_flag)
        physical = launch.physical_ids(gpus[:1], count)
    os.environ["CUDA_VISIBLE_DEVICES"] = physical[0]
    if kto_data.requested(document):
        # check generates nothing (SPEC 2.12): every setting and prompt file is validated
        # against the planned file names, and the data-dependent checks have no data to read.
        plan = kto_data.plan(document, source)
        with stage(progress, "validating trainer settings"):
            planned = config_mod.from_document(
                kto_data.training_document(document, kto_data.TRAIN, kto_data.EVAL), args.method, path=source)
        config_mod.require_assessment(planned, source)
        preflight.check_config(planned, source, None, progress=progress)
        # As the run does before sampling: an unknown rule, bad rule arguments, a bad
        # prompt file, or a fraction that empties one side of the split fail here.
        from trlx import rewards
        kto_data.resolve_rules(planned.generation.rules, rewards.resolve, progress=progress)
        prompts, _ = kto_data.load_source(planned.generation, progress)
        kto_data.held_out(len(set(prompts)), plan.eval_fraction)
        print("preflight: config checks passed; generated data is built by trlx "
              f"{args.method}, so the assessment and model checks were not run", file=sys.stderr)
        return 0
    with stage(progress, "validating trainer settings"):
        cfg = config_mod.from_document(document, args.method, path=source)
    config_mod.require_assessment(cfg, source)
    assessment_report = _assess(cfg, 1, progress=progress)
    print(review.render_assessment(assessment_report, cfg, will_publish=False), flush=True)
    print(f"check: one process on GPU {physical[0]}", file=sys.stderr)
    preflight.check_config(cfg, source, None, progress=progress)
    print("preflight: config checks passed", file=sys.stderr)
    _attach_logging()

    model = model_mod.load_model(cfg.model, cfg.method.model_kind, progress=progress)
    processor = model_mod.load_processor(cfg.model, progress=progress)
    train_set, eval_set = data_load.load(cfg.dataset, cfg.method.dataset_format, progress=progress,
                                        text_field=getattr(cfg.args, "dataset_text_field", None),
                                        seed=cfg.args.data_seed if cfg.args.data_seed is not None else cfg.args.seed)
    train_set, eval_set, _ = _exclude_unlabelled(cfg, train_set, eval_set, progress=progress)
    primary_rows = train_set.num_rows
    train_set = _mix_replay(cfg, train_set, progress=progress)
    train_set, eval_set = reasoning.prepare(cfg, processor, train_set, eval_set, progress=progress)
    train_set, eval_set, _ = _exclude_truncated(cfg, train_set, eval_set, primary_rows, progress=progress)
    report = preflight.Report()
    # The Trainer creates output_dir on construction. check writes nothing,
    # so a directory that did not exist before is removed if still empty.
    run_dir = pathlib.Path(cfg.args.output_dir)
    existed = run_dir.exists()
    try:
        trainer = build_trainer(cfg, model, processor, train_set, eval_set, [], progress=progress)
        preflight.check_trainer(cfg, trainer, train_set, report, progress=progress, profile=assessment_report["profile"])
        preflight.check_offpolicy(cfg, trainer.model, processor, train_set, report, progress=progress)
    except torch.cuda.OutOfMemoryError as error:
        diagnostics.capture_resources(error)
        raise TrlxError(
            f"CUDA memory exhausted during standalone preflight for '{cfg.model.path}' on GPU {physical[0]}",
            context={"model": cfg.model.path, "physical_gpu": physical[0]},
        ) from error
    finally:
        report.flush()
        if not existed and run_dir.is_dir() and not any(run_dir.iterdir()):
            run_dir.rmdir()
    print(f"preflight: passed with {len(report.warnings)} warning(s)", file=sys.stderr)
    return 0


# The method's trainer over loaded objects, as every worker and `check`
# build it. Metrics remain in metrics.jsonl; operational feedback goes to the log.
# `discard_grad_norm_above` is the CLI-only spike threshold (None: disabled); see
# diagnostics.trainer_class for how a discarded update is skipped.
def build_trainer(cfg, model, processor, train_set, eval_set, callbacks, *, progress=None,
                  discard_grad_norm_above=None):
    cfg.args.disable_tqdm = True
    # An explicit Jinja source owns both rendering and response parsing inside the trainer.
    if getattr(cfg.args, "chat_template_path", None):
        chat_encoding.remove_adapter(processor)
    extra = {}
    if cfg.teacher is not None:
        # distillation: the teacher is a loaded object, never a path, so
        # [teacher] governs its dtype and attention implementation too.
        extra["teacher_model"] = model_mod.load_model(cfg.teacher, model_mod.CAUSAL, progress=progress)
    if cfg.rewards is not None:
        from trlx import rewards

        with stage(progress, "resolving reward functions"):
            extra["reward_funcs"] = rewards.resolve(cfg.rewards, progress=progress)
    trainer_cls = cfg.method.trainer_cls
    if _replay_kl_on(cfg):
        # The KL term needs the replay subclass (SPEC 2.9). LoRA runs compare
        # against the same model with adapters off; a full fine-tune needs
        # the original weights as a second copy, loaded per [model] like the
        # training model. Plain mixing (kl_coef = 0) uses the stock trainer.
        from trlx import replay_trainer

        trainer_cls = replay_trainer.ReplayTrainer
        extra["kl_coef"] = cfg.replay.kl_coef
        if cfg.peft is None:
            extra["reference_model"] = model_mod.load_model(cfg.model, cfg.method.model_kind, progress=progress)
    from peft.utils.error import NoMatchingPeftModuleError

    from trlx import weighted_loss

    if cfg.rewards is not None:
        # An empty_completion entry needs the group-relative rule in the trainer (SPEC 2.8).
        trainer_cls = rewards.with_empty_completion_rule(trainer_cls, cfg.rewards)
    if cfg.dataset.masked_loss_weight is not None:
        # Mask-excluded tokens train at a reduced weight (SPEC 2.2). config.py admits the
        # setting only for sft with the chunked loss, so this never meets the replay subclass.
        # The end value and fraction make the weight decay during the run; None keeps it constant.
        trainer_cls = weighted_loss.trainer_class(
            trainer_cls, cfg.dataset.masked_loss_weight, end_value=cfg.dataset.masked_loss_weight_end_value,
            end_decay=cfg.dataset.masked_loss_weight_end_decay)
    trainer_cls = diagnostics.trainer_class(trainer_cls)
    try:
        # placed_chunked_loss: a model-parallel model keeps accelerate's root hook except while
        # TRL patches its forward for the chunked loss (SPEC 2.5); every other model passes through.
        with stage(progress, "constructing trainer and preparing datasets", visible=True), synthetic_eval.deferred_evaluation(
            cfg.args, cfg.dataset.synthetic_dataset_eval and eval_set is None,
        ), chat_encoding.trainer_capabilities(processor), weighted_loss.placed_chunked_loss(
            model, getattr(cfg.args, "loss_type", None),
        ):
            trainer = trainer_cls(
                model=model,
                args=cfg.args,
                train_dataset=train_set,
                eval_dataset=eval_set,
                processing_class=processor,
                peft_config=cfg.peft,
                callbacks=callbacks,
                **extra,
            )
    except NoMatchingPeftModuleError as e:
        # peft refuses target_modules that match nothing while wrapping the
        # model (SPEC 2.6 fatal); reported against the config key.
        raise TrlxError(f"[peft].target_modules {cfg.peft.target_modules!r}: {e}")
    _remove_stock_reporters(trainer)
    trainer.discard_grad_norm_above = discard_grad_norm_above
    return trainer


# True when the run carries the replay KL term, which is what selects the
# replay trainer, the flag column, and the reference copy.
def _replay_kl_on(cfg):
    return cfg.replay is not None and cfg.replay.kl_coef > 0


# Removes the rows preparation would truncate when [dataset].exclude_truncated_rows
# is set. The rows come from the same projection that produces the truncation
# warning. Every process runs this at the same point, after replay mixing and
# reasoning preparation, and loads its own assessment processor here: a worker's
# trainer processor has not yet had chat_template_path applied, and measuring
# with it would exclude different rows than the supervisor reviewed. Returns,
# per split, the excluded positions in the prepared (mixed) split and their
# source tokens, or None when the setting is off. `primary_rows` is the length of
# the primary prefix of the mixed training set: losing all of it is fatal even
# when replay rows survive, since a replay-only run is never what was asked for.
def _exclude_truncated(cfg, train_set, eval_set, primary_rows, *, progress=None):
    if not cfg.dataset.exclude_truncated_rows:
        return train_set, eval_set, None
    processor = model_mod.assessment_processor(cfg, progress=progress)
    with stage(progress, "excluding rows that would be truncated", visible=True) as activity:
        entries = []
        data_profile.scan(cfg, processor, train_set, eval_set, inspect=entries)
        excluded, kept = {}, {}
        for name, rows in (("train", train_set), ("eval", eval_set)):
            if rows is None:
                continue
            cut = [entry for entry in entries if entry["split"] == name]
            indices = {entry["row"] for entry in cut}
            # Evaluation has no replay rows, so its whole length is the limit.
            limit = primary_rows if name == "train" else rows.num_rows
            if sum(index < limit for index in indices) == limit:
                label = ("evaluation" if name == "eval" else
                         "training" if limit == rows.num_rows else "primary training")
                raise TrlxError(f"--exclude-truncated-rows would remove all {limit} {label} rows; "
                                "increase --max-length or re-chunk the data")
            excluded[name] = {"rows": sorted(indices),
                              "source_tokens": sum(view["tokens"] for entry in cut for view in entry["sequences"])}
            kept[name] = rows.select([index for index in range(rows.num_rows) if index not in indices])
            activity.note(f"{name}: excluded {len(indices):,} of {rows.num_rows:,} rows "
                          f"({excluded[name]['source_tokens']:,} source tokens)")
        return kept["train"], kept.get("eval"), excluded


# Removes the kto rows whose `label` is null. Such a row states that it has no
# label, as a completion with differing judge verdicts does in kto-labelled.jsonl
# (SPEC 2.12), so it trains and evaluates nothing; any other value that is not a
# boolean is ambiguous and stops the run. Every process runs this directly after
# loading, so all of them hold the same rows. Returns, per split that lost rows,
# the removed positions in the loaded split, or None when no row was removed.
def _exclude_unlabelled(cfg, train_set, eval_set, *, progress=None):
    if cfg.method.name != "kto":
        return train_set, eval_set, None
    excluded, kept = {}, {"train": train_set, "eval": eval_set}
    for name, rows in (("train", train_set), ("eval", eval_set)):
        if rows is None or "label" not in rows.column_names:
            continue
        label = "training" if name == "train" else "evaluation"
        labels = rows["label"]
        for index, value in enumerate(labels):
            if value is not None and not isinstance(value, bool):
                raise TrlxError(f"{label} dataset row {index + 1}: label must be true, false, or null, "
                                f"got {value!r}; null marks a row to leave out")
        indices = [index for index, value in enumerate(labels) if value is None]
        if not indices:
            continue
        if len(indices) == rows.num_rows:
            raise TrlxError(f"every {label} row has a null label, so no {label} row remains; "
                            "a null label marks a row to leave out, such as a completion with differing judge verdicts")
        with stage(progress, "leaving out rows without a label", visible=True) as activity:
            removed = set(indices)
            kept[name] = rows.select([index for index in range(rows.num_rows) if index not in removed])
            excluded[name] = {"rows": indices}
            activity.note(f"{name}: left out {len(indices):,} of {rows.num_rows:,} rows without a label")
    return kept["train"], kept["eval"], excluded or None


# The train set with [replay].dataset mixed in, or unchanged without a
# [replay] block. The flag column is added only for the KL term: the stock
# trainer would carry an unused column through packing otherwise.
def _mix_replay(cfg, train_set, *, progress=None):
    if cfg.replay is None:
        return train_set
    return data_load.mix_replay(train_set, cfg.replay, _replay_kl_on(cfg), progress=progress)


# transformers installs PrinterCallback (tqdm disabled) or ProgressCallback
# (tqdm enabled); either prints the raw log dict on every step. That would be
# noise in log.txt; metrics.jsonl carries the same data.
def _remove_stock_reporters(trainer):
    from transformers import PrinterCallback, ProgressCallback

    for cls in (PrinterCallback, ProgressCallback):
        trainer.remove_callback(cls)


# Only the supervisor allocates runs. Replace the operator's parent with the actual
# directory in both trainer args and the document before workers see the snapshot.
def _create_run_dir(cfg):
    if cfg.args.resume_from_checkpoint:
        run_dir = pathlib.Path(cfg.args.resume_from_checkpoint).resolve().parent
    else:
        run_dir = run_dirs.allocate(cfg.args.output_dir, cfg.model.path, cfg.dataset.source)
        if cfg.document.get("run_name") in (None, "None"):
            cfg.args.run_name = run_dir.name
    cfg.args.output_dir = str(run_dir)
    cfg.document["output_dir"] = str(run_dir)
    return run_dir


# Snapshot the selected method and CLI values once, before spawning workers.
# The operator's file is untouched; workers consume this exact hand-off instead.
# Atomic publication preserves a readable resume source if writing fails.
def _write_snapshot(cfg, run_dir, physical, strategy, *, no_staging=False):
    dest = run_dir / show.CONFIG_FILENAME
    document = copy.deepcopy(cfg.document)
    document["run_name"] = cfg.args.run_name
    document["launch"] = {"method": cfg.method.name, "strategy": strategy, "gpus": list(physical)}
    try:
        # Fresh workers read only run-owned copies of the exact text reviewed by the supervisor.
        # Resume keeps those files in place; edits to the operator's originals have no effect.
        if not cfg.args.resume_from_checkpoint and cfg.prompts:
            outputs = []
            document["prompts"] = {}
            for key, text in cfg.prompts.items():
                relative = f"prompts/{key.replace('_', '-')}.prompt"
                if key == "response_template":
                    # A JSON file that belongs to [dataset], not [prompts] (SPEC 2.2); it
                    # shares only the copy-into-the-run rule with the prompt files.
                    relative = "prompts/response-template.json"
                    document["dataset"]["response_template"] = relative
                    outputs.append((run_dir / relative, text))
                    continue
                if key == "sampling_context":
                    # The generated-data Context belongs to [sampling] (SPEC 2.12) and is JSON, as above.
                    relative = "prompts/context.json"
                    document["sampling"]["context"] = relative
                    outputs.append((run_dir / relative, text))
                    continue
                outputs.append((run_dir / relative, text))
                if key.startswith("reward_"):
                    index = int(key.removeprefix("reward_"))
                    entry = document["rewards"]["funcs"][index]
                    entry["args"][config_mod.REWARD_PROMPT_ARGS[entry["name"]][0]] = relative
                elif key == "judge":
                    # The generated-data judge prompt belongs to [judge], not [prompts] (SPEC 2.12).
                    document["judge"]["prompt"] = relative
                else:
                    document["prompts"][key] = relative
            write_many_text(outputs, no_staging=no_staging)
        run_dirs.write_atomic(dest, toml_write.dumps(document), no_staging=no_staging)
    except (OSError, DatasetError) as e:
        raise TrlxError(f"{dest}: cannot write snapshot: {e}") from e
    return dest


# Replace console delivery once; library levels and file handlers remain intact.
def _attach_logging(progress=None):
    feedback.configure_logging(progress.events if progress is not None else None)
