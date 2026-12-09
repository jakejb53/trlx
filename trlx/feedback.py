"""Training feedback transport and terminal policy; metric values live in metrics.jsonl."""

import codecs
import collections
import json
import logging
import os
import select
import shutil
import subprocess
import sys
import threading
import time

from trlx import TrlxError, completions, processes, worker_control
from dataset import failures

# Internal inherited descriptor, never a persisted setting or operator override.
PIPE_ENV = "TRLX_FEEDBACK_FD"
# Display constants: one quiet-period notice and coalesced measured counters.
WAIT_SECONDS = 30.0
COUNT_SECONDS = 1.0


class Client:
    # A dedicated pipe keeps arbitrary library output from masquerading as events.
    def __init__(self, fd):
        self.fd = fd
        os.set_inheritable(fd, False)
        self.lock = threading.Lock()

    # Serialize full records, including messages larger than an atomic pipe write.
    def __call__(self, event):
        data = (json.dumps(event, ensure_ascii=True) + "\n").encode("utf-8")
        with self.lock:
            while data:
                data = data[os.write(self.fd, data):]

    # The CLI owns this descriptor; it closes after its last completion event.
    def close(self):
        os.close(self.fd)


# Consume the internal descriptor once so subsequently launched commands cannot reuse it.
def connect():
    value = os.environ.pop(PIPE_ENV, None)
    return Client(int(value)) if value is not None else None


class LogHandler(logging.Handler):
    # Library levels remain authoritative; the handler only supplies event identity.
    def __init__(self, events):
        super().__init__()
        self.events = events

    # Unknown warnings and exception details remain visible, with their original text.
    def emit(self, record):
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + logging.Formatter().formatException(record.exc_info)
        self.events({"kind": "warning" if record.levelno >= logging.WARNING else "library",
                     "logger": record.name, "level": record.levelname, "message": message})


# Own console delivery once while retaining file handlers and configured logger levels.
# A logger absent from this list reaches the supervisor as raw text through the root
# handler: no logger identity, no consolidation, and no match by View._log_only.
def configure_logging(events=None):
    logging.captureWarnings(True)
    for name in ("transformers", "trl", "py.warnings", "kernels"):
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            if isinstance(handler, LogHandler) or (isinstance(handler, logging.StreamHandler)
                    and not isinstance(handler, logging.FileHandler)):
                logger.removeHandler(handler)
        handler = LogHandler(events) if events is not None else logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False


# Library bars describe replicated preparation work; rank zero supplies their
# measured counters. Other ranks retain typed phases, failures, and all diagnostics.
def configure_worker_progress(rank):
    if rank != 0:
        from datasets.utils import logging as dataset_logging
        from transformers.utils import logging as model_logging

        dataset_logging.disable_progress_bar()
        model_logging.disable_progress_bar()


class Startup:
    # Before run allocation, hold diagnostics in memory and show only public feedback.
    def __init__(self):
        self.pending = []
        self.collector = None
        self.view = View(self._print)

    # Startup has no worker renderer yet, but still reports genuinely long waits.
    @staticmethod
    def _print(text):
        if sys.stderr is None:
            raise BrokenPipeError("training stderr is unavailable")
        print(text, file=sys.stderr, flush=True)

    # The outer command alone announces startup and the final command outcome.
    def __call__(self, event):
        if self.collector is None:
            self.pending.append(event)
        else:
            self.collector.accept("supervisor", event)
        message = event["message"]
        if event["kind"] == "diagnostic" and (
                message == "starting" or message.startswith(("completed;", "failed;", "cancelled;", "interrupted;"))):
            self._print(f"{event['command']}: {message}")
        elif self.collector is None:
            self.view.consume(dict(event, source="supervisor"))
            if event["kind"] == "waiting":
                self.view.waiting()

    # Flush startup diagnostics once log.txt exists, without replaying them to the screen.
    def attach(self, collector):
        self.collector = collector
        for event in self.pending:
            collector.accept("supervisor", event, display=False)
        self.pending.clear()

    # Run ownership ends before the outer command emits its final elapsed-time message.
    def detach(self):
        self.collector = None


class Collector:
    # Readers never write to the terminal; log persistence outlives display failure.
    def __init__(self, log_file, log_path, *, display=True):
        self.log_file = log_file
        self.log_path = log_path
        self.display = display
        self.pending = collections.deque()
        self.lock = threading.RLock()
        self.readers = []
        self.children = []
        self.streams = []
        self.error = None
        self.worker_failure = None
        self.failure_reports = {}
        self.last_operations = {}
        # Called with the settings of each applied live change (SPEC 2.13); the
        # supervisor sets it to record them in the snapshot.
        self.setting_change = None

    # The log file's enclosing context outlives every child pipe reader.
    def __enter__(self):
        return self

    # Own partial launches too; normal exit also collects any surviving descendants.
    def __exit__(self, exc_type, exc, traceback):
        cleanup_errors = self.stop(terminal=True, cancelled=isinstance(exc, KeyboardInterrupt))
        try:
            self.finish()
        except Exception as error:
            if exc is not None:
                exc.add_note(str(error))
            elif any(process.returncode not in (None, 0) for process in self.children):
                self.shutdown_notice(f"shutdown error: {error}", terminal=True)
            else:
                raise
        if cleanup_errors:
            if exc is not None:
                exc.add_note("; ".join(cleanup_errors))
            elif not any(process.returncode not in (None, 0) for process in self.children):
                error = TrlxError("shutdown incomplete: " + "; ".join(cleanup_errors))
                self.final_failure(error)
                raise error
        if isinstance(exc, Exception):
            self.final_failure(exc)

    # Refresh the primary report after readers drain, so later cleanup notes reach log and CLI.
    def final_failure(self, error):
        source = getattr(error, "_worker_failure_source", None)
        if source in self.failure_reports:
            failures.attach(error, self.failure_reports[source])
        cleanup = {process._trlx_source: {"exit_code": process.returncode,
                                         "process_group_gone": process._trlx_shutdown_done,
                                         "abort_requested": process._trlx_abort_requested,
                                         "signals_sent": process._trlx_shutdown_signals}
                   for process in self.children}
        report = failures.capture(error, context={"log": str(self.log_path)}, evidence={"cleanup": cleanup})
        for peer, detail in self.failure_reports.items():
            if peer != source:
                note = f"Additional failure from {peer}: {detail['summary']}"
                if note not in report["notes"]:
                    report["notes"].append(note)
        failures.attach(error, report)
        self.accept("supervisor", {"kind": "failure_report", "report": report,
                                   "message": failures.render(report, detailed=True)}, display=False)
        if self.error is not None:
            # The final write happens after the last reader check. Surface its
            # failure on stderr without replacing the computation failure.
            report["notes"].append(f"Could not persist complete diagnostics: {self.error}")
            report["context"].pop("log", None)
            report["context"]["incomplete_log"] = str(self.log_path)
            failures.attach(error, report)

    # An exited process may have no Python exception; preserve its observed status and last operation.
    def exit_failure(self, source, code):
        error = TrlxError(f"{source} exited with code {code}", context={
            "source": source, "exit_code": code, "last_operation": self.last_operations.get(source),
        })
        error._worker_failure_source = source
        error.exit_code = code
        if code < 0:
            import signal

            failures.annotate(error, context={"signal": signal.Signals(-code).name})
        # No Python exception was observed in the child. Do not present the
        # supervisor's eventual raise site as the worker's failure location.
        report = failures.capture(error)
        report["causes"] = []
        report["traceback"] = ""
        failures.attach(error, report)
        return error

    # Diagnostics must not replace an existing failure, even if stderr is broken.
    def shutdown_notice(self, message, *, terminal=None):
        self.accept("supervisor", {"kind": "note", "message": message}, display=False)
        if (self.display if terminal is None else terminal) and sys.stderr is not None:
            try:
                print(message, file=sys.stderr, flush=True)
            except (OSError, ValueError):
                pass  # Collection or the original failure still determines the exit status.

    # Shutdown notices bypass the paused metric display but keep its authoritative log.
    # Callers may enable terminal output after curses has unwound on cancellation.
    def stop(self, children=None, *, terminal=None, cancelled=False):
        # Logging or terminal failure must not interrupt process cleanup.
        def report(message):
            self.shutdown_notice(message, terminal=terminal)

        return processes.stop(self.children if children is None else children, report, cancelled=cancelled)

    # Collection and log writes share a lock, preserving complete source-labelled lines.
    def accept(self, source, event, *, display=True):
        with self.lock:
            if event["kind"] in ("start", "count") and event.get("label"):
                self.last_operations[source] = event["label"]
            if event["kind"] == "failure_report":
                self.failure_reports[source] = event["report"]
                display = False  # One terminal report is rendered after cleanup, by the outer CLI.
                if self.worker_failure is not None and self.worker_failure[0] == source:
                    self.worker_failure = (source, event["report"]["summary"])
            # This acknowledgement is control state, not display output. Record it
            # before logging so an unrelated log failure cannot lose readiness.
            if event["kind"] == "cancellation_ready":
                for process in self.children:
                    if process._trlx_source == source:
                        process._trlx_cancel_ready = True
                display = False
            # Fatal worker reports are control state, independent of display and log I/O.
            # Keep the first cause; peer failures during shutdown must not replace it.
            if event["kind"] == "worker_failure":
                for process in self.children:
                    if process._trlx_source == source and source.startswith("rank "):
                        process._trlx_failure = event["message"]
                        if self.worker_failure is None and not event.get("cascading", False):
                            self.worker_failure = (source, event["message"])
                display = False
            if event["kind"] == "worker_finished":
                for process in self.children:
                    if process._trlx_source == source:
                        process._trlx_finished = True
                display = False
                # No worker enters normal destruction while a peer can still need a collective.
                # Check cohort size too: the first worker can finish during the spawn loop.
                workers = [p for p in self.children if getattr(p, "_trlx_control_fd", None) is not None]
                if (workers and len(workers) == workers[0]._trlx_world_size
                        and self.worker_failure is None
                        and all(p._trlx_finished and not p._trlx_abort_requested for p in workers)):
                    try:
                        for process in workers:
                            os.write(process._trlx_control_fd, worker_control.SHUTDOWN)
                    except OSError as error:
                        self.error = TrlxError(f"cannot authorize distributed shutdown: {error}")
            # The workers already use the new values. A snapshot that cannot be
            # updated is reported with the notice and does not stop the run.
            if event["kind"] == "setting_change" and self.setting_change is not None:
                try:
                    self.setting_change(event["settings"])
                except Exception as error:
                    event = dict(event, message=f"{event['message']}\nThe change is not recorded in the run's "
                                                f"config.toml: {error}")
            try:
                identity = (f"{event['level']} {event['logger']}: "
                            if "logger" in event and "level" in event else "")
                # A report is one display event, but every persisted line retains
                # its source so multiline charts remain attributable in the log.
                text = "".join(f"[{source}] {identity}{line}\n"
                               for line in event["message"].split("\n"))
                self.log_file.write(text.encode("utf-8"))
                self.log_file.flush()
                if self.display and display:
                    self.pending.append(dict(event, source=source))
            except Exception as error:
                self.error = TrlxError(f"{self.log_path}: cannot record feedback: {error}")

    # Start both drainers immediately, before any child can fill either pipe.
    def spawn(self, command, env, source):
        # Defer terminal interrupts until all child/pipe ownership is registered.
        # A private session prevents terminal Ctrl+C from interrupting worker cleanup twice.
        with processes.defer_interrupt():
            read_fd, write_fd = os.pipe()
            control_read = control_write = None
            try:
                child_env = dict(env, **{PIPE_ENV: str(write_fd), "PYTHONUNBUFFERED": "1"})
                inherited = [write_fd]
                if source.startswith("rank "):
                    control_read, control_write = os.pipe()
                    os.set_blocking(control_write, False)
                    child_env[worker_control.PIPE_ENV] = str(control_read)
                    inherited.append(control_read)
                process = subprocess.Popen(command, env=child_env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                           pass_fds=tuple(inherited), start_new_session=True)
                processes.register(process, source)
                process._trlx_control_fd = control_write
                process._trlx_world_size = int(env.get("WORLD_SIZE", "1"))
                self.children.append(process)
                self.streams.extend((read_fd, process.stdout))
                if control_write is not None:
                    self.streams.append(control_write)
            except BaseException:
                os.close(read_fd)
                if control_write is not None:
                    os.close(control_write)
                raise
            finally:
                os.close(write_fd)
                if control_read is not None:
                    os.close(control_read)
            stop = threading.Event()
            for fd, structured in ((read_fd, True), (process.stdout.fileno(), False)):
                thread = threading.Thread(target=self._read, args=(fd, structured, source, stop), daemon=True)
                self.readers.append((process, stop, thread, fd if structured else process.stdout))
                thread.start()
        return process

    # Decode across read boundaries and retain final unterminated diagnostics. A dead
    # worker's descendants must not hold supervision open merely by inheriting stdout.
    def _read(self, fd, structured, source, stop):
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pending = ""
        drain_deadline = None
        try:
            while True:
                # A surviving descendant must not keep teardown blocked by
                # continuously writing. Drain buffered diagnostics for a bounded
                # interval, then report incomplete collection instead of hanging.
                if stop.is_set():
                    if drain_deadline is None:
                        drain_deadline = time.monotonic() + processes.KILL_SECONDS
                    elif time.monotonic() >= drain_deadline:
                        raise TimeoutError("output did not close after process shutdown")
                ready = select.select([fd], [], [], 0.1)[0]
                if not ready:
                    if stop.is_set():
                        break
                    continue
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                pending += decoder.decode(chunk)
                separator = "\n" if structured else None
                # Raw carriage-return progress is isolated per process, never spliced
                # into another rank's output. Every update is retained in the log.
                while "\n" in pending or (separator is None and "\r" in pending):
                    positions = [p for p in (pending.find("\n"), pending.find("\r") if separator is None else -1) if p >= 0]
                    index = min(positions)
                    line, boundary, pending = pending[:index], pending[index], pending[index + 1:]
                    self._line(source, line, structured, boundary == "\r")
            pending += decoder.decode(b"", final=True)
            if pending:
                self._line(source, pending, structured, False)
        except Exception as error:
            with self.lock:
                self.error = TrlxError(f"{source}: cannot collect feedback: {error}")

    # Only the dedicated pipe accepts JSON; arbitrary child output is always raw text.
    def _line(self, source, line, structured, carriage):
        if structured:
            event = json.loads(line)
            if not isinstance(event, dict) or not isinstance(event.get("message"), str):
                raise ValueError("invalid feedback record")
        else:
            if not line:
                return
            # A carriage return is not evidence that text is disposable progress:
            # third-party diagnostics have no type contract and stay visible.
            event = {"kind": "raw", "message": line}
        self.accept(source, event)

    # A log/transport failure belongs to supervision, never the terminal error handler.
    def check(self):
        for process, stop, thread, stream in self.readers:
            if process.poll() is not None:
                stop.set()
        if self.error is not None:
            raise self.error

    # Swap the queue so rendering cannot block pipe readers while writing to a terminal.
    def take(self):
        with self.lock:
            result = list(self.pending)
            self.pending.clear()
            return result

    # Continue draining and logging, without accumulating undisplayable output in memory.
    def disable_display(self):
        with self.lock:
            self.display = False
            self.pending.clear()

    # Call after child exit or termination, before the final display tick and log close.
    def finish(self):
        for process, stop, thread, stream in self.readers:
            stop.set()
        for process, stop, thread, stream in self.readers:
            if thread.ident is not None:
                thread.join()
        # Streams are registered before reader startup so a thread-start failure
        # cannot leak the second pipe or make us join a thread that never started.
        for process in self.children:
            process._trlx_control_fd = None
        for stream in self.streams:
            if isinstance(stream, int):
                os.close(stream)
            else:
                stream.close()
        self.readers.clear()
        self.streams.clear()
        self.check()


class View:
    # State is presentation-only: actual training metric records stay in metrics.jsonl.
    # `hide_offline_trust_notice` is the per-run --hide-offline-trust-notice choice (SPEC 1.2).
    def __init__(self, emit, *, clock=time.monotonic, hide_offline_trust_notice=False):
        self.emit = emit
        self.clock = clock
        self.hide_offline_trust_notice = hide_offline_trust_notice
        self.last_feedback = clock()
        self.last_notice = self.last_feedback
        self.stages = {}
        self.warnings = {}
        self.shown = set()
        self.counters = {}

    # Substantive messages restart the quiet timer; waiting notices never imply progress.
    def write(self, text):
        self.emit(text)
        self.last_feedback = self.clock()

    # Only these precisely identified dependency notices are diagnostic-only: they stay in
    # log.txt, which the collector writes before display. The deprecation is always hidden;
    # the skipped publisher trust check is security-relevant, so it is hidden only on request.
    def _log_only(self, event):
        logger, message = event.get("logger"), event["message"]
        if logger == "py.warnings":
            return "FutureWarning: `torch.distributed.all_gather_into_tensor` is deprecated." in message
        # The repository name between the two parts varies by model, so it is not matched.
        return (self.hide_offline_trust_notice and logger == "kernels._internals.hf_hub"
                and message.startswith("Skipping publisher trust check for ")
                and message.endswith(" because Hugging Face Hub is in offline mode."))

    # Record warning repetitions while immediately showing each new message.
    def consume(self, event):
        source, kind, message = event["source"], event["kind"], event["message"]
        now = self.clock()
        if kind == "warning":
            if self._log_only(event):
                return
            key = (event.get("logger"), event.get("level"), message)
            if key not in self.warnings:
                self.warnings[key] = [0, set(), 0]
                self.write(f"{event.get('level', 'WARNING')} [{source}] {event.get('logger', '')}: {message}")
            entry = self.warnings[key]
            entry[0] += 1
            entry[1].add(source)
            return
        if kind == "completions":
            # The event's `message` is the fixed-width plain form already written to
            # log.txt. The terminal gets its own rendering at the current width.
            self.write(completions.render(event["step"], event["samples"],
                                          shutil.get_terminal_size().columns, color=sys.stderr.isatty(),
                                          skipped=event.get("skipped")))
            return
        if kind in ("raw", "library", "metric_report"):
            # CLI TrlxError diagnostics use this exact command prefix on stderr;
            # ordinary library text must not be classified by error-like words.
            prefix, separator, _ = message.partition(":")
            command = prefix.split()
            if kind == "raw" and separator and len(command) == 2 and command[0] == "trlx":
                self.write(f"[{source}] {message}")
                return
            # Emit complete reports together; prefixes would change chart widths.
            self.write(message)
            return
        label = event.get("label")
        if kind == "start":
            self.stages.setdefault(source, []).append(dict(event, since=now))
        elif kind == "count":
            for current in reversed(self.stages.get(source, [])):
                if current.get("label") == label:
                    if current.get("completed") != event.get("completed"):
                        self.last_feedback = now
                    current.update(event)
                    break
        elif kind == "end":
            stack = self.stages.get(source, [])
            for index in range(len(stack) - 1, -1, -1):
                if stack[index].get("label") == label:
                    del stack[index]
                    break
        if not event.get("visible"):
            return
        # Optimizer counts maintain liveness but metric rows already display their values.
        if kind == "count" and event.get("unit") == "steps":
            return
        # Equivalent rank operations share a key, but repeated evaluation passes
        # and base/checkpoint generation are distinct occurrences, never duplicates.
        key = ("workers" if source.startswith("rank ") else source,
               event.get("parent"), event.get("sequence"), kind, label,
               event.get("completed"), message if kind in ("note", "setting_change") else None)
        if key in self.shown:
            return
        if kind == "count":
            if now - self.counters.get(label, 0) < COUNT_SECONDS:
                return
            self.counters[label] = now
        if kind in ("start", "end", "count", "note", "setting_change"):
            self.shown.add(key)
            self.write(message)

    # Repetitions are attributed without printing the warning text again for every rank.
    def warning_summary(self):
        for (logger, level, message), entry in self.warnings.items():
            count, sources, reported = entry
            if count > 1 and count != reported:
                self.write(f"{level} repeated {count} times across {', '.join(sorted(sources))}: {message}")
                entry[2] = count

    # One notice reports each distinct active operation and the ranks still in it.
    def waiting(self):
        # Training owns the metrics display until every rank leaves its step stage.
        # Inspect whole stacks so nested evaluation/checkpoint pauses stay quiet too;
        # collection has already retained the raw waiting diagnostics in log.txt.
        if any(event.get("unit") == "steps"
               for source, stack in self.stages.items() if source.startswith("rank ")
               for event in stack):
            return
        now = self.clock()
        if now - max(self.last_feedback, self.last_notice) < WAIT_SECONDS:
            return
        groups = {}
        for source, stack in self.stages.items():
            if stack:
                event = stack[-1]
                detail = event.get("label", "working")
                if event.get("total") is not None:
                    detail += f"; {event['completed']}/{event['total']} {event['unit']}"
                elif event.get("completed"):
                    detail += f"; {event['completed']} {event['unit']}"
                if event.get("measured") is not None:
                    detail += f"; last measured progress {max(0, now - event['measured']):.0f}s ago"
                groups.setdefault(detail, []).append(source)
        detail = "; ".join(f"{label} [{', '.join(sources)}]" for label, sources in groups.items())
        self.emit(f"waiting: {detail or 'workers finishing'}; last substantive feedback {now - self.last_feedback:.0f}s ago")
        self.last_notice = now
