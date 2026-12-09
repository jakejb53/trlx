"""Supervisor behavior when presentation fails; no models or run files are created."""

import contextlib
import io
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import types
import unittest
from unittest.mock import Mock, patch

from dataset.progress import Progress
from trlx import TrlxError, cli, init_cmd, launch, processes, render_tui, run_dirs, train, worker_control


# A process that finishes after several polls, so the real Job exercises its
# worker-to-verify transition without starting training or touching CUDA.
class Process:
    # Keep completion deterministic while allowing several display updates.
    def __init__(self, code=0):
        self.code = code
        self.polls_left = 6
        self.pid = None
        self.returncode = None
        self.signals = []
        self.waits = 0

    # Once complete, every later observation returns the same exit code.
    def poll(self):
        if self.polls_left:
            self.polls_left -= 1
            return None
        self.returncode = self.code
        return self.returncode

    # Reaping is observable without blocking a test.
    def wait(self, timeout=None):
        self.waits += 1
        if self.returncode is None:
            raise subprocess.TimeoutExpired("synthetic worker", timeout)
        return self.returncode


# A closed output destination can fail again during interpreter shutdown.
class BrokenStream(io.StringIO):
    # Match the failure of a pipe whose reader has already exited.
    def write(self, text):
        raise BrokenPipeError("reader closed")

    # Keep a buffered failure pending until the supervisor disables the stream.
    def flush(self):
        raise BrokenPipeError("reader closed")


class Supervisor(unittest.TestCase):
    # Replace only external inputs and display I/O; retain the real Job loop.
    def setUp(self):
        self.worker = Process()
        self.verify = Process()
        self.log = io.BytesIO()
        self.stdout = io.StringIO()
        self.stderr = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        self.addCleanup(self.stderr.close)
        self.enterContext(patch.object(sys, "stdout", self.stdout))
        self.enterContext(patch.object(sys, "stderr", self.stderr))
        self.enterContext(patch.dict(train.os.environ))
        self.args = types.SimpleNamespace(
            command="sft", config="memory.toml", gpus=None, strategy=None,
            no_verify=False, tui=False, _rank=None,
        )
        cfg = self.cfg = types.SimpleNamespace(
            args=types.SimpleNamespace(run_name="memory", resume_from_checkpoint=None),
            ranges={"loss": (0, 2)}, document={}, method=types.SimpleNamespace(name="sft"),
            model=types.SimpleNamespace(path="memory-model"),
            assessment=train.config_mod._assessment("memory.toml", dict(init_cmd.ASSESSMENT_DEFAULTS), "sft"),
        )
        self._patch("trlx.train.config_mod.resolve", side_effect=self._resolved)
        self._patch("trlx.train.config_mod.from_document", return_value=cfg)
        self.assessment_report = {"version": 1, "method": "sft", "model": {}, "teacher": None,
                                  "profile": {"train": {"rows": 3, "effective_rows": 3}, "eval": None},
                                  "findings": [], "quality": None}
        self.assess = self._patch("trlx.train._assess", return_value=self.assessment_report)
        self.publish = self._patch("trlx.train.run_dirs.write_atomic")
        self.weights = self._patch("trlx.train.model_mod.load_model")
        self.original_confirm = train.review.confirm
        self.confirm = self._patch("trlx.train.review.confirm", return_value=True)
        self.check_config = self._patch("trlx.train.preflight.check_config")
        self._patch("trlx.launch.select_gpus", return_value=([0], 1))
        self._patch("trlx.launch.physical_ids", return_value=["synthetic-device"])
        self.strategy = self._patch("trlx.launch.choose_strategy", return_value=("single", "test"))
        self.create_run = self._patch("trlx.train._create_run_dir", return_value=pathlib.Path("memory-run"))
        self._patch("trlx.train.run_dirs.locked", return_value=contextlib.nullcontext())
        self.snapshot_path = pathlib.Path("memory-run/config.toml")
        self.snapshot = self._patch("trlx.train._write_snapshot", return_value=self.snapshot_path)
        self._patch("trlx.train._final_checkpoint", return_value=pathlib.Path("memory-run/checkpoint-1"))
        self.spawn = self._patch("trlx.launch.spawn", side_effect=self._spawn)
        self.spawn_verify = self._patch("trlx.launch.spawn_verify", side_effect=self._spawn_verify)
        self._patch("trlx.processes.os.kill", side_effect=self._signal)
        self._patch("trlx.processes.os.killpg", side_effect=self._signal)
        self._patch("trlx.launch.time.sleep")
        self._patch("trlx.train.open", create=True, side_effect=self._open)
        self._patch("pathlib.Path.exists", return_value=True)
        self.records = self._patch("trlx.metrics.read", return_value=[{
            "step": 1, "max_steps": 2, "epoch": 0.5, "num_train_epochs": 1,
            "eval": False, "log": {"loss": 1.0},
        }])
        self._patch("trlx.show.load_config", return_value=("memory", cfg.ranges, cfg.method.name))
        self.load = self._patch("trlx.show.load", return_value=types.SimpleNamespace(log_tail=[]))
        self.tui = self.enterContext(patch.object(render_tui, "run", side_effect=lambda load: load(4)))

    # Direct supervisor tests choose display mode by changing args; mirror the CLI's
    # resolved launch controls so TUI failures still exercise the actual TUI path.
    def _resolved(self, path, method, overrides):
        return {"run": {"gpus": "all", "strategy": "auto", "tui": self.args.tui,
                        "verify": not self.args.no_verify}}

    # Restore every patched boundary even when a failure propagates out of run.
    def _patch(self, target, **kwargs):
        return self.enterContext(patch(target, **kwargs))

    # Mirror Collector.spawn ownership registration without launching real children.
    def _spawn(self, method, config, strategy, physical, collector, **kwargs):
        self.worker.pid = 900001
        processes.register(self.worker, "rank 0")
        self.worker._trlx_cancel_ready = True
        collector.children.append(self.worker)
        return [self.worker]

    # Verification enters the same collector lifetime after workers are reaped.
    def _spawn_verify(self, checkpoint, base, physical, collector, **kwargs):
        self.verify.pid = 900002
        processes.register(self.verify, "verify")
        collector.children.append(self.verify)
        return self.verify

    # Transport is covered by real subprocess tests; no synthetic PID reaches the OS.
    def _signal(self, pid, sig):
        process = next(p for p in (self.worker, self.verify) if p.pid == pid)
        if process.returncode is not None:
            raise ProcessLookupError
        if sig:
            process.signals.append(sig)
            process.polls_left = 0
            process.code = 130 if sig == signal.SIGINT else -sig
            process.returncode = process.code

    # Only the log writer and reader reach open; both live entirely in memory.
    def _open(self, path, mode):
        if mode == "ab":
            return contextlib.nullcontext(self.log)
        self.assertEqual(mode, "rb")
        return io.BytesIO(self.log.getvalue() + b"worker log\n")

    # Display failure must retain ownership through verification and reaping. A worker or
    # verify exit failure leaves run as a TrlxError carrying the status that cli.main returns.
    def _assert_completed(self, expected=0):
        if expected == 0:
            self.assertEqual(train.run(self.args), 0)
        else:
            with self.assertRaises(TrlxError) as caught:
                train.run(self.args)
            self.assertEqual(caught.exception.exit_code, expected)
        self.assess.assert_called_once_with(self.cfg, 1, truncated=[], progress=getattr(self.args, "progress", None))
        self.assertIs(self.confirm.call_args.kwargs["assessment"], self.assessment_report)
        self.publish.assert_called_once()
        self.assertEqual(self.publish.call_args.args[0], pathlib.Path("memory-run/assessment.json"))
        self.assertEqual(json.loads(self.publish.call_args.args[1]), self.assessment_report)
        self.weights.assert_not_called()
        self.assertEqual(self.spawn.call_args.args[1], str(self.snapshot_path))
        self.spawn_verify.assert_called_once()
        self.assertEqual((self.worker.signals, self.verify.signals), ([], []))
        self.assertEqual(self.verify.poll(), expected)

    # Exercise real consent while other supervisor tests isolate already-started jobs.
    def _review_input(self, response):
        self.confirm.side_effect = self.original_confirm
        self._patch("trlx.review.render", return_value="Training tuning settings:\n")
        self.enterContext(patch.object(sys, "stdin", io.StringIO(response)))

    # Metadata/data assessment precedes review, but cancellation prevents weights and run writes.
    def test_review_quit_follows_assessment_but_precedes_weights_and_run_writes(self):
        self._review_input("q\n" * 4)
        rewind = self._patch("trlx.run_dirs.rewind")
        for tui in (False, True):
            for resume in (None, "memory-run/checkpoint-1"):
                with self.subTest(tui=tui, resume=resume):
                    self.args.tui = tui
                    self.cfg.args.resume_from_checkpoint = resume
                    self.assertEqual(train.run(self.args), 0)
        self.assertEqual(self.assess.call_count, 4)
        self.assertTrue(all(call.kwargs["assessment"] is self.assessment_report for call in self.confirm.call_args_list))
        for operation in (self.weights, self.strategy, self.check_config, self.create_run,
                          self.snapshot, self.publish, self.spawn, rewind):
            operation.assert_not_called()
        self.tui.assert_not_called()
        self.assertEqual(self.stdout.getvalue().count("Press Enter to continue or q to quit:"), 4)

    # A full assessment reaches confirmation before allocation, publication, and worker/TUI startup.
    def test_assessment_precedes_review_and_review_precedes_job(self):
        self.args.tui = True
        self._review_input("\n")
        events = Mock()
        for name, operation in (("assess", self.assess), ("review", self.confirm), ("strategy", self.strategy),
                                ("allocate", self.create_run), ("publish", self.publish),
                                ("spawn", self.spawn), ("tui", self.tui)):
            events.attach_mock(operation, name)
        self._assert_completed()
        self.assertEqual([call[0] for call in events.mock_calls],
                         ["assess", "review", "strategy", "allocate", "publish", "spawn", "tui"])

    # Consent is never inferred from EOF or loss of the startup stdout stream.
    def test_review_io_failure_starts_no_job(self):
        self._review_input("")
        with self.assertRaisesRegex(TrlxError, "EOF"):
            train.run(self.args)
        with patch.object(sys, "stdout", BrokenStream()), self.assertRaisesRegex(TrlxError, "settings review"):
            train.run(self.args)
        self.strategy.assert_not_called()
        self.create_run.assert_not_called()
        self.publish.assert_not_called()
        self.weights.assert_not_called()
        self.spawn.assert_not_called()

    # Missing explicit assessment settings fail before the full scan or any job ownership.
    def test_missing_assessment_stops_before_scan_and_job(self):
        self.cfg.assessment = None
        job = self._patch("trlx.train._run_job")
        with self.assertRaisesRegex(TrlxError, r"require \[assessment\]"):
            train.run(self.args)
        for operation in (self.assess, self.confirm, self.weights, self.strategy,
                          self.create_run, self.publish, self.spawn, job):
            operation.assert_not_called()

    # An unsuccessful full scan supplies no evidence to confirm or publish.
    def test_assessment_failure_prevents_review_and_job(self):
        self.assess.side_effect = TrlxError("cannot profile dataset")
        with self.assertRaisesRegex(TrlxError, "cannot profile dataset"):
            train.run(self.args)
        for operation in (self.confirm, self.weights, self.create_run, self.publish, self.spawn):
            operation.assert_not_called()

    # Runtime publication controls cross process boundaries without entering snapshots.
    def test_output_controls_reach_workers_and_verify(self):
        self.args.force = True
        self.args.no_staging = True
        self._assert_completed()
        self.assertEqual(self.spawn.call_args.kwargs,
                         {"force": True, "no_staging": True, "discard_grad_norm_above": None})
        self.assertEqual(self.spawn_verify.call_args.kwargs, {"force": True, "no_staging": True})
        self.assertEqual(self.snapshot.call_args.kwargs, {"no_staging": True})

    # A closed pipe at the header cannot abort workers already launched.
    def test_broken_stdout_continues_through_verification(self):
        self.enterContext(patch.object(sys, "stdout", BrokenStream()))
        self._assert_completed()
        self.assertIsNone(sys.stdout)
        self.assertIn(b"display stopped: BrokenPipeError", self.log.getvalue())
        self.assertIn("display stopped", self.stderr.buffer.getvalue().decode())

    # Losing stderr before launch must still leave a durable notice and a job.
    def test_broken_startup_stderr_continues(self):
        self.enterContext(patch.object(sys, "stderr", BrokenStream()))
        self._assert_completed()
        self.assertIsNone(sys.stderr)
        self.spawn.assert_called_once()
        self.assertIn(b"BrokenPipeError", self.log.getvalue())

    # Reporter failures obey the same protected display boundary as metric rendering.
    def test_reporter_stderr_failure_preserves_verify_status_and_durable_progress(self):
        self.verify.code = 7
        self.enterContext(patch.object(sys, "stderr", BrokenStream()))
        with Progress("trlx sft", on_error=cli._defer_training_display_error) as progress:
            self.args.progress = progress
            self._assert_completed(7)
            progress.finish("failed")
        self.assertIsInstance(progress.error, BrokenPipeError)
        self.assertIsNone(sys.stderr)
        log = self.log.getvalue().decode()
        self.assertIn("display stopped: BrokenPipeError", log)
        self.assertIn("starting training workers", log)
        self.assertIn("starting post-training verification", log)
        self.assertIn("verify exited with code 7", log)
        self.assertFalse(progress._thread.is_alive())

    # Slow steps retain one table heading; raw waits stay logged and the final eval is drained.
    def test_slow_steps_keep_table_and_final_evaluation_visible(self):
        clock = Mock(return_value=0.0)
        view_class = train.feedback.View
        self._patch("trlx.train.feedback.View", side_effect=lambda emit, **options: view_class(emit, clock=clock, **options))
        # A wide terminal keeps every column in one group; wrapped groups repeat their headings per row.
        self._patch("trlx.train.shutil.get_terminal_size", return_value=os.terminal_size((200, 50)))
        collector = train.feedback.Collector(self.log, pathlib.Path("memory-run/log.txt"))
        fields = {"label": "trainer running", "unit": "steps", "completed": 0, "total": 19, "visible": True}
        collector.accept("rank 0", {"kind": "start", "message": "trainer running", **fields})
        first = {"step": 1, "max_steps": 19, "epoch": .05, "num_train_epochs": 1,
                 "eval": False, "log": {"loss": 2.2}}
        second = {**first, "step": 2, "epoch": .1, "log": {"loss": 2.1}}
        evaluation = {**first, "step": 19, "epoch": 1.0, "eval": True, "log": {"eval_loss": 2.28}}

        # Every tick uses the real reader-to-renderer path with deterministic worker timing.
        def wait(tick):
            self.records.return_value = [first]
            tick()
            clock.return_value = 60.0
            collector.accept("rank 0", {"kind": "waiting", "message": "waiting: trainer running", **fields})
            tick()
            self.records.return_value = [first, second]
            tick()
            clock.return_value = 120.0
            tick()
            self.records.return_value = [first, second, evaluation]
            tick()
            return None

        job = types.SimpleNamespace(feedback=collector, wait=wait)
        failed = Mock()
        train._supervise_lines(pathlib.Path("memory-run"), {"loss": (0, 5), "eval_loss": (0, 5)},
                               ("loss", "eval_loss"), pathlib.Path("memory-run/log.txt"), job, failed)
        text = self.stdout.getvalue()
        # The current renderer labels columns; one heading per phase survives waits.
        self.assertEqual(text.count("eval_step"), 2)
        self.assertIn("2.280", text)
        self.assertNotIn("waiting:", self.stderr.buffer.getvalue().decode())
        self.assertIn(b"waiting: trainer running", self.log.getvalue())
        failed.assert_not_called()

    # Both reporter lifetimes must respect curses ownership while the job continues logging.
    def test_tui_reporters_write_waiting_feedback_to_log_without_touching_terminal(self):
        self.args.tui = True
        clock = Mock(return_value=0.0)
        children = []

        # Share a controllable clock while retaining the real child reporter and its sink.
        def reporter(*args, **kwargs):
            child = Progress(*args, **kwargs, clock=clock)
            children.append(child)
            return child

        # Advance the job and both timers while treating the terminal as owned by curses.
        def render(load):
            before = self.stderr.buffer.getvalue()
            for now in range(10, 91, 10):
                clock.return_value = float(now)
                self.args.progress.waiting()
                children[0].waiting()
                load(4)
                self.assertEqual(self.stderr.buffer.getvalue(), before)

        self.tui.side_effect = render
        self.enterContext(patch.object(train, "Progress", side_effect=reporter))
        with Progress("trlx sft", clock=clock, on_error=cli._defer_training_display_error) as progress:
            self.args.progress = progress
            self._assert_completed()
        self.tui.assert_called_once()
        self.assertEqual(len(children), 1)
        log = self.log.getvalue().decode()
        self.assertIn("[supervisor] waiting", log)
        self.assertIn("starting post-training verification", log)
        self.assertNotIn("display stopped", log)
        self.assertFalse(children[0]._thread.is_alive())

    # Losing the authoritative log asynchronously is a supervision failure requiring cleanup.
    def test_background_progress_log_failure_terminates_owned_worker(self):
        failed_write = threading.Event()
        owner = threading.current_thread()
        original_write = self.log.write

        # Fail only the background heartbeat, after ordinary startup writes have succeeded.
        def write(data):
            if threading.current_thread() is not owner and b"waiting" in data:
                failed_write.set()
                raise OSError("disk full during heartbeat")
            return original_write(data)

        # Keep a running worker alive until the independent reporter hits the bad log.
        def record(*args, **kwargs):
            self.assertTrue(failed_write.wait(3), "background reporter never attempted a log write")

        self.enterContext(patch.object(self.log, "write", side_effect=write))
        self._patch("trlx.render_lines.Stream.record", side_effect=record)
        with patch("dataset.progress.WAIT_SECONDS", 0.01):
            with Progress("trlx sft", on_error=cli._defer_training_display_error) as progress:
                self.args.progress = progress
                with self.assertRaisesRegex(TrlxError, "log.txt.*cannot record feedback.*disk full"):
                    train.run(self.args)
        self.assertTrue(failed_write.is_set())
        self.assertEqual(self.worker.signals, [signal.SIGINT])
        self.assertGreater(self.worker.waits, 0)
        self.spawn_verify.assert_not_called()
        self.assertNotIn(b"display stopped", self.log.getvalue())

    # Failed metric reads are attempted once, while worker polling continues.
    def test_metric_read_error_disables_display(self):
        self.records.side_effect = TrlxError("metrics.jsonl: corrupt record")
        self._assert_completed()
        self.records.assert_called_once()
        self.assertIn(b"corrupt record", self.log.getvalue())

    # A renderer bug has the same job-lifetime boundary as an I/O failure.
    def test_line_render_error_preserves_verify_failure(self):
        self.verify.code = 7
        line = self._patch("trlx.render_lines.Stream.record", side_effect=ValueError("invalid metric"))
        self._assert_completed(7)
        line.assert_called_once()
        self.assertIn(b"ValueError: invalid metric", self.log.getvalue())

    # A mid-write report must not be re-read for the final failure log tail.
    def test_tui_report_error_preserves_verify_failure(self):
        self.args.tui = True
        self.verify.code = 7
        self.load.side_effect = TrlxError("preflight.json: invalid JSON")
        self._assert_completed(7)
        self.load.assert_called_once()
        self.assertIn(b"preflight.json: invalid JSON", self.log.getvalue())

    # Curses startup/drawing errors stop presentation and retain supervision.
    def test_tui_render_error_continues(self):
        self.args.tui = True
        self.tui.side_effect = RuntimeError("terminal failed")
        self._assert_completed()
        self.assertIn(b"RuntimeError: terminal failed", self.log.getvalue())

    # Reading the display config is presentation even before curses starts.
    def test_tui_config_error_continues(self):
        self.args.tui = True
        self._patch("trlx.show.load_config", side_effect=TrlxError("snapshot unreadable"))
        self._assert_completed()
        self.tui.assert_not_called()

    # An exception from process polling must reach cleanup, never display recovery.
    def _assert_poll_failure(self, tui):
        self.args.tui = tui
        error = TrlxError("process polling failed")
        self.enterContext(patch.object(launch.Job, "poll", side_effect=error))
        with self.assertRaises(TrlxError) as caught:
            train.run(self.args)
        self.assertIs(caught.exception, error)
        self.assertEqual(self.worker.signals, [signal.SIGINT])
        self.spawn_verify.assert_not_called()
        self.assertNotIn(b"display stopped", self.log.getvalue())

    # Job.wait errors are outside the line-rendering exception handler.
    def test_line_poll_failure_remains_fatal(self):
        self._assert_poll_failure(False)

    # Job.poll errors must escape even though curses invokes the callback.
    def test_tui_poll_failure_remains_fatal(self):
        self._assert_poll_failure(True)

    # A failed verify spawn cannot be swallowed or retried as a display error.
    def _assert_verify_start_failure(self, tui):
        self.args.tui = tui
        self.worker.polls_left = 0
        error = TrlxError("cannot start verify")
        self.spawn_verify.side_effect = error
        with self.assertRaises(TrlxError) as caught:
            train.run(self.args)
        self.assertIs(caught.exception, error)
        self.spawn_verify.assert_called_once()
        self.assertNotIn(b"display stopped", self.log.getvalue())

    # Line mode must propagate verify startup errors from Job.wait.
    def test_line_verify_start_failure_remains_fatal(self):
        self._assert_verify_start_failure(False)

    # TUI mode must propagate verify startup errors from its load callback.
    def test_tui_verify_start_failure_remains_fatal(self):
        self._assert_verify_start_failure(True)

    # KeyboardInterrupt is cancellation, including when raised inside a display.
    def _assert_cancelled(self, tui):
        self.args.tui = tui
        if tui:
            self.tui.side_effect = KeyboardInterrupt
        else:
            self._patch("trlx.render_lines.Stream.record", side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            train.run(self.args)
        self.assertEqual(self.worker.signals, [signal.SIGINT])
        self.assertEqual(self.worker.waits, 1)
        self.spawn_verify.assert_not_called()

    # A cancellation in line output must still stop and reap the worker.
    def test_line_ctrl_c_cancels(self):
        self._assert_cancelled(False)

    # A cancellation in curses must still stop and reap the worker.
    def test_tui_ctrl_c_cancels(self):
        self._assert_cancelled(True)

    # A missing authoritative log is a supervisor failure, not degraded display.
    def test_display_error_log_failure_remains_fatal(self):
        failed_display = threading.Event()

        # Fail persistence only after the presentation error, not during startup logging.
        def render(*args):
            failed_display.set()
            raise BrokenPipeError("closed")

        # Feedback flushes now occur throughout startup, so count-based failures are brittle.
        def flush():
            if failed_display.is_set():
                raise OSError("disk full")

        self._patch("trlx.render_lines.Stream.record", side_effect=render)
        self.enterContext(patch.object(self.log, "flush", side_effect=flush))
        with self.assertRaisesRegex(TrlxError, "cannot record display failure"):
            train.run(self.args)
        self.assertEqual(self.worker.signals, [signal.SIGINT])
        self.spawn_verify.assert_not_called()

    # A failure while printing the final verdict must not replace its exit code. The verdict
    # is cli.main's failure report, printed after run raised the verify status.
    def test_final_stderr_failure_preserves_verify_status(self):
        self.verify.code = 7
        original_write = self.stderr.write

        # Leave startup and streaming output usable, then break the final notice.
        def write(text):
            if "verify exited with code 7" in text:
                raise BrokenPipeError("verdict pipe closed")
            return original_write(text)

        self.enterContext(patch.object(self.stderr, "write", side_effect=write))
        self._patch("trlx.cli.open", create=True, side_effect=self._open)
        self._patch("trlx.cli.load_env")
        self.assertEqual(cli.main(["sft", "--config", "memory.toml"]), 7)
        self.assertIsNone(sys.stderr)
        self.spawn_verify.assert_called_once()
        self.assertEqual(self.worker.signals, [])
        log = self.log.getvalue()
        self.assertIn(b"verify exited with code 7", log)
        self.assertIn(b"display stopped: BrokenPipeError: verdict pipe closed", log)

    # Ordinary worker failure still stops peers and suppresses verification.
    def test_worker_failure_keeps_existing_handling(self):
        self.worker.code = 3
        with self.assertRaises(TrlxError) as caught:
            train.run(self.args)
        self.assertEqual(caught.exception.exit_code, 3)
        self.spawn_verify.assert_not_called()
        self.assertGreater(self.worker.waits, 0)
        self.assertNotIn(b"display stopped", self.log.getvalue())


    # Invalid checkpoint metadata must fail preflight before any run mutation.
    def test_invalid_checkpoint_prevents_rewind_and_worker_spawn(self):
        self.cfg.args.resume_from_checkpoint = "memory-run/checkpoint-20"
        self.check_config.side_effect = lambda *args, **kwargs: train.preflight._check_resume(*args)
        self._patch("trlx.run_dirs.inspect_checkpoint", side_effect=TrlxError("invalid trainer_state.json"))
        rewind = self._patch("trlx.run_dirs.rewind")
        with self.assertRaisesRegex(TrlxError, "invalid trainer_state.json"):
            train.run(self.args)
        self.create_run.assert_not_called()
        rewind.assert_not_called()
        self.snapshot.assert_not_called()
        self.publish.assert_not_called()
        self.spawn.assert_not_called()
        self.assertEqual(self.log.getvalue(), b"")

    # Reinspection under the directory lock still precedes destructive cleanup; the log
    # keeps its history and only gains the supervisor's record of the failure.
    def test_checkpoint_reinspection_failure_preserves_history(self):
        self.cfg.args.resume_from_checkpoint = "memory-run/checkpoint-20"
        self.log.write(b"old history\n")
        self._patch("trlx.run_dirs.inspect_checkpoint", side_effect=TrlxError("checkpoint disappeared"))
        rewind = self._patch("trlx.run_dirs.rewind")
        with self.assertRaisesRegex(TrlxError, "checkpoint disappeared"):
            train.run(self.args)
        rewind.assert_not_called()
        self.snapshot.assert_not_called()
        self.publish.assert_not_called()
        self.spawn.assert_not_called()
        log = self.log.getvalue()
        self.assertTrue(log.startswith(b"old history\n"), log)
        self.assertIn(b"[supervisor] checkpoint disappeared", log)
        self.assertEqual(log.count(b"old history"), 1)

    # Reviewed evidence is published only after consent, rewind, and snapshot replacement.
    def test_resume_consent_and_cleanup_precede_assessment_publication_and_workers(self):
        self.cfg.args.resume_from_checkpoint = "memory-run/checkpoint-20"
        resume = run_dirs.Resume(pathlib.Path(self.cfg.args.resume_from_checkpoint), 20)
        inspect = self._patch("trlx.run_dirs.inspect_checkpoint", return_value=resume)
        rewind = self._patch("trlx.run_dirs.rewind", return_value=(0, "resume marker"))
        calls = Mock()
        for name, mocked in (("assess", self.assess), ("review", self.confirm),
                             ("inspect", inspect), ("rewind", rewind),
                             ("snapshot", self.snapshot), ("publish", self.publish), ("spawn", self.spawn)):
            calls.attach_mock(mocked, name)
        self._assert_completed()
        self.assertEqual([call[0] for call in calls.mock_calls],
                         ["assess", "review", "inspect", "rewind", "snapshot", "publish", "spawn"])
        rewind.assert_called_once_with(resume, no_staging=False)
        self.assertIn(b"resume marker", self.log.getvalue())

    # Live output skips retained rows and bytes but derives changes from full history.
    def test_resume_display_uses_history_without_reprinting_it(self):
        self.cfg.args.resume_from_checkpoint = "memory-run/checkpoint-20"
        resume = run_dirs.Resume(pathlib.Path(self.cfg.args.resume_from_checkpoint), 20)
        self._patch("trlx.run_dirs.inspect_checkpoint", return_value=resume)
        self._patch("trlx.run_dirs.rewind", return_value=(1, "resume marker"))
        self.log.write(b"old history\n")
        retained = dict(self.records.return_value[0], step=20)
        continued = dict(retained, step=21, log={"loss": 0.75})
        self.records.return_value = [retained, continued]
        line = self._patch("trlx.render_lines.Stream.record", autospec=True,
                           side_effect=train.render_lines.Stream.record)

        # New child diagnostics arrive through the collector, never by replaying log bytes.
        def spawn(*args, **kwargs):
            args[4].accept("rank 0", {"kind": "raw", "message": "worker log"})
            return self._spawn(*args, **kwargs)

        self.spawn.side_effect = spawn
        self._assert_completed()
        line.assert_called_once()
        row = line.call_args.args[2]
        self.assertEqual(row.step, 21)
        self.assertEqual(row.cells["loss"].change, -0.25)
        shown_log = self.stderr.buffer.getvalue()
        self.assertNotIn(b"old history", shown_log)
        self.assertIn(b"worker log", shown_log)
        self.assertTrue(self.log.getvalue().startswith(b"old history\n"))
        self.assertIn(b"resume marker\n", self.log.getvalue())


class WorkerCleanup(unittest.TestCase):
    # _worker owns the process-group lifetime through worker_control.Control over a real
    # control pipe. The distributed registry is mocked: no CUDA or process group is needed.
    def setUp(self):
        self.events = []
        self.event_error = None
        self.args = types.SimpleNamespace(_rank=0, progress=types.SimpleNamespace(events=self._event))
        self.work = self.enterContext(patch("trlx.train._train_worker", return_value=0))
        self.initialized = self.enterContext(
            patch("torch.distributed.distributed_c10d.is_initialized", return_value=True))
        self.destroy = self.enterContext(patch("torch.distributed.distributed_c10d.destroy_process_group"))
        self.abort = self.enterContext(patch("torch.distributed.distributed_c10d._abort_process_group"))

    # Mirror the supervisor: a finished worker is granted shutdown once it reports completion.
    # Reporting failures are injected here, as a lost feedback pipe would cause them.
    def _event(self, event):
        self.events.append(event)
        if self.event_error is not None:
            raise self.event_error
        if event["kind"] == "worker_finished":
            os.write(self.write_fd, worker_control.SHUTDOWN)

    # Each call owns one control pipe, as one spawned rank does; Control closes the read end.
    def _worker(self):
        read_fd, self.write_fd = os.pipe()
        try:
            with patch.dict(os.environ, {worker_control.PIPE_ENV: str(read_fd)}):
                return train._worker(self.args)
        finally:
            os.close(self.write_fd)

    # Successful training reports completion, then releases its group on the shutdown command.
    def test_success_destroys_group(self):
        self.assertEqual(self._worker(), 0)
        self.work.assert_called_once_with(self.args)
        self.assertIsInstance(self.args.worker_control, worker_control.Control)
        self.assertEqual([event["kind"] for event in self.events], ["worker_finished"])
        self.destroy.assert_called_once_with()
        self.abort.assert_not_called()

    # A worker that never joined a group must not attempt distributed teardown.
    def test_uninitialized_group_needs_no_cleanup(self):
        self.initialized.return_value = False
        self.assertEqual(self._worker(), 0)
        self.destroy.assert_not_called()
        self.abort.assert_not_called()

    # A training failure aborts communicators without a rendezvous; cancellation waits for the
    # shutdown command and destroys the group normally. The original exception survives both.
    def test_training_failure_aborts_and_interrupt_destroys_group(self):
        cases = ((ValueError("training failed"), self.abort, ["worker_failure", "note"]),
                 (KeyboardInterrupt(), self.destroy, ["worker_finished"]))
        for error, teardown, kinds in cases:
            with self.subTest(error=type(error).__name__):
                self.destroy.reset_mock()
                self.abort.reset_mock()
                self.events.clear()
                self.work.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    self._worker()
                self.assertIs(caught.exception, error)
                teardown.assert_called_once_with()
                self.assertEqual([event["kind"] for event in self.events], kinds)

    # Cleanup failure must remain actionable when it is the only failure, and still aborts.
    def test_cleanup_failure_after_success_is_error(self):
        self.destroy.side_effect = RuntimeError("NCCL cleanup failed")
        with self.assertRaisesRegex(TrlxError, "distributed cleanup failed: NCCL cleanup failed"):
            self._worker()
        self.abort.assert_called_once_with()

    # Secondary teardown and reporting errors cannot replace the original training failure;
    # they travel as notes on it.
    def test_original_failure_survives_cleanup_and_reporting_failures(self):
        self.abort.side_effect = RuntimeError("NCCL cleanup failed")
        for reporting_error in (None, OSError("log unavailable")):
            with self.subTest(reporting_error=reporting_error):
                original = ValueError("original training failure")
                self.work.side_effect = original
                self.event_error = reporting_error
                with self.assertRaises(ValueError) as caught:
                    self._worker()
                self.assertIs(caught.exception, original)
                notes = getattr(original, "__notes__", [])
                self.assertTrue(any("distributed communicator abort failed: NCCL cleanup failed" in note
                                    for note in notes), notes)
                expected_reporting = ["cannot report worker failure: log unavailable",
                                      "cannot report abort failure: log unavailable"] if reporting_error else []
                self.assertEqual([note for note in notes if note.startswith("cannot report")], expected_reporting)


class Shutdown(unittest.TestCase):
    # Exercise real pipe buffering and Python's final flush in isolated children.
    def test_broken_standard_streams_preserve_process_exit(self):
        script = """import io, sys
from trlx.train import _report_display_error
sys.stdin.read(1)
try:
    print('probe', file=getattr(sys, sys.argv[1]), flush=True)
except BrokenPipeError as error:
    log = io.BytesIO()
    _report_display_error(error, log, 'memory-run/log.txt')
    assert b'BrokenPipeError' in log.getvalue()
sys.exit(int(sys.argv[2]))
"""
        for stream_name, code in (("stdout", 0), ("stderr", 7)):
            with self.subTest(stream=stream_name):
                proc = subprocess.Popen(
                    [sys.executable, "-B", "-c", script, stream_name, str(code)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                try:
                    # The child waits until its output reader is certainly closed.
                    getattr(proc, stream_name).close()
                    proc.stdin.write(b"x")
                    proc.stdin.close()
                    self.assertEqual(proc.wait(timeout=60), code)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=10)
                    for stream in (proc.stdin, proc.stdout, proc.stderr):
                        stream.close()


if __name__ == "__main__":
    unittest.main()
