"""metrics.jsonl reader and callback, [ranges] cell evaluation, line renderer.

The reader targets the silent-failure case from PLAN Phase 4: a job still
writing leaves a partial last line, which must be skipped, while corruption
anywhere else must be an error naming the line.
"""

import json
import math
import pathlib
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from dataset.progress import Progress, stage
from trlx import TrlxError, metrics, ranges, render_lines


# A complete record with the given step and log dict.
def rec(step, log, eval=False, max_steps=100):
    return {"step": step, "max_steps": max_steps, "epoch": step / 50, "num_train_epochs": 2.0,
            "eval": eval, "time": 0.0, "log": log}


class MetricsCase(unittest.TestCase):
    # Keep file verification in repository-local scratch rather than real runs.
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent)
        self.dir = pathlib.Path(self._tmp.name)
        self.path = self.dir / metrics.FILENAME

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, text):
        self.path.write_text(text)
        return self.path


class Reader(MetricsCase):
    def test_partial_last_line_skipped(self):
        full = json.dumps(rec(1, {"loss": 1.0}))
        partial = json.dumps(rec(2, {"loss": 0.9}))[:-5]
        records = metrics.read(self.write(full + "\n" + partial))
        self.assertEqual([r["step"] for r in records], [1])

    def test_complete_last_line_without_newline_kept(self):
        full = json.dumps(rec(1, {"loss": 1.0}))
        records = metrics.read(self.write(full + "\n" + json.dumps(rec(2, {"loss": 0.9}))))
        self.assertEqual([r["step"] for r in records], [1, 2])

    def test_corrupt_middle_line_is_error(self):
        text = json.dumps(rec(1, {"loss": 1.0})) + "\n{bad\n" + json.dumps(rec(3, {"loss": 0.8})) + "\n"
        with self.assertRaises(TrlxError) as ctx:
            metrics.read(self.write(text))
        self.assertIn("line 2", str(ctx.exception))

    def test_missing_key_is_error(self):
        r = rec(1, {"loss": 1.0})
        del r["max_steps"]
        with self.assertRaises(TrlxError) as ctx:
            metrics.read(self.write(json.dumps(r) + "\n"))
        self.assertIn("missing max_steps", str(ctx.exception))

    # A complete but invalid final object must not disappear during resume cleanup.
    def test_malformed_complete_tail_is_error(self):
        with self.assertRaisesRegex(TrlxError, "missing"):
            metrics.read(self.write('{}'))

    def test_missing_file_is_error(self):
        with self.assertRaises(TrlxError):
            metrics.read(self.dir / "nope.jsonl")

    def test_blank_lines_ignored(self):
        records = metrics.read(self.write("\n" + json.dumps(rec(1, {"loss": 1.0})) + "\n\n"))
        self.assertEqual(len(records), 1)


class Record(MetricsCase):
    def state(self, step=5, epoch=0.1):
        return types.SimpleNamespace(global_step=step, max_steps=100, epoch=epoch, num_train_epochs=2)

    def test_train_record(self):
        r = metrics.record(self.state(), {"loss": 1.5, "epoch": 0.1}, 123.0)
        self.assertEqual(r["step"], 5)
        self.assertEqual(r["max_steps"], 100)
        self.assertFalse(r["eval"])
        # The trainer's dict is stored verbatim, epoch key included.
        self.assertEqual(r["log"], {"loss": 1.5, "epoch": 0.1})

    def test_eval_record_flagged(self):
        r = metrics.record(self.state(), {"eval_loss": 1.2, "epoch": 0.1}, 0.0)
        self.assertTrue(r["eval"])

    def test_epoch_none_before_training(self):
        self.assertEqual(metrics.record(self.state(epoch=None), {"loss": 1.0}, 0.0)["epoch"], 0.0)

    def test_callback_writes_readable_lines(self):
        cb = metrics.callback_class()(self.dir)
        cb.on_log(None, self.state(step=1), None, logs={"loss": 2.0})
        cb.on_log(None, self.state(step=2), None, logs={"eval_loss": 1.0})
        cb.on_train_end(None, self.state(step=2), None)
        records = metrics.read(self.path)
        self.assertEqual([(r["step"], r["eval"]) for r in records], [(1, False), (2, True)])

    # The discard flag is top-level and present only when true; the trainer dict stays verbatim.
    def test_discarded_record(self):
        plain = metrics.record(self.state(), {"loss": 1.5, "grad_norm": 9.0}, 0.0)
        self.assertNotIn("discarded", plain)
        marked = metrics.record(self.state(), {"loss": 1.5, "grad_norm": 9.0}, 0.0, discarded=True)
        self.assertIs(marked["discarded"], True)
        self.assertEqual(marked["log"], {"loss": 1.5, "grad_norm": 9.0})

    # The bound trainer's decision marks only training records, which carry grad_norm.
    def test_callback_marks_discarded_training_record_only(self):
        cb = metrics.callback_class()(self.dir)
        trainer = types.SimpleNamespace(step_discarded=True)
        cb.bind(trainer)
        cb.on_log(None, self.state(step=1), None, logs={"loss": 2.0, "grad_norm": float("nan")})
        cb.on_log(None, self.state(step=1), None, logs={"eval_loss": 1.0})
        trainer.step_discarded = False
        cb.on_log(None, self.state(step=2), None, logs={"loss": 1.9, "grad_norm": 0.3})
        cb.on_train_end(None, self.state(step=2), None)
        records = metrics.read(self.path)
        self.assertEqual([r.get("discarded", False) for r in records], [True, False, False])
        self.assertTrue(math.isnan(records[0]["log"]["grad_norm"]))

    # Only the writer's own spelling is accepted.
    def test_reader_rejects_non_true_discarded(self):
        r = rec(1, {"loss": 1.0})
        r["discarded"] = False
        with self.assertRaisesRegex(TrlxError, "line 1: 'discarded' must be true"):
            metrics.read(self.write(json.dumps(r) + "\n"))

    # A decay run's trainer exposes the weight it applied last; loss records carry it,
    # the summary record and the records of other trainers do not.
    def test_callback_records_masked_loss_weight(self):
        cb = metrics.callback_class()(self.dir)
        trainer = types.SimpleNamespace(applied_masked_loss_weight=0.2)
        cb.bind(trainer)
        cb.on_log(None, self.state(step=1), None, logs={"loss": 2.0})
        trainer.applied_masked_loss_weight = 0.0
        cb.on_log(None, self.state(step=1), None, logs={"eval_loss": 1.0})
        cb.on_log(None, self.state(step=1), None, logs={"train_runtime": 3.0})
        cb.bind(types.SimpleNamespace())
        cb.on_log(None, self.state(step=2), None, logs={"loss": 1.9})
        cb.on_train_end(None, self.state(step=2), None)
        records = metrics.read(self.path)
        self.assertEqual([r.get("masked_loss_weight") for r in records], [0.2, 0.0, None, None])
        self.assertNotIn("masked_loss_weight", records[2])

    # The display formats the field as a number; any other value is not the writer's.
    def test_reader_rejects_non_numeric_masked_loss_weight(self):
        for value in (True, "0.2", None):
            r = rec(1, {"loss": 1.0})
            r["masked_loss_weight"] = value
            with self.subTest(value=value), self.assertRaisesRegex(TrlxError, "line 1: 'masked_loss_weight' must be"):
                metrics.read(self.write(json.dumps(r) + "\n"))

    # A full disk after opening the log is still an actionable metrics-path error.
    def test_callback_write_failure_names_metrics(self):
        cb = metrics.callback_class()(self.dir)
        cb._file = Mock()
        cb._file.write.side_effect = OSError("disk full")
        with self.assertRaisesRegex(TrlxError, "metrics.jsonl.*disk full"):
            cb.on_log(None, self.state(step=1), None, logs={"loss": 2.0})


class Activity(unittest.TestCase):
    # Counts and checkpoint notices must reflect trainer events without changing control flags.
    def test_resume_steps_evaluation_batches_and_save_notices_follow_trainer_events(self):
        clock = Mock(return_value=0.0)
        lines = []
        progress = Progress("trlx sft rank 0", emit=lines.append, clock=clock)
        args = types.SimpleNamespace(output_dir="memory-run")
        state = types.SimpleNamespace(global_step=5, max_steps=10, is_world_process_zero=True)
        control = types.SimpleNamespace(should_evaluate=True, should_save=True)
        original_control = vars(control).copy()
        with stage(progress, "training", unit="steps") as activity:
            callback = metrics.activity_callback_class()(activity)
            clock.return_value = 1.0
            callback.on_train_begin(args, state, control)
            self.assertIn("5/10 steps", lines[-1])
            state.global_step = 6
            clock.return_value = 2.0
            callback.on_step_end(args, state, control)
            self.assertIn("evaluation scheduled after step 6", "\n".join(lines))
            self.assertIn("checkpoint save scheduled after step 6", lines[-1])
            self.assertNotIn("checkpoint saved", "\n".join(lines))
            clock.return_value = 3.0
            callback.on_prediction_step(args, state, control)
            clock.return_value = 4.0
            callback.on_prediction_step(args, state, control)
            self.assertIn("evaluating; 2 batches", lines[-1])
            self.assertNotIn("/", lines[-1])
            clock.return_value = 14.0
            progress.waiting()
            self.assertIn("waiting: evaluating; 2 batches", lines[-1])
            self.assertIn("last measured progress 10.0s ago", lines[-1])
            callback.on_evaluate(args, state, control)
            self.assertIn("evaluation completed at step 6", lines[-1])
            clock.return_value = 24.0
            progress.waiting()
            self.assertIn("waiting: training; 6/10 steps", lines[-1])
            self.assertIn("last measured progress 22.0s ago", lines[-1])
            with patch("pathlib.Path.is_dir", return_value=True):
                callback.on_save(args, state, control)
            self.assertIn("checkpoint saved: memory-run/checkpoint-6", lines[-1])
            state.is_world_process_zero = False
            before = list(lines)
            callback.on_save(args, state, control)
            self.assertEqual(lines, before)
            state.is_world_process_zero = True
            with patch("pathlib.Path.is_dir", return_value=False), self.assertRaisesRegex(TrlxError, "checkpoint-6.*missing"):
                callback.on_save(args, state, control)
        self.assertEqual(vars(control), original_control)

    # Trainer failure must not leave a stale evaluation stage active during outer cleanup.
    def test_failed_evaluation_closes_once_and_restores_training_stage(self):
        clock = Mock(return_value=0.0)
        lines = []
        progress = Progress("trlx sft rank 0", emit=lines.append, clock=clock)
        with stage(progress, "training", total=10, unit="steps") as activity:
            callback = metrics.activity_callback_class()(activity)
            callback.on_prediction_step(None, None, None)
            error = ValueError("evaluation failed")
            callback.close((type(error), error, None))
            self.assertIn("evaluating; 1 batches; failed", lines[-1])
            before = list(lines)
            callback.close()
            self.assertEqual(lines, before)
            clock.return_value = 10.0
            progress.waiting()
            self.assertIn("waiting: training; 0/10 steps", lines[-1])


class Evaluate(unittest.TestCase):
    RANGES = {"loss": (0.0, 2.0), "eval_loss": (0.0, 2.0)}

    def records(self):
        return [
            rec(1, {"loss": 1.0}),
            rec(2, {"eval_loss": 1.5}, eval=True),
            rec(3, {"loss": 2.5}),
            rec(4, {"eval_loss": 1.2}, eval=True),
        ]

    def test_change_skips_rows_lacking_the_metric(self):
        rows = ranges.evaluate(self.records(), self.RANGES)
        loss = [r.cells["loss"] for r in rows]
        self.assertEqual([c.value for c in loss], [1.0, None, 2.5, None])
        # Row 3's change is against row 1, the previous row that logged loss.
        self.assertEqual([c.change for c in loss], [None, None, 1.5, None])
        eval_loss = [r.cells["eval_loss"] for r in rows]
        self.assertAlmostEqual(eval_loss[3].change, -0.3)

    def test_out_of_range_marked(self):
        rows = ranges.evaluate(self.records(), self.RANGES)
        self.assertEqual([r.cells["loss"].out_of_range for r in rows], [False, False, True, False])
        self.assertTrue(rows[1].eval)

    def test_metric_not_in_ranges_is_not_a_column(self):
        rows = ranges.evaluate([rec(1, {"loss": 1.0, "grad_norm": 3.0})], {"loss": (0.0, 2.0)})
        self.assertEqual(list(rows[0].cells), ["loss"])

    def test_parse_rejects_bad_shapes(self):
        with self.assertRaises(TrlxError):
            ranges.parse("x.toml", {})
        with self.assertRaises(TrlxError):
            ranges.parse("x.toml", {"loss": [1, 0]})
        self.assertEqual(ranges.parse("x.toml", {"loss": [0, 5]}), {"loss": (0.0, 5.0)})


class Lines(unittest.TestCase):
    def test_marks_and_blanks(self):
        table = {"loss": (0.0, 2.0), "eval_loss": (0.0, 2.0)}
        rows = ranges.evaluate([rec(1, {"loss": 1.0}), rec(2, {"eval_loss": 3.0}, eval=True),
                                rec(3, {"loss": 0.5})], table)
        text = render_lines.render(rows, table)
        lines = text.split("\n")
        self.assertEqual(len(lines), 4)
        self.assertIn("loss", lines[0])
        self.assertIn("1/100", lines[1])
        self.assertIn("eval", lines[2])
        self.assertIn("3.000!", lines[2])
        self.assertIn("-0.500", lines[3])
        # A metric absent from a record renders blank, never "None".
        self.assertNotIn("None", text)

    # A discarded step's row carries the mark in fixed and streaming displays.
    def test_discarded_row_marked(self):
        table = {"loss": (0.0, 2.0), "eval_loss": (0.0, 2.0)}
        discarded = rec(2, {"loss": 0.9})
        discarded["discarded"] = True
        records = [rec(1, {"loss": 1.0}), discarded]
        rows = ranges.evaluate(records, table)
        self.assertEqual([r.discarded for r in rows], [False, True])
        lines = render_lines.render(rows, table).split("\n")
        self.assertNotIn(render_lines.DISCARDED_MARK, lines[1])
        self.assertTrue(lines[2].endswith(render_lines.DISCARDED_MARK))
        output = []
        stream = render_lines.Stream(table, output.append, ("loss", "eval_loss"))
        for record, row in zip(records, rows):
            stream.record(record, row)
        self.assertNotIn(render_lines.DISCARDED_MARK, output[1])
        self.assertTrue(output[-1].endswith(render_lines.DISCARDED_MARK))


class StreamingLines(unittest.TestCase):
    # Evaluate full history outside the renderer, as the supervisor does on resume: retained
    # records are observed for deltas and baselines but never rendered again.
    def display(self, records, table, width=120, skip=0):
        output = []
        stream = render_lines.Stream(table, output.append, ("loss", "eval_loss"), width=width)
        for record in records[:skip]:
            stream.observe(record)
        rows = ranges.evaluate(records, table)
        for record, row in zip(records[skip:], rows[skip:]):
            stream.record(record, row)
        return stream, output

    # The heading is the column-label row. Both losses always have columns; another configured
    # metric appears only when a record carries it; a phase change repeats the heading, and the
    # carried evaluation loss shows its measurement step under eval_step.
    def test_present_columns_and_phase_headings(self):
        table = {"loss": (0, 2), "eval_loss": (0, 2), "grad_norm": (0, 1)}
        _, output = self.display([rec(1, {"loss": 1.0}),
                                  rec(2, {"eval_loss": 3.0}, eval=True)], table)
        self.assertEqual(len(output), 4)
        heading = output[0].split()
        self.assertEqual(heading[:4], ["step", "epoch", "%", "eval_step"])
        self.assertIn("train_loss", heading)
        self.assertIn("eval_loss", heading)
        self.assertIn("1/100", output[1])
        self.assertIn("1.000", output[1])
        self.assertEqual(output[2], output[0])
        self.assertRegex(output[3], r"^\s*2/100\s+0\.04/2\.00\s+2%\s+2\s")
        self.assertIn("3.000!", output[3])
        self.assertNotIn("grad_norm", "\n".join(output))

    # A decaying masked_loss_weight is a column of its own on the training and evaluation
    # rows that carry it, at three decimals and without a Change column; a zero is shown.
    def test_masked_loss_weight_column(self):
        table = {"loss": (0, 2), "eval_loss": (0, 2)}
        records = [rec(1, {"loss": 1.0, "learning_rate": 1e-4}), rec(2, {"eval_loss": 1.5}, eval=True)]
        # Wide enough for one column group, so the column's place in the row is visible.
        _, plain = self.display(records, table, width=200)
        self.assertNotIn("mask_weight", "\n".join(plain))
        records[0]["masked_loss_weight"] = 0.15
        records[1]["masked_loss_weight"] = 0.0
        _, output = self.display(records, table, width=200)
        heading = output[0].split()
        self.assertEqual(heading[heading.index("learning_rate") + 1], "mask_weight")
        self.assertEqual(output[1].split()[-1], "0.150")
        self.assertEqual(output[2], output[0])
        self.assertEqual(output[3].split()[-1], "0.000")
        # One value column: the row has exactly one more field than the same row without it.
        self.assertEqual(len(output[1].split()), len(plain[1].split()) + 1)

    # Headings return after unrelated feedback and after twenty uninterrupted rows.
    def test_repeats_headings_after_twenty_rows_and_interrupt(self):
        table = {"loss": (0, 2)}
        records = [rec(step, {"loss": 1.0}) for step in range(1, 22)]
        stream, output = self.display(records, table)
        headings = [i for i, line in enumerate(output) if line == output[0]]
        self.assertEqual(headings, [0, 21])
        self.assertEqual(len(output), 23)
        stream.interrupt()
        record = rec(22, {"loss": 1.0})
        stream.record(record, ranges.evaluate([*records, record], table)[-1])
        self.assertEqual(output[-2], output[0])
        self.assertIn("22/100", output[-1])

    # A new configured metric cannot silently shift values under an old heading.
    def test_columns_change_repeats_headings(self):
        table = {"loss": (0, 2), "grad_norm": (0, 1)}
        _, output = self.display([rec(1, {"loss": 1.0}),
                                  rec(2, {"loss": 0.5, "grad_norm": 0.1})], table, width=160)
        self.assertEqual(len(output), 4)
        self.assertNotIn("grad_norm", output[0])
        self.assertNotIn("grad_norm", output[1])
        self.assertTrue(output[2].startswith(output[0]))
        self.assertIn("grad_norm", output[2])
        self.assertIn("-0.500", output[3])
        self.assertIn("0.100", output[3])

    # Wrapped groups repeat progress and headings on every row; they never clip a metric
    # name/value. A group never splits a metric from its change and baseline columns.
    def test_narrow_terminal_groups_keep_names_and_values(self):
        table = {"loss": (0, 2), "mean_token_accuracy": (0, 1), "grad_norm": (0, 1)}
        _, output = self.display([rec(1, {"loss": 1.0, "mean_token_accuracy": 0.8,
                                            "grad_norm": 0.125})], table, width=90)
        groups = [line for line in output if line.startswith("Training metrics (")]
        self.assertEqual(groups, [f"Training metrics ({index}/3):" for index in (1, 2, 3)])
        self.assertEqual(len(output), 9)
        text = "\n".join(output)
        self.assertIn("tok_acc", text)
        self.assertIn("0.800", text)
        self.assertIn("0.125", text)
        self.assertEqual(sum("1/100" in line for line in output), 3)
        for line in output:
            self.assertLessEqual(len(line), 90)
        self.assertEqual(output[7].split()[4:], ["tok_acc", "Change", "grad_norm", "Change"])
        self.assertEqual(output[8].split()[3:], ["0.800", "0.125"])

    # Summary fields are useful even when none are configured as table metrics.
    def test_final_summary_keeps_all_recorded_fields(self):
        record = rec(100, {"train_runtime": 123.4567, "train_loss": 1.25,
                           "train_samples_per_second": 2.6, "epoch": 2.0})
        _, output = self.display([record], {"loss": (0, 2)})
        self.assertEqual(output, ["Training summary:", "  train_runtime: 123.4567",
                                  "  train_loss: 1.25", "  train_samples_per_second: 2.6",
                                  "  epoch: 2.0"])

    # Unconfigured ordinary logs must not produce progress-only metric rows.
    def test_no_metrics_produces_no_blank_row(self):
        _, output = self.display([rec(1, {"learning_rate": 0.0001})], {"loss": (0, 2)})
        self.assertEqual(output, [])

    # Hidden historical records still supply the delta and baseline for the first visible resumed row.
    def test_resume_retains_history_without_replaying_old_rows(self):
        _, output = self.display([rec(1, {"loss": 1.0}), rec(2, {"loss": 0.5})],
                                 {"loss": (0, 2)}, skip=1)
        self.assertEqual(len(output), 2)
        self.assertNotIn("1/100", "\n".join(output))
        self.assertIn("2/100", output[-1])
        self.assertEqual(output[-1].split()[3:], ["0.500", "-0.500", "-0.500"])


if __name__ == "__main__":
    unittest.main()
