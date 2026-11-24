"""Operator-facing parsing and help, without executing any training or file writes."""

import contextlib
import io
import os
import signal
import types
import unittest
from unittest.mock import ANY, Mock, patch

from dataset.progress import Progress
from trlx import TrlxError, cancellation, cli, config, hardware, model, options, train


class Interface(unittest.TestCase):
    # Readiness is announced only after SIGINT can survive parsing/library imports.
    def test_worker_readiness_and_cancelled_exit(self):
        events = []
        connection = Mock(side_effect=events.append)

        # Simulate SIGINT arriving while dynamic command options load dependencies.
        def parse(argv):
            self.assertTrue(any(event["kind"] == "cancellation_ready" for event in events))
            os.kill(os.getpid(), signal.SIGINT)
            return types.SimpleNamespace(command="sft", _rank=0, func=run)

        # The worker consumes the retained request at its first safe boundary.
        def run(args):
            cancellation.checkpoint("prepared worker")
            self.fail("worker continued after cancellation")

        previous = signal.getsignal(signal.SIGINT)
        with patch.object(cli, "parse_args", side_effect=parse), patch.object(cli, "load_env"), \
                patch("trlx.feedback.connect", return_value=connection), \
                patch("trlx.feedback.configure_logging"), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["sft", "--_rank", "0"]), 130)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)
        connection.close.assert_called_once_with()

    # Retired prompt flags fail explicitly instead of silently skipping requested behavior.
    def test_verification_prompt_options_explain_removal(self):
        commands = [(["verify", "checkpoint", "--base", "base"], "--prompts")]
        commands += [([method], "--verify-prompts") for method in cli.METHODS]
        commands += [(["check", method], "--verify-prompts") for method in cli.METHODS]
        for command, flag in commands:
            with self.subTest(command=command):
                error = io.StringIO()
                with contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                    cli.parse_args([*command, flag, "prompts.jsonl"])
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(flag, error.getvalue())
                self.assertIn("prompt-based verification was removed", error.getvalue())
                help_output = io.StringIO()
                with contextlib.redirect_stdout(help_output), self.assertRaises(SystemExit):
                    cli.parse_args([*command, "--help"])
                self.assertNotIn(flag, help_output.getvalue())

    # Initialization has no task inputs; the settings filename is conventional.
    def test_init_needs_no_method(self):
        args = cli.parse_args(["init"])
        self.assertEqual(args.out, "run.toml")
        self.assertFalse(args.force)
        self.assertFalse(hasattr(args, "method"))

    # Explicit overwrite reaches the writer for the selected output path only.
    def test_init_force_is_forwarded(self):
        for flags, no_staging in (([], False), (["--no-staging"], True)):
            with self.subTest(no_staging=no_staging), patch.object(cli, "load_env"), \
                 patch("trlx.init_cmd.write", return_value=hardware.Hardware(8, ())) as write, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["init", "--force", "--out", "alternate.toml", *flags]), 0)
            write.assert_called_once_with("alternate.toml", force=True, no_staging=no_staging, progress=ANY)
            self.assertIsInstance(write.call_args.kwargs["progress"], Progress)

    # Force is an execution control even on commands with no destructive output work.
    def test_force_is_accepted_without_becoming_a_config_override(self):
        commands = [[method] for method in cli.METHODS]
        commands += [["check", method] for method in cli.METHODS]
        commands += [["init"], ["show", "runs/example"], ["verify", "checkpoint", "--base", "base"],
                     ["merge", "--base", "base", "--adapter", "adapter", "--out", "merged"],
                     ["replay-build", "--model", "model", "--prompts", "prompts.jsonl",
                      "--out", "replay.jsonl", "--max-tokens", "10"]]
        for command in commands:
            with self.subTest(command=command):
                args = cli.parse_args([*command, "--force"])
                self.assertTrue(args.force)
                self.assertNotIn("force", options.overrides(args))

    # Direct publication is independently selectable and never implies replacement permission.
    def test_no_staging_does_not_imply_force(self):
        for command in (["init"], ["verify", "checkpoint", "--base", "base"],
                        ["merge", "--base", "base", "--adapter", "adapter", "--out", "merged"],
                        ["replay-build", "--model", "model", "--prompts", "prompts.jsonl",
                         "--out", "replay.jsonl", "--max-tokens", "10"]):
            with self.subTest(command=command):
                args = cli.parse_args([*command, "--no-staging"])
                self.assertTrue(args.no_staging)
                self.assertFalse(args.force)
                self.assertNotIn("no_staging", options.overrides(args))

    # The spike threshold is a plain per-run argument, never a config override.
    def test_discard_threshold_is_cli_only(self):
        commands = [[method] for method in cli.METHODS] + [["check", method] for method in cli.METHODS]
        for command in commands:
            with self.subTest(command=command):
                args = cli.parse_args([*command, "--discard-grad-norm-above", "2.5"])
                self.assertEqual(args.discard_grad_norm_above, 2.5)
                self.assertFalse(any("discard" in key for key in options.overrides(args)))
                self.assertIsNone(cli.parse_args(command).discard_grad_norm_above)

    # Only finite positive limits are accepted; NaN or infinity is what a limit rejects.
    def test_discard_threshold_rejects_invalid_values(self):
        for value in ("0", "-1", "nan", "inf", "abc"):
            with self.subTest(value=value):
                error = io.StringIO()
                with contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                    cli.parse_args(["sft", "--discard-grad-norm-above", value])
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("--discard-grad-norm-above", error.getvalue())
                self.assertIn("finite positive number", error.getvalue())

    # Workers read only the snapshot, so the supervisor must put the flag on each worker's command.
    def test_spawn_passes_discard_threshold_to_workers(self):
        from trlx import launch

        for threshold, expected in ((None, None), (0.1, "0.1")):
            with self.subTest(threshold=threshold):
                collector = Mock()
                launch.spawn("sft", "config.toml", "single", ["0"], collector, discard_grad_norm_above=threshold)
                cmd = collector.spawn.call_args.args[0]
                if expected is None:
                    self.assertNotIn("--discard-grad-norm-above", cmd)
                else:
                    flag = cmd.index("--discard-grad-norm-above")
                    self.assertEqual(float(cmd[flag + 1]), threshold)
                    self.assertEqual(cli.parse_args(cmd[3:]).discard_grad_norm_above, threshold)

    # DeepSpeed steps from its own gradient copies, so discarding cannot be honoured there.
    def test_discard_threshold_rejected_with_deepspeed(self):
        cfg = types.SimpleNamespace(args=types.SimpleNamespace(deepspeed="ds.json"))
        with self.assertRaisesRegex(TrlxError, "--discard-grad-norm-above cannot be used with deepspeed"):
            train._check_discard_supported(types.SimpleNamespace(discard_grad_norm_above=1.0), cfg)
        train._check_discard_supported(types.SimpleNamespace(discard_grad_norm_above=None), cfg)
        plain = types.SimpleNamespace(args=types.SimpleNamespace(deepspeed=None))
        train._check_discard_supported(types.SimpleNamespace(discard_grad_norm_above=1.0), plain)

    # Every method supports the same minimal model/data invocation.
    def test_minimal_training_inputs(self):
        for method in cli.METHODS:
            with self.subTest(method=method):
                args = cli.parse_args([method, "--model", "org/model", "--dataset", "data.jsonl"])
                self.assertEqual(args.config, "run.toml")
                self.assertEqual(options.overrides(args), {
                    "model.path": "org/model", "dataset.source": "data.jsonl",
                })

    # Omitted argparse values cannot shadow persistent operator settings.
    def test_omitted_options_are_not_overrides(self):
        self.assertEqual(options.overrides(cli.parse_args(["sft"])), {})

    # Scalars, booleans, nullable fields and collections retain their config types.
    def test_typed_overrides(self):
        args = cli.parse_args([
            "sft", "--learning-rate", "1e-4", "--max-steps", "20", "--no-bf16",
            "--max-length", "None", "--lora-target-modules", "one", "--lora-target-modules", "two",
            "--lora-alpha", "16", "--lora-bias", "none", "--lora-adapter-bias",
            "--ranges", "loss", "0", "5", "--no-tui", "--no-verify", "--gpus", "all",
        ])
        values = options.overrides(args)
        self.assertEqual(values["learning_rate"], 1e-4)
        self.assertEqual(values["max_steps"], 20)
        self.assertIs(values["bf16"], False)
        self.assertEqual(values["max_length"], "None")
        self.assertEqual(values["peft.target_modules"], ["one", "two"])
        self.assertEqual(values["peft.lora_alpha"], 16)
        self.assertEqual(values["peft.bias"], "none")
        self.assertIs(values["peft.lora_bias"], True)
        self.assertEqual(values["ranges"], {"loss": [0, 5]})
        self.assertIs(values["run.verify"], False)
        self.assertIs(values["run.tui"], False)

    # The shell is the only quoting layer: text is literal, even with a leading quote.
    def test_strings_are_literal(self):
        values = options.overrides(cli.parse_args(["sft", "--eos-token", '"<end>', "--lr-scheduler-type", "123"]))
        self.assertEqual(values["eos_token"], '"<end>')
        self.assertEqual(values["lr_scheduler_type"], "123")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.parse_args(["sft", "--max-steps", "1.5"])

    # List fields repeat the flag with typed elements; a lone value on a str|list
    # union stays a string, and None resets a nullable list.
    def test_repeatable_lists(self):
        values = options.overrides(cli.parse_args([
            "dpo", "--loss-type", "sigmoid", "--loss-type", "bco_pair",
            "--loss-weights", "1.0", "--loss-weights", "0.5", "--label-names", "labels",
            "--lora-target-modules", "all-linear", "--lora-layers-to-transform", "3",
            "--lora-modules-to-save", "None",
        ]))
        self.assertEqual(values["loss_type"], ["sigmoid", "bco_pair"])
        self.assertEqual(values["loss_weights"], [1.0, 0.5])
        self.assertEqual(values["label_names"], ["labels"])
        self.assertEqual(values["peft.target_modules"], "all-linear")
        self.assertEqual(values["peft.layers_to_transform"], 3)
        self.assertEqual(values["peft.modules_to_save"], "None")
        repeated = options.overrides(cli.parse_args(
            ["sft", "--lora-layers-to-transform", "3", "--lora-layers-to-transform", "4"]))
        self.assertEqual(repeated["peft.layers_to_transform"], [3, 4])

    # Fixed tuples take positional tokens on one flag; pairs repeat per tuple.
    def test_tuple_options(self):
        values = options.overrides(cli.parse_args(["rloo", "--reward-clip-range", "-1", "1"]))
        self.assertEqual(values["reward_clip_range"], [-1.0, 1.0])
        values = options.overrides(cli.parse_args(
            ["sft", "--lora-layer-replication", "4", "8", "--lora-layer-replication", "2", "3"]))
        self.assertEqual(values["peft.layer_replication"], [[4, 8], [2, 3]])

    # Tables take KEY VALUE per occurrence; values are typed from their spelling.
    def test_table_options(self):
        values = options.overrides(cli.parse_args([
            "grpo", "--gradient-checkpointing-kwargs", "use_reentrant", "false",
            "--generation-kwargs", "top_k", "50", "--generation-kwargs", "repetition_penalty", "1.1",
            "--generation-kwargs", "stop", "text", "--generation-kwargs", "max_tokens", "None",
            "--lora-rank-pattern", ".*attn.*", "16", "--deepspeed", "ds.json",
        ]))
        self.assertEqual(values["gradient_checkpointing_kwargs"], {"use_reentrant": False})
        self.assertEqual(values["generation_kwargs"],
                         {"top_k": 50, "repetition_penalty": 1.1, "stop": "text", "max_tokens": None})
        self.assertEqual(values["peft.rank_pattern"], {".*attn.*": 16})
        self.assertEqual(values["deepspeed"], "ds.json")
        values = options.overrides(cli.parse_args(["sft", "--ranges", "loss", "0", "5", "--ranges", "kl", "-1", "2.5"]))
        self.assertEqual(values["ranges"], {"loss": [0, 5], "kl": [-1, 2.5]})

    # TOML arrays and tables are refused with the flat form named in the error, also
    # when the old form is the flag's only token or the token count is otherwise wrong.
    def test_structured_arguments_are_errors(self):
        for argv, expected in (
            (["sft", "--lora-target-modules", '["a","b"]'], "repeat the flag"),
            (["rloo", "--reward-clip-range", "[-1,1]", "1"], "--reward-clip-range LOW HIGH; not a TOML array"),
            (["rloo", "--reward-clip-range", "[-1, 1]"], "--reward-clip-range LOW HIGH; got 1"),
            (["rloo", "--reward-clip-range", "-1"], "--reward-clip-range LOW HIGH; got 1"),
            (["sft", "--lora-layer-replication", "[[4, 8]]"], "--lora-layer-replication START END; got 1"),
            (["sft", "--lora-layer-replication", "4"], "--lora-layer-replication START END; got 1"),
            (["rloo", "--reward-clip-range", "x", "1"], "expected float, got 'x'; takes 2 values on one flag"),
            (["grpo", "--generation-kwargs", "{top_k=50}", "x"], "KEY VALUE"),
            (["sft", "--gradient-checkpointing-kwargs", "{use_reentrant = false}"],
             "KEY VALUE, repeated per key, for example --gradient-checkpointing-kwargs top_k 50"),
            (["sft", "--lora-rank-pattern", '{".*attn.*" = 16}'], "KEY VALUE, repeated per key"),
            (["grpo", "--generation-kwargs", "top_k"], "--generation-kwargs top_p 0.9; got 1"),
            (["sft", "--ranges", "{loss=[0,5]}", "0", "5"], "METRIC LOW HIGH"),
            (["sft", "--ranges", "{loss = [0, 5]}"], "METRIC LOW HIGH, repeated per metric"),
            (["sft", "--ranges", "loss", "0"], "--ranges eval_loss 0 5; got 2"),
            (["sft", "--ranges", "loss", "low", "5"], "must be numbers"),
            (["sft", "--lora-target-modules", "None", "--lora-target-modules", "a"], "cannot be combined"),
        ):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as stderr, \
                    self.assertRaises(SystemExit):
                cli.parse_args(argv)
            self.assertIn(expected, stderr.getvalue())

    # Reward entries come from a flag family: each declaring flag starts an entry, its
    # modifiers follow it, and the entries keep the supplied order and config shape.
    def test_reward_flag_family_builds_entries(self):
        for argv, expected in (
            (["--reward", "json_valid", "--reward", "org/reward-model"], ["json_valid", "org/reward-model"]),
            (["--reward-regex", "<answer>(.*?)</answer>", "--reward-group", "1", "--reward-column", "answer"],
             [{"name": "regex", "args": {"pattern": "<answer>(.*?)</answer>", "group": 1, "column": "answer"}}]),
            (["--reward-regex", "\\d+"], [{"name": "regex", "args": {"pattern": "\\d+"}}]),
            (["--reward-match", "answer", "--reward-mode", "equals"],
             [{"name": "reference_match", "args": {"column": "answer", "mode": "equals"}}]),
            (["--reward-match", "answer", "--reward-mode", "fuzzy", "--reward-threshold", "0.8"],
             [{"name": "reference_match", "args": {"column": "answer", "mode": "fuzzy", "threshold": 0.8}}]),
            (["--reward-phrases", "--reward-required", "hello", "--reward-forbidden", "as an ai",
              "--reward-forbidden", "it depends"],
             [{"name": "phrases", "args": {"required": ["hello"], "forbidden": ["as an ai", "it depends"]}}]),
            (["--reward-json"], [{"name": "json_valid", "args": {}}]),
            (["--reward-json", "--reward-key", "a", "--reward-key", "b"],
             [{"name": "json_valid", "args": {"keys": ["a", "b"]}}]),
            (["--reward-length", "10", "50", "--reward-unit", "words"],
             [{"name": "length_window", "args": {"low": 10, "high": 50, "unit": "words"}}]),
            (["--reward-length", "10", "50", "--reward-unit", "tokens", "--reward-tokenizer", "tok"],
             [{"name": "length_window", "args": {"low": 10, "high": 50, "unit": "tokens", "tokenizer": "tok"}}]),
            (["--reward-judge", "judge.prompt", "--reward-judge-url", "http://judge/v1", "--reward-judge-model", "m",
              "--reward-judge-timeout", "5", "--reward-judge-retries", "1", "--reward-judge-concurrency", "2",
              "--reward-judge-api-key", "JUDGE_KEY", "--reward-judge-max-tokens", "16"],
             [{"name": "llm_judge", "args": {"rubric_file": "judge.prompt", "url": "http://judge/v1", "model": "m",
                                             "timeout": 5.0, "retries": 1, "concurrency": 2,
                                             "api_key": "JUDGE_KEY", "max_tokens": 16}}]),
            # Two rewards: the modifiers between declaring flags belong to the first.
            (["--reward-regex", "x", "--reward-weight", "-1.0", "--reward-json", "--reward-key", "k",
              "--reward", "json_valid"],
             [{"name": "regex", "args": {"pattern": "x"}, "weight": -1.0},
              {"name": "json_valid", "args": {"keys": ["k"]}}, "json_valid"]),
        ):
            with self.subTest(argv=argv):
                self.assertEqual(options.overrides(cli.parse_args(["grpo", *argv]))["rewards.funcs"], expected)

    # A weight is recorded only when given, so config supplies the 1.0 default; a
    # named reward with a weight becomes a table entry without args.
    def test_reward_weight_default_and_explicit(self):
        values = options.overrides(cli.parse_args([
            "rloo", "--reward", "json_valid", "--reward", "think_format_reward", "--reward-weight", "0.5",
            "--reward-match", "answer", "--reward-mode", "contains", "--reward-weight", "2",
        ]))["rewards.funcs"]
        self.assertEqual(values, ["json_valid", {"name": "think_format_reward", "weight": 0.5},
                                  {"name": "reference_match", "args": {"column": "answer", "mode": "contains"},
                                   "weight": 2.0}])
        self.assertNotIn("reward_weights", options.overrides(cli.parse_args(["rloo", "--reward", "json_valid"])))

    # A modifier belongs to the nearest preceding reward flag and must be one it
    # accepts; required modifiers and the factories' couplings are checked here too.
    def test_reward_modifier_adjacency_errors(self):
        for argv, expected in (
            (["--reward-group", "1"], ["--reward-group must follow the reward it modifies", "--reward-regex"]),
            (["--reward", "json_valid", "--reward-group", "1"],
             ["--reward-group does not apply to the reward declared by --reward", "--reward-weight"]),
            (["--reward-regex", "x", "--reward-mode", "equals"],
             ["--reward-mode does not apply to the reward declared by --reward-regex",
              "--reward-group, --reward-column, --reward-weight"]),
            (["--reward-regex", "x", "--reward-group", "1", "--reward-group", "2"],
             ["--reward-group is given twice for the reward declared by --reward-regex"]),
            (["--reward", "json_valid", "--reward-weight", "1", "--reward-weight", "2"],
             ["--reward-weight is given twice for the reward declared by --reward"]),
            (["--reward-regex", "x", "--reward-group", "1"], ["--reward-group N and --reward-column COL go together"]),
            (["--reward-match", "a"], ["--reward-match requires --reward-mode"]),
            (["--reward-match", "a", "--reward-mode", "fuzzy"], ["--reward-mode fuzzy requires --reward-threshold"]),
            (["--reward-length", "1", "2"], ["--reward-length requires --reward-unit"]),
            (["--reward-length", "1", "2", "--reward-unit", "tokens"], ["--reward-unit tokens requires --reward-tokenizer"]),
            (["--reward-length", "1", "2", "--reward-unit", "words", "--reward-tokenizer", "t"],
             ["--reward-unit words does not accept it"]),
            (["--reward-phrases"], ["--reward-phrases needs at least one --reward-required"]),
            (["--reward-judge", "r.prompt", "--reward-judge-url", "u"],
             ["--reward-judge requires --reward-judge-model, --reward-judge-timeout, --reward-judge-retries, "
              "--reward-judge-concurrency", "--reward-judge-api-key"]),
        ):
            with self.subTest(argv=argv), self.assertRaises(TrlxError) as caught:
                options.overrides(cli.parse_args(["grpo", *argv]))
            for fragment in expected:
                self.assertIn(fragment, str(caught.exception))

    # Modifier tokens are typed and constrained by argparse, naming the flag; a TOML
    # table on --reward names the flag form; --reward-weights is not an option.
    def test_reward_argparse_errors(self):
        for argv, expected in (
            (["--reward", '{name="json_valid"}'], "--reward-match answer --reward-mode equals"),
            (["--reward-mode", "nope"], "invalid choice"),
            (["--reward-unit", "chars"], "invalid choice"),
            (["--reward-regex", "x", "--reward-group", "one"], "invalid int value"),
            (["--reward-length", "1"], "expected 2 arguments"),
            (["--reward", "json_valid", "--reward-weight", "heavy"], "invalid float value"),
            (["--reward", "json_valid", "--reward-weights", "1.0"], "unrecognized arguments: --reward-weights"),
        ):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as stderr, \
                    self.assertRaises(SystemExit):
                cli.parse_args(["grpo", *argv])
            self.assertIn(expected, stderr.getvalue())
        for method in ("grpo", "rloo"):
            with contextlib.redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit):
                cli.parse_args([method, "--help"])
            option_rows = [line for line in stdout.getvalue().splitlines() if line.startswith("  --")]
            self.assertFalse([row for row in option_rows if row.startswith("  --reward-weights")])
            self.assertTrue([row for row in option_rows if row.startswith("  --reward-judge RUBRIC_FILE")])

    # Feature-disable switches reject settings that would otherwise be ignored.
    def test_conflicting_lora_and_replay_switches(self):
        for flags in (["--no-lora", "--lora-r", "8"],
                      ["--no-replay", "--replay-fraction", "0.2"]):
            with self.subTest(flags=flags), self.assertRaises(TrlxError):
                options.overrides(cli.parse_args(["sft", *flags]))

    # Preflight accepts the same overrides without a mandatory config positional.
    def test_check_inputs(self):
        args = cli.parse_args(["check", "dpo", "--config", "other.toml", "--model", "model",
                               "--dataset", "data.jsonl", "--preflight-rows", "8"])
        self.assertEqual(args.method, "dpo")
        self.assertEqual(args.config, "other.toml")
        self.assertEqual(options.overrides(args)["preflight.rows"], 8)

    # Method discovery respects preceding option values, including a model called sft and the
    # fixed token counts of KEY VALUE, METRIC LOW HIGH, and tuple options.
    def test_check_accepts_options_before_method(self):
        args = cli.parse_args(["check", "--config", "custom.toml", "--model", "sft",
                               "--learning-rate", "1e-5", "dpo", "--dataset", "data.jsonl"])
        self.assertEqual(args.method, "dpo")
        self.assertEqual(args.config, "custom.toml")
        self.assertEqual(options.overrides(args)["model.path"], "sft")
        args = cli.parse_args(["check", "--ranges", "loss", "0", "5", "--generation-kwargs", "top_k", "50",
                               "--lora-layer-replication", "4", "8", "grpo"])
        self.assertEqual(args.method, "grpo")
        values = options.overrides(args)
        self.assertEqual((values["ranges"], values["generation_kwargs"], values["peft.layer_replication"]),
                         ({"loss": [0, 5]}, {"top_k": 50}, [[4, 8]]))

    # Nullable boolean resets are distinct from both disabling and retaining config.
    def test_nullable_boolean_reset(self):
        for flags, expected in ((["--tf32"], True), (["--no-tf32"], False),
                                (["--tf32", "None"], "None"), (["--tf32", "false"], False)):
            with self.subTest(flags=flags):
                self.assertEqual(options.overrides(cli.parse_args(["sft", *flags]))["tf32"], expected)

    # Hidden worker arguments describe launch facts, not temporary user overrides.
    def test_worker_arguments_do_not_change_config(self):
        args = cli.parse_args(["sft", "--config", "snapshot.toml", "--_rank", "0", "--_strategy", "fsdp"])
        self.assertEqual(args._strategy, "fsdp")
        self.assertEqual(options.overrides(args), {})

    # After the full scan, actual parsing/rendering and q still precede weights and run writes.
    def test_quit_from_real_review_loads_no_model_or_run(self):
        from trlx.init_cmd import ASSESSMENT_DEFAULTS

        document = {
            "output_dir": "runs/untouched", "bf16": False,
            "model": {"path": "unloaded-model", "dtype": "float32"},
            "dataset": {"split": False, "dataset_train": "unread.jsonl"},
            "ranges": {"loss": [0, 5]},
            "assessment": dict(ASSESSMENT_DEFAULTS),
        }
        report = {"profile": {"train": {"rows": 3}, "eval": None}, "findings": [], "quality": None}
        for mode in ("--tui", "--no-tui"):
            with self.subTest(mode=mode), patch.object(cli, "load_env"), \
                 patch.dict(train.os.environ), patch.object(config, "_read_toml", return_value=document), \
                 patch.object(train.launch, "select_gpus", return_value=([0], 1)), \
                 patch.object(train.launch, "physical_ids", return_value=["synthetic-device"]), \
                 patch.object(train, "_assess", return_value=report) as assess, \
                 patch.object(model, "load_model", side_effect=AssertionError("loaded model")), \
                 patch.object(train.data_load, "load", side_effect=AssertionError("loaded dataset")), \
                 patch.object(train, "_create_run_dir", side_effect=AssertionError("allocated run")), \
                 patch.object(cli.sys, "stdin", io.StringIO("q\n")), \
                 contextlib.redirect_stdout(io.StringIO()) as stdout, \
                 contextlib.redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(cli.main(["sft", "--use-cpu", mode]), 0)
            assess.assert_called_once()
            self.assertIn("Training tuning settings:", stdout.getvalue())
            self.assertIn("--learning-rate 2e-05", stdout.getvalue())
            self.assertIn("Press Enter to continue or q to quit:", stdout.getvalue())
            self.assertIn("cancelled", stderr.getvalue())

    # All help paths exit before reading config, probing hardware, or loading models.
    def test_help_is_complete_and_side_effect_free(self):
        paths = [[], ["init"], ["show"], ["check"], ["merge"], ["verify"], ["replay-build"]]
        paths += [[method] for method in cli.METHODS]
        paths += [["check", method] for method in cli.METHODS]
        for path in paths:
            with self.subTest(path=path):
                output = io.StringIO()
                with patch.object(cli, "load_env", side_effect=AssertionError("loaded .env")), \
                     patch.object(config, "_read_toml", side_effect=AssertionError("read config")), \
                     patch.object(hardware, "inspect", side_effect=AssertionError("probed hardware")), \
                     patch.object(model, "load_model", side_effect=AssertionError("loaded model")), \
                     contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exit:
                    cli.main([*path, "--help"])
                self.assertEqual(exit.exception.code, 0)
                help_text = output.getvalue()
                self.assertIn("usage:", help_text)
                self.assertLessEqual(max(map(len, help_text.splitlines())), 120)
                if path and path[-1] in cli.METHODS:
                    for option in ("--model", "--dataset", "--learning-rate", "--lora-r", "--eval-fraction"):
                        self.assertIn(option, help_text)
                    self.assertIn("Library default", help_text)
                    self.assertNotIn("--_rank", help_text)
                    self.assertNotIn("Config: dataset.source", help_text)
                    if path[0] != "check":
                        self.assertIn("Press Enter to continue or q to quit", help_text)
                        self.assertIn("stdout", help_text)


class CommandProgress(unittest.TestCase):
    # Every public entrypoint must emit before its expensive operation and keep stdout clean.
    def test_every_command_announces_activity_before_work_and_reports_completion(self):
        commands = [([method], "trlx.train.run", 0) for method in cli.METHODS]
        commands += [
            (["init"], "trlx.init_cmd.write", hardware.Hardware(8, ())),
            (["show", "memory-run"], "trlx.show.show_lines", None),
            (["check", "sft"], "trlx.train.check", 0),
            (["verify", "checkpoint", "--base", "base"], "trlx.verify.run", types.SimpleNamespace(ok=True)),
            (["merge", "--base", "base", "--adapter", "adapter", "--out", "merged"], "trlx.merge.merge", None),
            (["replay-build", "--model", "model", "--prompts", "prompts.jsonl", "--out", "replay.jsonl",
              "--max-tokens", "10"], "trlx.replay_build.run", None),
        ]
        for argv, target, result in commands:
            with self.subTest(command=argv[0]):
                stderr, stdout = io.StringIO(), io.StringIO()
                label = f"trlx {argv[0]}"

                # Observe output at dispatch time so completion-only feedback cannot pass.
                def work(*args, **kwargs):
                    output = stderr.getvalue()
                    self.assertIn(f"{label}: starting", output)
                    if argv[0] in cli.METHODS:
                        self.assertNotIn(f"{label}: running {argv[0]}", output)
                        self.assertNotIn("loading command options", output)
                        self.assertNotIn("loading credentials", output)
                    else:
                        self.assertIn(f"{label}: running {argv[0]}", output)
                    self.assertNotIn(f"{label}: completed;", output)
                    progress = kwargs.get("progress", getattr(args[0], "progress", None))
                    self.assertIsInstance(progress, Progress)
                    return result

                with patch.object(cli, "load_env"), patch(target, side_effect=work) as operation, \
                     contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(stdout):
                    self.assertEqual(cli.main(argv), 0)
                operation.assert_called_once()
                self.assertIn(f"{label}: completed; elapsed", stderr.getvalue())
                self.assertNotIn("starting", stdout.getvalue())

    # Training and verification return failures without raising, so lifecycle must use their status.
    def test_nonzero_result_reports_failure_without_changing_exit_status(self):
        for argv, target, result, expected in (
            (["sft"], "trlx.train.run", 7, 7),
            (["verify", "checkpoint", "--base", "base"], "trlx.verify.run", types.SimpleNamespace(ok=False), 1),
        ):
            with self.subTest(command=argv[0]), patch.object(cli, "load_env"), \
                 patch(target, return_value=result), contextlib.redirect_stderr(io.StringIO()) as output:
                self.assertEqual(cli.main(argv), expected)
                self.assertIn(f"trlx {argv[0]}: failed; elapsed", output.getvalue())
                self.assertNotIn(f"trlx {argv[0]}: completed;", output.getvalue())

    # Shared worker logs need rank attribution from the first emitted line.
    def test_worker_feedback_identifies_rank(self):
        with patch.object(cli, "load_env"), patch("trlx.train.run", return_value=0), \
             contextlib.redirect_stderr(io.StringIO()) as output:
            self.assertEqual(cli.main(["sft", "--_rank", "3"]), 0)
        self.assertTrue(all(line.startswith("trlx sft rank 3:") for line in output.getvalue().splitlines()))

    # Importing dynamic trainer options can block before normal command dispatch starts.
    def test_startup_is_visible_before_dynamic_command_options_are_loaded(self):
        output = io.StringIO()

        # Stand in for the expensive parse boundary without importing a trainer.
        def parse(argv):
            self.assertEqual(argv, ["sft"])
            self.assertIn("trlx sft: starting", output.getvalue())
            self.assertNotIn("loading command options", output.getvalue())
            return types.SimpleNamespace(command="sft", _rank=None, func=lambda args: 0)

        with patch.object(cli, "parse_args", side_effect=parse) as parse_args, \
             patch.object(cli, "load_env"), contextlib.redirect_stderr(output):
            self.assertEqual(cli.main(["sft"]), 0)
        parse_args.assert_called_once()

    # Help must retain ordinary argparse output without execution threads or credentials reads.
    def test_help_starts_no_reporter(self):
        for argv in (["--help"], ["sft", "--help"], ["sft", "-h"]):
            with self.subTest(argv=argv), patch.object(cli, "Progress") as reporter, \
                 patch.object(cli, "load_env") as load_env, \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as caught:
                    cli.main(argv)
                self.assertEqual(caught.exception.code, 0)
                reporter.assert_not_called()
                load_env.assert_not_called()
                self.assertEqual(stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
