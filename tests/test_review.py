"""Startup review correctness without models, datasets, GPUs, or run writes."""

import contextlib
import copy
import io
import shlex
import types
import unittest
from unittest.mock import patch

from dataset.progress import Progress
from trlx import TrlxError, cli, config, options, review


# Real config constructors resolve library defaults on CPU using in-memory inputs.
def configuration(method="sft", extra=None):
    document = {
        "output_dir": "runs/example", "use_cpu": True, "bf16": False,
        "model": {"path": "example-model", "dtype": "float32"},
        "dataset": {"split": True, "dataset": "data.jsonl", "eval_fraction": 0.1},
        "ranges": {"loss": [0, 5]},
    }
    if method in {"grpo", "rloo"}:
        document.update(per_device_train_batch_size=8, num_generations_eval=1,
                        rewards={"funcs": ["json_valid"]})
    if method == "distillation":
        document["teacher"] = {"path": "example-teacher", "dtype": "float32"}
    document.update(extra or {})
    return config.from_document(document, method)


# Extract only complete override fragments, leaving explanatory comments out.
def arguments(text):
    return [line.split("   #", 1)[0].rstrip() for line in text.splitlines() if line.startswith("--")]


class Rendering(unittest.TestCase):
    # The review exposes membership selection and its effective data seed only where applicable.
    def test_random_eval_selection_and_seed_are_visible(self):
        cfg = configuration(extra={"data_seed": 0, "dataset": {
            "split": True, "dataset": "data.jsonl", "eval_fraction": .1, "shuffle_eval_data": True}})
        fragments = arguments(review.render(cfg, width=120))
        self.assertIn("--shuffle-eval-data", fragments)
        self.assertIn("--data-seed 0", fragments)
        separate = configuration(extra={"dataset": {"split": False, "dataset_train": "data.jsonl"}})
        self.assertNotIn("shuffle-eval-data", review.render(separate, width=120))

    # All trainer registries are exercised; no model source may be consulted.
    def test_method_selection_and_every_fragment_parses(self):
        expected = {"sft": "--assistant-only-loss", "dpo": "--beta", "kto": "--desirable-weight",
                    "reward": "--center-rewards-coefficient", "grpo": "--scale-rewards",
                    "rloo": "--reward-clip-range", "distillation": "--teacher-dtype"}
        for method in cli.METHODS:
            with self.subTest(method=method):
                cfg = configuration(method)
                before = copy.deepcopy(cfg.document)
                output = review.render(cfg, width=120)
                fragments = arguments(output)
                keys = set()
                for fragment in fragments:
                    parsed = cli.parse_args([method, *shlex.split(fragment)])
                    keys.update(options.overrides(parsed))
                self.assertEqual(before, cfg.document)
                positive = output.replace("--no-", "--")
                self.assertIn(expected[method], positive)
                if method != "sft":
                    self.assertNotIn("--assistant-only-loss", positive)
                if method != "kto":
                    self.assertNotIn("--desirable-weight", positive)
                if method != "distillation":
                    self.assertNotIn("--teacher", positive)
                self.assertIn("learning_rate", keys)
                self.assertIn("num_train_epochs", keys)
                self.assertNotIn("fsdp", keys)

    # Configured operational controls must stay hidden for every trainer, not just SFT.
    def test_operational_settings_are_hidden_for_every_method(self):
        operational = {
            "run": {"gpus": "all", "strategy": "auto", "tui": False, "verify": True},
            "model": {"path": "example-model", "dtype": "float32",
                      "trust_remote_code": False, "attn_implementation": "sdpa"},
            "run_name": "example-run", "logging_steps": 3, "report_to": [],
            "save_strategy": "steps", "save_steps": 9, "save_total_limit": 2,
            "dataloader_num_workers": 0, "dataloader_pin_memory": True,
            "disable_tqdm": True, "push_to_hub": False,
        }
        hidden = {
            "gpus", "strategy", "tui", "verify", "model", "trust-remote-code",
            "attn-implementation", "dataset", "split", "dataset-eval", "output-dir",
            "run-name", "logging-steps", "report-to", "save-strategy", "save-steps",
            "save-total-limit", "dataloader-num-workers", "dataloader-pin-memory",
            "disable-tqdm", "push-to-hub", "verify-prompts", "teacher",
            "vllm-server-base-url", "vllm-server-host", "vllm-server-port",
            "vllm-server-timeout", "preflight-rows", "offpolicy-logp-per-token",
        }
        for method in cli.METHODS:
            with self.subTest(method=method):
                extra = copy.deepcopy(operational)
                if method in {"grpo", "rloo"}:
                    extra["vllm_server_base_url"] = "http://localhost:8000"
                if method in {"dpo", "kto"}:
                    extra["preflight"] = {"rows": 8, "offpolicy_logp_per_token": -5.0}
                cfg = configuration(method, extra)
                before = copy.deepcopy(cfg.document)
                output = review.render(cfg)
                shown = {shlex.split(line)[0].removeprefix("--").removeprefix("no-")
                         for line in arguments(output)}
                self.assertFalse(shown & hidden, shown & hidden)
                self.assertIn("learning-rate", shown)
                self.assertIn("dtype", shown)
                self.assertTrue(output.startswith("Training tuning settings:\n"))
                self.assertEqual(before, cfg.document)

    # Actual precedence and post-init defaults supply displayed values, not metadata defaults.
    def test_resolved_defaults_overrides_and_following_intervals(self):
        doc = configuration().document
        doc["learning_rate"] = 0.02
        doc["methods"] = {"sft": {"learning_rate": 0.003, "eval_strategy": "steps", "logging_steps": 7}}
        with patch.object(config, "_read_toml", return_value=doc):
            cfg = config.load("memory.toml", "sft", overrides={"learning_rate": 0.004})
        shown = arguments(review.render(cfg))
        self.assertIn("--learning-rate 0.004", shown)
        self.assertIn("--eval-steps 7", shown)
        self.assertNotIn("--save-steps 7", shown)
        self.assertIn("--gradient-checkpointing", shown)
        self.assertIn("--loss-type chunked_nll", shown)

    # One comment column serves every row and its wrapped continuations. An argument too
    # long to leave a readable comment beside it does not set that column: it is whole on
    # its own line, its comment starts on the next line, and every comment stays inside
    # the terminal width.
    def test_comment_alignment_and_no_value_truncation(self):
        name = "a deliberately long end token with spaces " * 3
        cfg = configuration(extra={"eos_token": name})
        output = review.render(cfg, width=80)
        lines = output.splitlines()
        columns = {line.index("#") for line in lines if "#" in line}
        self.assertEqual(len(columns), 1)
        self.assertIn(shlex.quote(name), output)
        self.assertGreater(len(lines), len(arguments(output)))
        long_line = lines.index("--eos-token " + shlex.quote(name))
        self.assertTrue(lines[long_line + 1].lstrip().startswith("# "))
        self.assertTrue(all(len(line) <= 80 for line in lines if "#" in line))

    # A wide terminal has room for a long argument beside its comment, but the argument
    # would push every other comment away from its own argument. The comment column stays
    # within the fixed limit at any width.
    def test_long_argument_never_widens_the_comment_gap(self):
        pattern = r".*\.language_model\..*(proj(_[abz]|_qkv)?|weight(_up|_down)?|shared_expert_gate)"
        cfg = configuration(extra={"peft": {"r": 16, "lora_alpha": 16, "target_modules": pattern}})
        for width in (80, 120, 166, 300):
            with self.subTest(width=width):
                lines = review.render(cfg, width=width).splitlines()
                columns = {line.index("#") for line in lines if "#" in line}
                self.assertEqual(len(columns), 1)
                self.assertLessEqual(columns.pop(), 43)
                long_line = lines.index("--lora-target-modules " + shlex.quote(pattern))
                self.assertTrue(lines[long_line + 1].lstrip().startswith("# "))

    # Disabled schedules and features cannot advertise controls that do nothing.
    def test_inactive_settings_are_hidden(self):
        cfg = configuration(extra={"max_steps": 12, "save_strategy": "epoch", "save_steps": 8,
                                   "packing_strategy": "bfd", "gradient_checkpointing": False,
                                   "gradient_checkpointing_kwargs": {"use_reentrant": False}, "data_seed": "None"})
        shown = arguments(review.render(cfg))
        self.assertIn("--max-steps 12", shown)
        for prefix in ("--num-train-epochs", "--eval-steps", "--per-device-eval-batch-size",
                       "--save-steps", "--packing-strategy", "--metric-for-best-model",
                       "--gradient-checkpointing-kwargs", "--data-seed"):
            self.assertFalse(any(line.startswith(prefix + " ") for line in shown), prefix)

    # LoRA set values and shell-sensitive text must round-trip through the real parser.
    def test_lora_collections_and_shell_quoting(self):
        token = "end's token $(not-a-command) # quoted"
        cfg = configuration(extra={"peft": {"r": 12, "target_modules": ["one", "two"]},
                                   "eos_token": token})
        parsed_values = {}
        for fragment in arguments(review.render(cfg)):
            parsed_values.update(options.overrides(cli.parse_args(["sft", *shlex.split(fragment)])))
        self.assertEqual(parsed_values["peft.r"], 12)
        self.assertEqual(set(parsed_values["peft.target_modules"]), {"one", "two"})
        self.assertEqual(parsed_values["eos_token"], token)
        self.assertIn("peft.lora_dropout", parsed_values)

    # Auto generation values belong to workers, not the supervisor's world size.
    def test_automatic_generation_and_dataset_dependent_values(self):
        cfg = configuration("grpo")
        self.assertIsNotNone(cfg.args.generation_batch_size)
        output = review.render(cfg)
        self.assertIn("--generation-batch-size None", output)
        self.assertIn("--steps-per-generation None", output)
        self.assertIn("Automatic:", output)
        sft = review.render(configuration())
        self.assertIn("--completion-only-loss None", sft)
        self.assertIn("prompt/completion", sft)

    # A trlx-owned setting is explained without producing a rejected override.
    def test_forced_settings_are_comments(self):
        cfg = configuration(extra={"replay": {"dataset": "replay.jsonl", "fraction": 0.2, "kl_coef": 0.1}})
        output = review.render(cfg, width=160)
        self.assertNotIn("--loss-type", output)
        self.assertIn("loss_type = 'nll'; set by trlx", output)
        self.assertIn("--replay-kl-coef 0.1", output)
        self.assertIn("--replay-fraction 0.2", output)
        self.assertNotIn("--replay-dataset", output)
        policy = review.render(configuration("grpo"), width=160)
        self.assertNotIn("--use-vllm", policy)
        self.assertNotIn("vllm_mode", policy)

    # Real sensitive fields and nested endpoint credentials must never reach stdout.
    def test_redaction_preserves_nonsecret_token_settings(self):
        cfg = configuration(extra={"hub_token": "private-hub-secret", "eos_token": "<end>"})
        output = review.render(cfg)
        self.assertNotIn("private-hub-secret", output)
        self.assertNotIn("--hub-token", output)
        self.assertIn("--eos-token", output)
        with patch.object(config, "_read_prompt", return_value="Operator-authored judging rubric."):
            cfg = configuration("grpo", {"rewards": {"funcs": [
                {"name": "llm_judge", "args": {"api_key": "private-key", "rubric_file": "judge.prompt",
                                               "url": "https://u:private-pass@host/v1?token=private-token"}}
            ]}})
        output = review.render(cfg)
        for secret in ("private-key", "private-pass", "private-token"):
            self.assertNotIn(secret, output)
        self.assertIn("--reward:", output)
        self.assertIn("<redacted>", output)

    # Deliberately selected advanced tuning stays visible when explicitly configured.
    def test_explicit_advanced_setting_is_included(self):
        shown = arguments(review.render(configuration(extra={"adam_beta2": 0.95})))
        self.assertIn("--adam-beta2 0.95", shown)

    # Explicit infrastructure dictionaries cannot expand the tuning review.
    def test_nested_infrastructure_is_hidden(self):
        output = review.render(configuration(extra={"accelerator_config": {}}), width=160)
        self.assertNotIn("--accelerator-config", output)
        self.assertNotIn("dispatch_batches", output)

    # bool|string options require a value, unlike genuine boolean switches.
    def test_mixed_boolean_union_uses_a_value(self):
        for value in (True, False):
            with self.subTest(value=value):
                output = review.render(configuration(extra={"peft": {"init_lora_weights": value}}))
                fragment = next(line for line in arguments(output) if line.startswith("--lora-init-lora-weights "))
                self.assertEqual(fragment, "--lora-init-lora-weights " + str(value).lower())
                parsed = cli.parse_args(["sft", *shlex.split(fragment)])
                self.assertIs(options.overrides(parsed)["peft.init_lora_weights"], value)

    # Generation dictionaries supersede sampling knobs without changing the loss temperature.
    def test_generation_override_precedence(self):
        cfg = configuration("distillation", {"temperature": 0.8, "generation_kwargs": {"top_p": 0.2, "temperature": 0.4}})
        output = review.render(cfg, width=160)
        shown = arguments(output)
        self.assertFalse(any(line.startswith("--top-p ") for line in shown))
        self.assertIn("--temperature 0.8", shown)
        self.assertIn("generation temperature is overridden", output)
        fragment = next(line for line in shown if line.startswith("--generation-kwargs "))
        parsed = cli.parse_args(["distillation", *shlex.split(fragment)])
        self.assertEqual(options.overrides(parsed)["generation_kwargs"], {"top_p": 0.2, "temperature": 0.4})

    # Explicit values for other loss variants are not applied to the selected objective.
    def test_inactive_specialized_loss_settings_are_hidden(self):
        for method, values, hidden in (
            ("dpo", {"loss_type": ["sigmoid"], "discopop_tau": 0.1}, "--discopop-tau"),
            ("grpo", {"loss_type": "bnpo", "sapo_temperature_neg": 2.0}, "--sapo-temperature-neg"),
            ("grpo", {"loss_type": "bnpo", "vespo_k_pos": 2.0}, "--vespo-k-pos"),
        ):
            with self.subTest(method=method, hidden=hidden):
                self.assertNotIn(hidden, review.render(configuration(method, values)))

    # Tuples render as positional tokens and literal text stays literal, through the real parser.
    def test_tuple_and_literal_text_round_trip(self):
        cfg = configuration("rloo", {"reward_clip_range": [-1, 1]})
        fragment = next(line for line in arguments(review.render(cfg)) if line.startswith("--reward-clip-range "))
        self.assertEqual(fragment, "--reward-clip-range -1 1")
        parsed = cli.parse_args(["rloo", *shlex.split(fragment)])
        self.assertEqual(options.overrides(parsed)["reward_clip_range"], [-1.0, 1.0])
        token = '"starts with a quote'
        output = review.render(configuration(extra={"eos_token": token}))
        fragment = next(line for line in arguments(output) if line.startswith("--eos-token "))
        self.assertEqual(fragment, "--eos-token " + shlex.quote(token))
        parsed = cli.parse_args(["sft", *shlex.split(fragment)])
        self.assertEqual(options.overrides(parsed)["eos_token"], token)

    # Every CLI shape renders its flat syntax; values without a spelling become comments.
    def test_argument_renders_each_shape(self):
        settings = {setting.key: setting for setting in options.settings("rloo")}
        self.assertEqual(review._argument(settings["peft.target_modules"], ["q_proj", "k_proj"]),
                         "--lora-target-modules q_proj --lora-target-modules k_proj")
        self.assertEqual(review._argument(settings["peft.target_modules"], "all-linear"),
                         "--lora-target-modules all-linear")
        self.assertEqual(review._argument(settings["peft.target_modules"], None), "--lora-target-modules None")
        self.assertEqual(review._argument(settings["peft.layer_replication"], [[4, 8], [2, 3]]),
                         "--lora-layer-replication 4 8 --lora-layer-replication 2 3")
        self.assertEqual(review._argument(settings["reward_clip_range"], [-1.0, 1.0]), "--reward-clip-range -1.0 1.0")
        self.assertIsNone(review._argument(settings["reward_clip_range"], None))
        self.assertEqual(review._argument(settings["generation_kwargs"], {"top_k": 50, "temperature": 0.4, "flag": True,
                                                                        "stop": "a b"}),
                         "--generation-kwargs top_k 50 --generation-kwargs temperature 0.4 "
                         "--generation-kwargs flag true --generation-kwargs stop 'a b'")
        self.assertIsNone(review._argument(settings["generation_kwargs"], {"nested": {"a": 1}}))
        self.assertIsNone(review._argument(settings["generation_kwargs"], {}))
        self.assertIsNone(review._argument(settings["generation_kwargs"], None))
        self.assertEqual(review._argument(settings["ranges"], {"loss": [0.0, 5.0], "a/b": [-1.0, 2.5]}),
                         "--ranges loss 0.0 5.0 --ranges a/b -1.0 2.5")
        eos_token = next(setting for setting in options.settings("sft") if setting.key == "eos_token")
        self.assertEqual(review._argument(eos_token, '"x'), "--eos-token '\"x'")
        self.assertEqual(review._argument(settings["deepspeed"], "ds.json"), "--deepspeed ds.json")
        self.assertIsNone(review._argument(settings["deepspeed"], {"zero_optimization": {"stage": 2}}))
        for key, fragment in (("peft.target_modules", "--lora-target-modules q_proj --lora-target-modules k_proj"),
                              ("generation_kwargs", "--generation-kwargs top_k 50 --generation-kwargs stop 'a b'"),
                              ("ranges", "--ranges loss 0.0 5.0 --ranges a/b -1.0 2.5")):
            parsed = options.overrides(cli.parse_args(["rloo", *shlex.split(fragment)]))
            self.assertIn(key, parsed)

    # Named rewards render as --reward NAME, the bare-name spelling of the flag family.
    def test_reward_names_round_trip(self):
        output = review.render(configuration("grpo"))
        fragment = next(line for line in arguments(output) if line.startswith("--reward "))
        parsed = cli.parse_args(["grpo", *shlex.split(fragment)])
        self.assertEqual(options.overrides(parsed)["rewards.funcs"], ["json_valid"])

    # Factory entries render in the reward flag family, one row per entry, and the
    # rows together parse back to the configured entries; a trl.rewards factory with
    # arguments has no CLI form and is shown as a comment.
    def test_reward_entries_round_trip_in_flag_syntax(self):
        funcs = [
            {"name": "regex", "args": {"pattern": "<answer>(.*?)</answer>", "group": 1, "column": "answer"},
             "weight": -1.0},
            {"name": "phrases", "args": {"forbidden": ["as an ai", "it depends"]}},
            {"name": "think_format_reward", "weight": 2.0},
            {"name": "get_soft_overlong_punishment", "args": {"max_completion_len": 10, "soft_punish_cache": 2}},
        ]
        output = review.render(configuration("grpo", {"rewards": {"funcs": funcs}}), width=200)
        fragments = [line for line in arguments(output) if line.startswith("--reward")]
        self.assertEqual(fragments, [
            "--reward-regex '<answer>(.*?)</answer>' --reward-group 1 --reward-column answer --reward-weight -1.0",
            "--reward-phrases --reward-forbidden 'as an ai' --reward-forbidden 'it depends'",
            "--reward think_format_reward --reward-weight 2.0",
        ])
        self.assertIn("--reward: {'name': 'get_soft_overlong_punishment'", output)
        parsed = cli.parse_args(["grpo", *shlex.split(" ".join(fragments))])
        self.assertEqual(options.overrides(parsed)["rewards.funcs"], funcs[:3])
        settings = {setting.key: setting for setting in options.settings("grpo")}
        self.assertEqual(review._argument(settings["rewards.funcs"], {"name": "length_window", "args": {
            "low": 10, "high": 50, "unit": "tokens", "tokenizer": "tok"}}),
            "--reward-length 10 50 --reward-unit tokens --reward-tokenizer tok")
        self.assertEqual(review._argument(settings["rewards.funcs"], {"name": "json_valid", "args": {}}), "--reward-json")
        self.assertIsNone(review._argument(settings["rewards.funcs"], {"name": "regex", "args": {"nope": 1}}))


class AssessmentRendering(unittest.TestCase):
    # Synthetic full-scan evidence exercises presentation without accessing source datasets.
    def report(self, *, split="train", issue="truncated_rows", count=284):
        return {"profile": {"train": {"rows": 289, "effective_rows": 200, "raw_tokens": 400000,
                                       "retained_tokens": 280000, "discarded_tokens": 120000},
                            "eval": {"rows": 33}},
                "findings": [{"code": f"data.{split}.{issue}", "severity": "warning", "basis": "projected",
                              "summary": "Sequence settings discard tokens", "evidence": {"split": split, issue: list(range(count))},
                              "recommendation": "Inspect the affected rows before changing sequence settings."}]}

    # Count source rows, preserve token totals, and expose effective CLI overrides with explanations.
    def test_truncation_counts_settings_and_immutability(self):
        cfg = configuration(extra={"max_length": 1024, "truncation_mode": "keep_start", "packing": False})
        report = self.report()
        original = copy.deepcopy(report)
        text = review.render_assessment(report, cfg, width=100)
        for fragment in ("284 of 289 rows (98.3%)", "Total source tokens: 400,000",
                         "Tokens retained after preparation: 280,000", "Tokens discarded by all preparation: 120,000",
                         "284 entries; first 5 shown", "0, 1, 2, 3, 4", "--max-length 1024", "--truncation-mode keep_start",
                         "--no-packing", "Keeps the beginning", "--packing-strategy"):
            self.assertIn(fragment, text)
        self.assertNotIn('"truncated_rows":', text)
        self.assertEqual(report, original)

    # Missing token projections cannot masquerade as zero; wrapped prose remains complete.
    def test_eval_unknown_totals_and_narrow_terminal(self):
        cfg = configuration(extra={"max_length": 1024})
        text = review.render_assessment(self.report(split="eval", count=33), cfg, width=60)
        joined = " ".join(text.split())
        self.assertIn("33 of 33 rows (100.0%)", joined)
        self.assertIn("Tokens discarded by all preparation: unknown", joined)
        self.assertIn("within this split", joined)
        self.assertTrue(all(len(line) <= 60 for line in text.splitlines()))

    # Eval packing is independent of training packing; inactive controls must not mislead operators.
    def test_eval_packing_overrides_in_both_directions(self):
        for training, evaluation in ((True, False), (False, True)):
            with self.subTest(training=training, evaluation=evaluation):
                cfg = configuration(extra={"packing": training, "eval_packing": evaluation})
                text = review.render_assessment(self.report(split="eval", count=33), cfg)
                if evaluation:
                    self.assertIn("--eval-packing", text)
                    self.assertIn("--packing-strategy", text)
                    self.assertNotIn("--truncation-mode", text)
                else:
                    self.assertIn("--no-eval-packing", text)
                    self.assertIn("--truncation-mode", text)
                    self.assertNotIn("--packing-strategy", text)

    # Repairing duplicate data is not a reason to suggest unrelated tuning changes.
    def test_data_only_action_and_nested_evidence(self):
        report = self.report(issue="duplicates", count=2)
        finding = report["findings"][0]
        finding.update(basis="measured", summary="Identical examples repeat", recommendation="Confirm repetition is intentional.")
        finding["evidence"] = {"duplicates": [{"rows": [2, 7], "detail": {"source": "original"}}]}
        text = review.render_assessment(report, configuration())
        self.assertIn("Action applies to the data", text)
        self.assertIn("Rows: 2 entries (2, 7)", text)
        self.assertIn("Source: original", text)
        self.assertNotIn("Relevant settings", text)

    # Only problems render across all methods; their relevant settings remain visible.
    def test_all_methods_static_findings_and_setting_associations(self):
        from trlx import assessment

        for method in ("sft", "dpo", "kto", "grpo", "rloo", "reward", "distillation"):
            with self.subTest(method=method):
                cfg = configuration(method, extra={"max_steps": 40, "warmup_steps": 40})
                report = self.report()
                report["profile"]["eval"].update(effective_rows=33, loss_tokens=33759)
                report["findings"] = assessment.static_findings(cfg, report["profile"], 2)
                text = review.render_assessment(report, cfg, width=100)
                for flag in ("--max-steps 40", "--warmup-steps 40"):
                    self.assertIn(flag, text)
                self.assertNotIn("Batch per optimizer update", text)
                self.assertNotIn("Training duration:", text)
                self.assertNotIn("Evaluation coverage", text)
                self.assertNotIn("Training estimates and information", text)
                if method != "sft":
                    self.assertNotIn("--packing", text)

    # Display order follows severity while a max-step budget hides the overridden epoch setting.
    def test_priority_and_max_step_precedence(self):
        from trlx import assessment

        cfg = configuration(extra={"max_steps": 40, "num_train_epochs": 99, "warmup_steps": 40})
        report = self.report()
        report["findings"] = assessment.static_findings(cfg, report["profile"], 2) + report["findings"]
        report["findings"].append({"code": "data.train.errors", "severity": "error", "basis": "projected",
                                   "summary": "Rows could not be profiled", "evidence": {},
                                   "recommendation": "Correct incompatible rows."})
        text = review.render_assessment(report, cfg)
        self.assertLess(text.index("Errors:"), text.index("Warnings:"))
        self.assertIn("--max-steps 40", text)
        self.assertNotIn("--num-train-epochs", text)

    # Empty and information-only reports print nothing, even with quality checks configured.
    def test_no_problems_omits_section_and_preserves_evidence(self):
        from trlx import assessment

        cfg = configuration(extra={"eval_strategy": "epoch", "peft": {"r": 16, "lora_alpha": 8, "use_rslora": True,
                                              "rank_pattern": {"Decoder.Q_proj$": 4}}})
        report = self.report()
        report["findings"] = assessment.static_findings(cfg, report["profile"], 1)
        report["quality"] = {"preset": "qa", "rows": 100}
        for findings in (report["findings"], []):
            report["findings"] = findings
            original = copy.deepcopy(report)
            for will_publish in (True, False):
                self.assertEqual(review.render_assessment(report, cfg, will_publish=will_publish), "")
                self.assertEqual(report, original)

    # Vocabulary token strings are evidence, whereas actual credential settings remain redacted.
    def test_distillation_mismatch_keeps_literal_tokens(self):
        report = self.report()
        report["findings"] = [{"code": "distillation_token_ids", "severity": "warning", "basis": "measured",
                               "summary": "Token IDs differ", "recommendation": "Use compatible vocabularies.",
                               "evidence": {"mismatches": [{"token": "Example_TOKEN", "student_id": 2, "teacher_id": 3}]}}]
        cfg = configuration("distillation")
        text = review.render_assessment(report, cfg)
        self.assertIn("Token: Example_TOKEN", text)
        self.assertIn("--model example-model", text)
        self.assertIn("--teacher example-teacher", text)

    # Scoring-only quality presets must not suggest a generation control they never use.
    def test_quality_context_settings_follow_preset(self):
        for preset in ("language_modeling", "preference", "qa"):
            with self.subTest(preset=preset):
                cfg = types.SimpleNamespace(**vars(configuration()))
                cfg.assessment = types.SimpleNamespace(quality_preset=preset, quality_max_length=1024,
                                                       quality_max_new_tokens=64)
                report = self.report()
                report["findings"] = [{"code": "quality_context_budget", "severity": "warning", "basis": "projected",
                                       "summary": "Quality context exceeds capacity", "evidence": {},
                                       "recommendation": "Review input and generation limits."}]
                text = review.render_assessment(report, cfg)
                self.assertIn("--quality-max-length 1024", text)
                self.assertEqual("--quality-max-new-tokens 64" in text, preset == "qa")


class Input(unittest.TestCase):
    # The render path is tested above; these tests isolate consent and stream handling.
    def setUp(self):
        self.enterContext(patch.object(review, "render", return_value="Training tuning settings:\n"))
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    # Only a real empty input line authorizes continuation; other text reprompts.
    def test_enter_quit_and_invalid_input(self):
        for text, result in (("\n", True), ("q\n", False), ("Q\n", False), ("yes\n \n\n", True)):
            with self.subTest(text=text), patch.object(review.sys, "stdin", io.StringIO(text)):
                self.assertEqual(review.confirm(None), result)
        self.assertIn("Enter an empty line", self.output.getvalue())

    # EOF is distinct from Enter, including when the prompt receives no terminal input.
    def test_eof_and_missing_streams_stop_startup(self):
        for stream in (io.StringIO(""), None):
            with self.subTest(stream=stream), patch.object(review.sys, "stdin", stream):
                with self.assertRaisesRegex(TrlxError, "training was not started"):
                    review.confirm(None)
        with patch.object(review.sys, "stdout", None), self.assertRaises(TrlxError):
            review.confirm(None)

    # Failed writes or reads cannot silently skip the required review.
    def test_closed_streams_stop_startup(self):
        closed = io.StringIO()
        closed.close()
        for name in ("stdin", "stdout"):
            with self.subTest(stream=name), patch.object(review.sys, name, closed):
                with self.assertRaisesRegex(TrlxError, "could not read stdin or write stdout"):
                    review.confirm(None)

    # Progress heartbeats remain quiet throughout the operator's decision.
    def test_progress_is_suspended_while_reading(self):
        emitted = []
        clock = types.SimpleNamespace(now=0)
        progress = Progress("test", emit=emitted.append, clock=lambda: clock.now)

        # An artificial elapsed wait exercises the actual heartbeat's suppression rule.
        def read():
            clock.now = 100
            progress.waiting()
            self.assertEqual(emitted, [])
            return "\n"

        with patch.object(review.sys, "stdin", types.SimpleNamespace(readline=read)):
            self.assertTrue(review.confirm(None, progress=progress))
        self.assertEqual(progress._suspended, 0)

    # Ctrl-C must unwind the suspended reporter and cannot become consent.
    def test_interrupt_propagates(self):
        with patch.object(review.sys, "stdin") as stream:
            stream.readline.side_effect = KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                review.confirm(None)
