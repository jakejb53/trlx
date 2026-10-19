"""Launcher: run-directory allocation, the GPU list, the overrides each named
option stands for, the expert-selection policy, identity, cache key, bootstrap
and scoring command, the proxy_step argument list, the console's waiting
notices and failure excerpt, the child runner, and a dry run that writes the
resolved config and command without scoring or training."""

import datetime
import io
import json
import os
import tempfile
import unittest
import unittest.mock

import yaml

from deepseek.qat import launch as L

RECIPE = "deepseek/qat/proxy-train.yaml"
ROWS = "data/engineering.jsonl"


def _args(*argv):
    return L.build_parser().parse_args(list(argv))


class Allocation(unittest.TestCase):
    def test_date_counter_and_labels(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as parent:
            day = datetime.date(2026, 10, 18)
            a = L.allocate(parent, "full-train", "engineering", today=day)
            b = L.allocate(parent, "proxy train", "Other Data.v2", today=day)
            self.assertEqual(os.path.basename(a), "20261018-1--full-train--engineering")
            self.assertEqual(os.path.basename(b), "20261018-2--proxy-train--other-data.v2")
            # The counter is per date and ignores the labels; a different date restarts it.
            c = L.allocate(parent, "x", "y", today=datetime.date(2026, 10, 19))
            self.assertEqual(os.path.basename(c), "20261019-1--x--y")
            self.assertTrue(all(os.path.isdir(p) for p in (a, b, c)))
        with self.assertRaises(L.LaunchError):
            L.slug("--")

    def test_gpus(self):
        self.assertEqual(L.parse_gpus("all", 8), (None, 8))
        self.assertEqual(L.parse_gpus("0,1", 8), ("0,1", 2))
        self.assertEqual(L.parse_gpus("3", 8), ("3", 1))
        for bad, visible in (("all", 0), ("0,0", 2), ("2", 2), ("a", 2), ("", 2)):
            with self.assertRaises(L.LaunchError):
                L.parse_gpus(bad, visible)


class Options(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nemo_automodel.components.config.loader import load_yaml_config

        cls.cfg = load_yaml_config(RECIPE)

    def test_rates_schedule_batch_and_experts_only(self):
        args = _args("--learning-rate", "1e-6", "--expert-learning-rate", "1e-4", "--max-steps", "100", "--eval-steps", "5",
                     "--warmup-steps", "10", "--per-device-batch-size", "1", "--experts-only")
        self.assertEqual(L.option_sets(args, self.cfg, ranks=2), [
            "optimizer.lr=1e-06",
            "optimizer.param_group_overrides=[{pattern: 'mlp\\.experts', lr_mult: 100.0}]",
            "step_scheduler.max_steps=100", "step_scheduler.val_every_steps=5", "lr_scheduler.lr_warmup_steps=10",
            "step_scheduler.local_batch_size=1", "step_scheduler.global_batch_size=2",
            'freeze_config.unfreeze_modules=[{glob: "model.layers.*.mlp.experts"}]',
        ])
        # Without --per-device-batch-size the recipe's local batch (2) is kept and the global batch follows the ranks.
        self.assertEqual(L.option_sets(_args(), self.cfg, ranks=8), ["step_scheduler.local_batch_size=2", "step_scheduler.global_batch_size=16"])
        with self.assertRaisesRegex(L.LaunchError, "needs --learning-rate"):
            L.option_sets(_args("--expert-learning-rate", "1e-4"), self.cfg, 2)
        with self.assertRaisesRegex(L.LaunchError, "--max-steps must be positive"):
            L.option_sets(_args("--max-steps", "0"), self.cfg, 2)

    def test_data_options(self):
        sets = L.option_sets(_args("--dataset", ROWS, "--holdout", "8"), self.cfg, 2)
        self.assertEqual(sets[:4], [f"dataset.path={ROWS}", f"validation_dataset.path={ROWS}", "dataset.holdout=8", "validation_dataset.holdout=8"])
        sets = L.option_sets(_args("--dataset", ROWS, "--dataset-eval", ROWS), self.cfg, 2)
        self.assertEqual(sets[:4], [f"dataset.path={ROWS}", "dataset.split=all", f"validation_dataset.path={ROWS}", "validation_dataset.split=all"])
        sets = L.option_sets(_args("--dataset-ood", ROWS), self.cfg, 2)
        self.assertEqual(sets[:5], [
            f"validation_dataset_ood._target_={L.DATASET_TARGET}", f"validation_dataset_ood.path={ROWS}",
            f"validation_dataset_ood.snapshot={self.cfg.validation_dataset.snapshot}",
            "validation_dataset_ood.max_tokens=4352", "validation_dataset_ood.split=all"])
        with self.assertRaisesRegex(L.LaunchError, "conflicts with --dataset-eval"):
            L.option_sets(_args("--dataset-eval", ROWS, "--holdout", "4"), self.cfg, 2)
        with self.assertRaisesRegex(L.LaunchError, "--dataset-ood: .* not a file"):
            L.option_sets(_args("--dataset-ood", "data/does-not-exist.jsonl"), self.cfg, 2)

    def test_selection_policy_identity_key_bootstrap_and_scoring_command(self):
        policy = L.selection_policy(self.cfg)
        self.assertEqual(policy, {"per_rank": 10, "hash_per_rank": 10, "score_function": "token"})
        identity = L.selection_identity(self.cfg, 2, policy)
        self.assertEqual((identity["ranks"], identity["num_hidden_layers"], identity["split"], identity["holdout"]), (2, 4, "train", 16))
        self.assertEqual(len(identity["dataset_sha256"]), 64)
        key = L.selection_key(identity)
        self.assertEqual(len(key), 16)
        # The key follows every input: ranks, policy, and the data.
        self.assertNotEqual(key, L.selection_key(L.selection_identity(self.cfg, 8, policy)))
        self.assertNotEqual(key, L.selection_key(L.selection_identity(self.cfg, 2, {**policy, "per_rank": 4})))
        self.assertEqual(key, L.selection_key(L.selection_identity(self.cfg, 2, dict(policy))))
        boot = L.bootstrap_selection(self.cfg, 2)
        self.assertEqual((boot["ranks"], boot["n_routed_experts"], boot["per_rank"], sorted(boot["layers"])), (2, 256, 0, ["0", "1", "2", "3"]))
        self.assertTrue(all(v == {"selected": []} for v in boot["layers"].values()))
        self.assertEqual(L.scoring_command(2, "/r/config.yaml", "/r/boot.json", policy, "/c/k.json.tmp"), [
            L.TORCHRUN, "--nproc-per-node", "2", "-m", "deepseek.qat.route_scores", "--config", "/r/config.yaml",
            "--per-rank", "10", "--hash-per-rank", "10", "--score-function", "token",
            "--set", "model.expert_split.scores=/r/boot.json", "--out", "/c/k.json.tmp"])
        from nemo_automodel.components.config.loader import load_yaml_config

        bare = load_yaml_config(RECIPE)
        del bare.__dict__["expert_selection"]
        with self.assertRaisesRegex(L.LaunchError, "no expert_selection block"):
            L.selection_policy(bare)

    def test_step_arguments(self):
        args = _args("--export", "--keep-exports", "1", "--run-name", "arm b", "--dense-start-step", "34", "--dense-every", "4")
        self.assertEqual(L.step_arguments(args, "/r"), [
            "--config", "/r/config.yaml", "--in-backward", "--run-dir", "/r", "--export-steps", "--keep-exports", "1",
            "--run-name", "arm b", "--dense-every", "4", "--dense-start-step", "34"])
        self.assertEqual(L.step_arguments(_args("--experts-only"), "/r")[-2:], ["--trainable-subset", "experts"])
        self.assertEqual(L.step_arguments(_args("--export", "--no-export"), "/r"), ["--config", "/r/config.yaml", "--in-backward", "--run-dir", "/r"])
        self.assertEqual(L.command(8, ["--x"]), [L.TORCHRUN, "--nproc-per-node", "8", "-m", "deepseek.qat.proxy_step", "--x"])

    def test_help_states_defaults_and_examples(self):
        text = L.build_parser().format_help()
        for needle in ("default deepseek/qat/full-train.yaml", "--dataset-eval", "--expert-learning-rate", "lr_mult", "--gpus", "examples:",
                       "--dense-start-step", "(default 3)", "computed from the training rows"):
            self.assertIn(needle, text)
        self.assertNotIn("--expert-selection", text)


class Terminal(unittest.TestCase):
    def test_waiting_notice_after_silence_names_the_phase(self):
        clock = [100.0]
        out = io.StringIO()
        c = L.Console(out=out, quiet_seconds=10, clock=lambda: clock[0])
        c.say("loading the model", phase=True)
        clock[0] += 5
        c.tick()
        self.assertEqual(out.getvalue().count("\n"), 1)  # quiet period not reached
        clock[0] += 6
        c.tick()
        c.tick()  # a second tick inside the same interval adds nothing
        clock[0] += 10
        c.tick()
        lines = out.getvalue().splitlines()
        self.assertEqual(lines, ["loading the model", "  ... loading the model (11s elapsed)", "  ... loading the model (21s elapsed)"])
        c.say("      0/3   0.33  ...")  # a table row resets the silence but not the phase
        clock[0] += 10
        c.tick()
        self.assertTrue(out.getvalue().splitlines()[-1].startswith("  ... loading the model (31s"))
        c.say("exported step 0 to " + "x" * 100, phase=True)  # a long phase line is cut in the notice
        clock[0] += 10
        c.tick()
        notice = out.getvalue().splitlines()[-1]
        self.assertTrue(notice.startswith("  ... exported step 0 to xxx") and "... (10s elapsed)" in notice)
        self.assertLess(len(notice), 90)

    def test_failure_excerpt_takes_the_last_traceback(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as root:
            log = os.path.join(root, "log.txt")
            with open(log, "w", encoding="utf-8") as f:
                f.write("noise\nTraceback (most recent call last):\n  old\nValueError: first\nmore noise\n"
                        "Traceback (most recent call last):\n  File x\nRuntimeError: second\n")
            self.assertEqual(L.failure_excerpt(log), "Traceback (most recent call last):\n  File x\nRuntimeError: second")
            with open(log, "w", encoding="utf-8") as f:
                f.write("\n".join(f"line {i}" for i in range(40)) + "\n")
            self.assertTrue(L.failure_excerpt(log, lines=3).startswith("line 37"))

    def test_run_child_logs_everything_and_follows_the_progress_file(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as root:
            follow = os.path.join(root, "progress.txt")
            out = io.StringIO()
            console = L.Console(out=out, quiet_seconds=1000)
            script = f"echo setup noise; echo 'setup complete in 1 s' >> {follow}; echo '   0/3  0.5' >> {follow}; echo done; exit 3"
            with open(os.path.join(root, "log.txt"), "w+b") as log:
                code = L.run_child(["sh", "-c", script], dict(os.environ), log, console, follow=follow)
                log.seek(0)
                logged = log.read().decode()
            self.assertEqual(code, 3)
            self.assertEqual(logged, "setup noise\ndone\n")
            self.assertEqual(out.getvalue().splitlines(), ["setup complete in 1 s", "   0/3  0.5"])
            self.assertEqual(console.phase, "setup complete in 1 s")


@unittest.skipUnless(os.path.isfile(L.TORCHRUN), "venv not present")
class DryRun(unittest.TestCase):
    def test_writes_resolved_config_selection_and_command(self):
        import torch
        from nemo_automodel.components.config.loader import load_yaml_config

        if torch.cuda.device_count() < 2:
            self.skipTest("needs two visible GPUs for --gpus 0,1")
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as root:
            runs = os.path.join(root, "runs")
            selections = os.path.join(root, "selections")
            common = ["--config", RECIPE, "--runs-dir", runs, "--selections-dir", selections, "--gpus", "0,1", "--learning-rate", "1e-6",
                      "--expert-learning-rate", "1e-4", "--max-steps", "3", "--per-device-batch-size", "1", "--dataset-ood", ROWS,
                      "--export", "--dense-start-step", "2", "--set", "seed=7", "--dry-run"]
            out = io.StringIO()
            with unittest.mock.patch("sys.stdout", out):
                code = L.main(common)
            self.assertEqual(code, 0)
            (run,) = os.listdir(runs)
            run_dir = os.path.join(runs, run)
            self.assertTrue(run.endswith("--proxy-train--engineering"))
            self.assertIn("not cached", out.getvalue())
            self.assertFalse(os.path.exists(os.path.join(run_dir, "expert-selection.json")))
            with open(os.path.join(run_dir, "config.yaml"), encoding="utf-8") as f:
                snapshot = yaml.safe_load(f)
            self.assertEqual(snapshot["optimizer"]["lr"], 1e-6)
            self.assertEqual(snapshot["optimizer"]["param_group_overrides"], [{"pattern": "mlp\\.experts", "lr_mult": 100.0}])
            self.assertEqual((snapshot["step_scheduler"]["max_steps"], snapshot["step_scheduler"]["global_batch_size"]), (3, 2))
            self.assertEqual(snapshot["seed"], 7)
            self.assertEqual(snapshot["validation_dataset_ood"]["split"], "all")
            self.assertEqual(snapshot["model"]["expert_split"], {"_target_": L.EXPERT_SPLIT_TARGET, "scores": os.path.join(run_dir, "expert-selection.json")})
            self.assertEqual(snapshot["model"]["_target_"], "nemo_automodel.NeMoAutoModelForCausalLM.from_config")
            reloaded = load_yaml_config(os.path.join(run_dir, "config.yaml")).to_yaml_dict(use_orig_values=True)
            self.assertEqual(reloaded, snapshot)
            with open(os.path.join(run_dir, "command.txt"), encoding="utf-8") as f:
                cmd = f.read()
            self.assertIn("# expert selection key ", cmd)
            self.assertIn("-m deepseek.qat.route_scores", cmd)
            self.assertIn(f"TQDM_DISABLE=1 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0,1 {L.TORCHRUN} --nproc-per-node 2 "
                          f"-m deepseek.qat.proxy_step --config {run_dir}/config.yaml --in-backward --run-dir {run_dir} "
                          "--export-steps --keep-exports 3 --dense-start-step 2", cmd)
            self.assertFalse(os.path.exists(os.path.join(run_dir, "log.txt")))

            # A cached selection is copied into the run on a dry run as well.
            key = L.selection_key(L.selection_identity(load_yaml_config(RECIPE), 2, {"per_rank": 10, "hash_per_rank": 10, "score_function": "token"}))
            with open(os.path.join(selections, f"{key}.json"), "w", encoding="utf-8") as f:
                json.dump({"selected_total": 80}, f)
            with unittest.mock.patch("sys.stdout", io.StringIO()):
                self.assertEqual(L.main(common), 0)
            runs_now = sorted(os.listdir(runs))
            self.assertEqual(len(runs_now), 2)
            self.assertTrue(os.path.isfile(os.path.join(runs, runs_now[1], "expert-selection.json")))


if __name__ == "__main__":
    unittest.main()
