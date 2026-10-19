"""Publish: export resolution from a run directory, the probe command, staged
publication of an export tree, and the end-to-end path on a synthetic
checkpoint with the probe stubbed."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import torch
import yaml

from deepseek.qat import export as E
from deepseek.qat import publish as P
from deepseek.tests.test_export import _make_snapshot


# A run directory with a source snapshot, a step-7 export replacing one dense
# tensor, its replaced list and (empty) logits files, config.yaml, and `latest`.
def _make_run(root: str, nproc: int = 2) -> tuple[str, str]:
    source = os.path.join(root, "source")
    os.makedirs(source)
    tensors = _make_snapshot(source)
    run = os.path.join(root, "run")
    os.makedirs(run)
    name = "layers.0.attn.wq.weight"
    replacement = (tensors[name].float() + 1).to(torch.float8_e4m3fn)
    with redirect_stdout(io.StringIO()):
        E.export(source, os.path.join(run, "step-7"), {name: replacement}, log=io.StringIO())
    with open(os.path.join(run, "step-7-replaced.txt"), "w", encoding="utf-8") as f:
        f.write(name + "\n")
    for r in range(nproc):
        torch.save(torch.zeros(1), os.path.join(run, f"step-7-logits-rank{r}.pt"))
    with open(os.path.join(run, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"model": {"config": {"pretrained_model_name_or_path": source}}, "distributed": {"ep_size": nproc}}, f)
    os.symlink("step-7", os.path.join(run, "latest"))
    return run, source


class Resolution(unittest.TestCase):
    def test_step_and_latest_and_missing_pieces(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as root:
            run, source = _make_run(root)
            info = P.resolve(run, 7, False)
            self.assertEqual((info["step"], info["source"], info["nproc"], info["replaced"]), (7, source, 2, ["layers.0.attn.wq.weight"]))
            self.assertEqual(info["logits_prefix"], os.path.join(run, "step-7"))
            self.assertEqual(P.resolve(run, None, True)["step"], 7)
            with self.assertRaisesRegex(P.PublishError, "not an export"):
                P.resolve(run, 8, False)
            os.remove(os.path.join(run, "step-7-replaced.txt"))
            with self.assertRaisesRegex(P.PublishError, "missing"):
                P.resolve(run, 7, False)
            os.remove(os.path.join(run, "latest"))
            with self.assertRaisesRegex(P.PublishError, "no latest"):
                P.resolve(run, None, True)
            cmd = P.probe_command({"export": "/e", "config": "/r/config.yaml", "logits_prefix": "/r/step-7", "nproc": 8})
            self.assertEqual(cmd, [P.TORCHRUN, "--nproc-per-node", "8", "-m", "deepseek.qat.proxy", "--config", "/r/config.yaml",
                                   "--snapshot", "/e", "--set", "model.config.pretrained_model_name_or_path=/e",
                                   "--set", "model.config.name_or_path=/e", "--expect-logits", "/r/step-7"])


class Publication(unittest.TestCase):
    def test_tree_is_linked_and_copied_with_force(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as root:
            run, _ = _make_run(root)
            export = os.path.join(run, "step-7")
            out = os.path.join(root, "published")
            counts = P.publish_tree(export, out, force=False)
            self.assertEqual(counts["linked"] + counts["copied"], 2)
            self.assertEqual(sorted(os.listdir(out)), sorted(os.listdir(export)))
            shard = "model-00001-of-00002.safetensors"
            self.assertEqual(os.stat(os.path.join(out, shard)).st_ino, os.stat(os.path.join(export, shard)).st_ino)
            self.assertNotEqual(os.stat(os.path.join(out, "config.json")).st_ino, os.stat(os.path.join(export, "config.json")).st_ino)
            with self.assertRaisesRegex(P.PublishError, "--force"):
                P.publish_tree(export, out, force=False)
            P.publish_tree(export, out, force=True)
            self.assertFalse(os.path.exists(out + ".staging"))
            with self.assertRaisesRegex(P.PublishError, "overlaps"):
                P.publish_tree(export, os.path.join(export, "inner"), force=False)


class EndToEnd(unittest.TestCase):
    def test_checks_then_publish_and_verify_json(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(__file__)) as root:
            run, source = _make_run(root)
            out = os.path.join(root, "pub")
            probes = []

            def fake_probe(cmd):
                probes.append(cmd)
                return 0

            with redirect_stdout(io.StringIO()):
                code = P.main([run, "--latest", "--out", out], run_probe=fake_probe)
            self.assertEqual(code, 0)
            self.assertEqual(len(probes), 1)
            with open(os.path.join(run, "verify.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertTrue(report["ok"] and report["verify_export_ok"] and report["probe_ok"])
            self.assertEqual((report["step"], report["replaced_count"], report["published"]), (7, 1, out))
            self.assertTrue(os.path.isfile(os.path.join(out, "model.safetensors.index.json")))

            # A failing probe publishes nothing and records the failure.
            out2 = os.path.join(root, "pub2")
            with redirect_stdout(io.StringIO()):
                code = P.main([run, "--step", "7", "--out", out2], run_probe=lambda c: 3)
            self.assertEqual(code, 1)
            self.assertFalse(os.path.exists(out2))
            with open(os.path.join(run, "verify.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertFalse(report["ok"])
            self.assertIn("exited 3", report["error"])

            # A wrong replaced list fails verify_export before the probe runs.
            with open(os.path.join(run, "step-7-replaced.txt"), "w", encoding="utf-8") as f:
                f.write("embed.weight\n")
            probes.clear()
            with redirect_stdout(io.StringIO()):
                code = P.main([run, "--step", "7", "--out", out2], run_probe=fake_probe)
            self.assertEqual(code, 1)
            self.assertEqual(probes, [])
            self.assertFalse(os.path.exists(out2))

            # --skip-probe records None and still publishes.
            with open(os.path.join(run, "step-7-replaced.txt"), "w", encoding="utf-8") as f:
                f.write("layers.0.attn.wq.weight\n")
            with redirect_stdout(io.StringIO()):
                code = P.main([run, "--step", "7", "--out", out2, "--skip-probe"])
            self.assertEqual(code, 0)
            with open(os.path.join(run, "verify.json"), encoding="utf-8") as f:
                self.assertIsNone(json.load(f)["probe_ok"])


if __name__ == "__main__":
    unittest.main()
