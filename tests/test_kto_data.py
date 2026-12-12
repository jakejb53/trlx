"""Generated KTO data (SPEC 2.12): labels, the by-prompt split, derived weights, and config rules.

The label and split rules fail silently when wrong: a mislabelled row or a
prompt on both sides still trains. Endpoints are mocked; no model or GPU is used.
"""

import json
import pathlib
import tempfile
import types
import unittest
from unittest.mock import patch

from dataset.endpoint import Endpoint, Reply, Sample
from dataset.io import DatasetError
from trlx import TrlxError, config, kto_data, train


# A kto document as it stands once generation has recorded its files.
def document(root, **changes):
    result = {
        "output_dir": "runs/kto", "use_cpu": True, "bf16": False,
        "model": {"path": "example-model", "dtype": "float32"},
        "dataset": {"split": False, "dataset_train": "kto-train.jsonl", "dataset_eval": "kto-eval.jsonl"},
        "ranges": {"loss": [0, 5]},
        "sampling": {"prompts": "prompts.jsonl", "endpoint": "http://sampler/v1", "model": "policy", "n": 2,
                     "max_tokens": 8, "min_tokens": 4, "concurrency": 1, "timeout": 5, "retries": 0,
                     "judge": True},
        "judge": {"endpoint": "http://judge/v1", "model": "judge", "prompt": str(root / "judge.prompt"),
                  "max_tokens": 8, "concurrency": 1, "timeout": 5, "retries": 0},
    }
    result.update(changes)
    return result


class Labels(unittest.TestCase):
    # Desirable needs both gates: no rule fired and an explicit Yes.
    def test_label_requires_clean_rules_and_yes(self):
        rows = [{"prompt": "p", "completion": text} for text in (" good", " flagged", "  ", " judged no")]
        labelled = kto_data.label_rows(rows, [[], ["rule"], [], []],
                                       {0: [Reply("Yes, it reads well.", "It flows.")], 3: [Reply("No.", "")]})
        self.assertEqual([row["label"] for row in labelled], [True, False, False, False])
        self.assertEqual([row["judge"] for row in labelled], ["Yes", None, None, "No"])
        # The whole reply is kept beside the verdict; unjudged rows have neither.
        self.assertEqual([row["judge_reply"] for row in labelled], ["Yes, it reads well.", None, None, "No."])
        self.assertEqual([row["judge_reasoning"] for row in labelled], ["It flows.", None, None, ""])
        self.assertEqual(labelled[1]["rules"], ["rule"])

    # Only a standalone word is a verdict; the first one wins.
    def test_verdict_is_first_standalone_word(self):
        self.assertEqual(kto_data.verdict("No."), "No")
        self.assertEqual(kto_data.verdict("yes, though earlier I thought no"), "Yes")
        self.assertIsNone(kto_data.verdict("Nothing I know of"))

    # A rule fires on a negative score only; None is unscored.
    def test_rule_fires_only_below_zero(self):
        rows = [{"prompt": "p", "completion": text} for text in ("a", "b", "c")]
        rules = [types.SimpleNamespace(spec="first"), types.SimpleNamespace(spec="second")]
        functions = [lambda prompts, completions: [0.0, -1 / 3, None], lambda completions, **kwargs: [1, -1, 0]]
        self.assertEqual(kto_data.fired_rules(rules, functions, rows), [[], ["first", "second"], []])

    # Rule output that cannot be aligned with the completions is an error, never a guess.
    def test_rule_output_is_validated(self):
        rows = [{"prompt": "p", "completion": "a"}]
        rule = [types.SimpleNamespace(spec="rule")]
        with self.assertRaisesRegex(TrlxError, "1 completions"):
            kto_data.fired_rules(rule, [lambda **kwargs: [0, 0]], rows)
        with self.assertRaisesRegex(TrlxError, "reward-model path"):
            kto_data.resolve_rules(rule, lambda rules, progress=None: ["some/model"])
        with self.assertRaisesRegex(TrlxError, "ZeroDivisionError"):
            kto_data.fired_rules(rule, [lambda **kwargs: [1 / 0]], rows)


class Split(unittest.TestCase):
    def setUp(self):
        self.rows = [{"prompt": f"p{index // 3}", "completion": f"c{index}", "label": index % 2 == 0, "judge": None,
                      "ended": False} for index in range(30)]

    # No prompt may appear on both sides, and the final prompts evaluate.
    def test_prompts_stay_on_one_side(self):
        train_rows, eval_rows = kto_data.split_by_prompt(self.rows, 0.25, False, 1)
        self.assertEqual({row["prompt"] for row in eval_rows}, {"p7", "p8", "p9"})  # ceil(10 * 0.25) = 3
        self.assertFalse({row["prompt"] for row in train_rows} & {row["prompt"] for row in eval_rows})
        self.assertEqual(len(train_rows) + len(eval_rows), 30)
        self.assertEqual(set(train_rows[0]), {"prompt", "completion", "label", "ended"})

    # Siblings must not stay adjacent: KTO pairs file-order neighbours for its KL term.
    def test_rows_are_shuffled_reproducibly(self):
        first, _ = kto_data.split_by_prompt(self.rows, 0.25, False, 1)
        again, _ = kto_data.split_by_prompt(self.rows, 0.25, False, 1)
        self.assertEqual(first, again)
        self.assertNotEqual([row["completion"] for row in first], [f"c{index}" for index in range(21)])

    # A random held-out set has the same size and still keeps prompts whole.
    def test_shuffled_selection(self):
        train_rows, eval_rows = kto_data.split_by_prompt(self.rows, 0.25, True, 3)
        self.assertEqual(len({row["prompt"] for row in eval_rows}), 3)
        self.assertFalse({row["prompt"] for row in train_rows} & {row["prompt"] for row in eval_rows})

    # Both sides need a prompt; the fraction is never silently adjusted.
    def test_empty_side_is_refused(self):
        with self.assertRaisesRegex(TrlxError, "both sides"):
            kto_data.split_by_prompt(self.rows[:3], 0.5, False, 1)


class Weights(unittest.TestCase):
    # The minority class is raised to the count ratio; the majority stays at 1.
    def test_minority_weight_balances_counts(self):
        self.assertEqual(kto_data.derive_weights(20, 60), (3.0, 1.0))
        self.assertEqual(kto_data.derive_weights(60, 20), (1.0, 3.0))
        self.assertEqual(kto_data.derive_weights(5, 5), (1.0, 1.0))

    # An operator weight is used as given and suppresses derivation of both.
    def test_explicit_weight_is_kept(self):
        summary = types.SimpleNamespace(train={"desirable": 20, "undesirable": 60})
        explicit = {"undesirable_weight": 0.5}
        self.assertIsNone(kto_data.apply_weights(explicit, summary))
        self.assertEqual(explicit, {"undesirable_weight": 0.5})
        derived = {}
        self.assertEqual(kto_data.apply_weights(derived, summary), (3.0, 1.0))
        self.assertEqual(derived, {"desirable_weight": 3.0, "undesirable_weight": 1.0})


class Settings(unittest.TestCase):
    # Files stay inside the repository and are removed after each test.
    def setUp(self):
        self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent)))
        (self.root / "judge.prompt").write_text("Prose? {text}")

    # Operator input names no dataset source beside [sampling] and must give the evaluation share.
    def test_operator_input_rules(self):
        with self.assertRaisesRegex(TrlxError, "dataset_train"):
            kto_data.plan({"sampling": {}, "dataset": {"split": False, "dataset_train": "x.jsonl"}}, "run.toml")
        with self.assertRaisesRegex(TrlxError, "eval-fraction"):
            kto_data.plan({"sampling": {}, "dataset": {"split": True}}, "run.toml")
        plan = kto_data.plan({"sampling": {}, "dataset": {"split": True, "eval_fraction": 0.1}}, "run.toml")
        self.assertEqual(plan, kto_data.Plan(0.1, False))

    # The training document names the files and drops the split settings generation consumed.
    def test_training_document(self):
        source = {"dataset": {"split": True, "eval_fraction": 0.1, "shuffle_eval_data": True,
                              "exclude_truncated_rows": True}}
        result = kto_data.training_document(source, "t.jsonl", "e.jsonl")
        self.assertEqual(result["dataset"], {"split": False, "dataset_train": "t.jsonl", "dataset_eval": "e.jsonl",
                                             "exclude_truncated_rows": True})
        self.assertIn("eval_fraction", source["dataset"])

    # kto's [rewards] is the rule gate: parsed into the generation spec, never handed to the trainer.
    def test_rules_are_not_trainer_rewards(self):
        cfg = config.from_document(document(self.root, rewards={"funcs": ["json_valid"]}), "kto",
                                   path=self.root / "run.toml")
        self.assertIsNone(cfg.rewards)
        self.assertEqual([entry.spec for entry in cfg.generation.rules], ["json_valid"])
        self.assertEqual(cfg.generation.judge_prompt, "Prose? {text}")
        self.assertEqual(cfg.generation.sampling, {})
        self.assertFalse(hasattr(cfg.args, "reward_weights"))

    # Settings the gate cannot honour are rejected rather than ignored.
    def test_rejected_settings(self):
        cases = {
            "weight": dict(rewards={"funcs": [{"name": "json_valid", "weight": 2.0}]}),
            "empty_completion": dict(rewards={"funcs": ["empty_completion"]}),
            r"requires \[judge\]": dict(judge=None),
            "top_p": dict(sampling=dict(document(self.root)["sampling"], top_p=0)),
            "n-samples-per-prompt": dict(sampling=dict(document(self.root)["sampling"], n=0)),
        }
        for pattern, changes in cases.items():
            with self.subTest(pattern=pattern):
                doc = document(self.root, **changes)
                for key in [key for key, value in doc.items() if value is None]:
                    del doc[key]
                with self.assertRaisesRegex(TrlxError, pattern):
                    config.from_document(doc, "kto", path=self.root / "run.toml")
        without_sampling = document(self.root)
        del without_sampling["sampling"]
        with self.assertRaisesRegex(TrlxError, r"requires \[sampling\]"):
            config.from_document(without_sampling, "kto", path=self.root / "run.toml")

    # Workers and resume read the run's copy of the judge prompt, and never regenerate.
    def test_snapshot_keeps_judge_prompt(self):
        cfg = config.from_document(document(self.root), "kto", path=self.root / "run.toml")
        directory = self.root / "run"
        directory.mkdir()
        snapshot = train._write_snapshot(cfg, directory, [0], "single")
        (self.root / "judge.prompt").write_text("edited after review {text}")
        worker = config.load(snapshot, "kto", resolved=True)
        self.assertEqual(worker.document["judge"]["prompt"], "prompts/judge.prompt")
        self.assertEqual(worker.generation.judge_prompt, "Prose? {text}")
        self.assertEqual(worker.dataset.source.source, "kto-train.jsonl")


class Build(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent)))
        (self.root / "judge.prompt").write_text("Prose? {text}")
        (self.root / "prompts.jsonl").write_text("".join(json.dumps({"prompt": f"p{index}"}) + "\n" for index in range(4)))
        doc = document(self.root, rewards={"funcs": ["json_valid"]})
        doc["sampling"]["prompts"] = str(self.root / "prompts.jsonl")
        self.spec = config.from_document(doc, "kto", path=self.root / "run.toml").generation
        self.run = self.root / "run"
        self.run.mkdir()

    # Reads a published stage file back as rows.
    def rows(self, name):
        return [json.loads(line) for line in (self.run / name).read_text().splitlines()]

    # Every stage publishes its file; rule-flagged and blank completions never reach the judge.
    def test_stages_publish_files(self):
        texts = [" clean", " flagged", "  ", " refused"]
        # One request per completion: two one-sample replies for each of the four prompts.
        samples = [[Sample(texts[(index + offset) % 4], "length")] for index in range(4) for offset in range(2)]
        judged = []

        # Stands in for the client: one Reply per message, each reported through on_complete.
        def judge(messages, concurrency, max_tokens, *, on_complete, **kwargs):
            judged.extend(message[0]["content"] for message in messages)
            replies = [Reply("No" if "refused" in message[0]["content"] else "Yes", "") for message in messages]
            for position, reply in enumerate(replies):
                on_complete(position, reply)
            return replies

        rule = lambda completions, **kwargs: [-1.0 if "flagged" in text else 0.0 for text in completions]  # noqa: E731
        with patch.object(Endpoint, "sample_many", return_value=samples) as sample_many, \
                patch.object(Endpoint, "complete_many_full", side_effect=judge):
            summary = kto_data.build(self.spec, kto_data.Plan(0.25, False), self.run, 7, [rule],
                                     kto_data.load_prompts(self.spec.prompts, None))
        self.assertEqual(sample_many.call_args.kwargs["sampling"], None)
        self.assertEqual(sorted(judged), ["Prose?  clean", "Prose?  clean", "Prose?  refused", "Prose?  refused"])
        self.assertEqual((summary.completions, summary.sample_dropped, summary.blank, summary.rule_flagged),
                         (8, 0, 2, 2))
        self.assertEqual((summary.judged, summary.judged_no, summary.judge_dropped), (4, 2, 0))
        self.assertEqual(len(self.rows(kto_data.SAMPLES)), 8)
        labelled = self.rows(kto_data.LABELLED)
        self.assertEqual(sum(row["label"] for row in labelled), 2)
        self.assertTrue(all(row["label"] == (row["completion"] == " clean") for row in labelled))
        self.assertEqual({row["prompt"] for row in self.rows(kto_data.EVAL)}, {"p3"})
        self.assertEqual(len(self.rows(kto_data.TRAIN)), 6)

    # One class missing from training is fatal, and the labelled rows remain for inspection.
    def test_single_class_is_fatal(self):
        samples = [[Sample(" clean", "stop")] for _ in range(8)]
        with patch.object(Endpoint, "sample_many", return_value=samples), \
                patch.object(Endpoint, "complete_many_full",
                             side_effect=lambda messages, *args, **kwargs: [Reply("Yes", "")] * len(messages)):
            with self.assertRaisesRegex(TrlxError, "no undesirable"):
                kto_data.build(self.spec, kto_data.Plan(0.25, False), self.run, 7, [],
                               kto_data.load_prompts(self.spec.prompts, None))
        self.assertTrue((self.run / kto_data.LABELLED).is_file())
        self.assertFalse((self.run / kto_data.TRAIN).exists())


class Completions(unittest.TestCase):
    def setUp(self):
        self.endpoint = Endpoint("http://host/v1", "model", None, 5, 0, route="completions")

    # The text route posts to /completions and refuses chat requests.
    def test_route(self):
        self.assertEqual(self.endpoint.url, "http://host/v1/completions")
        with self.assertRaisesRegex(DatasetError, "chat/completions route"):
            self.endpoint.complete_full([{"role": "user", "content": "x"}])
        with self.assertRaisesRegex(DatasetError, "route must be"):
            Endpoint("http://host/v1", "model", None, 5, 0, route="embeddings")

    # Samples follow the server's choice index; a short list is malformed, not a smaller n.
    def test_samples_are_ordered_and_counted(self):
        reply = {"choices": [{"index": 1, "text": "b", "finish_reason": "length"},
                             {"index": 0, "text": "a", "finish_reason": "stop"}]}
        self.assertEqual(self.endpoint._extract_samples(reply, 2), [Sample("a", "stop"), Sample("b", "length")])
        with self.assertRaisesRegex(DatasetError, "expected 3"):
            self.endpoint._extract_samples(reply, 3)
        with self.assertRaisesRegex(DatasetError, "no choices"):
            self.endpoint._extract_samples({"choices": [{"index": 0}]}, 1)

    # With saving off nothing is written or announced, and a bad reply is quoted in the error instead.
    def test_unsaved_responses_leave_no_files(self):
        import io

        root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent)))
        endpoint = Endpoint("http://host/v1", "model", None, 5, 0, route="completions", save_responses=False)
        good = json.dumps({"choices": [{"index": 0, "text": "a", "finish_reason": "stop"}]}).encode()
        with patch("dataset.endpoint.RESPONSE_DIR", root / "responses"), \
                patch("dataset.endpoint.urllib.request.urlopen", side_effect=[io.BytesIO(good), io.BytesIO(b"not json")]):
            self.assertEqual(endpoint.sample("p", 1, 4), [Sample("a", "stop")])
            with self.assertRaisesRegex(DatasetError, "reply began 'not json'"):
                endpoint.sample("p", 1, 4)
        self.assertFalse((root / "responses").exists())


# Chat sampling (SPEC 2.12). A wrong row here still trains: an end of turn taught after a
# reply the limit stopped, or a reply without an answer kept as a row.
class Chat(unittest.TestCase):
    def setUp(self):
        self.root = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent)))
        (self.root / "judge.prompt").write_text("Prose? {text}")
        (self.root / "prompts.jsonl").write_text("".join(json.dumps({"prompt": f"p{index}"}) + "\n" for index in range(4)))
        self.doc = document(self.root)
        self.doc["sampling"]["prompts"] = str(self.root / "prompts.jsonl")
        del self.doc["sampling"]["min_tokens"]
        self.doc["sampling"]["chat"] = True
        self.spec = config.from_document(self.doc, "kto", path=self.root / "run.toml").generation
        self.run = self.root / "run"
        self.run.mkdir()

    # Reads a published stage file back as rows.
    def rows(self, name):
        return [json.loads(line) for line in (self.run / name).read_text().splitlines()]

    # A minimum length has no meaning for a reply kept as received.
    def test_min_tokens_is_rejected(self):
        self.assertTrue(self.spec.chat)
        self.assertIsNone(self.spec.min_tokens)
        self.doc["sampling"]["min_tokens"] = 4
        with self.assertRaisesRegex(TrlxError, "not used with"):
            config.from_document(self.doc, "kto", path=self.root / "run.toml")

    # The endpoint's finish reason reaches the Reply; a value of another type is malformed.
    def test_reply_keeps_finish_reason(self):
        endpoint = Endpoint("http://host/v1", None, None, 5, 0)
        message = {"content": "a", "reasoning_content": "r"}
        self.assertEqual(endpoint._extract({"choices": [{"message": message, "finish_reason": "length"}]}),
                         Reply("a", "r", "length"))
        self.assertIsNone(endpoint._extract({"choices": [{"message": message}]}).finish_reason)
        with self.assertRaisesRegex(DatasetError, "finish_reason"):
            endpoint._extract({"choices": [{"message": message, "finish_reason": 3}]})

    # The Context reaches every sampling request and nothing else: not the judge, not a data
    # file. The run keeps its own copy, so a later edit of the operator's file changes nothing.
    def test_context_goes_to_sampling_requests_only(self):
        context = [{"role": "system", "content": "S"}, {"role": "user", "content": "source document"}]
        (self.root / "context.json").write_text(json.dumps(context))
        self.doc["sampling"]["context"] = "context.json"
        cfg = config.from_document(self.doc, "kto", path=self.root / "run.toml")
        self.assertEqual(cfg.generation.context, context)
        sent, judged = [], []

        def complete(messages, concurrency, max_tokens, *, on_complete=None, label, **kwargs):
            sampling = label == "sampling chat replies"
            (sent if sampling else judged).extend(messages)
            replies = [Reply((" clean", " refused")[position % 2], "", "stop") if sampling else
                       Reply("No" if "refused" in message[-1]["content"] else "Yes", "")
                       for position, message in enumerate(messages)]
            for position, reply in enumerate(replies):
                if on_complete is not None:
                    on_complete(position, reply)
            return replies

        with patch.object(Endpoint, "complete_many_full", side_effect=complete):
            kto_data.build(cfg.generation, kto_data.Plan(0.25, False), self.run, 7, [],
                           kto_data.load_prompts(cfg.generation.prompts, None))
        self.assertEqual(sent[0], context + [{"role": "user", "content": "p0"}])
        self.assertEqual(len(sent), 8)
        self.assertTrue(all(len(messages) == 1 for messages in judged))
        for name in (kto_data.SAMPLES, kto_data.LABELLED, kto_data.TRAIN, kto_data.EVAL):
            self.assertNotIn("source document", (self.run / name).read_text())
        directory = self.root / "snapshot"
        directory.mkdir()
        snapshot = train._write_snapshot(cfg, directory, [0], "single")
        (self.root / "context.json").write_text("[]")
        worker = config.load(snapshot, "kto", resolved=True)
        self.assertEqual(worker.document["sampling"]["context"], "prompts/context.json")
        self.assertEqual(worker.generation.context, context)

    # A Context has no meaning without chat messages, and a file of another shape is refused before any request.
    def test_context_rules(self):
        (self.root / "context.json").write_text(json.dumps({"role": "user", "content": "not a list"}))
        self.doc["sampling"]["context"] = "context.json"
        with self.assertRaisesRegex(TrlxError, "Context must be a JSON array"):
            config.from_document(self.doc, "kto", path=self.root / "run.toml")
        plain = document(self.root)
        plain["sampling"]["context"] = "context.json"
        with self.assertRaisesRegex(TrlxError, "requires .*--sample-chat"):
            config.from_document(plain, "kto", path=self.root / "run.toml")
        saved = dict(self.doc, sampling={"samples": "samples.jsonl", "chat": True, "judge": True,
                                         "context": "context.json"})
        with self.assertRaisesRegex(TrlxError, "sends no sampling request; remove .*context"):
            config.from_document(saved, "kto", path=self.root / "run.toml")

    # Replies are kept as received; the files are conversational; a reply stopped inside its
    # answer is marked as not ended, and a reply with a blank answer is rejected and has no row.
    def test_chat_rows(self):
        # Two replies for each of the four prompts, in request order: (answer, reasoning, finish reason).
        received = [(" clean", "think a", "stop"), (" refused", "", "stop"),
                    (" unfinished", "think b", "length"), ("", "think c", "length"),
                    ("", "", "stop"), (" clean", "think d", "stop"),
                    (" refused", "think e", "stop"), (" clean", "think f", "stop")]
        sent, judged = [], []

        # Stands in for the client on both routes of use: sampling first, then judging.
        def complete(messages, concurrency, max_tokens, *, on_complete=None, label, **kwargs):
            if label == "sampling chat replies":
                sent.extend(messages)
                self.assertIsNone(kwargs["sampling"])
                # As the client does with no retries left: a rejected reply is a dropped request.
                replies = [None if kwargs["accept"](Reply(*reply)) else Reply(*reply) for reply in received]
            else:
                judged.extend(message[0]["content"] for message in messages)
                replies = [Reply("No" if "refused" in message[0]["content"] else "Yes", "") for message in messages]
            for position, reply in enumerate(replies):
                if on_complete is not None and reply is not None:
                    on_complete(position, reply)
            return replies

        with patch.object(Endpoint, "sample_many") as sample_many, \
                patch.object(Endpoint, "complete_many_full", side_effect=complete):
            summary = kto_data.build(self.spec, kto_data.Plan(0.25, False), self.run, 7, [],
                                     kto_data.load_prompts(self.spec.prompts, None))
        sample_many.assert_not_called()
        self.assertEqual(sent[:3], [[{"role": "user", "content": "p0"}]] * 2 + [[{"role": "user", "content": "p1"}]])
        # Blank answers never reach the judge, and the gate reads the answer without its reasoning.
        self.assertEqual(sorted(judged), sorted(f"Prose? {answer}" for answer, _, _ in received if answer))
        samples = self.rows(kto_data.SAMPLES)
        self.assertEqual(samples[2], {"prompt": "p1", "completion": " unfinished", "reasoning": "think b",
                                      "finish_reason": "length"})
        labelled = self.rows(kto_data.LABELLED)
        self.assertEqual(len(samples), 6)
        self.assertTrue(all(row["completion"].strip() for row in labelled))
        self.assertEqual([row["label"] for row in labelled], [True, False, True, True, False, True])
        self.assertEqual([row["ended"] for row in labelled], [True, True, False, True, True, True])
        self.assertEqual((summary.chat, summary.sample_dropped, summary.unfinished, summary.judge_split, summary.blank),
                         (True, 2, 1, 0, 0))
        self.assertIn("1 stopped inside the answer", kto_data.render_summary(summary, None))
        train = self.rows(kto_data.TRAIN)
        self.assertEqual(len(train), 4)
        self.assertEqual({row["prompt"][0]["content"] for row in self.rows(kto_data.EVAL)}, {"p3"})
        unfinished = next(row for row in train if not row["ended"])
        self.assertEqual(unfinished, {"prompt": [{"role": "user", "content": "p1"}],
                                      "completion": [{"role": "assistant", "content": " unfinished"}],
                                      "label": True, "ended": False, "reasoning": "think b"})
        # The samples file is valid input for --samples-file with chat, and only with its reasoning.
        ref = config.dataset_ref(self.root / "run.toml", "[sampling].samples", str(self.run / kto_data.SAMPLES))
        self.assertEqual(kto_data.load_samples(ref, None, None, chat=True), samples)
        (self.root / "old.jsonl").write_text(json.dumps({"prompt": "p", "completion": "c", "finish_reason": "stop"}) + "\n")
        old = config.dataset_ref(self.root / "run.toml", "[sampling].samples", str(self.root / "old.jsonl"))
        with self.assertRaisesRegex(TrlxError, "missing: reasoning"):
            kto_data.load_samples(old, None, None, chat=True)
        # A saved reply without an answer is refused, as sampling would have rejected it.
        (self.root / "blank.jsonl").write_text(json.dumps({"prompt": "p", "completion": " ", "reasoning": "r",
                                                           "finish_reason": "length"}) + "\n")
        blank = config.dataset_ref(self.root / "run.toml", "[sampling].samples", str(self.root / "blank.jsonl"))
        with self.assertRaisesRegex(TrlxError, "row 1: 'completion' is blank"):
            kto_data.load_samples(blank, None, None, chat=True)


if __name__ == "__main__":
    unittest.main()
