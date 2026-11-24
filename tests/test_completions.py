"""Generation previews: which batches are shown, and how a repeat is reported."""

import collections
import types
import unittest

from trlx import completions


# A trainer exposing only the generation buffers the callback reads.
def _trainer(prompts, texts):
    logs = {"prompt": collections.deque(prompts), "completion": collections.deque(texts),
            "rewards": {"r": collections.deque([0.0] * len(texts))},
            "advantages": collections.deque([0.0] * len(texts)), "extra": {}}
    return types.SimpleNamespace(_logs=logs, log_completions=True, reward_weights=[1.0], reward_func_names=["r"])


class PreviewTest(unittest.TestCase):
    def _callback(self, trainer):
        events = []
        callback = completions.callback_class()(events.append, None)
        callback.bind(trainer)
        return callback, events

    # A collapsed policy repeats identical completions for new prompts; each is a new batch.
    def test_identical_completions_for_new_prompts_are_shown(self):
        trainer = _trainer(["p1", "p2"], ["333", "333"])
        callback, events = self._callback(trainer)
        callback.on_log(None, types.SimpleNamespace(global_step=1), None)
        trainer._logs["prompt"] = collections.deque(["p3", "p4"])
        callback.on_log(None, types.SimpleNamespace(global_step=2), None)
        self.assertEqual([len(e["samples"]) for e in events], [2, 2])
        self.assertNotIn("skipped", events[1])

    # A repeat of the same batch is not shown again, and the console says why.
    def test_repeated_batch_reports_why_it_is_not_shown(self):
        trainer = _trainer(["p1"], ["text"])
        callback, events = self._callback(trainer)
        callback.on_log(None, types.SimpleNamespace(global_step=4), None)
        callback.on_log(None, types.SimpleNamespace(global_step=5), None)
        self.assertEqual(events[1]["samples"], [])
        self.assertEqual(events[1]["skipped"], 4)
        expected = "Generations at step 5: not shown; identical to the batch shown at step 4"
        self.assertEqual(events[1]["message"], expected)
        self.assertEqual(completions.render(5, [], 120, color=True, skipped=4), expected)


if __name__ == "__main__":
    unittest.main()
