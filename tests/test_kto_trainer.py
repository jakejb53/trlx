"""Conversational KTO rows: the unfinished assistant turn and the mapped reasoning (SPEC 2.2, 2.12).

Both fail silently when wrong: a row trains with an end of turn it never had, or
without the reasoning the operator asked for. A small tokenizer with a Jinja
chat template stands in for a model; no model or GPU is used.
"""

import json
import types
import unittest
from unittest.mock import Mock

from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _tokenize

from trlx import TrlxError, data_profile, kto_trainer, reasoning

SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
WORDS = "user assistant describe the sea it is wide and think about water".split()
# ChatML with an optional think block; the turn ends with two tokens, so removing one id is not enough.
TEMPLATE = ("{% for m in messages %}<|im_start|> {{ m['role'] }} "
            "{% if m['role'] == 'assistant' and m.get('reasoning_content') %}"
            "<think> {{ m['reasoning_content'] }} </think> {% endif %}"
            "{{ m['content'] }} <|im_end|> <|im_end|> {% endfor %}"
            "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")
RESPONSE_TEMPLATE = {"defaults": {"role": "assistant"},
                     "fields": {"reasoning_content": {"open": "<think>", "close": "</think>", "content": "text"},
                                "content": {"close": "<|im_end|>", "content": "text"}}}


# A word-level tokenizer whose special tokens are single ids, with the template above.
def tokenizer(template=TEMPLATE):
    core = Tokenizer(models.WordLevel({word: index for index, word in enumerate(["<unk>", *SPECIAL, *WORDS])},
                                      unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    result = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="<unk>", eos_token="<|im_end|>",
                                     additional_special_tokens=SPECIAL)
    result.chat_template = template
    return result


# One row as TRL's preparation leaves it: message lists plus the ids of the prompt and of the complete turn.
def prepared(processor, completion):
    prompt = [{"role": "user", "content": "describe the sea"}]
    prompt_ids = _tokenize(processor, prompt, add_generation_prompt=True)["input_ids"]
    complete = _tokenize(processor, prompt + completion)["input_ids"]
    return {"prompt": prompt, "completion": completion, "prompt_ids": prompt_ids,
            "completion_ids": complete[len(prompt_ids):], "ended": False}


class UnfinishedTurn(unittest.TestCase):
    def setUp(self):
        self.processor = tokenizer()

    # The ids stop at the last answer token: both end-of-turn tokens are gone, the reasoning stays.
    def test_end_of_turn_is_left_out(self):
        row = prepared(self.processor, [{"role": "assistant", "content": "it is wide and",
                                         "reasoning_content": "think about water"}])
        ids = kto_trainer._unfinished_completion_ids(row, self.processor, "train", 0)
        self.assertEqual(self.processor.decode(row["completion_ids"]),
                         "<think> think about water </think> it is wide and <|im_end|> <|im_end|>")
        self.assertEqual(self.processor.decode(ids), "<think> think about water </think> it is wide and")
        self.assertEqual(ids, row["completion_ids"][:-2])

    # The assessment counts the tokens the trainer trains.
    def test_profile_uses_the_same_tokens(self):
        row = prepared(self.processor, [{"role": "assistant", "content": "it is wide and"}])
        prompt, encoded, changed = data_profile._prompt_completion(self.processor, row, "completion", unfinished=True)
        self.assertFalse(changed)
        self.assertEqual(encoded["input_ids"][len(prompt):],
                         kto_trainer._unfinished_completion_ids(row, self.processor, "train", 0))

    # A processor that cannot render an unfinished turn stops the run, naming the row.
    def test_refusing_processor_is_fatal(self):
        row = prepared(self.processor, [{"role": "assistant", "content": "it is wide"}])
        refusing = Mock()
        refusing.apply_chat_template.side_effect = NotImplementedError("does not support continue_final_message")
        with self.assertRaisesRegex(TrlxError, "train dataset row 3: ended is false.*continue_final_message"):
            kto_trainer._unfinished_completion_ids(row, refusing, "train", 2)

    # Through the trainer's own preparation: only the row marked as not ended loses the end of
    # its turn, and the KL ids are derived from the corrected ids.
    def test_preparation_corrects_only_unfinished_rows(self):
        prompt = [{"role": "user", "content": "describe the sea"}]
        rows = [{"prompt": prompt, "completion": [{"role": "assistant", "content": text}], "label": ended, "ended": ended}
                for text, ended in (("it is wide", True), ("it is wide and", False))]
        # The attributes TRL's preparation reads; no model is constructed.
        trainer = object.__new__(kto_trainer.EndedKTOTrainer)
        trainer._tokenizer, trainer.calculate_KL = self.processor, True
        trainer.desirable_weight = trainer.undesirable_weight = 1.0
        args = types.SimpleNamespace(dataset_num_proc=None, max_length=None, per_device_train_batch_size=2)
        result = trainer._prepare_dataset(Dataset.from_list(rows), self.processor, args, "train")
        self.assertEqual([self.processor.decode(ids) for ids in result["completion_ids"]],
                         ["it is wide <|im_end|> <|im_end|>", "it is wide and"])
        self.assertEqual(result["KL_completion_ids"], [result["completion_ids"][1], result["completion_ids"][0]])

    # No answer token means nothing to train on, as for a plain-text row.
    def test_empty_answer_is_fatal(self):
        row = prepared(self.processor, [{"role": "assistant", "content": ""}])
        with self.assertRaisesRegex(TrlxError, "completion is empty"):
            kto_trainer._unfinished_completion_ids(row, self.processor, "train", 0)


class Reasoning(unittest.TestCase):
    # A kto config as reasoning.prepare reads it: no sft settings exist on its args.
    def config(self):
        return types.SimpleNamespace(
            method=types.SimpleNamespace(name="kto"), args=types.SimpleNamespace(),
            dataset=types.SimpleNamespace(include_reasoning=True, reasoning_only_loss=False),
            prompts={"response_template": json.dumps(RESPONSE_TEMPLATE)})

    def rows(self, *reasonings):
        return Dataset.from_list([{"prompt": [{"role": "user", "content": "describe the sea"}],
                                   "completion": [{"role": "assistant", "content": "it is wide"}],
                                   "reasoning": text, "label": True} for text in reasonings])

    # The reasoning lands in the template's field of the assistant message; a row without it is unchanged in effect.
    def test_reasoning_is_mapped_into_the_assistant_message(self):
        processor = tokenizer()
        train, evaluation = reasoning.prepare(self.config(), processor, self.rows("think about water", ""), None)
        self.assertIsNone(evaluation)
        self.assertEqual(train[0]["completion"][0]["reasoning_content"], "think about water")
        self.assertEqual(train[1]["completion"][0]["reasoning_content"], "")
        rendered = [processor.apply_chat_template(row["prompt"] + row["completion"], tokenize=False) for row in train]
        self.assertIn("<think> think about water </think> it is wide", rendered[0])
        self.assertNotIn("<think>", rendered[1])

    # The table is written in batches of 1000 rows: reasoning that first appears after a
    # batch without any must still be stored, so the field's type cannot depend on row order.
    def test_reasoning_after_a_batch_without_any(self):
        train, _ = reasoning.prepare(self.config(), tokenizer(), self.rows(*[""] * 1000, "think about water"), None)
        self.assertEqual(train[1000]["completion"][0]["reasoning_content"], "think about water")
        self.assertEqual(train[0]["completion"][0]["reasoning_content"], "")

    # A template that does not render the field would drop the reasoning without a word.
    def test_unrendered_reasoning_is_fatal(self):
        silent = tokenizer(TEMPLATE.replace("m.get('reasoning_content')", "false"))
        with self.assertRaisesRegex(TrlxError, "train row 1: chat template does not render"):
            reasoning.prepare(self.config(), silent, self.rows("think about water"), None)

    # Without the column the option would do nothing, so it is refused and names the split.
    def test_missing_reasoning_column_is_fatal(self):
        with self.assertRaisesRegex(TrlxError, "train dataset has no 'reasoning' column"):
            reasoning.prepare(self.config(), tokenizer(), self.rows("think").remove_columns("reasoning"), None)

    # Plain-text rows have no assistant message to hold the reasoning.
    def test_plain_text_rows_are_fatal(self):
        plain = Dataset.from_list([{"prompt": "describe", "completion": "it is wide", "reasoning": "think",
                                    "label": True}])
        with self.assertRaisesRegex(TrlxError, "requires conversational rows"):
            reasoning.prepare(self.config(), tokenizer(), plain, None)


if __name__ == "__main__":
    unittest.main()
