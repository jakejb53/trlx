"""KTOTrainer that trains each plain-text row on its whole completion, and a cut
completion without an end-of-text token (SPEC 2.12).

TRL takes the completion tokens of a plain-text row as the tokens of prompt plus
completion after the token count of the prompt alone. When a token of the joint
text spans the boundary (a prompt that ends inside a word or with a space), the
counts differ and the completion loses its first tokens. The completion is
therefore tokenized again here, alone: the row is then the prompt's own tokens
followed by the tokens of the completion text, which is what generation after
that prompt produces.

TRL appends the tokenizer's EOS token to every plain-text completion before it
tokenizes the row. For a completion that the data preparation cut, that token
is false: the text did not end there, and training on it teaches the model to
stop after a complete sentence, including directly after the prompt.

The dataset states the fact per row in the boolean `ended` column
(kto_data.build writes it). A row with `ended` false loses the trailing EOS id
after TRL's preparation. A row with `ended` true keeps it, and so does every
row of a dataset without the column, or with a null value, which is TRL's
stock behaviour. A conversational row with `ended` false is tokenized again
without the tokens that end its assistant turn (_unfinished_completion_ids).

Depends on TRL internals pinned by pyproject.toml: `_prepare_dataset`, its
`prompt_ids`, `completion_ids`, and `KL_completion_ids` columns, the rotation
that derives the third from the second, the `prompt` and `completion` columns it
leaves in the prepared dataset (text with the EOS token appended, or message
lists), and `trl.data_utils._tokenize`.
"""

import json

from datasets import Dataset
from trl import KTOTrainer
from trl.data_utils import _tokenize

from trlx import TrlxError

# Dataset column: False when the completion was cut and did not end by itself.
ENDED_COLUMN = "ended"


# The completion ids of a conversational row whose assistant turn did not end: the
# conversation is tokenized again with continue_final_message, which stops after the
# answer and leaves out the tokens that end the turn. A chat template can end a turn
# with any number of tokens, so removing one EOS id, as for plain text, is not valid here.
# TRL passes a row's chat_template_kwargs to the prompt tokenization too, so the row
# cannot request this itself. The tools and template options are TRL's own for the row.
# A processor that cannot render an unfinished turn is a fatal error (SPEC 2.12).
def _unfinished_completion_ids(example, processing_class, dataset_name, index):
    where = f"{dataset_name} dataset row {index + 1}: {ENDED_COLUMN} is false"
    tools = example.get("tools")
    tools = json.loads(tools) if isinstance(tools, str) else tools
    kwargs = {"tools": tools, **(example.get("chat_template_kwargs") or {})}
    try:
        ids = list(_tokenize(processing_class, example["prompt"] + example["completion"],
                             continue_final_message=True, **kwargs)["input_ids"])
    except (ValueError, TypeError, KeyError, NotImplementedError) as error:
        raise TrlxError(f"{where}, but the processor cannot render an assistant turn without its end: "
                        f"{error}") from error
    prompt_ids = list(example["prompt_ids"])
    if ids[:len(prompt_ids)] != prompt_ids:
        raise TrlxError(f"{where}, but the conversation without the end of its turn does not start with the "
                        "prompt's own tokens; cannot separate the completion")
    if len(ids) >= len(prompt_ids) + len(example["completion_ids"]):
        raise TrlxError(f"{where}, but the processor removed no token for the end of the turn")
    if len(ids) == len(prompt_ids):
        raise TrlxError(f"{where} but the completion is empty, so no token would be left to train on; "
                        "leave such a row out of the dataset")
    return ids[len(prompt_ids):]


class EndedKTOTrainer(KTOTrainer):
    # Runs TRL's preparation unchanged, then replaces the completion ids of every
    # plain-text row with the tokens of its completion text alone, and removes
    # the EOS id TRL appended from every row marked as not ended. TRL derives
    # KL_completion_ids from completion_ids inside its own preparation, so they
    # are derived again here from the corrected ids; otherwise the KL pairs
    # would still hold TRL's ids.
    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        dataset = super()._prepare_dataset(dataset, processing_class, args, dataset_name)
        if not isinstance(dataset, Dataset):
            return dataset
        # A conversational row is tokenized through the chat template, whose
        # boundary is a template token; only plain text is tokenized again.
        plain = len(dataset) > 0 and isinstance(dataset[0]["completion"], str)
        has_ended = ENDED_COLUMN in dataset.column_names
        if not plain and not has_ended:
            return dataset
        eos = self._tokenizer.eos_token_id

        def correct(example, index):
            if plain:
                # The text already ends with the EOS token TRL appended. No
                # special tokens: a BOS belongs to the prompt, not to this part.
                example["completion_ids"] = self._tokenizer(example["completion"],
                                                            add_special_tokens=False)["input_ids"]
            # Only an explicit False removes the token; null means the row does not say.
            if not has_ended or example[ENDED_COLUMN] is not False:
                return example
            if not plain:
                example["completion_ids"] = _unfinished_completion_ids(example, processing_class, dataset_name, index)
                return example
            ids = example["completion_ids"]
            if not ids or ids[-1] != eos:
                raise TrlxError(f"{dataset_name} dataset row {index + 1}: expected the completion to end with the "
                                f"EOS token id {eos} that the trainer appends, but it does not; cannot remove it "
                                f"for a row with {ENDED_COLUMN} = false")
            if len(ids) == 1:
                raise TrlxError(f"{dataset_name} dataset row {index + 1}: {ENDED_COLUMN} is false but the completion "
                                "is empty, so no token would be left to train on. A blank completion ended by "
                                f"itself: set {ENDED_COLUMN} to true for it")
            example["completion_ids"] = ids[:-1]
            return example

        dataset = dataset.map(correct, with_indices=True, desc=f"Correcting {dataset_name} completion tokens")
        if self.calculate_KL:
            # The same rotation as TRL's add_kl_completion_ids, over the same batch size.
            def add_kl_completion_ids(examples):
                examples["KL_completion_ids"] = [examples["completion_ids"][-1]] + examples["completion_ids"][:-1]
                return examples

            dataset = dataset.map(add_kl_completion_ids, batched=True, batch_size=args.per_device_train_batch_size,
                                  desc=f"Extracting KL {dataset_name} dataset")
        return dataset
