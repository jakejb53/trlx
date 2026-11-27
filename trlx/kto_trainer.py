"""KTOTrainer that scores a cut completion without an end-of-text token (SPEC 2.12).

TRL appends the tokenizer's EOS token to every plain-text completion before it
tokenizes the row. For a completion that the data preparation cut, that token
is false: the text did not end there, and training on it teaches the model to
stop after a complete sentence, including directly after the prompt.

The dataset states the fact per row in the boolean `ended` column
(kto_data.build writes it). A row with `ended` false loses the trailing EOS id
after TRL's preparation. A row with `ended` true keeps it, and so does every
row of a dataset without the column, or with a null value, which is TRL's
stock behaviour.

Depends on TRL internals pinned by pyproject.toml: `_prepare_dataset`, its
`completion_ids` and `KL_completion_ids` columns, and the rotation that derives
the second from the first.
"""

from datasets import Dataset
from trl import KTOTrainer

from trlx import TrlxError

# Dataset column: False when the completion was cut and did not end by itself.
ENDED_COLUMN = "ended"


class EndedKTOTrainer(KTOTrainer):
    # Runs TRL's preparation unchanged, then removes the EOS id it appended from
    # every row marked as not ended. TRL derives KL_completion_ids from
    # completion_ids inside its own preparation, so they are derived again here
    # from the corrected ids; otherwise the KL pairs would still end in EOS.
    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        dataset = super()._prepare_dataset(dataset, processing_class, args, dataset_name)
        if not isinstance(dataset, Dataset) or ENDED_COLUMN not in dataset.column_names:
            return dataset
        eos = self._tokenizer.eos_token_id

        def strip_eos(example, index):
            # Only an explicit False removes the token; null means the row does not say.
            if example[ENDED_COLUMN] is not False:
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

        dataset = dataset.map(strip_eos, with_indices=True, desc=f"Removing EOS from cut {dataset_name} completions")
        if self.calculate_KL:
            # The same rotation as TRL's add_kl_completion_ids, over the same batch size.
            def add_kl_completion_ids(examples):
                examples["KL_completion_ids"] = [examples["completion_ids"][-1]] + examples["completion_ids"][:-1]
                return examples

            dataset = dataset.map(add_kl_completion_ids, batched=True, batch_size=args.per_device_train_batch_size,
                                  desc=f"Extracting KL {dataset_name} dataset")
        return dataset
