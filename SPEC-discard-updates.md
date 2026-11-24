# Discarding spiked updates

Status: implemented.

## Purpose

LoRA training of `google/gemma-4-31B` produces optimizer updates whose gradient norm
is far above normal while the loss is ordinary. Replay against an FP32 reference showed
such a gradient is mostly numerical error. Discarding these updates keeps them out of
the weights and the optimizer state.

## Behaviour

- `--discard-grad-norm-above VALUE`, accepted by every training method. VALUE is a
  finite positive number. CLI only: no config key, not recorded in the run snapshot.
  A resumed run applies it only when the flag is passed again.
- At each optimizer step, the pre-clip global gradient norm the Trainer computes (the
  logged `grad_norm`) is compared with VALUE. A norm above VALUE, NaN, or infinite
  discards the update: the optimizer step is skipped, so weights and optimizer state are
  unchanged. Any other update is clipped by `max_grad_norm` and applied as without the flag.
- A discarded step still counts: `global_step`, the LR schedule, and the logging,
  evaluation, and checkpoint intervals advance. Its rows are not retried.
- Works with any `max_grad_norm`, on one GPU and under `ddp` and `fsdp`. Every rank
  decides from the same global norm.
- Rejected with `deepspeed`, which applies updates from its own gradient copies.
- Without the flag, behaviour is unchanged.

## Record and display

- `metrics.jsonl`: a discarded step's record keeps its measured `grad_norm` and adds
  `"discarded": true`.
- The shared metrics renderer marks discarded rows in line output, the TUI, and `trlx show`.

## Tests

- An update above VALUE, and one with a NaN norm, leaves adapter weights and optimizer
  state identical and advances `global_step`. One at or below VALUE is applied.
- A discarded step's metrics record carries `"discarded": true`. The flag rejects
  non-finite and non-positive values.
