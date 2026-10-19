# DeepSeek-V4-Flash QAT

Quantization-aware SFT of `deepseek-ai/DeepSeek-V4-Flash-0731` that publishes a
checkpoint in the source's own layout and formats (FP8 attention and shared
experts, FP4 routed experts), byte-identical except for the trained tensors.
Training keeps BF16 masters, computes every forward on the quantized weights,
and exports `Q(master)`; nothing is requantized afterwards.

Everything runs from the repository root with `deepseek/venv/bin/python`
(a uv environment built from `deepseek/automodel/uv.lock`; NeMo AutoModel is
the training engine) and the model snapshot under
`deepseek/models--deepseek-ai--DeepSeek-V4-Flash-0731/`.

## Train

```sh
deepseek/venv/bin/python -m deepseek.qat.launch [options]
```

The recipe (`--config`, default `deepseek/qat/full-train.yaml`; 8 GPUs) holds
every persistent setting. Options name what changes between runs; `--help`
lists them with types, defaults, and constraints. The common ones:

| option | meaning |
|---|---|
| `--dataset PATH` | training rows: JSONL, one user turn, one assistant turn, a `reasoning` string; the last `--holdout N` rows are held out |
| `--dataset-eval PATH` | a separate held-out file instead of the split |
| `--dataset-ood PATH` | rows outside the training distribution, scored as `ood` at every validation |
| `--learning-rate R` | dense rate (attention and shared expert) |
| `--expert-learning-rate R` | routed experts' rate |
| `--max-steps`, `--eval-steps`, `--warmup-steps` | schedule |
| `--experts-only` | freeze every dense tensor |
| `--dense-start-step S` | dense tensors start updating at step S |
| `--export`, `--keep-exports K` | export a complete checkpoint at every validation, keep the newest K |
| `--gpus all\|0,1` | GPUs, one rank each |
| `--set KEY=VALUE` | any other recipe key |

Which routed experts train is not an option. The model routes each token to 6
of its 256 experts per layer, and only experts that receive enough of the
training data can learn; the launcher scores the training rows at the run's
rank count with the recipe's `expert_selection` policy, caches the result under
`deepseek/selections/` keyed by the data, the rank count, and the policy, and
trains those experts. The rest stay byte-identical. A new dataset costs one
scoring pass of a few minutes, once.

The console shows phases, the live table, and the outcome; a waiting line
appears when nothing has been printed for a minute, and a failure prints the
last traceback from the log. Everything the children print is in the run's
`log.txt`. Over SSH, `nohup ... > /dev/null &` lets a run outlive the session.
Each run gets `deepseek/runs/YYYYMMDD-N--<recipe>--<dataset>/`:

```
config.yaml            the recipe with every option applied; the run reads this file
expert-selection.json  the experts that train
command.txt            the exact commands
log.txt                all ranks' output
progress.txt      the live table: one row per step, one line per validation
progress.jsonl    every measurement as JSON, written as taken
report.json       the final report
step-N/           exports (--export); latest -> the newest
verify.json       written by publish
```

The table's leading columns are the training loss, the held-out and `ood`
losses with their change from baseline, and the fraction of dense and expert
values whose published code changed since the start. In this setup a weight
changes in the artifact only when its master has drifted past a quantization
boundary, so those fractions, not the loss, show whether a run is publishing
anything.

## Publish

```sh
deepseek/venv/bin/python -m deepseek.qat.publish deepseek/runs/<run> --latest --out DIR
```

Takes a run's export (`--latest` or `--step N`), checks that it differs from
the source in exactly the tensors it replaced, reloads it and checks the probe
logits bit for bit, and only then copies it to `DIR` (staged; `--force` to
replace). The result is a standalone checkpoint that loads through the same
Transformers and vLLM paths as the source. The console shows each check and
the outcome; the checks' full output is in `<run>/publish-log.txt`, and
`<run>/verify.json` records the results. Nothing is published when a check
fails.

## Tests

```sh
deepseek/venv/bin/python -B -m unittest discover -s deepseek/tests -t .
```

CPU, under a minute; the data tests need the snapshot.

## Layout

```
deepseek/qat/          project code (imports nothing from trlx)
deepseek/qat/*.yaml    recipes: full-train (43 layers, 8 GPUs), proxy-train (4-layer proxy, 2 GPUs)
deepseek/automodel/    NeMo AutoModel source, with two small patches
deepseek/container/    training-host image and verifier
deepseek/runs/         run directories
deepseek/selections/   expert-selection cache
deepseek/exports/      checkpoints and logs from before the launcher
deepseek/tests/        unittest
```
