# Qwen4 MoE: architecture differences, challenges, and solutions

Training a Qwen4 MoE (`qwen4_moe`) model with trlx needs four things:

1. `transformers` 5.27.0
2. `--trust-remote-code`, for the tokenizer
3. `--cpu-params`, to keep the n-gram table out of GPU memory
4. `--response-template qwen4-response.json`, for `--include-reasoning`

```sh
trlx sft --model MODEL --dataset DATA --trust-remote-code --cpu-params \
    --include-reasoning --response-template qwen4-response.json
```

The sections below give each difference of the architecture, the problem it caused, and the
solution. All figures are for Qwen4-35B-A3B on two 95 GiB GPUs with `transformers` 5.27.0.

## The architecture

| Part | Size | Relevance for training |
| --- | --- | --- |
| 40 decoder layers: 10 × (3 × Gated DeltaNet, then 1 × Qwen Sparse Attention), each followed by a MoE block | | Two attention types in one stack |
| Mixture of experts: 256 experts per layer, 8 routed and 1 shared per token | about 31.7 billion parameters, about 59 GiB | Not adapted by LoRA (section 5) |
| Per-layer embedding (PLE): one hashed n-gram table, at layer 2 | 20,480,458,752 parameters, 38.15 GiB, one tensor | The memory problem (section 3) |
| Hyper-connections: 4 residual streams | Hidden states are 8,192 wide, 4 × the hidden size of 2,048 | Activation memory |
| Vision tower: 27 blocks | | LoRA `all-linear` targets it |
| MTP layer | about 2 billion parameters in the checkpoint | The model class does not load it |
| The loaded model | 56,028,115,952 parameters, 104.24 GiB in BF16 | |

Qwen4 MoE is separate from the dense Qwen4 architecture, which this file does not cover.

## 1. The model class is in `transformers`, from 5.26.0

**Difference.** The architecture is part of `transformers`: `Qwen4MoeForCausalLM` for text and
`Qwen4MoeForConditionalGeneration` for image and video input. Both arrived in 5.26.0.

**Problem.** trlx pinned `transformers` 5.17.0, which predates the architecture.

**Solution.** `pyproject.toml` pins `transformers==5.27.0`. Every result in this file was
measured with it. 5.27.0 also contains fixes for this architecture, among them "Fix CPU and
disk offload of Qwen4-Exp and Qwen4 MoE" (#51715). trlx was not run with 5.26.0.

## 2. The tokenizer is a reference implementation in Python

**Difference.** Qwen ships the tokenizer, the processor, and the chat encoder as Python code
with the model: `tokenization_qwen4.py`, `processing_qwen4.py`, and `encoding_qwen4.py`. The
encoder renders conversations; the model has no Jinja chat template. Qwen states that
`trust_remote_code=True` is required, that the implementation depends on `tiktoken`, and that
it is the recommended tokenizer.

| Problem | Solution |
| --- | --- |
| Every load of the tokenizer or processor needs the model's code. | `--trust-remote-code` on `trlx sft`. `trlx merge` now accepts `--trust-remote-code` and `--no-trust-remote-code` as well. |
| The tokenizer needs `tiktoken`. | trlx installs `tiktoken` 0.14.0 as a dependency. |
| The tokenizer is not a fast tokenizer and returns no offset mappings. Reasoning validation needs them. | trlx derives the offsets from the token ids and fails the row when the ids do not reproduce the rendered conversation. No option is needed. |
| The processor does not return assistant masks: "return_assistant_tokens_mask is a Jinja-offset feature; use the encoder's render_tokens_and_labels for Qwen4 SFT masks." | None yet. `--assistant-only-loss` is not available. Every token is trained, or use `--reasoning-only-loss`. |

**Why not the compat tokenizer.** The original model also has a `tokenizer-compat/` directory
with a conventional tokenizer and a Jinja template. Qwen provides it "for backward
compatibility only" and warns that "the resulting token IDs can be different". Training on
other token ids than inference uses is not acceptable, so trlx uses the reference tokenizer.

**Behavior of the encoder that affects training data.**

- It always adds a system message, "Reasoning effort is set to high." unless another effort
  is requested. The levels are `xhigh`, `high`, `low`, and `off`; each adds its own message.
- Every assistant turn gets one think block. A row without reasoning renders as
  `<think></think>` followed by the answer.
- Message text cannot produce control tokens: a string such as `<think>` in a user message
  stays ordinary text.
- The encoder has its own training mask, `render_tokens_and_labels`, which excludes the
  system and user turns, the assistant header, and the opening `<think>`. trlx does not use
  it and trains every token, including the added system message.

## 3. One tensor holds 38.15 GiB

**Difference.** The n-gram table of the PLE at layer 2 is a single embedding tensor of
38.15 GiB. It is a lookup: each token position reads 16 rows. The model class declares it in
`_no_placement_params`, and Qwen describes n-gram embeddings as an improvement "without extra
compute or accelerator memory overhead".

**Problem.** With the table on a GPU, no trlx strategy fits two 95 GiB GPUs well:

| Strategy | Result |
| --- | --- |
| `ddp` | 104.24 GiB of weights do not fit one GPU. |
| `fsdp`, which `auto` selects | Out of memory. Each rank holds 54.00 GiB of shards and must also gather the 39.78 GiB of layer 2 for its forward pass. |
| `model-parallel` | Works, with 51.05 GiB and 53.19 GiB of weights on the two GPUs, but with one worker, `sft` only, and the `nll` loss in place of the default. |

**Solution.** `--cpu-params` keeps the declared table in CPU memory and puts the other
66.09 GiB of weights on each worker's GPU. `auto` then selects `ddp`. The lookup runs on the
CPU in about 0.01 seconds for a 2,048-token sequence.

Measured peak GPU memory for one worker, LoRA rank 16 on `all-linear`, gradient
checkpointing, 2,048 tokens, default `chunked_nll` loss:

| Batch per GPU | Peak GPU memory |
| --- | --- |
| 1 | 75.36 GiB |
| 2 | 81.83 GiB |
| 4 | Out of memory |

So a batch of 2 per GPU is the limit at 2,048 tokens. Two workers at batch 2 process the
same 4 examples per step as `model-parallel` at batch 4. Each worker holds its own copy of
the table in system memory: 76 GiB for two workers.

**Two findings behind the solution.**

- PyTorch's `DistributedDataParallel` rejects a model whose registered parameters are on two
  device types, also when the CPU parameter is frozen. trlx therefore holds the table as a
  plain tensor of its module, not as a registered parameter. It is absent from the model's
  state dict, which is why the setting requires LoRA. PyTorch 2.14.0 to 2.15.0 list no change
  to this check.
- The library's balanced device map is not balanced for this model: it adds 1.25 times the
  largest indivisible module to each GPU's share, so the first GPU received about 93 GiB.
  `model-parallel` uses a device map that trlx computes.

**Merges are complete.** `--cpu-params` affects only the model inside a training worker.
Checkpoints of the run hold the LoRA adapter, and `trlx merge` loads the base model from disk
without the setting, so the merged model contains the n-gram table: 105G on disk for this
model.

## 4. The reference tokenizer has no response template

**Difference.** The encoder renders an assistant turn as
`<|im_start|>assistant\n<think>REASONING</think>ANSWER<|im_end|>`. The reference tokenizer
carries no response template that declares this, and TRL recognizes a reasoning format only
from the text of a Jinja chat template.

**Problem.** `--include-reasoning` cannot find the reasoning field:

```
--include-reasoning: cannot resolve reasoning format: Unrecognized chat template, failed to add
response schema.
```

**Solution.** `--response-template qwen4-response.json`. The file is in the repository root.
It is Qwen's official response template, copied verbatim from
`tokenizer-compat/tokenizer_config.json` of the original model:

```json
{
  "defaults": {
    "role": "assistant"
  },
  "start_anchor": "<|im_start|>assistant\n",
  "fields": {
    "reasoning_content": {
      "open": "<think>",
      "close": "</think>",
      "content": "text"
    },
    "tool_calls": {
      "open_pattern": "<tool_call>\\r?\\n<function=(?P<name>.*?)>",
      "close": "</tool_call>",
      "repeats": true,
      "content": "xml-inline",
      "content_args": {
        "tag_pattern": "<parameter=(?P<key>.*?)>\\r?\\n(?P<value>.*?)\\r?\\n</parameter>",
        "value_parser": {
          "name": "text",
          "args": {
            "strip": false
          }
        }
      },
      "transform": {
        "type": "function",
        "function": {
          "name": "{name}",
          "arguments": "{content}"
        }
      }
    },
    "content": {
      "close_pattern": "<\\|im_end\\|>\\s*",
      "content": "text"
    }
  }
}
```

trlx uses only its `reasoning_content` field and that field's markers. A relative path
resolves against the directory of the config file. The template is not written to checkpoints
or merged models.

## 5. LoRA adapts a small part of the weights

The routed experts and the routers are plain parameter tensors, not linear modules, and the
n-gram table is an embedding. LoRA with `all-linear` reaches none of them. Its 714 target
modules, 63,478,912 trainable parameters at rank 16, are in the attention projections, the
shared experts, the PLE projections, the hyper-connections, and the vision tower: 602 in
`model.language_model.layers`, 2 in `hyper_connection_mixer`, 108 in `model.visual.blocks`,
and 2 in `model.visual.merger`. Use `--lora-target-modules` to exclude the vision tower.

## Other properties

- **Kernel.** Without the `causal_conv1d` package, `causal_conv1d_fn` uses a reference
  implementation that is correct and much slower. The linear-attention layers and the PLE use it.
- **Router loss.** `output_router_logits` is false in the model config, so no load-balancing
  loss is part of training.
- **End token.** The tokenizer's end token is `<|im_end|>` (248046) and the model config has
  248044. `transformers` aligns them at the start of training and prints a warning.
- **BF16 rounding.** The same tokens give different outputs at a different sequence length: a
  row's loss moved by up to 0.08 in our measurement. Compare losses only between runs with the
  same rows and batch shapes.

## Warnings and limits

- **Do not use `--packing` or `--padding-free`.** TRL marks row boundaries only by restarted
  position ids. This model then treats a packed block as one sequence, so each later row is
  trained with the earlier rows as context. The model separates packed rows only when it
  receives `seq_idx` and the `causal_conv1d` package is installed; TRL sends no `seq_idx`.
- **Answer-only data needs `reasoning_effort` `off`.** Without reasoning, the encoder renders
  `<think></think>` under "Reasoning effort is set to high." Give each such row a
  `chat_template_kwargs` column with `{"reasoning_effort": "off"}`, which renders
  "Reasoning effort is set to off." This column was not run through a full training.
- `--assistant-only-loss` is not available (section 2).
- `trlx verify` outside a run directory and `trlx replay-build` cannot allow the model's code.
  Verification after training is not affected.
- Not tested with this architecture: methods other than `sft`, and `trlx check`.

## How these facts were verified

| Fact | Verified by | Date |
| --- | --- | --- |
| The four requirements together train the model to completion | A full `ddp` run on two GPUs | 2026-12-08 |
| A merged model from a `--cpu-params` run contains the table | Size of the merge output, 105G | 2026-12-08 |
| Parameter counts, LoRA targets, the system message, the rendered turn, all tokens trained | `preflight.json` of an SFT run | 2026-12-08 |
| 104.24 GiB, the 39.78 GiB gather, the `fsdp` failure | `log.txt` of the failed run | 2026-12-07 |
| 51.05 and 53.19 GiB under `model-parallel` | `placement:` line of a run | 2026-12-08 |
| 66.09 and 38.15 GiB, the peak memory table, the lookup time, the DDP check | Test scripts on one GPU | 2026-12-08 |
| Architecture values | `config.json` and `README.md` of `Qwen/Qwen4-35B-A3B`; the installed model file | 2026-12-08 |
| The tokenizer statements | `README-tokenizer.md` of the original; the three Python files, identical in the original and the trained checkpoint | 2026-12-08 |
| `qwen4-response.json` equals Qwen's template and gives the same tokens and labels as the earlier hand-written file | Comparison with the original file; reasoning preparation of 155 rows in both loss modes | 2026-12-08 |
| Packing mixes rows; the model is causal; the BF16 rounding figure | A tiny model of the same class in 32-bit floats; one pair of rows on the real model | 2026-12-08 |
| Rendering of rows without reasoning at each effort level | The model's tokenizer | 2026-12-08 |
| The experts figure | Arithmetic from `config.json`, not measured | 2026-12-08 |
| Release statements | Release notes of `transformers` 5.26.0 and 5.27.0, PyTorch 2.14.0 to 2.15.0 | 2026-12-08 |
