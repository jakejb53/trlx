# trlx

Two executables that replace the TRL CLI. `trlx` drives TRL trainers from a run config and displays metrics. `dataset` prepares datasets and has no TRL dependency. A third entry point, `recover-gpu`, is a GPU helper (§1).

Design rule: do what makes sense, not what the HF/ML ecosystem does.

Design rule: general-purpose. No model family, architecture, module name, path, device, or machine fact is assumed in source or tests. Model facts come from explicit inputs or model metadata; `init` obtains environment facts from hardware inspection. Section 5 records one test model, not assumptions the tools rely on.

Project-specific runtime-default exceptions: absent trainer settings use TRL dataclass defaults; `run_name` uses the output directory's name; checkpoints follow evaluation or save only at completion when evaluation is disabled (§2.2). Flat configs without `[run]` retain the original CLI defaults: all visible GPUs, automatic strategy, line display, and verification enabled. A present `[run]` requires all its keys. Further exceptions: default file paths (`run.toml`, §2.1; dataset prompt files, §3), reward entry weight 1.0 (§2.2), an absent `masked_loss_weight`, `masked_loss_weight_end_value`, or `masked_loss_weight_end_decay` (§2.2), KTO class weights derived for generated data (§2.12), and `dataset` endpoint concurrency, timeout, and retries (§3). Other `trlx` operational defaults are written explicitly by `init`.

## 1. Repository

```
trlx/              repo root
  pyproject.toml
  trlx/            library for trlx
  dataset/         library for dataset; imports nothing from trl or trlx
  authoring/       agent-run scripts for dataset authoring, driven by dataset-authoring.toml; not packaged
  scripts/         standalone corpus scripts; not packaged
  rewards.py       prose-defect reward functions for grpo and rloo; not packaged
  tests/           unittest
```

- Dependencies: trl, transformers, peft, accelerate, datasets, tiktoken, FastAPI, Uvicorn. Pinned to exact versions (trl 1.13.0 at time of writing). Optional `authoring` extra for `authoring/` source extraction: lxml, pypdf.
- Prohibit unnecessary additional dependencies. CLI: argparse. TUI: curses. Config read: tomllib. Config write: own emitter. Endpoint HTTP: urllib. Web UI: FastAPI and Uvicorn, per `SPEC-webui.md`.
- `trlx`, `dataset`, and `recover-gpu` are console entry points declared in `pyproject.toml`, installed onto PATH by `pip install`. Until the project is installed, they run from the repo root as `python -m trlx.cli`, `python -m dataset.cli`, and `python -m trlx.recover_gpu`. `recover-gpu` is a helper for a GPU left at full utilization with no process: without arguments it lists every GPU by its `nvidia-smi` number with utilization, memory use, and compute-process count; given a number it clears that GPU by creating and destroying a CUDA context on it.
- CLI/config secrets: `api_key` settings name environment variables, never keys. Both tools load `KEY=value` lines from `.env` in the working directory at startup; a variable already set in the environment wins. The file carries secrets only, never operational settings. `dataset ui` instead accepts credentials in the browser and persists them in localStorage per `SPEC-webui.md`; it does not load `.env`.

### 1.1 Destructive operations and --force

Every command accepts `--force`. `--force` authorizes the requested destructive operation, including
replacing inputs or directories containing other files. Without it, refuse, explain the consequences,
and offer `--force`. With it, perform the operation without further confirmation. Destructive operations
replace symlinks themselves; healing follows them to repair their targets.

`init`, `merge`, `replay-build`, standalone `verify`, and dataset writers stage complete outputs
before publication by default. `--no-staging` writes directly after reading required inputs;
it saves staging space but a failure can lose the original and leave incomplete output.
It does not authorize replacement: existing destinations still require `--force`.
Merge requires disk staging when its output replaces the base, adapter, or a directory containing
either, including input path aliases. Such a request with `--no-staging` is rejected before loading
or modifying anything, with guidance to omit the option. Separate merge outputs support direct writing.
Merge replacement covers the entire output directory, including base/adapter inputs or their
ancestors and unrelated contents. Nonempty directory replacement and split's two publications
are not atomic transactions; failures identify changed destinations and any recovery paths.
Split validates both destinations before either write and, when staging, prepares both before publication.
Fresh training allocates a new run; checkpoint resume retains its automatic rewind behavior (§2.3).
Training's `--no-staging` controls config snapshots, resume metric rewrites, assessment and quality
evidence, preflight reports, and verification reports. Trainer checkpoints are saved directly in either mode.

### 1.2 Command feedback

Both CLIs report startup, current operations, measured counts when available,
retries, and final outcome with elapsed time to flushed stderr. After ten seconds
without feedback, report the active operation, elapsed time, and time since its
last measured progress; waiting notices do not establish that work is advancing.
Training commands' terminal notices instead follow the supervisor's 30-second rule below.
Opaque operations have no inferred percentage. Counter output is coalesced to
one second; these intervals are display constants. Help does not start reporting.

Training records complete diagnostics in `log.txt`. The supervisor collects typed
feedback and raw child output separately and owns terminal presentation. Line mode
shows useful operations, measured progress, findings, and unknown output; internal
bookkeeping stays in the log. Identical warnings and rank progress are consolidated,
with warning counts and affected ranks retained. Ordinary terminal output has no rank prefix;
explicit diagnostics retain source attribution. Every log line retains its source. Metric reports
travel as complete structured events so their chart lines remain together. Library preparation bars come from
rank zero; other ranks still report their phases and diagnostics. Only the known PyTorch
`all_gather_into_tensor` FutureWarning is always log-only. With `--hide-offline-trust-notice`, the
`kernels` warning that the publisher trust check was skipped because the Hub is in offline mode
is log-only too. Waiting notices are log-only
while any worker is training, including evaluation and checkpoint pauses. Outside
training, the supervisor's terminal notices follow 30 seconds without substantive
feedback and identify active operations and available progress by rank.
The TUI retains its log pane. Collection continues after display failure. Metrics
remain authoritative in `metrics.jsonl`. Publication success follows publication
and cleanup. Endpoint batches report completions as observed while preserving
input order in their returned results.

Both CLIs preserve failure causes, innermost operation context, evidence, and cleanup notes in a
common report. Workers notify failure before transmitting detail; the supervisor renders the primary
report after cleanup and retains other failures separately. Terminal reports explain the failure and
relevant evidence without dumping internal fields. Successful cleanup is one line; cleanup problems
remain visible. Training `log.txt` includes all evidence, exception chains, and tracebacks; unexpected
standalone/startup failures include their traceback on stderr without the internal evidence tree.
No separate diagnostic artifact is created. Credential redaction applies to all report fields.
Reports never collect frame locals or dataset contents. Diagnostic failures are secondary notes.
Training/evaluation reports capture batch shapes, CPU token/mask counts when available (with
`masked_loss_weight`, also the counts of full-weight and reduced-weight positions), and failing
module input metadata. OOM reports add parameter dtypes and allocator counters labelled by collection
time; the original allocation error remains authoritative for failure-time figures. Diagnostics do not
initialize or synchronize CUDA. Dispatched/split batches retain shape evidence but omit unavailable CPU
counts instead of changing Accelerate's batch protocol. Checkpoint failures identify the destination.

## 2. trlx

### 2.1 Commands

| Command | Does |
|---|---|
| `trlx init [--out <path>] [--force]` | Writes `run.toml` by default, all method sections, and `prompts/` beside the config (§2.2). Existing named outputs require `--force`, which resets config and generated prompt files, including edits. Other files are preserved. No method, model, dataset, or calibration run is required. |
| `trlx <method> [--config <path>] [--model <model>] [--dataset <data>] [options]` | Uses `run.toml` by default. Explicit CLI settings override this run only. Runs preflight, training, and verification. Model/data must come from config or CLI. |
| `trlx show <run> [--tui]` | Renders a run's `metrics.jsonl` with the same renderers. |
| `trlx set <run> [--eval-steps <n>] [--learning-rate <x>]` | Changes a setting of the active run without a pause (§2.13). |
| `trlx check <method> [--config <path>] [options]` | Preflight only, with the same training-setting overrides. |
| `trlx verify <checkpoint> --base <model>` | Artifact checks only. |
| `trlx merge --base <model> --adapter <dir> --out <dir> [--save-dtype auto\|float32\|bfloat16] [--trust-remote-code]` | Merge with adapter-load check. The merge is computed in float32. `--save-dtype auto` (the default) saves the result in the base checkpoint's dtype; `float32` loads the base as float32 and saves the float32 result; `bfloat16` casts the result to bfloat16 whatever the base's dtype. `--trust-remote-code` / `--no-trust-remote-code` sets that option for every load of the base; absent, the library default applies. |
| `trlx replay-build --model <path\|name> [--endpoint <url>] --prompts <dataset> --out <path> --max-tokens <n>` | Samples a model on prompts, writes a `messages` dataset. `--model` is a local path or HF id, or with `--endpoint` the served model name; the endpoint takes the connection flags of `dataset chat`. |

Methods: `sft`, `dpo`, `grpo`, `kto`, `rloo`, `reward`, `distillation`. Stable TRL trainers only.

Training options use hyphenated field names; LoRA fields use `--lora-*` (`lora_alpha` becomes `--lora-alpha`). The command line carries flat values only: the shell is the sole quoting layer, string values are literal, and `None` resets a nullable field. Boolean options have positive and negative forms. List fields repeat the flag, one element per occurrence, and replace the configured list; a lone occurrence on a `str | list[str]` field is the plain string. Fixed-size tuples take their elements as positional tokens on one flag. Table fields take `KEY VALUE`, repeatable, merged by key over the configured table; `VALUE` is typed as bool, int, float, or literal text, and `None` deletes `KEY`. `--ranges METRIC LOW HIGH` is repeatable and merged by metric over `[ranges]`. `deepspeed`, `fsdp_config`, and `accelerator_config` take a JSON file path on the CLI; their table forms are config-only. A TOML array or table argument is an error naming the flat form. `--no-lora` and `--no-replay` remove those features for one run; distillation exposes `--teacher`. `--discard-grad-norm-above VALUE` is a CLI-only, per-run setting with no config key or snapshot entry, per `SPEC-discard-updates.md`. `--hide-offline-trust-notice` is likewise CLI-only and per-run; it selects the line-display behavior of §1.2. Conflicting explicit options are errors.

Rewards (`grpo`, `rloo`) are a flag family. `--reward NAME`, `--reward-regex PATTERN`, `--reward-match COL`, `--reward-phrases`, `--reward-json`, `--reward-length LOW HIGH`, `--reward-judge RUBRIC_FILE`, and `--reward-fluency MODEL` each declare one entry; every other `--reward-*` flag is a modifier of the nearest preceding declaring flag, and `--reward-weight W` (default 1.0) applies to any of them. A modifier before any declaring flag, one the preceding reward does not accept, or a missing required modifier is an error naming the flags and the accepted modifiers. Any reward flag replaces the configured `[rewards].funcs` list. `reward_weights` has no CLI form; it is derived from entry weights. `trl.rewards` factories that take arguments are config-only.

Fresh and resumed training inspect model metadata, tokenizers, and all effective dataset rows
(except synthetic evaluation rows, §2.2), then
print curated tuning settings and an advisory assessment before weight loading, run allocation, or
resume rewind. Metadata/data downloads and library cache writes may precede confirmation.
Paths, launch/display controls, reporting, checkpoint storage, and routine infrastructure
settings are omitted even when explicitly configured. Each override
uses CLI syntax with aligned description/type comments; an override too long for the shared comment
column is on its own line, above its comment; inactive settings are omitted, automatic
values are explained, and secrets are redacted. Forced tuning settings appear as explanatory comments.
Both display modes require Enter to continue or `q` to cancel successfully. Other input repeats the
prompt; EOF or review I/O failure stops startup with an error. Progress notices pause during review.
When rows will lose tokens, the prompt also offers `v` to list them and `v N` to print entry N's
prepared text in full with the truncation point marked.
Workers and `check` do not prompt. Display failures after launch retain supervisor ownership.

Both CLIs provide top-level command descriptions and command-level help with inputs, options, types, defaults, constraints, and examples. Help reads no run config and performs no hardware inspection, model loading, dataset access, or training. Detailed training help derives fields from installed library metadata.

`init` records native BF16 support and GPU memory metadata, selects BF16 only when all visible GPUs support it, otherwise FP32, and emits conservative batching/checkpointing defaults. LoRA is active with rank 8, alpha 16, dropout 0.05, and `all-linear` targets. It writes `eval_fraction = 0.1`; no model/data/reward objective is guessed. CPU-only initialization is allowed; training requires CUDA. Model fit remains a launch-time estimate.

### 2.2 Run config

TOML. One file holds persistent defaults for all methods. Precedence is explicit CLI values, then the selected `[methods.<name>]` section, then shared top-level settings. Nested method tables are merged by key. Unselected method settings are not passed to TRL. A flat per-run config remains supported.

- Top-level keys map onto the method's TRL config dataclass. Unknown key: error. Absent key: dataclass default. Nullable trainer and LoRA fields accept the string `"None"`; nullable CLI booleans also accept an explicit `None` value.
- `output_dir` is the parent for fresh runs; init writes `runs/<method>` in each method section. Each run gets its own subdirectory (§2.3). `run_name` is a display label, defaulting to that generated directory name.
- `init` omits `save_strategy` and `save_steps`. By default, checkpoints follow evaluation's strategy and interval; with evaluation disabled, only the final checkpoint is saved (`save_strategy = "steps"`, `save_steps = 0`). Explicit save settings override these defaults. An explicit step strategy without evaluation or a save interval retains TRL's interval default.
- `[run]`: `gpus` (`all` or comma-separated visible indices), `strategy` (`auto`, `ddp`, `fsdp`, `model-parallel`), `tui` and `verify` (booleans). CLI forms are `--gpus`, `--strategy`, `--tui`/`--no-tui`, `--verify`/`--no-verify`.
- `[model]`: `path`, `dtype`, `trust_remote_code`, `attn_implementation`, `cpu_params`. Class is read from the model's own config, never hardcoded. `reward` resolves the sequence-classification variant of that architecture.
  Registered architecture metadata may also select a bundled Python message encoder when the model has no Jinja
  chat template. The encoder implements the same processor contract for every trainer and shared evaluation path;
  an explicit `chat_template_path` still overrides it. DeepSeek-V4 uses its native encoding automatically, with
  no reasoning-effort prefix unless explicitly requested. For a registered architecture whose model code
  supplies the encoder, that code renders and tokenizes, and the assistant mask is the encoder's own training
  labels; labels that do not match the processor's token ids are fatal. A checkpoint without a sequence-classification class
  remains unavailable to `reward` independently of message encoding.
- `[teacher]`: `distillation` only. Same keys as `[model]`.
- `[dataset]`:
  - `split = true`: `dataset` and `eval_fraction` strictly between 0 and 1. At load time, the final `ceil(row_count * eval_fraction)` rows evaluate; earlier rows train. Both sides must be nonempty. The old `train` key is rejected.
  - Optional `shuffle_eval_data = true` / `--shuffle-eval-data` selects that same evaluation count randomly without replacement instead of from the end. Only valid with `split = true`. Uses `data_seed` when set, otherwise `seed`; preserves source order within both disjoint sets. Omission or false retains the end split.
  - Optional `exclude_truncated_rows = true` / `--exclude-truncated-rows` removes every training and evaluation row that preparation would truncate (the rows the assessment reports as losing tokens). Applied after the split, replay mixing, and reasoning preparation, identically in startup, workers, and `check`; replay rows are included, so the replay share can deviate from `fraction`. Removing every primary training row or every evaluation row is fatal. Startup reports excluded rows and source tokens per split; `assessment.json` records their indices; other findings describe retained rows. Synthetic evaluation summarises retained rows only. Omission or false retains truncation.
  - `kto` leaves out every training and evaluation row whose `label` is null, directly after loading and identically in startup, workers, and `check`. Startup reports the count per split; `assessment.json` records the indices. Any other non-boolean `label`, or a split with no labelled row, is fatal.
  - `split = false`: `dataset_train`, optional `dataset_eval`. Without `dataset_eval` or synthetic evaluation, evaluation is disabled and `eval_*` fields are rejected.
  - Key mismatch with `split` is an error.
  - SFT `--include-reasoning` / `include_reasoning = true` maps each row's separate `reasoning`
    string into the native reasoning field of its sole, final assistant message. A row without a
    nonempty `reasoning` string is an error. Requires raw text
    `messages` rows in training, evaluation, and replay. Conflicting native reasoning is rejected.
    `response_template = "FILE"` / `--response-template FILE`, tokenizer response metadata, or TRL's
    recognized-template schema supplies the field, in that order; the effective
    training template must render it and supervise the selected reasoning tokens after packing.
    The file is a JSON response template in the Transformers form. It follows `rubric_file`'s path
    and snapshot rules, requires reasoning inclusion, and is not written to checkpoints. For a
    tokenizer without offset mappings, offsets are derived from its token ids; ids that do not
    reproduce the rendered conversation fail the row.
    Oversized rows preserve native structure and allocate tokens to reasoning first, then the answer,
    then user/system prefixes. Reasoning exceeding the remaining budget is truncated at its end.
    Fitting is automatic and silent; the limit must accommodate template structure and a reasoning token.
    Unsupported mappings, ambiguous conversations, and masked selected reasoning fail with row context.
    Transformation is in memory and shared by startup, workers, and `check`; snapshots retain the flag.
    Default disabled; `--no-include-reasoning` disables a configured value. Loss mode remains separately
    controlled. Synthetic CPT evaluation and skipped preparation are incompatible.
  - SFT `--reasoning-only-loss` / `reasoning_only_loss = true` implies reasoning inclusion and
    supervises only reasoning text plus verified native opening/closing boundaries. User/system,
    final-answer, and final-answer termination tokens are masked. Explicit labels apply equally to
    training, evaluation, and replay; fitting oversized rows omits masked final-answer content.
    Packing must retain all selected targets. Ambiguous,
    empty, or missing boundary metadata and tokens crossing the selected span are errors. The answer
    can be empty when supported by the template. Default disabled; `--no-reasoning-only-loss` disables
    this objective. Explicitly disabling inclusion conflicts. Snapshots preserve the resolved settings.
  - KTO `--include-reasoning` / `include_reasoning = true` maps each conversational row's separate
    `reasoning` string into the reasoning field of the sole assistant message of its `completion`.
    `response_template`, tokenizer response metadata, or TRL's recognized-template schema supplies
    the field, in that order. The rendered conversation must hold the reasoning exactly once;
    otherwise the row is an error. A row with an empty or null `reasoning` is unchanged.
    Plain-text rows are an error. Rows are not fitted to `max_length`. Transformation is in memory
    and shared by startup, workers, and `check`. A dataset without a `reasoning` column is an
    error. `reasoning_only_loss` remains SFT only.
  - SFT `--masked-loss-weight X` / `masked_loss_weight = X`, `0 < X <= 1`: every real token a loss mask
    excludes (assistant-only, completion-only, reasoning-only, or supplied labels) is trained at weight X.
    Other trained tokens keep weight 1; padding stays excluded. Loss, `mean_token_accuracy`, and `entropy`
    are means under these weights in training and evaluation; the loss divides by the weight sum wherever
    the unweighted loss divides by its trained-token count. Dataset preparation, truncation, and the
    assessment are unchanged.
    Requires `loss_type = "chunked_nll"`; `packing`, `eval_packing`, `padding_free`, `[replay]` with
    `kl_coef > 0`, context or sequence parallelism, and other methods are errors. trlx replaces TRL's chunked
    cross-entropy and the trainer's item count for such a run; a library where either has another
    signature than the pinned one is a fatal error during config validation. `"None"` removes a configured weight. Absent: masked tokens
    stay excluded.
  - SFT `--masked-loss-weight-end-value Y` / `masked_loss_weight_end_value = Y`, `0 <= Y <= 1`, `Y != X`: the weight decays
    linearly from X at step 0 to Y, then stays at Y; `Y > X` is a reverse decay. With Y set, `X = 0` is valid.
    `--masked-loss-weight-end-decay F` /
    `masked_loss_weight_end_decay = F`, `0 < F <= 1`, is the share of the run's optimizer steps
    the decay takes; absent, the whole run. The weight changes once per optimizer step. Each evaluation
    uses the weight of the step at which it runs. At weight 0 a step is that of a run without
    `masked_loss_weight`. The end value requires `masked_loss_weight`; the fraction requires the end
    value. `"None"` removes a configured value. Absent end value: constant weight.
  - CLI `--dataset` selects the primary source in either mode. Explicit `--dataset-train` or `--dataset-eval` implies `--no-split`, overriding the configured split default; explicit `--split` conflicts. `--no-split` removes fractional-split keys and inherited shuffle selection; without a separate or synthetic evaluation source, it also removes the configured evaluation schedule. Contradictory explicit evaluation options are rejected.
  - SFT CPT `text` rows only: `--synthetic-dataset-eval` / `synthetic_dataset_eval = true` replaces configured splitting and evaluation sources, trains on all primary rows, and retains the evaluation schedule. Explicit CLI `--split`, `--eval-fraction`, or `--dataset-eval` conflicts. The resolved snapshot uses `split = false`, `dataset_train`, and `synthetic_dataset_eval`.
    Generate one factual prose summary per primary row from the loaded model after distributed placement, before the step-zero evaluation or optimizer updates; replay rows are excluded. The positive `max_length` is also the generated-token limit. Full prompts must fit the model context; no silent truncation. Model response templates separate reasoning; unparsed tagged responses, empty summaries, and token-limit exhaustion without EOS are fatal.
    Rank zero saves `synthetic-eval.jsonl` in the run directory (§1.1 publication policy). All evaluations and resume reuse those summaries. Missing saved data prevents resume before rewind; no regeneration, hashes, or cross-run cache. Startup skips synthetic evaluation-data inspection; `check` validates without generating. Absence of this option disables the feature.
  - HF ids carry a split as `org/name:split`. Without one, a single-split repo is accepted; a multi-split repo is an error listing the splits.
- `[peft]`: LoraConfig fields. Absent means full fine-tune.
- `[ranges]`: expected interval per metric. Required. Missing block is a fatal error. Metrics named here are the display columns.
- `[preflight]`: `offpolicy_logp_per_token`, the per-token log-prob threshold for the off-policy warning, and `rows`, how many train rows it scores. `dpo` and `kto` only.
- `[rewards]`: `grpo` and `rloo`. `funcs`: list of entries, each a bare name from `trl.rewards` or trlx built-ins, `{name, args}` for factories, an HF model path, or `module:function` / `path.py:function`. Table entries accept an optional `weight` (default 1.0), except `empty_completion` (§2.8). TRL's `reward_weights` is derived from entry weights; an explicit `reward_weights` key is rejected.
- `[replay]`: `sft` only. `dataset`, `fraction` (replay share of the mixed train set, in (0, 1)), `kl_coef`.
- `[assessment]`: required for training and `check`; explicit independent quality-check
  settings per §2.11. Shared, method-specific, and CLI precedence applies. Missing required keys are errors.

Dataset files: JSONL, JSON array, CSV, Parquet, by extension. Applies everywhere a dataset is named.

`[prompts]` maps explicit paths relative to the config directory (or absolute paths):
`synthetic_eval_summary`, `quality_qa`, `quality_classification`, `quality_multiple_choice`,
`quality_json`, `quality_instruction_following_judge`, and `quality_writing_judge`.
`init` writes `prompts/<key-with-hyphens>.prompt` for each, plus `chat-questions.prompt`,
`chat-answers.prompt`, and `eval-build-summary.prompt` for dataset commands. It writes
`llm-judge.prompt.example` with guidance and example rubrics, never an active judge rubric.
All destinations are validated before hardware inspection; staged publication prepares
all contents before replacing any destination. Publication is not a multi-file transaction;
failures identify published paths. `--no-staging` writes directly.

Only enabled features load prompts. Missing, unreadable, empty, or invalid UTF-8 files
and invalid templates fail before endpoint requests, model weights, or resume rewind.
Packaged templates are initialization resources only, never runtime fallbacks.
Chat questions require `{n}` and `{chunk}`; answers require `{chunk}` and `{question}`.
Synthetic summaries require `{text}`; classification requires `{labels}` (JSON list);
multiple choice requires `{choices}` (newline-separated `label: text`); JSON requires
`{required_fields}` (JSON list). Other templates are literal text. Substitution is
nonrecursive. `[[...]]` encloses an optional block, omitted when its placeholder value
is absent; the JSON default puts its required-fields sentence in such a block.

### 2.3 Run directory

All methods allocate `<output_dir>/YYYYMMDD-N--model--dataset/` and print its path at startup.
The local date and parent share one counter: N is one above the highest existing number for that date,
regardless of model or dataset. Allocation is serialized across concurrent launches.
Model labels use the model ID or local directory basename; dataset labels use the primary file's stem or
hub ID. Labels are lowercase, with characters outside letters, digits, `.`, `_`, and `-` replaced
by `-`; leading/trailing punctuation is removed. Exact inputs remain in the snapshot.

```
<run>/
  config.toml      resolved method + CLI settings, including chosen strategy and GPUs
  prompts/         copies of active prompt files referenced by config.toml
  metrics.jsonl    one record per log step, written by the trlx callback; the only metric source
  log.txt          complete operational and library diagnostics, with child source attribution
  preflight.json
  assessment.json  full pre-run scan, metadata, and recommendation evidence
  quality.jsonl    independent evaluation rounds with individual inputs, outputs, and scores
  synthetic-eval.jsonl  optional run-owned CPT summaries, retained across resume
  kto-samples.jsonl, kto-labelled.jsonl, kto-labelled.txt, kto-train.jsonl, kto-eval.jsonl  generated KTO data (§2.12)
  kto-samples.jsonl.partial.jsonl, kto-labelled.jsonl.partial.jsonl  rows of an unfinished generation stage (§2.12)
  resume-run.txt   command that trains on the generated KTO data again (§2.12)
  set-request.json, set-request.taken.json, set-result.json  a pending setting change and its outcome (§2.13)
  verify.json
  checkpoint-N/    TRL checkpoint
```

The supervisor resolves inputs once and writes the snapshot before spawning workers. Its `output_dir`
is the actual run directory. Workers read that snapshot, not the operator's source file. The source config
is never rewritten by training. `[launch]` records method, actual strategy, and physical GPU identifiers;
it is reserved for snapshots. One supervisor owns the run through verification.
Active prompt contents are copied into the run before workers start. Snapshot paths
refer to those copies; workers and resume never reload the operator's originals.

`resume_from_checkpoint` selects an existing run and loads its saved snapshot, then applies explicit CLI
overrides. Explicit CLI resume does not read the operator's config. Only the current snapshot schema is
supported. After config and checkpoint metadata validation, resume automatically removes metrics and
checkpoint directories and quality rounds beyond the saved `trainer_state.json` global_step, and clears
stale assessment, preflight, and verification reports. Records through that step remain. Logs are
preserved with an appended resume marker. Assessment settings may change on resume; quality baselines
are reused only when dataset, tokenizer, scorer, prompt contents, and evaluation conditions match.
The selected checkpoint is preserved; no `--force` is required for this rewind. Live line output starts
at the continuation; `show` and the TUI retain access to historical metrics. Check-only execution never rewinds.

### 2.4 Display

Values to three decimals, except the learning rate (below). Each `[ranges]` metric has a change column: difference from the previous logged value of that metric. Out-of-range values per `[ranges]` are marked.

Default: training and evaluation tables show step/total, epoch/total, percent complete,
and present `[ranges]` metrics with change columns. Headings precede the first row,
repeat after interruptions or 20 rows, and change with the columns. Narrow terminals
use labelled column groups without dropping values. Final trainer statistics appear
as named summary values. Output is plain text and safe to pipe.
Change columns are named `Change`; no repeated legend sentence accompanies the headers.
Line displays always include the method's headline pair — `train_loss` (the trainer's `loss`) and the latest
measured `eval_loss`, `reward` and `eval_reward` for `grpo` and `rloo`, or `rewards/margins` and
`eval_rewards/margins` for `kto` — with `eval_step` identifying the
evaluation measurement, and `learning_rate`. The pair's evaluation value remains blank until measured
and is retained across subsequent training rows, resume, and `show`. The learning rate appears on training
rows only, at seven fixed decimals, without a change column; `(w)` leads a rate applied inside the scheduler's
warmup, recorded as `"warmup": true` in `metrics.jsonl`. A scheduler Transformers did not build is reported
once and its rates are unmarked. `mean_token_accuracy` is labelled `tok_acc`. In a run with
`masked_loss_weight_end_value` (§2.2), each `metrics.jsonl` record with `loss` or `eval_loss` carries
`"masked_loss_weight"`, the weight that loss was computed with, and line displays show it as `mask_weight`
after the learning rate on training and evaluation rows, without a change column. `kto` line displays also always
include `entropy` on training rows and `eval_entropy` on evaluation rows, each with its change column, placed
before the `[ranges]` metrics; without a `[ranges]` entry they have no interval and are never marked.
Other metrics continue to follow `[ranges]`.
Streaming line tables add `Baseline Δ` after the `Change` of each of the pair: the signed three-decimal difference
from its first finite logged value (normally step zero for evaluation, first training log for training).
Baselines are reconstructed from retained history on resume and `show`. Missing/non-finite values have
no baseline difference; the baseline measurement itself shows zero. Each of the pair and both changes stay
together when columns wrap.

With `log_completions`, `grpo` and `rloo` show the latest generation batch at each log step, replacing
TRL's table. Up to `num_completions_to_print` samples appear (all when unset), each as prompt and
completion in two columns wrapped to the terminal width, then one line with every reward function's
score, the weighted total, the advantage, and other `log_extra` columns. A reward function marks text by
calling `log_extra("<function name>.spans", ranges)` with one list of `[start, end]` character ranges per
completion; the union of marked ranges is shown in reverse video on a terminal and between `⟦ ⟧`
otherwise. Each batch, identified by its prompts and completions together, is shown once; a repeat prints
one line naming the step that showed it. `log.txt` holds a 160-column plain rendering. Rank zero reports.
A trainer without the expected generation buffers is a fatal error naming the option.

Preflight example text and trained-token text remain in `preflight.json`; terminal
output retains token counts, mask information, and warnings. Checkpoint completion identifies the verified
checkpoint directory; only the saving rank announces it. One final command outcome
includes elapsed time, with artifact locations displayed alongside the results.

`--tui`: fixed layout, no scrolling, no toggles. Status bar: percent complete, steps done/total, epochs done/total, phase. Metrics table: most recent rows that fit. Checkpoints: step, eval loss, best marked. Log tail. Preflight and verify results. Stays until quit.

### 2.5 Multi-GPU

- All visible GPUs by default. `--gpus` takes device indices.
- trlx starts its own worker processes. No `accelerate launch`, no accelerate config file.
- A supervisor process starts one worker per selected GPU, or one worker for all selected GPUs under `model-parallel`. The supervisor owns the run directory, `config.toml`, `log.txt`, and the display, and never loads a model. Rank 0 owns the metric callback, `metrics.jsonl`, and preflight. All ranks report attributed diagnostics and progress. Normal process-group destruction requires every worker to report completion. Fatal errors are reported before teardown; the supervisor requests communicator abort on surviving workers through dedicated control pipes. Independent worker threads own teardown and monitor all registered NCCL backends for errors/timeouts. Launched workers use `TORCH_NCCL_ASYNC_ERROR_HANDLING=0` because explicit abort owns cleanup. Cleanup failures must not replace the original training failure. A worker exiting nonzero stops the others and the supervisor exits with that code; a reported fatal error exits nonzero with its original diagnostic. Verify runs as a further process after every worker has exited, with all selected GPUs visible, and its exit code is the job's.
- Workers and verification run in private process groups owned from creation. The first Ctrl+C
  requests cooperative worker cancellation: SIGINT records a request, ranks agree at matching safe
  boundaries, finish outstanding GPU work, and destroy their process groups normally. The supervisor
  waits for handler readiness before signalling leaders; helpers finish their work without that signal.
  Clean shutdown may take 60 seconds or longer, with no automatic timeout escalation. A second Ctrl+C
  forces termination of owned process groups. Fatal worker cleanup allows 30 seconds for communicator
  abort and exit, announces the limit immediately, and reports elapsed/remaining time every 5 seconds.
  Workers use `TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC=5000`: 5 seconds for timeout dumps and a 20-second
  PyTorch watchdog wait. Incomplete cleanup reports failure and escalates to SIGTERM with 5 seconds, then SIGKILL.
  Verifier and leftover-helper cleanup uses SIGINT with 60 seconds before escalation. No automatic
  GPU recovery or hardware reset is performed. Final reaping and output
  draining are bounded. Shutdown reports progress and preserves the original failure. Cancelled runs
  skip completion-only work and verification, returning 130 without a cancellation traceback.
- Strategy: trlx chooses data-parallel when the model at its dtype fits one selected GPU with headroom, sharded otherwise. A sharded run whose per-rank estimate, the training state divided by the rank count plus any unsharded original copy (2.9), still exceeds the smallest selected GPU is refused, forced or not. `--strategy` overrides. Choice printed at startup and recorded in the snapshot.
- `model-parallel`: explicit only; `auto` never chooses it. `sft` only; other methods are refused. One worker holds the whole model on the selected GPUs, under a device map trlx computes from the model's structure. In module order, each GPU except the last takes whole units up to an even share of the weight bytes; the last takes the remainder. A unit the model declares indivisible stays on one GPU, and units that share tied weights stay on one GPU. At least two selected GPUs are required. A training-state estimate above the total memory of the selected GPUs, or weights for one GPU that reach its memory, refuses the run before loading. The startup line states the weights per GPU. After loading, any part of the model outside the selected GPUs is fatal. With `loss_type = "chunked_nll"` (TRL's default), trlx lifts accelerate's hook on the model's root module while the trainer is constructed, restores it afterwards, and computes the loss on the device of the output projection.
- `cpu_params` (`[model]`; `--cpu-params` / `--no-cpu-params`; absent means false): the parameters the model class declares as not placed on an accelerator (`_no_placement_params`) stay in CPU memory in every training worker and in `check`. All other weights go to the worker's GPU. A model that declares none, a full fine-tune, `fsdp`, and `model-parallel` are errors. Weight bytes for one GPU that reach the memory of the smallest selected GPU refuse the run at startup; otherwise `auto` selects `ddp` on several GPUs. The startup line states the weight bytes per GPU, the bytes held in CPU memory, and the GPU memory that remains. The worker reports the measured bytes. Activation memory is not checked.

### 2.6 Preflight

Runs before the trainer, sharing its loaded model and dataset. `trlx check` runs it alone. Fatal checks stop the job. Warnings print and continue.

Fatal:
- `[ranges]` missing or unknown config keys.
- LoRA target modules resolve to no module, or trainable parameter count is zero.
- `grpo`/`rloo`: TRL vLLM server unreachable, or the server answering is not the TRL server.
- `[replay]` with `kl_coef > 0` alongside `use_liger_kernel`, `packing`, or `padding_free`.
- `save_strategy = "no"`: nothing would be left to verify or merge.
- Resume from a different method or changed effective training settings, including CLI overrides. `resume_from_checkpoint`, `output_dir`, display/launch controls, assessment settings, and the GPU list are excluded; actual sharding is compared except under `trlx check`, which chooses no strategy.

Warnings:
- Preference methods: mean per-token log-prob of chosen and rejected (`completion` for `kto`) under the starting model below the threshold in `[preflight]` (off-policy data), over the first `[preflight].rows` train rows.
- Rows whose response is cut by `max_length`, with counts.
- First prepared example has no trained tokens in its label mask.
- Pad token missing or equal to EOS.
- Gradient checkpointing with `use_cache`.

Reported: resolved LoRA target modules counted per submodule path, and trainable parameter count. Written to `preflight.json` with the warnings.

`trlx check` runs in one process on the first GPU and needs the model to fit it; a larger model's preflight runs inside the training run.

### 2.7 Verify

Runs after training on the final checkpoint unless `--no-verify`, as its own process with every selected GPU visible. `trlx verify` is that process and runs it alone. The base is loaded per the run's `[model]` block when the checkpoint sits in a run directory, else at the checkpoint's own dtype.

- Adapter loaded (LoRA checkpoints): `lora_B` tensor count and max magnitude in `adapter_model.safetensors` equal those in the loaded PeftModel.
- Full checkpoints must load successfully. No prompt generation or reward-score comparison is performed.
- Chat template in checkpoint equals the base's.

Result written to `verify.json` in the run directory, or in the checkpoint directory when it is not in a run, and shown as the last output of the job. Nonzero exit on failure.
Standalone verification requires `--force` to replace an existing report and supports `--no-staging` (§1.1).
`verify --prompts`, training `--verify-prompts`, and `[verify].prompts` are rejected as removed settings.

### 2.8 Rewards

Built into trlx, resolved by bare name alongside `trl.rewards`, each a factory taking `args`:

- `reference_match`: equals, contains, or fuzzy match against a column after normalisation.
- `regex`: pattern match; optional group compared to a column.
- `phrases`: reward for required phrases, penalty for forbidden ones.
- `json_valid`: parseable JSON, optional required keys.
- `length_window`: target range in tokens or words, linear falloff outside.
- `llm_judge`: OpenAI-compatible endpoint, required operator-authored `rubric_file`, parsed score.
  Relative paths resolve against the config directory. Inline `rubric` is rejected.
  The file is the system message; prompt and response are user-message data. The first
  returned number is the reward, without clamping. A reply without a number is a rejected
  reply (§2.10): retried, then dropped, leaving the completion unscored. No substitute score is used.
  The initialized `.prompt.example` is never used automatically. Batching, timeout, retry.
- `fluency`: a pass/fail gate from a frozen local chat model (`model`, `dtype`, `batch_size`, all
  required) asked the operator-authored `prompt_file` question, whose `{text}` placeholder receives the
  completion. 0 when the first answer token favours the model's single `Yes` token over `No`, else −1;
  it is an additional gate beside the rule rewards and never grades fluency. A failed completion
  is marked whole in the completions display. The prompt
  file follows `rubric_file`'s path and snapshot rules. One scorer copy per training rank. Empty
  completions are unscored. `scripts/score_prose.py` scores stdin as one completion the same way.
- `empty_completion`: a completion blank after stripping gets the lowest weighted total among its
  group's scorable non-empty completions, so it ties the worst and never gains a positive advantage;
  a group without one scores its empty completions 0. The trainer sets this reward's value after all
  rewards are computed. At most one entry, no weight. Rejected with `rloo` when `beta ≠ 0` and with
  `grpo` `multi_objective_aggregation = "normalize_then_sum"`, which change rewards afterwards.

### 2.9 Replay (SFT)

- `[replay].dataset` is mixed into training so that `fraction` of the mixed train set is replay rows: the first R rows of the replay dataset in file order, R chosen so R / (train rows + R) = `fraction`. The replay dataset must have the same columns as the train set. Replay rows never enter eval.
- `kl_coef > 0` adds a KL term on replay batches between the training model and the original model: exact forward KL, original against training, over the full vocabulary at each assistant token of each replay row, normalised like the SFT loss, per trained token of the step, gathered at those positions before the float32 upcast. The mean KL per replay token is logged as `replay_kl`. Original model: same PeftModel with adapters disabled for LoRA runs; a second loaded copy for full fine-tunes, frozen and unsharded on every rank under every strategy.
- `kl_coef > 0` is implemented as an SFTTrainer subclass overriding `compute_loss`, signature columns, and the collator to carry a per-example replay flag. It forces `loss_type = "nll"` (the KL needs logits, and TRL's default loss materialises none, section 5) and rejects the key at top level. Incompatible with `use_liger_kernel`, `packing`, and `padding_free`.
- `kl_coef = 0` is plain mixing on the stock trainer with no restriction.

### 2.10 Endpoints

Only `grpo` and `rloo` policy generation requires the TRL vLLM server (per-step weight sync). Every other generation over a network (`llm_judge`, independent quality judging, `dataset chat`, `replay-build --endpoint`) accepts any OpenAI-compatible endpoint.

The shared client retries transport failures, HTTP 429/500/502/503/504, malformed
response encoding, JSON, or message fields, and replies rejected by a caller-supplied
check, using the configured per-request retry count and exponential backoff.
Successful requests remain in memory without being repeated;
result order is preserved. A request that exhausts its retries is dropped: the batch
continues, the caller omits that item, and the count is reported. A single request
outside a batch fails.
Other HTTP errors and explicit incomplete-generation results are final errors.
Waiting notices report active request numbers, request and attempt elapsed times,
attempt counts, awaiting-response/backoff state, queued count, and completed responses
retained in memory. They distinguish socket timeout from a total request deadline
and state that server-side progress is unavailable.

### 2.11 Assessment

All seven methods scan every training/evaluation row, including selected replay rows, before review,
except synthetic evaluation rows (§2.2).
Findings identify measured facts, preparation projections, or heuristics, with evidence and recommendations.
The trainer remains authoritative on prepared data; preflight checks projections against actual row counts.
Startup and `check` display only warnings and errors, with relevant settings. Disabled ordinary evaluation
is a warning. Every evaluation and completion produces a factual metric report, without runtime
interpretation or tuning advice. Reports include available quality scores and use `metrics.jsonl` as
the authoritative history. They appear inline and in `log.txt`, add no evaluation, and change no
training controls or checkpoint selection.
Intermediate recaps compare previous-to-latest measurements; final recaps compare initial-to-latest
measurements, retaining steps and absolute/relative changes (accuracy in percentage points). Training
starts at its first logged value when no earlier comparison exists, never the whole-run average;
evaluation starts at the step-zero baseline. Missing/non-finite values remain unavailable and non-finite
observations remain explicit after recovery.
Every report with an ordinary evaluation contains an evaluation history: one row per evaluation by step,
with each evaluation metric of the recap and its `Baseline Δ` against step zero, unavailable without a
finite step-zero value. `loss` also has a `Change` column before its `Baseline Δ`: the difference from the
previous evaluation row, blank on the first row and unavailable when either value is not finite.
`kto` reports always include evaluation and training entropy in the recap, so the
history has an entropy column. Headers omit the `eval_` prefix. The table is at most 120 columns; further metrics
continue in column groups that repeat the step column. No row limit applies.
Every report contains training and evaluation ASCII charts of the headline pair (§2.4) spanning step zero
through the current step, including retained resume history. The pair is fixed at 100 columns with 13 plot rows.
Each Y axis fits its observed finite range; empty and constant series are explicit. Optimizer-step
spacing determines X coordinates; compression preserves plotted extrema. Invalid values break lines.
Fresh runs with ordinary evaluation enabled first evaluate at step zero, before any optimizer update,
using the trainer's normal held-out data and scoring. `eval_on_start` is managed by trlx, not a setting.
The baseline stays in `metrics.jsonl` across resume; resumed runs do not replace it. Independent quality
checks do not repeat their own baseline round for this ordinary step-zero evaluation.

`[assessment]` requires `quality_checks`,
`quality_preset`, `quality_dataset` (both nullable using `"None"`), `quality_max_length` (at least 2),
`quality_max_new_tokens`, and `quality_batch_size` (both positive). `init` writes explicit defaults;
quality checks start disabled. CLI overrides include `--quality-checks` / `--no-quality-checks`.

Independent checks require a separate dataset and a built-in preset: `language_modeling`, `qa`,
`classification`, `multiple_choice`, `json`, `preference`, `instruction_following`, or `writing`.
Only reward training uses `preference`; the other presets assess generative models. No custom scorer
is required. Generative and judging instructions come from the explicit files in `[prompts]`.
Judging presets require `[assessment.judge]`: explicit `url`, `model`,
`api_key` (environment-variable name or `"None"`), positive `timeout`, nonnegative `retries`, and positive
`max_tokens`. Judge results are model judgments. Invalid judge output is a failed check, not a zero score.

When enabled, quality checks run before the first update, at ordinary evaluation events, and at completion
even if ordinary evaluation is disabled. Every benchmark row is assessed; generation is greedy and input
limits never silently discard examples. LM loss is token-weighted over full sequences with one-token
window overlap. Expected scoring failures are reported without changing training control.
Evaluation preserves per-module modes, generation-configuration ownership, and random-number state;
distributed ranks coordinate forwards, while rank zero scores and publishes results.
Aggregate quality metrics use `metrics.jsonl`; `quality.jsonl` retains individual and partial failure evidence.
Reports use staged publication by default, with `--no-staging` selecting direct writing.

### 2.12 Generated KTO data

`trlx kto` builds its dataset when `[sampling]` is present, instead of reading one.
`[sampling]`, `[judge]`, and `[rewards]` are `kto` blocks; `[sampling]` excludes every
`[dataset]` source key; `[judge]` and `[rewards]` require `[sampling]`.
The judge gate is opt-in: `[sampling] judge = true` (`--judge`) requires `[judge]`. When the
key is false or absent, `[judge]` is rejected and at least one `[rewards]` entry is required.
`--no-judge` removes a configured `[judge]` for one run.
`eval_fraction` is required. An explicit CLI `--dataset` or `--dataset-train` trains a fresh
run on the named files: the configured generation blocks are not used and are omitted from
the snapshot.

| Config | CLI |
|---|---|
| `[sampling] prompts` | `--prompt-file` |
| `[sampling] samples` (optional; replaces the sampling request keys) | `--samples-file` |
| `[sampling] endpoint` | `--sample-endpoint` |
| `[sampling] model` (optional) | `--sample-model` |
| `[sampling] n` | `--n-samples-per-prompt` |
| `[sampling] max_tokens`, `concurrency`, `timeout`, `retries` | `--sample-max-tokens`, `--sample-concurrency`, `--sample-timeout`, `--sample-retries` |
| `[sampling] min_tokens` | `--sample-min-tokens` |
| `[sampling] chat` (optional, default false) | `--sample-chat`, `--no-sample-chat` |
| `[sampling] context` (optional) | `--context-file` |
| `[sampling] judge` (optional, default false) | `--judge`, `--no-judge` |
| `[sampling] temperature`, `top_p` (optional) | `--sample-temperature`, `--sample-top-p` |
| `[judge] endpoint`, `prompt` | `--judge-endpoint`, `--judge-prompt` |
| `[judge] model` (optional) | `--judge-model` |
| `[judge] max_tokens`, `concurrency`, `timeout`, `retries` | `--judge-max-tokens`, `--judge-concurrency`, `--judge-timeout`, `--judge-retries` |
| `[judge] n` (optional, default 1) | `--n-judges-per-sample` |
| `[judge] pause` (optional, default false) | `--judge-pause`, `--no-judge-pause` |

Order: validate settings and prompt files, allocate the run directory, sample, label (with the judge pause, when on, before the first judge request), split,
then assessment and review (§2.1), then training. `check` validates without generating.

- Sampling: each string `prompt` row is sent raw to the endpoint's `/completions` in `n`
  requests of one completion each (§2.10). A completion is accepted when it is blank or its
  estimated token count (§3 `cpt`) reaches `min_tokens`; any other is a rejected reply.
  `max_tokens` must exceed `min_tokens`. Optional settings are sent only when set.
- Chat sampling: with `[sampling] chat = true`, each string `prompt` row is the only user message
  of `n` requests to the endpoint's `/chat/completions`, one reply each (§2.10). A reply with a
  blank answer is a rejected reply; every other reply is accepted. `min_tokens` is an error, and
  the cut is not applied. A row holds the answer as
  `completion`, the endpoint's reasoning field as `reasoning` (`""` when it returns none), and
  `finish_reason`. Both gates read `completion` only.
- Context: with `chat`, `[sampling] context` names a UTF-8 JSON array of message objects, sent
  unchanged before the user message of every sampling request. The file follows `rubric_file`'s
  path and snapshot rules and is read before any request; an unreadable file or another shape is
  an error. Judge requests and every data file are without it. Without `chat` the key is an error.
- Saved samples: with `[sampling] samples`, no sampling request is sent. The named dataset
  supplies the rows: string `prompt` and `completion`, and `finish_reason` (string or null);
  other columns are not read. `kto-samples.jsonl` and its partial file have this form. The rows
  become the run's `kto-samples.jsonl`, and every later stage is unchanged. `min_tokens` is
  required and `judge` applies; `prompts`, `endpoint`, `model`, `n`, `max_tokens`, `concurrency`,
  `timeout`, `retries`, `temperature`, `top_p`, and `context` are not used: a configured value is omitted
  from the snapshot when `--samples-file` is given, an explicit CLI option for one is a conflict
  error, and one beside a configured `samples` key is an error. A non-blank completion below
  `min_tokens`, or a file without rows, is fatal. Prompts are numbered by first occurrence.
  With `chat`, the dataset also supplies a string `reasoning`, no length check applies, and a
  blank completion is fatal.
- Cut: each accepted non-blank completion is cut before the rule gate to at most
  `min_tokens`. The cut is the last sentence end within the final 20% that is outside a
  double quotation closing later in its paragraph, else the last sentence end within the
  final 20%, else the last word boundary. Later files hold the cut text.
- End of text: every row carries a boolean `ended`: true for a blank completion and for an
  uncut completion the endpoint reported as stopped, false otherwise. With `chat`, `ended` is
  true when `finish_reason` is `stop`. `trlx kto` trains a plain-text row with `ended` false
  without the EOS token TRL appends to its completion (§5), and a conversational row with
  `ended` false up to the last token of its answer, without the tokens that end the assistant
  turn. A processor that cannot render an unfinished turn is a fatal error. A row with
  `ended` true, a null value, or a dataset without the column keeps the tokens.
- Completion tokens: `trlx kto` trains every plain-text row, of generated data or of a named
  dataset, on the tokens of the prompt alone followed by the tokens of the completion text
  alone, without special tokens. A token never spans the boundary, so no part of the
  completion is lost (§5). Conversational rows keep TRL's tokens, except under End of text.
- Rule gate: `[rewards].funcs` entries (§2.2), optional. A completion any entry scores below
  zero is undesirable and is not judged. `weight`, `empty_completion`, `fluency`, and
  reward-model paths are rejected.
- Judge gate, when on: each remaining non-blank completion is judged `[judge] n` times, each
  request the same. `[judge].prompt` follows
  `rubric_file`'s path and snapshot rules, requires `{text}`, and is the only user message.
  The verdict is the first standalone Yes or No in the reply content; a reply with neither
  is a rejected reply (§2.10). A completion with a dropped judge request is omitted from
  the labelled rows. `[judge].model` is sent only when set.
- Judge pause: with `[judge] pause = true`, the run waits after the rule gate, before the
  first judge request, when a completion remains to judge. Enter continues; `q` cancels
  successfully and keeps the run directory; other input repeats the prompt; EOF or I/O
  failure is an error naming `kto-samples.jsonl`. The served model is not checked.
- Label: desirable only when no rule fires and every verdict is Yes; undesirable when every
  verdict is No. A completion with differing verdicts has `label` null and `judge` "Split": it
  stays in the labelled rows and enters neither split. A blank completion is
  undesirable and not judged. With the judge off, a non-blank completion is desirable when no
  rule fires, and the judge columns are null.
- Split: the final `ceil(prompts × eval_fraction)` prompts evaluate, or a random set under
  `shuffle_eval_data`; all completions of a prompt stay on one side. Each side's rows are
  then shuffled with the split seed.
- Weights: when neither `desirable_weight` nor `undesirable_weight` is set, the minority
  class's weight becomes the majority count divided by the minority count, over training rows.
  The review shows the derived weights. A class with no training rows is fatal.

The run directory keeps `kto-samples.jsonl` (`prompt`, `completion` as received, `finish_reason`),
`kto-labelled.jsonl` (adds `ended`, `label`, `rules`, `judge`, `judge_reply`, `judge_reasoning`),
`kto-train.jsonl`, and `kto-eval.jsonl` (`prompt`, `completion`, `label`, `ended`), each written
when its stage completes. With `chat`, the samples and labelled files also have `reasoning`, and
the training and evaluation files hold `prompt` as a one-message user list, `completion` as a
one-message assistant list, and `reasoning`. With `[judge] n` above 1, `kto-labelled.jsonl` also has `judge_votes`
(the verdicts in request order) and `judge_yes` (the share of Yes verdicts, 0 to 1), and
`judge_reply` and `judge_reasoning` are lists in the same order. These files are
the only record of endpoint replies; no per-response files are written.

While the sampling stage runs, each accepted completion is appended, unstaged and as JSONL, to
`kto-samples.jsonl.partial.jsonl`, in the form of a `kto-samples.jsonl` row. While the labelling
stage runs, each row is appended in the same way to `kto-labelled.jsonl.partial.jsonl`, in the
form of a `kto-labelled.jsonl` row, when its label is decided. Rows are in completion order. A
partial file is removed after its stage's file is published and remains after a stopped,
cancelled, or failed stage. `[sampling] samples` accepts the samples partial file.

`kto-labelled.txt` renders the labelled rows for reading: prompt beside completion at 160
columns with rule-reported ranges between `⟦ ⟧` (§2.4), then label, finish reason, fired rules,
verdict, and the judge's whole reasoning and reply. One block is appended, unstaged, when a
completion's label is decided: rule-flagged and blank completions after the rule gate, the rest
as judge replies arrive. The console names the file and shows no completions. A rule receives
`log_extra` when its signature accepts it.

The snapshot records `split = false`, both files as
`dataset_train` and `dataset_eval`, and the weights used; resume reuses them and never
regenerates. Cancelling at the review keeps the run directory.

The resume command trains on the generated files again: the original command line with its
generation options replaced by `--dataset-train`, `--dataset-eval`, and the derived weights.
Other options are repeated as given. It is saved as `resume-run.txt` in the run directory
before the review (§1.1 publication policy). The review names that file directly above its
prompt, and a completed run names it again. A run that stops after its data files exist, by
cancellation at the review, by an error, or by interruption, prints the command itself.

### 2.13 Setting changes in a running job

`trlx set RUN [--eval-steps N] [--learning-rate X]` changes settings of the run that is
active in `RUN`, without a pause. At least one option is required; `N` is a positive
integer, `X` a finite number, zero or above. Both options take effect at the same step.

- Request: the command refuses a directory without `config.toml` and a run whose directory
  lock (§2.3 ownership) no training process holds. It writes `set-request.json` and waits for
  the outcome; a pending request requires `--force` to replace. Ctrl+C withdraws a request
  the run has not taken. Exit status: 0 applied, 1 refused.
- Take: rank zero takes the request at the end of a training step and broadcasts it, so
  every rank holds it at the same step. Each rank checks it against its own trainer state
  and applies or refuses it there. A request is applied whole or not at all. A request
  found at the start of training is refused.
- Evaluation interval: the trainer evaluates at step numbers that are multiples of
  `eval_steps`, not below `eval_delay`, and at the final step. The new interval holds from
  the step after the change. The save interval changes with it when the run derived it from
  `eval_steps` (§2.2).
- Learning rate: the new value replaces the scheduler's base rate for every parameter
  group; the schedule's factor for the current step continues to apply.
- Refusals: the run is at its final step; `eval_strategy` is not `steps`;
  `load_best_model_at_end` with an explicit `save_steps` that is not a multiple of the new
  interval; a scheduler that does not compute its rate as base rate times a factor; parameter
  groups with different base rates.
- Notices: the console of the run, `log.txt`, and the command show one line when the request
  is received and one when it is applied or refused, with the old and new values, or the
  reason and the values that stay. An applied interval change names the next evaluation step.
- Record: the supervisor writes applied values to the run's `config.toml`; a failure to
  write is reported with the notice and does not stop the run. On resume, the values of
  `config.toml` replace those stored in the checkpoint, with a notice when they differ.

## 3. dataset

Dataset transforms read inputs and write output files; `split` writes two and `stats` only reports.
Formats: JSONL, JSON array, CSV, Parquet, by extension; a path without a recognised extension is an error.
Replacing an existing output or input requires `--force`; transform writers support `--no-staging` (§1.1).
Authoring saves append unique examples with mandatory staging, without requiring `--force`.

| Subcommand | Does |
|---|---|
| `convert` | Between file formats, and between TRL dataset formats (prompt/completion and messages). |
| `shuffle` | Reorder rows with a seed. Optional exact-match key column: groups of equal keys are reordered, and a group's rows stay adjacent in input order. |
| `split` | First N rows or a fraction to one output, remainder to another. Optional exact-match key column so equal keys land on one side. |
| `mix` | Concatenate several inputs with per-source fractions. |
| `fields` | Add constant or derived field, remove, rename, swap. |
| `filter` | Keep rows by length limit on a column or a simple predicate. `--exclude FILE --key COLUMN` also drops every row whose key value occurs in `FILE`; the two options go together. |
| `clean` | Apply named corpus cleanup repairs to one text column of every row. |
| `sample` | Take N rows, random with seed or head. |
| `cpt` | Text file to a `text` field dataset. Paragraph-aware chunks up to a token limit, estimated from characters or counted exactly with `--tokenizer MODEL`. |
| `continuations` | Text file to consecutive `prompt`/`completion` rows, where the completion is the source text that follows the prompt. |
| `cut` | Cut one text column of every row to a token limit at a sentence end. |
| `pairs` | Two `messages` datasets into `prompt`/`chosen`/`rejected`, aligned by user-turn content with system messages excluded. Unmatched rows reported and dropped; `--strict` makes them fatal. One `messages` dataset into `prompt`/`completion` for distillation. |
| `heal` | Deterministic JSON and JSONL repairs: truncated last line, trailing commas, unclosed final brace or bracket, single quotes, unquoted keys, Python literals, concatenated objects. Ambiguous errors are reported with line and column and left alone. Every repair is listed. |
| `chat` | Text file to `messages` via endpoint. Pass 1: chunk plus instruction yields N questions. Pass 2: each question plus its chunk yields the answer. Each pass has its own endpoint, model, and prompt-file flags. Unparseable replies reported and skipped. Rows carry the answer's reasoning in a `reasoning` column, from the endpoint's reasoning field, `""` when it returns none. The endpoint must return reasoning in that field; a reply with reasoning inline in the content is fatal unless `--strip-reasoning-tags` removes it. |
| `stats` | Token length distribution per column. With `--model`, per-token log-prob of response columns. |
| `eval-build` | One factual prose summary per input `text` row via an OpenAI-compatible endpoint; writes ordered `text` rows for ordinary CPT evaluation. |
| `judge` | A Yes/No verdict on a text column of every row, requested N times per row via an OpenAI-compatible endpoint; writes the input rows with verdict columns added. |
| `responses` | Prompts dataset to `prompt`/`completion`/`reasoning`/`finish_reason` rows via endpoint: N chat completions per prompt. |
| `context` | Create and atomically edit the exact JSON messages array consumed by `generate --context-file`, including fabricated function-tool exchanges from inline, file, or stdin content. |
| `generate` | Stateless stdin JSON request to one endpoint; returns answer/reasoning JSON. Optional `--context-file PATH` loads a UTF-8 JSON messages array. |
| `save` | Stateless stdin JSON containing `path` and selected `examples`; appends unique authoring rows to JSONL and returns added/duplicate counts. |

`generate` and `save` execute shared authoring operations directly, without a web server
or workspace. Their input contracts and save semantics are defined in `SPEC-webui.md`.
Results go to stdout; progress and errors go to stderr. Failures exit nonzero.

`context` owns no workspace beyond the messages-array file itself and performs
no retrieval or generation. Content ingestion is independent from ordinary-message
or fabricated-tool representation. Its mutation, validation, and CLI contracts
are defined in `SPEC-context-packages.md`.

`chat --exclude-reasoning` omits the separate `reasoning` column. Its default is false.
It is independent of `--strip-reasoning-tags` and does not disable endpoint reasoning.

`chat --context-file PATH` reads a UTF-8 JSON array of message objects and sends it unchanged
before the user message of every answer request. Question requests do not receive it. The file
is read before any request; an unreadable file or another shape is an error. Output rows do not
contain it. Omission means no Context.

`chat` always removes exact duplicate questions across all chunks before answer generation,
after list-marker and surrounding-whitespace cleanup. Keep the first occurrence in source
order and report each removal. Case, internal whitespace, and punctuation remain significant.

`chat --eval-n N --eval-out PATH` reserves the last N retained questions from each chunk,
after deduplication, for evaluation; other questions go to `--out`. N defaults to zero
(disabled); positive N requires `--eval-out` and must be smaller than `--n`.
Short chunks reserve up to N; empty answers are skipped without reassignment. Each row
belongs to one output. Both distinct destinations are validated before requests and
prepared before publication under the same force/staging policy as `split`.

`dataset eval-build INPUT --out OUTPUT --endpoint URL --model NAME --max-tokens N`
requires nonempty string `text` in every row and a positive completion-token limit.
It does not sample, re-chunk, or withhold source rows. `--summary-prompt` defaults to
`./prompts/eval-build-summary.prompt`; its literal contents form the system message,
with source text in a separate user message. The initialized instructions preserve
key facts, names, numbers, and relationships without invented facts, commentary, or Q&A formatting.
Inputs and destination are validated before requests. Empty, malformed, or incomplete
responses fail with the source row number; every summary requires `finish_reason = "stop"`.
A source row whose request is dropped (§2.10) is omitted and counted. Separate reasoning is excluded; inline reasoning
uses `chat`'s `--strip-reasoning-tags` policy. Publication follows §1.1.
Train on all original chunks; generate summaries once and reuse them as `--dataset-eval`
for the step-zero baseline and subsequent ordinary evaluations.

For best results, generate summaries using the same model you'll use this data set to train.

`chat --questions-prompt` defaults to `./prompts/chat-questions.prompt`;
`--answers-prompt` defaults to `./prompts/chat-answers.prompt`. All dataset prompt
paths resolve against the working directory; neither command reads training config.
Prompt validation and placeholders follow §2.2; absent files never select built-in text.

`dataset judge INPUT --out OUTPUT --name NAME --prompt FILE --endpoint URL --n N --max-tokens N`
sends each row's `--column` text (default `completion`), filled into the prompt's required
`{text}` placeholder, as the only user message, N times. `--model` is optional and sent only
when set. The verdict and the rejected-reply rule are those of §2.12. Output rows keep every
input column and add `NAME` (the agreed verdict, or "Split"), `NAME_yes` (the share of Yes
verdicts, 0 to 1), and `NAME_votes`, `NAME_reply`, `NAME_reasoning` (lists in request order).
No existing column changes. Every row is validated before requests: a blank or non-string
text, or an existing `NAME` column, is an error. A row with a dropped request (§2.10) is
omitted and counted. A run in which every request is dropped is an error and publishes nothing.
Publication follows §1.1. While requests run, stderr reports a tally of
completed rows by verdict, and each completed row is appended, unstaged and as JSONL, to
`OUTPUT.partial.jsonl`. That file remains after a stopped or failed run and is removed after
publication; an existing one requires `--force`.

`dataset responses INPUT --out OUTPUT --endpoint URL --n N --max-tokens N` sends each row's
string `prompt` as the user message to the endpoint's `/chat/completions`, in N requests
of one reply each (§2.10). `--max-tokens` is the token limit of a request; the server counts
reasoning and answer against it. Output rows hold `prompt`, `completion` (the answer as
received), `reasoning` (the endpoint's reasoning field, `""` when it returns none), and
`finish_reason` (as the endpoint reports it, or null), in
prompt order with the replies of a prompt adjacent. Other input columns are not read. Every
row is validated before requests: a missing, empty, or non-string `prompt` is an error naming
the row. A dropped request (§2.10) gives no row and is counted. A reply with a blank answer is
a rejected reply. A run in which every request is dropped is an error and publishes nothing.
No model name is sent.
Publication follows §1.1. While requests run, each reply is appended, unstaged and as JSONL,
to `OUTPUT.partial.jsonl`, in completion order. That file remains after a stopped or failed
run and is removed after publication; an existing one requires `--force`.

`responses --context-file PATH` reads a UTF-8 JSON array of message objects and sends it
unchanged before the user message of every request. The file is read before any request; an
unreadable file or another shape is an error. Output rows do not contain it. Omission means
no Context.

`dataset continuations INPUT --out OUTPUT --prompt-tokens N --completion-tokens N` normalises
the text as `cpt` does (paragraphs stripped, joined by a blank line) and cuts it into consecutive
rows. Both limits use the character estimate. A prompt holds whole paragraphs within its limit;
when the first paragraph exceeds it, the prompt ends at the last sentence end within the limit,
else at the limit. The completion is the text directly after the prompt, starting with the
separator found there, cut by the §2.12 cut at `--completion-tokens`. The next prompt starts at
the first non-blank character after the completion; no text is in two rows. The end of the
source makes no row when the rest fits in a prompt or the completion would be below 80% of its
limit; the count of unused characters is reported. A source too short for one row is an error.
Rows do not cross input files; boundaries between texts inside one file are not detected.

`dataset cut INPUT --out OUTPUT --max-tokens N [--column COLUMN]` applies the §2.12 cut to the
text in `COLUMN` (default `completion`) of every row. Text within the limit, blank text
included, is unchanged. Row count, row order, and every other column are kept. A row without
the column, or with a value that is not a string, is an error naming the row. stderr reports
the rows unchanged, cut at a sentence end, and cut at a word boundary.

`chat`, `eval-build`, `judge`, and `responses` share explicit runtime-default exceptions: concurrency 4,
timeout 120 seconds, retries 2. Optional CLI overrides require positive integer concurrency,
finite positive timeout, and nonnegative integer retries. `--api-key` names an environment
variable; none of these commands needs `run.toml`.

### 3.1 Prose defects

`dataset/prose.py` is the single definition of prose defects for corpus cleanup and RL rewards.
Each check returns the character ranges of one defect; a check with a mechanical repair also
carries it. Checks: markup tags, repeated letters, over-long words, footnote numbers fused to text,
bracketed reference numbers, adjacent straight and curly quotes, non-ASCII quotation characters,
whitespace inside quotation marks, quotation marks with no certain repair, spaced-out dots, a comma with no
following space, the ellipsis character, space before an ellipsis, bullets, non-prose characters,
bare-number lines, web addresses, figure references, and runs of capitalised words.

`scripts/clean_text.py INPUT --min-line-chars N (--out OUTPUT | --dry-run)` applies the repairs
line by line and drops each line whose remaining defect has none. `--dry-run` writes nothing and
prints every change with its line number, rule, and before and after text. Per-rule counts go to
stderr. An existing output requires `--force`.

`dataset/clean.py` holds the repairs that change characters inside one text and drop nothing;
the script imports them. `dataset clean INPUT --out OUTPUT --rule NAME [--rule NAME ...]
[--column COLUMN]` applies the named ones to `COLUMN` (default `completion`) of every row, in
the script's order: `footnote-number`, `ellipsis`, `bullet`, `url`, `tag`, `comma-space`,
`quote-space`, `quote-char`, `whitespace`, `blank-lines`. At least one rule is required. Rows,
their order, and other columns are kept. Whitespace at the start and end of the text and at
the start of a line is kept; a line of whitespace only counts as trailing spaces. The start and
the end of the text are cut points, not line edges: a repair whose evidence is the start or the
end of a line is not made there. stderr reports rows changed and changes per rule.

`scripts/select_cleanup_rows.py INPUT --out OUTPUT --rule NAME [...] --per-rule N --max-changes M`
selects rows of a JSONL file for a dataset of before/after pairs. A row is eligible for a rule
when that rule alone changes its text and makes at most M changes, and it holds no item named
with `--exclude-item NAME` (repeatable; an unknown name is an error). Each rule gets N rows, or
all its eligible rows when there are fewer, divided over the items of the rule with the rarest
item first, and taken evenly spaced through the input. Selected rows are written unchanged in
input order; selected and eligible counts per rule and item go to stderr.

`scripts/rule_gate.py INPUT --out OUTPUT --column COLUMN [...] [--reward PATH.py:FUNCTION ...]
[--reject REGEX]` is the rule gate of §2.12 for a saved JSONL file. Each named column is scored
as the completion with an empty prompt. A row is dropped when a rule scores a column below zero
or the pattern, matched without regard to case, is found in one. Kept rows are written unchanged
in input order; the count per rule and column goes to stderr.

`scripts/balance_forms.py REFERENCE --prompts FILE --samples FILE --out OUTPUT --key COLUMN
--form NAME=REGEX [...] --ratio R --seed N` reduces a prompt file before sampling. For each form
it counts the share of sample rows that match and sets the target for the reference rows to
that share times R. A reference row with a form stays with the form's keep fraction, one with
several forms with the product; the fractions are solved so that all targets are met, and a
form already at or below its target keeps all its rows. The draw inside each combination of
forms is seeded. A key is one unit with the forms of all its reference rows; a key without a
reference row is left out. The output is the prompt file without the removed keys, in input
order, with at most as many rows of a key as the key has reference rows; the shares before and
after go to stderr.

`scripts/match_pairs.py SAMPLES --reference FILE --out OUTPUT --key COLUMN [--form NAME=REGEX ...]
[--start]` chooses one sample per key for a dataset of pairs that must not differ in surface
properties. SAMPLES holds one or more samples per key; the reference holds one row per sampled
key, and a second row for such a key is an error. A sample agrees with its reference row when,
for every form, both texts match the pattern or neither does, and, with `--start`, both texts
start with the same kind of character: a letter, a space, a newline, anything else, or no
character. At least one form or `--start` is required. For each key the first agreeing sample
in file order is written unchanged, in the order of SAMPLES; a key without an agreeing sample
or without a reference row gives no row. stderr reports the samples compared, the count that
differs per condition, the place of each chosen sample among the samples of its key, and the
keys with and without a chosen sample.

`scripts/flaw_pairs.py SAMPLES --out OUTPUT --key COLUMN --flaw NAME=REGEX [...] --per-flaw N
--seed N [--reward PATH.py:FUNCTION ...] [--rule-flag-allowed NAME ...]` builds pairs of a
flawed and a clean sample of the same key. A text has a flaw when its pattern is found, and is
rule-flagged when a rule scores it below zero (§2.12). A flawed row has exactly one named flaw,
and a rule flag only when its flaw is named with `--rule-flag-allowed`. A clean row has no
named flaw and no rule flag. A key gives at most one pair: its first flawed row for a flaw and
its first clean row, in file order. The flaws are served in the order given, so a key goes to
the first flaw it can serve; a flaw with more than N such keys gets N, drawn with the seed. The
output holds each flawed row and then its clean row, unchanged, with the added columns `label`
(false, then true) and `flaw` (the name, then null), the pairs in the order of the flaws. An
input row with a `label` or `flaw` column is an error. stderr reports, per flaw, the samples
with it, the keys with a pair, and the pairs written.

`rewards.py` exposes one reward function per defect group. Each scores a completion from 0 (clean)
to −1 (three or more hits) and reports its ranges for the display (§2.4).

## 4. Tests

`unittest`, standard library. Targeted at components that fail silently: config loader `None` and type rules, `heal`, `pairs`, metric reader, `lora_B` check, built-in rewards, replay trainer loss on a tiny model, discarded updates leaving weights and optimizer state unchanged on a tiny model, generated KTO labels, by-prompt split, derived weights, chat-sampled KTO rows, and unfinished conversational KTO turns. `tests/test_authoring.py` covers the authoring scripts' silent-failure points: structural extraction, edit application, span location, hash-verified reuse, prompt and field reading, the review packet, verified saving, waste-label validation (including the answer-only beyond-prompt category) and removal edits, and single-row replacement and deletion.

## 5. Verified facts

- Qwen3.8-27B is multimodal. The trainer loads it with the image-text-to-text class; adapter keys are `base_model.model.model.language_model.layers.*`. Loading with the causal-LM class silently builds zero adapters. Merge must use the class from the base config.
- `all-linear` targets the vision tower too. Text-only target list: `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj in_proj_qkv in_proj_a in_proj_b in_proj_z out_proj`.
- Text-only training leaves a multimodal checkpoint's vision parameters without gradients. A full fine-tune under `ddp` then fails at the second step with "Expected to have finished reduction in the prior iteration" unless `--ddp-find-unused-parameters` is passed.
- Adapter load check: compare count and max magnitude of `lora_B` tensors in `adapter_model.safetensors` against the loaded PeftModel. Zero in model with nonzero in file means key mismatch.
- Trainer log fields: SFT emits `loss`, `eval_loss`, `mean_token_accuracy`; DPO emits `rewards/*`, `logps/chosen`, `logps/rejected` (summed over response tokens), `logits/*`; all emit `grad_norm`, `learning_rate`, `epoch`, `num_tokens`.
- `assistant_only_loss` applies to SFT only.
- GRPO and RLOO require the TRL vLLM server for the policy, not stock vLLM, because of per-step weight sync.
- KTOTrainer 1.13 appends the tokenizer's EOS token to every plain-text completion in `_prepare_dataset`, then derives `KL_completion_ids` from `completion_ids` by rotation within each `per_device_train_batch_size` batch. A blank completion is the EOS token alone.
- KTOTrainer 1.13 takes the completion ids of a plain-text row as the ids of prompt plus completion after the id count of the prompt alone. When a token of the joint text spans the boundary (a prompt that ends inside a word or with a space), the counts differ and the completion loses its first tokens; TRL logs "Mismatch between tokenized prompt and the start of tokenized prompt+completion" and continues. Text generated after the prompt's own tokens rarely has such a token, so sampled rows are aligned and rows of other text are not.
- SFTTrainer with `use_liger_kernel` sets `skip_logits=True` in training, so no logits exist for a KL term.
- SFTTrainer's signature columns are `input_ids`, `labels`, `seq_lengths`; other columns are dropped.
- SFTConfig 1.13 `loss_type` defaults to `chunked_nll`, which patches the model forward to compute cross-entropy from hidden states in chunks and returns `logits=None`. Only `nll` materialises logits. Extra dataset columns survive dataset preparation and are dropped by the signature-column rule alone.
- DPOConfig 1.13 accepts `loss_type` as a list with `loss_weights`. No custom code needed.
- GRPOTrainer and RLOOTrainer accept `reward_funcs` as callables, model paths, or loaded models, weighted by `reward_weights`.
- Missing `causal_conv1d` and `flash-linear-attention` fall back to slow reference kernels for this model.
- KTOTrainer 1.13 passes a row's `chat_template_kwargs` to the tokenization of the prompt alone and of prompt plus completion, so a row cannot itself request an unfinished final turn. Read in the source, 2026-12-11.
- Transformers 5.27 `continue_final_message` renders a Jinja conversation up to the end of the final message's content, also when that message holds a reasoning field. `Qwen4VLProcessor` refuses the option; the last two segments its encoder emits for an assistant turn are `<|im_end|>` and a newline, and the ids without them are a prefix of the processor's ids. Tested 2026-12-11.
