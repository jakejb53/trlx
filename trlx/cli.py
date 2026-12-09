"""Operator CLI: environment defaults, explicit task inputs, and per-run overrides."""

import argparse
import sys

from dataset.env import load as load_env
from dataset.io import DatasetError
from dataset.progress import Progress, stage
from trlx import TrlxError
from trlx.options import (HelpFormatter, Parser, add_run_settings, add_training_options, overrides,
                          removed_verification_prompts)

# Stable TRL trainers only. Order is the order shown in --help.
METHODS = ["sft", "dpo", "grpo", "kto", "rloo", "reward", "distillation"]

# The explicit strategies of config.RUN_STRATEGIES, repeated as literals so
# that help does not import torch through trlx.config.
STRATEGIES = ["ddp", "fsdp", "model-parallel"]


# Init needs only hardware metadata; task inputs belong to the training command.
def _cmd_init(args):
    from trlx import init_cmd

    system = init_cmd.write(args.out, force=args.force, no_staging=args.no_staging, progress=args.progress)
    print(f"wrote {args.out} for {len(system.gpus)} visible GPU(s), {system.cpu_count} logical processor(s)")
    return 0


# Merge uses the model's own architecture and validates the loaded adapter.
def _cmd_merge(args):
    from trlx import merge

    merge.merge(args.base, args.adapter, args.out, force=args.force, no_staging=args.no_staging,
                save_dtype=args.save_dtype, trust_remote_code=args.trust_remote_code, progress=args.progress)
    return 0


# Method subcommands share one handler; the method is args.command.
def _cmd_train(args):
    from trlx import train

    args.overrides = overrides(args)
    return train.run(args)


# Both views read the persisted run artifacts rather than rebuilding a trainer.
def _cmd_show(args):
    from trlx import show

    if args.tui:
        show.show_tui(args.run, progress=args.progress)
    else:
        show.show_lines(args.run, progress=args.progress)
    return 0


# Set leaves a request for the run's own workers and waits for their answer
# (SPEC 2.13); it loads no model and touches no trainer state itself.
def _cmd_set(args):
    from trlx import live_settings

    return live_settings.request(args.run, args.eval_steps, args.learning_rate, force=args.force)


# Check resolves the same config/CLI inputs as training, but launches no workers.
def _cmd_check(args):
    from trlx import train

    args.overrides = overrides(args)
    return train.check(args)


# Exit 1 when a verify check fails: the report has already been printed and
# written, so no message is added here.
def _cmd_verify(args):
    from trlx import verify

    return 0 if verify.run(args.checkpoint, args.base,
                          force=args.force, no_staging=args.no_staging, progress=args.progress).ok else 1


# Generate replay rows locally or through a configured endpoint.
def _cmd_replay_build(args):
    from trlx import replay_build

    replay_build.run(args, progress=args.progress)
    return 0


# Method-specific examples explain additional inputs without selecting an objective.
def _training_examples(method):
    extra = ""
    if method == "distillation":
        extra = " \\\n    --teacher TEACHER"
    elif method in ("grpo", "rloo"):
        extra = " \\\n    --reward json_valid --vllm-server-base-url http://localhost:8000"
    reward_example = ""
    if method in ("grpo", "rloo"):
        reward_example = (
            "  # Score the extracted answer against the row's answer column; penalize hedging.\n"
            "  # A modifier applies to the nearest preceding reward flag; --reward-weight defaults to 1.0.\n"
            f"  trlx {method} --model MODEL --dataset DATA --vllm-server-base-url http://localhost:8000 \\\n"
            "    --reward-regex '<answer>(.*?)</answer>' --reward-group 1 --reward-column answer \\\n"
            "    --reward-phrases --reward-forbidden 'as an ai' --reward-forbidden 'it depends' --reward-weight -0.5\n"
        )
    return (
        f"Examples:\n  trlx {method} --model MODEL --dataset DATA{extra}\n"
        f"  trlx {method} --model MODEL --dataset DATA{extra} \\\n"
        "    --learning-rate 1e-5 --output-dir runs/experiment\n"
        f"{reward_example}\n"
        "Precedence: CLI > [methods." + method + "] > shared config; CLI values never rewrite run.toml.\n"
        "Before loading models or datasets, review the settings printed to stdout.\n"
        "Press Enter to continue or q to quit, including with --tui and when resuming.\n"
        "Input is required; EOF cancels startup with an error.\n"
        "Options take flat values; the shell is the only quoting layer, so text is literal and None resets a "
        "nullable field. Booleans use --flag / --no-flag. Three rules cover every multi-valued option, and each "
        "option's help names its form:\n"
        "  Lists: repeat the flag, one value per occurrence; the list replaces the configured one.\n"
        "    --lora-target-modules q_proj --lora-target-modules k_proj\n"
        "  Tables: KEY VALUE, repeatable, merged by KEY over the configured table; VALUE None deletes KEY.\n"
        "    --gradient-checkpointing-kwargs use_reentrant false --gradient-checkpointing-kwargs offload true\n"
        "  Ranges: METRIC LOW HIGH, repeatable, merged by METRIC over the configured [ranges] table.\n"
        "    --ranges loss 0 5 --ranges eval_loss 0 5\n"
        "Fixed pairs take both values on one flag, e.g. --lora-layer-replication 4 8, repeatable per pair.\n"
        "Fresh runs create output_dir/YYYYMMDD-N--model--dataset; N advances across that parent's date.\n"
        f"Resume: trlx {method} --resume-from-checkpoint RUN_DIR/checkpoint-N\n"
        "Resume loads the saved config, keeps the run directory and logs, and automatically removes "
        "metrics/checkpoints after the selected step. Explicit CLI overrides still apply."
    )


# Launch options have no argparse defaults that could overwrite saved settings.
def _run_options(parser, training):
    parser.add_argument("--force", action="store_true", help="authorize destructive output replacement")
    if training:
        parser.add_argument("--no-staging", action="store_true",
                            help="write outputs directly; failures can leave incomplete outputs")
    parser.add_argument("--config", default="run.toml",
                        help="fresh-run settings (default: run.toml); resume loads the selected run's saved config")
    add_run_settings(parser, training)


# Only the selected method's metadata is loaded; root and utility help stay light.
# Subcommands inherit the parser class, so an argument error anywhere shows that command's
# full help and fixed-form options report their flat syntax (options.Parser).
def build_parser(method=None):
    parser = Parser(
        prog="trlx", formatter_class=HelpFormatter,
        description="Fine-tune language models with TRL from the command line: choose a method, name a model and a "
                    "dataset, and trlx handles configuration, multi-GPU launch, evaluation, live metrics, "
                    "checkpoints, and verification.\n\n"
                    "Workflow: trlx init, once per machine, writes run.toml with hardware-informed defaults for "
                    "every method. Each training command then takes the model, dataset, and any overrides on the "
                    "command line; nothing run-specific needs editing into run.toml. Every run gets its own "
                    "directory under runs/METHOD holding the resolved config, metrics.jsonl, log.txt, and "
                    "checkpoints, so a run is reproducible from its own files.\n\n"
                    "Choosing a method: sft teaches from example answers. dpo and kto teach from preferences, "
                    "pairs or single answers labelled good or bad. reward trains the scorer those preferences "
                    "imply. grpo and rloo improve a model against reward functions you choose, needing no example "
                    "answers. distillation trains a student to match a teacher model's token distribution.",
        epilog="Start here:\n  trlx init\n  trlx sft --model MODEL --dataset DATA\n\n"
               "Settings: CLI overrides > selected method section > shared run.toml settings.\n"
               "CLI overrides apply to one run; edit run.toml for settings every future run should share.\n"
               "Progress goes to stderr; training also records it in log.txt.\n"
               "During loading and verification, training commands show waiting notices after 30 seconds\n"
               "without substantive feedback. Notices stay in log.txt while workers are training.\n"
               "Other commands report waiting after 10 seconds.\n"
               "Inspect a command: trlx sft --help, trlx check sft --help, trlx merge --help.\n"
               "Help never requires a config file, model, dataset, or GPU.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>", required=True)

    p = sub.add_parser("init", help="inspect this machine and write run.toml plus prompt templates; run once",
                       formatter_class=HelpFormatter,
                       description="Inspect this machine and write run.toml: shared defaults, a [methods.X] section for "
                                   "each training method, and prompt templates in prompts/ beside it.\n\n"
                                   "Defaults come from the visible GPUs (dtype, batching, checkpointing) and are "
                                   "conservative starting points, not a guarantee that a given model fits. LoRA is "
                                   "enabled and 10% of data is held out for evaluation. No model, dataset, or reward "
                                   "objective is written: those belong on the training command line. Edit run.toml "
                                   "only for settings that should apply to every future run on this host.\n\n"
                                   "prompts/ holds the templates read by dataset chat, dataset eval-build, synthetic "
                                   "evaluation, and quality checks. llm-judge.prompt.example is guidance only; author "
                                   "your own rubric before using the llm_judge reward.",
                       epilog="Examples:\n  trlx init\n  trlx init --force\n  trlx init --out experiment.toml\n\n"
                              "Existing files require --force, which resets config and named prompt files, "
                              "including edited prompts, to fresh defaults. "
                              "Training still needs a CUDA GPU. "
                              "Batch/memory defaults are estimates, not a model-fit guarantee.")
    p.add_argument("--out", default="run.toml", help="config file to create (default: run.toml)")
    p.add_argument("--force", action="store_true",
                   help="reset config and generated prompt files to defaults, discarding saved edits")
    p.add_argument("--no-staging", action="store_true",
                   help="write directly; failure can leave incomplete config and prompt outputs")
    p.set_defaults(func=_cmd_init)

    # One subparser per method; all share the run flag set. The one-liner names the
    # objective and its data; the description says when to choose the method and
    # what it needs, before the mechanics every method shares.
    purposes = {
        "sft": "teach from example answers: messages, text, or prompt/completion rows",
        "dpo": "teach from preference pairs: chosen and rejected answers per prompt",
        "kto": "teach from single answers labelled desirable or not",
        "reward": "train a reward model that scores answers, from preference pairs",
        "grpo": "improve a model against reward functions, sampling groups of answers per prompt",
        "rloo": "improve a model against reward functions, leave-one-out baseline",
        "distillation": "train a student to match a teacher model's token distribution on prompts",
    }
    descriptions = {
        "sft": "Supervised fine-tuning: teach the model to produce the answers in the dataset.\n\n"
               "Data: messages rows (a conversation ending with the assistant turn), text rows (continued "
               "pretraining on raw text, see dataset cpt), or prompt + completion rows. Every target token "
               "carries gradient, so a few hundred good rows over a few epochs can change behavior "
               "substantially. Choose SFT when you have the answers you want. Choose dpo or kto when you only "
               "know which answers are better, and grpo or rloo when you can score answers but not write "
               "them.\n\n"
               "--include-reasoning trains on a separate reasoning column alongside the answer; "
               "--reasoning-only-loss supervises only the reasoning. --replay-dataset mixes in the base "
               "model's own answers to preserve behavior you want kept (see trlx replay-build).",
        "dpo": "Direct Preference Optimization: teach the model to prefer chosen over rejected answers.\n\n"
               "Data: prompt, chosen, and rejected per row; dataset pairs builds this from two messages "
               "datasets. The model learns from the contrast between the two answers relative to a frozen "
               "reference copy of itself, so no reward model is needed. It works best when both answers are "
               "plausible and close to what the model already produces; preflight warns when the data is far "
               "off-policy (low log-probability under the starting model). Use reward to train a scorer from "
               "the same data, and kto when you have single answers labelled good or bad instead of pairs.",
        "kto": "Kahneman-Tversky Optimization: learn from single answers labelled desirable or undesirable.\n\n"
               "Data: prompt, completion, and a boolean label per row (dataset fields --add can set the "
               "label). No pairing is required, so thumbs-up/thumbs-down feedback on individual answers is "
               "enough. Like dpo it trains against a frozen reference copy, and preflight warns when "
               "completions are off-policy. Choose dpo when you have genuine pairs for the same prompt.",
        "reward": "Train a reward model: a scorer that rates how good an answer to a prompt is.\n\n"
                  "Data: the same prompt, chosen, rejected pairs as dpo. The model's sequence-classification "
                  "head is trained so chosen scores above rejected; the base checkpoint must provide that "
                  "class. Pass the resulting path to grpo or rloo --reward to use it as a learned reward, or "
                  "use it to rank generated answers.",
        "grpo": "Group Relative Policy Optimization: improve the model against reward functions, with no "
                "example answers.\n\n"
                "Data: prompt rows plus whatever columns your rewards read, such as a reference answer "
                "column. For each prompt the model samples several completions (--num-generations), every "
                "reward function scores each one, and completions scoring above their group's average are "
                "reinforced. Only differences within a group matter: a reward that scores every completion "
                "alike teaches nothing, and a prompt the model always gets right or always gets wrong "
                "contributes no gradient. Expect many more optimizer steps than SFT; watch reward, "
                "reward_std, and kl.\n\n"
                "Requires at least one reward flag (see Rewards below): --reward NAME for a trl.rewards name, "
                "reward-model path, or module:function, or a built-in flag such as --reward-regex, "
                "--reward-match, --reward-phrases, --reward-json, --reward-length, or --reward-judge, each "
                "followed by its modifier flags. Rewards are repeatable; --reward-weight W after a reward sets "
                "its weight (1.0 when omitted), and a negative weight turns it into a penalty. Generation needs "
                "a running TRL vLLM server: start trl vllm-serve --model MODEL on GPUs not used for training "
                "and pass --vllm-server-base-url.",
        "rloo": "REINFORCE Leave-One-Out: improve the model against reward functions, with no example "
                "answers.\n\n"
                "Same data, rewards, and vLLM server requirement as grpo. The difference is the baseline: "
                "each completion is compared with the mean of the other completions for the same prompt, "
                "rather than a normalized group mean. Both methods need within-group reward variance to "
                "learn; choose between them empirically.",
        "distillation": "On-policy distillation: train the model to match a teacher model's next-token "
                        "distribution.\n\n"
                        "Data: prompt rows (dataset pairs with one input cuts messages down to prompts). The "
                        "student generates completions to its own prompts and is trained toward the "
                        "teacher's token probabilities at every position, which carries far more signal per "
                        "token than imitating one sampled answer. Requires --teacher, a path or HF id loaded "
                        "with the same settings as [model]; the teacher must fit in memory alongside the "
                        "student.",
    }
    for name in METHODS:
        p = sub.add_parser(name, help=purposes[name], formatter_class=HelpFormatter,
                           usage=f"trlx {name} [--config FILE] [--model MODEL] [--dataset DATA] [options]",
                           description=f"{descriptions[name]}\n\n"
                                       "Fresh runs use run.toml unless --config is given. Resume uses the run's saved "
                                       "config. Model and data may also be saved in the config. All options override "
                                       "one run only.",
                           epilog=_training_examples(name))
        _run_options(p, training=True)
        # CLI only: a supervisor display choice with no config key or snapshot entry. Workers
        # never receive it, because the supervisor alone filters what the terminal shows.
        p.add_argument("--hide-offline-trust-notice", action="store_true",
                       help="Keep the kernels library's 'Skipping publisher trust check ... Hugging Face Hub is in "
                            "offline mode' warning out of the terminal; it stays in the run's log.txt. Line display "
                            "only. This run only; not saved in the run config. Default: shown.")
        # Internal: set by the supervisor when spawning worker processes (PLAN.md multi-GPU design).
        p.add_argument("--_rank", type=int, help=argparse.SUPPRESS)
        p.add_argument("--_strategy", choices=["single", *STRATEGIES], help=argparse.SUPPRESS)
        if method == name:
            add_training_options(p, name)
        p.set_defaults(func=_cmd_train)

    p = sub.add_parser("show", help="display a run's metrics and reports from its saved files",
                       formatter_class=HelpFormatter,
                       description="Display a finished or running run's metrics from its saved files, without loading "
                                   "a model.\n\n"
                                   "Reads metrics.jsonl, the only metric source, and prints the same tables as live "
                                   "training: step, epoch, each [ranges] metric with its change from the previous row "
                                   "and its difference from the baseline, with out-of-range values marked. --tui adds "
                                   "checkpoints, the log tail, and preflight and verify results. Use it to compare runs "
                                   "after the fact or to watch a run from another terminal.",
                       epilog="Examples:\n  trlx show RUN_DIR\n  trlx show RUN_DIR --tui\n\n"
                              "RUN_DIR is the generated directory printed at training startup. "
                              "Line mode prints once. The TUI refreshes until q and includes logs/reports.")
    p.add_argument("run", help="run directory containing config.toml and metrics.jsonl")
    p.add_argument("--tui", action="store_true", help="full-screen view (default: print metric lines)")
    p.add_argument("--force", action="store_true", help="accepted for consistency; show only reads files")
    p.set_defaults(func=_cmd_show)

    p = sub.add_parser("set", help="change a setting of a running training job",
                       formatter_class=HelpFormatter,
                       description="Change the evaluation interval or the learning rate of a running training job, "
                                   "without a pause.\n\n"
                                   "Run it in a second terminal. It leaves a request in the run directory and waits. "
                                   "The run takes the request at the end of a training step and applies it on every "
                                   "rank at that step, or refuses it with the reason. The console of the run, "
                                   "log.txt, and this command show the old and new values and the outcome. An "
                                   "applied change is written to the run's config.toml, so a resume starts with it.\n\n"
                                   "The trainer evaluates at step numbers that are multiples of eval_steps, and at "
                                   "the final step; the notice names the next evaluation step. Checkpoints follow "
                                   "the new interval unless the run set save_steps itself. A new learning rate "
                                   "replaces the scheduler's base rate: a warmup or decay factor continues to apply "
                                   "to it. Both options in one command take effect at the same step.\n\n"
                                   "Exit status: 0 applied, 1 refused. Ctrl+C withdraws a request the run has not "
                                   "taken yet.",
                       epilog="Examples:\n  trlx set RUN_DIR --eval-steps 100\n"
                              "  trlx set RUN_DIR --learning-rate 0.00002\n"
                              "  trlx set RUN_DIR --eval-steps 50 --learning-rate 0.00002\n\n"
                              "RUN_DIR is the generated directory printed at training startup.")
    p.add_argument("run", help="run directory of the active training job")
    p.add_argument("--eval-steps", type=int, metavar="N", help="new evaluation interval in steps; a positive integer")
    p.add_argument("--learning-rate", type=float, metavar="X", help="new base learning rate; zero or above")
    p.add_argument("--force", action="store_true", help="replace a pending request the run has not taken yet")
    p.set_defaults(func=_cmd_set)

    p = sub.add_parser("check", help="validate a training setup without training", formatter_class=HelpFormatter,
                       usage="trlx check METHOD [--config FILE] --model MODEL --dataset DATA [options]",
                       description="Validate a training setup without training: the full preflight on one GPU.\n\n"
                                   "Resolves config and CLI exactly as the training command would, loads the model, "
                                   "inspects every dataset row, and runs the same checks training would: LoRA targets "
                                   "resolve and trainable parameters exist, rows cut by max_length, label masks, pad "
                                   "and EOS tokens, off-policy data for dpo/kto, and vLLM server reachability for "
                                   "grpo/rloo. Prints the settings review and assessment without prompting, and "
                                   "writes nothing to a run directory. Use it before a long run, or to see the "
                                   "effective settings a command line produces.\n\n"
                                   "The model must fit the first selected GPU; a larger sharded model gets its "
                                   "preflight inside the training run instead.",
                       epilog="Examples:\n  trlx check sft --model MODEL --dataset DATA\n"
                              "  trlx check dpo --config preferences.toml --model MODEL --dataset DATA\n\n"
                              "Use trlx check METHOD --help for that method's full override reference.")
    p.add_argument("method", choices=METHODS, help="training method to validate")
    _run_options(p, training=False)
    if method is not None:
        add_training_options(p, method)
    p.set_defaults(func=_cmd_check)

    p = sub.add_parser("verify", help="check that a saved checkpoint loads and its adapter is intact",
                       formatter_class=HelpFormatter,
                       description="Check that a saved checkpoint is usable: it loads, its adapter is intact, and its "
                                   "chat template matches the base model's.\n\n"
                                   "Training runs this on the final checkpoint automatically; the command re-checks a "
                                   "checkpoint, or checks one trained elsewhere. For LoRA checkpoints it compares the "
                                   "lora_B tensors in adapter_model.safetensors with those in the loaded PeftModel: a "
                                   "mismatch means the adapter keys did not attach to this model class, which is how a "
                                   "silently empty adapter is caught before you merge or serve it. Full checkpoints "
                                   "must load. Writes verify.json in the run directory, or beside a checkpoint outside "
                                   "a run, and exits nonzero when a check fails.",
                       epilog="Examples:\n  trlx verify CHECKPOINT --base BASE\n\n"
                              "For checkpoints inside a run, --base must match its saved model path. "
                              "All visible GPUs may be used.")
    p.add_argument("checkpoint", help="checkpoint directory")
    p.add_argument("--base", required=True, help="base model path")
    p.add_argument("--prompts", type=removed_verification_prompts, help=argparse.SUPPRESS)
    p.add_argument("--force", action="store_true", help="replace an existing verify.json report")
    p.add_argument("--no-staging", action="store_true", help="write the report directly; failure can discard the old report")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("merge", help="fold a LoRA adapter into its base model as a standalone model",
                       formatter_class=HelpFormatter,
                       description="Fold a LoRA adapter into its base model, producing a standalone model directory.\n\n"
                                   "Loads the base with the class named in its own config, attaches the adapter, "
                                   "confirms it attached (the same lora_B check as verify), merges the weights, and "
                                   "saves model plus tokenizer/processor to --out. Use the result anywhere a plain "
                                   "model is expected: serving, evaluation, or further training without PEFT. "
                                   "Existing output requires --force; replacing the base or adapter in place also "
                                   "requires disk staging, so --no-staging is rejected there.\n\n"
                                   "The merge is computed in float32 and, by default, rounded once to the base "
                                   "checkpoint's dtype. --save-dtype float32 keeps the float32 result, for a later "
                                   "merge on top of this one. It needs GPU memory for a float32 copy of the model and "
                                   "writes a float32 model; whatever loads that model must name a smaller dtype "
                                   "explicitly to run in one. --save-dtype bfloat16 rounds the result to bfloat16 "
                                   "whatever the base's dtype: use it for the last merge on a float32 base, to get "
                                   "a 16-bit model for serving.",
                       epilog="Examples:\n  trlx merge --base BASE --adapter ADAPTER --out merged-model\n"
                              "  trlx merge --base BASE --adapter ADAPTER --out merged-model --save-dtype float32\n"
                              "  trlx merge --base FLOAT32-MERGE --adapter ADAPTER --out final-model --save-dtype bfloat16")
    p.add_argument("--base", required=True, help="base model path")
    p.add_argument("--adapter", required=True, help="adapter directory")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--save-dtype", choices=("auto", "float32", "bfloat16"),
                   help="dtype of the saved model: auto is the base checkpoint's dtype (the behaviour when omitted); "
                        "float32 keeps the exact float32 result; bfloat16 rounds the result to bfloat16, for the "
                        "final merge on a float32 base")
    # Absent is None: nothing is passed and the library default applies.
    p.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction,
                   help="allow or forbid the base model's own code for every load of the base and its processor; "
                        "when omitted, the library default applies")
    p.add_argument("--force", action="store_true", help="replace the output directory and all its contents, including inputs")
    p.add_argument("--no-staging", action="store_true",
                   help="write directly; failure can destroy old output; unavailable when replacing an input or its ancestor")
    p.set_defaults(func=_cmd_merge)

    # --model is always the model identifier: a path or HF id locally, the
    # served name at an endpoint. --endpoint selects the endpoint path and
    # brings the connection flags dataset chat uses (SPEC 2.1, 2.10).
    # Description paragraphs are single lines: HelpFormatter wraps them and keeps two-space-indented example lines.
    p = sub.add_parser("replay-build", help="sample a model's current answers to preserve them during SFT (replay)",
                       formatter_class=HelpFormatter,
                       description="Record how a model currently answers a set of prompts, as a messages dataset.\n\n"
                                   "Fine-tuning changes behavior everywhere, not only on the training data. Sample the "
                                   "base model on representative prompts before training and pass the result to "
                                   "trlx sft --replay-dataset; the trainer then holds the fine-tuned model to those "
                                   "earlier answers on a share of each batch (--replay-fraction), optionally with a "
                                   "KL penalty (--replay-kl-coef). Replay rows must have the same columns as the "
                                   "training data, so build them from the same kind of prompts.\n\n"
                                   "The output is also an ordinary dataset. Use it to see what a model does on a prompt "
                                   "set before writing a GRPO reward, or as the first half of dataset pairs.\n\n"
                                   "One greedy completion per prompt, so output is reproducible. Each row is the prompt's "
                                   "turns plus the model's assistant reply; the input messages column is cut after its "
                                   "last user turn. --max-tokens caps the reply. Local generation loads the model at its "
                                   "own dtype on available GPUs; --endpoint uses an OpenAI-compatible server instead.\n\n"
                                   "Required: --model, --prompts, --out, --max-tokens.",
                       epilog="Examples:\n"
                              "  # Capture the base model before fine-tuning it.\n"
                              "  trlx replay-build --model MODEL --prompts prompts.jsonl --out replay.jsonl --max-tokens 256\n"
                              "  # Then preserve that behavior during SFT.\n"
                              "  trlx sft --model MODEL --dataset DATA --replay-dataset replay.jsonl --replay-fraction 0.2\n"
                              "  # Same capture, through a served model.\n"
                              "  trlx replay-build --model served-name --endpoint http://localhost:8000/v1 \\\n"
                              "    --prompts prompts.jsonl --out replay.jsonl --max-tokens 256 --timeout 120 --retries 2 --concurrency 4\n\n"
                              "The endpoint is an OpenAI-compatible API base (including /v1 when required). "
                              "Endpoint options are rejected without --endpoint. --api-key names a variable "
                              "from the environment or working-directory .env, never the key itself.")
    p.add_argument("--model", required=True, help="model path or HF id; with --endpoint, the served model name")
    p.add_argument("--endpoint", metavar="URL", help="OpenAI-compatible API base; absent means local generation")
    p.add_argument("--prompts", required=True, help="prompts dataset (prompt or messages column)")
    p.add_argument("--out", required=True, help="output dataset path; format follows its extension")
    p.add_argument("--max-tokens", type=int, required=True, help="positive completion token limit per prompt")
    p.add_argument("--timeout", type=float, metavar="SECONDS", help="positive seconds per request; required with --endpoint")
    p.add_argument("--retries", type=int, help="nonnegative retry count after first attempt for transient failures "
                   "and malformed responses; required with --endpoint")
    p.add_argument("--concurrency", type=int, help="positive parallel request count; required with --endpoint")
    p.add_argument("--api-key", metavar="ENVVAR", help="endpoint only; environment variable holding the key")
    p.add_argument("--force", action="store_true", help="replace existing output, including the prompts input")
    p.add_argument("--no-staging", action="store_true", help="write directly; failure can discard the old output")
    p.set_defaults(func=_cmd_replay_build)

    return parser


# Discover check's method without mistaking an option value (even "sft") for it.
# The selector knows arities only; the final method parser owns type validation.
def _check_method(argv):
    if not argv or argv in (["--help"], ["-h"]):
        return None
    if argv[0] in METHODS:
        return argv[0]
    selector = argparse.ArgumentParser(prog="trlx check", add_help=False)
    _run_options(selector, training=False)
    selector.add_argument("--help", "-h", action="store_true")
    seen = set(selector._option_string_actions)
    for method in METHODS:
        fields = argparse.ArgumentParser(add_help=False)
        add_training_options(fields, method)
        for action in fields._actions:
            names = [name for name in action.option_strings if name not in seen]
            if not names:
                continue
            seen.update(names)
            kwargs = {"default": argparse.SUPPRESS}
            if action.nargs == 0:
                kwargs["action"] = "store_true"
            else:
                kwargs["nargs"] = action.nargs
            selector.add_argument(*names, **kwargs)
    selector.add_argument("method", choices=METHODS, nargs="?")
    return selector.parse_known_args(argv)[0].method


# Determine the method before building its dynamic options; help exits at parsing.
def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    method = argv[0] if argv and argv[0] in METHODS else None
    if argv and argv[0] == "check":
        method = _check_method(argv[1:])
    return build_parser(method).parse_args(argv)


# Progress stores startup display failures; the training supervisor records them
# once log.txt exists and preserves ownership of the job despite a broken terminal.
def _defer_training_display_error(error):
    pass


# Only execution loads .env or dispatches work; help requires neither.
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Detailed help may inspect library metadata, but help never starts execution feedback.
    if "--help" in argv or "-h" in argv:
        parse_args(argv)
        return 0
    commands = METHODS + ["init", "show", "set", "check", "verify", "merge", "replay-build"]
    command = argv[0] if argv and argv[0] in commands else "command"
    label = f"trlx {command}"
    # Identify internal worker output even during library imports. This only labels
    # feedback; parse_args still owns argument validation and the actual rank value.
    worker_rank = None
    for index, token in enumerate(argv):
        if token == "--_rank" and index + 1 < len(argv):
            worker_rank = argv[index + 1]
        elif token.startswith("--_rank="):
            worker_rank = token.partition("=")[2]
    if worker_rank is not None and worker_rank.isdecimal():
        label += f" rank {worker_rank}"
    from trlx import cancellation, feedback
    from dataset import failures

    connection = feedback.connect()
    events = connection if connection is not None else (
        feedback.Startup() if command in METHODS and worker_rank is None else None)
    try:
        on_error = _defer_training_display_error if command in METHODS and worker_rank is None else None
        # A worker retains SIGINT through imports, trainer preparation, and teardown.
        # Only coordinated worker boundaries turn the request into an exception.
        with cancellation.worker_signals(command in METHODS and worker_rank is not None), Progress(
            label, on_error=on_error, events=events,
        ) as progress:
            if command in METHODS and worker_rank is not None and connection is not None:
                # Popen returning does not prove Python has installed our handler.
                connection({"kind": "cancellation_ready", "message": "worker cancellation handler ready"})
            with stage(progress, "loading command options"):
                args = parse_args(argv)
            # The command line as given, for a command that prints a variant of itself (SPEC 2.12 resume).
            args.argv = argv
            rank = getattr(args, "_rank", None)
            progress.command = f"trlx {args.command}" + (f" rank {rank}" if rank is not None else "")
            if rank is not None:
                # Worker stderr is the authoritative log, so its write failures are fatal.
                progress.on_error = None
            args.progress = progress
            if connection is not None:
                feedback.configure_logging(connection)
            # Secrets are loaded before dispatch, without including their values in feedback.
            with stage(progress, "loading credentials"):
                try:
                    load_env()
                except DatasetError as e:
                    raise TrlxError(str(e))
            with stage(progress, f"running {args.command}"):
                result = args.func(args)
            progress.finish("completed" if result == 0 else "failed")
            return result
    except KeyboardInterrupt:
        # Worker cleanup and the progress context have already unwound. Preserve
        # conventional shell cancellation status without a misleading traceback.
        return 130
    except Exception as error:
        import os

        context = {"command": label}
        if connection is not None:
            context.update(rank=worker_rank)
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            if visible:
                context["cuda_device_mapping"] = {f"local cuda:{index}": device
                                                  for index, device in enumerate(visible.split(","))}
        report = failures.capture(error, context=context)
        if connection is not None:
            # Refresh after teardown: notes from cleanup belong to the original report.
            try:
                connection({"kind": "failure_report", "message": failures.render(report, detailed=True), "report": report})
            except Exception as reporting_error:
                error.add_note(f"cannot deliver failure report: {reporting_error}")
                _show_failure(f"{label}: {failures.render(failures.capture(error), include_traceback=True)}", report)
        else:
            # Unexpected startup/standalone failures have no run log to hold their traceback.
            include_traceback = not report["expected"] and not report["context"].get("log")
            _show_failure(f"{label}: {failures.render(report, include_traceback=include_traceback)}", report)
        return getattr(error, "exit_code", 1)
    finally:
        if connection is not None:
            connection.close()


# The final failure report is presentation: a terminal lost at exit must not replace
# the failure's exit status. The notice goes to the run log when the report names one
# (the supervisor already recorded the full report there), and the broken stream is
# disabled so the interpreter's shutdown flush cannot fail on it (status 120).
def _show_failure(text, report):
    if sys.stderr is None:
        return
    try:
        print(text, file=sys.stderr, flush=True)
    except Exception as display_error:
        log = report["context"].get("log")
        if log:
            notice = (f"display stopped: {type(display_error).__name__}: {display_error}; "
                      f"final failure report not shown; see {log}\n")
            try:
                with open(log, "ab") as log_file:
                    log_file.write(notice.encode("utf-8"))
            except OSError:
                pass  # Terminal and log are both unavailable; the exit status is the remaining signal.
        sys.stderr = None


# launch.py starts workers as `python -m trlx.cli`, so they run under the same
# interpreter whether or not the project is installed.
if __name__ == "__main__":
    sys.exit(main())
