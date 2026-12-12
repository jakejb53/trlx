"""argparse tree and dispatch for the dataset executable.

Every handler reads inputs through dataset.io, calls one module function,
and writes through dataset.io. Failures share structured context; unexpected
exceptions also print their traceback because this CLI has no persistent log.

This package imports nothing from trl or trlx; tests/test_imports.py enforces it.
"""

import argparse
import json
import os
import sys

from dataset import chat, clean, context_builder, continuations, convert, cpt, cut, env, eval_build, fields, heal, judge, pairs, responses, rows, stats
from dataset.cli_parser import ArgumentParser
from dataset.endpoint import Endpoint
from dataset.failures import capture, render
from dataset.io import DatasetError, read_rows, validate_rows_output, validate_rows_outputs, write_many_rows, write_rows
from dataset.progress import Progress, stage
from dataset.prompts import load as load_prompt

# Shared dataset endpoint defaults are an explicit exception recorded in PLAN.md.
# Endpoint itself still receives resolved values; trlx callers are unaffected.
ENDPOINT_CONCURRENCY = 4
ENDPOINT_TIMEOUT = 120
ENDPOINT_RETRIES = 2


# File format follows --out's extension; --to additionally reshapes rows.
def _cmd_convert(args):
    data = read_rows(args.input, progress=args.progress)
    if args.to:
        data = convert.convert(data, args.to, progress=args.progress)
    write_rows(args.out, data, [args.input], force=args.force, no_staging=args.no_staging, progress=args.progress)
    return 0


# Seeded reorder.
def _cmd_shuffle(args):
    data = read_rows(args.input, progress=args.progress)
    write_rows(args.out, rows.shuffle(data, args.seed, args.key, progress=args.progress), [args.input],
               force=args.force, no_staging=args.no_staging, progress=args.progress)
    return 0


# Validate both destinations before reading inputs; prepare both before publication.
def _cmd_split(args):
    first_path = validate_rows_output(args.out, force=args.force)
    rest_path = validate_rows_output(args.rest, force=args.force)
    if first_path == rest_path:
        raise DatasetError("--out and --rest name the same destination; choose two distinct output paths")
    data = read_rows(args.input, progress=args.progress)
    first, rest = rows.split(data, args.n, args.fraction, args.key, progress=args.progress)
    write_many_rows([(args.out, first), (args.rest, rest)], [args.input],
                    force=args.force, no_staging=args.no_staging, progress=args.progress)
    print(f"{len(first)} rows to {args.out}, {len(rest)} rows to {args.rest}")
    return 0


# Several inputs, one fraction each, positionally matched.
def _cmd_mix(args):
    try:
        fractions = [float(f) for f in args.fractions.split(",")]
    except ValueError:
        raise DatasetError(f"--fractions must be comma-separated numbers in 0..1, got '{args.fractions}'; "
                           "use one fraction per input, e.g. --fractions 1,0.2 for two input files")
    if len(fractions) != len(args.input):
        raise DatasetError(f"--fractions has {len(fractions)} values for {len(args.input)} inputs; "
                           "supply exactly one fraction per input file, in input order; fractions need not sum to 1")
    sources = [(read_rows(p, progress=args.progress), f) for p, f in zip(args.input, fractions)]
    write_rows(args.out, rows.mix(sources, args.seed, progress=args.progress), args.input,
               force=args.force, no_staging=args.no_staging, progress=args.progress)
    return 0


# Splits NAME=VALUE flags here; fields.apply owns the per-row semantics.
def _cmd_fields(args):
    adds = [fields.split_assignment(a, "--add") for a in args.add]
    renames = [fields.split_assignment(a, "--rename") for a in args.rename]
    swaps = [fields.split_assignment(a, "--swap") for a in args.swap]
    data = read_rows(args.input, progress=args.progress)
    data = fields.apply(data, adds, args.remove, renames, swaps, progress=args.progress)
    write_rows(args.out, data, [args.input], force=args.force, no_staging=args.no_staging, progress=args.progress)
    return 0


# Parses COLUMN=N limits here; rows.filter_rows applies them with --where.
def _cmd_filter(args):
    max_lengths = []
    for arg in args.max_length:
        column, limit = fields.split_assignment(arg, "--max-length")
        try:
            max_lengths.append((column, int(limit)))
        except ValueError:
            raise DatasetError(f"--max-length expects COLUMN=INT, got '{arg}'; "
                               "use e.g. --max-length text=8000 (characters) or --max-length messages=10 (items)")
    if (args.exclude is None) != (args.key is None):
        raise DatasetError("--exclude and --key go together: --exclude names the file whose rows are removed, "
                           "and --key the column that identifies a row in both files")
    data = read_rows(args.input, progress=args.progress)
    exclude = None
    if args.exclude is not None:
        exclude = rows.key_values(read_rows(args.exclude, progress=args.progress), args.key, args.exclude)
    kept = rows.filter_rows(data, args.where, max_lengths, key=args.key, exclude=exclude, progress=args.progress)
    write_rows(args.out, kept, [args.input], force=args.force, no_staging=args.no_staging, progress=args.progress)
    print(f"kept {len(kept)} of {len(data)} rows")
    return 0


# Random with --seed or first N with --head; rows.sample enforces exactly one.
def _cmd_sample(args):
    data = read_rows(args.input, progress=args.progress)
    write_rows(args.out, rows.sample(data, args.n, args.seed, args.head, progress=args.progress), [args.input],
               force=args.force, no_staging=args.no_staging, progress=args.progress)
    return 0


# Input is a plain text file, not a dataset, so it bypasses read_rows.
def _cmd_cpt(args):
    # The tokenizer loads before the source is read so a bad --tokenizer fails first.
    count = cpt.tokenizer_count(args.tokenizer) if args.tokenizer is not None else cpt.estimate_tokens
    data = cpt.cpt_rows(args.input, args.max_tokens, count=count, progress=args.progress)
    write_rows(args.out, data, [args.input], force=args.force, no_staging=args.no_staging, progress=args.progress)
    print(f"{len(data)} chunks")
    return 0


# Input is a plain text file, as for cpt. The unused end of the source goes to
# stderr so stdout stays a clean summary.
def _cmd_continuations(args):
    data, unused = continuations.continuation_rows(args.input, args.prompt_tokens, args.completion_tokens,
                                                   progress=args.progress)
    write_rows(args.out, data, [args.input], force=args.force, no_staging=args.no_staging, progress=args.progress)
    if unused:
        print(f"the final {unused} characters of {args.input} made no row", file=sys.stderr)
    print(f"{len(data)} rows")
    return 0


# Applies the named cleanup repairs to one text column. The counts go to stderr
# so stdout stays a clean summary.
def _cmd_clean(args):
    data = read_rows(args.input, progress=args.progress)
    data, totals = clean.clean_rows(data, args.column, args.rule, progress=args.progress)
    write_rows(args.out, data, [args.input], force=args.force, no_staging=args.no_staging, progress=args.progress)
    for rule, (changed, changes) in totals.items():
        print(f"{rule}: {changed} rows, {changes} changes", file=sys.stderr)
    print(f"{len(data)} rows")
    return 0


# Cuts one text column by the rule trlx kto applies to sampled completions. The
# counts go to stderr so stdout stays a clean summary.
def _cmd_cut(args):
    data = read_rows(args.input, progress=args.progress)
    data, kinds = cut.cut_rows(data, args.column, args.max_tokens, progress=args.progress)
    write_rows(args.out, data, [args.input], force=args.force, no_staging=args.no_staging, progress=args.progress)
    print(f"unchanged {kinds['whole']}, cut at a sentence end {kinds['sentence']}, "
          f"cut at a word boundary {kinds['word']}", file=sys.stderr)
    print(f"{len(data)} rows")
    return 0


# One input: distillation split. Two inputs: chosen then rejected alignment.
# Unmatched rows go to stderr so stdout stays a clean summary.
def _cmd_pairs(args):
    if len(args.input) == 1:
        data = read_rows(args.input[0], progress=args.progress)
        write_rows(args.out, pairs.single(data, progress=args.progress), args.input,
                   force=args.force, no_staging=args.no_staging, progress=args.progress)
        return 0
    if len(args.input) != 2:
        raise DatasetError("dataset pairs takes one or two input files; use one messages dataset for "
                           "prompt/completion rows, or two files in chosen-then-rejected order for preference pairs")
    chosen = read_rows(args.input[0], progress=args.progress)
    rejected = read_rows(args.input[1], progress=args.progress)
    paired, unmatched = pairs.align(chosen, rejected, progress=args.progress)
    for u in unmatched:
        print(f"unmatched: {u}", file=sys.stderr)
    if unmatched and args.strict:
        raise DatasetError(f"{len(unmatched)} unmatched rows with --strict; no output was written. "
                           "Align the user-turn contents in both inputs, or remove --strict to omit unmatched rows")
    write_rows(args.out, paired, args.input, force=args.force, no_staging=args.no_staging, progress=args.progress)
    print(f"{len(paired)} pairs, {len(unmatched)} unmatched")
    return 0


# Always writes the output; exit 1 when any unit was left unrepaired.
def _cmd_heal(args):
    repairs, errors = heal.heal_file(args.input, args.out, force=args.force,
                                   no_staging=args.no_staging, progress=args.progress)
    for r in repairs:
        print(f"repaired {r}")
    for e in errors:
        print(f"error {e}", file=sys.stderr)
    print(f"{len(repairs)} repairs, {len(errors)} errors")
    return 1 if errors else 0


# Resolves the answers pass to its own endpoint or a copy of the questions
# pass. Exactly one of the two answers flags is an error, never a partial copy.
def _cmd_chat(args):
    if not 0 <= args.eval_n < args.n:
        raise DatasetError(f"--n {args.n} must be a positive question count per source chunk, "
                           f"and --eval-n {args.eval_n} must satisfy 0 <= --eval-n < --n. "
                           "Use --eval-n 0 without --eval-out for training output only, "
                           "or reserve fewer questions than --n for evaluation.")
    if bool(args.eval_n) != bool(args.eval_out):
        raise DatasetError("positive --eval-n and --eval-out must be supplied together; "
                           "to reserve evaluation rows, set --eval-n below --n and --eval-out eval.jsonl; "
                           "for training output only, omit --eval-out and use --eval-n 0")
    # Check both paths, including aliases, before spending any endpoint requests.
    validate_rows_outputs([args.out, args.eval_out] if args.eval_out else [args.out], args.force)
    if (args.answers_endpoint is None) != (args.answers_model is None):
        raise DatasetError("answers pass needs both --answers-endpoint and --answers-model; "
                           "supply the missing flag, or omit both to reuse --questions-endpoint and --questions-model")
    api_key = None
    if args.api_key:
        api_key = os.environ.get(args.api_key)
        if not api_key:
            raise DatasetError("--api-key names an environment variable, not the key itself; "
                               "the selected variable is unset or empty. Export the key in that variable "
                               "and pass its name, or omit --api-key if authentication is not required")
    # A bad Context must fail here: pass 2 would otherwise find it after pass 1 is paid for.
    context = []
    if args.context_file is not None:
        from dataset import authoring

        context = authoring.read_context_file(args.context_file)
    q_url, q_model = args.questions_endpoint, args.questions_model
    a_url = args.answers_endpoint if args.answers_endpoint else q_url
    a_model = args.answers_model if args.answers_model else q_model
    q_ep = Endpoint(q_url, q_model, api_key, args.timeout, args.retries)
    a_ep = Endpoint(a_url, a_model, api_key, args.timeout, args.retries)
    # Endpoint owns credential-safe URL display as well as request construction.
    print(f"questions: {q_model} at {q_ep.display_url}")
    print(f"answers:   {a_model} at {a_ep.display_url}")
    try:
        with stage(args.progress, f"reading {args.input}"), open(args.input, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        raise DatasetError(f"{args.input}: cannot read: {e.strerror or e}; check the path and permissions")
    except UnicodeError:
        raise DatasetError(f"{args.input}: input is not valid UTF-8; convert the text to UTF-8")
    data, evaluation, skipped = chat.build(
        text, args.max_tokens, args.n, q_ep, a_ep,
        load_prompt(args.questions_prompt, required=("n", "chunk"), allowed=("n", "chunk")),
        load_prompt(args.answers_prompt, required=("chunk", "question"), allowed=("chunk", "question")),
        args.concurrency, args.strip_reasoning_tags, exclude_reasoning=args.exclude_reasoning,
        eval_n=args.eval_n, context=context, progress=args.progress,
    )
    for s in skipped:
        print(f"skipped {s}", file=sys.stderr)
    if args.eval_out:
        write_many_rows([(args.out, data), (args.eval_out, evaluation)], [args.input],
                        force=args.force, no_staging=args.no_staging, progress=args.progress)
        print(f"{len(data)} training rows to {args.out}, {len(evaluation)} evaluation rows to {args.eval_out}, "
              f"{len(skipped)} skipped")
    else:
        write_rows(args.out, data, [args.input], force=args.force, no_staging=args.no_staging, progress=args.progress)
        print(f"{len(data)} rows, {len(skipped)} skipped")
    return 0


# All generation and validation finish before publication, even with --no-staging.
def _cmd_eval_build(args):
    if not args.model.strip():
        raise DatasetError("--model must name the model served by the endpoint")
    api_key = None
    if args.api_key:
        api_key = os.environ.get(args.api_key)
        if not api_key:
            raise DatasetError("--api-key names an environment variable, not the key itself; "
                               "the selected variable is unset or empty. Export the key in that variable "
                               "and pass its name, or omit --api-key if authentication is not required")
    endpoint = Endpoint(args.endpoint, args.model, api_key, args.timeout, args.retries)
    summary_prompt = load_prompt(args.summary_prompt, allowed=None)
    data = eval_build.build(
        read_rows(args.input, progress=args.progress), endpoint, args.max_tokens,
        args.concurrency, args.strip_reasoning_tags, summary_prompt=summary_prompt, progress=args.progress,
    )
    write_rows(args.out, data, [args.input], force=args.force,
               no_staging=args.no_staging, progress=args.progress)
    print(f"{len(data)} summaries written to {args.out}", file=sys.stderr)
    return 0


# A batch in which every request was dropped has no result (SPEC 3): the run is an
# error and publishes nothing, so an unreachable endpoint cannot end as a completed
# run with an empty output. The partial file holds no row in that state and is removed.
def _require_result(data, partial, cause, endpoint):
    if data:
        return
    os.remove(partial)
    raise DatasetError(f"no output: {cause}, after {endpoint.retries + 1} attempts each at {endpoint.display_url}; "
                       "the notices above give each request's last error. Check the endpoint, the token limit, "
                       "and the --timeout and --retries settings")


# Every row is judged before publication, even with --no-staging. The output path
# is checked first, so a refused replacement costs no endpoint requests.
def _cmd_judge(args):
    # The new columns are named after --name and are used in filter expressions.
    if not args.name.isidentifier():
        raise DatasetError(f"--name {args.name!r} must be a column-name prefix of letters, digits, and "
                           "underscores that does not start with a digit, for example strict")
    validate_rows_outputs([args.out], args.force)
    api_key = None
    if args.api_key:
        api_key = os.environ.get(args.api_key)
        if not api_key:
            raise DatasetError("--api-key names an environment variable, not the key itself; "
                               "the selected variable is unset or empty. Export the key in that variable "
                               "and pass its name, or omit --api-key if authentication is not required")
    # The output keeps every reply, so the client keeps no per-response files.
    endpoint = Endpoint(args.endpoint, args.model, api_key, args.timeout, args.retries, save_responses=False)
    prompt = load_prompt(args.prompt, required=("text",), allowed=("text",))
    source = read_rows(args.input, progress=args.progress)
    # Completed rows go to this file at once, unstaged and always JSONL, so the verdicts
    # can be followed while the run lasts and survive a run that is stopped. It is
    # removed only after the complete output is published.
    partial = f"{args.out}.partial.jsonl"
    if os.path.lexists(partial) and not args.force:
        raise DatasetError(f"{partial}: exists, from a judge run that did not finish; it holds that run's "
                           "verdicts. Remove or rename it, or pass --force to replace it")
    try:
        rows_file = open(partial, "w", encoding="utf-8")
    except OSError as error:
        raise DatasetError(f"{partial}: cannot create the file for completed rows: {error.strerror or error}") from error
    with rows_file:
        print(f"completed rows are appended to {partial}", file=sys.stderr)

        def keep(row):
            try:
                rows_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_file.flush()
            except OSError as error:
                raise DatasetError(f"{partial}: cannot write a completed row: {error.strerror or error}") from error

        data, dropped = judge.judge(
            source, endpoint, prompt, column=args.column, name=args.name, votes=args.n,
            max_tokens=args.max_tokens, concurrency=args.concurrency, progress=args.progress, on_row=keep,
        )
    _require_result(data, partial, f"all {dropped} rows were left out after dropped requests", endpoint)
    write_rows(args.out, data, [args.input], force=args.force,
               no_staging=args.no_staging, progress=args.progress)
    os.remove(partial)
    counts = {answer: sum(row[args.name] == answer for row in data) for answer in ("Yes", "No", "Split")}
    print(f"{len(data)} rows judged {args.n} times each and written to {args.out}: {counts['Yes']} all Yes, "
          f"{counts['No']} all No, {counts['Split']} split; {dropped} left out after dropped requests",
          file=sys.stderr)
    return 0


# Every reply is collected before publication, even with --no-staging. The output
# path, the endpoint settings, and every prompt are checked before the partial
# file is created, so a refused run leaves no file and costs no request.
def _cmd_responses(args):
    validate_rows_outputs([args.out], args.force)
    api_key = None
    if args.api_key:
        api_key = os.environ.get(args.api_key)
        if not api_key:
            raise DatasetError("--api-key names an environment variable, not the key itself; "
                               "the selected variable is unset or empty. Export the key in that variable "
                               "and pass its name, or omit --api-key if authentication is not required")
    # No model name is sent: the endpoint answers with the model it serves.
    # The partial file keeps every reply, so the client keeps no per-response files.
    endpoint = Endpoint(args.endpoint, None, api_key, args.timeout, args.retries, save_responses=False)
    # The batch checks this itself, but only after the partial file exists.
    endpoint._check_concurrency(args.concurrency)
    # A bad Context must fail here, before the partial file exists and before any request.
    context = []
    if args.context_file is not None:
        from dataset import authoring

        context = authoring.read_context_file(args.context_file)
    prompts = responses.requests(read_rows(args.input, progress=args.progress), args.n, args.max_tokens,
                                 progress=args.progress)
    # Replies go to this file at once, unstaged and always JSONL, in completion order,
    # so they survive a run that is stopped or fails. It is removed only after the
    # complete output is published.
    partial = f"{args.out}.partial.jsonl"
    if os.path.lexists(partial) and not args.force:
        raise DatasetError(f"{partial}: exists, from a responses run that did not finish; it holds that run's "
                           "replies. Remove or rename it, or pass --force to replace it")
    try:
        rows_file = open(partial, "w", encoding="utf-8")
    except OSError as error:
        raise DatasetError(f"{partial}: cannot create the file for received replies: {error.strerror or error}") from error
    with rows_file:
        print(f"received replies are appended to {partial}", file=sys.stderr)

        # Appends one received reply to the partial file at once; the client calls it serially.
        def keep(row):
            try:
                rows_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_file.flush()
            except OSError as error:
                raise DatasetError(f"{partial}: cannot write a received reply: {error.strerror or error}") from error

        data, dropped = responses.collect(prompts, endpoint, max_tokens=args.max_tokens,
                                          concurrency=args.concurrency, context=context,
                                          progress=args.progress, on_row=keep)
    _require_result(data, partial, f"all {dropped} requests were dropped", endpoint)
    write_rows(args.out, data, [args.input], force=args.force,
               no_staging=args.no_staging, progress=args.progress)
    os.remove(partial)
    print(f"{len(data)} responses to {len(prompts) // args.n} prompts written to {args.out}; "
          f"{dropped} requests left out after their retries", file=sys.stderr)
    return 0


# Report only; no output file.
def _cmd_stats(args):
    columns =args.columns.split(",") if args.columns else None
    stats.run(read_rows(args.input, progress=args.progress), columns, args.model, progress=args.progress)
    return 0


# Write one machine result without leaking Context content through routine summaries.
def _context_result(value):
    import json

    print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


# Read exact message/result content from an explicit value, file, or stdin.
def _context_content(args):
    if args.text is not None:
        return args.text
    source = args.content_file
    if source is None or source == "-":
        try:
            return sys.stdin.read()
        except UnicodeError:
            raise DatasetError("stdin: Context content must be valid UTF-8 text") from None
    try:
        with open(source, encoding="utf-8") as stream:
            return stream.read()
    except (OSError, UnicodeError) as error:
        raise DatasetError(f"{source}: cannot read Context content as UTF-8 text: {error}") from None


# Create one new durable Context array without replacement semantics.
def _cmd_context_create(args):
    return _context_result(context_builder.create_context(args.path, progress=args.progress))


# Insert either a simple role/content message or one exact raw provider message.
def _cmd_context_add(args):
    if args.message_file is not None:
        if args.text is not None or args.content_file is not None:
            raise DatasetError("--message-file cannot be combined with --text or --content-file")
        message = context_builder.read_message_file(args.message_file)
    else:
        if not args.role:
            raise DatasetError("--role: expected a nonempty role")
        message = {"role": args.role, "content": _context_content(args)}
    return _context_result(context_builder.add_message(
        args.path, message, at=args.at, progress=args.progress))


# Parse the convenient flat-string form without inventing types or nested syntax.
def _context_arguments(args):
    if args.arguments_file is not None:
        return context_builder.read_arguments_file(args.arguments_file)
    result = {}
    for assignment in args.arg:
        key, separator, value = assignment.partition("=")
        if not separator or not key:
            raise DatasetError(f"--arg expects nonempty KEY=VALUE, got {assignment!r}")
        if key in result:
            raise DatasetError(f"--arg repeats key {key!r}; supply each tool argument once")
        result[key] = value
    return result


# Insert a fabricated function call and the supplied result as one atomic edit.
def _cmd_context_tool(args):
    return _context_result(context_builder.add_tool_exchange(
        args.path, args.name, _context_arguments(args), _context_content(args),
        call_id=args.call_id, at=args.at, progress=args.progress))


# Replace one complete message or only its content while preserving other fields.
def _cmd_context_replace(args):
    if args.message_file is not None:
        if args.text is not None or args.content_file is not None:
            raise DatasetError("--message-file cannot be combined with --text or --content-file")
        result = context_builder.replace_message(
            args.path, args.index, message=context_builder.read_message_file(args.message_file),
            progress=args.progress)
    else:
        result = context_builder.replace_message(
            args.path, args.index, content=_context_content(args), progress=args.progress)
    return _context_result(result)


# Remove one explicit contiguous range.
def _cmd_context_remove(args):
    return _context_result(context_builder.remove_messages(
        args.path, args.index, args.count, progress=args.progress))


# Move one explicit contiguous range using post-removal destination coordinates.
def _cmd_context_move(args):
    return _context_result(context_builder.move_messages(
        args.path, args.source, args.destination, args.count, progress=args.progress))


# Keep the default outline content-free while offering an exact JSON form for agents.
def _cmd_context_outline(args):
    rows = context_builder.outline_context(args.path, args.preview)
    if args.json:
        return _context_result(rows)
    columns = ["index", "role", "content", "tool calls", "tool result"]
    if args.preview is not None:
        columns.append("preview")
    print("\t".join(columns))
    for row in rows:
        content = (f"{row['content_characters']} chars" if row["content_type"] == "string"
                   else row["content_type"])
        calls = ",".join(f"{call['id']}:{call['name']}" for call in row["tool_calls"])
        values = [str(row["index"]), str(row["role"]), content, calls,
                  str(row["tool_call_id"] or "")]
        if args.preview is not None:
            values.append(row.get("preview", ""))
        print("\t".join(values))
    return 0


# Print only the requested exact message region for focused inspection.
def _cmd_context_show(args):
    import json

    value = context_builder.show_messages(args.path, args.index, args.count)
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


# Validate without rewriting the Context and return only compact counts.
def _cmd_context_validate(args):
    messages = context_builder.read_context(args.path)
    return _context_result(context_builder.validate_context(messages, str(args.path)))


# Read one stateless request; the browser alone accepts inline Context and literal credentials.
def _cmd_generate(args):
    import json
    from dataset import authoring

    value = authoring.read_json(sys.stdin, "stdin")
    if isinstance(value, dict) and "context" in value:
        raise DatasetError("stdin: context is supplied only through optional --context-file PATH")
    body = authoring.validate(authoring.Generation, value)
    if args.context_file is not None:
        body.context = authoring.read_context_file(args.context_file)
    # Resolve only after type validation; neither request values nor secrets enter diagnostics.
    if body.api_key:
        if "=" in body.api_key or "\0" in body.api_key:
            raise DatasetError("api_key must name an environment variable, not contain a credential")
        credential = os.environ.get(body.api_key)
        if not credential:
            raise DatasetError("api_key environment variable is unset or empty; set it or omit api_key")
        body.api_key = credential
    result = authoring.generate(body, progress=args.progress)
    print(json.dumps(result, ensure_ascii=True, allow_nan=False), flush=True)
    return 0


# Explicit saves append selected rows; no CLI-owned pending collection or output replacement exists.
def _cmd_save(args):
    import json
    from dataset import authoring

    body = authoring.validate(authoring.Save, authoring.read_json(sys.stdin, "stdin"))
    result = authoring.save(body, progress=args.progress)
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0


# Import web dependencies only when starting the UI, never for other commands or help.
def _cmd_ui(args):
    from dataset.ui import run

    return run(args.host, args.port)


# Builds the full parser. Kept separate from main so tests can inspect the tree
# without invoking anything. Subcommands inherit the parser class, so an
# argument error anywhere shows that command's full help.
def build_parser():
    parser = ArgumentParser(
        prog="dataset",
        description=(
            "Prepare, inspect, and generate training data for trlx without writing Python.\n"
            "Every command reads one or more files and writes a new file; nothing is edited\n"
            "in place, and no training config or GPU is needed.\n\n"
            "Typical flow: cpt or chat create rows from source text; convert, fields, and\n"
            "filter shape them to what a trainer expects; split or eval-build produce\n"
            "evaluation data; stats checks lengths before training. ui, generate, save,\n"
            "and context support authoring examples by hand or by an agent.\n\n"
            "Files: .jsonl (one object per line), .json (array of objects),\n"
            ".csv (header row; cells read as strings), or .parquet.\n"
            "cpt/chat read plain text; heal accepts JSON/JSONL only.\n"
            "Replacing an existing output or input requires --force.\n"
            "Replacement acts on symlinks themselves; heal repairs their targets.\n"
            "Progress goes to stderr, with waiting notices after 10 seconds without feedback."
        ),
        epilog=(
            "Start here:\n"
            "  dataset stats data.jsonl\n"
            "  dataset convert data.json --out data.jsonl\n"
            "  dataset shuffle data.jsonl --seed 42 --out shuffled.jsonl\n\n"
            "Run dataset COMMAND --help for inputs, options, and examples.\n"
            "Help never reads datasets, loads models, or contacts endpoints."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", title="commands", metavar="COMMAND", required=True)

    # Keep format and overwrite rules beside each command so subcommand help
    # is useful on its own. Handler dispatch and argument semantics stay shared.
    def add(name, help_text, func, description, examples, inputs=1, out=True, input_help=None):
        p = sub.add_parser(
            name, help=help_text, description=description,
            epilog="Examples:\n" + examples,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        input_help = input_help or "dataset file: .jsonl, .json, .csv, or .parquet"
        if inputs == 1:
            p.add_argument("input", help=input_help)
        else:
            p.add_argument("input", nargs="+", help=input_help)
        p.add_argument("--force", action="store_true", help=(
            "authorize replacing existing outputs, including inputs; no additional confirmation"
            if out else "accepted for consistency; stats has no destructive output operation"
        ))
        if out:
            p.add_argument("--out", required=True, metavar="FILE", help=(
                "output file: .jsonl, .json, .csv, or .parquet; existing paths require --force"
                if name != "heal" else
                "same extension as input; existing paths require --force; symlink targets are repaired"
            ))
            p.add_argument("--no-staging", action="store_true", help=(
                "write directly without preparing a temporary output; failure may leave partial output; "
                "does not imply --force"
            ))
        p.set_defaults(func=func)
        return p

    p = add("convert", "change file format, or reshape messages/prompt-completion", _cmd_convert,
            "Change a dataset's file format, or its row shape between messages and prompt/completion.\n\n"
            "Format follows the output extension; rows are otherwise untouched. --to reshapes\n"
            "between the two conversational layouts trainers accept: messages (one list of\n"
            "{role, content} turns ending with the assistant) and prompt + completion (the final\n"
            "assistant turn split off). Use it to move SFT data into the shape a prompt-based\n"
            "trainer wants, or to pack a large CSV into Parquet.\n\n"
            "messages must end with an assistant turn. prompt and completion must both be\n"
            "strings or both be message lists. Other columns are preserved. CSV output cannot\n"
            "contain lists or objects.",
            "  dataset convert data.json --out data.jsonl\n"
            "  dataset convert chat.jsonl --to prompt-completion --out prompts.jsonl\n"
            "  dataset convert prompts.jsonl --to messages --out chat.parquet")
    p.add_argument("--to", choices=convert.TARGETS,
                   help="target row shape; default: preserve columns; source must be the opposite shape")

    p = add("shuffle", "reorder rows randomly with a fixed seed", _cmd_shuffle,
            "Reorder rows randomly with a fixed seed, so the order is reproducible.\n\n"
            "Shuffle before split when a file is ordered by source or topic, so both sides get\n"
            "the same mix, and after mix so training does not see one source then the next.\n"
            "--key shuffles groups of rows with equal values in a column: a group's rows stay\n"
            "adjacent and in input order. Columns are unchanged.",
            "  dataset shuffle data.jsonl --seed 42 --out shuffled.jsonl\n"
            "  dataset shuffle data.jsonl --seed 42 --key prompt --out shuffled.jsonl")
    p.add_argument("--seed", type=int, required=True, help="integer random seed; same input and seed reproduce order")
    p.add_argument("--key", metavar="COLUMN",
                   help="exact-match scalar column; rows with equal values stay adjacent, in input order")

    p = add("split", "divide rows into two files, e.g. training and evaluation", _cmd_split,
            "Divide one dataset into two files: a first part and the remainder, for example\n"
            "training and evaluation sets.\n\n"
            "Give exactly one of --n or --fraction. Rows are taken in input order, so shuffle\n"
            "first for a random split; the remainder goes to --rest. --key keeps rows with equal\n"
            "values in a column together on one side, which stops near-duplicates (same source\n"
            "document, same question) leaking into evaluation; groups land in first-occurrence\n"
            "order and the first output may exceed the requested count.\n\n"
            "trlx holds out a fraction automatically (eval_fraction), so split is for when you\n"
            "want the evaluation file on disk, reused across runs, or grouped by key.",
            "  dataset split data.jsonl --fraction 0.9 --out train.jsonl --rest eval.jsonl\n"
            "  dataset split data.jsonl --n 100 --key source --out first.jsonl --rest rest.jsonl")
    p.add_argument("--n", type=int, metavar="ROWS", help="integer rows to --out, from 0 to input count; excludes --fraction")
    p.add_argument("--fraction", type=float, metavar="FRACTION",
                   help="share of input to --out, 0..1; count = round(rows * fraction); excludes --n")
    p.add_argument("--rest", required=True, metavar="FILE",
                   help="remainder file; format by extension; must differ from --out; existing paths require --force")
    p.add_argument("--key", metavar="COLUMN",
                   help="group by equal scalar column values; default: split individual rows")

    p = add("mix", "combine several datasets, taking a chosen share of each", _cmd_mix,
            "Combine several datasets into one, taking a chosen share of each.\n\n"
            "Fractions select a share of EACH input, not a share of the final mix: each count\n"
            "is round(source rows * fraction), and fractions need not sum to 1. Samples keep\n"
            "source order and are concatenated input by input; shuffle afterward if training\n"
            "should interleave them.\n\n"
            "Typical uses: all of a new dataset plus a slice of general data to limit\n"
            "forgetting, or balancing sources of different sizes. For SFT replay specifically,\n"
            "trlx sft --replay-dataset mixes at training time instead.",
            "  dataset mix primary.jsonl replay.jsonl --fractions 1,0.2 --seed 42 --out mixed.jsonl",
            inputs="+")
    p.add_argument("--fractions", required=True, metavar="F1,F2,...",
                   help="comma-separated numbers in 0..1; exactly one per input, in the same order")
    p.add_argument("--seed", type=int, required=True, help="integer random seed for reproducible source sampling")

    expressions = (
        "Expressions are Python: columns are names; row['column-name'] accesses\n"
        "any column. Available functions: len, str, int, float. Quote expressions\n"
        "in the shell to preserve Python strings and operators."
    )
    p = add("fields", "add, remove, rename, or swap columns", _cmd_fields,
            "Add, remove, rename, or swap columns, with per-row Python expressions for new values.\n\n"
            "Use it to make a dataset fit a trainer's column names (answer to completion), add\n"
            "the boolean label kto needs, derive a column such as a length, or swap chosen and\n"
            "rejected to invert a preference set.\n\n"
            "Operations run in this order: add, remove, rename, swap. Each flag may be\n"
            "repeated. With no operations, rows are copied unchanged. Add and rename may\n"
            "replace existing columns; missing sources are errors.\n\n" + expressions,
            "  dataset fields data.jsonl --add 'label=True' --out labeled.jsonl\n"
            "  dataset fields data.jsonl --add 'size=len(text)' --remove id --out sized.jsonl\n"
            "  dataset fields data.jsonl --rename answer=completion --out renamed.jsonl\n"
            "  dataset fields data.jsonl --swap chosen=rejected --out swapped.jsonl")
    p.add_argument("--add", action="append", default=[], metavar="NAME=EXPR",
                   help="set a column from a per-row Python expression; repeatable; default: none")
    p.add_argument("--remove", action="append", default=[], metavar="NAME",
                   help="delete an existing column; repeatable; default: none")
    p.add_argument("--rename", action="append", default=[], metavar="OLD=NEW",
                   help="rename an existing column; repeatable; default: none")
    p.add_argument("--swap", action="append", default=[], metavar="A=B",
                   help="exchange two existing column values; repeatable; default: none")

    p = add("filter", "keep only rows that pass length limits and expressions", _cmd_filter,
            "Keep only rows that pass every condition: a length limit per column or a Python\n"
            "expression.\n\n"
            "Use it to drop rows that would be cut at max_length, keep one label, or remove\n"
            "rows with empty fields. With no conditions, all rows are retained. Length limits\n"
            "count characters for strings and items for lists, not tokens; dataset stats\n"
            "shows the token distribution to pick a limit from. --exclude FILE --key COLUMN also\n"
            "drops every row whose COLUMN value occurs in FILE.\n\n" + expressions,
            "  dataset filter data.jsonl --max-length text=8000 --out short.jsonl\n"
            "  dataset filter data.jsonl --where 'label == True' --out positive.jsonl\n"
            "  dataset filter prompts.jsonl --exclude used.jsonl --key prompt --out unused.jsonl")
    p.add_argument("--where", action="append", default=[], metavar="EXPR",
                   help="keep rows where the Python expression is truthy; repeatable; default: none")
    p.add_argument("--max-length", action="append", default=[], metavar="COLUMN=N",
                   help="inclusive integer limit: string characters or list items; repeatable; default: none")
    p.add_argument("--exclude", metavar="FILE",
                   help="dataset whose rows are removed from the input, matched by --key; default: none")
    p.add_argument("--key", metavar="COLUMN",
                   help="exact-match scalar column present in both files; required with --exclude")

    p = add("sample", "take N rows: a seeded random sample or the first N", _cmd_sample,
            "Take N rows: a random sample with a seed, or the first N.\n\n"
            "Give exactly one of --seed or --head. Random sampling is without replacement and\n"
            "keeps the selected rows in input order. Use --head for a quick preview or a\n"
            "smoke-test dataset, --seed for a representative subset such as a prompt set for\n"
            "trlx replay-build or a short run to validate settings.",
            "  dataset sample data.jsonl --n 100 --seed 42 --out sample.jsonl\n"
            "  dataset sample data.jsonl --n 10 --head --out preview.jsonl")
    p.add_argument("--n", type=int, required=True, metavar="ROWS", help="integer rows to take, from 0 to input count")
    p.add_argument("--seed", type=int, help="integer random seed; required unless --head is used")
    p.add_argument("--head", action="store_true", help="take first N rows instead of sampling; excludes --seed")

    p = add("cpt", "chunk plain text into rows for continued pretraining", _cmd_cpt,
            "Chunk a plain-text file into rows for continued pretraining: trlx sft on a text column.\n\n"
            "Each row holds one chunk of at most --max-tokens. By default tokens are estimated\n"
            "from characters without loading a tokenizer; dense text can exceed the limit. With\n"
            "--tokenizer the limit is exact for that tokenizer. Paragraphs stay whole when they\n"
            "fit; oversized text is split at sentences, then characters. Pair the output with\n"
            "dataset eval-build, which writes a summary per chunk so evaluation loss measures the\n"
            "content the model trained on.",
            "  dataset cpt corpus.txt --max-tokens 2048 --out chunks.jsonl\n"
            "  dataset cpt corpus.txt --max-tokens 4096 --tokenizer MODEL --out chunks.jsonl",
            input_help="UTF-8 plain text file")
    p.add_argument("--max-tokens", type=int, required=True, metavar="TOKENS",
                   help=f"positive integer chunk limit; {cpt.ESTIMATE_LABEL} unless --tokenizer is given")
    p.add_argument("--tokenizer", metavar="MODEL",
                   help="model directory or ID whose tokenizer counts --max-tokens exactly, "
                        "including its special tokens; default: character estimate")

    p = add("continuations", "cut plain text into prompt rows with the text that follows", _cmd_continuations,
            "Cut a plain-text file into consecutive rows of prompt and completion, where the\n"
            "completion is the source text that follows the prompt.\n\n"
            "A prompt holds whole paragraphs of at most --prompt-tokens; a paragraph over the\n"
            "limit is split at a sentence end, then at the limit. The completion starts with the\n"
            "separator found after the prompt and is cut to at most --completion-tokens by the\n"
            "rule trlx kto applies to sampled completions, so both end the same way. The next\n"
            "row starts after the completion; no text is in two rows. The end of the source makes\n"
            "no row when its completion would be below 80% of the limit. Rows do not cross\n"
            "input files; boundaries between texts inside one file are not detected.",
            "  dataset continuations corpus.txt --prompt-tokens 256 --completion-tokens 512 --out human.jsonl",
            input_help="UTF-8 plain text file")
    p.add_argument("--prompt-tokens", type=int, required=True, metavar="TOKENS",
                   help=f"positive integer prompt limit; {cpt.ESTIMATE_LABEL}")
    p.add_argument("--completion-tokens", type=int, required=True, metavar="TOKENS",
                   help=f"positive integer completion limit; {cpt.ESTIMATE_LABEL}")

    p = add("clean", "apply corpus cleanup repairs to a text column", _cmd_clean,
            "Apply the named cleanup repairs to the text in one column of every row. They are the\n"
            "repairs scripts/clean_text.py makes on a corpus file, so a cleaned text and a cleaned\n"
            "corpus have the same form.\n\n"
            "Rules: " + ", ".join(clean.RULES) + ".\n"
            "They run in that order whatever the order of the flags. No row is dropped. Whitespace\n"
            "at the start and end of the text and at the start of a line is kept.",
            "  dataset clean samples.jsonl --rule quote-char --rule whitespace --out cleaned.jsonl\n"
            "  dataset clean data.jsonl --column text --rule ellipsis --out cleaned.jsonl")
    p.add_argument("--rule", action="append", default=[], metavar="NAME", choices=clean.RULES,
                   help="cleanup repair to apply; repeatable; at least one")
    p.add_argument("--column", default="completion", metavar="COLUMN",
                   help="text column to clean; default: completion")

    p = add("cut", "cut a text column to a token limit at a sentence end", _cmd_cut,
            "Cut the text in one column of every row to at most --max-tokens, by the rule trlx kto\n"
            "applies to sampled completions.\n\n"
            "The cut is the last sentence end in the final 20% before the limit that is outside an\n"
            "open quotation, else the last sentence end there, else the last word boundary. Text\n"
            "within the limit is unchanged. Every row and every other column is kept.",
            "  dataset cut samples.jsonl --max-tokens 512 --out cut.jsonl\n"
            "  dataset cut data.jsonl --column text --max-tokens 512 --out cut.jsonl")
    p.add_argument("--column", default="completion", metavar="COLUMN",
                   help="text column to cut; default: completion")
    p.add_argument("--max-tokens", type=int, required=True, metavar="TOKENS",
                   help=f"positive integer limit of the cut text; {cpt.ESTIMATE_LABEL}")

    p = add("pairs", "build dpo/reward preference pairs, or prompt/completion rows", _cmd_pairs,
            "Build preference pairs for dpo and reward, or prompt/completion rows, from messages\n"
            "datasets.\n\n"
            "Two inputs (chosen first, rejected second): conversations are matched by their\n"
            "user-turn contents, system turns ignored, and written as prompt/chosen/rejected.\n"
            "Generate both sides with the same prompts, for example trlx replay-build from two\n"
            "models or dataset chat with two answer endpoints. Unmatched rows are reported and\n"
            "dropped; --strict makes them fatal. Duplicate keys pair in order.\n\n"
            "One input: each conversation is split into prompt (everything before the last\n"
            "assistant turn) and completion. Inputs must be messages lists ending with an\n"
            "assistant turn.",
            "  dataset pairs answers.jsonl --out prompts.jsonl\n"
            "  dataset pairs chosen.jsonl rejected.jsonl --strict --out preference.jsonl",
            inputs="+")
    p.add_argument("--strict", action="store_true",
                   help="two-input mode: fail before writing if any row is unmatched; default: omit unmatched rows")

    add("heal", "repair common JSON/JSONL syntax damage, reporting every change", _cmd_heal,
        "Repair common syntax damage in JSON and JSONL files, deterministically, reporting\n"
        "every change.\n\n"
        "Handles single quotes, Python literals, unquoted keys, trailing commas, unclosed\n"
        "final brackets, concatenated objects, and a truncated final JSONL record (dropped).\n"
        "Ambiguous damage is left as it is and reported with line and column, exit status 1.\n"
        "Use it on model-generated or hand-edited files before other commands reject them,\n"
        "and review the report before trusting the result.",
        "  dataset heal damaged.jsonl --out repaired.jsonl",
        input_help=".json or .jsonl file; output must use the same extension")

    # RawDescriptionHelpFormatter keeps line breaks, so this prose is hand-wrapped.
    p = add("chat", "generate question/answer messages from text via an endpoint", _cmd_chat,
            "Turn a plain-text document into question-and-answer training data for SFT.\n\n"
            f"The text is split into chunks of up to --max-tokens ({cpt.ESTIMATE_LABEL}). For\n"
            "each chunk a model is asked for --n questions, then each question is answered by a\n"
            "model with the chunk in its prompt, so answers come from the source rather than the\n"
            "answering model's memory. Output is a messages dataset ready for trlx sft.\n\n"
            "Each pass has its own endpoint and model. Use the model you will train for the\n"
            "answers so the data is in its own voice; a different model may write the questions.\n"
            "Omit the answers flags to reuse the questions endpoint for both passes. Duplicate\n"
            "questions across chunks are dropped, first occurrence kept; empty answers are\n"
            "reported and skipped. --eval-n sends the last N questions of each chunk to --eval-out\n"
            "for held-out evaluation with the same distribution as the training rows.\n"
            "--context-file sends a JSON messages array before each answer request, as dataset\n"
            "generate does; build one with dataset context.\n\n"
            "Reasoning the endpoint returns separately is kept in a reasoning column, which\n"
            "trlx sft --include-reasoning can train on. Reasoning inline in the answer text is an\n"
            "error unless --strip-reasoning-tags removes it. Completion length is controlled by\n"
            "the server, not by this command. Templates come from ./prompts/, written by trlx init.\n\n"
            "Required: input, --out, --questions-endpoint, --questions-model, --n, --max-tokens.",
            "  # Three questions per chunk; answers from the same endpoint.\n"
            "  dataset chat notes.txt --out chat.jsonl \\\n"
            "    --questions-endpoint http://localhost:8000/v1 --questions-model my-model \\\n"
            "    --n 3 --max-tokens 2048\n"
            "  # Questions from one model, answers from the model you will train; hold out one per chunk.\n"
            "  dataset chat notes.txt --out train.jsonl --eval-n 1 --eval-out eval.jsonl \\\n"
            "    --questions-endpoint http://judge:8000/v1 --questions-model big-model \\\n"
            "    --answers-endpoint http://localhost:8000/v1 --answers-model my-model \\\n"
            "    --n 4 --max-tokens 2048\n"
            "  # Add --api-key API_KEY for authentication; pass the variable name, not its value.",
            input_help="UTF-8 plain text file")
    questions = p.add_argument_group("question generation")
    questions.add_argument("--questions-endpoint", required=True, metavar="URL",
                   help="API base URL (e.g. http://localhost:8000/v1); /chat/completions is appended")
    questions.add_argument("--questions-model", required=True, metavar="NAME",
                           help="question model name served by the API")
    questions.add_argument("--questions-prompt", metavar="FILE", default="prompts/chat-questions.prompt",
                   help="UTF-8 .prompt template requiring {n} (question count) and {chunk} (source text); "
                        "[[...]] includes its text when all enclosed placeholders have values; default: "
                        "./prompts/chat-questions.prompt relative to the working directory; missing files fail; "
                        "run trlx init to create defaults or supply a file; no built-in fallback")
    questions.add_argument("--n", type=int, required=True, metavar="QUESTIONS",
                           help="positive integer requested questions per source chunk; fewer may be returned")
    questions.add_argument("--eval-n", type=int, default=0, metavar="QUESTIONS",
                   help="reserve the last N retained questions per chunk for evaluation, after deduplication; "
                        "integer >= 0 and < --n; default: 0 (disabled); positive values require --eval-out; "
                        "short chunks reserve up to N; skipped answers reduce counts without reassignment")
    questions.add_argument("--eval-out", metavar="FILE",
                   help="evaluation output (.jsonl, .json, .csv, .parquet); requires positive --eval-n; "
                        "must differ from --out; existing output requires --force; both outputs stage by default")
    questions.add_argument("--max-tokens", type=int, required=True, metavar="TOKENS",
                           help=f"positive integer SOURCE chunk limit ({cpt.ESTIMATE_LABEL}); not a completion limit")
    answers = p.add_argument_group("answer generation")
    answers.add_argument("--answers-endpoint", metavar="URL",
                   help="answer API base URL; requires --answers-model; default: questions endpoint")
    answers.add_argument("--answers-model", metavar="NAME",
                   help="answer model name; requires --answers-endpoint; default: questions model")
    answers.add_argument("--answers-prompt", metavar="FILE", default="prompts/chat-answers.prompt",
                   help="UTF-8 .prompt template requiring {chunk} (source text) and {question} (generated question); "
                        "[[...]] includes its text when all enclosed placeholders have values; "
                        "default: ./prompts/chat-answers.prompt relative to the working directory; missing files "
                        "fail; run trlx init to create defaults or supply a file; no built-in fallback")
    answers.add_argument("--context-file", metavar="PATH",
                   help="UTF-8 JSON array of message objects, sent unchanged before the user message of every "
                        "answer request; question requests do not receive it; not written to output rows; "
                        "relative to the working directory; default: no Context")
    requests = p.add_argument_group("requests and credentials (both passes)")
    requests.add_argument("--concurrency", type=int, default=ENDPOINT_CONCURRENCY, metavar="REQUESTS",
                   help=f"maximum simultaneous API requests per pass; integer >= 1; default: {ENDPOINT_CONCURRENCY}")
    requests.add_argument("--timeout", type=float, default=ENDPOINT_TIMEOUT, metavar="SECONDS",
                   help=f"finite positive timeout per API request, in seconds; default: {ENDPOINT_TIMEOUT}")
    requests.add_argument("--retries", type=int, default=ENDPOINT_RETRIES, metavar="COUNT",
                   help=f"integer retries after initial request, >= 0; transient failures and malformed responses; "
                        f"exponential backoff; successful requests are retained; default: {ENDPOINT_RETRIES}")
    requests.add_argument("--api-key", metavar="ENVVAR",
                   help="name of variable holding the key, shared by both endpoints; read from the environment or "
                        ".env in the working directory, an exported value takes precedence; "
                        "default: no Authorization header")
    requests.add_argument("--strip-reasoning-tags", action="store_true",
                   help="discard a leading inline reasoning block; default: fail; unclosed blocks always fail; "
                        "prefer configuring the server's reasoning parser so reasoning arrives separately")
    requests.add_argument("--exclude-reasoning", action="store_true",
                   help="omit the separate reasoning column from output; default: retain it; "
                        "does not strip inline tags or disable model reasoning; use --strip-reasoning-tags independently")

    p = add("eval-build", "write CPT evaluation data: one summary per training chunk", _cmd_eval_build,
            "Write an evaluation set for continued pretraining: one factual summary per training\n"
            "chunk, generated by a model.\n\n"
            "Evaluation loss on held-out raw chunks measures how well the model predicts unseen\n"
            "text. Loss on summaries of the chunks it trained on measures whether it absorbed\n"
            "those facts, which is usually what CPT is for. Each input row's text is sent as the\n"
            "user message with --summary-prompt as the system message; output is one\n"
            '{"text": summary} row per input, in the same order, with no sampling or re-chunking.\n'
            "Train on all original chunks and pass this file as --dataset-eval with --no-split,\n"
            "so the step-zero baseline and every later evaluation use it.\n\n"
            "Generate with the model you are about to train, so summaries are in its own style\n"
            'and the baseline reflects it. Every response must finish with finish_reason="stop";\n'
            "empty, malformed, or truncated summaries fail with the source row number and no\n"
            "incomplete dataset is published. Separate endpoint reasoning is excluded; inline\n"
            "reasoning follows --strip-reasoning-tags.",
            "  dataset eval-build train.jsonl --out eval.jsonl \\\n"
            "    --endpoint http://localhost:8000/v1 --model my-model --max-tokens 1024\n"
            "  dataset eval-build train.parquet --out eval.parquet \\\n"
            "    --endpoint https://api.example.com/v1 --model my-model \\\n"
            "    --max-tokens 1024 --api-key API_KEY --concurrency 8\n"
            "  trlx sft --model MODEL --no-split \\\n"
            "    --dataset train.jsonl --dataset-eval eval.jsonl \\\n"
            "    --eval-strategy steps --eval-steps 5")
    p.add_argument("--endpoint", required=True, metavar="URL",
                   help="API base URL, including /v1 when required; /chat/completions is appended")
    p.add_argument("--model", required=True, metavar="NAME",
                   help="model name served by the endpoint")
    p.add_argument("--summary-prompt", metavar="FILE", default="prompts/eval-build-summary.prompt",
                   help="UTF-8 .prompt system instruction, no substitution; default: ./prompts/eval-build-summary.prompt "
                        "relative to the working directory; missing files fail; run trlx init to create defaults "
                        "or supply a file; no built-in fallback")
    p.add_argument("--max-tokens", type=int, required=True, metavar="TOKENS",
                   help="positive integer completion-token limit per summary; does not limit source chunk size")
    p.add_argument("--concurrency", type=int, default=ENDPOINT_CONCURRENCY, metavar="REQUESTS",
                   help=f"maximum simultaneous requests; integer >= 1; default: {ENDPOINT_CONCURRENCY}")
    p.add_argument("--timeout", type=float, default=ENDPOINT_TIMEOUT, metavar="SECONDS",
                   help=f"finite positive timeout per request, in seconds; default: {ENDPOINT_TIMEOUT}")
    p.add_argument("--retries", type=int, default=ENDPOINT_RETRIES, metavar="COUNT",
                   help=f"integer retries after initial request, >= 0; transient failures and malformed responses; "
                        f"exponential backoff; successful requests are retained; default: {ENDPOINT_RETRIES}")
    p.add_argument("--api-key", metavar="ENVVAR",
                   help="environment variable holding the API key; read from the environment or .env in the "
                        "working directory, an exported value takes precedence; default: no Authorization header")
    p.add_argument("--strip-reasoning-tags", action="store_true",
                   help="discard a complete leading inline reasoning block; default: fail; unclosed blocks always fail")

    p = add("judge", "ask a model a Yes/No question about every row, several times", _cmd_judge,
            "Judge the rows of a saved dataset with a Yes/No prompt, without sampling again.\n\n"
            "Each row's --column text replaces {text} in the --prompt file, and the result is sent\n"
            "to the endpoint --n times as the only user message. The verdict of a reply is its\n"
            "first standalone Yes or No; a reply with neither is retried. Every input column is\n"
            "kept, and five columns named after --name are added: NAME (Yes, No, or Split when the\n"
            "verdicts differ), NAME_yes (the share of Yes verdicts, 0 to 1), and NAME_votes,\n"
            "NAME_reply, NAME_reasoning (lists in request order). No existing column changes;\n"
            "select rows afterwards with dataset filter. A row with a request that is dropped\n"
            "after its retries is left out and counted. Existing NAME columns are an error.\n\n"
            "While it runs, stderr shows a tally of the completed rows by verdict, and each\n"
            "completed row is appended at once to OUT.partial.jsonl. That file stays when the\n"
            "run is stopped or fails, and is removed after the complete output is published.\n"
            "A partial file left by an earlier run is an error unless --force is given.",
            "  dataset judge candidates.jsonl --out judged.jsonl --name strict \\\n"
            "    --prompt strict.prompt --endpoint http://localhost:8000/v1 --n 8 --max-tokens 2048\n"
            "  dataset judge notes.jsonl --out judged.jsonl --name clear --column text \\\n"
            "    --prompt clear.prompt --endpoint https://api.example.com/v1 --model my-model \\\n"
            "    --n 3 --max-tokens 1024 --api-key API_KEY")
    p.add_argument("--name", required=True, metavar="NAME",
                   help="prefix of the five added columns; letters, digits, underscores")
    p.add_argument("--prompt", required=True, metavar="FILE",
                   help="UTF-8 .prompt file with one {text} placeholder, asking for a Yes or No; "
                        "relative to the working directory")
    p.add_argument("--endpoint", required=True, metavar="URL",
                   help="API base URL, including /v1 when required; /chat/completions is appended")
    p.add_argument("--model", metavar="NAME",
                   help="model name served by the endpoint; default: none sent, the endpoint answers with "
                        "the model it serves")
    p.add_argument("--n", type=int, required=True, metavar="COUNT",
                   help="positive integer number of judge requests per row")
    p.add_argument("--max-tokens", type=int, required=True, metavar="TOKENS",
                   help="positive integer token limit per judge reply, reasoning included")
    p.add_argument("--column", default="completion", metavar="COLUMN",
                   help="column holding the text to judge; default: completion")
    p.add_argument("--concurrency", type=int, default=ENDPOINT_CONCURRENCY, metavar="REQUESTS",
                   help=f"maximum simultaneous requests; integer >= 1; default: {ENDPOINT_CONCURRENCY}")
    p.add_argument("--timeout", type=float, default=ENDPOINT_TIMEOUT, metavar="SECONDS",
                   help=f"finite positive timeout per request, in seconds; default: {ENDPOINT_TIMEOUT}")
    p.add_argument("--retries", type=int, default=ENDPOINT_RETRIES, metavar="COUNT",
                   help=f"integer retries after initial request, >= 0; transient failures and replies with no "
                        f"verdict; default: {ENDPOINT_RETRIES}")
    p.add_argument("--api-key", metavar="ENVVAR",
                   help="environment variable holding the API key; read from the environment or .env in the "
                        "working directory, an exported value takes precedence; default: no Authorization header")

    p = add("responses", "collect several chat completions for every prompt, with reasoning", _cmd_responses,
            "Send the prompts of a saved dataset to a chat endpoint and keep every reply.\n\n"
            "Each row's prompt column is sent --n times as the user message, one reply per\n"
            "request. --context-file sends a JSON messages array before that message in every\n"
            "request, as dataset chat does; build one with dataset context.\n\n"
            "Output rows hold prompt, completion (the answer as received), reasoning (the\n"
            "endpoint's reasoning field, empty when it returns none), and finish_reason (length\n"
            "marks a reply that the token limit stopped), in prompt order with the\n"
            "replies of one prompt together. Other input columns are not read. Nothing is cut\n"
            "or checked for length: --max-tokens is the only limit, and the server counts the\n"
            "reasoning and the answer against it. No model name is sent; the endpoint answers\n"
            "with the model it serves. A reply with a blank answer is sent again, so no row has\n"
            "one; raise --max-tokens when the limit falls inside the reasoning. A request that\n"
            "is dropped after its retries gives no row and is counted, and a run in which every\n"
            "request is dropped is an error.\n\n"
            "While it runs, each reply is appended at once to OUT.partial.jsonl, in the order\n"
            "the replies arrive. That file stays when the run is stopped or fails, and is\n"
            "removed after the complete output is published. A partial file left by an earlier\n"
            "run is an error unless --force is given.",
            "  dataset responses prompts.jsonl --out responses.jsonl \\\n"
            "    --endpoint http://localhost:8000/v1 --n 1 --max-tokens 4096\n"
            "  dataset responses prompts.jsonl --out responses.jsonl \\\n"
            "    --endpoint http://localhost:8000/v1 --n 4 --max-tokens 8192 \\\n"
            "    --concurrency 64 --timeout 240 --retries 2",
            input_help="dataset file with a prompt column: .jsonl, .json, .csv, or .parquet")
    p.add_argument("--endpoint", required=True, metavar="URL",
                   help="API base URL, including /v1 when required; /chat/completions is appended")
    p.add_argument("--n", type=int, required=True, metavar="COUNT",
                   help="positive integer number of requests per prompt")
    p.add_argument("--max-tokens", type=int, required=True, metavar="TOKENS",
                   help="positive integer token limit per reply, reasoning included")
    p.add_argument("--context-file", metavar="PATH",
                   help="UTF-8 JSON array of message objects, sent unchanged before the user message of every "
                        "request; not written to output rows; relative to the working directory; "
                        "default: no Context")
    p.add_argument("--concurrency", type=int, default=ENDPOINT_CONCURRENCY, metavar="REQUESTS",
                   help=f"maximum simultaneous requests; integer >= 1; default: {ENDPOINT_CONCURRENCY}")
    p.add_argument("--timeout", type=float, default=ENDPOINT_TIMEOUT, metavar="SECONDS",
                   help=f"finite positive timeout per request, in seconds; default: {ENDPOINT_TIMEOUT}")
    p.add_argument("--retries", type=int, default=ENDPOINT_RETRIES, metavar="COUNT",
                   help=f"integer retries after initial request, >= 0; transient failures, malformed "
                        f"responses, and replies with a blank answer; default: {ENDPOINT_RETRIES}")
    p.add_argument("--api-key", metavar="ENVVAR",
                   help="environment variable holding the API key; read from the environment or .env in the "
                        "working directory, an exported value takes precedence; default: no Authorization header")

    p = add("stats", "report length distributions; score responses with --model", _cmd_stats,
            "Report the length distribution of each column, and optionally how likely a model\n"
            "finds each response.\n\n"
            "Without --model: count, min, mean, median, p90, and max per text or message column,\n"
            f"as estimated tokens ({cpt.ESTIMATE_LABEL}). Use it to choose max_length and filter\n"
            "limits before training. With --model: exact tokenizer counts, plus the mean\n"
            "per-token log-probability (nats) of completion, chosen, and rejected conditioned on\n"
            "prompt, and of the final assistant turn in messages. Low log-probability means the\n"
            "responses are far from what the model would say itself (off-policy), which predicts\n"
            "weaker dpo/kto results and larger SFT drift. Weights load on CUDA if available,\n"
            "otherwise CPU. --columns selects length columns only. No output file.",
            "  dataset stats data.jsonl\n"
            "  dataset stats pairs.jsonl --columns chosen,rejected --model /models/base",
            out=False)
    p.add_argument("--columns", metavar="NAME,NAME,...",
                   help="comma-separated length columns; default: text/message columns found in first row")
    p.add_argument("--model", metavar="MODEL",
                   help="local model path or Hub ID for exact counts and response scoring; default: estimates only")

    p = sub.add_parser("ui", help="author examples by hand in a web browser",
        description="Start the web UI for authoring a dataset by hand: send a prompt to one or more\n"
                    "endpoints, compare and edit the answers and their reasoning, and save the examples\n"
                    "you choose to a JSONL dataset.\n\n"
                    "Prompts, endpoint settings, credentials, and pending examples live in the browser's\n"
                    "localStorage; the server only generates and appends. Saves add unique examples to the\n"
                    "named path and never remove existing rows. dataset generate and dataset save expose\n"
                    "the same two operations for scripts and agents.",
        epilog="Examples:\n  dataset ui --host 127.0.0.1 --port 8000",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", required=True, help="listen address chosen by the operator; no default")
    p.add_argument("--port", required=True, type=int, help="listen port, integer 1..65535; no default")
    p.add_argument("--force", action="store_true", help="accepted for consistency; UI saves preserve existing rows")
    p.set_defaults(func=_cmd_ui)

    p = sub.add_parser("context", help="build and edit a Context prepended to generate's prompts",
        description=(
            "Build and edit a Context: the exact JSON messages array that dataset generate\n"
            "--context-file prepends to a prompt.\n\n"
            "A Context supplies source material the model should answer from, so generated\n"
            "examples are grounded rather than recalled. It holds ordinary system, user, and\n"
            "assistant messages, or a fabricated tool call plus the result you supply (the tool\n"
            "action), which produces examples of answering from retrieved content. Content comes\n"
            "from --text, --content-file, or stdin, independent of how it is represented.\n\n"
            "Every edit validates the whole array and replaces the file atomically; serialize\n"
            "writers to one file. outline and show inspect it without printing everything."
        ),
        epilog="Run dataset context ACTION --help for action-specific examples.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = p.add_subparsers(dest="context_action", title="actions", metavar="ACTION", required=True,
                               help="Context action; run dataset context ACTION --help for details")

    # Every content-bearing action uses the same mutually exclusive ingestion choices.
    def content_options(parser):
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--text", help="literal content; default: read complete UTF-8 content from stdin")
        group.add_argument("--content-file", metavar="PATH",
                           help="read exact UTF-8 content from PATH; '-' reads stdin")

    p = actions.add_parser("create", help="create a new empty Context array")
    p.add_argument("path", help="new Context JSON path; parent must exist; path must be absent")
    p.set_defaults(func=_cmd_context_create)

    p = actions.add_parser("add", help="insert an ordinary or raw message")
    p.add_argument("path", help="existing Context JSON array")
    representation = p.add_mutually_exclusive_group(required=True)
    representation.add_argument("--role", help="role for a generated {role, content} message")
    representation.add_argument("--message-file", metavar="PATH",
                                help="UTF-8 JSON file containing one exact message object")
    p.add_argument("--at", type=int, metavar="INDEX", help="zero-based insertion index; default: append")
    content_options(p)
    p.set_defaults(func=_cmd_context_add)

    p = actions.add_parser("tool", help="insert a fabricated function call and supplied result")
    p.add_argument("path", help="existing Context JSON array")
    p.add_argument("--name", required=True, help="nonempty represented function name")
    arguments = p.add_mutually_exclusive_group()
    arguments.add_argument("--arg", action="append", default=[], metavar="KEY=VALUE",
                           help="flat string argument; repeatable; default: empty object")
    arguments.add_argument("--arguments-file", metavar="PATH",
                           help="UTF-8 JSON file containing one argument object")
    p.add_argument("--call-id", help="explicit unique tool-call ID; default: next call_NNNN")
    p.add_argument("--at", type=int, metavar="INDEX", help="zero-based insertion index; default: append")
    content_options(p)
    p.set_defaults(func=_cmd_context_tool)

    p = actions.add_parser("replace", help="replace one message or only its content")
    p.add_argument("path", help="existing Context JSON array")
    p.add_argument("index", type=int, help="zero-based message index")
    p.add_argument("--message-file", metavar="PATH", help="replace with one exact JSON message object")
    content_options(p)
    p.set_defaults(func=_cmd_context_replace)

    p = actions.add_parser("remove", help="remove one contiguous message range")
    p.add_argument("path", help="existing Context JSON array")
    p.add_argument("index", type=int, help="zero-based first message index")
    p.add_argument("--count", type=int, default=1, help="positive messages to remove; default: 1")
    p.set_defaults(func=_cmd_context_remove)

    p = actions.add_parser("move", help="move one contiguous message range")
    p.add_argument("path", help="existing Context JSON array")
    p.add_argument("source", type=int, help="zero-based first source index")
    p.add_argument("destination", type=int,
                   help="zero-based insertion index after removing the source range")
    p.add_argument("--count", type=int, default=1, help="positive messages to move; default: 1")
    p.set_defaults(func=_cmd_context_move)

    p = actions.add_parser("outline", help="summarize messages without printing content")
    p.add_argument("path", help="existing Context JSON array")
    p.add_argument("--json", action="store_true", help="emit the outline as JSON")
    p.add_argument("--preview", type=int, metavar="CHARACTERS",
                   help="include at most this many escaped content characters; default: none")
    p.set_defaults(func=_cmd_context_outline)

    p = actions.add_parser("show", help="print one focused message range")
    p.add_argument("path", help="existing Context JSON array")
    p.add_argument("index", type=int, help="zero-based first message index")
    p.add_argument("--count", type=int, default=1, help="positive messages to show; default: 1")
    p.set_defaults(func=_cmd_context_show)

    p = actions.add_parser("validate", help="validate the complete Context and tool pairing")
    p.add_argument("path", help="existing Context JSON array")
    p.set_defaults(func=_cmd_context_validate)

    p = sub.add_parser("generate", help="generate one answer and reasoning from stdin JSON",
        description=(
            "Generate one answer, and the reasoning if the model returns it, for a single prompt\n"
            "described by a JSON request on stdin.\n\n"
            "The scripting counterpart of the web UI: pipe a request in, get {answer, reasoning}\n"
            "JSON out, edit it, then pass it to dataset save. Messages sent to the endpoint are\n"
            "system, the --context-file Context unchanged, then user. Writes no dataset.\n\n"
            "Required: endpoint (HTTP(S) API base), model and user (nonblank strings),\n"
            "sampling (object), timeout (finite positive seconds), retries (integer >= 0).\n"
            "Optional: system (string, default empty), api_key (environment-variable name;\n"
            "omitted or empty means no authentication). Loads secrets from .env.\n"
            "sampling accepts temperature >= 0, top_p in [0,1], integer top_k >= -1,\n"
            "positive integer max_tokens, finite presence_penalty, repetition_penalty > 0.\n"
            "Omitted/null controls are not sent; {} sends no sampling overrides.\n"
            "Context comes only from optional --context-file, never stdin.\n"
            "Progress/errors go to stderr; failures exit nonzero. No web server is needed."
        ),
        epilog=('Examples:\n  dataset generate --context-file context.json\n'
                '  stdin: {"endpoint":"http://localhost:8000/v1","model":"served-model",\n'
                '          "user":"Explain this.","sampling":{},"timeout":120,"retries":2}\n'
                '  dataset generate --force\n  Supply the same stdin JSON without Context.'),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--context-file", metavar="PATH",
                   help="optional UTF-8 JSON array of message objects; relative to working directory; default: no Context")
    p.add_argument("--force", action="store_true", help="accepted for consistency; generation writes no dataset")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("save", help="append chosen examples to a JSONL dataset from stdin JSON",
        description=(
            "Append chosen examples to a JSONL dataset from a JSON request on stdin; returns\n"
            "{added, duplicates} JSON on stdout.\n\n"
            "The scripting counterpart of the web UI's save, and the last step after dataset\n"
            "generate: each example is one user turn and one assistant turn with optional\n"
            "reasoning. Exact duplicates are skipped and existing rows are never changed, so it\n"
            "is safe to call repeatedly against a growing dataset.\n\n"
            "path: nonempty .jsonl filename, relative to working directory or absolute;\n"
            "parent must exist; no directories or final symlinks. examples: nonempty array.\n"
            "Each example has messages: exactly one user then one assistant, with string\n"
            "content, plus optional string reasoning. No system or Context is saved.\n"
            "Answer only: omit reasoning. Reasoning only: use empty assistant content.\n"
            "Both: include assistant content and reasoning. Unknown fields are errors.\n"
            "Existing bytes are preserved; exact duplicates, including reasoning presence\n"
            "and text, are skipped. Publication is staged. No --force is required to append.\n"
            "Serialize saves to one destination, including browser and other writers.\n"
            "Progress/errors go to stderr; failures exit nonzero. No web server is needed."
        ),
        epilog=('Examples:\n  dataset save --force\n'
                '  stdin: {"path":"examples.jsonl","examples":[{"messages":[\n'
                '          {"role":"user","content":"Question"},\n'
                '          {"role":"assistant","content":"Edited answer"}]}]}'),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true", help="accepted for consistency; saves preserve existing rows")
    p.set_defaults(func=_cmd_save)
    return parser


# Entry point of the dataset console script and of `python -m dataset.cli`.
# Returns the process exit code.
def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        # A long-lived UI is idle between browser requests. Each API operation owns
        # its feedback; CLI environment credentials do not configure this workspace.
        if args.command == "ui":
            return args.func(args)
        with Progress(f"dataset {args.command}") as progress:
            args.progress = progress
            # Before any handler runs, so an --api-key variable can come from .env.
            with stage(progress, "validating inputs and loading credentials"):
                env.load()
                # Split and heal validate their coupled paths in their own handlers.
                if hasattr(args, "out") and args.command not in ("split", "heal"):
                    validate_rows_output(args.out, force=args.force)
            result = args.func(args)
            progress.finish("completed" if result == 0 else "failed")
            return result
    except Exception as e:
        report = capture(e, context={"command": f"dataset {args.command}"})
        print(f"dataset {args.command}: {render(report, include_traceback=not report['expected'])}", file=sys.stderr)
        return 1


# Invoked as `python -m dataset.cli` when the project is not installed.
if __name__ == "__main__":
    sys.exit(main())
