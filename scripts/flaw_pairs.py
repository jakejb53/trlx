#!/usr/bin/env python3
"""Build pairs of a flawed and a clean model sample of the same prompt.

A dataset of pairs teaches a model to write what its desirable rows have more
of than its undesirable rows. When both rows of a pair are samples of one model
for one prompt, the two have the same style, and the difference between the
classes is the flaw alone. SAMPLES holds several samples per --key value.

Each --flaw NAME=REGEX names a flaw: a text has it when the pattern is found.
Each --reward PATH.py:FUNCTION is a rule, called as FUNCTION(prompts,
completions) with empty prompts; a score below zero flags the text.

  A flawed row is a sample with exactly one named flaw. A rule may flag it only
  when its flaw is named with --rule-flag-allowed, for a flaw that a rule also
  detects.
  A clean row is a sample with no named flaw and no rule flag.

A key gives at most one pair: its first flawed row for a flaw, and its first
clean row, in file order. The flaws are served in the order they are given, so
a key goes to the first flaw it can serve. A flaw with more than --per-flaw
keys gets that number, drawn with --seed.

The output holds, for each pair, the flawed row and then the clean row,
unchanged, with two added columns: `label` (false, then true) and `flaw` (the
name, then null). The pairs are in the order of the flaws. The counts go to
stderr.
"""
import argparse
import collections
import importlib.util
import json
import os
import random
import re
import sys


# Stop with a readable message and a nonzero exit code, never a traceback.
def _fail(message):
    print(f"flaw_pairs: {message}", file=sys.stderr)
    sys.exit(1)


# Loads PATH.py:FUNCTION. Each file is loaded once, so rules of one file share its state.
def _load(spec, modules):
    path, separator, name = spec.rpartition(":")
    if not separator or not path.endswith(".py"):
        _fail(f"--reward {spec}: expected PATH.py:FUNCTION, for example ./rewards.py:markup")
    if path not in modules:
        if not os.path.isfile(path):
            _fail(f"--reward {spec}: {path} is not a file")
        module_spec = importlib.util.spec_from_file_location(f"flaw_pairs_{len(modules)}", path)
        module = importlib.util.module_from_spec(module_spec)
        try:
            module_spec.loader.exec_module(module)
        except Exception as error:
            _fail(f"--reward {spec}: cannot load {path}: {error}")
        modules[path] = module
    function = getattr(modules[path], name, None)
    if not callable(function):
        _fail(f"--reward {spec}: {path} has no function '{name}'")
    return function


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", metavar="SAMPLES", help="JSONL file of model samples, several per key")
    parser.add_argument("--out", metavar="OUTPUT", required=True, help="JSONL file for the pairs")
    parser.add_argument("--key", metavar="COLUMN", required=True, help="column that identifies a prompt")
    parser.add_argument("--column", default="completion", metavar="COLUMN",
                        help="text column that is checked; default: completion")
    parser.add_argument("--flaw", action="append", required=True, metavar="NAME=REGEX",
                        help="a flaw and the pattern that finds it; repeatable, served in this order")
    parser.add_argument("--reward", action="append", default=[], metavar="PATH.py:FUNCTION",
                        help="rule that a clean row must pass; repeatable")
    parser.add_argument("--rule-flag-allowed", action="append", default=[], metavar="NAME",
                        help="flaw whose flawed row may also be flagged by a rule; repeatable")
    parser.add_argument("--per-flaw", type=int, required=True, metavar="N", help="most pairs for one flaw")
    parser.add_argument("--seed", type=int, required=True, help="integer seed of the draw")
    parser.add_argument("--force", action="store_true", help="replace an existing OUTPUT")
    args = parser.parse_args()

    if os.path.lexists(args.out) and not args.force:
        _fail(f"{args.out} already exists; it would be replaced. Pass --force to replace it.")
    if args.per_flaw < 1:
        _fail(f"--per-flaw must be at least 1, got {args.per_flaw}")
    flaws = {}
    for entry in args.flaw:
        name, separator, pattern = entry.partition("=")
        if not separator or not name or not pattern or name in flaws:
            _fail(f"--flaw {entry!r}: expected NAME=REGEX with a name used once")
        try:
            flaws[name] = re.compile(pattern)
        except re.error as error:
            _fail(f"--flaw {entry!r}: not a valid pattern: {error}")
    for name in args.rule_flag_allowed:
        if name not in flaws:
            _fail(f"--rule-flag-allowed {name}: no --flaw has that name")
    modules = {}
    rules = [(spec, _load(spec, modules)) for spec in args.reward]

    try:
        with open(args.samples, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    except OSError as error:
        _fail(f"cannot read {args.samples}: {error.strerror}")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail(f"{args.samples}: not a UTF-8 JSONL file: {error}")
    if not rows:
        _fail(f"{args.samples}: no rows")
    texts = []
    groups = collections.defaultdict(list)
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or args.key not in row:
            _fail(f"{args.samples}: row {index + 1} has no column '{args.key}'")
        text = row.get(args.column)
        if not isinstance(text, str):
            _fail(f"{args.samples}: row {index + 1}: column '{args.column}' must hold text")
        if "label" in row or "flaw" in row:
            _fail(f"{args.samples}: row {index + 1} already has a column 'label' or 'flaw'")
        texts.append(text)
        groups[row[args.key]].append(index)

    found = [[name for name, pattern in flaws.items() if pattern.search(text)] for text in texts]
    flagged = [False] * len(rows)
    for spec, function in rules:
        try:
            scores = list(function([""] * len(texts), texts))
        except Exception as error:
            _fail(f"--reward {spec}: failed: {error}")
        if len(scores) != len(texts):
            _fail(f"--reward {spec}: returned {len(scores)} scores for {len(texts)} texts")
        for index, score in enumerate(scores):
            if score is not None and score < 0:
                flagged[index] = True

    # One draw sequence over the flaws in their given order, so the same inputs and seed give the same file.
    rng = random.Random(args.seed)
    used = set()
    pairs = []
    report = []
    for name in flaws:
        allowed = name in args.rule_flag_allowed
        candidates = []
        for key, indexes in groups.items():
            if key in used:
                continue
            clean = [index for index in indexes if not found[index] and not flagged[index]]
            flawed = [index for index in indexes if found[index] == [name] and (allowed or not flagged[index])]
            if clean and flawed:
                candidates.append((key, flawed[0], clean[0]))
        chosen = candidates if len(candidates) <= args.per_flaw else rng.sample(candidates, args.per_flaw)
        for key, flawed_index, clean_index in chosen:
            used.add(key)
            pairs.append((name, flawed_index, clean_index))
        report.append((name, sum(1 for names in found if name in names), len(candidates), len(chosen)))

    try:
        with open(args.out, "w", encoding="utf-8", newline="") as handle:
            for name, flawed_index, clean_index in pairs:
                handle.write(json.dumps({**rows[flawed_index], "label": False, "flaw": name}, ensure_ascii=False) + "\n")
                handle.write(json.dumps({**rows[clean_index], "label": True, "flaw": None}, ensure_ascii=False) + "\n")
    except OSError as error:
        _fail(f"cannot write {args.out}: {error.strerror}")

    print(f"samples: {len(rows)} rows, {len(groups)} keys; flagged by a rule: {sum(flagged)}", file=sys.stderr)
    print(f"{'flaw':18}{'samples':>9}{'keys with a pair':>18}{'pairs':>7}", file=sys.stderr)
    for name, samples, candidates, chosen in report:
        print(f"{name:18}{samples:9}{candidates:18}{chosen:7}", file=sys.stderr)
    print(f"pairs: {len(pairs)}; rows written: {2 * len(pairs)}", file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
