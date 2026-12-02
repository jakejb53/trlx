#!/usr/bin/env python3
"""Keep the rows of a JSONL file that pass a set of reward rules: the rule gate
of `trlx kto`, for a saved file.

Each --reward names a rule as PATH.py:FUNCTION, for example ./rewards.py:markup.
A rule is called as FUNCTION(prompts, completions) and returns one score per
completion; a score below zero flags the text, and None leaves it unscored.
Every text column named with --column is checked as the completion, with an
empty prompt. A row is dropped when any rule flags any of its columns, or when
the --reject pattern is found in any of them.

Kept rows are written unchanged, in input order. The count per rule and column
goes to stderr.
"""
import argparse
import collections
import importlib.util
import json
import os
import re
import sys


# Stop with a readable message and a nonzero exit code, never a traceback.
def _fail(message):
    print(f"rule_gate: {message}", file=sys.stderr)
    sys.exit(1)


# Loads PATH.py:FUNCTION. Each file is loaded once, so rules of one file share its state.
def _load(spec, modules):
    path, separator, name = spec.rpartition(":")
    if not separator or not path.endswith(".py"):
        _fail(f"--reward {spec}: expected PATH.py:FUNCTION, for example ./rewards.py:markup")
    if path not in modules:
        if not os.path.isfile(path):
            _fail(f"--reward {spec}: {path} is not a file")
        module_spec = importlib.util.spec_from_file_location(f"rule_gate_{len(modules)}", path)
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
    parser.add_argument("input", metavar="INPUT", help="JSONL dataset to check")
    parser.add_argument("--out", metavar="OUTPUT", required=True, help="JSONL file for the rows that pass")
    parser.add_argument("--column", action="append", required=True, metavar="COLUMN",
                        help="text column to check; repeatable")
    parser.add_argument("--reward", action="append", default=[], metavar="PATH.py:FUNCTION",
                        help="rule to apply; repeatable")
    parser.add_argument("--reject", metavar="REGEX",
                        help="drop a row when this pattern is found in a checked column; case is ignored")
    parser.add_argument("--force", action="store_true", help="replace an existing OUTPUT")
    args = parser.parse_args()

    if not args.reward and args.reject is None:
        _fail("give at least one --reward or a --reject pattern")
    # Validate the destination and the rules before reading so a refused run does no work.
    if os.path.lexists(args.out) and not args.force:
        _fail(f"{args.out} already exists; it would be replaced. Pass --force to replace it.")
    modules = {}
    rules = [(spec, _load(spec, modules)) for spec in args.reward]
    try:
        reject = re.compile(args.reject, re.IGNORECASE) if args.reject is not None else None
    except re.error as error:
        _fail(f"--reject {args.reject!r}: not a valid pattern: {error}")
    try:
        with open(args.input, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    except OSError as error:
        _fail(f"cannot read {args.input}: {error.strerror}")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail(f"{args.input}: not a UTF-8 JSONL file: {error}")

    dropped = [False] * len(rows)
    counts = collections.Counter()
    for column in args.column:
        texts = []
        for number, row in enumerate(rows, 1):
            text = row.get(column) if isinstance(row, dict) else None
            if not isinstance(text, str):
                _fail(f"{args.input}: row {number}: column '{column}' must hold text")
            texts.append(text)
        for spec, function in rules:
            try:
                scores = list(function([""] * len(texts), texts))
            except Exception as error:
                _fail(f"--reward {spec}: failed on column '{column}': {error}")
            if len(scores) != len(texts):
                _fail(f"--reward {spec}: returned {len(scores)} scores for {len(texts)} texts")
            for index, score in enumerate(scores):
                if score is not None and score < 0:
                    dropped[index] = True
                    counts[(spec, column)] += 1
        if reject is not None:
            for index, text in enumerate(texts):
                if reject.search(text):
                    dropped[index] = True
                    counts[("--reject", column)] += 1
    try:
        with open(args.out, "w", encoding="utf-8", newline="") as handle:
            for row, drop in zip(rows, dropped):
                if not drop:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as error:
        _fail(f"cannot write {args.out}: {error.strerror}")
    for spec in [*args.reward, "--reject"]:
        for column in args.column:
            if counts[(spec, column)]:
                print(f"{spec} on {column}: {counts[(spec, column)]} rows", file=sys.stderr)
    kept = len(rows) - sum(dropped)
    print(f"kept {kept} of {len(rows)} rows; dropped {sum(dropped)}", file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
