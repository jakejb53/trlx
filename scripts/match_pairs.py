#!/usr/bin/env python3
"""Choose, for each prompt, one model sample that agrees with the reference row
of that prompt in a set of surface properties.

A dataset of pairs teaches a model to write what its desirable rows have more
of than its undesirable rows. When a stage has one goal, every other difference
between the two rows of a pair must be absent. SAMPLES holds one or more
samples per --key value, --reference one row per key (for example the human
continuation of the prompt). A sample agrees with its reference row when:

  for every --form NAME=REGEX, both texts match the pattern or neither does;
  with --start, both texts start with the same kind of character: a letter,
  a space, a newline, or anything else. A text without characters has its own
  kind, so a blank sample agrees only with a blank reference row.

For each key the first sample in file order that agrees is written, unchanged.
A key with no such sample, or with no reference row, gives no row. The output
is in the order of SAMPLES. The counts go to stderr.
"""
import argparse
import collections
import json
import os
import re
import sys


# Stop with a readable message and a nonzero exit code, never a traceback.
def _fail(message):
    print(f"match_pairs: {message}", file=sys.stderr)
    sys.exit(1)


def _read(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except OSError as error:
        _fail(f"cannot read {path}: {error.strerror}")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail(f"{path}: not a UTF-8 JSONL file: {error}")


# The key and the text of row `number` of `path`, or a failure that names the row.
def _fields(row, number, path, key, column):
    if not isinstance(row, dict) or key not in row:
        _fail(f"{path}: row {number} has no column '{key}'")
    text = row.get(column)
    if not isinstance(text, str):
        _fail(f"{path}: row {number}: column '{column}' must hold text")
    return row[key], text


# The kind of the first character of `text`, the unit --start compares.
def start_kind(text):
    first = text[:1]
    if not first:
        return "empty"
    if first.isalpha():
        return "letter"
    if first == " ":
        return "space"
    if first == "\n":
        return "newline"
    return "other"


# The conditions in which `sample` differs from `reference`: form names, and "start".
def differences(sample, reference, forms, start):
    out = [name for name, pattern in forms.items()
           if bool(pattern.search(sample)) != bool(pattern.search(reference))]
    if start and start_kind(sample) != start_kind(reference):
        out.append("start")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples", metavar="SAMPLES", help="JSONL file of model samples, one or more per key")
    parser.add_argument("--reference", metavar="FILE", required=True, help="JSONL file with one row per key")
    parser.add_argument("--out", metavar="OUTPUT", required=True, help="JSONL file for the chosen samples")
    parser.add_argument("--key", metavar="COLUMN", required=True,
                        help="column that identifies a prompt in both files")
    parser.add_argument("--column", default="completion", metavar="COLUMN",
                        help="text column that is compared, in both files; default: completion")
    parser.add_argument("--form", action="append", default=[], metavar="NAME=REGEX",
                        help="a form in which the two texts must agree; repeatable")
    parser.add_argument("--start", action="store_true",
                        help="the two texts must start with the same kind of character")
    parser.add_argument("--force", action="store_true", help="replace an existing OUTPUT")
    args = parser.parse_args()

    if os.path.lexists(args.out) and not args.force:
        _fail(f"{args.out} already exists; it would be replaced. Pass --force to replace it.")
    if not args.form and not args.start:
        _fail("give at least one --form or --start")
    forms = {}
    for entry in args.form:
        name, separator, pattern = entry.partition("=")
        if not separator or not name or not pattern or name in forms or name == "start":
            _fail(f"--form {entry!r}: expected NAME=REGEX with a name used once; 'start' is reserved")
        try:
            forms[name] = re.compile(pattern)
        except re.error as error:
            _fail(f"--form {entry!r}: not a valid pattern: {error}")

    samples = _read(args.samples)
    if not samples:
        _fail(f"{args.samples}: no rows")
    # Samples per key, in file order, with the row index so the output keeps that order.
    groups = collections.defaultdict(list)
    for index, row in enumerate(samples):
        key, text = _fields(row, index + 1, args.samples, args.key, args.column)
        groups[key].append((index, text))

    # Only reference rows of sampled keys are read as text; two rows for one such key leave no single row to agree with.
    reference = {}
    for number, row in enumerate(_read(args.reference), 1):
        if not isinstance(row, dict) or args.key not in row:
            _fail(f"{args.reference}: row {number} has no column '{args.key}'")
        if row[args.key] not in groups:
            continue
        key, text = _fields(row, number, args.reference, args.key, args.column)
        if key in reference:
            _fail(f"{args.reference}: row {number}: a second row for the key {key!r}; a key must have one row")
        reference[key] = text

    chosen = []
    compared = 0
    differing = collections.Counter()
    position = collections.Counter()
    unmatched = 0
    for key, group in groups.items():
        if key not in reference:
            continue
        for place, (index, text) in enumerate(group, 1):
            found = differences(text, reference[key], forms, args.start)
            compared += 1
            differing.update(found)
            if not found:
                chosen.append(index)
                position[place] += 1
                break
        else:
            unmatched += 1

    try:
        with open(args.out, "w", encoding="utf-8", newline="") as handle:
            for index in sorted(chosen):
                handle.write(json.dumps(samples[index], ensure_ascii=False) + "\n")
    except OSError as error:
        _fail(f"cannot write {args.out}: {error.strerror}")

    print(f"samples: {len(samples)} rows, {len(groups)} keys; without a reference row: "
          f"{len(groups) - sum(1 for key in groups if key in reference)} keys", file=sys.stderr)
    # A key stops at its first agreeing sample, so later samples of the key are not compared.
    print(f"compared {compared} samples; differing in:", file=sys.stderr)
    for name in [*forms, *(["start"] if args.start else [])]:
        print(f"  {name:16}{differing[name]:8} ({100 * differing[name] / compared:.2f}%)", file=sys.stderr)
    print("chosen sample, by its place among the samples of the key: "
          + ", ".join(f"{place}: {count}" for place, count in sorted(position.items())), file=sys.stderr)
    print(f"keys with a chosen sample: {len(chosen)}; with no agreeing sample: {unmatched}", file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
