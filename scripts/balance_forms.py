#!/usr/bin/env python3
"""Reduce a prompt file so that reference rows hold each named form in a set
fraction of the rows that a set of samples holds it in.

A dataset of pairs teaches a model to write what its desirable rows have more
of than its undesirable rows. This script chooses the prompts of the pairs
before sampling: REFERENCE holds the desirable rows (for example human text),
--samples a set of the model's samples. For every --form NAME=REGEX the share
of sample rows that match is counted, and the target for the reference rows
is that share times --ratio.

A reference row that matches a form stays with that form's keep fraction, and
a row that matches several forms with the product of their fractions. The
fractions are solved so that every target is met at once; a form whose
reference share is already at or below its target keeps all its rows. Which
rows stay is a seeded draw inside each combination of forms.

Rows are grouped by --key (the prompt). A key is one unit: all its rows stay
or go together, and it has a form when any of its reference rows has it. A
key of the prompt file with no reference row is left out.

The output is the prompt file without the removed keys, in input order, with
at most as many rows of a key as the key has reference rows. The shares before
and after go to stderr.
"""
import argparse
import collections
import json
import math
import os
import random
import re
import sys


# Stop with a readable message and a nonzero exit code, never a traceback.
def _fail(message):
    print(f"balance_forms: {message}", file=sys.stderr)
    sys.exit(1)


def _read(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except OSError as error:
        _fail(f"cannot read {path}: {error.strerror}")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail(f"{path}: not a UTF-8 JSONL file: {error}")


# The text of `column` in every row of `rows`; `path` names the file in errors.
def _texts(rows, column, path):
    out = []
    for number, row in enumerate(rows, 1):
        text = row.get(column) if isinstance(row, dict) else None
        if not isinstance(text, str):
            _fail(f"{path}: row {number}: column '{column}' must hold text")
        out.append(text)
    return out


# Keep fractions per form such that, when a unit stays with the product of the
# fractions of its forms, every form's share of the kept rows meets its target.
# `combos` maps a tuple of form names to its number of rows. Each step moves a
# fraction toward its target share and never above 1; the shares depend on all
# fractions through the total, so the steps repeat until they stop moving.
def solve(combos, targets):
    keep = {form: 1.0 for form in targets}

    def shares():
        kept = {combo: rows * math.prod(keep[form] for form in combo) for combo, rows in combos.items()}
        total = sum(kept.values())
        return {form: sum(rows for combo, rows in kept.items() if form in combo) / total for form in targets}

    for _ in range(10000):
        current = shares()
        moved = 0.0
        for form in targets:
            if current[form] <= 0:
                continue
            new = min(1.0, keep[form] * (targets[form] / current[form]) ** 0.5)
            moved = max(moved, abs(new - keep[form]))
            keep[form] = new
        if moved < 1e-9:
            break
    return keep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", metavar="REFERENCE", help="JSONL file of the desirable rows")
    parser.add_argument("--prompts", metavar="FILE", required=True, help="JSONL prompt file to reduce")
    parser.add_argument("--samples", metavar="FILE", required=True, help="JSONL file of model samples")
    parser.add_argument("--out", metavar="OUTPUT", required=True, help="JSONL file for the reduced prompt file")
    parser.add_argument("--key", metavar="COLUMN", required=True,
                        help="column that identifies a prompt in the reference and the prompt file")
    parser.add_argument("--column", default="completion", metavar="COLUMN",
                        help="text column the forms are searched in, in the reference and the samples; "
                             "default: completion")
    parser.add_argument("--form", action="append", required=True, metavar="NAME=REGEX",
                        help="a form to balance; repeatable")
    parser.add_argument("--ratio", type=float, required=True, metavar="R",
                        help="target share in the reference rows, as a fraction of the share in the samples")
    parser.add_argument("--seed", type=int, required=True, help="integer seed of the draw")
    parser.add_argument("--force", action="store_true", help="replace an existing OUTPUT")
    args = parser.parse_args()

    if os.path.lexists(args.out) and not args.force:
        _fail(f"{args.out} already exists; it would be replaced. Pass --force to replace it.")
    if not 0 < args.ratio <= 1:
        _fail(f"--ratio must be above 0 and at most 1, got {args.ratio}")
    forms = {}
    for entry in args.form:
        name, separator, pattern = entry.partition("=")
        if not separator or not name or not pattern or name in forms:
            _fail(f"--form {entry!r}: expected NAME=REGEX with a name used once")
        try:
            forms[name] = re.compile(pattern)
        except re.error as error:
            _fail(f"--form {entry!r}: not a valid pattern: {error}")

    samples = [text for text in _texts(_read(args.samples), args.column, args.samples) if text.strip()]
    if not samples:
        _fail(f"{args.samples}: no sample with text")
    sample_share = {name: sum(1 for text in samples if pattern.search(text)) / len(samples)
                    for name, pattern in forms.items()}
    targets = {name: share * args.ratio for name, share in sample_share.items()}

    prompts = _read(args.prompts)
    order = []
    for number, row in enumerate(prompts, 1):
        if not isinstance(row, dict) or args.key not in row:
            _fail(f"{args.prompts}: row {number} has no column '{args.key}'")
        order.append(row[args.key])
    wanted = set(order)
    reference = _read(args.reference)
    texts = _texts(reference, args.column, args.reference)
    # One unit per key: the forms of each of its reference rows.
    units = collections.defaultdict(list)
    for number, (row, text) in enumerate(zip(reference, texts), 1):
        if args.key not in row:
            _fail(f"{args.reference}: row {number} has no column '{args.key}'")
        if row[args.key] in wanted:
            units[row[args.key]].append(tuple(name for name, pattern in forms.items() if pattern.search(text)))
    if not units:
        _fail(f"no row of {args.reference} has a key of {args.prompts}")

    # Row-level share of each form over a set of keys.
    def shares(keys):
        rows = sum(len(units[key]) for key in keys)
        return {name: sum(1 for key in keys for row in units[key] if name in row) / rows for name in forms}, rows

    combo_of = {key: tuple(name for name in forms if any(name in row for row in rows)) for key, rows in units.items()}
    combos = collections.Counter()
    for key, combo in combo_of.items():
        combos[combo] += len(units[key])
    keep = solve(combos, targets)

    # The draw: inside each combination, in the order of the prompt file, so the same inputs give the same file.
    rng = random.Random(args.seed)
    members = collections.defaultdict(list)
    for key in dict.fromkeys(order):
        if key in units:
            members[combo_of[key]].append(key)
    kept = set()
    for combo in sorted(members):
        keys = members[combo]
        count = round(len(keys) * math.prod(keep[name] for name in combo))
        kept.update(keys if count >= len(keys) else rng.sample(keys, count))
    try:
        with open(args.out, "w", encoding="utf-8", newline="") as handle:
            written = 0
            # A key gets as many prompt rows as it has reference rows, so every sample
            # made from the output has a reference row to pair with.
            left = {key: len(units[key]) for key in kept}
            for row in prompts:
                if left.get(row[args.key], 0) > 0:
                    left[row[args.key]] -= 1
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
    except OSError as error:
        _fail(f"cannot write {args.out}: {error.strerror}")

    before, rows_before = shares(units)
    after, rows_after = shares(kept)
    print(f"{'form':16}{'samples':>9}{'target':>9}{'reference':>11}{'kept share':>12}{'after':>9}", file=sys.stderr)
    for name in forms:
        print(f"{name:16}{100 * sample_share[name]:8.2f}%{100 * targets[name]:8.2f}%{100 * before[name]:10.2f}%"
              f"{100 * keep[name]:11.1f}%{100 * after[name]:8.2f}%", file=sys.stderr)
    missing = len(wanted) - len(units)
    print(f"prompts: {len(prompts)} rows, {len(wanted)} keys; without a reference row: {missing} keys",
          file=sys.stderr)
    print(f"reference rows: {rows_before} before, {rows_after} after; prompt rows written: {written}", file=sys.stderr)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
