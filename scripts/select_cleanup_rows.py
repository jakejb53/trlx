#!/usr/bin/env python3
"""Select rows that each teach one cleanup rule, for a dataset of before/after pairs.

Each row of the JSONL input is checked with the rules of `dataset clean`
(dataset/clean.py). A row is eligible for a rule when that rule alone changes
its text, and makes at most --max-changes changes. A trainer that scores a row
as one number learns from the rule with the most changes in the row and stops
learning from the row when that rule is learned; one rule per row and few
changes per row keep every rule learning.

A row that holds an item named with --exclude-item is eligible for no rule.

For each rule, --per-rule rows are selected, or every eligible row when there
are fewer. The rows are divided over the items of the rule (for `ellipsis`:
the ellipsis character, spaced dots, a space before an ellipsis), the rarest
item first. Where an item has more rows than its share, they are taken evenly
spaced through the input, not from its start: an input in corpus order has
neighbouring rows from the same text.

The selection is deterministic. Selected rows are written unchanged, in input
order. The count per rule and item goes to stderr.
"""
import argparse
import collections
import json
import os
import sys

try:
    from dataset import clean
    from dataset.io import DatasetError
except ImportError:
    print("select_cleanup_rows: cannot import dataset.clean; install this project (pip install .) "
          "or run from the repository root with PYTHONPATH=.", file=sys.stderr)
    sys.exit(1)


# Stop with a readable message and a nonzero exit code, never a traceback.
def _fail(message):
    print(f"select_cleanup_rows: {message}", file=sys.stderr)
    sys.exit(1)


# `count` entries of `pool`, evenly spaced; `pool` is in input order.
def _spaced(pool, count):
    return list(pool) if len(pool) <= count else [pool[j * len(pool) // count] for j in range(count)]


# The rows selected for one rule, from `eligible`: {row index: counts}, where
# counts are keyed by (rule, item). The rarest item gets its share first, so a
# common item cannot use up the rows of the rule.
def _select_rule(eligible, per_rule):
    if len(eligible) <= per_rule:
        return sorted(eligible)
    item_rows = collections.Counter(item for counts in eligible.values() for item in counts)
    items = sorted(item_rows, key=lambda item: (item_rows[item], item))
    chosen = set()
    for position, item in enumerate(items):
        share = -(-(per_rule - len(chosen)) // (len(items) - position))
        pool = [i for i in sorted(eligible) if item in eligible[i] and i not in chosen]
        chosen.update(_spaced(pool, share))
    # An item with fewer rows than its share leaves places; any eligible row fills them.
    rest = [i for i in sorted(eligible) if i not in chosen]
    chosen.update(_spaced(rest, per_rule - len(chosen)))
    return sorted(chosen)


# The selected row indices per rule. `inventory` holds one counts mapping per row.
# A row that holds an item named in `excluded` is eligible for no rule: its
# pair would teach that item's cleaned form.
def select(inventory, rules, per_rule, max_changes, excluded=()):
    selected = {}
    for rule in clean.RULES:
        if rule not in rules:
            continue
        eligible = {i: counts for i, counts in enumerate(inventory)
                    if counts and {owner for owner, _ in counts} == {rule} and sum(counts.values()) <= max_changes
                    and not any(item in excluded for _, item in counts)}
        selected[rule] = (_select_rule(eligible, per_rule), eligible)
    return selected


# Prints rows and changes per rule and item: selected and eligible.
def report(selected):
    print(f"{'rule':14}{'item':36}{'selected':>9}{'eligible':>9}{'changes':>9}", file=sys.stderr)
    total = 0
    for rule, (chosen, eligible) in selected.items():
        total += len(chosen)
        changes = sum(sum(eligible[i].values()) for i in chosen)
        print(f"{rule:14}{'(all)':36}{len(chosen):9}{len(eligible):9}{changes:9}", file=sys.stderr)
        in_set = collections.Counter(item for i in chosen for _, item in eligible[i])
        available = collections.Counter(item for counts in eligible.values() for _, item in counts)
        if len(available) > 1:
            for item, rows in sorted(available.items(), key=lambda entry: -entry[1]):
                print(f"{'':14}{item:36}{in_set[item]:9}{rows:9}", file=sys.stderr)
    print(f"selected {total} rows", file=sys.stderr)


# Validate a positive integer argument.
def _positive(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer")
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or greater")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", metavar="INPUT", help="JSONL dataset to select from")
    parser.add_argument("--out", metavar="OUTPUT", required=True, help="JSONL file for the selected rows")
    parser.add_argument("--rule", action="append", required=True, metavar="NAME", choices=clean.RULES,
                        help="cleanup rule to select rows for; repeatable; a rule of dataset clean")
    parser.add_argument("--per-rule", type=_positive, required=True, metavar="ROWS",
                        help="rows to select for each rule; a rule with fewer eligible rows gives all of them")
    parser.add_argument("--max-changes", type=_positive, required=True, metavar="N",
                        help="a row is eligible only when its rule makes at most N changes in it")
    parser.add_argument("--exclude-item", action="append", default=[], metavar="NAME",
                        help="a row that holds this item is not eligible; repeatable; item names are those "
                             "of the report, for example 'spaced dots'")
    parser.add_argument("--column", default="completion", metavar="COLUMN",
                        help="text column the rules are checked on; default: completion")
    parser.add_argument("--force", action="store_true", help="replace an existing OUTPUT")
    args = parser.parse_args()

    # Validate the destination before reading so a refused run does no work.
    if os.path.lexists(args.out) and not args.force:
        _fail(f"{args.out} already exists; it would be replaced. Pass --force to replace it.")
    try:
        with open(args.input, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    except OSError as error:
        _fail(f"cannot read {args.input}: {error.strerror}")
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        _fail(f"{args.input}: not a UTF-8 JSONL file: {error}")

    inventory = []
    for number, row in enumerate(rows, 1):
        text = row.get(args.column) if isinstance(row, dict) else None
        if not isinstance(text, str):
            _fail(f"{args.input}: row {number}: column '{args.column}' must hold text")
        try:
            # A blank text has nothing to clean and cannot teach a rule.
            inventory.append(clean.clean_text(text, args.rule)[1] if text.strip() else {})
        except DatasetError as error:
            _fail(str(error))
    # An item name that occurs in no row is a typing error, not a filter that matched nothing.
    known = {item for counts in inventory for _, item in counts}
    for name in args.exclude_item:
        if name not in known:
            _fail(f"--exclude-item {name!r}: no row holds such an item; items found: {', '.join(sorted(known))}")
    selected = select(inventory, args.rule, args.per_rule, args.max_changes, set(args.exclude_item))
    chosen = sorted(i for rows_of_rule, _ in selected.values() for i in rows_of_rule)
    if not chosen:
        _fail("no row is changed by exactly one of the rules within --max-changes")
    try:
        with open(args.out, "w", encoding="utf-8", newline="") as handle:
            for i in chosen:
                handle.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    except OSError as error:
        _fail(f"cannot write {args.out}: {error.strerror}")
    report(selected)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
