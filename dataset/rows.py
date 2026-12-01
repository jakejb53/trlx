"""Row-level operations: shuffle, split, sample, mix, filter.

Every function takes and returns lists of dicts and never mutates its input.
Randomness always goes through an explicit seed so runs are reproducible.
"""

import random

from dataset.fields import compile_expression, evaluate
from dataset.io import DatasetError
from dataset.progress import stage


# Groups rows by exact `key` value, in first-occurrence order, each group in
# input order. Shared by --key of shuffle and split, so both mean the same rows.
def _groups(rows, key):
    groups = {}
    for i, row in enumerate(rows):
        if key not in row:
            raise DatasetError(f"--key {key}: row {i} has no column '{key}'")
        try:
            groups.setdefault(row[key], []).append(row)
        except TypeError:
            # Lists and dicts cannot be dict keys; exact-match needs a scalar.
            raise DatasetError(
                f"--key {key}: row {i} value is {type(row[key]).__name__}; the key column must hold scalars"
            )
    return list(groups.values())


# Seeded Fisher-Yates over a copy; the same seed always yields the same order.
# With `key`, the groups of equal key value are shuffled instead of the rows:
# a group's rows stay adjacent and in input order.
def shuffle(rows, seed, key=None, *, progress=None):
    with stage(progress, "shuffling rows"):
        if key is None:
            out = list(rows)
            random.Random(seed).shuffle(out)
            return out
        groups = _groups(rows, key)
        random.Random(seed).shuffle(groups)
        return [row for group in groups for row in group]


# Resolves --n or --fraction to a row count. Exactly one must be given.
def _count(total, n, fraction):
    if (n is None) == (fraction is None):
        raise DatasetError("give exactly one of --n and --fraction: use --n for a row count or "
                           "--fraction for a share of the input (e.g. --fraction 0.9); "
                           "selected rows go to --out and the remainder to --rest")
    if n is not None:
        if n < 0 or n > total:
            raise DatasetError(f"--n {n} is outside 0..{total} (the input has {total} rows)")
        return n
    if not 0.0 <= fraction <= 1.0:
        raise DatasetError(f"--fraction {fraction} is outside 0.0..1.0; "
                           "use a proportion such as --fraction 0.9 for 90%, not a percentage")
    return round(total * fraction)


# First `count` rows to the first side, remainder to the second, in file order.
# With `key`, rows are grouped by exact key value in first-occurrence order and
# whole groups go to the first side until it holds at least `count` rows, so
# equal keys never straddle the split. The first side may exceed `count`.
def split(rows, n=None, fraction=None, key=None, *, progress=None):
    with stage(progress, "splitting rows", total=len(rows), unit="rows") as activity:
        count = _count(len(rows), n, fraction)
        if key is None:
            first, rest = list(rows[:count]), list(rows[count:])
            activity.update(len(rows))
            return first, rest
        first, rest = [], []
        for group in _groups(rows, key):
            if len(first) < count:
                first.extend(group)
            else:
                rest.extend(group)
            activity.advance(len(group))
        return first, rest


# Random sample of n rows with a seed, or the first n with head=True.
# Random sampling keeps input order among the chosen rows.
def sample(rows, n, seed=None, head=False, *, progress=None):
    with stage(progress, "sampling rows"):
        if (seed is None) == (not head):
            raise DatasetError("give exactly one of --seed and --head: use --seed 42 for a reproducible "
                               "random sample, or --head to take the first --n rows in input order")
        if n < 0 or n > len(rows):
            raise DatasetError(f"--n {n} is outside 0..{len(rows)} (the input has {len(rows)} rows)")
        if head:
            return list(rows[:n])
        chosen = sorted(random.Random(seed).sample(range(len(rows)), n))
        return [rows[i] for i in chosen]


# Concatenates sources in order, taking a seeded random fraction of each.
# `sources` is a list of (rows, fraction). One RNG is shared across sources so
# the whole mix is reproducible from one seed.
def mix(sources, seed, *, progress=None):
    with stage(progress, "mixing datasets", unit="sources") as activity:
        rng = random.Random(seed)
        out = []
        for i, (rows, fraction) in enumerate(sources):
            if not 0.0 <= fraction <= 1.0:
                raise DatasetError(f"--fractions value {fraction} for input {i + 1} is outside 0.0..1.0; "
                                   "use proportions (e.g. 0.2 for 20%), one per input in input order")
            count = round(len(rows) * fraction)
            chosen = sorted(rng.sample(range(len(rows)), count))
            out.extend(rows[j] for j in chosen)
            activity.advance()
        return out


# The set of `key` values in `rows`, for filter's --exclude. `source` names the
# file in errors.
def key_values(rows, key, source):
    try:
        return {row[key] for row in rows}
    except KeyError:
        raise DatasetError(f"--exclude {source}: a row has no column '{key}' (--key)")
    except TypeError:
        raise DatasetError(f"--exclude {source}: column '{key}' (--key) must hold scalars")


# Keeps rows for which every --where expression is truthy and every
# --max-length column is within its limit. Length is characters for strings
# and items for lists; other types are an error naming the row.
# With `exclude`, a row is also dropped when its `key` value occurs in that set
# (key_values' result for the --exclude file).
def filter_rows(rows, wheres=(), max_lengths=(), *, key=None, exclude=None, progress=None):
    with stage(progress, "filtering rows", total=len(rows), unit="rows") as activity:
        compiled = [(expr, compile_expression(expr)) for expr in wheres]
        out = []
        for i, row in enumerate(rows):
            keep = True
            if exclude is not None:
                if key not in row:
                    raise DatasetError(f"--key {key}: row {i} has no column '{key}'")
                try:
                    keep = row[key] not in exclude
                except TypeError:
                    raise DatasetError(
                        f"--key {key}: row {i} value is {type(row[key]).__name__}; the key column must hold scalars"
                    )
            for column, limit in max_lengths:
                if column not in row:
                    raise DatasetError(f"--max-length {column}={limit}: row {i} has no column '{column}'")
                value = row[column]
                if not isinstance(value, (str, list)):
                    raise DatasetError(
                        f"--max-length {column}={limit}: row {i} column is {type(value).__name__}, "
                        "expected a string or list"
                    )
                if len(value) > limit:
                    keep = False
                    break
            if keep and compiled:
                for expr, code in compiled:
                    if not evaluate(code, expr, row, i):
                        keep = False
                        break
            if keep:
                out.append(row)
            activity.advance()
        return out
