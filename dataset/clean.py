"""Cleanup repairs that work on one text: the rules `dataset clean` can apply.

`scripts/clean_text.py` cleans a whole corpus file and owns the rules that drop
a line or need the file. The repairs here change characters inside a text and
drop nothing, so they can also be applied to a column of saved rows. The script
imports them from this module: a text cleaned here and a corpus cleaned there
get the same form.
"""

import collections
import re

from dataset import prose
from dataset.io import DatasetError
from dataset.progress import stage

# Repairs taken from the shared prose checks, as (rule, item, check), in the
# order they are applied. Footnote numbers go first: removing one after a comma
# ("about),10 the") also restores the space the comma rule would otherwise have
# to insert. The quote repairs go last and in this order: the space repair
# reads the direction of a curly quote from its glyph, which the character
# repair then replaces. `item` names the defect within its rule, for counts.
PROSE_REPAIRS = (
    ("footnote-number", "footnote number", prose.FOOTNOTE_NUMBERS),
    ("ellipsis", "ellipsis character", prose.ELLIPSIS_CHARACTER),
    ("ellipsis", "spaced dots", prose.SPACED_DOTS),
    ("ellipsis", "space before an ellipsis", prose.ELLIPSIS_SPACE),
    ("bullet", "bullet", prose.BULLETS),
    ("url", "web address", prose.URLS),
    ("tag", "markup tag", prose.TAGS),
    ("comma-space", "comma without a space", prose.COMMA_SPACE),
    ("quote-space", "whitespace inside quotation marks", prose.SPACED_QUOTES),
    ("quote-char", None, prose.QUOTE_VARIANTS),
)

# The rules `dataset clean` accepts, in the order they run.
RULES = tuple(dict.fromkeys(rule for rule, _, _ in PROSE_REPAIRS)) + ("whitespace", "blank-lines")

# A run of ordinary spaces, tabs, and every Unicode space variant (category
# Zs): non-breaking, thin, em, ideographic, and the rest. They look alike but
# are distinct characters to a tokenizer.
SPACES = re.compile("[ \t   -   　]+")


# Each run of spaces in `line` with what replaces it: one ordinary space, or
# nothing at either edge of the line. The single definition of the whitespace
# rule, for the repair and for the counts.
def _space_runs(line):
    for match in SPACES.finditer(line):
        edge = match.start() == 0 or match.end() == len(line)
        yield match, "" if edge else " "


# Turn each run of spaces, tabs, and space variants into one ordinary space,
# and into nothing at either edge of the line. A lone ordinary space between
# words is already correct and is not counted. One record per changed line
# keeps the dry run readable for text typed with two spaces after each stop.
def collapse_spaces(line, records):
    runs, out, last = 0, [], 0
    for match, result in _space_runs(line):
        if match.group(0) != result:
            runs += 1
        out.append(line[last:match.start()])
        out.append(result)
        last = match.end()
    out.append(line[last:])
    if runs:
        records.append(("whitespace", f"{runs} run{'' if runs == 1 else 's'}", ""))
    return "".join(out)


# Collapse runs of blank lines so no three newlines are consecutive. `lines`
# holds (line number, text). A run between two text lines keeps one blank line;
# a run touching either end of the file has one fewer newline per blank line,
# so it keeps two.
def collapse_blank_lines(lines, records):
    out = []
    i = 0
    while i < len(lines):
        if lines[i][1]:
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < len(lines) and not lines[j][1]:
            j += 1
        bounded = i > 0 and j < len(lines)
        allowed = 1 if bounded else 2
        if j - i > allowed:
            extra = 1 if bounded else 0
            records.append((lines[i + allowed][0], "blank-lines",
                            "\\n" * (j - i + extra), "\\n" * (allowed + extra)))
        out.extend(lines[i:min(j, i + allowed)])
        i = j
    return out


# The item a replaced quotation character belongs to.
def _quote_item(character):
    if character in "“”":
        return "curly double quote"
    if character in "‘’":
        return "curly single quote"
    return "other quotation character"


# The item of one whitespace run that the rule changes.
def _space_item(match, line):
    if match.end() == len(line):
        return "trailing spaces"
    if set(match.group(0)) == {" "}:
        return "run of spaces"
    return "other space character"


# A character that is in no text: private-use, which the corpus cleanup deletes.
def _edge_mark(line):
    return next(chr(code) for code in range(0xE000, 0xF900) if chr(code) not in line)


# Applies the selected prose repairs to one line and counts each replacement
# under (rule, item). Ranges are replaced right to left so offsets stay valid.
# `first` and `last` say that the line starts or ends the text. A text is cut
# out of something longer, so its start is not the start of a line and its end
# is not the end of one: a completion that begins `" said he` begins with a
# closing quote. A rule that reads a line edge (a quote that opens a line, a
# bullet, a number that ends a line) has no evidence there. The edge is
# therefore held by a mark that is neither a space nor a letter, and no repair
# is made that includes it.
def _repair_line(line, rules, counts, first=False, last=False):
    mark = _edge_mark(line) if first or last else ""
    line = (mark if first else "") + line + (mark if last else "")
    for rule, item, check in PROSE_REPAIRS:
        if rule not in rules:
            continue
        for start, end in reversed(check.find(line)):
            if mark and mark in line[start:end]:
                continue
            counts[(rule, item or _quote_item(line[start]))] += 1
            line = line[:start] + check.fix(line[start:end]) + line[end:]
    return line.replace(mark, "") if mark else line


# Applies `rules` to one text and returns (text, counts), counts keyed by
# (rule, item). Whitespace at the start and at the end of the text is kept: in
# a completion it is the separator after the prompt. Whitespace at the start of
# a line belongs to the corpus rule `leading-space`, which is not applied here,
# so it is kept too; a line of whitespace only is treated as trailing spaces.
def clean_text(text, rules):
    unknown = [rule for rule in rules if rule not in RULES]
    if unknown:
        raise DatasetError(f"--rule {unknown[0]}: not a rule dataset clean can apply; choose from {', '.join(RULES)}")
    counts = collections.Counter()
    start = len(text) - len(text.lstrip())
    end = max(start, len(text.rstrip()))
    lines = []
    source = text[start:end].split("\n")
    for number, line in enumerate(source):
        stripped = line.lstrip()
        lead = line[:len(line) - len(stripped)] if stripped else ""
        body = _repair_line(line[len(lead):], rules, counts, first=number == 0, last=number == len(source) - 1)
        if "whitespace" in rules:
            out, last = [], 0
            for match, result in _space_runs(body):
                if match.group(0) != result:
                    counts[("whitespace", _space_item(match, body))] += 1
                out.append(body[last:match.start()])
                out.append(result)
                last = match.end()
            out.append(body[last:])
            body = "".join(out)
        lines.append(lead + body)
    if "blank-lines" in rules:
        records = []
        # The interior starts and ends with text, so every run here lies between two text lines.
        lines = [line for _, line in collapse_blank_lines(list(enumerate(lines, 1)), records)]
        if records:
            counts[("blank-lines", "three or more newlines")] += len(records)
    return text[:start] + "\n".join(lines) + text[end:], counts


# `dataset clean`: copies of `rows` with `rules` applied to `column`, and the
# totals per rule as {rule: (rows changed, changes)}. No row is dropped.
def clean_rows(rows, column, rules, *, progress=None):
    if not rules:
        raise DatasetError(f"give at least one --rule; choose from {', '.join(RULES)}")
    changed, changes, out = collections.Counter(), collections.Counter(), []
    with stage(progress, f"cleaning {column}", total=len(rows), unit="rows") as activity:
        for i, row in enumerate(rows):
            if column not in row:
                raise DatasetError(f"--column {column}: row {i} has no column '{column}'")
            if not isinstance(row[column], str):
                raise DatasetError(f"--column {column}: row {i} value is {type(row[column]).__name__}; "
                                   "the column must hold text")
            text, counts = clean_text(row[column], rules)
            for rule in {rule for rule, _ in counts}:
                changed[rule] += 1
            for (rule, _), count in counts.items():
                changes[rule] += count
            out.append({**row, column: text})
            activity.advance()
    return out, {rule: (changed[rule], changes[rule]) for rule in RULES if rule in rules}
