#!/usr/bin/env python3
"""Clean a plain UTF-8 text file before it is chunked into a training dataset.

Rules run in a fixed order, because each one changes what the next one sees:

  1. repair UTF-8 text that was mis-decoded as Windows-1252 or Latin-1
  2. delete non-ASCII symbols and invisible characters
  3. strip leading whitespace
  4. remove non-word bracketed groups
  5. repair prose defects shared with the RL rewards (dataset/prose.py):
     footnote numbers fused to text, the ellipsis character and spaced-out
     dots, bullets, web addresses, markup tags, a missing space after a comma,
     whitespace inside quotation marks, and quotation characters other than
     the ASCII " and '
  6. turn every space variant and tab into a space, collapse runs of spaces
     to one, and remove trailing spaces
  7. drop non-word lines
  8. drop short lines that do not end a sentence
  9. drop lines holding a defect that has no repair: malformed words, figure
     references, runs of capitals
 10. collapse three or more consecutive newlines to two

--dry-run writes nothing and prints each change as a short block: the
original line number and rule name, the text as it "was", and the text as it
will be "now". The rule 5 repairs show up to 40 characters of the line on each
side of the change, with carets under the part that changes.
"""
import argparse
import collections
import os
import re
import sys
import unicodedata

try:
    from dataset import prose
except ImportError:
    print("clean_text: cannot import dataset.prose; install this project (pip install .) "
          "or run from the repository root with PYTHONPATH=.", file=sys.stderr)
    sys.exit(1)

# Report order for the per-rule counts; also the complete set of rule names.
RULES = ("mojibake", "mojibake-unrepaired", "symbol", "leading-space",
         "nonword-bracket", "footnote-number", "ellipsis", "bullet", "url", "tag", "comma-space",
         "quote-space", "quote-char",
         "whitespace", "nonword-line", "short-line",
         "malformed-word-line", "figure-line", "caps-run-line", "blank-lines")

# Repairs taken from the shared prose checks, in the order they are applied.
# Footnote numbers go first: removing one after a comma ("about),10 the") also
# restores the space the comma rule would otherwise have to insert. The quote
# repairs go last and in this order: the space repair reads the direction of a
# curly quote from its glyph, which the character repair then replaces.
_PROSE_REPAIRS = (("footnote-number", prose.FOOTNOTE_NUMBERS), ("ellipsis", prose.ELLIPSIS_CHARACTER),
                  ("ellipsis", prose.SPACED_DOTS), ("ellipsis", prose.ELLIPSIS_SPACE),
                  ("bullet", prose.BULLETS), ("url", prose.URLS),
                  ("tag", prose.TAGS), ("comma-space", prose.COMMA_SPACE),
                  ("quote-space", prose.SPACED_QUOTES), ("quote-char", prose.QUOTE_VARIANTS))

# Shared prose checks that have no mechanical repair. A line still holding one
# of these defects after the repairs is dropped whole.
_UNREPAIRABLE = (("malformed-word-line", prose.REPEATED_LETTERS), ("malformed-word-line", prose.LONG_WORDS),
                 ("figure-line", prose.FIGURES), ("caps-run-line", prose.CAPS_RUNS))

# A repair is accepted only when the recovered character lies in one of these
# ranges: Latin-1 Supplement through Latin Extended-B, General Punctuation,
# Currency Symbols, Letterlike Symbols, and the byte-order mark. Genuine text
# such as an accented letter followed by curly quotes and a dash also forms
# valid UTF-8 byte sequences, but those decode outside these ranges.
_PLAUSIBLE = ((0x00A0, 0x024F), (0x2000, 0x206F), (0x20A0, 0x20CF), (0x2100, 0x214F), (0xFEFF, 0xFEFF))

# Non-ASCII characters in these Unicode categories are deleted: other symbols,
# maths symbols, and standalone modifier marks. ASCII symbols are never touched.
_SYMBOL_CATEGORIES = {"So", "Sm", "Sk"}
# Control, format, and private-use characters are deleted at any code point,
# except tab. Newlines never reach this test because input is split on them.
_INVISIBLE_CATEGORIES = {"Cc", "Cf", "Co"}

# A short line survives when it ends a sentence: terminal punctuation or a
# closing quotation mark.
_SENTENCE_END = (".", "!", "?", "…", '"', "'", "”", "’", "»")


# Map every character a mis-decoding could have produced back to its source
# byte. Latin-1 maps code points 0x80-0xFF to themselves, which also covers the
# five bytes Windows-1252 leaves undefined; Windows-1252 adds its own
# characters for the rest of 0x80-0x9F.
def _byte_table():
    table = {chr(code): code for code in range(0x80, 0x100)}
    for code in range(0x80, 0xA0):
        try:
            table[bytes([code]).decode("cp1252")] = code
        except UnicodeDecodeError:
            pass
    return table


_BYTES = _byte_table()


# Build a regex character class from the characters whose source byte lies in
# an inclusive range.
def _char_class(low, high):
    return "[" + "".join(re.escape(ch) for ch, byte in _BYTES.items() if low <= byte <= high) + "]"


# Only runs of two or more high-byte characters can hold a multi-byte sequence.
_RUN = re.compile(_char_class(0x80, 0xFF) + "{2,}")
# A UTF-8 lead byte followed by continuation bytes that survived repair: the
# shape of a damaged sequence that cannot be recovered. Genuine text such as an
# accented letter before a curly quote has the same shape, so this is reported
# and never changed.
_FRAGMENT = re.compile(_char_class(0xC2, 0xF4) + _char_class(0x80, 0xBF) + "+")
# Fast test for lines that need no character filtering.
_NOT_PLAIN = re.compile(r"[^\x20-\x7e\t]")
# Innermost round or square bracket group with its surrounding spaces.
_BRACKET = re.compile(r"(?P<pre>[ \t]*)(?P<group>\([^()]*\)|\[[^\[\]]*\])(?P<post>[ \t]*)")
# A run of ordinary spaces, tabs, and every Unicode space variant (category
# Zs): non-breaking, thin, em, ideographic, and the rest. They look alike but
# are distinct characters to a tokenizer.
_SPACES = re.compile("[ \t   -   　]+")
_DIGIT = re.compile(r"\d")
_WORD = re.compile(r"[^\W\d_]{2,}")


# Number of bytes in the UTF-8 sequence a lead byte announces; 1 for anything
# that cannot start a multi-byte sequence.
def _sequence_length(byte):
    if byte is None:
        return 1
    if 0xC2 <= byte <= 0xDF:
        return 2
    if 0xE0 <= byte <= 0xEF:
        return 3
    if 0xF0 <= byte <= 0xF4:
        return 4
    return 1


# Whether a recovered character is one Western text actually contains.
def _plausible(ch):
    code = ord(ch)
    return any(low <= code <= high for low, high in _PLAUSIBLE)


# One left-to-right pass over a run: replace each character sequence whose
# source bytes decode exactly as one plausible UTF-8 character.
def _decode_pass(run):
    out = []
    i = 0
    while i < len(run):
        size = _sequence_length(_BYTES.get(run[i]))
        chunk = run[i:i + size]
        if size > 1 and len(chunk) == size:
            raw = [_BYTES.get(ch) for ch in chunk]
            if None not in raw:
                try:
                    decoded = bytes(raw).decode("utf-8")
                except UnicodeDecodeError:
                    decoded = None
                if decoded is not None and _plausible(decoded):
                    out.append(decoded)
                    i += size
                    continue
        out.append(run[i])
        i += 1
    return "".join(out)


# Repair a run to a fixed point so text mis-decoded more than once is fully
# recovered. Every successful pass shortens the run, so this terminates.
def _repair_run(run):
    while True:
        fixed = _decode_pass(run)
        if fixed == run:
            return run
        run = fixed


# Repair mis-decoded sequences in a line and report fragments that remain.
def _repair(line, records):
    def replace(match):
        fixed = _repair_run(match.group(0))
        if fixed != match.group(0):
            records.append(("mojibake", match.group(0), fixed))
        return fixed

    line = _RUN.sub(replace, line)
    for match in _FRAGMENT.finditer(line):
        records.append(("mojibake-unrepaired", match.group(0), ""))
    return line


# Whether a character is deleted by the symbol rule.
def _deleted(ch):
    if ch == "\t":
        return False
    category = unicodedata.category(ch)
    return category in _INVISIBLE_CATEGORIES or (ord(ch) > 0x7F and category in _SYMBOL_CATEGORIES)


# Delete symbols and invisible characters, one record per deleted character.
# Invisible characters are reported by code point only so the record stays
# readable in a terminal.
def _strip_symbols(line, records):
    if not _NOT_PLAIN.search(line):
        return line
    kept = []
    for ch in line:
        if _deleted(ch):
            label = f"U+{ord(ch):04X}"
            records.append(("symbol", f"{label} {ch}" if ch.isprintable() else label, ""))
        else:
            kept.append(ch)
    return "".join(kept)


# A piece of text is a non-word when it has a digit and no word of two or more
# letters: page references, footnote markers, arithmetic, bare numbers.
def _nonword(text):
    return bool(_DIGIT.search(text)) and not _WORD.search(text)


# Remove non-word bracket groups, innermost first, repeating because removing
# an inner group can leave its enclosing group a non-word.
def _strip_brackets(line, records):
    def replace(match):
        group = match.group("group")
        if not _nonword(group[1:-1]):
            return match.group(0)
        records.append(("nonword-bracket", group, ""))
        following = match.string[match.end():match.end() + 1]
        # Leave no space at a line edge or before closing punctuation;
        # elsewhere keep exactly one side's spacing so words stay separated.
        if match.start() == 0 or not following or following in ".,;:!?":
            return ""
        return match.group("pre") or match.group("post")

    while True:
        cleaned = _BRACKET.sub(replace, line)
        if cleaned == line:
            return line
        line = cleaned


# A defect with up to 40 characters of its line on each side, and where the
# defect sits in that shown text as (offset, length), for the caret line.
def _excerpt(line, start, end):
    before, defect = line[max(0, start - 40):start], line[start:end]
    return before, defect, line[end:end + 40], (len(_show(before)), max(1, len(_show(defect))))


# Whether the line holds a defect that has no repair. Records the first one
# found, shown in its surrounding text; the caller drops the line.
def _unrepairable(line, records):
    for rule, check in _UNREPAIRABLE:
        found = check.find(line)
        if found:
            before, defect, after, mark = _excerpt(line, *found[0])
            records.append((rule, before + defect + after, "(line removed)", mark))
            return True
    return False


# Apply each shared prose repair, one record per replacement. Ranges are
# replaced right to left so earlier offsets stay valid; records keep reading order.
def _repair_prose(line, records):
    for rule, check in _PROSE_REPAIRS:
        changes = []
        # Context is taken from the line as this rule found it, so one record
        # never shows another's replacement already applied.
        source = line
        for start, end in reversed(check.find(line)):
            replacement = check.fix(line[start:end])
            # A defect such as "10." says nothing alone, so the record shows the
            # text before and after the repair, in its surrounding text.
            before, defect, after, mark = _excerpt(source, start, end)
            changes.append((rule, before + defect + after, before + replacement + after, mark))
            line = line[:start] + replacement + line[end:]
        records.extend(reversed(changes))
    return line


# Turn each run of spaces, tabs, and space variants into one ordinary space,
# and into nothing at either edge of the line. A lone ordinary space between
# words is already correct and is not counted. One record per changed line
# keeps the dry run readable for text typed with two spaces after each stop.
def _collapse_spaces(line, records):
    runs = 0

    def replace(match):
        nonlocal runs
        edge = match.start() == 0 or match.end() == len(match.string)
        result = "" if edge else " "
        if match.group(0) != result:
            runs += 1
        return result

    cleaned = _SPACES.sub(replace, line)
    if runs:
        records.append(("whitespace", f"{runs} run{'' if runs == 1 else 's'}", ""))
    return cleaned


# Apply the per-line rules. Returns the cleaned line, or None when the line is
# dropped. A blank line is always kept here; runs of them are collapsed later.
def _clean_line(line, minimum, records):
    line = _strip_symbols(_repair(line, records), records)
    stripped = line.lstrip()
    if stripped != line:
        records.append(("leading-space", repr(line[:len(line) - len(stripped)]), ""))
        line = stripped
    if not line:
        return line
    debracketed = _strip_brackets(line, records)
    if debracketed != line and not debracketed.strip():
        # Bracket removal emptied the line: drop it instead of leaving a
        # blank line that would read as a paragraph break.
        return None
    # Spaces are normalised after every deletion that can leave a gap and
    # before the length test, so that test measures the final line.
    line = _collapse_spaces(_repair_prose(debracketed, records), records)
    if _nonword(line):
        records.append(("nonword-line", line, ""))
        return None
    if len(line) < minimum and not line.endswith(_SENTENCE_END):
        records.append(("short-line", line, ""))
        return None
    if _unrepairable(line, records):
        return None
    return line


# Collapse runs of blank lines so no three newlines are consecutive. A run
# between two text lines keeps one blank line; a run touching either end of
# the file has one fewer newline per blank line, so it keeps two.
def _collapse_blank_lines(lines, records):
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


# Clean a whole text. Returns the cleaned text and every change as
# (original line number, rule, removed, replacement).
def clean(text, minimum):
    records = []
    kept = []
    for number, line in enumerate(text.replace("\r\n", "\n").split("\n"), 1):
        changes = []
        cleaned = _clean_line(line, minimum, changes)
        records.extend((number, *change) for change in changes)
        if cleaned is not None:
            kept.append((number, cleaned))
    kept = _collapse_blank_lines(kept, records)
    return "\n".join(line for _, line in kept), records


# Make record text safe for one tab-separated line: tabs, newlines, and other
# non-printable characters are shown as escapes.
def _show(text):
    return "".join(ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii") for ch in text)


# Stop with a readable message and a nonzero exit code, never a traceback.
def _fail(message):
    print(f"clean_text: {message}", file=sys.stderr)
    sys.exit(1)


# Validate a non-negative integer argument.
def _limit(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer")
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


# Parse arguments, clean the input, then either print the dry-run records or
# write the output. Per-rule counts go to stderr in both modes.
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", metavar="INPUT", help="plain UTF-8 text file to clean")
    parser.add_argument("--out", metavar="OUTPUT", help="cleaned text file; required unless --dry-run")
    parser.add_argument("--min-line-chars", metavar="N", type=_limit, required=True,
                        help="drop a line shorter than N characters unless it ends a sentence")
    parser.add_argument("--dry-run", action="store_true",
                        help="write nothing; print one record per change to stdout")
    parser.add_argument("--force", action="store_true", help="replace an existing OUTPUT")
    args = parser.parse_args()

    # Validate the destination before reading so a refused run does no work.
    if not args.dry_run:
        if args.out is None:
            parser.error("--out is required unless --dry-run is given")
        if os.path.lexists(args.out) and not args.force:
            _fail(f"{args.out} already exists; it would be replaced. Pass --force to replace it.")

    try:
        with open(args.input, "rb") as handle:
            raw = handle.read()
    except OSError as error:
        _fail(f"cannot read {args.input}: {error.strerror}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        _fail(f"{args.input}: invalid UTF-8 at byte offset {error.start}")

    cleaned, records = clean(text, args.min_line_chars)

    if args.dry_run:
        # Blank-line records are produced after the per-line pass; a stable
        # sort restores line order while keeping each line's rule order.
        records.sort(key=lambda record: record[0])
        sys.stdout.reconfigure(errors="backslashreplace")
        try:
            for number, rule, removed, replacement, *mark in records:
                print(f"line {number}  {rule}")
                print(f"    was:  {_show(removed)}")
                if mark:
                    print(" " * (10 + mark[0][0]) + "^" * mark[0][1])
                print(f"    now:  {_show(replacement) if replacement else '(removed)'}")
                print()
            sys.stdout.flush()
        except BrokenPipeError:
            # The reader (for example head) closed the pipe; that is not an error.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    else:
        try:
            with open(args.out, "w", encoding="utf-8", newline="") as handle:
                handle.write(cleaned)
        except OSError as error:
            _fail(f"cannot write {args.out}: {error.strerror}")

    counts = collections.Counter(record[1] for record in records)
    for rule in RULES:
        print(f"{rule}: {counts[rule]}", file=sys.stderr)
    print("dry run: nothing written" if args.dry_run else f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
