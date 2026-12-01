"""The completion cut (SPEC 2.12): one text cut to a token limit at a sentence end.

Defined once for `trlx kto`, which cuts every sampled completion, for
`dataset continuations`, which cuts the human text after a prompt, and for
`dataset cut`, which cuts a column of saved rows. Rows from all three must end
by the same rule, or the way a row ends would mark its source.
"""

import re

from dataset.cpt import CHARS_PER_TOKEN
from dataset.io import DatasetError
from dataset.progress import stage


# The cut (SPEC 2.12). A sentence end is taken only within this share of the
# limit before it, so no cut leaves a row shorter than 80% of the minimum.
_CUT_WINDOW = 0.2
# A sentence end: terminal punctuation and any closing quotes or brackets, then
# either the end of the line or whitespace and the start of a new sentence. The
# lookahead is why sampling must run past the minimum (config._generation).
_SENTENCE_END = re.compile(r"""[.!?]["'”’)\]]*(?=(?P<line>[ \t]*\n)|[ \t]+[A-Z“"‘'(\[])""")
# The run of letters, digits, and dots directly before a period.
_WORD_BEFORE = re.compile(r"[A-Za-z0-9.]+$")
# A period after one of these does not end a sentence when more text follows on the line.
_ABBREVIATIONS = frozenset(
    "Mr Mrs Ms Dr St Prof Sr Jr vs etc e.g i.e Mt Gen Col Capt Lt Rev No Vol Fig cf ca pp p".split())


# The sentence ends of `text` at or before `limit`, as end offsets in order. A
# period is not a sentence end after an ellipsis, an abbreviation, or an initial
# when the line continues ("J.P. Morgan"), nor after a number that starts a line
# ("4. The Model" is a list item; "in 1690." is a sentence).
def _sentence_ends(text, limit):
    ends = []
    for match in _SENTENCE_END.finditer(text):
        if match.end() > limit:
            break
        if text[match.start()] == ".":
            word = _WORD_BEFORE.search(text, max(0, match.start() - 40), match.start())
            word = word[0] if word else ""
            last = word.rsplit(".", 1)[-1]
            if match["line"] is None:
                if text[match.start() - 1:match.start()] in (".", "…"):
                    continue
                if word in _ABBREVIATIONS or last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha()):
                    continue
            if word.isdigit() and not text[:match.start() - len(word)].rpartition("\n")[2].strip():
                continue
        ends.append(match.end())
    return ends


# The double quotation still open at offset `cut`, within the paragraph that
# holds it: (offset of its opening mark, whether it closes later in the
# paragraph), or None. A closing mark with no opening mark is ignored, so one
# stray mark does not put the rest of its paragraph inside a quotation. Single
# quotes are not tracked: the closing one is also the apostrophe.
def _open_quotation(text, cut):
    start = text.rfind("\n", 0, cut) + 1
    end = text.find("\n", cut)
    rest = text[cut:len(text) if end < 0 else end]
    curly, straight = [], None
    for offset in range(start, cut):
        character = text[offset]
        if character == "“":
            curly.append(offset)
        elif character == "”" and curly:
            curly.pop()
        elif character == '"':
            straight = offset if straight is None else None
    found = []
    if curly:
        found.append((curly[0], "”" in rest))
    if straight is not None:
        found.append((straight, '"' in rest))
    return min(found) if found else None


# The fewest characters a cut text can have: the start of the cut window. A
# text shorter than this was not cut; it ended before the window.
def shortest_cut(min_tokens):
    limit = int(min_tokens * CHARS_PER_TOKEN)
    return limit - int(limit * _CUT_WINDOW)


# Cuts one non-blank completion to at most `min_tokens` estimated tokens and
# returns (text, kind), kind "whole", "sentence", or "word". In order of preference:
#   the last sentence end in the window that is outside a quotation;
#   the last sentence end in the window, when the quotation never closes or
#   opened before the window;
#   the last word boundary, when the window holds no sentence end.
# The window is the final _CUT_WINDOW share before the limit, so every cut row
# keeps at least 80% of the minimum. Text within the limit is returned whole.
def cut_completion(text, min_tokens):
    limit = int(min_tokens * CHARS_PER_TOKEN)
    if len(text) <= limit:
        return text, "whole"
    floor = shortest_cut(min_tokens)
    ends = [end for end in _sentence_ends(text, limit) if end >= floor]
    if ends:
        cut = ends[-1]
        quotation = _open_quotation(text, cut)
        if quotation is not None and quotation[1]:
            # Leave the whole quotation out rather than end the row inside it.
            before = [end for end in ends if end <= quotation[0]]
            if before:
                cut = before[-1]
        return text[:cut], "sentence"
    # A run-on sentence: end on a whole word. Text with no whitespace in the
    # window is not prose, and is cut at the limit so the row is not short.
    cut = limit
    if not text[limit].isspace():
        spaces = [offset for offset in range(floor, limit) if text[offset].isspace()]
        cut = spaces[-1] if spaces else limit
    return text[:cut].rstrip(), "word"


# `dataset cut`: copies of `rows` with the text in `column` cut to at most
# `max_tokens`, and the count of rows per cut kind. Text within the limit,
# blank text included, is kept as it is, so no row is dropped or lengthened.
def cut_rows(rows, column, max_tokens, *, progress=None):
    if max_tokens < 1:
        raise DatasetError(f"--max-tokens must be at least 1, got {max_tokens}")
    out, kinds = [], {"whole": 0, "sentence": 0, "word": 0}
    with stage(progress, f"cutting {column}", total=len(rows), unit="rows") as activity:
        for i, row in enumerate(rows):
            if column not in row:
                raise DatasetError(f"--column {column}: row {i} has no column '{column}'")
            if not isinstance(row[column], str):
                raise DatasetError(f"--column {column}: row {i} value is {type(row[column]).__name__}; "
                                   "the column must hold text")
            text, kind = cut_completion(row[column], max_tokens)
            kinds[kind] += 1
            out.append({**row, column: text})
            activity.advance()
    return out, kinds
