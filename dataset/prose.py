"""Prose defects shared by corpus cleanup and RL rewards.

Each Check finds the character ranges of one kind of defect. A Check with a
mechanical repair also has `fix`, mapping the matched text to its replacement;
cleanup applies it, rewards only count and mark the ranges. Keeping both users
on these definitions means what is cleaned from a corpus and what is penalised
in generations cannot drift apart.
"""

import re
import unicodedata
from typing import Callable, NamedTuple, Optional


# One kind of defect. `find` returns [start, end] ranges in reading order.
class Check(NamedTuple):
    find: Callable[[str], list]
    fix: Optional[Callable[[str], str]] = None


# Ranges matched by each pattern, in reading order. A pattern with a group named
# "defect" reports only that group, so context needed to recognise the defect
# is neither marked nor replaced. A range overlapping an earlier one is dropped.
def _ranges(*patterns):
    def find(text):
        found = sorted(list(match.span("defect") if "defect" in pattern.groupindex else match.span())
                       for pattern in patterns for match in pattern.finditer(text))
        kept = []
        for start, end in found:
            if not kept or start >= kept[-1][1]:
                kept.append([start, end])
        return kept
    return find


# Ranges of single characters satisfying `wanted`.
def _characters(wanted):
    return lambda text: [[index, index + 1] for index, ch in enumerate(text) if wanted(ch)]


# Emoji skin-tone modifiers and regional indicators (two of which form a flag).
_EMOJI_MODIFIERS = range(0x1F3FB, 0x1F400)
_REGIONAL_INDICATORS = range(0x1F1E6, 0x1F200)


# Ranges of visible symbols whose first character satisfies `wanted`. Attached
# skin-tone modifiers, combining marks and variation selectors (Mn, Me), tag
# characters, and zero-width-joined symbols belong to the same symbol, and a
# regional-indicator pair is one flag, so 👍🏽 and 👨‍👩‍👧 are one hit each.
def _symbols(wanted):
    def find(text):
        found, i = [], 0
        while i < len(text):
            if not wanted(text[i]):
                i += 1
                continue
            start, i = i, i + 1
            if ord(text[start]) in _REGIONAL_INDICATORS and i < len(text) and ord(text[i]) in _REGIONAL_INDICATORS:
                i += 1
            while i < len(text):
                code = ord(text[i])
                if code in _EMOJI_MODIFIERS or 0xE0020 <= code <= 0xE007F or unicodedata.category(text[i]) in ("Mn", "Me"):
                    i += 1
                elif text[i] == "‍" and i + 1 < len(text) and wanted(text[i + 1]):
                    i += 2
                else:
                    break
            found.append([start, i])
        return found
    return find


_BULLET_CHARACTERS = set("•·‣⁃†‡§¶")

# Markup tags and navigation arrows such as <em>, </strong>, <<<, >>>. Deleting
# a tag leaves the text it enclosed.
TAGS = Check(_ranges(re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>|<<+|>>+")), lambda text: "")

# Seven or more of one letter in a row. Ordinary elongations ("Nooooo") stay
# legal; digits are exempt because a long number is not a malformed word.
REPEATED_LETTERS = Check(_ranges(re.compile(r"([^\W\d_])\1{6,}")))

# Letter sequences longer than 30.
LONG_WORDS = Check(_ranges(re.compile(r"[^\W\d_]{31,}")))

# Footnote-style digits fused to text. The defect is the digits, with a full stop
# directly after them when present ("personalities.10. And" -> "personalities. And"):
#   after sentence punctuation that follows a letter, closing bracket, or closing quote
#   after a closing quote that follows a non-space, so year forms (" ’69", "'90s") are left alone
#   directly after a word of three or more letters, and before a full stop ("roof3.")
#   up to three digits ending a line, after a closing quote or bracket and a space
# A bracketed reference or page number ("[6]", "[307]", "[Page 247]") is a defect
# anywhere, brackets included. A bracketed year ("[1945]") matches too.
# Decimals ("3.10") and short codes ("MP3.") do not match.
FOOTNOTE_NUMBERS = Check(_ranges(
    re.compile(r"(?<=[A-Za-z)\]”\"’'])[.,!?;:](?P<defect>\d{1,3}\.?)(?![\dA-Za-z])"),
    re.compile(r"(?<=\S)[”\"’'](?P<defect>\d{1,3}\.?)(?![\dA-Za-z])"),
    re.compile(r"[A-Za-z]{3,}(?P<defect>\d{1,3}\.)"),
    re.compile(r"(?<=[)\]”\"’'])(?P<defect>[ \t]\d{1,3})[ \t]*$", re.M),
    re.compile(r"\[(?:Page[ \t]+)?\d{1,4}\]")), lambda text: "")

# Straight and curly quotation marks side by side.
MIXED_QUOTES = Check(_ranges(re.compile(r"['\"][“”‘’]|[“”‘’]['\"]")))

# Three or more quotation marks of any kind in a row. Prose nests at most two
# ("’”"), so a longer run is never punctuation.
QUOTE_RUNS = Check(_ranges(re.compile(r"['\"“”‘’]{3,}")))

# Quotation characters that have an ASCII equivalent: curly and reversed quotes,
# primes, and the full-width and ornamental forms.
_DOUBLE_QUOTE_VARIANTS = "“”„‟″‶＂〝〞〟❝❞"
_SINGLE_QUOTE_VARIANTS = "‘’‛′‵＇❛❜"
_DOUBLE_QUOTES = '"' + _DOUBLE_QUOTE_VARIANTS
_SINGLE_QUOTES = "'" + _SINGLE_QUOTE_VARIANTS
_ANY_QUOTE = re.compile("[" + _DOUBLE_QUOTES + _SINGLE_QUOTES + "]")
# Marks that close a clause or bracket directly after a closing quote.
_AFTER_CLOSING_QUOTE = "—–-,.;:!?)"

# Quotation characters and apostrophes other than the ASCII " and '. The repair
# writes the ASCII character. Guillemets and the low mark "‚" are not here: in
# running text they also stand for dashes, arrows, letters, and commas, so they
# have no certain repair (UNREPAIRED_QUOTES).
QUOTE_VARIANTS = Check(
    _characters(lambda ch: ch in _DOUBLE_QUOTE_VARIANTS or ch in _SINGLE_QUOTE_VARIANTS),
    lambda text: '"' if text in _DOUBLE_QUOTE_VARIANTS else "'")


# A quotation mark with the blank run on each side of it. Returns (start of the
# blanks before, end of the blanks after, at a line start, at a line end); the
# two line flags ignore the blanks. A blank is any whitespace except a newline.
def _quote_surroundings(text, index):
    before = index
    while before > 0 and text[before - 1] != "\n" and text[before - 1].isspace():
        before -= 1
    after = index + 1
    while after < len(text) and text[after] != "\n" and text[after].isspace():
        after += 1
    return before, after, before == 0 or text[before - 1] == "\n", after == len(text) or text[after] == "\n"


# Whitespace inside quotation marks ("that.’ ”", "“ ‘He"). The defect is the
# whitespace on the inner side of the mark, and only where the text at the mark
# itself shows which side that is:
#   a quote at a line start opens, one at a line end closes
#   ” closes, also when a glyph is the only evidence; “ is not trusted the same
#   way, because texts print it for a closing mark ("course, “ Yogi agreed")
#   a double quote before a nested single quote and a letter opens; one after
#   sentence punctuation and a nested single quote closes
#   an opening glyph between "(" and whitespace opens; a straight quote there
#   does not count, because it also closes a quotation that ends in ":("
#   a single quote beside a double quote has that double quote's direction
# Any other spaced quote stays unmarked here: its direction would have to be
# inferred from the rest of the line, and a wrong repair is worse than none.
def _spaced_quotes(text):
    found = []
    for match in _ANY_QUOTE.finditer(text):
        index, mark = match.start(), match.group()
        before, after, line_start, line_end = _quote_surroundings(text, index)
        blank_before, blank_after = before < index, after > index + 1
        # The nearest characters beyond the blanks, "" at a line edge.
        previous = "" if line_start else text[before - 1]
        following = "" if line_end else text[after]
        second = text[after + 1] if after + 1 < len(text) else ""
        spaced_both_sides = (blank_before or line_start) and (blank_after or line_end) and not (line_start and line_end)
        opens = closes = False
        if mark in _DOUBLE_QUOTES:
            if spaced_both_sides:
                if line_start:
                    # Two double quotes in a row are a duplicate, not an opening pair.
                    opens = following not in _DOUBLE_QUOTES
                elif line_end or mark == "”":
                    closes = True
                else:
                    before_nested = following in _SINGLE_QUOTES and second.isalpha()
                    after_nested = previous in "’'" and before >= 2 and text[before - 2] in ".,!?"
                    opens, closes = before_nested and not after_nested, after_nested and not before_nested
            elif blank_before and mark == "”":
                closes = text[index + 1] in _AFTER_CLOSING_QUOTE
            elif blank_after and mark in "“„‟":
                opens = index > 0 and text[index - 1] == "("
        elif spaced_both_sides:
            if line_start:
                opens = True
            elif line_end:
                closes = True
            else:
                before_double = following in _DOUBLE_QUOTES and second.isalnum()
                after_double = previous in _DOUBLE_QUOTES or (
                    following in _DOUBLE_QUOTES and (second in ("", "\n") or second.isspace()
                                                     or second in _AFTER_CLOSING_QUOTE))
                opens, closes = before_double and not after_double, after_double and not before_double
        if opens and blank_after:
            found.append([index + 1, after])
        elif closes and blank_before:
            found.append([before, index])
    return found


SPACED_QUOTES = Check(_spaced_quotes, lambda text: "")

_UNREPAIRED_MARKS = "«»‹›‚"


# Quotation marks with no certain repair: guillemets and the low mark "‚"
# anywhere, and any other quote with whitespace or a line edge on both sides.
# The range of a spaced quote includes its whitespace, so it overlaps the range
# SPACED_QUOTES reports for the same mark and a caller that merges overlapping
# ranges counts the defect once.
def _unrepaired_quotes(text):
    found = [[index, index + 1] for index, ch in enumerate(text) if ch in _UNREPAIRED_MARKS]
    for match in _ANY_QUOTE.finditer(text):
        before, after, line_start, line_end = _quote_surroundings(text, match.start())
        blank_before, blank_after = before < match.start(), after > match.start() + 1
        if (blank_before or line_start) and (blank_after or line_end) and (blank_before or blank_after
                                                                            or (line_start and line_end)):
            found.append([before, after])
    return sorted(found)


UNREPAIRED_QUOTES = Check(_unrepaired_quotes)

# A clause mark (, ; :) followed by another clause mark, by ? or !, or by a lone
# full stop ("widows;, in", "term,. Laws"). A clause mark before an ellipsis
# (",...") is elision and is left alone, as are ?/! before , ; : ("Mary!,”",
# "Judge?: Overcoming"), which published prose uses for titles and lists.
STACKED_PUNCTUATION = Check(_ranges(re.compile(r"[,;:][,;:?!]|[,;:]\.(?!\.)")))

# Full stops separated by spaces (". . ."), written as three plain stops when fixed.
# Any space before them is part of the defect, so the repair attaches the
# ellipsis to the preceding word ("on . . . then" -> "on... then").
SPACED_DOTS = Check(_ranges(re.compile(r"[^\S\n]*\.(?:\s\.){2,}")), lambda text: "...")

# A comma with no space after it: before a letter, or before a digit when the
# comma is not inside a number ("1,000" and "5,6" are left alone).
COMMA_SPACE = Check(_ranges(re.compile(r",(?=[A-Za-z])|(?<!\d),(?=\d)")), lambda text: ", ")

# The single-character ellipsis, written as three plain stops when fixed. Any
# space before it is part of the defect ("blade … Which" -> "blade... Which").
ELLIPSIS_CHARACTER = Check(_ranges(re.compile(r"[^\S\n]*…")), lambda text: "...")

# Space before three plain stops, for text already written with them
# ("blade ... Which" -> "blade... Which"). Used by cleanup only.
ELLIPSIS_SPACE = Check(_ranges(re.compile(r"[^\S\n]+(?=\.{3})")), lambda text: "")

# Bullets and reference marks. Unicode classes these as punctuation, so a
# symbol-category test does not catch them.
BULLETS = Check(_characters(lambda ch: ch in _BULLET_CHARACTERS), lambda text: "")

# Symbols that do not occur in prose, one hit per visible symbol: bullets plus
# other-symbol, modifier-symbol, private-use, and unassigned code points (©, emoji, and similar).
NON_PROSE_CHARACTERS = Check(_symbols(
    lambda ch: ch in _BULLET_CHARACTERS or unicodedata.category(ch) in {"So", "Sk", "Co", "Cn"}))

# Runs of ASCII markup characters ("* * *" breaks, *emphasis*, # headings, | tables).
# Unicode classes these as punctuation or math symbols, so NON_PROSE_CHARACTERS
# misses them. A run, spaces and tabs included, is one defect; a newline ends it.
# A "#" directly before a digit is the number sign ("#19"), not markup.
MARKUP = Check(_ranges(re.compile(r"(?:[*_|~\\]|#(?!\d))(?:[ \t]*(?:[*_|~\\]|#(?!\d)))*")))

# A line holding nothing but a number, signed or not ("9", "-18").
BARE_NUMBERS = Check(_ranges(re.compile(r"^[ \t]*[-–—+]?\d[\d,.]*[ \t]*$", re.M)))

# Web addresses.
URLS = Check(_ranges(re.compile(r"https?://\S+|www\.\S+")), lambda text: "")

# References to numbered figures ("Figure 3", "Fig. 2").
FIGURES = Check(_ranges(re.compile(r"\b(?:Figure|Fig\.)\s*\d+")))

# Three or more consecutive words in capitals, as in captions and catalogue entries.
CAPS_RUNS = Check(_ranges(re.compile(r"\b[A-Z]{2,}(?:[ \t]+[A-Z]{2,}){2,}\b")))
