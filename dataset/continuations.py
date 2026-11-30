"""Human continuations: a text file into `prompt`/`completion` rows.

Each row is a stretch of the source: a prompt, then the text that follows it.
The completion is cut by the rule `trlx kto` applies to sampled completions
(dataset/cut.py), so a human completion and a sampled one for the same prompt
have the same length window and the same kind of ending.
"""

import re

from dataset import cpt
from dataset.cut import cut_completion, shortest_cut
from dataset.io import DatasetError
from dataset.progress import stage

# The paragraph separator of the normalised source; `dataset cpt` joins with the same.
_SEPARATOR = "\n\n"
# Where a prompt may end inside a paragraph: after terminal punctuation, as in `dataset cpt`.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


# The offset where the prompt that starts at `start` ends, at most `limit`
# characters on. Whole paragraphs while they fit; when the first paragraph does
# not fit, its sentences while they fit; when the first sentence does not fit,
# the limit itself. The caller guarantees more than `limit` characters remain.
def _prompt_end(text, start, limit):
    # A separator that starts at or before the limit ends a paragraph that fits.
    paragraph = text.rfind(_SEPARATOR, start, start + limit + len(_SEPARATOR))
    if paragraph > start:
        return paragraph
    sentence = None
    for sentence in _SENTENCE_END.finditer(text, start, start + limit + 1):
        pass
    return sentence.start() if sentence is not None else start + limit


# The text after offset `start` that the cut can read: through the end of the
# line that holds the limit. The cut looks ahead of a sentence end only within
# its line, so the result equals a cut of the whole remaining text, without
# copying that text once per row.
def _cut_window(text, start, limit):
    line_end = text.find("\n", start + limit + 1)
    return text[start:] if line_end < 0 else text[start:line_end + 1]


# Cuts normalised `text` into consecutive rows and returns (rows, unused), where
# `unused` counts the characters at the end of the source that made no row.
# A row's completion starts with the separator found after its prompt, as a
# sampled completion does. The next prompt starts at the first non-blank
# character after the completion, so no text is in two rows.
def rows_from_text(text, prompt_tokens, completion_tokens, *, progress=None):
    for flag, value in (("--prompt-tokens", prompt_tokens), ("--completion-tokens", completion_tokens)):
        if value < 1:
            raise DatasetError(f"{flag} must be at least 1, got {value}")
    prompt_limit = int(prompt_tokens * cpt.CHARS_PER_TOKEN)
    completion_limit = int(completion_tokens * cpt.CHARS_PER_TOKEN)
    shortest = shortest_cut(completion_tokens)
    if prompt_limit < 1 or shortest < 1:
        raise DatasetError(f"--prompt-tokens {prompt_tokens} and --completion-tokens {completion_tokens} "
                           "are too small to hold any text; raise them")
    rows, start = [], 0
    with stage(progress, "cutting rows", total=len(text), unit="characters") as activity:
        while len(text) - start > prompt_limit:
            end = _prompt_end(text, start, prompt_limit)
            completion, _ = cut_completion(_cut_window(text, end, completion_limit), completion_tokens)
            # Only the end of the source gives a completion below the cut window. A
            # sampled completion is never that short, so such a row would be marked by length.
            if len(completion) < shortest:
                break
            rows.append({"prompt": text[start:end], "completion": completion})
            following = end + len(completion)
            while following < len(text) and text[following].isspace():
                following += 1
            activity.advance(following - start)
            start = following
        activity.note(f"rows: {len(rows)}")
    return rows, len(text) - start


# Reads a text file and returns (rows, unused characters). The source is
# normalised as `dataset cpt` does it: paragraphs stripped, joined by a blank line.
def continuation_rows(path, prompt_tokens, completion_tokens, *, progress=None):
    source = cpt.read_source(path, progress)
    with stage(progress, "splitting source paragraphs"):
        text = _SEPARATOR.join(cpt.paragraphs(source))
    rows, unused = rows_from_text(text, prompt_tokens, completion_tokens, progress=progress)
    if not rows:
        raise DatasetError(f"{path}: the text is too short for one row of --prompt-tokens {prompt_tokens} and "
                           f"--completion-tokens {completion_tokens}; lower them or give a longer text")
    return rows, unused
