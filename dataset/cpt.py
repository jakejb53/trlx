"""Continued-pretraining chunks: a text file into `text` rows.

Also home of the token estimate shared with stats and chat. The estimate is a
single documented constant and loads no tokenizer; cpt can instead count
exactly with a named tokenizer.
"""

import math
import re

from dataset.io import DatasetError
from dataset.progress import stage

# Characters per token assumed by the estimate. English prose on modern
# tokenizers runs near 4, so 3.5 overestimates it slightly. Denser text (other
# scripts, heavy punctuation) can run near 2 and is then undercounted; only a
# tokenizer count bounds a chunk. Label any displayed estimate with ESTIMATE_LABEL.
CHARS_PER_TOKEN = 3.5
ESTIMATE_LABEL = f"est. chars/{CHARS_PER_TOKEN:g}"

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
# Sentence end: terminal punctuation followed by whitespace.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# Character-based token estimate, rounded up. Not a bound: see CHARS_PER_TOKEN.
def estimate_tokens(text):
    return math.ceil(len(text) / CHARS_PER_TOKEN)


# Exact counter for --tokenizer. Counts include the special tokens the tokenizer
# adds itself (BOS), so a chunk at the limit fits a trainer max_length of the
# same value. transformers is imported lazily so estimate-only runs never pay for it.
def tokenizer_count(model):
    import transformers

    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    except (OSError, ValueError) as e:
        raise DatasetError(f"--tokenizer {model}: cannot load: {e}; check the model path/ID and access")
    return lambda text: len(tokenizer(text, add_special_tokens=True)["input_ids"])


# Largest prefix of `text` whose count fits the limit, by bisection on length.
# Fails when not even one character fits (the limit is below the tokenizer's
# own special tokens), since no chunking could then make progress.
def _fitting_prefix(text, max_tokens, count):
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if count(text[:middle]) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    if low == 0:
        raise DatasetError(f"--max-tokens {max_tokens} is too small to hold any text with this token count")
    return low


# Splits one over-long piece into pieces each within the limit. Tries sentence
# ends first; a single sentence over the limit is cut into the longest prefixes
# that fit, without regard to word boundaries.
def _split_oversized(text, max_tokens, count):
    pieces = []
    for sentence in _SENTENCE_END.split(text):
        while count(sentence) > max_tokens:
            cut = _fitting_prefix(sentence, max_tokens, count)
            pieces.append(sentence[:cut])
            sentence = sentence[cut:]
        pieces.append(sentence)
    return pieces


# Greedily packs pieces into chunks joined by `sep`, each within the limit.
# The joined candidate is counted whole: token counts are not additive across
# a join, so only the count of the actual chunk text enforces the limit.
def _pack(pieces, max_tokens, sep, count):
    chunks, current = [], []
    for piece in pieces:
        candidate = sep.join(current + [piece])
        if current and count(candidate) > max_tokens:
            chunks.append(sep.join(current))
            current = [piece]
        else:
            current.append(piece)
    if current:
        chunks.append(sep.join(current))
    return chunks


# Paragraph-aware chunking. Paragraphs pack whole while they fit. One over the
# limit is split by sentence and pre-packed with spaces; the resulting pieces
# then join the paragraph-level pack, so a trailing remainder of a split
# paragraph may share a chunk with the next paragraph. `count` measures a
# text against the limit: the character estimate, or tokenizer_count's result.
def chunk_text(text, max_tokens, *, count=estimate_tokens, progress=None):
    if max_tokens < 1:
        raise DatasetError(f"--max-tokens must be at least 1, got {max_tokens}")
    with stage(progress, "splitting source paragraphs"):
        source = paragraphs(text)
    with stage(progress, "chunking source", total=len(source), unit="paragraphs") as activity:
        pieces = []
        for p in source:
            if count(p) <= max_tokens:
                pieces.append(p)
            else:
                pieces.extend(_pack(_split_oversized(p, max_tokens, count), max_tokens, " ", count))
            activity.advance()
    with stage(progress, "packing source chunks") as activity:
        chunks = _pack(pieces, max_tokens, "\n\n", count)
        activity.note(f"source chunks: {len(chunks)}")
        return chunks


# Reads a UTF-8 text source whole. Shared with `dataset continuations`, so both
# commands report an unreadable source the same way.
def read_source(path, progress=None):
    try:
        with stage(progress, f"reading {path}"), open(path, encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        raise DatasetError(f"{path}: cannot read: {e.strerror or e}; check the path and permissions")
    except UnicodeError:
        raise DatasetError(f"{path}: input is not valid UTF-8; convert the text to UTF-8")


# The paragraphs of a source: split at blank lines, stripped, empty ones left out.
def paragraphs(text):
    return [p.strip() for p in _PARAGRAPH_BREAK.split(text) if p.strip()]


# Reads a text file and returns one {"text": chunk} row per chunk.
def cpt_rows(path, max_tokens, *, count=estimate_tokens, progress=None):
    text = read_source(path, progress)
    return [{"text": chunk} for chunk in chunk_text(text, max_tokens, count=count, progress=progress)]
