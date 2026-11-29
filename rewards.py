# rewards.py: reward functions for prose RL. Each takes the batch and returns one
# score per completion: 0.0 for clean, down to -1.0 as hits accumulate.
# Load with: --reward ./rewards.py:NAME (repeat the flag for each function).
# The defects themselves are defined in dataset/prose.py, which corpus cleanup
# (scripts/clean_text.py) uses too.
import json

from dataset import prose

# Hits at which a graded penalty reaches -1.0. Counting keeps completions in one
# group distinguishable when all of them contain the failure.
_CAP = 3


# A completion is a string for a plain prompt column, a message list otherwise.
def _text(completion):
    return completion if isinstance(completion, str) else completion[-1]["content"]


# One function's hits in one text: every check's ranges in reading order, with
# overlapping ranges merged so a defect two checks both match counts once.
def _hits(text, checks):
    merged = []
    for start, end in sorted(found for check in checks for found in check.find(text)):
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


# Shared scoring. Each check reports the [start, end] ranges it objects to; the
# score falls with their number. The ranges are also reported under
# "<name>.spans" so trlx can mark them in the displayed completion.
def _penalty(name, completions, kwargs, *checks):
    spans = [_hits(_text(c), checks) for c in completions]
    report = kwargs.get("log_extra")
    if report is not None:
        report(f"{name}.spans", spans)
    return [-min(len(found), _CAP) / _CAP for found in spans]


# Dry-run tap. Scores every completion 0.0 and records what was generated.
def tap(prompts, completions, **kwargs):
    with open("generations.jsonl", "a", encoding="utf-8") as f:
        for prompt, completion in zip(prompts, completions):
            f.write(json.dumps({"prompt": prompt, "completion": completion}, ensure_ascii=False) + "\n")
    return [0.0] * len(completions)


# Markup tags and navigation arrows such as <em>, </strong>, <<<, >>>.
def tags(prompts, completions, **kwargs):
    return _penalty("tags", completions, kwargs, prose.TAGS)


# Runs of one repeated letter, and letter sequences longer than 30.
def malformed_words(prompts, completions, **kwargs):
    return _penalty("malformed_words", completions, kwargs, prose.REPEATED_LETTERS, prose.LONG_WORDS)


# Stray reference numbers such as "others.8." or "roof3.".
def stray_numbers(prompts, completions, **kwargs):
    return _penalty("stray_numbers", completions, kwargs, prose.FOOTNOTE_NUMBERS)


# Straight and curly quotes mixed together, runs of three or more quotes, a comma
# with no space after it, and stacked punctuation such as ",," or ";.".
def punctuation(prompts, completions, **kwargs):
    return _penalty("punctuation", completions, kwargs, prose.MIXED_QUOTES, prose.QUOTE_RUNS,
                    prose.COMMA_SPACE, prose.STACKED_PUNCTUATION)


# Spaced-out dots (". . .").
def spaced_dots(prompts, completions, **kwargs):
    return _penalty("spaced_dots", completions, kwargs, prose.SPACED_DOTS)


# Symbols that do not occur in prose: ©, bullets, emoji, and similar, one hit per visible symbol.
def non_prose_chars(prompts, completions, **kwargs):
    return _penalty("non_prose_chars", completions, kwargs, prose.NON_PROSE_CHARACTERS)


# Runs of markup characters such as "* * *" or *emphasis*, one hit per run.
def markup(prompts, completions, **kwargs):
    return _penalty("markup", completions, kwargs, prose.MARKUP)


# The single-character ellipsis "…", one hit per occurrence.
def ellipsis_char(prompts, completions, **kwargs):
    return _penalty("ellipsis_char", completions, kwargs, prose.ELLIPSIS_CHARACTER)


# A line that is nothing but a number.
def bare_numbers(prompts, completions, **kwargs):
    return _penalty("bare_numbers", completions, kwargs, prose.BARE_NUMBERS)


# Web addresses.
def urls(prompts, completions, **kwargs):
    return _penalty("urls", completions, kwargs, prose.URLS)


# References to numbered figures ("Figure 3", "Fig. 2").
def figures(prompts, completions, **kwargs):
    return _penalty("figures", completions, kwargs, prose.FIGURES)


# Runs of three or more words in capitals, as in captions and catalogue entries.
def caps_run(prompts, completions, **kwargs):
    return _penalty("caps_run", completions, kwargs, prose.CAPS_RUNS)


# Quotation characters other than the ASCII " and ', guillemets, and whitespace
# inside quotation marks. Not part of the standard set: a run names it explicitly.
def quotes(prompts, completions, **kwargs):
    return _penalty("quotes", completions, kwargs, prose.QUOTE_VARIANTS, prose.SPACED_QUOTES,
                    prose.UNREPAIRED_QUOTES)
