"""Chat completions for the prompts of a dataset, several per prompt (SPEC 3).

Each reply is one output row holding the prompt, the answer as received, and
the endpoint's reasoning. Nothing is cut or checked for length: --max-tokens
is the only limit, and the server counts reasoning and answer against it. A
reply with a blank answer is rejected, so no row has one: the usual cause is a
token limit that falls inside the reasoning.
"""

from dataset.io import DatasetError
from dataset.progress import stage


# The prompt of every request, in request order: each row's `prompt` repeated
# `n` times, so the requests of one row are adjacent. Validates the two counts
# and every row before the first request; the caller runs this before it
# creates any file, so bad input leaves nothing behind.
def requests(rows, n, max_tokens, *, progress=None):
    for flag, value in (("--n", n), ("--max-tokens", max_tokens)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise DatasetError(f"{flag} must be a positive integer, got {value!r}")
    if not rows:
        raise DatasetError("input dataset is empty; provide rows with a prompt column")
    prompts = []
    with stage(progress, "validating prompts", total=len(rows), unit="rows") as activity:
        for number, row in enumerate(rows, 1):
            prompt = row.get("prompt") if isinstance(row, dict) else None
            if not isinstance(prompt, str) or not prompt:
                raise DatasetError(f"row {number}: prompt must be a nonempty string; each prompt is sent as the "
                                   "user message, so name the text column prompt with dataset fields first")
            prompts.extend([prompt] * n)
            activity.advance()
    return prompts


# One output row: the reply's answer, reasoning, and finish reason beside the prompt
# that produced them. trlx's chat-sampled KTO data (SPEC 2.12) has the same row form.
def _row(prompt, reply):
    return {"prompt": prompt, "completion": reply.content, "reasoning": reply.reasoning,
            "finish_reason": reply.finish_reason}


# Reply check for the shared client: a reply with a blank answer is rejected, which
# makes the client send the request again and drop it when the retries run out.
def _accept(reply):
    if reply.content.strip():
        return None
    return f"reply holds no answer (finish_reason {reply.finish_reason!r}, {len(reply.reasoning)} reasoning characters)"


# Sends each prompt as the user message of one chat request and returns one entry
# per prompt, in request order: the reply's row, or None for a request the client
# gave up on (SPEC 2.10), which includes one whose every reply had a blank answer.
# A caller that needs each row's position uses this form.
# `context` is a list of message objects sent unchanged before that user message
# in every request; it is not written to the rows. `sampling` holds explicit
# request overrides (temperature and the like), sent only when given.
# `on_row(row)` runs once per reply when it arrives, in completion order, so a
# caller can keep the replies of a run that is stopped. The returned rows come
# from the client's result, not from these callbacks.
def sample(prompts, endpoint, *, max_tokens, concurrency, context=(), sampling=None, progress=None, on_row=None,
           label="sampling responses"):
    on_complete = None
    if on_row is not None:
        # The client calls this serially, once per reply.
        def on_complete(position, reply):
            on_row(_row(prompts[position], reply))

    replies = endpoint.complete_many_full([[*context, {"role": "user", "content": prompt}] for prompt in prompts],
                                          concurrency, max_tokens, progress=progress, label=label,
                                          on_complete=on_complete, sampling=sampling, accept=_accept)
    return [None if reply is None else _row(prompt, reply) for prompt, reply in zip(prompts, replies)]


# sample() for the prompts of requests(), as `dataset responses` reports it.
# Returns (rows, dropped): one row per reply in request order, and the number of
# dropped requests, which have no row.
def collect(prompts, endpoint, *, max_tokens, concurrency, context=(), progress=None, on_row=None):
    rows = [row for row in sample(prompts, endpoint, max_tokens=max_tokens, concurrency=concurrency,
                                  context=context, progress=progress, on_row=on_row) if row is not None]
    return rows, len(prompts) - len(rows)
