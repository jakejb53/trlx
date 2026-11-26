"""Generate one factual prose summary per source row for CPT evaluation."""

from dataset.chat import strip_inline_reasoning
from dataset.io import DatasetError
from dataset.progress import stage


# Validate the entire source before requesting anything; publish only after every
# received reply passes validation. Completion logs may be out of order; saved rows
# may not. Returns the summaries in source order, without the rows of dropped requests.
def build(rows, endpoint, max_tokens, concurrency, strip_reasoning_tags=False, *, summary_prompt, progress=None):
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise DatasetError("--max-tokens must be a positive integer completion-token limit")
    if not rows:
        raise DatasetError("input dataset is empty; provide rows with nonempty string text")
    requests = []
    with stage(progress, "validating summary source rows", total=len(rows), unit="rows") as activity:
        for number, row in enumerate(rows, 1):
            text = row.get("text") if isinstance(row, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise DatasetError(f"source row {number}: text must be a nonempty string")
            requests.append([
                {"role": "system", "content": summary_prompt},
                {"role": "user", "content": text},
            ])
            activity.advance()

    output = [None] * len(rows)
    completed = 0
    with stage(progress, "generating evaluation summaries", visible=True) as activity:
        # The endpoint calls this serially as requests finish. Validate before
        # counting or displaying, and emit each full pair under one reporter lock.
        def completed_summary(index, reply):
            nonlocal completed
            number = index + 1
            # Separate reasoning is excluded; the chat guard owns inline stripping.
            text = strip_inline_reasoning(reply.content, f"source row {number}", strip_reasoning_tags).strip()
            if not text:
                raise DatasetError(f"source row {number}: summary is empty; output was not written")
            output[index] = {"text": text}
            completed += 1
            activity.note(f"Source {number}/{len(rows)}:\n{rows[index]['text']}\n\n"
                          f"Summary {number}/{len(rows)}:\n{text}\n\n"
                          f"Summaries generated: {completed}/{len(rows)}")

        replies = endpoint.complete_many_full(
            requests, concurrency, max_tokens, progress=progress,
            label="source row summaries", require_stop=True, on_complete=completed_summary,
        )
        # A request the client dropped after its retries (SPEC 2.10) leaves None in
        # both lists; that source row is omitted from the output and counted here.
        dropped = sum(reply is None for reply in replies)
        if dropped:
            activity.note(f"{dropped} of {len(rows)} source rows dropped after retries; "
                          "they are omitted from the output")
    if len(replies) != len(rows):
        raise DatasetError(f"expected {len(rows)} summaries, received {len(replies)}; output was not written")
    # Every reply that arrived was validated by completed_summary; a mismatch is a bug.
    if completed != len(rows) - dropped:
        raise DatasetError(f"expected {len(rows) - dropped} validated summaries, received {completed}; "
                           "output was not written")
    return [row for row in output if row is not None]
