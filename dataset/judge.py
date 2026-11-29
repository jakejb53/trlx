"""Judge the rows of a saved dataset with a Yes/No prompt (SPEC 3).

Also the one definition of how a judge reply is read, which trlx's generated
KTO data (SPEC 2.12) uses for its judge gate.
"""

import re

from dataset import prompts as prompt_files
from dataset.io import DatasetError
from dataset.progress import stage

# The verdict is the first standalone Yes or No in a reply, in any letter case.
_VERDICT = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


# The judge's verdict in a reply's content, "Yes" or "No", or None when it holds neither.
def verdict(content):
    match = _VERDICT.search(content)
    return match[1].capitalize() if match else None


# Reply check for the shared client: a reply without a verdict is rejected,
# which makes the client retry it and fail with this reason when retries run out.
def accept(reply):
    if verdict(reply.content) is None:
        return f"judge reply holds neither Yes nor No: {reply.content[:200]!r}"
    return None


# The columns one judging adds for `name`: the agreed verdict, the share of Yes
# verdicts, then the verdicts, replies, and reasonings in request order.
def columns(name):
    return (name, f"{name}_yes", f"{name}_votes", f"{name}_reply", f"{name}_reasoning")


# Rows completed between two tally notes. A display constant.
_TALLY_EVERY = 25


# One input row with the columns(name) added from its replies, which are in
# request order and all hold a verdict (accept() rejected the others).
def _judged(row, name, received):
    answers = [verdict(reply.content) for reply in received]
    return {**row,
            name: answers[0] if len(set(answers)) == 1 else "Split",
            f"{name}_yes": round(answers.count("Yes") / len(answers), 3),
            f"{name}_votes": answers,
            f"{name}_reply": [reply.content for reply in received],
            f"{name}_reasoning": [reply.reasoning for reply in received]}


# Sends the `column` text of every row to the judge `votes` times, each request
# the same: `prompt` with its {text} placeholder filled, as the only user message.
# Returns (rows, dropped): each input row with the columns(name) added, in input
# order, and the number of rows left out because the client gave up on one of
# their requests (SPEC 2.10). Such a row lacks a verdict, and a row with fewer
# verdicts than asked for is not comparable with the others. `name` holds the
# verdict all requests agreed on, or "Split" when they differ. No existing column
# changes: a caller selects rows with the new columns afterwards.
# Every row is validated before the first request.
# While requests run, a tally of the completed rows by verdict is reported every
# _TALLY_EVERY rows, and `on_row(judged row)` runs once per row when its last
# reply arrives, in completion order, so a caller can keep the verdicts of a run
# that is stopped. The returned rows come from the client's result, not from
# these callbacks.
def judge(rows, endpoint, prompt, *, column, name, votes, max_tokens, concurrency, progress=None, on_row=None):
    for flag, value in (("--n", votes), ("--max-tokens", max_tokens)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise DatasetError(f"{flag} must be a positive integer, got {value!r}")
    if not rows:
        raise DatasetError("input dataset is empty; provide rows to judge")
    added = columns(name)
    with stage(progress, "validating rows to judge", total=len(rows), unit="rows") as activity:
        for number, row in enumerate(rows, 1):
            text = row.get(column) if isinstance(row, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise DatasetError(f"row {number}: {column} must be a nonempty string; select the rows to judge "
                                   "with dataset filter first, or name another column with --column")
            taken = [key for key in added if key in row]
            if taken:
                raise DatasetError(f"row {number}: column {taken[0]} already exists; choose another --name, so an "
                                   "earlier judging is not replaced")
            activity.advance()
    # One entry per request: the row it judges. A row's requests are adjacent.
    owners = [index for index in range(len(rows)) for _ in range(votes)]
    messages = [[{"role": "user", "content": prompt_files.fill(prompt, text=rows[index][column])}]
                for index in owners]
    # Replies arrive in any order, so they are kept by position until a row is complete.
    arrived = {}
    counts = {"Yes": 0, "No": 0, "Split": 0}
    yes_verdicts = 0

    with stage(progress, "collecting verdicts", visible=True) as activity:
        def tally():
            done = sum(counts.values())
            share = f" ({counts['Yes'] / done:.1%})" if done else ""
            rate = f"; Yes verdicts {yes_verdicts / (done * votes):.1%}" if done else ""
            return (f"judged {done:,} of {len(rows):,} rows: {counts['Yes']:,} all Yes{share}, "
                    f"{counts['No']:,} all No, {counts['Split']:,} split{rate}")

        # The client calls this serially, once per accepted reply.
        def completed(position, reply):
            nonlocal yes_verdicts
            index = owners[position]
            received = arrived.setdefault(index, {})
            received[position] = reply
            if len(received) < votes:
                return
            row = _judged(rows[index], name, [received.pop(key) for key in sorted(received)])
            counts[row[name]] += 1
            yes_verdicts += row[f"{name}_votes"].count("Yes")
            if on_row is not None:
                on_row(row)
            if sum(counts.values()) % _TALLY_EVERY == 0:
                activity.note(tally())

        replies = endpoint.complete_many_full(messages, concurrency, max_tokens, progress=progress,
                                              label="judging rows", accept=accept, on_complete=completed)
        # The closing tally, unless the last completed row already reported it.
        if sum(counts.values()) % _TALLY_EVERY:
            activity.note(tally())
    judged, dropped = [], 0
    for index, row in enumerate(rows):
        received = replies[index * votes:(index + 1) * votes]
        if any(reply is None for reply in received):
            dropped += 1
            continue
        judged.append(_judged(row, name, received))
    return judged, dropped
