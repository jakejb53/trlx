"""OpenAI-compatible chat completions client over urllib.

Shared by dataset chat and, per the import rule, by trlx (llm_judge,
replay-build, generated KTO data). An Endpoint built with route="completions"
posts raw text prompts to /completions instead; both routes share one retry
loop. Concurrency is a thread pool; order of results matches order of requests.
Retries cover connection errors, timeouts, retryable HTTP statuses, and
malformed response encoding/JSON/fields with exponential backoff.
Other HTTP statuses and explicit incomplete-generation results are final errors.
A request that exhausts its retries fails alone; in a batch it is dropped and
the batch continues with None in its place.
"""

import collections
import concurrent.futures
from contextlib import nullcontext
import http.client
import json
import math
import os
import pathlib
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from dataset.io import DatasetError
from dataset.progress import Progress, stage
from dataset import failures

# A reply's two parts. `reasoning` is the endpoint's own reasoning field and is
# "" when the endpoint returns none: either the model is not a reasoning model,
# or the server was started without a reasoning parser and left the reasoning
# inline in `content` (dataset chat rejects that case). `finish_reason` is the
# server's own ("length" marks a reply cut by max_tokens), None when it sends none.
Reply = collections.namedtuple("Reply", "content reasoning finish_reason", defaults=(None,))

# One sampled continuation from the /completions route, with the server's own
# finish_reason ("length" marks a continuation cut by max_tokens).
Sample = collections.namedtuple("Sample", "text finish_reason")

# Request paths below the API base. Chat takes message lists; completions takes raw text.
ROUTES = ("chat/completions", "completions")

_RETRY_STATUSES = {429, 500, 502, 503, 504}
RESPONSE_DIR = pathlib.Path("endpoint-responses")
# Deliberate constant, not a flag: an accepted exception to the no-runtime-
# defaults principle, recorded in PLAN.md. Attempt k waits base * 2**(k-1).
_BACKOFF_BASE_SECONDS = 1.0


# A request that used every attempt (SPEC 2.10). Distinct from the final errors
# _send raises without retrying: a batch drops the request and continues, where
# a final error still stops it. A single request outside a batch fails with it.
class RetriesExhausted(DatasetError):
    pass


# Persist every received body exactly before decoding, validation, retry, or return.
def _persist_response(data):
    if not isinstance(data, bytes):
        raise DatasetError("endpoint response body must be bytes before persistence")
    try:
        RESPONSE_DIR.mkdir(exist_ok=True)
        path = RESPONSE_DIR / f"{uuid.uuid4().hex}.response"
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return path
    except OSError as error:
        raise DatasetError(f"cannot persist endpoint response in {RESPONSE_DIR}: {error}") from error


# Batch-local request clocks never imply token generation or provider-side progress.
class _BatchRequests:
    # The reporter's clock permits deterministic timing tests and matches stage elapsed time.
    def __init__(self, total, attempts, timeout, clock):
        self.states = [{"state": "queued", "started": None, "attempt_started": None, "attempt": 0}
                       for _ in range(total)]
        self.attempts, self.timeout, self.clock = attempts, timeout, clock
        self.lock = threading.Lock()

    # Update under a separate lock; release it before any call into the reporter.
    def update(self, index, state, attempt=None):
        with self.lock:
            item = self.states[index]
            now = self.clock()
            item["state"] = state
            if attempt is not None:
                item["attempt"] = attempt
            if state == "awaiting endpoint":
                if item["started"] is None:
                    item["started"] = now
                item["attempt_started"] = now

    # Report every active request, including a final straggler, without exposing request content.
    def describe(self):
        with self.lock:
            now = self.clock()
            completed = sum(item["state"] == "completed" for item in self.states)
            queued = sum(item["state"] == "queued" for item in self.states)
            parts = [f"{completed} completed responses retained in memory", f"{queued} queued"]
            for index, item in enumerate(self.states):
                if item["state"] not in ("awaiting endpoint", "retry backoff"):
                    continue
                parts.append(f"request {index + 1}: {item['state']}, elapsed {now - item['started']:.1f}s, "
                             f"attempt {item['attempt']}/{self.attempts}" +
                             (f", attempt elapsed {now - item['attempt_started']:.1f}s"
                              if item["state"] == "awaiting endpoint" else ""))
            parts.append(f"socket timeout {self.timeout:g}s (not a total request deadline); server progress unavailable")
            return "; ".join(parts)


# One URL/credential policy serves ordinary messages and complete failure reports.
def diagnostic_redactor(url, api_key=None):
    parsed = urllib.parse.urlsplit(url)
    display = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
    values = {value for value in (
        api_key, parsed.username, parsed.password,
        *(value for _, value in urllib.parse.parse_qsl(parsed.query)),
        *(part.partition("=")[2] for part in parsed.query.split("&")),
        parsed.fragment,
    ) if value}
    # Servers may echo encoded, decoded, or form-encoded credentials separately from the URL.
    values.update(urllib.parse.unquote(value) for value in tuple(values))
    values.update(urllib.parse.quote(value, safe="") for value in tuple(values))
    values.update(urllib.parse.quote_plus(value, safe="") for value in tuple(values))
    secrets = sorted(values, key=len, reverse=True)

    # This closure stays local; failure transport contains only its sanitized output.
    def sanitize(value):
        text = str(value).replace(url, display)
        for secret in secrets:
            text = text.replace(secret, "[redacted]")
        return text

    return sanitize


class Endpoint:
    # url is the API base, e.g. http://host:8000/v1; `route` is appended to it.
    # api_key None sends no Authorization header. timeout is per request in
    # seconds; retries is the number of re-attempts after the first failure.
    # save_responses writes every received body to RESPONSE_DIR before it is parsed,
    # for callers whose only copy of a reply is the one in memory. A caller that
    # stores its own results turns it off; errors then quote the reply instead of a path.
    # model None sends no `model` field: the endpoint answers with the model it serves.
    def __init__(self, url, model, api_key, timeout, retries, *, route="chat/completions", save_responses=True):
        if route not in ROUTES:
            raise DatasetError(f"endpoint route must be one of {', '.join(ROUTES)}, got {route!r}")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise DatasetError("retries (--retries in dataset commands) must be an integer 0 or more; use 0 to disable retries "
                               "or a positive count of additional attempts after the first request")
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or timeout <= 0 or (isinstance(timeout, float) and not math.isfinite(timeout))):
            raise DatasetError("timeout (--timeout in dataset commands) must be finite positive seconds; use e.g. 120, "
                               "not 0, a negative number, or infinity")
        if not isinstance(url, str):
            raise DatasetError("endpoint URL must be a string containing an HTTP(S) base URL")
        try:
            parsed = urllib.parse.urlsplit(url)
            _ = parsed.port  # Access validates a supplied numeric port and its range.
        except ValueError:
            # Malformed URLs cannot reliably be decomposed for credential redaction.
            raise DatasetError("endpoint URL is invalid; supply an HTTP(S) base URL with a valid host and port") from None
        if (parsed.scheme not in ("http", "https") or not parsed.hostname
                or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url)):
            raise DatasetError("endpoint URL is invalid; supply an HTTP(S) base URL without whitespace")
        # Header validation must never include the credential value in its error.
        if api_key is not None and not isinstance(api_key, str):
            raise DatasetError("API key must be text; correct the credential environment variable")
        if api_key is not None and any(c in api_key for c in "\r\n\0"):
            raise DatasetError("API key contains a line break or NUL; correct the credential environment variable")
        self.url = url.rstrip("/") + "/" + route
        # Diagnostics omit URL credentials/query data; request construction is unchanged.
        self.display_url = urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path.rstrip("/") + "/" + route, "", "")
        )
        self._redact = diagnostic_redactor(url, api_key)
        self.route = route
        self.save_responses = save_responses
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries

    # External error text may echo credentials; redact before truncating a response body.
    def _diagnostic(self, value):
        return self._redact(value)

    # Accounts for one received body and returns the phrase an error uses to point
    # at it. Saving writes the exact bytes before any parsing and names the file;
    # otherwise nothing is written or announced and the phrase quotes the body's start.
    def _record(self, response_data, progress, request):
        if not self.save_responses:
            return f"reply began {self._diagnostic(response_data.decode('utf-8', 'replace'))[:200]!r}"
        response_path = _persist_response(response_data)
        if progress is not None:
            progress.note(f"{request}: response saved to {response_path}")
        return f"response saved to {response_path}"

    # One chat completion. Returns the assistant text; callers that need the
    # reasoning field call complete_full.
    def complete(self, messages, max_tokens=None, *, progress=None):
        with stage(progress, f"request to {self.display_url}") as activity:
            return self.complete_full(messages, max_tokens, progress=activity).content

    # One chat completion as a Reply. Raises DatasetError with the URL and last
    # failure when retries are exhausted. Strict callers
    # require explicit completion metadata; legacy callers retain their behavior.
    # `accept(reply)` returns None to accept or a reason to reject; a rejected
    # reply is retried like a malformed one and its reason ends the retry error.
    def complete_full(self, messages, max_tokens=None, *, progress=None, request="request", require_stop=False,
                      _status=None, sampling=None, accept=None):
        try:
            # Direct callers may supply a reporter; retry notices belong to a stage.
            # Reuse caller-owned stages so batch waiting details remain authoritative.
            activity = (stage(progress, f"request to {self.display_url}")
                        if isinstance(progress, Progress) else nullcontext(progress))
            with activity as request_progress:
                return self._complete_full(messages, max_tokens, progress=request_progress, request=request,
                                           require_stop=require_stop, _status=_status, sampling=sampling,
                                           accept=accept)
        except Exception as error:
            # Preserve causes and traceback, applying the boundary's redaction to the whole report.
            failures.redact(error, self._diagnostic)
            failures.annotate(error, context={"endpoint": self.display_url, "operation": "endpoint request"})
            raise

    # Start a request body. `model` is present only when the caller named one.
    def _body(self, **fields):
        return fields if self.model is None else {"model": self.model, **fields}

    # Execute the existing retry policy beneath the single diagnostic-redaction boundary.
    def _complete_full(self, messages, max_tokens=None, *, progress=None, request="request", require_stop=False,
                       _status=None, sampling=None, accept=None):
        self._require_route("chat/completions")
        body = self._body(messages=messages)
        self._apply_sampling(body, sampling)
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        return self._send(body, self._extract, progress=progress, request=request, require_stop=require_stop,
                          _status=_status, accept=accept)

    # A request built for the other route would be rejected by the server with an
    # unrelated-looking error; refuse it here, naming both routes.
    def _require_route(self, route):
        if self.route != route:
            raise DatasetError(f"{self.display_url}: this request needs the {route} route, "
                               f"but the endpoint was opened for {self.route}")

    # Only explicit overrides travel to the server; connection and prompt fields
    # cannot be replaced through sampling. Provider-specific support stays explicit.
    @staticmethod
    def _apply_sampling(body, sampling):
        if sampling is None:
            return
        allowed = {"temperature", "top_p", "top_k", "presence_penalty", "repetition_penalty"}
        if not isinstance(sampling, dict) or set(sampling) - allowed:
            raise DatasetError("sampling contains unsupported parameter names")
        for name, value in sampling.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise DatasetError(f"sampling {name} must be a finite number")
        body.update(sampling)

    # The shared retry loop for both routes. `extract(raw)` turns the decoded JSON
    # reply into the caller's result and raises DatasetError for a malformed one,
    # which is retried; `require_stop` and `accept` apply as complete_full documents.
    def _send(self, body, extract, *, progress=None, request="request", require_stop=False, _status=None,
              accept=None):
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last = None
        # The final attempt remains the cause; the outer boundary redacts its full chain.
        last_error = None
        for attempt in range(self.retries + 1):
            if attempt:
                delay = _BACKOFF_BASE_SECONDS * 2 ** (attempt - 1)
                if _status is not None:
                    _status("retry backoff", attempt + 1)
                if progress is not None:
                    progress.note(f"{request}: {last}; retry attempt {attempt + 1}/{self.retries + 1} in {delay:g}s")
                time.sleep(delay)
            if _status is not None:
                _status("awaiting endpoint", attempt + 1)
            try:
                req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    response_data = resp.read()
                    where = self._record(response_data, progress, request)
                    # Retry only response decoding/schema failures here. Request errors and
                    # explicit generation limits below must not become transient failures.
                    try:
                        raw = json.loads(response_data.decode("utf-8"))
                        reply = extract(raw)
                    except json.JSONDecodeError as error:
                        last_error = error
                        last = f"reply is not JSON; {where}"
                        continue
                    except UnicodeDecodeError as error:
                        last_error = error
                        last = f"reply has invalid UTF-8 encoding; {where}"
                        continue
                    except DatasetError as error:
                        last_error = error
                        last = f"{self._diagnostic(error)}; {where}"
                        continue
                    if require_stop:
                        reason = raw["choices"][0].get("finish_reason")
                        if reason != "stop":
                            detail = self._diagnostic(repr(reason))[:200]
                            remedy = ("increase --max-tokens" if reason == "length" else
                                      "check the endpoint's completion metadata and response")
                            raise DatasetError(
                                f"{self.display_url}: expected finish_reason='stop', got {detail}; {remedy}; "
                                f"{where}"
                            )
                    # Caller rejection is retryable, like a malformed reply above.
                    reason = accept(reply) if accept is not None else None
                    if reason is not None:
                        last_error = None
                        last = f"{self._diagnostic(reason)}; {where}"
                        continue
                    return reply
            except urllib.error.HTTPError as e:
                last_error = e
                # HTTPError is also the response object; retain its complete body on every attempt.
                try:
                    response_data = e.read()
                except (OSError, http.client.HTTPException) as read_error:
                    raise DatasetError(
                        f"{self.display_url}: HTTP {e.code}; cannot read error response: "
                        f"{self._diagnostic(read_error)}; check the endpoint response and connection"
                    ) from read_error
                where = self._record(response_data, progress, request)
                last = f"HTTP {e.code}; {where}"
                if e.code not in _RETRY_STATUSES:
                    detail = self._diagnostic(response_data.decode("utf-8", "replace"))[:500]
                    # Without a saved file `where` already quotes the body; the longer excerpt replaces it.
                    final = last if self.save_responses else f"HTTP {e.code}"
                    raise DatasetError(f"{self.display_url}: {final}: {detail}")
            except urllib.error.URLError as e:
                last_error = e
                last = f"connection error: {self._diagnostic(e.reason)}"
            except TimeoutError as error:
                last_error = error
                last = f"timed out after {self.timeout}s"
            # A connection that drops after the status line surfaces as an
            # http.client exception or a bare OSError, not a URLError. Both are
            # transient and retried like a refused connection.
            except (http.client.HTTPException, OSError) as e:
                last_error = e
                last = f"connection dropped: {type(e).__name__}: {self._diagnostic(e)}"
            except UnicodeError:
                raise DatasetError(f"{self.display_url}: request or reply has invalid text encoding; check the endpoint and credentials")
            except ValueError:
                raise DatasetError(f"{self.display_url}: invalid request; check the endpoint URL and credential environment variable")
        raise RetriesExhausted(
            f"{self.display_url}: gave up after {self.retries + 1} attempts; last error: {last}; "
            "check endpoint availability and the timeout/retries settings",
            context={"attempts": self.retries + 1},
        ) from last_error

    # Splits a chat completions reply into content and reasoning. `reasoning`
    # and `reasoning_content` are the two spellings servers use for the same
    # field; a null value means the model produced none.
    def _extract(self, reply):
        try:
            message = reply["choices"][0]["message"]
            content = message["content"]
        except (KeyError, IndexError, TypeError):
            raise DatasetError(f"{self.display_url}: reply has no choices[0].message.content")
        if not isinstance(content, str):
            raise DatasetError(
                f"{self.display_url}: choices[0].message.content must be a string; check the endpoint response format"
            )
        for field in ("reasoning", "reasoning_content"):
            if message.get(field) is not None and not isinstance(message[field], str):
                raise DatasetError(
                    f"{self.display_url}: choices[0].message.{field} must be a string or null; "
                    "check the endpoint response format"
                )
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        # Callers that train on a reply need to know whether it ended by itself; a
        # value of another type would be read as "did not stop", so it is malformed.
        finish_reason = reply["choices"][0].get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise DatasetError(
                f"{self.display_url}: choices[0].finish_reason must be a string or null; "
                "check the endpoint response format"
            )
        return Reply(content, reasoning, finish_reason)

    # Splits a /completions reply into its `n` samples, in the server's choice order.
    # A short or malformed choice list would silently change the samples per prompt,
    # so it is a malformed reply and is retried.
    def _extract_samples(self, reply, n):
        try:
            choices = sorted(reply["choices"], key=lambda choice: choice["index"])
            samples = [Sample(choice["text"], choice["finish_reason"]) for choice in choices]
        except (KeyError, TypeError):
            raise DatasetError(f"{self.display_url}: reply has no choices with index, text, and finish_reason")
        if len(samples) != n or any(not isinstance(sample.text, str) for sample in samples):
            raise DatasetError(f"{self.display_url}: reply holds {len(samples)} text choices, expected {n}")
        return samples

    # `n` continuations of one raw text prompt, as Samples. No chat template is
    # applied; `sampling` and `accept` follow complete_full's rules, `accept` taking
    # the list of Samples. Requires route="completions".
    def sample(self, prompt, n, max_tokens, *, sampling=None, progress=None, request="request", _status=None,
               accept=None):
        try:
            self._require_route("completions")
            body = self._body(prompt=prompt, n=n, max_tokens=max_tokens)
            self._apply_sampling(body, sampling)
            activity = (stage(progress, f"request to {self.display_url}")
                        if isinstance(progress, Progress) else nullcontext(progress))
            with activity as request_progress:
                return self._send(body, lambda raw: self._extract_samples(raw, n), progress=request_progress,
                                  request=request, _status=_status, accept=accept)
        except Exception as error:
            # The same redaction boundary as complete_full.
            failures.redact(error, self._diagnostic)
            failures.annotate(error, context={"endpoint": self.display_url, "operation": "endpoint request"})
            raise

    # sample() over many prompts with `concurrency` threads: one list of `n`
    # Samples per prompt, in prompt order, or None for a dropped request. `accept`
    # is sample()'s reply check. Failure handling and `on_complete(index, samples)`
    # are complete_many_full's.
    def sample_many(self, prompts, concurrency, n, max_tokens, *, sampling=None, progress=None, label="requests",
                    accept=None, on_complete=None):
        self._check_concurrency(concurrency)

        # One prompt's request, in the form that _many calls: the batch's activity,
        # request label, and status callback go through to sample().
        def one(prompt, activity, request, status):
            return self.sample(prompt, n, max_tokens, sampling=sampling, progress=activity, request=request,
                               _status=status, accept=accept)

        return self._many(list(prompts), concurrency, one, progress=progress, label=label, on_complete=on_complete)

    # Shared by both batch entry points; a bad value fails before any request.
    @staticmethod
    def _check_concurrency(concurrency):
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise DatasetError("concurrency (--concurrency in dataset commands) must be an integer at least 1; use 1 "
                               "for sequential requests or a larger number for simultaneous requests")

    # Assistant texts for many message lists, in request order; None for a dropped
    # request. `accept` is complete_full's reply check, applied to every request.
    def complete_many(self, message_lists, concurrency, max_tokens=None, *, progress=None, label="requests",
                      accept=None):
        return [None if r is None else r.content for r in self.complete_many_full(
            message_lists, concurrency, max_tokens, progress=progress, label=label, accept=accept)]

    # Runs complete_full() over many message lists with `concurrency` threads.
    # Observe completion order but store input order. Report failure before the
    # pool waits for running requests; queued requests are cancelled immediately.
    # on_complete(index, reply) runs serially in the collecting thread, once per
    # successful request; callback failures use the same batch cancellation path.
    # A request that exhausts its retries is dropped: its position holds None.
    # `sampling` is complete_full's: explicit overrides sent with every request.
    def complete_many_full(self, message_lists, concurrency, max_tokens=None, *, progress=None,
                           label="requests", require_stop=False, on_complete=None, accept=None, sampling=None):
        self._check_concurrency(concurrency)
        # Optional arguments are passed only when set, so subclasses and mocks with the
        # original complete_full signature keep working.
        def one(messages, activity, request, status):
            return self.complete_full(messages, max_tokens, progress=activity, request=request, _status=status,
                                      **({"require_stop": True} if require_stop else {}),
                                      **({"accept": accept} if accept is not None else {}),
                                      **({"sampling": sampling} if sampling is not None else {}))

        return self._many(list(message_lists), concurrency, one, progress=progress, label=label,
                          on_complete=on_complete)

    # The batch runner behind complete_many_full and sample_many. `one(item, activity,
    # request, status)` performs a single request and returns its result.
    # Exhausted retries drop one request (SPEC 2.10): the batch notes it, leaves None
    # at that position, and continues, so an overloaded endpoint costs items, not the
    # batch. A caller that cannot accept a missing item checks for None itself. Every
    # other error still stops the batch.
    def _many(self, items, concurrency, one, *, progress=None, label="requests", on_complete=None):
        source = self.display_url if self.model is None else f"{self.model} at {self.display_url}"
        with stage(progress, f"{label} from {source}",
                   total=len(items), unit="requests") as activity:
            tracker = _BatchRequests(len(items), self.retries + 1, self.timeout,
                                     activity.reporter.clock if activity.reporter is not None else time.monotonic)
            activity.waiting_detail = tracker.describe

            # Each worker owns its request's state; only the collector advances measured batch counts.
            def complete(index, item):
                # Subclasses/mocks that do not report attempts still have an accurate request lifetime.
                tracker.update(index, "awaiting endpoint", 1)
                # Never hold the tracking lock across endpoint work or progress emission.
                def status(state, attempt):
                    tracker.update(index, state, attempt)

                try:
                    reply = one(item, activity, f"request {index + 1}", status)
                except BaseException:
                    tracker.update(index, "failed")
                    raise
                tracker.update(index, "completed")
                return reply

            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {pool.submit(complete, i, item): i
                           for i, item in enumerate(items)}
                replies = [None] * len(futures)
                try:
                    for future in concurrent.futures.as_completed(futures):
                        try:
                            replies[futures[future]] = future.result()
                            if on_complete is not None:
                                on_complete(futures[future], replies[futures[future]])
                        except RetriesExhausted as error:
                            activity.note(f"{label}: request {futures[future] + 1} dropped: "
                                          f"{self._diagnostic(error)}")
                        except DatasetError as error:
                            # Request order is source-row order for eval-build.
                            raise DatasetError(
                                f"{label}: request {futures[future] + 1}: {self._diagnostic(error)}"
                            ) from error
                        activity.advance()
                except BaseException as error:
                    for pending in futures:
                        if pending.cancel():
                            tracker.update(futures[pending], "cancelled")
                    # Error diagnostics already sanitize endpoint responses. Sanitize
                    # again at this boundary before publishing a batch-level notice.
                    detail = self._diagnostic(error) if isinstance(error, DatasetError) else type(error).__name__
                    running = sum(f.running() for f in futures)
                    activity.note(f"stopping batch: {detail}; waiting for {running} in-flight request(s)")
                    raise
                return replies
