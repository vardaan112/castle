"""Recording model calls, and serving them back so a replay costs nothing and cannot drift.

Two adapters and one record live here. ``RecordingModel`` wraps a real client, writes a
``RecordedCall`` for every call it makes and hands the answer on untouched. ``RecordedModel`` takes
those records and *is* the model: it serves each request from the recording it was keyed by, and a
request that was never recorded is a loud miss rather than a live call. A golden transcript is
recorded once with the first and replayed forever with the second.

**A record holds an outcome, not a response.** A call that failed is as much a part of a transcript
as a call that answered: the apology path, the retry path and the rate-limit path only exist because
calls fail, and a replay that could not reproduce a failure could not test any of them. So
``RecordedCall.outcome`` is either a ``ModelResponse`` or an ``ErrorRecord``, the JSONL carries both
shapes, and a replayed failure is raised as the **same class** the provider raised, because part
6.5's retry rules read the class and not the message. The union is not discriminated by a shared
``type`` key, the way ``domain/events.py`` discriminates its events, because ``ModelResponse`` is a
port type this module may not add a key to; the two shapes are told apart by their own required
fields instead, which is unambiguous because both forbid extra fields and share none.

**The hash is recomputed, never trusted.** ``RecordedCall.request_hash`` is stored so that a human
can grep a JSONL file for the hash a miss message printed, and ``RecordedModel`` keys its index by
``request_hash(call.request)`` instead of by that field. A recording whose stored hash was edited by
hand therefore still replays as the request it holds, which is the only reading under which the
stored hash cannot make a replay serve the wrong answer.

**Repeated identical requests are served in recorded order.** Two calls with the same hash are two
entries in one queue, not one entry in a dictionary: the first call gets the first recording and the
second gets the second. That is what makes a transcript with two identical tool calls and two
different answers replay as itself. Asking a third time is a miss, and it says so in those words
rather than printing a diff against a request that is identical.

**``format_version`` is load-bearing.** It is a ``Literal[1]``, so a file written by a later format
is rejected by validation naming the field, rather than being read as though it were this one. A
migration would widen the literal and convert on load.

**The miss diff is a product surface.** A developer meets it when a replay breaks, so it names the
first field that differs from the closest recording and shows both values, short enough to read in
a pytest failure. The field order is deliberate: purpose and model, then the message count, then the
first differing message, then the rest. Each field is compared by its canonical rendering rather
than by equality, because a tool's ``input`` is ``JsonValue`` and ``{"a": 1} == {"a": 1.0}`` is True
in Python while the two hash differently; comparing by equality there would name the wrong field.

**Concurrency.** ``RecordedModel.create`` never awaits, so two coroutines racing on the same hash
cannot interleave and the order they are served in is the order they called in. ``RecordingModel``
does await the inner client, so under concurrency the sink holds calls in completion order while
the model-call ids are minted in start order; sorting by id recovers the order the calls were made.
"""

import pathlib
from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, TypeAdapter

from chatagent.domain.fields import ModelCallIdField, canonical_json
from chatagent.ports.ids import IdGen
from chatagent.ports.model import (
    BadRequestError,
    ModelClient,
    ModelError,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelTimeoutError,
    RateLimitedError,
    ServerError,
    TextBlock,
    ToolSpec,
    request_hash,
)

__all__ = [
    "RECORDED_CALL_ADAPTER",
    "RECORDED_CALL_FORMAT_VERSION",
    "ErrorRecord",
    "ErrorTypeName",
    "RecordedCall",
    "RecordedModel",
    "RecordedOutcome",
    "RecordingMissError",
    "RecordingModel",
    "RecordingSink",
    "dump_recorded_call",
    "dump_recorded_calls",
    "load_recorded_calls",
    "parse_recorded_call",
    "parse_recorded_calls",
    "save_recorded_calls",
]

RECORDED_CALL_FORMAT_VERSION: Literal[1] = 1

SHOWN_TEXT_LIMIT = 120

ErrorTypeName = Literal[
    "ModelError",
    "RateLimitedError",
    "ServerError",
    "ModelTimeoutError",
    "BadRequestError",
]

_ERROR_NAMES_BY_CLASS: dict[type[ModelError], ErrorTypeName] = {
    ModelError: "ModelError",
    RateLimitedError: "RateLimitedError",
    ServerError: "ServerError",
    ModelTimeoutError: "ModelTimeoutError",
    BadRequestError: "BadRequestError",
}

_ERROR_CLASSES_BY_NAME: dict[ErrorTypeName, type[ModelError]] = {
    "ModelError": ModelError,
    "ServerError": ServerError,
    "ModelTimeoutError": ModelTimeoutError,
    "BadRequestError": BadRequestError,
}

_DIFF_LABEL_BY_REQUEST_FIELD = {
    "purpose": "purpose",
    "model": "model",
    "messages": "message count",
    "system": "system",
    "tools": "tool count",
    "tool_choice": "tool_choice",
    "max_tokens": "max_tokens",
    "temperature": "temperature",
}


class ErrorRecord(BaseModel):
    """One model call that failed, written down so a replay can raise the same error again."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["error"] = "error"

    error_type: ErrorTypeName

    message: str

    retry_after: float | None = None


RecordedOutcome = ModelResponse | ErrorRecord


class RecordedCall(BaseModel):
    """One model call as a recording holds it: what was asked, and what came back."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: Literal[1] = RECORDED_CALL_FORMAT_VERSION

    model_call_id: ModelCallIdField

    request_hash: str

    request: ModelRequest

    outcome: RecordedOutcome


RECORDED_CALL_ADAPTER: TypeAdapter[RecordedCall] = TypeAdapter(RecordedCall)


class RecordingMissError(Exception):
    """A replay was asked for a request the recording does not hold, or holds no more of.

    This is not a ``ModelError`` on purpose. A provider failure is part of the system's world and
    part 6.5's retry rules key on that taxonomy, so a miss raised as one would be retried and then
    apologised for, which would bury the replay bug under an answer the chat could read. A miss is
    a bug in the recording or in the caller, and it is meant to reach the test runner.
    """

    request_hash: str

    def __init__(self, request_hash: str, message: str) -> None:
        """Carry the hash that missed alongside the message a developer reads.

        Args:
            request_hash: The hash of the request that found no recording.
            message: The full explanation, including the diff when there is one.
        """
        self.request_hash = request_hash

        super().__init__(message)


@runtime_checkable
class RecordingSink(Protocol):
    """Wherever a recorded call is put. A plain ``list[RecordedCall]`` is one."""

    def append(self, call: RecordedCall, /) -> None:
        """Take one recorded call.

        Args:
            call: The call to keep. Calls arrive in the order the recording model finished them.
        """
        ...


def _error_record_for(error: ModelError) -> ErrorRecord:
    """Return the record that writes one raised error down.

    The class is looked up rather than named from ``type(error).__name__`` so that the lookup is
    typed, and a ``ModelError`` subclass from outside the port's taxonomy raises ``KeyError``
    here rather than being flattened into a class part 6.5 would retry differently. The taxonomy
    is closed by design; a subclass that is not in it is a programming error, and the original
    failure is still on the raised error's ``__context__``.

    Args:
        error: The error the provider raised.

    Returns:
        The record of it, carrying ``retry_after`` only for a rate limit, which is the only error
        in the taxonomy that has one.

    Raises:
        KeyError: If the error is a ``ModelError`` subclass the port's taxonomy does not name.
    """
    error_class = type(error)

    error_type_name = _ERROR_NAMES_BY_CLASS[error_class]

    error_message = str(error)

    retry_after_seconds: float | None = None

    if isinstance(error, RateLimitedError):
        retry_after_seconds = error.retry_after

    error_record = ErrorRecord(
        error_type=error_type_name,
        message=error_message,
        retry_after=retry_after_seconds,
    )

    return error_record


def _rebuild_error(record: ErrorRecord) -> ModelError:
    """Return the error one record describes, as an instance of the class that was recorded.

    A rate limit is rebuilt from ``retry_after`` rather than from the recorded message, because
    its message is derived from that number by its own constructor and rebuilding it any other
    way would let the two disagree. It is for that reason the one name the class table below
    leaves out: if this branch ever goes, the lookup raises rather than quietly building a rate
    limit whose ``retry_after`` is a sentence.

    Args:
        record: The recorded failure.

    Returns:
        A fresh error of the recorded class, carrying the recorded message or retry guidance.
    """
    if record.error_type == "RateLimitedError":
        rate_limited_error = RateLimitedError(record.retry_after)

        return rate_limited_error

    error_class = _ERROR_CLASSES_BY_NAME[record.error_type]

    rebuilt_error = error_class(record.message)

    return rebuilt_error


def _comparison_entries(request: ModelRequest) -> list[tuple[str, str]]:
    """Return one request as the ordered, labelled texts a miss diff compares.

    Every field of ``ModelRequest`` is in here, in the order a miss reports them: purpose and
    model, the message count and then each message, the system prompt, the tool count and then
    each tool, and the remaining three. The counts come before the items they count so that two
    requests of different lengths differ at the count, which keeps the two lists aligned index by
    index up to their first difference.

    Messages and tools are rendered with ``canonical_json`` because both can hold a ``JsonValue``,
    where Python equality and the request hash disagree: ``{"a": 1} == {"a": 1.0}`` is True while
    the two render, and so hash, differently. The remaining fields are plain strings, ints and
    floats, where the rendering is the value.

    Args:
        request: The request to lay out.

    Returns:
        One ``(label, text)`` pair per field and per item, in report order.
    """
    entries: list[tuple[str, str]] = []

    entries.append(("purpose", request.purpose))

    entries.append(("model", request.model))

    message_count = len(request.messages)

    entries.append(("message count", str(message_count)))

    for one_index in range(message_count):
        one_message = request.messages[one_index]

        message_label = f"message {one_index}"

        message_text = canonical_json(one_message)

        entries.append((message_label, message_text))

    entries.append(("system", request.system))

    tool_count = len(request.tools)

    entries.append(("tool count", str(tool_count)))

    for one_index in range(tool_count):
        one_tool = request.tools[one_index]

        tool_label = f"tool {one_index}"

        tool_text = canonical_json(one_tool)

        entries.append((tool_label, tool_text))

    entries.append(("tool_choice", str(request.tool_choice)))

    entries.append(("max_tokens", str(request.max_tokens)))

    entries.append(("temperature", str(request.temperature)))

    return entries


def _require_every_request_field_is_compared() -> None:
    """Fail at import if any ``ModelRequest`` field is missing from the miss diff.

    The diff claims to name the *first* differing field, and the only thing that makes the claim
    true is that ``_comparison_entries`` produces an entry for every field the hash is computed
    from. This checks that against the entries the function **actually returns**, in that one
    direction: a produced entry that no field declares passes the guard.

    The earlier version of this guard checked a separate tuple that merely listed the field order,
    which is a second spelling of the same thing: dropping the ``temperature``, ``tool_choice`` and
    per-tool entries from ``_comparison_entries`` passed it, and a miss then reported
    ``purpose: recorded 'worker', requested 'worker'`` — a diff naming a field whose two values are
    identical. Two sweeps found that independently.

    Raises:
        KeyError: If ``ModelRequest`` declares a field no label is mapped for.
        AssertionError: If a mapped label is not among the entries the diff produces.
    """
    probe_block = TextBlock(text="probe")

    probe_message = ModelMessage(role="user", content=(probe_block,))

    probe_tool = ToolSpec(name="probe", description="probe", input_schema=None, strict=True)

    probe_request = ModelRequest(
        purpose="worker",
        model="probe",
        system="probe",
        messages=(probe_message,),
        tools=(probe_tool,),
        tool_choice="auto",
        max_tokens=1,
        temperature=0.0,
    )

    produced_labels: set[str] = set()

    for one_label, _one_value in _comparison_entries(probe_request):
        produced_labels.add(one_label)

    for one_declared_name in ModelRequest.model_fields:
        expected_label = _DIFF_LABEL_BY_REQUEST_FIELD[one_declared_name]

        missing_message = (
            f"the miss diff produces no {expected_label!r} entry, so a request differing only in "
            f"{one_declared_name!r} would be reported as differing somewhere else"
        )

        assert expected_label in produced_labels, missing_message


_require_every_request_field_is_compared()


def _matching_entry_count(
    requested_entries: list[tuple[str, str]],
    recorded_entries: list[tuple[str, str]],
) -> int:
    """Return how many entries two requests agree on, over their common length.

    Every agreeing position counts, not only a leading run, and the difference decides which
    recording a miss calls closest: one that differs at the first field but agrees on nine others
    is closer than one that agrees at the first and differs on four. The summary line used to say
    "leading", which was the wrong half of what the code does.

    Args:
        requested_entries: The entries of the request that missed.
        recorded_entries: The entries of one recorded request.

    Returns:
        The number of equal pairs over the two lists' common length.
    """
    requested_count = len(requested_entries)

    recorded_count = len(recorded_entries)

    shared_count = min(requested_count, recorded_count)

    matching_count = 0

    for one_index in range(shared_count):
        if requested_entries[one_index] == recorded_entries[one_index]:
            matching_count = matching_count + 1

    return matching_count


def _closest_call_index(
    requested_entries: list[tuple[str, str]],
    calls: tuple[RecordedCall, ...],
) -> int:
    """Return the index of the recorded call whose request is closest to the one that missed.

    Closeness is the count of fields that agree, and a tie is broken by recorded order: the sort
    key is the negated score paired with the index, so every key is unique and the index itself
    sends a tie to the earliest recording. ``list.sort``'s stability has nothing to do with it,
    which is what this said before.

    Args:
        requested_entries: The entries of the request that missed.
        calls: The recorded calls to choose from, which must not be empty.

    Returns:
        The index into ``calls`` of the closest recording.
    """
    ranked_calls: list[tuple[int, int]] = []

    for one_index in range(len(calls)):
        one_call = calls[one_index]

        recorded_entries = _comparison_entries(one_call.request)

        matching_count = _matching_entry_count(requested_entries, recorded_entries)

        ranked_calls.append((-matching_count, one_index))

    ranked_calls.sort()

    best_rank = ranked_calls[0]

    best_index = best_rank[1]

    return best_index


def _difference_text(
    requested_entries: list[tuple[str, str]],
    recorded_entries: list[tuple[str, str]],
) -> str:
    """Return the first differing field, named, with both values shown short.

    The scan does not stop at the first difference, so that the loop has no exit this module
    cannot reach: it remembers the first index whose pair differs and reads it afterwards. Two
    requests with the same hash have no differing entry at all, and this is never called for a
    pair like that.

    Args:
        requested_entries: The entries of the request that missed.
        recorded_entries: The entries of the closest recorded request.

    Returns:
        One line naming the field and quoting both sides, each cut to
        ``SHOWN_TEXT_LIMIT`` characters.
    """
    requested_count = len(requested_entries)

    recorded_count = len(recorded_entries)

    shared_count = min(requested_count, recorded_count)

    first_differing_index = 0

    found_difference = False

    for one_index in range(shared_count):
        entries_differ = requested_entries[one_index] != recorded_entries[one_index]

        if entries_differ and not found_difference:
            first_differing_index = one_index

            found_difference = True

    requested_entry = requested_entries[first_differing_index]

    recorded_entry = recorded_entries[first_differing_index]

    field_label = requested_entry[0]

    shown_recorded = f"{recorded_entry[1]:.{SHOWN_TEXT_LIMIT}}"

    shown_requested = f"{requested_entry[1]:.{SHOWN_TEXT_LIMIT}}"

    difference = f"{field_label}: recorded {shown_recorded!r}, requested {shown_requested!r}"

    return difference


class RecordingModel:
    """A model client that passes every call to a real one and writes down what happened."""

    def __init__(self, inner: ModelClient, ids: IdGen, sink: RecordingSink) -> None:
        """Hold the client to record, the id source and where the records go.

        Args:
            inner: The client that actually makes the call.
            ids: Where each record's ``model_call_id`` comes from, minted before the call so the
                ids follow the order the calls were started in.
            sink: Where each record is appended. A plain ``list[RecordedCall]`` is a sink.
        """
        self._inner = inner

        self._ids = ids

        self._sink = sink

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Make one call through the inner client and record the outcome either way.

        A failure is recorded **before** it is re-raised, with a bare ``raise`` that keeps the
        provider's own error and traceback, so a transcript holds the failures as well as the
        answers. Anything that is not a ``ModelError``, cancellation included, is not this
        module's to describe and propagates unrecorded.

        Args:
            request: The call to make.

        Returns:
            Exactly what the inner client returned.

        Raises:
            ModelError: Whatever the inner client raised, re-raised unchanged after recording.
        """
        wanted_hash = request_hash(request)

        model_call_id = self._ids.new_model_call_id()

        try:
            response = await self._inner.create(request)
        except ModelError as error:
            error_record = _error_record_for(error)

            failed_call = RecordedCall(
                format_version=RECORDED_CALL_FORMAT_VERSION,
                model_call_id=model_call_id,
                request_hash=wanted_hash,
                request=request,
                outcome=error_record,
            )

            self._sink.append(failed_call)

            raise

        answered_call = RecordedCall(
            format_version=RECORDED_CALL_FORMAT_VERSION,
            model_call_id=model_call_id,
            request_hash=wanted_hash,
            request=request,
            outcome=response,
        )

        self._sink.append(answered_call)

        return response


class RecordedModel:
    """A model client that answers from a recording and never reaches a provider at all."""

    def __init__(self, calls: Sequence[RecordedCall]) -> None:
        """Index a recording by the hash of each call's own request.

        Args:
            calls: The recorded calls, in the order they were recorded. Several calls may share a
                hash, and they are served in this order.
        """
        self._calls: tuple[RecordedCall, ...] = tuple(calls)

        self._queues_by_hash: dict[str, list[RecordedCall]] = {}

        self._totals_by_hash: dict[str, int] = {}

        for one_call in self._calls:
            one_hash = request_hash(one_call.request)

            one_queue = self._queues_by_hash.setdefault(one_hash, [])

            one_queue.append(one_call)

            self._totals_by_hash[one_hash] = len(one_queue)

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Serve one request from the recording.

        Args:
            request: The call to serve, which is matched by ``request_hash``.

        Returns:
            The response that was recorded for this request, or the next one when the request was
            recorded more than once.

        Raises:
            RecordingMissError: If no recording holds this request, or every recording of it has
                already been served.
            ModelError: The recorded failure, rebuilt as the class that was recorded.
        """
        wanted_hash = request_hash(request)

        queued_calls = self._queues_by_hash.get(wanted_hash, [])

        if len(queued_calls) == 0:
            miss_error = self._miss_error(request, wanted_hash)

            raise miss_error

        next_call = queued_calls.pop(0)

        outcome = next_call.outcome

        if isinstance(outcome, ErrorRecord):
            recorded_error = _rebuild_error(outcome)

            raise recorded_error

        recorded_response = outcome

        return recorded_response

    def _miss_error(self, request: ModelRequest, wanted_hash: str) -> RecordingMissError:
        """Return the miss this request earns, told apart by why there is nothing to serve.

        A hash that was recorded and is used up is a different problem from a hash that was never
        recorded, and saying so matters: a diff against the closest recording would, for the
        first, print a request identical to the one that missed.

        Args:
            request: The request that found nothing.
            wanted_hash: Its hash, as printed for a developer to grep a recording for.

        Returns:
            The error to raise, carrying the hash and the reason.
        """
        recorded_total = self._totals_by_hash.get(wanted_hash, 0)

        if recorded_total > 0:
            exhausted_message = (
                f"no recorded call left for request hash {wanted_hash}: the recording holds "
                f"{recorded_total} calls with that hash and every one has been served"
            )

            exhausted_error = RecordingMissError(wanted_hash, exhausted_message)

            return exhausted_error

        if len(self._calls) == 0:
            empty_message = (
                f"no recorded call for request hash {wanted_hash}: this recording holds no "
                "calls at all"
            )

            empty_error = RecordingMissError(wanted_hash, empty_message)

            return empty_error

        requested_entries = _comparison_entries(request)

        closest_index = _closest_call_index(requested_entries, self._calls)

        closest_call = self._calls[closest_index]

        recorded_entries = _comparison_entries(closest_call.request)

        difference = _difference_text(requested_entries, recorded_entries)

        miss_message = (
            f"no recorded call for request hash {wanted_hash}; the closest recorded call is "
            f"{closest_call.model_call_id} and it differs in {difference}"
        )

        miss_error = RecordingMissError(wanted_hash, miss_message)

        return miss_error


def dump_recorded_call(call: RecordedCall) -> str:
    """Dump one recorded call to the JSON text ``parse_recorded_call`` reads back.

    Args:
        call: The call to serialise.

    Returns:
        One line of JSON, with no newline of its own.
    """
    dumped_bytes = RECORDED_CALL_ADAPTER.dump_json(call)

    dumped_text = dumped_bytes.decode()

    return dumped_text


def parse_recorded_call(raw: str | bytes) -> RecordedCall:
    """Parse one recorded call from its JSON form.

    Args:
        raw: The JSON text or bytes of a single recorded call.

    Returns:
        The validated call, with its outcome read as a response or as an error record.

    Raises:
        pydantic.ValidationError: If the JSON is malformed, carries a ``format_version`` this
            module does not write, or fails any field rule of the request or the outcome.
    """
    parsed_call = RECORDED_CALL_ADAPTER.validate_json(raw)

    return parsed_call


def dump_recorded_calls(calls: Sequence[RecordedCall]) -> str:
    """Dump a whole recording to JSONL text, one call per line.

    Args:
        calls: The calls to serialise, in the order they should replay.

    Returns:
        One line per call, each ending in a newline, so an empty recording is an empty string.
    """
    jsonl_text = ""

    for one_call in calls:
        one_line = dump_recorded_call(one_call)

        jsonl_text = jsonl_text + one_line + "\n"

    return jsonl_text


def parse_recorded_calls(text: str) -> tuple[RecordedCall, ...]:
    """Parse a whole recording from JSONL text.

    Every line is parsed, blank lines included, so a file with a stray blank line fails loudly
    instead of being read as a recording with a hole in it.

    Args:
        text: The JSONL text, with one call per line.

    Returns:
        The calls, in file order.

    Raises:
        pydantic.ValidationError: If any line is not one valid recorded call.
    """
    parsed_calls: list[RecordedCall] = []

    for one_line in text.splitlines():
        one_call = parse_recorded_call(one_line)

        parsed_calls.append(one_call)

    calls = tuple(parsed_calls)

    return calls


def save_recorded_calls(calls: Sequence[RecordedCall], path: str | pathlib.Path) -> None:
    """Write a whole recording to a JSONL file, replacing whatever was there.

    Args:
        calls: The calls to write, in the order they should replay.
        path: Where to write them.
    """
    jsonl_text = dump_recorded_calls(calls)

    target_path = pathlib.Path(path)

    target_path.write_text(jsonl_text, encoding="utf-8")


def load_recorded_calls(path: str | pathlib.Path) -> tuple[RecordedCall, ...]:
    """Read a whole recording back from a JSONL file.

    Args:
        path: The file to read.

    Returns:
        The calls, in file order, ready to be handed to ``RecordedModel``.

    Raises:
        OSError: If the file cannot be read.
        pydantic.ValidationError: If any line is not one valid recorded call.
    """
    source_path = pathlib.Path(path)

    jsonl_text = source_path.read_text(encoding="utf-8")

    calls = parse_recorded_calls(jsonl_text)

    return calls
