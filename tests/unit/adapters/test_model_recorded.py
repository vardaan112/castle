"""Recording a run's model calls, writing them to JSONL, and replaying them with no provider.

The point of the pair is that a replay is free, offline and exact. Each of those three words is a
separate way for it to go wrong, so each has its own tests here.

**Free and offline.** A replay must reach no client at all. "The responses matched" does not say
that: a model that fell back to the inner client on a miss would also match. So the inner client
is wrapped in a counter and the counter is asserted to be zero after the replay.

**Exact, for failures too.** An outcome is a response *or* a failure, and a failure has to come
back as its own class, because part 6.5's retry rules branch on the class: a ``BadRequestError``
replayed as a ``ServerError`` would turn a test of "never retry this" into a test of "retry it".
``retry_after`` has to survive with it, since that is the only number the retry rules have.

**Ordered.** Two identical requests with two different recorded answers are what say a recording
is a sequence and not a lookup table. A dict keyed by hash passes every other test on this page
and fails that one, which is why it is here with two different responses rather than two equal
ones.

**Loud on a miss.** The miss message is a product surface: it is what a developer reads when a
replay breaks. So the tests assert on its content, field by field, and assert it stays short
enough to read in a pytest failure rather than being two JSON blobs.
"""

import asyncio
import json
import pathlib

import pydantic
import pytest
from pydantic import JsonValue

from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.model_recorded import (
    RecordedCall,
    RecordedModel,
    RecordingMissError,
    RecordingModel,
    dump_recorded_calls,
    load_recorded_calls,
    parse_recorded_calls,
    save_recorded_calls,
)
from chatagent.adapters.model_scripted import ScriptedModel, ScriptStep
from chatagent.domain.fields import canonical_json
from chatagent.ports.ids import MODEL_CALL_ID_PREFIX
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
    ToolChoice,
    ToolSpec,
    request_hash,
)
from tests.builders import (
    make_model_message,
    make_model_request,
    make_model_response,
    make_named_tool_choice,
    make_recorded_call,
    make_redacted_thinking_block,
    make_text_block,
    make_thinking_block,
    make_tool_spec,
)

EXPECTED_FORMAT_VERSION = 1

RECORDING_SEED = 7

RETRY_AFTER_SECONDS = 2.5

BASE_PURPOSE = "worker"

BASE_MODEL = "claude-opus-five"

BASE_SYSTEM = "answer in one line"

BASE_MAX_TOKENS = 999

MAX_MISS_MESSAGE_LENGTH = 500

MAX_MISS_MESSAGE_LINES = 6

RECORDED_FAILURE_CASES = [
    (RateLimitedError(RETRY_AFTER_SECONDS), RateLimitedError),
    (ServerError("upstream fell over"), ServerError),
    (ModelTimeoutError("no answer inside the budget"), ModelTimeoutError),
    (BadRequestError("tool_choice names an unknown tool"), BadRequestError),
]


class CountingClient:
    """Counts every call that reaches the client it wraps, so a replay can be shown to make none."""

    def __init__(self, inner: ModelClient) -> None:
        """Wrap one client and start the count at zero.

        Args:
            inner: The client to count calls to.
        """
        self._inner = inner

        self.call_count = 0

    def forget_the_calls_so_far(self) -> None:
        """Set the count back to zero, so a later phase can be asserted to make no calls."""
        self.call_count = 0

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Count this call and pass it to the wrapped client.

        Args:
            request: The call to make.

        Returns:
            Whatever the wrapped client returned.
        """
        self.call_count = self.call_count + 1

        created = await self._inner.create(request)

        return created


def request_for(
    *, purpose: str, model_name: str, questions: tuple[str, ...], max_tokens: int
) -> ModelRequest:
    """Return a request whose conversation is one user message per question.

    Args:
        purpose: Which caller this request is for.
        model_name: The model the request names.
        questions: One user message per entry, in order.
        max_tokens: The token budget.

    Returns:
        The request.
    """
    messages: list[ModelMessage] = []

    for one_question in questions:
        question_block = make_text_block(text=one_question)

        question_message = make_model_message(role="user", content=(question_block,))

        messages.append(question_message)

    request = make_model_request(
        purpose=purpose,
        model=model_name,
        system=BASE_SYSTEM,
        messages=tuple(messages),
        tools=(),
        tool_choice="auto",
        max_tokens=max_tokens,
        temperature=0.0,
    )

    return request


def plain_request(question: str) -> ModelRequest:
    """Return the standard one-question request, which differs from another only in its text.

    Args:
        question: The text of the question.

    Returns:
        The request.
    """
    built = request_for(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        questions=(question,),
        max_tokens=BASE_MAX_TOKENS,
    )

    return built


def response_saying(answer: str) -> ModelResponse:
    """Return a response carrying one line of text.

    Args:
        answer: The text the model said.

    Returns:
        The response.
    """
    answer_block = make_text_block(text=answer)

    response = make_model_response(
        stop_reason="end_turn", content=(answer_block,), input_tokens=11, output_tokens=7
    )

    return response


def text_of(response: ModelResponse) -> str:
    """Return the text of a response's first block, which a test built as a text block.

    Args:
        response: The response to read.

    Returns:
        The text.
    """
    first_block = response.content[0]

    assert isinstance(first_block, TextBlock)

    block_text = first_block.text

    return block_text


def recorder_over(inner: ModelClient, sink: list[RecordedCall]) -> RecordingModel:
    """Return a recording model over one scripted model, with a seeded id generator.

    Args:
        inner: The client whose calls are recorded.
        sink: Where the records go.

    Returns:
        The recorder.
    """
    ids = SeededIdGen(RECORDING_SEED)

    recorder = RecordingModel(inner, ids, sink)

    return recorder


def replayed_from(sink: list[RecordedCall]) -> RecordedModel:
    """Return a recorded model built from a sink that has been through JSONL and back.

    Going through the text is the point: a replay in a later run reads a file, so a test that
    handed the sink straight to ``RecordedModel`` would never exercise the format.

    Args:
        sink: The records a recording model appended.

    Returns:
        A recorded model over the reloaded records.
    """
    saved_text = dump_recorded_calls(sink)

    loaded_calls = parse_recorded_calls(saved_text)

    replayed = RecordedModel(loaded_calls)

    return replayed


def diff_text_of(raised: RecordingMissError, requests: list[ModelRequest]) -> str:
    """Return a miss message with the request hashes taken out of it.

    The hashes are 64 hex characters, so they hold nearly every digit and would make an assertion
    that a count or a token budget was named pass against a message that never named it.

    Args:
        raised: The miss.
        requests: The requests whose hashes may appear in the message.

    Returns:
        The message, without the hashes.
    """
    stripped_message = str(raised)

    for one_request in requests:
        stripped_message = stripped_message.replace(request_hash(one_request), "")

    return stripped_message


async def test_a_recording_model_is_a_model_client() -> None:
    """A recorder stands in for the client it wraps, so it has to be one."""
    scripted = ScriptedModel(())

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    assert isinstance(recorder, ModelClient)


async def test_a_recorded_model_is_a_model_client() -> None:
    """A replay stands in for a client too, with nothing behind it."""
    replayed = RecordedModel(())

    assert isinstance(replayed, ModelClient)


async def test_a_successful_call_is_recorded_whole_and_its_response_returned() -> None:
    """One call in, one record out, carrying everything a replay needs to serve it again."""
    wanted_response = response_saying("NVDA is up 1.4%")

    steps: tuple[ScriptStep, ...] = (wanted_response,)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    request = plain_request("what is NVDA doing?")

    served = await recorder.create(request)

    assert served == wanted_response

    assert len(sink) == 1

    recorded_call = sink[0]

    assert recorded_call.format_version == EXPECTED_FORMAT_VERSION

    assert recorded_call.request == request

    assert recorded_call.request_hash == request_hash(request)

    assert recorded_call.outcome == wanted_response

    assert recorded_call.model_call_id.startswith(MODEL_CALL_ID_PREFIX)

    assert list(scripted.calls) == [request]


async def test_each_recorded_call_carries_its_own_model_call_id() -> None:
    """Two calls are two records, and a shared id would make a transcript unreadable."""
    steps: tuple[ScriptStep, ...] = (response_saying("first"), response_saying("second"))

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(plain_request("first question"))

    await recorder.create(plain_request("second question"))

    assert len(sink) == 2

    assert sink[0].model_call_id != sink[1].model_call_id


async def test_a_failed_call_is_recorded_before_the_failure_is_re_raised() -> None:
    """The record has to survive the exception, which is the case a happy path skips.

    A recorder that appended only after a successful call would record nothing here, and the
    replay of a run that hit a rate limit would miss on the call that failed.
    """
    scripted_error = RateLimitedError(RETRY_AFTER_SECONDS)

    steps: tuple[ScriptStep, ...] = (scripted_error,)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    request = plain_request("does this fail?")

    with pytest.raises(RateLimitedError):
        await recorder.create(request)

    assert len(sink) == 1

    recorded_call = sink[0]

    assert recorded_call.request == request

    assert recorded_call.request_hash == request_hash(request)

    assert not isinstance(recorded_call.outcome, ModelResponse)


async def test_a_recording_saves_one_json_line_per_call() -> None:
    """JSONL means one call per line, so a long recording streams and diffs line by line."""
    steps: tuple[ScriptStep, ...] = (response_saying("first"), response_saying("second"))

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(plain_request("first question"))

    await recorder.create(plain_request("second question"))

    saved_text = dump_recorded_calls(sink)

    written_lines: list[str] = []

    for one_line in saved_text.splitlines():
        stripped_line = one_line.strip()

        if len(stripped_line) == 0:
            continue

        written_lines.append(stripped_line)

    assert len(written_lines) == 2

    for one_line in written_lines:
        parsed_line = json.loads(one_line)

        assert parsed_line["format_version"] == EXPECTED_FORMAT_VERSION


async def test_a_saved_recording_loads_back_to_the_same_calls() -> None:
    """The format is only useful if what comes back is what went in, record for record."""
    steps: tuple[ScriptStep, ...] = (response_saying("first"), RateLimitedError(None))

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(plain_request("first question"))

    with pytest.raises(RateLimitedError):
        await recorder.create(plain_request("second question"))

    saved_text = dump_recorded_calls(sink)

    loaded_calls = parse_recorded_calls(saved_text)

    assert list(loaded_calls) == list(sink)


async def test_a_recording_keeps_the_model_s_thinking_and_replays_it() -> None:
    """A recording is the one place reasoning is kept, so it survives the JSONL and comes back.

    The chat never sees a thinking block, but a replay has to: a transcript that dropped the
    reasoning would replay a turn the provider never answered and a tool loop never saw.
    """
    thinking_block = make_thinking_block(thinking="NVDA is the ticker", signature="sig_7")

    redacted_block = make_redacted_thinking_block(data="EncRypTeD")

    answer_block = make_text_block(text="out loud")

    reasoned_response = make_model_response(
        stop_reason="end_turn",
        content=(thinking_block, redacted_block, answer_block),
        input_tokens=11,
        output_tokens=7,
    )

    steps: tuple[ScriptStep, ...] = (reasoned_response,)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    request = plain_request("what is NVDA worth?")

    await recorder.create(request)

    saved_text = dump_recorded_calls(sink)

    assert "sig_7" in saved_text

    assert "EncRypTeD" in saved_text

    replaying = replayed_from(sink)

    replayed_response = await replaying.create(request)

    assert replayed_response.content == (thinking_block, redacted_block, answer_block)


def test_an_empty_recording_round_trips_as_an_empty_recording() -> None:
    """A run that made no model call saves and loads as no calls, not as one blank one."""
    saved_text = dump_recorded_calls([])

    loaded_calls = parse_recorded_calls(saved_text)

    assert len(loaded_calls) == 0


async def test_a_recorded_response_is_served_for_an_equal_request() -> None:
    """A replay matches on content, so a freshly built equal request is served."""
    wanted_response = response_saying("NVDA is up 1.4%")

    steps: tuple[ScriptStep, ...] = (wanted_response,)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(plain_request("what is NVDA doing?"))

    replayed = replayed_from(sink)

    served = await replayed.create(plain_request("what is NVDA doing?"))

    assert served == wanted_response


async def test_two_identical_requests_are_served_in_recorded_order() -> None:
    """The same question asked twice gets the first answer, then the second one.

    This is the test a lookup table keyed by hash fails and every other test on this page passes.
    The two recorded responses are deliberately different, because two equal ones would make a
    table and a sequence indistinguishable.
    """
    first_response = response_saying("NVDA is up 1.4%")

    second_response = response_saying("NVDA is up 1.6%")

    steps: tuple[ScriptStep, ...] = (first_response, second_response)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(plain_request("what is NVDA doing?"))

    await recorder.create(plain_request("what is NVDA doing?"))

    assert sink[0].request_hash == sink[1].request_hash

    replayed = replayed_from(sink)

    first_served = await replayed.create(plain_request("what is NVDA doing?"))

    second_served = await replayed.create(plain_request("what is NVDA doing?"))

    assert text_of(first_served) == "NVDA is up 1.4%"

    assert text_of(second_served) == "NVDA is up 1.6%"


async def test_a_repeat_past_the_last_recording_of_a_request_is_a_miss() -> None:
    """A third ask of a question recorded twice has nothing left to serve, so it is loud.

    This is the reading taken of a recording being a sequence: there is no unserved recording for
    the third call, and a replay that invented one by repeating the last answer would hide exactly
    the extra call a replay exists to catch.
    """
    steps: tuple[ScriptStep, ...] = (response_saying("first"), response_saying("second"))

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(plain_request("what is NVDA doing?"))

    await recorder.create(plain_request("what is NVDA doing?"))

    replayed = replayed_from(sink)

    await replayed.create(plain_request("what is NVDA doing?"))

    await replayed.create(plain_request("what is NVDA doing?"))

    with pytest.raises(RecordingMissError):
        await replayed.create(plain_request("what is NVDA doing?"))


async def test_two_different_requests_are_each_served_from_their_own_recordings() -> None:
    """A replay is keyed by the request, so the order the replay asks in does not matter."""
    nvda_response = response_saying("NVDA is up 1.4%")

    amd_response = response_saying("AMD is down 0.3%")

    steps: tuple[ScriptStep, ...] = (nvda_response, amd_response)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(plain_request("what is NVDA doing?"))

    await recorder.create(plain_request("what is AMD doing?"))

    replayed = replayed_from(sink)

    amd_served = await replayed.create(plain_request("what is AMD doing?"))

    nvda_served = await replayed.create(plain_request("what is NVDA doing?"))

    assert amd_served == amd_response

    assert nvda_served == nvda_response


@pytest.mark.parametrize(("scripted_error", "expected_type"), RECORDED_FAILURE_CASES)
async def test_a_recorded_failure_is_re_raised_as_its_own_class(
    scripted_error: ModelError, expected_type: type[ModelError]
) -> None:
    """Each of the four failures replays as itself, not as a generic ``ModelError``.

    The taxonomy is what part 6.5's retry rules read, so a replay that flattened the four into
    their base class would turn a test of the retry rules into a test of nothing.
    """
    steps: tuple[ScriptStep, ...] = (scripted_error,)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    with pytest.raises(expected_type):
        await recorder.create(plain_request("does this fail?"))

    replayed = replayed_from(sink)

    with pytest.raises(expected_type) as raised:
        await replayed.create(plain_request("does this fail?"))

    assert type(raised.value) is expected_type


async def test_a_replayed_rate_limit_keeps_the_wait_the_provider_asked_for() -> None:
    """``retry_after`` is the only number the retry rules have, so it has to survive the file."""
    steps: tuple[ScriptStep, ...] = (RateLimitedError(RETRY_AFTER_SECONDS),)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    with pytest.raises(RateLimitedError):
        await recorder.create(plain_request("does this fail?"))

    replayed = replayed_from(sink)

    with pytest.raises(RateLimitedError) as raised:
        await replayed.create(plain_request("does this fail?"))

    assert raised.value.retry_after == RETRY_AFTER_SECONDS


async def test_a_replayed_rate_limit_with_no_guidance_keeps_the_absence() -> None:
    """No guidance is a real answer, and a replay that invented one would change the backoff."""
    steps: tuple[ScriptStep, ...] = (RateLimitedError(None),)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    with pytest.raises(RateLimitedError):
        await recorder.create(plain_request("does this fail?"))

    replayed = replayed_from(sink)

    with pytest.raises(RateLimitedError) as raised:
        await replayed.create(plain_request("does this fail?"))

    assert raised.value.retry_after is None


async def recorded_over(request: ModelRequest) -> list[RecordedCall]:
    """Return a one-call recording of a successful call for the given request.

    Args:
        request: The request to record a call for.

    Returns:
        The sink, holding one record.
    """
    steps: tuple[ScriptStep, ...] = (response_saying("the recorded answer"),)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(request)

    return sink


async def test_a_miss_names_the_hash_of_the_request_that_was_not_recorded() -> None:
    """The hash is the key, so it is the one thing a developer needs to grep the recording for."""
    recorded_request = plain_request("what is NVDA doing?")

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = plain_request("what is AMD doing?")

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    assert request_hash(wanted_request) in str(raised.value)


async def test_a_miss_against_an_empty_recording_still_names_the_hash() -> None:
    """An empty recording has no closest request, which must not stop the miss being reported."""
    replayed = RecordedModel(())

    wanted_request = plain_request("what is NVDA doing?")

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    assert request_hash(wanted_request) in str(raised.value)


async def test_a_miss_names_the_purpose_when_the_purpose_differs() -> None:
    """Purpose is read first, because a call made by the wrong caller is the commonest break."""
    recorded_request = request_for(
        purpose="worker",
        model_name=BASE_MODEL,
        questions=("what is NVDA doing?",),
        max_tokens=BASE_MAX_TOKENS,
    )

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = request_for(
        purpose="intake",
        model_name=BASE_MODEL,
        questions=("what is NVDA doing?",),
        max_tokens=BASE_MAX_TOKENS,
    )

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "purpose" in message

    assert "intake" in message

    assert "worker" in message


async def test_a_miss_names_the_model_when_only_the_model_differs() -> None:
    """A recording made against one model cannot answer for another, and says which two."""
    recorded_request = request_for(
        purpose=BASE_PURPOSE,
        model_name="claude-opus-five",
        questions=("what is NVDA doing?",),
        max_tokens=BASE_MAX_TOKENS,
    )

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = request_for(
        purpose=BASE_PURPOSE,
        model_name="claude-haiku-four",
        questions=("what is NVDA doing?",),
        max_tokens=BASE_MAX_TOKENS,
    )

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "model" in message

    assert "claude-haiku-four" in message

    assert "claude-opus-five" in message


async def test_a_miss_names_the_message_count_when_the_conversation_is_a_different_length() -> None:
    """A conversation that grew by a message is the second thing to look at, before its content."""
    recorded_request = request_for(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        questions=("one", "two"),
        max_tokens=BASE_MAX_TOKENS,
    )

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = request_for(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        questions=("one", "two", "three", "four"),
        max_tokens=BASE_MAX_TOKENS,
    )

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "message" in message

    stripped_message = diff_text_of(raised.value, [wanted_request, recorded_request])

    assert "4" in stripped_message

    assert "2" in stripped_message


async def test_a_miss_names_the_first_differing_message_when_the_lengths_match() -> None:
    """Two conversations the same length differ at one message, and the diff says which."""
    recorded_request = request_for(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        questions=("same", "gold"),
        max_tokens=BASE_MAX_TOKENS,
    )

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = request_for(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        questions=("same", "bonds"),
        max_tokens=BASE_MAX_TOKENS,
    )

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "message" in message

    assert "bonds" in message

    assert "gold" in message

    stripped_message = diff_text_of(raised.value, [wanted_request, recorded_request])

    assert "1" in stripped_message


async def test_a_miss_names_the_purpose_before_the_message_when_both_differ() -> None:
    """The order is the diff's whole value: one field, the one worth reading first.

    A diff that listed everything would be a wall of text with the answer somewhere in it, which
    is what reading "purpose and model first" rules out. So the differing message must not appear
    when the purpose already differs.
    """
    recorded_request = request_for(
        purpose="worker",
        model_name=BASE_MODEL,
        questions=("gold",),
        max_tokens=BASE_MAX_TOKENS,
    )

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = request_for(
        purpose="intake",
        model_name=BASE_MODEL,
        questions=("bonds",),
        max_tokens=BASE_MAX_TOKENS,
    )

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "purpose" in message

    assert "bonds" not in message

    assert "gold" not in message


async def test_a_miss_names_a_setting_that_differs_when_nothing_earlier_does() -> None:
    """A field outside the four the order names is still named rather than left unexplained.

    This is the reading taken of "the first differing field": a replay that missed on a token
    budget and said only that the hashes differ would leave a developer with nowhere to start.
    """
    recorded_request = request_for(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        questions=("what is NVDA doing?",),
        max_tokens=256,
    )

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = request_for(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        questions=("what is NVDA doing?",),
        max_tokens=512,
    )

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "max_tokens" in message

    assert "512" in message

    assert "256" in message


async def test_a_miss_is_short_enough_to_read_in_a_pytest_failure() -> None:
    """A miss is read, not parsed, so it names one field rather than dumping two requests."""
    recorded_request = request_for(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        questions=("what is NVDA doing?", "and what about AMD?"),
        max_tokens=BASE_MAX_TOKENS,
    )

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = request_for(
        purpose="intake",
        model_name="claude-haiku-four",
        questions=("something else entirely",),
        max_tokens=256,
    )

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert len(message) <= MAX_MISS_MESSAGE_LENGTH

    assert message.count("\n") <= MAX_MISS_MESSAGE_LINES

    assert canonical_json(wanted_request) not in message

    assert canonical_json(recorded_request) not in message


async def test_a_recorded_run_replays_without_reaching_the_inner_model() -> None:
    """The headline round trip: record a run with a failure in it, then replay it for free.

    The counter is the part that makes this more than "the responses matched". A replay that fell
    back to the inner client on a miss, or that wrapped it rather than replacing it, would match
    every response here and still make calls, which in a real suite means a bill and a flake.
    """
    first_response = response_saying("NVDA is up 1.4%")

    scripted_error = RateLimitedError(RETRY_AFTER_SECONDS)

    last_response = response_saying("AMD is down 0.3%")

    steps: tuple[ScriptStep, ...] = (first_response, scripted_error, last_response)

    scripted = ScriptedModel(steps)

    counting = CountingClient(scripted)

    sink: list[RecordedCall] = []

    recorder = recorder_over(counting, sink)

    first_served = await recorder.create(plain_request("what is NVDA doing?"))

    with pytest.raises(RateLimitedError):
        await recorder.create(plain_request("and what about bonds?"))

    last_served = await recorder.create(plain_request("what is AMD doing?"))

    assert first_served == first_response

    assert last_served == last_response

    assert counting.call_count == 3

    assert len(sink) == 3

    saved_text = dump_recorded_calls(sink)

    loaded_calls = parse_recorded_calls(saved_text)

    assert len(loaded_calls) == 3

    replayed = RecordedModel(loaded_calls)

    counting.forget_the_calls_so_far()

    replayed_first = await replayed.create(plain_request("what is NVDA doing?"))

    with pytest.raises(RateLimitedError) as raised:
        await replayed.create(plain_request("and what about bonds?"))

    replayed_last = await replayed.create(plain_request("what is AMD doing?"))

    assert replayed_first == first_response

    assert replayed_last == last_response

    assert type(raised.value) is RateLimitedError

    assert raised.value.retry_after == RETRY_AFTER_SECONDS

    assert counting.call_count == 0

    assert len(scripted.calls) == 3


def request_with_schema(schema: JsonValue) -> ModelRequest:
    """Return a fixed request whose one tool carries the given input schema.

    Args:
        schema: The tool's input schema, as arbitrary JSON.

    Returns:
        The request, identical in every other field.
    """
    question_block = make_text_block(text="what is NVDA doing?")

    question_message = make_model_message(role="user", content=(question_block,))

    quote_tool = make_tool_spec(
        name="quote", description="one quote", input_schema=schema, strict=True
    )

    request = make_model_request(
        purpose=BASE_PURPOSE,
        model=BASE_MODEL,
        system=BASE_SYSTEM,
        messages=(question_message,),
        tools=(quote_tool,),
        tool_choice="auto",
        max_tokens=BASE_MAX_TOKENS,
        temperature=0.0,
    )

    return request


async def test_a_miss_names_the_system_prompt_when_only_the_system_prompt_differs() -> None:
    """A changed system prompt is a different call, and the diff names that field too."""
    recorded_request = make_model_request(
        purpose=BASE_PURPOSE,
        model=BASE_MODEL,
        system="answer in one line",
        messages=(),
        tools=(),
        tool_choice="auto",
        max_tokens=BASE_MAX_TOKENS,
        temperature=0.0,
    )

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    wanted_request = make_model_request(
        purpose=BASE_PURPOSE,
        model=BASE_MODEL,
        system="answer in three lines",
        messages=(),
        tools=(),
        tool_choice="auto",
        max_tokens=BASE_MAX_TOKENS,
        temperature=0.0,
    )

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "system" in message

    assert "three lines" in message

    assert "one line" in message


async def test_a_miss_whose_closest_request_compares_equal_still_reports_the_hash() -> None:
    """The one case where a miss has no differing field to name, and it must not crash.

    ``{"limit": 1}`` and ``{"limit": 1.0}`` are equal in Python and different in JSON, so these
    two requests are equal models with different hashes: the known limit that
    ``tests/unit/ports/test_model_hash.py`` pins. A replay therefore can miss on a request whose
    closest recording differs in no field at all, and the miss has to degrade to the hash rather
    than raising something else while trying to explain itself.
    """
    integer_schema: JsonValue = {"limit": 1}

    float_schema: JsonValue = {"limit": 1.0}

    recorded_request = request_with_schema(integer_schema)

    wanted_request = request_with_schema(float_schema)

    assert recorded_request == wanted_request

    assert request_hash(recorded_request) != request_hash(wanted_request)

    sink = await recorded_over(recorded_request)

    replayed = replayed_from(sink)

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert request_hash(wanted_request) in message

    assert len(message) <= MAX_MISS_MESSAGE_LENGTH


async def test_a_recording_saves_to_a_file_and_loads_back_the_same_calls(
    tmp_path: pathlib.Path,
) -> None:
    """The path helpers are what a real recording uses, so they are exercised rather than assumed.

    The rest of this file goes through the text helpers, which keeps it free of file handles under
    ``filterwarnings = ["error"]``. But a recorded session is saved to and loaded from a file, and a
    pair of helpers nothing calls is a pair of helpers nobody has checked. Both paths through
    ``pathlib`` are covered here: a ``Path`` and the ``str`` the signature also accepts.
    """
    scripted = ScriptedModel([response_saying("and back again")])

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    await recorder.create(plain_request("to a file"))

    calls = list(sink)

    path_target = tmp_path / "recording.jsonl"

    save_recorded_calls(calls, path_target)

    from_path = load_recorded_calls(path_target)

    assert from_path == tuple(calls)

    text_target = tmp_path / "as-text.jsonl"

    save_recorded_calls(calls, str(text_target))

    from_text_path = load_recorded_calls(str(text_target))

    assert from_text_path == tuple(calls)


QUOTE_TOOL = make_tool_spec(
    name="quote", description="one quote for one ticker", input_schema=None, strict=True
)

NAMED_QUOTE_CHOICE = make_named_tool_choice(tool="quote")

OTHER_MODEL = "claude-haiku-four"

MAX_SHOWN_VALUE_LENGTH = 120

LONG_RECORDED_SYSTEM = "r" * 300

LONG_WANTED_SYSTEM = "q" * 300

THIS_FORMAT_VERSION_TEXT = '"format_version":1'

LATER_FORMAT_VERSION_TEXT = '"format_version":2'

UNRECORDED_FAILURE_CLASSES = [ValueError, asyncio.CancelledError]


class FutureProviderError(ModelError):
    """A provider failure from outside the port's closed taxonomy, as a later build might add."""


class GatedClient:
    """A client whose first call cannot finish until its second call has, with no clock at all."""

    def __init__(self, responses: tuple[ModelResponse, ...]) -> None:
        """Hold one response per call and the gate the first call waits on.

        Args:
            responses: One response per call, in the order the calls start.
        """
        self._responses = responses

        self._started_count = 0

        self._second_call_finished = asyncio.Event()

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Answer one call, making the first one wait until a later one has finished.

        Args:
            request: The call to answer.

        Returns:
            The response for this call's place in the start order.
        """
        call_index = self._started_count

        self._started_count = self._started_count + 1

        if call_index == 0:
            await self._second_call_finished.wait()

            first_response = self._responses[0]

            return first_response

        self._second_call_finished.set()

        later_response = self._responses[call_index]

        return later_response


def record_of(request: ModelRequest, answer: str, call_id: str) -> RecordedCall:
    """Return one recorded successful call, built through the builder rather than by recording.

    The tests below need two or three recordings whose requests they chose field by field, which
    is what a builder is for; the recording model has its own tests above.

    Args:
        request: The request the call was made with.
        answer: The text the recorded response carries.
        call_id: The record's own model call id, which a miss message names.

    Returns:
        The record.
    """
    recorded_call = make_recorded_call(
        format_version=EXPECTED_FORMAT_VERSION,
        model_call_id=call_id,
        request_hash=request_hash(request),
        request=request,
        outcome=response_saying(answer),
    )

    return recorded_call


def request_with_settings(
    *, tools: tuple[ToolSpec, ...], tool_choice: ToolChoice, temperature: float
) -> ModelRequest:
    """Return the standard request with the three settings no other test on this page varies.

    Args:
        tools: The tools offered to the model.
        tool_choice: Whether and which tool the model must call.
        temperature: The sampling temperature.

    Returns:
        The request, identical in every other field.
    """
    question_block = make_text_block(text="what is NVDA doing?")

    question_message = make_model_message(role="user", content=(question_block,))

    built = make_model_request(
        purpose=BASE_PURPOSE,
        model=BASE_MODEL,
        system=BASE_SYSTEM,
        messages=(question_message,),
        tools=tools,
        tool_choice=tool_choice,
        max_tokens=BASE_MAX_TOKENS,
        temperature=temperature,
    )

    return built


def detailed_request(
    *, purpose: str, model_name: str, question: str, system: str, max_tokens: int
) -> ModelRequest:
    """Return a one-message request with every field a closeness test varies.

    Args:
        purpose: Which caller the request is for.
        model_name: The model the request names.
        question: The one user message's text.
        system: The system prompt.
        max_tokens: The token budget.

    Returns:
        The request.
    """
    question_block = make_text_block(text=question)

    question_message = make_model_message(role="user", content=(question_block,))

    built = make_model_request(
        purpose=purpose,
        model=model_name,
        system=system,
        messages=(question_message,),
        tools=(),
        tool_choice="auto",
        max_tokens=max_tokens,
        temperature=0.0,
    )

    return built


async def test_a_miss_names_the_three_settings_nothing_else_makes_differ() -> None:
    """Every field of a request is in the miss diff, including the last three.

    The diff names the *first* differing field, and that claim holds only while the diff compares
    every field the hash is taken from. A field left out of the comparison is not a diff with a
    gap in it: a miss that differed only in that field reports the *first* field instead, with two
    identical values, which reads as a diff that explains nothing. Only a test that misses on the
    field can catch that, and these three are the fields no other test here makes differ.
    """
    cases = [
        (
            request_with_settings(tools=(), tool_choice="auto", temperature=0.0),
            request_with_settings(tools=(QUOTE_TOOL,), tool_choice="auto", temperature=0.0),
            "tool count: recorded '0', requested '1'",
        ),
        (
            request_with_settings(tools=(), tool_choice="auto", temperature=0.0),
            request_with_settings(tools=(), tool_choice=NAMED_QUOTE_CHOICE, temperature=0.0),
            "tool_choice: recorded 'auto'",
        ),
        (
            request_with_settings(tools=(), tool_choice="auto", temperature=0.0),
            request_with_settings(tools=(), tool_choice="auto", temperature=0.5),
            "temperature: recorded '0.0', requested '0.5'",
        ),
    ]

    for one_case in cases:
        recorded_request = one_case[0]

        wanted_request = one_case[1]

        expected_fragment = one_case[2]

        one_record = record_of(recorded_request, "the recorded answer", "mc_only")

        replayed = RecordedModel([one_record])

        with pytest.raises(RecordingMissError) as raised:
            await replayed.create(wanted_request)

        assert expected_fragment in str(raised.value), expected_fragment


async def test_the_closest_recording_is_the_one_that_agrees_on_the_most_fields() -> None:
    """With more than one recording, the diff is against the nearest, and names which it was.

    A miss against one recording cannot tell one closeness rule from another, because any rule at
    all picks the only candidate. These two are built so that counting every field that agrees and
    counting only the fields that agree *before* the first difference choose differently: the near
    recording differs in the very first field and in nothing else, the far one agrees on that
    field and differs in four others. A replay that stopped counting at the first difference, or
    that picked the worst match, would explain the miss against a recording that has almost
    nothing to do with it.
    """
    wanted_request = detailed_request(
        purpose="intake",
        model_name=BASE_MODEL,
        question="gold",
        system=BASE_SYSTEM,
        max_tokens=BASE_MAX_TOKENS,
    )

    near_request = detailed_request(
        purpose="worker",
        model_name=BASE_MODEL,
        question="gold",
        system=BASE_SYSTEM,
        max_tokens=BASE_MAX_TOKENS,
    )

    far_request = detailed_request(
        purpose="intake",
        model_name=OTHER_MODEL,
        question="bonds",
        system="answer in three lines",
        max_tokens=256,
    )

    near_record = record_of(near_request, "the near answer", "mc_near")

    far_record = record_of(far_request, "the far answer", "mc_far")

    replayed = RecordedModel([near_record, far_record])

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "mc_near" in message

    assert "purpose: recorded 'worker', requested 'intake'" in message

    assert OTHER_MODEL not in message


async def test_a_tie_for_the_closest_recording_goes_to_the_earlier_one() -> None:
    """Two recordings equally close are not a coin toss: the one recorded first is reported.

    The tie-break is the difference between a miss message that reads the same on every run and
    one that depends on an index. Both of these recordings differ from the wanted request in
    exactly one field, so only the order they were recorded in can choose between them.
    """
    wanted_request = detailed_request(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        question="gold",
        system=BASE_SYSTEM,
        max_tokens=BASE_MAX_TOKENS,
    )

    first_request = detailed_request(
        purpose="intake",
        model_name=BASE_MODEL,
        question="gold",
        system=BASE_SYSTEM,
        max_tokens=BASE_MAX_TOKENS,
    )

    second_request = detailed_request(
        purpose=BASE_PURPOSE,
        model_name=OTHER_MODEL,
        question="gold",
        system=BASE_SYSTEM,
        max_tokens=BASE_MAX_TOKENS,
    )

    first_record = record_of(first_request, "the first answer", "mc_first")

    second_record = record_of(second_request, "the second answer", "mc_second")

    replayed = RecordedModel([first_record, second_record])

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "mc_first" in message

    assert "purpose: recorded 'intake', requested 'worker'" in message

    assert OTHER_MODEL not in message


async def test_a_miss_cuts_both_long_values_short_and_says_which_side_is_which() -> None:
    """A long field is cut on both sides of the diff, and each side keeps its own label.

    ``test_a_miss_is_short_enough_to_read_in_a_pytest_failure`` misses on a short field, so the cut
    is never exercised there and a diff that printed a whole four-thousand-character system prompt
    would pass it. This misses on a long one, which is what a real replay breaks on. It also pins
    which of the two values is the recorded one: a diff that labelled them the other way round
    would send a developer to change the side that was already right.
    """
    recorded_request = detailed_request(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        question="gold",
        system=LONG_RECORDED_SYSTEM,
        max_tokens=BASE_MAX_TOKENS,
    )

    wanted_request = detailed_request(
        purpose=BASE_PURPOSE,
        model_name=BASE_MODEL,
        question="gold",
        system=LONG_WANTED_SYSTEM,
        max_tokens=BASE_MAX_TOKENS,
    )

    one_record = record_of(recorded_request, "the recorded answer", "mc_only")

    replayed = RecordedModel([one_record])

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    shown_recorded = LONG_RECORDED_SYSTEM[:MAX_SHOWN_VALUE_LENGTH]

    shown_wanted = LONG_WANTED_SYSTEM[:MAX_SHOWN_VALUE_LENGTH]

    expected_fragment = f"system: recorded {shown_recorded!r}, requested {shown_wanted!r}"

    assert expected_fragment in message

    assert len(message) <= MAX_MISS_MESSAGE_LENGTH


async def test_a_miss_names_the_purpose_before_a_differing_system_prompt() -> None:
    """Purpose is read first, so a system prompt that also differs stays out of the message.

    ``test_a_miss_names_the_purpose_before_the_message_when_both_differ`` pins this for a message.
    A system prompt is the other field long enough to bury the answer, and it sits after purpose
    and model in the order for the same reason.
    """
    recorded_request = detailed_request(
        purpose="worker",
        model_name=BASE_MODEL,
        question="gold",
        system="answer in one line",
        max_tokens=BASE_MAX_TOKENS,
    )

    wanted_request = detailed_request(
        purpose="intake",
        model_name=BASE_MODEL,
        question="gold",
        system="answer in three lines",
        max_tokens=BASE_MAX_TOKENS,
    )

    one_record = record_of(recorded_request, "the recorded answer", "mc_only")

    replayed = RecordedModel([one_record])

    with pytest.raises(RecordingMissError) as raised:
        await replayed.create(wanted_request)

    message = str(raised.value)

    assert "purpose: recorded 'worker', requested 'intake'" in message

    assert "one line" not in message

    assert "three lines" not in message


async def test_a_replay_keys_on_the_request_and_not_on_the_stored_hash() -> None:
    """The stored hash is a grep handle, not the key, so a wrong one cannot misdirect a replay.

    ``RecordedCall.request_hash`` is written down so a developer can find a call in a JSONL file
    by the hash a miss printed. Nothing recomputes it on load, so a file whose hashes were edited
    by hand, or written by a build whose rendering has since moved, would miss on every call if
    the index were keyed by that field. It is keyed by the hash of the request it holds instead.
    """
    recorded_request = plain_request("what is NVDA doing?")

    wanted_response = response_saying("the recorded answer")

    mislabelled_call = make_recorded_call(
        format_version=EXPECTED_FORMAT_VERSION,
        model_call_id="mc_mislabelled",
        request_hash="0" * 64,
        request=recorded_request,
        outcome=wanted_response,
    )

    replayed = RecordedModel([mislabelled_call])

    served = await replayed.create(plain_request("what is NVDA doing?"))

    assert served == wanted_response


async def test_a_recording_written_by_a_later_format_is_refused_rather_than_read() -> None:
    """``format_version`` is load-bearing, and rejection is the whole of what it does today.

    The field is there so a recording written by a later build can be rejected or migrated.
    Nothing migrates yet, so the ``Literal[1]`` that refuses an unknown version is its entire
    behaviour: widened to a plain ``int``, a file written by a format that moved a response's
    shape would load and replay as though this build had recorded it. When a migration does
    arrive, this is the test to change, with a reason.
    """
    one_record = record_of(plain_request("what is NVDA doing?"), "the recorded answer", "mc_only")

    this_version_text = dump_recorded_calls([one_record])

    later_version_text = this_version_text.replace(
        THIS_FORMAT_VERSION_TEXT, LATER_FORMAT_VERSION_TEXT
    )

    assert later_version_text != this_version_text

    with pytest.raises(pydantic.ValidationError):
        parse_recorded_calls(later_version_text)


async def test_a_blank_line_in_a_recording_is_refused_rather_than_skipped() -> None:
    """A recording with a hole in it is a truncated or badly merged file, and it has to be loud.

    Every line is parsed, blank ones included. Skipping them would read a file that lost a line to
    a bad merge as a complete recording one call short, and the replay would then miss on a call
    that *was* recorded, reporting the one failure a recording exists to rule out as its opposite.
    """
    first_record = record_of(plain_request("first question"), "first", "mc_first")

    second_record = record_of(plain_request("second question"), "second", "mc_second")

    whole_text = dump_recorded_calls([first_record, second_record])

    assert len(parse_recorded_calls(whole_text)) == 2

    holed_text = whole_text.replace("\n", "\n\n", 1)

    with pytest.raises(pydantic.ValidationError):
        parse_recorded_calls(holed_text)


@pytest.mark.parametrize("failure_class", UNRECORDED_FAILURE_CLASSES)
async def test_a_failure_that_is_not_a_model_error_propagates_unrecorded(
    failure_class: type[BaseException],
) -> None:
    """Only a provider failure belongs in a transcript, and a cancellation is not one.

    ``create`` records a ``ModelError`` and re-raises it. Anything else is not this module's to
    describe: a cancellation is the system taking the call away, and a ``ValueError`` out of a
    broken adapter is a bug, and a replay should reproduce neither. Widened to ``BaseException``,
    the recorder would look the class up in the port's closed taxonomy, fail to find it, and
    replace the cancellation with a ``KeyError``, which is how a cancel stops being a cancel.
    """

    def raise_the_failure(request: ModelRequest) -> ModelResponse:
        failure = failure_class("not a provider failure")

        raise failure

    steps: tuple[ScriptStep, ...] = (raise_the_failure,)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    with pytest.raises(failure_class):
        await recorder.create(plain_request("does this fail?"))

    assert len(sink) == 0


async def test_a_model_error_outside_the_taxonomy_stops_the_recording_loudly() -> None:
    """A failure class the port does not name must not be written down as something else.

    The taxonomy is closed because part 6.5's retry rules read the class, so flattening an unknown
    subclass into the base ``ModelError`` would record a failure that replays as a different retry
    decision from the one the provider forced. The lookup raises instead, naming the class it
    could not place, with the original failure still on the raised error's context.
    """
    future_error = FutureProviderError("from a provider this build predates")

    steps: tuple[ScriptStep, ...] = (future_error,)

    scripted = ScriptedModel(steps)

    sink: list[RecordedCall] = []

    recorder = recorder_over(scripted, sink)

    with pytest.raises(KeyError) as raised:
        await recorder.create(plain_request("does this fail?"))

    assert "FutureProviderError" in str(raised.value)

    assert len(sink) == 0


async def test_concurrent_recordings_keep_their_ids_in_the_order_the_calls_started() -> None:
    """The sink holds completion order and the ids hold start order, so one recovers the other.

    ``RecordingModel`` awaits the inner client, so under concurrency the call that finishes first
    is appended first and a transcript read straight off the sink is in completion order. The id is
    minted *before* the call for exactly that reason: sorting by it recovers the order the calls
    were made in. Minted after the call instead, both orders would be completion order and the
    order the calls were started in would be gone for good.
    """
    slow_response = response_saying("the slow answer")

    quick_response = response_saying("the quick answer")

    gated = GatedClient((slow_response, quick_response))

    sink: list[RecordedCall] = []

    recorder = recorder_over(gated, sink)

    slow_request = plain_request("the slow question")

    quick_request = plain_request("the quick question")

    await asyncio.gather(recorder.create(slow_request), recorder.create(quick_request))

    assert len(sink) == 2

    assert sink[0].request == quick_request

    assert sink[1].request == slow_request

    assert sink[1].model_call_id < sink[0].model_call_id
