"""The real Anthropic adapter, driven entirely through an injected ``httpx2.MockTransport``.

Every test in this module is held off the network twice over: the SDK client is built over a mock
transport, and an autouse fixture makes any attempt to open a real socket fail loudly. The one
test that is allowed out is marked ``live`` and is deselected by ``-m 'not live'``.
"""

import json
import os
import socket
from collections.abc import Callable, Mapping
from typing import Literal

import anthropic
import httpx2
import pytest
from pydantic import JsonValue

from chatagent.adapters.model_anthropic import (
    ANTHROPIC_KEY_ENVIRONMENT_VARIABLE,
    DEFAULT_INTAKE_MODEL,
    DEFAULT_WORKER_MODEL,
    INTAKE_MODEL_ENVIRONMENT_VARIABLE,
    NO_SDK_RETRIES,
    REQUIRED_TEMPERATURE,
    STOP_REASONS,
    WORKER_MODEL_ENVIRONMENT_VARIABLE,
    AnthropicModelClient,
    ModelNames,
    mapped_model_error,
    model_names_from_environment,
    model_names_from_os_environment,
)
from chatagent.ports.model import (
    BadRequestError,
    ModelClient,
    ModelError,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelTimeoutError,
    NamedToolChoice,
    RateLimitedError,
    RedactedThinkingBlock,
    ServerError,
    TextBlock,
    ThinkingBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)

ModelPurpose = Literal["intake", "worker", "fast_take"]

OFFLINE_KEY = "sk-ant-offline-test-key"

CLASSIFY_SCHEMA: JsonValue = {
    "type": "object",
    "additionalProperties": False,
    "properties": {},
}

LIVE_MAX_TOKENS = 200

LIVE_QUESTION = "Alice: what's the price of NVDA?"


class SocketBlockedError(Exception):
    """A test tried to open a real socket, which this module does not allow."""


@pytest.fixture(autouse=True)
def no_sockets(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every real socket this module could open fail, except in the live test.

    Args:
        request: The test being set up, which is read for the ``live`` mark.
        monkeypatch: How the socket entry points are replaced.
    """
    live_marker = request.node.get_closest_marker("live")

    if live_marker is not None:
        return

    def refuse(*arguments: object, **keywords: object) -> None:
        blocked = SocketBlockedError(f"a test opened a socket: {arguments!r} {keywords!r}")

        raise blocked

    monkeypatch.setattr(socket.socket, "connect", refuse)

    monkeypatch.setattr(socket.socket, "connect_ex", refuse)

    monkeypatch.setattr(socket, "create_connection", refuse)


class Transcript:
    """Every HTTP request one test's client made, and the replies it was given."""

    def __init__(self, replies: list[httpx2.Response | Exception]) -> None:
        """Hold the replies to serve, one per request, in order.

        Args:
            replies: What to answer with. A response is returned and an exception is raised,
                which is how a transport-level timeout is driven.
        """
        self._replies = replies

        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Record one request and serve the reply standing next in line.

        Args:
            request: What the SDK sent.

        Returns:
            The scripted response.

        Raises:
            Exception: The scripted exception, when the next reply is one.
            AssertionError: If more requests were made than the test scripted replies for.
        """
        self.requests.append(request)

        call_number = len(self.requests)

        reply_count = len(self._replies)

        assert call_number <= reply_count, (
            f"call {call_number} has no scripted reply; the script holds {reply_count}"
        )

        reply = self._replies[call_number - 1]

        if isinstance(reply, Exception):
            raise reply

        return reply

    def body_of(self, call_number: int) -> Mapping[str, object]:
        """Return the JSON body one call sent.

        Args:
            call_number: Which call to read, counting from one.

        Returns:
            The decoded body.
        """
        request = self.requests[call_number - 1]

        decoded = json.loads(request.content)

        body: Mapping[str, object] = decoded

        return body


def message_body(
    content: list[Mapping[str, object]],
    stop_reason: object = "end_turn",
    input_tokens: int = 11,
    output_tokens: int = 7,
) -> Mapping[str, object]:
    """Return one provider message as the wire sends it.

    Args:
        content: The content blocks.
        stop_reason: What stopped the turn, which a test may make unreadable.
        input_tokens: The prompt's token count.
        output_tokens: The answer's token count.

    Returns:
        The response body.
    """
    body: Mapping[str, object] = {
        "id": "msg_offline",
        "type": "message",
        "role": "assistant",
        "model": DEFAULT_INTAKE_MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }

    return body


def text_reply(text: str = "hello") -> httpx2.Response:
    """Return a 200 carrying one text block.

    Args:
        text: What the model said.

    Returns:
        The response.
    """
    body = message_body([{"type": "text", "text": text}])

    reply = httpx2.Response(200, json=body)

    return reply


def client_over(transcript: Transcript) -> AnthropicModelClient:
    """Return an adapter whose only transport is one test's transcript.

    Args:
        transcript: The handler every call goes to.

    Returns:
        The adapter.
    """
    transport = httpx2.MockTransport(transcript.handle)

    http_client = httpx2.AsyncClient(transport=transport)

    adapter = AnthropicModelClient(OFFLINE_KEY, http_client=http_client)

    return adapter


def make_request(
    tool_choice: ToolChoice = "auto",
    tools: tuple[ToolSpec, ...] | None = None,
    messages: tuple[ModelMessage, ...] | None = None,
    temperature: float = REQUIRED_TEMPERATURE,
    purpose: ModelPurpose = "intake",
    model: str = DEFAULT_INTAKE_MODEL,
) -> ModelRequest:
    """Return one model request, with the parts a test cares about and defaults for the rest.

    Args:
        tool_choice: How the model may use its tools.
        tools: The tools offered, or None for one strict classify tool.
        messages: The conversation, or None for one plain user turn.
        temperature: What sampling the request asks for.
        purpose: Which half of the system is asking.
        model: The model to call.

    Returns:
        The request.
    """
    chosen_tools = tools

    if chosen_tools is None:
        chosen_tools = (
            ToolSpec(
                name="classify_message",
                description="Report what one burst is.",
                input_schema=CLASSIFY_SCHEMA,
                strict=True,
            ),
        )

    chosen_messages = messages

    if chosen_messages is None:
        chosen_messages = (ModelMessage(role="user", content=(TextBlock(text="what is NVDA?"),)),)

    request = ModelRequest(
        purpose=purpose,
        model=model,
        system="you classify bursts",
        messages=chosen_messages,
        tools=chosen_tools,
        tool_choice=tool_choice,
        max_tokens=400,
        temperature=temperature,
    )

    return request


def status_error(
    status_code: int, headers: Mapping[str, str] | None = None
) -> anthropic.APIStatusError:
    """Return one SDK status error over a real response, without making a call.

    Args:
        status_code: The status the provider answered with.
        headers: The headers it sent, or None for none.

    Returns:
        The error the SDK would have raised.
    """
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    response = httpx2.Response(status_code, headers=headers, request=request, json={})

    error = anthropic.APIStatusError(f"status {status_code}", response=response, body=None)

    return error


async def test_the_adapter_is_a_model_client() -> None:
    """``AnthropicModelClient`` satisfies the port the rest of the system depends on."""
    transcript = Transcript([text_reply()])

    adapter = client_over(transcript)

    assert isinstance(adapter, ModelClient)

    await adapter.aclose()


async def test_a_strict_tool_and_a_forced_choice_go_on_the_wire_as_the_sdk_names_them() -> None:
    """``strict`` sits on the tool and a forced choice is ``{"type": "tool", "name": ...}``."""
    transcript = Transcript([text_reply()])

    adapter = client_over(transcript)

    request = make_request(tool_choice=NamedToolChoice(tool="classify_message"))

    await adapter.create(request)

    body = transcript.body_of(1)

    assert body["tools"] == [
        {
            "name": "classify_message",
            "description": "Report what one burst is.",
            "input_schema": CLASSIFY_SCHEMA,
            "strict": True,
        }
    ]

    assert body["tool_choice"] == {"type": "tool", "name": "classify_message"}

    await adapter.aclose()


async def test_no_beta_header_is_needed_for_a_strict_tool() -> None:
    """Strict tool use is a stable field in this SDK, so nothing is asked for as a beta."""
    transcript = Transcript([text_reply()])

    adapter = client_over(transcript)

    await adapter.create(make_request())

    sent = transcript.requests[0]

    assert sent.headers.get("anthropic-beta") is None

    await adapter.aclose()


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ("auto", {"type": "auto"}),
        ("any", {"type": "any"}),
        ("none", {"type": "none"}),
    ],
)
async def test_each_unforced_tool_choice_has_its_own_spelling(
    choice: ToolChoice, expected: Mapping[str, str]
) -> None:
    """The three word-shaped choices go out as the provider's three objects."""
    transcript = Transcript([text_reply()])

    adapter = client_over(transcript)

    await adapter.create(make_request(tool_choice=choice))

    body = transcript.body_of(1)

    assert body["tool_choice"] == expected

    await adapter.aclose()


async def test_temperature_never_reaches_the_wire() -> None:
    """The provider's Messages API has no temperature, so the body carries none."""
    transcript = Transcript([text_reply()])

    adapter = client_over(transcript)

    await adapter.create(make_request())

    body = transcript.body_of(1)

    assert "temperature" not in body

    assert sorted(body) == ["max_tokens", "messages", "model", "system", "tool_choice", "tools"]

    await adapter.aclose()


async def test_a_non_zero_temperature_is_refused_before_any_call() -> None:
    """A caller that asks for sampling this adapter cannot deliver is told, not disobeyed."""
    transcript = Transcript([])

    adapter = client_over(transcript)

    with pytest.raises(BadRequestError, match="temperature"):
        await adapter.create(make_request(temperature=0.5))

    assert transcript.requests == []

    await adapter.aclose()


async def test_a_request_with_no_tools_offers_none_and_chooses_none() -> None:
    """A toolless call leaves both tool keys out rather than sending an empty list."""
    transcript = Transcript([text_reply()])

    adapter = client_over(transcript)

    await adapter.create(make_request(tools=(), purpose="fast_take"))

    body = transcript.body_of(1)

    assert "tools" not in body

    assert "tool_choice" not in body

    await adapter.aclose()


async def test_every_block_of_a_conversation_goes_out_in_the_provider_s_spelling() -> None:
    """Text, a tool call and a tool result each map to the provider's own block."""
    transcript = Transcript([text_reply()])

    adapter = client_over(transcript)

    assistant_turn = ModelMessage(
        role="assistant",
        content=(
            TextBlock(text="let me look"),
            ToolUseBlock(id="tu_1", name="get_quote", input={"ticker": "NVDA"}),
        ),
    )

    user_turn = ModelMessage(
        role="user",
        content=(ToolResultBlock(tool_use_id="tu_1", content="181.23", is_error=False),),
    )

    request = make_request(messages=(assistant_turn, user_turn))

    await adapter.create(request)

    body = transcript.body_of(1)

    assert body["messages"] == [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "let me look"},
                {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "get_quote",
                    "input": {"ticker": "NVDA"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tu_1",
                    "content": "181.23",
                    "is_error": False,
                }
            ],
        },
    ]

    await adapter.aclose()


async def test_a_tool_whose_schema_is_not_an_object_is_refused() -> None:
    """A schema the provider could not read is this adapter's own bad request."""
    transcript = Transcript([])

    adapter = client_over(transcript)

    broken = ToolSpec(
        name="classify_message", description="d", input_schema=["not", "an", "object"], strict=True
    )

    with pytest.raises(BadRequestError, match="input_schema"):
        await adapter.create(make_request(tools=(broken,)))

    assert transcript.requests == []

    await adapter.aclose()


async def test_a_tool_call_whose_arguments_are_not_an_object_is_refused() -> None:
    """A tool call handed back with non-object arguments is refused before the call."""
    transcript = Transcript([])

    adapter = client_over(transcript)

    turn = ModelMessage(
        role="assistant",
        content=(ToolUseBlock(id="tu_2", name="get_quote", input="NVDA"),),
    )

    with pytest.raises(BadRequestError, match="tu_2"):
        await adapter.create(make_request(messages=(turn,)))

    assert transcript.requests == []

    await adapter.aclose()


async def test_an_answer_comes_back_with_its_blocks_and_its_token_counts() -> None:
    """A reply's text, tool call and usage all arrive in the port's response."""
    body = message_body(
        [
            {"type": "text", "text": "thinking out loud"},
            {
                "type": "tool_use",
                "id": "tu_9",
                "name": "classify_message",
                "input": {"kind": "new"},
            },
        ],
        stop_reason="tool_use",
        input_tokens=120,
        output_tokens=34,
    )

    transcript = Transcript([httpx2.Response(200, json=body)])

    adapter = client_over(transcript)

    response = await adapter.create(make_request())

    expected = ModelResponse(
        stop_reason="tool_use",
        content=(
            TextBlock(text="thinking out loud"),
            ToolUseBlock(id="tu_9", name="classify_message", input={"kind": "new"}),
        ),
        input_tokens=120,
        output_tokens=34,
    )

    assert response == expected

    await adapter.aclose()


async def test_both_thinking_blocks_come_back_as_the_port_s_own_blocks() -> None:
    """A turn that reasoned arrives whole: thinking, redacted thinking and text, in order."""
    body = message_body(
        [
            {"type": "thinking", "thinking": "quietly", "signature": "sig_1"},
            {"type": "redacted_thinking", "data": "EncRypTeD"},
            {"type": "text", "text": "out loud"},
        ]
    )

    transcript = Transcript([httpx2.Response(200, json=body)])

    adapter = client_over(transcript)

    response = await adapter.create(make_request())

    expected = (
        ThinkingBlock(thinking="quietly", signature="sig_1"),
        RedactedThinkingBlock(data="EncRypTeD"),
        TextBlock(text="out loud"),
    )

    assert response.content == expected

    await adapter.aclose()


async def test_a_thinking_block_goes_out_in_the_provider_s_spelling() -> None:
    """Reasoning handed back on a later turn reaches the wire unaltered, signature and all."""
    transcript = Transcript([text_reply()])

    adapter = client_over(transcript)

    assistant_turn = ModelMessage(
        role="assistant",
        content=(
            ThinkingBlock(thinking="the ticker is NVDA", signature="sig_2"),
            RedactedThinkingBlock(data="EncRypTeD"),
            TextBlock(text="let me look"),
        ),
    )

    request = make_request(messages=(assistant_turn,))

    await adapter.create(request)

    body = transcript.body_of(1)

    assert body["messages"] == [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "the ticker is NVDA", "signature": "sig_2"},
                {"type": "redacted_thinking", "data": "EncRypTeD"},
                {"type": "text", "text": "let me look"},
            ],
        }
    ]

    await adapter.aclose()


async def test_no_log_line_of_this_build_carries_the_model_s_thinking_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Thinking is for the model, so nothing this package logs may quote it.

    Only this package's own loggers are read. The provider's SDK logs the whole request body at
    DEBUG, which no line of this repo can stop and which a deployment turns off by level.
    """
    secret_thinking = "the member is probably wrong about this"

    body = message_body([{"type": "thinking", "thinking": secret_thinking, "signature": "sig_3"}])

    transcript = Transcript([httpx2.Response(200, json=body)])

    adapter = client_over(transcript)

    assistant_turn = ModelMessage(
        role="assistant",
        content=(ThinkingBlock(thinking=secret_thinking, signature="sig_3"),),
    )

    with caplog.at_level("DEBUG"):
        await adapter.create(make_request(messages=(assistant_turn,)))

    own_lines: list[str] = []

    for one_record in caplog.records:
        if one_record.name.startswith("chatagent"):
            own_lines.append(one_record.getMessage())

    own_text = "\n".join(own_lines)

    assert secret_thinking not in own_text

    assert "sig_3" not in own_text

    await adapter.aclose()


async def test_a_block_this_build_cannot_read_is_a_server_error() -> None:
    """Nothing is dropped any more: a block with no arm is a reply this build cannot read."""
    body = message_body(
        [
            {"type": "text", "text": "out loud"},
            {"type": "container_upload", "file_id": "file_1"},
        ]
    )

    transcript = Transcript([httpx2.Response(200, json=body)])

    adapter = client_over(transcript)

    with pytest.raises(ServerError, match="container_upload"):
        await adapter.create(make_request())

    await adapter.aclose()


@pytest.mark.parametrize(
    ("raw_reason", "expected"),
    [
        ("end_turn", "end_turn"),
        ("tool_use", "tool_use"),
        ("max_tokens", "max_tokens"),
        ("refusal", "refusal"),
        ("stop_sequence", "end_turn"),
        ("pause_turn", "max_tokens"),
        ("model_context_window_exceeded", "max_tokens"),
    ],
)
async def test_every_provider_stop_reason_maps_to_one_of_the_port_s_four(
    raw_reason: str, expected: str
) -> None:
    """The mapping table is exhaustive over the SDK's ``StopReason``."""
    body = message_body([{"type": "text", "text": "ok"}], stop_reason=raw_reason)

    transcript = Transcript([httpx2.Response(200, json=body)])

    adapter = client_over(transcript)

    response = await adapter.create(make_request())

    assert response.stop_reason == expected

    await adapter.aclose()


def test_the_stop_reason_table_covers_every_reason_the_sdk_declares() -> None:
    """A reason the SDK adds and this table has not is a ``ServerError`` waiting to happen."""
    declared = anthropic.types.StopReason.__args__

    for one_reason in declared:
        assert one_reason in STOP_REASONS, f"the SDK declares {one_reason!r} and the table has not"


@pytest.mark.parametrize(
    ("stop_reason", "expected_message"),
    [
        (None, "with no stop_reason"),
        ("something_new", "which this build cannot read"),
    ],
)
async def test_an_unreadable_stop_reason_is_a_server_error(
    stop_reason: object, expected_message: str
) -> None:
    """A non-streaming reply always carries a reason this build knows, so neither case is normal.

    The message is asserted and not only the class: a missing reason and an unknown one are two
    guards, and without the message a mutation that deleted the first would be caught by the
    second and look harmless.
    """
    body = message_body([{"type": "text", "text": "ok"}], stop_reason=stop_reason)

    transcript = Transcript([httpx2.Response(200, json=body)])

    adapter = client_over(transcript)

    with pytest.raises(ServerError, match=expected_message):
        await adapter.create(make_request())

    await adapter.aclose()


async def test_a_rate_limit_carries_the_retry_after_the_provider_sent() -> None:
    """The seconds come off the header rather than from a default."""
    refusal = httpx2.Response(429, headers={"retry-after": "17.5"}, json={})

    transcript = Transcript([refusal])

    adapter = client_over(transcript)

    with pytest.raises(RateLimitedError) as caught:
        await adapter.create(make_request())

    assert caught.value.retry_after == 17.5

    await adapter.aclose()


async def test_a_negative_retry_after_reaches_the_caller_unfloored() -> None:
    """The adapter reports what the provider said, including a negative, and floors nothing.

    This is the other half of the floor in the actor's retry path, and the reason that floor has to
    exist: a scheduler refuses a negative delay, and the registry gives up on a chat whose actor
    raises, so one malformed header would drop a whole conversation. Pinning it here means a later
    change that started flooring in the adapter cannot quietly make the actor's guard look
    unnecessary.
    """
    refusal = httpx2.Response(429, headers={"retry-after": "-1"}, json={})

    transcript = Transcript([refusal])

    adapter = client_over(transcript)

    with pytest.raises(RateLimitedError) as caught:
        await adapter.create(make_request())

    assert caught.value.retry_after == -1.0

    await adapter.aclose()


async def test_a_rate_limit_with_no_header_carries_no_guidance() -> None:
    """Nothing is invented when the provider said nothing."""
    transcript = Transcript([httpx2.Response(429, json={})])

    adapter = client_over(transcript)

    with pytest.raises(RateLimitedError) as caught:
        await adapter.create(make_request())

    assert caught.value.retry_after is None

    await adapter.aclose()


async def test_a_rate_limit_with_an_unreadable_header_carries_no_guidance(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A header that is not a number is reported and ignored, not guessed at."""
    refusal = httpx2.Response(
        429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, json={}
    )

    transcript = Transcript([refusal])

    adapter = client_over(transcript)

    with caplog.at_level("WARNING"), pytest.raises(RateLimitedError) as caught:
        await adapter.create(make_request())

    assert caught.value.retry_after is None

    assert "unreadable retry-after" in caplog.text

    await adapter.aclose()


@pytest.mark.parametrize("status_code", [500, 503, 529])
async def test_a_failure_on_the_provider_s_own_side_is_a_server_error(status_code: int) -> None:
    """Every 5xx is the retryable kind."""
    transcript = Transcript([httpx2.Response(status_code, json={})])

    adapter = client_over(transcript)

    with pytest.raises(ServerError):
        await adapter.create(make_request())

    await adapter.aclose()


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
async def test_any_other_four_hundred_is_a_bad_request(status_code: int) -> None:
    """A refusal of the request itself is never worth retrying."""
    transcript = Transcript([httpx2.Response(status_code, json={})])

    adapter = client_over(transcript)

    with pytest.raises(BadRequestError):
        await adapter.create(make_request())

    await adapter.aclose()


async def test_a_four_hundred_and_eight_is_a_timeout_rather_than_a_bad_request() -> None:
    """The provider's own timeout is a timeout, although its status is a 4xx."""
    transcript = Transcript([httpx2.Response(408, json={})])

    adapter = client_over(transcript)

    with pytest.raises(ModelTimeoutError):
        await adapter.create(make_request())

    await adapter.aclose()


async def test_a_transport_timeout_is_a_model_timeout() -> None:
    """A read timeout means the work may still be running, which is its own error."""
    timed_out = httpx2.ReadTimeout("too slow")

    transcript = Transcript([timed_out])

    adapter = client_over(transcript)

    with pytest.raises(ModelTimeoutError):
        await adapter.create(make_request())

    await adapter.aclose()


async def test_a_connection_failure_is_a_server_error() -> None:
    """A provider this process cannot reach is the retryable kind, not a bad request."""
    unreachable = httpx2.ConnectError("no route")

    transcript = Transcript([unreachable])

    adapter = client_over(transcript)

    with pytest.raises(ServerError):
        await adapter.create(make_request())

    await adapter.aclose()


def test_an_sdk_error_that_is_neither_a_status_nor_a_connection_is_a_server_error() -> None:
    """A reply the SDK could not validate is the provider's fault and worth another go."""
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

    response = httpx2.Response(200, request=request, json={"nonsense": True})

    failure = anthropic.APIResponseValidationError(response=response, body=None)

    mapped = mapped_model_error(failure)

    assert isinstance(mapped, ServerError)


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (429, RateLimitedError),
        (408, ModelTimeoutError),
        (500, ServerError),
        (400, BadRequestError),
    ],
)
def test_the_error_map_is_callable_on_its_own(status_code: int, expected: type[ModelError]) -> None:
    """The mapping is a function, so part 6.5 can read it without making a call."""
    mapped = mapped_model_error(status_error(status_code))

    assert isinstance(mapped, expected)


async def test_the_sdk_retries_nothing_so_one_refusal_is_one_call() -> None:
    """The retry budget belongs to the caller; a client that tried twice would hide a rate limit."""
    assert NO_SDK_RETRIES == 0

    transcript = Transcript([httpx2.Response(429, json={})])

    adapter = client_over(transcript)

    with pytest.raises(RateLimitedError):
        await adapter.create(make_request())

    assert len(transcript.requests) == 1

    await adapter.aclose()


def test_an_empty_api_key_is_refused() -> None:
    """A client with no key would silently find one in the environment or on disk."""
    with pytest.raises(ValueError, match="api_key"):
        AnthropicModelClient("")


def test_the_model_names_fall_back_to_the_recorded_defaults() -> None:
    """An environment that names neither model gets haiku for intake and sonnet for workers."""
    names = model_names_from_environment({})

    assert names == ModelNames(intake="claude-haiku-5-5", worker="claude-sonnet-5-5")

    assert names.intake == DEFAULT_INTAKE_MODEL

    assert names.worker == DEFAULT_WORKER_MODEL


def test_each_model_name_comes_from_its_own_variable() -> None:
    """``CASTLE_INTAKE_MODEL`` and ``CASTLE_WORKER_MODEL`` are read one for one."""
    environment = {
        INTAKE_MODEL_ENVIRONMENT_VARIABLE: "claude-haiku-9-9",
        WORKER_MODEL_ENVIRONMENT_VARIABLE: "claude-opus-9-9",
    }

    names = model_names_from_environment(environment)

    assert names == ModelNames(intake="claude-haiku-9-9", worker="claude-opus-9-9")


def test_the_process_environment_is_what_the_wiring_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one-line reader over ``os.environ`` is what ``app`` will call."""
    monkeypatch.setenv(INTAKE_MODEL_ENVIRONMENT_VARIABLE, "claude-haiku-from-env")

    monkeypatch.delenv(WORKER_MODEL_ENVIRONMENT_VARIABLE, raising=False)

    names = model_names_from_os_environment()

    assert names.intake == "claude-haiku-from-env"

    assert names.worker == DEFAULT_WORKER_MODEL


@pytest.mark.live
async def test_a_live_classify_call_returns_a_forced_tool_use() -> None:
    """One real call, to prove the strict tool and the forced choice are accepted as written.

    It is marked ``live`` and so deselected by the gate's ``-m 'not live'``. Run it on purpose
    with ``uv run pytest -m live`` and an ``ANTHROPIC_API_KEY`` in the environment.
    """
    api_key = os.environ.get(ANTHROPIC_KEY_ENVIRONMENT_VARIABLE)

    key_is_missing = api_key is None or api_key == ""

    if key_is_missing:
        pytest.skip(f"{ANTHROPIC_KEY_ENVIRONMENT_VARIABLE} is not set")

    assert api_key is not None

    names = model_names_from_os_environment()

    adapter = AnthropicModelClient(api_key)

    tool = ToolSpec(
        name="classify_message",
        description="Report what one burst of chat messages is. Call this exactly once.",
        input_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["kind"],
            "properties": {"kind": {"enum": ["new", "amend", "cancel", "answer", "chatter"]}},
        },
        strict=True,
    )

    request = ModelRequest(
        purpose="intake",
        model=names.intake,
        system="You classify one burst of group-chat messages. Call the tool exactly once.",
        messages=(ModelMessage(role="user", content=(TextBlock(text=LIVE_QUESTION),)),),
        tools=(tool,),
        tool_choice=NamedToolChoice(tool="classify_message"),
        max_tokens=LIVE_MAX_TOKENS,
        temperature=REQUIRED_TEMPERATURE,
    )

    try:
        response = await adapter.create(request)
    finally:
        await adapter.aclose()

    assert response.stop_reason == "tool_use"

    tool_calls: list[ToolUseBlock] = []

    for one_block in response.content:
        if isinstance(one_block, ToolUseBlock):
            tool_calls.append(one_block)

    assert len(tool_calls) == 1

    assert tool_calls[0].name == "classify_message"


def test_the_socket_guard_really_refuses() -> None:
    """The autouse guard is only a proof if it fails a test that tries to connect."""
    opened: Callable[..., object] = socket.create_connection

    with pytest.raises(SocketBlockedError):
        opened(("127.0.0.1", 9))
