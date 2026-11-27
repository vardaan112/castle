"""The real ``ModelClient``: one ``ModelRequest`` becomes one Messages call and one response back.

This is the only file in the tree that names the provider's SDK, so every provider failure is
turned into the port's four-error taxonomy here and nothing above this line sees an
``anthropic`` exception. The SDK's own retrying is switched off, because the retry budget is the
caller's to spend and a client that quietly tried three times would hide a rate limit from it.

``temperature`` is the one field of the port this adapter cannot deliver: SDK 2.12.0's
``MessageCreateParams`` has no such key, so a request that asks for anything but nought is refused
rather than silently sampled at whatever the provider now defaults to.
"""

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

import anthropic
import httpx2
from anthropic.types import (
    AssistantMessageParam,
    Message,
    MessageParam,
    RedactedThinkingBlockParam,
    TextBlockParam,
    ThinkingBlockParam,
    ToolChoiceAnyParam,
    ToolChoiceAutoParam,
    ToolChoiceNoneParam,
    ToolChoiceParam,
    ToolChoiceToolParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUnionParam,
    ToolUseBlockParam,
    UserMessageParam,
)
from anthropic.types import RedactedThinkingBlock as SdkRedactedThinkingBlock
from anthropic.types import TextBlock as SdkTextBlock
from anthropic.types import ThinkingBlock as SdkThinkingBlock
from anthropic.types import ToolUseBlock as SdkToolUseBlock
from pydantic import JsonValue

from chatagent.domain.log_fields import MISSING_FIELD
from chatagent.ports.model import (
    BadRequestError,
    ContentBlock,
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
    ToolSpec,
    ToolUseBlock,
)

__all__ = [
    "ANTHROPIC_KEY_ENVIRONMENT_VARIABLE",
    "DEFAULT_INTAKE_MODEL",
    "DEFAULT_TIMEOUT_SECONDS",
    "DEFAULT_WORKER_MODEL",
    "INTAKE_MODEL_ENVIRONMENT_VARIABLE",
    "NO_SDK_RETRIES",
    "REQUIRED_TEMPERATURE",
    "RETRY_AFTER_HEADER",
    "STOP_REASONS",
    "WORKER_MODEL_ENVIRONMENT_VARIABLE",
    "AnthropicModelClient",
    "ModelNames",
    "mapped_model_error",
    "model_names_from_environment",
    "model_names_from_os_environment",
]

LOGGER = logging.getLogger(__name__)


INTAKE_MODEL_ENVIRONMENT_VARIABLE = "CASTLE_INTAKE_MODEL"

WORKER_MODEL_ENVIRONMENT_VARIABLE = "CASTLE_WORKER_MODEL"

ANTHROPIC_KEY_ENVIRONMENT_VARIABLE = "ANTHROPIC_API_KEY"

DEFAULT_INTAKE_MODEL = "claude-haiku-5-5"

DEFAULT_WORKER_MODEL = "claude-sonnet-5-5"

DEFAULT_TIMEOUT_SECONDS = 60.0

NO_SDK_RETRIES = 0

REQUIRED_TEMPERATURE = 0.0

RETRY_AFTER_HEADER = "retry-after"

RATE_LIMITED_STATUS = 429

REQUEST_TIMEOUT_STATUS = 408

FIRST_SERVER_STATUS = 500

PortStopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal"]

ProviderBlockParam = (
    TextBlockParam
    | ToolUseBlockParam
    | ToolResultBlockParam
    | ThinkingBlockParam
    | RedactedThinkingBlockParam
)
"""Every block this adapter can put on the wire, which is every arm of the port's union."""

STOP_REASONS: Mapping[str, PortStopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "stop_sequence": "end_turn",
    "pause_turn": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
}
"""What each of the provider's stop reasons means in the port's four.

``stop_sequence`` is a turn that ended normally, because this system supplies no stop sequences at
all. ``pause_turn`` and ``model_context_window_exceeded`` are both an answer cut short with nothing
the caller can do to continue it, which is what ``max_tokens`` already means to every reader of a
response.
"""


@dataclass(frozen=True)
class ModelNames:
    """Which model answers intake and which answers a worker."""

    intake: str

    worker: str


def model_names_from_environment(environment: Mapping[str, str]) -> ModelNames:
    """Return the model names one environment asks for, falling back to the defaults.

    Args:
        environment: The variables to read, which a test supplies as a plain mapping.

    Returns:
        The intake and worker model names.
    """
    intake_name = environment.get(INTAKE_MODEL_ENVIRONMENT_VARIABLE, DEFAULT_INTAKE_MODEL)

    worker_name = environment.get(WORKER_MODEL_ENVIRONMENT_VARIABLE, DEFAULT_WORKER_MODEL)

    names = ModelNames(intake=intake_name, worker=worker_name)

    return names


def model_names_from_os_environment() -> ModelNames:
    """Return the model names this process's own environment asks for.

    Returns:
        The intake and worker model names.
    """
    names = model_names_from_environment(os.environ)

    return names


def _object_schema(schema: JsonValue, tool_name: str) -> dict[str, object]:
    """Return one tool's schema as the object the provider's parameter is typed as.

    Args:
        schema: The schema the tool spec carries, which is arbitrary JSON.
        tool_name: The tool it belongs to, for the refusal's message.

    Returns:
        The same schema, narrowed to a JSON object.

    Raises:
        BadRequestError: If the schema is not a JSON object, which the provider would refuse.
    """
    schema_is_an_object = isinstance(schema, dict)

    if not schema_is_an_object:
        wrong_shape_message = (
            f"tool {tool_name!r} has an input_schema that is not a JSON object: "
            f"{type(schema).__name__}"
        )

        raise BadRequestError(wrong_shape_message)

    narrowed = cast(dict[str, object], schema)

    return narrowed


def _tool_param(spec: ToolSpec) -> ToolParam:
    """Return one tool as the provider's own parameter.

    Args:
        spec: The tool offered to the model.

    Returns:
        The provider's tool parameter, carrying ``strict`` as the SDK names it.

    Raises:
        BadRequestError: If the tool's schema is not a JSON object.
    """
    schema = _object_schema(spec.input_schema, spec.name)

    param = ToolParam(
        name=spec.name,
        description=spec.description,
        input_schema=schema,
        strict=spec.strict,
    )

    return param


def _tool_choice_param(choice: ToolChoice) -> ToolChoiceParam:
    """Return how the model may use its tools, in the provider's spelling.

    Args:
        choice: What the request demands.

    Returns:
        The provider's tool-choice parameter, which names a forced tool under ``name``.
    """
    choice_is_a_word = isinstance(choice, str)

    if not choice_is_a_word:
        named: NamedToolChoice = choice

        forced = ToolChoiceToolParam(type="tool", name=named.tool)

        return forced

    if choice == "auto":
        automatic = ToolChoiceAutoParam(type="auto")

        return automatic

    if choice == "any":
        anything = ToolChoiceAnyParam(type="any")

        return anything

    nothing = ToolChoiceNoneParam(type="none")

    return nothing


def _tool_use_input(block: ToolUseBlock) -> dict[str, object]:
    """Return a tool call's arguments as the object the provider's parameter is typed as.

    Args:
        block: The tool call being sent back to the model.

    Returns:
        The arguments, narrowed to a JSON object.

    Raises:
        BadRequestError: If the arguments are not a JSON object, which the provider would refuse.
    """
    arguments_are_an_object = isinstance(block.input, dict)

    if not arguments_are_an_object:
        wrong_shape_message = (
            f"tool call {block.id!r} has arguments that are not a JSON object: "
            f"{type(block.input).__name__}"
        )

        raise BadRequestError(wrong_shape_message)

    narrowed = cast(dict[str, object], block.input)

    return narrowed


def _content_block_param(block: ContentBlock) -> ProviderBlockParam:
    """Return one block of content in the provider's spelling.

    A thinking block goes back with its signature and its text untouched, because the provider
    checks the pair and refuses a turn whose reasoning was rewritten on the way out.

    Args:
        block: The block to send.

    Returns:
        The provider's parameter for it.

    Raises:
        BadRequestError: If a tool call's arguments are not a JSON object.
    """
    if isinstance(block, TextBlock):
        text_param = TextBlockParam(type="text", text=block.text)

        return text_param

    if isinstance(block, ToolUseBlock):
        arguments = _tool_use_input(block)

        use_param = ToolUseBlockParam(
            type="tool_use", id=block.id, name=block.name, input=arguments
        )

        return use_param

    if isinstance(block, ThinkingBlock):
        thinking_param = ThinkingBlockParam(
            type="thinking", thinking=block.thinking, signature=block.signature
        )

        return thinking_param

    if isinstance(block, RedactedThinkingBlock):
        redacted_param = RedactedThinkingBlockParam(type="redacted_thinking", data=block.data)

        return redacted_param

    result_param = ToolResultBlockParam(
        type="tool_result",
        tool_use_id=block.tool_use_id,
        content=block.content,
        is_error=block.is_error,
    )

    return result_param


def _message_param(message: ModelMessage) -> MessageParam:
    """Return one turn of the conversation in the provider's spelling.

    Args:
        message: The turn to send.

    Returns:
        The provider's message parameter.

    Raises:
        BadRequestError: If one of its blocks cannot be sent.
    """
    blocks: list[ProviderBlockParam] = []

    for one_block in message.content:
        blocks.append(_content_block_param(one_block))

    if message.role == "user":
        from_the_user = UserMessageParam(role="user", content=blocks)

        return from_the_user

    from_the_model = AssistantMessageParam(role="assistant", content=blocks)

    return from_the_model


def _stop_reason_of(message: Message) -> PortStopReason:
    """Return what stopped one answer, in the port's four values.

    Args:
        message: What the provider returned.

    Returns:
        The port's stop reason.

    Raises:
        ServerError: If the provider sent no stop reason, or one this build cannot read; a
            non-streaming message always carries one, so either is a broken reply.
    """
    raw_reason = message.stop_reason

    if raw_reason is None:
        missing_message = f"the provider returned message {message.id!r} with no stop_reason"

        raise ServerError(missing_message)

    mapped = STOP_REASONS.get(raw_reason)

    if mapped is None:
        unknown_message = (
            f"the provider returned stop_reason {raw_reason!r}, which this build cannot read"
        )

        raise ServerError(unknown_message)

    return mapped


def _content_of(message: Message) -> tuple[ContentBlock, ...]:
    """Return every block of one answer, in the order the provider sent them.

    Nothing is dropped. A block the port has no arm for is a reply this build cannot read, and a
    tool loop that quietly lost one of the model's own blocks would hand back a turn the provider
    refuses, so an unknown type is a ``ServerError`` rather than a warning nobody acts on.

    Args:
        message: What the provider returned.

    Returns:
        The blocks, one per block the provider sent.

    Raises:
        ServerError: If the provider sent a block type this build has no arm for.
    """
    kept: list[ContentBlock] = []

    for one_block in message.content:
        if isinstance(one_block, SdkTextBlock):
            kept.append(TextBlock(text=one_block.text))

            continue

        if isinstance(one_block, SdkToolUseBlock):
            arguments = cast(JsonValue, one_block.input)

            kept.append(ToolUseBlock(id=one_block.id, name=one_block.name, input=arguments))

            continue

        if isinstance(one_block, SdkThinkingBlock):
            kept.append(ThinkingBlock(thinking=one_block.thinking, signature=one_block.signature))

            continue

        if isinstance(one_block, SdkRedactedThinkingBlock):
            kept.append(RedactedThinkingBlock(data=one_block.data))

            continue

        unreadable_message = (
            f"the provider returned a {one_block.type!r} block in message {message.id!r}, "
            f"which this build cannot read"
        )

        raise ServerError(unreadable_message)

    content = tuple(kept)

    return content


def _response_of(message: Message) -> ModelResponse:
    """Return one provider message as the response the port describes.

    Args:
        message: What the provider returned.

    Returns:
        The response, with its token counts.

    Raises:
        ServerError: If the message carries no readable stop reason, or a block this build
            has no arm for.
    """
    stop_reason = _stop_reason_of(message)

    content = _content_of(message)

    response = ModelResponse(
        stop_reason=stop_reason,
        content=content,
        input_tokens=message.usage.input_tokens,
        output_tokens=message.usage.output_tokens,
    )

    return response


def _retry_after_of(response: httpx2.Response) -> float | None:
    """Return how long the provider asked the caller to wait, when it said in seconds.

    Args:
        response: The refusal, whose headers are read.

    Returns:
        The seconds the ``retry-after`` header named, or None when it is absent or not a number.
    """
    header_value = response.headers.get(RETRY_AFTER_HEADER)

    if header_value is None:
        return None

    try:
        seconds = float(header_value)
    except ValueError:
        LOGGER.warning(
            "ignored an unreadable retry-after: chat_id=%s request_id=%s revision=%s value=%s",
            MISSING_FIELD,
            MISSING_FIELD,
            MISSING_FIELD,
            header_value,
        )

        return None

    return seconds


def mapped_model_error(failure: anthropic.APIError) -> ModelError:
    """Return which of the port's four errors one provider failure is.

    A timeout is asked about before a connection error, because the SDK's timeout class is a kind
    of connection error and the two mean different things to a caller: a timeout may have run.

    Args:
        failure: What the SDK raised.

    Returns:
        The port's error, ready to raise.
    """
    if isinstance(failure, anthropic.APITimeoutError):
        timed_out = ModelTimeoutError(str(failure))

        return timed_out

    if isinstance(failure, anthropic.APIConnectionError):
        unreachable = ServerError(str(failure))

        return unreachable

    if isinstance(failure, anthropic.APIStatusError):
        status_code = failure.status_code

        if status_code == RATE_LIMITED_STATUS:
            retry_after = _retry_after_of(failure.response)

            rate_limited = RateLimitedError(retry_after)

            return rate_limited

        if status_code == REQUEST_TIMEOUT_STATUS:
            server_timed_out = ModelTimeoutError(str(failure))

            return server_timed_out

        status_is_the_provider_s_own = status_code >= FIRST_SERVER_STATUS

        if status_is_the_provider_s_own:
            server_failed = ServerError(str(failure))

            return server_failed

        refused = BadRequestError(str(failure))

        return refused

    unreadable = ServerError(str(failure))

    return unreadable


class AnthropicModelClient:
    """The provider's Messages API behind the ``ModelClient`` port, errors and all."""

    def __init__(
        self,
        api_key: str,
        http_client: httpx2.AsyncClient | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        """Build a client that calls the provider once per ``create`` and retries nothing.

        Args:
            api_key: The key every call is made under, which must not be empty: the SDK falls
                back to the environment and to configuration on disk when it is missing, and a
                client that quietly found a key somewhere else is one no test can pin.
            http_client: The transport to call through, or None for the SDK's own. A test passes
                an ``httpx2.AsyncClient`` over a ``MockTransport``, which is what keeps the
                offline suite off the network.
            timeout_seconds: How long one call may take before it is a timeout.

        Raises:
            ValueError: If the api key is empty.
        """
        key_is_empty = api_key == ""

        if key_is_empty:
            empty_key_message = "api_key must not be empty"

            raise ValueError(empty_key_message)

        self._client = anthropic.AsyncAnthropic(
            api_key=api_key,
            http_client=http_client,
            max_retries=NO_SDK_RETRIES,
            timeout=timeout_seconds,
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP connections."""
        await self._client.close()

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Make one model call and return what it answered.

        Args:
            request: Everything the call is.

        Returns:
            What the model returned.

        Raises:
            RateLimitedError: If the provider refused for rate reasons.
            ServerError: If the provider failed on its own side, or sent a reply this build
                cannot read.
            ModelTimeoutError: If the call did not answer inside its budget.
            BadRequestError: If the provider refused the request, or this adapter cannot send it.
        """
        _check_temperature(request)

        messages: list[MessageParam] = []

        for one_message in request.messages:
            messages.append(_message_param(one_message))

        tools: list[ToolUnionParam] = []

        for one_tool in request.tools:
            tools.append(_tool_param(one_tool))

        tool_count = len(tools)

        offered_tools: list[ToolUnionParam] | anthropic.Omit = tools

        chosen_tool: ToolChoiceParam | anthropic.Omit = _tool_choice_param(request.tool_choice)

        if tool_count == 0:
            offered_tools = anthropic.omit

            chosen_tool = anthropic.omit

        try:
            message = await self._client.messages.create(
                model=request.model,
                system=request.system,
                messages=messages,
                tools=offered_tools,
                tool_choice=chosen_tool,
                max_tokens=request.max_tokens,
            )
        except anthropic.APIError as provider_failure:
            raise mapped_model_error(provider_failure) from provider_failure

        response = _response_of(message)

        return response


def _check_temperature(request: ModelRequest) -> None:
    """Refuse a request that asks for a temperature this adapter cannot deliver.

    The SDK's ``MessageCreateParams`` has no ``temperature`` key, so there is no honest way to
    honour anything but the sampling the provider now fixes for itself. Nought is the temperature
    the spec asks for and the one this adapter reads as "take the provider's own".

    Args:
        request: The call about to be made.

    Raises:
        BadRequestError: If the request's temperature is not nought.
    """
    temperature_is_nought = request.temperature == REQUIRED_TEMPERATURE

    if temperature_is_nought:
        return

    unsupported_message = (
        f"temperature {request.temperature} cannot be sent: the provider's Messages API no "
        f"longer takes the parameter, so only {REQUIRED_TEMPERATURE} is honest"
    )

    raise BadRequestError(unsupported_message)
