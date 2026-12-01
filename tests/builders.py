"""The one place a test builds a domain value or a domain event.

Part 1.5's conventions audit counted six separate event-construction sites: the Hypothesis
composites in ``tests/strategies.py``, the canonical builders in
``tests/unit/domain/test_state_machine.py``, the request walk and the chat spine in
``tests/histories.py``, the scripted builders in ``tests/unit/domain/test_chat_state.py`` and the
inline construction in ``tests/unit/domain/test_chat_state_stateful.py``. A field that a model
newly *requires* fails loudly in all six, but a field that gains a *default* diverges silently,
with nothing comparing them. This module is the single set they all now call, so every event type's
field list and model class appear exactly once in the whole test suite.

Three callers want three different things, and the contract below is what lets one set serve all
three:

* the state-machine matrix needs one **deterministic canonical** event per type, chosen from a
  ``Request``;
* the walks in ``tests/histories.py`` and the stateful machine need **steerable** events, where
  every field is whatever the walk has decided it should be;
* the Hypothesis composites take **no parameters** at all and fill every field from a draw.

So no builder here chooses a value and no builder has a default. Every field of the model is a
keyword-only parameter the caller must pass, which keeps each caller's own choices in that
caller's file, where its tests can be read against them, and keeps the choosing out of the shared
module, where one default would quietly change what four files construct. What is shared is only
the field list and the model class.

Each builder hands its arguments to the model's own constructor through a ``dict[str, Any]``, so
validation is exactly what it was when each site built the model itself: a bad id, a backwards
window or a broken cross-field rule raises ``pydantic.ValidationError`` from the model, not a
``ValueError`` from a builder. The parameters are typed to the widest type the field accepts
(``str`` for every id, since each id type is a ``NewType`` over ``str``), so a caller may pass a
plain literal or an already-validated ``ChatId`` and pyright is content either way. The ``type``
discriminator is not a parameter: each builder calls one class, and that class declares its own
discriminator as a one-value default.

``EVENT_BUILDERS`` maps each event type's name to its builder, and
``tests/unit/test_builders.py`` holds this module to the union: a twenty-second event type, or a
twenty-second field on an existing one, fails there rather than diverging between the callers.
"""

from collections.abc import Callable
from datetime import date, datetime
from typing import Any

from pydantic import JsonValue

from chatagent.adapters.model_recorded import ErrorRecord, RecordedCall
from chatagent.demo.scenario import (
    DemoScenario,
    ScenarioDecision,
    ScenarioExpectation,
    ScenarioFailure,
    ScenarioMessage,
    ScenarioWorker,
)
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import (
    AmendRejected,
    BurstCollected,
    ChatterIgnored,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    Event,
    FastTakeReady,
    IntakeDecided,
    MessageReceived,
    PostConfirmed,
    PostFailed,
    PostIntended,
    RequestAmended,
    RequestCancelled,
    RequestCreated,
    RequestRequeued,
    RequestUnblocked,
    ResultDiscarded,
    ResultReady,
    ToolCalled,
    WorkerFailed,
    WorkerStarted,
    WorkerSteered,
)
from chatagent.domain.messages import ChatMessage, InboundMessage, OutgoingPost, Reaction
from chatagent.domain.policy import (
    AckPlan,
    AnswerPlan,
    ApologyPlan,
    CancelAckPlan,
    ClarifyPlan,
    OutboxConfig,
    StatusPlan,
)
from chatagent.domain.requests import Request, RequestSpec, RequestState
from chatagent.ports.event_store import StoredEvent
from chatagent.ports.market_data import Bar, Fundamentals, Holding, Position, Quote
from chatagent.ports.model import (
    ContentBlock,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from chatagent.workers.tools import (
    CorrelationInput,
    CorrelationResult,
    DrawdownInput,
    DrawdownResult,
    EtfHoldingsInput,
    FundamentalsInput,
    PortfolioInput,
    PriceHistoryInput,
    QuoteInput,
    ReturnsInput,
    ReturnsResult,
    ToolCallRecord,
)


def make_text_block(*, text: str) -> TextBlock:
    """Return one block of plain model text."""
    arguments: dict[str, Any] = {"text": text}

    text_block = TextBlock(**arguments)

    return text_block


def make_tool_use_block(*, id: str, name: str, input: JsonValue) -> ToolUseBlock:
    """Return the model asking for one tool to be run."""
    arguments: dict[str, Any] = {"id": id, "name": name, "input": input}

    tool_use_block = ToolUseBlock(**arguments)

    return tool_use_block


def make_thinking_block(*, thinking: str, signature: str) -> ThinkingBlock:
    """Return one block of the model's own reasoning, with the signature it arrived with."""
    arguments: dict[str, Any] = {"thinking": thinking, "signature": signature}

    thinking_block = ThinkingBlock(**arguments)

    return thinking_block


def make_redacted_thinking_block(*, data: str) -> RedactedThinkingBlock:
    """Return one block of reasoning the provider encrypted on its way out."""
    arguments: dict[str, Any] = {"data": data}

    redacted_thinking_block = RedactedThinkingBlock(**arguments)

    return redacted_thinking_block


def make_tool_result_block(*, tool_use_id: str, content: str, is_error: bool) -> ToolResultBlock:
    """Return what one tool returned, under the id the model asked with."""
    arguments: dict[str, Any] = {
        "tool_use_id": tool_use_id,
        "content": content,
        "is_error": is_error,
    }

    tool_result_block = ToolResultBlock(**arguments)

    return tool_result_block


def make_model_message(*, role: str, content: tuple[ContentBlock, ...]) -> ModelMessage:
    """Return one turn of a model conversation."""
    arguments: dict[str, Any] = {"role": role, "content": content}

    model_message = ModelMessage(**arguments)

    return model_message


def make_tool_spec(
    *, name: str, description: str, input_schema: JsonValue, strict: bool
) -> ToolSpec:
    """Return one tool offered to the model."""
    arguments: dict[str, Any] = {
        "name": name,
        "description": description,
        "input_schema": input_schema,
        "strict": strict,
    }

    tool_spec = ToolSpec(**arguments)

    return tool_spec


def make_named_tool_choice(*, tool: str) -> NamedToolChoice:
    """Return a demand that the model call one particular tool."""
    arguments: dict[str, Any] = {"tool": tool}

    named_tool_choice = NamedToolChoice(**arguments)

    return named_tool_choice


def make_model_request(
    *,
    purpose: str,
    model: str,
    system: str,
    messages: tuple[ModelMessage, ...],
    tools: tuple[ToolSpec, ...],
    tool_choice: ToolChoice,
    max_tokens: int,
    temperature: float,
) -> ModelRequest:
    """Return everything one model call is."""
    arguments: dict[str, Any] = {
        "purpose": purpose,
        "model": model,
        "system": system,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    model_request = ModelRequest(**arguments)

    return model_request


def make_model_response(
    *,
    stop_reason: str,
    content: tuple[ContentBlock, ...],
    input_tokens: int,
    output_tokens: int,
) -> ModelResponse:
    """Return what one model call returned, including what it cost."""
    arguments: dict[str, Any] = {
        "stop_reason": stop_reason,
        "content": content,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }

    model_response = ModelResponse(**arguments)

    return model_response


def make_inbound_message(
    *,
    message_id: str,
    chat_id: str,
    sender: str,
    text: str,
    reply_to: str | None,
    received_at: datetime,
) -> InboundMessage:
    """Return one message as the gateway saw it, before this chat has given it a position."""
    arguments: dict[str, Any] = {
        "message_id": message_id,
        "chat_id": chat_id,
        "sender": sender,
        "text": text,
        "reply_to": reply_to,
        "received_at": received_at,
    }

    inbound_message = InboundMessage(**arguments)

    return inbound_message


def make_chat_message(
    *,
    message_id: str,
    chat_id: str,
    sender: str,
    text: str,
    reply_to: str | None,
    received_at: datetime,
    seq: int,
) -> ChatMessage:
    """Return one message as the gateway delivered it, stamped with its arrival position."""
    arguments: dict[str, Any] = {
        "message_id": message_id,
        "chat_id": chat_id,
        "sender": sender,
        "text": text,
        "reply_to": reply_to,
        "received_at": received_at,
        "seq": seq,
    }

    chat_message = ChatMessage(**arguments)

    return chat_message


def make_outgoing_post(
    *,
    post_key: str,
    chat_id: str,
    text: str,
    reply_to: str | None,
) -> OutgoingPost:
    """Return one post the bot means to send."""
    arguments: dict[str, Any] = {
        "post_key": post_key,
        "chat_id": chat_id,
        "text": text,
        "reply_to": reply_to,
    }

    outgoing_post = OutgoingPost(**arguments)

    return outgoing_post


def make_reaction(
    *,
    post_key: str,
    chat_id: str,
    message_id: str,
    emoji: str,
) -> Reaction:
    """Return one reaction the bot means to leave on a message."""
    arguments: dict[str, Any] = {
        "post_key": post_key,
        "chat_id": chat_id,
        "message_id": message_id,
        "emoji": emoji,
    }

    reaction = Reaction(**arguments)

    return reaction


def make_request_spec(
    *,
    question: str,
    tickers: tuple[str, ...],
    as_of: datetime,
    cost_class: str,
) -> RequestSpec:
    """Return the question a request asks, with the tickers and the cost class it carries."""
    arguments: dict[str, Any] = {
        "question": question,
        "tickers": tickers,
        "as_of": as_of,
        "cost_class": cost_class,
    }

    request_spec = RequestSpec(**arguments)

    return request_spec


def make_request(
    *,
    request_id: str,
    chat_id: str,
    requester: str,
    origin_message_id: str,
    seq: int,
    revision: int,
    spec: RequestSpec,
    state: RequestState,
    depends_on: frozenset[str],
    replaces: str | None,
    posted_revision: int | None,
    active_workers: frozenset[str],
) -> Request:
    """Return one request as it stands at one revision."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "chat_id": chat_id,
        "requester": requester,
        "origin_message_id": origin_message_id,
        "seq": seq,
        "revision": revision,
        "spec": spec,
        "state": state,
        "depends_on": depends_on,
        "replaces": replaces,
        "posted_revision": posted_revision,
        "active_workers": active_workers,
    }

    request = Request(**arguments)

    return request


def make_intake_decision(
    *,
    kind: str,
    target_request_id: str | None,
    standalone_question: str,
    tickers: tuple[str, ...],
    depends_on: frozenset[str],
    cost_class: str,
    confidence: str,
) -> IntakeDecision:
    """Return what rules or the classifier concluded about one burst."""
    arguments: dict[str, Any] = {
        "kind": kind,
        "target_request_id": target_request_id,
        "standalone_question": standalone_question,
        "tickers": tickers,
        "depends_on": depends_on,
        "cost_class": cost_class,
        "confidence": confidence,
    }

    intake_decision = IntakeDecision(**arguments)

    return intake_decision


def make_message_received(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    message: ChatMessage,
) -> MessageReceived:
    """Return the event that delivers one message to one chat."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "message": message,
    }

    event = MessageReceived(**arguments)

    return event


def make_burst_collected(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    user_id: str,
    message_ids: tuple[str, ...],
) -> BurstCollected:
    """Return the event that closes one sender's debounce window."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "user_id": user_id,
        "message_ids": message_ids,
    }

    event = BurstCollected(**arguments)

    return event


def make_intake_decided(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    message_ids: tuple[str, ...],
    decision: IntakeDecision,
    source: str,
    model_call_id: str | None,
) -> IntakeDecided:
    """Return the event that records what intake concluded about one burst."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "message_ids": message_ids,
        "decision": decision,
        "source": source,
        "model_call_id": model_call_id,
    }

    event = IntakeDecided(**arguments)

    return event


def make_request_created(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request: Request,
) -> RequestCreated:
    """Return the event that brings one request into being."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request": request,
    }

    event = RequestCreated(**arguments)

    return event


def make_request_amended(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    new_revision: int,
    new_spec: RequestSpec,
    amend_message_id: str,
    mode: str,
) -> RequestAmended:
    """Return the event that moves one request to a new revision and spec."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "new_revision": new_revision,
        "new_spec": new_spec,
        "amend_message_id": amend_message_id,
        "mode": mode,
    }

    event = RequestAmended(**arguments)

    return event


def make_amend_rejected(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    reason: str,
    follow_up_request_id: str,
) -> AmendRejected:
    """Return the event that answers a late amendment with a follow-up request."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "reason": reason,
        "follow_up_request_id": follow_up_request_id,
    }

    event = AmendRejected(**arguments)

    return event


def make_request_cancelled(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    cancel_message_id: str | None,
) -> RequestCancelled:
    """Return the event that cancels one request."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "cancel_message_id": cancel_message_id,
    }

    event = RequestCancelled(**arguments)

    return event


def make_request_unblocked(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
) -> RequestUnblocked:
    """Return the event that releases one waiting request into the queue."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
    }

    event = RequestUnblocked(**arguments)

    return event


def make_request_requeued(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    reason: str,
) -> RequestRequeued:
    """Return the event that sends one running request back to the queue."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "reason": reason,
    }

    event = RequestRequeued(**arguments)

    return event


def make_worker_started(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    revision: int,
    attempt: int,
    worker_id: str,
    hedge: bool,
) -> WorkerStarted:
    """Return the event that gives one revision of one request a worker."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "revision": revision,
        "attempt": attempt,
        "worker_id": worker_id,
        "hedge": hedge,
    }

    event = WorkerStarted(**arguments)

    return event


def make_worker_steered(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    revision: int,
    worker_id: str,
) -> WorkerSteered:
    """Return the event that injects an amendment into a running worker."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "revision": revision,
        "worker_id": worker_id,
    }

    event = WorkerSteered(**arguments)

    return event


def make_worker_failed(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    revision: int,
    attempt: int,
    worker_id: str,
    reason: str,
    will_retry: bool,
) -> WorkerFailed:
    """Return the event that ends one attempt, with or without a retry to come."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "revision": revision,
        "attempt": attempt,
        "worker_id": worker_id,
        "reason": reason,
        "will_retry": will_retry,
    }

    event = WorkerFailed(**arguments)

    return event


def make_tool_called(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    worker_id: str,
    tool: str,
    args_hash: str,
    cache_hit: bool,
    as_of_bucket: int | None,
) -> ToolCalled:
    """Return the event that records one tool call and whether the cache answered it."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "worker_id": worker_id,
        "tool": tool,
        "args_hash": args_hash,
        "cache_hit": cache_hit,
        "as_of_bucket": as_of_bucket,
    }

    event = ToolCalled(**arguments)

    return event


def make_result_ready(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    revision: int,
    worker_id: str,
    attempt: int,
    answer: str,
    model_call_id: str | None,
) -> ResultReady:
    """Return the event that carries one revision's answer back from a worker."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "revision": revision,
        "worker_id": worker_id,
        "attempt": attempt,
        "answer": answer,
        "model_call_id": model_call_id,
    }

    event = ResultReady(**arguments)

    return event


def make_fast_take_ready(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    revision: int,
    text: str,
) -> FastTakeReady:
    """Return the event that carries a cheap first pass back for a deep request."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "revision": revision,
        "text": text,
    }

    event = FastTakeReady(**arguments)

    return event


def make_result_discarded(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    request_id: str,
    revision: int,
    reason: str,
    worker_id: str | None,
) -> ResultDiscarded:
    """Return the event that records a result the outbox threw away, why, and whose it was."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "request_id": request_id,
        "revision": revision,
        "reason": reason,
        "worker_id": worker_id,
    }

    event = ResultDiscarded(**arguments)

    return event


def make_post_intended(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    post_key: str,
    request_id: str | None,
    revision: int | None,
    part: str,
    payload: OutgoingPost | Reaction,
    chunk_index: int,
    chunk_count: int,
) -> PostIntended:
    """Return the event that writes one post down before the gateway is asked to send it."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "post_key": post_key,
        "request_id": request_id,
        "revision": revision,
        "part": part,
        "payload": payload,
        "chunk_index": chunk_index,
        "chunk_count": chunk_count,
    }

    event = PostIntended(**arguments)

    return event


def make_post_confirmed(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    post_key: str,
    platform_message_id: str,
) -> PostConfirmed:
    """Return the event that closes one outbox entry with the id the platform gave it."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "post_key": post_key,
        "platform_message_id": platform_message_id,
    }

    event = PostConfirmed(**arguments)

    return event


def make_post_failed(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    post_key: str,
    reason: str,
) -> PostFailed:
    """Return the event that gives up on one post key the gateway refused permanently."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "post_key": post_key,
        "reason": reason,
    }

    event = PostFailed(**arguments)

    return event


def make_chatter_ignored(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    message_id: str,
) -> ChatterIgnored:
    """Return the event that records the bot staying quiet about one message."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "message_id": message_id,
    }

    event = ChatterIgnored(**arguments)

    return event


def make_clarification_asked(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    user_id: str,
    request_id: str | None,
    message_ids: tuple[str, ...],
    question: str,
    about: str,
    candidates: tuple[str, ...],
    model_call_id: str | None,
    expires_at: datetime,
) -> ClarificationAsked:
    """Return the event that puts one clarifying question to one sender."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "user_id": user_id,
        "request_id": request_id,
        "message_ids": message_ids,
        "question": question,
        "about": about,
        "candidates": candidates,
        "model_call_id": model_call_id,
        "expires_at": expires_at,
    }

    event = ClarificationAsked(**arguments)

    return event


def make_clarification_answered(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    user_id: str,
    answer_message_id: str,
    cancel_targets: tuple[str, ...],
    chosen_by: str | None,
    model_call_id: str | None,
) -> ClarificationAnswered:
    """Return the event that records one sender answering the open question."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "user_id": user_id,
        "answer_message_id": answer_message_id,
        "cancel_targets": cancel_targets,
        "chosen_by": chosen_by,
        "model_call_id": model_call_id,
    }

    event = ClarificationAnswered(**arguments)

    return event


def make_clarification_expired(
    *,
    event_id: str,
    chat_id: str,
    at: datetime,
    causation_id: str | None,
    user_id: str,
) -> ClarificationExpired:
    """Return the event that closes one clarifying question nobody answered."""
    arguments: dict[str, Any] = {
        "event_id": event_id,
        "chat_id": chat_id,
        "at": at,
        "causation_id": causation_id,
        "user_id": user_id,
    }

    event = ClarificationExpired(**arguments)

    return event


EventBuilder = Callable[..., Event]

EVENT_BUILDERS: dict[str, EventBuilder] = {
    "MessageReceived": make_message_received,
    "BurstCollected": make_burst_collected,
    "IntakeDecided": make_intake_decided,
    "RequestCreated": make_request_created,
    "RequestAmended": make_request_amended,
    "AmendRejected": make_amend_rejected,
    "RequestCancelled": make_request_cancelled,
    "RequestUnblocked": make_request_unblocked,
    "RequestRequeued": make_request_requeued,
    "WorkerStarted": make_worker_started,
    "WorkerSteered": make_worker_steered,
    "WorkerFailed": make_worker_failed,
    "ToolCalled": make_tool_called,
    "ResultReady": make_result_ready,
    "FastTakeReady": make_fast_take_ready,
    "ResultDiscarded": make_result_discarded,
    "PostIntended": make_post_intended,
    "PostConfirmed": make_post_confirmed,
    "PostFailed": make_post_failed,
    "ChatterIgnored": make_chatter_ignored,
    "ClarificationAsked": make_clarification_asked,
    "ClarificationAnswered": make_clarification_answered,
    "ClarificationExpired": make_clarification_expired,
}


def make_stored_event(
    *,
    chat_id: str,
    version: int,
    event: Event,
) -> StoredEvent:
    """Return one event as the store holds it, at the version the caller chose."""
    arguments: dict[str, Any] = {
        "chat_id": chat_id,
        "version": version,
        "event": event,
    }

    stored_event = StoredEvent(**arguments)

    return stored_event


def make_error_record(*, error_type: str, message: str, retry_after: float | None) -> ErrorRecord:
    """Return one model failure as a recording stores it."""
    arguments: dict[str, Any] = {
        "error_type": error_type,
        "message": message,
        "retry_after": retry_after,
    }

    recorded_error = ErrorRecord(**arguments)

    return recorded_error


def make_recorded_call(
    *,
    format_version: int,
    model_call_id: str,
    request_hash: str,
    request: ModelRequest,
    outcome: Any,
) -> RecordedCall:
    """Return one recorded model call, whose outcome is a response or a stored failure."""
    arguments: dict[str, Any] = {
        "format_version": format_version,
        "model_call_id": model_call_id,
        "request_hash": request_hash,
        "request": request,
        "outcome": outcome,
    }

    recorded_call = RecordedCall(**arguments)

    return recorded_call


def make_outbox_config(
    *,
    order_per_requester: bool,
    ack_wait_s: float,
    status_after_s: float,
    min_post_gap_ms: int,
    ack_emoji: str,
    cancel_ack_emoji: str,
    max_post_chars: int,
) -> OutboxConfig:
    """Return the release policy's tunables, with every one chosen by the caller."""
    arguments: dict[str, Any] = {
        "order_per_requester": order_per_requester,
        "ack_wait_s": ack_wait_s,
        "status_after_s": status_after_s,
        "min_post_gap_ms": min_post_gap_ms,
        "cancel_ack_emoji": cancel_ack_emoji,
        "ack_emoji": ack_emoji,
        "max_post_chars": max_post_chars,
    }

    config = OutboxConfig(**arguments)

    return config


def make_ack_plan(*, request_id: str, origin_message_id: str) -> AckPlan:
    """Return the plan to react to the message one request arrived on."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "origin_message_id": origin_message_id,
    }

    plan = AckPlan(**arguments)

    return plan


def make_cancel_ack_plan(
    *, request_id: str, revision: int, origin_message_id: str
) -> CancelAckPlan:
    """Return the plan to react to the message that asked for a cancel."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "revision": revision,
        "origin_message_id": origin_message_id,
    }

    plan = CancelAckPlan(**arguments)

    return plan


def make_answer_plan(
    *,
    request_id: str,
    revision: int,
    reply_to: str,
    chunks: tuple[str, ...],
) -> AnswerPlan:
    """Return the plan to post one request's answer, already split into chunks."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "revision": revision,
        "reply_to": reply_to,
        "chunks": chunks,
    }

    plan = AnswerPlan(**arguments)

    return plan


def make_status_plan(
    *,
    request_id: str,
    revision: int,
    reply_to: str,
    text: str,
) -> StatusPlan:
    """Return the plan to tell the chat one request is being worked on."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "revision": revision,
        "reply_to": reply_to,
        "text": text,
    }

    plan = StatusPlan(**arguments)

    return plan


def make_apology_plan(
    *,
    request_id: str,
    revision: int,
    reply_to: str,
    text: str,
) -> ApologyPlan:
    """Return the plan to tell the chat one request will not be answered."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "revision": revision,
        "reply_to": reply_to,
        "text": text,
    }

    plan = ApologyPlan(**arguments)

    return plan


def make_clarify_plan(
    *,
    source_event_id: str,
    reply_to: str,
    text: str,
) -> ClarifyPlan:
    """Return the plan to ask one member what they meant, or to drop the question."""
    arguments: dict[str, Any] = {
        "source_event_id": source_event_id,
        "reply_to": reply_to,
        "text": text,
    }

    plan = ClarifyPlan(**arguments)

    return plan


def make_quote(*, ticker: str, price: float, change_pct: float, as_of: datetime) -> Quote:
    """Return one symbol's last traded price at an instant."""
    arguments: dict[str, Any] = {
        "ticker": ticker,
        "price": price,
        "change_pct": change_pct,
        "as_of": as_of,
    }

    quote = Quote(**arguments)

    return quote


def make_bar(*, date: date, open: float, high: float, low: float, close: float, volume: int) -> Bar:
    """Return one trading day's bar for one symbol."""
    arguments: dict[str, Any] = {
        "date": date,
        "open": open,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    }

    bar = Bar(**arguments)

    return bar


def make_fundamentals(
    *,
    ticker: str,
    market_cap: float,
    pe_ratio: float | None,
    revenue_ttm: float | None,
    as_of: datetime,
) -> Fundamentals:
    """Return one company's headline financials at an instant."""
    arguments: dict[str, Any] = {
        "ticker": ticker,
        "market_cap": market_cap,
        "pe_ratio": pe_ratio,
        "revenue_ttm": revenue_ttm,
        "as_of": as_of,
    }

    fundamentals = Fundamentals(**arguments)

    return fundamentals


def make_holding(*, ticker: str, weight: float) -> Holding:
    """Return one underlying symbol inside a fund."""
    arguments: dict[str, Any] = {"ticker": ticker, "weight": weight}

    holding = Holding(**arguments)

    return holding


def make_position(*, ticker: str, shares: float) -> Position:
    """Return one symbol a chat member holds."""
    arguments: dict[str, Any] = {"ticker": ticker, "shares": shares}

    position = Position(**arguments)

    return position


def make_quote_input(*, ticker: str) -> QuoteInput:
    """Return the arguments get_quote takes."""
    arguments: dict[str, Any] = {"ticker": ticker}

    tool_input = QuoteInput(**arguments)

    return tool_input


def make_price_history_input(*, ticker: str, start: str, end: str) -> PriceHistoryInput:
    """Return the arguments get_price_history takes."""
    arguments: dict[str, Any] = {"ticker": ticker, "start": start, "end": end}

    tool_input = PriceHistoryInput(**arguments)

    return tool_input


def make_fundamentals_input(*, ticker: str) -> FundamentalsInput:
    """Return the arguments get_fundamentals takes."""
    arguments: dict[str, Any] = {"ticker": ticker}

    tool_input = FundamentalsInput(**arguments)

    return tool_input


def make_etf_holdings_input(*, etf: str) -> EtfHoldingsInput:
    """Return the arguments get_etf_holdings takes."""
    arguments: dict[str, Any] = {"etf": etf}

    tool_input = EtfHoldingsInput(**arguments)

    return tool_input


def make_portfolio_input(*, user_id: str) -> PortfolioInput:
    """Return the arguments get_portfolio takes."""
    arguments: dict[str, Any] = {"user_id": user_id}

    tool_input = PortfolioInput(**arguments)

    return tool_input


def make_returns_input(*, ticker: str, start: str, end: str) -> ReturnsInput:
    """Return the arguments compute_returns takes."""
    arguments: dict[str, Any] = {"ticker": ticker, "start": start, "end": end}

    tool_input = ReturnsInput(**arguments)

    return tool_input


def make_drawdown_input(*, ticker: str, start: str, end: str) -> DrawdownInput:
    """Return the arguments compute_drawdown takes."""
    arguments: dict[str, Any] = {"ticker": ticker, "start": start, "end": end}

    tool_input = DrawdownInput(**arguments)

    return tool_input


def make_correlation_input(
    *, ticker_a: str, ticker_b: str, start: str, end: str
) -> CorrelationInput:
    """Return the arguments compute_correlation takes."""
    arguments: dict[str, Any] = {
        "ticker_a": ticker_a,
        "ticker_b": ticker_b,
        "start": start,
        "end": end,
    }

    tool_input = CorrelationInput(**arguments)

    return tool_input


def make_returns_result(
    *,
    ticker: str,
    start: date,
    end: date,
    start_close: float,
    end_close: float,
    total_return_pct: float,
    trading_days: int,
) -> ReturnsResult:
    """Return what one symbol did over a window."""
    arguments: dict[str, Any] = {
        "ticker": ticker,
        "start": start,
        "end": end,
        "start_close": start_close,
        "end_close": end_close,
        "total_return_pct": total_return_pct,
        "trading_days": trading_days,
    }

    result = ReturnsResult(**arguments)

    return result


def make_drawdown_result(
    *,
    ticker: str,
    start: date,
    end: date,
    peak_date: date,
    peak_close: float,
    trough_date: date,
    trough_close: float,
    max_drawdown_pct: float,
    trading_days: int,
) -> DrawdownResult:
    """Return the deepest peak-to-trough fall inside a window."""
    arguments: dict[str, Any] = {
        "ticker": ticker,
        "start": start,
        "end": end,
        "peak_date": peak_date,
        "peak_close": peak_close,
        "trough_date": trough_date,
        "trough_close": trough_close,
        "max_drawdown_pct": max_drawdown_pct,
        "trading_days": trading_days,
    }

    result = DrawdownResult(**arguments)

    return result


def make_correlation_result(
    *,
    ticker_a: str,
    ticker_b: str,
    start: date,
    end: date,
    correlation: float,
    trading_days: int,
) -> CorrelationResult:
    """Return how two symbols' daily returns moved together inside a window."""
    arguments: dict[str, Any] = {
        "ticker_a": ticker_a,
        "ticker_b": ticker_b,
        "start": start,
        "end": end,
        "correlation": correlation,
        "trading_days": trading_days,
    }

    result = CorrelationResult(**arguments)

    return result


def make_tool_call_record(
    *, tool: str, args_hash: str, cache_hit: bool, as_of_bucket: int | None
) -> ToolCallRecord:
    """Return one tool call as the log will carry it."""
    arguments: dict[str, Any] = {
        "tool": tool,
        "args_hash": args_hash,
        "cache_hit": cache_hit,
        "as_of_bucket": as_of_bucket,
    }

    record = ToolCallRecord(**arguments)

    return record


def make_scenario_decision(
    *, cost_class: str | None, depends_on_text: str | None
) -> ScenarioDecision:
    """Return what a scenario overlays on the classifier's answer for one line."""
    arguments: dict[str, Any] = {
        "cost_class": cost_class,
        "depends_on_text": depends_on_text,
    }

    decision = ScenarioDecision(**arguments)

    return decision


def make_scenario_message(
    *,
    at_ms: int,
    sender: str,
    text: str,
    label: str | None,
    reply_to: str | None,
    clarify_with: str | None,
    decide_as: ScenarioDecision | None,
) -> ScenarioMessage:
    """Return one line of a scenario."""
    arguments: dict[str, Any] = {
        "at_ms": at_ms,
        "sender": sender,
        "text": text,
        "label": label,
        "reply_to": reply_to,
        "clarify_with": clarify_with,
        "decide_as": decide_as,
    }

    message = ScenarioMessage(**arguments)

    return message


def make_scenario_failure(*, reason: str, retry_after: float | None) -> ScenarioFailure:
    """Return one scripted failure."""
    arguments: dict[str, Any] = {"reason": reason, "retry_after": retry_after}

    failure = ScenarioFailure(**arguments)

    return failure


def make_scenario_worker(
    *,
    question: str,
    seconds: float,
    answer: str | None,
    failures: tuple[ScenarioFailure, ...],
) -> ScenarioWorker:
    """Return one question's scripted duration, answer and failures."""
    arguments: dict[str, Any] = {
        "question": question,
        "seconds": seconds,
        "answer": answer,
        "failures": failures,
    }

    worker = ScenarioWorker(**arguments)

    return worker


def make_scenario_expectation(
    *, posts: int, events: tuple[str, ...], absent_events: tuple[str, ...]
) -> ScenarioExpectation:
    """Return what a scenario must show when it has finished."""
    arguments: dict[str, Any] = {
        "posts": posts,
        "events": events,
        "absent_events": absent_events,
    }

    expectation = ScenarioExpectation(**arguments)

    return expectation


def make_demo_scenario(
    *,
    name: str,
    label: str,
    description: str,
    point_at: str,
    users: tuple[str, ...],
    messages: tuple[ScenarioMessage, ...],
    workers: tuple[ScenarioWorker, ...],
    pinned_speed: float | None,
    expect: ScenarioExpectation,
) -> DemoScenario:
    """Return one whole scenario."""
    arguments: dict[str, Any] = {
        "name": name,
        "label": label,
        "description": description,
        "point_at": point_at,
        "users": users,
        "messages": messages,
        "workers": workers,
        "pinned_speed": pinned_speed,
        "expect": expect,
    }

    scenario = DemoScenario(**arguments)

    return scenario
