"""Table-driven tests for the 22 event types, their round trip and their cross-field rules."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast, get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import DataObject, SearchStrategy
from pydantic import BaseModel, ValidationError

from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import (
    EVENT_TYPE_NAMES,
    FIRST_CHUNK_INDEX,
    MIN_CHUNK_COUNT,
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
    RejectionReason,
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
    dump_event,
    parse_event,
)
from chatagent.domain.messages import ChatMessage, OutgoingPost, Reaction
from chatagent.domain.requests import Request, RequestSpec, RequestState
from tests.strategies import ALL_EVENT_STRATEGIES, EVENTS

ArgumentBuilder = Callable[[], dict[str, Any]]

AT = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)

AS_OF = datetime(2026, 11, 21, 11, 0, tzinfo=UTC)

RECEIVED_AT = datetime(2026, 11, 21, 11, 30, tzinfo=UTC)

EXPIRES_AT = datetime(2026, 11, 21, 12, 5, tzinfo=UTC)

ONE_MICROSECOND = timedelta(microseconds=1)

EXPECTED_EVENT_TYPE_COUNT = 23
"""How many concrete event classes the union holds, which part 7.2 took from 22 to 23."""

EXPECTED_EVENT_TYPE_NAMES = [
    "MessageReceived",
    "BurstCollected",
    "IntakeDecided",
    "RequestCreated",
    "RequestAmended",
    "AmendRejected",
    "RequestCancelled",
    "RequestUnblocked",
    "RequestRequeued",
    "WorkerStarted",
    "WorkerSteered",
    "WorkerFailed",
    "ToolCalled",
    "ResultReady",
    "FastTakeReady",
    "ResultDiscarded",
    "PostIntended",
    "PostConfirmed",
    "PostFailed",
    "ChatterIgnored",
    "ClarificationAsked",
    "ClarificationAnswered",
    "ClarificationExpired",
]

FAILURE_REASON_VALUES = [
    "rate_limited",
    "server_error",
    "timeout",
    "budget_turns",
    "budget_tokens",
    "budget_wall",
    "bad_request",
    "internal",
]

POST_PART_VALUES = ["ack", "cancel_ack", "status", "fast", "full", "clarify", "apology"]

CHATTER_IGNORED_JSON = (
    '{"type": "ChatterIgnored", "event_id": "event-1", "chat_id": "chat-1", '
    '"at": "2026-11-21T12:00:00Z", "causation_id": null, "message_id": "message-1"}'
)

UNKNOWN_TYPE_JSON = (
    '{"type": "NotAnEvent", "event_id": "event-1", "chat_id": "chat-1", '
    '"at": "2026-11-21T12:00:00Z", "causation_id": null, "message_id": "message-1"}'
)

MISSING_TYPE_JSON = (
    '{"event_id": "event-1", "chat_id": "chat-1", '
    '"at": "2026-11-21T12:00:00Z", "causation_id": null, "message_id": "message-1"}'
)

EXTRA_FIELD_JSON = (
    '{"type": "ChatterIgnored", "event_id": "event-1", "chat_id": "chat-1", '
    '"at": "2026-11-21T12:00:00Z", "causation_id": null, "message_id": "message-1", '
    '"surprise": "value"}'
)


def build_event_from(model_class: type[BaseModel], arguments: dict[str, Any]) -> Event:
    """Build one event from its class and a keyword argument set."""
    built_model = model_class(**arguments)

    built_event = cast(Event, built_model)

    return built_event


def union_member_names_of_event() -> list[str]:
    """Return the class names the Event union holds, whether or not the alias is annotated."""
    annotation_arguments = get_args(Event)

    first_argument = annotation_arguments[0]

    member_types = get_args(first_argument)

    member_count = len(member_types)

    if member_count == 0:
        member_types = annotation_arguments

    member_names: list[str] = []

    for one_member in member_types:
        member_names.append(one_member.__name__)

    return member_names


def build_base_event_arguments() -> dict[str, Any]:
    """Return the four fields every event carries."""
    arguments: dict[str, Any] = {
        "event_id": "event-1",
        "chat_id": "chat-1",
        "at": AT,
        "causation_id": None,
    }

    return arguments


def build_chat_message(chat_id: str) -> ChatMessage:
    """Return a valid ChatMessage that belongs to the given chat."""
    arguments: dict[str, Any] = {
        "message_id": "message-1",
        "chat_id": chat_id,
        "sender": "alice",
        "text": "NVDA price?",
        "reply_to": None,
        "received_at": RECEIVED_AT,
        "seq": 0,
    }

    chat_message = ChatMessage(**arguments)

    return chat_message


def build_request_spec() -> RequestSpec:
    """Return a valid RequestSpec."""
    arguments: dict[str, Any] = {
        "question": "What is the NVDA price?",
        "tickers": ("NVDA",),
        "as_of": AS_OF,
        "cost_class": "quick",
    }

    request_spec = RequestSpec(**arguments)

    return request_spec


def build_request_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for a request that was just created."""
    request_spec = build_request_spec()

    arguments: dict[str, Any] = {
        "request_id": "request-1",
        "chat_id": "chat-1",
        "requester": "alice",
        "origin_message_id": "message-1",
        "seq": 0,
        "revision": 1,
        "spec": request_spec,
        "state": RequestState.QUEUED,
        "depends_on": frozenset(),
        "replaces": None,
        "posted_revision": None,
        "active_workers": frozenset(),
    }

    return arguments


def build_request_with(overrides: dict[str, Any]) -> Request:
    """Return a Request built from the just-created defaults with the given fields replaced."""
    arguments = build_request_arguments()

    arguments.update(overrides)

    request = Request(**arguments)

    return request


def build_request() -> Request:
    """Return a Request in the shape a RequestCreated event carries."""
    no_overrides: dict[str, Any] = {}

    request = build_request_with(no_overrides)

    return request


def build_intake_decision() -> IntakeDecision:
    """Return a valid IntakeDecision."""
    arguments: dict[str, Any] = {
        "kind": "new",
        "target_request_id": None,
        "standalone_question": "What is the NVDA price?",
        "tickers": ("NVDA",),
        "depends_on": frozenset(),
        "cost_class": "quick",
        "confidence": "high",
    }

    intake_decision = IntakeDecision(**arguments)

    return intake_decision


def build_outgoing_post() -> OutgoingPost:
    """Return a valid OutgoingPost keyed like the post the outbox intends."""
    arguments: dict[str, Any] = {
        "post_key": "request-1:1:full",
        "chat_id": "chat-1",
        "text": "NVDA closed at 100.",
        "reply_to": "message-1",
    }

    outgoing_post = OutgoingPost(**arguments)

    return outgoing_post


def build_reaction() -> Reaction:
    """Return a valid Reaction keyed like the post the outbox intends."""
    arguments: dict[str, Any] = {
        "post_key": "request-1:1:full",
        "chat_id": "chat-1",
        "message_id": "message-1",
        "emoji": "eyes",
    }

    reaction = Reaction(**arguments)

    return reaction


def build_message_received_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for MessageReceived."""
    arguments = build_base_event_arguments()

    chat_message = build_chat_message("chat-1")

    arguments["type"] = "MessageReceived"

    arguments["message"] = chat_message

    return arguments


def build_burst_collected_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for BurstCollected."""
    arguments = build_base_event_arguments()

    arguments["type"] = "BurstCollected"

    arguments["user_id"] = "alice"

    arguments["message_ids"] = ("message-1", "message-2")

    return arguments


def build_intake_decided_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for IntakeDecided, settled by the rules."""
    arguments = build_base_event_arguments()

    intake_decision = build_intake_decision()

    arguments["type"] = "IntakeDecided"

    arguments["message_ids"] = ("message-1",)

    arguments["decision"] = intake_decision

    arguments["source"] = "rule"

    arguments["model_call_id"] = None

    return arguments


def build_request_created_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for RequestCreated."""
    arguments = build_base_event_arguments()

    request = build_request()

    arguments["type"] = "RequestCreated"

    arguments["request"] = request

    return arguments


def build_request_amended_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for RequestAmended."""
    arguments = build_base_event_arguments()

    request_spec = build_request_spec()

    arguments["type"] = "RequestAmended"

    arguments["request_id"] = "request-1"

    arguments["new_revision"] = 2

    arguments["new_spec"] = request_spec

    arguments["amend_message_id"] = "message-2"

    arguments["mode"] = "steer"

    return arguments


def build_amend_rejected_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for AmendRejected."""
    arguments = build_base_event_arguments()

    arguments["type"] = "AmendRejected"

    arguments["request_id"] = "request-1"

    arguments["reason"] = "already_posted"

    arguments["follow_up_request_id"] = "request-2"

    return arguments


def build_request_cancelled_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for RequestCancelled."""
    arguments = build_base_event_arguments()

    arguments["type"] = "RequestCancelled"

    arguments["request_id"] = "request-1"

    arguments["cancel_message_id"] = "message-2"

    return arguments


def build_request_unblocked_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for RequestUnblocked."""
    arguments = build_base_event_arguments()

    arguments["type"] = "RequestUnblocked"

    arguments["request_id"] = "request-1"

    return arguments


def build_request_requeued_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for RequestRequeued."""
    arguments = build_base_event_arguments()

    arguments["type"] = "RequestRequeued"

    arguments["request_id"] = "request-1"

    arguments["reason"] = "crash_recovery"

    return arguments


def build_worker_started_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for WorkerStarted."""
    arguments = build_base_event_arguments()

    arguments["type"] = "WorkerStarted"

    arguments["request_id"] = "request-1"

    arguments["revision"] = 1

    arguments["attempt"] = 1

    arguments["worker_id"] = "worker-1"

    arguments["hedge"] = False

    return arguments


def build_worker_steered_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for WorkerSteered."""
    arguments = build_base_event_arguments()

    arguments["type"] = "WorkerSteered"

    arguments["request_id"] = "request-1"

    arguments["revision"] = 2

    arguments["worker_id"] = "worker-1"

    return arguments


def build_worker_failed_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for WorkerFailed."""
    arguments = build_base_event_arguments()

    arguments["type"] = "WorkerFailed"

    arguments["request_id"] = "request-1"

    arguments["revision"] = 1

    arguments["attempt"] = 1

    arguments["worker_id"] = "worker-1"

    arguments["reason"] = "timeout"

    arguments["will_retry"] = True

    return arguments


def build_tool_called_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for ToolCalled."""
    arguments = build_base_event_arguments()

    arguments["type"] = "ToolCalled"

    arguments["request_id"] = "request-1"

    arguments["worker_id"] = "worker-1"

    arguments["tool"] = "price_quote"

    arguments["args_hash"] = "hash-1"

    arguments["cache_hit"] = False

    arguments["as_of_bucket"] = 0

    return arguments


def build_fast_take_ready_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for FastTakeReady."""
    arguments = build_base_event_arguments()

    arguments["type"] = "FastTakeReady"

    arguments["request_id"] = "request-1"

    arguments["revision"] = 1

    arguments["text"] = "Quick take: NVDA is up on the day."

    return arguments


def build_result_ready_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for ResultReady."""
    arguments = build_base_event_arguments()

    arguments["type"] = "ResultReady"

    arguments["request_id"] = "request-1"

    arguments["revision"] = 1

    arguments["worker_id"] = "worker-1"

    arguments["attempt"] = 1

    arguments["answer"] = "NVDA closed at 100."

    arguments["model_call_id"] = "model-call-1"

    return arguments


def build_result_discarded_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for ResultDiscarded."""
    arguments = build_base_event_arguments()

    arguments["type"] = "ResultDiscarded"

    arguments["request_id"] = "request-1"

    arguments["revision"] = 1

    arguments["reason"] = "stale_revision"

    arguments["worker_id"] = "worker-1"

    return arguments


def build_post_intended_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for PostIntended, carrying a full answer."""
    arguments = build_base_event_arguments()

    outgoing_post = build_outgoing_post()

    arguments["type"] = "PostIntended"

    arguments["post_key"] = "request-1:1:full"

    arguments["request_id"] = "request-1"

    arguments["revision"] = 1

    arguments["part"] = "full"

    arguments["payload"] = outgoing_post

    return arguments


def build_post_confirmed_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for PostConfirmed."""
    arguments = build_base_event_arguments()

    arguments["type"] = "PostConfirmed"

    arguments["post_key"] = "request-1:1:full"

    arguments["platform_message_id"] = "platform-message-1"

    return arguments


def build_post_failed_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for PostFailed."""
    arguments = build_base_event_arguments()

    arguments["type"] = "PostFailed"

    arguments["post_key"] = "request-1:1:full"

    arguments["reason"] = "the platform refused that text"

    return arguments


def build_chatter_ignored_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for ChatterIgnored."""
    arguments = build_base_event_arguments()

    arguments["type"] = "ChatterIgnored"

    arguments["message_id"] = "message-1"

    return arguments


def build_clarification_asked_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for ClarificationAsked."""
    arguments = build_base_event_arguments()

    arguments["type"] = "ClarificationAsked"

    arguments["user_id"] = "alice"

    arguments["request_id"] = "request-1"

    arguments["message_ids"] = ("message-1", "message-2")

    arguments["question"] = "Which portfolio do you mean?"

    arguments["about"] = "question"

    arguments["model_call_id"] = "call-1"

    arguments["expires_at"] = EXPIRES_AT

    return arguments


def build_clarification_answered_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for ClarificationAnswered."""
    arguments = build_base_event_arguments()

    arguments["type"] = "ClarificationAnswered"

    arguments["user_id"] = "alice"

    arguments["answer_message_id"] = "message-3"

    return arguments


def build_clarification_expired_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for ClarificationExpired."""
    arguments = build_base_event_arguments()

    arguments["type"] = "ClarificationExpired"

    arguments["user_id"] = "alice"

    return arguments


EVENT_CASES: list[tuple[type[BaseModel], ArgumentBuilder]] = [
    (MessageReceived, build_message_received_arguments),
    (BurstCollected, build_burst_collected_arguments),
    (IntakeDecided, build_intake_decided_arguments),
    (RequestCreated, build_request_created_arguments),
    (RequestAmended, build_request_amended_arguments),
    (AmendRejected, build_amend_rejected_arguments),
    (RequestCancelled, build_request_cancelled_arguments),
    (RequestUnblocked, build_request_unblocked_arguments),
    (RequestRequeued, build_request_requeued_arguments),
    (WorkerStarted, build_worker_started_arguments),
    (WorkerSteered, build_worker_steered_arguments),
    (WorkerFailed, build_worker_failed_arguments),
    (ToolCalled, build_tool_called_arguments),
    (ResultReady, build_result_ready_arguments),
    (FastTakeReady, build_fast_take_ready_arguments),
    (ResultDiscarded, build_result_discarded_arguments),
    (PostIntended, build_post_intended_arguments),
    (PostConfirmed, build_post_confirmed_arguments),
    (PostFailed, build_post_failed_arguments),
    (ChatterIgnored, build_chatter_ignored_arguments),
    (ClarificationAsked, build_clarification_asked_arguments),
    (ClarificationAnswered, build_clarification_answered_arguments),
    (ClarificationExpired, build_clarification_expired_arguments),
]

ATTEMPT_CASES: list[tuple[type[BaseModel], ArgumentBuilder]] = [
    (WorkerStarted, build_worker_started_arguments),
    (WorkerFailed, build_worker_failed_arguments),
    (ResultReady, build_result_ready_arguments),
]

BOUNDED_STRING_CASES: list[tuple[type[BaseModel], ArgumentBuilder, str, int, int]] = [
    (ResultReady, build_result_ready_arguments, "answer", 20000, 20001),
    (ClarificationAsked, build_clarification_asked_arguments, "question", 500, 501),
    (ToolCalled, build_tool_called_arguments, "tool", 64, 65),
]

EMPTY_STRING_CASES: list[tuple[type[BaseModel], ArgumentBuilder, str]] = [
    (ResultReady, build_result_ready_arguments, "answer"),
    (ClarificationAsked, build_clarification_asked_arguments, "question"),
    (ToolCalled, build_tool_called_arguments, "tool"),
]

BAD_INTAKE_MESSAGE_ID_CASES: list[tuple[str, ...]] = [(), ("message-1", "message-1")]

UNKNOWN_LITERAL_CASES: list[tuple[type[BaseModel], ArgumentBuilder, str, str]] = [
    (IntakeDecided, build_intake_decided_arguments, "source", "guess"),
    (RequestAmended, build_request_amended_arguments, "mode", "rewrite"),
    (ResultDiscarded, build_result_discarded_arguments, "reason", "bored"),
    (WorkerFailed, build_worker_failed_arguments, "reason", "meltdown"),
    (RequestRequeued, build_request_requeued_arguments, "reason", "disk_full"),
    (AmendRejected, build_amend_rejected_arguments, "reason", "too_slow"),
    (AmendRejected, build_amend_rejected_arguments, "reason", "request_terminal"),
    (PostIntended, build_post_intended_arguments, "part", "footnote"),
]


def test_event_union_holds_exactly_the_expected_types() -> None:
    """The union names exactly the 22 event types the requirement lists."""
    published_names = list(EVENT_TYPE_NAMES)

    missing_names: list[str] = []

    for one_expected_name in EXPECTED_EVENT_TYPE_NAMES:
        if one_expected_name not in published_names:
            missing_names.append(one_expected_name)

    extra_names: list[str] = []

    for one_published_name in published_names:
        if one_published_name not in EXPECTED_EVENT_TYPE_NAMES:
            extra_names.append(one_published_name)

    assert missing_names == []

    assert extra_names == []

    assert len(published_names) == EXPECTED_EVENT_TYPE_COUNT


def test_event_type_names_match_the_union_members() -> None:
    """The published name list is the union's own membership, so it cannot drift from it."""
    member_names = union_member_names_of_event()

    published_names = list(EVENT_TYPE_NAMES)

    sorted_member_names = sorted(member_names)

    sorted_published_names = sorted(published_names)

    assert sorted_member_names == sorted_published_names


def test_event_case_table_covers_every_expected_type() -> None:
    """The round-trip table holds one row for every expected type and no other."""
    case_names: list[str] = []

    for model_class, _builder in EVENT_CASES:
        case_names.append(model_class.__name__)

    sorted_case_names = sorted(case_names)

    sorted_expected_names = sorted(EXPECTED_EVENT_TYPE_NAMES)

    assert sorted_case_names == sorted_expected_names


@pytest.mark.parametrize(("model_class", "builder"), EVENT_CASES)
def test_event_round_trips_through_dump_and_parse(
    model_class: type[BaseModel], builder: ArgumentBuilder
) -> None:
    """Every event type survives dump_event followed by parse_event unchanged."""
    arguments = builder()

    built_event = build_event_from(model_class, arguments)

    dumped_text = dump_event(built_event)

    parsed_event = parse_event(dumped_text)

    assert parsed_event == built_event

    assert type(parsed_event) is model_class


@pytest.mark.parametrize(("model_class", "builder"), EVENT_CASES)
def test_event_discriminator_matches_class_name(
    model_class: type[BaseModel], builder: ArgumentBuilder
) -> None:
    """Each event's discriminator is the literal name of its own class."""
    arguments = builder()

    built_event = build_event_from(model_class, arguments)

    expected_name = model_class.__name__

    assert built_event.type == expected_name


@given(EVENTS)
def test_generated_event_round_trips(event: Event) -> None:
    """Any generated event survives dump_event followed by parse_event unchanged."""
    dumped_text = dump_event(event)

    parsed_event = parse_event(dumped_text)

    assert parsed_event == event


def build_event_strategy_cases() -> list[tuple[str, SearchStrategy[Event]]]:
    """Return each expected type name beside the strategy that is meant to draw it."""
    cases: list[tuple[str, SearchStrategy[Event]]] = []

    strategy_count = len(ALL_EVENT_STRATEGIES)

    for index in range(strategy_count):
        one_name = EXPECTED_EVENT_TYPE_NAMES[index]

        one_strategy = ALL_EVENT_STRATEGIES[index]

        cases.append((one_name, one_strategy))

    return cases


EVENT_STRATEGY_CASES = build_event_strategy_cases()


@pytest.mark.parametrize(
    ("type_name", "event_strategy"), EVENT_STRATEGY_CASES, ids=EXPECTED_EVENT_TYPE_NAMES
)
@given(drawn=st.data())
def test_generated_event_of_each_type_round_trips(
    type_name: str, event_strategy: SearchStrategy[Event], drawn: DataObject
) -> None:
    """Every one of the 22 strategies draws its own type and round-trips.

    The union strategy alone does not reach all 22 within one run's example budget, so each
    strategy is exercised on its own here.
    """
    event = drawn.draw(event_strategy)

    assert type(event).__name__ == type_name

    dumped_text = dump_event(event)

    parsed_event = parse_event(dumped_text)

    assert parsed_event == event


def test_hand_written_event_json_parses() -> None:
    """The payload the rejection cases vary is itself a valid event."""
    parsed_event = parse_event(CHATTER_IGNORED_JSON)

    assert isinstance(parsed_event, ChatterIgnored)

    assert parsed_event.message_id == "message-1"

    assert parsed_event.at == AT

    assert parsed_event.causation_id is None


def test_parse_event_accepts_bytes() -> None:
    """parse_event reads the raw bytes a store hands back as well as text."""
    raw_bytes = CHATTER_IGNORED_JSON.encode()

    parsed_event = parse_event(raw_bytes)

    assert isinstance(parsed_event, ChatterIgnored)


def test_unknown_event_type_is_rejected() -> None:
    """A type that is not in the union is refused rather than guessed at."""
    with pytest.raises(ValidationError, match="NotAnEvent"):
        parse_event(UNKNOWN_TYPE_JSON)


def test_missing_event_type_is_rejected() -> None:
    """A payload with no discriminator is refused."""
    with pytest.raises(ValidationError, match="Unable to extract tag"):
        parse_event(MISSING_TYPE_JSON)


def test_extra_event_field_is_rejected() -> None:
    """A field no event declares is refused rather than dropped."""
    with pytest.raises(ValidationError, match="surprise"):
        parse_event(EXTRA_FIELD_JSON)


def test_event_rejects_a_naive_timestamp() -> None:
    """The timestamp an event carries must be aware and in UTC."""
    arguments = build_chatter_ignored_arguments()

    arguments["at"] = datetime(2026, 11, 21, 12, 0)

    with pytest.raises(ValidationError, match="datetime"):
        ChatterIgnored(**arguments)


def test_event_rejects_a_blank_event_id() -> None:
    """Every event id goes through the same validation the id constructor applies."""
    arguments = build_chatter_ignored_arguments()

    arguments["event_id"] = "   "

    with pytest.raises(ValidationError, match="event_id"):
        ChatterIgnored(**arguments)


def test_event_accepts_a_causation_id() -> None:
    """An event may name the event that caused it."""
    arguments = build_chatter_ignored_arguments()

    arguments["causation_id"] = "event-0"

    event = ChatterIgnored(**arguments)

    assert event.causation_id == "event-0"


def test_message_received_accepts_a_message_from_the_same_chat() -> None:
    """A delivered message belongs to the chat the event belongs to."""
    arguments = build_message_received_arguments()

    event = MessageReceived(**arguments)

    assert event.message.chat_id == event.chat_id


def test_message_received_rejects_a_message_from_another_chat() -> None:
    """A message from a different chat cannot ride on this chat's event."""
    arguments = build_message_received_arguments()

    other_chat_message = build_chat_message("chat-2")

    arguments["message"] = other_chat_message

    with pytest.raises(ValidationError, match="chat"):
        MessageReceived(**arguments)


def test_burst_collected_accepts_distinct_message_ids() -> None:
    """A closed debounce window names the messages it collected, in order."""
    arguments = build_burst_collected_arguments()

    event = BurstCollected(**arguments)

    assert event.message_ids == ("message-1", "message-2")


def test_burst_collected_rejects_empty_message_ids() -> None:
    """A burst with no message is not a burst."""
    arguments = build_burst_collected_arguments()

    arguments["message_ids"] = ()

    with pytest.raises(ValidationError, match="message_ids"):
        BurstCollected(**arguments)


def test_burst_collected_rejects_duplicate_message_ids() -> None:
    """A burst counts each message once."""
    arguments = build_burst_collected_arguments()

    arguments["message_ids"] = ("message-1", "message-1")

    with pytest.raises(ValidationError, match="message_ids"):
        BurstCollected(**arguments)


def test_intake_decided_accepts_a_rule_decision_without_a_model_call() -> None:
    """A decision the rules settled records no model call."""
    arguments = build_intake_decided_arguments()

    event = IntakeDecided(**arguments)

    assert event.source == "rule"

    assert event.model_call_id is None


def test_intake_decided_accepts_a_model_decision_with_a_model_call() -> None:
    """A decision the classifier made names the call that can be replayed."""
    arguments = build_intake_decided_arguments()

    arguments["source"] = "model"

    arguments["model_call_id"] = "model-call-1"

    event = IntakeDecided(**arguments)

    assert event.source == "model"

    assert event.model_call_id == "model-call-1"


def test_intake_decided_accepts_a_fallback_that_names_the_call_that_failed() -> None:
    """A reply that could not be read still leaves a call worth keeping a handle on."""
    arguments = build_intake_decided_arguments()

    arguments["source"] = "fallback"

    arguments["model_call_id"] = "model-call-1"

    event = IntakeDecided(**arguments)

    assert event.source == "fallback"

    assert event.model_call_id == "model-call-1"


def test_intake_decided_accepts_a_fallback_that_names_no_call_at_all() -> None:
    """The other fallback path spends its retries without ever getting a reply to record.

    Both fallback shapes are legal, and the second is why the rule cannot simply require a call
    id: the runner falls back once its attempts are exhausted, and there is nothing to point at.
    A stricter rule would reject that event inside ``decide``, where the only trace is a dropped
    actor input.
    """
    arguments = build_intake_decided_arguments()

    arguments["source"] = "fallback"

    arguments["model_call_id"] = None

    event = IntakeDecided(**arguments)

    assert event.source == "fallback"

    assert event.model_call_id is None


def test_intake_decided_rejects_a_rule_decision_with_a_model_call() -> None:
    """A rule decision that names a model call is a contradiction."""
    arguments = build_intake_decided_arguments()

    arguments["source"] = "rule"

    arguments["model_call_id"] = "model-call-1"

    with pytest.raises(ValidationError, match="model_call_id"):
        IntakeDecided(**arguments)


def test_intake_decided_rejects_a_model_decision_without_a_model_call() -> None:
    """A model decision with no recorded call could never be replayed."""
    arguments = build_intake_decided_arguments()

    arguments["source"] = "model"

    arguments["model_call_id"] = None

    with pytest.raises(ValidationError, match="model_call_id"):
        IntakeDecided(**arguments)


@pytest.mark.parametrize("message_ids", BAD_INTAKE_MESSAGE_ID_CASES)
def test_intake_decided_rejects_empty_or_repeated_message_ids(
    message_ids: tuple[str, ...],
) -> None:
    """Intake turns one non-empty burst into one decision, and counts each message once."""
    arguments = build_intake_decided_arguments()

    arguments["message_ids"] = message_ids

    with pytest.raises(ValidationError, match="message_ids"):
        IntakeDecided(**arguments)


def test_request_created_accepts_a_queued_request_without_dependencies() -> None:
    """A new request with nothing to wait for starts QUEUED at revision one."""
    arguments = build_request_created_arguments()

    event = RequestCreated(**arguments)

    assert event.request.state == RequestState.QUEUED

    assert event.request.revision == 1

    assert event.request.posted_revision is None

    assert event.request.chat_id == event.chat_id


def test_request_created_accepts_a_waiting_request_with_dependencies() -> None:
    """A new request that depends on another starts WAITING."""
    arguments = build_request_created_arguments()

    waiting_request = build_request_with(
        {"state": RequestState.WAITING, "depends_on": frozenset(["request-9"])}
    )

    arguments["request"] = waiting_request

    event = RequestCreated(**arguments)

    assert event.request.state == RequestState.WAITING

    assert event.request.depends_on == frozenset(["request-9"])


def test_request_created_rejects_a_queued_request_with_dependencies() -> None:
    """A request that depends on another may not start QUEUED."""
    arguments = build_request_created_arguments()

    queued_request = build_request_with({"depends_on": frozenset(["request-9"])})

    arguments["request"] = queued_request

    with pytest.raises(ValidationError):
        RequestCreated(**arguments)


def test_request_created_rejects_a_waiting_request_without_dependencies() -> None:
    """A request with nothing to wait for may not start WAITING."""
    arguments = build_request_created_arguments()

    waiting_request = build_request_with({"state": RequestState.WAITING})

    arguments["request"] = waiting_request

    with pytest.raises(ValidationError):
        RequestCreated(**arguments)


def test_request_created_rejects_a_running_request() -> None:
    """A request cannot be created already running."""
    arguments = build_request_created_arguments()

    running_request = build_request_with({"state": RequestState.RUNNING})

    arguments["request"] = running_request

    with pytest.raises(ValidationError):
        RequestCreated(**arguments)


def test_request_created_rejects_a_request_at_revision_two() -> None:
    """A created request is at its first revision, never at an amended one."""
    arguments = build_request_created_arguments()

    amended_request = build_request_with({"revision": 2})

    arguments["request"] = amended_request

    with pytest.raises(ValidationError, match="revision"):
        RequestCreated(**arguments)


def test_request_created_rejects_a_posted_request() -> None:
    """A created request has not been posted, so it carries no posted revision."""
    arguments = build_request_created_arguments()

    posted_request = build_request_with({"state": RequestState.POSTED, "posted_revision": 1})

    arguments["request"] = posted_request

    with pytest.raises(ValidationError):
        RequestCreated(**arguments)


def test_request_created_rejects_a_request_from_another_chat() -> None:
    """A request from a different chat cannot ride on this chat's event."""
    arguments = build_request_created_arguments()

    other_chat_request = build_request_with({"chat_id": "chat-2"})

    arguments["request"] = other_chat_request

    with pytest.raises(ValidationError, match="chat"):
        RequestCreated(**arguments)


def test_amend_rejected_accepts_a_distinct_follow_up_request() -> None:
    """A rejected amend becomes a follow-up request, which is a different request."""
    arguments = build_amend_rejected_arguments()

    event = AmendRejected(**arguments)

    assert event.request_id == "request-1"

    assert event.follow_up_request_id == "request-2"


def test_amend_rejected_rejects_a_follow_up_equal_to_the_request() -> None:
    """The follow-up cannot be the request that was amended too late."""
    arguments = build_amend_rejected_arguments()

    arguments["follow_up_request_id"] = "request-1"

    with pytest.raises(ValidationError, match="follow_up_request_id"):
        AmendRejected(**arguments)


def test_amend_rejected_rejects_a_missing_follow_up_request() -> None:
    """An amend rejected on a posted request always produces a follow-up, so it is required."""
    arguments = build_amend_rejected_arguments()

    del arguments["follow_up_request_id"]

    with pytest.raises(ValidationError, match="Field required"):
        AmendRejected(**arguments)


@pytest.mark.parametrize(("model_class", "builder"), ATTEMPT_CASES)
def test_event_accepts_the_first_attempt(
    model_class: type[BaseModel], builder: ArgumentBuilder
) -> None:
    """Attempts are counted from one."""
    arguments = builder()

    arguments["attempt"] = 1

    built_event = build_event_from(model_class, arguments)

    payload = built_event.model_dump()

    assert payload["attempt"] == 1


@pytest.mark.parametrize(("model_class", "builder"), ATTEMPT_CASES)
def test_event_rejects_attempt_zero(model_class: type[BaseModel], builder: ArgumentBuilder) -> None:
    """There is no zeroth attempt."""
    arguments = builder()

    arguments["attempt"] = 0

    with pytest.raises(ValidationError, match="attempt"):
        model_class(**arguments)


def test_post_intended_accepts_a_full_part_with_a_request_and_a_revision() -> None:
    """A full answer names the request and the revision it answers."""
    arguments = build_post_intended_arguments()

    event = PostIntended(**arguments)

    assert event.part == "full"

    assert event.request_id == "request-1"

    assert event.revision == 1


def test_post_intended_accepts_an_ack_part_without_a_request_or_a_revision() -> None:
    """An acknowledgement can precede any request, so it names neither."""
    arguments = build_post_intended_arguments()

    arguments["part"] = "ack"

    arguments["request_id"] = None

    arguments["revision"] = None

    event = PostIntended(**arguments)

    assert event.request_id is None

    assert event.revision is None


def test_post_intended_accepts_a_reaction_payload() -> None:
    """The payload is a post or a reaction."""
    arguments = build_post_intended_arguments()

    reaction = build_reaction()

    arguments["payload"] = reaction

    event = PostIntended(**arguments)

    assert isinstance(event.payload, Reaction)

    assert event.payload.emoji == "eyes"


def test_post_intended_rejects_a_request_id_without_a_revision() -> None:
    """A post tied to a request is tied to one of its revisions, whatever part it carries."""
    arguments = build_post_intended_arguments()

    arguments["part"] = "status"

    arguments["revision"] = None

    with pytest.raises(ValidationError, match="revision"):
        PostIntended(**arguments)


def test_post_intended_rejects_a_revision_without_a_request_id() -> None:
    """A revision with no request to belong to is meaningless, whatever part it carries."""
    arguments = build_post_intended_arguments()

    arguments["part"] = "status"

    arguments["request_id"] = None

    with pytest.raises(ValidationError, match="revision"):
        PostIntended(**arguments)


def test_post_intended_rejects_a_full_part_without_a_request_or_a_revision() -> None:
    """A full answer that names no request could not be fenced against a stale revision."""
    arguments = build_post_intended_arguments()

    arguments["request_id"] = None

    arguments["revision"] = None

    with pytest.raises(ValidationError):
        PostIntended(**arguments)


def test_post_intended_rejects_a_full_part_naming_a_request_without_a_revision() -> None:
    """A full answer must carry the revision it was produced at, so the outbox can fence it."""
    arguments = build_post_intended_arguments()

    arguments["revision"] = None

    with pytest.raises(ValidationError, match="revision must be set when part is full"):
        PostIntended(**arguments)


def test_post_intended_rejects_a_payload_from_another_chat() -> None:
    """A payload addressed to another chat would be delivered to the wrong people."""
    arguments = build_post_intended_arguments()

    payload_arguments: dict[str, Any] = {
        "post_key": "request-1:1:full",
        "chat_id": "chat-OTHER",
        "text": "Answer.",
        "reply_to": None,
    }

    other_payload = OutgoingPost(**payload_arguments)

    arguments["payload"] = other_payload

    with pytest.raises(ValidationError, match=r"payload\.chat_id must equal chat_id"):
        PostIntended(**arguments)


def test_post_intended_rejects_a_payload_with_another_post_key() -> None:
    """Recovery re-sends on post_key, so the payload may not carry a different one."""
    arguments = build_post_intended_arguments()

    payload_arguments: dict[str, Any] = {
        "post_key": "some-other-key",
        "chat_id": "chat-1",
        "text": "Answer.",
        "reply_to": None,
    }

    other_payload = OutgoingPost(**payload_arguments)

    arguments["payload"] = other_payload

    with pytest.raises(ValidationError, match=r"payload\.post_key must equal post_key"):
        PostIntended(**arguments)


@pytest.mark.parametrize("part", POST_PART_VALUES)
def test_post_intended_accepts_every_part(part: str) -> None:
    """Each of the six parts is legal on a post that names its request and revision."""
    arguments = build_post_intended_arguments()

    arguments["part"] = part

    event = PostIntended(**arguments)

    assert event.part == part


@pytest.mark.parametrize("reason", FAILURE_REASON_VALUES)
def test_worker_failed_accepts_every_failure_reason(reason: str) -> None:
    """Each of the eight failure reasons is legal."""
    arguments = build_worker_failed_arguments()

    arguments["reason"] = reason

    event = WorkerFailed(**arguments)

    assert event.reason == reason


def test_request_created_rejects_a_request_that_already_has_a_worker() -> None:
    """A request is created before anything runs it, so it cannot arrive with a worker live.

    The rule is on the event rather than only in ``create``, so an event carrying a live worker
    is never a valid event: it cannot be appended to the store and then fail when it is folded.
    """
    arguments = build_request_created_arguments()

    busy_request = build_request_with({"active_workers": frozenset({"worker-1"})})

    arguments["request"] = busy_request

    with pytest.raises(ValidationError, match="active_workers"):
        RequestCreated(**arguments)


def test_a_request_tracks_the_workers_it_is_given() -> None:
    """A request carries the workers that are live on it, which is what the hedge rules read."""
    arguments = build_request_arguments()

    arguments["active_workers"] = frozenset({"worker-1", "worker-2"})

    request = Request(**arguments)

    assert request.active_workers == frozenset({"worker-1", "worker-2"})


def test_a_request_with_no_active_workers_field_tracks_none() -> None:
    """The field has a default, so the default itself is asserted rather than merely relied on."""
    arguments = build_request_arguments()

    del arguments["active_workers"]

    request = Request(**arguments)

    assert request.active_workers == frozenset()


@pytest.mark.parametrize("hedge", [False, True])
def test_worker_started_carries_the_hedge_flag(hedge: bool) -> None:
    """A start says whether it is the second worker of a hedged pair, which decides the rule."""
    arguments = build_worker_started_arguments()

    arguments["hedge"] = hedge

    event = WorkerStarted(**arguments)

    assert event.hedge is hedge


def test_worker_started_with_no_hedge_field_is_not_a_hedge() -> None:
    """``hedge`` has a default, and a default that no test names is a field nothing pins.

    Adding this field broke zero tests, because every builder in the suite absorbed the default
    silently. The default is the common case and stays, so it is asserted here instead.
    """
    arguments = build_worker_started_arguments()

    del arguments["hedge"]

    event = WorkerStarted(**arguments)

    assert event.hedge is False


def test_result_discarded_names_the_worker_whose_answer_was_thrown_away() -> None:
    """A hedge loser is identifiable, which is the whole reason the field was added.

    A hedged pair produces two answers for one revision and the outbox posts one of them. Before
    this field the other one was recorded as discarded with no way to say which worker it came
    from, so the log said a race had been lost without saying who lost it.
    """
    arguments = build_result_discarded_arguments()

    arguments["reason"] = "hedge_loser"

    arguments["worker_id"] = "worker-2"

    event = ResultDiscarded(**arguments)

    assert event.worker_id == "worker-2"

    assert event.reason == "hedge_loser"


def test_result_discarded_may_name_no_worker_at_all() -> None:
    """A discard the outbox cannot attribute says so rather than naming the wrong worker."""
    arguments = build_result_discarded_arguments()

    arguments["worker_id"] = None

    event = ResultDiscarded(**arguments)

    assert event.worker_id is None


def test_result_discarded_rejects_a_blank_worker_id() -> None:
    """The named worker runs through the same id validator as every other worker field."""
    arguments = build_result_discarded_arguments()

    arguments["worker_id"] = "   "

    with pytest.raises(ValidationError, match="WorkerId"):
        ResultDiscarded(**arguments)


def test_result_discarded_requires_the_worker_field_to_be_stated() -> None:
    """The field carries no default, so a caller that forgets it fails loudly.

    Part 1.4's recorded risk was the opposite case: ``hedge`` gained a default and every builder
    in the suite absorbed it in silence. An optional field with no default cannot do that.
    """
    arguments = build_result_discarded_arguments()

    del arguments["worker_id"]

    with pytest.raises(ValidationError, match="worker_id"):
        ResultDiscarded(**arguments)


def test_request_requeued_accepts_its_one_reason() -> None:
    """A requeue names why, from a closed set, so a second cause cannot hide inside the first."""
    arguments = build_request_requeued_arguments()

    event = RequestRequeued(**arguments)

    assert event.reason == "crash_recovery"

    assert event.request_id == "request-1"


def test_amend_rejected_accepts_its_one_reason() -> None:
    """A rejected amendment names why, and only one cause can be written at all.

    Part 1.6's set also held ``request_terminal``, and ``AmendRejected`` is legal in POSTED
    alone, so that member named a cause the rule table refuses: the vocabulary said a thing the
    rules denied. It is gone, and ``UNKNOWN_LITERAL_CASES`` pins that it is now rejected rather
    than merely unused, so a part that wants it back has to add the row that admits it too.
    """
    arguments = build_amend_rejected_arguments()

    event = AmendRejected(**arguments)

    assert event.reason == "already_posted"

    assert get_args(RejectionReason) == ("already_posted",)


def test_clarification_asked_rejects_a_window_that_runs_backwards() -> None:
    """A question that expired before it was asked was never answerable."""
    arguments = build_clarification_asked_arguments()

    arguments["expires_at"] = AT - ONE_MICROSECOND

    with pytest.raises(ValidationError, match="expires_at"):
        ClarificationAsked(**arguments)


def test_clarification_asked_rejects_a_window_that_closes_as_it_opens() -> None:
    """A question that expires the instant it is asked is never answerable either.

    Part 1.5 accepted the equal window and recorded the decision. This part reverses it, so the
    window is strictly positive at the event, at ``OpenQuestion`` and in the generator.
    """
    arguments = build_clarification_asked_arguments()

    arguments["expires_at"] = AT

    with pytest.raises(ValidationError, match="expires_at"):
        ClarificationAsked(**arguments)


def test_clarification_asked_accepts_the_narrowest_window_there_is() -> None:
    """One microsecond is a window, so the rule is strictly greater rather than much greater."""
    arguments = build_clarification_asked_arguments()

    arguments["expires_at"] = AT + ONE_MICROSECOND

    event = ClarificationAsked(**arguments)

    assert event.expires_at == AT + ONE_MICROSECOND


def test_worker_failed_carries_the_retry_decision() -> None:
    """A failure says whether the scheduler will try again."""
    arguments = build_worker_failed_arguments()

    arguments["will_retry"] = False

    event = WorkerFailed(**arguments)

    assert event.will_retry is False


def test_clarification_asked_accepts_distinct_message_ids() -> None:
    """A clarifying question names the messages that prompted it."""
    arguments = build_clarification_asked_arguments()

    event = ClarificationAsked(**arguments)

    assert event.message_ids == ("message-1", "message-2")

    assert event.expires_at == EXPIRES_AT


def test_clarification_asked_accepts_no_request() -> None:
    """A clarifying question may belong to no request yet."""
    arguments = build_clarification_asked_arguments()

    arguments["request_id"] = None

    event = ClarificationAsked(**arguments)

    assert event.request_id is None


def test_clarification_asked_rejects_empty_message_ids() -> None:
    """A clarifying question with no prompting message could not be attributed."""
    arguments = build_clarification_asked_arguments()

    arguments["message_ids"] = ()

    with pytest.raises(ValidationError, match="message_ids"):
        ClarificationAsked(**arguments)


def test_clarification_asked_rejects_duplicate_message_ids() -> None:
    """A clarifying question counts each prompting message once."""
    arguments = build_clarification_asked_arguments()

    arguments["message_ids"] = ("message-1", "message-1")

    with pytest.raises(ValidationError, match="message_ids"):
        ClarificationAsked(**arguments)


@pytest.mark.parametrize(
    ("model_class", "builder", "field_name", "limit", "over_limit"), BOUNDED_STRING_CASES
)
def test_event_string_field_accepts_its_limit_and_rejects_one_more(
    model_class: type[BaseModel],
    builder: ArgumentBuilder,
    field_name: str,
    limit: int,
    over_limit: int,
) -> None:
    """Each bounded string keeps a value at its limit and refuses one character more."""
    arguments = builder()

    at_limit_text = "a" * limit

    arguments[field_name] = at_limit_text

    built_event = build_event_from(model_class, arguments)

    payload = built_event.model_dump()

    kept_value = payload[field_name]

    assert len(kept_value) == limit

    over_limit_text = "a" * over_limit

    arguments[field_name] = over_limit_text

    with pytest.raises(ValidationError, match=field_name):
        model_class(**arguments)


@pytest.mark.parametrize(("model_class", "builder", "field_name"), EMPTY_STRING_CASES)
def test_event_string_field_rejects_an_empty_value(
    model_class: type[BaseModel], builder: ArgumentBuilder, field_name: str
) -> None:
    """None of the bounded strings may be empty."""
    arguments = builder()

    arguments[field_name] = ""

    with pytest.raises(ValidationError, match=field_name):
        model_class(**arguments)


@pytest.mark.parametrize(
    ("model_class", "builder", "field_name", "bad_value"), UNKNOWN_LITERAL_CASES
)
def test_event_rejects_an_unknown_literal_value(
    model_class: type[BaseModel], builder: ArgumentBuilder, field_name: str, bad_value: str
) -> None:
    """Each enumerated field refuses a value outside its own list."""
    arguments = builder()

    arguments[field_name] = bad_value

    with pytest.raises(ValidationError, match=field_name):
        model_class(**arguments)


def test_post_intended_defaults_to_one_unsplit_chunk() -> None:
    """Almost every post is one message, so the unsplit case needs no caller to say so."""
    arguments = build_post_intended_arguments()

    event = PostIntended(**arguments)

    assert event.chunk_index == FIRST_CHUNK_INDEX

    assert event.chunk_count == MIN_CHUNK_COUNT


def test_post_intended_accepts_a_later_chunk_of_a_full_answer() -> None:
    """A long answer posts as several events at one revision, numbered within their own batch."""
    arguments = build_post_intended_arguments()

    arguments["chunk_index"] = 2

    arguments["chunk_count"] = 3

    event = PostIntended(**arguments)

    assert event.chunk_index == 2

    assert event.chunk_count == 3


def test_post_intended_rejects_a_chunk_index_at_its_own_count() -> None:
    """Index three of three describes a batch that cannot exist, and these fields are its record."""
    arguments = build_post_intended_arguments()

    arguments["chunk_index"] = 3

    arguments["chunk_count"] = 3

    with pytest.raises(ValidationError, match="chunk_index must be below chunk_count"):
        PostIntended(**arguments)


def test_post_intended_rejects_a_negative_chunk_index() -> None:
    """Chunks are counted from zero, so there is nothing before the first."""
    arguments = build_post_intended_arguments()

    arguments["chunk_index"] = -1

    with pytest.raises(ValidationError):
        PostIntended(**arguments)


def test_post_intended_rejects_a_chunk_count_below_one() -> None:
    """A post is at least one chunk, because it is at least one message."""
    arguments = build_post_intended_arguments()

    arguments["chunk_count"] = 0

    with pytest.raises(ValidationError):
        PostIntended(**arguments)


def test_post_intended_refuses_to_split_a_part_that_is_not_a_full_answer() -> None:
    """An ack is a reaction and a status line is one message: splitting either posts it twice."""
    arguments = build_post_intended_arguments()

    arguments["part"] = "status"

    arguments["chunk_index"] = 1

    arguments["chunk_count"] = 2

    with pytest.raises(ValidationError, match="only a full answer may be split"):
        PostIntended(**arguments)
