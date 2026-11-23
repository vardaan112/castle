"""Independent tests for the ChatState fold.

Every expectation here was written from the part 1.5 requirement and ``SPEC.md`` section 5 before
any implementation of ``chat_state.py`` was read, so a disagreement between this file and that
module is a real disagreement about the spec rather than a restatement of whatever the code does.
Nothing here imports a constant from ``chat_state``: limits are asserted as literals and the rules
are written out again as tables this file owns.

Three readings of an under-specified rule are pinned on purpose, each named in the test that pins
it: a telemetry event for a request the chat never created bumps the version and nothing else; an
``OpenQuestion`` whose window runs backwards is refused rather than stored; and ``apply`` enforces
the rules the requirement lists and no others, so a request may be created from a message this
chat has never seen.
"""

import copy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import DataObject
from pydantic import ValidationError

from chatagent.domain.chat_state import ChatState, OpenQuestion, empty, fold
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.errors import DomainError, IllegalTransition, StateError
from chatagent.domain.events import (
    BurstCollected,
    ChatterIgnored,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    Event,
    IntakeDecided,
    MessageReceived,
    PostConfirmed,
    PostIntended,
    RequestAmended,
    RequestCancelled,
    RequestCreated,
    RequestUnblocked,
    ResultDiscarded,
    ResultReady,
    ToolCalled,
    WorkerFailed,
    WorkerStarted,
)
from chatagent.domain.ids import (
    FIRST_SEQ,
    MessageId,
    PostKey,
    RequestId,
    make_chat_id,
    make_message_id,
    make_post_key,
    make_request_id,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.messages import ChatMessage, OutgoingPost, Reaction
from chatagent.domain.requests import Request, RequestSpec, RequestState
from chatagent.domain.state_machine import TELEMETRY_EVENTS
from tests.histories import (
    BUSY_CHAT_HISTORIES,
    CHAT_HISTORIES,
    CHAT_REQUEST_STEP_WEIGHTS,
    CHAT_STEP_TOKENS,
    CHAT_STEP_WEIGHTS,
    LEGAL_HISTORIES,
    POSTING_HISTORIES,
    ChatHistory,
    ChatWalk,
    HistoryContext,
    IngestedMessage,
    LegalHistory,
    RequestWalk,
    WalkState,
    chat_level_step_tokens,
    chat_request_step_tokens,
    draw_chat_step,
    draw_chat_token_step,
    empty_chat_walk,
    legal_step_tokens,
)

CHAT_ID = "chat-1"

OTHER_CHAT_ID = "chat-2"

SENDER_ID = "alice"

OTHER_SENDER_ID = "bob"

WORKER_ID = "worker-1"

FIRST_MESSAGE_ID = "m-0"

FIRST_REQUEST_ID = "r-1"

BASE_TIME = datetime(2026, 2, 1, tzinfo=UTC)

STEP = timedelta(seconds=1)

CLARIFICATION_WINDOW = timedelta(minutes=5)

WALK_PIN_STEPS = 10

ANY_CHAT_HISTORIES = st.one_of(CHAT_HISTORIES, BUSY_CHAT_HISTORIES)

ALL_REQUEST_STATES: list[RequestState] = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
    RequestState.POSTED,
    RequestState.CANCELLED,
    RequestState.FAILED,
]

EXPECTED_CHAT_STEP_TOKENS: list[str] = [
    "ingest_message",
    "collect_burst",
    "decide_intake",
    "ignore_chatter",
    "create_request",
    "advance_request",
    "confirm_post",
    "ask_clarification",
    "answer_clarification",
    "expire_clarification",
]

EXPECTED_REQUEST_STEP_TOKENS: list[str] = [
    "tool_called",
    "result_discarded",
    "post_partial",
    "stale_result_ready",
    "late_result_ready",
    "late_worker_failed",
    "late_worker_steered",
    "amend_rejected",
    "unblock",
    "worker_started",
    "worker_steered",
    "result_ready",
    "worker_failed_retry",
    "worker_failed_final",
    "request_failed",
    "amend_in_place",
    "amend_steer",
    "amend_restart",
    "cancel",
    "post_full",
    "stale_worker_failed_retry",
    "stale_worker_failed_final",
]

EMPTY_CHAT = "empty_chat"

ONE_SPARE_MESSAGE = "one_spare_message"

ONE_REQUEST_NO_SPARE = "one_request_no_spare_message"

ONE_PENDING_POST = "one_pending_post"

ONE_OPEN_QUESTION = "one_open_question"

CHAT_SITUATION_TOKENS: dict[str, list[str]] = {
    EMPTY_CHAT: [
        "ingest_message",
    ],
    ONE_SPARE_MESSAGE: [
        "ingest_message",
        "collect_burst",
        "decide_intake",
        "ignore_chatter",
        "create_request",
        "ask_clarification",
    ],
    ONE_REQUEST_NO_SPARE: [
        "ingest_message",
        "collect_burst",
        "decide_intake",
        "ignore_chatter",
        "advance_request",
        "ask_clarification",
    ],
    ONE_PENDING_POST: [
        "ingest_message",
        "collect_burst",
        "decide_intake",
        "ignore_chatter",
        "advance_request",
        "confirm_post",
        "ask_clarification",
    ],
    ONE_OPEN_QUESTION: [
        "ingest_message",
        "collect_burst",
        "decide_intake",
        "ignore_chatter",
        "create_request",
        "answer_clarification",
        "expire_clarification",
    ],
}

CHAT_SITUATION_NAMES: list[str] = [
    EMPTY_CHAT,
    ONE_SPARE_MESSAGE,
    ONE_REQUEST_NO_SPARE,
    ONE_PENDING_POST,
    ONE_OPEN_QUESTION,
]


def test_the_state_list_in_this_file_is_every_state_the_enum_defines() -> None:
    """The seven states this file parametrizes over are the enum's own membership."""
    declared_states = list(RequestState)

    assert declared_states == ALL_REQUEST_STATES

    assert len(ALL_REQUEST_STATES) == 7


def test_the_situation_name_list_covers_every_situation_the_table_defines() -> None:
    """Every situation this file names is one the table can build, and none is missing."""
    table_names = list(CHAT_SITUATION_TOKENS)

    sorted_table = sorted(table_names)

    sorted_named = sorted(CHAT_SITUATION_NAMES)

    assert sorted_named == sorted_table


def test_the_version_only_names_hold_every_telemetry_type_the_machine_exports() -> None:
    """The version-only list is pinned to TELEMETRY_EVENTS, which it would otherwise only copy."""
    telemetry_names = sorted(TELEMETRY_EVENTS)

    version_only_names = sorted(VERSION_ONLY_BUILDER_NAMES)

    for one_name in telemetry_names:
        assert one_name in version_only_names

    assert telemetry_names == ["ResultDiscarded", "ToolCalled"]


def step_time(index: int) -> datetime:
    """Return the timestamp this file stamps the event at one step with."""
    moment = BASE_TIME + STEP * index

    return moment


def build_base(index: int, chat_id: str = CHAT_ID) -> dict[str, Any]:
    """Return the four fields every event in this file carries."""
    previous_index = index - 1

    causation_id: str | None = None

    if previous_index > 0:
        causation_id = f"ev-{previous_index}"

    arguments: dict[str, Any] = {
        "event_id": f"ev-{index}",
        "chat_id": chat_id,
        "at": step_time(index),
        "causation_id": causation_id,
    }

    return arguments


def build_message(
    message_id: str, seq: int, sender: str = SENDER_ID, chat_id: str = CHAT_ID
) -> ChatMessage:
    """Return one arriving message at the seq given."""
    arguments: dict[str, Any] = {
        "message_id": message_id,
        "chat_id": chat_id,
        "sender": sender,
        "text": "what is the price of NVDA",
        "reply_to": None,
        "received_at": step_time(seq),
        "seq": seq,
    }

    message = ChatMessage(**arguments)

    return message


def build_message_received(
    index: int, message: ChatMessage, chat_id: str = CHAT_ID
) -> MessageReceived:
    """Return the event that delivers one message."""
    arguments = build_base(index, chat_id)

    arguments["type"] = "MessageReceived"

    arguments["message"] = message

    event = MessageReceived(**arguments)

    return event


def build_spec() -> RequestSpec:
    """Return the one request spec this file asks for."""
    arguments: dict[str, Any] = {
        "question": "what is the price of NVDA",
        "tickers": ("NVDA",),
        "as_of": BASE_TIME,
        "cost_class": "quick",
    }

    spec = RequestSpec(**arguments)

    return spec


def build_request(
    request_id: str,
    seq: int,
    state: RequestState = RequestState.QUEUED,
    revision: int = 1,
    depends_on: frozenset[str] = frozenset(),
    posted_revision: int | None = None,
    chat_id: str = CHAT_ID,
    origin_message_id: str = FIRST_MESSAGE_ID,
) -> Request:
    """Return one request in the state given."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "chat_id": chat_id,
        "requester": SENDER_ID,
        "origin_message_id": origin_message_id,
        "seq": seq,
        "revision": revision,
        "spec": build_spec(),
        "state": state,
        "depends_on": depends_on,
        "replaces": None,
        "posted_revision": posted_revision,
    }

    request = Request(**arguments)

    return request


def build_request_created(index: int, request: Request, chat_id: str = CHAT_ID) -> RequestCreated:
    """Return the event that brings one request into being."""
    arguments = build_base(index, chat_id)

    arguments["type"] = "RequestCreated"

    arguments["request"] = request

    event = RequestCreated(**arguments)

    return event


def build_worker_started(
    index: int, request_id: str, revision: int = 1, attempt: int = 1
) -> WorkerStarted:
    """Return the event that gives one request a worker."""
    arguments = build_base(index)

    arguments["type"] = "WorkerStarted"

    arguments["request_id"] = request_id

    arguments["revision"] = revision

    arguments["attempt"] = attempt

    arguments["worker_id"] = WORKER_ID

    event = WorkerStarted(**arguments)

    return event


def build_worker_failed(
    index: int,
    request_id: str,
    revision: int = 1,
    attempt: int = 1,
    will_retry: bool = True,
) -> WorkerFailed:
    """Return the event that ends one attempt at one request."""
    arguments = build_base(index)

    arguments["type"] = "WorkerFailed"

    arguments["request_id"] = request_id

    arguments["revision"] = revision

    arguments["attempt"] = attempt

    arguments["worker_id"] = WORKER_ID

    arguments["reason"] = "timeout"

    arguments["will_retry"] = will_retry

    event = WorkerFailed(**arguments)

    return event


def build_result_ready(index: int, request_id: str, revision: int = 1) -> ResultReady:
    """Return the event that carries one request's answer."""
    arguments = build_base(index)

    arguments["type"] = "ResultReady"

    arguments["request_id"] = request_id

    arguments["revision"] = revision

    arguments["worker_id"] = WORKER_ID

    arguments["attempt"] = 1

    arguments["answer"] = "NVDA trades at 100"

    arguments["model_call_id"] = None

    event = ResultReady(**arguments)

    return event


def build_request_unblocked(index: int, request_id: str) -> RequestUnblocked:
    """Return the event that releases one waiting request."""
    arguments = build_base(index)

    arguments["type"] = "RequestUnblocked"

    arguments["request_id"] = request_id

    event = RequestUnblocked(**arguments)

    return event


def build_request_cancelled(index: int, request_id: str) -> RequestCancelled:
    """Return the event that cancels one request."""
    arguments = build_base(index)

    arguments["type"] = "RequestCancelled"

    arguments["request_id"] = request_id

    arguments["cancel_message_id"] = None

    event = RequestCancelled(**arguments)

    return event


def build_post_intended(
    index: int,
    post_key: str,
    part: str = "ack",
    request_id: str | None = None,
    revision: int | None = None,
    chat_id: str = CHAT_ID,
) -> PostIntended:
    """Return the event that writes one post down before it is sent."""
    payload_arguments: dict[str, Any] = {
        "post_key": post_key,
        "chat_id": chat_id,
        "text": "working on it",
        "reply_to": None,
    }

    payload = OutgoingPost(**payload_arguments)

    arguments = build_base(index, chat_id)

    arguments["type"] = "PostIntended"

    arguments["post_key"] = post_key

    arguments["request_id"] = request_id

    arguments["revision"] = revision

    arguments["part"] = part

    arguments["payload"] = payload

    event = PostIntended(**arguments)

    return event


def build_reaction_intended(
    index: int, post_key: str, reacted_to: str, chat_id: str = CHAT_ID
) -> PostIntended:
    """Return the event that writes down an ack, whose payload is a reaction rather than a post."""
    payload_arguments: dict[str, Any] = {
        "post_key": post_key,
        "chat_id": chat_id,
        "message_id": reacted_to,
        "emoji": "eyes",
    }

    payload = Reaction(**payload_arguments)

    arguments = build_base(index, chat_id)

    arguments["type"] = "PostIntended"

    arguments["post_key"] = post_key

    arguments["request_id"] = None

    arguments["revision"] = None

    arguments["part"] = "ack"

    arguments["payload"] = payload

    event = PostIntended(**arguments)

    return event


def build_post_confirmed(
    index: int, post_key: str, platform_message_id: str, chat_id: str = CHAT_ID
) -> PostConfirmed:
    """Return the event that closes one outbox entry."""
    arguments = build_base(index, chat_id)

    arguments["type"] = "PostConfirmed"

    arguments["post_key"] = post_key

    arguments["platform_message_id"] = platform_message_id

    event = PostConfirmed(**arguments)

    return event


def build_clarification_asked(
    index: int,
    user_id: str = SENDER_ID,
    message_ids: tuple[str, ...] = (FIRST_MESSAGE_ID,),
    request_id: str | None = None,
    window: timedelta = CLARIFICATION_WINDOW,
) -> ClarificationAsked:
    """Return the event that puts one clarifying question to one user."""
    arguments = build_base(index)

    arguments["type"] = "ClarificationAsked"

    arguments["user_id"] = user_id

    arguments["request_id"] = request_id

    arguments["message_ids"] = message_ids

    arguments["question"] = "which five years did you mean"

    arguments["expires_at"] = step_time(index) + window

    event = ClarificationAsked(**arguments)

    return event


def build_clarification_answered(
    index: int, user_id: str = SENDER_ID, answer_message_id: str = FIRST_MESSAGE_ID
) -> ClarificationAnswered:
    """Return the event that answers one clarifying question."""
    arguments = build_base(index)

    arguments["type"] = "ClarificationAnswered"

    arguments["user_id"] = user_id

    arguments["answer_message_id"] = answer_message_id

    event = ClarificationAnswered(**arguments)

    return event


def build_clarification_expired(index: int, user_id: str = SENDER_ID) -> ClarificationExpired:
    """Return the event that times one clarifying question out."""
    arguments = build_base(index)

    arguments["type"] = "ClarificationExpired"

    arguments["user_id"] = user_id

    event = ClarificationExpired(**arguments)

    return event


def build_burst_collected(index: int, user_id: str = SENDER_ID) -> BurstCollected:
    """Return the event that closes one debounce window."""
    arguments = build_base(index)

    arguments["type"] = "BurstCollected"

    arguments["user_id"] = user_id

    arguments["message_ids"] = (FIRST_MESSAGE_ID,)

    event = BurstCollected(**arguments)

    return event


def build_intake_decided(index: int) -> IntakeDecided:
    """Return the event that records what intake concluded."""
    decision_arguments: dict[str, Any] = {
        "kind": "new",
        "target_request_id": None,
        "standalone_question": "what is the price of NVDA",
        "tickers": ("NVDA",),
        "depends_on": frozenset(),
        "cost_class": "quick",
        "confidence": "high",
    }

    decision = IntakeDecision(**decision_arguments)

    arguments = build_base(index)

    arguments["type"] = "IntakeDecided"

    arguments["message_ids"] = (FIRST_MESSAGE_ID,)

    arguments["decision"] = decision

    arguments["source"] = "rule"

    arguments["model_call_id"] = None

    event = IntakeDecided(**arguments)

    return event


def build_chatter_ignored(index: int) -> ChatterIgnored:
    """Return the event that records the bot staying quiet."""
    arguments = build_base(index)

    arguments["type"] = "ChatterIgnored"

    arguments["message_id"] = FIRST_MESSAGE_ID

    event = ChatterIgnored(**arguments)

    return event


def build_tool_called(index: int, request_id: str = FIRST_REQUEST_ID) -> ToolCalled:
    """Return the event that records one tool call."""
    arguments = build_base(index)

    arguments["type"] = "ToolCalled"

    arguments["request_id"] = request_id

    arguments["worker_id"] = WORKER_ID

    arguments["tool"] = "price"

    arguments["args_hash"] = "abc123"

    arguments["cache_hit"] = False

    event = ToolCalled(**arguments)

    return event


def build_result_discarded(
    index: int, request_id: str = FIRST_REQUEST_ID, revision: int = 1
) -> ResultDiscarded:
    """Return the event that records a fenced result."""
    arguments = build_base(index)

    arguments["type"] = "ResultDiscarded"

    arguments["request_id"] = request_id

    arguments["revision"] = revision

    arguments["reason"] = "stale_revision"

    event = ResultDiscarded(**arguments)

    return event


def build_request_amended(
    index: int,
    request_id: str,
    new_revision: int,
    mode: str = "steer",
) -> RequestAmended:
    """Return the event that moves one request to a new revision."""
    arguments = build_base(index)

    arguments["type"] = "RequestAmended"

    arguments["request_id"] = request_id

    arguments["new_revision"] = new_revision

    arguments["new_spec"] = build_spec()

    arguments["amend_message_id"] = FIRST_MESSAGE_ID

    arguments["mode"] = mode

    event = RequestAmended(**arguments)

    return event


def folded(events: list[Event]) -> ChatState:
    """Return the state this file's chat is in after the given events."""
    chat_id = make_chat_id(CHAT_ID)

    state = fold(chat_id, events)

    return state


def ingest_and_create() -> list[Event]:
    """Return the two events that put one QUEUED request in this file's chat."""
    message = build_message(FIRST_MESSAGE_ID, 0)

    received = build_message_received(1, message)

    request = build_request(FIRST_REQUEST_ID, 0)

    created = build_request_created(2, request)

    events: list[Event] = [received, created]

    return events


def driven_to_ready() -> list[Event]:
    """Return the events that leave one request holding an answer."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_result_ready(4, FIRST_REQUEST_ID))

    return events


def driven_to_posted() -> list[Event]:
    """Return the events that leave one request posted, with its post pending."""
    events = driven_to_ready()

    events.append(build_post_intended(5, "p-full", "full", FIRST_REQUEST_ID, 1))

    return events


def build_situation_walk(name: str) -> ChatWalk:
    """Return the chat walk one named situation of the token table describes."""
    chat_id = make_chat_id(CHAT_ID)

    walk = empty_chat_walk(chat_id)

    if name == EMPTY_CHAT:
        return walk

    ingested = IngestedMessage(
        message_id=make_message_id(FIRST_MESSAGE_ID),
        sender=make_user_id(SENDER_ID),
        seq=0,
    )

    walk = replace(walk, next_seq=1, messages=(ingested,))

    if name == ONE_SPARE_MESSAGE:
        return walk

    if name == ONE_OPEN_QUESTION:
        asked_walk = replace(walk, open_question_users=(make_user_id(SENDER_ID),))

        return asked_walk

    context = HistoryContext(
        chat_id=chat_id,
        request_id=make_request_id(FIRST_REQUEST_ID),
        requester=make_user_id(SENDER_ID),
        origin_message_id=make_message_id(FIRST_MESSAGE_ID),
        worker_id=make_worker_id(WORKER_ID),
    )

    request_walk = WalkState(state=RequestState.QUEUED, revision=1, posted_revision=None)

    created = RequestWalk(context=context, walk=request_walk, seq=0)

    walk = replace(
        walk,
        requests=(created,),
        origin_message_ids=(make_message_id(FIRST_MESSAGE_ID),),
    )

    if name == ONE_REQUEST_NO_SPARE:
        return walk

    pending_walk = replace(walk, pending_post_keys=(make_post_key("p-1"),))

    return pending_walk


def test_an_empty_chat_holds_nothing_at_version_zero() -> None:
    """A chat with no events is at version zero, at the first seq, holding nothing."""
    state = empty(make_chat_id(CHAT_ID))

    assert state.chat_id == CHAT_ID

    assert state.version == 0

    assert state.next_seq == FIRST_SEQ

    assert state.next_seq == 0

    assert state.messages == {}

    assert state.requests == {}

    assert state.request_order == ()

    assert state.attempts == {}

    assert state.open_questions == {}

    assert state.pending_posts == {}

    assert state.confirmed_posts == {}

    assert state.bot_messages == {}


def test_folding_no_events_gives_the_empty_chat() -> None:
    """A fold over nothing is the empty chat itself."""
    chat_id = make_chat_id(CHAT_ID)

    state = fold(chat_id, [])

    assert state == empty(chat_id)


def test_fold_counts_every_event_it_applied_in_the_version() -> None:
    """The version is the number of events applied, whatever those events were."""
    events = driven_to_posted()

    state = folded(events)

    assert state.version == 5

    assert state.version == len(events)


def test_an_event_of_this_chat_is_applied() -> None:
    """An event whose chat_id matches is applied and raises the version."""
    message = build_message(FIRST_MESSAGE_ID, 0)

    event = build_message_received(1, message)

    state = empty(make_chat_id(CHAT_ID))

    next_state = state.apply(event)

    assert next_state.version == 1


def test_an_event_of_another_chat_is_a_state_error() -> None:
    """An event addressed to another chat is refused rather than folded in."""
    message = build_message(FIRST_MESSAGE_ID, 0, chat_id=OTHER_CHAT_ID)

    event = build_message_received(1, message, chat_id=OTHER_CHAT_ID)

    state = empty(make_chat_id(CHAT_ID))

    with pytest.raises(StateError):
        state.apply(event)


def test_a_chat_level_event_of_another_chat_is_also_a_state_error() -> None:
    """The chat check is about the event, not about one kind of event."""
    event = build_post_confirmed(1, "p-1", "bot-1", chat_id=OTHER_CHAT_ID)

    state = empty(make_chat_id(CHAT_ID))

    with pytest.raises(StateError):
        state.apply(event)


def test_a_message_at_the_expected_seq_is_recorded_and_advances_next_seq() -> None:
    """The first message is filed under its id and the chat expects the next seq."""
    message = build_message(FIRST_MESSAGE_ID, 0)

    event = build_message_received(1, message)

    state = empty(make_chat_id(CHAT_ID))

    next_state = state.apply(event)

    assert next_state.next_seq == 1

    assert next_state.messages[make_message_id(FIRST_MESSAGE_ID)] == message

    assert len(next_state.messages) == 1


def test_a_second_message_advances_next_seq_again() -> None:
    """Two messages leave the chat expecting the third seq."""
    first = build_message_received(1, build_message(FIRST_MESSAGE_ID, 0))

    second = build_message_received(2, build_message("m-1", 1, sender=OTHER_SENDER_ID))

    state = folded([first, second])

    assert state.next_seq == 2

    assert len(state.messages) == 2


def test_a_message_that_skips_a_seq_is_a_state_error() -> None:
    """A gap between the ingest stamp and the fold is a bug, not a race."""
    event = build_message_received(1, build_message(FIRST_MESSAGE_ID, 1))

    state = empty(make_chat_id(CHAT_ID))

    with pytest.raises(StateError):
        state.apply(event)


def test_a_message_that_repeats_an_earlier_seq_is_a_state_error() -> None:
    """A second message may not re-use a seq the chat has already filled."""
    first = build_message_received(1, build_message(FIRST_MESSAGE_ID, 0))

    state = folded([first])

    repeated = build_message_received(2, build_message("m-1", 0))

    with pytest.raises(StateError):
        state.apply(repeated)


def test_a_duplicate_message_id_at_the_right_seq_is_a_state_error() -> None:
    """A message id the chat already holds is refused although its seq is the next one."""
    first = build_message_received(1, build_message(FIRST_MESSAGE_ID, 0))

    state = folded([first])

    duplicate = build_message_received(2, build_message(FIRST_MESSAGE_ID, 1))

    with pytest.raises(StateError):
        state.apply(duplicate)


def test_a_created_request_is_recorded_and_appended_to_the_arrival_order() -> None:
    """A created request is filed under its id and takes its place in the arrival order."""
    state = folded(ingest_and_create())

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.request_order == (request_id,)

    assert state.requests[request_id].state == RequestState.QUEUED

    assert state.requests[request_id].seq == 0


def test_two_created_requests_keep_their_arrival_order() -> None:
    """The arrival order follows the seq of the messages the requests came from."""
    events = ingest_and_create()

    events.append(build_message_received(3, build_message("m-1", 1)))

    events.append(build_request_created(4, build_request("r-2", 1, origin_message_id="m-1")))

    state = folded(events)

    assert state.request_order == (make_request_id(FIRST_REQUEST_ID), make_request_id("r-2"))


def test_a_duplicate_request_id_is_a_state_error() -> None:
    """A request id the chat already holds may not be created again."""
    state = folded(ingest_and_create())

    repeated = build_request_created(3, build_request(FIRST_REQUEST_ID, 0))

    with pytest.raises(StateError):
        state.apply(repeated)


def test_a_request_may_be_created_from_a_message_the_chat_has_not_seen() -> None:
    """The fold enforces the rules the requirement lists and no others.

    Nothing in part 1.5 ties a request's origin message or seq to the message index, so a
    RequestCreated that arrives without its message is accepted. The chat-level generator keeps
    them consistent because a real actor does; the fold does not police it.
    """
    created = build_request_created(1, build_request(FIRST_REQUEST_ID, 0))

    state = folded([created])

    assert state.requests[make_request_id(FIRST_REQUEST_ID)].seq == 0

    assert state.messages == {}


def test_a_request_event_moves_the_request_through_the_state_machine() -> None:
    """A request event is applied by the state machine and the result is filed back."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    state = folded(events)

    assert state.requests[make_request_id(FIRST_REQUEST_ID)].state == RequestState.RUNNING


def test_a_request_event_naming_an_unknown_request_is_a_state_error() -> None:
    """A request event for a request this chat never created is refused."""
    state = folded(ingest_and_create())

    event = build_worker_started(3, "r-999")

    with pytest.raises(StateError):
        state.apply(event)


def test_a_request_event_no_rule_allows_raises_illegal_transition_not_state_error() -> None:
    """An illegal move keeps raising IllegalTransition once the fold has found the request."""
    state = folded(ingest_and_create())

    event = build_request_unblocked(3, FIRST_REQUEST_ID)

    with pytest.raises(IllegalTransition) as raised:
        state.apply(event)

    assert not isinstance(raised.value, StateError)


def test_a_first_worker_start_counts_as_attempt_one() -> None:
    """An absent attempt count stands for zero, so the first attempt is attempt one."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    state = folded(events)

    assert state.attempts[make_request_id(FIRST_REQUEST_ID)] == 1


def test_a_retry_raises_the_attempt_count_to_two() -> None:
    """A second worker start on the same request counts a second attempt."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_worker_failed(4, FIRST_REQUEST_ID, will_retry=True))

    events.append(build_worker_started(5, FIRST_REQUEST_ID, attempt=2))

    state = folded(events)

    assert state.attempts[make_request_id(FIRST_REQUEST_ID)] == 2

    assert state.requests[make_request_id(FIRST_REQUEST_ID)].state == RequestState.RUNNING


def test_a_request_event_that_is_not_a_worker_start_leaves_the_attempts_alone() -> None:
    """Only a worker starting counts an attempt."""
    events = ingest_and_create()

    events.append(build_request_cancelled(3, FIRST_REQUEST_ID))

    state = folded(events)

    assert state.attempts == {}


def test_an_intended_post_is_recorded_as_pending() -> None:
    """An intended post is written down under its key before it is sent."""
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    state = folded(events)

    post_key = make_post_key("p-ack")

    assert state.pending_posts[post_key].post_key == post_key

    assert state.confirmed_posts == {}


def test_an_intended_full_answer_posts_the_request_it_names() -> None:
    """A full answer goes through the state machine as well as into the pending posts."""
    state = folded(driven_to_posted())

    request = state.requests[make_request_id(FIRST_REQUEST_ID)]

    assert request.state == RequestState.POSTED

    assert request.posted_revision == 1

    assert make_post_key("p-full") in state.pending_posts


def test_an_intended_post_reusing_a_pending_key_is_a_state_error() -> None:
    """A post key that is already pending may not be used again."""
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    state = folded(events)

    repeated = build_post_intended(4, "p-ack", "status")

    with pytest.raises(StateError):
        state.apply(repeated)


def test_an_intended_post_reusing_a_confirmed_key_is_a_state_error() -> None:
    """A post key that has already been confirmed may not be used again either."""
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    events.append(build_post_confirmed(4, "p-ack", "bot-1"))

    state = folded(events)

    repeated = build_post_intended(5, "p-ack", "status")

    with pytest.raises(StateError):
        state.apply(repeated)


def test_an_intended_post_naming_an_unknown_request_is_a_state_error() -> None:
    """A post that names a request this chat never created is refused."""
    state = folded(ingest_and_create())

    event = build_post_intended(3, "p-ack", "ack", "r-999", 1)

    with pytest.raises(StateError):
        state.apply(event)


def test_an_intended_post_naming_no_request_leaves_every_request_alone() -> None:
    """A post without a request_id is recorded and touches nothing else."""
    events = ingest_and_create()

    before = folded(events)

    events.append(build_post_intended(3, "p-ack"))

    after = folded(events)

    assert after.requests == before.requests

    assert after.attempts == before.attempts


def test_a_confirmed_post_moves_to_confirmed_and_records_the_platform_id() -> None:
    """Confirming a post closes its outbox entry and remembers which post the id came from."""
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    events.append(build_post_confirmed(4, "p-ack", "bot-1"))

    state = folded(events)

    post_key = make_post_key("p-ack")

    platform_message_id = make_message_id("bot-1")

    assert state.pending_posts == {}

    assert state.confirmed_posts[post_key] == platform_message_id

    assert state.bot_messages[platform_message_id] == post_key


def test_a_confirmed_reaction_is_not_recorded_as_one_of_the_bot_s_messages() -> None:
    """A reaction is confirmed against a person's message id, so indexing it would misattribute."""
    events = ingest_and_create()

    events.append(build_reaction_intended(3, "p-ack", "m-0"))

    events.append(build_post_confirmed(4, "p-ack", "m-0"))

    state = folded(events)

    post_key = make_post_key("p-ack")

    reacted_to = make_message_id("m-0")

    assert state.confirmed_posts[post_key] == reacted_to

    assert state.bot_messages == {}

    assert reacted_to in state.messages


def test_two_reactions_on_one_message_both_confirm_without_colliding() -> None:
    """Two acks on one message share its id, which bot_messages could not hold twice."""
    events = ingest_and_create()

    events.append(build_reaction_intended(3, "p-ack-1", "m-0"))

    events.append(build_post_confirmed(4, "p-ack-1", "m-0"))

    events.append(build_reaction_intended(5, "p-ack-2", "m-0"))

    events.append(build_post_confirmed(6, "p-ack-2", "m-0"))

    state = folded(events)

    assert len(state.confirmed_posts) == 2

    assert state.bot_messages == {}


def test_a_chat_state_round_trips_through_its_own_json_and_resumes() -> None:
    """The snapshot hook: a reloaded state equals the original and carries on from its version."""
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    state = folded(events)

    dumped = state.model_dump_json()

    restored = ChatState.model_validate_json(dumped)

    assert restored == state

    assert restored.version == state.version

    next_event = build_post_confirmed(4, "p-ack", "bot-1")

    resumed = restored.apply(next_event)

    directly = state.apply(next_event)

    assert resumed == directly


def test_confirming_a_post_that_is_not_pending_is_a_state_error() -> None:
    """There is nothing to confirm until a post has been intended."""
    state = folded(ingest_and_create())

    event = build_post_confirmed(3, "p-ack", "bot-1")

    with pytest.raises(StateError):
        state.apply(event)


def test_confirming_the_same_post_twice_is_a_state_error() -> None:
    """A confirmation moves the key out of the pending posts, so a second one has nothing left."""
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    events.append(build_post_confirmed(4, "p-ack", "bot-1"))

    state = folded(events)

    repeated = build_post_confirmed(5, "p-ack", "bot-2")

    with pytest.raises(StateError):
        state.apply(repeated)


def test_a_clarification_opens_a_question_for_its_user() -> None:
    """The open question carries the event's own time, window, messages and request."""
    events = ingest_and_create()

    events.append(build_clarification_asked(3, request_id=FIRST_REQUEST_ID))

    state = folded(events)

    question = state.open_questions[make_user_id(SENDER_ID)]

    assert question.asked_at == step_time(3)

    assert question.expires_at == step_time(3) + CLARIFICATION_WINDOW

    assert question.message_ids == (make_message_id(FIRST_MESSAGE_ID),)

    assert question.request_id == make_request_id(FIRST_REQUEST_ID)


def test_a_second_clarification_for_the_same_user_is_a_state_error() -> None:
    """One user may have at most one question outstanding."""
    events = ingest_and_create()

    events.append(build_clarification_asked(3))

    state = folded(events)

    repeated = build_clarification_asked(4)

    with pytest.raises(StateError):
        state.apply(repeated)


def test_two_users_may_each_have_one_open_question() -> None:
    """The one-question rule is per user, not per chat."""
    events = ingest_and_create()

    events.append(build_clarification_asked(3))

    events.append(build_clarification_asked(4, user_id=OTHER_SENDER_ID))

    state = folded(events)

    assert len(state.open_questions) == 2


def test_a_clarification_naming_a_request_does_not_move_that_request() -> None:
    """A ClarificationAsked is chat level, so it never reaches the state machine.

    The state machine raises ValueError for a chat-level event by design, so routing this one
    through it would turn a legal clarification into a crash.
    """
    events = ingest_and_create()

    before = folded(events)

    events.append(build_clarification_asked(3, request_id=FIRST_REQUEST_ID))

    after = folded(events)

    assert after.requests == before.requests


def test_a_clarification_whose_window_runs_backwards_is_refused() -> None:
    """A question that expires before it was asked is never answerable, so it is refused.

    Part 1.3 deliberately left ``expires_at`` unconstrained on the event and part 1.5's D20 puts
    the rule on ``OpenQuestion``, so such an event is valid and the state it would produce is not.
    The requirement does not say which error the fold raises, so this pins only that one of the
    two is raised and the question is not quietly stored with an impossible window.
    """
    events = ingest_and_create()

    state = folded(events)

    backwards = build_clarification_asked(3, window=-CLARIFICATION_WINDOW)

    with pytest.raises((StateError, ValidationError)):
        state.apply(backwards)


def test_an_answer_closes_the_open_question() -> None:
    """An answer removes the user's question."""
    events = ingest_and_create()

    events.append(build_clarification_asked(3))

    events.append(build_clarification_answered(4))

    state = folded(events)

    assert state.open_questions == {}


def test_an_expiry_closes_the_open_question() -> None:
    """A timeout removes the user's question too."""
    events = ingest_and_create()

    events.append(build_clarification_asked(3))

    events.append(build_clarification_expired(4))

    state = folded(events)

    assert state.open_questions == {}


def test_answering_when_no_question_is_open_is_a_state_error() -> None:
    """Closing a question that was never asked is refused."""
    state = folded(ingest_and_create())

    event = build_clarification_answered(3)

    with pytest.raises(StateError):
        state.apply(event)


def test_expiring_when_no_question_is_open_is_a_state_error() -> None:
    """A timeout for a user with no question is refused as well."""
    state = folded(ingest_and_create())

    event = build_clarification_expired(3)

    with pytest.raises(StateError):
        state.apply(event)


def test_closing_one_users_question_leaves_the_other_open() -> None:
    """Closing is per user."""
    events = ingest_and_create()

    events.append(build_clarification_asked(3))

    events.append(build_clarification_asked(4, user_id=OTHER_SENDER_ID))

    events.append(build_clarification_answered(5))

    state = folded(events)

    assert make_user_id(SENDER_ID) not in state.open_questions

    assert make_user_id(OTHER_SENDER_ID) in state.open_questions


VERSION_ONLY_BUILDER_NAMES: list[str] = [
    "BurstCollected",
    "IntakeDecided",
    "ChatterIgnored",
    "ToolCalled",
    "ResultDiscarded",
]


def build_version_only_event(type_name: str, index: int) -> Event:
    """Return the one event of a type the requirement says only bumps the version."""
    if type_name == "BurstCollected":
        burst = build_burst_collected(index)

        return burst

    if type_name == "IntakeDecided":
        decided = build_intake_decided(index)

        return decided

    if type_name == "ChatterIgnored":
        ignored = build_chatter_ignored(index)

        return ignored

    if type_name == "ToolCalled":
        called = build_tool_called(index)

        return called

    discarded = build_result_discarded(index)

    return discarded


@pytest.mark.parametrize("type_name", VERSION_ONLY_BUILDER_NAMES)
def test_a_version_only_event_changes_nothing_but_the_version(type_name: str) -> None:
    """Bursts, intake decisions, ignored chatter and telemetry record and change nothing."""
    events = ingest_and_create()

    before = folded(events)

    one_event = build_version_only_event(type_name, 3)

    after = before.apply(one_event)

    assert after.version == before.version + 1

    assert after.messages == before.messages

    assert after.requests == before.requests

    assert after.request_order == before.request_order

    assert after.attempts == before.attempts

    assert after.open_questions == before.open_questions

    assert after.pending_posts == before.pending_posts

    assert after.confirmed_posts == before.confirmed_posts

    assert after.bot_messages == before.bot_messages

    assert after.next_seq == before.next_seq


@pytest.mark.parametrize("type_name", ["ToolCalled", "ResultDiscarded"])
def test_telemetry_for_a_request_the_chat_never_created_only_bumps_the_version(
    type_name: str,
) -> None:
    """Telemetry is a version bump, so it is not looked up against the request table.

    The requirement says request events go through ``transition()`` and an unknown request_id is a
    StateError, and then says the telemetry events only bump the version. The second sentence is
    about two named event types and the first is a general statement about the kind they belong
    to, so the specific rule is taken to win, as part 1.4 resolved the same shape of conflict.
    Nothing is lost by it: ``transition()`` returns the request unchanged for telemetry anyway, so
    the only thing the reading decides is whether a tool call for a request this chat never heard
    of crashes the fold or is recorded and ignored.
    """
    state = empty(make_chat_id(CHAT_ID))

    if type_name == "ToolCalled":
        one_event: Event = build_tool_called(1, "r-999")

    else:
        one_event = build_result_discarded(1, "r-999")

    next_state = state.apply(one_event)

    assert next_state.version == 1

    assert next_state.requests == {}


def test_telemetry_for_a_known_request_leaves_that_request_alone() -> None:
    """Telemetry about a request the chat does hold still changes nothing about it."""
    events = ingest_and_create()

    before = folded(events)

    after = before.apply(build_tool_called(3, FIRST_REQUEST_ID))

    assert after.requests == before.requests


def build_open_question(
    message_ids: tuple[str, ...] = (FIRST_MESSAGE_ID,),
    asked_index: int = 1,
    expires_index: int = 2,
    request_id: str | None = None,
) -> OpenQuestion:
    """Return one open question, built through its constructor."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "message_ids": message_ids,
        "asked_at": step_time(asked_index),
        "expires_at": step_time(expires_index),
    }

    question = OpenQuestion(**arguments)

    return question


def test_an_open_question_may_expire_exactly_when_it_was_asked() -> None:
    """D20 is an inclusive bound, so a zero-length window is allowed."""
    question = build_open_question(asked_index=1, expires_index=1)

    assert question.expires_at == question.asked_at


def test_an_open_question_that_expires_before_it_was_asked_is_rejected() -> None:
    """A window that runs backwards is a validation error."""
    with pytest.raises(ValidationError):
        build_open_question(asked_index=2, expires_index=1)


def test_an_open_question_with_no_message_ids_is_rejected() -> None:
    """A clarifying question is always about at least one message."""
    with pytest.raises(ValidationError):
        build_open_question(message_ids=())


def test_an_open_question_naming_the_same_message_twice_is_rejected() -> None:
    """The messages a question is about are distinct, as they are on the event."""
    with pytest.raises(ValidationError):
        build_open_question(message_ids=(FIRST_MESSAGE_ID, FIRST_MESSAGE_ID))


def test_an_open_question_is_frozen() -> None:
    """An open question cannot be mutated after it is built."""
    question = build_open_question()

    frozen_field_name = "request_id"

    with pytest.raises(ValidationError):
        setattr(question, frozen_field_name, make_request_id("r-2"))


def test_an_open_question_forbids_unknown_fields() -> None:
    """A typo in an open question's payload is an error, not a silently dropped value."""
    arguments: dict[str, Any] = {
        "request_id": None,
        "message_ids": (FIRST_MESSAGE_ID,),
        "asked_at": step_time(1),
        "expires_at": step_time(2),
        "asked_by": SENDER_ID,
    }

    with pytest.raises(ValidationError):
        OpenQuestion(**arguments)


def test_a_chat_state_is_frozen() -> None:
    """The state itself cannot be mutated, whatever its dicts allow."""
    state = empty(make_chat_id(CHAT_ID))

    frozen_field_name = "version"

    with pytest.raises(ValidationError):
        setattr(state, frozen_field_name, 7)


def test_a_chat_state_forbids_unknown_fields() -> None:
    """A field the state does not declare is an error."""
    arguments: dict[str, Any] = {
        "chat_id": CHAT_ID,
        "version": 0,
        "next_seq": 0,
        "messages": {},
        "requests": {},
        "request_order": (),
        "attempts": {},
        "open_questions": {},
        "pending_posts": {},
        "confirmed_posts": {},
        "bot_messages": {},
        "surprise": 3,
    }

    with pytest.raises(ValidationError):
        ChatState(**arguments)


def test_state_error_is_a_domain_error_and_not_a_value_error() -> None:
    """A chat-level violation is catchable as a domain error without catching plain bugs.

    The error is taken from a real violation rather than constructed, so this says nothing about
    what arguments ``StateError`` takes.
    """
    state = folded(ingest_and_create())

    with pytest.raises(StateError) as raised:
        state.apply(build_post_confirmed(3, "p-ack", "bot-1"))

    error = raised.value

    assert isinstance(error, DomainError)

    assert not isinstance(error, ValueError)


def test_state_error_is_not_an_illegal_transition() -> None:
    """The two domain errors stay distinguishable, so a test can tell which rule fired."""
    state = folded(ingest_and_create())

    with pytest.raises(StateError) as raised:
        state.apply(build_clarification_answered(3))

    error = raised.value

    assert not isinstance(error, IllegalTransition)


def test_a_scripted_chat_history_folds_to_the_expected_state() -> None:
    """One hand-written chat, folded, field by field."""
    events = driven_to_posted()

    events.append(build_post_confirmed(6, "p-full", "bot-1"))

    events.append(build_clarification_asked(7, user_id=OTHER_SENDER_ID))

    events.append(build_burst_collected(8))

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.version == 8

    assert state.next_seq == 1

    assert len(state.messages) == 1

    assert state.request_order == (request_id,)

    assert state.requests[request_id].state == RequestState.POSTED

    assert state.requests[request_id].posted_revision == 1

    assert state.attempts == {request_id: 1}

    assert list(state.open_questions) == [make_user_id(OTHER_SENDER_ID)]

    assert state.pending_posts == {}

    assert state.confirmed_posts == {make_post_key("p-full"): make_message_id("bot-1")}

    assert state.bot_messages == {make_message_id("bot-1"): make_post_key("p-full")}


@given(ANY_CHAT_HISTORIES)
def test_apply_never_mutates_the_state_it_was_given(history: ChatHistory) -> None:
    """Purity is a test, not a type: the dicts in a frozen model are still mutable.

    The comparison is the deep copy, not the JSON dump. ``Request.depends_on`` is a frozenset and
    Pydantic writes a set out in iteration order, which ``copy.deepcopy`` does not always keep:
    ``frozenset({"r-7", "r-25"})`` iterates in one order and its deep copy in the other, so two
    states that are equal can dump to different bytes. That is a property of the 1.2 decision to
    hold dependencies in a frozenset, not a mutation, so this property tests equality and the
    determinism property below tests the dump.
    """
    state = empty(history.chat_id)

    for one_event in history.events:
        before = copy.deepcopy(state)

        next_state = state.apply(one_event)

        assert state == before

        state = next_state


@given(ANY_CHAT_HISTORIES)
def test_fold_is_deterministic_and_dumps_to_identical_json(history: ChatHistory) -> None:
    """The same events give the same state, down to the serialised bytes."""
    first = fold(history.chat_id, history.events)

    second = fold(history.chat_id, history.events)

    assert first == second

    assert first.model_dump_json() == second.model_dump_json()


def check_fold_split(history_chat_id: str, events: tuple[Event, ...], cut: int) -> None:
    """Check that folding a history in one go matches folding a prefix and applying the rest."""
    chat_id = make_chat_id(history_chat_id)

    whole_state = fold(chat_id, events)

    prefix_events = events[:cut]

    suffix_events = events[cut:]

    state = fold(chat_id, prefix_events)

    for one_event in suffix_events:
        state = state.apply(one_event)

    assert state == whole_state

    assert state.version == len(events)


@given(history=CHAT_HISTORIES, drawn=st.data())
def test_folding_a_split_chat_history_matches_folding_it_whole(
    history: ChatHistory, drawn: DataObject
) -> None:
    """For any split of a legal chat history, fold(a + b) is fold(a) then every event of b."""
    event_count = len(history.events)

    cut_points = st.integers(min_value=0, max_value=event_count)

    cut = drawn.draw(cut_points)

    check_fold_split(history.chat_id, history.events, cut)


@given(history=BUSY_CHAT_HISTORIES, drawn=st.data())
def test_folding_a_split_busy_chat_history_matches_folding_it_whole(
    history: ChatHistory, drawn: DataObject
) -> None:
    """The same split property over the histories that really reach every field."""
    event_count = len(history.events)

    cut_points = st.integers(min_value=0, max_value=event_count)

    cut = drawn.draw(cut_points)

    check_fold_split(history.chat_id, history.events, cut)


def request_history_events(history: LegalHistory) -> tuple[Event, ...]:
    """Return one request-level history as the event log of a chat."""
    collected: list[Event] = [history.created]

    for one_event in history.events:
        collected.append(one_event)

    events = tuple(collected)

    return events


@given(history=LEGAL_HISTORIES, drawn=st.data())
def test_folding_a_split_request_history_matches_folding_it_whole(
    history: LegalHistory, drawn: DataObject
) -> None:
    """The split property over part 1.4's single-request histories as well."""
    events = request_history_events(history)

    event_count = len(events)

    cut_points = st.integers(min_value=0, max_value=event_count)

    cut = drawn.draw(cut_points)

    check_fold_split(history.chat_id, events, cut)


@given(history=POSTING_HISTORIES, drawn=st.data())
def test_folding_a_split_posting_history_matches_folding_it_whole(
    history: LegalHistory, drawn: DataObject
) -> None:
    """The split property over the histories part 1.4 forced through POSTED."""
    events = request_history_events(history)

    event_count = len(events)

    cut_points = st.integers(min_value=0, max_value=event_count)

    cut = drawn.draw(cut_points)

    check_fold_split(history.chat_id, events, cut)


def check_history_facts(history: ChatHistory) -> ChatState:
    """Check that a fold over a chat history agrees with what the walk recorded."""
    state = fold(history.chat_id, history.events)

    assert state.version == len(history.events)

    assert len(state.messages) == history.message_count

    assert state.next_seq == history.message_count

    assert state.request_order == history.request_ids

    assert len(state.requests) == len(history.request_ids)

    previous_seq = -1

    for one_id in state.request_order:
        one_seq = state.requests[one_id].seq

        assert one_seq > previous_seq

        previous_seq = one_seq

    for one_outcome in history.final_requests:
        folded_request = state.requests[one_outcome.request_id]

        assert folded_request.state == one_outcome.state

        assert folded_request.revision == one_outcome.revision

        assert folded_request.posted_revision == one_outcome.posted_revision

        assert folded_request.seq == one_outcome.seq

    open_users = sorted(state.open_questions)

    expected_users = sorted(history.open_question_users)

    assert open_users == expected_users

    pending_keys = sorted(state.pending_posts)

    expected_pending = sorted(history.pending_post_keys)

    assert pending_keys == expected_pending

    confirmed_keys = sorted(state.confirmed_posts)

    expected_confirmed = sorted(history.confirmed_post_keys)

    assert confirmed_keys == expected_confirmed

    recorded_keys = sorted(state.bot_messages.values())

    assert recorded_keys == expected_confirmed

    return state


@given(CHAT_HISTORIES)
def test_a_chat_history_folds_to_the_facts_the_walk_recorded(history: ChatHistory) -> None:
    """The walker's own account of the chat and the fold's account are the same account."""
    check_history_facts(history)


@given(BUSY_CHAT_HISTORIES)
def test_a_busy_chat_history_folds_to_the_facts_and_really_reaches_them(
    history: ChatHistory,
) -> None:
    """The forced spine is really forced: every field it claims to fill is filled."""
    state = check_history_facts(history)

    posted_count = 0

    for one_request in state.requests.values():
        if one_request.state == RequestState.POSTED:
            posted_count = posted_count + 1

    assert posted_count >= 1

    assert len(state.messages) >= 3

    assert len(state.requests) >= 2

    assert len(state.confirmed_posts) >= 1

    assert len(state.bot_messages) >= 1

    highest_attempts = 0

    for one_count in state.attempts.values():
        if one_count > highest_attempts:
            highest_attempts = one_count

    assert highest_attempts >= 2


@given(BUSY_CHAT_HISTORIES)
def test_the_forced_spine_fills_every_container_a_chat_state_holds(history: ChatHistory) -> None:
    """Each of the ten containers is non-empty at some prefix, which the end state cannot show.

    The spine finishes by confirming its post and answering its question, so pending_posts and
    open_questions are empty once the whole history is folded. The claim that the spine fills
    every field is therefore a claim about the walk, not about where it stops, and only folding
    prefix by prefix can check it.
    """
    container_names = [
        "messages",
        "requests",
        "request_order",
        "attempts",
        "open_questions",
        "pending_posts",
        "confirmed_posts",
        "bot_messages",
    ]

    filled_names: list[str] = []

    state = empty(history.chat_id)

    for one_event in history.events:
        state = state.apply(one_event)

        for one_name in container_names:
            one_container = getattr(state, one_name)

            if len(one_container) > 0 and one_name not in filled_names:
                filled_names.append(one_name)

    missing_names: list[str] = []

    for one_name in container_names:
        if one_name not in filled_names:
            missing_names.append(one_name)

    failure_message = f"the forced spine never filled these fields: {missing_names}"

    assert missing_names == [], failure_message


@given(ANY_CHAT_HISTORIES)
def test_a_chat_history_ingests_every_message_in_seq_order(history: ChatHistory) -> None:
    """Messages arrive in the chat's own arrival order and no id arrives twice."""
    expected_seq = 0

    seen_ids: list[MessageId] = []

    for one_event in history.events:
        if not isinstance(one_event, MessageReceived):
            continue

        assert one_event.message.seq == expected_seq

        assert one_event.message.message_id not in seen_ids

        seen_ids.append(one_event.message.message_id)

        expected_seq = expected_seq + 1

    assert expected_seq == history.message_count


@given(ANY_CHAT_HISTORIES)
def test_no_two_requests_of_one_chat_share_a_seq(history: ChatHistory) -> None:
    """Seq is the chat's arrival order, and the outbox releases strictly by it."""
    seen_seqs: list[int] = []

    for one_event in history.events:
        if not isinstance(one_event, RequestCreated):
            continue

        assert one_event.request.seq not in seen_seqs

        seen_seqs.append(one_event.request.seq)

    outcome_seqs: list[int] = []

    for one_outcome in history.final_requests:
        assert one_outcome.seq not in outcome_seqs

        outcome_seqs.append(one_outcome.seq)


@given(ANY_CHAT_HISTORIES)
def test_every_dependency_and_replacement_names_a_request_of_the_same_chat(
    history: ChatHistory,
) -> None:
    """No request waits on, or replaces, a request this chat never created."""
    created_ids: list[RequestId] = []

    for one_event in history.events:
        if not isinstance(one_event, RequestCreated):
            continue

        for one_dependency in one_event.request.depends_on:
            assert one_dependency in created_ids

        if one_event.request.replaces is not None:
            assert one_event.request.replaces in created_ids

        created_ids.append(one_event.request.request_id)


@given(ANY_CHAT_HISTORIES)
def test_the_clock_of_a_chat_history_never_goes_backwards(history: ChatHistory) -> None:
    """Every event of one chat is stamped from one clock, so the log rises."""
    previous_time: datetime | None = None

    for one_event in history.events:
        if previous_time is not None:
            assert one_event.at > previous_time

        previous_time = one_event.at


@given(ANY_CHAT_HISTORIES)
def test_no_two_posts_of_one_chat_share_a_post_key(history: ChatHistory) -> None:
    """A repeated post key would be a duplicate delivery, and the fold refuses one."""
    seen_keys: list[PostKey] = []

    for one_event in history.events:
        if not isinstance(one_event, PostIntended):
            continue

        assert one_event.post_key not in seen_keys

        seen_keys.append(one_event.post_key)


def test_the_chat_token_list_is_the_ten_steps_this_file_expects() -> None:
    """The chat-level token universe, transcribed by hand rather than read back."""
    sorted_tokens = sorted(CHAT_STEP_TOKENS)

    sorted_expected = sorted(EXPECTED_CHAT_STEP_TOKENS)

    assert sorted_tokens == sorted_expected

    assert len(CHAT_STEP_TOKENS) == 10


def test_the_chat_weight_table_covers_exactly_the_chat_tokens() -> None:
    """A weight with no token, or a token with no weight, means the two tables disagree."""
    weighted_names = sorted(CHAT_STEP_WEIGHTS)

    sorted_expected = sorted(EXPECTED_CHAT_STEP_TOKENS)

    assert weighted_names == sorted_expected

    for one_weight in CHAT_STEP_WEIGHTS.values():
        assert one_weight >= 1


def collect_request_token_universe() -> list[str]:
    """Return every request-level step the chat walk's table can offer anywhere."""
    collected: list[str] = []

    revisions = [1, 2, 3]

    for one_state in ALL_REQUEST_STATES:
        for one_revision in revisions:
            offered = chat_request_step_tokens(one_state, one_revision)

            for one_token in offered:
                if one_token in collected:
                    continue

                collected.append(one_token)

    return collected


def test_the_request_weight_table_covers_exactly_the_request_tokens() -> None:
    """Every request-level step the chat walk can offer has a weight, and none is unused."""
    universe = collect_request_token_universe()

    sorted_universe = sorted(universe)

    sorted_expected = sorted(EXPECTED_REQUEST_STEP_TOKENS)

    assert sorted_universe == sorted_expected

    weighted_names = sorted(CHAT_REQUEST_STEP_WEIGHTS)

    assert weighted_names == sorted_expected


@pytest.mark.parametrize("state", ALL_REQUEST_STATES)
def test_the_chat_request_table_offers_everything_part_1_4_offers(state: RequestState) -> None:
    """The chat walk never withholds a request-level step the single-request walk allows."""
    inherited_tokens = legal_step_tokens(state, 3)

    offered_tokens = chat_request_step_tokens(state, 3)

    for one_token in inherited_tokens:
        assert one_token in offered_tokens


@pytest.mark.parametrize("state", ALL_REQUEST_STATES)
def test_the_stale_worker_failure_is_offered_only_to_a_live_amended_request(
    state: RequestState,
) -> None:
    """A stale worker failure needs a RUNNING request that an amendment has moved on."""
    first_revision_tokens = chat_request_step_tokens(state, 1)

    assert "stale_worker_failed_retry" not in first_revision_tokens

    assert "stale_worker_failed_final" not in first_revision_tokens

    later_tokens = chat_request_step_tokens(state, 2)

    state_is_running = state == RequestState.RUNNING

    assert ("stale_worker_failed_retry" in later_tokens) == state_is_running

    assert ("stale_worker_failed_final" in later_tokens) == state_is_running


@pytest.mark.parametrize("will_retry", [True, False])
def test_a_stale_worker_failure_decides_a_live_request_by_its_retry_flag(
    will_retry: bool,
) -> None:
    """Part 1.4 gave WorkerFailed no revision guard, and this is what that means.

    A worker an amendment left behind reports against revision one while revision two is current,
    and the request still follows the flag: back to the queue for a retry, still running for a
    final failure. The chat walk can draw this step; the single-request walk never could.
    """
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_request_amended(4, FIRST_REQUEST_ID, 2))

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].revision == 2

    assert state.requests[request_id].state == RequestState.RUNNING

    stale = build_worker_failed(5, FIRST_REQUEST_ID, revision=1, will_retry=will_retry)

    next_state = state.apply(stale)

    expected_state = RequestState.RUNNING

    if will_retry:
        expected_state = RequestState.QUEUED

    assert next_state.requests[request_id].state == expected_state

    assert next_state.requests[request_id].revision == 2


@pytest.mark.parametrize("name", CHAT_SITUATION_NAMES)
def test_the_chat_table_offers_exactly_the_steps_this_file_expects(name: str) -> None:
    """The chat-level rule table, transcribed by hand, situation by situation."""
    walk = build_situation_walk(name)

    offered_tokens = chat_level_step_tokens(walk)

    sorted_offered = sorted(offered_tokens)

    expected_tokens = CHAT_SITUATION_TOKENS[name]

    sorted_expected = sorted(expected_tokens)

    assert sorted_offered == sorted_expected


def test_the_chat_table_never_offers_a_token_it_does_not_define() -> None:
    """Every situation's answer stays inside the token universe."""
    for one_name in CHAT_SITUATION_NAMES:
        walk = build_situation_walk(one_name)

        offered_tokens = chat_level_step_tokens(walk)

        for one_token in offered_tokens:
            assert one_token in CHAT_STEP_TOKENS


@given(drawn=st.data())
def test_every_chat_level_step_the_table_offers_is_accepted_by_the_fold(
    drawn: DataObject,
) -> None:
    """At every situation a chat walk reaches, every step it offers is one the fold accepts.

    This is the half of the walker-against-the-fold pinning that says the table offers nothing
    illegal. Each offered step is built, applied to the real state and thrown away, so a table row
    that over-claims fails here rather than silently producing histories the fold rejects.
    """
    draw_function = cast(st.DrawFn, drawn.draw)

    chat_id = make_chat_id(CHAT_ID)

    walk = empty_chat_walk(chat_id)

    state = empty(chat_id)

    for index in range(WALK_PIN_STEPS):
        step_index = index + 1

        offered_tokens = chat_level_step_tokens(walk)

        for one_token in offered_tokens:
            trial_event, _ = draw_chat_token_step(draw_function, walk, step_index, one_token)

            trial_state = state.apply(trial_event)

            assert trial_state.version == state.version + 1

        one_event, walk = draw_chat_step(draw_function, walk, step_index)

        state = state.apply(one_event)

    assert state.version == WALK_PIN_STEPS


def test_the_table_withholds_confirm_post_exactly_while_the_fold_would_refuse_it() -> None:
    """The guard on confirming a post is the fold's own rule, read off the table."""
    chat_id = make_chat_id(CHAT_ID)

    bare_walk = build_situation_walk(ONE_REQUEST_NO_SPARE)

    assert "confirm_post" not in chat_level_step_tokens(bare_walk)

    bare_state = folded(ingest_and_create())

    with pytest.raises(StateError):
        bare_state.apply(build_post_confirmed(3, "p-1", "bot-1"))

    pending_walk = build_situation_walk(ONE_PENDING_POST)

    assert "confirm_post" in chat_level_step_tokens(pending_walk)

    events = ingest_and_create()

    events.append(build_post_intended(3, "p-1"))

    pending_state = fold(chat_id, events)

    confirmed_state = pending_state.apply(build_post_confirmed(4, "p-1", "bot-1"))

    assert len(confirmed_state.confirmed_posts) == 1


def test_the_table_withholds_a_second_question_the_fold_would_refuse() -> None:
    """The guard on asking a clarification is the fold's one-question-per-user rule."""
    spare_walk = build_situation_walk(ONE_SPARE_MESSAGE)

    assert "ask_clarification" in chat_level_step_tokens(spare_walk)

    asked_walk = build_situation_walk(ONE_OPEN_QUESTION)

    assert "ask_clarification" not in chat_level_step_tokens(asked_walk)

    events = ingest_and_create()

    events.append(build_clarification_asked(3))

    state = folded(events)

    with pytest.raises(StateError):
        state.apply(build_clarification_asked(4))


def test_the_table_withholds_closing_a_question_the_fold_would_refuse_to_close() -> None:
    """The guard on answering and expiring is the fold's rule that a question must be open."""
    spare_walk = build_situation_walk(ONE_SPARE_MESSAGE)

    offered_without_question = chat_level_step_tokens(spare_walk)

    assert "answer_clarification" not in offered_without_question

    assert "expire_clarification" not in offered_without_question

    asked_walk = build_situation_walk(ONE_OPEN_QUESTION)

    offered_with_question = chat_level_step_tokens(asked_walk)

    assert "answer_clarification" in offered_with_question

    assert "expire_clarification" in offered_with_question

    state = folded(ingest_and_create())

    with pytest.raises(StateError):
        state.apply(build_clarification_answered(3))

    with pytest.raises(StateError):
        state.apply(build_clarification_expired(3))
