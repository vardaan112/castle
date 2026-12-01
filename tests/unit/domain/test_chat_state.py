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

from chatagent.domain.chat_state import (
    ChatState,
    OpenQuestion,
    empty,
    fold,
    request_for_platform_message,
    requeue_on_recovery,
    unblockable,
)
from chatagent.domain.errors import DomainError, IllegalTransition, StateError
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    MIN_CHUNK_COUNT,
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
)
from chatagent.domain.fields import canonical_json
from chatagent.domain.ids import (
    FIRST_SEQ,
    MessageId,
    PostKey,
    RequestId,
    WorkerId,
    make_chat_id,
    make_message_id,
    make_post_key,
    make_request_id,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import Request, RequestSpec, RequestState
from chatagent.domain.state_machine import TELEMETRY_EVENTS
from tests.builders import (
    make_burst_collected,
    make_chat_message,
    make_chatter_ignored,
    make_clarification_answered,
    make_clarification_asked,
    make_clarification_expired,
    make_fast_take_ready,
    make_intake_decided,
    make_intake_decision,
    make_message_received,
    make_outgoing_post,
    make_post_confirmed,
    make_post_failed,
    make_post_intended,
    make_reaction,
    make_request,
    make_request_amended,
    make_request_cancelled,
    make_request_created,
    make_request_requeued,
    make_request_spec,
    make_request_unblocked,
    make_result_discarded,
    make_result_ready,
    make_tool_called,
    make_worker_failed,
    make_worker_started,
    make_worker_steered,
)
from tests.conftest import slow_property
from tests.histories import (
    BUSY_CHAT_HISTORIES,
    CHAT_HISTORIES,
    CHAT_REQUEST_STEP_WEIGHTS,
    CHAT_STEP_TOKENS,
    CHAT_STEP_WEIGHTS,
    DEPENDENCY_CHAIN_HISTORIES,
    LEGAL_HISTORIES,
    OUT_OF_ORDER_HISTORIES,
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
    draw_discarding_worker,
    empty_chat_walk,
    legal_step_tokens,
)

CHAT_ID = "chat-1"

OTHER_CHAT_ID = "chat-2"

SENDER_ID = "alice"

OTHER_SENDER_ID = "bob"

WORKER_ID = "worker-1"

FIRST_MESSAGE_ID = "m-0"

SECOND_MESSAGE_ID = "m-1"

FIRST_REQUEST_ID = "r-1"

REFUSAL_REASON = "the platform refused that text"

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
    "fail_post",
    "ask_clarification",
    "answer_clarification",
    "expire_clarification",
]

EXPECTED_REQUEST_STEP_TOKENS: list[str] = [
    "tool_called",
    "fast_take_ready",
    "result_discarded",
    "post_partial",
    "untracked_result_ready",
    "untracked_worker_failed",
    "untracked_worker_steered",
    "amend_rejected",
    "unblock",
    "worker_started",
    "hedge_started",
    "worker_steered",
    "result_ready",
    "old_result_ready",
    "worker_failed_retry",
    "worker_failed_final",
    "requeue",
    "amend_in_place",
    "amend_steer",
    "amend_restart",
    "cancel",
    "post_full",
    "post_next_chunk",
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
        "fail_post",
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
    message = make_chat_message(
        message_id=message_id,
        chat_id=chat_id,
        sender=sender,
        text="what is the price of NVDA",
        reply_to=None,
        received_at=step_time(seq),
        seq=seq,
    )

    return message


def build_message_received(
    index: int, message: ChatMessage, chat_id: str = CHAT_ID
) -> MessageReceived:
    """Return the event that delivers one message."""
    arguments = build_base(index, chat_id)

    event = make_message_received(**arguments, message=message)

    return event


def build_spec() -> RequestSpec:
    """Return the one request spec this file asks for."""
    spec = make_request_spec(
        question="what is the price of NVDA",
        tickers=("NVDA",),
        as_of=BASE_TIME,
        cost_class="quick",
    )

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
    request = make_request(
        request_id=request_id,
        chat_id=chat_id,
        requester=SENDER_ID,
        origin_message_id=origin_message_id,
        seq=seq,
        revision=revision,
        spec=build_spec(),
        state=state,
        depends_on=depends_on,
        replaces=None,
        posted_revision=posted_revision,
        active_workers=frozenset(),
    )

    return request


def build_request_created(index: int, request: Request, chat_id: str = CHAT_ID) -> RequestCreated:
    """Return the event that brings one request into being."""
    arguments = build_base(index, chat_id)

    event = make_request_created(**arguments, request=request)

    return event


def build_worker_started(
    index: int,
    request_id: str,
    revision: int = 1,
    attempt: int = 1,
    worker_id: str = WORKER_ID,
    hedge: bool = False,
) -> WorkerStarted:
    """Return the event that gives one request a worker."""
    arguments = build_base(index)

    event = make_worker_started(
        **arguments,
        request_id=request_id,
        revision=revision,
        attempt=attempt,
        worker_id=worker_id,
        hedge=hedge,
    )

    return event


def build_worker_failed(
    index: int,
    request_id: str,
    revision: int = 1,
    attempt: int = 1,
    will_retry: bool = True,
    worker_id: str = WORKER_ID,
) -> WorkerFailed:
    """Return the event that ends one attempt at one request."""
    arguments = build_base(index)

    event = make_worker_failed(
        **arguments,
        request_id=request_id,
        revision=revision,
        attempt=attempt,
        worker_id=worker_id,
        reason="timeout",
        will_retry=will_retry,
    )

    return event


def build_result_ready(
    index: int, request_id: str, revision: int = 1, worker_id: str = WORKER_ID
) -> ResultReady:
    """Return the event that carries one request's answer."""
    arguments = build_base(index)

    event = make_result_ready(
        **arguments,
        request_id=request_id,
        revision=revision,
        worker_id=worker_id,
        attempt=1,
        answer="NVDA trades at 100",
        model_call_id=None,
    )

    return event


def build_request_requeued(index: int, request_id: str) -> RequestRequeued:
    """Return the event that sends one running request back to the queue."""
    arguments = build_base(index)

    event = make_request_requeued(**arguments, request_id=request_id, reason="crash_recovery")

    return event


def build_request_unblocked(index: int, request_id: str) -> RequestUnblocked:
    """Return the event that releases one waiting request."""
    arguments = build_base(index)

    event = make_request_unblocked(**arguments, request_id=request_id)

    return event


def build_request_cancelled(index: int, request_id: str) -> RequestCancelled:
    """Return the event that cancels one request."""
    arguments = build_base(index)

    event = make_request_cancelled(**arguments, request_id=request_id, cancel_message_id=None)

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
    payload = make_outgoing_post(
        post_key=post_key,
        chat_id=chat_id,
        text="working on it",
        reply_to=None,
    )

    arguments = build_base(index, chat_id)

    event = make_post_intended(
        **arguments,
        post_key=post_key,
        request_id=request_id,
        revision=revision,
        part=part,
        payload=payload,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return event


def build_reaction_intended(
    index: int, post_key: str, reacted_to: str, chat_id: str = CHAT_ID
) -> PostIntended:
    """Return the event that writes down an ack, whose payload is a reaction rather than a post."""
    payload = make_reaction(
        post_key=post_key,
        chat_id=chat_id,
        message_id=reacted_to,
        emoji="eyes",
    )

    arguments = build_base(index, chat_id)

    event = make_post_intended(
        **arguments,
        post_key=post_key,
        request_id=None,
        revision=None,
        part="ack",
        payload=payload,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return event


def build_post_confirmed(
    index: int, post_key: str, platform_message_id: str, chat_id: str = CHAT_ID
) -> PostConfirmed:
    """Return the event that closes one outbox entry."""
    arguments = build_base(index, chat_id)

    event = make_post_confirmed(
        **arguments,
        post_key=post_key,
        platform_message_id=platform_message_id,
    )

    return event


def build_post_failed(
    index: int, post_key: str, reason: str = REFUSAL_REASON, chat_id: str = CHAT_ID
) -> PostFailed:
    """Return the event that gives up on one post the platform refused for good."""
    arguments = build_base(index, chat_id)

    event = make_post_failed(
        **arguments,
        post_key=post_key,
        reason=reason,
    )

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

    expires_at = step_time(index) + window

    event = make_clarification_asked(
        **arguments,
        user_id=user_id,
        request_id=request_id,
        message_ids=message_ids,
        question="which five years did you mean",
        about="question",
        model_call_id=None,
        expires_at=expires_at,
        candidates=(),
    )

    return event


def build_clarification_answered(
    index: int, user_id: str = SENDER_ID, answer_message_id: str = FIRST_MESSAGE_ID
) -> ClarificationAnswered:
    """Return the event that answers one clarifying question."""
    arguments = build_base(index)

    event = make_clarification_answered(
        **arguments,
        user_id=user_id,
        answer_message_id=answer_message_id,
        cancel_targets=(),
        chosen_by=None,
        model_call_id=None,
    )

    return event


def build_clarification_expired(index: int, user_id: str = SENDER_ID) -> ClarificationExpired:
    """Return the event that times one clarifying question out."""
    arguments = build_base(index)

    event = make_clarification_expired(**arguments, user_id=user_id)

    return event


def build_burst_collected(index: int, user_id: str = SENDER_ID) -> BurstCollected:
    """Return the event that closes one debounce window."""
    arguments = build_base(index)

    event = make_burst_collected(
        **arguments,
        user_id=user_id,
        message_ids=(FIRST_MESSAGE_ID,),
    )

    return event


def build_intake_decided(index: int) -> IntakeDecided:
    """Return the event that records what intake concluded."""
    decision = make_intake_decision(
        kind="new",
        target_request_id=None,
        standalone_question="what is the price of NVDA",
        tickers=("NVDA",),
        depends_on=frozenset(),
        cost_class="quick",
        confidence="high",
    )

    arguments = build_base(index)

    event = make_intake_decided(
        **arguments,
        message_ids=(FIRST_MESSAGE_ID,),
        decision=decision,
        source="rule",
        model_call_id=None,
    )

    return event


def build_chatter_ignored(index: int) -> ChatterIgnored:
    """Return the event that records the bot staying quiet."""
    arguments = build_base(index)

    event = make_chatter_ignored(**arguments, message_id=FIRST_MESSAGE_ID)

    return event


def build_tool_called(index: int, request_id: str = FIRST_REQUEST_ID) -> ToolCalled:
    """Return the event that records one tool call."""
    arguments = build_base(index)

    event = make_tool_called(
        **arguments,
        request_id=request_id,
        worker_id=WORKER_ID,
        tool="price",
        args_hash="abc123",
        cache_hit=False,
        as_of_bucket=0,
    )

    return event


def build_fast_take_ready(
    index: int,
    request_id: str = FIRST_REQUEST_ID,
    revision: int = 1,
) -> FastTakeReady:
    """Return the event that carries a cheap first pass back for a deep request."""
    arguments = build_base(index)

    event = make_fast_take_ready(
        **arguments,
        request_id=request_id,
        revision=revision,
        text="Quick take: NVDA is up on the day.",
    )

    return event


def build_result_discarded(
    index: int,
    request_id: str = FIRST_REQUEST_ID,
    revision: int = 1,
    worker_id: str | None = WORKER_ID,
) -> ResultDiscarded:
    """Return the event that records a fenced result."""
    arguments = build_base(index)

    event = make_result_discarded(
        **arguments,
        request_id=request_id,
        revision=revision,
        reason="stale_revision",
        worker_id=worker_id,
    )

    return event


def build_request_amended(
    index: int,
    request_id: str,
    new_revision: int,
    mode: str = "steer",
) -> RequestAmended:
    """Return the event that moves one request to a new revision."""
    arguments = build_base(index)

    event = make_request_amended(
        **arguments,
        request_id=request_id,
        new_revision=new_revision,
        new_spec=build_spec(),
        amend_message_id=FIRST_MESSAGE_ID,
        mode=mode,
    )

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

    request_walk = WalkState(
        state=RequestState.QUEUED, revision=1, posted_revision=None, active_workers=()
    )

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

    assert state.post_requests == {}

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


def test_a_request_created_from_a_message_the_chat_has_not_seen_is_a_state_error() -> None:
    """A request takes its arrival position from one message, so that message must have arrived.

    Part 1.5 accepted such a request and recorded the reading that the fold policed only the
    rules the requirement listed. This part lists it: a request whose origin message is not in
    the index has a ``seq`` that nothing in the chat agrees with, and the whole ordering of
    answers is by ``seq``.
    """
    created = build_request_created(1, build_request(FIRST_REQUEST_ID, 0))

    state = empty(make_chat_id(CHAT_ID))

    with pytest.raises(StateError, match="never received"):
        state.apply(created)


def test_a_request_whose_seq_is_neither_its_origin_s_nor_the_next_free_one_is_a_state_error() -> (
    None
):
    """A position is the message's own or the next free one, and never an arbitrary third."""
    message = build_message(FIRST_MESSAGE_ID, 0)

    received = build_message_received(1, message)

    state = folded([received])

    mismatched = build_request_created(2, build_request(FIRST_REQUEST_ID, 5))

    with pytest.raises(StateError, match="seq"):
        state.apply(mismatched)


def test_a_request_that_lagged_may_reserve_the_next_free_position() -> None:
    """A request created after a later message's cannot keep a place among the acks already out."""
    message = build_message(FIRST_MESSAGE_ID, 0)

    received = build_message_received(1, message)

    state = folded([received])

    assert state.next_seq == 1

    reserved = build_request_created(2, build_request(FIRST_REQUEST_ID, 1))

    after = state.apply(reserved)

    created_request = after.requests[make_request_id(FIRST_REQUEST_ID)]

    assert created_request.seq == 1

    assert created_request.origin_message_id == make_message_id(FIRST_MESSAGE_ID)


def test_a_request_at_a_position_that_is_neither_its_own_nor_free_is_refused() -> None:
    """A seq that is neither its origin message's nor the next free one orders by nothing."""
    question = build_message(FIRST_MESSAGE_ID, 0)

    state = folded([build_message_received(1, question)])

    assert state.next_seq == 1

    out_of_thin_air = build_request_created(2, build_request(FIRST_REQUEST_ID, 5))

    with pytest.raises(StateError):
        state.apply(out_of_thin_air)


def test_a_reserved_position_is_never_handed_to_a_message_as_well() -> None:
    """Two things at one position would make the outbox order them by a number that ties."""
    message = build_message(FIRST_MESSAGE_ID, 0)

    received = build_message_received(1, message)

    state = folded([received])

    reserved = build_request_created(2, build_request(FIRST_REQUEST_ID, 1))

    after = state.apply(reserved)

    assert after.next_seq == 2


def test_a_request_created_from_a_message_that_arrived_is_recorded() -> None:
    """The positive half of the rule: the origin message is in the index at the request's seq."""
    events = ingest_and_create()

    state = folded(events)

    created_request = state.requests[make_request_id(FIRST_REQUEST_ID)]

    assert created_request.seq == 0

    assert created_request.origin_message_id == make_message_id(FIRST_MESSAGE_ID)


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


def test_an_empty_chat_has_started_nothing() -> None:
    """No run has begun, so the index the steer rule reads is empty rather than absent."""
    state = empty(make_chat_id(CHAT_ID))

    assert state.started_at == {}


def test_a_worker_start_records_when_that_run_began() -> None:
    """The steer rule measures a run's age, so the chat has to remember when the run started."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    state = folded(events)

    assert state.started_at[make_request_id(FIRST_REQUEST_ID)] == step_time(3)


def test_a_retry_replaces_the_start_time_rather_than_keeping_the_first() -> None:
    """What the rule asks is how long the run going *now* has been going."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_worker_failed(4, FIRST_REQUEST_ID, will_retry=True))

    events.append(build_worker_started(9, FIRST_REQUEST_ID, attempt=2))

    state = folded(events)

    assert state.started_at[make_request_id(FIRST_REQUEST_ID)] == step_time(9)


def test_a_hedge_replaces_the_start_time_with_its_own() -> None:
    """A hedged pair is one run, and the later of the two starts is the one a steer would reach."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(
        build_worker_started(7, FIRST_REQUEST_ID, attempt=2, worker_id="worker-2", hedge=True)
    )

    state = folded(events)

    assert state.started_at[make_request_id(FIRST_REQUEST_ID)] == step_time(7)


def test_a_steer_leaves_the_start_time_alone() -> None:
    """A steered run is the same run, so a second steer measures the same age the first did."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    before = folded(events)

    events.append(build_request_amended(4, FIRST_REQUEST_ID, 2, mode="steer"))

    steer_arguments = build_base(5)

    steered = make_worker_steered(
        **steer_arguments,
        request_id=FIRST_REQUEST_ID,
        revision=2,
        worker_id=WORKER_ID,
    )

    events.append(steered)

    after = folded(events)

    assert after.started_at == before.started_at


def test_a_request_event_that_is_not_a_worker_start_leaves_the_start_times_alone() -> None:
    """Only a worker starting begins a run, so nothing else may write the index."""
    events = ingest_and_create()

    events.append(build_request_cancelled(3, FIRST_REQUEST_ID))

    state = folded(events)

    assert state.started_at == {}


def test_a_finished_request_keeps_the_time_its_last_run_began() -> None:
    """Nothing removes an entry: when that run began stays true after the run has ended."""
    events = driven_to_ready()

    state = folded(events)

    assert state.started_at[make_request_id(FIRST_REQUEST_ID)] == step_time(3)


def test_a_request_event_that_is_not_a_worker_start_leaves_the_attempts_alone() -> None:
    """Only a worker starting counts an attempt."""
    events = ingest_and_create()

    events.append(build_request_cancelled(3, FIRST_REQUEST_ID))

    state = folded(events)

    assert state.attempts == {}


def test_a_first_worker_that_claims_attempt_two_is_a_state_error() -> None:
    """The attempt a worker carries is the chat's count plus one and nothing else.

    Section 8's retry budget is spent by attempts, so a number that disagrees with the count
    means the budget is being spent against one ledger and checked against another.
    """
    events = ingest_and_create()

    state = folded(events)

    out_of_step_start = build_worker_started(3, FIRST_REQUEST_ID, attempt=2)

    with pytest.raises(StateError, match="attempt 1"):
        state.apply(out_of_step_start)


def test_a_retry_that_repeats_the_attempt_it_already_used_is_a_state_error() -> None:
    """A second attempt numbered one would hide the first, so the fold refuses it."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_worker_failed(4, FIRST_REQUEST_ID, will_retry=True))

    state = folded(events)

    repeated_start = build_worker_started(5, FIRST_REQUEST_ID, attempt=1)

    with pytest.raises(StateError, match="attempt 2"):
        state.apply(repeated_start)


def test_a_hedge_is_numbered_against_the_same_counter_as_its_sibling() -> None:
    """A hedge is an attempt, so it takes the next number rather than repeating its sibling's.

    Two hedged workers started from one stale read of the counter would both claim attempt n + 1,
    and the budget would then count one attempt where two ran. The pair is numbered in order
    instead, and a hedge that claims the number its sibling already took is refused.
    """
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    state = folded(events)

    stale_hedge = build_worker_started(4, FIRST_REQUEST_ID, attempt=1, worker_id="w-2", hedge=True)

    with pytest.raises(StateError, match="attempt 2"):
        state.apply(stale_hedge)

    numbered_hedge = build_worker_started(
        4, FIRST_REQUEST_ID, attempt=2, worker_id="w-2", hedge=True
    )

    hedged_state = state.apply(numbered_hedge)

    assert hedged_state.attempts[make_request_id(FIRST_REQUEST_ID)] == 2


def test_a_worker_start_no_state_allows_is_an_illegal_transition_not_a_bad_attempt() -> None:
    """The two layers stay in order: the rule table answers before the counter is read.

    This start carries the wrong attempt *and* arrives on a request that has finished, so it
    breaks both rules at once. The state machine owns whether a worker may start at all, so the
    error names the state rather than the counter, and a caller can still tell the two apart.
    """
    events = ingest_and_create()

    events.append(build_request_cancelled(3, FIRST_REQUEST_ID))

    state = folded(events)

    doubly_wrong_start = build_worker_started(4, FIRST_REQUEST_ID, attempt=7)

    with pytest.raises(IllegalTransition):
        state.apply(doubly_wrong_start)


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


def test_an_intended_post_records_the_request_it_answers() -> None:
    """The key-to-request mapping is written when the post is intended."""
    state = folded(driven_to_posted())

    post_key = make_post_key("p-full")

    assert state.post_requests[post_key] == make_request_id(FIRST_REQUEST_ID)


def test_an_intended_post_that_answers_no_request_records_none_under_its_key() -> None:
    """An ack answers the chat rather than one request, and the mapping says so explicitly.

    The key is present with a value of None rather than absent, so "this post answered nobody"
    and "this chat never sent that post" stay two different answers.
    """
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    state = folded(events)

    post_key = make_post_key("p-ack")

    assert post_key in state.post_requests

    assert state.post_requests[post_key] is None


def test_confirming_a_post_keeps_the_request_it_answered() -> None:
    """The mapping outlives the confirmation, which is the whole point of holding it.

    ``pending_posts`` loses its entry the moment the gateway confirms, and that is exactly when
    the question starts being askable: a reply to one of the bot's own messages arrives long
    after the post it replies to was confirmed. A mapping dropped here would answer only for
    posts still in flight, which is the one set nobody asks about.
    """
    events = driven_to_posted()

    events.append(build_post_confirmed(6, "p-full", "bot-1"))

    state = folded(events)

    post_key = make_post_key("p-full")

    assert state.pending_posts == {}

    assert state.post_requests[post_key] == make_request_id(FIRST_REQUEST_ID)


def test_request_for_platform_message_names_the_request_the_answer_came_from() -> None:
    """Bot message to post key to request, which is what a reply to an answer resolves through."""
    events = driven_to_posted()

    events.append(build_post_confirmed(6, "p-full", "bot-1"))

    state = folded(events)

    answered = request_for_platform_message(state, make_message_id("bot-1"))

    assert answered == make_request_id(FIRST_REQUEST_ID)


def test_request_for_platform_message_does_not_read_the_request_out_of_the_key() -> None:
    """The mapping is state, not string surgery, and this is the test that tells the two apart.

    Spec section 9 writes the key as ``f"{request_id}:{revision}:{part}"``, so splitting on the
    first colon gets the right answer on every well-formed key and no test would notice the
    difference. This post is keyed as though it belonged to another request, which nothing
    validates, so a parser answers ``r-impostor`` and a lookup answers the request the event
    really named.
    """
    events = driven_to_ready()

    misleading_post = build_post_intended(5, "r-impostor:1:full", "full", FIRST_REQUEST_ID, 1)

    events.append(misleading_post)

    events.append(build_post_confirmed(6, "r-impostor:1:full", "bot-1"))

    state = folded(events)

    answered = request_for_platform_message(state, make_message_id("bot-1"))

    assert answered == make_request_id(FIRST_REQUEST_ID)

    assert answered != make_request_id("r-impostor")


def test_request_for_platform_message_answers_none_for_a_message_the_bot_never_sent() -> None:
    """A person's message is not one of ours, so there is no request behind it."""
    events = driven_to_posted()

    events.append(build_post_confirmed(6, "p-full", "bot-1"))

    state = folded(events)

    answered = request_for_platform_message(state, make_message_id(FIRST_MESSAGE_ID))

    assert answered is None


def test_request_for_platform_message_answers_none_for_a_post_that_answered_no_request() -> None:
    """An ack of ours is one of our messages and still has no request behind it."""
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    events.append(build_post_confirmed(4, "p-ack", "bot-1"))

    state = folded(events)

    platform_message_id = make_message_id("bot-1")

    assert platform_message_id in state.bot_messages

    answered = request_for_platform_message(state, platform_message_id)

    assert answered is None


def test_a_chat_state_round_trips_through_its_own_json_and_resumes() -> None:
    """The snapshot hook: a reloaded state equals the original and carries on from its version.

    ``settled_messages`` is in here because it is the one index JSON cannot hold in its own
    shape: a ``frozenset`` dumps as a list, so an empty one round-trips whatever the field's type
    is and only a settled id proves the list comes back as a set.
    """
    events = ingest_and_create()

    events.append(build_intake_decided(3))

    events.append(build_post_intended(4, "p-ack"))

    state = folded(events)

    assert state.settled_messages == frozenset([FIRST_MESSAGE_ID])

    dumped = state.model_dump_json()

    restored = ChatState.model_validate_json(dumped)

    assert restored.settled_messages == frozenset([FIRST_MESSAGE_ID])

    assert restored == state

    assert restored.version == state.version

    next_event = build_post_confirmed(5, "p-ack", "bot-1")

    resumed = restored.apply(next_event)

    directly = state.apply(next_event)

    assert resumed == directly


def test_a_refused_post_leaves_the_pending_posts_with_its_reason_recorded() -> None:
    """The whole point of the event: the key stops being pending and the log says why.

    Delivery sends ``pending_posts`` oldest first and stops at a refusal, so a key the platform
    will never accept blocks every post behind it until something takes it out of that index.
    """
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    events.append(build_post_intended(4, "p-status", "status", FIRST_REQUEST_ID, 1))

    state = folded(events)

    failed = build_post_failed(5, "p-ack")

    after = state.apply(failed)

    assert "p-ack" not in after.pending_posts

    assert after.failed_posts == {"p-ack": REFUSAL_REASON}

    assert after.pending_in_order == (state.pending_posts[make_post_key("p-status")],)

    assert after.version == 5


def test_a_refused_post_does_not_move_the_request_it_was_for() -> None:
    """A post that will never go out is not an answer that was never produced.

    The refused post here is the request's ack, taken while the request is READY and still holding
    its answer. That is the case worth pinning: the chat has an answer to lose, so a fold that
    moved the request or dropped what it holds would be visible.

    The held-answer check asserts the chat holds one first. Without that, it compared an empty
    mapping to an empty mapping and a fold that wiped every held answer passed it.
    """
    events = driven_to_ready()

    events.append(build_post_intended(5, "p-ack", "ack", FIRST_REQUEST_ID, 1))

    state = folded(events)

    request_before = state.requests[make_request_id(FIRST_REQUEST_ID)]

    assert request_before.state == RequestState.READY

    failed = build_post_failed(6, "p-ack")

    after = state.apply(failed)

    assert after.requests[make_request_id(FIRST_REQUEST_ID)] == request_before

    assert after.post_requests == state.post_requests

    held_before = state.results

    assert held_before != {}, "this chat must still hold an answer, or the next line proves nothing"

    assert after.results == held_before


def test_refusing_a_post_that_is_not_pending_is_a_state_error() -> None:
    """There is nothing to give up on until a post has been intended."""
    state = folded(ingest_and_create())

    event = build_post_failed(3, "p-ack")

    with pytest.raises(StateError):
        state.apply(event)


def test_refusing_the_same_post_twice_is_a_state_error() -> None:
    """The second refusal is refused rather than absorbed, exactly as a second confirmation is.

    Both events close one key, and the fold's rule for both is that the key must be open. An
    actor cannot produce this pair: it appends ``PostFailed`` only for a key ``deliver`` reported
    as permanently refused, and ``deliver`` only ever reports a key it found pending. So a second
    one in the log means the log is corrupted, which is what ``StateError`` says. Absorbing it
    would make ``failed_posts`` hold whichever reason came last for reasons nobody chose.
    """
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    events.append(build_post_failed(4, "p-ack"))

    state = folded(events)

    repeated = build_post_failed(5, "p-ack", "a different excuse")

    with pytest.raises(StateError):
        state.apply(repeated)

    assert state.failed_posts == {"p-ack": REFUSAL_REASON}


def test_confirming_a_post_that_was_refused_is_a_state_error() -> None:
    """The last corner of "a key is pending, confirmed or refused, and never two of those"."""
    events = ingest_and_create()

    events.append(build_post_intended(3, "p-ack"))

    events.append(build_post_failed(4, "p-ack"))

    state = folded(events)

    late_confirmation = build_post_confirmed(5, "p-ack", "bot-1")

    with pytest.raises(StateError):
        state.apply(late_confirmation)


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


def test_a_clarification_whose_window_runs_backwards_cannot_even_be_built() -> None:
    """The rule now lives on the event, so the fold never sees such a question at all.

    Part 1.3 left ``expires_at`` unconstrained on the event and part 1.5 put a second copy of the
    rule in the fold. This part makes the event strict, which makes the fold's copy unreachable
    through any valid event, so the fold's copy is gone and this test is about the event. The
    fold is left with one fewer rule rather than a dead branch.
    """
    with pytest.raises(ValidationError, match="expires_at"):
        build_clarification_asked(3, window=-CLARIFICATION_WINDOW)


def test_a_clarification_that_expires_the_moment_it_is_asked_cannot_be_built_either() -> None:
    """An empty window is as unanswerable as a backwards one, so both are refused."""
    with pytest.raises(ValidationError, match="expires_at"):
        build_clarification_asked(3, window=timedelta(0))


def test_the_fold_no_longer_keeps_its_own_copy_of_the_window_rule() -> None:
    """One rule, one home: the narrowest window there is folds without comment.

    A microsecond is a window, and the fold has nothing to say about it. If a second copy of the
    rule were put back in the fold it would have to be looser than the event's to be reachable,
    which is how part 1.5 ended up accepting a window the event now refuses.
    """
    events = ingest_and_create()

    state = folded(events)

    narrow = build_clarification_asked(3, window=timedelta(microseconds=1))

    next_state = state.apply(narrow)

    stored_question = next_state.open_questions[make_user_id(SENDER_ID)]

    assert stored_question.expires_at > stored_question.asked_at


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


TELEMETRY_BUILDER_NAMES: list[str] = sorted(TELEMETRY_EVENTS)

CHAT_LEVEL_VERSION_ONLY_NAMES: list[str] = [
    "BurstCollected",
    "IntakeDecided",
    "ChatterIgnored",
]

VERSION_ONLY_BUILDER_NAMES: list[str] = CHAT_LEVEL_VERSION_ONLY_NAMES + TELEMETRY_BUILDER_NAMES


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

    if type_name == "ResultDiscarded":
        discarded = build_result_discarded(index)

        return discarded

    if type_name == "FastTakeReady":
        fast_take = build_fast_take_ready(index)

        return fast_take

    unknown_message = f"this file has no version-only builder for {type_name}"

    raise ValueError(unknown_message)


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


@pytest.mark.parametrize("type_name", TELEMETRY_BUILDER_NAMES)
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
    window: timedelta = timedelta(0),
) -> OpenQuestion:
    """Return one open question, built through its constructor."""
    arguments: dict[str, Any] = {
        "request_id": request_id,
        "message_ids": message_ids,
        "about": "question",
        "asked_at": step_time(asked_index),
        "expires_at": step_time(expires_index) + window,
    }

    question = OpenQuestion(**arguments)

    return question


def test_an_open_question_may_not_expire_exactly_when_it_was_asked() -> None:
    """The bound is strict, which reverses part 1.5's D20 on purpose.

    A question that expires the instant it is asked was never answerable, so storing one would
    put the state in a position no clock could have produced. The same rule now holds on the
    event, and holding it in both places means the model cannot be loaded from a payload the
    event would have refused.
    """
    with pytest.raises(ValidationError, match="expires_at"):
        build_open_question(asked_index=1, expires_index=1)


def test_an_open_question_may_expire_one_tick_after_it_was_asked() -> None:
    """Strictly greater is the rule, so the narrowest window there is passes."""
    question = build_open_question(asked_index=1, expires_index=1, window=timedelta(microseconds=1))

    assert question.expires_at > question.asked_at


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
    """A field the state does not declare is an error.

    Every declared field is named here, which is the only way this test says anything: part 1.6's
    copy omitted ``results``, so it raised for the field it had left out rather than for the one
    it had invented and would have passed with ``extra="allow"``. The error is matched on the
    invented name for the same reason.
    """
    arguments: dict[str, Any] = {
        "chat_id": CHAT_ID,
        "version": 0,
        "next_seq": 0,
        "messages": {},
        "requests": {},
        "request_order": (),
        "attempts": {},
        "started_at": {},
        "results": {},
        "open_questions": {},
        "pending_posts": {},
        "confirmed_posts": {},
        "post_requests": {},
        "bot_messages": {},
        "surprise": 3,
    }

    with pytest.raises(ValidationError, match="surprise"):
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


@slow_property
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


@slow_property
@given(ANY_CHAT_HISTORIES)
def test_fold_is_deterministic_and_dumps_to_identical_json(history: ChatHistory) -> None:
    """The same events give the same state, down to the canonical bytes.

    The comparison is ``canonical_json`` rather than ``model_dump_json``, because the latter is not
    a canonical form: a ``frozenset`` serialises in iteration order, so two *equal* states can dump
    to different bytes, and a determinism claim resting on that only holds because both folds ran in
    one process over the same objects.
    """
    first = fold(history.chat_id, history.events)

    second = fold(history.chat_id, history.events)

    assert first == second

    assert canonical_json(first) == canonical_json(second)


def assert_order_rises_by_seq(state: ChatState) -> None:
    """Assert the arrival order holds every request once, in strictly rising seq order.

    A split property on its own cannot see a sorting bug: both sides of ``fold(a + b)`` equals
    ``fold(a)`` then ``b`` sort, or neither does, so the two sides agree either way. Part 1.5's
    verifier measured exactly that - deleting the sort left both split properties green. This
    adds a claim about the state itself rather than about the two ways of reaching it, and with a
    generator that can create a request out of seq order it is a claim that fails when the sort
    goes.

    Args:
        state: The state to check, from either side of the split.

    Raises:
        AssertionError: If the order repeats a request, omits one, or is not rising by seq.
    """
    assert len(state.request_order) == len(state.requests)

    assert sorted(state.request_order) == sorted(state.requests)

    previous_seq = -1

    for one_id in state.request_order:
        one_seq = state.requests[one_id].seq

        assert one_seq > previous_seq, "request_order is not in rising seq order"

        previous_seq = one_seq


def check_fold_split(history_chat_id: str, events: tuple[Event, ...], cut: int) -> None:
    """Check that folding a history in one go matches folding a prefix and applying the rest."""
    chat_id = make_chat_id(history_chat_id)

    whole_state = fold(chat_id, events)

    prefix_events = events[:cut]

    suffix_events = events[cut:]

    state = fold(chat_id, prefix_events)

    assert_order_rises_by_seq(state)

    for one_event in suffix_events:
        state = state.apply(one_event)

        assert_order_rises_by_seq(state)

    assert state == whole_state

    assert state.version == len(events)

    assert_order_rises_by_seq(whole_state)


@slow_property
@given(history=CHAT_HISTORIES, drawn=st.data())
def test_folding_a_split_chat_history_matches_folding_it_whole(
    history: ChatHistory, drawn: DataObject
) -> None:
    """For any split of a legal chat history, fold(a + b) is fold(a) then every event of b."""
    event_count = len(history.events)

    cut_points = st.integers(min_value=0, max_value=event_count)

    cut = drawn.draw(cut_points)

    check_fold_split(history.chat_id, history.events, cut)


@slow_property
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
    """Return one request-level history as the event log of a chat.

    The prelude comes first, because a chat has to have received the message a request comes
    from, and to have created the request it waits for, before the creation is acceptable.
    """
    collected: list[Event] = []

    for one_event in history.prelude:
        collected.append(one_event)

    collected.append(history.created)

    for one_event in history.dependency_finish:
        collected.append(one_event)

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


def expected_request_order(history: ChatHistory) -> tuple[RequestId, ...]:
    """Return the arrival order the walk says a fold over this history must produce.

    The walk records its requests in the order it *created* them, which since part 1.6 is not the
    order they arrived in: intake can come back for a later burst first. So the oracle sorts the
    walk's own record by ``seq``, and that sorted tuple is what ``request_order`` must equal.
    Comparing against the creation order instead, as part 1.5 did, is an assertion that holds
    whether or not the fold sorts at all.

    There is no tie-break, and the oracle needs none: the fold refuses a request at a ``seq``
    another request already holds, so ``seq`` is a key and sorting by it is a total order. Part
    1.6's oracle broke a tie by creation position, which was a claim about an input the fold now
    rejects outright.

    Args:
        history: The chat history, carrying the walk's own account of each request.

    Returns:
        Every request id in the order their origin messages arrived.
    """
    request_id_by_seq: dict[int, RequestId] = {}

    for one_outcome in history.final_requests:
        request_id_by_seq[one_outcome.seq] = one_outcome.request_id

    ordered_seqs = sorted(request_id_by_seq)

    ordered_ids: list[RequestId] = []

    for one_seq in ordered_seqs:
        ordered_ids.append(request_id_by_seq[one_seq])

    expected_order = tuple(ordered_ids)

    return expected_order


def expected_results(history: ChatHistory) -> dict[RequestId, ResultReady]:
    """Return the answers the walk says the chat is still holding."""
    held: dict[RequestId, ResultReady] = {}

    for one_outcome in history.final_requests:
        if one_outcome.held_result is None:
            continue

        held[one_outcome.request_id] = one_outcome.held_result

    return held


def check_history_facts(history: ChatHistory) -> ChatState:
    """Check that a fold over a chat history agrees with what the walk recorded."""
    state = fold(history.chat_id, history.events)

    assert state.version == len(history.events)

    assert len(state.messages) == history.message_count

    assert state.next_seq == history.message_count

    assert state.request_order == expected_request_order(history)

    assert len(state.requests) == len(history.request_ids)

    assert sorted(state.request_order) == sorted(history.request_ids)

    previous_seq = -1

    for one_id in state.request_order:
        one_seq = state.requests[one_id].seq

        assert one_seq > previous_seq

        previous_seq = one_seq

    assert state.results == expected_results(history)

    for one_outcome in history.final_requests:
        folded_request = state.requests[one_outcome.request_id]

        assert folded_request.state == one_outcome.state

        assert folded_request.revision == one_outcome.revision

        assert folded_request.posted_revision == one_outcome.posted_revision

        assert folded_request.seq == one_outcome.seq

        assert folded_request.active_workers == one_outcome.active_workers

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


@slow_property
@given(CHAT_HISTORIES)
def test_a_chat_history_folds_to_the_facts_the_walk_recorded(history: ChatHistory) -> None:
    """The walker's own account of the chat and the fold's account are the same account."""
    check_history_facts(history)


@slow_property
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


@slow_property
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
        "started_at",
        "open_questions",
        "pending_posts",
        "confirmed_posts",
        "post_requests",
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


@slow_property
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


@slow_property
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


@slow_property
@given(ANY_CHAT_HISTORIES)
def test_the_clock_of_a_chat_history_never_goes_backwards(history: ChatHistory) -> None:
    """Every event of one chat is stamped from one clock, so the log rises."""
    previous_time: datetime | None = None

    for one_event in history.events:
        if previous_time is not None:
            assert one_event.at > previous_time

        previous_time = one_event.at


@slow_property
@given(ANY_CHAT_HISTORIES)
def test_no_two_posts_of_one_chat_share_a_post_key(history: ChatHistory) -> None:
    """A repeated post key would be a duplicate delivery, and the fold refuses one."""
    seen_keys: list[PostKey] = []

    for one_event in history.events:
        if not isinstance(one_event, PostIntended):
            continue

        assert one_event.post_key not in seen_keys

        seen_keys.append(one_event.post_key)


def test_the_chat_token_list_is_the_eleven_steps_this_file_expects() -> None:
    """The chat-level token universe, transcribed by hand rather than read back."""
    sorted_tokens = sorted(CHAT_STEP_TOKENS)

    sorted_expected = sorted(EXPECTED_CHAT_STEP_TOKENS)

    assert sorted_tokens == sorted_expected

    assert len(CHAT_STEP_TOKENS) == 11


def test_the_chat_weight_table_covers_exactly_the_chat_tokens() -> None:
    """A weight with no token, or a token with no weight, means the two tables disagree."""
    weighted_names = sorted(CHAT_STEP_WEIGHTS)

    sorted_expected = sorted(EXPECTED_CHAT_STEP_TOKENS)

    assert weighted_names == sorted_expected

    for one_weight in CHAT_STEP_WEIGHTS.values():
        assert one_weight >= 1


WALK_WORKER_COUNTS = [0, 1, 2]

WALK_TEST_WORKER_IDS: list[str] = ["w-a", "w-b"]


def build_request_walk_state(state: RequestState, revision: int, worker_count: int) -> WalkState:
    """Return the walker's view of one request in one state tracking a number of workers."""
    tracked_ids: list[WorkerId] = []

    for index in range(worker_count):
        tracked_ids.append(make_worker_id(WALK_TEST_WORKER_IDS[index]))

    posted_revision = None

    if state == RequestState.POSTED:
        posted_revision = revision

    walk = WalkState(
        state=state,
        revision=revision,
        posted_revision=posted_revision,
        active_workers=tuple(tracked_ids),
    )

    return walk


def collect_request_token_universe() -> list[str]:
    """Return every request-level step the chat walk's table can offer anywhere."""
    collected: list[str] = []

    revisions = [1, 2, 3]

    for one_state in ALL_REQUEST_STATES:
        for one_revision in revisions:
            for one_count in WALK_WORKER_COUNTS:
                walk = build_request_walk_state(one_state, one_revision, one_count)

                offered = chat_request_step_tokens(walk)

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


@pytest.mark.parametrize("worker_count", WALK_WORKER_COUNTS)
@pytest.mark.parametrize("state", ALL_REQUEST_STATES)
def test_the_chat_request_table_offers_everything_the_single_walk_offers(
    state: RequestState, worker_count: int
) -> None:
    """The chat walk never withholds a request-level step the single-request walk allows."""
    walk = build_request_walk_state(state, 3, worker_count)

    inherited_tokens = legal_step_tokens(walk)

    offered_tokens = chat_request_step_tokens(walk)

    for one_token in inherited_tokens:
        assert one_token in offered_tokens


@pytest.mark.parametrize("state", ALL_REQUEST_STATES)
def test_the_stale_worker_failure_is_offered_only_to_a_live_amended_running_request(
    state: RequestState,
) -> None:
    """It needs a RUNNING request an amendment has moved on, still tracking a worker."""
    first_revision_walk = build_request_walk_state(state, 1, 1)

    first_revision_tokens = chat_request_step_tokens(first_revision_walk)

    assert "stale_worker_failed_retry" not in first_revision_tokens

    assert "stale_worker_failed_final" not in first_revision_tokens

    idle_walk = build_request_walk_state(state, 2, 0)

    idle_tokens = chat_request_step_tokens(idle_walk)

    assert "stale_worker_failed_retry" not in idle_tokens

    assert "stale_worker_failed_final" not in idle_tokens

    later_walk = build_request_walk_state(state, 2, 1)

    later_tokens = chat_request_step_tokens(later_walk)

    state_is_running = state == RequestState.RUNNING

    assert ("stale_worker_failed_retry" in later_tokens) == state_is_running

    assert ("stale_worker_failed_final" in later_tokens) == state_is_running


def refusing_draw(strategy: Any, label: Any = None) -> Any:
    """Stand in for Hypothesis' draw where the code under test must not draw anything.

    Args:
        strategy: The strategy the code tried to draw from, which is never used.
        label: Hypothesis' optional label, which is never used either.

    Raises:
        AssertionError: Always, because being called at all is the failure.
    """
    drew_anyway_message = f"the walk drew from {strategy} where it had no choice to make"

    raise AssertionError(drew_anyway_message)


@given(drawn=st.data())
def test_a_discarded_result_from_a_hedged_pair_always_names_one_of_the_two(
    drawn: DataObject,
) -> None:
    """The hedge loser is named every time, which is the fact the field was added to carry.

    ``ResultDiscarded.worker_id`` exists because a hedged pair produces two answers for one
    revision and the log could not say which of the two was thrown away. A walk that left it
    unnamed would build histories that record the race and not its loser, and no fold would
    catch it: the event is telemetry and changes nothing at all. So this is an equality on every
    draw rather than a floor over many.
    """
    hedged_walk = build_request_walk_state(RequestState.RUNNING, 1, 2)

    draw_function = cast(st.DrawFn, drawn.draw)

    named_worker_id = draw_discarding_worker(draw_function, hedged_walk)

    assert named_worker_id in hedged_walk.active_workers


@given(drawn=st.data())
def test_a_discarded_result_never_names_a_worker_the_request_is_not_tracking(
    drawn: DataObject,
) -> None:
    """A lone worker's discard names that worker or nobody, and never an invented id.

    A named worker the request had never been given would put a fact in the log that the rest of
    the log contradicts, and the unnamed half has to stay reachable because the field is optional
    and nothing else in the chat walk produces it.
    """
    lone_walk = build_request_walk_state(RequestState.RUNNING, 1, 1)

    draw_function = cast(st.DrawFn, drawn.draw)

    named_worker_id = draw_discarding_worker(draw_function, lone_walk)

    worker_is_live = named_worker_id in lone_walk.active_workers

    worker_is_unnamed = named_worker_id is None

    assert worker_is_live or worker_is_unnamed


def test_a_discarded_result_from_a_request_with_no_worker_draws_nothing_at_all() -> None:
    """With no worker to name there is no choice to make, so the walk makes none.

    The draw function here raises if it is called, which is what tells a short-circuit apart
    from a draw that happens to come back None.
    """
    idle_walk = build_request_walk_state(RequestState.QUEUED, 1, 0)

    draw_function = cast(st.DrawFn, refusing_draw)

    named_worker_id = draw_discarding_worker(draw_function, idle_walk)

    assert named_worker_id is None


@pytest.mark.parametrize("will_retry", [True, False])
def test_a_stale_worker_failure_decides_a_live_request_by_its_retry_flag(
    will_retry: bool,
) -> None:
    """WorkerFailed carries no revision guard, and this is what that means.

    A worker an amendment left behind reports against revision one while revision two is current.
    It is still a worker the request is tracking, so the report counts: it is the last one, so a
    retry sends the request back to the queue and a final failure ends it in FAILED. Part 1.5
    expected RUNNING for the final case, because the request then waited for a ``RequestFailed``
    that no longer exists; the route to FAILED is now this event and only this event.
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

    expected_state = RequestState.FAILED

    if will_retry:
        expected_state = RequestState.QUEUED

    assert next_state.requests[request_id].state == expected_state

    assert next_state.requests[request_id].revision == 2

    assert next_state.requests[request_id].active_workers == frozenset()


def test_a_stale_worker_failure_leaves_a_hedged_request_running() -> None:
    """With the hedge still live the retry flag decides nothing, whatever revision it names."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(
        build_worker_started(4, FIRST_REQUEST_ID, attempt=2, worker_id="worker-2", hedge=True)
    )

    events.append(build_request_amended(5, FIRST_REQUEST_ID, 2))

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].active_workers == frozenset({WORKER_ID, "worker-2"})

    stale = build_worker_failed(6, FIRST_REQUEST_ID, revision=1, will_retry=False)

    next_state = state.apply(stale)

    moved_request = next_state.requests[request_id]

    assert moved_request.state == RequestState.RUNNING

    assert moved_request.active_workers == frozenset({"worker-2"})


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


@slow_property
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


def ingest_many(count: int) -> list[Event]:
    """Return the events that deliver ``count`` messages, each at the seq the chat expects next."""
    collected: list[Event] = []

    for one_index in range(count):
        one_message = build_message(f"m-{one_index}", one_index)

        step_index = one_index + 1

        collected.append(build_message_received(step_index, one_message))

    return collected


def drive_request_to(events: list[Event], request_id: str, target: RequestState) -> list[Event]:
    """Append the events that carry one QUEUED request to one terminal or holding state.

    Args:
        events: The log so far, which is extended in place and returned.
        request_id: The request to drive, which must be QUEUED and tracking no worker.
        target: QUEUED, RUNNING, READY, POSTED, CANCELLED or FAILED.

    Returns:
        The same list, with the events appended.
    """
    index = len(events)

    if target == RequestState.QUEUED:
        return events

    if target == RequestState.CANCELLED:
        events.append(build_request_cancelled(index + 1, request_id))

        return events

    events.append(build_worker_started(index + 1, request_id))

    if target == RequestState.RUNNING:
        return events

    if target == RequestState.FAILED:
        events.append(build_worker_failed(index + 2, request_id, will_retry=False))

        return events

    events.append(build_result_ready(index + 2, request_id))

    if target == RequestState.READY:
        return events

    post_key = f"p-{request_id}"

    events.append(build_post_intended(index + 3, post_key, "full", request_id, 1))

    return events


def test_a_request_that_becomes_ready_holds_its_answer() -> None:
    """``results`` is how a READY request keeps the answer the outbox has not released yet."""
    events = ingest_and_create()

    answer = build_result_ready(4, FIRST_REQUEST_ID)

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(answer)

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.READY

    assert state.results == {request_id: answer}


def test_a_request_that_is_posted_lets_its_answer_go() -> None:
    """The answer is in the chat, so the chat no longer needs to hold it."""
    events = driven_to_posted()

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.POSTED

    assert state.results == {}


def test_a_restarting_amendment_throws_the_held_answer_away() -> None:
    """The question changed, so the answer to the old one must not survive to be posted."""
    events = driven_to_ready()

    events.append(build_request_amended(5, FIRST_REQUEST_ID, 2, mode="restart"))

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.QUEUED

    assert state.results == {}


def test_cancelling_a_ready_request_throws_the_held_answer_away() -> None:
    """Nothing is posted for a cancelled request, so nothing is kept for it either."""
    events = driven_to_ready()

    events.append(build_request_cancelled(5, FIRST_REQUEST_ID))

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.CANCELLED

    assert state.results == {}


def test_a_requeued_request_was_never_holding_an_answer_to_lose() -> None:
    """Requeuing a RUNNING request touches ``results`` not at all, rather than failing on it."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_request_requeued(4, FIRST_REQUEST_ID))

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.QUEUED

    assert state.requests[request_id].active_workers == frozenset()

    assert state.results == {}


def test_a_restarting_amendment_on_a_running_request_holds_nothing_to_throw_away() -> None:
    """The same removal rule, reached from the state that has no entry to remove."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_request_amended(4, FIRST_REQUEST_ID, 2, mode="restart"))

    state = folded(events)

    assert state.results == {}


def test_an_untracked_answer_does_not_replace_the_one_a_ready_request_holds() -> None:
    """A worker that lost the race must not overwrite the answer that won it.

    The rule is that a result is stored when a request *becomes* READY. A request that is already
    READY tracks no worker, so a second result is an untracked report, changes nothing about the
    request, and must change nothing about what it is holding either.
    """
    events = driven_to_ready()

    winning_answer = build_result_ready(4, FIRST_REQUEST_ID)

    losing_answer = build_result_ready(5, FIRST_REQUEST_ID, worker_id="worker-9")

    events.append(losing_answer)

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.READY

    assert state.results == {request_id: winning_answer}


def test_two_requests_hold_their_own_answers() -> None:
    """``results`` is keyed by request, so posting one does not release the other's answer."""
    events = ingest_many(2)

    first_request = build_request("r-a", 0, origin_message_id="m-0")

    events.append(build_request_created(3, first_request))

    second_request = build_request("r-b", 1, origin_message_id="m-1")

    events.append(build_request_created(4, second_request))

    events.append(build_worker_started(5, "r-a"))

    events.append(build_result_ready(6, "r-a"))

    events.append(build_worker_started(7, "r-b"))

    second_answer = build_result_ready(8, "r-b")

    events.append(second_answer)

    events.append(build_post_intended(9, "p-a", "full", "r-a", 1))

    state = folded(events)

    assert sorted(state.results) == [make_request_id("r-b")]

    assert state.results[make_request_id("r-b")] == second_answer


def test_a_request_depending_on_one_the_chat_never_created_is_a_state_error() -> None:
    """Intake drops unknown dependencies, so one in the log means the log disagrees with intake."""
    events = ingest_many(1)

    state = folded(events)

    orphan = build_request(
        FIRST_REQUEST_ID,
        0,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-nowhere"}),
    )

    with pytest.raises(StateError, match="never created"):
        state.apply(build_request_created(2, orphan))


@pytest.mark.parametrize(
    "target",
    [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED],
)
def test_a_request_depending_on_a_finished_request_is_a_state_error(
    target: RequestState,
) -> None:
    """Intake drops finished dependencies too, and all three ways of finishing count."""
    events = ingest_many(2)

    parent = build_request("r-parent", 0, origin_message_id="m-0")

    events.append(build_request_created(3, parent))

    events = drive_request_to(events, "r-parent", target)

    state = folded(events)

    assert state.requests[make_request_id("r-parent")].state == target

    child = build_request(
        "r-child",
        1,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-parent"}),
        origin_message_id="m-1",
    )

    step_index = len(events) + 1

    with pytest.raises(StateError, match="already finished"):
        state.apply(build_request_created(step_index, child))


def test_a_request_depending_on_one_that_did_not_arrive_first_is_a_state_error() -> None:
    """A question cannot refer back to one that had not been asked yet.

    Part 1.6 also ran this with the dependency at the *same* seq as the dependent, for a question
    that refers to one asked in the same breath. B1 makes a shared seq a ``StateError`` of its
    own and checks it first, so that case never reaches the dependency clause any more and is
    pinned by ``test_a_second_request_at_a_seq_another_request_already_holds_is_a_state_error``
    instead. The clause keeps its ``>=`` rather than narrowing to ``>``: the two now agree on
    every input a fold can reach, and the wider one is the one that states the rule.
    """
    dependency_seq = 2

    events = ingest_many(3)

    parent = build_request("r-parent", dependency_seq, origin_message_id=f"m-{dependency_seq}")

    events.append(build_request_created(4, parent))

    state = folded(events)

    child = build_request(
        "r-child",
        1,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-parent"}),
        origin_message_id="m-1",
    )

    with pytest.raises(StateError, match="is not earlier"):
        state.apply(build_request_created(5, child))


def test_a_request_depending_on_a_live_earlier_request_waits() -> None:
    """The positive half of all three dependency rules at once."""
    events = ingest_many(2)

    parent = build_request("r-parent", 0, origin_message_id="m-0")

    events.append(build_request_created(3, parent))

    child = build_request(
        "r-child",
        1,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-parent"}),
        origin_message_id="m-1",
    )

    events.append(build_request_created(4, child))

    state = folded(events)

    assert state.requests[make_request_id("r-child")].state == RequestState.WAITING

    assert state.requests[make_request_id("r-child")].depends_on == frozenset(
        {make_request_id("r-parent")}
    )


def test_a_dependency_may_name_a_request_that_is_still_only_queued() -> None:
    """Non-terminal is the rule, not "running": a queued dependency is a live dependency."""
    events = ingest_many(2)

    parent = build_request("r-parent", 0, origin_message_id="m-0")

    events.append(build_request_created(3, parent))

    state = folded(events)

    assert state.requests[make_request_id("r-parent")].state == RequestState.QUEUED

    child = build_request(
        "r-child",
        1,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-parent"}),
        origin_message_id="m-1",
    )

    next_state = state.apply(build_request_created(4, child))

    assert next_state.requests[make_request_id("r-child")].state == RequestState.WAITING


def build_chain_of_two(target: RequestState) -> ChatState:
    """Return a chat with one child waiting on one parent driven to the state given."""
    events = ingest_many(2)

    parent = build_request("r-parent", 0, origin_message_id="m-0")

    events.append(build_request_created(3, parent))

    child = build_request(
        "r-child",
        1,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-parent"}),
        origin_message_id="m-1",
    )

    events.append(build_request_created(4, child))

    events = drive_request_to(events, "r-parent", target)

    state = folded(events)

    return state


def build_cross_member_chain() -> list[Event]:
    """Return the log of a chat where one member's question waits on another member's.

    `build_request` hardwires one requester, and the point here is two different ones, so the
    pair is built through the shared builder instead. The parent is driven to RUNNING, which is
    where a quick take can happen at all.

    Returns:
        The events, with the parent RUNNING and the child WAITING on it.
    """
    events = ingest_many(2)

    parent = make_request(
        request_id="r-parent",
        chat_id=CHAT_ID,
        requester="bob",
        origin_message_id="m-0",
        seq=0,
        revision=1,
        spec=build_spec(),
        state=RequestState.QUEUED,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    events.append(build_request_created(3, parent))

    child = make_request(
        request_id="r-child",
        chat_id=CHAT_ID,
        requester="alice",
        origin_message_id="m-1",
        seq=1,
        revision=1,
        spec=build_spec(),
        state=RequestState.WAITING,
        depends_on=frozenset({"r-parent"}),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    events.append(build_request_created(4, child))

    events = drive_request_to(events, "r-parent", RequestState.RUNNING)

    return events


def test_a_quick_take_does_not_unblock_another_member_s_waiting_request() -> None:
    """A holding reply is not an answer, so it must not release whoever is waiting on one.

    This is the rule a demo leans on when one member's follow-up waits on another's long
    question: the deep request posts a quick take first, and if that counted as finishing, the
    follow-up would start while the question it builds on was still running. Two things are
    checked rather than one, because either alone would let it through: the `FastTakeReady`
    event, and the `fast` post that carries the take to the chat.
    """
    events = build_cross_member_chain()

    parent_id = make_request_id("r-parent")

    waiting = folded(events)

    assert unblockable(waiting) == ()

    events.append(build_fast_take_ready(len(events) + 1, request_id="r-parent"))

    after_the_take = folded(events)

    assert unblockable(after_the_take) == ()

    assert after_the_take.requests[parent_id].state == RequestState.RUNNING

    events.append(
        build_post_intended(
            len(events) + 1,
            post_key="r-parent:1:fast",
            part="fast",
            request_id="r-parent",
            revision=1,
        )
    )

    after_the_post = folded(events)

    assert unblockable(after_the_post) == (), "a posted quick take released a waiting request"

    assert after_the_post.requests[parent_id].state == RequestState.RUNNING

    events.append(build_result_ready(len(events) + 1, "r-parent"))

    events.append(
        build_post_intended(
            len(events) + 1,
            post_key="p-r-parent",
            part="full",
            request_id="r-parent",
            revision=1,
        )
    )

    after_the_answer = folded(events)

    assert after_the_answer.requests[parent_id].state == RequestState.POSTED

    assert unblockable(after_the_answer) == ("r-child",)


def test_a_chat_with_nothing_waiting_has_nothing_to_unblock() -> None:
    """``unblockable`` reports, so an empty chat and a busy one with no WAITING both report none."""
    assert unblockable(empty(make_chat_id(CHAT_ID))) == ()

    assert unblockable(folded(ingest_and_create())) == ()


@pytest.mark.parametrize(
    "target",
    [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED],
)
def test_a_waiting_request_becomes_unblockable_when_its_dependency_finishes(
    target: RequestState,
) -> None:
    """A dependency is cleared by finishing, and all three ways of finishing clear it.

    The three routes are listed separately in the requirement and they are reached by three
    different events, so a rule that only looked for POSTED would hold a request waiting for
    ever on one that was cancelled or that ran out of retries.
    """
    state = build_chain_of_two(target)

    assert state.requests[make_request_id("r-parent")].state == target

    assert unblockable(state) == (make_request_id("r-child"),)


@pytest.mark.parametrize(
    "target",
    [RequestState.QUEUED, RequestState.RUNNING, RequestState.READY],
)
def test_a_waiting_request_stays_blocked_while_its_dependency_is_live(
    target: RequestState,
) -> None:
    """Every non-terminal state leaves the dependency outstanding, READY included."""
    state = build_chain_of_two(target)

    assert state.requests[make_request_id("r-parent")].state == target

    assert unblockable(state) == ()


@pytest.mark.parametrize(
    "target",
    [
        RequestState.QUEUED,
        RequestState.RUNNING,
        RequestState.READY,
    ],
)
def test_unblocking_a_request_whose_dependency_is_still_live_is_a_state_error(
    target: RequestState,
) -> None:
    """The move SPEC section 4 draws is conditional, and this layer is the only one that can see it.

    ``state_machine`` is handed one request and queues whatever it is given, so without this check
    nothing anywhere enforced "WAITING, last dependency posted, QUEUED" — the one dependency
    transition the spec actually draws.
    """
    state = build_chain_of_two(target)

    event = build_request_unblocked(9, "r-child")

    with pytest.raises(StateError, match="dependencies have not all finished"):
        state.apply(event)


def test_unblocking_a_request_that_is_not_waiting_is_still_an_illegal_transition() -> None:
    """The dependency check does not usurp the state machine's judgement about the state.

    An unblock aimed at a request that is not waiting is a rejected move, not a dependency
    problem, so it must keep raising what it always raised.
    """
    events = ingest_many(1)

    queued = build_request("r-queued", 0, origin_message_id="m-0")

    events.append(build_request_created(2, queued))

    state = folded(events)

    event = build_request_unblocked(3, "r-queued")

    with pytest.raises(IllegalTransition):
        state.apply(event)


def test_a_request_waiting_on_two_is_unblockable_only_once_both_have_finished() -> None:
    """ "All terminal" is the rule, so one finished dependency out of two is not enough."""
    events = ingest_many(3)

    first_parent = build_request("r-p1", 0, origin_message_id="m-0")

    events.append(build_request_created(4, first_parent))

    second_parent = build_request("r-p2", 1, origin_message_id="m-1")

    events.append(build_request_created(5, second_parent))

    child = build_request(
        "r-child",
        2,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-p1", "r-p2"}),
        origin_message_id="m-2",
    )

    events.append(build_request_created(6, child))

    events.append(build_request_cancelled(7, "r-p1"))

    half_state = folded(events)

    assert unblockable(half_state) == ()

    events.append(build_request_cancelled(8, "r-p2"))

    whole_state = folded(events)

    assert unblockable(whole_state) == (make_request_id("r-child"),)


def test_two_requests_freed_by_one_dependency_are_reported_in_seq_order() -> None:
    """The order is the order they were asked in, which is what the outbox releases by.

    The two children are created in the reverse of their arrival order, so a helper that
    reported them in creation order rather than in ``seq`` order would answer the other way round.
    """
    events = ingest_many(3)

    parent = build_request("r-p", 0, origin_message_id="m-0")

    events.append(build_request_created(4, parent))

    later_child = build_request(
        "r-later",
        2,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-p"}),
        origin_message_id="m-2",
    )

    events.append(build_request_created(5, later_child))

    earlier_child = build_request(
        "r-earlier",
        1,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-p"}),
        origin_message_id="m-1",
    )

    events.append(build_request_created(6, earlier_child))

    events.append(build_request_cancelled(7, "r-p"))

    state = folded(events)

    expected_order = (make_request_id("r-earlier"), make_request_id("r-later"))

    assert unblockable(state) == expected_order


def test_an_unblocked_request_is_no_longer_reported_as_unblockable() -> None:
    """The helper reports what the actor has still to do, so emitting the event takes it off."""
    state = build_chain_of_two(RequestState.CANCELLED)

    assert unblockable(state) == (make_request_id("r-child"),)

    step_index = state.version + 1

    next_state = state.apply(build_request_unblocked(step_index, "r-child"))

    assert unblockable(next_state) == ()


def test_a_chat_with_nothing_running_has_nothing_to_requeue() -> None:
    """``requeue_on_recovery`` reports the RUNNING requests, of which there may be none."""
    assert requeue_on_recovery(empty(make_chat_id(CHAT_ID))) == ()

    assert requeue_on_recovery(folded(ingest_and_create())) == ()


def test_requeue_on_recovery_names_exactly_the_running_requests() -> None:
    """A crash loses the workers of exactly the running requests and of no others."""
    events = ingest_many(3)

    running = build_request("r-running", 0, origin_message_id="m-0")

    events.append(build_request_created(4, running))

    ready = build_request("r-ready", 1, origin_message_id="m-1")

    events.append(build_request_created(5, ready))

    queued = build_request("r-queued", 2, origin_message_id="m-2")

    events.append(build_request_created(6, queued))

    events.append(build_worker_started(7, "r-running"))

    events.append(build_worker_started(8, "r-ready"))

    events.append(build_result_ready(9, "r-ready"))

    state = folded(events)

    assert requeue_on_recovery(state) == (make_request_id("r-running"),)


def test_requeue_on_recovery_reports_running_requests_in_seq_order() -> None:
    """Two running requests come back in the order they were asked, not the order they started."""
    events = ingest_many(2)

    later = build_request("r-later", 1, origin_message_id="m-1")

    events.append(build_request_created(3, later))

    earlier = build_request("r-earlier", 0, origin_message_id="m-0")

    events.append(build_request_created(4, earlier))

    events.append(build_worker_started(5, "r-later"))

    events.append(build_worker_started(6, "r-earlier"))

    state = folded(events)

    expected_order = (make_request_id("r-earlier"), make_request_id("r-later"))

    assert requeue_on_recovery(state) == expected_order


def test_requeue_on_recovery_names_a_hedged_request_once() -> None:
    """It reports requests, not workers, so a hedged pair is still one request to re-queue."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(
        build_worker_started(4, FIRST_REQUEST_ID, attempt=2, worker_id="worker-2", hedge=True)
    )

    state = folded(events)

    assert requeue_on_recovery(state) == (make_request_id(FIRST_REQUEST_ID),)


def test_the_fold_does_not_de_duplicate_by_event_id() -> None:
    """Event ids are unique by construction at the store, so the projection does not check them.

    This is a recorded decision rather than an oversight: the store's ``event_id UNIQUE`` column
    is where a repeat is refused, and a second check here would be a rule stated twice in two
    layers that cannot both be reached. What the fold refuses instead is the *content* being
    impossible - a message delivered twice, a post key used twice - which is why the two events
    below differ only in what they say and not in their ids.
    """
    events = ingest_and_create()

    state = folded(events)

    first_tool_call = build_tool_called(3, FIRST_REQUEST_ID)

    second_tool_call = build_tool_called(3, FIRST_REQUEST_ID)

    assert first_tool_call.event_id == second_tool_call.event_id

    once_state = state.apply(first_tool_call)

    twice_state = once_state.apply(second_tool_call)

    assert twice_state.version == state.version + 2


def test_a_hedged_pair_counts_as_two_attempts_and_two_live_workers() -> None:
    """A hedge is a second attempt on the same revision, which is what the attempt count counts."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_worker_started(4, FIRST_REQUEST_ID, attempt=2, worker_id="w-2", hedge=True))

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.RUNNING

    assert state.requests[request_id].active_workers == frozenset({WORKER_ID, "w-2"})

    assert state.attempts[request_id] == 2


def test_the_winner_of_a_hedged_pair_ends_the_race_for_both() -> None:
    """One answer is the answer, and the loser's late report then changes nothing at all."""
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_worker_started(4, FIRST_REQUEST_ID, attempt=2, worker_id="w-2", hedge=True))

    winning_answer = build_result_ready(5, FIRST_REQUEST_ID, worker_id="w-2")

    events.append(winning_answer)

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.READY

    assert state.requests[request_id].active_workers == frozenset()

    assert state.results == {request_id: winning_answer}

    loser_report = build_worker_failed(6, FIRST_REQUEST_ID, will_retry=True)

    next_state = state.apply(loser_report)

    assert next_state.requests[request_id] == state.requests[request_id]

    assert next_state.results == state.results


def test_a_steer_that_races_a_result_through_the_fold_leaves_the_answer_standing() -> None:
    """The amendment reaches the worker, the worker answers, and the steer arrives again late.

    This is the race the actor has to survive on a real chat: two messages about one request
    cross, and whichever of the two lands second must not undo the other. The late steer comes
    from a worker the request has already dropped, so it is an untracked report and changes
    nothing - not the state, not the revision, and not the held answer.
    """
    events = ingest_and_create()

    events.append(build_worker_started(3, FIRST_REQUEST_ID))

    events.append(build_request_amended(4, FIRST_REQUEST_ID, 2, mode="steer"))

    answer = build_result_ready(5, FIRST_REQUEST_ID, revision=2)

    events.append(answer)

    state = folded(events)

    request_id = make_request_id(FIRST_REQUEST_ID)

    assert state.requests[request_id].state == RequestState.READY

    assert state.requests[request_id].revision == 2

    assert state.results == {request_id: answer}

    late_steer_arguments = build_base(6)

    late_steer = make_worker_steered(
        **late_steer_arguments,
        request_id=FIRST_REQUEST_ID,
        revision=2,
        worker_id=WORKER_ID,
    )

    next_state = state.apply(late_steer)

    assert next_state.requests[request_id] == state.requests[request_id]

    assert next_state.results == state.results

    assert next_state.version == state.version + 1


@slow_property
@given(history=DEPENDENCY_CHAIN_HISTORIES, drawn=st.data())
def test_folding_a_split_dependency_chain_matches_folding_it_whole(
    history: ChatHistory, drawn: DataObject
) -> None:
    """The split property over the histories that clear a dependency three different ways."""
    event_count = len(history.events)

    cut_points = st.integers(min_value=0, max_value=event_count)

    cut = drawn.draw(cut_points)

    check_fold_split(history.chat_id, history.events, cut)


@slow_property
@given(history=OUT_OF_ORDER_HISTORIES, drawn=st.data())
def test_folding_a_split_out_of_order_history_matches_folding_it_whole(
    history: ChatHistory, drawn: DataObject
) -> None:
    """The split property over the histories whose requests arrive in the reverse of their order.

    Part 1.5's two split properties could not see a sorting bug, because both sides of the split
    sort or neither does. What makes them see it now is this strategy plus the rising-seq claim
    ``check_fold_split`` makes about each state it builds.
    """
    event_count = len(history.events)

    cut_points = st.integers(min_value=0, max_value=event_count)

    cut = drawn.draw(cut_points)

    check_fold_split(history.chat_id, history.events, cut)


@slow_property
@given(DEPENDENCY_CHAIN_HISTORIES)
def test_a_dependency_chain_history_folds_to_the_facts_the_walk_recorded(
    history: ChatHistory,
) -> None:
    """The same facts check over the forced chains, which also reach every terminal state."""
    state = check_history_facts(history)

    reached_states: list[RequestState] = []

    for one_request in state.requests.values():
        if one_request.state not in reached_states:
            reached_states.append(one_request.state)

    assert RequestState.POSTED in reached_states

    assert RequestState.CANCELLED in reached_states

    assert RequestState.FAILED in reached_states


@slow_property
@given(OUT_OF_ORDER_HISTORIES)
def test_an_out_of_order_history_really_creates_requests_out_of_seq_order(
    history: ChatHistory,
) -> None:
    """The strategy's whole purpose, asserted rather than assumed.

    A generator that quietly stopped producing out-of-order creations would leave every ordering
    test passing and prove nothing, which is exactly what part 1.5 measured. So the claim that
    the creation order differs from the arrival order is itself a claim under test.
    """
    state = check_history_facts(history)

    creation_order = list(history.request_ids)

    arrival_order = list(state.request_order)

    assert len(creation_order) >= 2

    assert creation_order != arrival_order


@slow_property
@given(OUT_OF_ORDER_HISTORIES)
def test_an_out_of_order_history_still_leaves_the_arrival_order_rising(
    history: ChatHistory,
) -> None:
    """Whatever order the creations arrive in, the order the fold keeps rises by seq."""
    state = fold(history.chat_id, history.events)

    assert_order_rises_by_seq(state)


def build_intake_decided_over(index: int, message_ids: tuple[str, ...]) -> IntakeDecided:
    """Return a decision that settles every message in one burst at once."""
    decision = make_intake_decision(
        kind="new",
        target_request_id=None,
        standalone_question="what is the price of NVDA",
        tickers=("NVDA",),
        depends_on=frozenset(),
        cost_class="quick",
        confidence="high",
    )

    arguments = build_base(index)

    event = make_intake_decided(
        **arguments,
        message_ids=message_ids,
        decision=decision,
        source="rule",
        model_call_id=None,
    )

    return event


def test_an_empty_chat_has_settled_no_messages_and_holds_no_pending_posts() -> None:
    """Both new indexes start empty, like every other index on an empty chat."""
    state = empty(make_chat_id(CHAT_ID))

    assert state.settled_messages == frozenset()

    assert state.pending_in_order == ()


def test_a_decision_settles_every_message_in_its_burst() -> None:
    """A burst is settled as a unit, which is what makes it a burst rather than three messages."""
    state = empty(make_chat_id(CHAT_ID))

    state = state.apply(build_message_received(1, build_message(FIRST_MESSAGE_ID, 0)))

    state = state.apply(build_message_received(2, build_message("m-1", 1)))

    state = state.apply(build_message_received(3, build_message("m-2", 2)))

    decision = build_intake_decided_over(4, (FIRST_MESSAGE_ID, "m-1", "m-2"))

    state = state.apply(decision)

    assert state.settled_messages == frozenset([FIRST_MESSAGE_ID, "m-1", "m-2"])


def test_settling_one_message_keeps_every_message_already_settled() -> None:
    """The set accumulates, which nothing else in the suite pins.

    Measured on the mapping this field used to be and again on the set: a handler that keeps only
    the ids its own event names passes every other test in this file, in ``test_policy`` and in
    the outbox properties. What it costs is an ack -- a message that settled in an earlier event
    reads as undecided again, so every later request's ack is held for the full ``ack_wait_s``.
    """
    state = empty(make_chat_id(CHAT_ID))

    state = state.apply(build_message_received(1, build_message(FIRST_MESSAGE_ID, 0)))

    state = state.apply(build_message_received(2, build_message("m-1", 1)))

    state = state.apply(build_chatter_ignored(3))

    assert state.settled_messages == frozenset([FIRST_MESSAGE_ID])

    state = state.apply(build_intake_decided_over(4, ("m-1",)))

    assert state.settled_messages == frozenset([FIRST_MESSAGE_ID, "m-1"])


def test_ignored_chatter_settles_the_message_it_names() -> None:
    """Staying quiet on purpose is a decision, so the message settles rather than stays waiting."""
    state = empty(make_chat_id(CHAT_ID))

    state = state.apply(build_message_received(1, build_message(FIRST_MESSAGE_ID, 0)))

    ignored = build_chatter_ignored(2)

    state = state.apply(ignored)

    assert state.settled_messages == frozenset([FIRST_MESSAGE_ID])


def test_deciding_twice_about_one_message_settles_it_once() -> None:
    """Intake deciding again adds nothing: the set already holds the answer to the only question.

    The field was a mapping of settled times until part B1, and its own handler had a rule for
    this case, keeping the earlier time. Nothing ever read a time -- the release policy asks only
    whether an id is in here -- so the case is now the set's own idempotence and the rule is gone.
    """
    state = empty(make_chat_id(CHAT_ID))

    state = state.apply(build_message_received(1, build_message(FIRST_MESSAGE_ID, 0)))

    first_decision = build_intake_decided_over(2, (FIRST_MESSAGE_ID,))

    state = state.apply(first_decision)

    second_decision = build_intake_decided_over(3, (FIRST_MESSAGE_ID,))

    state = state.apply(second_decision)

    assert second_decision.at > first_decision.at

    assert state.settled_messages == frozenset([FIRST_MESSAGE_ID])

    assert state.version == 3


def test_a_collected_burst_settles_nothing_on_its_own() -> None:
    """Closing a debounce window is not a decision about what the messages are."""
    state = empty(make_chat_id(CHAT_ID))

    state = state.apply(build_message_received(1, build_message(FIRST_MESSAGE_ID, 0)))

    state = state.apply(build_burst_collected(2))

    assert state.settled_messages == frozenset()

    assert state.version == 2


def test_pending_posts_come_out_in_the_order_their_intentions_were_appended() -> None:
    """The outbox sends in the order it decided to post, not the order a mapping iterates."""
    state = empty(make_chat_id(CHAT_ID))

    state = state.apply(build_post_intended(1, "k-first"))

    state = state.apply(build_post_intended(2, "k-second"))

    state = state.apply(build_post_intended(3, "k-third"))

    ordered_keys: list[str] = []

    for one_post in state.pending_in_order:
        ordered_keys.append(one_post.post_key)

    assert ordered_keys == ["k-first", "k-second", "k-third"]


def test_confirming_a_post_in_the_middle_leaves_the_rest_in_order() -> None:
    """A confirmation deletes one key from a copy, so it must not disturb the others' order."""
    state = empty(make_chat_id(CHAT_ID))

    state = state.apply(build_post_intended(1, "k-first"))

    state = state.apply(build_post_intended(2, "k-second"))

    state = state.apply(build_post_intended(3, "k-third"))

    state = state.apply(build_post_confirmed(4, "k-second", "platform-2"))

    remaining_keys: list[str] = []

    for one_post in state.pending_in_order:
        remaining_keys.append(one_post.post_key)

    assert remaining_keys == ["k-first", "k-third"]


def test_a_post_intended_after_a_confirmation_goes_to_the_back() -> None:
    """Append order is intention order, so a later post never jumps an earlier pending one."""
    state = empty(make_chat_id(CHAT_ID))

    state = state.apply(build_post_intended(1, "k-first"))

    state = state.apply(build_post_confirmed(2, "k-first", "platform-1"))

    state = state.apply(build_post_intended(3, "k-second"))

    state = state.apply(build_post_intended(4, "k-third"))

    ordered_keys: list[str] = []

    for one_post in state.pending_in_order:
        ordered_keys.append(one_post.post_key)

    assert ordered_keys == ["k-second", "k-third"]
