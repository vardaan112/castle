"""Independent tests for the request state machine.

The tables in the first half of this file were transcribed by hand from the rule table in the
Part 1.6 requirement, which supersedes 1.4's wherever the two differ: ``active_workers``, the hedge
rows and ``RequestRequeued`` are 1.6's and appear in no earlier statement of the rules. Nothing
here reads ``TRANSITIONS`` to decide what to expect, so a disagreement between this file and
``state_machine.py`` is a real disagreement about the spec rather than a tautology. The two
tables are deliberately separate statements:
``IDLE_MATRIX`` and ``BUSY_MATRIX`` say what one canonical event of each type does in each
state, and ``EXPECTED_LEGAL_PAIRS`` says which keys the transition table itself must hold.
Neither is derived from the other.

There are two matrices rather than one because a cell's answer is no longer a function of
``(state, event type)`` alone. Three of the event types are reports from a worker, and whether the
request is *tracking* that worker decides the answer: an untracked report changes nothing in all
seven states, while the same event from a tracked worker is a move in RUNNING and refused
everywhere else. ``IDLE_MATRIX`` is the whole seven-by-twenty-three grid for a request tracking
nothing, which is the shape every created request and every finished request has.
``BUSY_MATRIX`` is the four live states for a request tracking the one worker the canonical
events come from.

What neither matrix can pin is the part of an answer that depends on *how many* workers remain:
``(RUNNING, ResultReady)`` lands in READY, RUNNING or QUEUED and ``(RUNNING, WorkerFailed)`` in
RUNNING, QUEUED or FAILED, according to the size of the worker set and, for a failure, the retry
flag. Those are scripted below, one test per outcome, as are the hedge rules, the mis-routed
event, the steer that races a result and the requeue.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast, get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import DataObject
from pydantic import ValidationError

from chatagent.domain.errors import DomainError, IllegalTransition
from chatagent.domain.events import (
    EVENT_TYPE_NAMES,
    FIRST_CHUNK_INDEX,
    MIN_CHUNK_COUNT,
    AmendMode,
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
    PostPart,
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
from chatagent.domain.fields import evolve
from chatagent.domain.ids import make_worker_id
from chatagent.domain.requests import Request, RequestSpec, RequestState
from chatagent.domain.state_machine import (
    CHAT_EVENTS,
    REQUEST_EVENTS,
    TELEMETRY_EVENTS,
    TRANSITIONS,
    create,
    transition,
)
from tests.builders import (
    make_amend_rejected,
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
from tests.histories import (
    LEGAL_HISTORIES,
    POSTING_HISTORIES,
    HistoryContext,
    LegalHistory,
    WalkState,
    draw_progress_step,
    draw_unchanged_step,
    legal_step_tokens,
)
from tests.strategies import EVENTS, REQUESTS

ALL_STATES: list[RequestState] = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
    RequestState.POSTED,
    RequestState.CANCELLED,
    RequestState.FAILED,
]

NON_TERMINAL_STATES: list[RequestState] = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
]

TERMINAL_STATES: list[RequestState] = [
    RequestState.POSTED,
    RequestState.CANCELLED,
    RequestState.FAILED,
]

EXPECTED_EVENT_TYPE_COUNT = 23
"""How many concrete event classes the union holds, which part 7.2 took from 22 to 23."""

EXPECTED_EVENT_TYPE_NAMES: list[str] = [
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

EXPECTED_CHAT_EVENT_NAMES: list[str] = [
    "MessageReceived",
    "BurstCollected",
    "IntakeDecided",
    "PostConfirmed",
    "PostFailed",
    "ChatterIgnored",
    "ClarificationAsked",
    "ClarificationAnswered",
    "ClarificationExpired",
]

EXPECTED_TELEMETRY_EVENT_NAMES: list[str] = ["ToolCalled", "ResultDiscarded", "FastTakeReady"]

EXPECTED_WORKER_REPORT_EVENT_NAMES: list[str] = ["ResultReady", "WorkerFailed", "WorkerSteered"]

NON_FULL_POST_PARTS: list[str] = ["ack", "cancel_ack", "status", "fast", "clarify", "apology"]

ExpectationKind = Literal["value_error", "illegal", "unchanged", "moves", "posts"]

WORKER_ID = "worker-1"

HEDGE_WORKER_ID = "worker-2"

ONE_WORKER: frozenset[str] = frozenset({WORKER_ID})

NO_WORKERS: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Expected:
    """What one ``(state, event type)`` cell of the matrix must produce.

    ``workers`` is the set of workers the cell must leave live on the request, and ``None`` means
    the cell leaves them exactly as they were. It exists because 1.6 made the worker set part of
    every answer: a result clears it, a cancel clears it, a first start fills it and an unblock
    does not touch it, and a cell that got the state right and the worker set wrong would be a
    request the actor then hedges or cancels against a worker that is gone.
    """

    kind: ExpectationKind

    state: RequestState | None

    revision_delta: int

    spec_replaced: bool

    workers: frozenset[str] | None = None


VALUE_ERROR = Expected(kind="value_error", state=None, revision_delta=0, spec_replaced=False)

ILLEGAL = Expected(kind="illegal", state=None, revision_delta=0, spec_replaced=False)

UNCHANGED = Expected(kind="unchanged", state=None, revision_delta=0, spec_replaced=False)

UNBLOCKS_TO_QUEUED = Expected(
    kind="moves", state=RequestState.QUEUED, revision_delta=0, spec_replaced=False, workers=None
)

REQUEUES_TO_QUEUED = Expected(
    kind="moves",
    state=RequestState.QUEUED,
    revision_delta=0,
    spec_replaced=False,
    workers=NO_WORKERS,
)

STARTS_RUNNING = Expected(
    kind="moves",
    state=RequestState.RUNNING,
    revision_delta=0,
    spec_replaced=False,
    workers=ONE_WORKER,
)

MOVES_TO_READY = Expected(
    kind="moves",
    state=RequestState.READY,
    revision_delta=0,
    spec_replaced=False,
    workers=NO_WORKERS,
)

MOVES_TO_CANCELLED = Expected(
    kind="moves",
    state=RequestState.CANCELLED,
    revision_delta=0,
    spec_replaced=False,
    workers=NO_WORKERS,
)

MOVES_TO_FAILED = Expected(
    kind="moves",
    state=RequestState.FAILED,
    revision_delta=0,
    spec_replaced=False,
    workers=NO_WORKERS,
)

AMEND_STAYS_WAITING = Expected(
    kind="moves", state=RequestState.WAITING, revision_delta=1, spec_replaced=True, workers=None
)

AMEND_STAYS_QUEUED = Expected(
    kind="moves", state=RequestState.QUEUED, revision_delta=1, spec_replaced=True, workers=None
)

POSTS_FULL = Expected(
    kind="posts",
    state=RequestState.POSTED,
    revision_delta=0,
    spec_replaced=False,
    workers=NO_WORKERS,
)


def expectation_for_every_state(expectation: Expected) -> dict[RequestState, Expected]:
    """Return one expectation repeated once for each of the seven states."""
    table: dict[RequestState, Expected] = {}

    for one_state in ALL_STATES:
        table[one_state] = expectation

    return table


def expectation_for_live_states(expectation: Expected) -> dict[RequestState, Expected]:
    """Return one expectation repeated once for each state a request has not finished in."""
    table: dict[RequestState, Expected] = {}

    for one_state in NON_TERMINAL_STATES:
        table[one_state] = expectation

    return table


IDLE_MATRIX_BY_EVENT_TYPE: dict[str, dict[RequestState, Expected]] = {
    "MessageReceived": expectation_for_every_state(VALUE_ERROR),
    "BurstCollected": expectation_for_every_state(VALUE_ERROR),
    "IntakeDecided": expectation_for_every_state(VALUE_ERROR),
    "PostConfirmed": expectation_for_every_state(VALUE_ERROR),
    "PostFailed": expectation_for_every_state(VALUE_ERROR),
    "ChatterIgnored": expectation_for_every_state(VALUE_ERROR),
    "ClarificationAsked": expectation_for_every_state(VALUE_ERROR),
    "ClarificationAnswered": expectation_for_every_state(VALUE_ERROR),
    "ClarificationExpired": expectation_for_every_state(VALUE_ERROR),
    "ToolCalled": expectation_for_every_state(UNCHANGED),
    "FastTakeReady": expectation_for_every_state(UNCHANGED),
    "ResultDiscarded": expectation_for_every_state(UNCHANGED),
    "RequestCreated": expectation_for_every_state(ILLEGAL),
    "WorkerSteered": expectation_for_every_state(UNCHANGED),
    "WorkerFailed": expectation_for_every_state(UNCHANGED),
    "ResultReady": expectation_for_every_state(UNCHANGED),
    "RequestAmended": {
        RequestState.WAITING: AMEND_STAYS_WAITING,
        RequestState.QUEUED: AMEND_STAYS_QUEUED,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "AmendRejected": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: UNCHANGED,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "RequestCancelled": {
        RequestState.WAITING: MOVES_TO_CANCELLED,
        RequestState.QUEUED: MOVES_TO_CANCELLED,
        RequestState.RUNNING: MOVES_TO_CANCELLED,
        RequestState.READY: MOVES_TO_CANCELLED,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "RequestUnblocked": {
        RequestState.WAITING: UNBLOCKS_TO_QUEUED,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "RequestRequeued": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: REQUEUES_TO_QUEUED,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "WorkerStarted": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: STARTS_RUNNING,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "PostIntended": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: POSTS_FULL,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
}

BUSY_MATRIX_BY_EVENT_TYPE: dict[str, dict[RequestState, Expected]] = {
    "MessageReceived": expectation_for_live_states(VALUE_ERROR),
    "BurstCollected": expectation_for_live_states(VALUE_ERROR),
    "IntakeDecided": expectation_for_live_states(VALUE_ERROR),
    "PostConfirmed": expectation_for_live_states(VALUE_ERROR),
    "PostFailed": expectation_for_live_states(VALUE_ERROR),
    "ChatterIgnored": expectation_for_live_states(VALUE_ERROR),
    "ClarificationAsked": expectation_for_live_states(VALUE_ERROR),
    "ClarificationAnswered": expectation_for_live_states(VALUE_ERROR),
    "ClarificationExpired": expectation_for_live_states(VALUE_ERROR),
    "ToolCalled": expectation_for_live_states(UNCHANGED),
    "FastTakeReady": expectation_for_live_states(UNCHANGED),
    "ResultDiscarded": expectation_for_live_states(UNCHANGED),
    "RequestCreated": expectation_for_live_states(ILLEGAL),
    "WorkerStarted": expectation_for_live_states(ILLEGAL),
    "RequestAmended": {
        RequestState.WAITING: AMEND_STAYS_WAITING,
        RequestState.QUEUED: AMEND_STAYS_QUEUED,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: ILLEGAL,
    },
    "AmendRejected": expectation_for_live_states(ILLEGAL),
    "RequestCancelled": expectation_for_live_states(MOVES_TO_CANCELLED),
    "RequestUnblocked": {
        RequestState.WAITING: UNBLOCKS_TO_QUEUED,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: ILLEGAL,
    },
    "RequestRequeued": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: REQUEUES_TO_QUEUED,
        RequestState.READY: ILLEGAL,
    },
    "WorkerSteered": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: UNCHANGED,
        RequestState.READY: ILLEGAL,
    },
    "WorkerFailed": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: REQUEUES_TO_QUEUED,
        RequestState.READY: ILLEGAL,
    },
    "ResultReady": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: MOVES_TO_READY,
        RequestState.READY: ILLEGAL,
    },
    "PostIntended": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: POSTS_FULL,
    },
}


def build_matrix_expectations(
    per_type: dict[str, dict[RequestState, Expected]], states: list[RequestState]
) -> dict[tuple[RequestState, str], Expected]:
    """Return one matrix, keyed by state and event type name, over the states given."""
    table: dict[tuple[RequestState, str], Expected] = {}

    for one_type in EXPECTED_EVENT_TYPE_NAMES:
        per_state = per_type[one_type]

        for one_state in states:
            one_expectation = per_state[one_state]

            table[(one_state, one_type)] = one_expectation

    return table


IDLE_MATRIX: dict[tuple[RequestState, str], Expected] = build_matrix_expectations(
    IDLE_MATRIX_BY_EVENT_TYPE, ALL_STATES
)

BUSY_MATRIX: dict[tuple[RequestState, str], Expected] = build_matrix_expectations(
    BUSY_MATRIX_BY_EVENT_TYPE, NON_TERMINAL_STATES
)

EXPECTED_LEGAL_PAIRS: list[tuple[RequestState, str]] = [
    (RequestState.WAITING, "RequestUnblocked"),
    (RequestState.WAITING, "RequestAmended"),
    (RequestState.WAITING, "RequestCancelled"),
    (RequestState.QUEUED, "WorkerStarted"),
    (RequestState.QUEUED, "RequestAmended"),
    (RequestState.QUEUED, "RequestCancelled"),
    (RequestState.RUNNING, "WorkerStarted"),
    (RequestState.RUNNING, "WorkerSteered"),
    (RequestState.RUNNING, "ResultReady"),
    (RequestState.RUNNING, "WorkerFailed"),
    (RequestState.RUNNING, "RequestRequeued"),
    (RequestState.RUNNING, "RequestAmended"),
    (RequestState.RUNNING, "RequestCancelled"),
    (RequestState.READY, "RequestAmended"),
    (RequestState.READY, "RequestCancelled"),
    (RequestState.READY, "PostIntended"),
    (RequestState.POSTED, "AmendRejected"),
    (RequestState.POSTED, "PostIntended"),
]

LEGAL_AMEND_MODES_BY_STATE: dict[RequestState, list[str]] = {
    RequestState.WAITING: ["in_place"],
    RequestState.QUEUED: ["in_place"],
    RequestState.RUNNING: ["steer", "restart"],
    RequestState.READY: ["restart"],
    RequestState.POSTED: [],
    RequestState.CANCELLED: [],
    RequestState.FAILED: [],
}

ALL_AMEND_MODES: list[str] = list(get_args(AmendMode))

AMEND_TARGET_STATES: dict[tuple[RequestState, str], RequestState] = {
    (RequestState.WAITING, "in_place"): RequestState.WAITING,
    (RequestState.QUEUED, "in_place"): RequestState.QUEUED,
    (RequestState.RUNNING, "steer"): RequestState.RUNNING,
    (RequestState.RUNNING, "restart"): RequestState.QUEUED,
    (RequestState.READY, "restart"): RequestState.QUEUED,
}

AMEND_TARGET_WORKERS: dict[tuple[RequestState, str], frozenset[str]] = {
    (RequestState.WAITING, "in_place"): ONE_WORKER,
    (RequestState.QUEUED, "in_place"): ONE_WORKER,
    (RequestState.RUNNING, "steer"): ONE_WORKER,
    (RequestState.RUNNING, "restart"): NO_WORKERS,
    (RequestState.READY, "restart"): NO_WORKERS,
}


def build_illegal_amend_cases() -> list[tuple[RequestState, str]]:
    """Return every ``(state, mode)`` pair the rule table does not allow an amendment in."""
    cases: list[tuple[RequestState, str]] = []

    for one_state in ALL_STATES:
        legal_modes = LEGAL_AMEND_MODES_BY_STATE[one_state]

        for one_mode in ALL_AMEND_MODES:
            if one_mode in legal_modes:
                continue

            cases.append((one_state, one_mode))

    return cases


ILLEGAL_AMEND_CASES: list[tuple[RequestState, str]] = build_illegal_amend_cases()


def build_legal_amend_cases() -> list[tuple[RequestState, str, RequestState]]:
    """Return every allowed ``(state, mode)`` pair beside the state the amendment lands in."""
    cases: list[tuple[RequestState, str, RequestState]] = []

    for one_state in ALL_STATES:
        legal_modes = LEGAL_AMEND_MODES_BY_STATE[one_state]

        for one_mode in legal_modes:
            target_state = AMEND_TARGET_STATES[(one_state, one_mode)]

            cases.append((one_state, one_mode, target_state))

    return cases


LEGAL_AMEND_CASES: list[tuple[RequestState, str, RequestState]] = build_legal_amend_cases()


def build_matrix_cases() -> list[tuple[RequestState, str]]:
    """Return every ``(state, event type)`` pair, in state then event order."""
    cases: list[tuple[RequestState, str]] = []

    for one_state in ALL_STATES:
        for one_type in EXPECTED_EVENT_TYPE_NAMES:
            cases.append((one_state, one_type))

    return cases


def build_busy_matrix_cases() -> list[tuple[RequestState, str]]:
    """Return every ``(state, event type)`` pair for a request that still has a worker."""
    cases: list[tuple[RequestState, str]] = []

    for one_state in NON_TERMINAL_STATES:
        for one_type in EXPECTED_EVENT_TYPE_NAMES:
            cases.append((one_state, one_type))

    return cases


BUSY_MATRIX_CASES: list[tuple[RequestState, str]] = build_busy_matrix_cases()

MATRIX_CASES: list[tuple[RequestState, str]] = build_matrix_cases()

CHAT_ID = "chat-1"

REQUEST_ID = "request-1"

FOLLOW_UP_REQUEST_ID = "request-2"

OTHER_REQUEST_ID = "request-8"

DEPENDENCY_REQUEST_ID = "request-9"

USER_ID = "alice"

ORIGIN_MESSAGE_ID = "message-1"

AMEND_MESSAGE_ID = "message-2"

AT = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)

AS_OF = datetime(2026, 11, 22, 11, 0, tzinfo=UTC)

RECEIVED_AT = datetime(2026, 11, 22, 11, 30, tzinfo=UTC)

EXPIRES_AT = datetime(2026, 11, 22, 12, 5, tzinfo=UTC)


def build_base_spec() -> RequestSpec:
    """Return the spec a request starts out with."""
    request_spec = make_request_spec(
        question="What is the NVDA price?",
        tickers=("NVDA",),
        as_of=AS_OF,
        cost_class="quick",
    )

    return request_spec


def build_amended_spec() -> RequestSpec:
    """Return the spec an amendment replaces the original with."""
    request_spec = make_request_spec(
        question="What is the NVDA price over the last five years?",
        tickers=("NVDA", "AMD"),
        as_of=AS_OF,
        cost_class="deep",
    )

    return request_spec


BASE_SPEC = build_base_spec()

AMENDED_SPEC = build_amended_spec()


def build_request_tracking(state: RequestState, active_workers: frozenset[str]) -> Request:
    """Return a request in one state at revision three, tracking the workers given.

    Revision three is chosen so that a strictly older revision and a strictly newer one both
    exist, which is what the out-of-date and future result rules need.
    """
    posted_revision = None

    if state == RequestState.POSTED:
        posted_revision = 3

    request = make_request(
        request_id=REQUEST_ID,
        chat_id=CHAT_ID,
        requester=USER_ID,
        origin_message_id=ORIGIN_MESSAGE_ID,
        seq=0,
        revision=3,
        spec=BASE_SPEC,
        state=state,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=posted_revision,
        active_workers=active_workers,
    )

    return request


def build_request_in(state: RequestState) -> Request:
    """Return a request in one state with no worker live on it."""
    request = build_request_tracking(state, NO_WORKERS)

    return request


def build_busy_request_in(state: RequestState) -> Request:
    """Return a request in one state tracking the one worker the canonical events come from."""
    request = build_request_tracking(state, ONE_WORKER)

    return request


def build_hedged_request_in(state: RequestState) -> Request:
    """Return a request in one state tracking both halves of a hedged pair."""
    both_workers = frozenset({WORKER_ID, HEDGE_WORKER_ID})

    request = build_request_tracking(state, both_workers)

    return request


def build_waiting_request_with_a_dependency() -> Request:
    """Return a WAITING request that really is waiting on another request."""
    request = make_request(
        request_id=REQUEST_ID,
        chat_id=CHAT_ID,
        requester=USER_ID,
        origin_message_id=ORIGIN_MESSAGE_ID,
        seq=0,
        revision=3,
        spec=BASE_SPEC,
        state=RequestState.WAITING,
        depends_on=frozenset({DEPENDENCY_REQUEST_ID}),
        replaces=None,
        posted_revision=None,
        active_workers=NO_WORKERS,
    )

    return request


def build_base_arguments(request: Request) -> dict[str, Any]:
    """Return the four fields every event carries, in the request's own chat."""
    arguments: dict[str, Any] = {
        "event_id": "event-1",
        "chat_id": request.chat_id,
        "at": AT,
        "causation_id": None,
    }

    return arguments


def build_message_received(request: Request) -> MessageReceived:
    """Return a MessageReceived for the request's chat."""
    chat_message = make_chat_message(
        message_id=ORIGIN_MESSAGE_ID,
        chat_id=request.chat_id,
        sender=USER_ID,
        text="NVDA price?",
        reply_to=None,
        received_at=RECEIVED_AT,
        seq=0,
    )

    arguments = build_base_arguments(request)

    event = make_message_received(**arguments, message=chat_message)

    return event


def build_burst_collected(request: Request) -> BurstCollected:
    """Return a BurstCollected for the request's chat."""
    arguments = build_base_arguments(request)

    event = make_burst_collected(
        **arguments,
        user_id=USER_ID,
        message_ids=(ORIGIN_MESSAGE_ID,),
    )

    return event


def build_intake_decided(request: Request) -> IntakeDecided:
    """Return an IntakeDecided for the request's chat."""
    intake_decision = make_intake_decision(
        kind="new",
        target_request_id=None,
        standalone_question="What is the NVDA price?",
        tickers=("NVDA",),
        depends_on=frozenset(),
        cost_class="quick",
        confidence="high",
    )

    arguments = build_base_arguments(request)

    event = make_intake_decided(
        **arguments,
        message_ids=(ORIGIN_MESSAGE_ID,),
        decision=intake_decision,
        source="rule",
        model_call_id=None,
    )

    return event


def build_created_request(chat_id: str) -> Request:
    """Return a request in the shape a RequestCreated event carries."""
    request = make_request(
        request_id=REQUEST_ID,
        chat_id=chat_id,
        requester=USER_ID,
        origin_message_id=ORIGIN_MESSAGE_ID,
        seq=0,
        revision=1,
        spec=BASE_SPEC,
        state=RequestState.QUEUED,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=NO_WORKERS,
    )

    return request


def build_request_created(request: Request) -> RequestCreated:
    """Return a RequestCreated whose request is queued at its first revision."""
    created_request = build_created_request(request.chat_id)

    arguments = build_base_arguments(request)

    event = make_request_created(**arguments, request=created_request)

    return event


def build_request_amended_as(request: Request, mode: str, new_revision: int) -> RequestAmended:
    """Return a RequestAmended carrying one amendment mode and one new revision."""
    arguments = build_base_arguments(request)

    event = make_request_amended(
        **arguments,
        request_id=request.request_id,
        new_revision=new_revision,
        new_spec=AMENDED_SPEC,
        amend_message_id=AMEND_MESSAGE_ID,
        mode=mode,
    )

    return event


def build_request_amended(request: Request) -> RequestAmended:
    """Return the canonical RequestAmended: an in-place amend at the next revision."""
    next_revision = request.revision + 1

    event = build_request_amended_as(request, "in_place", next_revision)

    return event


def build_amend_rejected(request: Request) -> AmendRejected:
    """Return an AmendRejected naming a different follow-up request."""
    arguments = build_base_arguments(request)

    event = make_amend_rejected(
        **arguments,
        request_id=request.request_id,
        reason="already_posted",
        follow_up_request_id=FOLLOW_UP_REQUEST_ID,
    )

    return event


def build_request_cancelled(request: Request) -> RequestCancelled:
    """Return a RequestCancelled naming the message that cancelled the request."""
    arguments = build_base_arguments(request)

    event = make_request_cancelled(
        **arguments,
        request_id=request.request_id,
        cancel_message_id=AMEND_MESSAGE_ID,
    )

    return event


def build_request_unblocked(request: Request) -> RequestUnblocked:
    """Return a RequestUnblocked for the request."""
    arguments = build_base_arguments(request)

    event = make_request_unblocked(**arguments, request_id=request.request_id)

    return event


def build_request_requeued(request: Request) -> RequestRequeued:
    """Return a RequestRequeued for the request."""
    arguments = build_base_arguments(request)

    event = make_request_requeued(
        **arguments,
        request_id=request.request_id,
        reason="crash_recovery",
    )

    return event


def build_worker_started_as(
    request: Request, revision: int, worker_id: str, hedge: bool
) -> WorkerStarted:
    """Return a WorkerStarted naming one revision, one worker and one hedge decision."""
    arguments = build_base_arguments(request)

    event = make_worker_started(
        **arguments,
        request_id=request.request_id,
        revision=revision,
        attempt=1,
        worker_id=worker_id,
        hedge=hedge,
    )

    return event


def build_worker_started_at(request: Request, revision: int) -> WorkerStarted:
    """Return a first worker's start naming one revision."""
    event = build_worker_started_as(request, revision, WORKER_ID, False)

    return event


def build_worker_started(request: Request) -> WorkerStarted:
    """Return the canonical WorkerStarted: a first worker at the request's own revision."""
    event = build_worker_started_at(request, request.revision)

    return event


def build_hedge_started(request: Request) -> WorkerStarted:
    """Return the start of a second worker hedging the one already running."""
    event = build_worker_started_as(request, request.revision, HEDGE_WORKER_ID, True)

    return event


def build_worker_steered_from(request: Request, revision: int, worker_id: str) -> WorkerSteered:
    """Return a WorkerSteered naming one revision and the worker it reached."""
    arguments = build_base_arguments(request)

    event = make_worker_steered(
        **arguments,
        request_id=request.request_id,
        revision=revision,
        worker_id=worker_id,
    )

    return event


def build_worker_steered_at(request: Request, revision: int) -> WorkerSteered:
    """Return a WorkerSteered from the canonical worker, naming one revision."""
    event = build_worker_steered_from(request, revision, WORKER_ID)

    return event


def build_worker_steered(request: Request) -> WorkerSteered:
    """Return the canonical WorkerSteered, at the request's own revision."""
    event = build_worker_steered_at(request, request.revision)

    return event


def build_worker_failed_from(
    request: Request, revision: int, will_retry: bool, worker_id: str
) -> WorkerFailed:
    """Return a WorkerFailed naming one revision, one retry decision and the worker."""
    arguments = build_base_arguments(request)

    event = make_worker_failed(
        **arguments,
        request_id=request.request_id,
        revision=revision,
        attempt=1,
        worker_id=worker_id,
        reason="timeout",
        will_retry=will_retry,
    )

    return event


def build_worker_failed_at(request: Request, revision: int, will_retry: bool) -> WorkerFailed:
    """Return the canonical worker's failure, naming one revision and one retry decision."""
    event = build_worker_failed_from(request, revision, will_retry, WORKER_ID)

    return event


def build_worker_failed(request: Request) -> WorkerFailed:
    """Return the canonical WorkerFailed: a retryable failure at the request's own revision."""
    event = build_worker_failed_at(request, request.revision, True)

    return event


def build_fast_take_ready(request: Request) -> FastTakeReady:
    """Return a FastTakeReady for the request, at the revision it currently stands at."""
    arguments = build_base_arguments(request)

    event = make_fast_take_ready(
        **arguments,
        request_id=request.request_id,
        revision=request.revision,
        text="Quick take: NVDA is up on the day.",
    )

    return event


def build_tool_called(request: Request) -> ToolCalled:
    """Return a ToolCalled for the request."""
    arguments = build_base_arguments(request)

    event = make_tool_called(
        **arguments,
        request_id=request.request_id,
        worker_id=WORKER_ID,
        tool="price",
        args_hash="hash-1",
        cache_hit=False,
        as_of_bucket=0,
    )

    return event


def build_result_ready_from(request: Request, revision: int, worker_id: str) -> ResultReady:
    """Return a ResultReady naming one revision and the worker that produced it."""
    arguments = build_base_arguments(request)

    event = make_result_ready(
        **arguments,
        request_id=request.request_id,
        revision=revision,
        worker_id=worker_id,
        attempt=1,
        answer="NVDA closed at 100.",
        model_call_id=None,
    )

    return event


def build_result_ready_at(request: Request, revision: int) -> ResultReady:
    """Return the canonical worker's ResultReady, naming one revision."""
    event = build_result_ready_from(request, revision, WORKER_ID)

    return event


def build_result_ready(request: Request) -> ResultReady:
    """Return the canonical ResultReady, at the request's own revision."""
    event = build_result_ready_at(request, request.revision)

    return event


def build_result_discarded(request: Request) -> ResultDiscarded:
    """Return a ResultDiscarded for the request."""
    arguments = build_base_arguments(request)

    event = make_result_discarded(
        **arguments,
        request_id=request.request_id,
        revision=request.revision,
        reason="stale_revision",
        worker_id=WORKER_ID,
    )

    return event


def build_post_intended_as(request: Request, part: str, revision: int) -> PostIntended:
    """Return a PostIntended that names the request, one part and one revision."""
    post_key = f"{request.request_id}:{revision}:{part}"

    payload = make_outgoing_post(
        post_key=post_key,
        chat_id=request.chat_id,
        text="NVDA closed at 100.",
        reply_to=ORIGIN_MESSAGE_ID,
    )

    arguments = build_base_arguments(request)

    event = make_post_intended(
        **arguments,
        post_key=post_key,
        request_id=request.request_id,
        revision=revision,
        part=part,
        payload=payload,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return event


def build_unlinked_post_intended(request: Request, part: str) -> PostIntended:
    """Return a PostIntended that names no request and no revision at all."""
    post_key = f"{request.chat_id}:{part}"

    payload = make_outgoing_post(
        post_key=post_key,
        chat_id=request.chat_id,
        text="working on it",
        reply_to=None,
    )

    arguments = build_base_arguments(request)

    event = make_post_intended(
        **arguments,
        post_key=post_key,
        request_id=None,
        revision=None,
        part=part,
        payload=payload,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return event


def build_post_intended(request: Request) -> PostIntended:
    """Return the canonical PostIntended: a full answer at the request's own revision."""
    event = build_post_intended_as(request, "full", request.revision)

    return event


def build_post_confirmed(request: Request) -> PostConfirmed:
    """Return a PostConfirmed for the request's chat."""
    arguments = build_base_arguments(request)

    post_key = f"{request.request_id}:{request.revision}:full"

    event = make_post_confirmed(
        **arguments,
        post_key=post_key,
        platform_message_id="message-3",
    )

    return event


def build_post_failed(request: Request) -> PostFailed:
    """Return a PostFailed for the request's chat."""
    arguments = build_base_arguments(request)

    post_key = f"{request.request_id}:{request.revision}:full"

    event = make_post_failed(
        **arguments,
        post_key=post_key,
        reason="the platform refused that text",
    )

    return event


def build_chatter_ignored(request: Request) -> ChatterIgnored:
    """Return a ChatterIgnored for the request's chat."""
    arguments = build_base_arguments(request)

    event = make_chatter_ignored(**arguments, message_id=ORIGIN_MESSAGE_ID)

    return event


def build_clarification_asked(request: Request) -> ClarificationAsked:
    """Return a ClarificationAsked for the request's chat."""
    arguments = build_base_arguments(request)

    event = make_clarification_asked(
        **arguments,
        user_id=USER_ID,
        request_id=request.request_id,
        message_ids=(ORIGIN_MESSAGE_ID,),
        question="which five years?",
        about="question",
        model_call_id=None,
        expires_at=EXPIRES_AT,
        candidates=(),
    )

    return event


def build_clarification_answered(request: Request) -> ClarificationAnswered:
    """Return a ClarificationAnswered for the request's chat."""
    arguments = build_base_arguments(request)

    event = make_clarification_answered(
        **arguments,
        user_id=USER_ID,
        answer_message_id=AMEND_MESSAGE_ID,
        cancel_targets=(),
        chosen_by=None,
        model_call_id=None,
    )

    return event


def build_clarification_expired(request: Request) -> ClarificationExpired:
    """Return a ClarificationExpired for the request's chat."""
    arguments = build_base_arguments(request)

    event = make_clarification_expired(**arguments, user_id=USER_ID)

    return event


CanonicalBuilder = Callable[[Request], Event]

CANONICAL_BUILDERS: dict[str, CanonicalBuilder] = {
    "MessageReceived": build_message_received,
    "BurstCollected": build_burst_collected,
    "IntakeDecided": build_intake_decided,
    "RequestCreated": build_request_created,
    "RequestAmended": build_request_amended,
    "AmendRejected": build_amend_rejected,
    "RequestCancelled": build_request_cancelled,
    "RequestUnblocked": build_request_unblocked,
    "RequestRequeued": build_request_requeued,
    "WorkerStarted": build_worker_started,
    "WorkerSteered": build_worker_steered,
    "WorkerFailed": build_worker_failed,
    "ToolCalled": build_tool_called,
    "FastTakeReady": build_fast_take_ready,
    "ResultReady": build_result_ready,
    "ResultDiscarded": build_result_discarded,
    "PostIntended": build_post_intended,
    "PostConfirmed": build_post_confirmed,
    "PostFailed": build_post_failed,
    "ChatterIgnored": build_chatter_ignored,
    "ClarificationAsked": build_clarification_asked,
    "ClarificationAnswered": build_clarification_answered,
    "ClarificationExpired": build_clarification_expired,
}


def build_canonical_event(event_type: str, request: Request) -> Event:
    """Return the one event of a type the matrix checks that state against."""
    builder = CANONICAL_BUILDERS[event_type]

    event = builder(request)

    return event


def expected_workers_for(request: Request, expectation: Expected) -> frozenset[str]:
    """Return the worker set the matrix expects a cell to leave behind."""
    named_workers = expectation.workers

    if named_workers is None:
        unchanged_workers = request.active_workers

        return unchanged_workers

    return named_workers


def expected_request_for(request: Request, expectation: Expected) -> Request:
    """Return the request the matrix expects a state-changing cell to produce."""
    target_workers = expected_workers_for(request, expectation)

    if expectation.kind == "posts":
        posted_request = evolve(
            request,
            state=RequestState.POSTED,
            posted_revision=request.revision,
            active_workers=target_workers,
        )

        return posted_request

    target_state = expectation.state

    if expectation.revision_delta == 0:
        moved_request = evolve(request, state=target_state, active_workers=target_workers)

        return moved_request

    next_revision = request.revision + expectation.revision_delta

    amended_request = evolve(
        request,
        state=target_state,
        revision=next_revision,
        spec=AMENDED_SPEC,
        active_workers=target_workers,
    )

    return amended_request


def build_inconsistent_request_created(request: Request) -> RequestCreated:
    """Return a RequestCreated wrapped around a request its own validators would reject.

    ``model_construct`` is the only way to build such an event, because ``RequestCreated`` already
    rejects a state that disagrees with ``depends_on`` and a revision past the first. It is used
    only to reach ``create()``'s own guards, which must not depend on the event having been
    validated first.
    """
    arguments: dict[str, Any] = {
        "type": "RequestCreated",
        "event_id": "event-1",
        "chat_id": request.chat_id,
        "at": AT,
        "causation_id": None,
        "request": request,
    }

    event = RequestCreated.model_construct(**arguments)

    return event


def assert_raises_plain_value_error(request: Request, event: Event) -> None:
    """Assert the event is refused with a ValueError that is not an IllegalTransition."""
    raised_error: ValueError | None = None

    try:
        transition(request, event)
    except ValueError as value_error:
        raised_error = value_error

    assert raised_error is not None

    assert not isinstance(raised_error, IllegalTransition)


def test_state_list_in_this_file_matches_the_enum() -> None:
    """The seven states this file reasons about are exactly the states the enum declares."""
    enum_states = list(RequestState)

    assert enum_states == ALL_STATES

    assert len(ALL_STATES) == 7


def test_terminal_and_non_terminal_state_lists_partition_every_state() -> None:
    """Every state is either terminal or not, and none is both."""
    joined_states = NON_TERMINAL_STATES + TERMINAL_STATES

    sorted_joined = sorted(joined_states)

    sorted_all = sorted(ALL_STATES)

    assert sorted_joined == sorted_all

    assert len(TERMINAL_STATES) == 3


def test_event_type_list_in_this_file_matches_the_event_union() -> None:
    """The event names this file reasons about are the union's own membership."""
    published_names = list(EVENT_TYPE_NAMES)

    sorted_published = sorted(published_names)

    sorted_expected = sorted(EXPECTED_EVENT_TYPE_NAMES)

    assert sorted_published == sorted_expected

    assert len(EXPECTED_EVENT_TYPE_NAMES) == EXPECTED_EVENT_TYPE_COUNT


def test_non_full_post_parts_are_every_part_the_union_allows_except_full() -> None:
    """The partial-post list is every PostPart member but full, so a new part cannot be missed."""
    declared_parts = get_args(PostPart)

    all_parts = list(declared_parts)

    expected_parts: list[str] = []

    for one_part in all_parts:
        if one_part != "full":
            expected_parts.append(one_part)

    sorted_expected = sorted(expected_parts)

    sorted_listed = sorted(NON_FULL_POST_PARTS)

    assert sorted_listed == sorted_expected

    assert "full" not in NON_FULL_POST_PARTS


def test_chat_events_are_exactly_the_nine_chat_level_types() -> None:
    """CHAT_EVENTS holds the nine types that address a chat rather than one request."""
    expected_chat_events = frozenset(EXPECTED_CHAT_EVENT_NAMES)

    assert expected_chat_events == CHAT_EVENTS

    assert isinstance(CHAT_EVENTS, frozenset)


def test_telemetry_events_are_the_three_that_change_no_request_state() -> None:
    """TELEMETRY_EVENTS holds only the types that name a request and never change it.

    It was two until part 7.2 added `FastTakeReady`, which names a request and changes nothing
    about it: a fast take is not an attempt, holds no slot, and leaves the request RUNNING its real
    worker. What it changes is what the chat can be told meanwhile.
    """
    expected_telemetry_events = frozenset(EXPECTED_TELEMETRY_EVENT_NAMES)

    assert expected_telemetry_events == TELEMETRY_EVENTS

    assert isinstance(TELEMETRY_EVENTS, frozenset)


def test_request_events_are_every_type_that_is_not_chat_level() -> None:
    """REQUEST_EVENTS and CHAT_EVENTS partition every event type between them."""
    all_type_names = frozenset(EXPECTED_EVENT_TYPE_NAMES)

    overlapping_names = REQUEST_EVENTS & CHAT_EVENTS

    joined_names = REQUEST_EVENTS | CHAT_EVENTS

    assert overlapping_names == frozenset()

    assert joined_names == all_type_names

    assert isinstance(REQUEST_EVENTS, frozenset)


def test_telemetry_events_are_request_events_too() -> None:
    """Telemetry addresses one request, so it is a subset of the request-level types."""
    uncovered_names = TELEMETRY_EVENTS - REQUEST_EVENTS

    assert uncovered_names == frozenset()


def test_both_matrices_cover_every_pair_they_claim_to() -> None:
    """The idle matrix is the whole grid and the busy matrix is every live state."""
    idle_keys = set(IDLE_MATRIX.keys())

    idle_cases = set(MATRIX_CASES)

    assert sorted(idle_cases - idle_keys) == []

    assert sorted(idle_keys - idle_cases) == []

    expected_pairs = len(ALL_STATES) * EXPECTED_EVENT_TYPE_COUNT

    assert len(IDLE_MATRIX) == expected_pairs

    busy_keys = set(BUSY_MATRIX.keys())

    busy_cases = set(BUSY_MATRIX_CASES)

    assert sorted(busy_cases - busy_keys) == []

    assert sorted(busy_keys - busy_cases) == []

    expected_busy_pairs = len(NON_TERMINAL_STATES) * EXPECTED_EVENT_TYPE_COUNT

    assert len(BUSY_MATRIX) == expected_busy_pairs


def test_transitions_covers_exactly_the_legal_pairs() -> None:
    """TRANSITIONS holds exactly the pairs the hand-written rule table makes legal."""
    expected_pairs = set(EXPECTED_LEGAL_PAIRS)

    actual_pairs = set(TRANSITIONS.keys())

    missing_pairs = expected_pairs - actual_pairs

    extra_pairs = actual_pairs - expected_pairs

    sorted_missing = sorted(missing_pairs)

    sorted_extra = sorted(extra_pairs)

    assert sorted_missing == [], "TRANSITIONS is missing a legal pair"

    assert sorted_extra == [], "TRANSITIONS holds a pair the rule table does not allow"

    assert len(EXPECTED_LEGAL_PAIRS) == 18


def test_every_transition_handler_is_callable() -> None:
    """Every value in the transition table is a handler the machine can call."""
    uncallable_keys: list[tuple[RequestState, str]] = []

    for one_key in TRANSITIONS:
        one_handler = TRANSITIONS[one_key]

        handler_is_callable = callable(one_handler)

        if not handler_is_callable:
            uncallable_keys.append(one_key)

    assert uncallable_keys == []


def test_worker_started_is_handled_in_two_states_for_two_reasons() -> None:
    """A first start and a hedge are different rules, so they are different rows."""
    queued_handler = TRANSITIONS[(RequestState.QUEUED, "WorkerStarted")]

    running_handler = TRANSITIONS[(RequestState.RUNNING, "WorkerStarted")]

    assert queued_handler is not running_handler


def test_canonical_builder_table_covers_every_event_type() -> None:
    """The matrix can build one event of every type, so no row is silently skipped."""
    builder_names = list(CANONICAL_BUILDERS.keys())

    sorted_builder_names = sorted(builder_names)

    sorted_expected_names = sorted(EXPECTED_EVENT_TYPE_NAMES)

    assert sorted_builder_names == sorted_expected_names


@pytest.mark.parametrize(("state", "event_type"), MATRIX_CASES)
def test_canonical_event_declares_the_type_it_is_filed_under(
    state: RequestState, event_type: str
) -> None:
    """Each canonical event really is of the type its matrix row names."""
    request = build_request_in(state)

    event = build_canonical_event(event_type, request)

    assert event.type == event_type


def assert_cell_is_decided(
    request: Request, event_type: str, expectation: Expected, state: RequestState
) -> None:
    """Assert one matrix cell produces exactly the request, or the error, the table names."""
    event = build_canonical_event(event_type, request)

    if expectation.kind == "value_error":
        assert_raises_plain_value_error(request, event)

        return

    if expectation.kind == "illegal":
        with pytest.raises(IllegalTransition) as illegal_info:
            transition(request, event)

        illegal_error = illegal_info.value

        assert illegal_error.state == state

        assert illegal_error.event_type == event_type

        return

    result = transition(request, event)

    if expectation.kind == "unchanged":
        assert result == request

        return

    expected_request = expected_request_for(request, expectation)

    assert result == expected_request


@pytest.mark.parametrize(("state", "event_type"), MATRIX_CASES)
def test_every_pair_is_decided_for_a_request_with_no_worker(
    state: RequestState, event_type: str
) -> None:
    """Each pair in the idle table produces the exact request it says, or an error."""
    expectation = IDLE_MATRIX[(state, event_type)]

    request = build_request_in(state)

    assert_cell_is_decided(request, event_type, expectation, state)


@pytest.mark.parametrize(("state", "event_type"), BUSY_MATRIX_CASES)
def test_every_pair_is_decided_for_a_request_with_a_worker(
    state: RequestState, event_type: str
) -> None:
    """Each of the 84 live pairs produces what the busy table says when the worker is tracked."""
    expectation = BUSY_MATRIX[(state, event_type)]

    request = build_busy_request_in(state)

    assert_cell_is_decided(request, event_type, expectation, state)


def test_the_two_matrices_disagree_about_the_three_worker_reports() -> None:
    """The worker set, not the state, is what decides a report, so the two tables must differ.

    This is the one place the two matrices are compared with each other, and it is an assertion
    about the shape of the rules rather than about any code: if tracking a worker made no
    difference to a report, one matrix would do and the whole hedge design would be inert.

    Eleven of the twelve live cells differ. The twelfth is a steer on a RUNNING request, which
    comes out unchanged either way for two unrelated reasons: an untracked steer is dropped, and
    a tracked one is accepted and does nothing. That coincidence is named here, so a change that
    made the two reasons diverge would be noticed rather than hidden inside a count.
    """
    differing_cells: list[tuple[RequestState, str]] = []

    for one_state in NON_TERMINAL_STATES:
        for one_type in EXPECTED_WORKER_REPORT_EVENT_NAMES:
            idle_cell = IDLE_MATRIX[(one_state, one_type)]

            busy_cell = BUSY_MATRIX[(one_state, one_type)]

            if idle_cell != busy_cell:
                differing_cells.append((one_state, one_type))

    assert len(differing_cells) == 11

    steering_a_running_worker = (RequestState.RUNNING, "WorkerSteered")

    assert steering_a_running_worker not in differing_cells


def test_waiting_request_unblocked_moves_to_queued() -> None:
    """WAITING plus RequestUnblocked queues the request."""
    request = build_request_in(RequestState.WAITING)

    event = build_request_unblocked(request)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.revision == request.revision

    assert result.spec == request.spec


def test_waiting_request_unblocked_keeps_its_dependencies() -> None:
    """Queuing a request does not forget what it was waiting for."""
    request = build_waiting_request_with_a_dependency()

    event = build_request_unblocked(request)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.depends_on == request.depends_on


def test_queued_worker_started_at_the_current_revision_runs() -> None:
    """QUEUED plus WorkerStarted runs the request and tracks the worker that started."""
    request = build_request_in(RequestState.QUEUED)

    event = build_worker_started(request)

    result = transition(request, event)

    assert result.state == RequestState.RUNNING

    assert result.active_workers == frozenset({WORKER_ID})

    assert result.revision == request.revision


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_queued_worker_started_at_another_revision_is_illegal(revision: int) -> None:
    """A worker that started on a revision nobody is on now is a bug, not a race."""
    request = build_request_in(RequestState.QUEUED)

    event = build_worker_started_at(request, revision)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_a_queued_request_refuses_a_hedge() -> None:
    """A hedge joins a worker that is already running, so there is nothing to join in QUEUED."""
    request = build_request_in(RequestState.QUEUED)

    event = build_hedge_started(request)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_a_queued_request_that_already_has_a_worker_refuses_a_first_start() -> None:
    """A first start must find nothing running, which is what makes the worker set its own."""
    request = build_busy_request_in(RequestState.QUEUED)

    event = build_worker_started_as(request, request.revision, HEDGE_WORKER_ID, False)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_a_hedge_joins_the_worker_already_running() -> None:
    """RUNNING plus a hedged WorkerStarted keeps running and tracks both workers."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_hedge_started(request)

    result = transition(request, event)

    assert result.state == RequestState.RUNNING

    assert result.active_workers == frozenset({WORKER_ID, HEDGE_WORKER_ID})

    assert result.revision == request.revision

    assert result.spec == request.spec


def test_a_second_hedge_joins_a_pair_that_is_already_hedged() -> None:
    """The rule is about the set being non-empty, not about there being exactly one worker."""
    request = build_hedged_request_in(RequestState.RUNNING)

    event = build_worker_started_as(request, request.revision, "worker-3", True)

    result = transition(request, event)

    assert result.active_workers == frozenset({WORKER_ID, HEDGE_WORKER_ID, "worker-3"})


def test_a_running_request_refuses_a_second_worker_that_is_not_a_hedge() -> None:
    """Two workers on one revision are a hedged pair on purpose or they are a bug."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_worker_started_as(request, request.revision, HEDGE_WORKER_ID, False)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_a_running_request_with_no_worker_refuses_a_hedge() -> None:
    """There is nothing to hedge against, so the start is refused rather than absorbed.

    No fold reaches a RUNNING request with an empty worker set, because the only way into RUNNING
    fills it. This one is built directly, which is the only way the guard is reachable and the
    reason the guard is written as a condition rather than assumed away.
    """
    request = build_request_in(RequestState.RUNNING)

    event = build_hedge_started(request)

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_a_hedge_at_another_revision_is_illegal(revision: int) -> None:
    """A hedge runs the same revision as the worker it is hedging, or it is not a hedge."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_worker_started_as(request, revision, HEDGE_WORKER_ID, True)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_running_worker_steered_at_the_current_revision_keeps_running() -> None:
    """A steer that reaches one of the request's own workers changes nothing at all."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_worker_steered_at(request, request.revision)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_running_worker_steered_at_another_revision_is_illegal(revision: int) -> None:
    """A tracked worker steered on a revision nobody is on now is a bug, not a race."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_worker_steered_at(request, revision)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_running_result_ready_at_the_current_revision_becomes_ready() -> None:
    """A tracked worker's answer for the current revision is the answer, and clears the set."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_result_ready(request)

    result = transition(request, event)

    assert result.state == RequestState.READY

    assert result.active_workers == frozenset()

    assert result.revision == request.revision

    assert result.posted_revision is None


def test_the_first_half_of_a_hedged_pair_to_answer_clears_the_other() -> None:
    """One answer ends the race, so the sibling is dropped here and cancelled by the actor."""
    request = build_hedged_request_in(RequestState.RUNNING)

    event = build_result_ready_from(request, request.revision, HEDGE_WORKER_ID)

    result = transition(request, event)

    assert result.state == RequestState.READY

    assert result.active_workers == frozenset()


@pytest.mark.parametrize("revision", [1, 2])
def test_an_out_of_date_answer_from_the_last_worker_requeues_the_request(revision: int) -> None:
    """A tracked worker answering an old revision leaves nothing running, so the request waits."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_result_ready_at(request, revision)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.active_workers == frozenset()

    assert result.revision == request.revision

    assert result.spec == request.spec


@pytest.mark.parametrize("revision", [1, 2])
def test_an_out_of_date_answer_leaves_a_hedged_request_running(revision: int) -> None:
    """The other half of the pair may still answer the revision that is current."""
    request = build_hedged_request_in(RequestState.RUNNING)

    event = build_result_ready_from(request, revision, HEDGE_WORKER_ID)

    result = transition(request, event)

    assert result.state == RequestState.RUNNING

    assert result.active_workers == frozenset({WORKER_ID})


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
@pytest.mark.parametrize("revision", [1, 2])
def test_an_out_of_date_answer_from_an_untracked_worker_changes_nothing(
    state: RequestState, revision: int
) -> None:
    """A worker the request is not tracking cannot move it, whatever revision it names."""
    request = build_request_in(state)

    event = build_result_ready_at(request, revision)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
def test_a_future_result_from_a_tracked_worker_is_illegal(state: RequestState) -> None:
    """A result past the current revision means the worker and the actor disagree: a bug."""
    request = build_busy_request_in(state)

    event = build_result_ready_at(request, 4)

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("state", ALL_STATES)
def test_a_future_result_from_an_untracked_worker_changes_nothing(state: RequestState) -> None:
    """The membership check is answered before the revision check, in every state.

    The two clauses overlap for exactly this event, and the API file lists the untracked rule
    first and says it holds "in any state including terminal". The conservative reading is the one
    tested here: a report from a worker nothing is tracking is dropped before its revision is even
    read, because the actor is not waiting on that worker and has no revision to disagree with it
    about. If the implementation answers the revision clause first, this test fails rather than
    the whole suite, which is why the ordering is pinned here and nowhere else.
    """
    request = build_request_in(state)

    event = build_result_ready_at(request, 4)

    result = transition(request, event)

    assert result == request


def test_running_worker_failed_from_the_last_worker_with_a_retry_requeues() -> None:
    """Nothing is running and another attempt follows, so the request goes back in the queue."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_worker_failed_at(request, request.revision, True)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.active_workers == frozenset()


def test_running_worker_failed_from_the_last_worker_without_a_retry_fails() -> None:
    """Nothing is running and no attempt follows, which is the only route to FAILED."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_worker_failed_at(request, request.revision, False)

    result = transition(request, event)

    assert result.state == RequestState.FAILED

    assert result.active_workers == frozenset()

    assert result.posted_revision is None


@pytest.mark.parametrize("will_retry", [True, False])
def test_one_half_of_a_hedged_pair_failing_leaves_the_request_running(will_retry: bool) -> None:
    """While another worker is live the retry flag decides nothing, because it may still answer."""
    request = build_hedged_request_in(RequestState.RUNNING)

    event = build_worker_failed_from(request, request.revision, will_retry, HEDGE_WORKER_ID)

    result = transition(request, event)

    assert result.state == RequestState.RUNNING

    assert result.active_workers == frozenset({WORKER_ID})


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_a_tracked_worker_failure_ignores_the_revision_it_names(revision: int) -> None:
    """A failure is about one worker giving up, so it carries no revision guard at all."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_worker_failed_at(request, revision, True)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED


def test_running_request_requeued_returns_to_the_queue() -> None:
    """RUNNING plus RequestRequeued is how recovery reclaims a request nothing will report on."""
    request = build_busy_request_in(RequestState.RUNNING)

    event = build_request_requeued(request)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.active_workers == frozenset()

    assert result.revision == request.revision

    assert result.spec == request.spec


@pytest.mark.parametrize(
    "state",
    [
        RequestState.WAITING,
        RequestState.QUEUED,
        RequestState.READY,
        RequestState.POSTED,
        RequestState.CANCELLED,
        RequestState.FAILED,
    ],
)
def test_request_requeued_outside_running_is_illegal(state: RequestState) -> None:
    """Only a running request has a worker to lose, so only RUNNING may be re-queued."""
    request = build_request_in(state)

    event = build_request_requeued(request)

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("event_type", EXPECTED_WORKER_REPORT_EVENT_NAMES)
@pytest.mark.parametrize("state", ALL_STATES)
def test_a_report_from_an_untracked_worker_changes_nothing_in_any_state(
    state: RequestState, event_type: str
) -> None:
    """A worker that lost a race or was left behind is not an error, in any state at all.

    This replaces part 1.4's rule that the three reports were absorbed only once the request was
    terminal. A terminal request has no tracked worker, so that case is now one instance of this
    one rather than a separate clause.
    """
    request = build_request_in(state)

    event = build_canonical_event(event_type, request)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("event_type", EXPECTED_WORKER_REPORT_EVENT_NAMES)
@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_a_report_from_a_tracked_worker_on_a_finished_request_is_illegal(
    state: RequestState, event_type: str
) -> None:
    """A finished request tracking a worker is a corrupt state, so the report is refused.

    No fold can build one: every route into POSTED, CANCELLED and FAILED empties the worker set.
    This request is built directly. The reading tested here is that the rule table decides, and
    the table has no row for a report on a terminal state, so the answer is IllegalTransition
    rather than silence. The alternative reading keeps part 1.4's terminal clause ahead of the
    membership check and returns the request unchanged. Both agree on every reachable state, so
    this is the single test that separates them, deliberately kept apart from the matrices.
    """
    request = build_busy_request_in(state)

    event = build_canonical_event(event_type, request)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_a_steer_that_races_a_result_leaves_the_answer_standing() -> None:
    """A steer and a result cross on the wire, and whichever lands second must not undo the first.

    The worker is steered, answers, and the steer for the *same* revision arrives again from the
    worker that has since been dropped. The late steer must change nothing: the answer is already
    held and the request is READY, not RUNNING.
    """
    running_request = build_busy_request_in(RequestState.RUNNING)

    steer_event = build_worker_steered_at(running_request, running_request.revision)

    still_running = transition(running_request, steer_event)

    assert still_running == running_request

    result_event = build_result_ready(still_running)

    ready_request = transition(still_running, result_event)

    assert ready_request.state == RequestState.READY

    assert ready_request.active_workers == frozenset()

    late_steer = transition(ready_request, steer_event)

    assert late_steer == ready_request


def test_a_result_that_races_a_steer_the_other_way_round_also_stands() -> None:
    """The same race with the two events swapped: the result lands and the steer is then stale."""
    hedged_request = build_hedged_request_in(RequestState.RUNNING)

    result_event = build_result_ready_from(hedged_request, hedged_request.revision, WORKER_ID)

    ready_request = transition(hedged_request, result_event)

    assert ready_request.state == RequestState.READY

    sibling_steer = build_worker_steered_from(
        ready_request, ready_request.revision, HEDGE_WORKER_ID
    )

    after_steer = transition(ready_request, sibling_steer)

    assert after_steer == ready_request


MISROUTED_EVENT_TYPES: list[str] = [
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
]


@pytest.mark.parametrize("event_type", MISROUTED_EVENT_TYPES)
@pytest.mark.parametrize("state", ALL_STATES)
def test_an_event_that_names_another_request_raises_value_error(
    state: RequestState, event_type: str
) -> None:
    """Handing one request another request's event is a caller bug, not a rejected move.

    It cannot be reached through ``ChatState.apply``, which looks a request up by the event's own
    id before calling here, so this is the only place the rule is observable at all.
    """
    request = build_request_in(state)

    other_request = evolve(request, request_id=OTHER_REQUEST_ID)

    event = build_canonical_event(event_type, other_request)

    assert_raises_plain_value_error(request, event)


@pytest.mark.parametrize("event_type", EXPECTED_WORKER_REPORT_EVENT_NAMES)
def test_a_misrouted_worker_report_raises_before_the_membership_check(event_type: str) -> None:
    """A report for another request names a worker this request has never heard of.

    So the two clauses overlap, and the mis-route must be answered first: otherwise the report
    would be silently absorbed as an untracked worker's, which is exactly the three event types
    where losing the rule costs most.
    """
    request = build_busy_request_in(RequestState.RUNNING)

    other_request = evolve(request, request_id=OTHER_REQUEST_ID)

    event = build_canonical_event(event_type, other_request)

    assert_raises_plain_value_error(request, event)


def test_a_misrouted_telemetry_event_raises_rather_than_being_recorded() -> None:
    """Telemetry changes nothing, but it still has to be about the request it was handed with.

    The rule as written carries no exception for telemetry, so the mis-route check is ahead of
    the telemetry short-circuit. That ordering is observable only here.
    """
    request = build_request_in(RequestState.RUNNING)

    other_request = evolve(request, request_id=OTHER_REQUEST_ID)

    event = build_tool_called(other_request)

    assert_raises_plain_value_error(request, event)


@pytest.mark.parametrize("state", ALL_STATES)
def test_a_post_that_names_no_request_is_not_a_misroute(state: RequestState) -> None:
    """A chat-wide post carries no request id at all, so it is not addressed to another one."""
    request = build_request_in(state)

    event = build_unlinked_post_intended(request, "ack")

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", [RequestState.WAITING, RequestState.QUEUED])
def test_in_place_amendment_keeps_the_state_and_replaces_the_spec(state: RequestState) -> None:
    """An amendment before a worker starts replaces the question in place."""
    request = build_request_in(state)

    event = build_request_amended(request)

    result = transition(request, event)

    assert result.state == state

    assert result.revision == request.revision + 1

    assert result.spec == AMENDED_SPEC

    assert result.active_workers == frozenset()


def test_steer_amendment_keeps_a_running_request_running_and_its_workers_live() -> None:
    """A steered amendment reaches the workers already running, so none of them is dropped."""
    request = build_hedged_request_in(RequestState.RUNNING)

    event = build_request_amended_as(request, "steer", request.revision + 1)

    result = transition(request, event)

    assert result.state == RequestState.RUNNING

    assert result.revision == request.revision + 1

    assert result.spec == AMENDED_SPEC

    assert result.active_workers == request.active_workers


def test_restart_amendment_throws_the_running_workers_away() -> None:
    """A restart runs the request again from the queue, so nothing it was running survives."""
    request = build_hedged_request_in(RequestState.RUNNING)

    event = build_request_amended_as(request, "restart", request.revision + 1)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.revision == request.revision + 1

    assert result.active_workers == frozenset()


def test_restart_amendment_returns_a_ready_request_to_the_queue() -> None:
    """An amendment to an answer that has not been posted throws the answer away."""
    request = build_request_in(RequestState.READY)

    event = build_request_amended_as(request, "restart", request.revision + 1)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.revision == request.revision + 1

    assert result.spec == AMENDED_SPEC


@pytest.mark.parametrize(("state", "mode", "target_state"), LEGAL_AMEND_CASES)
def test_every_allowed_amendment_lands_in_its_table_state(
    state: RequestState, mode: str, target_state: RequestState
) -> None:
    """Every allowed amendment mode lands in the state and worker set the table names."""
    request = build_busy_request_in(state)

    event = build_request_amended_as(request, mode, request.revision + 1)

    result = transition(request, event)

    assert result.state == target_state

    assert result.revision == request.revision + 1

    expected_workers = AMEND_TARGET_WORKERS[(state, mode)]

    assert result.active_workers == expected_workers


@pytest.mark.parametrize(("state", "mode"), ILLEGAL_AMEND_CASES)
def test_an_amendment_mode_the_state_does_not_allow_is_illegal(
    state: RequestState, mode: str
) -> None:
    """Every ``(state, mode)`` pair outside the rule table is refused."""
    request = build_busy_request_in(state)

    event = build_request_amended_as(request, mode, request.revision + 1)

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("new_revision", [1, 2, 3, 5])
@pytest.mark.parametrize("state", [RequestState.WAITING, RequestState.QUEUED])
def test_an_amendment_that_skips_or_repeats_a_revision_is_illegal(
    state: RequestState, new_revision: int
) -> None:
    """An amendment names the very next revision, so a skip or a repeat is refused."""
    request = build_request_in(state)

    event = build_request_amended_as(request, "in_place", new_revision)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_posted_amend_rejected_stays_posted() -> None:
    """A posted request absorbs an AmendRejected without changing at all."""
    request = build_request_in(RequestState.POSTED)

    event = build_amend_rejected(request)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize(
    "state",
    [
        RequestState.WAITING,
        RequestState.QUEUED,
        RequestState.RUNNING,
        RequestState.READY,
        RequestState.CANCELLED,
        RequestState.FAILED,
    ],
)
def test_amend_rejected_outside_posted_is_illegal(state: RequestState) -> None:
    """POSTED is the only state an AmendRejected is legal in, CANCELLED and FAILED included.

    The behaviour is unchanged from part 1.6 and the vocabulary is not. 1.6 carried a second
    reason, ``request_terminal``, for an amend that arrives on a request that was cancelled or
    failed, and kept this test refusing the event in exactly those states, so the literal named a
    cause no legal history could ever write. B1 removed the literal rather than widening the
    table, because which state admits the event is the rule and the reason is only its label.
    What this test pins is the rule: a later part that decides what an amend on a terminal
    request produces has to change this test on purpose, and add the reason beside the row.
    """
    request = build_request_in(state)

    arguments = build_base_arguments(request)

    event = make_amend_rejected(
        **arguments,
        request_id=request.request_id,
        reason="already_posted",
        follow_up_request_id=FOLLOW_UP_REQUEST_ID,
    )

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
def test_cancel_from_any_earlier_state_cancels(state: RequestState) -> None:
    """Any request that has not finished can be cancelled, and loses its workers when it is."""
    request = build_busy_request_in(state)

    event = build_request_cancelled(request)

    result = transition(request, event)

    assert result.state == RequestState.CANCELLED

    assert result.active_workers == frozenset()

    assert result.revision == request.revision

    assert result.posted_revision is None


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_cancel_on_a_terminal_request_is_illegal(state: RequestState) -> None:
    """A finished request cannot be cancelled, whichever way it finished."""
    request = build_request_in(state)

    event = build_request_cancelled(request)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_ready_full_post_at_the_current_revision_posts() -> None:
    """READY plus a full post ends the request, recording the revision the chat was told."""
    request = build_request_in(RequestState.READY)

    event = build_post_intended(request)

    result = transition(request, event)

    assert result.state == RequestState.POSTED

    assert result.posted_revision == request.revision

    assert result.revision == request.revision

    assert result.active_workers == frozenset()


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_ready_full_post_at_another_revision_is_illegal(revision: int) -> None:
    """Only the revision that is current may be posted."""
    request = build_request_in(RequestState.READY)

    event = build_post_intended_as(request, "full", revision)

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("part", NON_FULL_POST_PARTS)
@pytest.mark.parametrize("state", ALL_STATES)
def test_a_post_that_is_not_the_full_answer_changes_nothing(state: RequestState, part: str) -> None:
    """Acks, status lines, fast answers, clarifications and apologies never move a request."""
    request = build_request_in(state)

    event = build_post_intended_as(request, part, request.revision)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("part", NON_FULL_POST_PARTS)
@pytest.mark.parametrize("state", ALL_STATES)
def test_a_post_that_names_no_request_changes_nothing(state: RequestState, part: str) -> None:
    """A chat-wide post carries no request or revision and still moves nothing."""
    request = build_request_in(state)

    event = build_unlinked_post_intended(request, part)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("event_type", EXPECTED_TELEMETRY_EVENT_NAMES)
@pytest.mark.parametrize("state", ALL_STATES)
def test_telemetry_changes_nothing_in_any_state(state: RequestState, event_type: str) -> None:
    """ToolCalled and ResultDiscarded are recorded, never acted on."""
    request = build_request_in(state)

    event = build_canonical_event(event_type, request)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize(
    "event_type",
    [
        "RequestCreated",
        "RequestUnblocked",
        "RequestRequeued",
        "WorkerStarted",
        "PostIntended",
        "RequestCancelled",
    ],
)
@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_any_other_event_on_a_terminal_request_is_illegal(
    state: RequestState, event_type: str
) -> None:
    """Only a report from a worker the request is not tracking survives a terminal request."""
    request = build_request_in(state)

    event = build_canonical_event(event_type, request)

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("event_type", EXPECTED_CHAT_EVENT_NAMES)
@pytest.mark.parametrize("state", ALL_STATES)
def test_a_chat_level_event_raises_value_error_in_every_state(
    state: RequestState, event_type: str
) -> None:
    """Handing transition an event that addresses no request is a caller bug, not a move."""
    request = build_request_in(state)

    event = build_canonical_event(event_type, request)

    assert_raises_plain_value_error(request, event)


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_telemetry_check_runs_before_the_state_is_read(state: RequestState) -> None:
    """A ToolCalled on a terminal request is dropped rather than rejected."""
    request = build_request_in(state)

    event = build_tool_called(request)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_partial_post_check_runs_before_the_state_is_read(state: RequestState) -> None:
    """An ack or status post on a terminal request is dropped rather than rejected."""
    request = build_request_in(state)

    event = build_post_intended_as(request, "status", request.revision)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_chat_event_check_runs_before_the_state_is_read(state: RequestState) -> None:
    """A chat-level event is a caller bug even when the request has already ended."""
    request = build_request_in(state)

    event = build_post_confirmed(request)

    assert_raises_plain_value_error(request, event)


@pytest.mark.parametrize("state", [RequestState.WAITING, RequestState.QUEUED, RequestState.READY])
def test_an_untracked_report_is_dropped_in_states_the_table_never_mentions_it_in(
    state: RequestState,
) -> None:
    """The membership check is answered before the table is consulted at all."""
    request = build_request_in(state)

    lookup_key = (state, "ResultReady")

    assert lookup_key not in TRANSITIONS

    event = build_result_ready_at(request, 2)

    result = transition(request, event)

    assert result == request


def test_create_accepts_a_queued_request_without_dependencies() -> None:
    """A request with nothing to wait for starts queued at its first revision."""
    request = build_created_request(CHAT_ID)

    event = make_request_created(
        event_id="event-1",
        chat_id=CHAT_ID,
        at=AT,
        causation_id=None,
        request=request,
    )

    result = create(event)

    assert result == request

    assert result.state == RequestState.QUEUED

    assert result.revision == 1

    assert result.posted_revision is None


def test_create_accepts_a_waiting_request_with_dependencies() -> None:
    """A request that depends on another starts waiting at its first revision."""
    request = make_request(
        request_id=REQUEST_ID,
        chat_id=CHAT_ID,
        requester=USER_ID,
        origin_message_id=ORIGIN_MESSAGE_ID,
        seq=0,
        revision=1,
        spec=BASE_SPEC,
        state=RequestState.WAITING,
        depends_on=frozenset({DEPENDENCY_REQUEST_ID}),
        replaces=None,
        posted_revision=None,
        active_workers=NO_WORKERS,
    )

    event = make_request_created(
        event_id="event-1",
        chat_id=CHAT_ID,
        at=AT,
        causation_id=None,
        request=request,
    )

    result = create(event)

    assert result == request

    assert result.state == RequestState.WAITING


NO_DEPENDENCIES: frozenset[str] = frozenset()

ONE_DEPENDENCY: frozenset[str] = frozenset({DEPENDENCY_REQUEST_ID})

CREATE_MISMATCH_CASES: list[tuple[RequestState, frozenset[str]]] = [
    (RequestState.WAITING, NO_DEPENDENCIES),
    (RequestState.QUEUED, ONE_DEPENDENCY),
    (RequestState.RUNNING, NO_DEPENDENCIES),
    (RequestState.READY, ONE_DEPENDENCY),
    (RequestState.CANCELLED, NO_DEPENDENCIES),
    (RequestState.FAILED, NO_DEPENDENCIES),
]


@pytest.mark.parametrize(("state", "dependencies"), CREATE_MISMATCH_CASES)
def test_create_rejects_a_state_that_disagrees_with_the_dependencies(
    state: RequestState, dependencies: frozenset[str]
) -> None:
    """A created request is WAITING exactly when it has something to wait for."""
    request = make_request(
        request_id=REQUEST_ID,
        chat_id=CHAT_ID,
        requester=USER_ID,
        origin_message_id=ORIGIN_MESSAGE_ID,
        seq=0,
        revision=1,
        spec=BASE_SPEC,
        state=state,
        depends_on=dependencies,
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    event = build_inconsistent_request_created(request)

    with pytest.raises(IllegalTransition) as illegal_info:
        create(event)

    illegal_error = illegal_info.value

    assert illegal_error.state == state


@pytest.mark.parametrize("revision", [2, 3, 7])
def test_create_rejects_a_request_past_its_first_revision(revision: int) -> None:
    """A created request has never been amended, so it is always at revision one."""
    request = make_request(
        request_id=REQUEST_ID,
        chat_id=CHAT_ID,
        requester=USER_ID,
        origin_message_id=ORIGIN_MESSAGE_ID,
        seq=0,
        revision=revision,
        spec=BASE_SPEC,
        state=RequestState.QUEUED,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    event = build_inconsistent_request_created(request)

    with pytest.raises(IllegalTransition):
        create(event)


def test_create_rejects_a_request_that_already_has_a_worker() -> None:
    """A created request has never run, so ``create`` refuses one that arrives with a worker.

    ``RequestCreated`` refuses it first, so this guard is reachable only by bypassing the event's
    own validation, which is what ``model_construct`` is for here. It is defence in depth rather
    than a second statement of the rule: the rule's home is the event, so that an event carrying
    a live worker can never be appended and then fail when it is folded.
    """
    busy_request = make_request(
        request_id=REQUEST_ID,
        chat_id=CHAT_ID,
        requester=USER_ID,
        origin_message_id=ORIGIN_MESSAGE_ID,
        seq=0,
        revision=1,
        spec=BASE_SPEC,
        state=RequestState.QUEUED,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset({WORKER_ID}),
    )

    event = build_inconsistent_request_created(busy_request)

    with pytest.raises(IllegalTransition):
        create(event)


def test_create_accepts_a_request_tracking_no_workers() -> None:
    """The positive half of the same rule, which is the shape every real creation has."""
    request = build_created_request(CHAT_ID)

    event = make_request_created(
        event_id="event-1",
        chat_id=CHAT_ID,
        at=AT,
        causation_id=None,
        request=request,
    )

    created_request = create(event)

    assert created_request.active_workers == frozenset()


def test_illegal_transition_is_a_domain_error() -> None:
    """IllegalTransition can be caught as the one base error the pure domain raises."""
    assert issubclass(IllegalTransition, DomainError)

    assert issubclass(DomainError, Exception)


def test_domain_error_is_not_a_value_error() -> None:
    """A chat-level event raising ValueError only means something if the two are distinct."""
    assert not issubclass(DomainError, ValueError)


def test_illegal_transition_names_the_state_the_event_and_the_reason() -> None:
    """The message a caller logs carries all three facts, not just one of them."""
    request = build_request_in(RequestState.POSTED)

    event = build_request_unblocked(request)

    with pytest.raises(IllegalTransition) as illegal_info:
        transition(request, event)

    illegal_error = illegal_info.value

    assert illegal_error.state == RequestState.POSTED

    assert illegal_error.event_type == "RequestUnblocked"

    assert len(illegal_error.reason) > 0

    message = str(illegal_error)

    assert str(illegal_error.state) in message

    assert illegal_error.event_type in message

    assert illegal_error.reason in message


def test_illegal_transition_is_constructible_from_its_three_fields() -> None:
    """The error is part of the public API, so it can be raised by hand as well."""
    illegal_error = IllegalTransition(
        state=RequestState.READY, event_type="WorkerStarted", reason="the worker already ran"
    )

    assert illegal_error.state == RequestState.READY

    assert illegal_error.event_type == "WorkerStarted"

    assert illegal_error.reason == "the worker already ran"

    message = str(illegal_error)

    assert "READY" in message

    assert "WorkerStarted" in message

    assert "the worker already ran" in message


BASE_TOKENS: list[str] = [
    "tool_called",
    "fast_take_ready",
    "result_discarded",
    "post_partial",
    "untracked_result_ready",
    "untracked_worker_failed",
    "untracked_worker_steered",
]


def tokens_with(extra_tokens: list[str]) -> list[str]:
    """Return the steps every state allows, plus the ones one state adds to them."""
    collected_tokens: list[str] = []

    for one_token in BASE_TOKENS:
        collected_tokens.append(one_token)

    for one_token in extra_tokens:
        collected_tokens.append(one_token)

    return collected_tokens


IDLE_TOKENS_BY_STATE: dict[RequestState, list[str]] = {
    RequestState.WAITING: tokens_with(["unblock", "amend_in_place", "cancel"]),
    RequestState.QUEUED: tokens_with(["worker_started", "amend_in_place", "cancel"]),
    RequestState.RUNNING: tokens_with(["requeue", "amend_steer", "amend_restart", "cancel"]),
    RequestState.READY: tokens_with(["amend_restart", "cancel", "post_full"]),
    RequestState.POSTED: tokens_with(["amend_rejected", "post_next_chunk"]),
    RequestState.CANCELLED: tokens_with([]),
    RequestState.FAILED: tokens_with([]),
}

BUSY_TOKENS_BY_STATE: dict[RequestState, list[str]] = {
    RequestState.WAITING: tokens_with(["unblock", "amend_in_place", "cancel"]),
    RequestState.QUEUED: tokens_with(["amend_in_place", "cancel"]),
    RequestState.RUNNING: tokens_with(
        [
            "hedge_started",
            "worker_steered",
            "result_ready",
            "worker_failed_retry",
            "worker_failed_final",
            "old_result_ready",
            "requeue",
            "amend_steer",
            "amend_restart",
            "cancel",
        ]
    ),
    RequestState.READY: tokens_with(["amend_restart", "cancel", "post_full"]),
    RequestState.POSTED: tokens_with(["amend_rejected", "post_next_chunk"]),
    RequestState.CANCELLED: tokens_with([]),
    RequestState.FAILED: tokens_with([]),
}

UNCHANGED_TOKEN_CASES: list[tuple[str, RequestState, int]] = [
    ("tool_called", RequestState.RUNNING, 1),
    ("tool_called", RequestState.POSTED, 0),
    ("result_discarded", RequestState.RUNNING, 1),
    ("result_discarded", RequestState.CANCELLED, 0),
    ("post_partial", RequestState.READY, 0),
    ("post_partial", RequestState.FAILED, 0),
    ("untracked_result_ready", RequestState.QUEUED, 0),
    ("untracked_result_ready", RequestState.RUNNING, 1),
    ("untracked_result_ready", RequestState.CANCELLED, 0),
    ("untracked_worker_failed", RequestState.RUNNING, 1),
    ("untracked_worker_failed", RequestState.POSTED, 0),
    ("untracked_worker_failed", RequestState.FAILED, 0),
    ("untracked_worker_steered", RequestState.RUNNING, 1),
    ("untracked_worker_steered", RequestState.WAITING, 0),
    ("untracked_worker_steered", RequestState.CANCELLED, 0),
    ("amend_rejected", RequestState.POSTED, 0),
]

PROGRESS_TOKEN_CASES: list[tuple[str, RequestState, int]] = [
    ("unblock", RequestState.WAITING, 0),
    ("worker_started", RequestState.QUEUED, 0),
    ("hedge_started", RequestState.RUNNING, 1),
    ("hedge_started", RequestState.RUNNING, 2),
    ("worker_steered", RequestState.RUNNING, 1),
    ("result_ready", RequestState.RUNNING, 1),
    ("result_ready", RequestState.RUNNING, 2),
    ("old_result_ready", RequestState.RUNNING, 1),
    ("old_result_ready", RequestState.RUNNING, 2),
    ("worker_failed_retry", RequestState.RUNNING, 1),
    ("worker_failed_retry", RequestState.RUNNING, 2),
    ("worker_failed_final", RequestState.RUNNING, 1),
    ("worker_failed_final", RequestState.RUNNING, 2),
    ("requeue", RequestState.RUNNING, 1),
    ("amend_in_place", RequestState.WAITING, 0),
    ("amend_in_place", RequestState.QUEUED, 0),
    ("amend_steer", RequestState.RUNNING, 1),
    ("amend_restart", RequestState.RUNNING, 1),
    ("amend_restart", RequestState.READY, 0),
    ("cancel", RequestState.RUNNING, 1),
    ("post_full", RequestState.READY, 0),
]

WALK_WORKER_IDS: list[str] = [WORKER_ID, HEDGE_WORKER_ID, "worker-3"]


def build_history_context_for(request: Request) -> HistoryContext:
    """Return the walker's identifier bundle for one of this file's requests."""
    worker_id = make_worker_id(WORKER_ID)

    context = HistoryContext(
        chat_id=request.chat_id,
        request_id=request.request_id,
        requester=request.requester,
        origin_message_id=request.origin_message_id,
        worker_id=worker_id,
    )

    return context


def build_walk_for(request: Request) -> WalkState:
    """Return the walker's view of where one of this file's requests stands."""
    tracked_ids: list[str] = []

    for one_worker in WALK_WORKER_IDS:
        if one_worker in request.active_workers:
            tracked_ids.append(one_worker)

    tracked_workers = tuple(make_worker_id(one_id) for one_id in tracked_ids)

    walk = WalkState(
        state=request.state,
        revision=request.revision,
        posted_revision=request.posted_revision,
        active_workers=tracked_workers,
    )

    return walk


def build_request_with_workers(state: RequestState, worker_count: int) -> Request:
    """Return a request in one state tracking the first ``worker_count`` of the walk's workers."""
    chosen_ids: list[str] = []

    for index in range(worker_count):
        chosen_ids.append(WALK_WORKER_IDS[index])

    tracked_workers = frozenset(chosen_ids)

    request = build_request_tracking(state, tracked_workers)

    return request


@pytest.mark.parametrize("state", ALL_STATES)
def test_the_history_walker_offers_exactly_the_legal_steps_with_no_worker(
    state: RequestState,
) -> None:
    """The walk's own idea of what is legal matches the hand-written rule table."""
    request = build_request_with_workers(state, 0)

    walk = build_walk_for(request)

    offered_tokens = legal_step_tokens(walk)

    sorted_offered = sorted(offered_tokens)

    expected_tokens = IDLE_TOKENS_BY_STATE[state]

    sorted_expected = sorted(expected_tokens)

    assert sorted_offered == sorted_expected


@pytest.mark.parametrize("state", ALL_STATES)
def test_the_history_walker_offers_exactly_the_legal_steps_with_a_worker(
    state: RequestState,
) -> None:
    """Tracking a worker changes which steps are legal, and changes exactly these."""
    request = build_request_with_workers(state, 1)

    walk = build_walk_for(request)

    offered_tokens = legal_step_tokens(walk)

    sorted_offered = sorted(offered_tokens)

    expected_tokens = BUSY_TOKENS_BY_STATE[state]

    sorted_expected = sorted(expected_tokens)

    assert sorted_offered == sorted_expected


def test_the_history_walker_withholds_a_first_start_from_a_request_that_has_one() -> None:
    """Which is the guard that keeps the walk from ever drawing an unhedged second worker."""
    idle_tokens = IDLE_TOKENS_BY_STATE[RequestState.QUEUED]

    busy_tokens = BUSY_TOKENS_BY_STATE[RequestState.QUEUED]

    assert "worker_started" in idle_tokens

    assert "worker_started" not in busy_tokens


def test_the_history_walker_withholds_a_hedge_from_a_request_with_nothing_to_hedge() -> None:
    """A hedge needs a worker already running, which the idle table therefore cannot offer."""
    idle_tokens = IDLE_TOKENS_BY_STATE[RequestState.RUNNING]

    busy_tokens = BUSY_TOKENS_BY_STATE[RequestState.RUNNING]

    assert "hedge_started" not in idle_tokens

    assert "hedge_started" in busy_tokens


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
def test_the_history_walker_offers_no_out_of_date_result_at_the_first_revision(
    state: RequestState,
) -> None:
    """There is no older revision to be out of date against while the request is at revision one."""
    request = build_request_with_workers(state, 1)

    first_revision_walk = evolve_walk_to_first_revision(request)

    offered_tokens = legal_step_tokens(first_revision_walk)

    assert "old_result_ready" not in offered_tokens


def evolve_walk_to_first_revision(request: Request) -> WalkState:
    """Return the walker's view of a request pulled back to its very first revision."""
    walk = build_walk_for(request)

    first_revision_walk = WalkState(
        state=walk.state,
        revision=1,
        posted_revision=None,
        active_workers=walk.active_workers,
    )

    return first_revision_walk


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_history_walker_offers_untracked_reports_on_terminal_requests(
    state: RequestState,
) -> None:
    """Legal histories deliberately include the worker reports that lost the race."""
    request = build_request_with_workers(state, 0)

    walk = build_walk_for(request)

    offered_tokens = legal_step_tokens(walk)

    assert "untracked_result_ready" in offered_tokens

    assert "untracked_worker_failed" in offered_tokens

    assert "untracked_worker_steered" in offered_tokens


@pytest.mark.parametrize("state", ALL_STATES)
def test_the_history_walker_offers_an_untracked_report_in_every_state(state: RequestState) -> None:
    """The rule is that an untracked report is legal everywhere, so the table says so everywhere."""
    idle_tokens = IDLE_TOKENS_BY_STATE[state]

    busy_tokens = BUSY_TOKENS_BY_STATE[state]

    for one_token in BASE_TOKENS:
        assert one_token in idle_tokens

        assert one_token in busy_tokens


@pytest.mark.parametrize(("token", "state", "worker_count"), UNCHANGED_TOKEN_CASES)
@given(drawn=st.data())
def test_every_unchanged_history_step_is_accepted_and_changes_nothing(
    token: str, state: RequestState, worker_count: int, drawn: DataObject
) -> None:
    """Each step the walker calls harmless really is accepted and really changes nothing."""
    request = build_request_with_workers(state, worker_count)

    context = build_history_context_for(request)

    walk = build_walk_for(request)

    offered_tokens = legal_step_tokens(walk)

    assert token in offered_tokens

    draw_function = cast(st.DrawFn, drawn.draw)

    event = draw_unchanged_step(draw_function, context, walk, 1, token)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize(("token", "state", "worker_count"), PROGRESS_TOKEN_CASES)
@given(drawn=st.data())
def test_every_progress_history_step_lands_where_the_walker_says(
    token: str, state: RequestState, worker_count: int, drawn: DataObject
) -> None:
    """Each step the walker calls a move is accepted and lands exactly where it claims.

    The worker set is part of "where": a step that got the state right and the worker set wrong
    would leave the walk and the fold disagreeing about what is still running, which is what every
    hedge and requeue rule reads.
    """
    request = build_request_with_workers(state, worker_count)

    context = build_history_context_for(request)

    walk = build_walk_for(request)

    offered_tokens = legal_step_tokens(walk)

    assert token in offered_tokens

    draw_function = cast(st.DrawFn, drawn.draw)

    event, next_walk = draw_progress_step(draw_function, context, walk, 1, token)

    result = transition(request, event)

    assert result.state == next_walk.state

    assert result.revision == next_walk.revision

    assert result.posted_revision == next_walk.posted_revision

    assert result.active_workers == frozenset(next_walk.active_workers)


@given(LEGAL_HISTORIES)
def test_a_legal_history_never_raises_and_keeps_every_invariant(history: LegalHistory) -> None:
    """Folding transition over a legal walk cannot raise and cannot break an invariant."""
    current_request = create(history.created)

    assert current_request == history.initial_request

    previous_revision = current_request.revision

    terminal_state: RequestState | None = None

    for one_event in history.events:
        next_request = transition(current_request, one_event)

        assert next_request.revision >= previous_revision

        if terminal_state is not None:
            assert next_request.state == terminal_state

        state_is_terminal = next_request.state in TERMINAL_STATES

        if state_is_terminal:
            assert next_request.active_workers == frozenset()

            if terminal_state is None:
                terminal_state = next_request.state

        posted_revision_is_set = next_request.posted_revision is not None

        state_is_posted = next_request.state == RequestState.POSTED

        assert posted_revision_is_set == state_is_posted

        previous_revision = next_request.revision

        current_request = next_request

    assert current_request.state == history.final_state

    assert current_request.revision == history.final_revision

    assert current_request.active_workers == frozenset(history.final_active_workers)


@given(LEGAL_HISTORIES)
def test_only_a_running_request_ever_has_a_worker_live_on_it(history: LegalHistory) -> None:
    """Every state but RUNNING is reached with the worker set cleared, which is what RUNNING means.

    The implication is one-way on purpose: RUNNING with no worker is unreachable through a fold
    but is deliberately representable, because the hedge rule has to be able to refuse it.
    """
    current_request = create(history.created)

    assert current_request.active_workers == frozenset()

    for one_event in history.events:
        current_request = transition(current_request, one_event)

        worker_count = len(current_request.active_workers)

        request_has_a_worker = worker_count > 0

        if request_has_a_worker:
            assert current_request.state == RequestState.RUNNING


@given(POSTING_HISTORIES)
def test_a_history_that_reaches_posted_keeps_every_invariant(history: LegalHistory) -> None:
    """A walk driven through POSTED pins the half of the posted_revision rule the walk misses.

    The uniform walk reaches POSTED only under the deep profile, so that assertion is otherwise
    always comparing False against False.
    """
    current_request = create(history.created)

    posted_was_seen = False

    hedge_was_seen = False

    previous_revision = current_request.revision

    for one_event in history.events:
        next_request = transition(current_request, one_event)

        assert next_request.revision >= previous_revision

        worker_count = len(next_request.active_workers)

        if worker_count > 1:
            hedge_was_seen = True

        state_is_posted = next_request.state == RequestState.POSTED

        posted_revision_is_set = next_request.posted_revision is not None

        assert posted_revision_is_set == state_is_posted

        if state_is_posted:
            posted_was_seen = True

            assert next_request.posted_revision == next_request.revision

        previous_revision = next_request.revision

        current_request = next_request

    assert posted_was_seen

    assert hedge_was_seen

    assert current_request.state == RequestState.POSTED

    assert current_request.posted_revision is not None

    assert current_request.active_workers == frozenset()


@given(REQUESTS, st.lists(EVENTS, max_size=6))
def test_an_arbitrary_history_raises_nothing_but_illegal_transition_or_value_error(
    request: Request, events: list[Event]
) -> None:
    """Any request and any events: only the two documented errors ever escape transition."""
    current_request = request

    for one_event in events:
        try:
            next_request = transition(current_request, one_event)
        except IllegalTransition:
            continue
        except ValidationError as validation_error:
            validation_message = "transition let a pydantic ValidationError escape"

            raise AssertionError(validation_message) from validation_error
        except ValueError:
            continue
        except Exception as unexpected_error:
            raised_type_name = type(unexpected_error).__name__

            unexpected_message = f"transition raised {raised_type_name}"

            raise AssertionError(unexpected_message) from unexpected_error

        revalidated_request = Request.model_validate(next_request.model_dump())

        assert revalidated_request == next_request

        current_request = next_request

    assert isinstance(current_request, Request)


def build_chunk_post_for(request: Request, chunk_index: int, chunk_count: int) -> PostIntended:
    """Return one chunk of a full answer at the request's own revision."""
    post_key = f"{request.request_id}:{request.revision}:full:{chunk_index}"

    payload = make_outgoing_post(
        post_key=post_key,
        chat_id=request.chat_id,
        text="NVDA closed at 100.",
        reply_to=ORIGIN_MESSAGE_ID,
    )

    arguments = build_base_arguments(request)

    event = make_post_intended(
        **arguments,
        post_key=post_key,
        request_id=request.request_id,
        revision=request.revision,
        part="full",
        payload=payload,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
    )

    return event


def test_a_later_chunk_of_an_answer_leaves_a_posted_request_untouched() -> None:
    """A long answer posts as several events, and only the first of them finds the request READY.

    POSTED is terminal, so without this rule the second chunk would be refused and a long answer
    could only ever post its first part.
    """
    posted_request = build_request_tracking(RequestState.POSTED, frozenset())

    second_chunk = build_chunk_post_for(posted_request, 1, 2)

    result = transition(posted_request, second_chunk)

    assert result == posted_request


def test_a_first_chunk_arriving_at_a_posted_request_is_refused_as_a_duplicate() -> None:
    """The chunk index is what separates a continuation from the answer being posted twice."""
    posted_request = build_request_tracking(RequestState.POSTED, frozenset())

    repeat_of_the_whole_answer = build_chunk_post_for(posted_request, FIRST_CHUNK_INDEX, 1)

    with pytest.raises(IllegalTransition, match="already been posted"):
        transition(posted_request, repeat_of_the_whole_answer)


def test_a_later_chunk_naming_another_revision_is_refused_at_a_posted_request() -> None:
    """A chunk of a stale or future revision is not a continuation of the answer that was posted."""
    posted_request = build_request_tracking(RequestState.POSTED, frozenset())

    stale_key = f"{posted_request.request_id}:1:full:1"

    stale_payload = make_outgoing_post(
        post_key=stale_key,
        chat_id=posted_request.chat_id,
        text="an older answer",
        reply_to=ORIGIN_MESSAGE_ID,
    )

    arguments = build_base_arguments(posted_request)

    stale_chunk = make_post_intended(
        **arguments,
        post_key=stale_key,
        request_id=posted_request.request_id,
        revision=1,
        part="full",
        payload=stale_payload,
        chunk_index=1,
        chunk_count=2,
    )

    with pytest.raises(IllegalTransition, match="only revision 3 may be posted"):
        transition(posted_request, stale_chunk)
