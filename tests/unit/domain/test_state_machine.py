"""Independent tests for the request state machine.

The tables in the first half of this file were transcribed by hand from the rule table in the
Part 1.4 requirement. Nothing here reads ``TRANSITIONS`` to decide what to expect, so a
disagreement between this file and ``state_machine.py`` is a real disagreement about the spec
rather than a tautology. The two tables are deliberately separate statements:
``MATRIX_EXPECTATIONS`` says what one canonical event of each type does in each state, and
``EXPECTED_LEGAL_PAIRS`` says which keys the transition table itself must hold. Neither is
derived from the other.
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

from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.errors import DomainError, IllegalTransition
from chatagent.domain.events import (
    EVENT_TYPE_NAMES,
    AmendRejected,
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
    PostPart,
    RequestAmended,
    RequestCancelled,
    RequestCreated,
    RequestFailed,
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
from chatagent.domain.messages import ChatMessage, OutgoingPost
from chatagent.domain.requests import Request, RequestSpec, RequestState
from chatagent.domain.state_machine import (
    CHAT_EVENTS,
    REQUEST_EVENTS,
    TELEMETRY_EVENTS,
    TRANSITIONS,
    create,
    transition,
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

EXPECTED_EVENT_TYPE_NAMES: list[str] = [
    "MessageReceived",
    "BurstCollected",
    "IntakeDecided",
    "RequestCreated",
    "RequestAmended",
    "AmendRejected",
    "RequestCancelled",
    "RequestUnblocked",
    "RequestFailed",
    "WorkerStarted",
    "WorkerSteered",
    "WorkerFailed",
    "ToolCalled",
    "ResultReady",
    "ResultDiscarded",
    "PostIntended",
    "PostConfirmed",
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
    "ChatterIgnored",
    "ClarificationAsked",
    "ClarificationAnswered",
    "ClarificationExpired",
]

EXPECTED_TELEMETRY_EVENT_NAMES: list[str] = ["ToolCalled", "ResultDiscarded"]

EXPECTED_LATE_WORKER_EVENT_NAMES: list[str] = ["ResultReady", "WorkerFailed", "WorkerSteered"]

NON_FULL_POST_PARTS: list[str] = ["ack", "status", "fast", "clarify", "apology"]

ExpectationKind = Literal["value_error", "illegal", "unchanged", "moves", "posts"]


@dataclass(frozen=True)
class Expected:
    """What one ``(state, event type)`` cell of the matrix must produce."""

    kind: ExpectationKind

    state: RequestState | None

    revision_delta: int

    spec_replaced: bool


VALUE_ERROR = Expected(kind="value_error", state=None, revision_delta=0, spec_replaced=False)

ILLEGAL = Expected(kind="illegal", state=None, revision_delta=0, spec_replaced=False)

UNCHANGED = Expected(kind="unchanged", state=None, revision_delta=0, spec_replaced=False)

MOVES_TO_QUEUED = Expected(
    kind="moves", state=RequestState.QUEUED, revision_delta=0, spec_replaced=False
)

MOVES_TO_RUNNING = Expected(
    kind="moves", state=RequestState.RUNNING, revision_delta=0, spec_replaced=False
)

MOVES_TO_READY = Expected(
    kind="moves", state=RequestState.READY, revision_delta=0, spec_replaced=False
)

MOVES_TO_CANCELLED = Expected(
    kind="moves", state=RequestState.CANCELLED, revision_delta=0, spec_replaced=False
)

MOVES_TO_FAILED = Expected(
    kind="moves", state=RequestState.FAILED, revision_delta=0, spec_replaced=False
)

AMEND_STAYS_WAITING = Expected(
    kind="moves", state=RequestState.WAITING, revision_delta=1, spec_replaced=True
)

AMEND_STAYS_QUEUED = Expected(
    kind="moves", state=RequestState.QUEUED, revision_delta=1, spec_replaced=True
)

POSTS_FULL = Expected(
    kind="posts", state=RequestState.POSTED, revision_delta=0, spec_replaced=False
)


def expectation_for_every_state(expectation: Expected) -> dict[RequestState, Expected]:
    """Return one expectation repeated once for each of the seven states."""
    table: dict[RequestState, Expected] = {}

    for one_state in ALL_STATES:
        table[one_state] = expectation

    return table


MATRIX_BY_EVENT_TYPE: dict[str, dict[RequestState, Expected]] = {
    "MessageReceived": expectation_for_every_state(VALUE_ERROR),
    "BurstCollected": expectation_for_every_state(VALUE_ERROR),
    "IntakeDecided": expectation_for_every_state(VALUE_ERROR),
    "PostConfirmed": expectation_for_every_state(VALUE_ERROR),
    "ChatterIgnored": expectation_for_every_state(VALUE_ERROR),
    "ClarificationAsked": expectation_for_every_state(VALUE_ERROR),
    "ClarificationAnswered": expectation_for_every_state(VALUE_ERROR),
    "ClarificationExpired": expectation_for_every_state(VALUE_ERROR),
    "ToolCalled": expectation_for_every_state(UNCHANGED),
    "ResultDiscarded": expectation_for_every_state(UNCHANGED),
    "RequestCreated": expectation_for_every_state(ILLEGAL),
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
        RequestState.WAITING: MOVES_TO_QUEUED,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "RequestFailed": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: MOVES_TO_FAILED,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "WorkerStarted": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: MOVES_TO_RUNNING,
        RequestState.RUNNING: ILLEGAL,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: ILLEGAL,
        RequestState.CANCELLED: ILLEGAL,
        RequestState.FAILED: ILLEGAL,
    },
    "WorkerSteered": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: MOVES_TO_RUNNING,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: UNCHANGED,
        RequestState.CANCELLED: UNCHANGED,
        RequestState.FAILED: UNCHANGED,
    },
    "WorkerFailed": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: MOVES_TO_QUEUED,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: UNCHANGED,
        RequestState.CANCELLED: UNCHANGED,
        RequestState.FAILED: UNCHANGED,
    },
    "ResultReady": {
        RequestState.WAITING: ILLEGAL,
        RequestState.QUEUED: ILLEGAL,
        RequestState.RUNNING: MOVES_TO_READY,
        RequestState.READY: ILLEGAL,
        RequestState.POSTED: UNCHANGED,
        RequestState.CANCELLED: UNCHANGED,
        RequestState.FAILED: UNCHANGED,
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


def build_matrix_expectations() -> dict[tuple[RequestState, str], Expected]:
    """Return the full seven-by-twenty-one matrix, keyed by state and event type name."""
    table: dict[tuple[RequestState, str], Expected] = {}

    for one_type in EXPECTED_EVENT_TYPE_NAMES:
        per_state = MATRIX_BY_EVENT_TYPE[one_type]

        for one_state in ALL_STATES:
            one_expectation = per_state[one_state]

            table[(one_state, one_type)] = one_expectation

    return table


MATRIX_EXPECTATIONS: dict[tuple[RequestState, str], Expected] = build_matrix_expectations()

EXPECTED_LEGAL_PAIRS: list[tuple[RequestState, str]] = [
    (RequestState.WAITING, "RequestUnblocked"),
    (RequestState.WAITING, "RequestAmended"),
    (RequestState.WAITING, "RequestCancelled"),
    (RequestState.QUEUED, "WorkerStarted"),
    (RequestState.QUEUED, "RequestAmended"),
    (RequestState.QUEUED, "RequestCancelled"),
    (RequestState.RUNNING, "WorkerSteered"),
    (RequestState.RUNNING, "ResultReady"),
    (RequestState.RUNNING, "WorkerFailed"),
    (RequestState.RUNNING, "RequestFailed"),
    (RequestState.RUNNING, "RequestAmended"),
    (RequestState.RUNNING, "RequestCancelled"),
    (RequestState.READY, "RequestAmended"),
    (RequestState.READY, "RequestCancelled"),
    (RequestState.READY, "PostIntended"),
    (RequestState.POSTED, "AmendRejected"),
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

ALL_AMEND_MODES: list[str] = ["in_place", "steer", "restart"]

AMEND_TARGET_STATES: dict[tuple[RequestState, str], RequestState] = {
    (RequestState.WAITING, "in_place"): RequestState.WAITING,
    (RequestState.QUEUED, "in_place"): RequestState.QUEUED,
    (RequestState.RUNNING, "steer"): RequestState.RUNNING,
    (RequestState.RUNNING, "restart"): RequestState.QUEUED,
    (RequestState.READY, "restart"): RequestState.QUEUED,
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


MATRIX_CASES: list[tuple[RequestState, str]] = build_matrix_cases()

CHAT_ID = "chat-1"

REQUEST_ID = "request-1"

FOLLOW_UP_REQUEST_ID = "request-2"

DEPENDENCY_REQUEST_ID = "request-9"

USER_ID = "alice"

WORKER_ID = "worker-1"

ORIGIN_MESSAGE_ID = "message-1"

AMEND_MESSAGE_ID = "message-2"

AT = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)

AS_OF = datetime(2026, 11, 22, 11, 0, tzinfo=UTC)

RECEIVED_AT = datetime(2026, 11, 22, 11, 30, tzinfo=UTC)

EXPIRES_AT = datetime(2026, 11, 22, 12, 5, tzinfo=UTC)


def build_base_spec() -> RequestSpec:
    """Return the spec a request starts out with."""
    arguments: dict[str, Any] = {
        "question": "What is the NVDA price?",
        "tickers": ("NVDA",),
        "as_of": AS_OF,
        "cost_class": "quick",
    }

    request_spec = RequestSpec(**arguments)

    return request_spec


def build_amended_spec() -> RequestSpec:
    """Return the spec an amendment replaces the original with."""
    arguments: dict[str, Any] = {
        "question": "What is the NVDA price over the last five years?",
        "tickers": ("NVDA", "AMD"),
        "as_of": AS_OF,
        "cost_class": "deep",
    }

    request_spec = RequestSpec(**arguments)

    return request_spec


BASE_SPEC = build_base_spec()

AMENDED_SPEC = build_amended_spec()


def build_request_in(state: RequestState) -> Request:
    """Return a request sitting in one state at revision three, with no dependencies.

    Revision three is chosen so that a strictly older revision and a strictly newer one both
    exist, which is what the stale and future result rules need.
    """
    arguments: dict[str, Any] = {
        "request_id": REQUEST_ID,
        "chat_id": CHAT_ID,
        "requester": USER_ID,
        "origin_message_id": ORIGIN_MESSAGE_ID,
        "seq": 0,
        "revision": 3,
        "spec": BASE_SPEC,
        "state": state,
        "depends_on": frozenset(),
        "replaces": None,
        "posted_revision": None,
    }

    if state == RequestState.POSTED:
        arguments["posted_revision"] = 3

    request = Request(**arguments)

    return request


def build_waiting_request_with_a_dependency() -> Request:
    """Return a WAITING request that really is waiting on another request."""
    arguments: dict[str, Any] = {
        "request_id": REQUEST_ID,
        "chat_id": CHAT_ID,
        "requester": USER_ID,
        "origin_message_id": ORIGIN_MESSAGE_ID,
        "seq": 0,
        "revision": 3,
        "spec": BASE_SPEC,
        "state": RequestState.WAITING,
        "depends_on": frozenset({DEPENDENCY_REQUEST_ID}),
        "replaces": None,
        "posted_revision": None,
    }

    request = Request(**arguments)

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
    message_arguments: dict[str, Any] = {
        "message_id": ORIGIN_MESSAGE_ID,
        "chat_id": request.chat_id,
        "sender": USER_ID,
        "text": "NVDA price?",
        "reply_to": None,
        "received_at": RECEIVED_AT,
        "seq": 0,
    }

    chat_message = ChatMessage(**message_arguments)

    arguments = build_base_arguments(request)

    arguments["type"] = "MessageReceived"

    arguments["message"] = chat_message

    event = MessageReceived(**arguments)

    return event


def build_burst_collected(request: Request) -> BurstCollected:
    """Return a BurstCollected for the request's chat."""
    arguments = build_base_arguments(request)

    arguments["type"] = "BurstCollected"

    arguments["user_id"] = USER_ID

    arguments["message_ids"] = (ORIGIN_MESSAGE_ID,)

    event = BurstCollected(**arguments)

    return event


def build_intake_decided(request: Request) -> IntakeDecided:
    """Return an IntakeDecided for the request's chat."""
    decision_arguments: dict[str, Any] = {
        "kind": "new",
        "target_request_id": None,
        "standalone_question": "What is the NVDA price?",
        "tickers": ("NVDA",),
        "depends_on": frozenset(),
        "cost_class": "quick",
        "confidence": "high",
    }

    intake_decision = IntakeDecision(**decision_arguments)

    arguments = build_base_arguments(request)

    arguments["type"] = "IntakeDecided"

    arguments["message_ids"] = (ORIGIN_MESSAGE_ID,)

    arguments["decision"] = intake_decision

    arguments["source"] = "rule"

    arguments["model_call_id"] = None

    event = IntakeDecided(**arguments)

    return event


def build_created_request(chat_id: str) -> Request:
    """Return a request in the shape a RequestCreated event carries."""
    arguments: dict[str, Any] = {
        "request_id": REQUEST_ID,
        "chat_id": chat_id,
        "requester": USER_ID,
        "origin_message_id": ORIGIN_MESSAGE_ID,
        "seq": 0,
        "revision": 1,
        "spec": BASE_SPEC,
        "state": RequestState.QUEUED,
        "depends_on": frozenset(),
        "replaces": None,
        "posted_revision": None,
    }

    request = Request(**arguments)

    return request


def build_request_created(request: Request) -> RequestCreated:
    """Return a RequestCreated whose request is queued at its first revision."""
    created_request = build_created_request(request.chat_id)

    arguments = build_base_arguments(request)

    arguments["type"] = "RequestCreated"

    arguments["request"] = created_request

    event = RequestCreated(**arguments)

    return event


def build_request_amended_as(request: Request, mode: str, new_revision: int) -> RequestAmended:
    """Return a RequestAmended carrying one amendment mode and one new revision."""
    arguments = build_base_arguments(request)

    arguments["type"] = "RequestAmended"

    arguments["request_id"] = request.request_id

    arguments["new_revision"] = new_revision

    arguments["new_spec"] = AMENDED_SPEC

    arguments["amend_message_id"] = AMEND_MESSAGE_ID

    arguments["mode"] = mode

    event = RequestAmended(**arguments)

    return event


def build_request_amended(request: Request) -> RequestAmended:
    """Return the canonical RequestAmended: an in-place amend at the next revision."""
    next_revision = request.revision + 1

    event = build_request_amended_as(request, "in_place", next_revision)

    return event


def build_amend_rejected(request: Request) -> AmendRejected:
    """Return an AmendRejected naming a different follow-up request."""
    arguments = build_base_arguments(request)

    arguments["type"] = "AmendRejected"

    arguments["request_id"] = request.request_id

    arguments["reason"] = "the answer was already posted"

    arguments["follow_up_request_id"] = FOLLOW_UP_REQUEST_ID

    event = AmendRejected(**arguments)

    return event


def build_request_cancelled(request: Request) -> RequestCancelled:
    """Return a RequestCancelled naming the message that cancelled the request."""
    arguments = build_base_arguments(request)

    arguments["type"] = "RequestCancelled"

    arguments["request_id"] = request.request_id

    arguments["cancel_message_id"] = AMEND_MESSAGE_ID

    event = RequestCancelled(**arguments)

    return event


def build_request_unblocked(request: Request) -> RequestUnblocked:
    """Return a RequestUnblocked for the request."""
    arguments = build_base_arguments(request)

    arguments["type"] = "RequestUnblocked"

    arguments["request_id"] = request.request_id

    event = RequestUnblocked(**arguments)

    return event


def build_request_failed(request: Request) -> RequestFailed:
    """Return a RequestFailed for the request."""
    arguments = build_base_arguments(request)

    arguments["type"] = "RequestFailed"

    arguments["request_id"] = request.request_id

    arguments["last_reason"] = "internal"

    event = RequestFailed(**arguments)

    return event


def build_worker_started_at(request: Request, revision: int) -> WorkerStarted:
    """Return a WorkerStarted naming one revision."""
    arguments = build_base_arguments(request)

    arguments["type"] = "WorkerStarted"

    arguments["request_id"] = request.request_id

    arguments["revision"] = revision

    arguments["attempt"] = 1

    arguments["worker_id"] = WORKER_ID

    event = WorkerStarted(**arguments)

    return event


def build_worker_started(request: Request) -> WorkerStarted:
    """Return the canonical WorkerStarted, at the request's own revision."""
    event = build_worker_started_at(request, request.revision)

    return event


def build_worker_steered_at(request: Request, revision: int) -> WorkerSteered:
    """Return a WorkerSteered naming one revision."""
    arguments = build_base_arguments(request)

    arguments["type"] = "WorkerSteered"

    arguments["request_id"] = request.request_id

    arguments["revision"] = revision

    arguments["worker_id"] = WORKER_ID

    event = WorkerSteered(**arguments)

    return event


def build_worker_steered(request: Request) -> WorkerSteered:
    """Return the canonical WorkerSteered, at the request's own revision."""
    event = build_worker_steered_at(request, request.revision)

    return event


def build_worker_failed_at(request: Request, revision: int, will_retry: bool) -> WorkerFailed:
    """Return a WorkerFailed naming one revision and one retry decision."""
    arguments = build_base_arguments(request)

    arguments["type"] = "WorkerFailed"

    arguments["request_id"] = request.request_id

    arguments["revision"] = revision

    arguments["attempt"] = 1

    arguments["worker_id"] = WORKER_ID

    arguments["reason"] = "timeout"

    arguments["will_retry"] = will_retry

    event = WorkerFailed(**arguments)

    return event


def build_worker_failed(request: Request) -> WorkerFailed:
    """Return the canonical WorkerFailed: a retryable failure at the request's own revision."""
    event = build_worker_failed_at(request, request.revision, True)

    return event


def build_tool_called(request: Request) -> ToolCalled:
    """Return a ToolCalled for the request."""
    arguments = build_base_arguments(request)

    arguments["type"] = "ToolCalled"

    arguments["request_id"] = request.request_id

    arguments["worker_id"] = WORKER_ID

    arguments["tool"] = "price"

    arguments["args_hash"] = "hash-1"

    arguments["cache_hit"] = False

    event = ToolCalled(**arguments)

    return event


def build_result_ready_at(request: Request, revision: int) -> ResultReady:
    """Return a ResultReady naming one revision."""
    arguments = build_base_arguments(request)

    arguments["type"] = "ResultReady"

    arguments["request_id"] = request.request_id

    arguments["revision"] = revision

    arguments["worker_id"] = WORKER_ID

    arguments["attempt"] = 1

    arguments["answer"] = "NVDA closed at 100."

    arguments["model_call_id"] = None

    event = ResultReady(**arguments)

    return event


def build_result_ready(request: Request) -> ResultReady:
    """Return the canonical ResultReady, at the request's own revision."""
    event = build_result_ready_at(request, request.revision)

    return event


def build_result_discarded(request: Request) -> ResultDiscarded:
    """Return a ResultDiscarded for the request."""
    arguments = build_base_arguments(request)

    arguments["type"] = "ResultDiscarded"

    arguments["request_id"] = request.request_id

    arguments["revision"] = request.revision

    arguments["reason"] = "stale_revision"

    event = ResultDiscarded(**arguments)

    return event


def build_post_intended_as(request: Request, part: str, revision: int) -> PostIntended:
    """Return a PostIntended that names the request, one part and one revision."""
    post_key = f"{request.request_id}:{revision}:{part}"

    payload_arguments: dict[str, Any] = {
        "post_key": post_key,
        "chat_id": request.chat_id,
        "text": "NVDA closed at 100.",
        "reply_to": ORIGIN_MESSAGE_ID,
    }

    payload = OutgoingPost(**payload_arguments)

    arguments = build_base_arguments(request)

    arguments["type"] = "PostIntended"

    arguments["post_key"] = post_key

    arguments["request_id"] = request.request_id

    arguments["revision"] = revision

    arguments["part"] = part

    arguments["payload"] = payload

    event = PostIntended(**arguments)

    return event


def build_unlinked_post_intended(request: Request, part: str) -> PostIntended:
    """Return a PostIntended that names no request and no revision at all."""
    post_key = f"{request.chat_id}:{part}"

    payload_arguments: dict[str, Any] = {
        "post_key": post_key,
        "chat_id": request.chat_id,
        "text": "working on it",
        "reply_to": None,
    }

    payload = OutgoingPost(**payload_arguments)

    arguments = build_base_arguments(request)

    arguments["type"] = "PostIntended"

    arguments["post_key"] = post_key

    arguments["request_id"] = None

    arguments["revision"] = None

    arguments["part"] = part

    arguments["payload"] = payload

    event = PostIntended(**arguments)

    return event


def build_post_intended(request: Request) -> PostIntended:
    """Return the canonical PostIntended: a full answer at the request's own revision."""
    event = build_post_intended_as(request, "full", request.revision)

    return event


def build_post_confirmed(request: Request) -> PostConfirmed:
    """Return a PostConfirmed for the request's chat."""
    arguments = build_base_arguments(request)

    arguments["type"] = "PostConfirmed"

    arguments["post_key"] = f"{request.request_id}:{request.revision}:full"

    arguments["platform_message_id"] = "message-3"

    event = PostConfirmed(**arguments)

    return event


def build_chatter_ignored(request: Request) -> ChatterIgnored:
    """Return a ChatterIgnored for the request's chat."""
    arguments = build_base_arguments(request)

    arguments["type"] = "ChatterIgnored"

    arguments["message_id"] = ORIGIN_MESSAGE_ID

    event = ChatterIgnored(**arguments)

    return event


def build_clarification_asked(request: Request) -> ClarificationAsked:
    """Return a ClarificationAsked for the request's chat."""
    arguments = build_base_arguments(request)

    arguments["type"] = "ClarificationAsked"

    arguments["user_id"] = USER_ID

    arguments["request_id"] = request.request_id

    arguments["message_ids"] = (ORIGIN_MESSAGE_ID,)

    arguments["question"] = "which five years?"

    arguments["expires_at"] = EXPIRES_AT

    event = ClarificationAsked(**arguments)

    return event


def build_clarification_answered(request: Request) -> ClarificationAnswered:
    """Return a ClarificationAnswered for the request's chat."""
    arguments = build_base_arguments(request)

    arguments["type"] = "ClarificationAnswered"

    arguments["user_id"] = USER_ID

    arguments["answer_message_id"] = AMEND_MESSAGE_ID

    event = ClarificationAnswered(**arguments)

    return event


def build_clarification_expired(request: Request) -> ClarificationExpired:
    """Return a ClarificationExpired for the request's chat."""
    arguments = build_base_arguments(request)

    arguments["type"] = "ClarificationExpired"

    arguments["user_id"] = USER_ID

    event = ClarificationExpired(**arguments)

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
    "RequestFailed": build_request_failed,
    "WorkerStarted": build_worker_started,
    "WorkerSteered": build_worker_steered,
    "WorkerFailed": build_worker_failed,
    "ToolCalled": build_tool_called,
    "ResultReady": build_result_ready,
    "ResultDiscarded": build_result_discarded,
    "PostIntended": build_post_intended,
    "PostConfirmed": build_post_confirmed,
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


def expected_request_for(request: Request, expectation: Expected) -> Request:
    """Return the request the matrix expects a state-changing cell to produce."""
    if expectation.kind == "posts":
        posted_request = evolve(
            request, state=RequestState.POSTED, posted_revision=request.revision
        )

        return posted_request

    target_state = expectation.state

    if expectation.revision_delta == 0:
        moved_request = evolve(request, state=target_state)

        return moved_request

    next_revision = request.revision + expectation.revision_delta

    amended_request = evolve(request, state=target_state, revision=next_revision, spec=AMENDED_SPEC)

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
    """The twenty-one event names this file reasons about are the union's own membership."""
    published_names = list(EVENT_TYPE_NAMES)

    sorted_published = sorted(published_names)

    sorted_expected = sorted(EXPECTED_EVENT_TYPE_NAMES)

    assert sorted_published == sorted_expected

    assert len(EXPECTED_EVENT_TYPE_NAMES) == 21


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


def test_chat_events_are_exactly_the_eight_chat_level_types() -> None:
    """CHAT_EVENTS holds the eight types that address a chat rather than one request."""
    expected_chat_events = frozenset(EXPECTED_CHAT_EVENT_NAMES)

    assert expected_chat_events == CHAT_EVENTS

    assert isinstance(CHAT_EVENTS, frozenset)


def test_telemetry_events_are_exactly_tool_called_and_result_discarded() -> None:
    """TELEMETRY_EVENTS holds only the two types that never change a request."""
    expected_telemetry_events = frozenset(EXPECTED_TELEMETRY_EVENT_NAMES)

    assert expected_telemetry_events == TELEMETRY_EVENTS

    assert isinstance(TELEMETRY_EVENTS, frozenset)


def test_request_events_are_every_type_that_is_not_chat_level() -> None:
    """REQUEST_EVENTS and CHAT_EVENTS partition the twenty-one types between them."""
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


def test_matrix_expectation_table_covers_every_state_and_event_pair() -> None:
    """The hand-written matrix holds one cell for all seven states by twenty-one types."""
    table_keys = set(MATRIX_EXPECTATIONS.keys())

    case_keys = set(MATRIX_CASES)

    missing_keys = case_keys - table_keys

    extra_keys = table_keys - case_keys

    sorted_missing = sorted(missing_keys)

    sorted_extra = sorted(extra_keys)

    assert sorted_missing == []

    assert sorted_extra == []

    assert len(MATRIX_EXPECTATIONS) == 147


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

    assert len(EXPECTED_LEGAL_PAIRS) == 16


def test_every_transition_handler_is_callable() -> None:
    """Every value in the transition table is a handler the machine can call."""
    uncallable_keys: list[tuple[RequestState, str]] = []

    for one_key in TRANSITIONS:
        one_handler = TRANSITIONS[one_key]

        handler_is_callable = callable(one_handler)

        if not handler_is_callable:
            uncallable_keys.append(one_key)

    assert uncallable_keys == []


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


@pytest.mark.parametrize(("state", "event_type"), MATRIX_CASES)
def test_every_state_and_event_pair_is_decided(state: RequestState, event_type: str) -> None:
    """Each of the 147 pairs produces the exact request the rule table says, or an error."""
    expectation = MATRIX_EXPECTATIONS[(state, event_type)]

    request = build_request_in(state)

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


def test_waiting_request_unblocked_moves_to_queued() -> None:
    """WAITING plus RequestUnblocked queues the request."""
    request = build_request_in(RequestState.WAITING)

    event = build_request_unblocked(request)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.revision == 3

    assert result.posted_revision is None


def test_waiting_request_unblocked_keeps_its_dependencies() -> None:
    """Unblocking changes the state and nothing else, so the dependency list survives."""
    request = build_waiting_request_with_a_dependency()

    event = build_request_unblocked(request)

    result = transition(request, event)

    expected_request = evolve(request, state=RequestState.QUEUED)

    assert result == expected_request

    assert result.depends_on == frozenset({DEPENDENCY_REQUEST_ID})


def test_queued_worker_started_at_the_current_revision_runs() -> None:
    """QUEUED plus WorkerStarted at the current revision starts the run."""
    request = build_request_in(RequestState.QUEUED)

    event = build_worker_started_at(request, 3)

    result = transition(request, event)

    assert result.state == RequestState.RUNNING


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_queued_worker_started_at_another_revision_is_illegal(revision: int) -> None:
    """A WorkerStarted that names any revision but the current one is illegal."""
    request = build_request_in(RequestState.QUEUED)

    event = build_worker_started_at(request, revision)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_running_worker_steered_at_the_current_revision_keeps_running() -> None:
    """RUNNING plus WorkerSteered at the current revision leaves the request running."""
    request = build_request_in(RequestState.RUNNING)

    event = build_worker_steered_at(request, 3)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_running_worker_steered_at_another_revision_is_illegal(revision: int) -> None:
    """A WorkerSteered on a running request must name the revision the request is at."""
    request = build_request_in(RequestState.RUNNING)

    event = build_worker_steered_at(request, revision)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_running_result_ready_at_the_current_revision_becomes_ready() -> None:
    """RUNNING plus ResultReady at the current revision makes the answer available."""
    request = build_request_in(RequestState.RUNNING)

    event = build_result_ready_at(request, 3)

    result = transition(request, event)

    assert result.state == RequestState.READY

    assert result.revision == 3

    assert result.posted_revision is None


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
@pytest.mark.parametrize("revision", [1, 2])
def test_stale_result_ready_leaves_a_non_terminal_request_unchanged(
    state: RequestState, revision: int
) -> None:
    """A result for an older revision is stale, so the request does not move."""
    request = build_request_in(state)

    event = build_result_ready_at(request, revision)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
def test_future_result_ready_on_a_non_terminal_request_is_illegal(state: RequestState) -> None:
    """A result from a revision that does not exist yet is a bug, not a race."""
    request = build_request_in(state)

    event = build_result_ready_at(request, 4)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_running_worker_failed_with_a_retry_returns_to_the_queue() -> None:
    """RUNNING plus WorkerFailed that will retry puts the request back in the queue."""
    request = build_request_in(RequestState.RUNNING)

    event = build_worker_failed_at(request, 3, True)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.revision == 3


def test_running_worker_failed_without_a_retry_keeps_running() -> None:
    """RUNNING plus a final WorkerFailed stays running until the RequestFailed follows."""
    request = build_request_in(RequestState.RUNNING)

    event = build_worker_failed_at(request, 3, False)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_running_worker_failed_ignores_the_revision_it_names(revision: int) -> None:
    """The rule table puts no revision guard on WorkerFailed, so any revision still retries."""
    request = build_request_in(RequestState.RUNNING)

    event = build_worker_failed_at(request, revision, True)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED


def test_running_request_failed_fails_the_request() -> None:
    """RUNNING plus RequestFailed ends the request without an answer."""
    request = build_request_in(RequestState.RUNNING)

    event = build_request_failed(request)

    result = transition(request, event)

    assert result.state == RequestState.FAILED

    assert result.posted_revision is None


@pytest.mark.parametrize("state", [RequestState.WAITING, RequestState.QUEUED])
def test_in_place_amendment_keeps_the_state_and_replaces_the_spec(state: RequestState) -> None:
    """WAITING or QUEUED plus an in-place amendment keeps the state at the next revision."""
    request = build_request_in(state)

    event = build_request_amended_as(request, "in_place", 4)

    result = transition(request, event)

    assert result.state == state

    assert result.revision == 4

    assert result.spec == AMENDED_SPEC

    assert result.posted_revision is None


def test_steer_amendment_keeps_a_running_request_running() -> None:
    """RUNNING plus a steer amendment stays running at the next revision."""
    request = build_request_in(RequestState.RUNNING)

    event = build_request_amended_as(request, "steer", 4)

    result = transition(request, event)

    assert result.state == RequestState.RUNNING

    assert result.revision == 4

    assert result.spec == AMENDED_SPEC


@pytest.mark.parametrize("state", [RequestState.RUNNING, RequestState.READY])
def test_restart_amendment_returns_the_request_to_the_queue(state: RequestState) -> None:
    """RUNNING or READY plus a restart amendment requeues the request at the next revision."""
    request = build_request_in(state)

    event = build_request_amended_as(request, "restart", 4)

    result = transition(request, event)

    assert result.state == RequestState.QUEUED

    assert result.revision == 4

    assert result.spec == AMENDED_SPEC


@pytest.mark.parametrize(("state", "mode", "target_state"), LEGAL_AMEND_CASES)
def test_every_allowed_amendment_lands_in_its_table_state(
    state: RequestState, mode: str, target_state: RequestState
) -> None:
    """Each allowed state and mode pair lands where the hand-written table says it does."""
    request = build_request_in(state)

    event = build_request_amended_as(request, mode, 4)

    result = transition(request, event)

    expected_request = evolve(request, state=target_state, revision=4, spec=AMENDED_SPEC)

    assert result == expected_request


@pytest.mark.parametrize(("state", "mode"), ILLEGAL_AMEND_CASES)
def test_an_amendment_mode_the_state_does_not_allow_is_illegal(
    state: RequestState, mode: str
) -> None:
    """Every state and mode pair outside the rule table raises, at the right next revision."""
    request = build_request_in(state)

    event = build_request_amended_as(request, mode, 4)

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("new_revision", [1, 2, 3, 5])
@pytest.mark.parametrize("state", [RequestState.WAITING, RequestState.QUEUED])
def test_an_amendment_that_skips_or_repeats_a_revision_is_illegal(
    state: RequestState, new_revision: int
) -> None:
    """An amendment must claim exactly one revision more than the request already has."""
    request = build_request_in(state)

    event = build_request_amended_as(request, "in_place", new_revision)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_posted_amend_rejected_stays_posted() -> None:
    """POSTED plus AmendRejected records the rejection and leaves the request posted."""
    request = build_request_in(RequestState.POSTED)

    event = build_amend_rejected(request)

    result = transition(request, event)

    assert result == request

    assert result.state == RequestState.POSTED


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
    """An amendment is only ever rejected because the answer was posted."""
    request = build_request_in(state)

    event = build_amend_rejected(request)

    with pytest.raises(IllegalTransition):
        transition(request, event)


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
def test_cancel_from_any_earlier_state_cancels(state: RequestState) -> None:
    """A cancel is legal from every state before the answer is posted."""
    request = build_request_in(state)

    event = build_request_cancelled(request)

    result = transition(request, event)

    assert result.state == RequestState.CANCELLED

    assert result.revision == 3

    assert result.posted_revision is None


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_cancel_on_a_terminal_request_is_illegal(state: RequestState) -> None:
    """There is nothing left to cancel once a request has ended."""
    request = build_request_in(state)

    event = build_request_cancelled(request)

    with pytest.raises(IllegalTransition):
        transition(request, event)


def test_ready_full_post_at_the_current_revision_posts() -> None:
    """READY plus a full PostIntended at the current revision posts the answer."""
    request = build_request_in(RequestState.READY)

    event = build_post_intended_as(request, "full", 3)

    result = transition(request, event)

    assert result.state == RequestState.POSTED

    assert result.revision == 3

    assert result.posted_revision == 3


@pytest.mark.parametrize("revision", [1, 2, 4])
def test_ready_full_post_at_another_revision_is_illegal(revision: int) -> None:
    """A full post must name the revision the ready answer belongs to."""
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


@pytest.mark.parametrize("event_type", EXPECTED_LATE_WORKER_EVENT_NAMES)
@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_a_late_worker_event_on_a_terminal_request_changes_nothing(
    state: RequestState, event_type: str
) -> None:
    """A worker that lost the race is not an error, so its event is simply dropped."""
    request = build_request_in(state)

    event = build_canonical_event(event_type, request)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize(
    "event_type",
    [
        "RequestCreated",
        "RequestUnblocked",
        "RequestFailed",
        "WorkerStarted",
        "PostIntended",
        "RequestCancelled",
    ],
)
@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_any_other_event_on_a_terminal_request_is_illegal(
    state: RequestState, event_type: str
) -> None:
    """Only the three late worker events survive a terminal request."""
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


@pytest.mark.parametrize("revision", [1, 2, 3, 4])
@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_terminal_check_runs_before_the_stale_result_check(
    state: RequestState, revision: int
) -> None:
    """A late ResultReady on a terminal request is dropped whatever revision it names."""
    request = build_request_in(state)

    event = build_result_ready_at(request, revision)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", [RequestState.WAITING, RequestState.QUEUED, RequestState.READY])
def test_the_stale_result_check_runs_before_the_transition_lookup(state: RequestState) -> None:
    """A stale result is dropped even in states the transition table never mentions it in."""
    request = build_request_in(state)

    lookup_key = (state, "ResultReady")

    assert lookup_key not in TRANSITIONS

    event = build_result_ready_at(request, 2)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_telemetry_check_runs_before_the_terminal_check(state: RequestState) -> None:
    """A ToolCalled on a terminal request is dropped rather than rejected."""
    request = build_request_in(state)

    event = build_tool_called(request)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_partial_post_check_runs_before_the_terminal_check(state: RequestState) -> None:
    """An ack or status post on a terminal request is dropped rather than rejected."""
    request = build_request_in(state)

    event = build_post_intended_as(request, "status", request.revision)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_chat_event_check_runs_before_the_terminal_check(state: RequestState) -> None:
    """A chat-level event is a caller bug even when the request has already ended."""
    request = build_request_in(state)

    event = build_post_confirmed(request)

    assert_raises_plain_value_error(request, event)


def test_create_accepts_a_queued_request_without_dependencies() -> None:
    """A request with nothing to wait for starts queued at its first revision."""
    request = build_created_request(CHAT_ID)

    arguments: dict[str, Any] = {
        "type": "RequestCreated",
        "event_id": "event-1",
        "chat_id": CHAT_ID,
        "at": AT,
        "causation_id": None,
        "request": request,
    }

    event = RequestCreated(**arguments)

    result = create(event)

    assert result == request

    assert result.state == RequestState.QUEUED

    assert result.revision == 1

    assert result.posted_revision is None


def test_create_accepts_a_waiting_request_with_dependencies() -> None:
    """A request that depends on another starts waiting at its first revision."""
    arguments: dict[str, Any] = {
        "request_id": REQUEST_ID,
        "chat_id": CHAT_ID,
        "requester": USER_ID,
        "origin_message_id": ORIGIN_MESSAGE_ID,
        "seq": 0,
        "revision": 1,
        "spec": BASE_SPEC,
        "state": RequestState.WAITING,
        "depends_on": frozenset({DEPENDENCY_REQUEST_ID}),
        "replaces": None,
        "posted_revision": None,
    }

    request = Request(**arguments)

    event_arguments: dict[str, Any] = {
        "type": "RequestCreated",
        "event_id": "event-1",
        "chat_id": CHAT_ID,
        "at": AT,
        "causation_id": None,
        "request": request,
    }

    event = RequestCreated(**event_arguments)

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
    arguments: dict[str, Any] = {
        "request_id": REQUEST_ID,
        "chat_id": CHAT_ID,
        "requester": USER_ID,
        "origin_message_id": ORIGIN_MESSAGE_ID,
        "seq": 0,
        "revision": 1,
        "spec": BASE_SPEC,
        "state": state,
        "depends_on": dependencies,
        "replaces": None,
        "posted_revision": None,
    }

    request = Request(**arguments)

    event = build_inconsistent_request_created(request)

    with pytest.raises(IllegalTransition) as illegal_info:
        create(event)

    illegal_error = illegal_info.value

    assert illegal_error.state == state


@pytest.mark.parametrize("revision", [2, 3, 7])
def test_create_rejects_a_request_past_its_first_revision(revision: int) -> None:
    """A created request has never been amended, so it is always at revision one."""
    arguments: dict[str, Any] = {
        "request_id": REQUEST_ID,
        "chat_id": CHAT_ID,
        "requester": USER_ID,
        "origin_message_id": ORIGIN_MESSAGE_ID,
        "seq": 0,
        "revision": revision,
        "spec": BASE_SPEC,
        "state": RequestState.QUEUED,
        "depends_on": frozenset(),
        "replaces": None,
        "posted_revision": None,
    }

    request = Request(**arguments)

    event = build_inconsistent_request_created(request)

    with pytest.raises(IllegalTransition):
        create(event)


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


EXPECTED_TOKENS_BY_STATE: dict[RequestState, list[str]] = {
    RequestState.WAITING: [
        "tool_called",
        "result_discarded",
        "post_partial",
        "stale_result_ready",
        "unblock",
        "amend_in_place",
        "cancel",
    ],
    RequestState.QUEUED: [
        "tool_called",
        "result_discarded",
        "post_partial",
        "stale_result_ready",
        "worker_started",
        "amend_in_place",
        "cancel",
    ],
    RequestState.RUNNING: [
        "tool_called",
        "result_discarded",
        "post_partial",
        "stale_result_ready",
        "worker_steered",
        "result_ready",
        "worker_failed_retry",
        "worker_failed_final",
        "request_failed",
        "amend_steer",
        "amend_restart",
        "cancel",
    ],
    RequestState.READY: [
        "tool_called",
        "result_discarded",
        "post_partial",
        "stale_result_ready",
        "amend_restart",
        "cancel",
        "post_full",
    ],
    RequestState.POSTED: [
        "tool_called",
        "result_discarded",
        "post_partial",
        "late_result_ready",
        "late_worker_failed",
        "late_worker_steered",
        "amend_rejected",
    ],
    RequestState.CANCELLED: [
        "tool_called",
        "result_discarded",
        "post_partial",
        "late_result_ready",
        "late_worker_failed",
        "late_worker_steered",
    ],
    RequestState.FAILED: [
        "tool_called",
        "result_discarded",
        "post_partial",
        "late_result_ready",
        "late_worker_failed",
        "late_worker_steered",
    ],
}

UNCHANGED_TOKEN_CASES: list[tuple[str, RequestState]] = [
    ("tool_called", RequestState.RUNNING),
    ("tool_called", RequestState.POSTED),
    ("result_discarded", RequestState.RUNNING),
    ("result_discarded", RequestState.CANCELLED),
    ("post_partial", RequestState.READY),
    ("post_partial", RequestState.FAILED),
    ("stale_result_ready", RequestState.QUEUED),
    ("stale_result_ready", RequestState.RUNNING),
    ("late_result_ready", RequestState.POSTED),
    ("late_result_ready", RequestState.CANCELLED),
    ("late_result_ready", RequestState.FAILED),
    ("late_worker_failed", RequestState.POSTED),
    ("late_worker_failed", RequestState.FAILED),
    ("late_worker_steered", RequestState.CANCELLED),
    ("amend_rejected", RequestState.POSTED),
]

PROGRESS_TOKEN_CASES: list[tuple[str, RequestState]] = [
    ("unblock", RequestState.WAITING),
    ("worker_started", RequestState.QUEUED),
    ("worker_steered", RequestState.RUNNING),
    ("result_ready", RequestState.RUNNING),
    ("worker_failed_retry", RequestState.RUNNING),
    ("worker_failed_final", RequestState.RUNNING),
    ("request_failed", RequestState.RUNNING),
    ("amend_in_place", RequestState.WAITING),
    ("amend_in_place", RequestState.QUEUED),
    ("amend_steer", RequestState.RUNNING),
    ("amend_restart", RequestState.RUNNING),
    ("amend_restart", RequestState.READY),
    ("cancel", RequestState.RUNNING),
    ("post_full", RequestState.READY),
]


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
    walk = WalkState(
        state=request.state,
        revision=request.revision,
        posted_revision=request.posted_revision,
    )

    return walk


@pytest.mark.parametrize("state", ALL_STATES)
def test_the_history_walker_offers_exactly_the_legal_steps(state: RequestState) -> None:
    """The random walk's own idea of what is legal matches the hand-written rule table."""
    offered_tokens = legal_step_tokens(state, 3)

    sorted_offered = sorted(offered_tokens)

    expected_tokens = EXPECTED_TOKENS_BY_STATE[state]

    sorted_expected = sorted(expected_tokens)

    assert sorted_offered == sorted_expected


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
def test_the_history_walker_offers_no_stale_result_at_the_first_revision(
    state: RequestState,
) -> None:
    """There is no older revision to be stale against while the request is at revision one."""
    offered_tokens = legal_step_tokens(state, 1)

    assert "stale_result_ready" not in offered_tokens


@pytest.mark.parametrize("state", TERMINAL_STATES)
def test_the_history_walker_offers_late_worker_events_on_terminal_requests(
    state: RequestState,
) -> None:
    """Legal histories deliberately include the worker events that lost the race."""
    offered_tokens = legal_step_tokens(state, 3)

    assert "late_result_ready" in offered_tokens

    assert "late_worker_failed" in offered_tokens

    assert "late_worker_steered" in offered_tokens


@pytest.mark.parametrize(("token", "state"), UNCHANGED_TOKEN_CASES)
@given(drawn=st.data())
def test_every_unchanged_history_step_is_accepted_and_changes_nothing(
    token: str, state: RequestState, drawn: DataObject
) -> None:
    """Each step the walker calls harmless really is accepted and really changes nothing."""
    request = build_request_in(state)

    context = build_history_context_for(request)

    walk = build_walk_for(request)

    offered_tokens = legal_step_tokens(state, walk.revision)

    assert token in offered_tokens

    draw_function = cast(st.DrawFn, drawn.draw)

    event = draw_unchanged_step(draw_function, context, walk, 1, token)

    result = transition(request, event)

    assert result == request


@pytest.mark.parametrize(("token", "state"), PROGRESS_TOKEN_CASES)
@given(drawn=st.data())
def test_every_progress_history_step_lands_where_the_walker_says(
    token: str, state: RequestState, drawn: DataObject
) -> None:
    """Each step the walker calls a move is accepted and lands exactly where it claims."""
    request = build_request_in(state)

    context = build_history_context_for(request)

    walk = build_walk_for(request)

    offered_tokens = legal_step_tokens(state, walk.revision)

    assert token in offered_tokens

    draw_function = cast(st.DrawFn, drawn.draw)

    event, next_walk = draw_progress_step(draw_function, context, walk, 1, token)

    result = transition(request, event)

    assert result.state == next_walk.state

    assert result.revision == next_walk.revision

    assert result.posted_revision == next_walk.posted_revision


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

        if state_is_terminal and terminal_state is None:
            terminal_state = next_request.state

        posted_revision_is_set = next_request.posted_revision is not None

        state_is_posted = next_request.state == RequestState.POSTED

        assert posted_revision_is_set == state_is_posted

        previous_revision = next_request.revision

        current_request = next_request

    assert current_request.state == history.final_state

    assert current_request.revision == history.final_revision


@given(POSTING_HISTORIES)
def test_a_history_that_reaches_posted_keeps_every_invariant(history: LegalHistory) -> None:
    """A walk driven through POSTED pins the half of the posted_revision rule the walk misses.

    The uniform walk reaches POSTED only under the deep profile, so that assertion is otherwise
    always comparing False against False.
    """
    current_request = create(history.created)

    posted_was_seen = False

    previous_revision = current_request.revision

    for one_event in history.events:
        next_request = transition(current_request, one_event)

        assert next_request.revision >= previous_revision

        state_is_posted = next_request.state == RequestState.POSTED

        posted_revision_is_set = next_request.posted_revision is not None

        assert posted_revision_is_set == state_is_posted

        if state_is_posted:
            posted_was_seen = True

            assert next_request.posted_revision == next_request.revision

        previous_revision = next_request.revision

        current_request = next_request

    assert posted_was_seen

    assert current_request.state == RequestState.POSTED

    assert current_request.posted_revision is not None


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
