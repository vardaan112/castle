"""Hypothesis strategies for legal event histories of one chat.

A legal history is a random walk over the request state machine that only ever emits an event the
current state allows. It starts from the ``RequestCreated`` that brought one request into being and
then takes a bounded number of steps, choosing uniformly among the events the rule table permits
from wherever it currently stands. Folding ``transition`` over such a history must never raise.

The walk deliberately visits the paths that look like errors but are not:

* a stale ``ResultReady``, naming a revision older than the current one, which the outbox fences
  rather than the state machine rejecting;
* late ``ResultReady``, ``WorkerFailed`` and ``WorkerSteered`` events on a request that has already
  posted, cancelled or failed, where the worker simply lost the race;
* telemetry and partial posts, which are legal in every state and change nothing.

``legal_step_tokens`` is the walker's own statement of what each state allows, written out as data
rather than read back from ``TRANSITIONS``. A test can therefore check the walker against the spec
before trusting any history it produces.

One history covers one request, because "only ever legal in the current state" is a property of a
single request's state machine. A history of a chat with several overlapping requests is an
interleaving of several of these, which a later part can build on top of this module.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from chatagent.domain.events import (
    AmendRejected,
    Event,
    PostIntended,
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
from chatagent.domain.ids import ChatId, MessageId, RequestId, Revision, UserId, WorkerId
from chatagent.domain.messages import OutgoingPost
from chatagent.domain.requests import Request, RequestState
from tests.strategies import (
    ANSWER_TEXTS,
    DISCARD_REASONS,
    FAILURE_REASONS,
    REQUEST_SPECS,
)

HISTORY_START = datetime(2026, 1, 1, tzinfo=UTC)

STEP_INTERVAL = timedelta(seconds=1)

MIN_HISTORY_STEPS = 1

MAX_HISTORY_STEPS = 12

MAX_DEPENDENCIES = 2

FIRST_WALK_REVISION = 1

SIMPLE_ID_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-"

MAX_SIMPLE_ID_LENGTH = 8

TOOL_NAME_VALUES = ["price", "fundamentals", "news", "portfolio"]

PARTIAL_POST_PART_VALUES = ["ack", "status", "fast", "clarify", "apology"]

TERMINAL_WALK_STATES = [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED]

TOOL_CALLED = "tool_called"

RESULT_DISCARDED = "result_discarded"

POST_PARTIAL = "post_partial"

STALE_RESULT_READY = "stale_result_ready"

LATE_RESULT_READY = "late_result_ready"

LATE_WORKER_FAILED = "late_worker_failed"

LATE_WORKER_STEERED = "late_worker_steered"

AMEND_REJECTED = "amend_rejected"

UNBLOCK = "unblock"

WORKER_STARTED = "worker_started"

WORKER_STEERED = "worker_steered"

RESULT_READY = "result_ready"

WORKER_FAILED_RETRY = "worker_failed_retry"

WORKER_FAILED_FINAL = "worker_failed_final"

REQUEST_FAILED = "request_failed"

AMEND_IN_PLACE = "amend_in_place"

AMEND_STEER = "amend_steer"

AMEND_RESTART = "amend_restart"

CANCEL = "cancel"

POST_FULL = "post_full"

UNCHANGED_STEP_TOKENS = [
    TOOL_CALLED,
    RESULT_DISCARDED,
    POST_PARTIAL,
    STALE_RESULT_READY,
    LATE_RESULT_READY,
    LATE_WORKER_FAILED,
    LATE_WORKER_STEERED,
    AMEND_REJECTED,
]

SIMPLE_IDS: SearchStrategy[str] = st.text(
    alphabet=SIMPLE_ID_ALPHABET, min_size=1, max_size=MAX_SIMPLE_ID_LENGTH
)

ATTEMPT_NUMBERS: SearchStrategy[int] = st.integers(min_value=1, max_value=3)

HISTORY_TOOL_NAMES: SearchStrategy[str] = st.sampled_from(TOOL_NAME_VALUES)

PARTIAL_POST_PARTS: SearchStrategy[str] = st.sampled_from(PARTIAL_POST_PART_VALUES)

FLAGS: SearchStrategy[bool] = st.booleans()

DEPENDENCY_SETS: SearchStrategy[frozenset[str]] = st.frozensets(
    SIMPLE_IDS, max_size=MAX_DEPENDENCIES
)


@dataclass(frozen=True)
class HistoryContext:
    """The identifiers every event in one history shares."""

    chat_id: ChatId

    request_id: RequestId

    requester: UserId

    origin_message_id: MessageId

    worker_id: WorkerId


@dataclass(frozen=True)
class WalkState:
    """Where the random walk currently stands, as the state machine sees the request."""

    state: RequestState

    revision: int

    posted_revision: int | None


@dataclass(frozen=True)
class LegalHistory:
    """One request's legal history, with the state the walk expects it to end in."""

    chat_id: ChatId

    request_id: RequestId

    created: RequestCreated

    initial_request: Request

    events: tuple[Event, ...]

    final_state: RequestState

    final_revision: Revision


def legal_step_tokens(state: RequestState, revision: int) -> list[str]:
    """Return the step names the rule table allows from one state at one revision.

    Args:
        state: Where the request currently stands.
        revision: The revision the request is currently at, counted from one.

    Returns:
        Every step the walk may take next, as the token names this module defines.
    """
    tokens = [TOOL_CALLED, RESULT_DISCARDED, POST_PARTIAL]

    state_is_terminal = state in TERMINAL_WALK_STATES

    if state_is_terminal:
        tokens.append(LATE_RESULT_READY)

        tokens.append(LATE_WORKER_FAILED)

        tokens.append(LATE_WORKER_STEERED)

        if state == RequestState.POSTED:
            tokens.append(AMEND_REJECTED)

        return tokens

    if revision > FIRST_WALK_REVISION:
        tokens.append(STALE_RESULT_READY)

    if state == RequestState.WAITING:
        tokens.append(UNBLOCK)

        tokens.append(AMEND_IN_PLACE)

        tokens.append(CANCEL)

        return tokens

    if state == RequestState.QUEUED:
        tokens.append(WORKER_STARTED)

        tokens.append(AMEND_IN_PLACE)

        tokens.append(CANCEL)

        return tokens

    if state == RequestState.RUNNING:
        tokens.append(WORKER_STEERED)

        tokens.append(RESULT_READY)

        tokens.append(WORKER_FAILED_RETRY)

        tokens.append(WORKER_FAILED_FINAL)

        tokens.append(REQUEST_FAILED)

        tokens.append(AMEND_STEER)

        tokens.append(AMEND_RESTART)

        tokens.append(CANCEL)

        return tokens

    tokens.append(AMEND_RESTART)

    tokens.append(CANCEL)

    tokens.append(POST_FULL)

    return tokens


def build_step_base(context: HistoryContext, index: int) -> dict[str, Any]:
    """Return the four fields every event in a history carries at one step."""
    previous_index = index - 1

    step_time = HISTORY_START + STEP_INTERVAL * index

    arguments: dict[str, Any] = {
        "event_id": f"ev-{index}",
        "chat_id": context.chat_id,
        "at": step_time,
        "causation_id": f"ev-{previous_index}",
    }

    return arguments


def draw_unchanged_step(
    draw: st.DrawFn, context: HistoryContext, walk: WalkState, index: int, token: str
) -> Event:
    """Draw one of the events that are legal where they are but change nothing.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        context: The identifiers this history shares.
        walk: Where the request currently stands.
        index: Which step of the walk this is, counted from one.
        token: Which unchanged step to build.

    Returns:
        The event for that step.
    """
    arguments = build_step_base(context, index)

    if token == TOOL_CALLED:
        arguments["type"] = "ToolCalled"

        arguments["request_id"] = context.request_id

        arguments["worker_id"] = context.worker_id

        arguments["tool"] = draw(HISTORY_TOOL_NAMES)

        arguments["args_hash"] = draw(SIMPLE_IDS)

        arguments["cache_hit"] = draw(FLAGS)

        tool_event = ToolCalled(**arguments)

        return tool_event

    if token == RESULT_DISCARDED:
        arguments["type"] = "ResultDiscarded"

        arguments["request_id"] = context.request_id

        arguments["revision"] = walk.revision

        arguments["reason"] = draw(DISCARD_REASONS)

        discarded_event = ResultDiscarded(**arguments)

        return discarded_event

    if token == POST_PARTIAL:
        partial_event = draw_partial_post(draw, context, walk, index)

        return partial_event

    if token == AMEND_REJECTED:
        arguments["type"] = "AmendRejected"

        arguments["request_id"] = context.request_id

        arguments["reason"] = "the answer was already posted"

        arguments["follow_up_request_id"] = f"{context.request_id}-follow-up"

        rejected_event = AmendRejected(**arguments)

        return rejected_event

    if token == STALE_RESULT_READY:
        highest_stale_revision = walk.revision - 1

        stale_revisions = st.integers(min_value=1, max_value=highest_stale_revision)

        stale_revision = draw(stale_revisions)

        stale_event = build_result_ready(context, arguments, stale_revision, draw(ANSWER_TEXTS), 1)

        return stale_event

    highest_late_revision = walk.revision + 1

    late_revisions = st.integers(min_value=1, max_value=highest_late_revision)

    late_revision = draw(late_revisions)

    if token == LATE_RESULT_READY:
        late_attempt = draw(ATTEMPT_NUMBERS)

        late_answer = draw(ANSWER_TEXTS)

        late_result_event = build_result_ready(
            context, arguments, late_revision, late_answer, late_attempt
        )

        return late_result_event

    if token == LATE_WORKER_FAILED:
        arguments["type"] = "WorkerFailed"

        arguments["request_id"] = context.request_id

        arguments["revision"] = late_revision

        arguments["attempt"] = draw(ATTEMPT_NUMBERS)

        arguments["worker_id"] = context.worker_id

        arguments["reason"] = draw(FAILURE_REASONS)

        arguments["will_retry"] = draw(FLAGS)

        late_failed_event = WorkerFailed(**arguments)

        return late_failed_event

    arguments["type"] = "WorkerSteered"

    arguments["request_id"] = context.request_id

    arguments["revision"] = late_revision

    arguments["worker_id"] = context.worker_id

    late_steered_event = WorkerSteered(**arguments)

    return late_steered_event


def build_result_ready(
    context: HistoryContext,
    arguments: dict[str, Any],
    revision: int,
    answer: str,
    attempt: int,
) -> ResultReady:
    """Return a ResultReady for one revision, filling the base fields already drawn."""
    arguments["type"] = "ResultReady"

    arguments["request_id"] = context.request_id

    arguments["revision"] = revision

    arguments["worker_id"] = context.worker_id

    arguments["attempt"] = attempt

    arguments["answer"] = answer

    arguments["model_call_id"] = None

    event = ResultReady(**arguments)

    return event


def draw_partial_post(
    draw: st.DrawFn, context: HistoryContext, walk: WalkState, index: int
) -> PostIntended:
    """Draw a PostIntended for any part other than the full answer."""
    part = draw(PARTIAL_POST_PARTS)

    post_is_linked = draw(FLAGS)

    post_key = f"{context.request_id}:{index}:{part}"

    payload_arguments: dict[str, Any] = {
        "post_key": post_key,
        "chat_id": context.chat_id,
        "text": draw(ANSWER_TEXTS),
        "reply_to": context.origin_message_id,
    }

    payload = OutgoingPost(**payload_arguments)

    arguments = build_step_base(context, index)

    arguments["type"] = "PostIntended"

    arguments["post_key"] = post_key

    arguments["part"] = part

    arguments["payload"] = payload

    arguments["request_id"] = None

    arguments["revision"] = None

    if post_is_linked:
        arguments["request_id"] = context.request_id

        arguments["revision"] = walk.revision

    event = PostIntended(**arguments)

    return event


def draw_progress_step(
    draw: st.DrawFn, context: HistoryContext, walk: WalkState, index: int, token: str
) -> tuple[Event, WalkState]:
    """Draw one of the events that moves the request, and say where it lands.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        context: The identifiers this history shares.
        walk: Where the request currently stands.
        index: Which step of the walk this is, counted from one.
        token: Which move to build.

    Returns:
        The event for that step, beside the walk state it leaves behind.
    """
    arguments = build_step_base(context, index)

    if token == UNBLOCK:
        arguments["type"] = "RequestUnblocked"

        arguments["request_id"] = context.request_id

        unblock_event = RequestUnblocked(**arguments)

        unblock_walk = WalkState(
            state=RequestState.QUEUED, revision=walk.revision, posted_revision=None
        )

        unblock_step = (unblock_event, unblock_walk)

        return unblock_step

    if token == WORKER_STARTED:
        arguments["type"] = "WorkerStarted"

        arguments["request_id"] = context.request_id

        arguments["revision"] = walk.revision

        arguments["attempt"] = draw(ATTEMPT_NUMBERS)

        arguments["worker_id"] = context.worker_id

        started_event = WorkerStarted(**arguments)

        started_walk = WalkState(
            state=RequestState.RUNNING, revision=walk.revision, posted_revision=None
        )

        started_step = (started_event, started_walk)

        return started_step

    if token == WORKER_STEERED:
        arguments["type"] = "WorkerSteered"

        arguments["request_id"] = context.request_id

        arguments["revision"] = walk.revision

        arguments["worker_id"] = context.worker_id

        steered_event = WorkerSteered(**arguments)

        steered_step = (steered_event, walk)

        return steered_step

    if token == RESULT_READY:
        ready_event = build_result_ready(
            context, arguments, walk.revision, draw(ANSWER_TEXTS), draw(ATTEMPT_NUMBERS)
        )

        ready_walk = WalkState(
            state=RequestState.READY, revision=walk.revision, posted_revision=None
        )

        ready_step = (ready_event, ready_walk)

        return ready_step

    if token == WORKER_FAILED_RETRY:
        failed_event = build_worker_failed(draw, context, arguments, walk, True)

        retry_walk = WalkState(
            state=RequestState.QUEUED, revision=walk.revision, posted_revision=None
        )

        retry_step = (failed_event, retry_walk)

        return retry_step

    if token == WORKER_FAILED_FINAL:
        final_event = build_worker_failed(draw, context, arguments, walk, False)

        final_step = (final_event, walk)

        return final_step

    if token == REQUEST_FAILED:
        arguments["type"] = "RequestFailed"

        arguments["request_id"] = context.request_id

        arguments["last_reason"] = draw(FAILURE_REASONS)

        request_failed_event = RequestFailed(**arguments)

        failed_walk = WalkState(
            state=RequestState.FAILED, revision=walk.revision, posted_revision=None
        )

        request_failed_step = (request_failed_event, failed_walk)

        return request_failed_step

    if token == CANCEL:
        arguments["type"] = "RequestCancelled"

        arguments["request_id"] = context.request_id

        arguments["cancel_message_id"] = context.origin_message_id

        cancelled_event = RequestCancelled(**arguments)

        cancelled_walk = WalkState(
            state=RequestState.CANCELLED, revision=walk.revision, posted_revision=None
        )

        cancelled_step = (cancelled_event, cancelled_walk)

        return cancelled_step

    if token == POST_FULL:
        post_key = f"{context.request_id}:{walk.revision}:full"

        payload_arguments: dict[str, Any] = {
            "post_key": post_key,
            "chat_id": context.chat_id,
            "text": draw(ANSWER_TEXTS),
            "reply_to": context.origin_message_id,
        }

        payload = OutgoingPost(**payload_arguments)

        arguments["type"] = "PostIntended"

        arguments["post_key"] = post_key

        arguments["request_id"] = context.request_id

        arguments["revision"] = walk.revision

        arguments["part"] = "full"

        arguments["payload"] = payload

        post_event = PostIntended(**arguments)

        posted_walk = WalkState(
            state=RequestState.POSTED, revision=walk.revision, posted_revision=walk.revision
        )

        post_step = (post_event, posted_walk)

        return post_step

    amend_step = draw_amendment_step(draw, context, arguments, walk, token)

    return amend_step


def build_worker_failed(
    draw: st.DrawFn,
    context: HistoryContext,
    arguments: dict[str, Any],
    walk: WalkState,
    will_retry: bool,
) -> WorkerFailed:
    """Return a WorkerFailed at the current revision, with the retry decision given."""
    arguments["type"] = "WorkerFailed"

    arguments["request_id"] = context.request_id

    arguments["revision"] = walk.revision

    arguments["attempt"] = draw(ATTEMPT_NUMBERS)

    arguments["worker_id"] = context.worker_id

    arguments["reason"] = draw(FAILURE_REASONS)

    arguments["will_retry"] = will_retry

    event = WorkerFailed(**arguments)

    return event


def draw_amendment_step(
    draw: st.DrawFn,
    context: HistoryContext,
    arguments: dict[str, Any],
    walk: WalkState,
    token: str,
) -> tuple[Event, WalkState]:
    """Draw one amendment at the next revision, and say which state it lands in."""
    next_revision = walk.revision + 1

    new_spec = draw(REQUEST_SPECS)

    mode = "in_place"

    target_state = walk.state

    if token == AMEND_STEER:
        mode = "steer"

        target_state = RequestState.RUNNING

    if token == AMEND_RESTART:
        mode = "restart"

        target_state = RequestState.QUEUED

    arguments["type"] = "RequestAmended"

    arguments["request_id"] = context.request_id

    arguments["new_revision"] = next_revision

    arguments["new_spec"] = new_spec

    arguments["amend_message_id"] = context.origin_message_id

    arguments["mode"] = mode

    event = RequestAmended(**arguments)

    amended_walk = WalkState(state=target_state, revision=next_revision, posted_revision=None)

    step = (event, amended_walk)

    return step


def draw_step(
    draw: st.DrawFn, context: HistoryContext, walk: WalkState, index: int
) -> tuple[Event, WalkState]:
    """Draw one legal step of the walk, and say where the request lands afterwards."""
    available_tokens = legal_step_tokens(walk.state, walk.revision)

    token_choices = st.sampled_from(available_tokens)

    token = draw(token_choices)

    if token in UNCHANGED_STEP_TOKENS:
        unchanged_event = draw_unchanged_step(draw, context, walk, index, token)

        unchanged_step = (unchanged_event, walk)

        return unchanged_step

    progress_step = draw_progress_step(draw, context, walk, index, token)

    return progress_step


@st.composite
def draw_history_context(draw: st.DrawFn) -> HistoryContext:
    """Draw the identifiers one history shares, short enough to key a post with."""
    chat_id = draw(SIMPLE_IDS)

    request_id = draw(SIMPLE_IDS)

    requester = draw(SIMPLE_IDS)

    origin_message_id = draw(SIMPLE_IDS)

    worker_id = draw(SIMPLE_IDS)

    context = HistoryContext(
        chat_id=ChatId(chat_id),
        request_id=RequestId(request_id),
        requester=UserId(requester),
        origin_message_id=MessageId(origin_message_id),
        worker_id=WorkerId(worker_id),
    )

    return context


HISTORY_CONTEXTS: SearchStrategy[HistoryContext] = draw_history_context()


@st.composite
def draw_legal_history(draw: st.DrawFn) -> LegalHistory:
    """Draw one legal history: a created request and a bounded walk of legal events.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        The history, carrying the created request and the state the walk ends in.
    """
    context = draw(HISTORY_CONTEXTS)

    spec = draw(REQUEST_SPECS)

    drawn_dependencies = draw(DEPENDENCY_SETS)

    own_id_set = {context.request_id}

    depends_on = drawn_dependencies - own_id_set

    dependency_count = len(depends_on)

    initial_state = RequestState.QUEUED

    if dependency_count > 0:
        initial_state = RequestState.WAITING

    request_arguments: dict[str, Any] = {
        "request_id": context.request_id,
        "chat_id": context.chat_id,
        "requester": context.requester,
        "origin_message_id": context.origin_message_id,
        "seq": 0,
        "revision": FIRST_WALK_REVISION,
        "spec": spec,
        "state": initial_state,
        "depends_on": depends_on,
        "replaces": None,
        "posted_revision": None,
    }

    initial_request = Request(**request_arguments)

    created_arguments: dict[str, Any] = {
        "type": "RequestCreated",
        "event_id": "ev-0",
        "chat_id": context.chat_id,
        "at": HISTORY_START,
        "causation_id": None,
        "request": initial_request,
    }

    created = RequestCreated(**created_arguments)

    walk = WalkState(state=initial_state, revision=FIRST_WALK_REVISION, posted_revision=None)

    step_counts = st.integers(min_value=MIN_HISTORY_STEPS, max_value=MAX_HISTORY_STEPS)

    step_count = draw(step_counts)

    collected_events: list[Event] = []

    for index in range(step_count):
        step_index = index + 1

        one_event, walk = draw_step(draw, context, walk, step_index)

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = LegalHistory(
        chat_id=context.chat_id,
        request_id=context.request_id,
        created=created,
        initial_request=initial_request,
        events=events,
        final_state=walk.state,
        final_revision=Revision(walk.revision),
    )

    return history


LEGAL_HISTORIES: SearchStrategy[LegalHistory] = draw_legal_history()


@st.composite
def draw_posting_history(draw: st.DrawFn) -> LegalHistory:
    """Draw a legal history that is guaranteed to reach POSTED, then keep walking.

    ``draw_legal_history`` chooses uniformly among the steps each state allows, and reaching POSTED
    needs four particular progress steps in a row, so the derandomized profile never gets there in
    200 examples. The invariant that ``posted_revision`` is set exactly when the state is POSTED is
    then only ever checked against requests that are not posted, which proves nothing. This strategy
    forces the three moves that carry a dependency-free request from QUEUED to POSTED and then takes
    ordinary legal steps, so the positive half of that invariant is exercised under the gate profile
    rather than only under ``make deep``.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        The history, whose walk has passed through POSTED.
    """
    context = draw(HISTORY_CONTEXTS)

    spec = draw(REQUEST_SPECS)

    request_arguments: dict[str, Any] = {
        "request_id": context.request_id,
        "chat_id": context.chat_id,
        "requester": context.requester,
        "origin_message_id": context.origin_message_id,
        "seq": 0,
        "revision": FIRST_WALK_REVISION,
        "spec": spec,
        "state": RequestState.QUEUED,
        "depends_on": frozenset(),
        "replaces": None,
        "posted_revision": None,
    }

    initial_request = Request(**request_arguments)

    created_arguments: dict[str, Any] = {
        "type": "RequestCreated",
        "event_id": "ev-0",
        "chat_id": context.chat_id,
        "at": HISTORY_START,
        "causation_id": None,
        "request": initial_request,
    }

    created = RequestCreated(**created_arguments)

    walk = WalkState(state=RequestState.QUEUED, revision=FIRST_WALK_REVISION, posted_revision=None)

    forced_tokens = [WORKER_STARTED, RESULT_READY, POST_FULL]

    collected_events: list[Event] = []

    step_index = 0

    for one_token in forced_tokens:
        step_index = step_index + 1

        one_event, walk = draw_progress_step(draw, context, walk, step_index, one_token)

        collected_events.append(one_event)

    extra_counts = st.integers(min_value=0, max_value=MAX_HISTORY_STEPS)

    extra_count = draw(extra_counts)

    for _ in range(extra_count):
        step_index = step_index + 1

        one_event, walk = draw_step(draw, context, walk, step_index)

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = LegalHistory(
        chat_id=context.chat_id,
        request_id=context.request_id,
        created=created,
        initial_request=initial_request,
        events=events,
        final_state=walk.state,
        final_revision=Revision(walk.revision),
    )

    return history


POSTING_HISTORIES: SearchStrategy[LegalHistory] = draw_posting_history()
