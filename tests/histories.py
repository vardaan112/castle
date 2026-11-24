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

The second half of this module is that interleaving: the chat-level spine, added in part 1.5
because ``ChatState.apply`` reaches most of its own fields only through chat-level events. A chat
walk ingests messages in ``seq`` order from one rising clock, collects bursts, records intake
decisions, creates requests from messages that have actually arrived, advances any of those
requests by one request-level step, confirms posts that are really pending, and opens and closes
one clarifying question per user. ``chat_level_step_tokens`` is its rule table, with every guard a
row of the table rather than a filter inside a draw function, so a test can diff the walker's own
statement of the rules against what ``ChatState`` accepts and refuses.

Four properties the chat walk holds by construction, each of which a test pins rather than trusts:
every message carries the ``seq`` the chat is next expecting and no request shares another's
``seq``, because a request takes the ``seq`` of the one message it originates from and no message
originates twice; ``depends_on`` and ``replaces`` name only requests already created in the same
chat; ``at`` rises strictly, because every event of a chat is stamped from one clock by its own
step index; and no two posts share a ``post_key``.

Two honest limits. A ``ToolCalled`` drawn while a request is WAITING or QUEUED is rule-legal and
physically impossible, since no worker has started: the chat walk inherits it from the request-level
table above rather than keeping a second, quietly different copy of that table. And the
``follow_up_request_id`` of an ``AmendRejected`` names a request the chat never creates, which is
what the real actor would create next and which the fold ignores either way.
"""

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import (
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
from chatagent.domain.ids import (
    ChatId,
    MessageId,
    PostKey,
    RequestId,
    Revision,
    UserId,
    WorkerId,
)
from chatagent.domain.messages import ChatMessage, OutgoingPost
from chatagent.domain.requests import Request, RequestState
from tests.strategies import (
    ANSWER_TEXTS,
    CONFIDENCES,
    COST_CLASSES,
    DISCARD_REASONS,
    FAILURE_REASONS,
    INTAKE_KINDS,
    INTAKE_SOURCES,
    REQUEST_SPECS,
    STANDALONE_QUESTIONS,
    TICKER_TUPLES,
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

    final_posted_revision: Revision | None = None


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

    final_posted_revision: Revision | None = None

    if walk.posted_revision is not None:
        final_posted_revision = Revision(walk.posted_revision)

    history = LegalHistory(
        chat_id=context.chat_id,
        request_id=context.request_id,
        created=created,
        initial_request=initial_request,
        events=events,
        final_state=walk.state,
        final_revision=Revision(walk.revision),
        final_posted_revision=final_posted_revision,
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

    final_posted_revision: Revision | None = None

    if walk.posted_revision is not None:
        final_posted_revision = Revision(walk.posted_revision)

    history = LegalHistory(
        chat_id=context.chat_id,
        request_id=context.request_id,
        created=created,
        initial_request=initial_request,
        events=events,
        final_state=walk.state,
        final_revision=Revision(walk.revision),
        final_posted_revision=final_posted_revision,
    )

    return history


POSTING_HISTORIES: SearchStrategy[LegalHistory] = draw_posting_history()


CHAT_USER_ID_VALUES = ["alice", "bob", "carol"]

MIN_CHAT_STEPS = 6

MAX_CHAT_STEPS = 24

MAX_BURST_MESSAGE_IDS = 3

MAX_CLARIFICATION_MESSAGE_IDS = 2

MAX_INTAKE_MESSAGE_IDS = 2

MAX_CHAT_DEPENDENCIES = 2

CLARIFICATION_WINDOW = timedelta(seconds=30)

STALE_WORKER_FAILED_RETRY = "stale_worker_failed_retry"

STALE_WORKER_FAILED_FINAL = "stale_worker_failed_final"

INGEST_MESSAGE = "ingest_message"

COLLECT_BURST = "collect_burst"

DECIDE_INTAKE = "decide_intake"

IGNORE_CHATTER = "ignore_chatter"

CREATE_REQUEST = "create_request"

ADVANCE_REQUEST = "advance_request"

CONFIRM_POST = "confirm_post"

ASK_CLARIFICATION = "ask_clarification"

ANSWER_CLARIFICATION = "answer_clarification"

EXPIRE_CLARIFICATION = "expire_clarification"

CHAT_STEP_TOKENS = [
    INGEST_MESSAGE,
    COLLECT_BURST,
    DECIDE_INTAKE,
    IGNORE_CHATTER,
    CREATE_REQUEST,
    ADVANCE_REQUEST,
    CONFIRM_POST,
    ASK_CLARIFICATION,
    ANSWER_CLARIFICATION,
    EXPIRE_CLARIFICATION,
]

CHAT_STEP_WEIGHTS: dict[str, int] = {
    INGEST_MESSAGE: 3,
    COLLECT_BURST: 1,
    DECIDE_INTAKE: 1,
    IGNORE_CHATTER: 1,
    CREATE_REQUEST: 3,
    ADVANCE_REQUEST: 6,
    CONFIRM_POST: 3,
    ASK_CLARIFICATION: 2,
    ANSWER_CLARIFICATION: 1,
    EXPIRE_CLARIFICATION: 1,
}

CHAT_REQUEST_STEP_WEIGHTS: dict[str, int] = {
    UNBLOCK: 6,
    WORKER_STARTED: 8,
    RESULT_READY: 8,
    POST_FULL: 8,
    WORKER_STEERED: 1,
    WORKER_FAILED_RETRY: 1,
    WORKER_FAILED_FINAL: 1,
    STALE_WORKER_FAILED_RETRY: 2,
    STALE_WORKER_FAILED_FINAL: 2,
    REQUEST_FAILED: 1,
    AMEND_IN_PLACE: 1,
    AMEND_STEER: 1,
    AMEND_RESTART: 1,
    CANCEL: 1,
    TOOL_CALLED: 1,
    RESULT_DISCARDED: 1,
    POST_PARTIAL: 2,
    STALE_RESULT_READY: 1,
    LATE_RESULT_READY: 1,
    LATE_WORKER_FAILED: 1,
    LATE_WORKER_STEERED: 1,
    AMEND_REJECTED: 1,
}

CHAT_USER_IDS: SearchStrategy[str] = st.sampled_from(CHAT_USER_ID_VALUES)

BUSY_CHAT_CHAT_TOKENS = [
    INGEST_MESSAGE,
    INGEST_MESSAGE,
    INGEST_MESSAGE,
    COLLECT_BURST,
    DECIDE_INTAKE,
    IGNORE_CHATTER,
    CREATE_REQUEST,
    INGEST_MESSAGE,
    CREATE_REQUEST,
    ASK_CLARIFICATION,
]

BUSY_CHAT_REQUEST_TOKENS = [
    WORKER_STARTED,
    AMEND_STEER,
    STALE_WORKER_FAILED_RETRY,
    WORKER_STARTED,
    STALE_WORKER_FAILED_FINAL,
    RESULT_READY,
    POST_FULL,
]


@dataclass(frozen=True)
class IngestedMessage:
    """One message a chat walk has already ingested, as the walk needs to remember it."""

    message_id: MessageId

    sender: UserId

    seq: int


@dataclass(frozen=True)
class RequestWalk:
    """One request inside a chat walk: whose it is, where it stands and which seq it took."""

    context: HistoryContext

    walk: WalkState

    seq: int


@dataclass(frozen=True)
class RequestOutcome:
    """Where one request of a finished chat walk ended up."""

    request_id: RequestId

    seq: int

    state: RequestState

    revision: Revision

    posted_revision: Revision | None


@dataclass(frozen=True)
class ChatWalk:
    """Where a whole chat's walk currently stands, in the terms ChatState keeps."""

    chat_id: ChatId

    next_seq: int

    messages: tuple[IngestedMessage, ...]

    origin_message_ids: tuple[MessageId, ...]

    requests: tuple[RequestWalk, ...]

    open_question_users: tuple[UserId, ...]

    pending_post_keys: tuple[PostKey, ...]

    confirmed_post_keys: tuple[PostKey, ...]


@dataclass(frozen=True)
class ChatHistory:
    """One chat's legal event log, with the facts a fold over it must agree with."""

    chat_id: ChatId

    events: tuple[Event, ...]

    message_count: int

    request_ids: tuple[RequestId, ...]

    final_requests: tuple[RequestOutcome, ...]

    open_question_users: tuple[UserId, ...]

    pending_post_keys: tuple[PostKey, ...]

    confirmed_post_keys: tuple[PostKey, ...]


def empty_chat_walk(chat_id: ChatId) -> ChatWalk:
    """Return the walk of a chat whose log is still empty.

    Args:
        chat_id: The chat the walk belongs to.

    Returns:
        A walk expecting the first seq and remembering nothing.
    """
    walk = ChatWalk(
        chat_id=chat_id,
        next_seq=0,
        messages=(),
        origin_message_ids=(),
        requests=(),
        open_question_users=(),
        pending_post_keys=(),
        confirmed_post_keys=(),
    )

    return walk


def weighted_tokens(tokens: list[str], weights: dict[str, int]) -> list[str]:
    """Return the tokens repeated by their weight, so a uniform draw favours the heavier ones.

    The weights are a table beside the legality table rather than a filter inside a draw function:
    legality decides which steps may be drawn at all and nothing else, weight decides only how
    often. A test can therefore diff both tables against the token list they are written over.

    Args:
        tokens: The steps that are legal here, in the order the legality table gave them.
        weights: How many times each token should appear in the draw.

    Returns:
        The weighted list the walk samples from.

    Raises:
        KeyError: If a legal token has no weight, which means the two tables disagree.
    """
    repeated_tokens: list[str] = []

    for one_token in tokens:
        one_weight = weights[one_token]

        for _ in range(one_weight):
            repeated_tokens.append(one_token)

    return repeated_tokens


def chat_message_ids(walk: ChatWalk) -> list[MessageId]:
    """Return the id of every message the chat has ingested, in arrival order."""
    collected_ids: list[MessageId] = []

    for one_message in walk.messages:
        collected_ids.append(one_message.message_id)

    return collected_ids


def chat_senders(walk: ChatWalk) -> list[UserId]:
    """Return every user who has sent a message to this chat, in first-arrival order."""
    collected_senders: list[UserId] = []

    for one_message in walk.messages:
        sender_is_known = one_message.sender in collected_senders

        if sender_is_known:
            continue

        collected_senders.append(one_message.sender)

    return collected_senders


def chat_request_ids(walk: ChatWalk) -> list[RequestId]:
    """Return the id of every request the chat has created, in creation order."""
    collected_ids: list[RequestId] = []

    for one_request in walk.requests:
        collected_ids.append(one_request.context.request_id)

    return collected_ids


def unused_origin_messages(walk: ChatWalk) -> list[IngestedMessage]:
    """Return the messages that may originate the chat's next request.

    Two rules narrow this, and both are about ``seq``, which is the chat's own arrival order. A
    message may originate at most one request, because a request takes its origin message's
    ``seq`` and the outbox releases strictly by ``seq``, so two requests may not share one. And a
    request may not take a ``seq`` earlier than one already created, because the arrival order the
    fold keeps is sorted by ``seq`` and a real actor works through bursts in order. A message may
    still be skipped forever, which is what chatter looks like.

    Args:
        walk: Where the chat currently stands.

    Returns:
        Every ingested message that may be the next request's origin.
    """
    highest_used_seq = -1

    for one_request in walk.requests:
        if one_request.seq > highest_used_seq:
            highest_used_seq = one_request.seq

    unused_messages: list[IngestedMessage] = []

    for one_message in walk.messages:
        message_is_used = one_message.message_id in walk.origin_message_ids

        if message_is_used:
            continue

        if one_message.seq <= highest_used_seq:
            continue

        unused_messages.append(one_message)

    return unused_messages


def users_without_open_question(walk: ChatWalk) -> list[UserId]:
    """Return the users who have written to this chat and have no question outstanding."""
    free_users: list[UserId] = []

    known_senders = chat_senders(walk)

    for one_sender in known_senders:
        sender_has_question = one_sender in walk.open_question_users

        if sender_has_question:
            continue

        free_users.append(one_sender)

    return free_users


def chat_request_step_tokens(state: RequestState, revision: int) -> list[str]:
    """Return the request-level steps a chat walk allows for one of its requests.

    This is part 1.4's ``legal_step_tokens`` plus one step that walk can never produce. Part 1.4
    deliberately left ``WorkerFailed`` with no revision guard, so a report from a worker that has
    been left behind by an amendment still re-queues or keeps a live RUNNING request. The
    single-request walk builds every ``WorkerFailed`` at the current revision and offers the late
    variant only on a terminal request, so nothing downstream ever exercised that asymmetry.
    ``legal_step_tokens`` itself is left alone because the committed part 1.4 suite holds a
    hand-written table of exactly what it returns.

    Args:
        state: Where the request currently stands.
        revision: The revision the request is currently at, counted from one.

    Returns:
        Every request-level step the chat walk may take for that request next.
    """
    tokens = legal_step_tokens(state, revision)

    state_is_running = state == RequestState.RUNNING

    revision_is_past_the_first = revision > FIRST_WALK_REVISION

    if state_is_running and revision_is_past_the_first:
        tokens.append(STALE_WORKER_FAILED_RETRY)

        tokens.append(STALE_WORKER_FAILED_FINAL)

    return tokens


def chat_level_step_tokens(walk: ChatWalk) -> list[str]:
    """Return the chat-level step names this walk allows next.

    Every guard is a row of this table rather than a filter inside a draw function, so a test can
    diff the walker's own statement of the rules against the rules ``ChatState`` enforces, in both
    directions. A guard that lived in a draw function would simply never produce the illegal step,
    and no test could tell whether it was there.

    Args:
        walk: Where the chat currently stands.

    Returns:
        Every chat-level step the walk may take next, as the token names below define them.
    """
    tokens = [INGEST_MESSAGE]

    message_count = len(walk.messages)

    chat_has_messages = message_count > 0

    if chat_has_messages:
        tokens.append(COLLECT_BURST)

        tokens.append(DECIDE_INTAKE)

        tokens.append(IGNORE_CHATTER)

    unused_messages = unused_origin_messages(walk)

    unused_count = len(unused_messages)

    if unused_count > 0:
        tokens.append(CREATE_REQUEST)

    request_count = len(walk.requests)

    if request_count > 0:
        tokens.append(ADVANCE_REQUEST)

    pending_count = len(walk.pending_post_keys)

    if pending_count > 0:
        tokens.append(CONFIRM_POST)

    free_users = users_without_open_question(walk)

    free_user_count = len(free_users)

    if free_user_count > 0:
        tokens.append(ASK_CLARIFICATION)

    open_count = len(walk.open_question_users)

    if open_count > 0:
        tokens.append(ANSWER_CLARIFICATION)

        tokens.append(EXPIRE_CLARIFICATION)

    return tokens


def chat_step_time(index: int) -> datetime:
    """Return the one clock reading every event of a chat's step shares."""
    step_time = HISTORY_START + STEP_INTERVAL * index

    return step_time


def build_chat_step_base(chat_id: ChatId, index: int) -> dict[str, Any]:
    """Return the four fields every chat-level event carries at one step.

    Args:
        chat_id: The chat every event of this walk belongs to.
        index: Which step of the chat walk this is, counted from one.

    Returns:
        The event base fields, stamped from the chat's single rising clock.
    """
    previous_index = index - 1

    causation_id: str | None = None

    if previous_index > 0:
        causation_id = f"ev-{previous_index}"

    step_time = chat_step_time(index)

    arguments: dict[str, Any] = {
        "event_id": f"ev-{index}",
        "chat_id": chat_id,
        "at": step_time,
        "causation_id": causation_id,
    }

    return arguments


def draw_chat_message_ids(draw: st.DrawFn, walk: ChatWalk, limit: int) -> tuple[MessageId, ...]:
    """Draw a non-empty tuple of distinct ids of messages the chat has really ingested."""
    known_ids = chat_message_ids(walk)

    id_choices = st.sampled_from(known_ids)

    id_lists = st.lists(id_choices, min_size=1, max_size=limit, unique=True)

    drawn_ids = draw(id_lists)

    message_ids = tuple(drawn_ids)

    return message_ids


def draw_chat_ingest_message(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw the arrival of the one message this chat is next expecting.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.

    Returns:
        The MessageReceived event, beside the walk it leaves behind.
    """
    sender_value = draw(CHAT_USER_IDS)

    sender = UserId(sender_value)

    text = draw(ANSWER_TEXTS)

    message_seq = walk.next_seq

    message_id = MessageId(f"m-{message_seq}")

    reply_to: MessageId | None = None

    known_count = len(walk.messages)

    if known_count > 0:
        reply_is_quoted = draw(FLAGS)

        if reply_is_quoted:
            known_ids = chat_message_ids(walk)

            id_choices = st.sampled_from(known_ids)

            reply_to = draw(id_choices)

    step_time = chat_step_time(index)

    message_arguments: dict[str, Any] = {
        "message_id": message_id,
        "chat_id": walk.chat_id,
        "sender": sender,
        "text": text,
        "reply_to": reply_to,
        "received_at": step_time,
        "seq": message_seq,
    }

    message = ChatMessage(**message_arguments)

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "MessageReceived"

    arguments["message"] = message

    event = MessageReceived(**arguments)

    ingested = IngestedMessage(message_id=message_id, sender=sender, seq=message_seq)

    next_seq_value = message_seq + 1

    next_walk = replace(
        walk,
        next_seq=next_seq_value,
        messages=(*walk.messages, ingested),
    )

    step = (event, next_walk)

    return step


def draw_chat_collect_burst(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw the close of a debounce window over messages the chat has really ingested."""
    known_senders = chat_senders(walk)

    sender_choices = st.sampled_from(known_senders)

    user_id = draw(sender_choices)

    burst_ids = draw_chat_message_ids(draw, walk, MAX_BURST_MESSAGE_IDS)

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "BurstCollected"

    arguments["user_id"] = user_id

    arguments["message_ids"] = burst_ids

    event = BurstCollected(**arguments)

    step = (event, walk)

    return step


def draw_chat_intake_decision(draw: st.DrawFn, walk: ChatWalk) -> IntakeDecision:
    """Draw one intake decision whose request references name requests of this chat only."""
    kind = draw(INTAKE_KINDS)

    standalone_question = draw(STANDALONE_QUESTIONS)

    tickers = draw(TICKER_TUPLES)

    cost_class = draw(COST_CLASSES)

    confidence = draw(CONFIDENCES)

    target_request_id: RequestId | None = None

    depends_on: frozenset[RequestId] = frozenset()

    known_ids = chat_request_ids(walk)

    known_count = len(known_ids)

    if known_count > 0:
        id_choices = st.sampled_from(known_ids)

        target_is_named = draw(FLAGS)

        if target_is_named:
            target_request_id = draw(id_choices)

        dependency_sets = st.frozensets(id_choices, max_size=MAX_CHAT_DEPENDENCIES)

        depends_on = draw(dependency_sets)

    decision_arguments: dict[str, Any] = {
        "kind": kind,
        "target_request_id": target_request_id,
        "standalone_question": standalone_question,
        "tickers": tickers,
        "depends_on": depends_on,
        "cost_class": cost_class,
        "confidence": confidence,
    }

    decision = IntakeDecision(**decision_arguments)

    return decision


def draw_chat_decide_intake(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw an intake decision about messages the chat has really ingested."""
    decided_ids = draw_chat_message_ids(draw, walk, MAX_INTAKE_MESSAGE_IDS)

    decision = draw_chat_intake_decision(draw, walk)

    source = draw(INTAKE_SOURCES)

    model_call_id: str | None = None

    source_is_model = source == "model"

    if source_is_model:
        model_call_id = f"mc-{index}"

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "IntakeDecided"

    arguments["message_ids"] = decided_ids

    arguments["decision"] = decision

    arguments["source"] = source

    arguments["model_call_id"] = model_call_id

    event = IntakeDecided(**arguments)

    step = (event, walk)

    return step


def draw_chat_ignore_chatter(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw the bot staying quiet about one message the chat has really ingested."""
    known_ids = chat_message_ids(walk)

    id_choices = st.sampled_from(known_ids)

    message_id = draw(id_choices)

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "ChatterIgnored"

    arguments["message_id"] = message_id

    event = ChatterIgnored(**arguments)

    step = (event, walk)

    return step


def draw_chat_create_request(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw a request created from a message that arrived and has not originated one yet.

    Dependencies and the replaced request are drawn from the requests this chat has already
    created, so no event names a request that never existed, and the new request takes the
    ``seq`` of its own origin message, so no two requests share one.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.

    Returns:
        The RequestCreated event, beside the walk it leaves behind.
    """
    unused_messages = unused_origin_messages(walk)

    message_choices = st.sampled_from(unused_messages)

    origin = draw(message_choices)

    request_id = RequestId(f"r-{index}")

    worker_id = WorkerId(f"w-{index}")

    spec = draw(REQUEST_SPECS)

    depends_on: frozenset[RequestId] = frozenset()

    replaces: RequestId | None = None

    known_ids = chat_request_ids(walk)

    known_count = len(known_ids)

    if known_count > 0:
        id_choices = st.sampled_from(known_ids)

        dependency_sets = st.frozensets(id_choices, max_size=MAX_CHAT_DEPENDENCIES)

        depends_on = draw(dependency_sets)

        replacement_is_named = draw(FLAGS)

        if replacement_is_named:
            replaces = draw(id_choices)

    dependency_count = len(depends_on)

    initial_state = RequestState.QUEUED

    if dependency_count > 0:
        initial_state = RequestState.WAITING

    request_arguments: dict[str, Any] = {
        "request_id": request_id,
        "chat_id": walk.chat_id,
        "requester": origin.sender,
        "origin_message_id": origin.message_id,
        "seq": origin.seq,
        "revision": FIRST_WALK_REVISION,
        "spec": spec,
        "state": initial_state,
        "depends_on": depends_on,
        "replaces": replaces,
        "posted_revision": None,
    }

    request = Request(**request_arguments)

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "RequestCreated"

    arguments["request"] = request

    event = RequestCreated(**arguments)

    context = HistoryContext(
        chat_id=walk.chat_id,
        request_id=request_id,
        requester=origin.sender,
        origin_message_id=origin.message_id,
        worker_id=worker_id,
    )

    request_walk = WalkState(
        state=initial_state, revision=FIRST_WALK_REVISION, posted_revision=None
    )

    created_walk = RequestWalk(context=context, walk=request_walk, seq=origin.seq)

    next_walk = replace(
        walk,
        requests=(*walk.requests, created_walk),
        origin_message_ids=(*walk.origin_message_ids, origin.message_id),
    )

    step = (event, next_walk)

    return step


def draw_stale_worker_failed(
    draw: st.DrawFn, context: HistoryContext, walk: WalkState, index: int, will_retry: bool
) -> tuple[Event, WalkState]:
    """Draw a worker failure that names a revision an amendment has already left behind.

    Part 1.4 gives ``WorkerFailed`` no revision guard, so this report from a worker that is one or
    more revisions behind still decides a live RUNNING request's fate by its ``will_retry`` flag.
    That is the asymmetry the single-request walk could not reach. The flag is a parameter rather
    than a draw, exactly as ``build_worker_failed`` takes it, so each of the two tokens that reach
    this function lands in one state rather than two.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        context: The identifiers the request's events share.
        walk: Where the request currently stands, at a revision past the first.
        index: Which step of the chat walk this is, counted from one.
        will_retry: Whether this failure is followed by another attempt.

    Returns:
        The WorkerFailed event, beside the walk state it leaves behind.
    """
    arguments = build_step_base(context, index)

    highest_stale_revision = walk.revision - 1

    stale_revisions = st.integers(min_value=1, max_value=highest_stale_revision)

    stale_revision = draw(stale_revisions)

    arguments["type"] = "WorkerFailed"

    arguments["request_id"] = context.request_id

    arguments["revision"] = stale_revision

    arguments["attempt"] = draw(ATTEMPT_NUMBERS)

    arguments["worker_id"] = context.worker_id

    arguments["reason"] = draw(FAILURE_REASONS)

    arguments["will_retry"] = will_retry

    event = WorkerFailed(**arguments)

    next_walk = walk

    if will_retry:
        next_walk = WalkState(
            state=RequestState.QUEUED, revision=walk.revision, posted_revision=None
        )

    step = (event, next_walk)

    return step


def draw_chat_request_step(
    draw: st.DrawFn, walk: ChatWalk, index: int, request_index: int, token: str
) -> tuple[Event, ChatWalk]:
    """Advance one named request of a chat by one named request-level step.

    The request-level rules stay where part 1.4 put them: every step but the stale worker failure
    is built by the same draw functions the single-request walk uses, so there is one statement of
    those rules rather than a second copy that could drift. The chat walk only records what the
    step did to the chat, which is why a drawn post is read back off the event rather than
    predicted.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.
        request_index: Which of the chat's requests to advance.
        token: Which request-level step to take, as ``chat_request_step_tokens`` names them.

    Returns:
        The event for that step, beside the walk it leaves behind.
    """
    chosen = walk.requests[request_index]

    token_is_stale_retry = token == STALE_WORKER_FAILED_RETRY

    token_is_stale_final = token == STALE_WORKER_FAILED_FINAL

    token_is_stale_failure = token_is_stale_retry or token_is_stale_final

    token_is_unchanged = token in UNCHANGED_STEP_TOKENS

    if token_is_stale_failure:
        event, next_request_walk = draw_stale_worker_failed(
            draw, chosen.context, chosen.walk, index, token_is_stale_retry
        )

    elif token_is_unchanged:
        event = draw_unchanged_step(draw, chosen.context, chosen.walk, index, token)

        next_request_walk = chosen.walk

    else:
        event, next_request_walk = draw_progress_step(
            draw, chosen.context, chosen.walk, index, token
        )

    advanced = replace(chosen, walk=next_request_walk)

    next_requests = list(walk.requests)

    next_requests[request_index] = advanced

    next_pending = walk.pending_post_keys

    if isinstance(event, PostIntended):
        next_pending = (*next_pending, event.post_key)

    requests_tuple = tuple(next_requests)

    next_walk = replace(walk, requests=requests_tuple, pending_post_keys=next_pending)

    step = (event, next_walk)

    return step


def draw_chat_advance_request(
    draw: st.DrawFn, walk: ChatWalk, index: int
) -> tuple[Event, ChatWalk]:
    """Draw one legal request-level step for one of the chat's requests."""
    request_count = len(walk.requests)

    highest_index = request_count - 1

    index_choices = st.integers(min_value=0, max_value=highest_index)

    request_index = draw(index_choices)

    chosen = walk.requests[request_index]

    available_tokens = chat_request_step_tokens(chosen.walk.state, chosen.walk.revision)

    weighted_choices = weighted_tokens(available_tokens, CHAT_REQUEST_STEP_WEIGHTS)

    token_choices = st.sampled_from(weighted_choices)

    token = draw(token_choices)

    step = draw_chat_request_step(draw, walk, index, request_index, token)

    return step


def draw_chat_confirm_post(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw the gateway confirming a post this chat really has pending."""
    pending_keys = list(walk.pending_post_keys)

    key_choices = st.sampled_from(pending_keys)

    post_key = draw(key_choices)

    platform_message_id = MessageId(f"bot-{index}")

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "PostConfirmed"

    arguments["post_key"] = post_key

    arguments["platform_message_id"] = platform_message_id

    event = PostConfirmed(**arguments)

    kept_keys: list[PostKey] = []

    for one_key in walk.pending_post_keys:
        if one_key == post_key:
            continue

        kept_keys.append(one_key)

    kept_keys_tuple = tuple(kept_keys)

    next_walk = replace(
        walk,
        pending_post_keys=kept_keys_tuple,
        confirmed_post_keys=(*walk.confirmed_post_keys, post_key),
    )

    step = (event, next_walk)

    return step


def draw_chat_ask_clarification(
    draw: st.DrawFn, walk: ChatWalk, index: int
) -> tuple[Event, ChatWalk]:
    """Draw a clarifying question put to a user who has none outstanding.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.

    Returns:
        The ClarificationAsked event, beside the walk it leaves behind.
    """
    free_users = users_without_open_question(walk)

    user_choices = st.sampled_from(free_users)

    user_id = draw(user_choices)

    asked_ids = draw_chat_message_ids(draw, walk, MAX_CLARIFICATION_MESSAGE_IDS)

    question = draw(ANSWER_TEXTS)

    request_id: RequestId | None = None

    known_ids = chat_request_ids(walk)

    known_count = len(known_ids)

    if known_count > 0:
        request_is_named = draw(FLAGS)

        if request_is_named:
            id_choices = st.sampled_from(known_ids)

            request_id = draw(id_choices)

    step_time = chat_step_time(index)

    expires_at = step_time + CLARIFICATION_WINDOW

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "ClarificationAsked"

    arguments["user_id"] = user_id

    arguments["request_id"] = request_id

    arguments["message_ids"] = asked_ids

    arguments["question"] = question

    arguments["expires_at"] = expires_at

    event = ClarificationAsked(**arguments)

    next_walk = replace(walk, open_question_users=(*walk.open_question_users, user_id))

    step = (event, next_walk)

    return step


def closed_question_walk(walk: ChatWalk, user_id: UserId) -> ChatWalk:
    """Return the walk with one user's outstanding question closed."""
    kept_users: list[UserId] = []

    for one_user in walk.open_question_users:
        if one_user == user_id:
            continue

        kept_users.append(one_user)

    kept_users_tuple = tuple(kept_users)

    next_walk = replace(walk, open_question_users=kept_users_tuple)

    return next_walk


def draw_chat_answer_clarification(
    draw: st.DrawFn, walk: ChatWalk, index: int
) -> tuple[Event, ChatWalk]:
    """Draw an answer to a question this chat really has outstanding."""
    open_users = list(walk.open_question_users)

    user_choices = st.sampled_from(open_users)

    user_id = draw(user_choices)

    known_ids = chat_message_ids(walk)

    id_choices = st.sampled_from(known_ids)

    answer_message_id = draw(id_choices)

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "ClarificationAnswered"

    arguments["user_id"] = user_id

    arguments["answer_message_id"] = answer_message_id

    event = ClarificationAnswered(**arguments)

    next_walk = closed_question_walk(walk, user_id)

    step = (event, next_walk)

    return step


def draw_chat_expire_clarification(
    draw: st.DrawFn, walk: ChatWalk, index: int
) -> tuple[Event, ChatWalk]:
    """Draw the timeout of a question this chat really has outstanding."""
    open_users = list(walk.open_question_users)

    user_choices = st.sampled_from(open_users)

    user_id = draw(user_choices)

    arguments = build_chat_step_base(walk.chat_id, index)

    arguments["type"] = "ClarificationExpired"

    arguments["user_id"] = user_id

    event = ClarificationExpired(**arguments)

    next_walk = closed_question_walk(walk, user_id)

    step = (event, next_walk)

    return step


def draw_chat_token_step(
    draw: st.DrawFn, walk: ChatWalk, index: int, token: str
) -> tuple[Event, ChatWalk]:
    """Draw one named chat-level step, and say where the chat lands afterwards.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.
        token: Which chat-level step to build, as the tokens above name them.

    Returns:
        The event for that step, beside the walk it leaves behind.
    """
    if token == INGEST_MESSAGE:
        ingest_step = draw_chat_ingest_message(draw, walk, index)

        return ingest_step

    if token == COLLECT_BURST:
        burst_step = draw_chat_collect_burst(draw, walk, index)

        return burst_step

    if token == DECIDE_INTAKE:
        intake_step = draw_chat_decide_intake(draw, walk, index)

        return intake_step

    if token == IGNORE_CHATTER:
        chatter_step = draw_chat_ignore_chatter(draw, walk, index)

        return chatter_step

    if token == CREATE_REQUEST:
        create_step = draw_chat_create_request(draw, walk, index)

        return create_step

    if token == ADVANCE_REQUEST:
        advance_step = draw_chat_advance_request(draw, walk, index)

        return advance_step

    if token == CONFIRM_POST:
        confirm_step = draw_chat_confirm_post(draw, walk, index)

        return confirm_step

    if token == ASK_CLARIFICATION:
        ask_step = draw_chat_ask_clarification(draw, walk, index)

        return ask_step

    if token == ANSWER_CLARIFICATION:
        answer_step = draw_chat_answer_clarification(draw, walk, index)

        return answer_step

    expire_step = draw_chat_expire_clarification(draw, walk, index)

    return expire_step


def draw_chat_step(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw one legal chat-level step, weighted towards the ones that make progress."""
    available_tokens = chat_level_step_tokens(walk)

    weighted_choices = weighted_tokens(available_tokens, CHAT_STEP_WEIGHTS)

    token_choices = st.sampled_from(weighted_choices)

    token = draw(token_choices)

    step = draw_chat_token_step(draw, walk, index, token)

    return step


def build_chat_history(walk: ChatWalk, events: tuple[Event, ...]) -> ChatHistory:
    """Return the history a finished chat walk describes, with the facts a fold must match.

    Args:
        walk: Where the chat walk ended.
        events: Every event the walk emitted, in order.

    Returns:
        The history, carrying the walk's own account of the chat's final state.
    """
    request_ids: list[RequestId] = []

    final_requests: list[RequestOutcome] = []

    for one_request in walk.requests:
        one_id = one_request.context.request_id

        request_ids.append(one_id)

        posted_revision: Revision | None = None

        if one_request.walk.posted_revision is not None:
            posted_revision = Revision(one_request.walk.posted_revision)

        one_outcome = RequestOutcome(
            request_id=one_id,
            seq=one_request.seq,
            state=one_request.walk.state,
            revision=Revision(one_request.walk.revision),
            posted_revision=posted_revision,
        )

        final_requests.append(one_outcome)

    message_count = len(walk.messages)

    request_ids_tuple = tuple(request_ids)

    final_requests_tuple = tuple(final_requests)

    history = ChatHistory(
        chat_id=walk.chat_id,
        events=events,
        message_count=message_count,
        request_ids=request_ids_tuple,
        final_requests=final_requests_tuple,
        open_question_users=walk.open_question_users,
        pending_post_keys=walk.pending_post_keys,
        confirmed_post_keys=walk.confirmed_post_keys,
    )

    return history


@st.composite
def draw_chat_history(draw: st.DrawFn) -> ChatHistory:
    """Draw one chat's legal history: a bounded walk over the chat-level rule table.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        The history, carrying the facts the walk expects a fold over it to agree with.
    """
    chat_text = draw(SIMPLE_IDS)

    chat_id = ChatId(chat_text)

    walk = empty_chat_walk(chat_id)

    step_counts = st.integers(min_value=MIN_CHAT_STEPS, max_value=MAX_CHAT_STEPS)

    step_count = draw(step_counts)

    collected_events: list[Event] = []

    for index in range(step_count):
        step_index = index + 1

        one_event, walk = draw_chat_step(draw, walk, step_index)

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = build_chat_history(walk, events)

    return history


CHAT_HISTORIES: SearchStrategy[ChatHistory] = draw_chat_history()


@st.composite
def draw_busy_chat_history(draw: st.DrawFn) -> ChatHistory:
    """Draw a chat history forced to fill every field a ChatState holds, then keep walking.

    The uniform chat walk is weighted towards progress, but a posted answer still takes three
    particular request-level steps in a row on top of a created request, and a confirmed post one
    more after that. This strategy leaves nothing to chance: it ingests three messages, collects a
    burst, records an intake decision, ignores one message, creates a request, ingests a fourth
    message so that the second request has an origin later than the first request's seq, creates
    that second request, asks the first sender a clarifying question, drives the first request
    from QUEUED through RUNNING, a steering
    amendment, both kinds of report from the worker that amendment left behind, a second attempt
    and READY to POSTED, confirms that post and answers the question, after which the walk takes
    ordinary weighted legal steps. Every container a ``ChatState`` holds is non-empty at some
    point along that walk, which is not the same as at the end of it: the spine closes its own post
    and question, so ``pending_posts`` and ``open_questions`` are empty once the whole history is
    folded, and only a prefix-by-prefix fold can see that they were filled. Only one question is
    asked, because the senders are drawn and a forced second question would have no free user to
    ask whenever every message came from the same person.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        The history, whose walk has posted, confirmed and clarified.
    """
    chat_text = draw(SIMPLE_IDS)

    chat_id = ChatId(chat_text)

    walk = empty_chat_walk(chat_id)

    collected_events: list[Event] = []

    step_index = 0

    for one_token in BUSY_CHAT_CHAT_TOKENS:
        step_index = step_index + 1

        one_event, walk = draw_chat_token_step(draw, walk, step_index, one_token)

        collected_events.append(one_event)

    for one_token in BUSY_CHAT_REQUEST_TOKENS:
        step_index = step_index + 1

        one_event, walk = draw_chat_request_step(draw, walk, step_index, 0, one_token)

        collected_events.append(one_event)

    forced_closing_tokens = [CONFIRM_POST, ANSWER_CLARIFICATION]

    for one_token in forced_closing_tokens:
        step_index = step_index + 1

        one_event, walk = draw_chat_token_step(draw, walk, step_index, one_token)

        collected_events.append(one_event)

    extra_counts = st.integers(min_value=0, max_value=MAX_CHAT_STEPS)

    extra_count = draw(extra_counts)

    for _ in range(extra_count):
        step_index = step_index + 1

        one_event, walk = draw_chat_step(draw, walk, step_index)

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = build_chat_history(walk, events)

    return history


BUSY_CHAT_HISTORIES: SearchStrategy[ChatHistory] = draw_busy_chat_history()
