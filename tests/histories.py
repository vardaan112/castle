"""Hypothesis strategies for legal event histories of one chat.

A legal history is a random walk over the request state machine that only ever emits an event the
current state allows. It starts from the ``RequestCreated`` that brought one request into being and
then takes a bounded number of steps, choosing uniformly among the events the rule table permits
from wherever it currently stands. Folding ``transition`` over such a history must never raise.

The walk deliberately visits the paths that look like errors but are not:

* a report from a worker the request is not tracking, which is a worker that lost a race or was
  left behind by an amendment, and which changes nothing in **any** state, terminal ones included;
* an older-revision ``ResultReady`` from a worker that *is* still tracked, which drops that worker
  and re-queues the request only when it was the last one;
* a hedged second worker started alongside one already running the same revision;
* ``RequestRequeued``, which is the only way out of RUNNING when the process that owned the
  worker is gone;
* telemetry and partial posts, which are legal in every state and change nothing.

Because several rules now turn on which workers a request is tracking, ``WalkState`` carries
``active_workers`` and the walker's own table is a function of the whole walk rather than of the
state and revision alone.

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

``include_posts=False`` on the chat walk gives the same walk with every step that would intend a
post withheld, which is the shape the outbox harness drives: the outbox is the thing under test
there, so every post in the run has to be one it decided rather than one the generator supplied.
It changes nothing for a caller that leaves it alone, because it is a parameter of the strategy
and never a draw inside it.

Two honest limits. A ``ToolCalled`` drawn while a request is WAITING or QUEUED is rule-legal and
physically impossible, since no worker has started: the chat walk inherits it from the request-level
table above rather than keeping a second, quietly different copy of that table. And the
``follow_up_request_id`` of an ``AmendRejected`` names a request the chat never creates, which is
what the real actor would create next and which the fold ignores either way.
"""

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from chatagent.domain.decisions import KINDS_REQUIRING_A_QUESTION, IntakeDecision
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    MIN_CHUNK_COUNT,
    Event,
    PostIntended,
    RequestCreated,
    ResultReady,
    WorkerFailed,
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
from chatagent.domain.policy import post_key_for
from chatagent.domain.requests import Request, RequestState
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
from tests.strategies import (
    ANSWER_TEXTS,
    AS_OF_BUCKETS,
    CONFIDENCES,
    COST_CLASSES,
    DISCARD_REASONS,
    FAILURE_REASONS,
    INTAKE_KINDS,
    INTAKE_SOURCES,
    REQUEST_SPECS,
    REQUEUE_REASONS,
    REQUIRED_STANDALONE_QUESTIONS,
    STANDALONE_QUESTIONS,
    TICKER_TUPLES,
)

HISTORY_START = datetime(2026, 1, 1, tzinfo=UTC)

STEP_INTERVAL = timedelta(seconds=1)

MIN_HISTORY_STEPS = 1

MAX_HISTORY_STEPS = 12

FIRST_WALK_REVISION = 1

SIMPLE_ID_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-"

MAX_SIMPLE_ID_LENGTH = 8

TOOL_NAME_VALUES = ["price", "fundamentals", "news", "portfolio"]

FAST_TAKE_TEXT_VALUES = [
    "Quick take: NVDA is up on the day.",
    "Quick take: looking at the last quarter now.",
]

PARTIAL_POST_PART_VALUES = ["ack", "cancel_ack", "status", "fast", "clarify", "apology"]

TERMINAL_WALK_STATES = [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED]

TOOL_CALLED = "tool_called"

FAST_TAKE_READY = "fast_take_ready"

RESULT_DISCARDED = "result_discarded"

POST_PARTIAL = "post_partial"

UNTRACKED_RESULT_READY = "untracked_result_ready"

UNTRACKED_WORKER_FAILED = "untracked_worker_failed"

UNTRACKED_WORKER_STEERED = "untracked_worker_steered"

AMEND_REJECTED = "amend_rejected"

UNBLOCK = "unblock"

WORKER_STARTED = "worker_started"

HEDGE_STARTED = "hedge_started"

WORKER_STEERED = "worker_steered"

RESULT_READY = "result_ready"

OLD_RESULT_READY = "old_result_ready"

WORKER_FAILED_RETRY = "worker_failed_retry"

WORKER_FAILED_FINAL = "worker_failed_final"

REQUEUE = "requeue"

AMEND_IN_PLACE = "amend_in_place"

AMEND_STEER = "amend_steer"

AMEND_RESTART = "amend_restart"

CANCEL = "cancel"

POST_FULL = "post_full"

POST_NEXT_CHUNK = "post_next_chunk"

UNCHANGED_STEP_TOKENS = [
    TOOL_CALLED,
    FAST_TAKE_READY,
    RESULT_DISCARDED,
    POST_PARTIAL,
    UNTRACKED_RESULT_READY,
    UNTRACKED_WORKER_FAILED,
    UNTRACKED_WORKER_STEERED,
    AMEND_REJECTED,
]

POST_INTENDING_TOKENS = [POST_PARTIAL, POST_FULL, POST_NEXT_CHUNK]
"""Every step that builds a ``PostIntended``, which is what ``include_posts=False`` withholds.

These three are the only places this module constructs that event, so the list is the whole answer
to "which steps put a post in a history", and a test diffs it against the events the chat walk
really builds rather than trusting this sentence. ``PostConfirmed`` needs no entry: its step is
offered only while a post is pending, and nothing is pending once no post is ever intended.
"""

NO_WALK_WORKERS: tuple[WorkerId, ...] = ()

SIMPLE_IDS: SearchStrategy[str] = st.text(
    alphabet=SIMPLE_ID_ALPHABET, min_size=1, max_size=MAX_SIMPLE_ID_LENGTH
)

ATTEMPT_NUMBERS: SearchStrategy[int] = st.integers(min_value=1, max_value=3)

HISTORY_TOOL_NAMES: SearchStrategy[str] = st.sampled_from(TOOL_NAME_VALUES)

FAST_TAKE_TEXTS: SearchStrategy[str] = st.sampled_from(FAST_TAKE_TEXT_VALUES)

PARTIAL_POST_PARTS: SearchStrategy[str] = st.sampled_from(PARTIAL_POST_PART_VALUES)

FLAGS: SearchStrategy[bool] = st.booleans()

DEPENDENCY_MESSAGE_ID = MessageId("m-0")

SUBJECT_MESSAGE_ID = MessageId("m-1")

DEPENDENCY_SEQ = 0

SUBJECT_SEQ = 1

DEPENDENCY_ID_SUFFIX = "-dep"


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
    """Where the random walk currently stands, as the state machine sees the request.

    ``active_workers`` is the walk's own copy of the workers the request is tracking, held as a
    tuple so that two walks in the same state compare equal only when they are tracking the same
    workers in the same order. Several 1.6 rules turn on it, so the walker cannot decide what is
    legal without it.

    ``attempts`` is the walk's own copy of ``ChatState.attempts`` for this one request: how many
    workers it has been given so far. The fold requires every ``WorkerStarted`` to carry the
    attempt after that count, hedges included, so a walk that drew its attempt numbers at random
    emitted events no chat would accept. It never decreases, so every step that does not start a
    worker carries it forward unchanged.
    """

    state: RequestState

    revision: int

    posted_revision: int | None

    active_workers: tuple[WorkerId, ...] = ()

    attempts: int = 0

    posted_chunks: int = 0
    """How many chunks of this request's answer have been posted, so a later chunk keys uniquely.

    A long answer posts as several events at one revision, and the chat state refuses a post key it
    has already seen, so the walk has to know which chunk comes next rather than draw one. It is
    zero until the answer starts posting and never decreases.
    """


@dataclass(frozen=True)
class LegalHistory:
    """One request's legal history, with the state the walk expects it to end in.

    ``dependency_finish`` is what a whole chat needs to have happened **after** ``created`` before
    the walk's own steps are acceptable: the fold refuses a request created on a dependency that has
    already finished, and equally refuses an unblock while one has not, so the only order that
    satisfies both is to create the subject and finish its dependency afterwards. It addresses a
    different request than the subject, so a test driving ``transition`` over one request leaves it
    out, while a test of the fold folds it between ``created`` and ``events``.

    ``prelude`` is what a whole chat needs to have happened before ``created`` is acceptable to
    ``ChatState``: the message the request comes from must already have arrived at the request's
    own ``seq``, and a dependency must name a request the chat really created and has not
    finished. The state machine needs none of it, so a test of ``transition`` alone folds
    ``created`` and ``events``; a test of the fold folds ``prelude`` first.
    """

    chat_id: ChatId

    request_id: RequestId

    prelude: tuple[Event, ...]

    created: RequestCreated

    initial_request: Request

    events: tuple[Event, ...]

    final_state: RequestState

    final_revision: Revision

    final_posted_revision: Revision | None = None

    final_active_workers: tuple[WorkerId, ...] = ()

    dependency_finish: tuple[Event, ...] = ()


def legal_step_tokens(walk: WalkState) -> list[str]:
    """Return the step names the rule table allows from where the walk currently stands.

    Every guard is a row of this table, never a filter inside a draw function, so a test can diff
    the walker's own statement of the rules against the rules the state machine enforces. Three of
    the guards are new in 1.6 and all three are about the workers the request is tracking: an
    untracked report is legal everywhere, a first worker may only start a request nothing is
    running, and a hedge, a steer, a result or a failure needs a tracked worker to come from.

    Args:
        walk: Where the request currently stands, including the workers it is tracking.

    Returns:
        Every step the walk may take next, as the token names this module defines.
    """
    tokens = [TOOL_CALLED, FAST_TAKE_READY, RESULT_DISCARDED, POST_PARTIAL]

    tokens.append(UNTRACKED_RESULT_READY)

    tokens.append(UNTRACKED_WORKER_FAILED)

    tokens.append(UNTRACKED_WORKER_STEERED)

    state = walk.state

    state_is_terminal = state in TERMINAL_WALK_STATES

    if state_is_terminal:
        if state == RequestState.POSTED:
            tokens.append(AMEND_REJECTED)

            tokens.append(POST_NEXT_CHUNK)

        return tokens

    worker_count = len(walk.active_workers)

    request_has_a_worker = worker_count > 0

    if state == RequestState.WAITING:
        tokens.append(UNBLOCK)

        tokens.append(AMEND_IN_PLACE)

        tokens.append(CANCEL)

        return tokens

    if state == RequestState.QUEUED:
        if not request_has_a_worker:
            tokens.append(WORKER_STARTED)

        tokens.append(AMEND_IN_PLACE)

        tokens.append(CANCEL)

        return tokens

    if state == RequestState.RUNNING:
        if request_has_a_worker:
            tokens.append(HEDGE_STARTED)

            tokens.append(WORKER_STEERED)

            tokens.append(RESULT_READY)

            tokens.append(WORKER_FAILED_RETRY)

            tokens.append(WORKER_FAILED_FINAL)

            if walk.revision > FIRST_WALK_REVISION:
                tokens.append(OLD_RESULT_READY)

        tokens.append(REQUEUE)

        tokens.append(AMEND_STEER)

        tokens.append(AMEND_RESTART)

        tokens.append(CANCEL)

        return tokens

    tokens.append(AMEND_RESTART)

    tokens.append(CANCEL)

    tokens.append(POST_FULL)

    return tokens


def started_worker_id(context: HistoryContext, index: int) -> WorkerId:
    """Return the id of the worker one step starts, unique to that step of the walk."""
    worker_text = f"{context.worker_id}-{index}"

    worker_id = WorkerId(worker_text)

    return worker_id


def untracked_worker_id(context: HistoryContext, index: int) -> WorkerId:
    """Return a worker id no step of any walk ever starts, so no request is tracking it."""
    worker_text = f"{context.worker_id}-x{index}"

    worker_id = WorkerId(worker_text)

    return worker_id


def workers_without(walk: WalkState, worker_id: WorkerId) -> tuple[WorkerId, ...]:
    """Return the walk's tracked workers with one of them removed, keeping the order."""
    kept_workers: list[WorkerId] = []

    for one_worker in walk.active_workers:
        if one_worker == worker_id:
            continue

        kept_workers.append(one_worker)

    remaining_workers = tuple(kept_workers)

    return remaining_workers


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
        tool_name = draw(HISTORY_TOOL_NAMES)

        args_hash = draw(SIMPLE_IDS)

        cache_hit = draw(FLAGS)

        tool_event = make_tool_called(
            **arguments,
            request_id=context.request_id,
            worker_id=context.worker_id,
            tool=tool_name,
            args_hash=args_hash,
            cache_hit=cache_hit,
            as_of_bucket=draw(AS_OF_BUCKETS),
        )

        return tool_event

    if token == FAST_TAKE_READY:
        fast_take_event = make_fast_take_ready(
            **arguments,
            request_id=context.request_id,
            revision=walk.revision,
            text=draw(FAST_TAKE_TEXTS),
        )

        return fast_take_event

    if token == RESULT_DISCARDED:
        discard_reason = draw(DISCARD_REASONS)

        discarding_worker_id = draw_discarding_worker(draw, walk)

        discarded_event = make_result_discarded(
            **arguments,
            request_id=context.request_id,
            revision=walk.revision,
            reason=discard_reason,
            worker_id=discarding_worker_id,
        )

        return discarded_event

    if token == POST_PARTIAL:
        partial_event = draw_partial_post(draw, context, walk, index)

        return partial_event

    if token == AMEND_REJECTED:
        follow_up_request_id = f"{context.request_id}-follow-up"

        rejected_event = make_amend_rejected(
            **arguments,
            request_id=context.request_id,
            reason="already_posted",
            follow_up_request_id=follow_up_request_id,
        )

        return rejected_event

    stray_worker_id = untracked_worker_id(context, index)

    stray_revisions = st.integers(min_value=1, max_value=walk.revision)

    stray_revision = draw(stray_revisions)

    if token == UNTRACKED_RESULT_READY:
        stray_attempt = draw(ATTEMPT_NUMBERS)

        stray_answer = draw(ANSWER_TEXTS)

        stray_result_event = make_result_ready(
            **arguments,
            request_id=context.request_id,
            revision=stray_revision,
            worker_id=stray_worker_id,
            attempt=stray_attempt,
            answer=stray_answer,
            model_call_id=None,
        )

        return stray_result_event

    if token == UNTRACKED_WORKER_FAILED:
        stray_attempt = draw(ATTEMPT_NUMBERS)

        stray_reason = draw(FAILURE_REASONS)

        stray_will_retry = draw(FLAGS)

        stray_failed_event = make_worker_failed(
            **arguments,
            request_id=context.request_id,
            revision=stray_revision,
            attempt=stray_attempt,
            worker_id=stray_worker_id,
            reason=stray_reason,
            will_retry=stray_will_retry,
        )

        return stray_failed_event

    stray_steered_event = make_worker_steered(
        **arguments,
        request_id=context.request_id,
        revision=stray_revision,
        worker_id=stray_worker_id,
    )

    return stray_steered_event


def build_result_ready(
    context: HistoryContext,
    arguments: dict[str, Any],
    revision: int,
    answer: str,
    attempt: int,
    worker_id: WorkerId,
) -> ResultReady:
    """Return a ResultReady for one revision from one worker, filling the base fields drawn."""
    event = make_result_ready(
        **arguments,
        request_id=context.request_id,
        revision=revision,
        worker_id=worker_id,
        attempt=attempt,
        answer=answer,
        model_call_id=None,
    )

    return event


def draw_tracked_worker(draw: st.DrawFn, walk: WalkState) -> WorkerId:
    """Draw one of the workers the request is currently tracking."""
    worker_choices = st.sampled_from(list(walk.active_workers))

    worker_id = draw(worker_choices)

    return worker_id


def draw_discarding_worker(draw: st.DrawFn, walk: WalkState) -> WorkerId | None:
    """Draw the worker a thrown-away result came from, or none when there is none to name.

    The hedge loser is the case ``ResultDiscarded.worker_id`` exists for, so a request running a
    hedged pair always names one of the two: either of them is the one whose answer loses the
    race, and a discard on a hedged request that named nobody would be the log omitting the only
    fact the field was added to carry. A request tracking one worker names it or does not, so the
    unnamed half of the optional field is reached as well, and a request tracking none has
    nothing to name and draws nothing to decide it.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the request currently stands, including the workers it is tracking.

    Returns:
        One of the workers the request is tracking, or None.
    """
    worker_count = len(walk.active_workers)

    if worker_count == 0:
        no_worker_to_name = None

        return no_worker_to_name

    request_is_hedged = worker_count > 1

    if request_is_hedged:
        losing_worker_id = draw_tracked_worker(draw, walk)

        return losing_worker_id

    worker_is_named = draw(FLAGS)

    if not worker_is_named:
        unattributed = None

        return unattributed

    named_worker_id = draw_tracked_worker(draw, walk)

    return named_worker_id


def draw_partial_post(
    draw: st.DrawFn, context: HistoryContext, walk: WalkState, index: int
) -> PostIntended:
    """Draw a PostIntended for any part other than the full answer."""
    part = draw(PARTIAL_POST_PARTS)

    post_is_linked = draw(FLAGS)

    post_key = f"{context.request_id}:{index}:{part}"

    text = draw(ANSWER_TEXTS)

    payload = make_outgoing_post(
        post_key=post_key,
        chat_id=context.chat_id,
        text=text,
        reply_to=context.origin_message_id,
    )

    arguments = build_step_base(context, index)

    linked_request_id: str | None = None

    linked_revision: int | None = None

    if post_is_linked:
        linked_request_id = context.request_id

        linked_revision = walk.revision

    event = make_post_intended(
        **arguments,
        post_key=post_key,
        request_id=linked_request_id,
        revision=linked_revision,
        part=part,
        payload=payload,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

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
        unblock_event = make_request_unblocked(**arguments, request_id=context.request_id)

        unblock_walk = WalkState(
            state=RequestState.QUEUED,
            revision=walk.revision,
            posted_revision=None,
            active_workers=walk.active_workers,
            attempts=walk.attempts,
        )

        unblock_step = (unblock_event, unblock_walk)

        return unblock_step

    if token == WORKER_STARTED:
        started_attempt = walk.attempts + 1

        first_worker_id = started_worker_id(context, index)

        started_event = make_worker_started(
            **arguments,
            request_id=context.request_id,
            revision=walk.revision,
            attempt=started_attempt,
            worker_id=first_worker_id,
            hedge=False,
        )

        started_walk = WalkState(
            state=RequestState.RUNNING,
            revision=walk.revision,
            posted_revision=None,
            active_workers=(first_worker_id,),
            attempts=started_attempt,
        )

        started_step = (started_event, started_walk)

        return started_step

    if token == HEDGE_STARTED:
        hedge_attempt = walk.attempts + 1

        hedge_worker_id = started_worker_id(context, index)

        hedge_event = make_worker_started(
            **arguments,
            request_id=context.request_id,
            revision=walk.revision,
            attempt=hedge_attempt,
            worker_id=hedge_worker_id,
            hedge=True,
        )

        hedged_workers = (*walk.active_workers, hedge_worker_id)

        hedge_walk = WalkState(
            state=RequestState.RUNNING,
            revision=walk.revision,
            posted_revision=None,
            active_workers=hedged_workers,
            attempts=hedge_attempt,
        )

        hedge_step = (hedge_event, hedge_walk)

        return hedge_step

    if token == WORKER_STEERED:
        steering_worker_id = draw_tracked_worker(draw, walk)

        steered_event = make_worker_steered(
            **arguments,
            request_id=context.request_id,
            revision=walk.revision,
            worker_id=steering_worker_id,
        )

        steered_step = (steered_event, walk)

        return steered_step

    if token == RESULT_READY:
        answering_worker_id = draw_tracked_worker(draw, walk)

        ready_event = build_result_ready(
            context,
            arguments,
            walk.revision,
            draw(ANSWER_TEXTS),
            draw(ATTEMPT_NUMBERS),
            answering_worker_id,
        )

        ready_walk = WalkState(
            state=RequestState.READY,
            revision=walk.revision,
            posted_revision=None,
            active_workers=NO_WALK_WORKERS,
            attempts=walk.attempts,
        )

        ready_step = (ready_event, ready_walk)

        return ready_step

    if token == OLD_RESULT_READY:
        old_worker_id = draw_tracked_worker(draw, walk)

        highest_old_revision = walk.revision - 1

        old_revisions = st.integers(min_value=1, max_value=highest_old_revision)

        old_revision = draw(old_revisions)

        old_event = build_result_ready(
            context,
            arguments,
            old_revision,
            draw(ANSWER_TEXTS),
            draw(ATTEMPT_NUMBERS),
            old_worker_id,
        )

        old_walk = walk_after_one_worker_leaves(walk, old_worker_id, True)

        old_step = (old_event, old_walk)

        return old_step

    if token == WORKER_FAILED_RETRY:
        retrying_worker_id = draw_tracked_worker(draw, walk)

        failed_event = build_worker_failed(draw, context, arguments, walk, True, retrying_worker_id)

        retry_walk = walk_after_one_worker_leaves(walk, retrying_worker_id, True)

        retry_step = (failed_event, retry_walk)

        return retry_step

    if token == WORKER_FAILED_FINAL:
        giving_up_worker_id = draw_tracked_worker(draw, walk)

        final_event = build_worker_failed(
            draw, context, arguments, walk, False, giving_up_worker_id
        )

        final_walk = walk_after_one_worker_leaves(walk, giving_up_worker_id, False)

        final_step = (final_event, final_walk)

        return final_step

    if token == REQUEUE:
        requeue_reason = draw(REQUEUE_REASONS)

        requeued_event = make_request_requeued(
            **arguments,
            request_id=context.request_id,
            reason=requeue_reason,
        )

        requeued_walk = WalkState(
            state=RequestState.QUEUED,
            revision=walk.revision,
            posted_revision=None,
            active_workers=NO_WALK_WORKERS,
            attempts=walk.attempts,
        )

        requeued_step = (requeued_event, requeued_walk)

        return requeued_step

    if token == CANCEL:
        cancelled_event = make_request_cancelled(
            **arguments,
            request_id=context.request_id,
            cancel_message_id=context.origin_message_id,
        )

        cancelled_walk = WalkState(
            state=RequestState.CANCELLED,
            revision=walk.revision,
            posted_revision=None,
            active_workers=NO_WALK_WORKERS,
            attempts=walk.attempts,
        )

        cancelled_step = (cancelled_event, cancelled_walk)

        return cancelled_step

    if token == POST_FULL:
        post_key = f"{context.request_id}:{walk.revision}:full"

        post_text = draw(ANSWER_TEXTS)

        payload = make_outgoing_post(
            post_key=post_key,
            chat_id=context.chat_id,
            text=post_text,
            reply_to=context.origin_message_id,
        )

        post_event = make_post_intended(
            **arguments,
            post_key=post_key,
            request_id=context.request_id,
            revision=walk.revision,
            part="full",
            payload=payload,
            chunk_index=FIRST_CHUNK_INDEX,
            chunk_count=MIN_CHUNK_COUNT,
        )

        posted_walk = WalkState(
            state=RequestState.POSTED,
            revision=walk.revision,
            posted_revision=walk.revision,
            active_workers=NO_WALK_WORKERS,
            attempts=walk.attempts,
            posted_chunks=MIN_CHUNK_COUNT,
        )

        post_step = (post_event, posted_walk)

        return post_step

    if token == POST_NEXT_CHUNK:
        chunks_already_posted = walk.posted_chunks

        reaching_posted_posts_a_chunk = chunks_already_posted < MIN_CHUNK_COUNT

        if reaching_posted_posts_a_chunk:
            chunks_already_posted = MIN_CHUNK_COUNT

        next_chunk_index = chunks_already_posted

        next_chunk_count = next_chunk_index + 1

        chunk_key = post_key_for(context.request_id, walk.revision, "full", next_chunk_index)

        chunk_text = draw(ANSWER_TEXTS)

        chunk_payload = make_outgoing_post(
            post_key=chunk_key,
            chat_id=context.chat_id,
            text=chunk_text,
            reply_to=context.origin_message_id,
        )

        chunk_event = make_post_intended(
            **arguments,
            post_key=chunk_key,
            request_id=context.request_id,
            revision=walk.revision,
            part="full",
            payload=chunk_payload,
            chunk_index=next_chunk_index,
            chunk_count=next_chunk_count,
        )

        chunked_walk = WalkState(
            state=RequestState.POSTED,
            revision=walk.revision,
            posted_revision=walk.posted_revision,
            active_workers=NO_WALK_WORKERS,
            attempts=walk.attempts,
            posted_chunks=next_chunk_count,
        )

        chunk_step = (chunk_event, chunked_walk)

        return chunk_step

    amend_step = draw_amendment_step(draw, context, arguments, walk, token)

    return amend_step


def walk_after_one_worker_leaves(
    walk: WalkState, worker_id: WorkerId, retry_follows: bool
) -> WalkState:
    """Return the walk after one tracked worker stops working on the request.

    While another worker is still live the request keeps running, because that worker may still
    answer. When the one that left was the last, a retry sends the request back to the queue and
    no retry ends it in FAILED. An out-of-date answer is always followed by another attempt, which
    is why it passes ``retry_follows`` as true.

    Args:
        walk: Where the request stood before the worker left.
        worker_id: The worker that has just reported and is no longer live.
        retry_follows: Whether another attempt follows when this was the last worker.

    Returns:
        The walk state the departure leaves behind.
    """
    remaining_workers = workers_without(walk, worker_id)

    remaining_count = len(remaining_workers)

    if remaining_count > 0:
        still_running = WalkState(
            state=RequestState.RUNNING,
            revision=walk.revision,
            posted_revision=None,
            active_workers=remaining_workers,
            attempts=walk.attempts,
        )

        return still_running

    if retry_follows:
        requeued = WalkState(
            state=RequestState.QUEUED,
            revision=walk.revision,
            posted_revision=None,
            active_workers=remaining_workers,
            attempts=walk.attempts,
        )

        return requeued

    failed = WalkState(
        state=RequestState.FAILED,
        revision=walk.revision,
        posted_revision=None,
        active_workers=remaining_workers,
        attempts=walk.attempts,
    )

    return failed


def build_worker_failed(
    draw: st.DrawFn,
    context: HistoryContext,
    arguments: dict[str, Any],
    walk: WalkState,
    will_retry: bool,
    worker_id: WorkerId,
) -> WorkerFailed:
    """Return a WorkerFailed at the current revision, from one worker, with the retry decision."""
    attempt = draw(ATTEMPT_NUMBERS)

    reason = draw(FAILURE_REASONS)

    event = make_worker_failed(
        **arguments,
        request_id=context.request_id,
        revision=walk.revision,
        attempt=attempt,
        worker_id=worker_id,
        reason=reason,
        will_retry=will_retry,
    )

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

    target_workers = walk.active_workers

    if token == AMEND_STEER:
        mode = "steer"

        target_state = RequestState.RUNNING

    if token == AMEND_RESTART:
        mode = "restart"

        target_state = RequestState.QUEUED

        target_workers = NO_WALK_WORKERS

    event = make_request_amended(
        **arguments,
        request_id=context.request_id,
        new_revision=next_revision,
        new_spec=new_spec,
        amend_message_id=context.origin_message_id,
        mode=mode,
    )

    amended_walk = WalkState(
        state=target_state,
        revision=next_revision,
        posted_revision=None,
        active_workers=target_workers,
        attempts=walk.attempts,
    )

    step = (event, amended_walk)

    return step


def draw_step(
    draw: st.DrawFn, context: HistoryContext, walk: WalkState, index: int
) -> tuple[Event, WalkState]:
    """Draw one legal step of the walk, and say where the request lands afterwards."""
    available_tokens = legal_step_tokens(walk)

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
    """Draw the identifiers one history shares, short enough to key a post with.

    The origin message is not drawn: a request must come from a message its own chat delivered at
    the request's ``seq``, so the walk names the message its prelude really delivers.
    """
    chat_id = draw(SIMPLE_IDS)

    request_id = draw(SIMPLE_IDS)

    requester = draw(CHAT_USER_IDS)

    worker_id = draw(SIMPLE_IDS)

    context = HistoryContext(
        chat_id=ChatId(chat_id),
        request_id=RequestId(request_id),
        requester=UserId(requester),
        origin_message_id=SUBJECT_MESSAGE_ID,
        worker_id=WorkerId(worker_id),
    )

    return context


def build_history_prelude(
    context: HistoryContext, dependency_id: RequestId | None
) -> tuple[Event, ...]:
    """Return the chat-level events one request's history must be folded on top of.

    Two messages always arrive, so the request's own origin message is one the chat really
    delivered, at the ``seq`` the request carries. When the walk gives the request a dependency,
    the first of those two messages also originates the request it waits for. That dependency is
    created and then cancelled, which is what makes the subject both legal to create and legal to
    unblock: the fold refuses a request created on a dependency that has already finished, and it
    equally refuses an unblock while one has not, so the only order that satisfies both is to
    create the subject first and finish the dependency afterwards.

    Args:
        context: The identifiers the subject request's events share.
        dependency_id: The request the subject waits for, or None when it waits for nothing.

    Returns:
        The prelude, in the order it must be folded.
    """
    first_message = make_chat_message(
        message_id=DEPENDENCY_MESSAGE_ID,
        chat_id=context.chat_id,
        sender=context.requester,
        text="the first question",
        reply_to=None,
        received_at=HISTORY_START,
        seq=DEPENDENCY_SEQ,
    )

    second_message = make_chat_message(
        message_id=SUBJECT_MESSAGE_ID,
        chat_id=context.chat_id,
        sender=context.requester,
        text="the second question",
        reply_to=DEPENDENCY_MESSAGE_ID,
        received_at=HISTORY_START,
        seq=SUBJECT_SEQ,
    )

    collected_events: list[Event] = [
        make_message_received(
            event_id="pre-0",
            chat_id=context.chat_id,
            at=HISTORY_START,
            causation_id=None,
            message=first_message,
        ),
        make_message_received(
            event_id="pre-1",
            chat_id=context.chat_id,
            at=HISTORY_START,
            causation_id=None,
            message=second_message,
        ),
    ]

    if dependency_id is not None:
        dependency_spec = make_request_spec(
            question="the question this one waits for",
            tickers=(),
            as_of=HISTORY_START,
            cost_class="quick",
        )

        dependency_request = make_request(
            request_id=dependency_id,
            chat_id=context.chat_id,
            requester=context.requester,
            origin_message_id=DEPENDENCY_MESSAGE_ID,
            seq=DEPENDENCY_SEQ,
            revision=FIRST_WALK_REVISION,
            spec=dependency_spec,
            state=RequestState.QUEUED,
            depends_on=frozenset(),
            replaces=None,
            posted_revision=None,
            active_workers=frozenset(),
        )

        collected_events.append(
            make_request_created(
                event_id="pre-2",
                chat_id=context.chat_id,
                at=HISTORY_START,
                causation_id=None,
                request=dependency_request,
            )
        )

    prelude = tuple(collected_events)

    return prelude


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

    request_waits_for_another = draw(FLAGS)

    dependency_id: RequestId | None = None

    depends_on: frozenset[RequestId] = frozenset()

    initial_state = RequestState.QUEUED

    if request_waits_for_another:
        dependency_id = RequestId(f"{context.request_id}{DEPENDENCY_ID_SUFFIX}")

        depends_on = frozenset([dependency_id])

        initial_state = RequestState.WAITING

    initial_request = make_request(
        request_id=context.request_id,
        chat_id=context.chat_id,
        requester=context.requester,
        origin_message_id=context.origin_message_id,
        seq=SUBJECT_SEQ,
        revision=FIRST_WALK_REVISION,
        spec=spec,
        state=initial_state,
        depends_on=depends_on,
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    prelude = build_history_prelude(context, dependency_id)

    created = make_request_created(
        event_id="ev-0",
        chat_id=context.chat_id,
        at=HISTORY_START,
        causation_id=None,
        request=initial_request,
    )

    walk = WalkState(
        state=initial_state,
        revision=FIRST_WALK_REVISION,
        posted_revision=None,
        active_workers=NO_WALK_WORKERS,
    )

    step_counts = st.integers(min_value=MIN_HISTORY_STEPS, max_value=MAX_HISTORY_STEPS)

    step_count = draw(step_counts)

    collected_finishes: list[Event] = []

    if dependency_id is not None:
        finished_dependency = make_request_cancelled(
            event_id="ev-dep-cancel",
            chat_id=context.chat_id,
            at=HISTORY_START,
            causation_id=None,
            request_id=dependency_id,
            cancel_message_id=None,
        )

        collected_finishes.append(finished_dependency)

    dependency_finish = tuple(collected_finishes)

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
        prelude=prelude,
        dependency_finish=dependency_finish,
        created=created,
        initial_request=initial_request,
        events=events,
        final_state=walk.state,
        final_revision=Revision(walk.revision),
        final_posted_revision=final_posted_revision,
        final_active_workers=walk.active_workers,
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

    initial_request = make_request(
        request_id=context.request_id,
        chat_id=context.chat_id,
        requester=context.requester,
        origin_message_id=context.origin_message_id,
        seq=SUBJECT_SEQ,
        revision=FIRST_WALK_REVISION,
        spec=spec,
        state=RequestState.QUEUED,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    prelude = build_history_prelude(context, None)

    created = make_request_created(
        event_id="ev-0",
        chat_id=context.chat_id,
        at=HISTORY_START,
        causation_id=None,
        request=initial_request,
    )

    walk = WalkState(
        state=RequestState.QUEUED,
        revision=FIRST_WALK_REVISION,
        posted_revision=None,
        active_workers=NO_WALK_WORKERS,
    )

    forced_tokens = [
        WORKER_STARTED,
        HEDGE_STARTED,
        RESULT_READY,
        POST_FULL,
        POST_NEXT_CHUNK,
        AMEND_REJECTED,
    ]

    collected_events: list[Event] = []

    step_index = 0

    for one_token in forced_tokens:
        step_index = step_index + 1

        token_is_unchanged = one_token in UNCHANGED_STEP_TOKENS

        if token_is_unchanged:
            one_event = draw_unchanged_step(draw, context, walk, step_index, one_token)
        else:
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
        prelude=prelude,
        created=created,
        initial_request=initial_request,
        events=events,
        final_state=walk.state,
        final_revision=Revision(walk.revision),
        final_posted_revision=final_posted_revision,
        final_active_workers=walk.active_workers,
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

FAIL_POST = "fail_post"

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
    FAIL_POST,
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
    FAIL_POST: 1,
    ASK_CLARIFICATION: 2,
    ANSWER_CLARIFICATION: 1,
    EXPIRE_CLARIFICATION: 1,
}

CHAT_REQUEST_STEP_WEIGHTS: dict[str, int] = {
    UNBLOCK: 6,
    WORKER_STARTED: 8,
    HEDGE_STARTED: 3,
    RESULT_READY: 8,
    POST_FULL: 8,
    POST_NEXT_CHUNK: 4,
    OLD_RESULT_READY: 2,
    WORKER_STEERED: 2,
    WORKER_FAILED_RETRY: 1,
    WORKER_FAILED_FINAL: 1,
    STALE_WORKER_FAILED_RETRY: 2,
    STALE_WORKER_FAILED_FINAL: 2,
    REQUEUE: 2,
    AMEND_IN_PLACE: 1,
    AMEND_STEER: 2,
    AMEND_RESTART: 1,
    CANCEL: 1,
    TOOL_CALLED: 1,
    FAST_TAKE_READY: 1,
    RESULT_DISCARDED: 1,
    POST_PARTIAL: 2,
    UNTRACKED_RESULT_READY: 1,
    UNTRACKED_WORKER_FAILED: 1,
    UNTRACKED_WORKER_STEERED: 1,
    AMEND_REJECTED: 2,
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
    HEDGE_STARTED,
    AMEND_STEER,
    OLD_RESULT_READY,
    WORKER_STEERED,
    STALE_WORKER_FAILED_RETRY,
    WORKER_STARTED,
    HEDGE_STARTED,
    STALE_WORKER_FAILED_FINAL,
    UNTRACKED_RESULT_READY,
    UNTRACKED_WORKER_STEERED,
    UNTRACKED_WORKER_FAILED,
    RESULT_READY,
    AMEND_RESTART,
    WORKER_STARTED,
    REQUEUE,
    WORKER_STARTED,
    RESULT_READY,
    POST_FULL,
    AMEND_REJECTED,
]

DEPENDENCY_CHAIN_PARENT_TOKENS: dict[RequestState, list[str]] = {
    RequestState.POSTED: [WORKER_STARTED, RESULT_READY, POST_FULL],
    RequestState.CANCELLED: [CANCEL],
    RequestState.FAILED: [WORKER_STARTED, WORKER_FAILED_FINAL],
}

RESULT_CLEARING_TOKENS = [AMEND_RESTART, CANCEL, POST_FULL]

CANCELLED_ANSWER_TOKENS = [WORKER_STARTED, RESULT_READY, CANCEL]

CANCELLED_ATTEMPT_TOKENS = [WORKER_STARTED, HEDGE_STARTED, CANCEL]

DEPENDENCY_CHAIN_TERMINAL_STATES = [
    RequestState.POSTED,
    RequestState.CANCELLED,
    RequestState.FAILED,
]


@dataclass(frozen=True)
class IngestedMessage:
    """One message a chat walk has already ingested, as the walk needs to remember it."""

    message_id: MessageId

    sender: UserId

    seq: int


@dataclass(frozen=True)
class RequestWalk:
    """One request inside a chat walk: whose it is, where it stands and which seq it took.

    ``held_result`` is the walk's own account of ``ChatState.results``: the answer a READY request
    is holding until it is posted, thrown away by a restarting amendment, or dropped with a
    cancel. It is set and cleared from the walk's own step tokens rather than by reading the event
    back, so it is an independent statement of the rule rather than a copy of the fold's.

    ``depends_on`` is kept because the fold refuses a ``RequestUnblocked`` whose dependencies have
    not all finished, and a single request's own token list cannot tell: it sees one request. The
    chat walk holds every request, so it is the layer that can withhold the step.
    """

    context: HistoryContext

    walk: WalkState

    seq: int

    held_result: ResultReady | None = None

    depends_on: frozenset[RequestId] = frozenset()


@dataclass(frozen=True)
class RequestOutcome:
    """Where one request of a finished chat walk ended up."""

    request_id: RequestId

    seq: int

    state: RequestState

    revision: Revision

    posted_revision: Revision | None

    active_workers: frozenset[WorkerId] = frozenset()

    held_result: ResultReady | None = None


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

    One rule narrows this: a message may originate at most one request, because a request takes
    its origin message's ``seq`` and the outbox releases strictly by ``seq``, so two requests may
    not share one. A message may still be skipped forever, which is what chatter looks like.

    Part 1.5 also refused any message whose ``seq`` was below the highest one already used, which
    kept every chat walk creating requests in ``seq`` order. That made the sort in
    ``_request_order_with`` unreachable: across 9,148 measured observations it never reordered
    anything, and deleting it left the suite green. The rule was never the spec's: intake runs as
    a separate task per burst, so two decisions can come back in the other order. It is gone, so a
    request really can be created out of ``seq`` order and the sort really is exercised.

    Args:
        walk: Where the chat currently stands.

    Returns:
        Every ingested message that may be the next request's origin.
    """
    unused_messages: list[IngestedMessage] = []

    for one_message in walk.messages:
        message_is_used = one_message.message_id in walk.origin_message_ids

        if message_is_used:
            continue

        unused_messages.append(one_message)

    return unused_messages


def dependency_candidates(walk: ChatWalk, origin_seq: int) -> list[RequestId]:
    """Return the requests a new request at one arrival position may depend on.

    ``ChatState`` refuses a created request whose dependency is unknown, has already finished, or
    did not arrive before it, so the walk draws dependencies only from the requests that satisfy
    all three. Intake drops the finished and unknown ones before creating a request, which is the
    same rule stated where the real system states it.

    Args:
        walk: Where the chat currently stands.
        origin_seq: The arrival position the new request will take from its origin message.

    Returns:
        The id of every live request that arrived strictly earlier.
    """
    candidate_ids: list[RequestId] = []

    for one_request in walk.requests:
        request_is_finished = one_request.walk.state in TERMINAL_WALK_STATES

        if request_is_finished:
            continue

        if one_request.seq >= origin_seq:
            continue

        candidate_ids.append(one_request.context.request_id)

    return candidate_ids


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


def chat_request_step_tokens(walk: WalkState) -> list[str]:
    """Return the request-level steps a chat walk allows for one of its requests.

    This is ``legal_step_tokens`` plus two steps that walk can never produce. ``WorkerFailed``
    carries no revision guard, so a report from a *tracked* worker that an amendment has left
    behind still drops that worker and decides a live RUNNING request's fate by its ``will_retry``
    flag. The single-request walk builds every tracked ``WorkerFailed`` at the current revision,
    so nothing downstream exercises that asymmetry. ``legal_step_tokens`` itself holds only the
    rules a single request's own walk needs.

    Args:
        walk: Where the request currently stands, including the workers it is tracking.

    Returns:
        Every request-level step the chat walk may take for that request next.
    """
    tokens = legal_step_tokens(walk)

    state_is_running = walk.state == RequestState.RUNNING

    revision_is_past_the_first = walk.revision > FIRST_WALK_REVISION

    worker_count = len(walk.active_workers)

    request_has_a_worker = worker_count > 0

    if state_is_running and revision_is_past_the_first and request_has_a_worker:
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

        tokens.append(FAIL_POST)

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

    message = make_chat_message(
        message_id=message_id,
        chat_id=walk.chat_id,
        sender=sender,
        text=text,
        reply_to=reply_to,
        received_at=step_time,
        seq=message_seq,
    )

    arguments = build_chat_step_base(walk.chat_id, index)

    event = make_message_received(**arguments, message=message)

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

    event = make_burst_collected(**arguments, user_id=user_id, message_ids=burst_ids)

    step = (event, walk)

    return step


def draw_chat_intake_decision(draw: st.DrawFn, walk: ChatWalk) -> IntakeDecision:
    """Draw one intake decision whose request references name requests of this chat only."""
    kind = draw(INTAKE_KINDS)

    kind_needs_a_question = kind in KINDS_REQUIRING_A_QUESTION

    if kind_needs_a_question:
        standalone_question = draw(REQUIRED_STANDALONE_QUESTIONS)
    else:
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

    decision = make_intake_decision(
        kind=kind,
        target_request_id=target_request_id,
        standalone_question=standalone_question,
        tickers=tickers,
        depends_on=depends_on,
        cost_class=cost_class,
        confidence=confidence,
    )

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

    event = make_intake_decided(
        **arguments,
        message_ids=decided_ids,
        decision=decision,
        source=source,
        model_call_id=model_call_id,
    )

    step = (event, walk)

    return step


def draw_chat_ignore_chatter(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw the bot staying quiet about one message the chat has really ingested."""
    known_ids = chat_message_ids(walk)

    id_choices = st.sampled_from(known_ids)

    message_id = draw(id_choices)

    arguments = build_chat_step_base(walk.chat_id, index)

    event = make_chatter_ignored(**arguments, message_id=message_id)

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

    candidate_ids = dependency_candidates(walk, origin.seq)

    candidate_count = len(candidate_ids)

    depends_on: frozenset[RequestId] = frozenset()

    if candidate_count > 0:
        candidate_choices = st.sampled_from(candidate_ids)

        dependency_sets = st.frozensets(candidate_choices, max_size=MAX_CHAT_DEPENDENCIES)

        depends_on = draw(dependency_sets)

    step = draw_chat_create_named_request(draw, walk, index, origin, depends_on)

    return step


def draw_chat_create_named_request(
    draw: st.DrawFn,
    walk: ChatWalk,
    index: int,
    origin: IngestedMessage,
    depends_on: frozenset[RequestId],
) -> tuple[Event, ChatWalk]:
    """Draw the creation of one request from a named origin message and a named dependency set.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.
        origin: The ingested message this request comes from, whose seq it takes.
        depends_on: The requests it waits for, which the caller has already narrowed to the live
            ones that arrived earlier.

    Returns:
        The RequestCreated event, beside the walk it leaves behind.
    """
    request_id = RequestId(f"r-{index}")

    worker_id = WorkerId(f"w-{index}")

    spec = draw(REQUEST_SPECS)

    replaces: RequestId | None = None

    known_ids = chat_request_ids(walk)

    known_count = len(known_ids)

    if known_count > 0:
        id_choices = st.sampled_from(known_ids)

        replacement_is_named = draw(FLAGS)

        if replacement_is_named:
            replaces = draw(id_choices)

    dependency_count = len(depends_on)

    initial_state = RequestState.QUEUED

    if dependency_count > 0:
        initial_state = RequestState.WAITING

    request = make_request(
        request_id=request_id,
        chat_id=walk.chat_id,
        requester=origin.sender,
        origin_message_id=origin.message_id,
        seq=origin.seq,
        revision=FIRST_WALK_REVISION,
        spec=spec,
        state=initial_state,
        depends_on=depends_on,
        replaces=replaces,
        posted_revision=None,
        active_workers=frozenset(),
    )

    arguments = build_chat_step_base(walk.chat_id, index)

    event = make_request_created(**arguments, request=request)

    context = HistoryContext(
        chat_id=walk.chat_id,
        request_id=request_id,
        requester=origin.sender,
        origin_message_id=origin.message_id,
        worker_id=worker_id,
    )

    request_walk = WalkState(
        state=initial_state,
        revision=FIRST_WALK_REVISION,
        posted_revision=None,
        active_workers=NO_WALK_WORKERS,
    )

    created_walk = RequestWalk(
        context=context, walk=request_walk, seq=origin.seq, depends_on=depends_on
    )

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
    """Draw a tracked worker's failure that names a revision an amendment has left behind.

    ``WorkerFailed`` carries no revision guard, so this report from a worker the request is still
    tracking, one or more revisions behind, still drops that worker and decides a live RUNNING
    request's fate by its ``will_retry`` flag when it was the last one. That is the asymmetry the
    single-request walk could not reach. The flag is a parameter rather than a draw, so each of
    the two tokens that reach this function lands in one state rather than two.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        context: The identifiers the request's events share.
        walk: Where the request currently stands, at a revision past the first, tracking at least
            one worker.
        index: Which step of the chat walk this is, counted from one.
        will_retry: Whether this failure is followed by another attempt.

    Returns:
        The WorkerFailed event, beside the walk state it leaves behind.
    """
    arguments = build_step_base(context, index)

    reporting_worker_id = draw_tracked_worker(draw, walk)

    highest_stale_revision = walk.revision - 1

    stale_revisions = st.integers(min_value=1, max_value=highest_stale_revision)

    stale_revision = draw(stale_revisions)

    stale_attempt = draw(ATTEMPT_NUMBERS)

    stale_reason = draw(FAILURE_REASONS)

    event = make_worker_failed(
        **arguments,
        request_id=context.request_id,
        revision=stale_revision,
        attempt=stale_attempt,
        worker_id=reporting_worker_id,
        reason=stale_reason,
        will_retry=will_retry,
    )

    next_walk = walk_after_one_worker_leaves(walk, reporting_worker_id, will_retry)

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

    next_held_result = held_result_after_step(chosen, token, event)

    advanced = replace(chosen, walk=next_request_walk, held_result=next_held_result)

    next_requests = list(walk.requests)

    next_requests[request_index] = advanced

    next_pending = walk.pending_post_keys

    if isinstance(event, PostIntended):
        next_pending = (*next_pending, event.post_key)

    requests_tuple = tuple(next_requests)

    next_walk = replace(walk, requests=requests_tuple, pending_post_keys=next_pending)

    step = (event, next_walk)

    return step


def held_result_after_step(chosen: RequestWalk, token: str, event: Event) -> ResultReady | None:
    """Return the answer one request is holding after one request-level step.

    Args:
        chosen: The request as the walk stood before the step.
        token: The step that was taken, as this module's tokens name it.
        event: The event the step produced.

    Returns:
        The result the request now holds, which is None when it holds none.
    """
    if token == RESULT_READY:
        accepted_result = cast(ResultReady, event)

        return accepted_result

    token_clears_the_result = token in RESULT_CLEARING_TOKENS

    if token_clears_the_result:
        return None

    kept_result = chosen.held_result

    return kept_result


def every_dependency_has_finished(walk: ChatWalk, chosen: RequestWalk) -> bool:
    """Report whether every request the chosen one waits on has reached a terminal state.

    Args:
        walk: The chat walk, which holds every request this chat has created.
        chosen: The request whose dependencies are in question.

    Returns:
        True when the chosen request has no unfinished dependency left.
    """
    for one_request in walk.requests:
        dependency_is_named = one_request.context.request_id in chosen.depends_on

        if not dependency_is_named:
            continue

        dependency_has_finished = one_request.walk.state in TERMINAL_WALK_STATES

        if not dependency_has_finished:
            return False

    return True


def tokens_without_a_blocked_unblock(
    walk: ChatWalk, chosen: RequestWalk, offered: list[str]
) -> list[str]:
    """Return the offered steps with ``unblock`` withheld while a dependency is still live.

    The fold refuses a ``RequestUnblocked`` whose dependencies have not all finished, which is the
    condition ``SPEC.md`` section 4 writes for the move. A request's own token list cannot apply it,
    because it sees one request; this is the layer that holds them all.

    Args:
        walk: The chat walk.
        chosen: The request the step is for.
        offered: The steps its own state allows.

    Returns:
        The steps that are legal for this request in this chat.
    """
    unblock_is_offered = UNBLOCK in offered

    if not unblock_is_offered:
        return offered

    dependencies_have_finished = every_dependency_has_finished(walk, chosen)

    if dependencies_have_finished:
        return offered

    allowed_tokens: list[str] = []

    for one_token in offered:
        if one_token != UNBLOCK:
            allowed_tokens.append(one_token)

    return allowed_tokens


def tokens_without_post_intentions(offered: list[str]) -> list[str]:
    """Return the offered steps with every step that builds a ``PostIntended`` withheld.

    This is not a legality rule and deliberately does not live in the rule table. Every step it
    removes is perfectly legal where it was offered; a caller asking for a history with no posts in
    it is choosing a *subset* of the legal walks, which is what the outbox harness needs: it wants
    to decide every post itself, from the same state the real outbox would see, and a post the
    generator put there would be a post nothing decided. Keeping it out of
    ``chat_request_step_tokens`` is what lets a test keep diffing that table against the rules
    ``ChatState`` enforces, in both directions, with no exception for this option.

    What is left is never empty. ``legal_step_tokens`` opens with the telemetry and untracked-report
    steps in every state, so withholding all three post steps still leaves at least five, and the
    weighted draw below it always has something to sample.

    Args:
        offered: The steps that are legal here, in the order the legality table gave them.

    Returns:
        The same steps in the same order, less the ones that would intend a post.
    """
    allowed_tokens: list[str] = []

    for one_token in offered:
        token_intends_a_post = one_token in POST_INTENDING_TOKENS

        if token_intends_a_post:
            continue

        allowed_tokens.append(one_token)

    return allowed_tokens


def draw_chat_advance_request(
    draw: st.DrawFn, walk: ChatWalk, index: int, include_posts: bool = True
) -> tuple[Event, ChatWalk]:
    """Draw one legal request-level step for one of the chat's requests.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.
        include_posts: Whether a step that intends a post may be drawn. False withholds the three,
            and draws nothing extra to decide it, so a run with it left at True takes exactly the
            same draws it always did.

    Returns:
        The event for that step, beside the walk it leaves behind.
    """
    request_count = len(walk.requests)

    highest_index = request_count - 1

    index_choices = st.integers(min_value=0, max_value=highest_index)

    request_index = draw(index_choices)

    chosen = walk.requests[request_index]

    offered_tokens = chat_request_step_tokens(chosen.walk)

    unblocked_tokens = tokens_without_a_blocked_unblock(walk, chosen, offered_tokens)

    available_tokens = unblocked_tokens

    if not include_posts:
        available_tokens = tokens_without_post_intentions(unblocked_tokens)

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

    event = make_post_confirmed(
        **arguments,
        post_key=post_key,
        platform_message_id=platform_message_id,
    )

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


def draw_chat_fail_post(draw: st.DrawFn, walk: ChatWalk, index: int) -> tuple[Event, ChatWalk]:
    """Draw the gateway refusing a pending post for good, so the outbox gives up on its key."""
    pending_keys = list(walk.pending_post_keys)

    key_choices = st.sampled_from(pending_keys)

    post_key = draw(key_choices)

    arguments = build_chat_step_base(walk.chat_id, index)

    event = make_post_failed(
        **arguments,
        post_key=post_key,
        reason="the platform refused that text",
    )

    kept_keys: list[PostKey] = []

    for one_key in walk.pending_post_keys:
        if one_key == post_key:
            continue

        kept_keys.append(one_key)

    kept_keys_tuple = tuple(kept_keys)

    next_walk = replace(walk, pending_post_keys=kept_keys_tuple)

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

    event = make_clarification_asked(
        **arguments,
        user_id=user_id,
        request_id=request_id,
        message_ids=asked_ids,
        question=question,
        about="question",
        model_call_id=None,
        expires_at=expires_at,
        candidates=(),
    )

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

    event = make_clarification_answered(
        **arguments,
        user_id=user_id,
        answer_message_id=answer_message_id,
        cancel_targets=(),
        chosen_by=None,
        model_call_id=None,
    )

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

    event = make_clarification_expired(**arguments, user_id=user_id)

    next_walk = closed_question_walk(walk, user_id)

    step = (event, next_walk)

    return step


def draw_chat_token_step(
    draw: st.DrawFn, walk: ChatWalk, index: int, token: str, include_posts: bool = True
) -> tuple[Event, ChatWalk]:
    """Draw one named chat-level step, and say where the chat lands afterwards.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.
        token: Which chat-level step to build, as the tokens above name them.
        include_posts: Whether an ``advance_request`` step may intend a post. It reaches only that
            one branch, because the other nine chat-level steps build no post. A caller that names
            ``confirm_post`` with it False is building a step its own token table would not have
            offered, and gets the confirmation it asked for.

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
        advance_step = draw_chat_advance_request(draw, walk, index, include_posts)

        return advance_step

    if token == CONFIRM_POST:
        confirm_step = draw_chat_confirm_post(draw, walk, index)

        return confirm_step

    if token == FAIL_POST:
        failed_step = draw_chat_fail_post(draw, walk, index)

        return failed_step

    if token == ASK_CLARIFICATION:
        ask_step = draw_chat_ask_clarification(draw, walk, index)

        return ask_step

    if token == ANSWER_CLARIFICATION:
        answer_step = draw_chat_answer_clarification(draw, walk, index)

        return answer_step

    expire_step = draw_chat_expire_clarification(draw, walk, index)

    return expire_step


def draw_chat_step(
    draw: st.DrawFn, walk: ChatWalk, index: int, include_posts: bool = True
) -> tuple[Event, ChatWalk]:
    """Draw one legal chat-level step, weighted towards the ones that make progress.

    The chat-level token table is used unfiltered even when posts are withheld, and that is not an
    oversight. ``confirm_post`` is the only chat-level step that touches a post, and the table
    offers it only while this chat has one pending; with the three post steps withheld nothing is
    ever intended, so nothing is ever pending, so the step is never on offer. Filtering it here
    would be a branch no walk could reach, which is worse than the sentence that says why.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        walk: Where the chat currently stands.
        index: Which step of the chat walk this is, counted from one.
        include_posts: Whether a step that intends a post may be drawn.

    Returns:
        The event for that step, beside the walk it leaves behind.
    """
    available_tokens = chat_level_step_tokens(walk)

    weighted_choices = weighted_tokens(available_tokens, CHAT_STEP_WEIGHTS)

    token_choices = st.sampled_from(weighted_choices)

    token = draw(token_choices)

    step = draw_chat_token_step(draw, walk, index, token, include_posts)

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
            active_workers=frozenset(one_request.walk.active_workers),
            held_result=one_request.held_result,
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
def draw_chat_history(draw: st.DrawFn, include_posts: bool = True) -> ChatHistory:
    """Draw one chat's legal history: a bounded walk over the chat-level rule table.

    ``include_posts`` is a parameter of the strategy rather than something drawn inside it, so a
    run that leaves it at True makes exactly the draws this walk has always made and the
    derandomized stream the gate runs is unchanged. The flag is checked in Python, never sampled.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.
        include_posts: Whether a step that intends a post may be drawn. False gives a legal history
            carrying no ``PostIntended`` and, as a consequence rather than as a second rule, no
            ``PostConfirmed`` either: a request can still be created, queued, run, amended,
            cancelled, failed and left holding an answer in READY, and nothing in it has decided to
            post anything. That is what the outbox harness walks, because it is the outbox's job to
            make every one of those decisions and a post the generator put there would be a post
            nothing decided. A request therefore never reaches POSTED in such a history, so the two
            steps that only POSTED allows — a later chunk and a rejected late amendment — do not
            appear either.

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

        one_event, walk = draw_chat_step(draw, walk, step_index, include_posts)

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = build_chat_history(walk, events)

    return history


CHAT_HISTORIES: SearchStrategy[ChatHistory] = draw_chat_history()

POSTLESS_CHAT_HISTORIES: SearchStrategy[ChatHistory] = draw_chat_history(include_posts=False)
"""The uniform chat walk with every post withheld, which is what the outbox harness drives.

It is a separate strategy object rather than a flag on the one above because a strategy is chosen
once per property and a history either has posts in it or does not. The forced spines
(``BUSY_CHAT_HISTORIES`` and the two below) deliberately have no postless form: each one exists to
*force* a particular posted shape, so withholding its posts would leave it forcing a spine it can
no longer walk.
"""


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


DEPENDENCY_CHAIN_PARENT_COUNT = 3

DEPENDENCY_CHAIN_MESSAGE_COUNT = 6


@st.composite
def draw_dependency_chain_history(draw: st.DrawFn) -> ChatHistory:
    """Draw a chat history in which a dependency is cleared by each of the three terminal states.

        A request waits on another until that other one *finishes*, and a request finishes in three
        different ways. The uniform walk reaches one of those three by luck and the other two
        hardly ever, so a dependency cleared by a cancel or by an exhausted retry was never folded.
        This spine builds three pairs: three parents, each driven to one of POSTED, CANCELLED and
        FAILED, and three children that each wait on one parent and are then released.

        The children are created from later messages than their parents, because a dependency must
        have arrived first, and the parents are still live when the children are created, because a
        dependency must not have finished yet. Those are the two rules ``ChatState`` enforces on a
        created request, and the shape of this spine is what they allow.

    The first child is then driven to READY and cancelled, and the second to a hedged pair and
        cancelled. Those are the two cells of the rule table the weighted walk measurably reaches
        least: a cancel needs to land on a request that has got as far as RUNNING or READY, and the
        walk spends most of its cancels on requests that are still queued. The first of the two also
        drops a held answer, which is how ``results`` loses an entry to a cancel rather than to a
        post, and the second cancels two live workers at once.

        Args:
            draw: Hypothesis' draw function, supplied by the composite decorator.

        Returns:
            The history, in which every dependency has been cleared by a terminal parent.
    """
    chat_text = draw(SIMPLE_IDS)

    chat_id = ChatId(chat_text)

    walk = empty_chat_walk(chat_id)

    collected_events: list[Event] = []

    step_index = 0

    for _ in range(DEPENDENCY_CHAIN_MESSAGE_COUNT):
        step_index = step_index + 1

        one_event, walk = draw_chat_ingest_message(draw, walk, step_index)

        collected_events.append(one_event)

    no_dependencies: frozenset[RequestId] = frozenset()

    for parent_number in range(DEPENDENCY_CHAIN_PARENT_COUNT):
        step_index = step_index + 1

        parent_origin = walk.messages[parent_number]

        one_event, walk = draw_chat_create_named_request(
            draw, walk, step_index, parent_origin, no_dependencies
        )

        collected_events.append(one_event)

    for child_number in range(DEPENDENCY_CHAIN_PARENT_COUNT):
        step_index = step_index + 1

        child_origin = walk.messages[DEPENDENCY_CHAIN_PARENT_COUNT + child_number]

        parent_id = walk.requests[child_number].context.request_id

        child_dependencies = frozenset([parent_id])

        one_event, walk = draw_chat_create_named_request(
            draw, walk, step_index, child_origin, child_dependencies
        )

        collected_events.append(one_event)

    step_index = step_index + 1

    one_event, walk = draw_chat_request_step(
        draw, walk, step_index, DEPENDENCY_CHAIN_PARENT_COUNT, AMEND_IN_PLACE
    )

    collected_events.append(one_event)

    for parent_number in range(DEPENDENCY_CHAIN_PARENT_COUNT):
        terminal_state = DEPENDENCY_CHAIN_TERMINAL_STATES[parent_number]

        parent_tokens = DEPENDENCY_CHAIN_PARENT_TOKENS[terminal_state]

        for one_token in parent_tokens:
            step_index = step_index + 1

            one_event, walk = draw_chat_request_step(
                draw, walk, step_index, parent_number, one_token
            )

            collected_events.append(one_event)

    for child_number in range(DEPENDENCY_CHAIN_PARENT_COUNT):
        step_index = step_index + 1

        child_index = DEPENDENCY_CHAIN_PARENT_COUNT + child_number

        one_event, walk = draw_chat_request_step(draw, walk, step_index, child_index, UNBLOCK)

        collected_events.append(one_event)

    first_child_index = DEPENDENCY_CHAIN_PARENT_COUNT

    for one_token in CANCELLED_ANSWER_TOKENS:
        step_index = step_index + 1

        one_event, walk = draw_chat_request_step(
            draw, walk, step_index, first_child_index, one_token
        )

        collected_events.append(one_event)

    second_child_index = DEPENDENCY_CHAIN_PARENT_COUNT + 1

    for one_token in CANCELLED_ATTEMPT_TOKENS:
        step_index = step_index + 1

        one_event, walk = draw_chat_request_step(
            draw, walk, step_index, second_child_index, one_token
        )

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = build_chat_history(walk, events)

    return history


DEPENDENCY_CHAIN_HISTORIES: SearchStrategy[ChatHistory] = draw_dependency_chain_history()


OUT_OF_ORDER_MESSAGE_COUNT = 4


@st.composite
def draw_out_of_order_history(draw: st.DrawFn) -> ChatHistory:
    """Draw a chat history whose requests are created in the reverse of their arrival order.

    Intake runs as a separate task per burst, so two decisions can come back in the other order
    and a request can be created carrying a lower ``seq`` than one already in the arrival order.
    ``ChatState`` answers that by sorting rather than appending. Part 1.5's walk could not create
    a request out of ``seq`` order at all, so across 9,148 observations the sort never reordered
    anything and deleting it left the suite green. This spine creates every request from the last
    message backwards, so every single creation but the first lands in front of what is already
    there and the sort decides the whole order.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        The history, whose creation order is the exact reverse of its arrival order.
    """
    chat_text = draw(SIMPLE_IDS)

    chat_id = ChatId(chat_text)

    walk = empty_chat_walk(chat_id)

    collected_events: list[Event] = []

    step_index = 0

    for _ in range(OUT_OF_ORDER_MESSAGE_COUNT):
        step_index = step_index + 1

        one_event, walk = draw_chat_ingest_message(draw, walk, step_index)

        collected_events.append(one_event)

    no_dependencies: frozenset[RequestId] = frozenset()

    highest_message_index = OUT_OF_ORDER_MESSAGE_COUNT - 1

    for backwards_offset in range(OUT_OF_ORDER_MESSAGE_COUNT):
        step_index = step_index + 1

        message_index = highest_message_index - backwards_offset

        chosen_origin = walk.messages[message_index]

        one_event, walk = draw_chat_create_named_request(
            draw, walk, step_index, chosen_origin, no_dependencies
        )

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


OUT_OF_ORDER_HISTORIES: SearchStrategy[ChatHistory] = draw_out_of_order_history()
