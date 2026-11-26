"""The only definition of which events may change a request, and what each one does to it.

Spec section 4 draws the request lifecycle as a table of legal moves, and this module is that
table. ``TRANSITIONS`` holds the eighteen moves that need a handler, mapping a ``(state, event
type)`` pair to the pure handler that applies it, so the pairs a handler exists for are data a
test can diff against the spec rather than control flow buried inside a function.

The table says which pairs are handled and no more than that, because ``Request.active_workers``
decides what some of those pairs do:

- RUNNING plus ``WorkerFailed`` leaves the request RUNNING while another worker is still live,
  and otherwise queues it when ``will_retry`` is set or fails it when it is not. RUNNING plus a
  ``ResultReady`` for an older revision splits the same way, minus the failure. One key, several
  destinations, chosen by how many workers are left rather than by the key.
- ``WorkerStarted`` is handled in two states for two different reasons: a first worker takes a
  QUEUED request, and a hedged worker joins a RUNNING one. Which of the two an event is allowed
  to be is a property of its ``hedge`` flag and of the workers already there, not of the key.
- ``PostIntended`` is handled in two states for one reason: a long answer posts as several events
  at one revision, so the first lands in READY and moves the request to POSTED, and the rest land
  in POSTED and must change nothing. Which of the two an event is allowed to be is a property of
  its ``chunk_index``, not of the key: a *first* chunk arriving in POSTED is the answer being
  posted twice, and is refused.

FAILED is reached by exactly one move: ``WorkerFailed`` with ``will_retry`` false and no other
worker left. No event fails a request on its own.

The clauses that cut across every row are answered before the lookup and deliberately have no
entry, so a pair being absent from ``TRANSITIONS`` does not mean the event is refused there.
Those clauses are ordered, and the order is observable because several of them overlap:

1. A chat-level event is not a move in this machine at all. Passing one is a caller mistake
   rather than a rejected move, so it raises ``ValueError`` where an illegal move raises
   ``IllegalTransition``.
2. An event naming a request other than the one it was handed is the same kind of caller
   mistake, so it raises ``ValueError`` too. It is answered this early because almost every
   clause below would otherwise absorb a mis-routed event quietly: a mis-routed worker report
   names a worker this request has never heard of, which clause 5 reads as a lost race.
3. Telemetry records what a worker did and never changes the request, so it is answered before
   the state is read at all, including on a request that has already finished.
4. A ``PostIntended`` for any part but the full answer is the outbox talking to the chat rather
   than about this request, so it changes nothing.
5. A ``ResultReady``, ``WorkerFailed`` or ``WorkerSteered`` from a worker that is not in
   ``active_workers`` is a worker that lost its race: cancelled, superseded or simply late. It
   changes nothing in any state, terminal included. Worker identity is what tells a lost race
   from a live report now, which is why part 1.4's two separate rules for a late report on a
   terminal request and for a stale result on a live one are both gone from this module: every
   move out of RUNNING clears the workers it leaves behind, so a report from a worker that is
   no longer there is exactly the race those rules were inferring from the revision.
6. A ``ResultReady`` naming a revision past the current one is not a race: the worker and the
   actor disagree about which revision is current, which is a bug, so it raises. Clause 5 wins
   where the two overlap, as the matching pair of clauses did in part 1.4.

``active_workers`` is non-empty only while a request is RUNNING, because every handler that
leaves RUNNING either clears the set or empties it one worker at a time. ``Request`` does not
enforce that, so a request built by hand may carry any set at all, and the two ``WorkerStarted``
handlers refuse such a request rather than assume it cannot exist.
"""

from collections.abc import Callable, Mapping

from chatagent.domain.errors import IllegalTransition
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    AmendRejected,
    Event,
    FastTakeReady,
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
from chatagent.domain.fields import evolve
from chatagent.domain.ids import FIRST_REVISION, RequestId, WorkerId, next_revision
from chatagent.domain.requests import Request, RequestState

__all__ = [
    "CHAT_EVENTS",
    "REQUEST_EVENTS",
    "TELEMETRY_EVENTS",
    "TRANSITIONS",
    "TransitionHandler",
    "create",
    "transition",
]

CHAT_EVENTS: frozenset[str] = frozenset(
    [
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
)

REQUEST_EVENTS: frozenset[str] = frozenset(
    [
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
    ]
)

TELEMETRY_EVENTS: frozenset[str] = frozenset(
    [
        "ToolCalled",
        "ResultDiscarded",
        "FastTakeReady",
    ]
)
"""Events that name a request and change nothing about its state.

A fast take is one of them. It is not an attempt, it holds no slot, and a request with one is
still RUNNING its real worker, so there is no transition for it to make. What it changes is what
the chat can be told meanwhile, which is the policy's business rather than the state machine's.
"""

_NO_WORKERS: frozenset[WorkerId] = frozenset()

type TransitionHandler = Callable[[Request, Event], Request]


def _addressed_request_id(event: Event) -> RequestId | None:
    """Return the request an event names, or None when it names no request at all.

    ``RequestCreated`` carries a whole request rather than a request id, and it is deliberately
    read as naming none: part 1.4 answers it with ``IllegalTransition`` wherever it arrives,
    because no row of the table creates a request that already exists, and reading its id here
    would answer one of its two cases with ``ValueError`` instead.

    Args:
        event: The event to read, which may be any member of the union.

    Returns:
        The request id the event carries, or None for an event that carries none, which is
        ``RequestCreated``, every chat-level event, and a ``PostIntended`` that posts something
        not tied to one request.
    """
    if isinstance(
        event,
        RequestAmended
        | AmendRejected
        | RequestCancelled
        | RequestUnblocked
        | RequestRequeued
        | WorkerStarted
        | WorkerSteered
        | WorkerFailed
        | ToolCalled
        | ResultReady
        | FastTakeReady
        | ResultDiscarded
        | PostIntended,
    ):
        named_request_id = event.request_id

        return named_request_id

    return None


def _reporting_worker_id(event: Event) -> WorkerId | None:
    """Return the worker an event reports for, or None when it is not a worker's report.

    The three reports are the ones a worker sends about work it is doing: a result, a failure
    and an acknowledged steer. ``WorkerStarted`` names a worker too but is not one of them,
    because the worker it names is by definition not live yet.

    Args:
        event: The event to read, which may be any member of the union.

    Returns:
        The worker id a ``ResultReady``, ``WorkerFailed`` or ``WorkerSteered`` carries, or None
        for any other event.
    """
    if isinstance(event, ResultReady | WorkerFailed | WorkerSteered):
        reporting_worker_id = event.worker_id

        return reporting_worker_id

    return None


def _without_worker(workers: frozenset[WorkerId], worker_id: WorkerId) -> frozenset[WorkerId]:
    """Return the workers a request has left once one of them has stopped.

    Args:
        workers: The workers live on the request before this one stopped.
        worker_id: The worker that has stopped working on the request.

    Returns:
        A new frozenset holding every other worker, which is empty when that was the last one.
    """
    kept_workers: list[WorkerId] = []

    for one_worker in workers:
        if one_worker != worker_id:
            kept_workers.append(one_worker)

    remaining_workers = frozenset(kept_workers)

    return remaining_workers


def _amended_request(
    request: Request,
    amendment: RequestAmended,
    new_state: RequestState,
    active_workers: frozenset[WorkerId],
) -> Request:
    """Return the request carrying an amendment's spec and revision, in the state given.

    Args:
        request: The request as it stands before the amendment.
        amendment: The amendment to apply, whose revision must be the one after the current one.
        new_state: The state the amendment leaves the request in.
        active_workers: The workers the request is left with, which is the ones it already had
            when a worker is steered and none when its work is thrown away.

    Returns:
        The request at the amendment's revision and spec.

    Raises:
        IllegalTransition: If the amendment's revision is not the one after the current one.
    """
    expected_revision = next_revision(request.revision)

    if amendment.new_revision != expected_revision:
        revision_reason = (
            f"an amendment must name revision {expected_revision}, got {amendment.new_revision}"
        )

        raise IllegalTransition(request.state, amendment.type, revision_reason)

    amended = evolve(
        request,
        spec=amendment.new_spec,
        revision=amendment.new_revision,
        state=new_state,
        active_workers=active_workers,
    )

    return amended


def _unblock(request: Request, event: Event) -> Request:
    """Queue a waiting request.

    This rule does not check that the request's dependencies have finished, because one request is
    all it can see. ``ChatState`` holds every request and refuses a ``RequestUnblocked`` whose
    dependencies are still live, so the condition ``SPEC.md`` section 4 writes for this move is
    enforced there rather than here.

    Args:
        request: The waiting request, which has no worker on it to disturb.
        event: The RequestUnblocked event, which carries nothing else this rule needs.

    Returns:
        The request in QUEUED.
    """
    queued_request = evolve(request, state=RequestState.QUEUED)

    return queued_request


def _start_worker(request: Request, event: Event) -> Request:
    """Run a queued request, recording the one worker that now owns it.

    Args:
        request: The queued request, which must have no worker on it yet.
        event: The WorkerStarted event, whose revision must be the current one and which must
            not be a hedge, because there is nothing here for a hedge to race.

    Returns:
        The request in RUNNING, carrying the worker that started.

    Raises:
        IllegalTransition: If the worker started on a revision other than the current one, or
            the event hedges a request that has no worker running.
    """
    if not isinstance(event, WorkerStarted) or event.revision != request.revision:
        stale_reason = f"a worker may only start revision {request.revision}"

        raise IllegalTransition(request.state, event.type, stale_reason)

    if event.hedge or len(request.active_workers) > 0:
        hedge_reason = "a hedge may only join a request that already has a worker running"

        raise IllegalTransition(request.state, event.type, hedge_reason)

    started_workers = frozenset([event.worker_id])

    running_request = evolve(
        request,
        state=RequestState.RUNNING,
        active_workers=started_workers,
    )

    return running_request


def _start_hedge_worker(request: Request, event: Event) -> Request:
    """Add a second worker to a running request, so a hedged pair races for one answer.

    Args:
        request: The running request, which must already have a worker on it.
        event: The WorkerStarted event, whose revision must be the current one and which must
            say that it hedges, because an unhedged second start would mean the scheduler had
            forgotten the worker already there rather than asked for a race.

    Returns:
        The request still in RUNNING, carrying the worker that joined as well as the ones
        already there.

    Raises:
        IllegalTransition: If the worker started on a revision other than the current one, or
            the event does not hedge, or there is no worker for it to join.
    """
    if not isinstance(event, WorkerStarted) or event.revision != request.revision:
        stale_reason = f"a worker may only start revision {request.revision}"

        raise IllegalTransition(request.state, event.type, stale_reason)

    if not event.hedge or len(request.active_workers) == 0:
        hedge_reason = "only a hedge may join a request that is already running"

        raise IllegalTransition(request.state, event.type, hedge_reason)

    joining_worker = frozenset([event.worker_id])

    joined_workers = request.active_workers | joining_worker

    hedged_request = evolve(request, active_workers=joined_workers)

    return hedged_request


def _steer_worker(request: Request, event: Event) -> Request:
    """Keep a running request running when an amendment reaches one of its workers.

    Args:
        request: The running request.
        event: The WorkerSteered event, from a worker the dispatch has already checked is live,
            and whose revision must be the current one.

    Returns:
        The request unchanged, still in RUNNING.

    Raises:
        IllegalTransition: If the worker was steered on a revision other than the current one.
    """
    if not isinstance(event, WorkerSteered) or event.revision != request.revision:
        stale_reason = f"a worker may only be steered on revision {request.revision}"

        raise IllegalTransition(request.state, event.type, stale_reason)

    return request


def _accept_result(request: Request, event: Event) -> Request:
    """Take a live worker's answer, or release the worker when its answer is out of date.

    A result for the current revision is the answer, so the request becomes READY and its
    workers are cleared: the actor cancels whatever hedge sibling is still running. A result
    for an older revision answers a question that has since been amended, so it releases only
    the worker that sent it. The request keeps running while another worker is still on it and
    goes back in the queue when that was the last one.

    Args:
        request: The running request.
        event: The ResultReady event, from a worker the dispatch has already checked is live,
            at a revision the dispatch has already checked is not a future one.

    Returns:
        The request in READY for a current result, and in RUNNING or QUEUED for an older one.
    """
    if isinstance(event, ResultReady) and event.revision < request.revision:
        remaining_workers = _without_worker(request.active_workers, event.worker_id)

        if len(remaining_workers) > 0:
            running_request = evolve(request, active_workers=remaining_workers)

            return running_request

        queued_request = evolve(
            request,
            state=RequestState.QUEUED,
            active_workers=_NO_WORKERS,
        )

        return queued_request

    ready_request = evolve(
        request,
        state=RequestState.READY,
        active_workers=_NO_WORKERS,
    )

    return ready_request


def _release_failed_worker(request: Request, event: Event) -> Request:
    """Release a worker that gave up, and decide what is left of the request without it.

    The worker is live, because the dispatch has already answered a report from one that is
    not, so the request has exactly one fewer worker after this event and the count is read off
    the request rather than off the set this event leaves behind. While another worker is still
    running, the request is still running and ``will_retry`` decides nothing, because that
    worker may still answer. When the last worker goes, ``will_retry`` chooses between another
    attempt and giving up, and giving up is the only route to FAILED.

    Args:
        request: The running request.
        event: The WorkerFailed event, which says whether a retry follows.

    Returns:
        The request in RUNNING while another worker is left, and otherwise in QUEUED when a
        retry follows or FAILED when none does.
    """
    if isinstance(event, WorkerFailed) and len(request.active_workers) > 1:
        remaining_workers = _without_worker(request.active_workers, event.worker_id)

        running_request = evolve(request, active_workers=remaining_workers)

        return running_request

    if isinstance(event, WorkerFailed) and event.will_retry:
        queued_request = evolve(
            request,
            state=RequestState.QUEUED,
            active_workers=_NO_WORKERS,
        )

        return queued_request

    failed_request = evolve(
        request,
        state=RequestState.FAILED,
        active_workers=_NO_WORKERS,
    )

    return failed_request


def _requeue(request: Request, event: Event) -> Request:
    """Put a running request back in the queue, because no worker will ever report on it.

    Args:
        request: The running request.
        event: The RequestRequeued event, which carries only the reason this happened.

    Returns:
        The request in QUEUED, with the workers it had cleared, because the process that owned
        them is gone.
    """
    queued_request = evolve(
        request,
        state=RequestState.QUEUED,
        active_workers=_NO_WORKERS,
    )

    return queued_request


def _cancel(request: Request, event: Event) -> Request:
    """End a request that has not been posted, because a cancel or a replacement arrived.

    Args:
        request: The request in any state that has not finished.
        event: The RequestCancelled event, which carries nothing else this rule needs.

    Returns:
        The request in CANCELLED, with its workers cleared, since the actor cancels their tasks.
    """
    cancelled_request = evolve(
        request,
        state=RequestState.CANCELLED,
        active_workers=_NO_WORKERS,
    )

    return cancelled_request


def _amend_in_place(request: Request, event: Event) -> Request:
    """Replace the spec of a request that has not started, leaving it in the same state.

    Args:
        request: The waiting or queued request.
        event: The RequestAmended event, whose mode must be ``in_place``.

    Returns:
        The request in the state it was already in, at the new spec and revision, with whatever
        workers it had, which for a request that has not started is none.

    Raises:
        IllegalTransition: If the amendment's mode is not ``in_place``, or its revision is not
            the one after the current one.
    """
    if not isinstance(event, RequestAmended) or event.mode != "in_place":
        mode_reason = "only an in_place amendment is legal before a worker starts"

        raise IllegalTransition(request.state, event.type, mode_reason)

    amended_request = _amended_request(request, event, request.state, request.active_workers)

    return amended_request


def _amend_running(request: Request, event: Event) -> Request:
    """Steer the running workers, or throw their work away and run the request again.

    A steer reaches the workers already on the request, so they keep it: a ``WorkerSteered``
    from one of them is the acknowledgement. A restart throws their work away, so the request
    is queued with no worker on it and the actor cancels their tasks.

    Args:
        request: The running request.
        event: The RequestAmended event, whose mode must be ``steer`` or ``restart``.

    Returns:
        The request in RUNNING with its workers kept when they are steered, and in QUEUED with
        its workers cleared when it is restarted, at the new spec and revision either way.

    Raises:
        IllegalTransition: If the amendment's mode is ``in_place``, or its revision is not the
            one after the current one.
    """
    if not isinstance(event, RequestAmended) or event.mode == "in_place":
        mode_reason = "a running request takes a steer or a restart, not an in_place amendment"

        raise IllegalTransition(request.state, event.type, mode_reason)

    mode_is_restart = event.mode == "restart"

    if mode_is_restart:
        restarted_request = _amended_request(request, event, RequestState.QUEUED, _NO_WORKERS)

        return restarted_request

    steered_request = _amended_request(
        request,
        event,
        RequestState.RUNNING,
        request.active_workers,
    )

    return steered_request


def _amend_ready(request: Request, event: Event) -> Request:
    """Throw away an answer that is waiting to be posted and run the request again.

    Args:
        request: The request whose answer is ready.
        event: The RequestAmended event, whose mode must be ``restart``.

    Returns:
        The request in QUEUED, at the new spec and revision, with no worker on it.

    Raises:
        IllegalTransition: If the amendment's mode is not ``restart``, or its revision is not
            the one after the current one.
    """
    if not isinstance(event, RequestAmended) or event.mode != "restart":
        mode_reason = "an amendment to a ready answer must restart the request"

        raise IllegalTransition(request.state, event.type, mode_reason)

    restarted_request = _amended_request(request, event, RequestState.QUEUED, _NO_WORKERS)

    return restarted_request


def _keep_posted(request: Request, event: Event) -> Request:
    """Leave a posted request posted, because its amendment became a follow-up request instead.

    Args:
        request: The posted request.
        event: The AmendRejected event, which carries nothing else this rule needs.

    Returns:
        The request unchanged, still in POSTED.
    """
    return request


def _post_full_answer(request: Request, event: Event) -> Request:
    """Post a ready answer, recording the revision the chat was told about.

    Args:
        request: The request whose answer is ready.
        event: The PostIntended event, whose part ``transition`` has already checked is ``full``
            and whose revision must be the current one.

    Posting clears ``active_workers`` as every other move into a terminal state does. A request
    reached through the rules holds no worker by the time it is READY, because the result that
    carried it there released the last one, so this clears nothing on a legal history. It is
    written anyway so that "a terminal request tracks no worker" holds of every request rather
    than only of the reachable ones.

    Returns:
        The request in POSTED, carrying the revision it was posted at and tracking no worker.

    Raises:
        IllegalTransition: If the post names a revision other than the current one.
    """
    if not isinstance(event, PostIntended) or event.revision != request.revision:
        stale_reason = f"only revision {request.revision} may be posted"

        raise IllegalTransition(request.state, event.type, stale_reason)

    posted_request = evolve(
        request,
        state=RequestState.POSTED,
        posted_revision=request.revision,
        active_workers=_NO_WORKERS,
    )

    return posted_request


def _keep_posted_for_a_later_chunk(request: Request, event: Event) -> Request:
    """Let a long answer's second and later chunks post without moving the request again.

    A chunked answer is several ``PostIntended`` events sharing a request and a revision, so only
    the first of them finds the request in READY. The rest arrive in POSTED, and POSTED is
    terminal: without a rule they would be refused, and a long answer could only ever post its
    first chunk.

    What this must not do is wave through a *duplicate*. The first chunk's index is what separates
    the two cases: an event at ``FIRST_CHUNK_INDEX`` in POSTED is the whole answer being posted a
    second time, which the post key already refuses once the key is pending or confirmed, but which
    this machine should refuse on its own rather than rely on a check in another module.

    Args:
        request: The request whose answer has already begun posting.
        event: The PostIntended event, whose part ``transition`` has already checked is ``full``.

    Returns:
        The request unchanged, still POSTED at the revision it was posted at.

    Raises:
        IllegalTransition: If the post names a revision other than the one already posted, or is
            a first chunk, which in POSTED means the answer is being posted twice.
    """
    if not isinstance(event, PostIntended) or event.revision != request.revision:
        stale_reason = f"only revision {request.revision} may be posted"

        raise IllegalTransition(request.state, event.type, stale_reason)

    is_a_first_chunk = event.chunk_index == FIRST_CHUNK_INDEX

    if is_a_first_chunk:
        duplicate_reason = "this request's answer has already been posted"

        raise IllegalTransition(request.state, event.type, duplicate_reason)

    return request


TRANSITIONS: Mapping[tuple[RequestState, str], TransitionHandler] = {
    (RequestState.WAITING, "RequestUnblocked"): _unblock,
    (RequestState.WAITING, "RequestAmended"): _amend_in_place,
    (RequestState.WAITING, "RequestCancelled"): _cancel,
    (RequestState.QUEUED, "WorkerStarted"): _start_worker,
    (RequestState.QUEUED, "RequestAmended"): _amend_in_place,
    (RequestState.QUEUED, "RequestCancelled"): _cancel,
    (RequestState.RUNNING, "WorkerStarted"): _start_hedge_worker,
    (RequestState.RUNNING, "WorkerSteered"): _steer_worker,
    (RequestState.RUNNING, "ResultReady"): _accept_result,
    (RequestState.RUNNING, "WorkerFailed"): _release_failed_worker,
    (RequestState.RUNNING, "RequestRequeued"): _requeue,
    (RequestState.RUNNING, "RequestAmended"): _amend_running,
    (RequestState.RUNNING, "RequestCancelled"): _cancel,
    (RequestState.READY, "RequestAmended"): _amend_ready,
    (RequestState.READY, "RequestCancelled"): _cancel,
    (RequestState.READY, "PostIntended"): _post_full_answer,
    (RequestState.POSTED, "AmendRejected"): _keep_posted,
    (RequestState.POSTED, "PostIntended"): _keep_posted_for_a_later_chunk,
}


def create(event: RequestCreated) -> Request:
    """Return the request a creation event carries, once it is a consistent new request.

    Args:
        event: The RequestCreated event, whose request must be at its first revision, in the
            state its dependencies imply, and with no worker on it yet.

    Returns:
        The request the event carries, unchanged.

    Raises:
        IllegalTransition: If the request's state does not follow from its dependencies, its
            revision is not the first revision, or it already names a live worker.
    """
    created_request = event.request

    dependency_count = len(created_request.depends_on)

    has_dependencies = dependency_count > 0

    expected_state = RequestState.QUEUED

    if has_dependencies:
        expected_state = RequestState.WAITING

    if created_request.state != expected_state:
        state_reason = (
            f"a created request with {dependency_count} dependencies must be {expected_state}"
        )

        raise IllegalTransition(created_request.state, event.type, state_reason)

    if created_request.revision != FIRST_REVISION:
        revision_reason = (
            f"a created request must be at revision {FIRST_REVISION}, "
            f"got {created_request.revision}"
        )

        raise IllegalTransition(created_request.state, event.type, revision_reason)

    if len(created_request.active_workers) > 0:
        workers_reason = "a created request must have no worker running yet"

        raise IllegalTransition(created_request.state, event.type, workers_reason)

    return created_request


def transition(request: Request, event: Event) -> Request:
    """Apply one event to one request and return the request the event leaves behind.

    Args:
        request: The request as it stands before the event.
        event: The event to apply, which must address this request rather than the chat or
            another request.

    Returns:
        The request the event produces, or the request unchanged when the event records
        something that does not change it.

    Raises:
        ValueError: If the event is a chat-level event, which this machine never applies to a
            request, or if it names another request than the one it was handed.
        IllegalTransition: If no rule allows the event in the request's current state.
    """
    event_type = event.type

    event_is_chat_level = event_type in CHAT_EVENTS

    if event_is_chat_level:
        chat_level_message = (
            f"{event_type} is a chat-level event, so it never applies to one request"
        )

        raise ValueError(chat_level_message)

    addressed_request_id = _addressed_request_id(event)

    if addressed_request_id is not None and addressed_request_id != request.request_id:
        mis_route_message = (
            f"{event_type} names request {addressed_request_id}, so it never applies to "
            f"request {request.request_id}"
        )

        raise ValueError(mis_route_message)

    event_is_telemetry = event_type in TELEMETRY_EVENTS

    if event_is_telemetry:
        return request

    if isinstance(event, PostIntended):
        part_is_full = event.part == "full"

        if not part_is_full:
            return request

    reporting_worker_id = _reporting_worker_id(event)

    if reporting_worker_id is not None and reporting_worker_id not in request.active_workers:
        return request

    if isinstance(event, ResultReady) and event.revision > request.revision:
        future_reason = (
            f"a result named revision {event.revision} while revision {request.revision} is current"
        )

        raise IllegalTransition(request.state, event_type, future_reason)

    handler_key = (request.state, event_type)

    handler = TRANSITIONS.get(handler_key)

    if handler is None:
        missing_reason = "no rule in the transition table allows this event in this state"

        raise IllegalTransition(request.state, event_type, missing_reason)

    next_request = handler(request, event)

    return next_request
