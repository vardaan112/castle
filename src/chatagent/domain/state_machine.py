"""The only definition of which events may change a request, and what each one does to it.

Spec section 4 draws the request lifecycle as a table of legal moves, and this module is that
table. ``TRANSITIONS`` holds the sixteen rows of that table, the moves that need a handler, mapping
a ``(state, event type)`` pair to the pure handler that applies it, so those rows are data a test
can diff against the spec rather than control flow buried inside a function. The clauses that cut
across every row are answered before the lookup and deliberately have no entry, so a pair being
absent from ``TRANSITIONS`` does not mean the event is refused there.

Those cross-cutting clauses are ordered, and the order is observable because several of them
overlap. Telemetry records what a worker did and never changes the request, so it is answered
before the state is even read, including on a request that has already finished. A worker that
lost a race reports late against a request that is already posted, cancelled or failed; that is
the race working as designed rather than a bug to log, so a late ``ResultReady``, ``WorkerFailed``
or ``WorkerSteered`` on a terminal request is accepted and changes nothing. A result for an older
revision is the same race on a live request, and the actor answers it with ``ResultDiscarded``. A
result for a revision past the current one is neither: the worker and the actor disagree about
which revision is current, which is a bug rather than a race, so it raises.

A chat-level event is not a move in this machine at all. Passing one is a caller mistake rather
than a rejected move, so it raises ``ValueError`` where an illegal move raises
``IllegalTransition``.
"""

from collections.abc import Callable, Mapping

from chatagent.domain.errors import IllegalTransition
from chatagent.domain.events import (
    Event,
    PostIntended,
    RequestAmended,
    RequestCreated,
    ResultReady,
    WorkerFailed,
    WorkerStarted,
    WorkerSteered,
)
from chatagent.domain.fields import evolve
from chatagent.domain.ids import FIRST_REVISION, next_revision
from chatagent.domain.requests import Request, RequestState, is_terminal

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
        "RequestFailed",
        "WorkerStarted",
        "WorkerSteered",
        "WorkerFailed",
        "ToolCalled",
        "ResultReady",
        "ResultDiscarded",
        "PostIntended",
    ]
)

TELEMETRY_EVENTS: frozenset[str] = frozenset(
    [
        "ToolCalled",
        "ResultDiscarded",
    ]
)

_LATE_WORKER_EVENTS: frozenset[str] = frozenset(
    [
        "ResultReady",
        "WorkerFailed",
        "WorkerSteered",
    ]
)

type TransitionHandler = Callable[[Request, Event], Request]


def _amended_request(
    request: Request,
    amendment: RequestAmended,
    new_state: RequestState,
) -> Request:
    """Return the request carrying an amendment's spec and revision, in the state given.

    Args:
        request: The request as it stands before the amendment.
        amendment: The amendment to apply, whose revision must be the one after the current one.
        new_state: The state the amendment leaves the request in.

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
    )

    return amended


def _unblock(request: Request, event: Event) -> Request:
    """Queue a waiting request whose dependencies have all finished.

    Args:
        request: The waiting request.
        event: The RequestUnblocked event, which carries nothing else this rule needs.

    Returns:
        The request in QUEUED.
    """
    queued_request = evolve(request, state=RequestState.QUEUED)

    return queued_request


def _start_worker(request: Request, event: Event) -> Request:
    """Run a queued request, once the worker names the revision that is current.

    Args:
        request: The queued request.
        event: The WorkerStarted event, whose revision must be the current one.

    Returns:
        The request in RUNNING.

    Raises:
        IllegalTransition: If the worker started on a revision other than the current one.
    """
    if not isinstance(event, WorkerStarted) or event.revision != request.revision:
        stale_reason = f"a worker may only start revision {request.revision}"

        raise IllegalTransition(request.state, event.type, stale_reason)

    running_request = evolve(request, state=RequestState.RUNNING)

    return running_request


def _steer_worker(request: Request, event: Event) -> Request:
    """Keep a running request running when an amendment reaches its worker.

    Args:
        request: The running request.
        event: The WorkerSteered event, whose revision must be the current one.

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
    """Hold a running request's answer, ready for the outbox to release.

    Args:
        request: The running request.
        event: The ResultReady event, whose revision ``transition`` has already checked is current.

    Returns:
        The request in READY.
    """
    ready_request = evolve(request, state=RequestState.READY)

    return ready_request


def _retry_or_keep_running(request: Request, event: Event) -> Request:
    """Queue a retry for a failed attempt, or wait for the RequestFailed that follows.

    Args:
        request: The running request.
        event: The WorkerFailed event, which says whether a retry follows.

    Returns:
        The request in QUEUED when a retry follows, and unchanged in RUNNING when none does.
    """
    if not isinstance(event, WorkerFailed) or not event.will_retry:
        return request

    queued_request = evolve(request, state=RequestState.QUEUED)

    return queued_request


def _fail_request(request: Request, event: Event) -> Request:
    """End a running request without an answer, because its retries ran out.

    Args:
        request: The running request.
        event: The RequestFailed event, which carries nothing else this rule needs.

    Returns:
        The request in FAILED.
    """
    failed_request = evolve(request, state=RequestState.FAILED)

    return failed_request


def _cancel(request: Request, event: Event) -> Request:
    """End a request that has not been posted, because a cancel or a replacement arrived.

    Args:
        request: The request in any state that has not finished.
        event: The RequestCancelled event, which carries nothing else this rule needs.

    Returns:
        The request in CANCELLED.
    """
    cancelled_request = evolve(request, state=RequestState.CANCELLED)

    return cancelled_request


def _amend_in_place(request: Request, event: Event) -> Request:
    """Replace the spec of a request that has not started, leaving it in the same state.

    Args:
        request: The waiting or queued request.
        event: The RequestAmended event, whose mode must be ``in_place``.

    Returns:
        The request in the state it was already in, at the new spec and revision.

    Raises:
        IllegalTransition: If the amendment's mode is not ``in_place``, or its revision is not the
            one after the current one.
    """
    if not isinstance(event, RequestAmended) or event.mode != "in_place":
        mode_reason = "only an in_place amendment is legal before a worker starts"

        raise IllegalTransition(request.state, event.type, mode_reason)

    amended_request = _amended_request(request, event, request.state)

    return amended_request


def _amend_running(request: Request, event: Event) -> Request:
    """Steer a running worker, or throw its work away and run the request again.

    Args:
        request: The running request.
        event: The RequestAmended event, whose mode must be ``steer`` or ``restart``.

    Returns:
        The request in RUNNING when the worker is steered, and in QUEUED when it is restarted,
        at the new spec and revision either way.

    Raises:
        IllegalTransition: If the amendment's mode is ``in_place``, or its revision is not the one
            after the current one.
    """
    if not isinstance(event, RequestAmended) or event.mode == "in_place":
        mode_reason = "a running request takes a steer or a restart, not an in_place amendment"

        raise IllegalTransition(request.state, event.type, mode_reason)

    mode_is_restart = event.mode == "restart"

    if mode_is_restart:
        restarted_request = _amended_request(request, event, RequestState.QUEUED)

        return restarted_request

    steered_request = _amended_request(request, event, RequestState.RUNNING)

    return steered_request


def _amend_ready(request: Request, event: Event) -> Request:
    """Throw away an answer that is waiting to be posted and run the request again.

    Args:
        request: The request whose answer is ready.
        event: The RequestAmended event, whose mode must be ``restart``.

    Returns:
        The request in QUEUED, at the new spec and revision.

    Raises:
        IllegalTransition: If the amendment's mode is not ``restart``, or its revision is not the
            one after the current one.
    """
    if not isinstance(event, RequestAmended) or event.mode != "restart":
        mode_reason = "an amendment to a ready answer must restart the request"

        raise IllegalTransition(request.state, event.type, mode_reason)

    restarted_request = _amended_request(request, event, RequestState.QUEUED)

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

    Returns:
        The request in POSTED, carrying the revision it was posted at.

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
    )

    return posted_request


TRANSITIONS: Mapping[tuple[RequestState, str], TransitionHandler] = {
    (RequestState.WAITING, "RequestUnblocked"): _unblock,
    (RequestState.WAITING, "RequestAmended"): _amend_in_place,
    (RequestState.WAITING, "RequestCancelled"): _cancel,
    (RequestState.QUEUED, "WorkerStarted"): _start_worker,
    (RequestState.QUEUED, "RequestAmended"): _amend_in_place,
    (RequestState.QUEUED, "RequestCancelled"): _cancel,
    (RequestState.RUNNING, "WorkerSteered"): _steer_worker,
    (RequestState.RUNNING, "ResultReady"): _accept_result,
    (RequestState.RUNNING, "WorkerFailed"): _retry_or_keep_running,
    (RequestState.RUNNING, "RequestFailed"): _fail_request,
    (RequestState.RUNNING, "RequestAmended"): _amend_running,
    (RequestState.RUNNING, "RequestCancelled"): _cancel,
    (RequestState.READY, "RequestAmended"): _amend_ready,
    (RequestState.READY, "RequestCancelled"): _cancel,
    (RequestState.READY, "PostIntended"): _post_full_answer,
    (RequestState.POSTED, "AmendRejected"): _keep_posted,
}


def create(event: RequestCreated) -> Request:
    """Return the request a creation event carries, once it is a consistent new request.

    Args:
        event: The RequestCreated event, whose request must be at its first revision and in the
            state its dependencies imply.

    Returns:
        The request the event carries, unchanged.

    Raises:
        IllegalTransition: If the request's state does not follow from its dependencies, or its
            revision is not the first revision.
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

    return created_request


def transition(request: Request, event: Event) -> Request:
    """Apply one event to one request and return the request the event leaves behind.

    Args:
        request: The request as it stands before the event.
        event: The event to apply, which must address a request rather than the chat.

    Returns:
        The request the event produces, or the request unchanged when the event records something
        that does not change it.

    Raises:
        ValueError: If the event is a chat-level event, which this machine never applies to a
            request.
        IllegalTransition: If no rule allows the event in the request's current state.
    """
    event_type = event.type

    event_is_chat_level = event_type in CHAT_EVENTS

    if event_is_chat_level:
        chat_level_message = (
            f"{event_type} is a chat-level event, so it never applies to one request"
        )

        raise ValueError(chat_level_message)

    event_is_telemetry = event_type in TELEMETRY_EVENTS

    if event_is_telemetry:
        return request

    if isinstance(event, PostIntended):
        part_is_full = event.part == "full"

        if not part_is_full:
            return request

    state_is_terminal = is_terminal(request.state)

    if state_is_terminal:
        event_is_late_worker_report = event_type in _LATE_WORKER_EVENTS

        if event_is_late_worker_report:
            return request

    elif isinstance(event, ResultReady):
        result_revision = event.revision

        if result_revision < request.revision:
            return request

        if result_revision > request.revision:
            future_reason = (
                f"a result named revision {result_revision} while revision {request.revision} "
                f"is current"
            )

            raise IllegalTransition(request.state, event_type, future_reason)

    handler_key = (request.state, event_type)

    handler = TRANSITIONS.get(handler_key)

    if handler is None:
        missing_reason = "no rule in the transition table allows this event in this state"

        raise IllegalTransition(request.state, event_type, missing_reason)

    next_request = handler(request, event)

    return next_request
