"""The eight side effects ``decide`` can ask for, as one closed union.

An effect is a decision already taken, written as a value so that the deciding stays pure and the
doing stays in one place. The actor runs them *after* the events they accompany are durably
appended, which is what makes a crash between the two safe: the log says what was decided, and
re-running an effect is either idempotent or harmless.

Nothing here releases a scheduler slot. A grant that finds its request already running or finished
produces no effect at all, because the actor releases the slot as part of taking the input off its
queue: an effect for it could be lost with the step and leak the slot, or arrive twice and release
a slot another request had since taken.
"""

from dataclasses import dataclass
from datetime import datetime

from chatagent.domain.ids import MessageId, RequestId, Revision, WorkerId
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import CostClass, RequestSpec

__all__ = [
    "NO_DELAY",
    "AckMessage",
    "CancelWorkers",
    "Debounce",
    "Deliver",
    "Effect",
    "RequestSlot",
    "RunIntakeModel",
    "StartFastTake",
    "StartWorker",
    "SteerWorker",
    "WakeAt",
]

NO_DELAY = 0.0
"""The delay a slot is asked for with when nothing says to wait."""


@dataclass(frozen=True)
class Debounce:
    """Put this message in its sender's burst window, which intake reads when the window closes."""

    message: ChatMessage


@dataclass(frozen=True)
class RunIntakeModel:
    """Ask the classifier about a burst the rules could not settle, as a task off the queue.

    ``target_hint`` is the request a reply resolved to, passed through from the rules so the
    classifier starts from what code already worked out.

    ``cancel_candidate_ids`` is what an open "which one shall I cancel?" was choosing between, so
    the classifier is offered the same list the question offered and its answer can be checked
    against it rather than trusted.
    """

    message_ids: tuple[MessageId, ...]

    target_hint: RequestId | None

    cancel_candidate_ids: tuple[RequestId, ...] = ()


@dataclass(frozen=True)
class RequestSlot:
    """Ask the scheduler for a worker slot, after waiting the delay a retry calls for.

    ``cost_class`` is carried because the scheduler orders its queue by it and would otherwise
    have to read the request back out of a state it does not hold.
    """

    request_id: RequestId

    cost_class: CostClass

    delay_s: float = NO_DELAY


@dataclass(frozen=True)
class StartWorker:
    """Start the worker task a granted slot paid for, on the spec and revision it was granted at."""

    request_id: RequestId

    worker_id: WorkerId

    revision: Revision

    attempt: int

    spec: RequestSpec


@dataclass(frozen=True)
class CancelWorkers:
    """Cancel the named worker tasks, because their work has been thrown away.

    The ids are given in sorted order, so one chat's decisions read the same on every run: a
    request's live workers are held in a frozenset, whose iteration order is not stable between
    processes.
    """

    request_id: RequestId

    worker_ids: tuple[WorkerId, ...]


@dataclass(frozen=True)
class SteerWorker:
    """Hand an amendment to the workers already running this request, for their next tool boundary.

    It carries the whole new spec rather than the amendment's words, because the worker is told
    what it is now answering and has no access to the log. The ids are sorted for the same reason
    ``CancelWorkers`` sorts them: a request's live workers live in a frozenset.

    Nothing here records that the steer landed. A worker may answer the old question before it
    reads its queue, so the acknowledgement is an input the worker sends back when it really
    applies the steer, and until then the log says only that the amendment was handed over.
    """

    request_id: RequestId

    worker_ids: tuple[WorkerId, ...]

    spec: RequestSpec

    revision: Revision


@dataclass(frozen=True)
class AckMessage:
    """Tell the platform one inbound message is durably recorded and may be forgotten.

    It is an effect rather than something the actor does inline, so it runs **after** the append
    like every other effect. That ordering is the whole safety argument for at-least-once
    delivery: a crash between the append and the ack redelivers a message the log already holds,
    and ingest drops it by id, while a crash between an ack and the append would lose it.

    A duplicate is acked too. A redelivered message the chat already holds is dropped by the fold,
    and if that drop skipped the ack the message would be handed back on every restart for ever.
    """

    message_id: MessageId


@dataclass(frozen=True)
class StartFastTake:
    """Ask for one cheap first pass on a deep request, alongside the real work.

    It carries the spec because the fast take is a model call about the question, and it carries
    the revision so the answer that comes back can be checked against the question that is current
    by then. Neither is read back out of the log by whoever runs it: a worker runner has no access
    to the log, which is why the effect holds everything rather than an id to look things up with.

    It is a separate effect from ``StartWorker`` rather than a flag on it, because the two are not
    the same kind of work. A fast take takes no slot, counts as no attempt, and its failure costs
    nothing: the request is still being answered properly either way.
    """

    request_id: RequestId

    revision: Revision

    spec: RequestSpec


@dataclass(frozen=True)
class Deliver:
    """Send the posts the log now says are pending, one at a time, until they are gone.

    It names no post. Which posts go out is read from the state at the moment delivery runs, so an
    effect that listed them could only disagree with the log it was derived from.
    """


@dataclass(frozen=True)
class WakeAt:
    """Set a timer, so a deadline that no event will announce is looked at when it comes due."""

    when: datetime


type Effect = (
    Debounce
    | RunIntakeModel
    | RequestSlot
    | StartWorker
    | CancelWorkers
    | SteerWorker
    | Deliver
    | StartFastTake
    | AckMessage
    | WakeAt
)
"""One thing the actor should do after this step's events are appended.

The union carries no discriminator, like the inputs it answers: it is produced by ``decide`` and
narrowed by the actor with ``isinstance`` in the same step.
"""
