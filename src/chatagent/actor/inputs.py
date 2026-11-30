"""The nine things that can arrive in a chat actor's inbox, as one closed union.

Each input names where its work came from rather than what should happen next: the gateway reports
a message, the debounce timer reports a closed window, intake reports a decision, the scheduler
reports a slot, a worker reports an answer, a failure or a steer it has taken on, the timer ticks
and a delivery finishes. What to do about any of them is ``decide``'s judgment, not the input's.

They are frozen dataclasses rather than Pydantic models because they never leave the process: one
is built by the actor's own caller and read by ``decide`` in the same call, so there is nothing to
serialise and nothing to validate across a boundary that does not exist.
"""

from dataclasses import dataclass

from chatagent.domain.events import FailureReason
from chatagent.domain.ids import MessageId, ModelCallId, RequestId, Revision, UserId, WorkerId
from chatagent.domain.messages import InboundMessage
from chatagent.intake.classifier import IntakeOutcome
from chatagent.outbox.outbox import DeliveryOutcome
from chatagent.workers.tools import ToolCallRecord

__all__ = [
    "ActorInput",
    "BurstClosed",
    "DeliveryFinished",
    "FastTakeDelivered",
    "Incoming",
    "IntakeResolved",
    "Recover",
    "SlotGranted",
    "Tick",
    "WorkerErrored",
    "WorkerReported",
    "WorkerSteeredInput",
]


@dataclass(frozen=True)
class Incoming:
    """The gateway delivered a message, which this chat has not yet given a position."""

    message: InboundMessage


@dataclass(frozen=True)
class BurstClosed:
    """The debounce window closed, so one sender's run of messages is ready for intake."""

    user_id: UserId

    message_ids: tuple[MessageId, ...]


@dataclass(frozen=True)
class IntakeResolved:
    """The classifier came back about one burst, so what it concluded can be carried out.

    ``decision`` is an ``IntakeOutcome``, because a classifier that could not tell what the burst
    meant answers with a ``Clarify`` instead of a decision, and both arrive by this one input.

    ``fell_back`` is the load-bearing field. A fallback decision is shaped exactly like a
    low-confidence ``new`` the model chose for itself, so without the flag a member's amendment
    quietly becoming a new question would leave no trace anyone could read. It is what makes the
    recorded source ``fallback`` rather than ``model``.
    """

    message_ids: tuple[MessageId, ...]

    decision: IntakeOutcome

    model_call_id: ModelCallId | None

    fell_back: bool

    cancel_targets: tuple[RequestId, ...] = ()


@dataclass(frozen=True)
class SlotGranted:
    """The scheduler freed a slot for one request, and minted the worker id to spend it under.

    ``hedge`` is what the scheduler asked for rather than what will happen: a grant that finds its
    request merely queued starts an ordinary worker, because there is no run for a hedge to race.
    """

    request_id: RequestId

    worker_id: WorkerId

    hedge: bool


@dataclass(frozen=True)
class WorkerReported:
    """A worker finished and is handing back its answer, the revision it saw and its tool calls.

    ``revision`` is the revision the worker last saw, which is the fence the outbox checks: a
    worker that was amended under reports the old number and its answer is discarded.
    """

    request_id: RequestId

    revision: Revision

    worker_id: WorkerId

    attempt: int

    answer: str

    model_call_id: ModelCallId | None

    tool_calls: tuple[ToolCallRecord, ...]


@dataclass(frozen=True)
class WorkerErrored:
    """A worker gave up, naming what went wrong and how long the platform asked us to wait.

    Whether another attempt follows is not the worker's call: it depends on the retry budget the
    chat's own log has recorded, so ``decide`` works it out rather than reading it from here.
    """

    request_id: RequestId

    revision: Revision

    worker_id: WorkerId

    attempt: int

    reason: FailureReason

    retry_after: float | None


@dataclass(frozen=True)
class WorkerSteeredInput:
    """A running worker read an amendment off its queue and is now answering the new revision.

    It arrives when the steer is really applied, at a tool boundary, rather than when it was
    handed over: a worker that answers the old question before it reads its queue sends nothing,
    and its stale answer is discarded on the revision it reports. The name ends in ``Input``
    because ``WorkerSteered`` is the event this becomes, and the two live side by side.
    """

    request_id: RequestId

    revision: Revision

    worker_id: WorkerId


@dataclass(frozen=True)
class Tick:
    """A timer the actor set has come due, so every deadline is worth looking at again.

    It carries nothing. A tick is not news about one request; it is the actor asking what the
    passage of time alone has made possible, which is the tail every other input also runs.
    """


@dataclass(frozen=True)
class FastTakeDelivered:
    """A cheap first pass came back, carrying the revision it was a take of and its text.

    The revision is the take's, not the request's. By the time this arrives the request may have
    been amended, and the policy is what decides whether a take of the old question is still worth
    saying; this input's job is to record what came back, faithfully.

    A fast take that failed sends nothing. It is not an attempt and holds no slot, so there is
    nothing to release and nothing to retry: the request is still being answered properly, and one
    fewer thing was said in the meantime.
    """

    request_id: RequestId

    revision: Revision

    text: str


@dataclass(frozen=True)
class Recover:
    """This actor has just been built over a log that a dead process left behind.

    It carries nothing, for the same reason ``Tick`` does: recovery is not news about one request,
    it is the actor asking what the log it just folded still owes. Everything it needs is in that
    state, which is what makes recovery a pure decision and testable without a crash.

    It is one input rather than seven, because the seven steps have to happen in one step or not at
    all. A recovery split across inputs could be interrupted half way by a message arriving, and
    then a request would be requeued without having been slotted.
    """


@dataclass(frozen=True)
class DeliveryFinished:
    """A delivery came back, carrying what it confirmed and why it stopped early."""

    outcome: DeliveryOutcome


type ActorInput = (
    Incoming
    | BurstClosed
    | IntakeResolved
    | SlotGranted
    | WorkerReported
    | WorkerErrored
    | WorkerSteeredInput
    | Tick
    | DeliveryFinished
    | FastTakeDelivered
    | Recover
)
"""One thing that arrived in the actor's inbox, in the nine shapes it can take.

The union carries no discriminator field, like the other in-process unions in this system: it is
built by the actor and narrowed by ``decide`` with ``isinstance`` in the same call, so a tag would
be a second place each input's kind is written down.
"""
