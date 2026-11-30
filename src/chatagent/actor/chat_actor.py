"""The per-chat actor: one queue, one writer, and every side effect started after its append.

``ChatActor`` is the only code that appends to a chat's log or calls its gateway. It takes one
input off its queue at a time, asks ``decide`` what that input comes to, appends the events it
decided, folds them, and only then starts the effects. That order is the whole design: a crash
between the append and the effect leaves a log that says what was decided rather than a chat that
has acted on a decision nobody recorded.

**What makes re-running an effect safe differs by effect, and only one of them is guarded here.**
Classifying a burst is keyed by that burst's message ids, so a window closed twice while its
classification is still running runs one classifier. A post is keyed by its ``post_key``, which
the gateway refuses twice. Starting a worker
and asking for a slot rest on ``decide`` emitting each of them once — a worker id is minted once by
the scheduler and a grant for a worker already running is refused — so this module has no guard of
its own for either. A replay that re-ran one *would* need a guard: a second ``StartWorker`` under
one worker id would overwrite the only reference to the first task, which ``aclose`` could then
neither cancel nor await.

**Nothing in the effect phase awaits.** Each effect is started rather than run, so the phase has no
suspension point and no second input can be processed half way through it. The delivery and intake
tasks are handed the state as it stood when the effect was decided, for the same reason: a task
that read ``self._state`` at its first statement would read whatever the actor had reached by then.

**Supervision tells a worker from everything else.** A supervised task that raises anything but
``CancelledError`` is a worker turning into ``WorkerErrored(internal)``, and the chat carries on;
any other task stops the actor, which keeps its failure and hands it back from ``run``. A cancelled
worker reports nothing at all, which is what makes cancelling one safe.

**A contradiction between the log and an input is logged and dropped.** ``decide`` raises
``IllegalTransition``, ``StateError`` or ``ValueError`` when the two disagree about something only
a bug could produce, and spec section 4 gives the actor the job of dropping such an event rather
than dying of it. The slot the input was holding is still released, so one bad report cannot leak a
slot for the rest of the run.
"""

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Any, Protocol, runtime_checkable

from chatagent.actor.decide import ActorConfig, Step, decide
from chatagent.actor.effects import (
    AckMessage,
    CancelWorkers,
    Debounce,
    Deliver,
    Effect,
    RequestSlot,
    RunIntakeModel,
    StartFastTake,
    StartWorker,
    SteerWorker,
    WakeAt,
)
from chatagent.actor.inputs import (
    ActorInput,
    BurstClosed,
    DeliveryFinished,
    FastTakeDelivered,
    IntakeResolved,
    Recover,
    SlotGranted,
    Tick,
    WorkerErrored,
    WorkerReported,
    WorkerSteeredInput,
)
from chatagent.domain.chat_state import ChatState, empty
from chatagent.domain.errors import IllegalTransition, StateError
from chatagent.domain.events import FailureReason
from chatagent.domain.ids import ChatId, MessageId, RequestId, Revision, Seq, WorkerId
from chatagent.domain.log_fields import MISSING_FIELD
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import CostClass
from chatagent.outbox.outbox import deliver
from chatagent.ports.clock import Clock, TimerHandle
from chatagent.ports.event_store import NEW_CHAT_VERSION, EventStore
from chatagent.ports.gateway import ChatGateway
from chatagent.ports.ids import IdGen

__all__ = [
    "CHAT_CONTEXT_MESSAGE_COUNT",
    "INTERNAL_FAILURE_REASON",
    "NO_RETRY_AFTER",
    "ChatActor",
    "ChatContext",
    "Debouncer",
    "InputSink",
    "IntakeRunner",
    "PassThroughDebouncer",
    "SlotManager",
    "SteerSink",
    "WorkerRunner",
]

LOGGER = logging.getLogger(__name__)

CHAT_CONTEXT_MESSAGE_COUNT = 20
"""How many of a chat's most recent messages a worker is given as context.

A fixed count rather than a config field because the number is a property of the shared prefix a
worker's model call caches on, not of one deployment: spec section 8 wants that prefix to be the
same from one request to the next so the second request is a cache hit.
"""

INTERNAL_FAILURE_REASON: FailureReason = "internal"

NO_RETRY_AFTER: float | None = None


NOTHING_PENDING = 0


type InputSink = Callable[[ActorInput], None]
"""Where a collaborator puts an input for one chat's actor, which is that actor's ``submit``.

It is handed over by ``attach`` rather than taken at construction, because the scheduler and the
debouncer are each one object for every chat in the process and have to reach a different actor
per chat id.
"""


@dataclass(frozen=True)
class ChatContext:
    """What a worker is told about the chat it is answering in, beyond its own request."""

    chat_id: ChatId

    recent_messages: tuple[ChatMessage, ...]


@runtime_checkable
class IntakeRunner(Protocol):
    """Turns one burst into a decision, off the actor's queue so a slow classifier never blocks."""

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Classify one burst and return the input the actor should process.

        Args:
            state: The chat as it stood when the effect was decided.
            message_ids: The burst's messages, in arrival order.
            hint: The request a reply resolved to, or None when nothing resolved.
            cancel_candidate_ids: What an open cancel question was choosing between.

        Returns:
            The decision, carrying the burst it is about and the model call that produced it.
        """
        ...


type SteerSink = Callable[[WorkerId, Revision], None]
"""Where a worker says it has applied a steer, which is the actor's own acknowledgement sink.

It is handed to ``steer`` rather than taken at construction for the same reason the other sinks
are: one runner serves every chat in the process, and the acknowledgement has to reach the actor
that owns this request.
"""


@runtime_checkable
class WorkerRunner(Protocol):
    """Runs one worker to its answer or its failure, and never posts or appends anything."""

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Answer one request at one revision.

        Args:
            start: The request, revision, attempt and worker id this run is for.
            context: What the chat looks like around the request.

        Returns:
            The answer or the failure, as the input the actor should process.

        Raises:
            asyncio.CancelledError: If the actor cancelled this worker, which records nothing.
        """
        ...

    def steer(self, steer: SteerWorker, applied: SteerSink) -> None:
        """Queue an amendment for every named run to read at its next tool boundary.

        It returns nothing, because a steer that missed needs no answer: the run it missed is
        about to report an answer at the revision it did see, and that stale report is what sends
        the request back to the queue.

        Args:
            steer: The request, the runs to reach, and the spec and revision they should take on.
            applied: Called with a worker id and a revision when that run really applies a steer.
        """
        ...

    async def fast_take(self, start: StartFastTake) -> str | None:
        """Make one cheap first pass at a deep question, or return None if it cannot.

        It returns the text rather than an input, because a fast take has nothing to report but
        its words: no worker id to release, no attempt to count, no slot to give back.

        ``None`` is the whole of its failure handling. A take is a nicety and the request is being
        answered properly either way, so a runner that cannot make one says so and the actor writes
        nothing down. An exception here would be the alternative, and it would put a failure in the
        log about work nobody asked to be reliable.

        Args:
            start: The request, revision and spec to take a pass at.

        Returns:
            The take's text, or None when there is none to give.
        """
        ...

    async def aclose(self) -> None:
        """Stop work nobody is waiting for any more, once the whole process is coming down.

        This is deliberately **not** per chat. A runner's tool cache is one object across every
        chat, because its key names the tool, the arguments and the bucket and not the chat, so a
        teardown of one chat that cancelled in-flight fetches would cancel another chat's work.
        Only the registry's own shutdown may call this.
        """
        ...


@runtime_checkable
class Debouncer(Protocol):
    """Collects one sender's run of messages into a burst and closes the window on the actor."""

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Say where one chat's closed windows should be delivered.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        ...

    def detach(self, chat_id: ChatId) -> None:
        """Stop delivering to one chat, because its actor is closing.

        Args:
            chat_id: The chat to forget. One this debouncer does not serve is not an error.
        """
        ...

    def add(self, message: ChatMessage) -> None:
        """Put one message in its sender's window.

        Args:
            message: The message, already stamped with its position in the chat.
        """
        ...


@runtime_checkable
class SlotManager(Protocol):
    """Hands out the worker slots a chat is allowed to spend, and takes them back."""

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Say where one chat's grants should be delivered.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        ...

    def detach(self, chat_id: ChatId) -> None:
        """Stop granting to one chat, because its actor is closing.

        Args:
            chat_id: The chat to forget, whose queued and held slots go with it.
        """
        ...

    def request(
        self, chat_id: ChatId, request_id: RequestId, cost_class: CostClass, delay_s: float
    ) -> None:
        """Ask for a slot for one request, after waiting the given delay.

        Args:
            chat_id: The chat the request belongs to.
            request_id: The request that wants to run.
            cost_class: What the request will cost. Neither manager in ``actor/slots.py`` orders
                by it; part 7.1's priority queue is what it is carried for.
            delay_s: How long to wait before the request joins the queue.
        """
        ...

    def release(self, chat_id: ChatId, worker_id: WorkerId) -> None:
        """Give back the slot one worker was holding.

        Releasing a slot this manager does not hold does nothing, because the actor may release
        one worker twice: once when its work was thrown away and once when its report arrives.

        Args:
            chat_id: The chat the worker ran in.
            worker_id: The worker whose slot is free.
        """
        ...

    def hedge_later(self, chat_id: ChatId, worker_ids: tuple[WorkerId, ...]) -> None:
        """Push back the moment these runs become worth hedging, because they just did work.

        A hedge is for a run that may be **stuck**. A run that has taken an amendment at a tool
        boundary has demonstrably just done something, so the clock on "how long has this been
        going nowhere" starts again rather than running on from the original grant.

        Without it, hedging a steered run threw the steer away. Traced: the original takes the
        steer at revision 2, a hedge starts at revision 2 on the amended spec, the hedge finishes
        first because the new question is a quick one, and the worker that took the steer is the
        one cancelled. The answer was still right and the request cost two runs for nothing.

        A worker this manager is not holding is ignored: a steer can name a run that has already
        reported, and a slot that is gone has no timer to move.

        Args:
            chat_id: The chat the runs belong to.
            worker_ids: The runs that took the amendment.
        """
        ...


class PassThroughDebouncer:
    """Closes every message into a burst of its own, at once, with no window and no timer.

    It is the honest no-op shape rather than a stub: a window that holds nothing back is still a
    correct window. ``ClockDebouncer`` is the one with real timers; this one stays because a test
    about the actor should not also be a test about a window, and it is what the single-chat
    scenario runner plays its goldens on.
    """

    def __init__(self) -> None:
        """Start serving no chats."""
        self._sinks: dict[ChatId, InputSink] = {}

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Say where one chat's closed windows should be delivered.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self._sinks[chat_id] = sink

    def detach(self, chat_id: ChatId) -> None:
        """Stop delivering to one chat.

        Args:
            chat_id: The chat to forget.
        """
        self._sinks.pop(chat_id, None)

    def add(self, message: ChatMessage) -> None:
        """Close one message into a burst of its own and hand it straight back.

        Args:
            message: The message, already stamped with its position in the chat.
        """
        sink = self._sinks.get(message.chat_id)

        if sink is None:
            return

        closed = BurstClosed(user_id=message.sender, message_ids=(message.message_id,))

        sink(closed)


def _request_id_of(actor_input: ActorInput) -> str:
    """Return the request an input is about, for a log line.

    Args:
        actor_input: The input being logged.

    Returns:
        The request id, or a placeholder when the input names no request.
    """
    if isinstance(actor_input, SlotGranted | WorkerReported | WorkerErrored | WorkerSteeredInput):
        return actor_input.request_id

    names_no_request = MISSING_FIELD

    return names_no_request


def _revision_of(actor_input: ActorInput) -> str:
    """Return the revision an input is about, for a log line.

    Args:
        actor_input: The input being logged.

    Returns:
        The revision, or a placeholder when the input names no revision.
    """
    if isinstance(actor_input, WorkerReported | WorkerErrored | WorkerSteeredInput):
        return str(actor_input.revision)

    names_no_revision = MISSING_FIELD

    return names_no_revision


def _started_worker_ids(step: Step) -> frozenset[WorkerId]:
    """Return the workers one step decided to start.

    Args:
        step: The step just appended.

    Returns:
        The worker ids its ``StartWorker`` effects name.
    """
    collected: list[WorkerId] = []

    for one_effect in step.effects:
        if isinstance(one_effect, StartWorker):
            collected.append(one_effect.worker_id)

    started = frozenset(collected)

    return started


class ChatActor:
    """One chat's single writer: a queue of inputs, a folded state, and the effects it starts."""

    def __init__(
        self,
        chat_id: ChatId,
        store: EventStore,
        clock: Clock,
        ids: IdGen,
        gateway: ChatGateway,
        intake: IntakeRunner,
        workers: WorkerRunner,
        slots: SlotManager,
        debouncer: Debouncer,
        config: ActorConfig,
    ) -> None:
        """Build an actor for one chat, holding an empty state at version zero.

        Args:
            chat_id: The chat this actor owns, and the only one it will ever write to.
            store: The log it appends to, under the version it believes the chat is at.
            clock: Its only source of time and of timers.
            ids: Where every event, request and worker id it mints comes from.
            gateway: The platform its deliveries go through.
            intake: The classifier, run as a task off the queue.
            workers: The worker runner, one task per started worker.
            slots: The scheduler it asks for slots and gives them back to.
            debouncer: The burst window its messages go into.
            config: The tunables for intake, the outbox and the retry budget.
        """
        self._chat_id = chat_id

        self._store = store

        self._clock = clock

        self._ids = ids

        self._gateway = gateway

        self._intake = intake

        self._workers = workers

        self._slots = slots

        self._debouncer = debouncer

        self._config = config

        self._state = empty(chat_id)

        self._version = NEW_CHAT_VERSION

        self._inbox: asyncio.Queue[ActorInput] = asyncio.Queue()

        self._loop_task: asyncio.Task[None] | None = None

        self._worker_tasks: dict[WorkerId, asyncio.Task[None]] = {}

        self._intake_tasks: dict[tuple[MessageId, ...], asyncio.Task[None]] = {}

        self._ack_tasks: set[asyncio.Task[None]] = set()

        self._fast_take_tasks: set[asyncio.Task[None]] = set()

        self._delivery_task: asyncio.Task[None] | None = None

        self._wake_handle: TimerHandle | None = None

        self._wake_time: datetime | None = None

        self._failure: BaseException | None = None

        self._closed = False

        self._step_in_progress = False

        self._dropped_input_count = 0

    @property
    def chat_id(self) -> ChatId:
        """Return the chat this actor owns."""
        return self._chat_id

    @property
    def state(self) -> ChatState:
        """Return the chat as this actor's own fold has it."""
        return self._state

    @property
    def version(self) -> int:
        """Return the version this actor believes the chat is at."""
        return self._version

    @property
    def failure(self) -> BaseException | None:
        """Return what stopped this actor, or None while it is healthy.

        It is a property rather than a raise from ``aclose`` so that closing down never replaces
        the failure a test is in the middle of reporting.
        """
        return self._failure

    @property
    def dropped_input_count(self) -> int:
        """Return how many inputs contradicted the log and were logged and dropped."""
        return self._dropped_input_count

    def restore(self, state: ChatState) -> None:
        """Adopt a state folded from this chat's existing log, before the loop is started.

        ``ActorRegistry`` creates an actor for a chat that may already have a log, and an actor
        starting from empty would append under a version the store has moved past. The version
        comes from the state because both count events applied.

        A state with any events in it gets a ``Recover`` queued behind it, which is what re-queues
        a RUNNING request whose process is gone, re-slots what was queued and hands unsettled
        messages back to the debouncer. An empty chat gets none: recovery over an empty log decides
        nothing, and queueing it anyway would put a step in front of every new chat to no purpose.

        The recovery is **queued, not run here**, because it is an input like any other. So it is
        decided by ``decide`` over this same state, after the loop starts, and anything that
        arrives from the platform meanwhile waits behind it rather than racing it.

        Args:
            state: The chat as its own log folds to.

        Raises:
            StateError: If the loop has already started, because an actor that has taken an input
                would have its own work silently replaced.
        """
        if self._loop_task is not None:
            already_running = (
                f"chat {self._chat_id} is already running, so its state cannot be restored"
            )

            raise StateError(already_running)

        self._state = state

        self._version = state.version

        log_has_events = state.version > NEW_CHAT_VERSION

        if log_has_events:
            self.submit(Recover())

    def submit(self, actor_input: ActorInput) -> None:
        """Put one input on this actor's queue, or drop it once the actor has closed.

        Dropping after close is what makes a timer that fires during shutdown harmless: the
        collaborator that holds the sink cannot know the actor has gone.

        Args:
            actor_input: The thing that arrived.
        """
        if self._closed:
            return

        self._inbox.put_nowait(actor_input)

    def start(self) -> None:
        """Attach to the debouncer and the scheduler and run the loop as a task.

        Calling it twice does nothing the second time, so a registry that starts an actor it
        already started cannot run two loops over one queue.
        """
        if self._loop_task is not None:
            return

        self._attach()

        self._loop_task = asyncio.create_task(self.run())

    async def run(self) -> None:
        """Process inputs one at a time until something stops this actor.

        The task this runs in registers itself, so ``aclose`` can stop a loop whether ``start``
        created it or a caller wrapped this coroutine in a task of its own. A caller that awaits
        it directly is that task, and ``aclose`` leaves it alone rather than cancelling itself.

        Raises:
            ConcurrencyError: If an append found the chat at a version this actor did not expect,
                which means a second writer and is a bug rather than a race to recover from.
            Exception: Whatever a supervised task other than a worker raised.
        """
        self._attach()

        self._loop_task = asyncio.current_task()

        try:
            await self._consume()
        except Exception as loop_failure:
            self._keep_the_failure(loop_failure)

            raise

    async def _consume(self) -> None:
        """Take inputs off the queue and step on each one until something stops the actor.

        **The failure is checked between taking an input and stepping on it.** A supervised task
        that is not a worker records its failure and puts a tick on the queue rather than
        cancelling this loop: the tick is what wakes a loop that is waiting on an empty queue, and
        checking here means no further input is acted on, while a step already half done is
        allowed to finish rather than being torn in half between its append and its effects.

        Raises:
            Exception: Whatever stopped the actor, so ``run`` hands it to its caller.
        """
        while True:
            actor_input = await self._inbox.get()

            failure = self._failure

            if failure is not None:
                raise failure

            await self._step(actor_input)

    def step_in_progress(self) -> bool:
        """Report whether a step is half done, which `quiet` treats as live work.

        Returns:
            Whether a step is in progress.
        """
        return self._step_in_progress

    def inbox_size(self) -> int:
        """Report how many inputs are waiting, which `quiet` treats as live work.

        Returns:
            The queue depth.
        """
        return self._inbox.qsize()

    def worker_task_count(self) -> int:
        """Report how many worker tasks are live.

        Returns:
            The count.
        """
        return len(self._worker_tasks)

    def intake_task_count(self) -> int:
        """Report how many intake tasks are live.

        Returns:
            The count.
        """
        return len(self._intake_tasks)

    def delivery_is_live(self) -> bool:
        """Report whether a delivery task is in flight.

        Returns:
            Whether the outbox is posting.
        """
        delivery_is_running = self._delivery_task is not None

        return delivery_is_running

    def quiet(self) -> bool:
        """Report whether this actor has nothing left that could run without time passing.

        Returns:
            True when the queue is empty, no step is half done, and no intake, worker or delivery
            task is live. A wake timer does not count, because a timer is the passage of time.
        """
        if self._step_in_progress:
            return False

        if not self._inbox.empty():
            return False

        nothing_is_live = self.live_task_count() == NOTHING_PENDING

        return nothing_is_live

    async def idle(self) -> None:
        """Wait until this actor is quiet, yielding to the event loop in between.

        It waits for work that can finish **without time passing**. A worker sleeping on the clock
        is live work, so a caller that has to get past one advances the clock and asks ``quiet``.

        Raises:
            Exception: Whatever stopped the actor, rather than waiting for a loop that has died.
        """
        while True:
            self._raise_if_it_has_stopped()

            if self.quiet():
                return

            await self._clock.sleep(0.0)

    def live_task_count(self) -> int:
        """Return how many intake, worker and delivery tasks this actor still has running."""
        counted = len(self._worker_tasks) + len(self._intake_tasks)

        if self._delivery_task is not None:
            counted = counted + 1

        return counted

    def has_pending_wake(self) -> bool:
        """Report whether a timer this actor set is still waiting to fire."""
        wake_is_pending = self._wake_handle is not None

        return wake_is_pending

    def pending_wake_at(self) -> datetime | None:
        """Return the instant this actor's one timer will fire at, or None when none is set."""
        return self._wake_time

    def is_running(self) -> bool:
        """Report whether the loop ``start`` created is still taking inputs off the queue.

        It is what tells a stopped actor from a quiet one: both have an empty queue, and only one
        of them will ever act on another input. An actor whose ``run`` a caller awaited itself
        owns no task here, so it answers False.
        """
        loop_task = self._loop_task

        if loop_task is None:
            return False

        loop_is_live = not loop_task.done()

        return loop_is_live

    async def aclose(self) -> None:
        """Stop the loop, cancel every task and timer, and await all of them.

        It never raises what stopped the actor: that is kept on ``failure`` so a caller closing
        down inside a failed test is not handed a second exception instead of its own.
        """
        self._closed = True

        self._debouncer.detach(self._chat_id)

        self._slots.detach(self._chat_id)

        self._cancel_the_wake()

        await self._stop_the_loop()

        await self._stop_every_task()

    def _attach(self) -> None:
        """Tell the debouncer and the scheduler where this chat's inputs go."""
        self._debouncer.attach(self._chat_id, self.submit)

        self._slots.attach(self._chat_id, self.submit)

    async def _stop_the_loop(self) -> None:
        """Cancel the task the loop runs in and await it, if it is not this very task.

        A caller that awaited ``run`` itself *is* the loop, so cancelling here would cancel the
        caller rather than the actor; its own ``run`` has already returned by the time it can
        call this.
        """
        loop_task = self._loop_task

        if loop_task is None:
            return

        self._loop_task = None

        if loop_task is asyncio.current_task():
            return

        loop_task.cancel()

        await self._await_one_task(loop_task)

    async def _stop_every_task(self) -> None:
        """Cancel every supervised task and await each one, keeping any failure."""
        pending_tasks = self._every_live_task()

        for one_task in pending_tasks:
            one_task.cancel()

        for one_task in pending_tasks:
            await self._await_one_task(one_task)

        self._delivery_task = None

    def _every_live_task(self) -> list[asyncio.Task[None]]:
        """Return a snapshot of every supervised task, which done callbacks mutate underneath.

        The ack and fast-take sets belong here even though neither reports anything back. A task
        this does not name is one ``aclose`` cannot wait for, so it outlives the actor and the
        event loop complains about it after the test that created it has passed. The acks were
        already missing and got away with it because an in-memory ack finishes immediately; a fast
        take sleeps, so it did not.
        """
        collected: list[asyncio.Task[None]] = []

        for one_worker_task in self._worker_tasks.values():
            collected.append(one_worker_task)

        for one_intake_task in self._intake_tasks.values():
            collected.append(one_intake_task)

        for one_ack_task in self._ack_tasks:
            collected.append(one_ack_task)

        for one_fast_take_task in self._fast_take_tasks:
            collected.append(one_fast_take_task)

        delivery_task = self._delivery_task

        if delivery_task is not None:
            collected.append(delivery_task)

        return collected

    async def _await_one_task(self, task: asyncio.Task[None]) -> None:
        """Await one task to its end and read whatever it raised.

        Reading it is the point as much as awaiting it: an exception nobody retrieves is reported
        by the event loop long after the test that caused it has passed. Nothing raised on the way
        down is kept as the actor's cause of death — every path that really stopped it recorded
        its own cause before this ran.

        **A cancellation that was aimed at this caller is passed on.** Swallowing it would leave an
        enclosing timeout or task group waiting for a shutdown that had reported itself finished.
        The two are told apart by asking which task ended cancelled, and the ``shield`` is what
        makes that question answerable: a bare ``await`` on a task passes an outer cancellation
        *into* it, so the task would end cancelled either way and the answer would always be
        "the task". Shielded, the task keeps dying on the cancel this actor already sent it.

        Args:
            task: The task to finish with.

        Raises:
            asyncio.CancelledError: If the cancellation was of this caller rather than of ``task``.
        """
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelled():
                raise

            return
        except Exception:
            return

    def _keep_the_failure(self, failure: BaseException) -> None:
        """Record what stopped this actor, keeping the first one.

        Args:
            failure: What was raised.
        """
        if self._failure is not None:
            return

        self._failure = failure

    def _raise_if_it_has_stopped(self) -> None:
        """Raise what stopped the actor, so nothing waits on a loop that has died.

        Every path that stops the actor records its cause first: ``run`` keeps whatever the loop
        raised and ``_stop_with`` keeps whatever a supervised task raised, so this reads one field
        rather than interrogating the task.

        Raises:
            Exception: Whatever the loop or a supervised task raised.
        """
        failure = self._failure

        if failure is None:
            return

        raise failure

    async def _step(self, actor_input: ActorInput) -> None:
        """Run one input end to end, marked so ``quiet`` cannot report a half-done step.

        Args:
            actor_input: The thing that arrived.
        """
        self._step_in_progress = True

        try:
            await self._step_while_marked(actor_input)
        finally:
            self._step_in_progress = False

    async def _step_while_marked(self, actor_input: ActorInput) -> None:
        """Decide, append, fold, settle the input and start the effects, in that order.

        **The delivery is forgotten before the step is decided, not after.** A
        ``DeliveryFinished`` *is* the delivery ending, so a step that still called one in flight
        would decide not to ask for the next one, and the posts behind the batch just sent would
        wait for whatever input happened to arrive next.

        Args:
            actor_input: The thing that arrived.

        Raises:
            ConcurrencyError: If the append found the chat at another version.
        """
        now = self._clock.now()

        if isinstance(actor_input, DeliveryFinished):
            self._delivery_task = None

        delivery_in_flight = self._delivery_task is not None

        try:
            step = decide(
                self._state, actor_input, now, self._config, self._ids, delivery_in_flight
            )
        except (IllegalTransition, StateError, ValueError) as contradiction:
            self._drop_the_input(actor_input, contradiction)

            return

        self._version = await self._store.append(self._chat_id, step.events, self._version)

        for one_event in step.events:
            self._state = self._state.apply(one_event)

        self._settle_the_input(actor_input, _started_worker_ids(step))

        self._run_effects(step.effects)

    def _drop_the_input(self, actor_input: ActorInput, contradiction: Exception) -> None:
        """Log one input the log contradicts, release its slot and carry on.

        Args:
            actor_input: The input that could not be decided.
            contradiction: What ``decide`` raised about it.
        """
        self._dropped_input_count = self._dropped_input_count + 1

        LOGGER.warning(
            "dropped an input the log contradicts: chat_id=%s request_id=%s revision=%s "
            "input=%s reason=%s",
            self._chat_id,
            _request_id_of(actor_input),
            _revision_of(actor_input),
            type(actor_input).__name__,
            contradiction,
        )

        self._settle_the_input(actor_input, frozenset())

    def _settle_the_input(
        self, actor_input: ActorInput, started_worker_ids: frozenset[WorkerId]
    ) -> None:
        """Give back what one input was holding, now that its events are in the log.

        The slot is released here rather than by an effect because an effect could be lost with
        the step that decided it, and a leaked slot is a chat that stops running workers. A worker
        that reported, a worker that gave up and a grant that found nothing to run each return
        one; ``_cancel_workers`` returns the slots of work that has been thrown away.

        Args:
            actor_input: The input just decided.
            started_worker_ids: The workers this step decided to start, which keep their slots.
        """
        if isinstance(actor_input, WorkerReported):
            self._slots.release(self._chat_id, actor_input.worker_id)

            return

        if isinstance(actor_input, WorkerErrored):
            self._slots.release(self._chat_id, actor_input.worker_id)

            return

        if isinstance(actor_input, SlotGranted):
            slot_was_spent = actor_input.worker_id in started_worker_ids

            if not slot_was_spent:
                self._slots.release(self._chat_id, actor_input.worker_id)

    def _run_effects(self, effects: tuple[Effect, ...]) -> None:
        """Start every effect of one step, in order and without awaiting anything.

        Args:
            effects: What the step asked for.
        """
        for one_effect in effects:
            self._run_one_effect(one_effect)

    def _run_one_effect(self, effect: Effect) -> None:
        """Start one effect.

        Args:
            effect: What to do.
        """
        if isinstance(effect, Debounce):
            self._debouncer.add(effect.message)

            return

        if isinstance(effect, RunIntakeModel):
            self._start_intake(effect)

            return

        if isinstance(effect, RequestSlot):
            self._slots.request(self._chat_id, effect.request_id, effect.cost_class, effect.delay_s)

            return

        if isinstance(effect, StartWorker):
            self._start_worker(effect)

            return

        if isinstance(effect, CancelWorkers):
            self._cancel_workers(effect)

            return

        if isinstance(effect, SteerWorker):
            self._steer_workers(effect)

            return

        if isinstance(effect, Deliver):
            self._start_delivery()

            return

        if isinstance(effect, AckMessage):
            self._start_ack(effect)

            return

        if isinstance(effect, StartFastTake):
            self._start_fast_take(effect)

            return

        self._set_the_wake(effect)

    def _start_fast_take(self, effect: StartFastTake) -> None:
        """Run one cheap first pass in a task of its own, and submit whatever it says.

        Detached rather than awaited, because the real work is already running and a take that
        held up the actor's step would delay the answer it exists to cover for. A take that
        returns nothing submits nothing: there is no event for "no quick take", because the
        absence of a post is already the whole of it.

        Args:
            effect: The request, revision and spec to take a pass at.
        """
        coroutine = self._carry_out_fast_take(effect)

        task = asyncio.create_task(coroutine)

        self._fast_take_tasks.add(task)

        task.add_done_callback(self._fast_take_tasks.discard)

    async def _carry_out_fast_take(self, effect: StartFastTake) -> None:
        """Ask the runner for a take and submit it when there is one.

        A raising runner is logged and dropped rather than allowed to kill the chat. The port says
        a take's failure costs nothing, and that has to be true of a bug in the runner as well as
        of a model that would not answer: the request is still being answered properly, and one
        fewer thing was said in the meantime. Dropping it silently would be the other mistake, so
        it is logged with the three fields every log line here carries.

        ``CancelledError`` is re-raised untouched. Shutdown cancels this task, and swallowing that
        would make ``aclose`` wait for work it had just told to stop.

        Args:
            effect: The request, revision and spec to take a pass at.
        """
        try:
            text = await self._workers.fast_take(effect)
        except asyncio.CancelledError:
            raise
        except Exception as problem:
            LOGGER.warning(
                "a fast take failed and was dropped: chat_id=%s request_id=%s revision=%s "
                "reason=%s",
                self._chat_id,
                effect.request_id,
                effect.revision,
                problem,
            )

            return

        if text is None:
            return

        self.submit(
            FastTakeDelivered(request_id=effect.request_id, revision=effect.revision, text=text)
        )

    def _start_ack(self, effect: AckMessage) -> None:
        """Tell the platform one message is recorded, in a task of its own.

        It runs detached rather than awaited because an ack is the one call whose failure costs
        nothing: delivery is at least once, so a lost ack means the message is handed back after a
        restart and dropped by id. Blocking the actor's step on it would make a slow platform slow
        the chat, to protect against a duplicate the system already absorbs.

        Args:
            effect: The message to ack.
        """
        coroutine = self._gateway.ack(effect.message_id)

        task = asyncio.create_task(coroutine)

        self._ack_tasks.add(task)

        task.add_done_callback(self._ack_tasks.discard)

    def _start_intake(self, effect: RunIntakeModel) -> None:
        """Run the classifier over one burst as a supervised task.

        The burst's message ids are the key, so a window closed twice **while its classification
        is still running** runs one classifier. A repeat that arrives after the first one finished
        is classified again, because the key leaves the table when its task does: the fold absorbs
        the second decision, so the cost is one model call rather than a second request.

        Args:
            effect: The burst to classify and the target the rules resolved.
        """
        key = effect.message_ids

        if key in self._intake_tasks:
            return

        coroutine = self._carry_out_intake(self._state, effect)

        task = self._supervise(coroutine)

        self._intake_tasks[key] = task

        task.add_done_callback(partial(self._intake_finished, key))

    async def _carry_out_intake(self, state: ChatState, effect: RunIntakeModel) -> None:
        """Classify one burst and hand the decision back to the queue.

        Args:
            state: The chat as it stood when the effect was decided.
            effect: The burst to classify and the target the rules resolved.
        """
        resolved = await self._intake.run(
            state, effect.message_ids, effect.target_hint, effect.cancel_candidate_ids
        )

        self.submit(resolved)

    def _intake_finished(self, key: tuple[MessageId, ...], task: asyncio.Task[None]) -> None:
        """Forget one intake task, and stop the actor if it raised.

        Args:
            key: The burst the task was classifying.
            task: The finished task.
        """
        self._intake_tasks.pop(key, None)

        if task.cancelled():
            return

        failure = task.exception()

        if failure is None:
            return

        self._stop_with(failure)

    def _start_worker(self, effect: StartWorker) -> None:
        """Run one worker as a supervised task, keyed by its worker id.

        Args:
            effect: The request, revision, attempt and worker id to run.
        """
        context = self._chat_context()

        coroutine = self._carry_out_worker(effect, context)

        task = self._supervise(coroutine)

        self._worker_tasks[effect.worker_id] = task

        task.add_done_callback(partial(self._worker_finished, effect))

    async def _carry_out_worker(self, effect: StartWorker, context: ChatContext) -> None:
        """Run one worker and hand its outcome back to the queue.

        Args:
            effect: What to run.
            context: What the chat looks like around the request.
        """
        outcome = await self._workers.run(effect, context)

        self.submit(outcome)

    def _worker_finished(self, effect: StartWorker, task: asyncio.Task[None]) -> None:
        """Forget one worker task, turning a crash into an internal failure for the chat.

        A worker is the one supervised task whose failure the chat survives: it becomes a
        ``WorkerErrored`` the retry rule can read, so one bad worker cannot take the chat with it.

        Args:
            effect: What the worker was running, which names the ids the failure must carry.
            task: The finished task.
        """
        self._worker_tasks.pop(effect.worker_id, None)

        if task.cancelled():
            return

        failure = task.exception()

        if failure is None:
            return

        LOGGER.warning(
            "worker crashed: chat_id=%s request_id=%s revision=%s worker_id=%s reason=%s",
            self._chat_id,
            effect.request_id,
            effect.revision,
            effect.worker_id,
            failure,
        )

        crashed = WorkerErrored(
            request_id=effect.request_id,
            revision=effect.revision,
            worker_id=effect.worker_id,
            attempt=effect.attempt,
            reason=INTERNAL_FAILURE_REASON,
            retry_after=NO_RETRY_AFTER,
        )

        self.submit(crashed)

    def _cancel_workers(self, effect: CancelWorkers) -> None:
        """Cancel the named workers and give their slots back.

        The slot is released here because a cancelled worker reports nothing, so no later input
        would ever return it. Releasing one twice is harmless, which the scheduler promises.

        Args:
            effect: The request and the workers whose work has been thrown away.
        """
        named_workers = frozenset(effect.worker_ids)

        live_worker_ids: list[WorkerId] = []

        for one_worker_id in self._worker_tasks:
            live_worker_ids.append(one_worker_id)

        for one_worker_id in live_worker_ids:
            if one_worker_id in named_workers:
                self._worker_tasks[one_worker_id].cancel()

        for one_worker_id in effect.worker_ids:
            self._slots.release(self._chat_id, one_worker_id)

    def _steer_workers(self, effect: SteerWorker) -> None:
        """Hand one amendment to the runs still on this request.

        No slot is released and no task is cancelled: the runs keep their slots because they keep
        running, which is the whole difference between a steer and a restart.

        Args:
            effect: The request, the runs to reach, and what they should now be answering.
        """
        acknowledge = partial(self._worker_steered, effect.request_id)

        self._slots.hedge_later(self._chat_id, effect.worker_ids)

        self._workers.steer(effect, acknowledge)

    def _worker_steered(
        self, request_id: RequestId, worker_id: WorkerId, revision: Revision
    ) -> None:
        """Put one worker's acknowledgement of a steer on the queue.

        It is called from inside the worker's own task, at the tool boundary where the steer was
        read, so it only submits: whether the acknowledgement is still current is ``decide``'s to
        judge against the state at the moment it comes off the queue.

        Args:
            request_id: The request the steered run belongs to.
            worker_id: The run that applied the steer.
            revision: The revision that run is now answering.
        """
        acknowledgement = WorkerSteeredInput(
            request_id=request_id, revision=revision, worker_id=worker_id
        )

        self.submit(acknowledgement)

    def _start_delivery(self) -> None:
        """Send the posts the log now says are pending, in one delivery at a time.

        "One at a time" is ``decide``'s to keep: it is told whether a delivery is in flight and
        does not ask for a second. The state is captured here rather than read by the task, so the
        delivery sends what the step that asked for it had written down.
        """
        coroutine = self._carry_out_delivery(self._state)

        task = self._supervise(coroutine)

        self._delivery_task = task

        task.add_done_callback(self._delivery_finished)

    async def _carry_out_delivery(self, state: ChatState) -> None:
        """Run one delivery and hand its outcome back to the queue.

        Args:
            state: The chat whose pending posts are to be sent.
        """
        outcome = await deliver(state, self._gateway, self._clock, self._ids, self._config.outbox)

        self.submit(DeliveryFinished(outcome=outcome))

    def _delivery_finished(self, task: asyncio.Task[None]) -> None:
        """Stop the actor if the delivery raised, and touch the flag in no other case.

        The in-flight flag is cleared by the step that takes ``DeliveryFinished`` off the queue,
        and by ``aclose`` for a cancelled one. Clearing it here as well would clobber a delivery
        that had already started: this callback runs a loop pass *after* the input it posted.

        Args:
            task: The finished delivery.
        """
        if task.cancelled():
            return

        failure = task.exception()

        if failure is None:
            return

        self._stop_with(failure)

    def _set_the_wake(self, effect: WakeAt) -> None:
        """Keep only the earliest pending wake, cancelling a later one that was already set.

        One step can ask for two: a transient delivery refusal names its own wait and the tail
        names the next deadline. Waking at the earlier of the two loses nothing, because a tick
        does no work of its own — it runs the tail, which sets the next wake from scratch.

        Args:
            effect: The instant to wake at.
        """
        wanted = effect.when

        pending = self._wake_time

        if pending is not None and pending <= wanted:
            return

        self._cancel_the_wake()

        self._wake_time = wanted

        self._wake_handle = self._clock.call_at(wanted, self._wake_fired)

    def _wake_fired(self) -> None:
        """Forget the fired timer and put a tick on the queue."""
        self._wake_handle = None

        self._wake_time = None

        self.submit(Tick())

    def _cancel_the_wake(self) -> None:
        """Call off the pending wake, if there is one."""
        handle = self._wake_handle

        self._wake_handle = None

        self._wake_time = None

        if handle is None:
            return

        handle.cancel()

    def _supervise(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        """Start one coroutine as a task this actor will cancel and await when it closes.

        Args:
            work: The coroutine to run.

        Returns:
            The task, which the caller registers and gives a done callback.
        """
        task = asyncio.create_task(work)

        return task

    def _stop_with(self, failure: BaseException) -> None:
        """Stop the actor because a task that is not a worker raised.

        The loop is woken rather than cancelled, so a step that is half way through finishes
        instead of being abandoned between its append and its effects. The tick is never acted on:
        the loop reads the failure the moment it takes one off the queue.

        Args:
            failure: What it raised, which ``run`` hands back to its caller.
        """
        self._keep_the_failure(failure)

        self.submit(Tick())

    def _chat_context(self) -> ChatContext:
        """Return the recent messages a worker is given, oldest first.

        Returns:
            The chat id and the last ``CHAT_CONTEXT_MESSAGE_COUNT`` messages by arrival position.
        """
        message_by_seq: dict[Seq, ChatMessage] = {}

        seqs: list[Seq] = []

        for one_message_id in self._state.messages:
            one_message = self._state.messages[one_message_id]

            message_by_seq[one_message.seq] = one_message

            seqs.append(one_message.seq)

        seqs.sort()

        recent_seqs = seqs[-CHAT_CONTEXT_MESSAGE_COUNT:]

        collected: list[ChatMessage] = []

        for one_seq in recent_seqs:
            collected.append(message_by_seq[one_seq])

        context = ChatContext(chat_id=self._chat_id, recent_messages=tuple(collected))

        return context
