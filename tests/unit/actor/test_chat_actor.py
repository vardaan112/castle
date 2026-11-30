"""ChatActor: the order of a step, what supervision does, and what ``aclose`` leaves behind.

The scenarios in ``tests/scenarios/`` show what the bot says. These tests are about the things a
transcript cannot show: that the append really came before the effect, that a worker's crash is
survived and an intake crash is not, that a contradiction is dropped rather than fatal, and that
closing the actor leaves no task and no timer anywhere.
"""

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from chatagent.actor.chat_actor import (
    CHAT_CONTEXT_MESSAGE_COUNT,
    ChatActor,
    ChatContext,
    Debouncer,
    InputSink,
    IntakeRunner,
    PassThroughDebouncer,
    SlotManager,
    SteerSink,
    WorkerRunner,
)
from chatagent.actor.decide import ActorConfig
from chatagent.actor.effects import StartFastTake, StartWorker, SteerWorker
from chatagent.actor.inputs import (
    ActorInput,
    BurstClosed,
    DeliveryFinished,
    Incoming,
    IntakeResolved,
    SlotGranted,
    WorkerErrored,
    WorkerReported,
)
from chatagent.actor.slots import DEFAULT_HEDGE_AFTER_S, SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import (
    Event,
    RequestAmended,
    ResultReady,
    WorkerFailed,
    WorkerStarted,
    WorkerSteered,
)
from chatagent.domain.ids import (
    ChatId,
    MessageId,
    RequestId,
    Revision,
    WorkerId,
    make_chat_id,
    make_request_id,
    make_revision,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.messages import ChatMessage, InboundMessage, OutgoingPost, Reaction
from chatagent.domain.policy import OutboxConfig, post_key_for
from chatagent.domain.requests import CostClass, RequestState
from chatagent.intake.rules import IntakeConfig
from chatagent.outbox.outbox import DeliveryOutcome
from chatagent.ports.event_store import ConcurrencyError, EventStore, StoredEvent
from chatagent.ports.gateway import ChatGateway, GatewayError, TransientSendError
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.worker_fake import FakeWorkerRunner, ScriptedFailure
from tests.builders import make_chat_message, make_post_confirmed

START = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)

CHAT: ChatId = make_chat_id("unit-chat")

ALICE = "alice"

BOB = "bob"

NVDA_PRICE = "what's the price of NVDA?"

AMD_PRICE = "what's the price of AMD?"

TSM_PRICE = "what's the price of TSM?"

CAROL = "carol"

LAST_YEAR = "how did NVDA do last year?"

DEEP_QQQ = "deep dive on QQQ holdings"

NO_GAP_MS = 0

DRAIN_STEP = 1.0

MAX_DRAIN_ROUNDS = 400

NEVER_SLOW = 1000000

WORKER_LIFETIME_SECONDS = 50.0


class WatchedStore:
    """A memory store that records every append, and can refuse them all.

    Refusing is how a second writer looks from inside the actor: the version the actor believed
    the chat was at is not the version the store is really at.
    """

    def __init__(
        self,
        trace: list[str],
        refuses: bool,
        clock: FakeClock | None = None,
        slow_after: int = NEVER_SLOW,
        slow_seconds: float = 0.0,
    ) -> None:
        """Start an empty store.

        Args:
            trace: The shared list this store writes its appends into.
            refuses: Whether every append raises ``ConcurrencyError``.
            clock: The clock a slow append waits on.
            slow_after: How many appends run at full speed before one waits.
            slow_seconds: How long that append waits, which parks the actor's loop mid-step.
        """
        self._inner = MemoryEventStore()

        self._trace = trace

        self._refuses = refuses

        self._clock = clock

        self._slow_after = slow_after

        self._slow_seconds = slow_seconds

        self._appends = 0

    async def append(self, chat_id: ChatId, events: Sequence[Event], expected_version: int) -> int:
        """Record the append and either refuse it or pass it on.

        Args:
            chat_id: The chat to append to.
            events: The events to append.
            expected_version: The version the caller believes the chat is at.

        Returns:
            The chat's version after the append.

        Raises:
            ConcurrencyError: If this store was built to refuse.
        """
        type_names: list[str] = []

        for one_event in events:
            type_names.append(type(one_event).__name__)

        self._trace.append(f"append:{','.join(type_names)}")

        self._appends = self._appends + 1

        append_is_slow = self._appends > self._slow_after

        if append_is_slow and self._clock is not None:
            await self._clock.sleep(self._slow_seconds)

        if self._refuses:
            raise ConcurrencyError(
                expected_version=expected_version, actual_version=expected_version + 1
            )

        return await self._inner.append(chat_id, events, expected_version)

    async def read(self, chat_id: ChatId, after: int = 0) -> list[StoredEvent]:
        """Read one chat's events in version order.

        Args:
            chat_id: The chat to read.
            after: Return only versions strictly greater than this.

        Returns:
            The matching events.
        """
        return await self._inner.read(chat_id, after)

    async def version(self, chat_id: ChatId) -> int:
        """Return the version one chat is at.

        Args:
            chat_id: The chat to measure.

        Returns:
            Its current version.
        """
        return await self._inner.version(chat_id)

    async def chats(self) -> list[ChatId]:
        """Return every chat this store holds events for."""
        return await self._inner.chats()

    def subscribe(self) -> AsyncIterator[StoredEvent]:
        """Return an iterator over every event appended from now on."""
        return self._inner.subscribe()


class WatchedSlots:
    """A real slot manager that records every request and release in a shared trace."""

    def __init__(self, inner: SimpleSlotManager, trace: list[str]) -> None:
        """Wrap one manager.

        Args:
            inner: The manager that really hands out the slots.
            trace: The shared list this wrapper writes into.
        """
        self.inner = inner

        self._trace = trace

        self.released: list[WorkerId] = []

        self.detached: list[ChatId] = []

    def hedge_later(self, chat_id: ChatId, worker_ids: tuple[WorkerId, ...]) -> None:
        """Pass the push-back straight through, without writing to the trace.

        The trace is what the tests using this wrapper assert on, so adding a line to it would
        change what they see about requests and releases, which is their actual subject.

        Args:
            chat_id: The chat the runs belong to.
            worker_ids: The runs that took the amendment.
        """
        self.inner.hedge_later(chat_id, worker_ids)

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Pass the sink straight through.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self.inner.attach(chat_id, sink)

    def detach(self, chat_id: ChatId) -> None:
        """Record the detach and pass it on.

        Args:
            chat_id: The chat to forget.
        """
        self.detached.append(chat_id)

        self.inner.detach(chat_id)

    def request(
        self, chat_id: ChatId, request_id: RequestId, cost_class: CostClass, delay_s: float
    ) -> None:
        """Record the request and pass it on.

        Args:
            chat_id: The chat the request belongs to.
            request_id: The request that wants to run.
            cost_class: What the request will cost.
            delay_s: How long to wait first.
        """
        self._trace.append("slot")

        self.inner.request(chat_id, request_id, cost_class, delay_s)

    def release(self, chat_id: ChatId, worker_id: WorkerId) -> None:
        """Record the release and pass it on.

        Args:
            chat_id: The chat the worker ran in.
            worker_id: The worker whose slot is free.
        """
        self.released.append(worker_id)

        self._trace.append("release")

        self.inner.release(chat_id, worker_id)


class WatchedDebouncer:
    """A pass-through debouncer that records every message it is handed."""

    def __init__(self, trace: list[str]) -> None:
        """Wrap a pass-through window.

        Args:
            trace: The shared list this wrapper writes into.
        """
        self._inner = PassThroughDebouncer()

        self._trace = trace

        self.detached: list[ChatId] = []

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Pass the sink straight through.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self._inner.attach(chat_id, sink)

    def detach(self, chat_id: ChatId) -> None:
        """Record the detach and pass it on.

        Args:
            chat_id: The chat to forget.
        """
        self.detached.append(chat_id)

        self._inner.detach(chat_id)

    def add(self, message: ChatMessage) -> None:
        """Record the message and pass it on.

        Args:
            message: The message to put in its sender's window.
        """
        self._trace.append("debounce")

        self._inner.add(message)


class CrashingIntake:
    """An intake runner that raises instead of classifying, to test supervision."""

    def __init__(self, failure: Exception) -> None:
        """Hold what to raise.

        Args:
            failure: The error every call raises.
        """
        self._failure = failure

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Raise rather than classify.

        Args:
            state: The chat as it stood.
            message_ids: The burst's messages.
            hint: The request the rules resolved.

        Returns:
            Never.

        Raises:
            Exception: Always, whatever this runner was built with.
        """
        raise self._failure


class CrashingWorkers:
    """A worker runner that raises on its first run and answers afterwards."""

    def __init__(self, clock: FakeClock, ids: SeededIdGen, failure: Exception) -> None:
        """Hold the clock, the ids and what to raise.

        Args:
            clock: Where time is spent.
            ids: Where a model call id comes from.
            failure: What the first run raises.
        """
        self._inner = FakeWorkerRunner(clock, ids)

        self._failure = failure

        self.runs = 0

    async def fast_take(self, start: StartFastTake) -> str | None:
        """Make no quick take: this double is about the real worker's behaviour.

        Args:
            start: Ignored.

        Returns:
            None, which the actor treats as "nothing to say".
        """
        return None

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Raise on the first run, and answer every run after it.

        Args:
            start: What to run.
            context: What the chat looks like around the request.

        Returns:
            The answer, from the second run on.

        Raises:
            Exception: On the first run only.
        """
        self.runs = self.runs + 1

        if self.runs == 1:
            raise self._failure

        return await self._inner.run(start, context)

    async def aclose(self) -> None:
        """Hold nothing to cancel."""

    def steer(self, steer: SteerWorker, applied: SteerSink) -> None:
        """Pass a steer on to the runner underneath, which is what the protocol asks for.

        Args:
            steer: The request, the runs to reach, and what they should now answer.
            applied: Where a run says it has applied the steer.
        """
        self._inner.steer(steer, applied)


@dataclass(frozen=True)
class Parts:
    """The standard fakes one actor is built from, each kept for a test to read."""

    clock: FakeClock

    gateway: MemoryGateway

    store: MemoryEventStore

    ids: SeededIdGen

    intake: OracleIntake

    workers: FakeWorkerRunner

    slots: SimpleSlotManager

    debouncer: PassThroughDebouncer


def build_parts(
    durations: Mapping[str, float] | None = None,
    hedge_after_s: float = DEFAULT_HEDGE_AFTER_S,
    failures: Mapping[str, tuple[ScriptedFailure, ...]] | None = None,
) -> Parts:
    """Return the standard set of fakes, all on one clock and one id generator.

    Args:
        durations: Per-question worker durations.
        hedge_after_s: How long a quick run may go before a second worker is offered. A test that
            deliberately makes a quick question take much longer than its class allows has to say
            whether it is exercising hedging or something else, because otherwise it exercises
            both and its own subject gets lost in the race.
        failures: Per-question worker failure scripts.

    Returns:
        The parts.
    """
    clock = FakeClock(START)

    ids = SeededIdGen(1)

    parts = Parts(
        clock=clock,
        gateway=MemoryGateway(clock),
        store=MemoryEventStore(),
        ids=ids,
        intake=OracleIntake(ids),
        workers=FakeWorkerRunner(clock, ids, durations, failures),
        slots=SimpleSlotManager(clock, ids, hedge_after_s=hedge_after_s),
        debouncer=PassThroughDebouncer(),
    )

    return parts


def build_config(require_mention: bool = False, min_post_gap_ms: int = NO_GAP_MS) -> ActorConfig:
    """Return the tunables a unit test runs with.

    The post gap is zero by default, so a delivery of several posts needs no virtual time and a
    test can reach ``idle`` without advancing the clock.

    Args:
        require_mention: Whether the chatter gate is on.
        min_post_gap_ms: The pacing between two posts of one delivery.

    Returns:
        The config.
    """
    config = ActorConfig(
        intake=IntakeConfig(require_mention=require_mention),
        outbox=OutboxConfig(min_post_gap_ms=min_post_gap_ms),
    )

    return config


def build_actor(
    parts: Parts,
    store: EventStore | None = None,
    gateway: ChatGateway | None = None,
    intake: IntakeRunner | None = None,
    workers: WorkerRunner | None = None,
    slots: SlotManager | None = None,
    debouncer: Debouncer | None = None,
    config: ActorConfig | None = None,
) -> ChatActor:
    """Return an actor on the given parts, with any collaborator replaced.

    Args:
        parts: The standard fakes.
        store: A store to use instead of the standard one.
        intake: An intake runner to use instead of the standard one.
        workers: A worker runner to use instead of the standard one.
        slots: A slot manager to use instead of the standard one.
        debouncer: A debouncer to use instead of the standard one.
        config: Tunables to use instead of the default ones.

    Returns:
        The actor, not yet started.
    """
    chosen_gateway: ChatGateway = parts.gateway

    if gateway is not None:
        chosen_gateway = gateway

    chosen_store: EventStore = parts.store

    if store is not None:
        chosen_store = store

    chosen_intake: IntakeRunner = parts.intake

    if intake is not None:
        chosen_intake = intake

    chosen_workers: WorkerRunner = parts.workers

    if workers is not None:
        chosen_workers = workers

    chosen_slots: SlotManager = parts.slots

    if slots is not None:
        chosen_slots = slots

    chosen_debouncer: Debouncer = parts.debouncer

    if debouncer is not None:
        chosen_debouncer = debouncer

    chosen_config = build_config()

    if config is not None:
        chosen_config = config

    actor = ChatActor(
        CHAT,
        chosen_store,
        parts.clock,
        parts.ids,
        chosen_gateway,
        chosen_intake,
        chosen_workers,
        chosen_slots,
        chosen_debouncer,
        chosen_config,
    )

    return actor


def say(parts: Parts, actor: ChatActor, user: str, text: str) -> MessageId:
    """Deliver one message and hand it to the actor.

    Args:
        parts: The fakes the chat runs on.
        actor: The actor that owns the chat.
        user: Who is speaking.
        text: What they said.

    Returns:
        The platform id of the delivered message.
    """
    message = parts.gateway.inject(CHAT, make_user_id(user), text)

    actor.submit(Incoming(message=message))

    return message.message_id


async def drain(parts: Parts, actor: ChatActor) -> None:
    """Advance time until the actor has nothing left to do.

    Args:
        parts: The fakes the chat runs on.
        actor: The actor to wait for.
    """
    rounds = 0

    while rounds < MAX_DRAIN_ROUNDS:
        await parts.clock.advance(DRAIN_STEP)

        rounds = rounds + 1

        if actor.failure is not None:
            return

        if actor.quiet() and parts.clock.pending_count() == 0:
            return

    raise AssertionError("the actor never went quiet")


def request_ids_of(actor: ChatActor) -> list[RequestId]:
    """Return the chat's requests in arrival order.

    Args:
        actor: The actor to read.

    Returns:
        The request ids.
    """
    collected: list[RequestId] = []

    for one_request_id in actor.state.request_order:
        collected.append(one_request_id)

    return collected


def index_of_nth(trace: list[str], wanted: str, which: int) -> int:
    """Return the position of the nth occurrence of one entry in a trace.

    Args:
        trace: The recorded entries.
        wanted: The entry to look for.
        which: Which occurrence, counted from one.

    Returns:
        Its index.
    """
    seen = 0

    for one_index in range(len(trace)):
        if trace[one_index] != wanted:
            continue

        seen = seen + 1

        if seen == which:
            return one_index

    raise AssertionError(f"{wanted!r} does not occur {which} times in {trace}")


def events_of_type[EventType: Event](
    events: Sequence[Event], wanted: type[EventType]
) -> list[EventType]:
    """Return every event of one type.

    Args:
        events: The log to filter.
        wanted: The class to keep.

    Returns:
        The matching events, in order.
    """
    collected: list[EventType] = []

    for one_event in events:
        if isinstance(one_event, wanted):
            collected.append(one_event)

    return collected


async def stored_events(parts: Parts) -> list[Event]:
    """Return the chat's whole log.

    Args:
        parts: The fakes the chat runs on.

    Returns:
        The events, in version order.
    """
    rows = await parts.store.read(CHAT)

    collected: list[Event] = []

    for one_row in rows:
        collected.append(one_row.event)

    return collected


async def test_the_append_comes_before_every_effect() -> None:
    """A step writes its events down before it does anything about them."""
    trace: list[str] = []

    parts = build_parts()

    store = WatchedStore(trace, refuses=False)

    slots = WatchedSlots(parts.slots, trace)

    debouncer = WatchedDebouncer(trace)

    actor = build_actor(parts, store=store, slots=slots, debouncer=debouncer)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await drain(parts, actor)

    await actor.aclose()

    await parts.slots.aclose()

    assert trace[0].startswith("append:"), f"an effect ran before the first append: {trace}"

    received_index = trace.index("append:MessageReceived")

    debounce_index = trace.index("debounce")

    assert received_index < debounce_index

    created_index: int | None = None

    for one_index in range(len(trace)):
        if "RequestCreated" in trace[one_index]:
            created_index = one_index

    slot_index = trace.index("slot")

    assert created_index is not None, f"no append carried a RequestCreated: {trace}"

    assert created_index < slot_index, (
        f"the slot was asked for before the request was appended: {trace}"
    )


async def test_a_concurrency_error_stops_the_actor_and_leaves_the_chat_silent() -> None:
    """A refused append is a second writer, so ``run`` re-raises and no effect happened."""
    trace: list[str] = []

    parts = build_parts()

    store = WatchedStore(trace, refuses=True)

    slots = WatchedSlots(parts.slots, trace)

    debouncer = WatchedDebouncer(trace)

    actor = build_actor(parts, store=store, slots=slots, debouncer=debouncer)

    say(parts, actor, ALICE, NVDA_PRICE)

    with pytest.raises(ConcurrencyError):
        await actor.run()

    assert trace == ["append:MessageReceived"], (
        f"an effect ran although the append was refused: {trace}"
    )

    assert actor.version == 0

    assert actor.state.messages == {}

    assert isinstance(actor.failure, ConcurrencyError)

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.live_task_count() == 0


async def test_both_acks_go_out_at_once_when_two_people_ask_together() -> None:
    """A finished delivery asks for the next one in its own step, not when the next input lands."""
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    say(parts, actor, ALICE, LAST_YEAR)

    say(parts, actor, BOB, LAST_YEAR)

    await parts.clock.advance(0.0)

    reactions: list[datetime] = []

    for one_entry in parts.gateway.transcript():
        if one_entry.kind == "reaction":
            reactions.append(one_entry.at)

    assert len(reactions) == 2, "both questions are acked straight away"

    assert reactions == [START, START]

    await drain(parts, actor)

    await actor.aclose()

    await parts.slots.aclose()


async def test_aclose_leaves_no_task_and_no_timer_running() -> None:
    """Every task and every timer is cancelled and awaited, with nothing left anywhere."""
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    say(parts, actor, ALICE, DEEP_QQQ)

    await parts.clock.advance(1.0)

    assert actor.live_task_count() == 1, "the deep worker is still running"

    assert actor.has_pending_wake() is True, "the status line is still owed"

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.live_task_count() == 0

    assert actor.has_pending_wake() is False

    assert actor.pending_wake_at() is None

    assert parts.clock.pending_count() == 0, "a sleeper or timer outlived the actor"

    assert parts.workers.cancelled == [parts.workers.started[0].worker_id]

    assert actor.failure is None


async def test_aclose_is_safe_twice_and_before_the_actor_ever_started() -> None:
    """Closing an actor that never ran, and closing one twice, both do nothing surprising."""
    parts = build_parts()

    never_started = build_actor(parts)

    assert never_started.is_running() is False

    await never_started.aclose()

    assert never_started.live_task_count() == 0

    actor = build_actor(parts)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await drain(parts, actor)

    await actor.aclose()

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.live_task_count() == 0


async def test_starting_twice_runs_one_loop() -> None:
    """A registry that starts an actor it already started does not get a second loop."""
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await drain(parts, actor)

    assert actor.failure is None

    assert len(request_ids_of(actor)) == 1

    events = await stored_events(parts)

    assert actor.version == len(events)

    await actor.aclose()

    await parts.slots.aclose()


async def test_submitting_after_close_is_dropped() -> None:
    """A timer or a scheduler that fires during shutdown cannot wake a closed actor."""
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    await actor.aclose()

    say(parts, actor, ALICE, NVDA_PRICE)

    await parts.clock.advance(1.0)

    assert actor.version == 0

    assert actor.quiet() is True

    await parts.slots.aclose()


async def test_a_worker_that_crashes_becomes_an_internal_failure_and_the_chat_carries_on() -> None:
    """A worker is the one supervised task whose crash the chat survives."""
    parts = build_parts()

    workers = CrashingWorkers(parts.clock, parts.ids, ValueError("the worker fell over"))

    actor = build_actor(parts, workers=workers)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await drain(parts, actor)

    say(parts, actor, BOB, AMD_PRICE)

    await drain(parts, actor)

    assert actor.failure is None, "a worker's crash must not stop the actor"

    events = await stored_events(parts)

    failures = events_of_type(events, WorkerFailed)

    assert len(failures) == 1

    assert failures[0].reason == "internal"

    assert failures[0].will_retry is False, "an internal failure is not worth another attempt"

    first_id = request_ids_of(actor)[0]

    second_id = request_ids_of(actor)[1]

    assert actor.state.requests[first_id].state == RequestState.FAILED

    assert actor.state.requests[second_id].state == RequestState.POSTED

    assert parts.slots.held_count(CHAT) == 0

    await actor.aclose()

    await parts.slots.aclose()


async def test_an_intake_task_that_crashes_stops_the_actor() -> None:
    """Every supervised task that is not a worker takes the actor with it."""
    parts = build_parts()

    boom = RuntimeError("the classifier fell over")

    actor = build_actor(parts, intake=CrashingIntake(boom))

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await parts.clock.advance(1.0)

    assert actor.failure is boom

    assert actor.is_running() is False, "the loop stopped rather than waiting for another input"

    with pytest.raises(RuntimeError, match="classifier fell over"):
        await actor.idle()

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.failure is boom

    assert actor.live_task_count() == 0


async def test_a_delivery_that_crashes_stops_the_actor() -> None:
    """Delivery is not a worker either, so an error the outbox cannot classify is fatal."""
    parts = build_parts()

    actor = build_actor(parts)

    odd = GatewayError("the platform did something unaccountable")

    parts.gateway.fail_next(1, odd)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await parts.clock.advance(1.0)

    assert actor.failure is odd

    assert actor.is_running() is False

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.live_task_count() == 0


async def test_an_input_the_log_contradicts_is_logged_dropped_and_its_slot_returned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A result naming a revision the chat never reached is dropped, not fatal."""
    parts = build_parts()

    trace: list[str] = []

    slots = WatchedSlots(parts.slots, trace)

    actor = build_actor(parts, slots=slots)

    actor.start()

    say(parts, actor, ALICE, LAST_YEAR)

    await parts.clock.advance(0.0)

    started = parts.workers.started[0]

    assert parts.slots.held_count(CHAT) == 1

    impossible = WorkerReported(
        request_id=started.request_id,
        revision=Revision(9),
        worker_id=started.worker_id,
        attempt=1,
        answer="an answer from a revision this chat never reached",
        model_call_id=None,
        tool_calls=(),
    )

    with caplog.at_level("WARNING"):
        actor.submit(impossible)

        await parts.clock.advance(0.0)

    assert actor.dropped_input_count == 1

    assert actor.failure is None

    assert "dropped an input the log contradicts" in caplog.text

    assert CHAT in caplog.text

    assert started.worker_id in slots.released, "a dropped report still gives its slot back"

    assert parts.slots.held_count(CHAT) == 0

    await actor.aclose()

    await parts.slots.aclose()


async def test_a_grant_with_nothing_to_run_gives_the_slot_straight_back() -> None:
    """A slot granted for a request that is not there is released rather than leaked."""
    parts = build_parts()

    trace: list[str] = []

    slots = WatchedSlots(parts.slots, trace)

    actor = build_actor(parts, slots=slots)

    actor.start()

    stranger = make_worker_id("wrk_test_00000001")

    actor.submit(
        SlotGranted(request_id=make_request_id("req_test_0001"), worker_id=stranger, hedge=False)
    )

    await parts.clock.advance(0.0)

    assert slots.released == [stranger]

    assert actor.version == 0, "a grant for nothing appends nothing"

    assert actor.failure is None

    await actor.aclose()

    await parts.slots.aclose()


async def test_a_burst_closed_twice_while_it_is_classified_runs_one_classifier() -> None:
    """The intake effect is keyed by its burst, so a repeat during the run is dropped."""
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    message_id = say(parts, actor, ALICE, LAST_YEAR)

    closed = BurstClosed(user_id=make_user_id(ALICE), message_ids=(message_id,))

    actor.submit(closed)

    actor.submit(closed)

    await drain(parts, actor)

    assert len(parts.intake.decisions) == 1, "one burst, one classification"

    assert len(request_ids_of(actor)) == 1

    assert actor.failure is None

    await actor.aclose()

    await parts.slots.aclose()


async def test_an_amendment_releases_the_old_slot_before_asking_for_the_new_one() -> None:
    """The effects of one step run in the order the step returned them, not in any other.

    The spec's step is "run the effects in order" and nothing else in the suite notices: reversing
    the loop leaves every other test green. With either shipped slot manager the consequence of
    reversing is benign, because a request made while a chat is at its cap stays queued and is
    granted on the release, so this pins the ordering as the discipline it is and as insurance
    against a manager that is less forgiving.
    """
    parts = build_parts()

    trace: list[str] = []

    slots = WatchedSlots(parts.slots, trace)

    actor = build_actor(parts, slots=slots)

    actor.start()

    first_message = say(parts, actor, ALICE, LAST_YEAR)

    await parts.clock.advance(0.5)

    assert parts.slots.held_count(CHAT) == 1, "the first worker should still be running"

    trace.clear()

    amendment = parts.gateway.inject(
        CHAT, make_user_id(ALICE), "make it five years instead", first_message
    )

    actor.submit(Incoming(message=amendment))

    await parts.clock.advance(0.0)

    await drain(parts, actor)

    await actor.aclose()

    await parts.slots.aclose()

    assert "release" in trace, f"the amendment cancelled no worker: {trace}"

    assert "slot" in trace, f"the amendment asked for no slot: {trace}"

    release_index = trace.index("release")

    slot_index = trace.index("slot")

    assert release_index < slot_index, (
        f"the slot was asked for before the old one came back: {trace}"
    )


async def test_cancelling_one_request_leaves_the_other_requests_worker_alone() -> None:
    """Only the named workers are cancelled, which is what keeps a chat's other answers coming."""
    parts = build_parts()

    trace: list[str] = []

    slots = WatchedSlots(parts.slots, trace)

    actor = build_actor(parts, slots=slots)

    actor.start()

    say(parts, actor, ALICE, LAST_YEAR)

    say(parts, actor, BOB, AMD_PRICE)

    await parts.clock.advance(0.5)

    assert actor.live_task_count() == 2

    assert parts.slots.held_count(CHAT) == 2

    say(parts, actor, ALICE, "cancel")

    await parts.clock.advance(0.0)

    assert parts.slots.held_count(CHAT) == 1, (
        "the cancelled worker's slot comes back as the work is thrown away"
    )

    assert slots.released == [parts.workers.started[0].worker_id]

    await drain(parts, actor)

    alice_request_id = request_ids_of(actor)[0]

    bob_request_id = request_ids_of(actor)[1]

    assert actor.state.requests[alice_request_id].state == RequestState.CANCELLED

    assert actor.state.requests[bob_request_id].state == RequestState.POSTED

    alice_worker_id = parts.workers.started[0].worker_id

    assert parts.workers.cancelled == [alice_worker_id]

    await actor.aclose()

    await parts.slots.aclose()


async def test_the_earliest_wake_wins_when_one_step_asks_for_two() -> None:
    """A refusal that wants a shorter wait than the pending deadline moves the timer in."""
    parts = build_parts()

    actor = build_actor(parts)

    parts.gateway.fail_next(1, TransientSendError(1.0))

    actor.start()

    say(parts, actor, ALICE, DEEP_QQQ)

    await parts.clock.advance(0.0)

    assert actor.pending_wake_at() == START + timedelta(seconds=1.0)

    await drain(parts, actor)

    await actor.aclose()

    await parts.slots.aclose()


async def test_a_later_wake_is_ignored_while_an_earlier_one_is_pending() -> None:
    """A refusal that wants a longer wait than the pending deadline leaves the timer alone."""
    parts = build_parts()

    actor = build_actor(parts)

    parts.gateway.fail_next(1, TransientSendError(30.0))

    actor.start()

    say(parts, actor, ALICE, DEEP_QQQ)

    await parts.clock.advance(0.0)

    assert actor.pending_wake_at() == START + timedelta(seconds=3.0), (
        "the status deadline was already set and is the earlier of the two"
    )

    await drain(parts, actor)

    await actor.aclose()

    await parts.slots.aclose()


async def test_idle_returns_once_the_queue_is_empty_and_nothing_is_running() -> None:
    """A chat whose work needs no time at all is finished by the time ``idle`` returns."""
    parts = build_parts(durations={NVDA_PRICE: 0.0})

    actor = build_actor(parts)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await actor.idle()

    assert actor.quiet() is True

    request_id = request_ids_of(actor)[0]

    assert actor.state.requests[request_id].state == RequestState.POSTED

    await actor.aclose()

    await parts.slots.aclose()


async def test_the_worker_is_given_the_recent_messages_in_arrival_order() -> None:
    """A worker's context is the chat around its request, oldest first."""
    parts = build_parts()

    actor = build_actor(parts, config=build_config(require_mention=True))

    actor.start()

    first_id = say(parts, actor, ALICE, "morning all")

    await parts.clock.advance(0.0)

    second_id = say(parts, actor, BOB, "same here")

    await parts.clock.advance(0.0)

    third_id = say(parts, actor, ALICE, f"@rook {NVDA_PRICE}")

    await drain(parts, actor)

    assert len(parts.workers.contexts) == 1

    context = parts.workers.contexts[0]

    assert context.chat_id == CHAT

    carried: list[MessageId] = []

    for one_message in context.recent_messages:
        carried.append(one_message.message_id)

    assert carried == [first_id, second_id, third_id]

    assert len(context.recent_messages) <= CHAT_CONTEXT_MESSAGE_COUNT

    await actor.aclose()

    await parts.slots.aclose()


def test_the_pass_through_debouncer_closes_each_message_into_its_own_burst() -> None:
    """One message in, one closed window out, and nothing at all for a chat it does not serve."""
    received: list[ActorInput] = []

    def sink(actor_input: ActorInput) -> None:
        received.append(actor_input)

    debouncer = PassThroughDebouncer()

    debouncer.attach(CHAT, sink)

    message = make_chat_message(
        message_id="msg_000001",
        chat_id=CHAT,
        sender=ALICE,
        text=NVDA_PRICE,
        reply_to=None,
        received_at=START,
        seq=0,
    )

    debouncer.add(message)

    assert len(received) == 1

    closed = received[0]

    assert isinstance(closed, BurstClosed)

    assert closed.user_id == make_user_id(ALICE)

    assert closed.message_ids == (message.message_id,)

    debouncer.detach(CHAT)

    debouncer.add(message)

    assert len(received) == 1, "a detached chat is handed nothing"


def test_the_actor_reports_the_chat_it_owns() -> None:
    """The chat id is readable, because a registry hands out actors by it."""
    parts = build_parts()

    actor = build_actor(parts)

    assert actor.chat_id == CHAT

    assert actor.version == 0

    assert actor.dropped_input_count == 0

    assert actor.failure is None


def test_the_fakes_implement_the_protocols_the_actor_depends_on() -> None:
    """Each fake is the shape the actor asks for, checked rather than assumed."""
    parts = build_parts()

    assert isinstance(parts.intake, IntakeRunner)

    assert isinstance(parts.workers, WorkerRunner)

    assert isinstance(parts.debouncer, Debouncer)


async def test_a_failing_worker_releases_its_slot_before_the_retry_asks_for_one() -> None:
    """The slot comes back as the input is settled, so a retry never waits on its own slot."""
    parts = build_parts(
        failures={NVDA_PRICE: (ScriptedFailure(reason="rate_limited", retry_after=None),)}
    )

    trace: list[str] = []

    slots = WatchedSlots(parts.slots, trace)

    actor = build_actor(parts, slots=slots)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await drain(parts, actor)

    assert len(parts.workers.started) == 2

    first_worker_id = parts.workers.started[0].worker_id

    second_worker_id = parts.workers.started[1].worker_id

    assert slots.released == [first_worker_id, second_worker_id]

    first_release_index = trace.index("release")

    second_slot_index = index_of_nth(trace, "slot", 2)

    assert first_release_index < second_slot_index, (
        f"the retry asked for a slot before the failed worker gave one back: {trace}"
    )

    request_id = request_ids_of(actor)[0]

    assert actor.state.requests[request_id].state == RequestState.POSTED

    assert parts.slots.held_count(CHAT) == 0

    await actor.aclose()

    await parts.slots.aclose()


async def test_a_confirmation_the_log_contradicts_is_dropped() -> None:
    """A delivery reporting a key the log never intended is a contradiction, not a crash."""
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    say(parts, actor, ALICE, LAST_YEAR)

    await drain(parts, actor)

    version_before = actor.version

    fabricated = make_post_confirmed(
        event_id="evt_test_00000001",
        chat_id=CHAT,
        at=START,
        causation_id=None,
        post_key="req_test_0001:1:full",
        platform_message_id="msg_999999",
    )

    outcome = DeliveryOutcome(confirmations=(fabricated,), halted_by=None)

    actor.submit(DeliveryFinished(outcome=outcome))

    await parts.clock.advance(0.0)

    assert actor.dropped_input_count == 1

    assert actor.failure is None

    assert actor.version == version_before

    await actor.aclose()

    await parts.slots.aclose()


class SlowIntake:
    """A classifier that spends virtual time, so a test can close the actor while it runs."""

    def __init__(self, clock: FakeClock, ids: SeededIdGen, seconds: float) -> None:
        """Hold the clock, the fake it delegates to and how long to take.

        Args:
            clock: Where the time is spent.
            ids: Where the decision's model call id comes from.
            seconds: How long each classification takes.
        """
        self._clock = clock

        self._inner = OracleIntake(ids)

        self._seconds = seconds

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Wait, then classify.

        Args:
            state: The chat as it stood.
            message_ids: The burst's messages.
            hint: The request the rules resolved.

        Returns:
            The decision, once the wait is over.
        """
        await self._clock.sleep(self._seconds)

        return await self._inner.run(state, message_ids, hint)


class QuietProbeSlots:
    """A slot manager that asks the actor whether it is quiet from inside the actor's own step."""

    def __init__(self, inner: SimpleSlotManager) -> None:
        """Wrap one manager.

        Args:
            inner: The manager that really hands out the slots.
        """
        self.inner = inner

        self.actor: ChatActor | None = None

        self.answers: list[bool] = []

    def hedge_later(self, chat_id: ChatId, worker_ids: tuple[WorkerId, ...]) -> None:
        """Do nothing: this probe hands out no slots, so it holds no hedge to move.

        Args:
            chat_id: Ignored.
            worker_ids: Ignored.
        """

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Pass the sink straight through.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self.inner.attach(chat_id, sink)

    def detach(self, chat_id: ChatId) -> None:
        """Pass the detach straight through.

        Args:
            chat_id: The chat to forget.
        """
        self.inner.detach(chat_id)

    def request(
        self, chat_id: ChatId, request_id: RequestId, cost_class: CostClass, delay_s: float
    ) -> None:
        """Ask the actor whether it is quiet, then pass the request on.

        Args:
            chat_id: The chat the request belongs to.
            request_id: The request that wants to run.
            cost_class: What the request will cost.
            delay_s: How long to wait first.
        """
        watched_actor = self.actor

        if watched_actor is not None:
            self.answers.append(watched_actor.quiet())

        self.inner.request(chat_id, request_id, cost_class, delay_s)

    def release(self, chat_id: ChatId, worker_id: WorkerId) -> None:
        """Pass the release straight through.

        Args:
            chat_id: The chat the worker ran in.
            worker_id: The worker whose slot is free.
        """
        self.inner.release(chat_id, worker_id)


async def test_the_actor_is_not_quiet_while_a_step_is_half_done() -> None:
    """An effect runs inside its step, so the actor cannot be quiet while one is running."""
    parts = build_parts()

    slots = QuietProbeSlots(parts.slots)

    actor = build_actor(parts, slots=slots)

    slots.actor = actor

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await drain(parts, actor)

    assert slots.answers == [False], "a step that is asking for a slot is not a quiet actor"

    assert actor.quiet() is True

    assert actor.is_running() is True, "a quiet actor is still running"

    await actor.aclose()

    await parts.slots.aclose()


async def test_aclose_cancels_an_intake_that_is_still_classifying() -> None:
    """A classifier the actor is waiting on is cancelled and awaited like any other task."""
    parts = build_parts()

    actor = build_actor(parts, intake=SlowIntake(parts.clock, parts.ids, 10.0))

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await parts.clock.advance(1.0)

    assert actor.live_task_count() == 1, "the classifier is still running"

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.live_task_count() == 0

    assert parts.clock.pending_count() == 0

    assert actor.failure is None

    assert actor.state.requests == {}


async def test_aclose_cancels_a_delivery_that_is_still_sending() -> None:
    """A delivery paused between two posts is cancelled and awaited, and nothing is left behind."""
    parts = build_parts()

    actor = build_actor(parts, config=build_config(require_mention=True, min_post_gap_ms=5000))

    parts.gateway.fail_next(1, TransientSendError(5.0))

    actor.start()

    say(parts, actor, ALICE, f"@rook {NVDA_PRICE}")

    await parts.clock.advance(2.0)

    assert actor.live_task_count() == 1, "the delivery is parked in its own pacing gap"

    assert len(actor.state.pending_posts) == 2, "the refused ack and the answer are both waiting"

    say(parts, actor, ALICE, "lol")

    await parts.clock.advance(0.0)

    assert actor.live_task_count() == 1, (
        "a step that ran with posts pending must not start a second delivery"
    )

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.live_task_count() == 0

    assert actor.has_pending_wake() is False

    assert parts.clock.pending_count() == 0

    assert actor.failure is None


async def test_a_burst_closed_again_after_it_was_classified_is_classified_again() -> None:
    """The intake key leaves the table with its task, so a late repeat costs one model call."""
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    message_id = say(parts, actor, ALICE, LAST_YEAR)

    await drain(parts, actor)

    decisions_before = len(parts.intake.decisions)

    requests_before = len(request_ids_of(actor))

    posts_before = len(parts.gateway.transcript())

    actor.submit(BurstClosed(user_id=make_user_id(ALICE), message_ids=(message_id,)))

    await drain(parts, actor)

    assert len(parts.intake.decisions) == decisions_before + 1, (
        "the classifier runs again, because nothing in this process remembers the first run"
    )

    assert len(request_ids_of(actor)) == requests_before, "the fold absorbs the second decision"

    assert len(parts.gateway.transcript()) == posts_before, "and the chat hears nothing twice"

    assert actor.failure is None

    await actor.aclose()

    await parts.slots.aclose()


class SlowToDieWorkers:
    """A worker that spends virtual time on its way out, so ``aclose`` is parked awaiting it."""

    def __init__(self, clock: FakeClock, dying_seconds: float) -> None:
        """Hold the clock and how long the worker takes to finish dying.

        Args:
            clock: Where the time is spent.
            dying_seconds: How long the cancellation handler waits before re-raising.
        """
        self._clock = clock

        self._dying_seconds = dying_seconds

        self.cancelled = 0

        self.steers_ignored = 0

    async def fast_take(self, start: StartFastTake) -> str | None:
        """Make no quick take: this double is about the real worker's behaviour.

        Args:
            start: Ignored.

        Returns:
            None, which the actor treats as "nothing to say".
        """
        return None

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Wait to be cancelled, then take a while about it.

        Args:
            start: What to run.
            context: What the chat looks like around the request.

        Returns:
            Never: this worker only ever ends cancelled.

        Raises:
            asyncio.CancelledError: Once its dying wait is over, or interrupted again.
        """
        try:
            await self._clock.sleep(WORKER_LIFETIME_SECONDS)
        except asyncio.CancelledError:
            self.cancelled = self.cancelled + 1

            await self._clock.sleep(self._dying_seconds)

            raise

        raise AssertionError("this worker is only ever cancelled")

    async def aclose(self) -> None:
        """Hold nothing to cancel."""

    def steer(self, steer: SteerWorker, applied: SteerSink) -> None:
        """Ignore a steer: this worker is only ever cancelled, so it reads nothing.

        Args:
            steer: The steer nobody here reads.
            applied: The sink nobody here calls.
        """
        self.steers_ignored = self.steers_ignored + 1


async def test_aclose_passes_on_a_cancellation_aimed_at_its_own_caller() -> None:
    """Closing the actor must not report itself finished when the closer was cancelled."""
    parts = build_parts()

    workers = SlowToDieWorkers(parts.clock, 5.0)

    actor = build_actor(parts, workers=workers)

    actor.start()

    say(parts, actor, ALICE, DEEP_QQQ)

    await parts.clock.advance(1.0)

    assert actor.live_task_count() == 1

    closing = asyncio.create_task(actor.aclose())

    await parts.clock.advance(0.0)

    assert workers.cancelled == 1, "aclose is parked awaiting a worker that is still dying"

    closing.cancel()

    with pytest.raises(asyncio.CancelledError):
        await closing

    assert closing.cancelled() is True

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.live_task_count() == 0

    assert parts.clock.pending_count() == 0


class TwiceCrashingIntake:
    """An intake runner that raises a different error on each call."""

    def __init__(self, failures: tuple[Exception, ...]) -> None:
        """Hold the errors to raise in order.

        Args:
            failures: One error per call, the last repeating.
        """
        self._failures = failures

        self.calls = 0

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Raise this call's error.

        Args:
            state: The chat as it stood.
            message_ids: The burst's messages.
            hint: The request the rules resolved.

        Returns:
            Never.

        Raises:
            Exception: This call's scripted error.
        """
        index = self.calls

        self.calls = self.calls + 1

        last_index = len(self._failures) - 1

        if index > last_index:
            index = last_index

        raise self._failures[index]


async def test_aclose_detaches_from_the_scheduler_and_the_debouncer() -> None:
    """A closed chat stops being served, so its slots and its windows are not leaked."""
    parts = build_parts()

    trace: list[str] = []

    slots = WatchedSlots(parts.slots, trace)

    debouncer = WatchedDebouncer(trace)

    actor = build_actor(parts, slots=slots, debouncer=debouncer)

    actor.start()

    say(parts, actor, ALICE, DEEP_QQQ)

    await parts.clock.advance(1.0)

    assert parts.slots.held_count(CHAT) == 1, "a worker is holding a slot at close time"

    await actor.aclose()

    assert slots.detached == [CHAT]

    assert debouncer.detached == [CHAT]

    assert parts.slots.held_count(CHAT) == 0, "a closed chat holds no slots"

    assert parts.slots.waiting_count() == 0, "and queues nothing"

    parts.slots.request(CHAT, make_request_id("req_test_0002"), "quick", 0.0)

    assert actor.quiet() is True, "a detached chat is granted nothing it could act on"

    await parts.slots.aclose()


async def test_a_retrys_wait_is_handed_to_the_scheduler_and_really_waited() -> None:
    """A platform that asks for thirty seconds gets thirty seconds before the next attempt."""
    parts = build_parts(
        failures={NVDA_PRICE: (ScriptedFailure(reason="rate_limited", retry_after=30.0),)}
    )

    actor = build_actor(parts)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await parts.clock.advance(2.0)

    assert len(parts.workers.started) == 1, "the first attempt has failed"

    assert parts.slots.pending_timer_count() == 1, "its retry is waiting on the clock"

    await parts.clock.advance(27.0)

    assert len(parts.workers.started) == 1, "and has not been granted early"

    await drain(parts, actor)

    assert len(parts.workers.started) == 2

    second_start = parts.workers.started[1]

    assert second_start.attempt == 2

    request_id = request_ids_of(actor)[0]

    assert actor.state.requests[request_id].state == RequestState.POSTED

    await actor.aclose()

    await parts.slots.aclose()


async def test_a_second_wake_is_set_after_the_first_one_has_fired() -> None:
    """A fired timer leaves nothing behind, so the next deadline is not swallowed as older.

    The second advance is the quick take's. Part 7.2 gave a deep request a cheap first pass that
    posts at two seconds, before the status line at three, so arming the refusal any earlier would
    refuse the take instead of the status line and this test would be about something else.
    """
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    say(parts, actor, ALICE, DEEP_QQQ)

    await parts.clock.advance(1.0)

    assert actor.pending_wake_at() == START + timedelta(seconds=3.0)

    await parts.clock.advance(1.0)

    parts.gateway.fail_next(1, TransientSendError(10.0))

    await parts.clock.advance(1.0)

    assert actor.has_pending_wake() is True, "the refused status line asked for another wake"

    assert actor.pending_wake_at() == START + timedelta(seconds=13.0)

    status_key = post_key_for(request_ids_of(actor)[0], 1, "status")

    assert status_key in actor.state.pending_posts, "the status line has not gone out yet"

    await parts.clock.advance(11.0)

    assert status_key in actor.state.confirmed_posts, "the second wake delivered it"

    await drain(parts, actor)

    await actor.aclose()

    await parts.slots.aclose()


async def test_nothing_further_is_acted_on_once_the_actor_has_stopped() -> None:
    """A fatal failure stops the chat, so a message that arrives afterwards changes nothing."""
    parts = build_parts()

    boom = RuntimeError("the classifier fell over")

    actor = build_actor(parts, intake=CrashingIntake(boom))

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await parts.clock.advance(1.0)

    assert actor.failure is boom

    version_after_the_failure = actor.version

    posts_after_the_failure = len(parts.gateway.transcript())

    say(parts, actor, BOB, AMD_PRICE)

    await parts.clock.advance(1.0)

    assert actor.version == version_after_the_failure, "a stopped actor appends nothing"

    assert len(parts.gateway.transcript()) == posts_after_the_failure + 1, (
        "the gateway recorded the delivery of bob's message and nothing of ours"
    )

    await actor.aclose()

    await parts.slots.aclose()


async def test_the_first_failure_is_the_one_the_actor_keeps() -> None:
    """The cause of death is the first thing that went wrong, not the last."""
    parts = build_parts()

    first_boom = RuntimeError("the classifier fell over")

    second_boom = RuntimeError("and then it fell over differently")

    intake = TwiceCrashingIntake((first_boom, second_boom))

    actor = build_actor(parts, intake=intake)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    say(parts, actor, BOB, AMD_PRICE)

    await parts.clock.advance(1.0)

    assert intake.calls == 2, "both bursts reached the classifier before either failure landed"

    assert actor.failure is first_boom

    await actor.aclose()

    await parts.slots.aclose()

    assert actor.failure is first_boom


async def test_the_worker_context_keeps_the_newest_messages_not_the_oldest() -> None:
    """A chat longer than the window hands its worker the last twenty messages, oldest first."""
    parts = build_parts()

    actor = build_actor(parts, config=build_config(require_mention=True))

    actor.start()

    chatter_ids: list[MessageId] = []

    for one_index in range(24):
        chatter_ids.append(say(parts, actor, BOB, f"chatter number {one_index}"))

    question_id = say(parts, actor, ALICE, f"@rook {NVDA_PRICE}")

    await drain(parts, actor)

    assert len(parts.workers.contexts) == 1

    context = parts.workers.contexts[0]

    assert len(context.recent_messages) == 20

    carried: list[MessageId] = []

    for one_message in context.recent_messages:
        carried.append(one_message.message_id)

    expected = [*chatter_ids[-19:], question_id]

    assert carried == expected, "the window keeps the newest messages, in arrival order"

    await actor.aclose()

    await parts.slots.aclose()


async def test_a_step_in_flight_finishes_and_nothing_behind_it_is_acted_on() -> None:
    """A task that dies mid-step lets that step finish and stops everything queued behind it.

    The slow append parks the loop inside one step long enough for the classifier to crash, with
    two perfectly good bursts still queued. The parked step is appended; the two behind it are not.
    """
    parts = build_parts()

    trace: list[str] = []

    store = WatchedStore(trace, refuses=False, clock=parts.clock, slow_after=4, slow_seconds=5.0)

    boom = RuntimeError("the classifier fell over")

    actor = build_actor(parts, store=store, intake=CrashingIntake(boom))

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    say(parts, actor, BOB, AMD_PRICE)

    say(parts, actor, CAROL, TSM_PRICE)

    await parts.clock.advance(10.0)

    assert actor.failure is boom

    assert actor.version == 5, f"the loop appended after the failure was recorded: {trace}"

    await actor.aclose()

    await parts.slots.aclose()


NARROW_NVDA = "make that the NVDA close price please"

SWITCH_TO_AMD = "actually make it the price of AMD"

STEERABLE_RUN_SECONDS = 30.0

NO_HEDGING_HERE = 600.0
"""A hedge threshold these steering tests will never reach, which is the point.

They make a quick question take thirty seconds, which is exactly what part 7.2's hedge is for, so
with the real threshold a hedge starts at ten, runs the amended spec, finishes before the steered
original and gets its answer cancelled. That is the hedge working. It is also a different test
from the one these are, so they say so here rather than losing their own subject to the race.
"""

FINISHES_BEFORE_THE_PUSHED_HEDGE = 14.0
"""Long enough to be hedged at ten, short enough to be done before a hedge pushed to sixteen."""

PAST_THE_THRESHOLD_SECONDS = 6.0


def say_in_reply(
    parts: Parts, actor: ChatActor, user: str, text: str, reply_to: MessageId
) -> MessageId:
    """Deliver one message that quotes an earlier one and hand it to the actor.

    Args:
        parts: The fakes the chat runs on.
        actor: The actor that owns the chat.
        user: Who is speaking.
        text: What they said.
        reply_to: The message they replied to, which is how the fake intake finds the target.

    Returns:
        The platform id of the delivered message.
    """
    message = parts.gateway.inject(CHAT, make_user_id(user), text, reply_to)

    actor.submit(Incoming(message=message))

    return message.message_id


async def amend_a_long_run(text: str) -> tuple[Parts, list[Event]]:
    """Start a thirty-second run, amend it six seconds in, and return the whole log.

    Args:
        text: What the amendment says, which decides whether it can be steered.

    Returns:
        The fakes and the chat's log.
    """
    parts = build_parts(
        durations={NVDA_PRICE: STEERABLE_RUN_SECONDS}, hedge_after_s=NO_HEDGING_HERE
    )

    actor = build_actor(parts)

    actor.start()

    try:
        asked = say(parts, actor, ALICE, NVDA_PRICE)

        await parts.clock.advance(PAST_THE_THRESHOLD_SECONDS)

        say_in_reply(parts, actor, ALICE, text, asked)

        await drain(parts, actor)
    finally:
        await actor.aclose()

        await parts.slots.aclose()

    log = await stored_events(parts)

    return (parts, log)


async def test_a_steer_reaches_the_running_worker_and_comes_back_as_an_event() -> None:
    """The whole loop: ``decide`` hands the steer over, the run takes it, the chat records it.

    One worker does the work from start to finish, which is what the steer buys, and the answer
    carries the amended question rather than the one the run was started on.
    """
    parts, log = await amend_a_long_run(NARROW_NVDA)

    amendments: list[Event] = []

    steered: list[WorkerSteered] = []

    for one_event in log:
        if isinstance(one_event, RequestAmended):
            amendments.append(one_event)

        if isinstance(one_event, WorkerSteered):
            steered.append(one_event)

    assert len(amendments) == 1

    assert len(steered) == 1, "the steer never came back as an event"

    assert steered[0].revision == 2

    assert len(parts.workers.started) == 1, "the steered request started a second worker"

    assert parts.workers.started[0].worker_id == steered[0].worker_id

    assert parts.workers.cancelled == []

    assert parts.workers.steers_refused == []

    results: list[ResultReady] = []

    for one_event in log:
        if isinstance(one_event, ResultReady):
            results.append(one_event)

    assert len(results) == 1

    assert results[0].revision == 2

    assert NARROW_NVDA in results[0].answer


async def test_a_steered_run_keeps_the_slot_it_is_still_spending() -> None:
    """A steer leaves the run going, so the slot it holds is still spent.

    Giving it back would hand the chat a permit the scheduler never granted, and the run goes on to
    report and release the same slot, so nothing later would notice the extra one.
    """
    parts = build_parts(
        durations={NVDA_PRICE: STEERABLE_RUN_SECONDS}, hedge_after_s=NO_HEDGING_HERE
    )

    trace: list[str] = []

    slots = WatchedSlots(parts.slots, trace)

    actor = build_actor(parts, slots=slots)

    actor.start()

    try:
        asked = say(parts, actor, ALICE, NVDA_PRICE)

        await parts.clock.advance(PAST_THE_THRESHOLD_SECONDS)

        say_in_reply(parts, actor, ALICE, NARROW_NVDA, asked)

        await parts.clock.advance(0.0)

        log = await stored_events(parts)

        steered: list[WorkerSteered] = []

        for one_event in log:
            if isinstance(one_event, WorkerSteered):
                steered.append(one_event)

        assert len(steered) == 1, "the steer had not landed yet, so this test proves nothing"

        assert slots.released == [], "a steered run gave back the slot it is still spending"

        assert parts.slots.held_count(CHAT) == 1
    finally:
        await actor.aclose()

        await parts.slots.aclose()


async def test_a_restart_cancels_the_run_instead_of_steering_it() -> None:
    """The other half of the effect: a ticker change hands nothing over and cancels the run."""
    parts, log = await amend_a_long_run(SWITCH_TO_AMD)

    for one_event in log:
        assert not isinstance(one_event, WorkerSteered), "a restarted run was steered as well"

    assert len(parts.workers.started) == 2

    assert parts.workers.cancelled == [parts.workers.started[0].worker_id]


async def test_a_steer_for_a_run_that_has_already_ended_is_refused_and_records_nothing() -> None:
    """A steer handed to a run that finished changes nothing, which is the race's other end."""
    parts = build_parts()

    actor = build_actor(parts)

    actor.start()

    try:
        say(parts, actor, ALICE, NVDA_PRICE)

        await drain(parts, actor)

        request_id = actor.state.request_order[0]

        parts.workers.steer(
            SteerWorker(
                request_id=request_id,
                worker_ids=(make_worker_id("wrk-gone"),),
                spec=actor.state.requests[request_id].spec,
                revision=make_revision(2),
            ),
            _never_applied,
        )
    finally:
        await actor.aclose()

        await parts.slots.aclose()

    assert parts.workers.steers_refused == [make_worker_id("wrk-gone")]

    log = await stored_events(parts)

    for one_event in log:
        assert not isinstance(one_event, WorkerSteered)


def _never_applied(worker_id: WorkerId, revision: Revision) -> None:
    """Fail if a steer nobody could have read is reported as applied.

    Args:
        worker_id: The run that claimed to apply it.
        revision: The revision it claimed to move to.
    """
    raise AssertionError(f"worker {worker_id} applied a steer to revision {revision}")


class RaisingFastTakeWorkers:
    """A runner whose quick take blows up, to prove the chat survives it."""

    def __init__(self, clock: FakeClock, ids: SeededIdGen) -> None:
        """Wrap a working runner and break only its fast take.

        Args:
            clock: The clock the real runner spends.
            ids: Where the real runner's call ids come from.
        """
        self._inner = FakeWorkerRunner(clock, ids)

        self.fast_takes_asked = 0

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Run the real worker.

        Args:
            start: The request to run.
            context: What the chat looks like around it.

        Returns:
            Whatever the real runner said.
        """
        reported = await self._inner.run(start, context)

        return reported

    async def fast_take(self, start: StartFastTake) -> str | None:
        """Blow up instead of answering.

        Args:
            start: Ignored.

        Returns:
            Never.

        Raises:
            RuntimeError: Always.
        """
        self.fast_takes_asked = self.fast_takes_asked + 1

        broken_message = "this runner cannot make a quick take"

        raise RuntimeError(broken_message)

    def steer(self, steer: SteerWorker, applied: SteerSink) -> None:
        """Pass a steer to the real runner.

        Args:
            steer: The amendment to hand over.
            applied: Where the runner says it landed.
        """
        self._inner.steer(steer, applied)

    async def aclose(self) -> None:
        """Close the real runner."""
        await self._inner.aclose()


async def test_a_fast_take_that_raises_does_not_kill_the_chat() -> None:
    """The port says a take's failure costs nothing, and that has to include a runner's bug.

    The request is still being answered properly either way; one fewer thing was said in the
    meantime. An actor that died here would turn a nicety into an outage.
    """
    parts = build_parts()

    broken = RaisingFastTakeWorkers(parts.clock, parts.ids)

    actor = build_actor(parts, workers=broken)

    actor.start()

    say(parts, actor, ALICE, DEEP_QQQ)

    try:
        await parts.clock.advance(10.0)

        assert broken.fast_takes_asked == 1, "the take was never attempted"

        assert actor.failure is None, f"the chat died over a quick take: {actor.failure}"
    finally:
        await actor.aclose()

        await parts.slots.aclose()

    posted = [one.text for one in parts.gateway.transcript() if getattr(one, "text", None)]

    quick_takes: list[str] = []

    for one_text in posted:
        if one_text.startswith("Quick take:"):
            quick_takes.append(one_text)

    assert quick_takes == [], "a take that raised still reached the chat"


class SlowAckGateway:
    """A platform whose ack takes time, so a close can land while one is in flight."""

    def __init__(self, inner: MemoryGateway, clock: FakeClock, ack_seconds: float) -> None:
        """Wrap a working gateway and slow only its ack.

        Args:
            inner: The platform that does the delivering and the posting.
            clock: Where the delay is spent, so it is virtual.
            ack_seconds: How long an ack takes.
        """
        self._inner = inner

        self._clock = clock

        self._ack_seconds = ack_seconds

        self.acks_started = 0

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return the real gateway's stream."""
        return self._inner.incoming()

    async def post(self, post: OutgoingPost) -> MessageId:
        """Post through the real gateway.

        Args:
            post: What to send.

        Returns:
            The platform's id.
        """
        return await self._inner.post(post)

    async def react(self, reaction: Reaction) -> None:
        """React through the real gateway.

        Args:
            reaction: The emoji to attach.
        """
        await self._inner.react(reaction)

    async def ack(self, message_id: MessageId) -> None:
        """Take a while, then ack.

        Args:
            message_id: The message to forget.
        """
        self.acks_started = self.acks_started + 1

        await self._clock.sleep(self._ack_seconds)

        await self._inner.ack(message_id)


async def test_closing_waits_for_an_ack_still_in_flight() -> None:
    """An ack task `aclose` does not know about is one that outlives the actor.

    It would then be cancelled by the event loop's own teardown and reported as a task whose
    exception nobody retrieved, in whatever test happened to run next. The acks were missing from
    the supervised set for exactly this reason and got away with it because an in-memory ack
    finishes immediately.
    """
    parts = build_parts()

    slow = SlowAckGateway(parts.gateway, parts.clock, 30.0)

    actor = build_actor(parts, gateway=slow)

    actor.start()

    say(parts, actor, ALICE, NVDA_PRICE)

    await parts.clock.run_until_idle()

    assert slow.acks_started == 1, "the ack was never started"

    await actor.aclose()

    await parts.slots.aclose()


async def test_steering_a_run_pushes_its_hedge_back_so_the_run_is_left_to_finish() -> None:
    """The actor has to tell the scheduler about a steer, and this is what notices if it stops.

    The arithmetic is the whole test. The threshold is ten seconds and the run takes fourteen, so
    without the push-back a hedge starts at ten and the golden-visible cost is a second worker for
    a question that was already being answered. The steer lands at six, so with the push-back the
    hedge is not due until sixteen, by which time the run has reported and releasing its slot has
    cancelled the timer. No hedge is the pass.

    Removing ``hedge_later`` from the actor's steer handler was an inert plant before this test
    existed: every other hedge test drives the slot manager directly, so nothing held the actor to
    making the call.
    """
    parts = build_parts(
        durations={NVDA_PRICE: FINISHES_BEFORE_THE_PUSHED_HEDGE}, hedge_after_s=10.0
    )

    actor = build_actor(parts)

    actor.start()

    try:
        asked = say(parts, actor, ALICE, NVDA_PRICE)

        await parts.clock.advance(PAST_THE_THRESHOLD_SECONDS)

        say_in_reply(parts, actor, ALICE, NARROW_NVDA, asked)

        await drain(parts, actor)
    finally:
        await actor.aclose()

        await parts.slots.aclose()

    log = await stored_events(parts)

    steered: list[WorkerSteered] = []

    hedged: list[WorkerStarted] = []

    for one_event in log:
        if isinstance(one_event, WorkerSteered):
            steered.append(one_event)

        if isinstance(one_event, WorkerStarted) and one_event.hedge:
            hedged.append(one_event)

    assert len(steered) == 1, "the steer never landed, so this test proves nothing"

    assert hedged == [], "the steer did not push the hedge back"


@pytest.mark.asyncio
async def test_a_fresh_actor_reports_nothing_in_flight() -> None:
    """The accessors `quiet` decides by, read one at a time.

    They exist because "not quiet" is not a diagnosis. A crash sweep on CI reported chats that
    were not quiet with **no pending timers**, which rules out a worker sleeping on the clock, and
    telling a stuck worker from a stuck delivery needs the counts separately.
    """
    parts = build_parts()

    actor = build_actor(parts)

    assert not actor.step_in_progress()

    assert actor.inbox_size() == 0

    assert actor.worker_task_count() == 0

    assert actor.intake_task_count() == 0

    assert not actor.delivery_is_live()

    assert actor.quiet()


@pytest.mark.asyncio
async def test_an_actor_with_a_queued_input_reports_its_inbox() -> None:
    """An input that has not been picked up yet is live work, and the inbox is where it shows."""
    parts = build_parts()

    actor = build_actor(parts)

    say(parts, actor, ALICE, LAST_YEAR)

    assert actor.inbox_size() > 0

    assert not actor.quiet()
