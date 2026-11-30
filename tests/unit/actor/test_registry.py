"""ActorRegistry: routing one stream to many chats, lazy actors, failure isolation, shutdown.

The whole file runs on a ``FakeClock``, so the 600 ms burst window every message now waits behind
is advanced through by an exact amount rather than slept on. A version of these tests written
against the wall clock would answer "did the window close" with "depends how loaded the machine
was".
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime

import pytest

from chatagent.actor.chat_actor import (
    ChatActor,
    ChatContext,
    Debouncer,
    InputSink,
    IntakeRunner,
    SlotManager,
    SteerSink,
)
from chatagent.actor.decide import ActorConfig
from chatagent.actor.effects import StartFastTake, StartWorker, SteerWorker
from chatagent.actor.inputs import (
    ActorInput,
    BurstClosed,
    Incoming,
    IntakeResolved,
    WorkerErrored,
    WorkerReported,
)
from chatagent.actor.registry import (
    ActorRegistry,
    ChatCollaborators,
    SharedDebouncer,
    SharedSlotManager,
    WindowedDebouncer,
)
from chatagent.actor.scheduler import PriorityScheduler
from chatagent.actor.slots import (
    DEFAULT_MAX_WORKERS_GLOBAL,
    DEFAULT_MAX_WORKERS_PER_CHAT,
)
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.chat_state import ChatState, empty
from chatagent.domain.errors import StateError
from chatagent.domain.events import Event, PostConfirmed, RequestRequeued
from chatagent.domain.ids import (
    ChatId,
    MessageId,
    RequestId,
    UserId,
    make_chat_id,
    make_user_id,
)
from chatagent.domain.messages import ChatMessage, InboundMessage, OutgoingPost, Reaction
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.rules import DEFAULT_BURST_WINDOW_MS, IntakeConfig
from chatagent.ports.event_store import NEW_CHAT_VERSION, StoredEvent
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.worker_fake import FakeWorkerRunner
from tests.builders import make_chat_message, make_inbound_message, make_message_received

START = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)

CHAT_A: ChatId = make_chat_id("chat-a")

CHAT_B: ChatId = make_chat_id("chat-b")

CHAT_C: ChatId = make_chat_id("chat-c")

ALICE: UserId = make_user_id("alice")

BOB: UserId = make_user_id("bob")

NVDA_PRICE = "what's the price of NVDA?"

AMD_PRICE = "what's the price of AMD?"

TSM_PRICE = "what's the price of TSM?"

EXPLODING_QUESTION = "blow up intake please"

WINDOW_SECONDS = DEFAULT_BURST_WINDOW_MS / 1000.0

FIRST_SEED = 1

SECOND_SEED = 2

DRAIN_STEP_SECONDS = 1.0

MAX_DRAIN_ROUNDS = 400

NOTHING_PENDING = 0

ONLY_THE_WORKER = 1


class CountingWorkers:
    """A worker runner that wraps a real one and counts the shutdowns it is asked for."""

    def __init__(self, inner: FakeWorkerRunner) -> None:
        """Wrap a runner that answers every run this one is asked for.

        Args:
            inner: The runner doing the work.
        """
        self._inner = inner

        self.fast_takes_asked = 0

        self.closes = 0

    async def fast_take(self, start: StartFastTake) -> str | None:
        """Count the take and pass it to the runner underneath.

        Args:
            start: The request, revision and spec to take a pass at.

        Returns:
            Whatever the inner runner said.
        """
        self.fast_takes_asked = self.fast_takes_asked + 1

        text = await self._inner.fast_take(start)

        return text

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Run one worker through the wrapped runner.

        Args:
            start: The run to make.
            context: What the chat looks like around the request.

        Returns:
            Whatever the wrapped runner reported.
        """
        reported = await self._inner.run(start, context)

        return reported

    def steer(self, steer: SteerWorker, applied: SteerSink) -> None:
        """Hand a steer to the wrapped runner.

        Args:
            steer: The amendment to hand over.
            applied: Called when a run really takes it.
        """
        self._inner.steer(steer, applied)

    async def aclose(self) -> None:
        """Count the shutdown the registry asked for."""
        self.closes = self.closes + 1

        await self._inner.aclose()


class ExplodingIntakeError(Exception):
    """What a classifier raises when a test wants one chat's actor to die."""


class ExplodingIntake:
    """A classifier that answers like ``OracleIntake`` until it sees the question that kills it."""

    def __init__(self, inner: OracleIntake) -> None:
        """Wrap a real fake classifier.

        Args:
            inner: The classifier that answers every burst this one does not refuse.
        """
        self._inner = inner

        self.explosions = 0

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Classify one burst, or raise when the burst holds the trigger question.

        Args:
            state: The chat as it stood when the effect was decided.
            message_ids: The burst's messages, in arrival order.
            hint: The request a reply resolved to, which this wrapper passes on.

        Returns:
            Whatever the wrapped classifier decided.

        Raises:
            ExplodingIntakeError: If any message in the burst is the trigger question.
        """
        for one_message_id in message_ids:
            if one_message_id not in state.messages:
                continue

            if state.messages[one_message_id].text != EXPLODING_QUESTION:
                continue

            self.explosions = self.explosions + 1

            raise ExplodingIntakeError(EXPLODING_QUESTION)

        resolved = await self._inner.run(state, message_ids, hint)

        return resolved


class RefusingAcloseError(Exception):
    """What a collaborator raises when a test wants shutdown to meet one that breaks."""


class RefusingDebouncer:
    """A debouncer that works, and then refuses to close."""

    def __init__(self, inner: WindowedDebouncer) -> None:
        """Wrap a working debouncer.

        Args:
            inner: The debouncer that does the collecting.
        """
        self._inner = inner

        self.closed = False

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Attach one chat, exactly as the wrapped debouncer would.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self._inner.attach(chat_id, sink)

    def detach(self, chat_id: ChatId) -> None:
        """Detach one chat, exactly as the wrapped debouncer would.

        Args:
            chat_id: The chat to forget.
        """
        self._inner.detach(chat_id)

    def add(self, message: ChatMessage) -> None:
        """Collect one message, exactly as the wrapped debouncer would.

        Args:
            message: The message to collect.
        """
        self._inner.add(message)

    async def aclose(self) -> None:
        """Refuse to close, after recording that the registry asked.

        Raises:
            RefusingAcloseError: Always.
        """
        self.closed = True

        raise RefusingAcloseError("this debouncer will not close")


class ClosingProbeGateway:
    """A gateway that records whether the stream it handed out was ever closed."""

    def __init__(self, inner: MemoryGateway) -> None:
        """Wrap a working gateway.

        Args:
            inner: The platform that does the delivering and the posting.
        """
        self._inner = inner

        self.stream_was_closed = False

    async def ack(self, message_id: MessageId) -> None:
        """Forget one delivered message, by passing the ack to the gateway underneath.

        Args:
            message_id: The message that is now durably recorded.
        """
        await self._inner.ack(message_id)

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return a stream that sets a flag when it is closed."""
        watched = self._watch(self._inner.incoming())

        return watched

    async def _watch(
        self, inner_stream: AsyncIterator[InboundMessage]
    ) -> AsyncIterator[InboundMessage]:
        """Pass every message through, recording the moment this stream is closed.

        Args:
            inner_stream: The platform's own stream.

        Yields:
            Every message the platform delivered.
        """
        try:
            async for one_message in inner_stream:
                yield one_message
        finally:
            self.stream_was_closed = True

    async def post(self, post: OutgoingPost) -> MessageId:
        """Send one post through the wrapped gateway.

        Args:
            post: What to send.

        Returns:
            The platform id of the message.
        """
        message_id = await self._inner.post(post)

        return message_id

    async def react(self, reaction: Reaction) -> None:
        """React through the wrapped gateway.

        Args:
            reaction: The emoji and the message it belongs on.
        """
        await self._inner.react(reaction)


class StreamRefusedError(Exception):
    """What a gateway's stream raises when a test wants the router task itself to die."""


class RaisingStreamGateway:
    """A gateway whose inbound stream raises instead of delivering its first message."""

    def __init__(self, inner: MemoryGateway) -> None:
        """Wrap a working gateway.

        Args:
            inner: The platform that does the posting.
        """
        self._inner = inner

    async def ack(self, message_id: MessageId) -> None:
        """Forget one delivered message, by passing the ack to the gateway underneath.

        Args:
            message_id: The message that is now durably recorded.
        """
        await self._inner.ack(message_id)

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return a stream that raises as soon as it is read."""
        refusing = self._refuse()

        return refusing

    async def _refuse(self) -> AsyncIterator[InboundMessage]:
        """Raise instead of yielding anything.

        Yields:
            Nothing: this stream only ever raises.

        Raises:
            StreamRefusedError: Always, on the first read.
        """
        raise StreamRefusedError("this platform will not be read")

        yield  # pragma: no cover

    async def post(self, post: OutgoingPost) -> MessageId:
        """Send one post through the wrapped gateway.

        Args:
            post: What to send.

        Returns:
            The platform id of the message.
        """
        message_id = await self._inner.post(post)

        return message_id

    async def react(self, reaction: Reaction) -> None:
        """React through the wrapped gateway.

        Args:
            reaction: The emoji and the message it belongs on.
        """
        await self._inner.react(reaction)


class StreamCloseRefusedError(Exception):
    """What a brittle stream raises as it is being finalised."""


class RefusingCloseGateway:
    """A gateway whose stream raises while it is being closed, as a real socket's teardown can."""

    def __init__(self, inner: MemoryGateway) -> None:
        """Wrap a working gateway.

        Args:
            inner: The platform that does the delivering and the posting.
        """
        self._inner = inner

        self.close_was_attempted = False

    async def ack(self, message_id: MessageId) -> None:
        """Forget one delivered message, by passing the ack to the gateway underneath.

        Args:
            message_id: The message that is now durably recorded.
        """
        await self._inner.ack(message_id)

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return a stream that refuses to be closed."""
        watched = self._watch(self._inner.incoming())

        return watched

    async def _watch(
        self, inner_stream: AsyncIterator[InboundMessage]
    ) -> AsyncIterator[InboundMessage]:
        """Pass every message through, and raise when this stream is finalised.

        Args:
            inner_stream: The platform's own stream.

        Yields:
            Every message the platform delivered.

        Raises:
            StreamCloseRefusedError: When the stream is closed.
        """
        try:
            async for one_message in inner_stream:
                yield one_message
        finally:
            self.close_was_attempted = True

            raise StreamCloseRefusedError("this stream will not be closed")

    async def post(self, post: OutgoingPost) -> MessageId:
        """Send one post through the wrapped gateway.

        Args:
            post: What to send.

        Returns:
            The platform id of the message.
        """
        message_id = await self._inner.post(post)

        return message_id

    async def react(self, reaction: Reaction) -> None:
        """React through the wrapped gateway.

        Args:
            reaction: The emoji and the message it belongs on.
        """
        await self._inner.react(reaction)


class BrokenReactionGateway:
    """A gateway whose reactions raise something the outbox does not expect, killing an actor."""

    def __init__(self, inner: MemoryGateway, only_for: ChatId) -> None:
        """Wrap a working gateway, refusing the reactions of one chat.

        Args:
            inner: The platform that does the delivering.
            only_for: The one chat whose reactions are refused.
        """
        self._inner = inner

        self._only_for = only_for

        self.refusals = 0

    async def ack(self, message_id: MessageId) -> None:
        """Forget one delivered message, by passing the ack to the gateway underneath.

        Args:
            message_id: The message that is now durably recorded.
        """
        await self._inner.ack(message_id)

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return the wrapped gateway's stream."""
        stream = self._inner.incoming()

        return stream

    async def post(self, post: OutgoingPost) -> MessageId:
        """Send one post through the wrapped gateway.

        Args:
            post: What to send.

        Returns:
            The platform id of the message.
        """
        message_id = await self._inner.post(post)

        return message_id

    async def react(self, reaction: Reaction) -> None:
        """Refuse one chat's reactions in a way no retry rule covers, and pass the rest on.

        Args:
            reaction: The emoji and the message it belongs on.

        Raises:
            ReactionRefusedError: If the reaction belongs to the refused chat.
        """
        if reaction.chat_id != self._only_for:
            await self._inner.react(reaction)

            return

        self.refusals = self.refusals + 1

        raise ReactionRefusedError("this platform will not react")


class ReactionRefusedError(Exception):
    """What a broken platform raises to stop an actor mid-delivery."""


class RefusingDetachDebouncer:
    """A debouncer that refuses the first few detaches, so one actor's shutdown breaks."""

    def __init__(self, inner: WindowedDebouncer, refusals: int) -> None:
        """Wrap a working debouncer and arm it to refuse.

        Args:
            inner: The debouncer that does the collecting.
            refusals: How many detaches to refuse before behaving.
        """
        self._inner = inner

        self._refusals = refusals

        self.refused = 0

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Attach one chat, exactly as the wrapped debouncer would.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self._inner.attach(chat_id, sink)

    def detach(self, chat_id: ChatId) -> None:
        """Refuse while refusals are armed, and detach properly after that.

        Args:
            chat_id: The chat to forget.

        Raises:
            RefusingAcloseError: While this debouncer still has a refusal armed.
        """
        if self._refusals > 0:
            self._refusals = self._refusals - 1

            self.refused = self.refused + 1

            raise RefusingAcloseError("this debouncer will not let go of that chat")

        self._inner.detach(chat_id)

    def add(self, message: ChatMessage) -> None:
        """Collect one message, exactly as the wrapped debouncer would.

        Args:
            message: The message to collect.
        """
        self._inner.add(message)

    async def aclose(self) -> None:
        """Close the wrapped debouncer."""
        await self._inner.aclose()


class CancellingDetachDebouncer:
    """A debouncer whose first detach raises `CancelledError`, as a cancelled closer would."""

    def __init__(self, inner: WindowedDebouncer) -> None:
        """Wrap a working debouncer and arm one cancellation.

        Args:
            inner: The debouncer that does the collecting.
        """
        self._inner = inner

        self._armed = True

        self.cancelled = 0

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Attach one chat, exactly as the wrapped debouncer would.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self._inner.attach(chat_id, sink)

    def detach(self, chat_id: ChatId) -> None:
        """Raise a cancellation the first time, and detach properly after that.

        Args:
            chat_id: The chat to forget.

        Raises:
            asyncio.CancelledError: The first time this is called.
        """
        if self._armed:
            self._armed = False

            self.cancelled = self.cancelled + 1

            raise asyncio.CancelledError

        self._inner.detach(chat_id)

    def add(self, message: ChatMessage) -> None:
        """Collect one message, exactly as the wrapped debouncer would.

        Args:
            message: The message to collect.
        """
        self._inner.add(message)

    async def aclose(self) -> None:
        """Close the wrapped debouncer."""
        await self._inner.aclose()


def tasks_other_than_this_one() -> list[asyncio.Task[object]]:
    """Return every task on this event loop except the one asking.

    Returns:
        The tasks still alive, which after a clean shutdown is an empty list.
    """
    this_task = asyncio.current_task()

    collected: list[asyncio.Task[object]] = []

    for one_task in asyncio.all_tasks():
        if one_task is this_task:
            continue

        collected.append(one_task)

    return collected


class Harness:
    """One registry on the fakes, with everything a test needs to drive and inspect it."""

    def __init__(
        self,
        seed: int = FIRST_SEED,
        intake: IntakeRunner | None = None,
        global_cap: int = DEFAULT_MAX_WORKERS_GLOBAL,
    ) -> None:
        """Wire a registry over a fresh clock, gateway, store and id generator.

        Args:
            seed: The seed every id in this run comes from.
            intake: A classifier to use instead of the plain fake.
            global_cap: How many workers the whole process may run at once.
        """
        self.clock = FakeClock(START)

        self.gateway = MemoryGateway(self.clock)

        self.store = MemoryEventStore()

        self.ids = SeededIdGen(seed)

        self.fake_intake = OracleIntake(self.ids)

        chosen_intake: IntakeRunner = self.fake_intake

        if intake is not None:
            chosen_intake = intake

        self.workers = FakeWorkerRunner(self.clock, self.ids)

        self.window = ClockDebouncer(self.clock, IntakeConfig())

        self.debouncer = WindowedDebouncer(self.window)

        self.slots = PriorityScheduler(
            self.clock, self.ids, DEFAULT_MAX_WORKERS_PER_CHAT, global_cap
        )

        self.collaborators = ChatCollaborators(
            intake=chosen_intake,
            workers=self.workers,
            slots=self.slots,
            debouncer=self.debouncer,
        )

        self.config = ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig())

        self.registry = self.build_registry()

    def build_registry(self) -> ActorRegistry:
        """Return a registry over this harness's own ports and collaborators."""
        registry = ActorRegistry(
            self.gateway,
            self.store,
            self.clock,
            self.ids,
            self.collaborators,
            self.config,
        )

        return registry

    def say(
        self, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None = None
    ) -> MessageId:
        """Deliver one message through the platform and return its id.

        Args:
            chat_id: The chat it arrived in.
            sender: Who sent it.
            text: What they said.
            reply_to: What they replied to, or None.

        Returns:
            The platform id of the delivered message.
        """
        delivered = self.gateway.inject(chat_id, sender, text, reply_to)

        return delivered.message_id

    async def settle(self) -> int:
        """Advance time until every actor is quiet with nothing scheduled.

        Returns:
            How many rounds of advancing that took.
        """
        rounds = 0

        while rounds < MAX_DRAIN_ROUNDS:
            await self.clock.advance(DRAIN_STEP_SECONDS)

            rounds = rounds + 1

            nothing_is_scheduled = self.clock.pending_count() == NOTHING_PENDING

            if self.registry.quiet() and nothing_is_scheduled:
                return rounds

        return rounds

    async def aclose(self) -> None:
        """Close the registry this harness built."""
        await self.registry.aclose()

    def posted_texts(self, chat_id: ChatId) -> list[str]:
        """Return the text of every post the bot sent in one chat.

        Args:
            chat_id: The chat to read.

        Returns:
            One entry per post, in transcript order.
        """
        collected: list[str] = []

        for one_entry in self.gateway.transcript():
            if one_entry.chat_id != chat_id:
                continue

            if one_entry.kind != "post":
                continue

            collected.append(one_entry.text)

        return collected


def test_the_wiring_satisfies_the_protocols_the_actor_depends_on() -> None:
    """The actor asks for a Debouncer and a SlotManager; the registry asks for closeable ones."""
    harness = Harness()

    assert isinstance(harness.debouncer, Debouncer)

    assert isinstance(harness.debouncer, SharedDebouncer)

    assert isinstance(harness.slots, SlotManager)

    assert isinstance(harness.slots, SharedSlotManager)


async def test_a_message_creates_its_chat_s_actor_and_is_answered() -> None:
    """One question through the gateway becomes an ack and an answer, with nobody told to submit."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    rounds = await harness.settle()

    assert rounds < MAX_DRAIN_ROUNDS

    assert harness.registry.actor_count() == 1

    assert harness.registry.chat_ids() == (CHAT_A,)

    assert harness.registry.routed_message_count() == 1

    texts = harness.posted_texts(CHAT_A)

    assert len(texts) == 1

    assert NVDA_PRICE in texts[0]

    await harness.aclose()


async def test_two_chats_get_two_actors_and_one_chat_gets_one() -> None:
    """The stream carries every chat, so the router is what keeps one actor per chat."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.settle()

    harness.say(CHAT_A, ALICE, "what's the price of TSM?")

    await harness.settle()

    assert harness.registry.actor_count() == 2

    assert harness.registry.chat_ids() == (CHAT_A, CHAT_B)

    assert harness.registry.routed_message_count() == 3

    actor_a = harness.registry.actor_for(CHAT_A)

    assert actor_a is not None

    assert len(actor_a.state.requests) == 2, "both of chat A's questions went to one actor"

    await harness.aclose()


async def test_the_registry_lists_its_chats_in_the_order_it_first_saw_them() -> None:
    """First-seen order is not name order, and both listings promise the first of the two.

    ``multi.py`` renders a scenario's golden one chat at a time in ``chat_ids`` order, so the
    order here is the order a reader of those files sees. Chat B speaks first and sorts second,
    which is what tells the two orders apart: everywhere else in this file the chat that speaks
    first is also the one whose name sorts first.
    """
    harness = Harness()

    exploding = ExplodingIntake(harness.fake_intake)

    harness.collaborators = ChatCollaborators(
        intake=exploding,
        workers=harness.workers,
        slots=harness.slots,
        debouncer=harness.debouncer,
    )

    harness.registry = harness.build_registry()

    harness.registry.start()

    harness.say(CHAT_B, BOB, EXPLODING_QUESTION)

    await harness.clock.advance(WINDOW_SECONDS)

    harness.say(CHAT_A, ALICE, EXPLODING_QUESTION)

    await harness.settle()

    assert harness.registry.chat_ids() == (CHAT_B, CHAT_A)

    assert harness.registry.failed_chat_ids() == (CHAT_B, CHAT_A)

    await harness.aclose()


async def test_an_unknown_chat_has_no_actor() -> None:
    """Actors are created by traffic, so a chat nobody has spoken in has none."""
    harness = Harness()

    harness.registry.start()

    assert harness.registry.actor_for(CHAT_C) is None

    assert harness.registry.actor_count() == 0

    await harness.aclose()


async def test_starting_twice_runs_one_router() -> None:
    """Two routers would split one stream and could build two actors for one chat, so start once.

    Four messages across two chats is what makes the second router visible: two consumers of one
    queue can both reach ``_build_actor`` for the same chat across its ``await``, and the second
    actor replaces the first in the table — which leaves a running loop nobody will ever close.
    """
    harness = Harness()

    harness.registry.start()

    assert harness.registry.is_running()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.clock.advance(WINDOW_SECONDS)

    harness.say(CHAT_A, ALICE, "what's the price of TSM?")

    harness.say(CHAT_B, BOB, "what's the price of AAPL?")

    await harness.settle()

    assert harness.registry.routed_message_count() == 4

    assert harness.registry.actor_count() == 2

    assert harness.registry.failed_chat_ids() == ()

    assert len(harness.posted_texts(CHAT_A)) == 2

    assert len(harness.posted_texts(CHAT_B)) == 2

    await harness.aclose()

    assert not harness.registry.is_running()

    assert tasks_other_than_this_one() == [], "a second router would still be reading the stream"


async def test_a_new_actor_folds_the_chat_s_existing_log() -> None:
    """A restart rebuilds the chat: the version carries on and so does the arrival order."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.settle()

    first_actor = harness.registry.actor_for(CHAT_A)

    assert first_actor is not None

    version_before = first_actor.version

    request_count_before = len(first_actor.state.requests)

    await harness.aclose()

    harness.ids = SeededIdGen(SECOND_SEED)

    harness.fake_intake = OracleIntake(harness.ids)

    harness.workers = FakeWorkerRunner(harness.clock, harness.ids)

    harness.window = ClockDebouncer(harness.clock, IntakeConfig())

    harness.debouncer = WindowedDebouncer(harness.window)

    harness.slots = PriorityScheduler(harness.clock, harness.ids)

    harness.collaborators = ChatCollaborators(
        intake=harness.fake_intake,
        workers=harness.workers,
        slots=harness.slots,
        debouncer=harness.debouncer,
    )

    harness.registry = harness.build_registry()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, AMD_PRICE)

    await harness.settle()

    second_actor = harness.registry.actor_for(CHAT_A)

    assert second_actor is not None

    assert second_actor is not first_actor

    assert second_actor.version > version_before, "the second actor appended onto the first's log"

    assert len(second_actor.state.requests) == request_count_before + 1

    assert second_actor.failure is None, "an actor folding from empty would have been fenced here"

    await harness.aclose()


async def test_a_chat_with_no_log_folds_to_an_empty_state() -> None:
    """A chat nobody has spoken in before starts at version zero, which is a fold of nothing."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.clock.run_until_idle()

    actor = harness.registry.actor_for(CHAT_A)

    assert actor is not None

    assert actor.state.request_order == ()

    await harness.settle()

    await harness.aclose()


async def test_one_chat_s_failure_leaves_the_others_running() -> None:
    """A classifier that dies takes its own chat down, answers the other chat, and says which."""
    harness = Harness()

    exploding = ExplodingIntake(harness.fake_intake)

    harness.collaborators = ChatCollaborators(
        intake=exploding,
        workers=harness.workers,
        slots=harness.slots,
        debouncer=harness.debouncer,
    )

    harness.registry = harness.build_registry()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, EXPLODING_QUESTION)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.settle()

    assert exploding.explosions == 1

    assert harness.registry.failed_chat_ids() == (CHAT_A,)

    actor_a = harness.registry.actor_for(CHAT_A)

    assert actor_a is not None

    assert isinstance(actor_a.failure, ExplodingIntakeError)

    assert not actor_a.is_running()

    texts_in_b = harness.posted_texts(CHAT_B)

    assert len(texts_in_b) == 1, "chat B was answered while chat A's actor was dying"

    assert AMD_PRICE in texts_in_b[0]

    actor_b = harness.registry.actor_for(CHAT_B)

    assert actor_b is not None

    assert actor_b.failure is None

    assert actor_b.is_running()

    await harness.aclose()


async def test_a_message_for_a_dead_chat_is_dropped_and_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A chat with no writer left is not pretended to: its messages are logged and counted.

    The counter is for a test to read and the line is for whoever has to find out that a chat
    stopped answering, so the line has to name the chat, the message it dropped and the three
    fields every log line in this house carries.
    """
    harness = Harness()

    exploding = ExplodingIntake(harness.fake_intake)

    harness.collaborators = ChatCollaborators(
        intake=exploding,
        workers=harness.workers,
        slots=harness.slots,
        debouncer=harness.debouncer,
    )

    harness.registry = harness.build_registry()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, EXPLODING_QUESTION)

    await harness.settle()

    assert harness.registry.routed_message_count() == 1

    assert harness.registry.dropped_message_count() == 0

    dropped_message_id = harness.say(CHAT_A, ALICE, NVDA_PRICE)

    with caplog.at_level("WARNING"):
        await harness.settle()

    assert harness.registry.dropped_message_count() == 1

    assert harness.registry.routed_message_count() == 1

    assert harness.posted_texts(CHAT_A) == []

    assert "dropped a message for a chat whose actor has stopped" in caplog.text

    assert CHAT_A in caplog.text

    assert dropped_message_id in caplog.text

    assert "request_id=-" in caplog.text

    assert "revision=-" in caplog.text

    await harness.aclose()


async def test_aclose_leaves_no_task_no_timer_and_no_window() -> None:
    """The bar part 4.3 set for one actor, held for every chat at once."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, "deep dive on QQQ holdings")

    await harness.clock.run_until_idle()

    await harness.clock.advance(WINDOW_SECONDS)

    await harness.clock.advance(1.0)

    assert harness.registry.actor_count() == 2

    await harness.aclose()

    assert harness.registry.shutdown_failures() == ()

    assert harness.clock.pending_count() == NOTHING_PENDING

    assert harness.window.open_window_count() == 0

    assert harness.slots.pending_timer_count() == 0

    assert not harness.registry.is_running()

    for one_chat_id in harness.registry.chat_ids():
        one_actor = harness.registry.actor_for(one_chat_id)

        assert one_actor is not None

        assert one_actor.live_task_count() == NOTHING_PENDING

        assert not one_actor.is_running()

        assert not one_actor.has_pending_wake()

    assert tasks_other_than_this_one() == [], "the router and every actor loop are gone"


async def test_aclose_cancels_a_window_that_was_still_collecting() -> None:
    """Shutdown in the middle of a burst leaves neither the window nor its timer behind."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, "how did NVDA do")

    await harness.clock.run_until_idle()

    assert harness.window.open_window_count() == 1

    await harness.aclose()

    assert harness.window.open_window_count() == 0

    assert harness.clock.pending_count() == NOTHING_PENDING


async def test_aclose_twice_is_not_an_error() -> None:
    """A registry closed on the way out of a failed test is closed again by its own teardown."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.settle()

    await harness.aclose()

    await harness.aclose()

    assert harness.registry.shutdown_failures() == ()


async def test_closing_a_registry_that_never_started_is_not_an_error() -> None:
    """There is no router and no stream to close, and nothing should go looking for one."""
    harness = Harness()

    await harness.aclose()

    assert harness.registry.shutdown_failures() == ()

    assert harness.registry.actor_count() == 0


async def test_a_collaborator_that_refuses_to_close_does_not_stop_the_shutdown() -> None:
    """One broken shutdown is kept and reported; everything after it is still closed."""
    harness = Harness()

    refusing = RefusingDebouncer(harness.debouncer)

    harness.collaborators = ChatCollaborators(
        intake=harness.fake_intake,
        workers=harness.workers,
        slots=harness.slots,
        debouncer=refusing,
    )

    harness.registry = harness.build_registry()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.settle()

    harness.slots.request(CHAT_C, harness.ids.new_request_id(), "quick", 30.0)

    assert harness.slots.pending_timer_count() == 1, (
        "a delay armed for a chat with no actor, which no detach can reach"
    )

    await harness.aclose()

    assert refusing.closed, "the registry did ask it to close"

    failures = harness.registry.shutdown_failures()

    assert len(failures) == 1

    assert isinstance(failures[0], RefusingAcloseError)

    assert harness.slots.pending_timer_count() == 0, "the slot manager was closed anyway"

    for one_chat_id in harness.registry.chat_ids():
        one_actor = harness.registry.actor_for(one_chat_id)

        assert one_actor is not None

        assert not one_actor.is_running(), "and every actor was closed before either of them"


async def test_the_real_window_holds_a_message_back_for_its_six_hundred_milliseconds() -> None:
    """The registry runs the sliding window, not part 4.3's pass-through, which the delay shows."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.clock.run_until_idle()

    actor = harness.registry.actor_for(CHAT_A)

    assert actor is not None

    assert actor.state.request_order == (), "nothing is classified while the window is open"

    await harness.clock.advance(WINDOW_SECONDS)

    assert len(actor.state.request_order) == 1, "and the window closed exactly on its deadline"

    await harness.settle()

    await harness.aclose()


async def test_three_messages_in_one_window_become_one_request() -> None:
    """The window is wired end to end: three lines through the gateway are one question."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, "how did NVDA do")

    await harness.clock.advance(0.2)

    harness.say(CHAT_A, ALICE, "last year")

    await harness.clock.advance(0.2)

    harness.say(CHAT_A, ALICE, "versus AMD")

    await harness.settle()

    actor = harness.registry.actor_for(CHAT_A)

    assert actor is not None

    assert len(actor.state.request_order) == 1

    only_request_id = actor.state.request_order[0]

    question = actor.state.requests[only_request_id].spec.question

    assert question == "how did NVDA do last year versus AMD"

    await harness.aclose()


async def test_the_windowed_debouncer_hands_a_burst_over_with_its_sender() -> None:
    """A ``ClosedBurst`` becomes a ``BurstClosed`` here, and both of its fields have to survive.

    The sender is what ``BurstCollected`` records as the member who asked. Nothing downstream
    reads it back, so a sender dropped in this one translation is a log that quietly attributes
    one member's question to another.
    """
    clock = FakeClock(START)

    window = ClockDebouncer(clock, IntakeConfig())

    debouncer = WindowedDebouncer(window)

    delivered: list[ActorInput] = []

    debouncer.attach(CHAT_A, delivered.append)

    from_alice = make_chat_message(
        message_id="msg_000001",
        chat_id=CHAT_A,
        sender=ALICE,
        text=NVDA_PRICE,
        reply_to=None,
        received_at=START,
        seq=0,
    )

    from_bob = make_chat_message(
        message_id="msg_000002",
        chat_id=CHAT_A,
        sender=BOB,
        text=AMD_PRICE,
        reply_to=None,
        received_at=START,
        seq=1,
    )

    debouncer.add(from_alice)

    debouncer.add(from_bob)

    await clock.advance(WINDOW_SECONDS)

    assert len(delivered) == 2, "two senders are two windows, and both of them closed"

    alice_burst = delivered[0]

    assert isinstance(alice_burst, BurstClosed)

    assert alice_burst.user_id == ALICE

    assert alice_burst.message_ids == (from_alice.message_id,)

    bob_burst = delivered[1]

    assert isinstance(bob_burst, BurstClosed)

    assert bob_burst.user_id == BOB

    assert bob_burst.message_ids == (from_bob.message_id,)

    await debouncer.aclose()


async def test_the_registry_is_not_quiet_while_any_of_its_chats_has_work() -> None:
    """``quiet`` is what a drain waits on, so the last chat's queued input has to hold it open.

    A drain that believes a run is finished while a chat still has an input queued stops one
    advance too early, and what the scenario then renders depends on how far the loop happened to
    get. The second chat is the one that matters: a check that looks at only the first would be
    answered by a chat that really is idle.
    """
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.settle()

    assert harness.registry.quiet()

    actor_b = harness.registry.actor_for(CHAT_B)

    assert actor_b is not None

    late = make_inbound_message(
        message_id="msg_000099",
        chat_id=CHAT_B,
        sender=BOB,
        text="what's the price of TSM?",
        reply_to=None,
        received_at=harness.clock.now(),
    )

    actor_b.submit(Incoming(message=late))

    assert not harness.registry.quiet(), "chat B has an input nobody has looked at yet"

    await harness.settle()

    assert harness.registry.quiet()

    await harness.aclose()


async def test_the_registry_reports_it_is_not_running_before_it_starts() -> None:
    """A registry that was never started has no router, which is not the same as a stopped one."""
    harness = Harness()

    assert not harness.registry.is_running()

    assert harness.registry.quiet()

    await harness.aclose()


def test_the_collaborators_are_shared_rather_than_built_per_chat() -> None:
    """The part brief calls this argument ``factories``; the four of them are one object each.

    Every actor the registry builds is handed the same four, which is what makes a scheduler that
    spans chats and a window keyed by (chat, sender) possible at all.
    """
    harness = Harness()

    assert harness.collaborators.debouncer is harness.debouncer

    assert harness.collaborators.slots is harness.slots

    assert harness.collaborators.intake is harness.fake_intake

    assert harness.collaborators.workers is harness.workers


async def test_every_actor_the_registry_built_is_a_chat_actor() -> None:
    """The registry builds the real actor rather than wrapping it, so nothing is shadowed here."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.settle()

    actor = harness.registry.actor_for(CHAT_A)

    assert isinstance(actor, ChatActor)

    assert actor.chat_id == CHAT_A

    await harness.aclose()


async def test_an_actor_that_refuses_to_close_does_not_stop_the_others() -> None:
    """One chat breaking on the way down leaves the other chats and the collaborators closed.

    The failure is injected through the debouncer's ``detach``, which is the first thing
    ``ChatActor.aclose`` calls: the actor's own shutdown swallows every task failure by design, so
    a collaborator is the only place a close can be made to raise. That leaves the broken actor's
    loop running, which this test closes itself at the end rather than leaving for the guard.
    """
    harness = Harness()

    refusing = RefusingDetachDebouncer(harness.debouncer, refusals=1)

    harness.collaborators = ChatCollaborators(
        intake=harness.fake_intake,
        workers=harness.workers,
        slots=harness.slots,
        debouncer=refusing,
    )

    harness.registry = harness.build_registry()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.settle()

    harness.slots.request(CHAT_C, harness.ids.new_request_id(), "quick", 30.0)

    await harness.aclose()

    assert refusing.refused == 1

    failures = harness.registry.shutdown_failures()

    assert len(failures) == 1

    assert isinstance(failures[0], RefusingAcloseError)

    actor_b = harness.registry.actor_for(CHAT_B)

    assert actor_b is not None

    assert not actor_b.is_running(), "the chat after the broken one was still closed"

    assert harness.slots.pending_timer_count() == 0, "and so were the shared collaborators"

    actor_a = harness.registry.actor_for(CHAT_A)

    assert actor_a is not None

    assert actor_a.is_running(), "the broken shutdown really did leave its own loop running"

    await actor_a.aclose()

    assert tasks_other_than_this_one() == []


async def test_aclose_closes_the_platform_stream_it_opened() -> None:
    """The router is cancelled while suspended on the stream, so somebody has to close it."""
    inner = MemoryGateway(FakeClock(START))

    probe = ClosingProbeGateway(inner)

    harness = Harness()

    harness.gateway = inner

    registry = ActorRegistry(
        probe,
        harness.store,
        harness.clock,
        harness.ids,
        harness.collaborators,
        harness.config,
    )

    registry.start()

    await harness.clock.run_until_idle()

    assert not probe.stream_was_closed

    await registry.aclose()

    assert probe.stream_was_closed

    assert tasks_other_than_this_one() == []


BLOCK_FOREVER = "block"

RAISE_AT_ONCE = "raise"

SLOW_TO_DIE = "slow-to-die"

DYING_SECONDS = 5.0


class ReadRefusedError(Exception):
    """What a store raises when a test wants the router task itself to die."""


class ScriptedReadStore:
    """A store whose ``read`` misbehaves to a script, which is where the router's one await is.

    Reading the log is the only thing the router awaits, so it is the only lever a test has on
    *where* the router is when it is cancelled. The three scripts park it inside a route, kill it
    outright, and make it slow to die.
    """

    def __init__(
        self,
        inner: MemoryEventStore,
        clock: FakeClock,
        script: str,
        only_for: ChatId | None = None,
    ) -> None:
        """Wrap a working store and say how its reads should behave.

        Args:
            inner: The store that holds the events.
            clock: Where a slow death spends its time.
            script: One of ``block``, ``raise`` or ``slow-to-die``.
            only_for: The one chat the script applies to, or None for every chat.
        """
        self._inner = inner

        self._clock = clock

        self._script = script

        self._only_for = only_for

        self._never = asyncio.Event()

        self.reads = 0

        self.deaths = 0

    async def append(self, chat_id: ChatId, events: Sequence[Event], expected_version: int) -> int:
        """Append through the wrapped store.

        Args:
            chat_id: The chat to append to.
            events: The events to store.
            expected_version: The version the caller believes the chat is at.

        Returns:
            The chat's version after the append.
        """
        version = await self._inner.append(chat_id, events, expected_version)

        return version

    async def read(self, chat_id: ChatId, after: int = 0) -> list[StoredEvent]:
        """Misbehave the way this store's script says, instead of reading.

        Args:
            chat_id: The chat that would have been read.
            after: The version to read past.

        Returns:
            Nothing: every script ends in a raise or a cancellation.

        Raises:
            ReadRefusedError: Under the ``raise`` script.
            asyncio.CancelledError: Under the other two, once the caller is cancelled.
        """
        self.reads = self.reads + 1

        chat_is_spared = self._only_for is not None and chat_id != self._only_for

        if chat_is_spared:
            spared = await self._inner.read(chat_id, after)

            return spared

        if self._script == RAISE_AT_ONCE:
            raise ReadRefusedError("this store will not be read")

        if self._script == BLOCK_FOREVER:
            await self._never.wait()

            stored = await self._inner.read(chat_id, after)

            return stored

        try:
            await self._never.wait()
        except asyncio.CancelledError:
            self.deaths = self.deaths + 1

            await self._clock.sleep(DYING_SECONDS)

            raise

        raise AssertionError("a slow-to-die read is only ever cancelled")

    async def version(self, chat_id: ChatId) -> int:
        """Return the wrapped store's version of one chat.

        Args:
            chat_id: The chat to measure.

        Returns:
            Its current version.
        """
        version = await self._inner.version(chat_id)

        return version

    async def chats(self) -> list[ChatId]:
        """Return the wrapped store's chats."""
        chat_ids = await self._inner.chats()

        return chat_ids

    def subscribe(self) -> AsyncIterator[StoredEvent]:
        """Return the wrapped store's subscription."""
        subscription = self._inner.subscribe()

        return subscription


async def test_aclose_closes_a_stream_the_cancelled_router_left_parked() -> None:
    """The one window where closing the stream is the only thing that can close it.

    A router cancelled while it is *awaiting* the next message takes the stream's own suspension
    point with it, so the generator ends either way. Cancelled part way through routing one
    message, it leaves the stream parked on its ``yield``, and only ``aclose`` finalises it.
    """
    harness = Harness()

    probe = ClosingProbeGateway(harness.gateway)

    blocking = ScriptedReadStore(harness.store, harness.clock, BLOCK_FOREVER)

    registry = ActorRegistry(
        probe,
        blocking,
        harness.clock,
        harness.ids,
        harness.collaborators,
        harness.config,
    )

    registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.clock.run_until_idle()

    assert blocking.reads == 1, "the router is parked inside its first route"

    assert registry.actor_count() == 0

    assert not probe.stream_was_closed

    await registry.aclose()

    assert probe.stream_was_closed

    assert tasks_other_than_this_one() == []


async def test_one_chat_s_unreadable_log_leaves_every_other_chat_served() -> None:
    """A read that raises is one chat's failure, not the end of the stream for every chat.

    Reading a chat's log is the one thing routing awaits, so without a guard around each message
    an unreadable or self-contradictory log for one chat would leave the router dead and the whole
    bot deaf, with nothing logged, nothing counted and ``quiet()`` still answering True.
    """
    harness = Harness()

    refusing = ScriptedReadStore(harness.store, harness.clock, RAISE_AT_ONCE, only_for=CHAT_A)

    registry = ActorRegistry(
        harness.gateway,
        refusing,
        harness.clock,
        harness.ids,
        harness.collaborators,
        harness.config,
    )

    registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.clock.advance(WINDOW_SECONDS)

    await harness.clock.advance(5.0)

    assert registry.is_running(), "the router survived the chat it could not read"

    assert registry.failed_chat_ids() == (CHAT_A,)

    routing_failures = registry.routing_failures()

    assert len(routing_failures) == 1

    assert isinstance(routing_failures[0], ReadRefusedError)

    assert registry.actor_for(CHAT_A) is None, "no actor was ever built for the unreadable chat"

    assert registry.dropped_message_count() == 1

    assert registry.routed_message_count() == 1

    texts_in_b = harness.posted_texts(CHAT_B)

    assert len(texts_in_b) == 1, "the chat behind the broken one was answered"

    assert AMD_PRICE in texts_in_b[0]

    harness.say(CHAT_A, ALICE, TSM_PRICE)

    await harness.clock.run_until_idle()

    assert registry.dropped_message_count() == 2, "and the broken chat is not retried for ever"

    assert refusing.reads == 2, "one read for the chat that raised, one for the chat that worked"

    await registry.aclose()

    assert tasks_other_than_this_one() == []


async def test_a_stream_that_raises_is_reported_by_the_shutdown() -> None:
    """The router's own death is kept rather than raised again at whoever is closing down."""
    harness = Harness()

    probe = RaisingStreamGateway(harness.gateway)

    registry = ActorRegistry(
        probe,
        harness.store,
        harness.clock,
        harness.ids,
        harness.collaborators,
        harness.config,
    )

    registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.clock.run_until_idle()

    assert not registry.is_running(), "the stream itself raised, so the router is gone"

    await registry.aclose()

    failures = registry.shutdown_failures()

    assert len(failures) == 1

    assert isinstance(failures[0], StreamRefusedError)

    assert tasks_other_than_this_one() == []


async def test_aclose_passes_on_a_cancellation_aimed_at_its_own_caller() -> None:
    """Closing the registry must not report itself finished when the closer was cancelled.

    Swallowing that cancellation would leave an enclosing timeout waiting for a shutdown that had
    said it was done. The two are told apart by asking which task ended cancelled, which is what
    the shield around the router makes answerable.
    """
    harness = Harness()

    slow = ScriptedReadStore(harness.store, harness.clock, SLOW_TO_DIE)

    registry = ActorRegistry(
        harness.gateway,
        slow,
        harness.clock,
        harness.ids,
        harness.collaborators,
        harness.config,
    )

    registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.clock.run_until_idle()

    assert slow.reads == 1

    closing = asyncio.create_task(registry.aclose())

    await harness.clock.advance(0.0)

    assert slow.deaths == 1, "the shutdown is parked awaiting a router that is still dying"

    closing.cancel()

    with pytest.raises(asyncio.CancelledError):
        await closing

    assert closing.cancelled() is True

    assert registry.is_running(), "the router is still dying, so the handle is still owed"

    await harness.clock.advance(DYING_SECONDS)

    await registry.aclose()

    assert tasks_other_than_this_one() == []

    assert harness.clock.pending_count() == NOTHING_PENDING

    assert not registry.is_running(), "the resumed shutdown really did await the router"


async def test_a_chat_whose_actor_dies_gives_its_slots_back_to_the_others() -> None:
    """The global cap is shared, so a dead chat must not keep charging its slots to every other.

    Chat A's actor dies mid-delivery while its one worker is running, which is the only slot in
    this process. Without the registry letting go of it, chat B's queued question would wait for
    a release that can never come: the only input that returns a slot is a step the dead loop
    will never run.
    """
    harness = Harness(global_cap=1)

    broken = BrokenReactionGateway(harness.gateway, only_for=CHAT_A)

    registry = ActorRegistry(
        broken,
        harness.store,
        harness.clock,
        harness.ids,
        harness.collaborators,
        harness.config,
    )

    registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.clock.advance(WINDOW_SECONDS)

    assert broken.refusals == 1, "chat A's ack is what killed it"

    actor_a = registry.actor_for(CHAT_A)

    assert actor_a is not None

    assert isinstance(actor_a.failure, ReactionRefusedError)

    assert registry.failed_chat_ids() == (CHAT_A,)

    assert harness.slots.held_count(CHAT_A) == 0, "the dead chat is holding nothing"

    await harness.clock.advance(5.0)

    texts_in_b = harness.posted_texts(CHAT_B)

    assert len(texts_in_b) == 1, "chat B got the slot the dead chat had been holding"

    assert AMD_PRICE in texts_in_b[0]

    assert harness.slots.waiting_count() == 0

    await registry.aclose()

    assert tasks_other_than_this_one() == []

    assert harness.clock.pending_count() == NOTHING_PENDING


async def test_a_dead_chat_s_open_burst_window_goes_with_it() -> None:
    """Giving up on a chat takes the window another member was still mid-sentence in.

    The second member's window is open when the first member's ack kills the actor, so this is
    the one state a dropped message cannot stand in for: without the detach the window stays
    armed, fires into a queue nobody reads, and leaves a timer on the clock for ever.
    """
    harness = Harness()

    broken = BrokenReactionGateway(harness.gateway, only_for=CHAT_A)

    registry = ActorRegistry(
        broken,
        harness.store,
        harness.clock,
        harness.ids,
        harness.collaborators,
        harness.config,
    )

    registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.clock.advance(0.5)

    harness.say(CHAT_A, BOB, "and how did it do")

    await harness.clock.run_until_idle()

    assert harness.window.open_window_count() == 2, "both members are mid-window"

    await harness.clock.advance(0.1)

    assert registry.failed_chat_ids() == (CHAT_A,), "alice's ack killed the actor at 0.6 s"

    assert harness.window.open_window_count() == 0, "and bob's open window went with it"

    assert harness.clock.pending_count() == ONLY_THE_WORKER, (
        "the window's timer is gone; what is left is the dead chat's own worker, still spending "
        "its time on the clock until the shutdown cancels it"
    )

    await registry.aclose()

    assert tasks_other_than_this_one() == []


async def test_starting_again_after_closing_does_nothing() -> None:
    """A second stream after shutdown would route into actors that drop what they are handed."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.settle()

    assert harness.registry.routed_message_count() == 1

    await harness.aclose()

    harness.registry.start()

    assert not harness.registry.is_running(), "there is no second router"

    harness.say(CHAT_A, ALICE, AMD_PRICE)

    await harness.clock.run_until_idle()

    assert harness.registry.routed_message_count() == 1, "and nothing counted a lost message"

    assert tasks_other_than_this_one() == []


async def test_the_registry_has_no_actor_loop_left_when_it_has_closed() -> None:
    """Every loop this registry started is one it has seen end."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    harness.say(CHAT_B, BOB, AMD_PRICE)

    await harness.settle()

    assert harness.registry.loop_task_count() == 2

    await harness.aclose()

    assert harness.registry.loop_task_count() == 0

    assert tasks_other_than_this_one() == []


async def test_a_stream_that_refuses_to_close_does_not_abort_the_shutdown() -> None:
    """The stream is the first thing closed, so its failure must not cost the rest its close.

    The router is parked inside a route, which is the one position where the cancellation does
    not finalise the stream itself and ``_close_the_stream`` is the only thing that will. A real
    platform's teardown — unsubscribing from a socket that has already gone — is where a raise
    there comes from, and everything after it in ``aclose`` is what cancels the collaborators'
    timers.
    """
    harness = Harness()

    refusing = RefusingCloseGateway(harness.gateway)

    blocking = ScriptedReadStore(harness.store, harness.clock, BLOCK_FOREVER)

    registry = ActorRegistry(
        refusing,
        blocking,
        harness.clock,
        harness.ids,
        harness.collaborators,
        harness.config,
    )

    registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.clock.run_until_idle()

    assert blocking.reads == 1, "the router is parked inside its first route"

    harness.slots.request(CHAT_C, harness.ids.new_request_id(), "quick", 30.0)

    assert harness.slots.pending_timer_count() == 1

    await registry.aclose()

    assert refusing.close_was_attempted

    failures = registry.shutdown_failures()

    assert len(failures) == 1

    assert isinstance(failures[0], StreamCloseRefusedError)

    assert harness.slots.pending_timer_count() == 0, "the collaborators were closed in spite of it"

    assert harness.clock.pending_count() == NOTHING_PENDING

    assert tasks_other_than_this_one() == []


async def test_restoring_an_actor_that_is_already_running_is_refused() -> None:
    """A state adopted after the loop has taken an input would replace work silently."""
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.settle()

    actor = harness.registry.actor_for(CHAT_A)

    assert actor is not None

    with pytest.raises(StateError, match="already running"):
        actor.restore(empty(CHAT_A))

    assert actor.version > NEW_CHAT_VERSION, "the state it had was left alone"

    await harness.aclose()


async def test_shutting_the_registry_down_closes_the_worker_runner_too() -> None:
    """A runner's tool cache outlives the requests that filled it, so somebody must close it.

    The cache's key names the tool, the arguments and the bucket and not the chat, so one cache
    serves every chat and a per-chat teardown must not cancel its fetches. That leaves the
    registry's own shutdown as the only safe place, and this is the test that it really reaches
    there: before it, the method existed with no caller anywhere under ``src/``.
    """
    harness = Harness()

    counting = CountingWorkers(harness.workers)

    harness.collaborators = ChatCollaborators(
        intake=harness.fake_intake,
        workers=counting,
        slots=harness.slots,
        debouncer=harness.debouncer,
    )

    harness.registry = harness.build_registry()

    assert counting.closes == 0

    await harness.aclose()

    assert counting.closes == 1, "the registry came down without closing the worker runner"


MID_RUN_SECONDS = 5.0
"""How far into a deep run the crash happens: past the start, nowhere near the end.

Settling instead would finish the run, and a finished request is not one a crash can interrupt.
"""


async def stored_event_types(harness: "Harness", chat_id: ChatId) -> list[str]:
    """Return the type name of every event one chat's log holds, oldest first.

    Args:
        harness: The harness whose store to read.
        chat_id: The chat to read.

    Returns:
        The type names, in log order.
    """
    stored = await harness.store.read(chat_id)

    names: list[str] = []

    for one_stored in stored:
        names.append(type(one_stored.event).__name__)

    return names


async def test_a_new_registry_requeues_a_request_the_dead_process_was_running() -> None:
    """Crash recovery end to end: a second registry over the same log finishes the work.

    The first registry is closed while a worker is mid-run, which is what a crash looks like from
    the log's side: a `WorkerStarted` with nothing after it, and a process that will never report.
    A second registry folds that log, and the `Recover` its actor queues is what gets the request
    moving again rather than leaving it RUNNING for ever.
    """
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, "do a deep dive on NVDA's last quarter")

    await harness.clock.advance(WINDOW_SECONDS)

    await harness.clock.run_until_idle()

    await harness.clock.advance(MID_RUN_SECONDS)

    before = await stored_event_types(harness, CHAT_A)

    assert "WorkerStarted" in before, "the test needs a worker running to interrupt"

    assert "ResultReady" not in before, "a deep run should not have finished yet"

    await harness.registry.aclose()

    second = harness.build_registry()

    harness.registry = second

    second.start()

    harness.say(CHAT_A, ALICE, "still there?")

    await harness.clock.advance(WINDOW_SECONDS)

    await harness.settle()

    after = await stored_event_types(harness, CHAT_A)

    assert "RequestRequeued" in after, "the request the dead process was running was not requeued"

    requeued_reasons: list[str] = []

    stored = await harness.store.read(CHAT_A)

    for one_stored in stored:
        if isinstance(one_stored.event, RequestRequeued):
            requeued_reasons.append(one_stored.event.reason)

    assert requeued_reasons == ["crash_recovery"]

    await harness.registry.aclose()


async def test_a_registry_over_an_empty_log_recovers_nothing() -> None:
    """A fresh chat must not pay for a recovery step it has nothing to recover.

    `restore` queues `Recover` only for a log with events in it, so this holds that condition
    rather than trusting it: a chat whose first message has not arrived has no log at all.
    """
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, "what's the price of NVDA?")

    await harness.clock.advance(WINDOW_SECONDS)

    await harness.settle()

    types_seen = await stored_event_types(harness, CHAT_A)

    assert "RequestRequeued" not in types_seen, "a fresh chat recovered something"

    await harness.registry.aclose()


async def test_a_crash_mid_worker_leaves_the_request_running_until_recovery() -> None:
    """Boundary `mid_worker`: the process dies while a worker is spending its time.

    This is the boundary with the most at stake, because the work was started and paid for and the
    log says so. What the log cannot say is that nobody is coming back for it, which is why
    `RequestRequeued` exists and why recovery has to emit one.
    """
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, "do a deep dive on NVDA's last quarter")

    await harness.clock.advance(WINDOW_SECONDS)

    await harness.clock.run_until_idle()

    await harness.clock.advance(MID_RUN_SECONDS)

    mid_run = await stored_event_types(harness, CHAT_A)

    assert "WorkerStarted" in mid_run

    assert "RequestRequeued" not in mid_run, "nothing should be requeued before the crash"

    await harness.registry.aclose()

    second = harness.build_registry()

    harness.registry = second

    second.start()

    recovered = await second.recover_every_chat()

    assert recovered > 0, "recovery built no actors, so nothing could be recovered"

    await harness.settle()

    after = await stored_event_types(harness, CHAT_A)

    assert "RequestRequeued" in after

    await harness.registry.aclose()


async def test_a_crash_mid_delivery_does_not_post_the_same_key_twice() -> None:
    """Boundary `mid_delivery`: the process dies with a post written down and not confirmed.

    The log holds a `PostIntended` and cannot say whether the platform took it. The retry after
    recovery has to reach the **same** post, which is what the gateway's key fence is for, and a
    member seeing one answer twice is the visible form of getting it wrong.
    """
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, "what's the price of NVDA?")

    await harness.clock.advance(WINDOW_SECONDS)

    await harness.settle()

    before = await stored_event_types(harness, CHAT_A)

    assert "PostIntended" in before

    await harness.registry.aclose()

    second = harness.build_registry()

    harness.registry = second

    second.start()

    await second.recover_every_chat()

    await harness.settle()

    stored = await harness.store.read(CHAT_A)

    confirmed_keys: list[str] = []

    for one_stored in stored:
        if isinstance(one_stored.event, PostConfirmed):
            confirmed_keys.append(one_stored.event.post_key)

    assert len(confirmed_keys) == len(set(confirmed_keys)), (
        f"a post key was confirmed twice across the crash: {confirmed_keys}"
    )

    await harness.registry.aclose()


class ProcessLevelFailure(BaseException):
    """A failure that is not an `Exception`, the way the simulation's own `ProcessDied` is not."""


class BaseExceptionIntake:
    """A classifier that dies of something outside the `Exception` hierarchy."""

    def __init__(self, inner: OracleIntake) -> None:
        """Wrap a working classifier.

        Args:
            inner: The classifier every other burst is handed to.
        """
        self._inner = inner

        self.explosions = 0

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Classify one burst, or raise a `BaseException` when the burst holds the trigger.

        Args:
            state: The chat as it stood when the effect was decided.
            message_ids: The burst's messages, in arrival order.
            hint: The request a reply resolved to.
            cancel_candidate_ids: What an open cancel question offered.

        Returns:
            Whatever the wrapped classifier decided.

        Raises:
            ProcessLevelFailure: If any message in the burst is the trigger question.
        """
        for one_message_id in message_ids:
            if one_message_id not in state.messages:
                continue

            if state.messages[one_message_id].text != EXPLODING_QUESTION:
                continue

            self.explosions = self.explosions + 1

            raise ProcessLevelFailure(EXPLODING_QUESTION)

        passed_on = await self._inner.run(state, message_ids, hint)

        return passed_on


@pytest.mark.asyncio
async def test_a_loop_that_dies_of_a_base_exception_is_still_given_up_on() -> None:
    """A chat whose loop dies of a `BaseException` is released, not left holding its slots.

    `_give_up_on` has always been typed for `BaseException` while `_loop_ended` caught only
    `Exception`, so such a loop kept its slots with the registry still routing to it and the event
    loop logged the error from the callback with nothing acting on it. The guard in
    `tests/orphan_tasks.py` fails this test if that report comes back, so no assertion here has to
    name it.

    **Where the failure re-emerges is pinned rather than tolerated.** It comes out of ``aclose``
    and never out of ``settle``, which only advances the clock and never awaits a chat's own
    tasks: measured 30 runs out of 30. Keeping it for ``shutdown_failures`` instead was tried and
    reverted -- the simulation's ``ProcessDied`` inherits `BaseException` so that nothing on the
    way down swallows a dead process, and catching it here stopped the crash sweep counting
    crashes at all.
    """
    harness = Harness()

    exploding = BaseExceptionIntake(harness.fake_intake)

    harness.collaborators = ChatCollaborators(
        intake=exploding,
        workers=harness.workers,
        slots=harness.slots,
        debouncer=harness.debouncer,
    )

    harness.registry = harness.build_registry()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, EXPLODING_QUESTION)

    died_out_of_settle = False

    try:
        await harness.settle()
    except ProcessLevelFailure:
        died_out_of_settle = True

    assert exploding.explosions == 1

    observed = f"raised_out_of_settle={died_out_of_settle}"

    assert harness.registry.failed_chat_ids() == (CHAT_A,), observed

    actor_a = harness.registry.actor_for(CHAT_A)

    assert actor_a is not None

    assert not actor_a.is_running()

    assert not died_out_of_settle, "a chat's death reached the caller out of settle"

    with pytest.raises(ProcessLevelFailure):
        await harness.aclose()

    await harness.aclose()


@pytest.mark.asyncio
async def test_the_registry_hands_back_the_collaborators_it_was_built_with() -> None:
    """The demo's control panel reaches the fake worker through here to change its speed.

    Named for what wants it so nobody mistakes it for part of the decision path, and tested
    because an accessor nothing covers is an accessor nobody knows still works.
    """
    harness = Harness()

    harness.registry = harness.build_registry()

    held = harness.registry.collaborators_for_demo()

    await harness.aclose()

    assert held is harness.collaborators


async def test_a_loop_task_abandoned_before_it_starts_is_not_left_pending() -> None:
    """A loop task created for a recovered chat must be stopped even if it never got a slot.

    ``ChatActor.run`` registers the task it runs in as its first statement, so a task created by
    ``_actor_for_routing`` and never scheduled leaves the actor's own handle as None.
    ``_stop_the_loop`` then returns without cancelling and ``_close_every_actor`` never looks at
    the registry's own handles, so the task starts after its actor was closed, re-attaches, and
    waits on its inbox for the rest of the process. Recovery with the router never started reaches
    that interleaving every run, because nothing on the way down yields before the actors close.
    """
    harness = Harness()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.settle()

    await harness.aclose()

    second = harness.build_registry()

    recovered = await second.recover_every_chat()

    assert recovered == 1

    assert second.loop_task_count() == 1

    await second.aclose()

    assert second.loop_task_count() == 0, "a loop task that never started was left pending"


@pytest.mark.asyncio
async def test_a_cancellation_from_one_actor_s_close_is_passed_on_not_kept() -> None:
    """A cancellation raised while closing a chat belongs to the closer, not to the chat.

    Every other failure on the way down is kept for ``shutdown_failures`` so the rest still
    closes, `BaseException` included. A `CancelledError` is the one that must not be: swallowing it
    would leave an enclosing timeout waiting for a shutdown that had reported itself finished.
    """
    harness = Harness()

    cancelling = CancellingDetachDebouncer(harness.debouncer)

    harness.collaborators = ChatCollaborators(
        intake=harness.fake_intake,
        workers=harness.workers,
        slots=harness.slots,
        debouncer=cancelling,
    )

    harness.registry = harness.build_registry()

    harness.registry.start()

    harness.say(CHAT_A, ALICE, NVDA_PRICE)

    await harness.settle()

    with pytest.raises(asyncio.CancelledError):
        await harness.registry.aclose()

    assert cancelling.cancelled == 1

    assert harness.registry.shutdown_failures() == ()

    await harness.registry.aclose()


@pytest.mark.asyncio
async def test_recovery_decides_a_message_the_dead_process_recorded_but_never_settled() -> None:
    """A `before_append` crash can leave a `MessageReceived` whose `IntakeDecided` never landed.

    Invariant 6 holds that every message the log recorded was decided by intake, so such a log
    breaks it until recovery re-decides that message. `_on_recover` hands every recorded but
    unsettled message back to the debouncer, which is the only way back: `BurstCollected` folds to
    no changes, so the fold keeps no record that a window ever closed. The sweep reaches this shape
    only when scheduling lets it, which is why it is built here directly instead.
    """
    harness = Harness()

    orphan = make_chat_message(
        message_id="msg_000001",
        chat_id=str(CHAT_A),
        sender=str(ALICE),
        text=NVDA_PRICE,
        reply_to=None,
        received_at=START,
        seq=0,
    )

    recorded = make_message_received(
        event_id=str(harness.ids.new_event_id()),
        chat_id=str(CHAT_A),
        at=START,
        causation_id=None,
        message=orphan,
    )

    version = await harness.store.append(CHAT_A, [recorded], 0)

    assert version == 1

    before = await stored_event_types(harness, CHAT_A)

    assert before == ["MessageReceived"], "the log must start as a crash left it"

    registry = harness.build_registry()

    harness.registry = registry

    registry.start()

    recovered = await registry.recover_every_chat()

    assert recovered == 1

    await harness.settle()

    after = await stored_event_types(harness, CHAT_A)

    assert "IntakeDecided" in after, f"recovery never decided the orphaned message: {after}"

    actor_a = registry.actor_for(CHAT_A)

    assert actor_a is not None

    assert orphan.message_id in actor_a.state.settled_messages

    await harness.registry.aclose()
