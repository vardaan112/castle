"""The registry: one router task over the platform's stream, and one actor per chat it reaches.

The gateway hands back every chat's messages on one stream, so one task reads it and routes each
message to the actor for its ``chat_id``, creating that actor the first time a chat is seen. A new
actor folds whatever log the chat already has before it takes an input, so its first append is made
under the version the store is really at; part 9.1 is where recovery grows past that.

**A chat going wrong takes that chat down and nothing else.** Whether its actor stopped or its own
log could not be read, the chat is given up on: the registry lets go of its slots and its burst
windows, drops its messages with a log line, and keeps routing every other chat.

``aclose`` closes everything it started, in order, and keeps going when a step raises: each failure
is kept for ``shutdown_failures``.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Coroutine
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol, cast, runtime_checkable

from chatagent.actor.chat_actor import (
    ChatActor,
    Debouncer,
    InputSink,
    IntakeRunner,
    SlotManager,
    WorkerRunner,
)
from chatagent.actor.decide import ActorConfig
from chatagent.actor.inputs import BurstClosed, Incoming
from chatagent.domain.chat_state import ChatState, fold
from chatagent.domain.events import Event
from chatagent.domain.ids import ChatId
from chatagent.domain.log_fields import MISSING_FIELD
from chatagent.domain.messages import ChatMessage, InboundMessage
from chatagent.intake.debounce import ClockDebouncer, ClosedBurst
from chatagent.ports.clock import Clock
from chatagent.ports.event_store import EventStore
from chatagent.ports.gateway import ChatGateway
from chatagent.ports.ids import IdGen

__all__ = [
    "NOTHING_ROUTED",
    "ActorRegistry",
    "ChatCollaborators",
    "SharedDebouncer",
    "SharedSlotManager",
    "WindowedDebouncer",
]

LOGGER = logging.getLogger(__name__)

NOTHING_ROUTED = 0

NOTHING_ABANDONED = 0


@runtime_checkable
class SharedDebouncer(Debouncer, Protocol):
    """A debouncer that serves every chat, and so has a shutdown of its own to run."""

    async def aclose(self) -> None:
        """Drop whatever is still collecting and cancel every timer it set."""
        ...


@runtime_checkable
class SharedSlotManager(SlotManager, Protocol):
    """A slot manager that serves every chat, and so has a shutdown of its own to run."""

    async def aclose(self) -> None:
        """Cancel every delay timer it set."""
        ...


@dataclass(frozen=True)
class ChatCollaborators:
    """The four collaborators every chat's actor is handed, each one shared across the process.

    The spec calls this argument ``factories``. Nothing here is built per chat: the debouncer and
    the slot manager *must* be one object across chats, because each holds one queue and reaches
    each actor through ``attach``, and intake and the worker runner are services with no per-chat
    state to keep apart.
    """

    intake: IntakeRunner

    workers: WorkerRunner

    slots: SharedSlotManager

    debouncer: SharedDebouncer


def _deliver_as_burst_closed(sink: InputSink, burst: ClosedBurst) -> None:
    """Hand one closed window to a chat's actor as the input it is.

    Args:
        sink: Where that chat's inputs go.
        burst: The window the debouncer closed.
    """
    closed = BurstClosed(user_id=burst.user_id, message_ids=burst.message_ids)

    sink(closed)


class WindowedDebouncer:
    """The actor's ``Debouncer``, backed by the real sliding window in ``intake/debounce.py``.

    It exists for the import layers and for nothing else. ``intake`` sits below ``actor``, so the
    window cannot name ``BurstClosed``; this is the one place a ``ClosedBurst`` becomes one.
    """

    def __init__(self, window: ClockDebouncer) -> None:
        """Wrap one window, which is shared by every chat this debouncer serves.

        Args:
            window: The clock-driven window that does the collecting.
        """
        self._window = window

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Say where one chat's closed windows should be delivered.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self._window.attach(chat_id, partial(_deliver_as_burst_closed, sink))

    def detach(self, chat_id: ChatId) -> None:
        """Stop delivering to one chat, dropping whatever it was still collecting.

        Args:
            chat_id: The chat to forget.
        """
        self._window.detach(chat_id)

    def add(self, message: ChatMessage) -> None:
        """Put one message in its sender's window.

        Args:
            message: The message, already stamped with its position in the chat.
        """
        self._window.add(message)

    async def aclose(self) -> None:
        """Drop every open window and cancel every timer the window set."""
        await self._window.aclose()


class ActorRegistry:
    """One router task over the gateway's stream, and the chat actors it creates and closes."""

    def __init__(
        self,
        gateway: ChatGateway,
        store: EventStore,
        clock: Clock,
        ids: IdGen,
        collaborators: ChatCollaborators,
        config: ActorConfig,
    ) -> None:
        """Build a registry serving no chats yet, with nothing started.

        Args:
            gateway: The platform whose stream is routed and whose posts the actors send.
            store: The log every chat is folded from and appended to.
            clock: The only source of time the actors and the collaborators have.
            ids: Where every id the actors mint comes from.
            collaborators: The four shared collaborators each actor is given.
            config: The tunables every actor decides by.
        """
        self._gateway = gateway

        self._store = store

        self._clock = clock

        self._ids = ids

        self._collaborators = collaborators

        self._config = config

        self._actors: dict[ChatId, ChatActor] = {}

        self._stream: AsyncIterator[InboundMessage] | None = None

        self._router_task: asyncio.Task[None] | None = None

        self._routed_message_count = NOTHING_ROUTED

        self._dropped_message_count = NOTHING_ROUTED

        self._shutdown_failures: list[BaseException] = []

        self._loop_tasks: dict[ChatId, asyncio.Task[None]] = {}

        self._given_up_on: dict[ChatId, BaseException] = {}

        self._closed = False

    def start(self) -> None:
        """Open the platform's stream and route it in a task of its own.

        Calling it twice does nothing the second time, so two routers never split one stream, and
        calling it after ``aclose`` does nothing at all: a second stream would route into actors
        that drop whatever they are handed, and count the loss as delivery.
        """
        if self._closed:
            return

        if self._router_task is not None:
            return

        self._stream = self._gateway.incoming()

        self._router_task = asyncio.create_task(self._route_forever(self._stream))

    def chat_ids(self) -> tuple[ChatId, ...]:
        """Return the chats this registry has made an actor for, in the order it first saw them."""
        collected: list[ChatId] = []

        for one_chat_id in self._actors:
            collected.append(one_chat_id)

        return tuple(collected)

    def actor_count(self) -> int:
        """Return how many chat actors this registry is holding."""
        actor_count = len(self._actors)

        return actor_count

    def actor_for(self, chat_id: ChatId) -> ChatActor | None:
        """Return one chat's actor, or None when no message from that chat has arrived.

        Args:
            chat_id: The chat to look up.

        Returns:
            The actor that owns it, or None.
        """
        actor = self._actors.get(chat_id)

        return actor

    def routed_message_count(self) -> int:
        """Return how many messages reached a live actor."""
        return self._routed_message_count

    def dropped_message_count(self) -> int:
        """Return how many messages arrived for a chat whose actor had already stopped."""
        return self._dropped_message_count

    def failed_chat_ids(self) -> tuple[ChatId, ...]:
        """Return every chat this registry has given up on, in the order it first saw them.

        A chat is given up on when its actor stops with a failure and when routing to it raised
        before an actor could be built, which is why this is not simply a scan of the actors.

        Returns:
            The chat ids, in first-seen order.
        """
        collected: list[ChatId] = []

        for one_chat_id in self._actors:
            one_actor = self._actors[one_chat_id]

            if one_actor.failure is None:
                continue

            collected.append(one_chat_id)

        for one_chat_id in self._given_up_on:
            if one_chat_id in collected:
                continue

            collected.append(one_chat_id)

        return tuple(collected)

    def routing_failures(self) -> tuple[BaseException, ...]:
        """Return what this registry gave up on each chat for, in the order it gave up."""
        collected: list[BaseException] = []

        for one_chat_id in self._given_up_on:
            collected.append(self._given_up_on[one_chat_id])

        return tuple(collected)

    def loop_task_count(self) -> int:
        """Return how many actor loops this registry started and has not yet seen end."""
        task_count = len(self._loop_tasks)

        return task_count

    def shutdown_failures(self) -> tuple[BaseException, ...]:
        """Return whatever raised while this registry was closing, in the order it was collected."""
        return tuple(self._shutdown_failures)

    def is_running(self) -> bool:
        """Report whether the router task is still reading the platform's stream."""
        router_task = self._router_task

        if router_task is None:
            return False

        router_is_live = not router_task.done()

        return router_is_live

    def quiet(self) -> bool:
        """Report whether every actor has nothing left that could run without time passing."""
        for one_chat_id in self._actors:
            one_actor = self._actors[one_chat_id]

            if not one_actor.quiet():
                return False

        everything_is_quiet = True

        return everything_is_quiet

    async def aclose(self) -> None:
        """Stop the router, close every actor, and close the collaborators they shared.

        Nothing raised on the way down stops the rest of it: each failure is kept for
        ``shutdown_failures`` and the next thing is closed anyway. A shutdown that was itself
        cancelled part way through can be resumed by calling this again, because every handle is
        forgotten only once the thing it names has really finished.
        """
        self._closed = True

        await self._stop_the_router()

        await self._close_one_collaborator(self._close_the_stream())

        await self._close_every_actor()

        await self._stop_every_abandoned_loop()

        await self._close_one_collaborator(self._collaborators.debouncer.aclose())

        await self._close_one_collaborator(self._collaborators.slots.aclose())

        await self._close_one_collaborator(self._collaborators.workers.aclose())

    async def _route_forever(self, stream: AsyncIterator[InboundMessage]) -> None:
        """Route every message the platform delivers until this task is cancelled.

        **One message's failure may not end the stream.** Reading a chat's log can raise, and
        folding a log that contradicts itself does, so without this guard one unreadable chat
        would leave the router dead and every other chat deaf with nothing logged and nothing
        counted. The chat that raised is given up on and the next message is routed.

        Args:
            stream: The platform's stream of delivered messages, across every chat.
        """
        async for one_message in stream:
            try:
                await self._route(one_message)
            except Exception as routing_failure:
                self._give_up_on(one_message.chat_id, routing_failure)

                self._drop(one_message, routing_failure)

    async def _route(self, message: InboundMessage) -> None:
        """Hand one message to its chat's actor, creating that actor if this is its first.

        **Whether a chat still has a writer is asked of this registry, not of the actor.** The
        actor records its failure a moment before its loop ends, and the loop ending is what
        releases the chat, so the one message that can arrive inside that moment is queued to a
        loop that will never read it. The known-limits note carries the row.

        Args:
            message: The message the platform delivered.
        """
        given_up_for = self._failure_of(message.chat_id)

        if given_up_for is not None:
            self._drop(message, given_up_for)

            return

        actor = await self._actor_for_routing(message.chat_id)

        actor.submit(Incoming(message=message))

        self._routed_message_count = self._routed_message_count + 1

    def _drop(self, message: InboundMessage, failure: BaseException) -> None:
        """Count and log one message this registry will not act on.

        Args:
            message: The message that arrived.
            failure: What had gone wrong with its chat.
        """
        self._dropped_message_count = self._dropped_message_count + 1

        LOGGER.warning(
            "dropped a message for a chat whose actor has stopped: chat_id=%s request_id=%s "
            "revision=%s message_id=%s reason=%s",
            message.chat_id,
            MISSING_FIELD,
            MISSING_FIELD,
            message.message_id,
            failure,
        )

    def _failure_of(self, chat_id: ChatId) -> BaseException | None:
        """Return what this registry gave up on one chat for, or None when it has not.

        Args:
            chat_id: The chat to look up.

        Returns:
            The failure recorded for it, or None.
        """
        failure = self._given_up_on.get(chat_id)

        return failure

    def collaborators_for_demo(self) -> ChatCollaborators:
        """Return the collaborators this registry hands every actor.

        Named for what wants it: the demo's control panel, which has to reach the fake worker to
        change its speed while a chat is running. Nothing in the decision path uses this.

        Returns:
            The collaborators.
        """
        return self._collaborators

    def _give_up_on(self, chat_id: ChatId, failure: BaseException) -> None:
        """Let go of one chat, once, so what it was holding comes back to the other chats.

        A chat with no live writer must not keep the slots it had been granted: the global cap is
        shared, so a dead chat holding four of sixteen is one chat's failure charged to every
        other chat, which is the thing a registry exists to prevent. Its burst windows and their
        timers go the same way. Both detaches are synchronous, so this is safe to call from a
        task's done callback, and both are idempotent, so calling this twice costs a log line.

        Args:
            chat_id: The chat to let go of.
            failure: What stopped it.
        """
        self._given_up_on.setdefault(chat_id, failure)

        LOGGER.warning(
            "gave up on a chat and released what it held: chat_id=%s request_id=%s revision=%s "
            "reason=%s",
            chat_id,
            MISSING_FIELD,
            MISSING_FIELD,
            failure,
        )

        self._collaborators.slots.detach(chat_id)

        self._collaborators.debouncer.detach(chat_id)

    async def recover_every_chat(self) -> int:
        """Build an actor for every chat the store already holds, so each one recovers.

        Without this, a new registry after a crash recovers a chat only when somebody speaks in it
        again: actors are built on the way to routing a message, so a chat whose request was
        RUNNING when the process died would sit in RUNNING until the next thing anybody said. The
        work was already paid for and nobody is coming to claim it.

        Each actor is built the same way routing builds one, so ``restore`` queues the ``Recover``
        and the loop carries it out. Calling this twice is harmless: a chat that already has an
        actor keeps it.

        Returns:
            How many actors exist after this, which is how many chats the store knows.
        """
        known = await self._store.chats()

        for one_chat_id in sorted(known):
            await self._actor_for_routing(one_chat_id)

        recovered = len(self._actors)

        return recovered

    async def _actor_for_routing(self, chat_id: ChatId) -> ChatActor:
        """Return the actor that owns one chat, building and starting it the first time.

        The loop is started here rather than by ``ChatActor.start`` so that this registry holds
        the task and can be told the moment it ends, which is what makes a dying chat give its
        slots back instead of holding them until shutdown. ``ChatActor.run`` registers the task it
        runs in, so ``aclose`` stops the loop either way.

        Args:
            chat_id: The chat a message arrived in.

        Returns:
            Its actor, already running.
        """
        existing = self._actors.get(chat_id)

        if existing is not None:
            return existing

        actor = await self._build_actor(chat_id)

        self._actors[chat_id] = actor

        loop_task = asyncio.create_task(actor.run())

        self._loop_tasks[chat_id] = loop_task

        loop_task.add_done_callback(partial(self._loop_ended, chat_id))

        return actor

    def _loop_ended(self, chat_id: ChatId, loop_task: asyncio.Task[None]) -> None:
        """Let go of a chat whose loop has ended, reading whatever it raised.

        Reading what the loop ended with is half the point: an exception nobody retrieves is
        reported by the event loop long after the test that caused it has passed. A loop cancelled
        by ``aclose`` raised nothing and is not a chat to give up on. It is read by asking for the
        result rather than by testing ``exception()`` for None, because the loop never returns of
        its own accord and a branch for that outcome would be one no test could reach.

        Every failure but cancellation is caught, `BaseException` included, which is what
        ``_give_up_on`` has always been typed for. Catching only `Exception` left a loop that died
        of a `BaseException` holding its slots with the registry still routing to it, while the
        event loop logged the error from this callback and nothing acted on it.

        Args:
            chat_id: The chat whose loop ended.
            loop_task: The finished task.
        """
        self._loop_tasks.pop(chat_id, None)

        try:
            loop_task.result()
        except asyncio.CancelledError:
            return
        except BaseException as failure:
            self._give_up_on(chat_id, failure)

    async def _build_actor(self, chat_id: ChatId) -> ChatActor:
        """Build one chat's actor over the state its own log folds to.

        Args:
            chat_id: The chat to serve.

        Returns:
            The actor, restored but not yet started.
        """
        state = await self._folded_state_of(chat_id)

        actor = ChatActor(
            chat_id,
            self._store,
            self._clock,
            self._ids,
            self._gateway,
            self._collaborators.intake,
            self._collaborators.workers,
            self._collaborators.slots,
            self._collaborators.debouncer,
            self._config,
        )

        actor.restore(state)

        LOGGER.info(
            "created an actor: chat_id=%s request_id=%s revision=%s version=%d",
            chat_id,
            MISSING_FIELD,
            MISSING_FIELD,
            state.version,
        )

        return actor

    async def _folded_state_of(self, chat_id: ChatId) -> ChatState:
        """Return the state one chat's stored events add up to.

        Args:
            chat_id: The chat to read.

        Returns:
            The fold of its whole log, which is empty at version zero for a chat with none.
        """
        stored_events = await self._store.read(chat_id)

        events: list[Event] = []

        for one_stored in stored_events:
            events.append(one_stored.event)

        state = fold(chat_id, events)

        return state

    async def _stop_the_router(self) -> None:
        """Cancel the router task and await it, keeping anything it raised.

        **The handle is dropped only once the task is done.** A cancellation aimed at this
        caller is passed on, and the caller is expected to close again; a handle cleared before
        the await would leave that second call with nothing to await and the router's own failure
        unread, which the event loop then reports as an error nobody retrieved.

        Raises:
            asyncio.CancelledError: If the cancellation was of this caller rather than of the
                router, so an enclosing timeout is not told a shutdown finished that did not.
        """
        router_task = self._router_task

        if router_task is None:
            return

        router_task.cancel()

        try:
            await asyncio.shield(router_task)
        except asyncio.CancelledError:
            if not router_task.cancelled():
                raise

            return
        except Exception as router_failure:
            self._shutdown_failures.append(router_failure)
        finally:
            if router_task.done():
                self._router_task = None

    async def _close_the_stream(self) -> None:
        """Close the platform's stream, from this coroutine rather than from the cancelled router.

        The port declares ``incoming`` as an ``AsyncIterator``, which has no closing operation of
        its own, so closing it means the async generator protocol's ``aclose`` — the same reading
        ``tests/contracts/gateway_contract.py`` takes of closing a stream. It is done here and not
        in the router's own ``finally`` because awaiting anything inside a task that has just been
        cancelled is a second cancellation waiting to happen.
        """
        stream = self._stream

        if stream is None:
            return

        generator = cast(AsyncGenerator[InboundMessage, None], stream)

        await generator.aclose()

        self._stream = None

    async def _close_every_actor(self) -> None:
        """Close every actor, keeping each failure rather than letting one stop the rest.

        **Only an `Exception` is kept, and that is load-bearing rather than an oversight.** The
        simulation's ``ProcessDied`` inherits `BaseException` precisely so that no handler on the
        way down mistakes a dead process for an application error; widening this to `BaseException`
        makes the crash sweep stop counting crashes, which is how that was found. So a chat that
        dies of a `BaseException` lets it out of ``aclose``, and a caller that wants the shutdown
        to finish anyway closes again -- every handle is forgotten only once its thing has ended.
        """
        actors: list[ChatActor] = []

        for one_chat_id in self._actors:
            actors.append(self._actors[one_chat_id])

        for one_actor in actors:
            try:
                await one_actor.aclose()
            except Exception as actor_failure:
                self._shutdown_failures.append(actor_failure)

    async def _stop_every_abandoned_loop(self) -> None:
        """Cancel a loop task this registry holds that its own actor will never stop.

        ``ChatActor.run`` registers the task it runs in as its first statement, so a task created
        by ``_actor_for_routing`` and never scheduled leaves the actor's own handle as None, its
        ``_stop_the_loop`` returns without cancelling, and the loop starts after its actor was
        closed and then waits on an inbox nobody fills. An actor still running its loop is left
        alone, because a shutdown that refused part way through is meant to keep it. Whatever a
        cancelled loop ended with is read by ``_loop_ended``, which every loop already has, and
        which has already dropped the handle of any loop that really ended, so nothing here needs
        to ask whether a task is done.
        """
        abandoned: list[asyncio.Task[None]] = []

        for one_chat_id in self._loop_tasks:
            one_loop_task = self._loop_tasks[one_chat_id]

            one_actor = self._actors[one_chat_id]

            if one_actor.is_running():
                continue

            abandoned.append(one_loop_task)

        for one_loop_task in abandoned:
            one_loop_task.cancel()

        nothing_was_abandoned = len(abandoned) == NOTHING_ABANDONED

        if nothing_was_abandoned:
            return

        await asyncio.wait(abandoned)

    async def _close_one_collaborator(self, closing: Coroutine[Any, Any, None]) -> None:
        """Run one collaborator's shutdown, keeping whatever it raised.

        Args:
            closing: The shutdown coroutine to run.
        """
        try:
            await closing
        except Exception as collaborator_failure:
            self._shutdown_failures.append(collaborator_failure)
