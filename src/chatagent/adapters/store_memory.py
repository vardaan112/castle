"""The in-memory event store: one list of events per chat, held in this process.

This is the fake every unit test, scenario and simulation runs against, and the reference the
SQLite adapter's contract tests are read against. It keeps the whole log in memory, so a process
that exits forgets everything, which is exactly what a test wants and exactly what the demo does
not: part 2.4's SQLite adapter is the durable one.

**Two racing appends.** The heart of this adapter is that two coroutines appending to the same chat
with the same ``expected_version`` cannot both win. Nothing in a single-threaded event loop
preempts a coroutine between two statements, so a check-then-write that never awaits is already
safe today and a racing test would pass with no lock at all. That safety is an accident of the
current body, not a property of the method: the moment one ``await`` sits between reading the
version and writing the events, a second append runs in the gap, reads the same version, and both
commit — two winners, one version number used twice and a log that no longer folds.

So this adapter does both things. ``append`` holds one store-wide ``asyncio.Lock`` for the whole
validate-then-commit section, and that section is a plain synchronous method, which is the one
construct the language itself will not let an ``await`` into. The lock covers the whole store
rather than one chat because the ``event_id`` uniqueness it enforces is store-wide, so a per-chat
lock would leave two chats racing on the shared id index. If a future version of the critical
section had to await inside it — a disk write, a network round trip — the lock keeps two appends
from interleaving, but the readers below would then need it too: ``read``, ``version`` and
``chats`` take no lock, which is safe only because a commit here cannot be observed half-done.

**Subscriptions buffer without a bound.** Each subscriber gets its own unbounded queue, filled with
``put_nowait``, which never blocks, never waits on a consumer and never fails. That is what makes
"every subscriber gets every event" and "closing a subscriber never affects an append" both true at
once, and the price is memory: a subscriber that never reads holds every event appended since it
subscribed until its iterator is closed. A bounded queue would have to choose between dropping
events and stalling the writer, and both are worse for a log whose only subscriber is the UI event
panel. A subscription is reaped in the iterator's ``finally``, so closing it, breaking out of the
loop and letting it be finalised all unregister the queue and free the backlog; a ``subscribe()``
whose iterator is never started and never closed keeps its queue until the store itself is dropped.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence

from chatagent.domain.events import Event
from chatagent.domain.ids import ChatId, EventId
from chatagent.ports.event_store import (
    ChatMismatchError,
    ConcurrencyError,
    DuplicateEventError,
    EventStore,
    StoredEvent,
)

__all__ = ["MemoryEventStore"]


class MemoryEventStore:
    """An event store holding every chat's events in a list, with no durability at all."""

    def __init__(self) -> None:
        """Start with no chats, no stored ids and no subscribers."""
        self._events_by_chat: dict[ChatId, list[StoredEvent]] = {}

        self._stored_event_ids: set[EventId] = set()

        self._subscriptions: dict[int, asyncio.Queue[StoredEvent]] = {}

        self._next_subscription_id = 0

        self._append_lock = asyncio.Lock()

    async def append(self, chat_id: ChatId, events: Sequence[Event], expected_version: int) -> int:
        """Append a batch of events to one chat, all of them or none.

        The whole check-and-write runs under one store-wide lock and inside one synchronous
        method, so two appends racing on the same chat cannot interleave: the first to take the
        lock wins and the second sees the version it moved to.

        Args:
            chat_id: The chat to append to.
            events: The events to append, in the order they should be stored. An empty sequence
                changes nothing and returns the chat's current version.
            expected_version: The version the caller believes the chat is at, which must equal the
                chat's current version. A chat with no events is at version 0.

        Returns:
            The chat's version after the append, which is the version of the last event stored.

        Raises:
            ConcurrencyError: If expected_version is not the chat's current version.
            ChatMismatchError: If any event's chat_id is not chat_id.
            DuplicateEventError: If any event_id is already in the store, or the batch names the
                same event_id twice.
        """
        async with self._append_lock:
            new_version = self._append_while_locked(chat_id, events, expected_version)

        return new_version

    async def read(self, chat_id: ChatId, after: int = 0) -> list[StoredEvent]:
        """Read one chat's events in version order.

        Args:
            chat_id: The chat to read. A chat the store has never held reads as empty.
            after: Return only versions strictly greater than this. The default of 0 returns the
                whole chat, because the first event in a chat has version 1.

        Returns:
            A new list of the matching events, ascending by version, which a caller may keep or
            mutate without reaching the store's own list.
        """
        stored_events = self._events_by_chat.get(chat_id, [])

        selected_events: list[StoredEvent] = []

        for one_stored_event in stored_events:
            if one_stored_event.version > after:
                selected_events.append(one_stored_event)

        return selected_events

    async def version(self, chat_id: ChatId) -> int:
        """Return the version one chat is currently at.

        Args:
            chat_id: The chat to measure.

        Returns:
            The count of events the chat holds, which is 0 for a chat the store has never held.
        """
        stored_events = self._events_by_chat.get(chat_id, [])

        current_version = len(stored_events)

        return current_version

    async def chats(self) -> list[ChatId]:
        """Return every chat the store holds events for.

        A chat appears only once an event of its own has been committed, so a chat that saw
        nothing but empty appends is not one of them.

        Returns:
            The chat ids, sorted.
        """
        chat_ids: list[ChatId] = []

        for one_chat_id in self._events_by_chat:
            chat_ids.append(one_chat_id)

        chat_ids.sort()

        return chat_ids

    def subscribe(self) -> AsyncIterator[StoredEvent]:
        """Return an iterator over every event appended from now on, across all chats.

        The queue is registered here rather than when the iterator is first awaited, so an event
        appended immediately after this call is already buffered when the first ``anext`` arrives.

        Returns:
            An async iterator of stored events, in global append order. Closing it unregisters the
            subscription and frees whatever backlog it was still holding.
        """
        subscription_id = self._next_subscription_id

        self._next_subscription_id = subscription_id + 1

        queue: asyncio.Queue[StoredEvent] = asyncio.Queue()

        self._subscriptions[subscription_id] = queue

        subscription_iterator = self._drain(subscription_id, queue)

        return subscription_iterator

    async def _drain(
        self, subscription_id: int, queue: asyncio.Queue[StoredEvent]
    ) -> AsyncIterator[StoredEvent]:
        """Yield one subscriber's events until the iterator is closed.

        Args:
            subscription_id: The key this subscription is registered under.
            queue: The subscription's own queue, which appends fill.

        Yields:
            Each event appended after this subscription started, in global append order.
        """
        try:
            while True:
                stored_event = await queue.get()

                yield stored_event
        finally:
            self._subscriptions.pop(subscription_id, None)

    def _append_while_locked(
        self, chat_id: ChatId, events: Sequence[Event], expected_version: int
    ) -> int:
        """Check every rule and then write, with no await anywhere in between.

        Being a synchronous method is the point: an append cannot be interleaved with another
        append part way through, because the event loop has no suspension point to interleave at.
        It also cannot be cancelled part way through, so a cancelled task cannot leave a chat half
        written. The checks run in the order the port documents them — version, then chat, then
        ids — so a batch that breaks more than one rule reports the version conflict first, and
        the version is checked before the batch is looked at at all, which is why an empty batch
        with a stale expected_version is a conflict rather than a silent no-op.

        Args:
            chat_id: The chat to append to.
            events: The events to append, in order.
            expected_version: The version the caller believes the chat is at.

        Returns:
            The chat's version after the append.

        Raises:
            ConcurrencyError: If expected_version is not the chat's current version.
            ChatMismatchError: If any event's chat_id is not chat_id.
            DuplicateEventError: If any event_id is already in the store, or the batch names the
                same event_id twice.
        """
        stored_events = self._events_by_chat.get(chat_id, [])

        current_version = len(stored_events)

        if expected_version != current_version:
            raise ConcurrencyError(expected_version, current_version)

        events_to_append: list[Event] = list(events)

        event_count = len(events_to_append)

        if event_count == 0:
            return current_version

        self._check_every_event_belongs_to_the_chat(chat_id, events_to_append)

        self._check_every_event_id_is_new(events_to_append)

        new_version = self._commit(chat_id, events_to_append, current_version)

        return new_version

    def _check_every_event_belongs_to_the_chat(
        self, chat_id: ChatId, events_to_append: list[Event]
    ) -> None:
        """Reject a batch holding an event that belongs to another chat.

        Args:
            chat_id: The chat being appended to.
            events_to_append: The events the caller passed, in order.

        Raises:
            ChatMismatchError: If any event's chat_id is not chat_id.
        """
        for one_event in events_to_append:
            if one_event.chat_id != chat_id:
                raise ChatMismatchError(chat_id, one_event.chat_id)

    def _check_every_event_id_is_new(self, events_to_append: list[Event]) -> None:
        """Reject a batch holding an event_id the store has, or one the batch repeats itself.

        The batch is checked against itself as well as against the store, because "every event_id
        is new across the whole store" is false either way and a batch is written whole: a naive
        check against the store alone writes the same id twice in one call.

        Args:
            events_to_append: The events the caller passed, in order.

        Raises:
            DuplicateEventError: If any event_id is already in the store, or the batch names the
                same event_id twice.
        """
        seen_event_ids: set[EventId] = set()

        for one_event in events_to_append:
            event_id = one_event.event_id

            already_stored = event_id in self._stored_event_ids

            already_in_this_batch = event_id in seen_event_ids

            if already_stored or already_in_this_batch:
                raise DuplicateEventError(event_id)

            seen_event_ids.add(event_id)

    def _commit(self, chat_id: ChatId, events_to_append: list[Event], current_version: int) -> int:
        """Number the events, store them and hand them to every subscriber.

        Every record is built before anything is stored, so even a record this store cannot build
        leaves the chat untouched rather than half written.

        Args:
            chat_id: The chat being appended to.
            events_to_append: The validated events, in order.
            current_version: The version the chat is at before this batch.

        Returns:
            The version of the last event stored.
        """
        committed_events: list[StoredEvent] = []

        next_version = current_version

        for one_event in events_to_append:
            next_version = next_version + 1

            stored_event = StoredEvent(chat_id=chat_id, version=next_version, event=one_event)

            committed_events.append(stored_event)

        chat_events = self._events_by_chat.setdefault(chat_id, [])

        for one_stored_event in committed_events:
            chat_events.append(one_stored_event)

            self._stored_event_ids.add(one_stored_event.event.event_id)

        self._publish(committed_events)

        return next_version

    def _publish(self, committed_events: list[StoredEvent]) -> None:
        """Hand one batch of stored events to every live subscriber, in order.

        Args:
            committed_events: The events just stored, in the order they were stored.
        """
        for one_stored_event in committed_events:
            for one_queue in self._subscriptions.values():
                one_queue.put_nowait(one_stored_event)


_IMPLEMENTS_EVENT_STORE: type[EventStore] = MemoryEventStore
