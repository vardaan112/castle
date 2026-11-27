"""The Redpanda event store: one Kafka topic holding every chat's events, keyed by chat.

Redpanda speaks Kafka's protocol, so this is an ordinary `aiokafka` producer and consumer. Events
go to one topic keyed by `chat_id`, which puts every event of a chat on one partition and so in
one order. **Kafka keeps per-chat arrival order and nothing more**: the order answers reach a
member in is the outbox's job, not this one's, and reading a chat back gives the order it was
written in rather than the order anybody asked.

The version index is rebuilt by reading the topic on `open`, so a fresh process knows what each
chat is at. That read is the whole of the optimistic-concurrency story here, and it assumes one
writer per chat. Castle guarantees that -- a `ChatActor` is the only appender and there is one per
chat -- and the assumption is stated rather than enforced, because Kafka has nothing to enforce it
with: two producers appending to the same key would both succeed and the losing writer would never
learn. A store that cannot refuse that is a store that cannot pass the contract's concurrency
cases, which `tests/contracts/event_store_contract.py` excludes for it by name.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Protocol, cast

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import TopicAlreadyExistsError

from chatagent.domain.events import Event, dump_event, parse_event
from chatagent.domain.ids import ChatId, make_chat_id
from chatagent.ports.event_store import (
    ChatMismatchError,
    ConcurrencyError,
    DuplicateEventError,
    EventStoreError,
    StoredEvent,
)

__all__ = ["DEFAULT_BOOTSTRAP", "DEFAULT_TOPIC", "RedpandaEventStore"]

DEFAULT_BOOTSTRAP = "127.0.0.1:19092"

DEFAULT_TOPIC = "chat-events"

ONE_PARTITION = 1

NO_REPLICAS = 1

EMPTY_VERSION = 0

READ_TIMEOUT_MS = 2000

ENCODING = "utf-8"


class KafkaProducer(Protocol):
    """The slice of `aiokafka`'s producer this store uses.

    `aiokafka` ships no type information, so without this every call through it is `Unknown` and
    strict type checking rejects the file. Naming the three methods used is better than turning
    the checks off: it says exactly what this store depends on, and a version that drops one of
    them fails here rather than at run time.
    """

    async def start(self) -> None:
        """Connect to the broker."""
        ...

    async def stop(self) -> None:
        """Flush and disconnect."""
        ...

    async def send_and_wait(self, topic: str, value: bytes, key: bytes) -> object:
        """Send one record and wait for the broker to acknowledge it.

        Args:
            topic: Where to send it.
            value: The record's body.
            key: The partition key.

        Returns:
            The broker's metadata, which this store does not read.
        """
        ...


class KafkaRecord(Protocol):
    """The slice of a consumed record this store reads."""

    @property
    def key(self) -> bytes | None:
        """The partition key, which is the chat id."""
        ...

    @property
    def value(self) -> bytes:
        """The record's body, which is one event as JSON."""
        ...


class KafkaConsumer(Protocol):
    """The slice of `aiokafka`'s consumer this store uses."""

    async def start(self) -> None:
        """Connect and seek to the beginning."""
        ...

    async def stop(self) -> None:
        """Disconnect."""
        ...

    async def getmany(self, timeout_ms: int) -> dict[object, list[KafkaRecord]]:
        """Return whatever has arrived, grouped by partition.

        Args:
            timeout_ms: How long to wait for records.

        Returns:
            The records.
        """
        ...


class RedpandaEventStore:
    """An `EventStore` over one Kafka topic, one partition key per chat."""

    def __init__(
        self,
        producer: KafkaProducer,
        bootstrap: str,
        topic: str,
        events_by_chat: dict[str, list[StoredEvent]],
    ) -> None:
        """Hold an open producer and the index read back from the topic.

        Built by `open` rather than called directly, because a usable store needs a started
        producer and a replayed index and neither can be made in a constructor.

        Args:
            producer: The started producer every append goes through.
            bootstrap: Where the broker is, for the consumers `read` opens.
            topic: The topic holding every chat's events.
            events_by_chat: What the topic already held when this store opened.
        """
        self._producer = producer

        self._bootstrap = bootstrap

        self._topic = topic

        self._events_by_chat = events_by_chat

        self._subscribers: list[asyncio.Queue[StoredEvent]] = []

        self._append_lock = asyncio.Lock()

        self._event_ids_held: set[str] = set()

        for one_chat in events_by_chat.values():
            for one_stored in one_chat:
                self._event_ids_held.add(str(one_stored.event.event_id))

        self._closed = False

    @classmethod
    async def open(
        cls, bootstrap: str = DEFAULT_BOOTSTRAP, topic: str = DEFAULT_TOPIC
    ) -> RedpandaEventStore:
        """Open a store, creating the topic when it is not there and replaying what is.

        Args:
            bootstrap: The broker's address.
            topic: The topic to use.

        Returns:
            The store, ready to append to.
        """
        await _ensure_topic(bootstrap, topic)

        replayed = await _replay(bootstrap, topic)

        producer = cast(
            KafkaProducer,
            AIOKafkaProducer(bootstrap_servers=bootstrap, enable_idempotence=True, acks="all"),
        )

        await producer.start()

        made = cls(producer, bootstrap, topic, replayed)

        return made

    async def append(self, chat_id: ChatId, events: Sequence[Event], expected_version: int) -> int:
        """Append events to one chat, refusing a version that has moved on.

        The refusal is against this process's own index. Kafka cannot do better: a second producer
        on the same key would be accepted and this one would never hear about it, which is the
        single-writer assumption this module's docstring states.

        Within one process a lock is still needed. Sending to the broker is awaited, so two appends
        that both passed the version check would otherwise interleave across that await and both
        write, giving one chat two version 1s.

        Args:
            chat_id: The chat to append to.
            events: The events, in order.
            expected_version: The version the caller folded from.

        Returns:
            The chat's new version.

        A refused append leaves no trace. Reading the chat's events with `get` and only creating
        the list once the version matches is what makes that true: the first version registered
        the chat before checking, so a refusal made an empty chat appear in `chats()`, which the
        store contract caught against a real broker.

        Raises:
            ChatMismatchError: If any event's chat_id is not `chat_id`.
            ConcurrencyError: If the chat has moved past `expected_version`.
            DuplicateEventError: If any event id is one this store already holds.
            EventStoreError: If the store is closed.
        """
        self._refuse_when_closed()

        key = str(chat_id)

        async with self._append_lock:
            already = self._events_by_chat.get(key, [])

            if len(already) != expected_version:
                raise ConcurrencyError(expected_version, len(already))

            if len(events) == 0:
                return expected_version

            self._refuse_an_event_belonging_to_another_chat(chat_id, events)

            self._refuse_an_id_already_held(events)

            held = self._events_by_chat.setdefault(key, [])

            version = len(held)

            for one_event in events:
                version = version + 1

                payload = dump_event(one_event).encode(ENCODING)

                await self._producer.send_and_wait(
                    self._topic, value=payload, key=key.encode(ENCODING)
                )

                stored = StoredEvent(chat_id=chat_id, version=version, event=one_event)

                held.append(stored)

                self._event_ids_held.add(str(one_event.event_id))

                self._tell_subscribers(stored)

            return version

    def _refuse_an_event_belonging_to_another_chat(
        self, chat_id: ChatId, events: Sequence[Event]
    ) -> None:
        """Refuse a batch holding an event that names a different chat.

        An event carries the chat it belongs to, so a batch mixing two chats would file one of them
        under the other's key and read back as that chat's history. The whole batch is refused
        rather than the stranger dropped, because a caller that mixed two chats is wrong about
        something and a partial write would hide it.

        Args:
            chat_id: The chat being appended to.
            events: The events the caller passed.

        Raises:
            ChatMismatchError: If any event's chat_id is not chat_id.
        """
        for one_event in events:
            if one_event.chat_id != chat_id:
                raise ChatMismatchError(chat_id, one_event.chat_id)

    def _refuse_an_id_already_held(self, events: Sequence[Event]) -> None:
        """Refuse a batch carrying an event id this store already holds, or that repeats itself.

        An event id is how a retry is told from a new event, so a store that accepts the same id
        twice has lost the only thing that makes an append safe to repeat. Kafka will happily take
        both, which is why the check is here rather than left to the broker.

        Args:
            events: The batch about to be appended.

        Raises:
            DuplicateEventError: On the first id that is not new.
        """
        in_this_batch: set[str] = set()

        for one_event in events:
            one_id = str(one_event.event_id)

            if one_id in self._event_ids_held:
                raise DuplicateEventError(one_event.event_id)

            if one_id in in_this_batch:
                raise DuplicateEventError(one_event.event_id)

            in_this_batch.add(one_id)

    async def read(self, chat_id: ChatId, after: int = 0) -> list[StoredEvent]:
        """Return one chat's events after a version, oldest first.

        Served from the index this process holds rather than by consuming the topic again, because
        a read that re-consumed would be a full scan per call and the index is already the replay.

        Args:
            chat_id: The chat to read.
            after: The version to read past.

        Returns:
            The events.

        Raises:
            EventStoreError: If the store is closed.
        """
        self._refuse_when_closed()

        held = self._events_by_chat.get(str(chat_id), [])

        collected: list[StoredEvent] = []

        for one_stored in held:
            if one_stored.version > after:
                collected.append(one_stored)

        return collected

    async def version(self, chat_id: ChatId) -> int:
        """Return how many events one chat holds.

        Args:
            chat_id: The chat.

        Returns:
            The version, which is zero for a chat nothing has been written to.

        Raises:
            EventStoreError: If the store is closed.
        """
        self._refuse_when_closed()

        held = self._events_by_chat.get(str(chat_id), [])

        return len(held)

    async def chats(self) -> list[ChatId]:
        """Return every chat the topic holds, sorted.

        The port asks for a sorted list, so the topic's own order is not what a caller gets: a
        Kafka topic's key order is however the partitions happened to be read back, which would
        make `chats()` answer differently on two stores holding the same events.

        Returns:
            The chat ids, sorted.

        Raises:
            EventStoreError: If the store is closed.
        """
        self._refuse_when_closed()

        collected: list[ChatId] = []

        for one_key in sorted(self._events_by_chat):
            collected.append(make_chat_id(one_key))

        return collected

    def subscribe(self) -> AsyncIterator[StoredEvent]:
        """Return an iterator over every event appended from now on, across every chat.

        The queue is registered here rather than inside the iterator, so an event appended between
        this call and the first `anext` is already waiting. An async generator does not run a line
        of its body until it is first awaited, which lost exactly those events.

        Returns:
            An async iterator of stored events, in append order.
        """
        waiting: asyncio.Queue[StoredEvent] = asyncio.Queue()

        self._subscribers.append(waiting)

        drain = self._drain(waiting)

        return drain

    async def _drain(self, waiting: asyncio.Queue[StoredEvent]) -> AsyncIterator[StoredEvent]:
        """Yield what one subscriber's queue holds until the store closes.

        Args:
            waiting: The queue registered for this subscriber.

        Yields:
            Each appended event.
        """
        try:
            while not self._closed:
                arrived = await waiting.get()

                yield arrived
        finally:
            if waiting in self._subscribers:
                self._subscribers.remove(waiting)

    async def aclose(self) -> None:
        """Stop the producer, after which nothing may be appended or read."""
        if self._closed:
            return

        self._closed = True

        await self._producer.stop()

    def _tell_subscribers(self, stored: StoredEvent) -> None:
        """Hand one appended event to everything listening.

        Args:
            stored: The event that was appended.
        """
        for one_queue in self._subscribers:
            one_queue.put_nowait(stored)

    def _refuse_when_closed(self) -> None:
        """Refuse any use of a closed store.

        Raises:
            EventStoreError: If the store is closed.
        """
        if self._closed:
            shut = "this Redpanda store is closed"

            raise EventStoreError(shut)


async def _ensure_topic(bootstrap: str, topic: str) -> None:
    """Create the topic when the broker does not have it.

    Args:
        bootstrap: The broker's address.
        topic: The topic to create.
    """
    admin = AIOKafkaAdminClient(bootstrap_servers=bootstrap)

    await admin.start()

    try:
        wanted = NewTopic(name=topic, num_partitions=ONE_PARTITION, replication_factor=NO_REPLICAS)

        await admin.create_topics([wanted])
    except TopicAlreadyExistsError:
        pass
    finally:
        await admin.close()


async def _replay(bootstrap: str, topic: str) -> dict[str, list[StoredEvent]]:
    """Read the whole topic back and rebuild the version index from it.

    This is what lets a new process know what each chat is at. It is a full scan, which is
    acceptable because it happens once per process and the alternative -- trusting a number nobody
    wrote down -- is how a restart appends over its own history.

    Args:
        bootstrap: The broker's address.
        topic: The topic to read.

    Returns:
        Every chat's events, in the order the topic holds them.
    """
    consumer = cast(
        KafkaConsumer,
        AIOKafkaConsumer(
            topic,
            bootstrap_servers=bootstrap,
            auto_offset_reset="earliest",
            enable_auto_commit=False,
            group_id=None,
        ),
    )

    await consumer.start()

    rebuilt: dict[str, list[StoredEvent]] = {}

    try:
        batches = await consumer.getmany(timeout_ms=READ_TIMEOUT_MS)

        for one_partition in batches:
            for one_record in batches[one_partition]:
                if one_record.key is None:
                    continue

                key = one_record.key.decode(ENCODING)

                held = rebuilt.setdefault(key, [])

                one_event = parse_event(one_record.value)

                held.append(
                    StoredEvent(chat_id=make_chat_id(key), version=len(held) + 1, event=one_event)
                )
    finally:
        await consumer.stop()

    return rebuilt
