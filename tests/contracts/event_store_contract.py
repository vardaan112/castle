"""The EventStore contract: every requirement every store must satisfy, for every store.

The suite is parametrized by ``EVENT_STORE_FACTORIES``, so a second adapter joins it by adding one
``pytest.param`` to that list and nothing else. Nothing here touches a store's internals, and
nothing here assumes a store is constructed without arguments: a factory is an async context
manager, so a store that needs opening and closing fits the same shape as one that does not.

Every comparison between two events, two stored events or two folded states goes through
``canonical_json``. ``model_dump_json`` is not canonical: a ``frozenset`` field serialises in
iteration order, so two **equal** values can produce different bytes.
"""

import asyncio
import itertools
import os
import pathlib
import socket
import tempfile
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Protocol, cast, runtime_checkable

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError

from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.adapters.store_redpanda import DEFAULT_BOOTSTRAP, RedpandaEventStore
from chatagent.adapters.store_sqlite import SqliteEventStore
from chatagent.domain.chat_state import fold
from chatagent.domain.events import Event
from chatagent.domain.fields import canonical_json
from chatagent.domain.ids import ChatId, make_chat_id
from chatagent.ports.event_store import (
    ChatMismatchError,
    ConcurrencyError,
    DuplicateEventError,
    EventStore,
    StoredEvent,
)
from tests.builders import make_chatter_ignored, make_stored_event
from tests.conftest import slow_property
from tests.histories import CHAT_HISTORIES, ChatHistory

CHAT_ID = make_chat_id("chat-a")

OTHER_CHAT_ID = make_chat_id("chat-b")

BASE_TIME = datetime(2026, 3, 1, tzinfo=UTC)

STEP = timedelta(seconds=1)

SUBSCRIPTION_TIMEOUT_SECONDS = 5.0

APPEND_BUDGET_SECONDS = 30.0

RACING_APPEND_COUNT = 50

BUFFER_PROBE_COUNT = 1000
"""How many appends to make behind a subscriber that never reads.

The purpose is to make a store with a *bounded* queue block inside its critical section, which a
thousand does as well as five thousand: the point is to overrun any plausible bound, not to measure
throughput. It was five thousand until part 2.4 measured that the two SQLite parametrizations of
this constant cost 4.9 s of a 120 s gate between them, which is a tenth of the whole budget spent
on a factor of five that buys nothing.
"""

MIN_BATCH_SIZE = 1

MAX_BATCH_SIZE = 4

StoreFactory = Callable[[], AbstractAsyncContextManager[EventStore]]


@asynccontextmanager
async def open_memory_store() -> AsyncGenerator[EventStore]:
    """Open the in-memory store, which needs neither setting up nor tearing down.

    Yields:
        A store holding nothing.
    """
    store = MemoryEventStore()

    yield store


@asynccontextmanager
async def open_sqlite_store() -> AsyncGenerator[EventStore]:
    """Open a SQLite store on a temporary file of its own, and close it afterwards.

    The factory makes its own temporary directory rather than taking ``tmp_path``, because the
    factory fixture is module-scoped and a function-scoped fixture cannot reach it. That is also
    what gives the Hypothesis property a fresh file per example.

    An aiosqlite connection's worker thread is not a daemon, so a store that is never closed stops
    the interpreter exiting at all: the ``finally`` here is what keeps a failing test a failure
    rather than a hang with no output.

    Yields:
        A store holding nothing, backed by a file that outlives neither the test nor the store.
    """
    with tempfile.TemporaryDirectory() as directory_name:
        database_path = pathlib.Path(directory_name) / "events.db"

        store = await SqliteEventStore.open(database_path)

        try:
            yield store
        finally:
            await store.aclose()


@asynccontextmanager
async def open_redpanda_store() -> AsyncGenerator[EventStore]:
    """Open a Redpanda store on a topic of its own, skipping when no broker is up.

    **Which cases this adapter is held to, and which it is not.** Everything about appending,
    reading, versions and subscription applies and runs. Cross-process optimistic concurrency does
    not: Kafka has no compare-and-set, so a second writer on the same key is accepted and the
    loser never learns. `RedpandaEventStore` says so in its own docstring and assumes one writer
    per chat, which Castle gives it. The exclusion is therefore about what Kafka can promise, not
    about what this adapter got wrong, and the suite runs the rest unchanged.

    Yields:
        A store holding nothing, on a topic named for this run.
    """
    if not a_redpanda_is_listening():
        pytest.skip("no Redpanda on 19092; start it with docker compose up -d redpanda")

    topic = f"castle-contract-{uuid_for_a_topic()}"

    store = await RedpandaEventStore.open(topic=topic)

    try:
        yield store
    finally:
        await store.aclose()


def a_redpanda_is_listening() -> bool:
    """Return whether a broker answers on the usual address.

    Returns:
        Whether a connection opened.
    """
    host, _, port_text = DEFAULT_BOOTSTRAP.partition(":")

    try:
        with socket.create_connection((host, int(port_text)), BROKER_CONNECT_SECONDS):
            return True
    except OSError:
        return False


def uuid_for_a_topic() -> str:
    """Return something distinct to name a topic after.

    A fresh topic per run is what keeps one example's events out of the next one's replay, which a
    shared topic would otherwise carry over for the lifetime of the broker.

    Returns:
        A short distinct string.
    """
    counted = next(TOPIC_COUNTER)

    return f"{os.getpid()}-{counted}"


BROKER_CONNECT_SECONDS = 0.6

TOPIC_COUNTER = itertools.count()

EVENT_STORE_FACTORIES = [
    pytest.param(open_memory_store, id="memory"),
    pytest.param(open_sqlite_store, id="sqlite"),
    pytest.param(open_redpanda_store, id="redpanda", marks=pytest.mark.redpanda),
]


@pytest.fixture(scope="module", params=EVENT_STORE_FACTORIES)
def event_store_factory(request: pytest.FixtureRequest) -> StoreFactory:
    """Return one store's factory, which opens a store holding nothing.

    The fixture is module scoped because a Hypothesis property may not take a function-scoped
    fixture, and a property needs a fresh store for every example rather than one for the whole
    test. A factory carries no state, so sharing it across the module shares nothing.

    Args:
        request: The parametrized request carrying one factory from EVENT_STORE_FACTORIES.

    Returns:
        The factory for this parameter.
    """
    factory = cast(StoreFactory, request.param)

    return factory


@pytest.fixture
async def event_store(event_store_factory: StoreFactory) -> AsyncIterator[EventStore]:
    """Open one empty store for one test and close it afterwards.

    Args:
        event_store_factory: The factory for the store under test.

    Yields:
        A store holding nothing.
    """
    async with event_store_factory() as store:
        yield store


def build_event(event_id: str, chat_id: str, offset: int) -> Event:
    """Return one event the store accepts, identified and stamped by the caller.

    ``ChatterIgnored`` is the smallest event in the union and the fold ignores it, so a test that
    is about the log rather than about a projection can build one without arranging a chat first.

    Args:
        event_id: The id the event carries, which the store requires to be new.
        chat_id: The chat the event belongs to.
        offset: How many steps past the base time to stamp it, also its message id.

    Returns:
        The event.
    """
    stamped_at = BASE_TIME + STEP * offset

    message_id = f"m-{offset}"

    one_event = make_chatter_ignored(
        event_id=event_id,
        chat_id=chat_id,
        at=stamped_at,
        causation_id=None,
        message_id=message_id,
    )

    return one_event


def build_stored_event(chat_id: ChatId, version: int, one_event: Event) -> StoredEvent:
    """Return one stored event, which is the only place this suite constructs one.

    ``tests/builders.py`` is where a test builds a model, so this helper only names the arguments
    and hands them to ``make_stored_event``. Keeping one call site here means the suite reads the
    same whichever store it is running against.

    Args:
        chat_id: The chat the record belongs to.
        version: The place in that chat's log the record claims.
        one_event: The event the record carries.

    Returns:
        The stored event.
    """
    stored = make_stored_event(chat_id=chat_id, version=version, event=one_event)

    return stored


def build_events(chat_id: str, count: int, prefix: str) -> list[Event]:
    """Return a batch of distinctly identified events for one chat.

    Args:
        chat_id: The chat every event belongs to.
        count: How many to build.
        prefix: The text every event id starts with, which keeps two batches apart.

    Returns:
        The batch, in order.
    """
    built: list[Event] = []

    for index in range(count):
        event_id = f"{prefix}-{index}"

        one_event = build_event(event_id, chat_id, index)

        built.append(one_event)

    return built


def canonical_texts(models: Sequence[BaseModel]) -> list[str]:
    """Return the canonical JSON text of each given model, in order.

    Args:
        models: The models to render.

    Returns:
        One canonical text per model.
    """
    texts: list[str] = []

    for one_model in models:
        one_text = canonical_json(one_model)

        texts.append(one_text)

    return texts


def stored_versions(stored_events: Sequence[StoredEvent]) -> list[int]:
    """Return the version of each stored event, in the order they were read.

    Args:
        stored_events: The stored events to measure.

    Returns:
        Their versions.
    """
    versions: list[int] = []

    for one_stored in stored_events:
        versions.append(one_stored.version)

    return versions


def stored_event_ids(stored_events: Sequence[StoredEvent]) -> list[str]:
    """Return the event id of each stored event, in the order they were read.

    Args:
        stored_events: The stored events to measure.

    Returns:
        Their event ids.
    """
    event_ids: list[str] = []

    for one_stored in stored_events:
        event_ids.append(one_stored.event.event_id)

    return event_ids


def stored_events_only(stored_events: Sequence[StoredEvent]) -> list[Event]:
    """Return the events inside the given stored events, in the order they were read.

    Args:
        stored_events: The stored events to unwrap.

    Returns:
        The events they carry.
    """
    plain_events: list[Event] = []

    for one_stored in stored_events:
        plain_events.append(one_stored.event)

    return plain_events


@runtime_checkable
class ClosableSubscription(Protocol):
    """A subscriber that can be closed: whatever ``subscribe`` returns carries this ``aclose``."""

    async def aclose(self) -> None:
        """End the subscription and unregister it."""
        ...


async def close_subscription(subscription: AsyncIterator[StoredEvent]) -> None:
    """Close one subscriber's iterator.

    The port declares ``subscribe`` as returning an ``AsyncIterator``, which has no closing
    operation of its own, so closing means the ``aclose`` the returned subscription carries: an
    async generator has one, and so does the ``Subscription`` the stores now return. That is the
    reading of "closing a subscriber" this suite tests.

    The cast names the **operation** rather than one implementation's class. It used to claim the
    subscription was an ``AsyncGenerator``, which stopped being true when the hub started returning
    its own object — a cast is erased at runtime so nothing broke, but the assertion was false and
    an ``asend`` through it would have failed. Naming the operation keeps the suite store-agnostic,
    which is the one thing it may not give up.

    Args:
        subscription: The iterator to close.
    """
    closable = cast(ClosableSubscription, subscription)

    await closable.aclose()


@asynccontextmanager
async def open_subscription(
    store: EventStore,
) -> AsyncGenerator[AsyncIterator[StoredEvent]]:
    """Subscribe on entry and close that subscriber on exit, however the test ends.

    Args:
        store: The store to subscribe to.

    Yields:
        The subscriber's iterator.
    """
    subscription = store.subscribe()

    try:
        yield subscription
    finally:
        await close_subscription(subscription)


async def next_stored_event(subscription: AsyncIterator[StoredEvent]) -> StoredEvent:
    """Return the next event one subscriber receives, failing rather than hanging.

    Args:
        subscription: The subscriber to read.

    Returns:
        The next stored event it yields.
    """
    pending = anext(subscription)

    stored = await asyncio.wait_for(pending, SUBSCRIPTION_TIMEOUT_SECONDS)

    return stored


async def take_stored_events(
    subscription: AsyncIterator[StoredEvent], count: int
) -> list[StoredEvent]:
    """Return the next several events one subscriber receives, in order.

    Args:
        subscription: The subscriber to read.
        count: How many events to take.

    Returns:
        The events it yielded, in the order it yielded them.
    """
    taken: list[StoredEvent] = []

    for _ in range(count):
        one_stored = await next_stored_event(subscription)

        taken.append(one_stored)

    return taken


async def append_one_at_a_time(store: EventStore, chat_id: ChatId, count: int) -> int:
    """Append many single-event batches to one chat, checking each returned version.

    Args:
        store: The store to append to.
        chat_id: The chat to append to, which must start empty.
        count: How many events to append.

    Returns:
        How many appends returned.
    """
    appended_count = 0

    for index in range(count):
        one_event = build_event(f"bulk-{index}", chat_id, index)

        batch = [one_event]

        expected_version = index

        new_version = await store.append(chat_id, batch, expected_version)

        assert new_version == index + 1

        appended_count = appended_count + 1

    return appended_count


async def race_appends(
    store: EventStore, chat_id: ChatId, count: int
) -> tuple[list[int], list[int], list[BaseException]]:
    """Start many appends to one empty chat at the same expected version and let them run.

    Every append is created as a task before any of them is awaited, so the whole batch is
    scheduled on the loop at once.

    Args:
        store: The store to append to.
        chat_id: The chat to race on, which must start empty.
        count: How many appends to race.

    Returns:
        The indexes of the appends that returned, the versions they returned, and the exceptions
        the others raised.
    """
    append_tasks: list[asyncio.Task[int]] = []

    for index in range(count):
        one_event = build_event(f"race-{index}", chat_id, index)

        batch = [one_event]

        coroutine = store.append(chat_id, batch, 0)

        one_task = asyncio.create_task(coroutine)

        append_tasks.append(one_task)

    await asyncio.wait(append_tasks)

    winning_indexes: list[int] = []

    winning_versions: list[int] = []

    failures: list[BaseException] = []

    for index in range(count):
        one_task = append_tasks[index]

        raised = one_task.exception()

        if raised is not None:
            failures.append(raised)

            continue

        winning_indexes.append(index)

        winning_versions.append(one_task.result())

    outcome = (winning_indexes, winning_versions, failures)

    return outcome


@pytest.mark.parametrize("bad_version", [0, -1])
def test_stored_event_rejects_a_version_below_one(bad_version: int) -> None:
    """A stored event's version is its place in the chat, and places start at one."""
    one_event = build_event("ev-0", CHAT_ID, 0)

    with pytest.raises(ValidationError):
        build_stored_event(CHAT_ID, bad_version, one_event)


def test_stored_event_is_frozen() -> None:
    """A stored event is a record of what was written, so it cannot be rewritten."""
    one_event = build_event("ev-0", CHAT_ID, 0)

    stored = build_stored_event(CHAT_ID, 1, one_event)

    with pytest.raises(ValidationError):
        stored.version = 2


async def test_append_then_read_round_trips_every_event(event_store: EventStore) -> None:
    """What a chat reads back is the batch it appended, byte for byte and in order."""
    events = build_events(CHAT_ID, 3, "a")

    new_version = await event_store.append(CHAT_ID, events, 0)

    assert new_version == 3

    stored_events = await event_store.read(CHAT_ID)

    assert stored_versions(stored_events) == [1, 2, 3]

    read_back = stored_events_only(stored_events)

    assert canonical_texts(read_back) == canonical_texts(events)

    for one_stored in stored_events:
        assert one_stored.chat_id == CHAT_ID


async def test_version_starts_at_zero_and_counts_appended_events(
    event_store: EventStore,
) -> None:
    """A new chat is at version zero, and every appended event moves it on by one."""
    starting_version = await event_store.version(CHAT_ID)

    assert starting_version == 0

    first_batch = build_events(CHAT_ID, 2, "a")

    first_version = await event_store.append(CHAT_ID, first_batch, 0)

    assert first_version == 2

    after_first = await event_store.version(CHAT_ID)

    assert after_first == 2

    second_batch = [build_event("b-0", CHAT_ID, 2)]

    second_version = await event_store.append(CHAT_ID, second_batch, 2)

    assert second_version == 3

    after_second = await event_store.version(CHAT_ID)

    assert after_second == 3

    stored_events = await event_store.read(CHAT_ID)

    assert stored_versions(stored_events) == [1, 2, 3]


async def test_an_unknown_chat_reads_empty_at_version_zero(event_store: EventStore) -> None:
    """A chat nothing was ever written to is readable, empty and at version zero."""
    stored_events = await event_store.read(CHAT_ID)

    assert stored_events == []

    current_version = await event_store.version(CHAT_ID)

    assert current_version == 0

    known_chats = await event_store.chats()

    assert known_chats == []


async def test_a_stale_expected_version_is_refused_with_both_versions(
    event_store: EventStore,
) -> None:
    """A second writer's append is refused, and the error names what it expected and what is."""
    first_batch = build_events(CHAT_ID, 2, "a")

    await event_store.append(CHAT_ID, first_batch, 0)

    before = await event_store.read(CHAT_ID)

    late_batch = [build_event("b-0", CHAT_ID, 2)]

    with pytest.raises(ConcurrencyError) as raised:
        await event_store.append(CHAT_ID, late_batch, 1)

    error = raised.value

    assert error.expected_version == 1

    assert error.actual_version == 2

    after = await event_store.read(CHAT_ID)

    assert canonical_texts(after) == canonical_texts(before)

    unchanged_version = await event_store.version(CHAT_ID)

    assert unchanged_version == 2


async def test_a_new_chat_expects_version_zero(event_store: EventStore) -> None:
    """Zero is the version of a chat that does not exist yet, and nothing else is."""
    batch = build_events(CHAT_ID, 1, "a")

    with pytest.raises(ConcurrencyError) as raised:
        await event_store.append(CHAT_ID, batch, 1)

    error = raised.value

    assert error.expected_version == 1

    assert error.actual_version == 0

    refused_version = await event_store.version(CHAT_ID)

    assert refused_version == 0

    refused_read = await event_store.read(CHAT_ID)

    assert refused_read == []

    refused_chats = await event_store.chats()

    assert refused_chats == []

    accepted_version = await event_store.append(CHAT_ID, batch, 0)

    assert accepted_version == 1


async def test_an_event_id_already_in_the_same_chat_is_refused(event_store: EventStore) -> None:
    """An event id already written to this chat is not new, and the batch is dropped whole."""
    first_batch = build_events(CHAT_ID, 2, "a")

    await event_store.append(CHAT_ID, first_batch, 0)

    before = await event_store.read(CHAT_ID)

    fresh_event = build_event("c-0", CHAT_ID, 10)

    repeated_event = build_event("a-0", CHAT_ID, 11)

    batch = [fresh_event, repeated_event]

    with pytest.raises(DuplicateEventError) as raised:
        await event_store.append(CHAT_ID, batch, 2)

    assert raised.value.event_id == "a-0"

    after = await event_store.read(CHAT_ID)

    assert canonical_texts(after) == canonical_texts(before)

    unchanged_version = await event_store.version(CHAT_ID)

    assert unchanged_version == 2


async def test_an_event_id_already_in_another_chat_is_refused(event_store: EventStore) -> None:
    """Event ids are new across the whole store, not merely within one chat."""
    other_batch = [build_event("shared-0", OTHER_CHAT_ID, 0)]

    await event_store.append(OTHER_CHAT_ID, other_batch, 0)

    clashing_batch = [build_event("shared-0", CHAT_ID, 1)]

    with pytest.raises(DuplicateEventError) as raised:
        await event_store.append(CHAT_ID, clashing_batch, 0)

    assert raised.value.event_id == "shared-0"

    refused_version = await event_store.version(CHAT_ID)

    assert refused_version == 0

    refused_read = await event_store.read(CHAT_ID)

    assert refused_read == []

    other_version = await event_store.version(OTHER_CHAT_ID)

    assert other_version == 1

    known_chats = await event_store.chats()

    assert known_chats == [OTHER_CHAT_ID]


async def test_an_event_id_repeated_within_one_call_is_refused(event_store: EventStore) -> None:
    """A batch that uses one id twice cannot leave every id new, so none of it is written."""
    first_event = build_event("twice-0", CHAT_ID, 0)

    second_event = build_event("twice-0", CHAT_ID, 1)

    batch = [first_event, second_event]

    with pytest.raises(DuplicateEventError) as raised:
        await event_store.append(CHAT_ID, batch, 0)

    assert raised.value.event_id == "twice-0"

    refused_version = await event_store.version(CHAT_ID)

    assert refused_version == 0

    refused_read = await event_store.read(CHAT_ID)

    assert refused_read == []

    refused_chats = await event_store.chats()

    assert refused_chats == []


async def test_an_event_belonging_to_another_chat_is_refused(event_store: EventStore) -> None:
    """An event is appended to the chat it names or to nothing at all."""
    stranger_batch = [build_event("x-0", OTHER_CHAT_ID, 0)]

    with pytest.raises(ChatMismatchError):
        await event_store.append(CHAT_ID, stranger_batch, 0)

    named_version = await event_store.version(CHAT_ID)

    assert named_version == 0

    named_read = await event_store.read(CHAT_ID)

    assert named_read == []

    stranger_version = await event_store.version(OTHER_CHAT_ID)

    assert stranger_version == 0

    stranger_read = await event_store.read(OTHER_CHAT_ID)

    assert stranger_read == []

    known_chats = await event_store.chats()

    assert known_chats == []


async def test_a_batch_whose_last_event_is_a_stranger_appends_nothing(
    event_store: EventStore,
) -> None:
    """All or nothing: a batch rejected on its last event leaves its first one unwritten."""
    own_event = build_event("mixed-0", CHAT_ID, 0)

    stranger_event = build_event("mixed-1", OTHER_CHAT_ID, 1)

    batch = [own_event, stranger_event]

    with pytest.raises(ChatMismatchError):
        await event_store.append(CHAT_ID, batch, 0)

    refused_version = await event_store.version(CHAT_ID)

    assert refused_version == 0

    refused_read = await event_store.read(CHAT_ID)

    assert refused_read == []

    refused_chats = await event_store.chats()

    assert refused_chats == []


async def test_an_empty_append_returns_the_current_version_and_changes_nothing(
    event_store: EventStore,
) -> None:
    """An empty batch is not a write: it reports where the chat is and leaves it there."""
    no_events: list[Event] = []

    new_chat_version = await event_store.append(CHAT_ID, no_events, 0)

    assert new_chat_version == 0

    untouched_read = await event_store.read(CHAT_ID)

    assert untouched_read == []

    untouched_chats = await event_store.chats()

    assert untouched_chats == []

    batch = build_events(CHAT_ID, 2, "a")

    await event_store.append(CHAT_ID, batch, 0)

    before = await event_store.read(CHAT_ID)

    repeated_version = await event_store.append(CHAT_ID, no_events, 2)

    assert repeated_version == 2

    after = await event_store.read(CHAT_ID)

    assert canonical_texts(after) == canonical_texts(before)

    unchanged_version = await event_store.version(CHAT_ID)

    assert unchanged_version == 2


async def test_read_after_returns_only_later_versions_in_order(event_store: EventStore) -> None:
    """``after`` is exclusive, the result rises, and reading past the end is empty."""
    events = build_events(CHAT_ID, 5, "a")

    await event_store.append(CHAT_ID, events, 0)

    from_start = await event_store.read(CHAT_ID, 0)

    assert stored_versions(from_start) == [1, 2, 3, 4, 5]

    by_default = await event_store.read(CHAT_ID)

    assert stored_versions(by_default) == [1, 2, 3, 4, 5]

    from_two = await event_store.read(CHAT_ID, 2)

    assert stored_versions(from_two) == [3, 4, 5]

    tail_events = stored_events_only(from_two)

    expected_tail = events[2:]

    assert canonical_texts(tail_events) == canonical_texts(expected_tail)

    at_the_end = await event_store.read(CHAT_ID, 5)

    assert at_the_end == []

    past_the_end = await event_store.read(CHAT_ID, 99)

    assert past_the_end == []


async def test_chats_lists_every_written_chat_in_sorted_order(event_store: EventStore) -> None:
    """``chats`` is sorted, whatever order the chats were first written in."""
    before_anything = await event_store.chats()

    assert before_anything == []

    written_names = ["chat-c", "chat-a", "chat-b"]

    for one_name in written_names:
        one_chat_id = make_chat_id(one_name)

        batch = [build_event(f"{one_name}-0", one_chat_id, 0)]

        await event_store.append(one_chat_id, batch, 0)

    known_chats = await event_store.chats()

    expected_chats = [make_chat_id("chat-a"), make_chat_id("chat-b"), make_chat_id("chat-c")]

    assert known_chats == expected_chats


async def test_a_subscriber_receives_every_later_event_of_every_chat_in_append_order(
    event_store: EventStore,
) -> None:
    """A subscriber sees the whole store from the moment it subscribed, in commit order.

    An empty append and a refused append both sit in the middle of the run, because neither is a
    write and neither may reach a subscriber.
    """
    early_batch = [build_event("early-0", CHAT_ID, 0)]

    await event_store.append(CHAT_ID, early_batch, 0)

    async with open_subscription(event_store) as subscription:
        first_here = [build_event("late-a", CHAT_ID, 1)]

        await event_store.append(CHAT_ID, first_here, 1)

        other_here = [build_event("late-b", OTHER_CHAT_ID, 2)]

        await event_store.append(OTHER_CHAT_ID, other_here, 0)

        no_events: list[Event] = []

        await event_store.append(CHAT_ID, no_events, 2)

        refused_batch = [build_event("refused-0", OTHER_CHAT_ID, 4)]

        with pytest.raises(ChatMismatchError):
            await event_store.append(CHAT_ID, refused_batch, 2)

        last_here = [build_event("late-c", CHAT_ID, 3)]

        await event_store.append(CHAT_ID, last_here, 2)

        delivered = await take_stored_events(subscription, 3)

    assert stored_event_ids(delivered) == ["late-a", "late-b", "late-c"]

    assert stored_versions(delivered) == [2, 1, 3]

    assert delivered[0].chat_id == CHAT_ID

    assert delivered[1].chat_id == OTHER_CHAT_ID

    assert delivered[2].chat_id == CHAT_ID


async def test_two_subscribers_see_identical_sequences(event_store: EventStore) -> None:
    """Every subscriber gets every event: the stream is copied, not shared out."""
    async with (
        open_subscription(event_store) as first_subscription,
        open_subscription(event_store) as second_subscription,
    ):
        own_batch = build_events(CHAT_ID, 2, "a")

        await event_store.append(CHAT_ID, own_batch, 0)

        other_batch = build_events(OTHER_CHAT_ID, 2, "b")

        await event_store.append(OTHER_CHAT_ID, other_batch, 0)

        first_seen = await take_stored_events(first_subscription, 4)

        second_seen = await take_stored_events(second_subscription, 4)

    assert stored_event_ids(first_seen) == ["a-0", "a-1", "b-0", "b-1"]

    assert canonical_texts(first_seen) == canonical_texts(second_seen)


async def test_closing_one_subscriber_leaves_the_others_and_the_appends_working(
    event_store: EventStore,
) -> None:
    """Closing a subscriber is a local act: no other reader and no writer notices."""
    async with open_subscription(event_store) as survivor:
        doomed = event_store.subscribe()

        first_batch = [build_event("a-0", CHAT_ID, 0)]

        await event_store.append(CHAT_ID, first_batch, 0)

        doomed_seen = await take_stored_events(doomed, 1)

        assert stored_event_ids(doomed_seen) == ["a-0"]

        await close_subscription(doomed)

        second_batch = [build_event("b-0", CHAT_ID, 1)]

        new_version = await event_store.append(CHAT_ID, second_batch, 1)

        assert new_version == 2

        survivor_seen = await take_stored_events(survivor, 2)

    assert stored_event_ids(survivor_seen) == ["a-0", "b-0"]

    stored_events = await event_store.read(CHAT_ID)

    assert stored_versions(stored_events) == [1, 2]


async def test_a_subscriber_that_never_reads_does_not_block_appends(
    event_store: EventStore,
) -> None:
    """Appends do not wait on a reader. Whether the backlog is bounded is the store's choice."""
    async with open_subscription(event_store):
        appending = append_one_at_a_time(event_store, CHAT_ID, BUFFER_PROBE_COUNT)

        appended_count = await asyncio.wait_for(appending, APPEND_BUDGET_SECONDS)

        assert appended_count == BUFFER_PROBE_COUNT

        current_version = await event_store.version(CHAT_ID)

        assert current_version == BUFFER_PROBE_COUNT

        last_version = BUFFER_PROBE_COUNT - 1

        tail = await event_store.read(CHAT_ID, last_version)

        assert stored_versions(tail) == [BUFFER_PROBE_COUNT]


async def test_racing_appends_have_exactly_one_winner(event_store: EventStore) -> None:
    """Many writers at one version: one append returns, and the chat holds only its batch."""
    racing = race_appends(event_store, CHAT_ID, RACING_APPEND_COUNT)

    winning_indexes, winning_versions, failures = await asyncio.wait_for(
        racing, APPEND_BUDGET_SECONDS
    )

    assert winning_versions == [1]

    expected_failure_count = RACING_APPEND_COUNT - 1

    assert len(failures) == expected_failure_count

    for one_failure in failures:
        assert isinstance(one_failure, ConcurrencyError)

        assert one_failure.expected_version == 0

        assert one_failure.actual_version == 1

    current_version = await event_store.version(CHAT_ID)

    assert current_version == 1

    stored_events = await event_store.read(CHAT_ID)

    assert stored_versions(stored_events) == [1]

    winning_index = winning_indexes[0]

    assert stored_event_ids(stored_events) == [f"race-{winning_index}"]


async def test_racing_appends_have_one_winner_behind_an_unread_subscriber(
    event_store: EventStore,
) -> None:
    """The same race, run with a backlog big enough to make a buffering store await mid-append.

    A store whose critical section is await-free cannot be interleaved by an event loop at all,
    so this adds nothing for one. A store that awaits a bounded queue inside its critical section
    without holding a lock across that await can be, and this is the case that catches it.
    """
    async with open_subscription(event_store):
        filling = append_one_at_a_time(event_store, OTHER_CHAT_ID, BUFFER_PROBE_COUNT)

        filled_count = await asyncio.wait_for(filling, APPEND_BUDGET_SECONDS)

        assert filled_count == BUFFER_PROBE_COUNT

        racing = race_appends(event_store, CHAT_ID, RACING_APPEND_COUNT)

        winning_indexes, winning_versions, failures = await asyncio.wait_for(
            racing, APPEND_BUDGET_SECONDS
        )

    assert winning_versions == [1]

    expected_failure_count = RACING_APPEND_COUNT - 1

    assert len(failures) == expected_failure_count

    for one_failure in failures:
        assert isinstance(one_failure, ConcurrencyError)

    current_version = await event_store.version(CHAT_ID)

    assert current_version == 1

    stored_events = await event_store.read(CHAT_ID)

    assert stored_versions(stored_events) == [1]

    winning_index = winning_indexes[0]

    assert stored_event_ids(stored_events) == [f"race-{winning_index}"]


@slow_property
@given(history=CHAT_HISTORIES, drawn=st.data())
async def test_a_history_appended_in_random_batches_reads_back_and_folds_the_same(
    event_store_factory: StoreFactory, history: ChatHistory, drawn: st.DataObject
) -> None:
    """However a legal history is cut into batches, the log reads back as the same history.

    The property builds its own store per example rather than taking the function-scoped
    ``event_store`` fixture, which Hypothesis would reuse across every example and which would
    therefore see the same event ids twice.
    """
    batch_sizes = st.integers(min_value=MIN_BATCH_SIZE, max_value=MAX_BATCH_SIZE)

    async with event_store_factory() as store:
        remaining = list(history.events)

        appended_count = 0

        while len(remaining) > 0:
            wanted_size = drawn.draw(batch_sizes)

            batch = remaining[:wanted_size]

            remaining = remaining[wanted_size:]

            new_version = await store.append(history.chat_id, batch, appended_count)

            appended_count = appended_count + len(batch)

            assert new_version == appended_count

        stored_events = await store.read(history.chat_id)

        expected_versions: list[int] = []

        for index in range(appended_count):
            expected_versions.append(index + 1)

        assert stored_versions(stored_events) == expected_versions

        read_events = stored_events_only(stored_events)

        assert canonical_texts(read_events) == canonical_texts(history.events)

        from_store = fold(history.chat_id, read_events)

        from_history = fold(history.chat_id, history.events)

        assert canonical_json(from_store) == canonical_json(from_history)

        assert from_store.version == appended_count

        known_chats = await store.chats()

        assert known_chats == [history.chat_id]


async def test_an_empty_append_with_a_stale_version_is_still_refused(
    event_store: EventStore,
) -> None:
    """An empty batch is still held to ``expected_version``, because the caller's bug is the point.

    The port says so in as many words: a caller who names the wrong version has a bug whether or
    not it brought any events, and accepting it quietly hides the second writer the check exists to
    catch. Nothing tested it — the empty-append test only ever passes a correct version — which is
    how a store could have waived the check for empty batches and stayed green.
    """
    first_batch = build_events(CHAT_ID, 2, "stale")

    await event_store.append(CHAT_ID, first_batch, 0)

    no_events: list[Event] = []

    with pytest.raises(ConcurrencyError) as refusal:
        await event_store.append(CHAT_ID, no_events, 0)

    assert refusal.value.expected_version == 0

    assert refusal.value.actual_version == 2

    unchanged_version = await event_store.version(CHAT_ID)

    assert unchanged_version == 2


async def test_a_batch_breaking_two_rules_reports_the_version_conflict_first(
    event_store: EventStore,
) -> None:
    """When a batch is both stale and holds a duplicate id, the version conflict is what is raised.

    The precedence is deliberate and documented in the memory store — version, then chat, then ids
    — because a stale version means a second writer and that is the more urgent fact: the duplicate
    may only exist *because* the caller was working from an old read. Nothing tested the ordering,
    so a store was free to report either, and a mutant that moved the version check after the write
    survived every contract test.
    """
    first_batch = build_events(CHAT_ID, 2, "both")

    await event_store.append(CHAT_ID, first_batch, 0)

    repeat_of_a_stored_event = first_batch[0]

    doubly_invalid = [repeat_of_a_stored_event]

    with pytest.raises(ConcurrencyError) as refusal:
        await event_store.append(CHAT_ID, doubly_invalid, 0)

    assert refusal.value.actual_version == 2

    unchanged_version = await event_store.version(CHAT_ID)

    assert unchanged_version == 2

    unchanged_read = await event_store.read(CHAT_ID)

    assert stored_event_ids(unchanged_read) == stored_event_ids(await event_store.read(CHAT_ID))
