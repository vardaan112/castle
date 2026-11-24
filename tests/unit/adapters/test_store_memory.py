"""What is true of the in-memory event store and of no other one.

The contract every store satisfies lives in ``tests/contracts/event_store_contract.py`` and runs
against this adapter from there. What is left here is what only a store holding Python objects in
one process can get wrong: state shared between two instances, and lists shared with the caller.
"""

from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.events import Event
from chatagent.ports.event_store import EventStore
from tests.contracts.event_store_contract import (
    CHAT_ID,
    build_event,
    build_events,
    stored_versions,
)


async def test_a_memory_store_satisfies_the_event_store_protocol() -> None:
    """The adapter is usable as an ``EventStore``, which pyright checks on this assignment."""
    store: EventStore = MemoryEventStore()

    starting_version = await store.version(CHAT_ID)

    assert starting_version == 0

    known_chats = await store.chats()

    assert known_chats == []


async def test_two_memory_stores_share_nothing() -> None:
    """Two stores are two logs: neither the events nor the written event ids are class state."""
    first_store = MemoryEventStore()

    second_store = MemoryEventStore()

    batch = [build_event("a-0", CHAT_ID, 0)]

    first_version = await first_store.append(CHAT_ID, batch, 0)

    assert first_version == 1

    second_version = await second_store.version(CHAT_ID)

    assert second_version == 0

    second_read = await second_store.read(CHAT_ID)

    assert second_read == []

    second_chats = await second_store.chats()

    assert second_chats == []

    same_ids_batch = [build_event("a-0", CHAT_ID, 0)]

    accepted_version = await second_store.append(CHAT_ID, same_ids_batch, 0)

    assert accepted_version == 1


async def test_mutating_the_batch_after_an_append_does_not_change_the_store() -> None:
    """The store copies what it was given: the caller's list is still the caller's."""
    store = MemoryEventStore()

    batch: list[Event] = [build_event("a-0", CHAT_ID, 0)]

    await store.append(CHAT_ID, batch, 0)

    batch.append(build_event("a-1", CHAT_ID, 1))

    stored_events = await store.read(CHAT_ID)

    assert stored_versions(stored_events) == [1]

    current_version = await store.version(CHAT_ID)

    assert current_version == 1


async def test_mutating_a_read_result_does_not_change_the_store() -> None:
    """``read`` hands back a list of its own, so a caller cannot edit the log through it."""
    store = MemoryEventStore()

    batch = build_events(CHAT_ID, 2, "a")

    await store.append(CHAT_ID, batch, 0)

    first_read = await store.read(CHAT_ID)

    assert stored_versions(first_read) == [1, 2]

    first_read.clear()

    second_read = await store.read(CHAT_ID)

    assert stored_versions(second_read) == [1, 2]

    current_version = await store.version(CHAT_ID)

    assert current_version == 2
