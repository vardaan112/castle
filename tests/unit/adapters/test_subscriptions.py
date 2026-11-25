"""The subscription hub's own tests: what a cancelled read does, and what ends a subscription.

The contract suite reads only events it already knows are buffered, so no read there ever times
out. These are the tests about the reads that do: a cancelled or timed-out ``anext`` must leave the
subscription live and lose nothing, and ``aclose()`` must be the only thing that ends it.
"""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest

from chatagent.adapters._subscriptions import Subscription, SubscriptionHub
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.events import Event
from chatagent.domain.ids import make_chat_id
from chatagent.ports.event_store import StoredEvent
from tests.builders import make_chatter_ignored, make_stored_event

CHAT_ID_TEXT = "chat-a"

BASE_TIME = datetime(2026, 3, 1, tzinfo=UTC)

STEP = timedelta(seconds=1)

SHORT_TIMEOUT_SECONDS = 0.01

BUFFERED_READ_TIMEOUT_SECONDS = 5.0

WOKEN_READ_TIMEOUT_SECONDS = 1.0

LONG_RUN_READS = 1000

LONG_RUN_TIMEOUT_SECONDS = 0.001

LONG_RUN_MAX_LEAD = 2

LONG_RUN_SEED = 20261124

MINIMUM_TIMED_OUT_READS = 100

LONG_RUN_ITERATION_LIMIT = LONG_RUN_READS * 10

LCG_MULTIPLIER = 1103515245

LCG_INCREMENT = 12345

LCG_MODULUS = 2147483648

LCG_DISCARDED_LOW_BITS = 65536


class SeededChoices:
    """A seeded linear congruential generator, so "random timeouts" stay reproducible.

    ``random`` would do the same job, but a seeded generator written out here keeps the schedule
    identical on every run and in every profile, which is what makes the number of timeouts this
    suite reports a measurement rather than a sample.
    """

    def __init__(self, seed: int) -> None:
        """Start the generator at one seed."""
        self._state = seed

    def next_below(self, bound: int) -> int:
        """Return the next pseudo-random integer in ``range(bound)``."""
        advanced = self._state * LCG_MULTIPLIER + LCG_INCREMENT

        self._state = advanced % LCG_MODULUS

        shifted = self._state // LCG_DISCARDED_LOW_BITS

        chosen = shifted % bound

        return chosen


def build_event(index: int) -> Event:
    """Return the smallest event the store holds, numbered by the caller."""
    stamped_at = BASE_TIME + STEP * index

    event_id = f"e-{index}"

    message_id = f"m-{index}"

    one_event = make_chatter_ignored(
        event_id=event_id,
        chat_id=CHAT_ID_TEXT,
        at=stamped_at,
        causation_id=None,
        message_id=message_id,
    )

    return one_event


def build_stored_event(index: int) -> StoredEvent:
    """Return one stored event, numbered by the caller and versioned from 1."""
    one_event = build_event(index)

    version = index + 1

    stored_event = make_stored_event(chat_id=CHAT_ID_TEXT, version=version, event=one_event)

    return stored_event


def publish_one(hub: SubscriptionHub, index: int) -> None:
    """Publish a single numbered event to every live subscriber."""
    batch = [build_stored_event(index)]

    hub.publish(batch)


async def read_with_timeout(subscription: Subscription, timeout_seconds: float) -> StoredEvent:
    """Read one event, giving up after a timeout the caller chose."""
    pending = anext(subscription)

    stored_event = await asyncio.wait_for(pending, timeout_seconds)

    return stored_event


async def test_a_timed_out_read_leaves_the_subscription_live_and_delivers_the_next_event() -> None:
    """A read that times out ends nothing: the next read returns the event appended after it."""
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    publish_one(hub, 0)

    first_seen = await read_with_timeout(subscription, BUFFERED_READ_TIMEOUT_SECONDS)

    assert first_seen.event.event_id == "e-0"

    with pytest.raises(TimeoutError):
        await read_with_timeout(subscription, SHORT_TIMEOUT_SECONDS)

    assert hub.live_subscriber_count() == 1

    publish_one(hub, 1)

    second_seen = await read_with_timeout(subscription, BUFFERED_READ_TIMEOUT_SECONDS)

    assert second_seen.event.event_id == "e-1"


async def test_a_cancelled_read_leaves_the_subscription_live_and_loses_nothing() -> None:
    """Cancelling the task a read runs in is the same story as timing it out."""
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    pending = anext(subscription)

    reading = asyncio.ensure_future(pending)

    await asyncio.sleep(0)

    reading.cancel()

    with pytest.raises(asyncio.CancelledError):
        await reading

    publish_one(hub, 0)

    seen = await read_with_timeout(subscription, BUFFERED_READ_TIMEOUT_SECONDS)

    assert seen.event.event_id == "e-0"

    assert hub.live_subscriber_count() == 1


async def test_a_thousand_reads_with_firing_timeouts_lose_nothing_and_repeat_nothing() -> None:
    """One subscription, a thousand events, pseudo-random timeouts that really do fire.

    The lead is capped so the queue keeps running dry, which is what makes a read time out: a run
    whose producer stays ahead of its consumer would never reach the behaviour this is about. The
    schedule is seeded, so the number of reads that time out is the same on every run; the
    assertion is a floor rather than that number, and the counts are printed for ``-s``.
    """
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    choices = SeededChoices(LONG_RUN_SEED)

    published_count = 0

    received_ids: list[str] = []

    timed_out_count = 0

    iteration_count = 0

    while len(received_ids) < LONG_RUN_READS:
        iteration_count = iteration_count + 1

        assert iteration_count <= LONG_RUN_ITERATION_LIMIT, (
            f"the run stalled after {len(received_ids)} of {LONG_RUN_READS} events, "
            f"with {published_count} published: an event was lost"
        )

        batch_size = choices.next_below(LONG_RUN_MAX_LEAD + 1)

        current_lead = published_count - len(received_ids)

        room_to_publish = LONG_RUN_MAX_LEAD - current_lead

        if batch_size > room_to_publish:
            batch_size = room_to_publish

        remaining = LONG_RUN_READS - published_count

        if batch_size > remaining:
            batch_size = remaining

        for one_step in range(batch_size):
            publish_one(hub, published_count + one_step)

        published_count = published_count + batch_size

        try:
            stored_event = await read_with_timeout(subscription, LONG_RUN_TIMEOUT_SECONDS)
        except TimeoutError:
            timed_out_count = timed_out_count + 1

            continue

        received_ids.append(stored_event.event.event_id)

    expected_ids: list[str] = []

    for one_index in range(LONG_RUN_READS):
        expected_ids.append(f"e-{one_index}")

    print(
        f"long run: {len(received_ids)} events received, "
        f"{timed_out_count} of {iteration_count} reads timed out"
    )

    assert received_ids == expected_ids

    assert timed_out_count >= MINIMUM_TIMED_OUT_READS

    assert hub.live_subscriber_count() == 1


async def test_aclose_unregisters_a_subscription_whose_iterator_was_never_started() -> None:
    """The never-started case is the one an async generator's ``finally`` never reached."""
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    assert hub.live_subscriber_count() == 1

    await subscription.aclose()

    assert hub.live_subscriber_count() == 0

    publish_one(hub, 0)

    assert hub.live_subscriber_count() == 0


async def test_aclose_unregisters_a_subscription_that_was_already_read() -> None:
    """A subscription that has delivered events unregisters on ``aclose()`` just the same."""
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    publish_one(hub, 0)

    seen = await read_with_timeout(subscription, BUFFERED_READ_TIMEOUT_SECONDS)

    assert seen.event.event_id == "e-0"

    await subscription.aclose()

    assert hub.live_subscriber_count() == 0


async def test_aclose_ends_the_stream_even_with_events_still_buffered() -> None:
    """``aclose()`` is the end of the stream, whatever the queue is still holding."""
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    publish_one(hub, 0)

    await subscription.aclose()

    with pytest.raises(StopAsyncIteration):
        await anext(subscription)


async def test_aclose_wakes_a_read_that_is_already_waiting() -> None:
    """A close from elsewhere ends a read in flight, rather than leaving it waiting for ever.

    The reader is blocked on a queue the hub has just stopped filling, so no event is ever coming:
    the end of the stream is the only honest answer, and the only alternative is a hang.
    """
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    pending = anext(subscription)

    reading = asyncio.ensure_future(pending)

    await asyncio.sleep(0)

    assert not reading.done()

    await subscription.aclose()

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(reading, WOKEN_READ_TIMEOUT_SECONDS)

    assert hub.live_subscriber_count() == 0


async def test_a_double_aclose_is_harmless() -> None:
    """Closing twice unregisters once and raises nothing."""
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    await subscription.aclose()

    await subscription.aclose()

    assert hub.live_subscriber_count() == 0

    with pytest.raises(StopAsyncIteration):
        await anext(subscription)


async def test_closing_one_subscriber_leaves_another_reading() -> None:
    """Unregistering one queue leaves the other subscriber's queue filled as before."""
    hub = SubscriptionHub()

    doomed = hub.subscribe()

    survivor = hub.subscribe()

    await doomed.aclose()

    assert hub.live_subscriber_count() == 1

    publish_one(hub, 0)

    seen = await read_with_timeout(survivor, BUFFERED_READ_TIMEOUT_SECONDS)

    assert seen.event.event_id == "e-0"


async def test_a_subscription_is_an_async_iterator_that_async_for_reads() -> None:
    """The shape the port promises: an ``AsyncIterator`` an ``async for`` can walk."""
    hub = SubscriptionHub()

    subscription = hub.subscribe()

    assert isinstance(subscription, AsyncIterator)

    publish_one(hub, 0)

    publish_one(hub, 1)

    walked_ids: list[str] = []

    async for one_stored_event in subscription:
        walked_ids.append(one_stored_event.event.event_id)

        if len(walked_ids) == 2:
            await subscription.aclose()

    assert walked_ids == ["e-0", "e-1"]

    assert hub.live_subscriber_count() == 0


async def test_a_memory_store_subscription_survives_a_timed_out_read() -> None:
    """The panel's own shape, end to end: wait with a timeout, append, read that event."""
    store = MemoryEventStore()

    subscription = cast(Subscription, store.subscribe())

    chat_id = make_chat_id(CHAT_ID_TEXT)

    with pytest.raises(TimeoutError):
        await read_with_timeout(subscription, SHORT_TIMEOUT_SECONDS)

    first_batch = [build_event(0)]

    new_version = await store.append(chat_id, first_batch, 0)

    assert new_version == 1

    seen = await read_with_timeout(subscription, BUFFERED_READ_TIMEOUT_SECONDS)

    assert seen.event.event_id == "e-0"

    assert seen.version == 1

    await subscription.aclose()

    with pytest.raises(StopAsyncIteration):
        await anext(subscription)
