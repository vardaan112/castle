"""The subscription fan-out every event store shares: one queue per subscriber, filled in order.

``EventStore.subscribe`` promises four things that have nothing to do with where a store keeps its
events, so they are implemented once here and reused by both the in-memory adapter and the SQLite
one: a subscription starts when ``subscribe()`` is called rather than when its iterator is first
awaited, every subscriber receives every event, all subscribers agree on one global order, and
closing one subscriber disturbs neither the other subscribers nor any append.

**Subscriptions buffer without a bound.** Each subscriber gets its own unbounded queue, filled with
``put_nowait``, which never blocks, never waits on a consumer and never fails. That is what makes
"every subscriber gets every event" and "closing a subscriber never affects an append" both true at
once, and the price is memory: a subscriber that never reads holds every event appended since it
subscribed until its iterator is closed. A bounded queue would have to choose between dropping
events and stalling the writer, and both are worse for a log whose only subscriber is the UI event
panel. A subscription is reaped in the iterator's ``finally``, so closing it, breaking out of the
loop and letting it be finalised all unregister the queue and free the backlog; a ``subscribe()``
whose iterator is never started and never closed keeps its queue until the hub itself is dropped.

**``publish`` is deliberately synchronous.** It walks the live subscriptions and fills their queues
with no ``await`` anywhere, which is what keeps one append's events contiguous and in order for
every subscriber: the event loop has no suspension point to interleave a second append's fan-out
at, and a subscriber whose iterator is being finalised cannot unregister itself part way through
the walk. A store calls it inside whatever critical section its appends run under, which for a
durable store means after the commit, so nothing a subscriber sees can still be rolled back.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence

from chatagent.ports.event_store import StoredEvent

__all__ = ["SubscriptionHub"]


class SubscriptionHub:
    """Every live subscriber's queue, and the fan-out one commit's events travel through."""

    def __init__(self) -> None:
        """Start with no subscribers."""
        self._queues_by_id: dict[int, asyncio.Queue[StoredEvent]] = {}

        self._next_subscription_id = 0

    def subscribe(self) -> AsyncIterator[StoredEvent]:
        """Register one subscriber and return the iterator that drains its queue.

        The queue is registered here rather than when the iterator is first awaited, so an event
        published immediately after this call is already buffered when the first ``anext`` arrives.

        Returns:
            An async iterator of stored events, in global publish order. Closing it unregisters
            the subscription and frees whatever backlog it was still holding.
        """
        subscription_id = self._next_subscription_id

        self._next_subscription_id = subscription_id + 1

        queue: asyncio.Queue[StoredEvent] = asyncio.Queue()

        self._queues_by_id[subscription_id] = queue

        subscription_iterator = self._drain(subscription_id, queue)

        return subscription_iterator

    def publish(self, committed_events: Sequence[StoredEvent]) -> None:
        """Hand one batch of stored events to every live subscriber, in order.

        Args:
            committed_events: The events just committed, in the order they were stored.
        """
        for one_stored_event in committed_events:
            for one_queue in self._queues_by_id.values():
                one_queue.put_nowait(one_stored_event)

    async def _drain(
        self, subscription_id: int, queue: asyncio.Queue[StoredEvent]
    ) -> AsyncIterator[StoredEvent]:
        """Yield one subscriber's events until the iterator is closed.

        Args:
            subscription_id: The key this subscription is registered under.
            queue: The subscription's own queue, which ``publish`` fills.

        Yields:
            Each event published after this subscription started, in global publish order.
        """
        try:
            while True:
                stored_event = await queue.get()

                yield stored_event
        finally:
            self._queues_by_id.pop(subscription_id, None)
