"""The subscription fan-out every event store shares: one queue per subscriber, filled in order.

``EventStore.subscribe`` promises four things that have nothing to do with where a store keeps its
events, so they are implemented once here and reused by both the in-memory adapter and the SQLite
one: a subscription starts when ``subscribe()`` is called rather than when its iterator is first
awaited, every subscriber receives every event, all subscribers agree on one global order, and
closing one subscriber disturbs neither the other subscribers nor any append.

**A subscription is an object, not an async generator, because only ``aclose()`` may end it.** An
async generator reaps itself in the ``finally`` of its own body, and that made two things true that
a subscriber cannot live with. A ``CancelledError`` thrown into the ``await queue.get()`` — which is
exactly what ``asyncio.wait_for`` does when it times out — ran that ``finally`` and closed the
generator, so the next ``anext`` raised ``StopAsyncIteration``, indistinguishable from a clean end
of stream; and ``aclose()`` on a generator whose iterator had never been started never ran the body
at all, so its queue stayed registered and ``publish`` went on filling it without bound.
``Subscription`` keeps the reaping in an explicit ``aclose()`` instead, so a cancelled or timed-out
wait loses no event and ends nothing, a never-started subscription unregisters on ``aclose()`` like
any other, and "wait for an event with a timeout, render, repeat" is a shape a caller can write.
The price is that ``aclose()`` is now the **only** thing that unregisters a queue: breaking out of
an ``async for`` and dropping the subscription no longer reaps it, so a caller closes it, or wraps
it in something that does.

**A close wakes a reader that is already waiting**, by queueing a ``None`` behind whatever that
subscriber had buffered. ``aclose`` is the only place that queues one, and ``publish`` takes a
sequence of stored events, so the sentinel means one thing: the end of a ``queue.get()`` that no
event is coming for. Without it, a reader blocked in ``__anext__`` while another task closed its
subscription would wait for an event that ``publish`` no longer has its queue to fill, which is a
hang rather than an end of stream.

**Subscriptions buffer without a bound.** Each subscriber gets its own unbounded queue, filled with
``put_nowait``, which never blocks, never waits on a consumer and never fails. That is what makes
"every subscriber gets every event" and "closing a subscriber never affects an append" both true at
once, and the price is memory: a subscriber that never reads holds every event appended since it
subscribed until ``aclose()`` unregisters its queue. A bounded queue would have to choose between
dropping events and stalling the writer, and both are worse for a log whose only subscriber is the
UI event panel.

**``publish`` is deliberately synchronous.** It walks the live subscriptions and fills their queues
with no ``await`` anywhere, which is what keeps one append's events contiguous and in order for
every subscriber: the event loop has no suspension point to interleave a second append's fan-out
at, and no ``aclose()`` can unregister a queue part way through the walk. A store calls it inside
whatever critical section its appends run under, which for a durable store means after the commit,
so nothing a subscriber sees can still be rolled back.

The SQLite store goes further and runs its ``COMMIT`` and this call as one step a cancellation
cannot interrupt, so ``publish`` must **stay** synchronous: an ``await`` added here would re-open
the window where a committed batch reaches nobody, which is the defect that step was built to
close.
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence

from chatagent.ports.event_store import StoredEvent

__all__ = ["Subscription", "SubscriptionHub"]

type SubscriptionQueue = asyncio.Queue[StoredEvent | None]


class Subscription:
    """One subscriber's queue, the reader that drains it, and the ``aclose`` that ends it.

    It satisfies ``AsyncIterator[StoredEvent]``, which is what ``EventStore.subscribe`` promises
    its caller, so ``async for`` reads it and ``anext`` reads one event from it.
    """

    def __init__(
        self,
        subscription_id: int,
        queue: SubscriptionQueue,
        unregister: Callable[[int], None],
    ) -> None:
        """Hold one subscriber's queue and the way to unregister it.

        Args:
            subscription_id: The key the hub registered this subscription under.
            queue: This subscription's own queue, which ``publish`` fills with events and
                ``aclose`` ends with a ``None``.
            unregister: The hub's removal of that key, which ``aclose`` calls.
        """
        self._subscription_id = subscription_id

        self._queue = queue

        self._unregister = unregister

        self._closed = False

    def __aiter__(self) -> AsyncIterator[StoredEvent]:
        """Return this subscription, which is already its own iterator.

        Returns:
            This subscription, so ``async for`` over it reads its events.
        """
        own_iterator: AsyncIterator[StoredEvent] = self

        return own_iterator

    async def __anext__(self) -> StoredEvent:
        """Wait for this subscriber's next event.

        Cancelling this wait — which is what ``asyncio.wait_for`` does when it times out — ends
        nothing and loses nothing: the ``CancelledError`` leaves this method, the event the queue
        had not handed over is still queued, and the next call waits on the same queue again.

        Returns:
            The next event published to this subscriber, in global publish order.

        Raises:
            StopAsyncIteration: If ``aclose`` has already ended this subscription, or ends it
                while this wait is in flight. Nothing else ends it.
        """
        if self._closed:
            raise StopAsyncIteration

        queued = await self._queue.get()

        if queued is None:
            raise StopAsyncIteration

        stored_event = queued

        return stored_event

    async def aclose(self) -> None:
        """End this subscription and unregister its queue, so ``publish`` stops filling it.

        Every later ``__anext__`` raises ``StopAsyncIteration``, whatever is still buffered, and
        the backlog is freed with this object. A read already waiting on the queue is woken by the
        ``None`` queued here and raises ``StopAsyncIteration`` too, rather than waiting for an
        event that can no longer arrive. It does the same work whether or not the iterator was
        ever started, and a second call changes nothing a caller can see.
        """
        self._closed = True

        self._unregister(self._subscription_id)

        self._queue.put_nowait(None)


class SubscriptionHub:
    """Every live subscriber's queue, and the fan-out one commit's events travel through."""

    def __init__(self) -> None:
        """Start with no subscribers."""
        self._queues_by_id: dict[int, SubscriptionQueue] = {}

        self._next_subscription_id = 0

    def subscribe(self) -> Subscription:
        """Register one subscriber and return the subscription that drains its queue.

        The queue is registered here rather than when the subscription is first awaited, so an
        event published immediately after this call is already buffered when the first ``anext``
        arrives.

        Returns:
            A subscription over stored events, in global publish order. ``aclose()`` on it
            unregisters the subscription and frees whatever backlog it was still holding, and
            nothing else does.
        """
        subscription_id = self._next_subscription_id

        self._next_subscription_id = subscription_id + 1

        queue: SubscriptionQueue = asyncio.Queue()

        self._queues_by_id[subscription_id] = queue

        subscription = Subscription(subscription_id, queue, self._unregister)

        return subscription

    def publish(self, committed_events: Sequence[StoredEvent]) -> None:
        """Hand one batch of stored events to every live subscriber, in order.

        Args:
            committed_events: The events just committed, in the order they were stored.
        """
        for one_stored_event in committed_events:
            for one_queue in self._queues_by_id.values():
                one_queue.put_nowait(one_stored_event)

    def live_subscriber_count(self) -> int:
        """Return how many subscribers ``publish`` would fill right now.

        Unregistering a closed subscription changes nothing a subscriber can read, so this is the
        one window onto it: it is what lets a test see that ``aclose()`` really stopped the
        fan-out instead of leaving an orphaned queue to grow.

        Returns:
            The number of registered subscriptions, which counts every ``subscribe()`` that has
            not been closed.
        """
        live_count = len(self._queues_by_id)

        return live_count

    def _unregister(self, subscription_id: int) -> None:
        """Stop publishing to one subscription.

        Args:
            subscription_id: The key to remove, which may already be gone because the same
                subscription was closed twice.
        """
        self._queues_by_id.pop(subscription_id, None)
