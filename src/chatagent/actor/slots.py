"""The scheduler's slots: how many workers a chat may run, and who gets the next one.

``SimpleSlotManager`` holds spec section 8's two caps, ``DEFAULT_MAX_WORKERS_PER_CHAT`` and
``DEFAULT_MAX_WORKERS_GLOBAL``, and nothing else. Shortest job first, aging and hedging are part
7.1's; a grant here is first in, first served, which is why the class says *simple* in its name.

**One queue in arrival order, scanned for the first entry its chat has room for.** Within a chat
that is the request order the spec asks for: the actor creates requests in message order and asks
for each one's first slot in the same step, so an earlier question's request is always queued
first. A request whose wait has to be served joins the queue when the wait ends, so a retry goes
to the back rather than keeping the place it had before it failed.

**A delay is a timer, not a sleep.** A retry's wait is served by ``clock.call_at``, so the manager
holds no task of its own and virtual time drives it exactly like everything else. ``detach``
cancels the waits of the chat it forgets and ``aclose`` cancels every one that is left, so nothing
this manager scheduled outlives either.

**Releasing a slot nobody holds does nothing.** The actor releases a cancelled worker's slot when
it throws its work away, and releases a worker's slot again when a report arrives — the same
worker whenever that report was already on the queue when the cancel landed. One of the two has to
be a no-op, and making the manager idempotent is cheaper than making the actor guess which.
"""

from dataclasses import dataclass
from datetime import timedelta
from functools import partial

from chatagent.actor.chat_actor import InputSink
from chatagent.actor.inputs import SlotGranted
from chatagent.domain.ids import ChatId, RequestId, WorkerId
from chatagent.domain.requests import CostClass
from chatagent.ports.clock import Clock, TimerHandle
from chatagent.ports.ids import IdGen

__all__ = [
    "DEFAULT_MAX_WORKERS_GLOBAL",
    "DEFAULT_MAX_WORKERS_PER_CHAT",
    "NO_DELAY",
    "SimpleSlotManager",
]

DEFAULT_MAX_WORKERS_PER_CHAT = 4

DEFAULT_MAX_WORKERS_GLOBAL = 16

NO_DELAY = 0.0

FIRST_TICKET = 0

NOTHING_HELD = 0

GRANTS_ARE_NOT_HEDGED = False


@dataclass(frozen=True)
class _Waiting:
    """One request in the queue, with the ticket that names its delay timer.

    The cost class a request was asked for with is not kept: nothing here orders by it, and a
    field no code reads is a field no test can hold to anything. Part 7.1's priority queue is
    where it starts mattering.
    """

    chat_id: ChatId

    request_id: RequestId

    ticket: int


class SimpleSlotManager:
    """Grants worker slots under a per-chat cap and a global cap, first served among the free.

    "First in, first served" holds within one chat. Across chats the queue is scanned in arrival
    order for the first entry whose own chat has room, so a later request from a chat with a free
    slot is granted ahead of an earlier one from a chat that is full.
    """

    def __init__(
        self,
        clock: Clock,
        ids: IdGen,
        max_workers_per_chat: int = DEFAULT_MAX_WORKERS_PER_CHAT,
        max_workers_global: int = DEFAULT_MAX_WORKERS_GLOBAL,
    ) -> None:
        """Start with nothing queued, nothing held and no chat attached.

        Args:
            clock: Where a delayed request's wait is measured.
            ids: Where each grant's worker id comes from.
            max_workers_per_chat: How many workers one chat may run at once.
            max_workers_global: How many workers the whole process may run at once.
        """
        self._clock = clock

        self._ids = ids

        self._max_workers_per_chat = max_workers_per_chat

        self._max_workers_global = max_workers_global

        self._sinks: dict[ChatId, InputSink] = {}

        self._waiting: list[_Waiting] = []

        self._held: dict[ChatId, dict[WorkerId, RequestId]] = {}

        self._timers: dict[int, TimerHandle] = {}

        self._delayed: dict[int, _Waiting] = {}

        self._next_ticket = FIRST_TICKET

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Say where one chat's grants should be delivered.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self._sinks[chat_id] = sink

    def detach(self, chat_id: ChatId) -> None:
        """Forget one chat: its queued requests and the slots it was holding both go.

        Args:
            chat_id: The chat whose actor is closing.
        """
        self._sinks.pop(chat_id, None)

        self._held.pop(chat_id, None)

        kept: list[_Waiting] = []

        for one_entry in self._waiting:
            if one_entry.chat_id == chat_id:
                continue

            kept.append(one_entry)

        self._waiting = kept

        self._cancel_the_waits_of(chat_id)

        self._pump()

    def request(
        self, chat_id: ChatId, request_id: RequestId, cost_class: CostClass, delay_s: float
    ) -> None:
        """Ask for a slot for one request, joining the queue now or when the delay has passed.

        Args:
            chat_id: The chat the request belongs to.
            request_id: The request that wants to run.
            cost_class: What the request will cost, which this manager does not order by.
            delay_s: How long to wait before it joins the queue.

        Raises:
            ValueError: If the delay is negative.
        """
        if delay_s < NO_DELAY:
            negative_message = f"a slot delay must not be negative, got {delay_s}"

            raise ValueError(negative_message)

        ticket = self._next_ticket

        self._next_ticket = ticket + 1

        entry = _Waiting(chat_id=chat_id, request_id=request_id, ticket=ticket)

        if delay_s == NO_DELAY:
            self._enqueue(entry)

            return

        due = self._clock.now() + timedelta(seconds=delay_s)

        handle = self._clock.call_at(due, partial(self._delay_is_over, entry))

        self._timers[ticket] = handle

        self._delayed[ticket] = entry

    def release(self, chat_id: ChatId, worker_id: WorkerId) -> None:
        """Give back the slot one worker was holding, if this manager still holds it.

        Args:
            chat_id: The chat the worker ran in.
            worker_id: The worker whose slot is free.
        """
        held_in_chat = self._held.get(chat_id)

        if held_in_chat is None:
            return

        was_held = worker_id in held_in_chat

        if not was_held:
            return

        held_in_chat.pop(worker_id)

        self._pump()

    def held_count(self, chat_id: ChatId) -> int:
        """Return how many slots one chat is holding right now.

        Args:
            chat_id: The chat to measure.

        Returns:
            The number of workers that chat has running.
        """
        held_in_chat = self._held.get(chat_id)

        if held_in_chat is None:
            return NOTHING_HELD

        held_count = len(held_in_chat)

        return held_count

    def waiting_count(self) -> int:
        """Return how many requests are queued across every chat."""
        waiting_count = len(self._waiting)

        return waiting_count

    def pending_timer_count(self) -> int:
        """Return how many delayed requests have not yet joined the queue."""
        timer_count = len(self._timers)

        return timer_count

    async def aclose(self) -> None:
        """Cancel every delay timer that is left, so nothing this manager set outlives it."""
        timers = self._timers

        self._timers = {}

        self._delayed = {}

        for one_ticket in timers:
            timers[one_ticket].cancel()

    def _cancel_the_waits_of(self, chat_id: ChatId) -> None:
        """Cancel the delay timers of one chat, because its actor is closing.

        ``_timers`` and ``_delayed`` are written, fired and cleared together, so the pop below is
        strict on purpose: a ticket in one and not the other is a bug worth a ``KeyError``.

        Args:
            chat_id: The chat whose waits are no longer owed.
        """
        tickets: list[int] = []

        for one_ticket in self._delayed:
            if self._delayed[one_ticket].chat_id != chat_id:
                continue

            tickets.append(one_ticket)

        for one_ticket in tickets:
            self._delayed.pop(one_ticket)

            handle = self._timers.pop(one_ticket)

            handle.cancel()

    def _delay_is_over(self, entry: _Waiting) -> None:
        """Put one delayed request in the queue, now that its wait has passed.

        Args:
            entry: The entry whose timer fired.
        """
        self._timers.pop(entry.ticket, None)

        self._delayed.pop(entry.ticket, None)

        self._enqueue(entry)

    def _enqueue(self, entry: _Waiting) -> None:
        """Put one entry at the back of the queue and see what can now be granted.

        Args:
            entry: The entry to queue.
        """
        self._waiting.append(entry)

        self._pump()

    def _pump(self) -> None:
        """Grant to the first queued request whose chat has room, until none has.

        One pass is not enough: a grant consumes its entry without freeing anything, so the next
        entry may belong to a different chat that still has room of its own.
        """
        while True:
            granted = self._grant_one()

            if not granted:
                return

    def _grant_one(self) -> bool:
        """Grant the earliest queued request that both caps allow, if there is one.

        Returns:
            True when an entry left the queue, so the caller should look again.
        """
        global_count = self._global_held_count()

        if global_count >= self._max_workers_global:
            return False

        chosen_index = self._index_of_the_next_grant()

        if chosen_index is None:
            return False

        entry = self._waiting.pop(chosen_index)

        sink = self._sinks.get(entry.chat_id)

        if sink is None:
            return True

        worker_id = self._ids.new_worker_id()

        held_in_chat = self._held.setdefault(entry.chat_id, {})

        held_in_chat[worker_id] = entry.request_id

        grant = SlotGranted(
            request_id=entry.request_id, worker_id=worker_id, hedge=GRANTS_ARE_NOT_HEDGED
        )

        sink(grant)

        return True

    def _index_of_the_next_grant(self) -> int | None:
        """Return the position of the earliest queued entry whose chat has room.

        Returns:
            The index into the queue, or None when every queued chat is at its cap.
        """
        for one_index in range(len(self._waiting)):
            one_entry = self._waiting[one_index]

            chat_is_full = self.held_count(one_entry.chat_id) >= self._max_workers_per_chat

            if chat_is_full:
                continue

            return one_index

        nothing_can_run = None

        return nothing_can_run

    def _global_held_count(self) -> int:
        """Return how many slots every chat is holding together."""
        counted = NOTHING_HELD

        for one_chat_id in self._held:
            counted = counted + len(self._held[one_chat_id])

        return counted
