"""The scheduler's slots: how many workers a chat may run, and who gets the next one.

**Two managers stand here, and they differ only in whose turn it is.** ``SimpleSlotManager``
keeps one arrival-ordered queue, scanned for the first entry whose chat has room.
``FairSlotManager`` keeps one queue per chat and a round-robin over them, so a chat with a single
question waits for at most one grant per other chat rather than for another chat's whole backlog;
it is the one every ``ActorRegistry`` built so far is given. Part 7.1 replaces both.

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
from datetime import datetime, timedelta
from functools import partial

from chatagent.actor.chat_actor import InputSink
from chatagent.actor.inputs import SlotGranted
from chatagent.domain.ids import ChatId, RequestId, WorkerId
from chatagent.domain.requests import CostClass
from chatagent.ports.clock import Clock, TimerHandle
from chatagent.ports.ids import IdGen

__all__ = [
    "DEFAULT_HEDGE_AFTER_S",
    "DEFAULT_MAX_WORKERS_GLOBAL",
    "DEFAULT_MAX_WORKERS_PER_CHAT",
    "NO_DELAY",
    "FairSlotManager",
    "SimpleSlotManager",
]

DEFAULT_MAX_WORKERS_PER_CHAT = 4

DEFAULT_MAX_WORKERS_GLOBAL = 16

NO_DELAY = 0.0

FIRST_TICKET = 0

NOTHING_HELD = 0

GRANTS_ARE_NOT_HEDGED = False

HEDGED_COST_CLASS: CostClass = "quick"
"""The one cost class a hedge is ever offered for."""

DEFAULT_HEDGE_AFTER_S = 10.0
"""How long a quick request may run before a second worker is offered alongside it.

Ten seconds against a quick question's own two: a run that has taken five times what the class
budgets for is one something has gone wrong with, and a second attempt is cheaper than waiting for
the first to time out. Below that a hedge would be the common case rather than the exception, and
every quick question would cost two model calls.

Only quick requests are hedged. A deep run takes minutes by design, so a second one would double
the cost of the thing most expensive to run, and 7.2's fast take is what covers for the wait there.
"""

NO_GRANTS_YET = 0

NEVER_GRANTED = -1
"""The grant number of a chat that has been granted nothing, which sorts before every real one."""


@dataclass(frozen=True, order=True)
class _Turn:
    """One waiting chat's place in the turn order, in the order the fields are compared.

    ``order=True`` is what sorts it: when it was last granted, then its oldest queued ticket,
    which is arrival order among chats that have been granted nothing.
    """

    last_grant: int

    ticket: int

    chat_id: ChatId


@dataclass(frozen=True)
class _HeldSlot:
    """One slot this manager has granted, and what it needs to know to hedge it later.

    The cost class and the instant are kept only for hedging. ``_Waiting`` deliberately drops the
    cost class because nothing in the queue orders by it; a *held* slot needs it, because only a
    quick request is ever hedged.
    """

    request_id: RequestId

    cost_class: CostClass

    granted_at: datetime


@dataclass(frozen=True)
class _Waiting:
    """One request in the queue, with the ticket that names its delay timer.

    The cost class is kept, and was not until part 7.2. Nothing here orders by it even now: this
    manager grants in arrival order and part 7.1's priority queue is the one that sorts. What
    needs it is hedging, which only ever offers a second worker to a **quick** request, so the
    class has to survive the queue to reach the slot that is granted from it.
    """

    chat_id: ChatId

    request_id: RequestId

    cost_class: CostClass

    ticket: int


def _names_this_request(entries: list[_Waiting], chat_id: ChatId, request_id: RequestId) -> bool:
    """Say whether one of these waiting entries is this chat's request.

    Args:
        entries: The entries to look through.
        chat_id: The chat to match.
        request_id: The request to match.

    Returns:
        True when one entry names both.
    """
    for one_entry in entries:
        if one_entry.chat_id != chat_id:
            continue

        if one_entry.request_id == request_id:
            return True

    return False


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
        hedge_after_s: float = DEFAULT_HEDGE_AFTER_S,
    ) -> None:
        """Start with nothing queued, nothing held and no chat attached.

        Args:
            clock: Where a delayed request's wait is measured.
            ids: Where each grant's worker id comes from.
            max_workers_per_chat: How many workers one chat may run at once.
            max_workers_global: How many workers the whole process may run at once.
            hedge_after_s: How long a quick request may run before a second worker is offered
                alongside it.
        """
        self._clock = clock

        self._ids = ids

        self._max_workers_per_chat = max_workers_per_chat

        self._max_workers_global = max_workers_global

        self._sinks: dict[ChatId, InputSink] = {}

        self._waiting: list[_Waiting] = []

        self._held: dict[ChatId, dict[WorkerId, _HeldSlot]] = {}

        self._hedge_timers: dict[tuple[ChatId, WorkerId], TimerHandle] = {}

        self._hedge_after_s = hedge_after_s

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

        self._cancel_the_hedges_of(chat_id)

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

        already_pending = self._is_already_pending(chat_id, request_id)

        if already_pending:
            return

        ticket = self._next_ticket

        self._next_ticket = ticket + 1

        entry = _Waiting(
            chat_id=chat_id, request_id=request_id, cost_class=cost_class, ticket=ticket
        )

        if delay_s == NO_DELAY:
            self._enqueue(entry)

            return

        due = self._clock.now() + timedelta(seconds=delay_s)

        handle = self._clock.call_at(due, partial(self._delay_is_over, entry))

        self._timers[ticket] = handle

        self._delayed[ticket] = entry

    def _is_already_pending(self, chat_id: ChatId, request_id: RequestId) -> bool:
        """Say whether this request is already waiting for a slot or waiting out a delay.

        A **granted** request is not pending: its entry left the queue when the slot was granted.
        That is the whole point of keying on pending rather than on ever-requested. A retry asks
        again under the same request id once its slot has been released, and the scheduler's
        hedging asks for a second slot for a request that is already running, so a guard that
        remembered every request ever asked for would break the first and forbid the second.

        Args:
            chat_id: The chat asking.
            request_id: The request asking.

        Returns:
            True when a repeat should be ignored.
        """
        delayed_entries: list[_Waiting] = []

        for one_ticket in self._delayed:
            delayed_entries.append(self._delayed[one_ticket])

        if _names_this_request(delayed_entries, chat_id, request_id):
            return True

        return _names_this_request(self._waiting, chat_id, request_id)

    def hedge_later(self, chat_id: ChatId, worker_ids: tuple[WorkerId, ...]) -> None:
        """Re-arm the hedge timers of runs that just took an amendment.

        Re-arming rather than cancelling is the point: the run may still get stuck on the new
        question, and then it is worth hedging again.

        A worker this manager is not holding is ignored, because a steer can name a run that has
        already reported.

        Args:
            chat_id: The chat the runs belong to.
            worker_ids: The runs that took the amendment.
        """
        held_in_chat = self._held.get(chat_id)

        if held_in_chat is None:
            return

        for one_worker_id in worker_ids:
            one_slot = held_in_chat.get(one_worker_id)

            if one_slot is None:
                continue

            self._cancel_the_hedge_timer(entry_key=(chat_id, one_worker_id))

            self._arm_the_hedge(chat_id, one_worker_id, one_slot.cost_class)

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

        self._cancel_the_hedge_timer(entry_key=(chat_id, worker_id))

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
        """Cancel every timer that is left, so nothing this manager set outlives it.

        Both kinds: the delay timers that hold a retry back, and the hedge timers that offer a
        second worker. Either left behind is a timer that fires into a closed process.
        """
        timers = self._timers

        self._timers = {}

        self._delayed = {}

        for one_ticket in timers:
            timers[one_ticket].cancel()

        hedges = self._hedge_timers

        self._hedge_timers = {}

        for one_key in hedges:
            hedges[one_key].cancel()

    def _cancel_the_hedges_of(self, chat_id: ChatId) -> None:
        """Cancel the hedge timers of one chat, because its actor is closing.

        A timer left behind here is one that fires at a chat with no sink and no slots, which is
        harmless in effect and a leak in fact: the test that holds this manager to leaving no timer
        behind caught it.

        Args:
            chat_id: The chat whose hedges are no longer owed.
        """
        doomed: list[tuple[ChatId, WorkerId]] = []

        for one_chat_id, one_worker_id in self._hedge_timers:
            if one_chat_id == chat_id:
                doomed.append((one_chat_id, one_worker_id))

        for one_key in doomed:
            self._cancel_the_hedge_timer(entry_key=one_key)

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

    def _arm_the_hedge(self, chat_id: ChatId, worker_id: WorkerId, cost_class: CostClass) -> None:
        """Set a timer for when this slot becomes worth hedging, if it ever is.

        A timer rather than a poll, because the moment is known exactly when the slot is granted:
        ``hedge_after_s`` from now. Polling would mean waking for every chat on a fixed interval to
        ask a question whose answer is a subtraction.

        Only a quick request gets one. A deep run takes minutes by design, so a second one would
        double the cost of the most expensive thing here, and part 7.2's fast take is what covers
        the wait for those.

        Args:
            chat_id: The chat the slot belongs to.
            worker_id: The worker holding it.
            cost_class: What the request costs, which decides whether a hedge is offered at all.
        """
        if cost_class != HEDGED_COST_CLASS:
            return

        due = self._clock.now() + timedelta(seconds=self._hedge_after_s)

        sink = self._sinks[chat_id]

        request_id = self._held[chat_id][worker_id].request_id

        def offer_it() -> None:
            self._offer_a_hedge(chat_id, worker_id, sink, request_id)

        handle = self._clock.call_at(due, offer_it)

        self._hedge_timers[(chat_id, worker_id)] = handle

    def _cancel_the_hedge_timer(self, entry_key: tuple[ChatId, WorkerId]) -> None:
        """Drop the hedge timer for one slot, because the slot is gone.

        A released slot needs no hedge: whatever it was running either answered or failed, and a
        timer that fired afterwards would offer a second worker for work nobody is doing.

        Args:
            entry_key: The chat and worker whose timer to cancel.
        """
        handle = self._hedge_timers.pop(entry_key, None)

        if handle is None:
            return

        handle.cancel()

    def _offer_a_hedge(
        self, chat_id: ChatId, worker_id: WorkerId, sink: InputSink, request_id: RequestId
    ) -> None:
        """Grant a second worker for a slot that has been running too long, if there is room.

        The slot may be gone by now even though ``release`` cancels the timer: a timer that had
        already fired is past cancelling, so this re-reads the table rather than trusting that it
        was called at a good moment. The sink comes from the closure, because the chat that held
        the slot is the chat the grant goes to and ``detach`` cancels the timer with it.

        Every reason not to hedge is one boolean rather than five early returns, and that is
        deliberate. Two of them -- a slot that is gone and a chat that is gone -- are the real-clock
        race above, which ``FakeClock`` cannot reproduce: it re-checks each timer as it drains, so a
        cancel always wins and the callback never runs late. As early returns they were branches no
        test could reach, and the choice was a coverage pragma, which is a comment, or deleting the
        guard and taking a ``KeyError`` inside a timer callback. Folded into one decision they are
        inputs rather than branches, the guard stays, and the caps cover the false side.

        Capacity is checked against both caps, because a hedge is an ordinary extra worker as far
        as the limits are concerned. A chat at its cap would rather spend its last slot on a
        request with no worker at all than on a second worker for one that has one.

        Args:
            chat_id: The chat the slow slot belongs to.
            worker_id: The worker holding it.
            sink: Where the grant goes, captured when the timer was armed.
            request_id: The request the slow slot is running, captured with it.
        """
        self._hedge_timers.pop((chat_id, worker_id), None)

        held_in_chat = self._held.get(chat_id, {})

        slot_is_still_held = worker_id in held_in_chat

        nothing_is_waiting = len(self._waiting) == 0

        global_count = self._global_held_count()

        process_has_room = global_count < self._max_workers_global

        chat_has_room = len(held_in_chat) < self._max_workers_per_chat

        worth_hedging = (
            slot_is_still_held and nothing_is_waiting and process_has_room and chat_has_room
        )

        if not worth_hedging:
            return

        hedge_worker_id = self._ids.new_worker_id()

        held_in_chat[hedge_worker_id] = _HeldSlot(
            request_id=request_id,
            cost_class=HEDGED_COST_CLASS,
            granted_at=self._clock.now(),
        )

        grant = SlotGranted(request_id=request_id, worker_id=hedge_worker_id, hedge=True)

        sink(grant)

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

        held_in_chat[worker_id] = _HeldSlot(
            request_id=entry.request_id,
            cost_class=entry.cost_class,
            granted_at=self._clock.now(),
        )

        grant = SlotGranted(
            request_id=entry.request_id, worker_id=worker_id, hedge=GRANTS_ARE_NOT_HEDGED
        )

        sink(grant)

        self._arm_the_hedge(entry.chat_id, worker_id, entry.cost_class)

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


class FairSlotManager:
    """Grants worker slots under the same two caps, round-robin over the chats that are waiting.

    One FIFO queue per chat, which is request order and so arrival order within that chat, and a
    turn order over the chats whose queue is not empty: least recently granted first, and a chat
    that has never been granted ahead of every chat that has. So no chat's backlog can make
    another chat wait for more than one grant per chat ahead of it.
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

        self._queues: dict[ChatId, list[_Waiting]] = {}

        self._last_grant: dict[ChatId, int] = {}

        self._held: dict[ChatId, dict[WorkerId, RequestId]] = {}

        self._timers: dict[int, TimerHandle] = {}

        self._delayed: dict[int, _Waiting] = {}

        self._next_ticket = FIRST_TICKET

        self._grants_made = NO_GRANTS_YET

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Say where one chat's grants should be delivered.

        Args:
            chat_id: The chat being served.
            sink: Where to put that chat's inputs.
        """
        self._sinks[chat_id] = sink

    def detach(self, chat_id: ChatId) -> None:
        """Forget one chat: its queue, its slots and its waits all go.

        Args:
            chat_id: The chat whose actor is closing.
        """
        self._sinks.pop(chat_id, None)

        self._held.pop(chat_id, None)

        self._forget_the_queue_of(chat_id)

        self._cancel_the_waits_of(chat_id)

        self._pump()

    def request(
        self, chat_id: ChatId, request_id: RequestId, cost_class: CostClass, delay_s: float
    ) -> None:
        """Ask for a slot for one request, joining its chat's queue now or when the delay passes.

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

        already_pending = self._is_already_pending(chat_id, request_id)

        if already_pending:
            return

        ticket = self._next_ticket

        self._next_ticket = ticket + 1

        entry = _Waiting(
            chat_id=chat_id, request_id=request_id, cost_class=cost_class, ticket=ticket
        )

        if delay_s == NO_DELAY:
            self._enqueue(entry)

            return

        due = self._clock.now() + timedelta(seconds=delay_s)

        handle = self._clock.call_at(due, partial(self._delay_is_over, entry))

        self._timers[ticket] = handle

        self._delayed[ticket] = entry

    def _is_already_pending(self, chat_id: ChatId, request_id: RequestId) -> bool:
        """Say whether this request is already waiting for a slot or waiting out a delay.

        A **granted** request is not pending: its entry left the queue when the slot was granted.
        That is the whole point of keying on pending rather than on ever-requested. A retry asks
        again under the same request id once its slot has been released, and the scheduler's
        hedging asks for a second slot for a request that is already running, so a guard that
        remembered every request ever asked for would break the first and forbid the second.

        Args:
            chat_id: The chat asking.
            request_id: The request asking.

        Returns:
            True when a repeat should be ignored.
        """
        delayed_entries: list[_Waiting] = []

        for one_ticket in self._delayed:
            delayed_entries.append(self._delayed[one_ticket])

        if _names_this_request(delayed_entries, chat_id, request_id):
            return True

        queue = self._queues.get(chat_id)

        if queue is None:
            return False

        return _names_this_request(queue, chat_id, request_id)

    def hedge_later(self, chat_id: ChatId, worker_ids: tuple[WorkerId, ...]) -> None:
        """Do nothing: this manager offers no hedges, so it has none to move.

        It is here for the protocol, not for behaviour. ``SimpleSlotManager`` is the one the
        process runs on, and this one is kept for the fairness properties recorded against it.

        Args:
            chat_id: Ignored.
            worker_ids: Ignored.
        """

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
        counted = NOTHING_HELD

        for one_chat_id in self._queues:
            counted = counted + len(self._queues[one_chat_id])

        return counted

    def waiting_count_for(self, chat_id: ChatId) -> int:
        """Return how many of one chat's requests are queued.

        Args:
            chat_id: The chat to measure.

        Returns:
            The length of that chat's own queue.
        """
        queue = self._queues.get(chat_id)

        if queue is None:
            return NOTHING_HELD

        queued_count = len(queue)

        return queued_count

    def rotation(self) -> tuple[ChatId, ...]:
        """Return the chats that have a request waiting, in the order they will be served."""
        ordered = self._waiting_chats_in_turn_order()

        order = tuple(ordered)

        return order

    def pending_timer_count(self) -> int:
        """Return how many delayed requests have not yet joined the queue."""
        timer_count = len(self._timers)

        return timer_count

    async def aclose(self) -> None:
        """Cancel every delay timer and let go of every chat, so nothing outlives this manager.

        The sinks go with the timers. A grant handed to an actor after the process has declared
        itself shut down is a worker nobody will ever close, and an actor whose own shutdown broke
        part way through is exactly the caller that would still be releasing slots here.
        """
        timers = self._timers

        self._timers = {}

        self._delayed = {}

        self._sinks = {}

        self._queues = {}

        self._held = {}

        self._last_grant = {}

        for one_ticket in timers:
            timers[one_ticket].cancel()

    def _forget_the_queue_of(self, chat_id: ChatId) -> None:
        """Drop one chat's queue and forget its place in the turn order.

        Forgetting the place is what keeps a chat's turn bounded by the chats in the process rather
        than by every chat it has ever held. A chat that comes back is a new actor, and a new
        actor has never been granted anything.

        Args:
            chat_id: The chat being forgotten.
        """
        self._queues.pop(chat_id, None)

        self._last_grant.pop(chat_id, None)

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
        """Put one delayed request in its chat's queue, now that its wait has passed.

        Args:
            entry: The entry whose timer fired.
        """
        self._timers.pop(entry.ticket, None)

        self._delayed.pop(entry.ticket, None)

        self._enqueue(entry)

    def _enqueue(self, entry: _Waiting) -> None:
        """Put one entry at the back of its chat's queue and see what can now be granted.

        Args:
            entry: The entry to queue.
        """
        queue = self._queues.setdefault(entry.chat_id, [])

        queue.append(entry)

        self._pump()

    def _pump(self) -> None:
        """Grant to each chat whose turn it is in its own order, until none can run.

        One pass is not enough: a grant consumes its entry without freeing anything, so the next
        chat in the rotation may still have room of its own.
        """
        while True:
            granted = self._grant_one()

            if not granted:
                return

    def _grant_one(self) -> bool:
        """Grant the head of the next chat's queue, if a chat's turn and both caps allow one.

        Returns:
            True when an entry left a queue, so the caller should look again.
        """
        global_count = self._global_held_count()

        if global_count >= self._max_workers_global:
            return False

        chosen_chat_id = self._chat_to_serve_next()

        if chosen_chat_id is None:
            return False

        queue = self._queues[chosen_chat_id]

        entry = queue.pop(0)

        self._drop_the_queue_if_it_emptied(chosen_chat_id)

        sink = self._sinks.get(chosen_chat_id)

        if sink is None:
            return True

        self._grants_made = self._grants_made + 1

        self._last_grant[chosen_chat_id] = self._grants_made

        worker_id = self._ids.new_worker_id()

        held_in_chat = self._held.setdefault(chosen_chat_id, {})

        held_in_chat[worker_id] = entry.request_id

        grant = SlotGranted(
            request_id=entry.request_id, worker_id=worker_id, hedge=GRANTS_ARE_NOT_HEDGED
        )

        sink(grant)

        return True

    def _chat_to_serve_next(self) -> ChatId | None:
        """Return the chat whose turn it is and which has room, or None when no chat has both.

        Returns:
            The first waiting chat in turn order that is under its own cap, or None.
        """
        ordered = self._waiting_chats_in_turn_order()

        for one_chat_id in ordered:
            chat_is_full = self.held_count(one_chat_id) >= self._max_workers_per_chat

            if chat_is_full:
                continue

            return one_chat_id

        nothing_can_run = None

        return nothing_can_run

    def _waiting_chats_in_turn_order(self) -> list[ChatId]:
        """Return every chat with a queued request, least recently granted first.

        A chat that has never been granted sorts ahead of every chat that has, and two chats that
        have both never been granted are separated by their oldest queued ticket, which is arrival
        order. Every queue here is non-empty: the one that empties is dropped as it empties.

        Returns:
            The chats in the order their next request would be served.
        """
        turns: list[_Turn] = []

        for one_chat_id in self._queues:
            queue = self._queues[one_chat_id]

            last_grant = self._last_grant.get(one_chat_id, NEVER_GRANTED)

            turns.append(_Turn(last_grant=last_grant, ticket=queue[0].ticket, chat_id=one_chat_id))

        turns.sort()

        ordered: list[ChatId] = []

        for one_turn in turns:
            ordered.append(one_turn.chat_id)

        return ordered

    def _drop_the_queue_if_it_emptied(self, chat_id: ChatId) -> None:
        """Forget one chat's queue once its last entry has been taken.

        Args:
            chat_id: The chat just served.
        """
        queue = self._queues[chat_id]

        chat_is_still_waiting = len(queue) > NOTHING_HELD

        if chat_is_still_waiting:
            return

        self._queues.pop(chat_id)

    def _global_held_count(self) -> int:
        """Return how many slots every chat is holding together."""
        counted = NOTHING_HELD

        for one_chat_id in self._held:
            counted = counted + len(self._held[one_chat_id])

        return counted
