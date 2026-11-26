"""Grants worker slots by priority, with aging, so a cheap question never starves an expensive one.

The two caps are spec section 8's: at most ``global_cap`` workers across the process and
``per_chat_cap`` within one chat. What this adds over ``SimpleSlotManager`` is the order waiting
requests are granted in. A request's ``effective_rank`` is its cost rank, quick cheapest, minus one
for every whole ``aging_s`` it has waited, and the lowest effective rank is granted first. So quick
work overtakes deep work, and a deep request that has waited long enough overtakes new quick work
rather than waiting for a gap that may never come.

**Fairness has two halves, because one is not enough.** Aging fixes the starvation *between cost
classes*: a deep request's rank improves with its wait, so quick work cannot defer it for ever. It
does nothing about the starvation *between chats*, because requests of one class age at the same
rate and arrival order then decides everything, so one chat's backlog would shut another chat out
until it drained. The second half is the tie-break: among equal ranks, the chat granted
least recently goes first.

The second half is least-recently-granted order, and the correction to part 4.4 is where a newcomer
joins it. 4.4 treated a chat that had never been granted as the most deserving of all, so every new
chat jumped the rotation and a stream of them starved an established chat for as long as the stream
lasted. Here a chat's counter is set when it attaches, to whatever the grant sequence has reached,
so it joins at the back. Both starvations are gone rather than traded for each other.

The third and last term is the request's own monotonic ticket, which makes the grant order total:
two runs over the same arrivals grant in the same order, which is what lets a seed reproduce.

This lives under ``actor/`` rather than at ``workers/scheduler.py`` where the spec's tree puts it,
because a scheduler hands the actor a ``SlotGranted`` through an ``InputSink`` and both belong to
``actor``, which sits above ``workers`` in the import contracts. ``DECISIONS.md`` carries the row.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial

from chatagent.actor.chat_actor import InputSink
from chatagent.actor.inputs import SlotGranted
from chatagent.actor.slots import (
    DEFAULT_MAX_WORKERS_GLOBAL,
    DEFAULT_MAX_WORKERS_PER_CHAT,
    NO_DELAY,
)
from chatagent.domain.ids import ChatId, RequestId, WorkerId
from chatagent.domain.requests import CostClass
from chatagent.ports.clock import Clock, TimerHandle
from chatagent.ports.ids import IdGen

__all__ = [
    "COST_RANKS",
    "DEFAULT_AGING_SECONDS",
    "PriorityScheduler",
]

COST_RANKS: dict[CostClass, int] = {"quick": 0, "medium": 1, "deep": 2}
"""How expensive each class is to run, lowest granted first before any aging is applied."""

DEFAULT_AGING_SECONDS = 20.0
"""How long a request waits to gain one rank, which is spec section 8's ``aging_s``."""

FIRST_TICKET = 1

GRANTS_ARE_NOT_HEDGED = False
"""Part 7.2 is what grants a second slot for one request; every grant here is the first."""


@dataclass(frozen=True)
class _Queued:
    """One request waiting for a slot, with everything its priority is computed from."""

    chat_id: ChatId

    request_id: RequestId

    cost_class: CostClass

    arrived_at: datetime

    ticket: int


class PriorityScheduler:
    """Grants slots under two caps, lowest effective rank first, with aging for fairness."""

    def __init__(
        self,
        clock: Clock,
        ids: IdGen,
        per_chat_cap: int = DEFAULT_MAX_WORKERS_PER_CHAT,
        global_cap: int = DEFAULT_MAX_WORKERS_GLOBAL,
        aging_s: float = DEFAULT_AGING_SECONDS,
    ) -> None:
        """Hold the clock every wait is measured on and the caps every grant is checked against.

        Args:
            clock: Where the time a request has waited comes from.
            ids: Where a granted worker's id comes from.
            per_chat_cap: The most workers one chat may hold.
            global_cap: The most workers the process may hold.
            aging_s: How long a request waits to gain one rank.

        Raises:
            ValueError: If a cap or the aging window is not positive.
        """
        if per_chat_cap <= 0:
            per_chat_message = f"per_chat_cap must be positive, got {per_chat_cap}"

            raise ValueError(per_chat_message)

        if global_cap <= 0:
            global_message = f"global_cap must be positive, got {global_cap}"

            raise ValueError(global_message)

        if aging_s <= 0.0:
            aging_message = f"aging_s must be positive, got {aging_s}"

            raise ValueError(aging_message)

        self._clock = clock

        self._ids = ids

        self._per_chat_cap = per_chat_cap

        self._global_cap = global_cap

        self._aging_s = aging_s

        self._sinks: dict[ChatId, InputSink] = {}

        self._waiting: list[_Queued] = []

        self._held: dict[ChatId, dict[WorkerId, RequestId]] = {}

        self._timers: dict[int, TimerHandle] = {}

        self._delayed: dict[int, _Queued] = {}

        self._next_ticket = FIRST_TICKET

        self._grant_sequence = 0

        self._last_grant: dict[ChatId, int] = {}

    def attach(self, chat_id: ChatId, sink: InputSink) -> None:
        """Take the callback one chat's grants are handed to.

        Args:
            chat_id: The chat attaching.
            sink: Where its grants go.
        """
        self._sinks[chat_id] = sink

        self._last_grant.setdefault(chat_id, self._grant_sequence)

    def detach(self, chat_id: ChatId) -> None:
        """Forget one chat: its sink, its slots, its queue and its waits.

        Args:
            chat_id: The chat going away.
        """
        self._sinks.pop(chat_id, None)

        self._last_grant.pop(chat_id, None)

        self._held.pop(chat_id, None)

        self._forget_the_queue_of(chat_id)

        self._cancel_the_waits_of(chat_id)

        self._pump()

    def request(
        self, chat_id: ChatId, request_id: RequestId, cost_class: CostClass, delay_s: float
    ) -> None:
        """Ask for a slot, joining the queue now or once a delay has passed.

        A repeat for a pair that is already pending is ignored, so a recovery that re-queues what
        the log says was running takes one slot rather than two. A request that already **holds** a
        slot is not pending, which is what leaves room for part 7.2's hedge.

        Args:
            chat_id: The chat asking.
            request_id: The request asking.
            cost_class: How expensive its question is, which sets its starting rank.
            delay_s: How long to wait before joining the queue, zero to join now.

        Raises:
            ValueError: If the delay is negative.
        """
        if delay_s < NO_DELAY:
            negative_message = f"a slot delay must not be negative, got {delay_s}"

            raise ValueError(negative_message)

        if self._is_already_pending(chat_id, request_id):
            return

        ticket = self._next_ticket

        self._next_ticket = ticket + 1

        entry = _Queued(
            chat_id=chat_id,
            request_id=request_id,
            cost_class=cost_class,
            arrived_at=self._clock.now(),
            ticket=ticket,
        )

        if delay_s == NO_DELAY:
            self._enqueue(entry)

            return

        due = self._clock.now() + timedelta(seconds=delay_s)

        handle = self._clock.call_at(due, partial(self._delay_is_over, entry))

        self._timers[ticket] = handle

        self._delayed[ticket] = entry

    def cancel(self, chat_id: ChatId, request_id: RequestId) -> bool:
        """Drop one pending request, whether it is queued or still waiting out a delay.

        A request that already holds a slot is not dropped: the actor releases that by worker id,
        because only it knows which worker the slot was spent on.

        Args:
            chat_id: The chat whose request it is.
            request_id: The request to drop.

        Returns:
            True when something was dropped.
        """
        kept: list[_Queued] = []

        dropped = False

        for one_entry in self._waiting:
            if one_entry.chat_id == chat_id and one_entry.request_id == request_id:
                dropped = True

                continue

            kept.append(one_entry)

        self._waiting = kept

        for one_ticket in list(self._delayed):
            one_entry = self._delayed[one_ticket]

            if one_entry.chat_id != chat_id:
                continue

            if one_entry.request_id != request_id:
                continue

            self._delayed.pop(one_ticket)

            handle = self._timers.pop(one_ticket)

            handle.cancel()

            dropped = True

        return dropped

    def hedge_later(self, chat_id: ChatId, worker_ids: tuple[WorkerId, ...]) -> None:
        """Do nothing: this scheduler offers no hedges, so it has none to move.

        It is here for the protocol. Part 7.2's hedge lives in ``SimpleSlotManager``, which is what
        the process runs on; this scheduler is part 7.1's priority queue and is wired nowhere yet.

        Args:
            chat_id: Ignored.
            worker_ids: Ignored.
        """

    def release(self, chat_id: ChatId, worker_id: WorkerId) -> None:
        """Give one slot back and see what the freed capacity can now grant.

        Releasing a slot this scheduler does not hold does nothing, because the actor may release
        one worker twice.

        Args:
            chat_id: The chat the worker ran for.
            worker_id: The worker whose slot it was.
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
        """Return how many slots one chat holds.

        Args:
            chat_id: The chat to count.

        Returns:
            Its held slot count.
        """
        held_in_chat = self._held.get(chat_id)

        if held_in_chat is None:
            return 0

        counted = len(held_in_chat)

        return counted

    def waiting_count(self) -> int:
        """Return how many requests are queued across every chat.

        Returns:
            The queued count, which excludes requests still waiting out a delay.
        """
        counted = len(self._waiting)

        return counted

    def waiting_count_for(self, chat_id: ChatId) -> int:
        """Return how many of one chat's requests are queued.

        Args:
            chat_id: The chat to count.

        Returns:
            Its queued count.
        """
        counted = 0

        for one_entry in self._waiting:
            if one_entry.chat_id == chat_id:
                counted = counted + 1

        return counted

    def pending_timer_count(self) -> int:
        """Return how many delays have been armed and not yet fired.

        Returns:
            The armed timer count.
        """
        counted = len(self._timers)

        return counted

    def effective_rank(self, entry_cost_class: CostClass, waited_s: float) -> int:
        """Return the rank one request is granted on, given how long it has waited.

        Args:
            entry_cost_class: How expensive the request is.
            waited_s: How long it has been queued.

        Returns:
            Its cost rank less one for every whole aging window it has waited.
        """
        cost_rank = COST_RANKS[entry_cost_class]

        windows_waited = int(waited_s // self._aging_s)

        ranked = cost_rank - windows_waited

        return ranked

    async def aclose(self) -> None:
        """Cancel every delay and let go of every chat, so nothing outlives this scheduler.

        The sinks go with the timers. A grant handed to an actor after the process has declared
        itself shut down is a worker nobody will ever close, and an actor whose own shutdown broke
        part way through is exactly the caller that would still be releasing slots here. The
        registry keeps a failed actor's own shutdown going and closes the next one, so such a
        caller is reachable rather than hypothetical.
        """
        timers = self._timers

        self._timers = {}

        self._delayed = {}

        self._sinks = {}

        self._waiting = []

        self._held = {}

        self._last_grant = {}

        for one_ticket in timers:
            timers[one_ticket].cancel()

    def _is_already_pending(self, chat_id: ChatId, request_id: RequestId) -> bool:
        """Say whether this request is already queued or waiting out a delay.

        Args:
            chat_id: The chat asking.
            request_id: The request asking.

        Returns:
            True when a repeat should be ignored.
        """
        for one_entry in self._waiting:
            if one_entry.chat_id == chat_id and one_entry.request_id == request_id:
                return True

        for one_ticket in self._delayed:
            one_entry = self._delayed[one_ticket]

            if one_entry.chat_id == chat_id and one_entry.request_id == request_id:
                return True

        return False

    def _forget_the_queue_of(self, chat_id: ChatId) -> None:
        """Drop every queued entry belonging to one chat.

        Args:
            chat_id: The chat going away.
        """
        kept: list[_Queued] = []

        for one_entry in self._waiting:
            if one_entry.chat_id == chat_id:
                continue

            kept.append(one_entry)

        self._waiting = kept

    def _cancel_the_waits_of(self, chat_id: ChatId) -> None:
        """Cancel every armed delay belonging to one chat.

        Args:
            chat_id: The chat going away.
        """
        for one_ticket in list(self._delayed):
            if self._delayed[one_ticket].chat_id != chat_id:
                continue

            self._delayed.pop(one_ticket)

            handle = self._timers.pop(one_ticket)

            handle.cancel()

    def _delay_is_over(self, entry: _Queued) -> None:
        """Put one delayed request into the queue now that its wait has passed.

        The arrival stamp is taken again here rather than kept from the ask. A retry's backoff is
        time the request was **not** waiting for a slot, and counting it would age the request
        while it slept: a provider asking for a two-minute wait would hand back a request already
        aged six windows, outranking every quick question that really had been queued. The simple
        manager's own docstring states the contract this keeps — a retry goes to the back.

        Args:
            entry: The request whose delay fired.
        """
        self._timers.pop(entry.ticket, None)

        self._delayed.pop(entry.ticket, None)

        joined = _Queued(
            chat_id=entry.chat_id,
            request_id=entry.request_id,
            cost_class=entry.cost_class,
            arrived_at=self._clock.now(),
            ticket=entry.ticket,
        )

        self._enqueue(joined)

    def _enqueue(self, entry: _Queued) -> None:
        """Queue one request and see what can now be granted.

        Args:
            entry: The request to queue.
        """
        self._waiting.append(entry)

        self._pump()

    def _pump(self) -> None:
        """Grant as many waiting requests as the caps and the attached sinks allow."""
        granted_one = True

        while granted_one:
            granted_one = self._grant_one()

    def _grant_one(self) -> bool:
        """Grant the highest-priority request that a cap does not stop.

        Returns:
            True when one was granted, so the caller should look again.
        """
        if self._global_held_count() >= self._global_cap:
            return False

        chosen = self._index_of_the_next_grant()

        if chosen is None:
            return False

        entry = self._waiting.pop(chosen)

        sink = self._sinks.get(entry.chat_id)

        if sink is None:
            return True

        held_in_chat = self._held.setdefault(entry.chat_id, {})

        worker_id = self._ids.new_worker_id()

        held_in_chat[worker_id] = entry.request_id

        self._grant_sequence = self._grant_sequence + 1

        self._last_grant[entry.chat_id] = self._grant_sequence

        sink(
            SlotGranted(
                request_id=entry.request_id,
                worker_id=worker_id,
                hedge=GRANTS_ARE_NOT_HEDGED,
            )
        )

        return True

    def _index_of_the_next_grant(self) -> int | None:
        """Return which queued entry to grant next, or None when a cap stops every one.

        The whole queue is re-ranked on every grant rather than kept sorted, because a rank is a
        function of how long a request has waited and so changes with the clock.

        The third term is the request's own ticket, which is the spec's ``seq``: a monotonic
        counter rather than a clock reading. A wall-clock arrival stamp **always ties** under a
        fake clock, and within one actor step several slot requests run at one instant even under
        a real one, so order fell through to lexicographic request id and was correct only because
        both shipped id generators happen to be time-sortable. Nothing stated that dependency.

        Three terms is the whole key, and chat id and request id are deliberately **not** in it. A
        ticket is unique, so any term below it can never decide anything: a reviewer found both
        could be blanked with every test still green, which is the definition of a term nobody can
        hold to anything.

        The second term is when the asking chat was last granted, lowest first, which is what
        keeps one chat's backlog from shutting another chat out. A chat's counter is set when it
        attaches, to whatever the grant sequence has reached, so a chat that joins late enters the
        rotation at the **back** rather than at the front. That is the whole correction to part
        4.4: it treated a chat that had never been granted as the most deserving, which gave every
        newcomer precedence and let a stream of them starve an established chat indefinitely.

        Returns:
            The index into the queue, or None.
        """
        now = self._clock.now()

        best_index: int | None = None

        best_key: tuple[int, int, int] | None = None

        index = 0

        while index < len(self._waiting):
            entry = self._waiting[index]

            chat_is_full = self.held_count(entry.chat_id) >= self._per_chat_cap

            if chat_is_full:
                index = index + 1

                continue

            waited_s = (now - entry.arrived_at).total_seconds()

            key = (
                self.effective_rank(entry.cost_class, waited_s),
                self._last_grant.get(entry.chat_id, 0),
                entry.ticket,
            )

            if best_key is None or key < best_key:
                best_key = key

                best_index = index

            index = index + 1

        return best_index

    def _global_held_count(self) -> int:
        """Return how many slots are held across every chat.

        Returns:
            The total held slot count.
        """
        counted = 0

        for one_chat_id in self._held:
            counted = counted + len(self._held[one_chat_id])

        return counted
