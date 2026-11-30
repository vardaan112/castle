"""Virtual time for the simulation: a clock that moves only when a test moves it.

Nothing in this module reads the wall clock. ``now`` is a stored instant, every timer and every
sleeper is an entry in one dictionary, and the only thing that moves time is ``advance``. The one
call into the real loop is the bare ``asyncio.sleep(0)`` that ``sleep(0)`` is required to be, which
waits for nothing; the drain hands control back through ``call_soon`` instead, because a real delay
would consume real time and make the simulation depend on how fast the machine is.

Three rules make a run reproducible.

Order is ``(due time, registration order)``. Timers are held in a dictionary keyed by a counter
that only ever increases, so iterating it yields timers in registration order, and taking the
first strictly-earliest timer in that iteration breaks ties by registration order without a second
sort key.

``advance`` moves time *as* timers fire, not in one jump at the end. Each timer fires with ``now``
standing at its own due time, so a callback that raises leaves the clock at that instant and the
exception leaves ``advance`` with the rest of the window unspent.

Between firings the event loop is drained: control goes back to the loop until it has no ready
callbacks left. Without that, code woken at one instant would not get the chance to schedule its
next piece of work, so a worker that wakes at ``t`` and sleeps again until ``t + d`` would miss its
own deadline inside the window a test asked for. The drain ends when the loop has nothing ready,
which is the same condition a real event loop needs to go idle; code that keeps the loop busy at a
single instant forever does not let either of them finish.
"""

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Sized
from datetime import UTC, datetime, timedelta

from chatagent.domain.fields import validated_utc_datetime
from chatagent.ports.clock import TimerHandle

__all__ = ["FakeClock"]

ZERO_SECONDS = 0.0

NO_READY_CALLBACKS = 0


def _check_seconds_not_negative(seconds: float) -> None:
    """Reject a negative duration before anything waits on it.

    Args:
        seconds: The duration a caller asked for.

    Raises:
        ValueError: If seconds is negative.
    """
    if seconds < ZERO_SECONDS:
        negative_message = f"seconds must not be negative, got {seconds}"

        raise ValueError(negative_message)


def _ready_callback_count(running_loop: asyncio.AbstractEventLoop) -> int:
    """Return how many callbacks the event loop already has queued to run.

    Args:
        running_loop: The loop being drained.

    Returns:
        The number of queued callbacks. A loop that does not expose its queue reports zero, which
        turns the drain into a single yield rather than an error.
    """
    ready_queue: Sized = getattr(running_loop, "_ready", ())

    queued_count = len(ready_queue)

    return queued_count


def _reject_negative_seconds_without_leaking(awaitable: object, seconds: float) -> None:
    """Reject a negative budget, closing the awaitable first so nothing is left un-awaited.

    A caller who passes a bare coroutine with a negative budget gets the right error either way, but
    raising before the coroutine is ever awaited leaves it un-awaited, which Python reports as a
    ``RuntimeWarning``. Under ``filterwarnings = ["error"]`` that warning becomes a second,
    confusing failure on top of the real one, so the coroutine is closed here. A task or a future
    is already scheduled and is left alone: closing it is not this function's business.

    Args:
        awaitable: The work the caller handed over, which may be a coroutine.
        seconds: The budget the caller asked for.

    Raises:
        ValueError: If seconds is negative.
    """
    if seconds >= ZERO_SECONDS:
        return

    if inspect.iscoroutine(awaitable):
        awaitable.close()

    _check_seconds_not_negative(seconds)


def _as_utc_instant(moment: datetime) -> datetime:
    """Return the same instant written at a zero offset, so the clock reads in UTC.

    An instant written in another zone is a perfectly good instant, so both the start and a
    ``call_at`` time accept one and are normalised here. A naive value is a different matter: it
    names no instant at all, so it is handed back unchanged for the domain validator to refuse.

    Args:
        moment: The instant to normalise, aware or naive.

    Returns:
        The same instant at a zero offset, or the value unchanged when it is naive, so that the
        domain validator is the one that reports it.
    """
    offset = moment.utcoffset()

    if offset is None:
        return moment

    utc_moment = moment.astimezone(UTC)

    return utc_moment


async def _yield_to_event_loop() -> None:
    """Hand control back to the event loop once, without consuming any time.

    An event is used rather than ``asyncio.sleep(0)`` because this is the drain's yield, which runs
    many times per advance, and an event lets the drain see the loop's ready queue between passes.
    Setting an event is also safe to do twice and safe to do after the waiter has gone away, which a
    future's ``set_result`` is not.
    """
    running_loop = asyncio.get_running_loop()

    resume_event = asyncio.Event()

    running_loop.call_soon(resume_event.set)

    await resume_event.wait()


async def _drain_event_loop() -> None:
    """Let the event loop run until it has no callbacks left ready to run.

    Only one drain may run on a loop at a time, and ``_claim_the_loop`` enforces that. Two
    overlapping drains never finish: each one's own pending yield is the other's ready callback, so
    neither ever sees an empty queue. Measured before the guard, two advances on one loop sat at a
    ready count of exactly one for two thousand passes each, fired nothing and left time unmoved.
    """
    running_loop = asyncio.get_running_loop()

    while True:
        await _yield_to_event_loop()

        queued_count = _ready_callback_count(running_loop)

        if queued_count == NO_READY_CALLBACKS:
            break


_DRAINING_LOOPS: set[int] = set()


def _claim_the_loop(running_loop: asyncio.AbstractEventLoop) -> int:
    """Claim a loop for one drain, refusing loudly if another clock is already draining it.

    A per-clock lock cannot cover this: two separate ``FakeClock`` objects on one event loop
    deadlock each other just as well as one clock does. There is no sensible way to interleave two
    drains, so the second caller is told rather than left to hang.

    Args:
        running_loop: The loop about to be drained.

    Returns:
        The key to release when the drain is done.

    Raises:
        RuntimeError: If another clock is already draining this loop.
    """
    loop_key = id(running_loop)

    if loop_key in _DRAINING_LOOPS:
        busy_message = (
            "another FakeClock is already advancing on this event loop; two clocks cannot drain "
            "one loop at the same time"
        )

        raise RuntimeError(busy_message)

    _DRAINING_LOOPS.add(loop_key)

    return loop_key


class _FakeTimer:
    """One callback on the fake clock, with the instant it is due at and the order it arrived."""

    def __init__(
        self,
        registry: dict[int, "_FakeTimer"],
        sequence: int,
        due_time: datetime,
        callback: Callable[[], None],
    ) -> None:
        """Remember where the timer is registered, when it is due and what to call.

        Args:
            registry: The clock's timers, keyed by registration order.
            sequence: This timer's key in that registry.
            due_time: The virtual instant the callback is due at.
            callback: What to call when that instant arrives.
        """
        self._registry = registry

        self.sequence = sequence

        self.due_time = due_time

        self.callback = callback

    def cancel(self) -> None:
        """Take the callback off the clock, whether or not its time has come."""
        self._registry.pop(self.sequence, None)


class _DeadlineGuard[T]:
    """The deadline half of a wait: it cancels the work and remembers that it did."""

    def __init__(self, inner_task: asyncio.Task[T]) -> None:
        """Remember the work to cancel when the deadline arrives.

        Args:
            inner_task: The task wrapping the awaitable being waited on.
        """
        self.inner_task = inner_task

        self.deadline_passed = False

    def cancel_the_work(self) -> None:
        """Record that the deadline arrived and cancel the work.

        Cancelling work that has already finished does nothing, so a result produced before the
        deadline fired is still returned.
        """
        self.deadline_passed = True

        self.inner_task.cancel()


class FakeClock:
    """Virtual time: ``now`` stands still until a test advances it, and timers fire in order."""

    def __init__(self, start: datetime) -> None:
        """Start virtual time at the given instant with nothing scheduled.

        Args:
            start: The instant ``now`` returns until time is advanced.

        Raises:
            ValueError: If start is naive or carries an offset other than UTC.
        """
        utc_start = _as_utc_instant(start)

        self._now = validated_utc_datetime(utc_start)

        self._timers: dict[int, _FakeTimer] = {}

        self._next_sequence = 0

        self._advance_lock = asyncio.Lock()

    def now(self) -> datetime:
        """Return the current virtual time as a timezone-aware datetime in UTC.

        Returns:
            The instant the clock has been advanced to.
        """
        current_time = self._now

        return current_time

    def pending_count(self) -> int:
        """Return how many timers and sleepers are still waiting for time to move.

        A sleeper counts as one timer, and so does the deadline of a ``wait_for`` that has not
        finished. Firing one or cancelling one takes it out of the count.

        Returns:
            The number of registered callbacks that have neither fired nor been cancelled.
        """
        waiting_count = len(self._timers)

        return waiting_count

    def call_at(self, when: datetime, callback: Callable[[], None]) -> TimerHandle:
        """Arrange for a callback to run when this clock reaches the given time.

        A callback whose instant has already passed is not dropped: it is due at once, so it fires
        at the start of the next ``advance`` or ``run_until_idle``, and firing it does not move the
        clock backwards. Callbacks due at the same instant run in the order they were registered.

        The instant is normalised to UTC here rather than when it is used. ``_fire_timer`` puts a
        timer's due time straight into ``now``, so an instant kept at another offset would make
        ``now`` return that offset for the length of the callback, breaking the port's promise that
        a reading is always in UTC. An advance ends by assigning its own target, so the wrong offset
        would disappear again the moment the callback returned, which is what made it invisible.

        Args:
            when: The instant to run at, timezone-aware.
            callback: What to call. It takes nothing and returns nothing.

        Returns:
            A handle that can cancel the callback.

        Raises:
            ValueError: If when is naive.
        """
        utc_when = _as_utc_instant(when)

        validated_when = validated_utc_datetime(utc_when)

        sequence = self._next_sequence

        self._next_sequence = sequence + 1

        timer = _FakeTimer(self._timers, sequence, validated_when, callback)

        self._timers[sequence] = timer

        return timer

    async def sleep(self, seconds: float) -> None:
        """Wait for the given number of virtual seconds, waking only when a test advances time.

        Args:
            seconds: How long to wait. Zero yields to the event loop exactly once, without
                advancing time and without registering a waiter. It is ``asyncio.sleep(0)``
                precisely because that is one pass: an event-based yield takes two, one to run the
                callback that sets it and another to resume the waiter, and the requirement is one.

        Raises:
            ValueError: If seconds is negative.
        """
        _check_seconds_not_negative(seconds)

        if seconds == ZERO_SECONDS:
            await asyncio.sleep(0)

            return

        deadline = self._now + timedelta(seconds=seconds)

        wake_event = asyncio.Event()

        handle = self.call_at(deadline, wake_event.set)

        try:
            await wake_event.wait()
        finally:
            handle.cancel()

    async def wait_for[T](self, awaitable: Awaitable[T], seconds: float) -> T:
        """Await something, giving up when this clock passes the deadline.

        The deadline is an ordinary timer on this clock, so it fires when a test advances time past
        it and never before, and it ties with other timers by registration order like any other.
        Work that finished before the deadline fired still wins, because cancelling finished work
        does nothing and its result is returned. A cancellation that did not come from the deadline
        is passed on as a cancellation rather than reported as a timeout, as long as the deadline
        has not yet fired. Once it has, this clock cannot tell a cancellation that came from the
        deadline from one that arrived at the same moment from outside, and reports a timeout; the
        real clock can, because ``asyncio.timeout`` compares the task's cancellation counter.
        The known-limits note carries the row.

        Args:
            awaitable: The work to wait for. It is cancelled if the deadline passes first.
            seconds: How long to allow it, measured on this clock.

        Returns:
            Whatever the awaitable returned, when it finishes first.

        Raises:
            TimeoutError: If the deadline passes first.
            ValueError: If seconds is negative.
        """
        _reject_negative_seconds_without_leaking(awaitable, seconds)

        deadline = self._now + timedelta(seconds=seconds)

        inner_task = asyncio.ensure_future(awaitable)

        guard = _DeadlineGuard(inner_task)

        handle = self.call_at(deadline, guard.cancel_the_work)

        try:
            result = await inner_task
        except asyncio.CancelledError:
            if guard.deadline_passed:
                timeout_message = f"timed out after {seconds} seconds of virtual time"

                raise TimeoutError(timeout_message) from None

            raise
        finally:
            handle.cancel()

        return result

    async def advance(self, seconds: float) -> None:
        """Move virtual time forward, firing everything due inside the window in order.

        Timers fire in order of due time, and in registration order when two fall due at the same
        instant. ``now`` moves to each timer's due time as that timer fires, so a callback that
        raises leaves the clock standing at that instant, the exception leaves this call, and the
        rest of the window is not spent. Between firings the event loop runs until it has no ready
        callbacks left, so code woken at one instant can schedule more work and have it fire in
        this same window if it falls due inside it.

        Two advances cannot run at once. This clock's own lock serialises them, so a second caller
        waits rather than interleaving, and ``_claim_the_loop`` refuses a second *clock* draining
        the same loop. Both exist because two overlapping drains never finish at all.

        Args:
            seconds: How far to move time forward. Zero fires only what is already due.

        Raises:
            ValueError: If seconds is negative.
            RuntimeError: If another clock is already advancing on this event loop.
        """
        _check_seconds_not_negative(seconds)

        async with self._advance_lock:
            running_loop = asyncio.get_running_loop()

            loop_key = _claim_the_loop(running_loop)

            try:
                await self._advance_while_claimed(seconds)
            finally:
                _DRAINING_LOOPS.discard(loop_key)

    async def _advance_while_claimed(self, seconds: float) -> None:
        """Move time forward with this clock's lock held and this loop claimed for one drain.

        Args:
            seconds: How far to move time forward.
        """
        target_time = self._now + timedelta(seconds=seconds)

        while True:
            await _drain_event_loop()

            due_timer = self._next_due_timer(target_time)

            if due_timer is None:
                break

            self._fire_timer(due_timer)

        self._now = target_time

    async def run_until_idle(self) -> None:
        """Run everything already due and let the event loop settle, without moving time."""
        await self.advance(ZERO_SECONDS)

    def next_due_at(self) -> datetime | None:
        """Return when the earliest pending timer is due, or None when none is pending.

        A driver that advances in fixed steps pays a round per step of virtual time, so a worker
        sleeping three minutes costs a hundred and eighty of them. Advancing straight to the next
        timer costs one, and skips nothing: the timer that fires is the one that was next either
        way. It is read-only and moves no time.

        Returns:
            The earliest due instant, or None.
        """
        earliest: datetime | None = None

        for one_timer in self._timers.values():
            if earliest is None:
                earliest = one_timer.due_time

                continue

            if one_timer.due_time < earliest:
                earliest = one_timer.due_time

        return earliest

    def _next_due_timer(self, target_time: datetime) -> _FakeTimer | None:
        """Return the next timer to fire inside a window, or None when none is due.

        Args:
            target_time: The end of the window being advanced through.

        Returns:
            The timer with the earliest due time at or before the target, the earliest registered
            of any that tie, or None when nothing is due inside the window.
        """
        earliest_timer: _FakeTimer | None = None

        for candidate_timer in self._timers.values():
            if candidate_timer.due_time > target_time:
                continue

            if earliest_timer is None:
                earliest_timer = candidate_timer

                continue

            if candidate_timer.due_time < earliest_timer.due_time:
                earliest_timer = candidate_timer

        return earliest_timer

    def _fire_timer(self, timer: _FakeTimer) -> None:
        """Move the clock to a timer's due time and run it.

        The timer comes off the pending list before it runs, so a callback that looks at the clock
        sees its own instant and a callback that raises does not leave a fired timer behind.

        Args:
            timer: The timer whose time has come.
        """
        self._timers.pop(timer.sequence, None)

        if timer.due_time > self._now:
            self._now = timer.due_time

        timer.callback()
