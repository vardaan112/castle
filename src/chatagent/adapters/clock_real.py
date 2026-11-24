"""The wall-clock adapter: the only place the running system reads real time.

``now`` is ``datetime.now(UTC)``, ``sleep`` is ``asyncio.sleep`` and ``wait_for`` is
``asyncio.timeout``, so a deadline measured on this clock is a deadline in real seconds.

``call_at`` is the one method with real work in it. The port takes a wall-clock instant, while
``loop.call_at`` takes a time on the loop's own monotonic timeline, so the instant has to be
converted: ``loop.time() + (when - datetime.now(UTC)).total_seconds()``. That conversion reads two
different clocks, and the gap between the two reads is noise, which is why callbacks registered for
the *same* instant cannot each be converted separately: measured here, six callbacks registered for
one instant and converted one by one fired out of registration order in 200 of 200 trials, and six
callbacks handed to ``loop.call_at`` with one identical deadline scrambled too, because
``asyncio.TimerHandle`` compares on time alone and the heap it sits in is not stable for ties. The
port promises that callbacks due at the same time run in the order they were registered, so every
callback registered for one instant shares one bucket and one loop timer, and the bucket runs its
callbacks in registration order.
"""

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from chatagent.domain.fields import validated_utc_datetime
from chatagent.ports.clock import TimerHandle

__all__ = ["RealClock"]

ZERO_SECONDS = 0.0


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
    """Return the same instant written at a zero offset, so both clocks accept the same arguments.

    An instant written in another zone is a perfectly good instant, and the fake clock normalises
    one, so this clock must too: an argument that works in the simulation and raises in production
    is exactly what one shared contract suite exists to prevent. A naive value names no instant, so
    it is handed back unchanged for the domain validator to refuse.

    Args:
        moment: The instant to normalise, aware or naive.

    Returns:
        The same instant at a zero offset, or the value unchanged when it is naive.
    """
    offset = moment.utcoffset()

    if offset is None:
        return moment

    utc_moment = moment.astimezone(UTC)

    return utc_moment


def _loop_deadline_for(when: datetime, running_loop: asyncio.AbstractEventLoop) -> float:
    """Convert a wall-clock instant into a time on the event loop's monotonic timeline.

    Args:
        when: The wall-clock instant a callback is due at.
        running_loop: The loop whose timeline the deadline is measured on.

    Returns:
        The deadline to hand to ``loop.call_at``. A deadline already past is not clamped, because
        the loop runs a callback whose deadline has passed at its next opportunity.
    """
    loop_time_now = running_loop.time()

    wall_time_now = datetime.now(UTC)

    delay = when - wall_time_now

    delay_seconds = delay.total_seconds()

    loop_deadline = loop_time_now + delay_seconds

    return loop_deadline


class _InstantBucket:
    """Every callback registered for one instant, and the single loop timer that will fire them."""

    def __init__(
        self,
        loop_timer: asyncio.TimerHandle,
        callbacks: dict[int, Callable[[], None]],
    ) -> None:
        """Hold the loop timer and the very dictionary that timer was handed.

        The dictionary is passed in rather than created here because the loop timer has to be given
        it before the bucket exists. Sharing the one object is what lets a callback cancel a sibling
        while the bucket is being fired.

        Args:
            loop_timer: The one ``loop.call_at`` handle standing in for every callback here.
            callbacks: This instant's callbacks, keyed by registration order.
        """
        self.callbacks = callbacks

        self.loop_timer = loop_timer


class _RealTimerHandle:
    """One callback sitting in the bucket of callbacks registered for a single instant."""

    def __init__(
        self,
        buckets: dict[datetime, _InstantBucket],
        bucket: _InstantBucket,
        when: datetime,
        sequence: int,
    ) -> None:
        """Remember where the callback sits, so cancelling can clear up after itself.

        Args:
            buckets: The clock's buckets, keyed by instant.
            bucket: The instant's own bucket, held directly rather than looked up.
            when: The instant this callback was registered for.
            sequence: This callback's key in that instant's bucket.
        """
        self._buckets = buckets

        self._bucket = bucket

        self._when = when

        self._sequence = sequence

    def cancel(self) -> None:
        """Take the callback out of its bucket, whether or not it has already run.

        The bucket is held directly, not looked up by instant, because a callback may cancel a
        sibling *while* that bucket is being fired, and by then it is no longer registered. The
        registry is only tidied when it still holds this very bucket.

        Cancelling the last callback of an instant also cancels that instant's loop timer and drops
        the bucket. Without that, a register-then-cancel pair left an empty bucket and a live loop
        timer behind for every call: measured at 5,000 of each after 5,000 pairs, which for a bot
        setting a deadline per request is a steady leak in memory and in the loop's timer heap.
        """
        self._bucket.callbacks.pop(self._sequence, None)

        if len(self._bucket.callbacks) > 0:
            return

        registered_bucket = self._buckets.get(self._when)

        if registered_bucket is not self._bucket:
            return

        self._bucket.loop_timer.cancel()

        self._buckets.pop(self._when, None)


class RealClock:
    """Time as the deployed system sees it: the wall clock and the running event loop."""

    def __init__(self) -> None:
        """Start with no callbacks scheduled."""
        self._buckets: dict[datetime, _InstantBucket] = {}

        self._next_sequence = 0

    def now(self) -> datetime:
        """Return the current wall-clock time as a timezone-aware datetime in UTC.

        Returns:
            The current instant, aware and in UTC.
        """
        current_time = datetime.now(UTC)

        return current_time

    async def sleep(self, seconds: float) -> None:
        """Wait for the given number of real seconds.

        Args:
            seconds: How long to wait. Zero yields to the event loop without waiting.

        Raises:
            ValueError: If seconds is negative.
        """
        _check_seconds_not_negative(seconds)

        await asyncio.sleep(seconds)

    def call_at(self, when: datetime, callback: Callable[[], None]) -> TimerHandle:
        """Arrange for a callback to run when the wall clock reaches the given time.

        A callback whose instant has already passed runs at the loop's next opportunity rather
        than being dropped. Callbacks registered for one instant share a single loop timer and run
        in the order they were registered.

        Args:
            when: The instant to run at, timezone-aware. Any offset is accepted and compared as an
                instant.
            callback: What to call. It takes nothing and returns nothing.

        Returns:
            A handle that can cancel the callback.

        Raises:
            ValueError: If when is naive. The instant is checked before the running loop is
                looked up, so a naive value is refused the same way whether or not a loop is
                running.
        """
        utc_when = _as_utc_instant(when)

        validated_when = validated_utc_datetime(utc_when)

        running_loop = asyncio.get_running_loop()

        bucket = self._buckets.get(validated_when)

        if bucket is None:
            loop_deadline = _loop_deadline_for(validated_when, running_loop)

            callbacks: dict[int, Callable[[], None]] = {}

            loop_timer = running_loop.call_at(
                loop_deadline, self._fire_bucket, validated_when, callbacks
            )

            bucket = _InstantBucket(loop_timer, callbacks)

            self._buckets[validated_when] = bucket

        sequence = self._next_sequence

        self._next_sequence = sequence + 1

        bucket.callbacks[sequence] = callback

        handle = _RealTimerHandle(self._buckets, bucket, validated_when, sequence)

        return handle

    async def wait_for[T](self, awaitable: Awaitable[T], seconds: float) -> T:
        """Await something, giving up after the given number of real seconds.

        Args:
            awaitable: The work to wait for. It is cancelled if the deadline passes first.
            seconds: How long to allow it.

        Returns:
            Whatever the awaitable returned, when it finishes first.

        Raises:
            TimeoutError: If the deadline passes first.
            ValueError: If seconds is negative.
        """
        _reject_negative_seconds_without_leaking(awaitable, seconds)

        async with asyncio.timeout(seconds):
            result = await awaitable

        return result

    def _fire_bucket(self, when: datetime, due_callbacks: dict[int, Callable[[], None]]) -> None:
        """Run every callback registered for one instant, in the order they were registered.

        The sequence numbers are taken first and each callback is popped as it is about to run, so a
        callback that cancels a sibling due at the same instant does not change a dictionary being
        iterated. Doing that raised ``RuntimeError`` out of this method, where the event loop
        swallowed it into its exception handler and every later callback in the bucket was lost.

        The callbacks are carried by the loop timer itself rather than looked up, so there is no
        missing-bucket case to defend against: the timer and the dictionary are created together.

        Args:
            when: The instant whose bucket has come due.
            due_callbacks: That instant's callbacks, handed over by the loop timer.
        """
        self._buckets.pop(when, None)

        due_sequences = list(due_callbacks.keys())

        for one_sequence in due_sequences:
            one_callback = due_callbacks.pop(one_sequence, None)

            if one_callback is None:
                continue

            one_callback()
