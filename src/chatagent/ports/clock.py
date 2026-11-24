"""The clock every part of the system reads time from, and the fake that drives the simulation.

Nothing outside an adapter calls ``datetime.now`` or ``asyncio.sleep``. Time arrives through this
protocol instead, so a test can hold it still, move it forward by an exact amount, and get the same
answer every run. That is what makes the simulation in spec section 11 reproducible from a seed:
the only thing that advances time is a test asking it to.

``wait_for`` is here rather than left to ``asyncio.timeout`` because a deadline has to be measured
on the same clock as everything else. A timeout measured on the wall clock inside a simulation that
runs in virtual time either never fires or fires immediately, and both make a worker's budget
untestable.
"""

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Protocol, runtime_checkable

__all__ = ["Clock", "TimerHandle"]


@runtime_checkable
class TimerHandle(Protocol):
    """A callback already scheduled on a clock, which can still be called off."""

    def cancel(self) -> None:
        """Stop the callback from being called, whether or not its time has come.

        Cancelling a handle whose callback has already run, or that has already been cancelled,
        does nothing and is not an error.
        """
        ...


@runtime_checkable
class Clock(Protocol):
    """Every reading and every wait the system does, so that time is an injected dependency."""

    def now(self) -> datetime:
        """Return the current time as a timezone-aware datetime in UTC.

        Returns:
            The current instant. Never naive, and never in another zone.
        """
        ...

    async def sleep(self, seconds: float) -> None:
        """Wait for the given number of seconds on this clock.

        Args:
            seconds: How long to wait. Zero yields to the event loop without advancing time.

        Raises:
            ValueError: If seconds is negative.
        """
        ...

    def call_at(self, when: datetime, callback: Callable[[], None]) -> TimerHandle:
        """Arrange for a callback to run when this clock reaches the given time.

        A callback whose time has already passed runs at the next opportunity rather than being
        dropped. Two callbacks due at the same time run in the order they were registered.

        Args:
            when: The instant to run at, timezone-aware.
            callback: What to call. It takes nothing and returns nothing.

        Returns:
            A handle that can cancel the callback.
        """
        ...

    async def wait_for[T](self, awaitable: Awaitable[T], seconds: float) -> T:
        """Await something, giving up after the given number of seconds on this clock.

        The deadline is measured on this clock, so a fake clock's timeout fires when a test moves
        time past it and not before. On timeout the awaitable is cancelled rather than left running.

        Args:
            awaitable: The work to wait for.
            seconds: How long to allow it.

        Returns:
            Whatever the awaitable returned, when it finishes first.

        Raises:
            TimeoutError: If the deadline passes first.
            ValueError: If seconds is negative.
        """
        ...
