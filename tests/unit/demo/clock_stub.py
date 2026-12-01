"""A clock that records what it was asked to wait for and never waits.

The player's one job is to inject each line after the gap its file names, so a test of it reads
the gaps rather than the wall clock. A stub that records them makes that exact, where sleeping
real milliseconds and measuring them would only make the test slow and occasionally wrong.
"""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from chatagent.ports.clock import TimerHandle

__all__ = ["UNUSED_HANDLE", "RecordingClock"]

FIXED_NOW = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)


class _DeadHandle:
    """A timer handle for a callback this clock never schedules."""

    def cancel(self) -> None:
        """Do nothing, because nothing was scheduled."""
        return None


UNUSED_HANDLE = _DeadHandle()


class RecordingClock:
    """Answers `now` with a fixed instant and remembers every sleep it was asked for."""

    def __init__(self) -> None:
        """Start with nothing slept."""
        self.slept: list[float] = []

    def now(self) -> datetime:
        """Return the fixed instant.

        Returns:
            The instant.
        """
        return FIXED_NOW

    async def sleep(self, seconds: float) -> None:
        """Record the wait and return at once.

        Args:
            seconds: How long the caller asked to wait.
        """
        self.slept.append(seconds)

    def call_at(self, when: datetime, callback: Callable[[], None]) -> TimerHandle:
        """Refuse to schedule, because nothing under test schedules anything.

        Args:
            when: Ignored.
            callback: Ignored.

        Returns:
            A handle that cancels nothing.
        """
        return UNUSED_HANDLE

    async def wait_for[T](self, awaitable: Awaitable[T], seconds: float) -> T:
        """Await the work with no deadline, because nothing under test times anything out.

        Args:
            awaitable: The work.
            seconds: Ignored.

        Returns:
            Whatever the work returned.
        """
        return await awaitable
