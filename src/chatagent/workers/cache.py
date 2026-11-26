"""One fetch per tool, arguments and ``as_of`` bucket, shared by every request in the chat.

Two members asking about NVDA in one bucket cost one fetch, and so do fifty: the first caller
starts the work, every later caller joins it, and only a finished fetch is stored. A failure is
not stored, because a cached failure and an empty cache look identical to the next caller and only
one of them retries. Each caller waits on a shield, so one cancelled request cannot take another's.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from pydantic import BaseModel

from chatagent.domain.fields import canonical_json
from chatagent.ports.clock import Clock

__all__ = [
    "NEVER_CACHED",
    "CacheOutcome",
    "ToolCache",
    "ToolFetch",
    "bucket_index",
]

NEVER_CACHED = 0.0

ToolFetch = Callable[[], Awaitable[str]]
"""The work a cache miss has to do: one tool call, returning its rendered result."""


@dataclass(frozen=True)
class CacheOutcome:
    """One tool result and whether it was served without a fetch."""

    content: str

    cache_hit: bool


@dataclass(frozen=True)
class _CacheEntry:
    """One stored result and the instant it stops being usable."""

    content: str

    expires_at: datetime


def bucket_index(as_of: datetime, bucket_seconds: float) -> int:
    """Return which bucket an instant falls in, counted from the Unix epoch.

    Buckets of 86400 seconds line up with UTC calendar days exactly, because Unix time starts at
    midnight UTC and has no leap seconds, so one formula serves both the quote bucket and the day.

    Args:
        as_of: The instant to bucket, which the system guarantees is in UTC.
        bucket_seconds: The bucket's width.

    Returns:
        The bucket's index, which is the same for two instants in one bucket.

    Raises:
        ValueError: If the width is not positive.
    """
    if bucket_seconds <= 0.0:
        width_message = f"bucket_seconds must be positive, got {bucket_seconds}"

        raise ValueError(width_message)

    seconds_since_epoch = as_of.timestamp()

    index = int(seconds_since_epoch // bucket_seconds)

    return index


class ToolCache:
    """The chat's shared tool-result cache, with one fetch in flight per key at a time."""

    def __init__(self, clock: Clock) -> None:
        """Start empty, reading every expiry from the injected clock.

        Args:
            clock: The clock every TTL is measured on.
        """
        self._clock = clock

        self._entries: dict[str, _CacheEntry] = {}

        self._in_flight: dict[str, asyncio.Task[str]] = {}

    def entry_count(self) -> int:
        """Return how many results are stored, expired ones included until they are next read.

        Returns:
            The number of stored entries.
        """
        stored_count = len(self._entries)

        return stored_count

    def in_flight_count(self) -> int:
        """Return how many fetches are running right now.

        Returns:
            The number of keys with a fetch in flight.
        """
        running_count = len(self._in_flight)

        return running_count

    def cancel_in_flight(self) -> int:
        """Cancel every fetch still running, for a chat that is being torn down.

        A fetch deliberately outlives the caller that started it, so that one request's
        cancellation cannot take another request's wait down with it. That leaves the last fetch of
        a closing chat running with nobody to read it, which is what this call is for.

        Returns:
            How many fetches were asked to stop.
        """
        running = list(self._in_flight.values())

        for one_task in running:
            one_task.cancel()

        asked_count = len(running)

        return asked_count

    async def get_or_fetch(
        self,
        *,
        tool: str,
        args: BaseModel,
        as_of: datetime,
        ttl_seconds: float,
        bucket_seconds: float,
        fetch: ToolFetch,
    ) -> CacheOutcome:
        """Return a tool's result, fetching it only if no usable one is stored or already coming.

        Args:
            tool: The tool's name, which is part of the key.
            args: The tool's validated arguments, rendered canonically into the key.
            as_of: The instant the call reads as of, bucketed into the key.
            ttl_seconds: How long a result stays usable. ``NEVER_CACHED`` always fetches.
            bucket_seconds: The width of the ``as_of`` bucket.
            fetch: The work to do on a miss.

        Returns:
            The result, and whether it was served without a fetch.

        Raises:
            ValueError: If ttl_seconds is negative or bucket_seconds is not positive.
        """
        if ttl_seconds < NEVER_CACHED:
            ttl_message = f"ttl_seconds must not be negative, got {ttl_seconds}"

            raise ValueError(ttl_message)

        if ttl_seconds == NEVER_CACHED:
            uncached_content = await fetch()

            uncached_outcome = CacheOutcome(content=uncached_content, cache_hit=False)

            return uncached_outcome

        key = self._key_for(tool=tool, args=args, as_of=as_of, bucket_seconds=bucket_seconds)

        stored_content = self._fresh_content(key)

        if stored_content is not None:
            stored_outcome = CacheOutcome(content=stored_content, cache_hit=True)

            return stored_outcome

        pending = self._in_flight.get(key)

        if pending is not None:
            joined_content = await asyncio.shield(pending)

            joined_outcome = CacheOutcome(content=joined_content, cache_hit=True)

            return joined_outcome

        fetch_task = asyncio.ensure_future(fetch())

        self._in_flight[key] = fetch_task

        def store_when_done(finished: asyncio.Task[str]) -> None:
            self._finish_fetch(key, ttl_seconds, finished)

        fetch_task.add_done_callback(store_when_done)

        fetched_content = await asyncio.shield(fetch_task)

        fetched_outcome = CacheOutcome(content=fetched_content, cache_hit=False)

        return fetched_outcome

    def _key_for(
        self, *, tool: str, args: BaseModel, as_of: datetime, bucket_seconds: float
    ) -> str:
        """Return the key one call shares with every call that may reuse its result.

        Args:
            tool: The tool's name.
            args: The tool's validated arguments.
            as_of: The instant the call reads as of.
            bucket_seconds: The width of the ``as_of`` bucket.

        Returns:
            The key, built from the canonical rendering of the arguments so that two equal
            argument sets agree byte for byte however they were written.
        """
        index = bucket_index(as_of, bucket_seconds)

        rendered_args = canonical_json(args)

        key = f"{tool}|{index}|{rendered_args}"

        return key

    def _fresh_content(self, key: str) -> str | None:
        """Return a stored result that is still usable, dropping it when it is not.

        Args:
            key: The key to look under.

        Returns:
            The stored result, or None when nothing is stored or what was stored has expired. An
            entry whose expiry instant has arrived is expired, not fresh.
        """
        stored = self._entries.get(key)

        if stored is None:
            return None

        now = self._clock.now()

        if stored.expires_at <= now:
            del self._entries[key]

            return None

        return stored.content

    def _finish_fetch(self, key: str, ttl_seconds: float, finished: asyncio.Task[str]) -> None:
        """Take a finished fetch out of flight and store its result, but never its failure.

        Reading the exception here is also what keeps a failure nobody waited for from being
        reported as an un-retrieved task exception.

        Args:
            key: The key the fetch was started under.
            ttl_seconds: How long its result stays usable.
            finished: The task that has just completed.
        """
        self._in_flight.pop(key, None)

        if finished.cancelled():
            return

        failure = finished.exception()

        if failure is not None:
            return

        content = finished.result()

        stored_at = self._clock.now()

        expires_at = stored_at + timedelta(seconds=ttl_seconds)

        self._entries[key] = _CacheEntry(content=content, expires_at=expires_at)
