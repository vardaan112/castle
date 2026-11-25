"""The cache's three promises: one fetch per key, a TTL on the injected clock, no cached failure."""

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from chatagent.adapters.clock_fake import FakeClock
from chatagent.workers.cache import NEVER_CACHED, CacheOutcome, ToolCache
from chatagent.workers.tools import (
    DAY_BUCKET_SECONDS,
    DAY_TTL_SECONDS,
    QUOTE_BUCKET_SECONDS,
    QUOTE_TTL_SECONDS,
    PriceHistoryInput,
    QuoteInput,
)

START = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

CONCURRENT_CALLERS = 50

FETCHED_CONTENT = "the first result"

SECOND_CONTENT = "the second result"

ONE_TICK = timedelta(microseconds=1)


class CountingFetch:
    """A fetch that counts its calls and finishes only when the test lets it."""

    def __init__(self, content: str) -> None:
        """Start uncalled, un-released and set to return one piece of content."""
        self.content = content

        self.calls = 0

        self.released = asyncio.Event()

        self.failure: Exception | None = None

    async def run(self) -> str:
        """Count this call, wait for the test, then return the content or raise the failure."""
        self.calls = self.calls + 1

        await self.released.wait()

        if self.failure is not None:
            raise self.failure

        return self.content


class ImmediateFetch:
    """A fetch that counts its calls and returns at once."""

    def __init__(self, content: str) -> None:
        """Start uncalled and set to return one piece of content."""
        self.content = content

        self.calls = 0

    async def run(self) -> str:
        """Count this call and return the content without waiting."""
        self.calls = self.calls + 1

        return self.content


async def quote_through(
    cache: ToolCache, fetch: ImmediateFetch | CountingFetch, *, ticker: str, as_of: datetime
) -> CacheOutcome:
    """Read one quote through the cache under the quote tool's own TTL and bucket."""
    args = QuoteInput(ticker=ticker)

    outcome = await cache.get_or_fetch(
        tool="get_quote",
        args=args,
        as_of=as_of,
        ttl_seconds=QUOTE_TTL_SECONDS,
        bucket_seconds=QUOTE_BUCKET_SECONDS,
        fetch=fetch.run,
    )

    return outcome


def launch_identical_quotes(
    cache: ToolCache, fetch: CountingFetch, caller_count: int
) -> list[asyncio.Task[CacheOutcome]]:
    """Start many identical reads at once and return their tasks."""
    running: list[asyncio.Task[CacheOutcome]] = []

    index = 0

    while index < caller_count:
        one_call = quote_through(cache, fetch, ticker="NVDA", as_of=START)

        running.append(asyncio.ensure_future(one_call))

        index = index + 1

    return running


async def test_a_miss_fetches_once_and_the_next_call_is_served_from_the_entry() -> None:
    """The plain case: the second caller inside the TTL costs nothing."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    first = await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    second = await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    assert first == CacheOutcome(content=FETCHED_CONTENT, cache_hit=False)

    assert second == CacheOutcome(content=FETCHED_CONTENT, cache_hit=True)

    assert fetch.calls == 1

    assert cache.entry_count() == 1


async def test_an_entry_lasts_its_ttl_and_not_an_instant_longer() -> None:
    """The TTL is measured on the injected clock, and the boundary instant is already expired."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    await clock.advance(QUOTE_TTL_SECONDS - 1.0)

    inside = await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    await clock.advance(1.0)

    outside = await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    assert inside.cache_hit is True

    assert outside.cache_hit is False

    assert fetch.calls == 2


async def test_an_expired_entry_is_dropped_rather_than_left_to_grow() -> None:
    """Reading a stale entry evicts it, so one key cannot hold two entries."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    await clock.advance(QUOTE_TTL_SECONDS)

    await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    assert cache.entry_count() == 1

    assert fetch.calls == 2


async def test_two_instants_inside_one_minute_bucket_share_a_quote() -> None:
    """A quote buckets at a minute, so two questions a few seconds apart fetch once."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    later = await quote_through(cache, fetch, ticker="NVDA", as_of=START + timedelta(seconds=59))

    assert later.cache_hit is True

    assert fetch.calls == 1


async def test_crossing_a_minute_boundary_is_a_different_quote() -> None:
    """The bucket is what stops a price being reused for an instant it does not belong to."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    next_minute = await quote_through(
        cache, fetch, ticker="NVDA", as_of=START + timedelta(seconds=60)
    )

    assert next_minute.cache_hit is False

    assert fetch.calls == 2


async def history_through(
    cache: ToolCache, fetch: ImmediateFetch, *, as_of: datetime
) -> CacheOutcome:
    """Read one price history through the cache under the day TTL and the day bucket."""
    args = PriceHistoryInput(ticker="NVDA", start="2024-01-02", end="2024-06-14")

    outcome = await cache.get_or_fetch(
        tool="get_price_history",
        args=args,
        as_of=as_of,
        ttl_seconds=DAY_TTL_SECONDS,
        bucket_seconds=DAY_BUCKET_SECONDS,
        fetch=fetch.run,
    )

    return outcome


async def test_two_instants_inside_one_calendar_day_share_a_history() -> None:
    """Everything but a quote buckets at the calendar day, which is a UTC day here."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    day_start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)

    day_end = datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC)

    await history_through(cache, fetch, as_of=day_start)

    later = await history_through(cache, fetch, as_of=day_end)

    assert later.cache_hit is True

    assert fetch.calls == 1


async def test_the_next_calendar_day_is_a_different_history() -> None:
    """A day bucket has to end somewhere, and it ends at midnight UTC."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    await history_through(cache, fetch, as_of=datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC))

    next_day = await history_through(cache, fetch, as_of=datetime(2026, 1, 2, 0, 0, tzinfo=UTC))

    assert next_day.cache_hit is False

    assert fetch.calls == 2


async def test_two_tools_with_the_same_arguments_do_not_share_a_result() -> None:
    """The tool's name is part of the key, or a quote would answer a fundamentals call."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    args = QuoteInput(ticker="NVDA")

    first = await cache.get_or_fetch(
        tool="get_quote",
        args=args,
        as_of=START,
        ttl_seconds=QUOTE_TTL_SECONDS,
        bucket_seconds=QUOTE_BUCKET_SECONDS,
        fetch=fetch.run,
    )

    second = await cache.get_or_fetch(
        tool="get_fundamentals",
        args=args,
        as_of=START,
        ttl_seconds=QUOTE_TTL_SECONDS,
        bucket_seconds=QUOTE_BUCKET_SECONDS,
        fetch=fetch.run,
    )

    assert first.cache_hit is False

    assert second.cache_hit is False

    assert fetch.calls == 2


async def test_different_arguments_do_not_share_a_result() -> None:
    """AMD's price is not NVDA's, however close the two calls are."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    other = await quote_through(cache, fetch, ticker="AMD", as_of=START)

    assert other.cache_hit is False

    assert fetch.calls == 2


async def test_the_key_is_canonical_so_a_lower_case_symbol_hits_the_same_entry() -> None:
    """The key is built from the validated arguments, so normalisation reaches it."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    await quote_through(cache, fetch, ticker="NVDA", as_of=START)

    lower_case = await quote_through(cache, fetch, ticker="nvda", as_of=START)

    assert lower_case.cache_hit is True

    assert fetch.calls == 1


async def test_fifty_concurrent_identical_calls_make_exactly_one_fetch() -> None:
    """Single flight is the point: two members asking at once cost one call, and so do fifty."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = CountingFetch(FETCHED_CONTENT)

    running = launch_identical_quotes(cache, fetch, CONCURRENT_CALLERS)

    await clock.run_until_idle()

    assert fetch.calls == 1

    assert cache.in_flight_count() == 1

    fetch.released.set()

    outcomes = await asyncio.gather(*running)

    hit_count = 0

    for one_outcome in outcomes:
        assert one_outcome.content == FETCHED_CONTENT

        if one_outcome.cache_hit:
            hit_count = hit_count + 1

    assert fetch.calls == 1

    assert hit_count == CONCURRENT_CALLERS - 1

    assert cache.in_flight_count() == 0

    assert cache.entry_count() == 1


async def test_a_failed_fetch_reaches_every_waiter_and_the_next_call_tries_again() -> None:
    """A cached failure and an empty cache look identical to the next caller, and must not.

    So this asserts both halves: every one of the fifty sees the error, and the call after it
    both fetches again and succeeds. A failure remembered as an entry would fail the second half
    by raising; a failure remembered as a success would fail it by not fetching.
    """
    clock = FakeClock(START)

    cache = ToolCache(clock)

    failing = CountingFetch(FETCHED_CONTENT)

    failing.failure = RuntimeError("the source refused")

    running = launch_identical_quotes(cache, failing, CONCURRENT_CALLERS)

    await clock.run_until_idle()

    assert failing.calls == 1

    failing.released.set()

    results = await asyncio.gather(*running, return_exceptions=True)

    assert len(results) == CONCURRENT_CALLERS

    for one_result in results:
        assert isinstance(one_result, RuntimeError)

        assert str(one_result) == "the source refused"

    assert failing.calls == 1

    assert cache.entry_count() == 0

    assert cache.in_flight_count() == 0

    second_fetch = ImmediateFetch(SECOND_CONTENT)

    retried = await quote_through(cache, second_fetch, ticker="NVDA", as_of=START)

    assert retried.content == SECOND_CONTENT

    assert retried.cache_hit is False

    assert second_fetch.calls == 1


async def test_a_ttl_of_zero_never_caches_and_never_shares_a_fetch() -> None:
    """A portfolio can change at any moment, so every call reads it again."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    args = QuoteInput(ticker="NVDA")

    first = await cache.get_or_fetch(
        tool="get_portfolio",
        args=args,
        as_of=START,
        ttl_seconds=NEVER_CACHED,
        bucket_seconds=DAY_BUCKET_SECONDS,
        fetch=fetch.run,
    )

    second = await cache.get_or_fetch(
        tool="get_portfolio",
        args=args,
        as_of=START,
        ttl_seconds=NEVER_CACHED,
        bucket_seconds=DAY_BUCKET_SECONDS,
        fetch=fetch.run,
    )

    assert first.cache_hit is False

    assert second.cache_hit is False

    assert fetch.calls == 2

    assert cache.entry_count() == 0


async def test_a_negative_ttl_is_refused() -> None:
    """A negative TTL is a wiring mistake, and a silent always-miss would hide it."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    with pytest.raises(ValueError, match="must not be negative"):
        await cache.get_or_fetch(
            tool="get_quote",
            args=QuoteInput(ticker="NVDA"),
            as_of=START,
            ttl_seconds=-1.0,
            bucket_seconds=QUOTE_BUCKET_SECONDS,
            fetch=fetch.run,
        )

    assert fetch.calls == 0


async def test_a_bucket_width_of_zero_is_refused() -> None:
    """A zero-width bucket cannot be divided by, and a default would be a guess."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = ImmediateFetch(FETCHED_CONTENT)

    with pytest.raises(ValueError, match="must be positive"):
        await cache.get_or_fetch(
            tool="get_quote",
            args=QuoteInput(ticker="NVDA"),
            as_of=START,
            ttl_seconds=QUOTE_TTL_SECONDS,
            bucket_seconds=0.0,
            fetch=fetch.run,
        )


async def test_a_cancelled_caller_takes_neither_the_fetch_nor_another_caller_with_it() -> None:
    """The cache is shared between requests, so one cancelled request must not fail another."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = CountingFetch(FETCHED_CONTENT)

    leader = asyncio.ensure_future(quote_through(cache, fetch, ticker="NVDA", as_of=START))

    await clock.run_until_idle()

    waiter = asyncio.ensure_future(quote_through(cache, fetch, ticker="NVDA", as_of=START))

    await clock.run_until_idle()

    leader.cancel()

    await clock.run_until_idle()

    fetch.released.set()

    served = await waiter

    assert leader.cancelled() is True

    assert served.content == FETCHED_CONTENT

    assert served.cache_hit is True

    assert fetch.calls == 1

    assert cache.entry_count() == 1


async def test_a_fetch_whose_callers_all_left_still_finishes_and_fills_the_cache() -> None:
    """Letting the fetch finish is what makes one cancelled request cost nothing extra."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = CountingFetch(FETCHED_CONTENT)

    leader = asyncio.ensure_future(quote_through(cache, fetch, ticker="NVDA", as_of=START))

    await clock.run_until_idle()

    leader.cancel()

    await clock.run_until_idle()

    fetch.released.set()

    await clock.run_until_idle()

    assert cache.entry_count() == 1

    assert cache.in_flight_count() == 0

    second_fetch = ImmediateFetch(SECOND_CONTENT)

    served = await quote_through(cache, second_fetch, ticker="NVDA", as_of=START)

    assert served.content == FETCHED_CONTENT

    assert served.cache_hit is True

    assert second_fetch.calls == 0


async def test_cancelling_the_work_in_flight_stores_nothing_and_reaches_the_waiters() -> None:
    """A chat being torn down has to be able to stop fetches nobody is waiting for."""
    clock = FakeClock(START)

    cache = ToolCache(clock)

    fetch = CountingFetch(FETCHED_CONTENT)

    running = launch_identical_quotes(cache, fetch, 2)

    await clock.run_until_idle()

    asked_count = cache.cancel_in_flight()

    results = await asyncio.gather(*running, return_exceptions=True)

    assert asked_count == 1

    for one_result in results:
        assert isinstance(one_result, asyncio.CancelledError)

    assert cache.entry_count() == 0

    assert cache.in_flight_count() == 0
