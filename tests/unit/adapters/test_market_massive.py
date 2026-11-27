"""Tests for the Massive adapter's own behaviour: its errors, its retries, and its secrecy.

The shared contract in `tests/contracts/market_contract.py` covers what this and `FakeMarket`
must both promise. These cover what is Massive's alone: the status codes it maps, the backoff it
spends, and the rule that no key ever reaches a URL, a log or a fixture.
"""

import json
import os
import pathlib
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime

import httpx
import pytest

from chatagent.adapters.clock_real import RealClock
from chatagent.adapters.market_massive import (
    MASSIVE_RATE_LIMIT_STATUS,
    MassiveMarket,
)
from chatagent.ports.clock import TimerHandle
from chatagent.ports.market_data import (
    MarketAuthError,
    MarketDataError,
    UnknownTickerError,
    UnsupportedByPlanError,
)

AS_OF = datetime(2026, 1, 5, tzinfo=UTC)

A_KEY = "massive-key-under-test-123456"

FIXTURE_DIRECTORY = pathlib.Path("tests/fixtures/massive")

SECRET_MARKERS = ("authorization", "bearer ", "massive_api_key", "apikey=")


class RecordingClock:
    """A clock that records what it was asked to wait and returns at once.

    A `FakeClock` never advances by itself, so an adapter awaiting its `sleep` inside a retry loop
    hangs until `pytest-timeout` kills the run -- which is how the first version of these tests
    behaved. Recording the request and returning is both faster and a stronger assertion: the test
    reads the exact seconds rather than a difference between two readings.
    """

    def __init__(self) -> None:
        """Start a clock that has been asked to wait for nothing."""
        self.waits: list[float] = []

        self._now = AS_OF

    def now(self) -> datetime:
        """Return the held instant.

        Returns:
            The instant.
        """
        return self._now

    async def sleep(self, seconds: float) -> None:
        """Record one wait and return immediately.

        Args:
            seconds: What the caller asked to wait.
        """
        self.waits.append(seconds)

    def call_at(self, when: datetime, callback: Callable[[], None]) -> TimerHandle:
        """Refuse to schedule, because no test here needs a timer.

        Args:
            when: Ignored.
            callback: Ignored.

        Returns:
            Never returns.

        Raises:
            NotImplementedError: Always.
        """
        unused = "the Massive tests never schedule a timer"

        raise NotImplementedError(unused)

    async def wait_for[T](self, awaitable: Awaitable[T], seconds: float) -> T:
        """Await without a deadline, because no test here needs one.

        Args:
            awaitable: What to await.
            seconds: Ignored.

        Returns:
            Whatever the awaitable gave.
        """
        return await awaitable


def aggregates_body() -> dict[str, object]:
    """Return the captured daily aggregates.

    Returns:
        The response body.
    """
    raw = (FIXTURE_DIRECTORY / "aggs_nvda_2025.json").read_text(encoding="utf-8")

    loaded = json.loads(raw)

    body: dict[str, object] = loaded["body"]

    return body


def market_over(handler: object, clock: RecordingClock | None = None) -> MassiveMarket:
    """Return an adapter whose HTTP goes to one handler.

    Args:
        handler: What answers each request.
        clock: The clock a backoff spends, when a test wants to read it.

    Returns:
        The adapter.
    """
    held = clock

    if held is None:
        held = RecordingClock()

    transport = httpx.MockTransport(handler)  # pyright: ignore[reportArgumentType]

    client = httpx.AsyncClient(transport=transport)

    made = MassiveMarket(A_KEY, held, client)

    return made


def test_an_empty_key_is_refused_when_the_adapter_is_built() -> None:
    """A key missing from the environment should fail here, not inside the first call."""
    with pytest.raises(ValueError, match="needs an API key"):
        MassiveMarket("   ", RecordingClock())


@pytest.mark.asyncio
async def test_the_key_travels_in_a_header_and_never_in_the_url() -> None:
    """The one rule that cannot be relaxed: a key in a URL is a key in somebody's log.

    Massive accepts `?apiKey=`, which is exactly why this is asserted rather than assumed.
    """
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)

        return httpx.Response(200, json=aggregates_body())

    market = market_over(handler)

    await market.get_quote("NVDA", AS_OF)

    await market.aclose()

    assert len(seen) == 1

    sent = seen[0]

    assert sent.headers.get("Authorization") == f"Bearer {A_KEY}"

    assert A_KEY not in str(sent.url)

    assert "apiKey" not in str(sent.url)


@pytest.mark.asyncio
async def test_a_404_becomes_an_unknown_ticker() -> None:
    """A symbol the source does not hold is a question to rephrase, not a fault to retry."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"status": "NOT_FOUND", "message": "Ticker not found."})

    market = market_over(handler)

    with pytest.raises(UnknownTickerError):
        await market.get_fundamentals("NVDA", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
async def test_a_401_becomes_an_auth_error_and_is_not_retried() -> None:
    """No retry fixes a rejected key, so spending the budget on one is waste."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)

        return httpx.Response(401, json={"status": "ERROR"})

    market = market_over(handler)

    with pytest.raises(MarketAuthError):
        await market.get_fundamentals("NVDA", AS_OF)

    await market.aclose()

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_a_403_that_names_the_plan_becomes_an_unsupported_plan_error() -> None:
    """A reader must be able to tell "this plan may not" from "this key is wrong"."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"message": "You are not entitled to this data."})

    market = market_over(handler)

    with pytest.raises(UnsupportedByPlanError):
        await market.get_etf_holdings("QQQ", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
async def test_a_403_that_names_nothing_becomes_an_auth_error() -> None:
    """The other half, so the body is really being read rather than assumed."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"message": "Forbidden."})

    market = market_over(handler)

    with pytest.raises(MarketAuthError):
        await market.get_fundamentals("NVDA", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
async def test_a_rate_limit_waits_the_seconds_the_header_asked_for() -> None:
    """Massive documents no `Retry-After`, so the header is honoured when it does appear."""
    clock = RecordingClock()

    answers = [
        httpx.Response(MASSIVE_RATE_LIMIT_STATUS, headers={"Retry-After": "7"}),
        httpx.Response(200, json=aggregates_body()),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return answers.pop(0)

    market = market_over(handler, clock)

    quote = await market.get_quote("NVDA", AS_OF)

    await market.aclose()

    assert quote.price > 0.0

    assert clock.waits == [7.0]


@pytest.mark.asyncio
async def test_a_rate_limit_without_a_header_still_backs_off() -> None:
    """A throttle that says nothing must not become a tight retry loop."""
    clock = RecordingClock()

    answers = [
        httpx.Response(MASSIVE_RATE_LIMIT_STATUS),
        httpx.Response(200, json=aggregates_body()),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return answers.pop(0)

    market = market_over(handler, clock)

    await market.get_quote("NVDA", AS_OF)

    await market.aclose()

    assert len(clock.waits) == 1

    assert clock.waits[0] > 0.0


@pytest.mark.asyncio
async def test_a_throttle_that_never_lets_up_gives_up_and_says_so() -> None:
    """A source that keeps refusing has to end as a named failure, not a hang."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)

        return httpx.Response(MASSIVE_RATE_LIMIT_STATUS)

    market = market_over(handler)

    with pytest.raises(MarketDataError):
        await market.get_quote("NVDA", AS_OF)

    await market.aclose()

    assert len(calls) > 1


@pytest.mark.asyncio
async def test_a_server_error_is_retried_twice_and_then_reported() -> None:
    """Three attempts in all, which is what the brief asks for."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)

        return httpx.Response(503)

    market = market_over(handler)

    with pytest.raises(MarketDataError):
        await market.get_quote("NVDA", AS_OF)

    await market.aclose()

    assert len(calls) == 3


@pytest.mark.asyncio
async def test_a_server_error_that_clears_is_not_reported_at_all() -> None:
    """A transient blip should cost a wait, not an answer."""
    answers = [httpx.Response(500), httpx.Response(200, json=aggregates_body())]

    def handler(request: httpx.Request) -> httpx.Response:
        return answers.pop(0)

    market = market_over(handler)

    quote = await market.get_quote("NVDA", AS_OF)

    await market.aclose()

    assert quote.price > 0.0


@pytest.mark.asyncio
async def test_a_zeroed_bar_is_skipped_rather_than_refused() -> None:
    """Massive answers zeroed figures outside trading hours, which `Bar` rejects.

    Found live: the snapshot endpoint returns a `day` of zeros, and a bar built from one would be
    refused by the model. Skipping it keeps the real bars.
    """
    body = {
        "results": [
            {"t": 1764565200000, "o": 0, "h": 0, "l": 0, "c": 0, "v": 0},
            {"t": 1764651600000, "o": 10.0, "h": 11.0, "l": 9.0, "c": 10.5, "v": 100},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    market = market_over(handler)

    bars = await market.get_price_history("NVDA", date(2025, 12, 1), date(2026, 1, 5), AS_OF)

    await market.aclose()

    assert len(bars) == 1

    assert bars[0].close == 10.5


@pytest.mark.asyncio
async def test_a_share_class_symbol_the_domain_refuses_is_skipped() -> None:
    """Real constituent lists carry rows like `BF B`, which `normalised_ticker` refuses.

    Found live against SPY: the first such row raised out of the whole call, so one odd line cost
    the other five hundred holdings.
    """
    body = {
        "results": [
            {"constituent_ticker": "BF B", "weight": 0.01},
            {"constituent_ticker": "NVDA", "weight": 0.09},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    market = market_over(handler)

    holdings = await market.get_etf_holdings("SPY", AS_OF)

    await market.aclose()

    assert len(holdings) == 1

    assert holdings[0].ticker == "NVDA"


@pytest.mark.asyncio
async def test_holdings_walk_back_to_the_last_date_that_has_any() -> None:
    """The endpoint answers only for an exact date, and a weekend answers 200 with nothing."""
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        wanted = request.url.params.get("effective_date", "")

        asked.append(str(wanted))

        if len(asked) < 3:
            return httpx.Response(200, json={"results": []})

        found = {"results": [{"constituent_ticker": "NVDA", "weight": 0.09}]}

        return httpx.Response(200, json=found)

    market = market_over(handler)

    holdings = await market.get_etf_holdings("QQQ", AS_OF)

    await market.aclose()

    assert len(holdings) == 1

    assert len(asked) == 3

    assert asked[0] > asked[1]


@pytest.mark.asyncio
async def test_holdings_give_up_after_walking_back_a_bounded_number_of_days() -> None:
    """A symbol with no constituents at all must end as a refusal rather than an endless walk."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    market = market_over(handler)

    with pytest.raises(UnknownTickerError):
        await market.get_etf_holdings("QQQ", AS_OF)

    await market.aclose()


@pytest.mark.parametrize("fixture", sorted(FIXTURE_DIRECTORY.glob("*.json")))
def test_no_captured_fixture_carries_a_secret(fixture: pathlib.Path) -> None:
    """A fixture is committed, so a key inside one is a key in the repository forever."""
    raw = fixture.read_text(encoding="utf-8").lower()

    for one_marker in SECRET_MARKERS:
        assert one_marker not in raw, f"{fixture.name} holds {one_marker!r}"


def test_the_fixtures_are_really_there_to_be_checked() -> None:
    """A scrub test over no files passes while proving nothing."""
    found = sorted(FIXTURE_DIRECTORY.glob("*.json"))

    assert len(found) >= 5


@pytest.mark.asyncio
async def test_the_adapter_owns_and_closes_its_own_client_when_none_is_given() -> None:
    """A process that built its own pool has to be able to give it back."""
    market = MassiveMarket(A_KEY, RecordingClock())

    await market.aclose()


@pytest.mark.asyncio
async def test_no_bars_at_all_is_an_unknown_ticker_rather_than_a_zero_quote() -> None:
    """A symbol the aggregates hold nothing for must refuse, not invent a price."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    market = market_over(handler)

    with pytest.raises(UnknownTickerError):
        await market.get_quote("NVDA", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
async def test_a_body_with_no_results_array_reads_as_no_bars() -> None:
    """A shape change upstream should lose the bars, not raise something unrecognisable."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "OK"})

    market = market_over(handler)

    bars = await market.get_price_history("NVDA", date(2025, 12, 1), date(2026, 1, 5), AS_OF)

    await market.aclose()

    assert bars == ()


@pytest.mark.asyncio
async def test_a_window_entirely_after_as_of_is_empty_without_a_call() -> None:
    """Asking only for the future is answerable without troubling the source."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)

        return httpx.Response(200, json=aggregates_body())

    market = market_over(handler)

    bars = await market.get_price_history("NVDA", date(2026, 6, 1), date(2026, 7, 1), AS_OF)

    await market.aclose()

    assert bars == ()

    assert len(calls) == 0


@pytest.mark.asyncio
async def test_ticker_details_with_no_results_object_is_an_unknown_ticker() -> None:
    """The overview answering without a `results` object means the symbol is not there."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "OK"})

    market = market_over(handler)

    with pytest.raises(UnknownTickerError):
        await market.get_fundamentals("NVDA", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, -1.0, "big", None])
async def test_a_missing_or_unusable_market_cap_is_reported_not_guessed(value: object) -> None:
    """`Fundamentals.market_cap` must be positive, so an absent one is a refusal.

    Reporting zero would have the worker state a capitalisation of nothing as a fact.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": {"market_cap": value}})

    market = market_over(handler)

    with pytest.raises(MarketDataError):
        await market.get_fundamentals("NVDA", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
async def test_a_constituents_body_with_no_results_array_reads_as_none() -> None:
    """A shape change upstream should make the walk continue, not raise."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "OK"})

    market = market_over(handler)

    with pytest.raises(UnknownTickerError):
        await market.get_etf_holdings("QQQ", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        "not an object",
        {"weight": 0.1},
        {"constituent_ticker": "NVDA"},
        {"constituent_ticker": 7, "weight": 0.1},
        {"constituent_ticker": "NVDA", "weight": "heavy"},
        {"constituent_ticker": "NVDA", "weight": 0.0},
        {"constituent_ticker": "NVDA", "weight": -0.1},
    ],
)
async def test_an_unusable_constituent_row_is_skipped(row: object) -> None:
    """One malformed line must not cost the rest of the list."""
    body = {"results": [row, {"constituent_ticker": "AMD", "weight": 0.02}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    market = market_over(handler)

    holdings = await market.get_etf_holdings("QQQ", AS_OF)

    await market.aclose()

    assert len(holdings) == 1

    assert holdings[0].ticker == "AMD"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        "not an object",
        {"o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 10},
        {"t": "yesterday", "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 10},
        {"t": 1764565200000, "h": 2.0, "l": 0.5, "c": 1.5, "v": 10},
        {"t": 1764565200000, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5},
        {"t": 1764565200000, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": "lots"},
        {"t": 1764565200000, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": -5},
    ],
)
async def test_an_unusable_bar_row_is_skipped(row: object) -> None:
    """A row missing a field, or carrying the wrong kind, loses that day and no other."""
    good = {"t": 1764651600000, "o": 10.0, "h": 11.0, "l": 9.0, "c": 10.5, "v": 100}

    body = {"results": [row, good]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    market = market_over(handler)

    bars = await market.get_price_history("NVDA", date(2025, 12, 1), date(2026, 1, 5), AS_OF)

    await market.aclose()

    assert len(bars) == 1

    assert bars[0].close == 10.5


@pytest.mark.asyncio
async def test_a_bar_dated_after_the_window_is_dropped() -> None:
    """The source may answer wider than it was asked; `as_of` still decides."""
    far_future = {"t": 1893456000000, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 10}

    good = {"t": 1764651600000, "o": 10.0, "h": 11.0, "l": 9.0, "c": 10.5, "v": 100}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [good, far_future]})

    market = market_over(handler)

    bars = await market.get_price_history("NVDA", date(2025, 12, 1), date(2026, 1, 5), AS_OF)

    await market.aclose()

    assert len(bars) == 1


@pytest.mark.asyncio
async def test_an_unexpected_status_is_reported_rather_than_parsed() -> None:
    """A redirect or anything else unhandled must not be read as data."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, json={})

    market = market_over(handler)

    with pytest.raises(MarketDataError):
        await market.get_quote("NVDA", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
async def test_a_body_that_is_not_an_object_is_reported() -> None:
    """A list where an object belongs is a shape nothing downstream can read."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[1, 2, 3])

    market = market_over(handler)

    with pytest.raises(MarketDataError):
        await market.get_quote("NVDA", AS_OF)

    await market.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", ["soon", "-3", "0"])
async def test_an_unusable_retry_after_falls_back_to_the_backoff(asked: str) -> None:
    """A header that cannot be read, or asks for nothing, must not mean no wait at all."""
    clock = RecordingClock()

    answers = [
        httpx.Response(MASSIVE_RATE_LIMIT_STATUS, headers={"Retry-After": asked}),
        httpx.Response(200, json=aggregates_body()),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return answers.pop(0)

    market = market_over(handler, clock)

    await market.get_quote("NVDA", AS_OF)

    await market.aclose()

    assert clock.waits == [1.0]


@pytest.mark.asyncio
async def test_a_single_bar_quote_reports_no_change_rather_than_dividing_by_nothing() -> None:
    """One bar cannot describe a change, and zero is the honest answer."""
    only = {"t": 1764651600000, "o": 10.0, "h": 11.0, "l": 9.0, "c": 10.5, "v": 100}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [only]})

    market = market_over(handler)

    quote = await market.get_quote("NVDA", AS_OF)

    await market.aclose()

    assert quote.change_pct == 0.0


MASSIVE_KEY_VARIABLE = "MASSIVE_API_KEY"

LIVE_AS_OF = datetime(2026, 1, 5, tzinfo=UTC)


def live_key_or_skip() -> str:
    """Return the real key, or skip the test when there is none.

    Returns:
        The key.
    """
    found = os.environ.get(MASSIVE_KEY_VARIABLE, "")

    if found.strip() == "":
        pytest.skip(f"{MASSIVE_KEY_VARIABLE} is not set")

    return found


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_a_quote_comes_back_dated_no_later_than_as_of() -> None:
    """The invariant that matters most, against the real API.

    The offline tests prove the adapter honours `as_of` over captured bytes. This proves the live
    service answers in the shape those bytes were captured in, which is the only thing a fixture
    cannot tell us.
    """
    market = MassiveMarket(live_key_or_skip(), RealClock())

    quote = await market.get_quote("NVDA", LIVE_AS_OF)

    await market.aclose()

    assert quote.ticker == "NVDA"

    assert quote.price > 0.0

    assert quote.as_of <= LIVE_AS_OF


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_history_is_clamped_to_as_of() -> None:
    """A window reaching past `as_of` comes back clamped rather than refused."""
    market = MassiveMarket(live_key_or_skip(), RealClock())

    bars = await market.get_price_history("AAPL", date(2025, 12, 15), date(2026, 6, 1), LIVE_AS_OF)

    await market.aclose()

    assert len(bars) > 0

    for one_bar in bars:
        assert one_bar.date <= LIVE_AS_OF.date()


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_holdings_come_back_heaviest_first_and_sum_to_about_one() -> None:
    """A real ETF's constituents, which is what part 11.2's look-through reads."""
    market = MassiveMarket(live_key_or_skip(), RealClock())

    holdings = await market.get_etf_holdings("QQQ", LIVE_AS_OF)

    await market.aclose()

    assert len(holdings) > 50

    total = 0.0

    for one_holding in holdings:
        total = total + one_holding.weight

    assert total > 0.9

    assert total <= 1.01

    assert holdings[0].weight >= holdings[-1].weight


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_an_unknown_symbol_is_refused() -> None:
    """The 404 mapping, which Massive documents nowhere and this confirms by asking."""
    market = MassiveMarket(live_key_or_skip(), RealClock())

    with pytest.raises(UnknownTickerError):
        await market.get_quote("ZZZZNOT", LIVE_AS_OF)

    await market.aclose()


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_a_wrong_key_is_an_auth_error_rather_than_a_retry() -> None:
    """A rejected key must not be mistaken for a transient fault and retried."""
    live_key_or_skip()

    market = MassiveMarket("definitely-not-a-valid-key", RealClock())

    with pytest.raises(MarketAuthError):
        await market.get_quote("NVDA", LIVE_AS_OF)

    await market.aclose()
