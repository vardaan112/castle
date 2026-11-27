"""The market contract: what `FakeMarket` and `MassiveMarket` must both promise.

Massive runs here **offline**, against real responses captured from the live API with the key
scrubbed, served through `httpx.MockTransport`. That is the point of the suite: the fake is what
every other test builds on, so the two have to answer the same shape of question the same way, or
the fake is teaching the rest of the suite something the real source does not do.

The suite is parametrized by `MARKET_FACTORIES`, the same idiom as `event_store_contract.py`:
module-level tests behind a factory fixture, because what differs between two markets is *data*,
not a method the suite has to call differently.
"""

import json
import pathlib
from collections.abc import AsyncGenerator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, date, datetime
from typing import Protocol, cast

import httpx
import pytest

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.market_fake import FakeMarket
from chatagent.adapters.market_massive import MassiveMarket
from chatagent.ports.market_data import MAX_WEIGHT, MarketData, UnknownTickerError

AS_OF = datetime(2026, 1, 5, tzinfo=UTC)

EARLIER = datetime(2025, 12, 10, tzinfo=UTC)

A_STOCK = "NVDA"

AN_ETF = "QQQ"

HISTORY_START = date(2025, 12, 1)

HISTORY_END = date(2026, 1, 5)

FIXTURE_DIRECTORY = pathlib.Path("tests/fixtures/massive")

FIXTURE_KEY = "fixture-key-not-a-real-one"


class MarketFactory(Protocol):
    """Opens one market under test."""

    def __call__(self) -> AbstractAsyncContextManager[MarketData]:
        """Return a context manager over a market that has read nothing yet."""
        ...


def load_fixture(name: str) -> dict[str, object]:
    """Return one captured response.

    Args:
        name: The fixture's file name without its extension.

    Returns:
        The saved status code and body.
    """
    raw = (FIXTURE_DIRECTORY / f"{name}.json").read_text(encoding="utf-8")

    loaded = cast(dict[str, object], json.loads(raw))

    return loaded


def answer_from_fixtures(request: httpx.Request) -> httpx.Response:
    """Serve one request from the captured responses, by which endpoint it names.

    A symbol no fixture was captured for answers with the captured **404**, rather than with
    another symbol's data. Without that the offline Massive would answer an invented ticker with
    NVDA's prices, which is the one thing the contract's last test is there to forbid.

    Args:
        request: The request the adapter made.

    Returns:
        The captured response.
    """
    path = request.url.path

    query = request.url.params

    names_a_symbol_we_captured = A_STOCK in path or AN_ETF in str(query.get("composite_ticker", ""))

    if not names_a_symbol_we_captured:
        saved = load_fixture("not_found")
    elif path.startswith("/v2/aggs"):
        saved = load_fixture("aggs_nvda_2025")
    elif path.startswith("/etf-global"):
        saved = load_fixture("etf_qqq_20251231")
    elif path.startswith("/v3/reference/tickers"):
        saved = load_fixture("ticker_overview_nvda")
    else:
        saved = load_fixture("not_found")

    status = cast(int, saved["status_code"])

    body = saved["body"]

    return httpx.Response(status, json=body)


@asynccontextmanager
async def open_fake_market() -> AsyncGenerator[MarketData]:
    """Open the fixture market.

    Yields:
        The market.
    """
    market: MarketData = FakeMarket()

    yield market


@asynccontextmanager
async def open_massive_market() -> AsyncGenerator[MarketData]:
    """Open the Massive adapter over captured responses, reaching no network.

    Yields:
        The market.
    """
    transport = httpx.MockTransport(answer_from_fixtures)

    client = httpx.AsyncClient(transport=transport)

    market = MassiveMarket(FIXTURE_KEY, FakeClock(AS_OF), client)

    yield market

    await market.aclose()


MARKET_FACTORIES = [
    pytest.param(open_fake_market, id="fake"),
    pytest.param(open_massive_market, id="massive"),
]


@pytest.fixture(params=MARKET_FACTORIES)
def market_factory(request: pytest.FixtureRequest) -> MarketFactory:
    """Return one market's factory.

    Args:
        request: The parametrized request carrying one factory.

    Returns:
        The factory.
    """
    factory = cast(MarketFactory, request.param)

    return factory


@pytest.mark.asyncio
async def test_a_quote_carries_a_positive_price_for_the_symbol_asked_for(
    market_factory: MarketFactory,
) -> None:
    """The least a quote can be: a real price, under the symbol the caller named."""
    async with market_factory() as market:
        quote = await market.get_quote(A_STOCK, AS_OF)

    assert quote.ticker == A_STOCK

    assert quote.price > 0.0


@pytest.mark.asyncio
async def test_a_quote_is_never_newer_than_as_of(market_factory: MarketFactory) -> None:
    """A quote dated after `as_of` is the whole failure this suite exists to prevent.

    An answer built from data the asker could not have seen is worse than no answer: it reads as
    a fact and cannot be checked against the question's own date.
    """
    async with market_factory() as market:
        quote = await market.get_quote(A_STOCK, EARLIER)

    assert quote.as_of <= EARLIER


@pytest.mark.asyncio
async def test_a_lower_cased_symbol_is_accepted(market_factory: MarketFactory) -> None:
    """Members type in lower case, so a market may not insist on upper."""
    async with market_factory() as market:
        quote = await market.get_quote(A_STOCK.lower(), AS_OF)

    assert quote.ticker == A_STOCK


@pytest.mark.asyncio
async def test_history_comes_back_oldest_first(market_factory: MarketFactory) -> None:
    """Order is part of the answer: a chart drawn from reversed bars is simply wrong."""
    async with market_factory() as market:
        bars = await market.get_price_history(A_STOCK, HISTORY_START, HISTORY_END, AS_OF)

    assert len(bars) > 1

    previous = bars[0].date

    for one_bar in bars[1:]:
        assert one_bar.date > previous

        previous = one_bar.date


@pytest.mark.asyncio
async def test_history_holds_no_bar_after_as_of(market_factory: MarketFactory) -> None:
    """The window is clamped to `as_of` rather than refused, which the port promises."""
    async with market_factory() as market:
        bars = await market.get_price_history(A_STOCK, HISTORY_START, HISTORY_END, EARLIER)

    assert len(bars) > 0

    for one_bar in bars:
        assert one_bar.date <= EARLIER.date()


@pytest.mark.asyncio
async def test_every_bar_is_internally_consistent(market_factory: MarketFactory) -> None:
    """A bar whose high is under its low describes no day that happened."""
    async with market_factory() as market:
        bars = await market.get_price_history(A_STOCK, HISTORY_START, HISTORY_END, AS_OF)

    for one_bar in bars:
        assert one_bar.high >= one_bar.low

        assert one_bar.high >= one_bar.open

        assert one_bar.high >= one_bar.close

        assert one_bar.low <= one_bar.open

        assert one_bar.low <= one_bar.close

        assert one_bar.volume >= 0


@pytest.mark.asyncio
async def test_fundamentals_carry_a_positive_market_capitalisation(
    market_factory: MarketFactory,
) -> None:
    """The one figure both sources can always answer with."""
    async with market_factory() as market:
        fundamentals = await market.get_fundamentals(A_STOCK, AS_OF)

    assert fundamentals.ticker == A_STOCK

    assert fundamentals.market_cap > 0.0


@pytest.mark.asyncio
async def test_holdings_are_weighted_heaviest_first(market_factory: MarketFactory) -> None:
    """A look-through reads the top of the list, so the order carries meaning."""
    async with market_factory() as market:
        holdings = await market.get_etf_holdings(AN_ETF, AS_OF)

    assert len(holdings) > 1

    previous = holdings[0].weight

    for one_holding in holdings[1:]:
        assert one_holding.weight <= previous

        previous = one_holding.weight


@pytest.mark.asyncio
async def test_every_holding_weight_is_a_fraction(market_factory: MarketFactory) -> None:
    """A weight above one is a percentage somebody forgot to divide."""
    async with market_factory() as market:
        holdings = await market.get_etf_holdings(AN_ETF, AS_OF)

    for one_holding in holdings:
        assert one_holding.weight > 0.0

        assert one_holding.weight <= MAX_WEIGHT


@pytest.mark.asyncio
async def test_an_unknown_symbol_is_refused_rather_than_answered(
    market_factory: MarketFactory,
) -> None:
    """A typo has to come back as a refusal.

    A market that answered an invented symbol with zeros would have the worker report those zeros
    as a fact, which is the one outcome worse than saying the ticker is unknown.
    """
    async with market_factory() as market:
        with pytest.raises(UnknownTickerError):
            await market.get_quote("ZZZZNOT", AS_OF)
