"""The fake market's two promises: the same bar every time, and never a bar from after as_of."""

import asyncio
import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.adapters.market_fake import (
    BAR_CLOSE_HOUR_UTC,
    FAKE_ETF_TICKERS,
    FAKE_PORTFOLIO_USER_IDS,
    FAKE_TICKERS,
    FIRST_TRADING_DAY,
    LAST_TRADING_DAY,
    FakeMarket,
    FakePortfolios,
)
from chatagent.domain.ids import make_user_id
from chatagent.ports.market_data import (
    Bar,
    MarketData,
    MarketDataError,
    NoDataAsOfError,
    PortfolioSource,
    UnknownTickerError,
    UnknownUserError,
)

EXPECTED_TICKERS = ("AAPL", "AMD", "INTC", "MSFT", "NVDA", "QQQ", "SPY", "TSM")

EXPECTED_ETFS = ("QQQ", "SPY")

AFTER_EVERYTHING = datetime(2027, 1, 1, tzinfo=UTC)

BEFORE_EVERYTHING = datetime(2015, 1, 1, tzinfo=UTC)

FIRST_CLOSE = datetime(2016, 1, 1, BAR_CLOSE_HOUR_UTC, 0, tzinfo=UTC)

A_FRIDAY = date(2024, 6, 14)

A_THURSDAY = date(2024, 6, 13)

A_FRIDAY_CLOSE = datetime(2024, 6, 14, BAR_CLOSE_HOUR_UTC, 0, tzinfo=UTC)

A_SATURDAY_EVENING = datetime(2024, 6, 15, 23, 0, tzinfo=UTC)

A_WINDOW_START = date(2024, 6, 3)

ONE_TICK = timedelta(microseconds=1)

ONE_DAY = timedelta(days=1)

PROPERTY_WINDOW_START = date(2024, 5, 1)

PROPERTY_FIRST_AS_OF = datetime(2024, 6, 1)

PROPERTY_LAST_AS_OF = datetime(2024, 6, 30)

MAX_ETF_WEIGHT_TOTAL = 1.0

UNKNOWN_TICKER = "ZZZZ"

EXPECTED_FULL_BAR_COUNT = 2870


def bar_close_instant(bar_date: date) -> datetime:
    """Return the instant one day's bar is finished, computed here rather than imported."""
    close_instant = datetime(
        year=bar_date.year,
        month=bar_date.month,
        day=bar_date.day,
        hour=BAR_CLOSE_HOUR_UTC,
        tzinfo=UTC,
    )

    return close_instant


def test_the_fake_satisfies_both_ports() -> None:
    """The two fakes are what every later part injects, so they must be the ports themselves."""
    assert isinstance(FakeMarket(), MarketData)

    assert isinstance(FakePortfolios(), PortfolioSource)


def test_the_fixture_covers_the_eight_named_symbols() -> None:
    """The spec names eight symbols and a demo that is missing one is a demo that cannot run."""
    assert FAKE_TICKERS == EXPECTED_TICKERS

    assert FAKE_ETF_TICKERS == EXPECTED_ETFS


async def test_two_instances_return_the_same_bars() -> None:
    """Determinism across instances is what lets a replay be free: no instance holds a series.

    This one cannot fail while ``FakeMarket`` carries no instance state, and it is kept as the
    statement of that: the test that can fail is the cross-process one below.
    """
    first_market = FakeMarket()

    second_market = FakeMarket()

    from_first = await first_market.get_price_history(
        "NVDA", A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE
    )

    from_second = await second_market.get_price_history(
        "NVDA", A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE
    )

    assert from_first == from_second


PRICE_PROBE_SOURCE = """
import asyncio
import json
import sys
from datetime import UTC, date, datetime

from chatagent.adapters.market_fake import BAR_CLOSE_HOUR_UTC, FakeMarket


async def main():
    market = FakeMarket()

    bars = await market.get_price_history(
        "NVDA",
        date(2024, 6, 3),
        date(2024, 6, 14),
        datetime(2024, 6, 14, BAR_CLOSE_HOUR_UTC, 0, tzinfo=UTC),
    )

    closes = []

    for one_bar in bars:
        closes.append(one_bar.close)

    sys.stdout.write(json.dumps(closes))


asyncio.run(main())
"""


def test_the_same_bars_come_back_from_a_fresh_process_under_another_hash_seed() -> None:
    """A price must not depend on anything that varies between interpreters.

    Two earlier parts recorded that their determinism claims were same-process only and named this
    as the fix. A builtin ``hash`` anywhere under the price derivation would pass every in-process
    test and fail here, because ``PYTHONHASHSEED`` changes it between runs.
    """
    market = FakeMarket()

    bars = asyncio.run(market.get_price_history("NVDA", A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE))

    closes_here: list[float] = []

    for one_bar in bars:
        closes_here.append(one_bar.close)

    probe_environment = dict(os.environ)

    probe_environment["PYTHONHASHSEED"] = "12345"

    completed = subprocess.run(
        [sys.executable, "-c", PRICE_PROBE_SOURCE],
        capture_output=True,
        text=True,
        env=probe_environment,
        check=True,
    )

    closes_there = json.loads(completed.stdout)

    assert closes_there == closes_here

    assert len(closes_here) > 0


async def test_the_same_call_twice_returns_the_same_bars() -> None:
    """Nothing about a reading may depend on how many readings came before it."""
    market = FakeMarket()

    first_call = await market.get_price_history("NVDA", A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE)

    second_call = await market.get_price_history("nvda", A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE)

    assert first_call == second_call


async def test_a_bar_is_visible_exactly_at_its_own_close_and_not_a_tick_before() -> None:
    """This is the boundary the whole as_of rule turns on, so it is tested on the boundary."""
    market = FakeMarket()

    at_close = await market.get_price_history(
        "NVDA", A_WINDOW_START, LAST_TRADING_DAY, A_FRIDAY_CLOSE
    )

    just_before = await market.get_price_history(
        "NVDA", A_WINDOW_START, LAST_TRADING_DAY, A_FRIDAY_CLOSE - ONE_TICK
    )

    assert at_close[-1].date == A_FRIDAY

    assert just_before[-1].date == A_THURSDAY


async def test_an_as_of_on_a_weekend_sees_the_friday_and_nothing_after_it() -> None:
    """A question asked on Saturday is answered with Friday's close, not Monday's."""
    market = FakeMarket()

    bars = await market.get_price_history(
        "NVDA", A_WINDOW_START, LAST_TRADING_DAY, A_SATURDAY_EVENING
    )

    quote = await market.get_quote("NVDA", A_SATURDAY_EVENING)

    assert bars[-1].date == A_FRIDAY

    assert quote.price == bars[-1].close


async def test_a_window_that_ends_in_the_future_is_clamped_rather_than_refused() -> None:
    """A worker asking for "up to today" must not be handed tomorrow, nor an error."""
    market = FakeMarket()

    bars = await market.get_price_history("NVDA", A_WINDOW_START, LAST_TRADING_DAY, A_FRIDAY_CLOSE)

    assert bars[-1].date == A_FRIDAY

    assert bars[-1].date < LAST_TRADING_DAY


async def test_a_window_wholly_after_as_of_comes_back_empty() -> None:
    """An empty window is the honest answer, and an invented bar is the failure to avoid."""
    market = FakeMarket()

    bars = await market.get_price_history(
        "NVDA", date(2025, 1, 1), date(2025, 2, 1), A_FRIDAY_CLOSE
    )

    assert bars == ()


async def test_an_as_of_before_any_bar_closed_yields_no_history_and_refuses_a_quote() -> None:
    """Before the fixture starts there is nothing to read, and nothing is the answer."""
    market = FakeMarket()

    bars = await market.get_price_history(
        "NVDA", FIRST_TRADING_DAY, LAST_TRADING_DAY, BEFORE_EVERYTHING
    )

    assert bars == ()

    with pytest.raises(NoDataAsOfError, match="nothing to read"):
        await market.get_quote("NVDA", BEFORE_EVERYTHING)

    with pytest.raises(NoDataAsOfError, match="nothing to read"):
        await market.get_fundamentals("NVDA", BEFORE_EVERYTHING)

    with pytest.raises(NoDataAsOfError, match="nothing to read"):
        await market.get_etf_holdings("QQQ", BEFORE_EVERYTHING)


async def test_an_as_of_before_coverage_refuses_with_the_port_s_own_error() -> None:
    """A caller catching the port's base must catch this, or a date reads as a broken adapter.

    `tools.py` turns any exception into an error outcome naming its type, so a bare `ValueError`
    there was indistinguishable from a fault in the adapter rather than a limit of the source.
    """
    market = FakeMarket()

    with pytest.raises(MarketDataError):
        await market.get_quote("NVDA", BEFORE_EVERYTHING)

    with pytest.raises(NoDataAsOfError) as refusal:
        await market.get_quote("NVDA", BEFORE_EVERYTHING)

    assert not isinstance(refusal.value, UnknownTickerError)


@given(
    as_of=st.datetimes(
        min_value=PROPERTY_FIRST_AS_OF, max_value=PROPERTY_LAST_AS_OF, timezones=st.just(UTC)
    )
)
async def test_no_bar_a_window_returns_had_closed_after_as_of(as_of: datetime) -> None:
    """The rule with teeth, as a property: whatever the instant, no bar from after it appears."""
    market = FakeMarket()

    bars = await market.get_price_history("NVDA", PROPERTY_WINDOW_START, LAST_TRADING_DAY, as_of)

    for one_bar in bars:
        assert bar_close_instant(one_bar.date) <= as_of


async def test_a_backwards_window_is_refused() -> None:
    """A window that runs backwards is a caller mistake, not an empty answer."""
    market = FakeMarket()

    with pytest.raises(ValueError, match="must not be after end"):
        await market.get_price_history("NVDA", A_FRIDAY, A_WINDOW_START, A_FRIDAY_CLOSE)


async def test_a_window_starting_before_the_fixture_starts_at_the_first_bar() -> None:
    """Asking for more history than exists gets the history that exists."""
    market = FakeMarket()

    bars = await market.get_price_history(
        "NVDA", date(2010, 1, 1), date(2016, 1, 8), AFTER_EVERYTHING
    )

    assert bars[0].date == FIRST_TRADING_DAY


async def test_the_whole_fixture_range_is_weekdays_only_and_every_bar_is_ordered() -> None:
    """One pass over the whole series, because an invariant that holds in June is not a promise."""
    market = FakeMarket()

    bars = await market.get_price_history(
        "NVDA", FIRST_TRADING_DAY, LAST_TRADING_DAY, AFTER_EVERYTHING
    )

    assert len(bars) == EXPECTED_FULL_BAR_COUNT

    assert bars[0].date == FIRST_TRADING_DAY

    assert bars[-1].date == LAST_TRADING_DAY

    previous_date = None

    for one_bar in bars:
        assert one_bar.date.weekday() < 5

        assert one_bar.low <= min(one_bar.open, one_bar.close)

        assert one_bar.high >= max(one_bar.open, one_bar.close)

        assert one_bar.low > 0.0

        assert one_bar.volume >= 0

        if previous_date is not None:
            assert one_bar.date > previous_date

        previous_date = one_bar.date


@pytest.mark.parametrize("ticker", EXPECTED_TICKERS)
async def test_every_named_symbol_has_a_quote_a_history_and_fundamentals(ticker: str) -> None:
    """Eight symbols means eight symbols: a missing one would only show on the demo's day."""
    market = FakeMarket()

    quote = await market.get_quote(ticker, A_FRIDAY_CLOSE)

    bars = await market.get_price_history(ticker, A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE)

    fundamentals = await market.get_fundamentals(ticker, A_FRIDAY_CLOSE)

    assert quote.ticker == ticker

    assert quote.price == bars[-1].close

    assert fundamentals.market_cap > 0.0


async def test_a_quotes_change_is_the_move_from_the_previous_trading_days_close() -> None:
    """The change has to agree with the bars the same source hands out, to the cent."""
    market = FakeMarket()

    quote = await market.get_quote("NVDA", A_FRIDAY_CLOSE)

    bars = await market.get_price_history("NVDA", A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE)

    previous_close = bars[-2].close

    expected_pct = round((quote.price - previous_close) / previous_close * 100.0, 2)

    assert bars[-2].date == A_THURSDAY

    assert quote.change_pct == expected_pct


async def test_the_first_trading_day_reports_no_change_rather_than_inventing_one() -> None:
    """There is no day before the first day, so the honest change is zero."""
    market = FakeMarket()

    quote = await market.get_quote("NVDA", FIRST_CLOSE)

    assert quote.as_of == FIRST_CLOSE

    assert quote.change_pct == 0.0


async def read_one_symbol(market: FakeMarket, call_name: str, ticker: str) -> object:
    """Make one of the four readings by name, so a refusal test can cover all four."""
    if call_name == "get_quote":
        quote = await market.get_quote(ticker, A_FRIDAY_CLOSE)

        return quote

    if call_name == "get_price_history":
        bars = await market.get_price_history(ticker, A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE)

        return bars

    if call_name == "get_fundamentals":
        fundamentals = await market.get_fundamentals(ticker, A_FRIDAY_CLOSE)

        return fundamentals

    holdings = await market.get_etf_holdings(ticker, A_FRIDAY_CLOSE)

    return holdings


@pytest.mark.parametrize(
    "call_name", ["get_quote", "get_price_history", "get_fundamentals", "get_etf_holdings"]
)
async def test_an_unknown_symbol_is_refused_by_every_reading(call_name: str) -> None:
    """A typo'd symbol must raise rather than return a plausible series for something else."""
    market = FakeMarket()

    with pytest.raises(UnknownTickerError, match=UNKNOWN_TICKER):
        await read_one_symbol(market, call_name, UNKNOWN_TICKER)


async def test_a_symbol_that_is_not_a_symbol_at_all_is_refused_before_the_lookup() -> None:
    """The port's own spelling rule runs first, so a nonsense symbol is a ValueError."""
    market = FakeMarket()

    with pytest.raises(ValueError, match="must not be empty"):
        await market.get_quote("", A_FRIDAY_CLOSE)


async def test_a_stock_is_not_a_fund() -> None:
    """Looking through AAPL is a question with no answer, not an empty one."""
    market = FakeMarket()

    with pytest.raises(UnknownTickerError, match="no fund called AAPL"):
        await market.get_etf_holdings("AAPL", A_FRIDAY_CLOSE)


@pytest.mark.parametrize("etf", EXPECTED_ETFS)
async def test_both_funds_hold_nvda_with_descending_partial_weights(etf: str) -> None:
    """The look-through exists so a fund holder's NVDA exposure can be answered."""
    market = FakeMarket()

    holdings = await market.get_etf_holdings(etf, A_FRIDAY_CLOSE)

    held_tickers: list[str] = []

    weight_total = 0.0

    previous_weight = MAX_ETF_WEIGHT_TOTAL

    for one_holding in holdings:
        held_tickers.append(one_holding.ticker)

        weight_total = weight_total + one_holding.weight

        assert one_holding.weight <= previous_weight

        previous_weight = one_holding.weight

    assert "NVDA" in held_tickers

    assert weight_total < MAX_ETF_WEIGHT_TOTAL


async def test_fundamentals_follow_the_visible_close_rather_than_a_fixed_number() -> None:
    """Market cap is priced, so two instants with different closes must differ here too."""
    market = FakeMarket()

    at_friday = await market.get_fundamentals("NVDA", A_FRIDAY_CLOSE)

    at_thursday = await market.get_fundamentals("NVDA", A_FRIDAY_CLOSE - ONE_TICK)

    bars = await market.get_price_history("NVDA", A_WINDOW_START, A_FRIDAY, A_FRIDAY_CLOSE)

    assert at_friday.market_cap != at_thursday.market_cap

    assert at_friday.pe_ratio == round(bars[-1].close / 1.9, 2)

    assert at_friday.as_of == A_FRIDAY_CLOSE


async def test_a_company_with_no_earnings_has_no_ratio_and_a_fund_has_neither() -> None:
    """Both None branches are real cases, not placeholders, so both are pinned."""
    market = FakeMarket()

    loss_making = await market.get_fundamentals("INTC", A_FRIDAY_CLOSE)

    fund = await market.get_fundamentals("QQQ", A_FRIDAY_CLOSE)

    assert loss_making.pe_ratio is None

    assert loss_making.revenue_ttm is not None

    assert fund.pe_ratio is None

    assert fund.revenue_ttm is None


def test_the_three_demo_members_are_the_ones_the_spec_names() -> None:
    """A user switcher with two names in it is a demo that cannot show per-requester order."""
    assert FAKE_PORTFOLIO_USER_IDS == ("alice", "bob", "carol")


@pytest.mark.parametrize("user_name", ["alice", "bob", "carol"])
async def test_every_demo_member_holds_something(user_name: str) -> None:
    """A portfolio question has to have an answer offline, for all three members."""
    portfolios = FakePortfolios()

    positions = await portfolios.get_portfolio(make_user_id(user_name))

    assert len(positions) > 0

    for one_position in positions:
        assert one_position.shares > 0.0


async def test_an_unknown_member_is_refused_rather_than_given_an_empty_portfolio() -> None:
    """An empty tuple for a typo'd id would read as "you hold nothing" and be believed."""
    portfolios = FakePortfolios()

    with pytest.raises(UnknownUserError, match="dave"):
        await portfolios.get_portfolio(make_user_id("dave"))


async def test_alice_holds_nvda_so_the_look_through_question_has_an_answer() -> None:
    """The demo's headline question needs one member who holds both NVDA and a fund."""
    portfolios = FakePortfolios()

    positions = await portfolios.get_portfolio(make_user_id("alice"))

    held: list[str] = []

    for one_position in positions:
        held.append(one_position.ticker)

    assert "NVDA" in held

    assert "QQQ" in held


async def test_a_single_day_window_returns_that_days_bar_alone() -> None:
    """The narrowest window there is, because an off-by-one here would be invisible."""
    market = FakeMarket()

    bars = await market.get_price_history("NVDA", A_FRIDAY, A_FRIDAY, A_FRIDAY_CLOSE)

    assert len(bars) == 1

    assert bars[0].date == A_FRIDAY

    assert isinstance(bars[0], Bar)


async def test_a_weekend_only_window_returns_nothing() -> None:
    """Saturday and Sunday are not trading days, so a weekend window holds no bars."""
    market = FakeMarket()

    saturday = A_FRIDAY + ONE_DAY

    sunday = saturday + ONE_DAY

    bars = await market.get_price_history("NVDA", saturday, sunday, AFTER_EVERYTHING)

    assert bars == ()


async def test_a_mondays_change_is_measured_from_the_friday_before_it() -> None:
    """Stepping back one day from a Monday lands on a Sunday, which has no close to compare to."""
    market = FakeMarket()

    monday_close = datetime(2024, 6, 10, BAR_CLOSE_HOUR_UTC, 0, tzinfo=UTC)

    quote = await market.get_quote("NVDA", monday_close)

    bars = await market.get_price_history("NVDA", date(2024, 6, 7), date(2024, 6, 10), monday_close)

    friday_close = bars[0].close

    expected_pct = round((quote.price - friday_close) / friday_close * 100.0, 2)

    assert bars[0].date == date(2024, 6, 7)

    assert bars[-1].date == date(2024, 6, 10)

    assert quote.change_pct == expected_pct
