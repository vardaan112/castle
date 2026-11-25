"""The market port's own rules: how a symbol is normalised and what a bar may not be."""

from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from chatagent.ports.market_data import (
    MAX_TICKER_LENGTH,
    Bar,
    Fundamentals,
    Holding,
    MarketDataError,
    Position,
    Quote,
    UnknownTickerError,
    UnknownUserError,
    normalised_ticker,
)

AS_OF = datetime(2024, 6, 14, 21, 0, tzinfo=UTC)

A_DATE = date(2024, 6, 14)

NORMALISING_CASES = [
    ("nvda", "NVDA"),
    ("  nvda  ", "NVDA"),
    ("BRK.B", "BRK.B"),
    ("brk-b", "BRK-B"),
]

REJECTED_TICKERS = [
    ("", "must not be empty"),
    ("   ", "must not be empty"),
    ("A" * (MAX_TICKER_LENGTH + 1), "at most 8 characters"),
    ("NV1", "holds a character no ticker uses"),
    ("NV DA", "holds a character no ticker uses"),
]


@pytest.mark.parametrize(("raw", "expected"), NORMALISING_CASES)
def test_a_symbol_is_stripped_and_upper_cased(raw: str, expected: str) -> None:
    """One ticker must be one cache key however a question spelled it."""
    normalised = normalised_ticker(raw)

    assert normalised == expected


@pytest.mark.parametrize(("raw", "expected_message"), REJECTED_TICKERS)
def test_a_symbol_that_is_not_a_symbol_is_refused(raw: str, expected_message: str) -> None:
    """An empty, over-long or oddly spelled symbol is refused rather than passed on."""
    with pytest.raises(ValueError, match=expected_message):
        normalised_ticker(raw)


def test_a_quote_normalises_its_symbol_through_the_field() -> None:
    """The field alias, not the caller, is what upper-cases a symbol."""
    quote = Quote(ticker="nvda", price=529.2, change_pct=0.43, as_of=AS_OF)

    assert quote.ticker == "NVDA"

    assert quote.as_of == AS_OF


def test_a_quote_refuses_a_price_of_zero() -> None:
    """A traded price is above zero, and a zero is a source that returned nothing."""
    with pytest.raises(ValidationError):
        Quote(ticker="NVDA", price=0.0, change_pct=0.0, as_of=AS_OF)


def test_a_bar_accepts_a_day_that_never_moved() -> None:
    """A day whose four prices are equal is legal: the ordering is not strict."""
    bar = Bar(date=A_DATE, open=10.0, high=10.0, low=10.0, close=10.0, volume=0)

    assert bar.date == A_DATE

    assert bar.volume == 0


def test_a_bar_refuses_a_low_above_the_days_lowest_price() -> None:
    """A low that is not the lowest price is a corrupt bar, not a cheap one."""
    with pytest.raises(ValidationError):
        Bar(date=A_DATE, open=9.0, high=12.0, low=10.0, close=11.0, volume=1)


def test_a_bar_refuses_a_high_below_the_days_highest_price() -> None:
    """A high that is not the highest price is the same corruption the other way up."""
    with pytest.raises(ValidationError):
        Bar(date=A_DATE, open=11.0, high=10.0, low=8.0, close=9.0, volume=1)


def test_a_bar_refuses_a_negative_volume() -> None:
    """Volume counts shares, so it cannot be below zero."""
    with pytest.raises(ValidationError):
        Bar(date=A_DATE, open=10.0, high=10.0, low=10.0, close=10.0, volume=-1)


def test_fundamentals_accept_the_unknowns_as_none() -> None:
    """A company with no earnings has no price-to-earnings ratio, and that is a fact, not a gap."""
    fundamentals = Fundamentals(
        ticker="intc", market_cap=1.8e11, pe_ratio=None, revenue_ttm=6.1e10, as_of=AS_OF
    )

    assert fundamentals.ticker == "INTC"

    assert fundamentals.pe_ratio is None

    assert fundamentals.revenue_ttm == 6.1e10


def test_fundamentals_refuse_a_ratio_of_zero() -> None:
    """A present ratio has to be a real one: the way to say "none" is None."""
    with pytest.raises(ValidationError):
        Fundamentals(ticker="INTC", market_cap=1.8e11, pe_ratio=0.0, revenue_ttm=None, as_of=AS_OF)


def test_a_holding_accepts_a_whole_fund_and_refuses_more() -> None:
    """A weight is a share of one fund, so one is the most it can be."""
    whole = Holding(ticker="NVDA", weight=1.0)

    assert whole.weight == 1.0

    with pytest.raises(ValidationError):
        Holding(ticker="NVDA", weight=1.01)


def test_a_holding_refuses_a_weight_of_zero() -> None:
    """A holding of nothing is not a holding, so it is left out rather than listed at zero."""
    with pytest.raises(ValidationError):
        Holding(ticker="NVDA", weight=0.0)


def test_a_position_refuses_zero_shares() -> None:
    """A member who holds none of a symbol has no position in it."""
    with pytest.raises(ValidationError):
        Position(ticker="NVDA", shares=0.0)


def test_a_position_normalises_its_symbol_and_allows_a_fraction_of_a_share() -> None:
    """Fractional shares are ordinary now, so shares is a float rather than a count."""
    position = Position(ticker="nvda", shares=0.5)

    assert position.ticker == "NVDA"

    assert position.shares == 0.5


def test_both_refusals_share_one_base_so_a_caller_can_catch_the_port() -> None:
    """One except clause has to be able to cover every refusal this port makes."""
    unknown_ticker = UnknownTickerError("no such symbol")

    unknown_user = UnknownUserError("no such member")

    assert isinstance(unknown_ticker, MarketDataError)

    assert isinstance(unknown_user, MarketDataError)

    assert str(unknown_ticker) == "no such symbol"

    assert str(unknown_user) == "no such member"
