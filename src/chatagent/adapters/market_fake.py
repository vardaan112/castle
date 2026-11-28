"""A market that is the same market on every run: every bar comes from a hash, not a draw.

Each bar is a closed form of its own ticker and date — a trend, a triangular cycle that gives real
drawdowns, and a jitter from ``sha256`` — so one day asked for twice, from two instances or two
processes, is one bar with nothing stored. ``random`` would need a seed and an order, and ``hash``
is salted per process. A bar becomes visible only once its own close instant has passed.
"""

import hashlib
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from chatagent.domain.ids import UserId, make_user_id
from chatagent.ports.market_data import (
    Bar,
    Fundamentals,
    Holding,
    NoDataAsOfError,
    Position,
    Quote,
    UnknownTickerError,
    UnknownUserError,
    normalised_ticker,
)

__all__ = [
    "BAR_CLOSE_HOUR_UTC",
    "FAKE_ETF_TICKERS",
    "FAKE_PORTFOLIO_USER_IDS",
    "FAKE_TICKERS",
    "FIRST_TRADING_DAY",
    "LAST_TRADING_DAY",
    "FakeMarket",
    "FakePortfolios",
]

SERIES_EPOCH = date(2015, 12, 28)

FIRST_TRADING_DAY = date(2016, 1, 1)

LAST_TRADING_DAY = date(2026, 12, 31)

BAR_CLOSE_HOUR_UTC = 21

ONE_DAY = timedelta(days=1)

DAYS_PER_WEEK = 7

TRADING_DAYS_PER_WEEK = 5

FIRST_WEEKEND_WEEKDAY = 5

HASH_BYTES_TAKEN = 8

HASH_SCALE = 2.0**64

PRICE_DECIMALS = 2

PERCENT_SCALE = 100.0

OVERNIGHT_GAP = 0.01

INTRADAY_SPREAD = 0.012

NO_CHANGE_PCT = 0.0

HALF_CYCLE = 0.5

TRIANGLE_SLOPE = 4.0

UNIT_SPAN = 2.0


@dataclass(frozen=True)
class _TickerProfile:
    """The fixed numbers one symbol's whole series is generated from."""

    base_price: float

    daily_drift: float

    cycle_days: int

    cycle_depth: float

    jitter: float

    base_volume: int

    volume_spread: int

    share_count: int

    earnings_per_share: float | None

    revenue_multiple: float | None


_PROFILES: dict[str, _TickerProfile] = {
    "NVDA": _TickerProfile(
        base_price=33.0,
        daily_drift=0.0013,
        cycle_days=310,
        cycle_depth=0.18,
        jitter=0.012,
        base_volume=28_000_000,
        volume_spread=22_000_000,
        share_count=2_460_000_000,
        earnings_per_share=1.9,
        revenue_multiple=19.0,
    ),
    "AMD": _TickerProfile(
        base_price=2.9,
        daily_drift=0.0012,
        cycle_days=260,
        cycle_depth=0.22,
        jitter=0.016,
        base_volume=41_000_000,
        volume_spread=19_000_000,
        share_count=1_620_000_000,
        earnings_per_share=0.8,
        revenue_multiple=8.0,
    ),
    "AAPL": _TickerProfile(
        base_price=26.0,
        daily_drift=0.0008,
        cycle_days=180,
        cycle_depth=0.10,
        jitter=0.009,
        base_volume=54_000_000,
        volume_spread=18_000_000,
        share_count=15_200_000_000,
        earnings_per_share=6.1,
        revenue_multiple=7.0,
    ),
    "MSFT": _TickerProfile(
        base_price=55.0,
        daily_drift=0.0007,
        cycle_days=200,
        cycle_depth=0.09,
        jitter=0.008,
        base_volume=23_000_000,
        volume_spread=9_000_000,
        share_count=7_430_000_000,
        earnings_per_share=11.2,
        revenue_multiple=12.0,
    ),
    "TSM": _TickerProfile(
        base_price=23.0,
        daily_drift=0.0008,
        cycle_days=240,
        cycle_depth=0.14,
        jitter=0.011,
        base_volume=12_000_000,
        volume_spread=7_000_000,
        share_count=5_190_000_000,
        earnings_per_share=5.4,
        revenue_multiple=9.0,
    ),
    "INTC": _TickerProfile(
        base_price=34.0,
        daily_drift=0.0001,
        cycle_days=150,
        cycle_depth=0.16,
        jitter=0.010,
        base_volume=48_000_000,
        volume_spread=26_000_000,
        share_count=4_280_000_000,
        earnings_per_share=None,
        revenue_multiple=3.0,
    ),
    "QQQ": _TickerProfile(
        base_price=111.0,
        daily_drift=0.0006,
        cycle_days=220,
        cycle_depth=0.08,
        jitter=0.006,
        base_volume=34_000_000,
        volume_spread=11_000_000,
        share_count=640_000_000,
        earnings_per_share=None,
        revenue_multiple=None,
    ),
    "SPY": _TickerProfile(
        base_price=203.0,
        daily_drift=0.0004,
        cycle_days=230,
        cycle_depth=0.07,
        jitter=0.005,
        base_volume=71_000_000,
        volume_spread=24_000_000,
        share_count=940_000_000,
        earnings_per_share=None,
        revenue_multiple=None,
    ),
}

FAKE_TICKERS = tuple(sorted(_PROFILES))

_ETF_HOLDING_WEIGHTS: dict[str, tuple[tuple[str, float], ...]] = {
    "QQQ": (
        ("NVDA", 0.095),
        ("MSFT", 0.082),
        ("AAPL", 0.074),
        ("AMD", 0.021),
        ("INTC", 0.012),
    ),
    "SPY": (
        ("NVDA", 0.068),
        ("MSFT", 0.065),
        ("AAPL", 0.060),
        ("AMD", 0.009),
        ("INTC", 0.005),
    ),
}

FAKE_ETF_TICKERS = tuple(sorted(_ETF_HOLDING_WEIGHTS))

_PORTFOLIO_SHARES: dict[str, tuple[tuple[str, float], ...]] = {
    "alice": (("NVDA", 40.0), ("AAPL", 25.0), ("QQQ", 10.0)),
    "bob": (("AMD", 150.0), ("INTC", 200.0), ("SPY", 12.0)),
    "carol": (("MSFT", 30.0), ("TSM", 60.0), ("NVDA", 5.0), ("QQQ", 18.0)),
}


def _portfolio_user_ids() -> tuple[UserId, ...]:
    """Return the three demo members' ids, validated the way every other user id is."""
    collected: list[UserId] = []

    for one_name in sorted(_PORTFOLIO_SHARES):
        collected.append(make_user_id(one_name))

    user_ids = tuple(collected)

    return user_ids


FAKE_PORTFOLIO_USER_IDS = _portfolio_user_ids()


def _bar_close_instant(bar_date: date) -> datetime:
    """Return the instant a day's bar is finished and may be read.

    Args:
        bar_date: The trading day.

    Returns:
        That day at the fixed close hour, in UTC. No daylight saving is modelled.
    """
    close_instant = datetime(
        year=bar_date.year,
        month=bar_date.month,
        day=bar_date.day,
        hour=BAR_CLOSE_HOUR_UTC,
        tzinfo=UTC,
    )

    return close_instant


def _is_trading_day(one_date: date) -> bool:
    """Report whether a date is a weekday, which is this fake's whole calendar.

    Args:
        one_date: The date to test.

    Returns:
        True for Monday to Friday. No market holiday is modelled.
    """
    weekday_number = one_date.weekday()

    is_weekday = weekday_number < FIRST_WEEKEND_WEEKDAY

    return is_weekday


def _latest_visible_trading_day(as_of: datetime) -> date | None:
    """Return the newest trading day whose close has already happened at an instant.

    Args:
        as_of: The instant to read as of.

    Returns:
        That day, or None when no bar in this fake's range has closed by then.
    """
    candidate = as_of.date()

    if candidate > LAST_TRADING_DAY:
        candidate = LAST_TRADING_DAY

    while candidate >= FIRST_TRADING_DAY:
        if _is_trading_day(candidate):
            close_instant = _bar_close_instant(candidate)

            if close_instant <= as_of:
                return candidate

        candidate = candidate - ONE_DAY

    return None


def _previous_trading_day(one_date: date) -> date | None:
    """Return the trading day before a date, or None when it is the first one.

    Args:
        one_date: The day to step back from.

    Returns:
        The previous weekday inside this fake's range, or None at the range's start.
    """
    candidate = one_date - ONE_DAY

    while candidate >= FIRST_TRADING_DAY:
        if _is_trading_day(candidate):
            return candidate

        candidate = candidate - ONE_DAY

    return None


def _weekday_index(one_date: date) -> int:
    """Return how many trading days separate a date from the series epoch.

    Args:
        one_date: A weekday inside this fake's range.

    Returns:
        Its position in the weekday-only series, counted from the epoch Monday.
    """
    day_count = (one_date - SERIES_EPOCH).days

    week_count = day_count // DAYS_PER_WEEK

    day_of_week = day_count % DAYS_PER_WEEK

    index = week_count * TRADING_DAYS_PER_WEEK + day_of_week

    return index


def _unit_from_seed(ticker: str, one_date: date, field_name: str) -> float:
    """Return a stable number in [0, 1) for one ticker, day and quantity.

    Args:
        ticker: The symbol, already upper-cased.
        one_date: The trading day.
        field_name: Which quantity of the bar is being drawn.

    Returns:
        The first eight bytes of the sha256 of those three, scaled into [0, 1).
    """
    seed_text = f"{ticker}|{one_date.isoformat()}|{field_name}"

    seed_bytes = seed_text.encode("utf-8")

    digest = hashlib.sha256(seed_bytes).digest()

    taken_bytes = digest[:HASH_BYTES_TAKEN]

    as_integer = int.from_bytes(taken_bytes, "big")

    unit = as_integer / HASH_SCALE

    return unit


def _signed_from_seed(ticker: str, one_date: date, field_name: str) -> float:
    """Return a stable number in [-1, 1) for one ticker, day and quantity.

    Args:
        ticker: The symbol, already upper-cased.
        one_date: The trading day.
        field_name: Which quantity of the bar is being drawn.

    Returns:
        The unit draw stretched across [-1, 1).
    """
    unit = _unit_from_seed(ticker, one_date, field_name)

    signed = unit * UNIT_SPAN - 1.0

    return signed


def _cycle_factor(profile: _TickerProfile, index: int) -> float:
    """Return the slow rise and fall that gives a series real drawdowns.

    Args:
        profile: The symbol's fixed numbers.
        index: The day's position in the series.

    Returns:
        A multiplier between 1 - cycle_depth and 1 + cycle_depth, on a triangular wave.
    """
    phase_position = index % profile.cycle_days

    phase = phase_position / profile.cycle_days

    distance_from_peak = abs(phase - HALF_CYCLE)

    triangle = 1.0 - TRIANGLE_SLOPE * distance_from_peak

    factor = 1.0 + profile.cycle_depth * triangle

    return factor


def _close_price(ticker: str, one_date: date) -> float:
    """Return one day's closing price, from the formula alone.

    Args:
        ticker: The symbol, already upper-cased.
        one_date: The trading day.

    Returns:
        The close, rounded to cents.
    """
    profile = _PROFILES[ticker]

    index = _weekday_index(one_date)

    growth = (1.0 + profile.daily_drift) ** index

    trend = profile.base_price * growth

    cycle = _cycle_factor(profile, index)

    signed_jitter = _signed_from_seed(ticker, one_date, "close")

    noise = 1.0 + profile.jitter * signed_jitter

    close_price = round(trend * cycle * noise, PRICE_DECIMALS)

    return close_price


def _bar_for(ticker: str, one_date: date) -> Bar:
    """Return one day's whole bar, from the formula alone.

    Args:
        ticker: The symbol, already upper-cased.
        one_date: The trading day.

    Returns:
        The bar, with high and low widened past open and close so the ordering always holds.
    """
    profile = _PROFILES[ticker]

    close_price = _close_price(ticker, one_date)

    signed_gap = _signed_from_seed(ticker, one_date, "open")

    open_price = round(close_price * (1.0 + OVERNIGHT_GAP * signed_gap), PRICE_DECIMALS)

    lowest_traded = min(open_price, close_price)

    highest_traded = max(open_price, close_price)

    unit_high = _unit_from_seed(ticker, one_date, "high")

    unit_low = _unit_from_seed(ticker, one_date, "low")

    high_candidate = round(highest_traded * (1.0 + INTRADAY_SPREAD * unit_high), PRICE_DECIMALS)

    low_candidate = round(lowest_traded * (1.0 - INTRADAY_SPREAD * unit_low), PRICE_DECIMALS)

    high_price = max(high_candidate, highest_traded)

    low_price = min(low_candidate, lowest_traded)

    unit_volume = _unit_from_seed(ticker, one_date, "volume")

    volume = profile.base_volume + int(unit_volume * profile.volume_spread)

    bar = Bar(
        date=one_date,
        open=open_price,
        high=high_price,
        low=low_price,
        close=close_price,
        volume=volume,
    )

    return bar


def _known_ticker(raw: str) -> str:
    """Return the upper-cased symbol when this fake has a series for it.

    Args:
        raw: The symbol as the caller typed it.

    Returns:
        The symbol in upper case.

    Raises:
        UnknownTickerError: If this fake holds no series under that symbol.
        ValueError: If the symbol is not a usable symbol at all.
    """
    ticker = normalised_ticker(raw)

    if ticker not in _PROFILES:
        unknown_message = f"this market holds no data for {ticker}"

        raise UnknownTickerError(unknown_message)

    return ticker


def _known_etf(raw: str) -> str:
    """Return the upper-cased fund symbol when this fake has holdings for it.

    Args:
        raw: The fund symbol as the caller typed it.

    Returns:
        The symbol in upper case.

    Raises:
        UnknownTickerError: If this fake holds no fund under that symbol.
        ValueError: If the symbol is not a usable symbol at all.
    """
    etf = normalised_ticker(raw)

    if etf not in _ETF_HOLDING_WEIGHTS:
        unknown_message = f"this market holds no fund called {etf}"

        raise UnknownTickerError(unknown_message)

    return etf


def _no_data_message(as_of: datetime) -> str:
    """Return the text that refuses an instant this fake has no closed bar for.

    Args:
        as_of: The instant that was asked for.

    Returns:
        One line naming the first instant that does have data.
    """
    first_close = _bar_close_instant(FIRST_TRADING_DAY)

    message = (
        f"this market's first bar closes at {first_close}, so there is nothing to read "
        f"as of {as_of}"
    )

    return message


def _visible_day_or_raise(as_of: datetime) -> date:
    """Return the newest closed trading day at an instant, refusing an instant with none.

    Args:
        as_of: The instant to read as of.

    Returns:
        The newest trading day whose close has passed.

    Raises:
        NoDataAsOfError: If no bar in this fake's range had closed by then.
    """
    visible_day = _latest_visible_trading_day(as_of)

    if visible_day is None:
        raise NoDataAsOfError(_no_data_message(as_of))

    return visible_day


def _check_as_of_is_covered(as_of: datetime) -> None:
    """Refuse an instant this fake has no closed bar for, for a reading that is not a price.

    Args:
        as_of: The instant to read as of.

    Raises:
        NoDataAsOfError: If no bar in this fake's range had closed by then.
    """
    visible_day = _latest_visible_trading_day(as_of)

    if visible_day is None:
        raise NoDataAsOfError(_no_data_message(as_of))


class FakeMarket:
    """The fixture market: every reading is a closed form of its ticker, date and quantity."""

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Return the last closed bar's price at an instant, with the change over the day before.

        Args:
            ticker: The symbol to quote, in any case.
            as_of: The instant to read as of.

        Returns:
            The quote, stamped with the instant asked for.

        Raises:
            UnknownTickerError: If this fake holds no series under that symbol.
            NoDataAsOfError: If no bar in this fake's range had closed by then.
            ValueError: If the symbol is not a usable symbol at all.
        """
        known = _known_ticker(ticker)

        visible_day = _visible_day_or_raise(as_of)

        close_price = _close_price(known, visible_day)

        previous_day = _previous_trading_day(visible_day)

        change_pct = NO_CHANGE_PCT

        if previous_day is not None:
            previous_close = _close_price(known, previous_day)

            change_ratio = (close_price - previous_close) / previous_close

            change_pct = round(change_ratio * PERCENT_SCALE, PRICE_DECIMALS)

        quote = Quote(ticker=known, price=close_price, change_pct=change_pct, as_of=as_of)

        return quote

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Return the bars inside a window that had closed by an instant, oldest first.

        Args:
            ticker: The symbol to read, in any case.
            start: The first date to include.
            end: The last date to include, before clamping.
            as_of: The instant to read as of.

        Returns:
            The visible bars in date order, empty when the clamped window holds none.

        Raises:
            UnknownTickerError: If this fake holds no series under that symbol.
            ValueError: If start is after end, or the symbol is unusable.
        """
        known = _known_ticker(ticker)

        if start > end:
            backwards_message = f"start {start} must not be after end {end}"

            raise ValueError(backwards_message)

        visible_day = _latest_visible_trading_day(as_of)

        if visible_day is None:
            no_bars: tuple[Bar, ...] = ()

            return no_bars

        effective_start = max(start, FIRST_TRADING_DAY)

        effective_end = min(end, visible_day)

        collected: list[Bar] = []

        candidate = effective_start

        while candidate <= effective_end:
            if _is_trading_day(candidate):
                collected.append(_bar_for(known, candidate))

            candidate = candidate + ONE_DAY

        bars = tuple(collected)

        return bars

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Return headline financials derived from the last closed bar.

        Args:
            ticker: The symbol to read, in any case.
            as_of: The instant to read as of.

        Returns:
            The financials, with pe_ratio or revenue_ttm None where this fake has no earnings or
            no revenue for the symbol.

        Raises:
            UnknownTickerError: If this fake holds no series under that symbol.
            NoDataAsOfError: If no bar in this fake's range had closed by then.
            ValueError: If the symbol is not a usable symbol at all.
        """
        known = _known_ticker(ticker)

        visible_day = _visible_day_or_raise(as_of)

        profile = _PROFILES[known]

        close_price = _close_price(known, visible_day)

        market_cap = round(close_price * profile.share_count, PRICE_DECIMALS)

        pe_ratio = None

        if profile.earnings_per_share is not None:
            pe_ratio = round(close_price / profile.earnings_per_share, PRICE_DECIMALS)

        revenue_ttm = None

        if profile.revenue_multiple is not None:
            revenue_ttm = round(market_cap / profile.revenue_multiple, PRICE_DECIMALS)

        fundamentals = Fundamentals(
            ticker=known,
            market_cap=market_cap,
            pe_ratio=pe_ratio,
            revenue_ttm=revenue_ttm,
            as_of=as_of,
        )

        return fundamentals

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Return a fund's look-through to the symbols this fake knows, heaviest first.

        The weights do not sum to one: a real fund holds names outside this fixture, and inventing
        the remainder would be inventing data.

        Args:
            etf: The fund's symbol, in any case.
            as_of: The instant to read as of.

        Returns:
            The holdings in descending weight order.

        Raises:
            UnknownTickerError: If this fake holds no fund under that symbol.
            NoDataAsOfError: If no bar in this fake's range had closed by then.
            ValueError: If the symbol is not a usable symbol at all.
        """
        known = _known_etf(etf)

        _check_as_of_is_covered(as_of)

        weights = _ETF_HOLDING_WEIGHTS[known]

        collected: list[Holding] = []

        for one_ticker, one_weight in weights:
            collected.append(Holding(ticker=one_ticker, weight=one_weight))

        holdings = tuple(collected)

        return holdings


class FakePortfolios:
    """The three demo members' fixed positions, so a portfolio question has an answer offline."""

    async def get_portfolio(self, user_id: UserId) -> tuple[Position, ...]:
        """Return everything one demo member holds.

        Args:
            user_id: The member whose positions to read.

        Returns:
            The member's positions, in the order the fixture lists them.

        Raises:
            UnknownUserError: If this fake holds no account under that id.
        """
        if user_id not in _PORTFOLIO_SHARES:
            unknown_message = f"this fixture holds no portfolio for {user_id}"

            raise UnknownUserError(unknown_message)

        shares = _PORTFOLIO_SHARES[user_id]

        collected: list[Position] = []

        for one_ticker, one_share_count in shares:
            collected.append(Position(ticker=one_ticker, shares=one_share_count))

        positions = tuple(collected)

        return positions
