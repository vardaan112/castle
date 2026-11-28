"""The market as the system sees it, and the two sources a worker's tools read.

Every reading is taken at an ``as_of`` instant, so an amended rerun sees the prices the first run
saw. A source must never return data stamped later than that instant: a leaked future bar makes a
historical answer wrong in a way that still reads plausibly. ``Quote`` and ``Fundamentals`` carry
the instant they were read at, so a cached reading can be checked against where it belongs.
"""

from datetime import date, datetime
from typing import Annotated, Protocol, runtime_checkable

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from chatagent.domain.fields import UtcDatetime
from chatagent.domain.ids import UserId

__all__ = [
    "MAX_TICKER_LENGTH",
    "MAX_WEIGHT",
    "MIN_TICKER_LENGTH",
    "MIN_WEIGHT",
    "TICKER_CHARACTERS",
    "Bar",
    "Fundamentals",
    "Holding",
    "MarketAuthError",
    "MarketData",
    "MarketDataError",
    "NoDataAsOfError",
    "PortfolioSource",
    "Position",
    "Quote",
    "TickerField",
    "UnknownTickerError",
    "UnknownUserError",
    "UnsupportedByPlanError",
    "normalised_ticker",
]

MIN_TICKER_LENGTH = 1

MAX_TICKER_LENGTH = 8

TICKER_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ.-"

MIN_WEIGHT = 0.0

MAX_WEIGHT = 1.0


class MarketDataError(Exception):
    """Base for every refusal that comes from a market source rather than from this system."""


class UnknownTickerError(MarketDataError):
    """The source holds no data under that symbol, which is usually a typo in a question."""


class MarketAuthError(MarketDataError):
    """The source refused the credentials, which no retry and no other ticker will fix.

    Separate from a transient refusal because the two want opposite handling: a worker should give
    up and say so rather than spend its budget retrying a key the source will keep rejecting.
    """


class UnsupportedByPlanError(MarketDataError):
    """The source has the data but this subscription may not read it.

    Not an error in the question and not a fault in the key: a reader has to be able to tell "we
    cannot look that up on this plan" from "that ticker does not exist", because only one of them
    is worth rephrasing the question over.
    """


class NoDataAsOfError(MarketDataError):
    """The source holds the symbol but nothing that had closed by the instant asked for.

    Separate from an unknown ticker because the symbol is real and the question is answerable at
    a later instant, and separate from a programming fault because asking about a time before a
    source's coverage begins is a thing a question can legitimately do. A reader that could not
    tell the two apart would report a typo for a date.
    """


class UnknownUserError(MarketDataError):
    """The portfolio source holds no account under that user id.

    An empty portfolio is a real answer, so an unknown user may not share its shape: a typo'd id
    that returned no positions would read as "you hold nothing" and be believed.
    """


def normalised_ticker(raw: str) -> str:
    """Return the symbol in upper case, so one ticker is one cache key however it was typed.

    Args:
        raw: The symbol as it arrived, in any case and with any surrounding space.

    Returns:
        The symbol stripped and upper-cased.

    Raises:
        ValueError: If the symbol is empty, longer than MAX_TICKER_LENGTH, or holds a character
            that no symbol uses.
    """
    stripped = raw.strip()

    upper_cased = stripped.upper()

    symbol_length = len(upper_cased)

    if symbol_length < MIN_TICKER_LENGTH:
        empty_message = "a ticker must not be empty"

        raise ValueError(empty_message)

    if symbol_length > MAX_TICKER_LENGTH:
        long_message = f"a ticker must be at most {MAX_TICKER_LENGTH} characters, got {upper_cased}"

        raise ValueError(long_message)

    for one_character in upper_cased:
        if one_character not in TICKER_CHARACTERS:
            character_message = f"{upper_cased} holds a character no ticker uses: {one_character}"

            raise ValueError(character_message)

    return upper_cased


TickerField = Annotated[str, AfterValidator(normalised_ticker)]
"""A symbol validated and upper-cased the way every other id field is validated."""


class Quote(BaseModel):
    """One symbol's last traded price at an instant, with the day's change in percent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField

    price: float = Field(gt=0.0)

    change_pct: float

    as_of: UtcDatetime


class Bar(BaseModel):
    """One trading day's open, high, low, close and volume for one symbol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date: date

    open: float = Field(gt=0.0)

    high: float = Field(gt=0.0)

    low: float = Field(gt=0.0)

    close: float = Field(gt=0.0)

    volume: int = Field(ge=0)

    @model_validator(mode="after")
    def check_the_high_and_low_bound_the_day(self) -> "Bar":
        """Reject a bar whose high is not the highest price or whose low is not the lowest.

        Returns:
            The validated bar.

        Raises:
            ValueError: If low is above either of open and close, or high is below either of them.
        """
        lowest_traded = min(self.open, self.close)

        highest_traded = max(self.open, self.close)

        if self.low > lowest_traded:
            low_message = f"low {self.low} is above the lowest of open and close {lowest_traded}"

            raise ValueError(low_message)

        if self.high < highest_traded:
            high_message = (
                f"high {self.high} is below the highest of open and close {highest_traded}"
            )

            raise ValueError(high_message)

        return self


class Fundamentals(BaseModel):
    """One company's headline financials at an instant, with the unknowns left as None."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField

    market_cap: float = Field(gt=0.0)

    pe_ratio: Annotated[float, Field(gt=0.0)] | None

    revenue_ttm: Annotated[float, Field(gt=0.0)] | None

    as_of: UtcDatetime


class Holding(BaseModel):
    """One underlying symbol inside a fund, and the share of the fund it is."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField

    weight: float = Field(gt=MIN_WEIGHT, le=MAX_WEIGHT)


class Position(BaseModel):
    """One symbol a chat member holds, and how many shares of it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField

    shares: float = Field(gt=0.0)


@runtime_checkable
class MarketData(Protocol):
    """One market source, as the only surface through which a tool reads a price."""

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Return the last price at or before an instant.

        Args:
            ticker: The symbol to quote, in any case.
            as_of: The instant to read as of. No data stamped after it may be used.

        Returns:
            The quote, carrying the instant the reading belongs to.

        Raises:
            UnknownTickerError: If the source holds no data under that symbol.
        """
        ...

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Return the daily bars inside a window, oldest first.

        The window is clamped to what ``as_of`` may see, so a caller asking for bars up to a date
        in the future of ``as_of`` gets the bars up to ``as_of`` and no error.

        Args:
            ticker: The symbol to read, in any case.
            start: The first date to include.
            end: The last date to include, before clamping.
            as_of: The instant to read as of. No bar that closed after it may be returned.

        Returns:
            The visible bars in date order, which may be empty.

        Raises:
            UnknownTickerError: If the source holds no data under that symbol.
            ValueError: If start is after end.
        """
        ...

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Return one company's headline financials as of an instant.

        Args:
            ticker: The symbol to read, in any case.
            as_of: The instant to read as of.

        Returns:
            The financials, carrying the instant they belong to.

        Raises:
            UnknownTickerError: If the source holds no data under that symbol.
        """
        ...

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Return a fund's underlying symbols, heaviest first.

        Args:
            etf: The fund's symbol, in any case.
            as_of: The instant to read as of.

        Returns:
            The holdings in descending weight order.

        Raises:
            UnknownTickerError: If the source holds no fund under that symbol.
        """
        ...


@runtime_checkable
class PortfolioSource(Protocol):
    """Where a chat member's own positions come from, kept apart from the market itself."""

    async def get_portfolio(self, user_id: UserId) -> tuple[Position, ...]:
        """Return everything one member holds.

        Args:
            user_id: The member whose positions to read.

        Returns:
            The positions, which may be empty for a member who holds nothing.

        Raises:
            UnknownUserError: If the source holds no account under that id.
        """
        ...
