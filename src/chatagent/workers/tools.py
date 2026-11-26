"""The eight tools a worker may call, their strict input schemas, and the runner for one turn.

Each tool is a Pydantic input model plus one async handler, so the schema the model is constrained
by and the validation this side applies come from one declaration. There is no expression tool and
no evaluation of model-supplied text: the three computations are named tools over a window, which
is the security boundary of the system. Every refusal comes back as an error result rather than as
an exception into the worker, because a crash on a typo'd ticker loses a correctable answer.
"""

import asyncio
import hashlib
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
)

from chatagent.domain.events import MAX_TOOL_NAME_LENGTH, MIN_TOOL_NAME_LENGTH
from chatagent.domain.fields import ArgsHashField, UserIdField, canonical_json
from chatagent.domain.ids import ArgsHash, make_args_hash
from chatagent.ports.market_data import (
    Bar,
    Holding,
    MarketData,
    PortfolioSource,
    Position,
    TickerField,
)
from chatagent.ports.model import (
    STRICT_SCHEMA_KEYWORDS,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from chatagent.workers.cache import NEVER_CACHED, ToolCache, bucket_index

__all__ = [
    "DAY_BUCKET_SECONDS",
    "DAY_TTL_SECONDS",
    "MIN_CORRELATION_LENGTH",
    "MIN_SERIES_LENGTH",
    "PORTFOLIO_TTL_SECONDS",
    "QUOTE_BUCKET_SECONDS",
    "QUOTE_TTL_SECONDS",
    "TOOL_DEFINITIONS",
    "TOOL_SPECS",
    "CorrelationInput",
    "CorrelationResult",
    "DrawdownInput",
    "DrawdownResult",
    "EtfHoldingsInput",
    "FundamentalsInput",
    "IsoDateField",
    "PortfolioInput",
    "PriceHistoryInput",
    "QuoteInput",
    "ReturnsInput",
    "ReturnsResult",
    "ToolCallRecord",
    "ToolContext",
    "ToolDefinition",
    "ToolOutcome",
    "ToolRunner",
    "normalised_iso_date_text",
    "parsed_iso_date",
    "schema_without_unsupported_keywords",
    "strict_tool_spec",
]

QUOTE_TTL_SECONDS = 60.0

QUOTE_BUCKET_SECONDS = 60.0

DAY_TTL_SECONDS = 86400.0

DAY_BUCKET_SECONDS = 86400.0

PORTFOLIO_TTL_SECONDS = NEVER_CACHED

MIN_SERIES_LENGTH = 2

MIN_CORRELATION_LENGTH = 3

PERCENT_SCALE = 100.0

NO_DRAWDOWN = 0.0

UNVALIDATED_ARGS_MARKER = "unvalidated-args"

TICKER_DESCRIPTION = "The stock or fund symbol, such as NVDA."

START_DESCRIPTION = "The first day of the window, as YYYY-MM-DD."

END_DESCRIPTION = "The last day of the window, as YYYY-MM-DD."


def parsed_iso_date(text: str) -> date:
    """Return the calendar date an ISO date string names.

    Args:
        text: The date as text, with any surrounding space.

    Returns:
        The date it names.

    Raises:
        ValueError: If the text is not an ISO date.
    """
    stripped = text.strip()

    parsed = date.fromisoformat(stripped)

    return parsed


def normalised_iso_date_text(text: str) -> str:
    """Return a date spelled the one way, so two spellings of a day share one cache key.

    Args:
        text: The date as text, in any ISO spelling.

    Returns:
        The same date as ``YYYY-MM-DD``.

    Raises:
        ValueError: If the text is not an ISO date.
    """
    parsed = parsed_iso_date(text)

    normalised = parsed.isoformat()

    return normalised


IsoDateField = Annotated[str, AfterValidator(normalised_iso_date_text)]
"""A window edge held in one spelling, so two spellings of a day cannot be two cache keys."""


class QuoteInput(BaseModel):
    """The arguments get_quote takes: one symbol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField = Field(description=TICKER_DESCRIPTION)


class PriceHistoryInput(BaseModel):
    """The arguments get_price_history takes: one symbol and a window of dates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField = Field(description=TICKER_DESCRIPTION)

    start: IsoDateField = Field(description=START_DESCRIPTION)

    end: IsoDateField = Field(description=END_DESCRIPTION)


class FundamentalsInput(BaseModel):
    """The arguments get_fundamentals takes: one symbol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField = Field(description=TICKER_DESCRIPTION)


class EtfHoldingsInput(BaseModel):
    """The arguments get_etf_holdings takes: one fund symbol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    etf: TickerField = Field(description="The fund symbol to look through, such as QQQ.")


class PortfolioInput(BaseModel):
    """The arguments get_portfolio takes: one chat member."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: UserIdField = Field(description="The chat member whose positions to read.")


class ReturnsInput(BaseModel):
    """The arguments compute_returns takes: one symbol and a window of dates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField = Field(description=TICKER_DESCRIPTION)

    start: IsoDateField = Field(description=START_DESCRIPTION)

    end: IsoDateField = Field(description=END_DESCRIPTION)


class DrawdownInput(BaseModel):
    """The arguments compute_drawdown takes: one symbol and a window of dates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField = Field(description=TICKER_DESCRIPTION)

    start: IsoDateField = Field(description=START_DESCRIPTION)

    end: IsoDateField = Field(description=END_DESCRIPTION)


class CorrelationInput(BaseModel):
    """The arguments compute_correlation takes: two symbols and a window of dates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker_a: TickerField = Field(description="The first symbol to correlate, such as NVDA.")

    ticker_b: TickerField = Field(description="The second symbol to correlate, such as AMD.")

    start: IsoDateField = Field(description=START_DESCRIPTION)

    end: IsoDateField = Field(description=END_DESCRIPTION)


class ReturnsResult(BaseModel):
    """What one symbol did over a window, start to end."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField

    start: date

    end: date

    start_close: float = Field(gt=0.0)

    end_close: float = Field(gt=0.0)

    total_return_pct: float

    trading_days: int = Field(ge=MIN_SERIES_LENGTH)


class DrawdownResult(BaseModel):
    """The deepest peak-to-trough fall inside a window, and the two days it ran between."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker: TickerField

    start: date

    end: date

    peak_date: date

    peak_close: float = Field(gt=0.0)

    trough_date: date

    trough_close: float = Field(gt=0.0)

    max_drawdown_pct: float

    trading_days: int = Field(ge=MIN_SERIES_LENGTH)


class CorrelationResult(BaseModel):
    """How two symbols' daily returns moved together inside a window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ticker_a: TickerField

    ticker_b: TickerField

    start: date

    end: date

    correlation: float

    trading_days: int = Field(ge=MIN_CORRELATION_LENGTH)


class ToolCallRecord(BaseModel):
    """One tool call as the log will carry it, and whether it cost a fetch.

    ``as_of_bucket`` is which of the tool's cache buckets the call's ``as_of`` fell in. Without it
    two reads either side of a bucket boundary log identically - same tool, same argument hash,
    ``cache_hit`` false twice - and a reader cannot tell a boundary crossing from a cache bug. It
    is ``None`` whenever no bucket was computed, which is two cases and not one: arguments that did
    not validate, and a handler that raised. The second shares its argument hash with a successful
    call, so a reader tells them apart by the bucket being absent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str = Field(min_length=MIN_TOOL_NAME_LENGTH, max_length=MAX_TOOL_NAME_LENGTH)

    args_hash: ArgsHashField

    cache_hit: bool

    as_of_bucket: int | None


BARS_ADAPTER: TypeAdapter[tuple[Bar, ...]] = TypeAdapter(tuple[Bar, ...])

HOLDINGS_ADAPTER: TypeAdapter[tuple[Holding, ...]] = TypeAdapter(tuple[Holding, ...])

POSITIONS_ADAPTER: TypeAdapter[tuple[Position, ...]] = TypeAdapter(tuple[Position, ...])


@dataclass(frozen=True)
class ToolContext:
    """Everything a handler is allowed to reach: the instant, the two sources and the cache.

    It is a dataclass rather than a model because it carries live ports rather than data, and a
    port is not a value that can be validated or serialised.
    """

    as_of: datetime

    market: MarketData

    portfolios: PortfolioSource

    cache: ToolCache


@dataclass(frozen=True)
class ToolOutcome:
    """One finished tool call: the block the model is handed, and the row the log gets.

    The pair is a dataclass for the same reason ``outbox.DeliveryOutcome`` is: it is produced and
    consumed inside one call and never serialised, while both halves of it are models.
    """

    result: ToolResultBlock

    record: ToolCallRecord


def _closes_of(bars: tuple[Bar, ...]) -> tuple[float, ...]:
    """Return one bar series' closing prices, oldest first.

    Args:
        bars: The series, in date order.

    Returns:
        The closes in the same order.
    """
    collected: list[float] = []

    for one_bar in bars:
        collected.append(one_bar.close)

    closes = tuple(collected)

    return closes


def _check_series_is_long_enough(bars: tuple[Bar, ...], needed: int, what: str) -> None:
    """Refuse a window that holds too few trading days to answer the question asked.

    Args:
        bars: The series the window produced.
        needed: The fewest days the computation needs.
        what: The computation's name, for the message.

    Raises:
        ValueError: If the series is shorter than needed.
    """
    day_count = len(bars)

    if day_count < needed:
        short_message = (
            f"{what} needs at least {needed} trading days in the window, got {day_count}"
        )

        raise ValueError(short_message)


def _total_return_pct(closes: tuple[float, ...]) -> float:
    """Return the percentage change from the first close to the last.

    Args:
        closes: The series' closes, oldest first.

    Returns:
        The change in percent, negative when the last close is the lower.
    """
    first_close = closes[0]

    last_close = closes[-1]

    ratio = (last_close - first_close) / first_close

    total = ratio * PERCENT_SCALE

    return total


def _daily_returns(closes: tuple[float, ...]) -> tuple[float, ...]:
    """Return the day-on-day fractional changes of a close series.

    Args:
        closes: The series' closes, oldest first.

    Returns:
        One fewer value than there were closes.
    """
    collected: list[float] = []

    index = 1

    while index < len(closes):
        previous_close = closes[index - 1]

        this_close = closes[index]

        collected.append((this_close - previous_close) / previous_close)

        index = index + 1

    returns = tuple(collected)

    return returns


def _mean_of(values: tuple[float, ...]) -> float:
    """Return the arithmetic mean of a non-empty series.

    Args:
        values: The series.

    Returns:
        Its mean.
    """
    running_total = 0.0

    for one_value in values:
        running_total = running_total + one_value

    mean = running_total / len(values)

    return mean


def _pearson_correlation(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    """Return the Pearson correlation of two equal-length series.

    Args:
        first: One series.
        second: The other, of the same length.

    Returns:
        The correlation, between -1 and 1.

    Raises:
        ValueError: If either series never moves, which leaves the correlation undefined.
    """
    first_mean = _mean_of(first)

    second_mean = _mean_of(second)

    covariance_total = 0.0

    first_square_total = 0.0

    second_square_total = 0.0

    index = 0

    while index < len(first):
        first_deviation = first[index] - first_mean

        second_deviation = second[index] - second_mean

        covariance_total = covariance_total + first_deviation * second_deviation

        first_square_total = first_square_total + first_deviation * first_deviation

        second_square_total = second_square_total + second_deviation * second_deviation

        index = index + 1

    spread_product = first_square_total * second_square_total

    if spread_product == 0.0:
        flat_message = "a series that never moves has no correlation with anything"

        raise ValueError(flat_message)

    denominator = math.sqrt(spread_product)

    correlation = covariance_total / denominator

    return correlation


def _deepest_drawdown(bars: tuple[Bar, ...]) -> tuple[Bar, Bar, float]:
    """Return the peak and trough of the deepest fall in a series, and how deep it was.

    Args:
        bars: The series, in date order, holding at least one bar.

    Returns:
        The bar the fall started from, the bar it bottomed at, and the fall in percent. A series
        that only ever rises reports its first bar twice and a fall of zero.
    """
    peak_bar = bars[0]

    worst_peak_bar = bars[0]

    worst_trough_bar = bars[0]

    worst_pct = NO_DRAWDOWN

    index = 1

    while index < len(bars):
        one_bar = bars[index]

        if one_bar.close > peak_bar.close:
            peak_bar = one_bar
        else:
            fall_pct = (one_bar.close - peak_bar.close) / peak_bar.close * PERCENT_SCALE

            if fall_pct < worst_pct:
                worst_pct = fall_pct

                worst_peak_bar = peak_bar

                worst_trough_bar = one_bar

        index = index + 1

    return worst_peak_bar, worst_trough_bar, worst_pct


def _check_series_line_up(
    first: tuple[Bar, ...], second: tuple[Bar, ...], first_name: str, second_name: str
) -> None:
    """Refuse two series whose trading days are not the same days.

    Correlating two series by position would pair a Monday with a Tuesday the moment one symbol
    was missing a day, and the answer would still look reasonable.

    Args:
        first: One series, in date order.
        second: The other, in date order.
        first_name: The first symbol, for the message.
        second_name: The second symbol, for the message.

    Raises:
        ValueError: If the two series do not cover the same dates in the same order.
    """
    if len(first) != len(second):
        length_message = (
            f"{first_name} has {len(first)} trading days in the window and {second_name} has "
            f"{len(second)}, so they cannot be compared day by day"
        )

        raise ValueError(length_message)

    index = 0

    while index < len(first):
        if first[index].date != second[index].date:
            date_message = (
                f"{first_name} and {second_name} disagree on trading day {index}: "
                f"{first[index].date} against {second[index].date}"
            )

            raise ValueError(date_message)

        index = index + 1


async def _handle_get_quote(args: QuoteInput, ctx: ToolContext) -> str:
    """Return one symbol's last price as of the request's instant."""
    quote = await ctx.market.get_quote(args.ticker, ctx.as_of)

    rendered = quote.model_dump_json()

    return rendered


async def _handle_get_price_history(args: PriceHistoryInput, ctx: ToolContext) -> str:
    """Return one symbol's daily bars over a window, clamped to the request's instant."""
    start_date = parsed_iso_date(args.start)

    end_date = parsed_iso_date(args.end)

    bars = await ctx.market.get_price_history(args.ticker, start_date, end_date, ctx.as_of)

    rendered_bytes = BARS_ADAPTER.dump_json(bars)

    rendered = rendered_bytes.decode("utf-8")

    return rendered


async def _handle_get_fundamentals(args: FundamentalsInput, ctx: ToolContext) -> str:
    """Return one company's headline financials as of the request's instant."""
    fundamentals = await ctx.market.get_fundamentals(args.ticker, ctx.as_of)

    rendered = fundamentals.model_dump_json()

    return rendered


async def _handle_get_etf_holdings(args: EtfHoldingsInput, ctx: ToolContext) -> str:
    """Return a fund's look-through to its underlying symbols."""
    holdings = await ctx.market.get_etf_holdings(args.etf, ctx.as_of)

    rendered_bytes = HOLDINGS_ADAPTER.dump_json(holdings)

    rendered = rendered_bytes.decode("utf-8")

    return rendered


async def _handle_get_portfolio(args: PortfolioInput, ctx: ToolContext) -> str:
    """Return the positions one chat member holds."""
    positions = await ctx.portfolios.get_portfolio(args.user_id)

    rendered_bytes = POSITIONS_ADAPTER.dump_json(positions)

    rendered = rendered_bytes.decode("utf-8")

    return rendered


async def _handle_compute_returns(args: ReturnsInput, ctx: ToolContext) -> str:
    """Return one symbol's total return over a window, computed here and not by a model."""
    start_date = parsed_iso_date(args.start)

    end_date = parsed_iso_date(args.end)

    bars = await ctx.market.get_price_history(args.ticker, start_date, end_date, ctx.as_of)

    _check_series_is_long_enough(bars, MIN_SERIES_LENGTH, "a return")

    closes = _closes_of(bars)

    total_return_pct = _total_return_pct(closes)

    result = ReturnsResult(
        ticker=args.ticker,
        start=bars[0].date,
        end=bars[-1].date,
        start_close=closes[0],
        end_close=closes[-1],
        total_return_pct=total_return_pct,
        trading_days=len(bars),
    )

    rendered = result.model_dump_json()

    return rendered


async def _handle_compute_drawdown(args: DrawdownInput, ctx: ToolContext) -> str:
    """Return one symbol's deepest peak-to-trough fall over a window."""
    start_date = parsed_iso_date(args.start)

    end_date = parsed_iso_date(args.end)

    bars = await ctx.market.get_price_history(args.ticker, start_date, end_date, ctx.as_of)

    _check_series_is_long_enough(bars, MIN_SERIES_LENGTH, "a drawdown")

    peak_bar, trough_bar, max_drawdown_pct = _deepest_drawdown(bars)

    result = DrawdownResult(
        ticker=args.ticker,
        start=bars[0].date,
        end=bars[-1].date,
        peak_date=peak_bar.date,
        peak_close=peak_bar.close,
        trough_date=trough_bar.date,
        trough_close=trough_bar.close,
        max_drawdown_pct=max_drawdown_pct,
        trading_days=len(bars),
    )

    rendered = result.model_dump_json()

    return rendered


async def _handle_compute_correlation(args: CorrelationInput, ctx: ToolContext) -> str:
    """Return how two symbols' daily returns moved together over a window."""
    start_date = parsed_iso_date(args.start)

    end_date = parsed_iso_date(args.end)

    first_bars = await ctx.market.get_price_history(args.ticker_a, start_date, end_date, ctx.as_of)

    second_bars = await ctx.market.get_price_history(args.ticker_b, start_date, end_date, ctx.as_of)

    _check_series_is_long_enough(first_bars, MIN_CORRELATION_LENGTH, "a correlation")

    _check_series_line_up(first_bars, second_bars, args.ticker_a, args.ticker_b)

    first_returns = _daily_returns(_closes_of(first_bars))

    second_returns = _daily_returns(_closes_of(second_bars))

    correlation = _pearson_correlation(first_returns, second_returns)

    result = CorrelationResult(
        ticker_a=args.ticker_a,
        ticker_b=args.ticker_b,
        start=first_bars[0].date,
        end=first_bars[-1].date,
        correlation=correlation,
        trading_days=len(first_bars),
    )

    rendered = result.model_dump_json()

    return rendered


@dataclass(frozen=True)
class ToolDefinition[InputModel: BaseModel]:
    """One tool: its name, its input model, its handler, and how long a result of it keeps."""

    name: str

    description: str

    input_model: type[InputModel]

    handler: Callable[[InputModel, ToolContext], Awaitable[str]]

    ttl_seconds: float

    bucket_seconds: float


TOOL_DEFINITIONS: tuple[ToolDefinition[Any], ...] = (
    ToolDefinition(
        name="get_quote",
        description="Return the latest price and day change for one symbol.",
        input_model=QuoteInput,
        handler=_handle_get_quote,
        ttl_seconds=QUOTE_TTL_SECONDS,
        bucket_seconds=QUOTE_BUCKET_SECONDS,
    ),
    ToolDefinition(
        name="get_price_history",
        description="Return the daily open, high, low, close and volume for one symbol "
        "over a window of dates.",
        input_model=PriceHistoryInput,
        handler=_handle_get_price_history,
        ttl_seconds=DAY_TTL_SECONDS,
        bucket_seconds=DAY_BUCKET_SECONDS,
    ),
    ToolDefinition(
        name="get_fundamentals",
        description="Return the market capitalisation, price-to-earnings ratio and trailing "
        "twelve-month revenue for one symbol.",
        input_model=FundamentalsInput,
        handler=_handle_get_fundamentals,
        ttl_seconds=DAY_TTL_SECONDS,
        bucket_seconds=DAY_BUCKET_SECONDS,
    ),
    ToolDefinition(
        name="get_etf_holdings",
        description="Return the underlying symbols a fund holds and the weight of each.",
        input_model=EtfHoldingsInput,
        handler=_handle_get_etf_holdings,
        ttl_seconds=DAY_TTL_SECONDS,
        bucket_seconds=DAY_BUCKET_SECONDS,
    ),
    ToolDefinition(
        name="get_portfolio",
        description="Return the positions one chat member holds.",
        input_model=PortfolioInput,
        handler=_handle_get_portfolio,
        ttl_seconds=PORTFOLIO_TTL_SECONDS,
        bucket_seconds=DAY_BUCKET_SECONDS,
    ),
    ToolDefinition(
        name="compute_returns",
        description="Return the total percentage return of one symbol between two dates.",
        input_model=ReturnsInput,
        handler=_handle_compute_returns,
        ttl_seconds=DAY_TTL_SECONDS,
        bucket_seconds=DAY_BUCKET_SECONDS,
    ),
    ToolDefinition(
        name="compute_drawdown",
        description="Return the deepest peak-to-trough fall of one symbol between two dates.",
        input_model=DrawdownInput,
        handler=_handle_compute_drawdown,
        ttl_seconds=DAY_TTL_SECONDS,
        bucket_seconds=DAY_BUCKET_SECONDS,
    ),
    ToolDefinition(
        name="compute_correlation",
        description="Return the correlation of two symbols' daily returns between two dates.",
        input_model=CorrelationInput,
        handler=_handle_compute_correlation,
        ttl_seconds=DAY_TTL_SECONDS,
        bucket_seconds=DAY_BUCKET_SECONDS,
    ),
)


def schema_without_unsupported_keywords(schema: JsonValue) -> JsonValue:
    """Return one schema node with every keyword outside the confirmed subset dropped.

    Pydantic emits a ``title`` per model and per field, and a later version may emit more. The
    provider accepts them, so this is not about a request being refused: it is so that one list of
    permitted keywords describes what the schemas actually carry, and a keyword nobody confirmed
    cannot arrive unnoticed.

    Keys inside ``properties`` are field names rather than keywords, so they are kept whatever they
    are called and their values are pruned instead.

    Args:
        schema: One node of a generated schema.

    Returns:
        The node with unsupported keywords removed, recursively.
    """
    if not isinstance(schema, dict):
        return schema

    kept: dict[str, JsonValue] = {}

    for one_key in schema:
        if one_key not in STRICT_SCHEMA_KEYWORDS:
            continue

        one_value = schema[one_key]

        if one_key == "properties" and isinstance(one_value, dict):
            pruned_properties: dict[str, JsonValue] = {}

            for one_name in one_value:
                pruned_properties[one_name] = schema_without_unsupported_keywords(
                    one_value[one_name]
                )

            kept[one_key] = pruned_properties

            continue

        if one_key == "items":
            kept[one_key] = schema_without_unsupported_keywords(one_value)

            continue

        kept[one_key] = one_value

    return kept


def strict_tool_spec(definition: ToolDefinition[Any]) -> ToolSpec:
    """Return the spec the model is offered for one tool, generated from its input model.

    ``extra="forbid"`` is what closes the schema and the absence of defaults is what makes every
    property required. Shape rules strict tool use may not express, such as a symbol's alphabet,
    are validators on this side rather than schema keywords. Keywords outside the confirmed subset
    are dropped on the way out, so what the model is offered and what the subset names are the
    same set.

    Args:
        definition: The tool to describe.

    Returns:
        Its spec, with strict set.
    """
    schema = definition.input_model.model_json_schema()

    pruned_schema = schema_without_unsupported_keywords(schema)

    spec = ToolSpec(
        name=definition.name,
        description=definition.description,
        input_schema=pruned_schema,
        strict=True,
    )

    return spec


def _build_tool_specs(definitions: tuple[ToolDefinition[Any], ...]) -> tuple[ToolSpec, ...]:
    """Return one spec per definition, in the order the registry declares them.

    Args:
        definitions: The registry.

    Returns:
        The specs.
    """
    collected: list[ToolSpec] = []

    for one_definition in definitions:
        collected.append(strict_tool_spec(one_definition))

    specs = tuple(collected)

    return specs


TOOL_SPECS: tuple[ToolSpec, ...] = _build_tool_specs(TOOL_DEFINITIONS)


def _hashed(seed_text: str) -> ArgsHash:
    """Return the validated args hash of one piece of text.

    Args:
        seed_text: The text to hash.

    Returns:
        Its sha256 as a validated hash.
    """
    seed_bytes = seed_text.encode("utf-8")

    digest = hashlib.sha256(seed_bytes).hexdigest()

    args_hash = make_args_hash(digest)

    return args_hash


def _args_hash_of(args: BaseModel) -> ArgsHash:
    """Return the hash the log identifies one argument set by.

    Args:
        args: The validated arguments.

    Returns:
        The sha256 of their canonical rendering, so two equal argument sets hash alike.
    """
    rendered = canonical_json(args)

    args_hash = _hashed(rendered)

    return args_hash


def _unvalidated_args_hash(tool_name: str) -> ArgsHash:
    """Return the hash a call whose arguments never validated is logged under.

    Arguments that did not validate have no canonical rendering in this system, so every refused
    call of one tool shares one hash rather than being hashed from text whose key order is
    whatever the model sent.

    Args:
        tool_name: The tool that was asked for.

    Returns:
        A hash that is the same for every refused call of that tool.
    """
    args_hash = _hashed(f"{UNVALIDATED_ARGS_MARKER}|{tool_name}")

    return args_hash


def _error_outcome(use: ToolUseBlock, args_hash: ArgsHash, message: str) -> ToolOutcome:
    """Return the outcome for a call that could not be answered.

    Args:
        use: The call the model made.
        args_hash: The hash to log it under.
        message: What to tell the model, in one line it can act on.

    Returns:
        An error result and its record, with cache_hit false because nothing was served.
    """
    result = ToolResultBlock(tool_use_id=use.id, content=message, is_error=True)

    record = ToolCallRecord(tool=use.name, args_hash=args_hash, cache_hit=False, as_of_bucket=None)

    outcome = ToolOutcome(result=result, record=record)

    return outcome


class ToolRunner:
    """Runs one turn's tool calls at once and hands them back in the order they were asked."""

    def __init__(self, definitions: tuple[ToolDefinition[Any], ...]) -> None:
        """Index the tools this runner offers.

        Args:
            definitions: The tools, each with a name no other one in this runner uses.

        Raises:
            ValueError: If two definitions share a name.
        """
        self._by_name: dict[str, ToolDefinition[Any]] = {}

        for one_definition in definitions:
            if one_definition.name in self._by_name:
                duplicate_message = f"two tools are both called {one_definition.name}"

                raise ValueError(duplicate_message)

            self._by_name[one_definition.name] = one_definition

    async def run_all(
        self, tool_uses: tuple[ToolUseBlock, ...], ctx: ToolContext
    ) -> tuple[ToolOutcome, ...]:
        """Run every call of one turn concurrently and return the outcomes in input order.

        Input order is the contract, not completion order: the model pairs a result to the call it
        made by position, so the quickest call must not overtake the slowest.

        Args:
            tool_uses: The calls the model made, in the order it made them.
            ctx: The instant, the sources and the cache this turn reads through.

        Returns:
            One outcome per call, in the same order.
        """
        running: list[asyncio.Task[ToolOutcome]] = []

        async with asyncio.TaskGroup() as group:
            for one_use in tool_uses:
                running.append(group.create_task(self._run_one(one_use, ctx)))

        collected: list[ToolOutcome] = []

        for one_task in running:
            collected.append(one_task.result())

        outcomes = tuple(collected)

        return outcomes

    async def _run_one(self, use: ToolUseBlock, ctx: ToolContext) -> ToolOutcome:
        """Run one call, turning every refusal into a result the worker can carry on from.

        Args:
            use: The call the model made.
            ctx: The instant, the sources and the cache.

        Returns:
            The outcome, which is an error result when the tool was unknown, the arguments did not
            validate, or the handler refused.
        """
        definition = self._by_name.get(use.name)

        if definition is None:
            unknown_hash = _unvalidated_args_hash(use.name)

            unknown_message = f"there is no tool called {use.name}"

            return _error_outcome(use, unknown_hash, unknown_message)

        try:
            args = definition.input_model.model_validate(use.input)
        except ValidationError as invalid:
            invalid_hash = _unvalidated_args_hash(use.name)

            invalid_message = f"{use.name} refused these arguments: {invalid}"

            return _error_outcome(use, invalid_hash, invalid_message)

        args_hash = _args_hash_of(args)

        async def run_the_handler() -> str:
            rendered = await definition.handler(args, ctx)

            return rendered

        try:
            as_of_bucket = bucket_index(ctx.as_of, definition.bucket_seconds)

            cached = await ctx.cache.get_or_fetch(
                tool=definition.name,
                args=args,
                as_of=ctx.as_of,
                ttl_seconds=definition.ttl_seconds,
                bucket_seconds=definition.bucket_seconds,
                fetch=run_the_handler,
            )
        except Exception as refusal:
            refusal_message = f"{type(refusal).__name__}: {refusal}"

            return _error_outcome(use, args_hash, refusal_message)

        result = ToolResultBlock(tool_use_id=use.id, content=cached.content, is_error=False)

        record = ToolCallRecord(
            tool=definition.name,
            args_hash=args_hash,
            cache_hit=cached.cache_hit,
            as_of_bucket=as_of_bucket,
        )

        outcome = ToolOutcome(result=result, record=record)

        return outcome
