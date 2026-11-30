"""The Massive market adapter: real quotes, history, fundamentals and ETF holdings over HTTP.

Massive is the renamed Polygon.io and `api.polygon.io` still answers, which the design note
records with the probes that confirmed it. The key travels in an `Authorization: Bearer` header,
never in a URL, so nothing a client or a proxy logs can carry it.

Two shapes are worth knowing before reading the code. A **quote comes from the daily aggregates**,
not from the snapshot endpoint: a snapshot is always *now*, so it cannot honour `as_of`, and the
live snapshot returns a zeroed `day` outside trading hours, which `Quote.price` rejects for being
non-positive. **ETF holdings need an exact `effective_date`**, because range filters and sorting
on that field answer 400, so the adapter walks back from `as_of` to the most recent date the
endpoint will answer for.

Massive documents no status codes and no `Retry-After`, so the mapping here is from observation
plus defensive handling, and the design note says which part is which.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import cast

import httpx

from chatagent.ports.clock import Clock
from chatagent.ports.market_data import (
    Bar,
    Fundamentals,
    Holding,
    MarketAuthError,
    MarketDataError,
    Quote,
    UnknownTickerError,
    UnsupportedByPlanError,
    normalised_ticker,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "HISTORY_LOOKBACK_DAYS",
    "MASSIVE_RATE_LIMIT_STATUS",
    "MassiveMarket",
]

DEFAULT_BASE_URL = "https://api.massive.com"

DEFAULT_TIMEOUT_SECONDS = 20.0

MASSIVE_RATE_LIMIT_STATUS = 429

MASSIVE_NOT_FOUND_STATUS = 404

MASSIVE_UNAUTHORISED_STATUS = 401

MASSIVE_FORBIDDEN_STATUS = 403

OK_STATUS = 200

SERVER_ERROR_FLOOR = 500

MAX_SERVER_RETRIES = 2

MAX_RATE_LIMIT_RETRIES = 3

DEFAULT_BACKOFF_SECONDS = 1.0

BACKOFF_MULTIPLIER = 2.0

HISTORY_LOOKBACK_DAYS = 10

ETF_WALK_BACK_DAYS = 7

AGGREGATE_LIMIT = 50000

MILLISECONDS_IN_A_SECOND = 1000

PERCENT = 100.0


class MassiveMarket:
    """A `MarketData` reading Massive's REST API, filtered to `as_of` on every path."""

    def __init__(
        self,
        api_key: str,
        clock: Clock,
        http_client: httpx.AsyncClient | None = None,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        """Build a client over one HTTP connection pool.

        Args:
            api_key: The Massive key, sent as a bearer token and never placed in a URL.
            clock: Where a backoff's waiting comes from, so a test can hold time still.
            http_client: The client to use, which a test replaces with a `MockTransport`.
            base_url: The host to call.

        Raises:
            ValueError: If the key is empty, which would otherwise fail on the first call.
        """
        if api_key.strip() == "":
            missing = "the Massive adapter needs an API key"

            raise ValueError(missing)

        self._api_key = api_key

        self._clock = clock

        self._base_url = base_url.rstrip("/")

        self._owns_client = http_client is None

        if http_client is None:
            self._client = httpx.AsyncClient(timeout=DEFAULT_TIMEOUT_SECONDS)
        else:
            self._client = http_client

    async def aclose(self) -> None:
        """Close the connection pool, if this adapter opened it."""
        if self._owns_client:
            await self._client.aclose()

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Return the last close at or before `as_of`, with the change over the day before.

        The daily aggregates answer this rather than the snapshot endpoint, because a snapshot
        carries no date and so cannot be held to `as_of`.

        Args:
            ticker: The symbol to read, in any case.
            as_of: The instant nothing may be newer than.

        Returns:
            The quote.

        Raises:
            UnknownTickerError: If Massive holds no bars for the symbol in the window.
        """
        symbol = normalised_ticker(ticker)

        window_end = as_of.date()

        window_start = window_end - timedelta(days=HISTORY_LOOKBACK_DAYS)

        bars = await self._daily_bars(symbol, window_start, window_end)

        if len(bars) == 0:
            empty = f"Massive returned no bars for {symbol} up to {window_end.isoformat()}"

            raise UnknownTickerError(empty)

        latest = bars[-1]

        change_pct = 0.0

        if len(bars) > 1:
            previous = bars[-2]

            change_pct = ((latest.close - previous.close) / previous.close) * PERCENT

        quote = Quote(
            ticker=symbol,
            price=latest.close,
            change_pct=change_pct,
            as_of=datetime.combine(latest.date, datetime.min.time(), tzinfo=UTC),
        )

        return quote

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Return the daily bars inside a window, oldest first, clamped to `as_of`.

        Args:
            ticker: The symbol to read, in any case.
            start: The first date to include.
            end: The last date to include, before clamping.
            as_of: The instant nothing may be newer than.

        Returns:
            The bars, oldest first.
        """
        symbol = normalised_ticker(ticker)

        clamped_end = end

        if clamped_end > as_of.date():
            clamped_end = as_of.date()

        if clamped_end < start:
            return ()

        bars = await self._daily_bars(symbol, start, clamped_end)

        return bars

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Return what the ticker overview knows, as of the day `as_of` falls on.

        Massive's overview carries a market capitalisation and company details. It carries no
        price-to-earnings ratio and no trailing revenue, and the port allows both to be absent, so
        they are reported absent rather than computed from something that does not mean the same.

        Args:
            ticker: The symbol to read, in any case.
            as_of: The instant nothing may be newer than.

        Returns:
            The fundamentals.

        Raises:
            UnknownTickerError: If Massive holds no such ticker.
            MarketDataError: If the answer carries no market capitalisation to report.
        """
        symbol = normalised_ticker(ticker)

        asked_for = as_of.date().isoformat()

        body = await self._get(f"/v3/reference/tickers/{symbol}", {"date": asked_for}, symbol)

        results_value = body.get("results")

        if not isinstance(results_value, dict):
            shapeless = f"Massive returned no ticker details for {symbol}"

            raise UnknownTickerError(shapeless)

        results = cast(dict[str, object], results_value)

        market_cap = results.get("market_cap")

        if not isinstance(market_cap, int | float) or market_cap <= 0:
            no_cap = f"Massive reported no market capitalisation for {symbol}"

            raise MarketDataError(no_cap)

        fundamentals = Fundamentals(
            ticker=symbol,
            market_cap=float(market_cap),
            pe_ratio=None,
            revenue_ttm=None,
            as_of=as_of,
        )

        return fundamentals

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Return an ETF's constituents as of the most recent date at or before `as_of`.

        The endpoint answers only for an exact `effective_date`, and a date it holds nothing for
        answers 200 with an empty list rather than an error, so a weekend cannot be told from a
        missing ETF without asking again. This walks back a bounded number of days.

        Args:
            etf: The ETF's symbol, in any case.
            as_of: The instant nothing may be newer than.

        Returns:
            The holdings, heaviest first.

        Raises:
            UnknownTickerError: If no date in the window holds any constituent for the symbol.
        """
        symbol = normalised_ticker(etf)

        for one_offset in range(ETF_WALK_BACK_DAYS):
            asked_for = as_of.date() - timedelta(days=one_offset)

            rows = await self._constituents(symbol, asked_for)

            if len(rows) > 0:
                return rows

        nothing = (
            f"Massive holds no constituents for {symbol} in the "
            f"{ETF_WALK_BACK_DAYS} days to {as_of.date().isoformat()}"
        )

        raise UnknownTickerError(nothing)

    async def _constituents(self, symbol: str, effective: date) -> tuple[Holding, ...]:
        """Return one date's constituents, heaviest first, or nothing when the date has none.

        Args:
            symbol: The ETF's symbol.
            effective: The exact date to ask for.

        Returns:
            The holdings.
        """
        parameters = {
            "composite_ticker": symbol,
            "effective_date": effective.isoformat(),
            "limit": str(AGGREGATE_LIMIT),
        }

        body = await self._get("/etf-global/v1/constituents", parameters, symbol)

        rows = body.get("results")

        if not isinstance(rows, list):
            return ()

        listed = cast(list[object], rows)

        collected: list[Holding] = []

        for one_row in listed:
            if not isinstance(one_row, dict):
                continue

            row_fields = cast(dict[str, object], one_row)

            held = row_fields.get("constituent_ticker")

            weight = row_fields.get("weight")

            if not isinstance(held, str):
                continue

            if not isinstance(weight, int | float):
                continue

            if weight <= 0:
                continue

            accepted = _ticker_the_domain_accepts(held)

            if accepted is None:
                continue

            collected.append(Holding(ticker=accepted, weight=float(weight)))

        collected.sort(key=_weight_of, reverse=True)

        return tuple(collected)

    async def _daily_bars(self, symbol: str, start: date, end: date) -> tuple[Bar, ...]:
        """Return the daily bars Massive holds in a window, oldest first.

        Args:
            symbol: The symbol to read.
            start: The first date.
            end: The last date.

        Returns:
            The bars.
        """
        path = f"/v2/aggs/ticker/{symbol}/range/1/day/{start.isoformat()}/{end.isoformat()}"

        parameters = {"adjusted": "true", "sort": "asc", "limit": str(AGGREGATE_LIMIT)}

        body = await self._get(path, parameters, symbol)

        rows = body.get("results")

        if not isinstance(rows, list):
            return ()

        listed = cast(list[object], rows)

        collected: list[Bar] = []

        for one_row in listed:
            one_bar = _bar_from(one_row, end)

            if one_bar is None:
                continue

            collected.append(one_bar)

        return tuple(collected)

    async def _get(self, path: str, parameters: dict[str, str], symbol: str) -> dict[str, object]:
        """Make one GET, retrying what is worth retrying, and map every refusal to a port error.

        Args:
            path: The path to call, with no query string.
            parameters: The query parameters, which never include the key.
            symbol: The symbol being read, named in any error.

        Returns:
            The decoded body.

        Raises:
            MarketAuthError: On 401 or 403, which no retry fixes.
            UnknownTickerError: On 404.
            UnsupportedByPlanError: On a 403 that names the plan.
            MarketDataError: On a rate limit or a server error that outlived its retries.
        """
        url = f"{self._base_url}{path}"

        headers = {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}

        server_attempts = 0

        rate_limit_attempts = 0

        backoff = DEFAULT_BACKOFF_SECONDS

        while True:
            response = await self._client.get(url, params=parameters, headers=headers)

            status = response.status_code

            if status == MASSIVE_NOT_FOUND_STATUS:
                unknown = f"Massive holds no data for {symbol}"

                raise UnknownTickerError(unknown)

            if status == MASSIVE_UNAUTHORISED_STATUS:
                refused = "Massive refused the API key"

                raise MarketAuthError(refused)

            if status == MASSIVE_FORBIDDEN_STATUS:
                raise _forbidden_error(response.text, symbol)

            if status == MASSIVE_RATE_LIMIT_STATUS:
                if rate_limit_attempts >= MAX_RATE_LIMIT_RETRIES:
                    throttled = f"Massive kept rate limiting the read of {symbol}"

                    raise MarketDataError(throttled)

                rate_limit_attempts = rate_limit_attempts + 1

                waited = _retry_after_of(response, backoff)

                await self._clock.sleep(waited)

                backoff = backoff * BACKOFF_MULTIPLIER

                continue

            if status >= SERVER_ERROR_FLOOR:
                if server_attempts >= MAX_SERVER_RETRIES:
                    broken = f"Massive failed {MAX_SERVER_RETRIES + 1} times reading {symbol}"

                    raise MarketDataError(broken)

                server_attempts = server_attempts + 1

                await self._clock.sleep(backoff)

                backoff = backoff * BACKOFF_MULTIPLIER

                continue

            if status != OK_STATUS:
                odd = f"Massive answered {status} reading {symbol}"

                raise MarketDataError(odd)

            decoded = response.json()

            if not isinstance(decoded, dict):
                shapeless = f"Massive answered with no object reading {symbol}"

                raise MarketDataError(shapeless)

            body = cast(dict[str, object], decoded)

            return body


def _ticker_the_domain_accepts(raw: str) -> str | None:
    """Return one constituent symbol the domain will take, or None when it will not.

    Real constituent lists carry share-class rows written with a space, such as `BF B` for
    Brown-Forman's B shares, and `normalised_ticker` refuses a space. Found live against SPY: the
    first such row raised out of the whole call, so one odd line cost the other five hundred
    holdings. Skipping it loses that row and keeps the rest, which the known-limits note records.

    Args:
        raw: The symbol as the source wrote it.

    Returns:
        The normalised symbol, or None when the domain refuses it.
    """
    try:
        accepted = normalised_ticker(raw)
    except ValueError:
        return None

    return accepted


def _weight_of(holding: Holding) -> float:
    """Return one holding's weight, so a sort has a named key rather than a lambda.

    Args:
        holding: The holding.

    Returns:
        Its weight.
    """
    return holding.weight


def _forbidden_error(body_text: str, symbol: str) -> MarketDataError:
    """Return the error a 403 means: a plan limit when it says so, otherwise a key refusal.

    Massive documents neither case, so this reads the body for the word it uses when a plan is
    the reason. A reader has to be able to tell "this plan may not read that" from "this key is
    wrong", because only one of them is worth changing the question over.

    Args:
        body_text: The response body.
        symbol: The symbol being read.

    Returns:
        The error to raise.
    """
    lowered = body_text.lower()

    if "not entitled" in lowered or "upgrade" in lowered or "plan" in lowered:
        return UnsupportedByPlanError(f"this Massive plan may not read {symbol}")

    return MarketAuthError(f"Massive refused the API key reading {symbol}")


def _retry_after_of(response: httpx.Response, fallback: float) -> float:
    """Return how long a 429 asked to wait, or the caller's backoff when it did not say.

    Massive documents no `Retry-After`, so the header is honoured when it appears and the backoff
    stands in when it does not.

    Args:
        response: The throttled response.
        fallback: What to wait when the header is absent or unreadable.

    Returns:
        Seconds to wait.
    """
    asked = response.headers.get("Retry-After")

    if asked is None:
        return fallback

    try:
        seconds = float(asked)
    except ValueError:
        return fallback

    if seconds <= 0:
        return fallback

    return seconds


def _bar_from(row: object, latest_allowed: date) -> Bar | None:
    """Return one aggregate row as a `Bar`, or None when it is unusable or too new.

    Args:
        row: One item of the `results` array.
        latest_allowed: The last date a bar may carry.

    Returns:
        The bar, or None.
    """
    if not isinstance(row, dict):
        return None

    fields = cast(dict[str, object], row)

    stamp = fields.get("t")

    if not isinstance(stamp, int | float):
        return None

    bar_date = datetime.fromtimestamp(stamp / MILLISECONDS_IN_A_SECOND, tz=UTC).date()

    if bar_date > latest_allowed:
        return None

    opened = _positive_number(fields.get("o"))

    high = _positive_number(fields.get("h"))

    low = _positive_number(fields.get("l"))

    closed = _positive_number(fields.get("c"))

    if opened is None or high is None or low is None or closed is None:
        return None

    volume = fields.get("v")

    if not isinstance(volume, int | float):
        return None

    if volume < 0:
        return None

    bar = Bar(
        date=bar_date,
        open=opened,
        high=high,
        low=low,
        close=closed,
        volume=int(volume),
    )

    return bar


def _positive_number(value: object) -> float | None:
    """Return one field as a positive float, or None when it is missing, wrong or not positive.

    Every price on a `Bar` must be greater than zero, and Massive's zeroed fields outside trading
    hours are exactly what that rule is for: a bar built from them would be refused by the model
    rather than skipped here, which turns a quiet gap in the data into a failed answer.

    Args:
        value: The raw field.

    Returns:
        The number, or None.
    """
    if not isinstance(value, int | float):
        return None

    if value <= 0:
        return None

    return float(value)
