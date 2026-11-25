"""A market that counts what it was asked and can hold every answer open on the clock.

``FakeMarket`` answers without ever suspending, so two callers of one symbol never overlap and a
test cannot tell a shared fetch from a stored one. This wraps it: each read spends ``latency`` on
the injected clock, announces itself on ``first_read_started`` and is counted, so a test can hold
one fetch open, start a second caller and then say how many reads the source really served.
"""

import asyncio
from datetime import date, datetime

from chatagent.ports.clock import Clock
from chatagent.ports.market_data import Bar, Fundamentals, Holding, MarketData, Quote

__all__ = ["NO_LATENCY", "CountingMarket"]

NO_LATENCY = 0.0


class CountingMarket:
    """Delegates every read to one market, counting the reads and timing them on a clock."""

    def __init__(self, inner: MarketData, clock: Clock, latency_seconds: float) -> None:
        """Wrap one market.

        Args:
            inner: The market that really answers.
            clock: The clock each read's latency is spent on.
            latency_seconds: How long one read takes. ``NO_LATENCY`` never suspends.
        """
        self._inner = inner

        self._clock = clock

        self._latency_seconds = latency_seconds

        self.quote_reads = 0

        self.history_reads = 0

        self.fundamentals_reads = 0

        self.holdings_reads = 0

        self.in_flight = 0

        self.most_in_flight = 0

        self.first_read_started = asyncio.Event()

    def total_reads(self) -> int:
        """Return how many reads of any kind this market has served.

        Returns:
            The sum of the four counters.
        """
        market_reads = self.quote_reads + self.history_reads

        reference_reads = self.fundamentals_reads + self.holdings_reads

        total = market_reads + reference_reads

        return total

    async def _wait_its_turn(self) -> None:
        """Announce one read, spend its latency, and record how many overlapped."""
        self.in_flight = self.in_flight + 1

        if self.in_flight > self.most_in_flight:
            self.most_in_flight = self.in_flight

        self.first_read_started.set()

        try:
            if self._latency_seconds > NO_LATENCY:
                await self._clock.sleep(self._latency_seconds)
        finally:
            self.in_flight = self.in_flight - 1

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Return one quote, counted.

        Args:
            ticker: The symbol to quote.
            as_of: The instant to read as of.

        Returns:
            What the wrapped market returned.
        """
        self.quote_reads = self.quote_reads + 1

        await self._wait_its_turn()

        quote = await self._inner.get_quote(ticker, as_of)

        return quote

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Return one window of bars, counted.

        Args:
            ticker: The symbol to read.
            start: The first date to include.
            end: The last date to include.
            as_of: The instant to read as of.

        Returns:
            What the wrapped market returned.
        """
        self.history_reads = self.history_reads + 1

        await self._wait_its_turn()

        bars = await self._inner.get_price_history(ticker, start, end, as_of)

        return bars

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Return one company's financials, counted.

        Args:
            ticker: The symbol to read.
            as_of: The instant to read as of.

        Returns:
            What the wrapped market returned.
        """
        self.fundamentals_reads = self.fundamentals_reads + 1

        await self._wait_its_turn()

        fundamentals = await self._inner.get_fundamentals(ticker, as_of)

        return fundamentals

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Return one fund's holdings, counted.

        Args:
            etf: The fund's symbol.
            as_of: The instant to read as of.

        Returns:
            What the wrapped market returned.
        """
        self.holdings_reads = self.holdings_reads + 1

        await self._wait_its_turn()

        holdings = await self._inner.get_etf_holdings(etf, as_of)

        return holdings
