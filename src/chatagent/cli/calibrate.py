"""Measure what a live worker run really costs, and print the budgets that follow from it.

Twelve runs, four per cost class, every tool touched at least once, through the real model and the
real market. A budget guessed from nothing is the thing most likely to cut off a correct answer,
so this measures first and applies a stated rule second: the wall budget is the p95 doubled and
rounded up, with a floor per class, and the hedge threshold is the p95 of the quick runs.

The market is **Massive**, not the fixture, because a fixture answers instantly and a real one
does not: a budget calibrated against the fixture would be a budget for a run that never happens.
Both wrappers here record rather than change, so the run they measure is the run that ships.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import pathlib
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime

from chatagent.adapters.clock_real import RealClock
from chatagent.adapters.ids_real import UuidGen
from chatagent.adapters.market_fake import FakePortfolios
from chatagent.adapters.market_massive import MassiveMarket
from chatagent.adapters.model_anthropic import AnthropicModelClient
from chatagent.domain.ids import (
    make_chat_id,
    make_request_id,
    make_revision,
    make_worker_id,
)
from chatagent.domain.requests import CostClass, RequestSpec
from chatagent.ports.clock import Clock
from chatagent.ports.market_data import Bar, Fundamentals, Holding, Quote
from chatagent.ports.model import ModelRequest, ModelResponse
from chatagent.workers.cache import ToolCache
from chatagent.workers.tools import TOOL_DEFINITIONS, ToolRunner
from chatagent.workers.worker import Worker, WorkerAnswer, WorkerConfig, WorkerJob

EXIT_OK = 0

EXIT_NO_KEY = 2

REPORT_PATH = pathlib.Path(".reports/calibration-live.md")

CALIBRATION_AS_OF = datetime(2026, 1, 5, tzinfo=UTC)

ANTHROPIC_KEY_VARIABLE = "ANTHROPIC_API_KEY"

MASSIVE_KEY_VARIABLE = "MASSIVE_API_KEY"

P95 = 0.95

WALL_MULTIPLIER = 2.0

WALL_FLOORS: dict[str, float] = {"quick": 20.0, "medium": 45.0, "deep": 120.0}

HEDGE_FLOOR_SECONDS = 5.0

A_MEMBER = "alice"
"""The member the portfolio questions name.

`get_portfolio` takes a `user_id`, so "what do I hold?" gave the model nothing to pass and it
answered in one turn without calling the tool -- which left one of the eight tools untouched and
the run measuring nothing. A question has to name somebody for that tool to be reachable at all.
"""

EVERY_QUESTION: tuple[tuple[CostClass, str, tuple[str, ...]], ...] = (
    ("quick", "what is NVDA trading at?", ("NVDA",)),
    ("quick", "how big is MSFT by market cap?", ("MSFT",)),
    ("quick", "what positions does alice hold?", ()),
    ("quick", "what is inside QQQ?", ("QQQ",)),
    ("medium", "show me NVDA's daily prices for December 2025", ("NVDA",)),
    ("medium", "what was AAPL's return over 2025?", ("AAPL",)),
    ("medium", "what was the worst drawdown in AMD during 2025?", ("AMD",)),
    ("medium", "how correlated were NVDA and AMD in 2025?", ("NVDA", "AMD")),
    ("deep", "how much NVDA is alice exposed to through her funds?", ("NVDA", "QQQ")),
    (
        "deep",
        "compare NVDA and AMD over 2025 on return and drawdown, and say which was steadier",
        ("NVDA", "AMD"),
    ),
    (
        "deep",
        "look at alice's portfolio and tell me which holding hurt her most in 2025",
        ("NVDA", "AAPL", "QQQ"),
    ),
    (
        "deep",
        "is MSFT or AAPL the better business right now, on fundamentals and on 2025 performance?",
        ("MSFT", "AAPL"),
    ),
)


@dataclass(frozen=True)
class RunMeasurement:
    """What one live run cost."""

    cost_class: str

    question: str

    turns: int

    input_tokens: int

    output_tokens: int

    wall_seconds: float

    tool_calls: int

    tools: tuple[str, ...]

    market_seconds: float

    answered: bool


class CountingModel:
    """Wraps a model client and counts the turns and tokens one run spends.

    A plain class rather than a dataclass: every dataclass under `src/` is held frozen by
    `test_conventions.py`, because the code passes them around assuming they cannot change, and a
    counter has to change.
    """

    def __init__(self, inner: AnthropicModelClient) -> None:
        """Hold the client to pass calls through to.

        Args:
            inner: The real client.
        """
        self.inner = inner

        self.turns = 0

        self.input_tokens = 0

        self.output_tokens = 0

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Make one call and record what it cost.

        Args:
            request: The request to pass straight through.

        Returns:
            Whatever the real client answered.
        """
        answered = await self.inner.create(request)

        self.turns = self.turns + 1

        self.input_tokens = self.input_tokens + answered.input_tokens

        self.output_tokens = self.output_tokens + answered.output_tokens

        return answered

    def reset(self) -> None:
        """Forget the previous run's figures."""
        self.turns = 0

        self.input_tokens = 0

        self.output_tokens = 0


class TimingMarket:
    """Wraps a market and records how long its calls take, which is the tool latency.

    Time comes from the injected `Clock` rather than from `time.monotonic`, which the conventions
    test bans outside the adapters: a wrapper that measures the system is still part of it.
    """

    def __init__(self, inner: MassiveMarket, clock: Clock) -> None:
        """Hold the market to time and the clock to time it by.

        Args:
            inner: The real market.
            clock: Where elapsed time is read from.
        """
        self.inner = inner

        self.clock = clock

        self.seconds = 0.0

        self.calls: list[str] = []

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Time one quote.

        Args:
            ticker: The symbol.
            as_of: The instant nothing may be newer than.

        Returns:
            The quote.
        """
        started = self.clock.now()

        answered = await self.inner.get_quote(ticker, as_of)

        self._record("get_quote", started)

        return answered

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Time one history read.

        Args:
            ticker: The symbol.
            start: The first date.
            end: The last date.
            as_of: The instant nothing may be newer than.

        Returns:
            The bars.
        """
        started = self.clock.now()

        answered = await self.inner.get_price_history(ticker, start, end, as_of)

        self._record("get_price_history", started)

        return answered

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Time one fundamentals read.

        Args:
            ticker: The symbol.
            as_of: The instant nothing may be newer than.

        Returns:
            The fundamentals.
        """
        started = self.clock.now()

        answered = await self.inner.get_fundamentals(ticker, as_of)

        self._record("get_fundamentals", started)

        return answered

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Time one holdings read.

        Args:
            etf: The fund's symbol.
            as_of: The instant nothing may be newer than.

        Returns:
            The holdings.
        """
        started = self.clock.now()

        answered = await self.inner.get_etf_holdings(etf, as_of)

        self._record("get_etf_holdings", started)

        return answered

    def reset(self) -> None:
        """Forget the previous run's figures."""
        self.seconds = 0.0

        self.calls = []

    def _record(self, name: str, started: datetime) -> None:
        """Add one call's latency.

        Args:
            name: The method called.
            started: When it started, read from the clock.
        """
        elapsed = (self.clock.now() - started).total_seconds()

        self.seconds = self.seconds + elapsed

        self.calls.append(name)


def _no_steer(revision: object) -> None:
    """Accept a steer and do nothing, because a calibration run has nobody to steer it.

    Args:
        revision: The revision the worker reached.
    """
    return None


def percentile(values: list[float], fraction: float) -> float:
    """Return the value at one fraction through a sorted list, by nearest rank.

    Twelve runs is too few for interpolation to mean anything, so this takes the nearest rank,
    which is the figure the report quotes and the rule is applied to.

    Args:
        values: The measurements.
        fraction: Where to look, between zero and one.

    Returns:
        The value, or zero when there are none.
    """
    if len(values) == 0:
        return 0.0

    ordered = sorted(values)

    position = math.ceil(fraction * len(ordered)) - 1

    if position < 0:
        position = 0

    if position >= len(ordered):
        position = len(ordered) - 1

    return ordered[position]


def wall_budget_for(cost_class: str, measured_p95: float) -> float:
    """Return the wall budget one class gets: the p95 doubled and rounded up, above its floor.

    Args:
        cost_class: The class.
        measured_p95: Its measured p95 wall time.

    Returns:
        The budget in seconds.
    """
    doubled = measured_p95 * WALL_MULTIPLIER

    rounded = float(math.ceil(doubled))

    floor = WALL_FLOORS[cost_class]

    if rounded < floor:
        return floor

    return rounded


async def run_one(
    worker: Worker,
    worker_clock: Clock,
    counting: CountingModel,
    timing: TimingMarket,
    index: int,
    cost_class: CostClass,
    question: str,
    tickers: tuple[str, ...],
) -> RunMeasurement:
    """Run one question live and return what it cost.

    The tools are read off the worker's own `tool_calls`, not off the market wrapper. The wrapper
    sees only the four market reads, so `get_portfolio` and the three `compute_*` tools were
    invisible to it and two runs reported "no tools" while the worker had called some. The
    wrapper's figure stays, as the **market** latency it really is.

    Args:
        worker: The worker under measurement.
        worker_clock: Where the elapsed time is read from.
        counting: The model wrapper to read turns and tokens from.
        timing: The market wrapper to read tool latency from.
        index: Which run this is, so ids differ.
        cost_class: The class to run under.
        question: What to ask.
        tickers: The symbols the question names.

    Returns:
        The measurement.
    """
    counting.reset()

    timing.reset()

    spec = RequestSpec(
        question=question, tickers=tickers, as_of=CALIBRATION_AS_OF, cost_class=cost_class
    )

    job = WorkerJob(
        chat_id=make_chat_id("chat-calibration"),
        request_id=make_request_id(f"req-cal-{index}"),
        worker_id=make_worker_id(f"wrk-cal-{index}"),
        revision=make_revision(1),
        spec=spec,
        recent_messages=(),
        steer_applied=_no_steer,
    )

    started = worker_clock.now()

    reported = await worker.run(job)

    elapsed = (worker_clock.now() - started).total_seconds()

    named: set[str] = set()

    call_count = 0

    if isinstance(reported, WorkerAnswer):
        for one_call in reported.tool_calls:
            named.add(one_call.tool)

            call_count = call_count + 1

    tools_used = tuple(sorted(named))

    measured = RunMeasurement(
        cost_class=cost_class,
        question=question,
        turns=counting.turns,
        input_tokens=counting.input_tokens,
        output_tokens=counting.output_tokens,
        wall_seconds=round(elapsed, 2),
        tool_calls=call_count,
        tools=tools_used,
        market_seconds=round(timing.seconds, 2),
        answered=isinstance(reported, WorkerAnswer),
    )

    return measured


def render_report(runs: list[RunMeasurement], model_name: str) -> str:
    """Return the calibration report.

    Args:
        runs: Every measurement.
        model_name: The model the runs went through.

    Returns:
        The report, as markdown.
    """
    lines: list[str] = []

    lines.append("# Wall-clock and hedge calibration from 12 live worker runs")

    lines.append("")

    lines.append(
        f"Model: `{model_name}`. Market data: **MassiveMarket**, the real API. "
        f"As of {CALIBRATION_AS_OF.date().isoformat()}."
    )

    lines.append("")

    lines.append(
        "The market is the real one on purpose: a fixture answers instantly, so a budget "
        "calibrated against it would be a budget for a run that never happens."
    )

    lines.append("")

    lines.append("## The runs")

    lines.append("")

    lines.append(
        "| class | turns | tokens in | tokens out | wall s | market s | tool calls | tools |"
    )

    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")

    for one_run in runs:
        tools_text = ", ".join(one_run.tools)

        if tools_text == "":
            tools_text = "(none)"

        lines.append(
            f"| {one_run.cost_class} | {one_run.turns} | {one_run.input_tokens} | "
            f"{one_run.output_tokens} | {one_run.wall_seconds} | {one_run.market_seconds} | "
            f"{one_run.tool_calls} | {tools_text} |"
        )

    lines.append("")

    answered = 0

    for one_run in runs:
        if one_run.answered:
            answered = answered + 1

    lines.append(f"{answered} of {len(runs)} runs answered.")

    lines.append("")

    lines.append("## The p95, and what the rule gives")

    lines.append("")

    lines.append("| class | p95 wall s | p95 x 2, rounded up | floor | budget applied |")

    lines.append("| --- | --- | --- | --- | --- |")

    quick_walls: list[float] = []

    for one_class in ("quick", "medium", "deep"):
        walls: list[float] = []

        for one_run in runs:
            if one_run.cost_class == one_class:
                walls.append(one_run.wall_seconds)

        if one_class == "quick":
            quick_walls = walls

        measured = percentile(walls, P95)

        doubled = float(math.ceil(measured * WALL_MULTIPLIER))

        applied = wall_budget_for(one_class, measured)

        lines.append(
            f"| {one_class} | {measured:.2f} | {doubled:.0f} | "
            f"{WALL_FLOORS[one_class]:.0f} | **{applied:.0f}** |"
        )

    lines.append("")

    quick_p95 = percentile(quick_walls, P95)

    hedge = quick_p95

    if hedge < HEDGE_FLOOR_SECONDS:
        hedge = HEDGE_FLOOR_SECONDS

    lines.append(
        f"`hedge_after_s` = the p95 wall time of the quick runs, {quick_p95:.2f} s, "
        f"floored at {HEDGE_FLOOR_SECONDS:.0f} s: **{hedge:.1f} s**."
    )

    lines.append("")

    lines.append("## Tools touched")

    lines.append("")

    every_tool: set[str] = set()

    for one_run in runs:
        for one_tool in one_run.tools:
            every_tool.add(one_tool)

    lines.append(", ".join(f"`{one}`" for one in sorted(every_tool)))

    lines.append("")

    joined = "\n".join(lines)

    return joined


async def calibrate() -> tuple[int, str]:
    """Run every question live and return the exit code and the report.

    Returns:
        The exit code and the report.
    """
    anthropic_key = os.environ.get(ANTHROPIC_KEY_VARIABLE, "")

    massive_key = os.environ.get(MASSIVE_KEY_VARIABLE, "")

    if anthropic_key.strip() == "" or massive_key.strip() == "":
        missing = f"calibration needs both {ANTHROPIC_KEY_VARIABLE} and {MASSIVE_KEY_VARIABLE} set"

        return (EXIT_NO_KEY, missing)

    clock = RealClock()

    ids = UuidGen(clock)

    model = AnthropicModelClient(anthropic_key)

    counting = CountingModel(model)

    market = MassiveMarket(massive_key, clock)

    timing = TimingMarket(market, clock)

    config = WorkerConfig()

    worker = Worker(
        counting,
        ToolRunner(TOOL_DEFINITIONS),
        timing,
        FakePortfolios(),
        ToolCache(clock),
        clock,
        ids,
        config,
    )

    runs: list[RunMeasurement] = []

    for one_index in range(len(EVERY_QUESTION)):
        one_class, one_question, one_tickers = EVERY_QUESTION[one_index]

        measured = await run_one(
            worker, clock, counting, timing, one_index, one_class, one_question, one_tickers
        )

        runs.append(measured)

        print(
            f"{one_index + 1:2d}/12 {one_class:6s} {measured.wall_seconds:6.2f}s "
            f"turns={measured.turns} tools={len(measured.tools)}",
            flush=True,
        )

    await market.aclose()

    report = render_report(runs, config.model)

    return (EXIT_OK, report)


def parse_arguments(argv: tuple[str, ...]) -> argparse.Namespace:
    """Return the parsed options.

    Args:
        argv: The arguments, without the program name.

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(
        prog="calibrate",
        description="Measure live worker runs and print the budgets they imply.",
    )

    options = parser.parse_args(argv)

    return options


def main() -> int:
    """Run the calibration and write its report.

    Returns:
        The process exit code.
    """
    parse_arguments(tuple(sys.argv[1:]))

    code, report = asyncio.run(calibrate())

    print(report)

    if code == EXIT_OK:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

        REPORT_PATH.write_text(report + "\n", encoding="utf-8")

    return code


if __name__ == "__main__":
    raise SystemExit(main())
