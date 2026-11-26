"""The eight tools: their pinned schemas, their refusals, and arithmetic checked by hand."""

import ast
import asyncio
import json
import pathlib
from datetime import UTC, date, datetime, timedelta
from typing import Any, cast

import pytest
from pydantic import JsonValue

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.market_fake import FakeMarket, FakePortfolios
from chatagent.domain.ids import UserId
from chatagent.ports.market_data import (
    Bar,
    Fundamentals,
    Holding,
    MarketData,
    PortfolioSource,
    Position,
    Quote,
    UnknownTickerError,
)
from chatagent.ports.model import STRICT_SCHEMA_KEYWORDS, ToolSpec, ToolUseBlock
from chatagent.workers import cache as cache_module
from chatagent.workers import tools as tools_module
from chatagent.workers.cache import ToolCache
from chatagent.workers.tools import (
    QUOTE_BUCKET_SECONDS,
    TOOL_DEFINITIONS,
    TOOL_SPECS,
    ToolContext,
    ToolDefinition,
    ToolRunner,
    schema_without_unsupported_keywords,
)
from tests.builders import make_tool_use_block

AS_OF = datetime(2024, 6, 14, 21, 0, tzinfo=UTC)

CLOCK_START = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

A_WINDOW_START = "2024-06-03"

A_WINDOW_END = "2024-06-14"

GOLDEN_DIRECTORY = "golden"

EXPECTED_TOOL_NAMES = (
    "get_quote",
    "get_price_history",
    "get_fundamentals",
    "get_etf_holdings",
    "get_portfolio",
    "compute_returns",
    "compute_drawdown",
    "compute_correlation",
)

FORBIDDEN_CALL_NAMES = ["eval", "exec", "compile", "__import__", "literal_eval"]

FORBIDDEN_FIELD_NAMES = ["expression", "expr", "formula", "code", "query"]

CONCURRENT_CALLERS = 50

RISING_ROWS = (("2024-01-02", 100.0), ("2024-01-03", 150.0))

FOUR_DAY_ROWS = (
    ("2024-01-02", 100.0),
    ("2024-01-03", 150.0),
    ("2024-01-04", 112.5),
    ("2024-01-05", 168.75),
)

PARTNER_ROWS = (
    ("2024-01-02", 80.0),
    ("2024-01-03", 100.0),
    ("2024-01-04", 125.0),
    ("2024-01-05", 62.5),
)

FIVE_DAY_ROWS = (
    ("2024-01-02", 100.0),
    ("2024-01-03", 150.0),
    ("2024-01-04", 112.5),
    ("2024-01-05", 168.75),
    ("2024-01-08", 160.0),
)

MISALIGNED_ROWS = (
    ("2024-01-02", 80.0),
    ("2024-01-03", 100.0),
    ("2024-01-04", 125.0),
    ("2024-01-08", 62.5),
)

FLAT_ROWS = (
    ("2024-01-02", 100.0),
    ("2024-01-03", 100.0),
    ("2024-01-04", 100.0),
    ("2024-01-05", 100.0),
)

TWICE_AS_DEEP_ROWS = (
    ("2024-01-02", 100.0),
    ("2024-01-03", 50.0),
    ("2024-01-04", 100.0),
    ("2024-01-05", 50.0),
)

LITERAL_WINDOW_START = "2024-01-02"

LITERAL_WINDOW_END = "2024-01-08"

LITERAL_SERIES: dict[str, tuple[tuple[str, float], ...]] = {
    "AAPL": FOUR_DAY_ROWS,
    "AMD": PARTNER_ROWS,
    "MSFT": FIVE_DAY_ROWS,
    "NVDA": RISING_ROWS,
    "TSM": MISALIGNED_ROWS,
    "INTC": FLAT_ROWS,
    "CSCO": TWICE_AS_DEEP_ROWS,
}


def literal_bar(date_text: str, close: float) -> Bar:
    """Return a bar whose four prices are one hand-chosen close.

    This is the one place a Bar's fields are named in this file. ``tests/builders.py`` does now
    carry a ``make_bar``; swapping this helper for it is a tidy-up nobody has done yet.
    """
    bar = Bar(
        date=date.fromisoformat(date_text),
        open=close,
        high=close,
        low=close,
        close=close,
        volume=0,
    )

    return bar


class LiteralMarket:
    """Hand-written closes, so a computation can be checked against arithmetic and not itself.

    It honours the window it is asked for and deliberately ignores ``as_of``: the as_of rule is
    ``FakeMarket``'s promise and is tested there, while this double exists for the numbers alone.
    """

    def __init__(self, series: dict[str, tuple[tuple[str, float], ...]]) -> None:
        """Hold the series and start the call count at zero."""
        self.series = series

        self.history_calls = 0

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Refuse: this double serves history only."""
        raise NotImplementedError

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Return the hand-written bars that fall inside the window."""
        self.history_calls = self.history_calls + 1

        if ticker not in self.series:
            raise UnknownTickerError(f"no literal series for {ticker}")

        collected: list[Bar] = []

        for date_text, close in self.series[ticker]:
            one_bar = literal_bar(date_text, close)

            if one_bar.date < start:
                continue

            if one_bar.date > end:
                continue

            collected.append(one_bar)

        bars = tuple(collected)

        return bars

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Refuse: this double serves history only."""
        raise NotImplementedError

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Refuse: this double serves history only."""
        raise NotImplementedError


class CountingMarket:
    """A real fake market with a call count on every reading, for the fetched-once claims."""

    def __init__(self, inner: MarketData) -> None:
        """Wrap one market and start every count at zero."""
        self.inner = inner

        self.quote_calls = 0

        self.history_calls = 0

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Count the call and pass it on."""
        self.quote_calls = self.quote_calls + 1

        quote = await self.inner.get_quote(ticker, as_of)

        return quote

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Count the call and pass it on."""
        self.history_calls = self.history_calls + 1

        bars = await self.inner.get_price_history(ticker, start, end, as_of)

        return bars

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Pass the call on."""
        fundamentals = await self.inner.get_fundamentals(ticker, as_of)

        return fundamentals

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Pass the call on."""
        holdings = await self.inner.get_etf_holdings(etf, as_of)

        return holdings


class GatedMarket:
    """A market where every reading waits for the test to release that symbol."""

    def __init__(self, series: dict[str, tuple[tuple[str, float], ...]]) -> None:
        """Hold the series, one gate per symbol in it, and the order the readings finished in."""
        self.inner = LiteralMarket(series)

        self.gates: dict[str, asyncio.Event] = {}

        self.finished: list[str] = []

        for one_ticker in series:
            self.gates[one_ticker] = asyncio.Event()

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Refuse: this double serves history only."""
        raise NotImplementedError

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Wait for this symbol's gate, then return its hand-written bars."""
        await self.gates[ticker].wait()

        bars = await self.inner.get_price_history(ticker, start, end, as_of)

        self.finished.append(ticker)

        return bars

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Refuse: this double serves history only."""
        raise NotImplementedError

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Refuse: this double serves history only."""
        raise NotImplementedError


class BrokenMarket:
    """A market that breaks the way a real one breaks: in the middle, with a bug."""

    async def get_quote(self, ticker: str, as_of: datetime) -> Quote:
        """Raise the kind of error no tool declares."""
        raise RuntimeError("the socket went away")

    async def get_price_history(
        self, ticker: str, start: date, end: date, as_of: datetime
    ) -> tuple[Bar, ...]:
        """Raise the kind of error no tool declares."""
        raise RuntimeError("the socket went away")

    async def get_fundamentals(self, ticker: str, as_of: datetime) -> Fundamentals:
        """Raise the kind of error no tool declares."""
        raise RuntimeError("the socket went away")

    async def get_etf_holdings(self, etf: str, as_of: datetime) -> tuple[Holding, ...]:
        """Raise the kind of error no tool declares."""
        raise RuntimeError("the socket went away")


class EmptyPortfolios:
    """A portfolio source where everyone holds nothing, for the empty-answer shape."""

    async def get_portfolio(self, user_id: UserId) -> tuple[Position, ...]:
        """Return no positions at all."""
        nothing: tuple[Position, ...] = ()

        return nothing


def context_on(market: MarketData, portfolios: PortfolioSource, clock: FakeClock) -> ToolContext:
    """Return a context over one market, one portfolio source and one clock, on a fresh cache."""
    built = ToolContext(as_of=AS_OF, market=market, portfolios=portfolios, cache=ToolCache(clock))

    return built


def context_over(market: MarketData, portfolios: PortfolioSource) -> ToolContext:
    """Return a context over one market and one portfolio source, on a clock nothing advances."""
    built = context_on(market, portfolios, FakeClock(CLOCK_START))

    return built


def fake_context() -> ToolContext:
    """Return a context over the deterministic fake market and the demo portfolios."""
    built = context_over(FakeMarket(), FakePortfolios())

    return built


def use_of(name: str, arguments: JsonValue, use_id: str) -> ToolUseBlock:
    """Return one tool call as the model would have made it."""
    block = make_tool_use_block(id=use_id, name=name, input=arguments)

    return block


async def run_one(ctx: ToolContext, name: str, arguments: JsonValue) -> tools_module.ToolOutcome:
    """Run one tool call through the whole runner and return its outcome."""
    runner = ToolRunner(TOOL_DEFINITIONS)

    outcomes = await runner.run_all((use_of(name, arguments, "use_1"),), ctx)

    one_outcome = outcomes[0]

    return one_outcome


def payload_of(outcome: tools_module.ToolOutcome) -> Any:
    """Return a tool result's JSON content, parsed."""
    parsed = json.loads(outcome.result.content)

    return parsed


def read_golden_spec(name: str) -> Any:
    """Return one recorded tool spec, read from ``tests/golden``."""
    tests_root = pathlib.Path(__file__).parents[2]

    golden_file = tests_root / GOLDEN_DIRECTORY / f"tool_spec_{name}.json"

    golden_text = golden_file.read_text(encoding="utf-8")

    recorded = json.loads(golden_text)

    return recorded


def spec_named(name: str) -> ToolSpec:
    """Return the built spec for one tool."""
    for one_spec in TOOL_SPECS:
        if one_spec.name == name:
            return one_spec

    raise AssertionError(name)


def test_the_registry_holds_exactly_the_eight_tools_the_spec_names() -> None:
    """A ninth tool, or a missing one, changes what the model can do and must be deliberate."""
    built_names: list[str] = []

    for one_definition in TOOL_DEFINITIONS:
        built_names.append(one_definition.name)

    assert tuple(built_names) == EXPECTED_TOOL_NAMES

    assert len(TOOL_SPECS) == len(EXPECTED_TOOL_NAMES)


@pytest.mark.parametrize("name", EXPECTED_TOOL_NAMES)
def test_each_tools_spec_matches_its_golden_file(name: str) -> None:
    """The schema is what the model is constrained by, so it is pinned byte for byte."""
    built = json.loads(spec_named(name).model_dump_json())

    recorded = read_golden_spec(name)

    assert built == recorded


TOOL_SCHEMA_KEYWORDS_ALLOWED: frozenset[str] = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "description",
    }
)
"""Every JSON Schema keyword a generated tool schema may carry.

Every one is in the subset part 5.1 confirmed, which lives in ``chatagent.ports.model``, and the
test below holds this set inside that one so the two cannot drift apart. ``title`` used to be an
allowed exception; ``strict_tool_spec`` now drops it along with anything else outside the subset,
so the set the schemas carry and the set the provider documents are the same.
"""


ANNOTATIONS_ALLOWED_BEYOND_THE_CONFIRMED_SUBSET: frozenset[str] = frozenset()
"""Keywords this schema emits that part 5.1's confirmed subset does not name."""


STRUCTURAL_KEYWORDS = frozenset({"$ref", "$defs", "anyOf", "allOf", "oneOf", "not"})
"""Keywords that carry a schema's shape, so dropping one changes what it means."""


@pytest.mark.parametrize("name", EXPECTED_TOOL_NAMES)
def test_no_generated_schema_carries_a_keyword_the_prune_would_gut(name: str) -> None:
    """The prune drops what is outside the subset, which is safe only while nothing structural is.

    Every tool input today is a flat model of annotated strings, so pydantic emits none of these.
    An optional field, an enum or a nested model would emit `$ref`, `anyOf` or `$defs`, and the
    prune would drop them and leave a schema that validates nothing - the keyword allow-list test
    cannot notice, because fewer keywords always passes it. This is the guard that notices.
    """
    schema = spec_named(name).input_schema

    found: list[str] = []

    collect_tool_schema_keywords(schema, name, found)

    for one_keyword in found:
        assert one_keyword not in STRUCTURAL_KEYWORDS, (
            f"{name} emits {one_keyword!r}, which the prune drops rather than renders; the schema "
            f"the model is offered would no longer mean what the input model means"
        )


def test_every_tool_declares_a_positive_cache_bucket() -> None:
    """A zero width would raise inside the turn rather than return an error result.

    The bucket is computed from the tool's own width, and `bucket_index` refuses a non-positive
    one. `NEVER_CACHED` is zero and is the documented value for a tool that is never cached, so a
    future tool following the checklist could set a zero *bucket* by analogy with its TTL. The
    computation sits inside the arm that turns a failure into an error result, so the blast radius
    is one call rather than the batch; this keeps it from arising at all.
    """
    for one_definition in TOOL_DEFINITIONS:
        assert one_definition.bucket_seconds > 0.0, (
            f"{one_definition.name} has a non-positive cache bucket"
        )


PRUNING_CASES: list[tuple[str, JsonValue, JsonValue]] = [
    (
        "a title is dropped from the object and from every property",
        {
            "type": "object",
            "title": "QuoteInput",
            "properties": {"ticker": {"type": "string", "title": "Ticker"}},
        },
        {"type": "object", "properties": {"ticker": {"type": "string"}}},
    ),
    (
        "an array's items are pruned too",
        {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "title": "Tickers",
                    "items": {"type": "string", "title": "Ticker"},
                }
            },
        },
        {
            "type": "object",
            "properties": {"tickers": {"type": "array", "items": {"type": "string"}}},
        },
    ),
    (
        "a property named like a keyword is kept, because property names are not keywords",
        {"type": "object", "properties": {"title": {"type": "string", "title": "Title"}}},
        {"type": "object", "properties": {"title": {"type": "string"}}},
    ),
    (
        "a non-object node is returned unchanged",
        ["ticker"],
        ["ticker"],
    ),
    (
        "an unsupported keyword beyond title goes as well",
        {"type": "object", "default": {}, "$defs": {}, "examples": [1]},
        {"type": "object"},
    ),
]


@pytest.mark.parametrize(("label", "given", "expected"), PRUNING_CASES)
def test_pruning_drops_every_keyword_outside_the_subset(
    label: str, given: JsonValue, expected: JsonValue
) -> None:
    """The prune is recursive and knows a property name from a keyword.

    The generated schemas use none of these shapes today, which is the point: pydantic emitting an
    array, a nested model or a default is a library upgrade away, and the prune has to hold then
    rather than be written then.
    """
    pruned = schema_without_unsupported_keywords(given)

    assert pruned == expected, label


async def test_two_reads_either_side_of_a_bucket_boundary_are_told_apart_in_the_record() -> None:
    """This is the one thing ``as_of_bucket`` exists for, so it is the one thing pinned.

    Everything else about the two records matches: same tool, same argument hash, and a miss both
    times, because the second read falls in a bucket the first never wrote. Before the field was
    added the pair was byte-identical and an operator reading the log saw a cache that was not
    working. No scenario crosses a boundary, so without this test the field would be rendered
    everywhere and exercised nowhere.
    """
    market = FakeMarket()

    portfolios = FakePortfolios()

    shared_cache = ToolCache(FakeClock(CLOCK_START))

    first_context = ToolContext(
        as_of=AS_OF, market=market, portfolios=portfolios, cache=shared_cache
    )

    one_bucket_later = AS_OF + timedelta(seconds=QUOTE_BUCKET_SECONDS)

    second_context = ToolContext(
        as_of=one_bucket_later, market=market, portfolios=portfolios, cache=shared_cache
    )

    first = await run_one(first_context, "get_quote", {"ticker": "NVDA"})

    second = await run_one(second_context, "get_quote", {"ticker": "NVDA"})

    assert first.record.tool == second.record.tool

    assert first.record.args_hash == second.record.args_hash

    assert first.record.cache_hit is False

    assert second.record.cache_hit is False, "the later read was served from the earlier bucket"

    assert first.record.as_of_bucket != second.record.as_of_bucket, (
        "a bucket crossing still logs identically, which is the bug this field closes"
    )


async def test_two_reads_inside_one_bucket_share_it_and_the_second_is_served() -> None:
    """The other side of the same coin, so the field cannot be read as "always different"."""
    market = FakeMarket()

    portfolios = FakePortfolios()

    shared_cache = ToolCache(FakeClock(CLOCK_START))

    context = ToolContext(as_of=AS_OF, market=market, portfolios=portfolios, cache=shared_cache)

    first = await run_one(context, "get_quote", {"ticker": "NVDA"})

    second = await run_one(context, "get_quote", {"ticker": "NVDA"})

    assert first.record.as_of_bucket == second.record.as_of_bucket

    assert first.record.cache_hit is False

    assert second.record.cache_hit is True


def test_the_tool_schema_keywords_do_not_drift_from_the_confirmed_subset() -> None:
    """Part 5.1 confirmed the provider's subset; this set must stay inside it plus the annotation.

    The two lists were written independently in two suites and neither referenced the other, so
    editing the confirmed subset would not have been noticed here. An unsupported keyword is a 400
    on every worker turn at once, which is why the coupling is a test rather than a comment.
    """
    beyond_the_subset = TOOL_SCHEMA_KEYWORDS_ALLOWED - STRICT_SCHEMA_KEYWORDS

    assert beyond_the_subset == ANNOTATIONS_ALLOWED_BEYOND_THE_CONFIRMED_SUBSET


def collect_tool_schema_keywords(node: object, path: str, found: list[str]) -> None:
    """Walk a generated tool schema and record every keyword it uses."""
    assert isinstance(node, dict), f"{path} is not a schema object"

    node_keys = cast(dict[str, Any], node)

    for one_keyword in node_keys:
        found.append(one_keyword)

    properties_are_present = "properties" in node_keys

    if properties_are_present:
        each_property = cast(dict[str, Any], node_keys["properties"])

        for one_name in each_property:
            collect_tool_schema_keywords(each_property[one_name], f"{path}.{one_name}", found)

    items_are_present = "items" in node_keys

    if items_are_present:
        collect_tool_schema_keywords(node_keys["items"], f"{path}.items", found)


@pytest.mark.parametrize("name", EXPECTED_TOOL_NAMES)
def test_each_schema_uses_only_the_keywords_the_provider_subset_allows(name: str) -> None:
    """An unsupported keyword is a 400 on every worker turn at once, so the set is an allow-list.

    Part 5.1 confirmed the provider's subset for the classifier and enforces it there. These
    schemas are generated by pydantic rather than written out, so without this test a library
    upgrade could add a keyword and no test would notice until the first live call failed.
    """
    schema = spec_named(name).input_schema

    found: list[str] = []

    collect_tool_schema_keywords(schema, name, found)

    for one_keyword in found:
        assert one_keyword in TOOL_SCHEMA_KEYWORDS_ALLOWED, (
            f"{name} uses the JSON Schema keyword {one_keyword!r}, which is outside the subset "
            f"part 5.1 confirmed; an unsupported keyword is a 400 on every worker turn"
        )


def test_the_tool_schema_allow_list_names_no_keyword_the_schemas_never_use() -> None:
    """A dead entry in the allow-list would quietly widen it, so the set is held exactly."""
    found: list[str] = []

    for one_name in EXPECTED_TOOL_NAMES:
        collect_tool_schema_keywords(spec_named(one_name).input_schema, one_name, found)

    keywords_seen = frozenset(found)

    assert keywords_seen == TOOL_SCHEMA_KEYWORDS_ALLOWED


@pytest.mark.parametrize("name", EXPECTED_TOOL_NAMES)
def test_each_schema_is_closed_strict_and_fully_required(name: str) -> None:
    """Strict tool use needs a closed object with every property required, for every tool."""
    spec = spec_named(name)

    schema = json.loads(spec.model_dump_json())["input_schema"]

    assert spec.strict is True

    assert schema["type"] == "object"

    assert schema["additionalProperties"] is False

    assert sorted(schema["required"]) == sorted(schema["properties"])

    assert len(spec.description) > 0


def forbidden_calls_in(module_path: pathlib.Path) -> list[str]:
    """Return every call in one module whose name is one no tool may ever make."""
    source_text = module_path.read_text(encoding="utf-8")

    tree = ast.parse(source_text)

    found: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        called = node.func

        if isinstance(called, ast.Name) and called.id in FORBIDDEN_CALL_NAMES:
            found.append(called.id)

        if isinstance(called, ast.Attribute) and called.attr in FORBIDDEN_CALL_NAMES:
            found.append(called.attr)

    return found


@pytest.mark.parametrize("module", [tools_module, cache_module])
def test_no_tool_module_evaluates_anything(module: Any) -> None:
    """No eval, no exec, no compile: the tools are the security boundary of the whole system."""
    module_path = pathlib.Path(str(module.__file__))

    found = forbidden_calls_in(module_path)

    assert found == []


@pytest.mark.parametrize("name", EXPECTED_TOOL_NAMES)
def test_no_tool_takes_a_free_form_expression(name: str) -> None:
    """The spec's ``compute(expression)`` is deliberately not built: a field named for one fails."""
    spec = spec_named(name)

    schema = json.loads(spec.model_dump_json())["input_schema"]

    for one_property in schema["properties"]:
        assert one_property not in FORBIDDEN_FIELD_NAMES


async def test_get_quote_returns_the_price_the_market_has() -> None:
    """The plain path, end to end, through the registry and the cache."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_quote", {"ticker": "nvda"})

    payload = payload_of(outcome)

    assert outcome.result.is_error is False

    assert outcome.record.tool == "get_quote"

    assert outcome.record.cache_hit is False

    assert payload["ticker"] == "NVDA"

    assert payload["price"] > 0.0


async def test_get_price_history_returns_a_json_array_of_bars() -> None:
    """A history is a list, so its result is an array and not an object wrapping one."""
    ctx = fake_context()

    outcome = await run_one(
        ctx, "get_price_history", {"ticker": "NVDA", "start": A_WINDOW_START, "end": A_WINDOW_END}
    )

    payload = payload_of(outcome)

    assert isinstance(payload, list)

    assert payload[-1]["date"] == "2024-06-14"

    assert payload[0]["date"] == "2024-06-03"


async def test_get_fundamentals_carries_the_as_of_it_was_read_at() -> None:
    """An amended rerun has to be able to see that a reading belongs to its own instant."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_fundamentals", {"ticker": "NVDA"})

    payload = payload_of(outcome)

    assert payload["ticker"] == "NVDA"

    assert payload["as_of"].startswith("2024-06-14T21:00")


async def test_get_etf_holdings_looks_through_to_nvda() -> None:
    """The look-through is the demo's headline question."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_etf_holdings", {"etf": "QQQ"})

    payload = payload_of(outcome)

    held: list[str] = []

    for one_holding in payload:
        held.append(one_holding["ticker"])

    assert "NVDA" in held


async def test_get_portfolio_returns_the_members_positions() -> None:
    """A member's own holdings come from the portfolio source, not the market."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_portfolio", {"user_id": "alice"})

    payload = payload_of(outcome)

    assert len(payload) == 3

    assert payload[0]["ticker"] == "NVDA"


async def test_an_empty_portfolio_is_an_empty_array_and_not_an_error() -> None:
    """Holding nothing is a real answer for a member who holds nothing."""
    ctx = context_over(FakeMarket(), EmptyPortfolios())

    outcome = await run_one(ctx, "get_portfolio", {"user_id": "alice"})

    assert outcome.result.is_error is False

    assert payload_of(outcome) == []


async def test_compute_returns_matches_the_arithmetic_done_by_hand() -> None:
    """AAPL's hand-written closes run 100, 150, 112.5, 168.75.

    The total return is (168.75 - 100) / 100 = 0.6875, which is 68.75 percent. Every close is a
    dyadic rational, so the division is exact and the assertion can be too.
    """
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_returns",
        {"ticker": "AAPL", "start": LITERAL_WINDOW_START, "end": LITERAL_WINDOW_END},
    )

    payload = payload_of(outcome)

    assert outcome.result.is_error is False

    assert payload["start_close"] == 100.0

    assert payload["end_close"] == 168.75

    assert payload["total_return_pct"] == 68.75

    assert payload["trading_days"] == 4

    assert payload["start"] == "2024-01-02"

    assert payload["end"] == "2024-01-05"


async def test_compute_drawdown_matches_the_arithmetic_done_by_hand() -> None:
    """MSFT's hand-written closes run 100, 150, 112.5, 168.75, 160.

    The deepest fall runs from the 150 peak to the 112.5 trough: (112.5 - 150) / 150 = -0.25,
    which is -25 percent. The later fall from 168.75 to 160 is -5.185 percent and must not win.
    """
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_drawdown",
        {"ticker": "MSFT", "start": LITERAL_WINDOW_START, "end": LITERAL_WINDOW_END},
    )

    payload = payload_of(outcome)

    assert payload["max_drawdown_pct"] == -25.0

    assert payload["peak_date"] == "2024-01-03"

    assert payload["peak_close"] == 150.0

    assert payload["trough_date"] == "2024-01-04"

    assert payload["trough_close"] == 112.5

    assert payload["trading_days"] == 5


async def test_compute_drawdown_reports_no_fall_for_a_series_that_only_rose() -> None:
    """A series that never fell has a drawdown of zero, not of its first move."""
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_drawdown",
        {"ticker": "NVDA", "start": LITERAL_WINDOW_START, "end": LITERAL_WINDOW_END},
    )

    payload = payload_of(outcome)

    assert payload["max_drawdown_pct"] == 0.0

    assert payload["peak_date"] == "2024-01-02"

    assert payload["trough_date"] == "2024-01-02"


async def test_compute_drawdown_keeps_the_first_of_two_equally_flat_days() -> None:
    """A series that never moves reports its first bar twice, not its last.

    The comparison that picks the worst fall has to be strict for this: a fall of zero is never
    deeper than the zero it starts from, so a tolerant comparison would walk the trough forward
    to the end of the series and report a date on which nothing happened.
    """
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_drawdown",
        {"ticker": "INTC", "start": LITERAL_WINDOW_START, "end": LITERAL_WINDOW_END},
    )

    payload = payload_of(outcome)

    assert payload["max_drawdown_pct"] == 0.0

    assert payload["peak_date"] == "2024-01-02"

    assert payload["trough_date"] == "2024-01-02"


async def test_compute_drawdown_keeps_the_earlier_of_two_equally_deep_falls() -> None:
    """Two identical 50% falls report the first one, so the answer does not drift to the latest.

    Both falls are exactly -50.0, so only a strict comparison keeps the earlier pair. The depth is
    the same either way, which is why this needs its own test: the number would never give it away.
    """
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_drawdown",
        {"ticker": "CSCO", "start": LITERAL_WINDOW_START, "end": LITERAL_WINDOW_END},
    )

    payload = payload_of(outcome)

    assert payload["max_drawdown_pct"] == -50.0

    assert payload["peak_date"] == "2024-01-02"

    assert payload["trough_date"] == "2024-01-03"


async def test_compute_correlation_matches_the_arithmetic_done_by_hand() -> None:
    """AAPL's daily returns are 0.5, -0.25, 0.5 and AMD's are 0.25, 0.25, -0.5.

    Their means are 0.25 and 0, so the deviations are (0.25, -0.5, 0.25) and (0.25, 0.25, -0.5).
    The covariance sum is -0.1875 and both squared sums are 0.375, so the correlation is
    -0.1875 / 0.375 = -0.5. Every value is a dyadic rational, so that is exact.
    """
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_correlation",
        {
            "ticker_a": "AAPL",
            "ticker_b": "AMD",
            "start": LITERAL_WINDOW_START,
            "end": LITERAL_WINDOW_END,
        },
    )

    payload = payload_of(outcome)

    assert outcome.result.is_error is False

    assert payload["correlation"] == -0.5

    assert payload["trading_days"] == 4

    assert payload["ticker_a"] == "AAPL"

    assert payload["ticker_b"] == "AMD"


async def test_a_window_with_too_few_days_is_refused_rather_than_answered() -> None:
    """One close is not a return, and reporting zero percent would be a plausible lie."""
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_returns",
        {"ticker": "AAPL", "start": "2024-01-02", "end": "2024-01-02"},
    )

    assert outcome.result.is_error is True

    assert "at least 2 trading days" in outcome.result.content


async def test_two_series_that_do_not_cover_the_same_days_are_refused() -> None:
    """Pairing a Monday with a Tuesday would give a number that still looked reasonable."""
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_correlation",
        {
            "ticker_a": "AAPL",
            "ticker_b": "TSM",
            "start": LITERAL_WINDOW_START,
            "end": LITERAL_WINDOW_END,
        },
    )

    assert outcome.result.is_error is True

    assert "disagree on trading day" in outcome.result.content


async def test_two_series_of_different_lengths_are_refused() -> None:
    """The shapes have to match before the arithmetic starts."""
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_correlation",
        {
            "ticker_a": "AAPL",
            "ticker_b": "NVDA",
            "start": LITERAL_WINDOW_START,
            "end": LITERAL_WINDOW_END,
        },
    )

    assert outcome.result.is_error is True

    assert "cannot be compared day by day" in outcome.result.content


async def test_a_flat_series_has_no_correlation_and_says_so() -> None:
    """A series that never moves has no correlation with anything, and zero would be wrong."""
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_correlation",
        {
            "ticker_a": "INTC",
            "ticker_b": "INTC",
            "start": LITERAL_WINDOW_START,
            "end": LITERAL_WINDOW_END,
        },
    )

    assert outcome.result.is_error is True

    assert "never moves" in outcome.result.content


async def test_a_correlation_window_needs_three_days() -> None:
    """Two closes make one return, and one return has no spread to correlate."""
    ctx = context_over(LiteralMarket(LITERAL_SERIES), FakePortfolios())

    outcome = await run_one(
        ctx,
        "compute_correlation",
        {
            "ticker_a": "NVDA",
            "ticker_b": "NVDA",
            "start": LITERAL_WINDOW_START,
            "end": LITERAL_WINDOW_END,
        },
    )

    assert outcome.result.is_error is True

    assert "at least 3 trading days" in outcome.result.content


async def test_an_unknown_ticker_comes_back_as_an_error_result_and_is_never_raised() -> None:
    """A worker that died on a typo'd symbol would lose an answer a human could have corrected."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_quote", {"ticker": "ZZZZ"})

    assert outcome.result.is_error is True

    assert "UnknownTickerError" in outcome.result.content

    assert "ZZZZ" in outcome.result.content

    assert outcome.record.cache_hit is False


async def test_an_unknown_member_comes_back_as_an_error_result() -> None:
    """The same holds for a portfolio: the refusal reaches the model, not the event loop."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_portfolio", {"user_id": "dave"})

    assert outcome.result.is_error is True

    assert "UnknownUserError" in outcome.result.content


async def test_an_unknown_tool_comes_back_as_an_error_result() -> None:
    """A model that invents a tool name gets told, rather than bringing the worker down."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_weather", {"city": "London"})

    assert outcome.result.is_error is True

    assert outcome.result.content == "there is no tool called get_weather"

    assert outcome.record.tool == "get_weather"


async def test_arguments_that_do_not_validate_come_back_as_an_error_result() -> None:
    """The schema is not a guarantee, so the refusal has to be a result and not a crash."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_quote", {"ticker": "NV1"})

    assert outcome.result.is_error is True

    assert "refused these arguments" in outcome.result.content


async def test_a_missing_argument_comes_back_as_an_error_result() -> None:
    """A tool asked for with nothing in it is refused by the model's own input validation."""
    ctx = fake_context()

    outcome = await run_one(ctx, "get_price_history", {"ticker": "NVDA"})

    assert outcome.result.is_error is True

    assert "refused these arguments" in outcome.result.content


async def test_an_unparseable_date_comes_back_as_an_error_result() -> None:
    """A window edge that is not a date is refused before any reading is attempted."""
    ctx = fake_context()

    outcome = await run_one(
        ctx, "get_price_history", {"ticker": "NVDA", "start": "last tuesday", "end": A_WINDOW_END}
    )

    assert outcome.result.is_error is True

    assert "refused these arguments" in outcome.result.content


async def test_a_handler_that_breaks_comes_back_as_an_error_naming_what_broke() -> None:
    """A bug in a tool must not cost the chat its answer, but it must be visible in the result."""
    ctx = context_over(BrokenMarket(), FakePortfolios())

    outcome = await run_one(ctx, "get_quote", {"ticker": "NVDA"})

    assert outcome.result.is_error is True

    assert outcome.result.content == "RuntimeError: the socket went away"


async def test_a_date_written_another_way_still_reaches_the_same_cache_entry() -> None:
    """Two spellings of one day are one key, because the field normalises before the key is cut."""
    ctx = fake_context()

    runner = ToolRunner(TOOL_DEFINITIONS)

    first = await runner.run_all(
        (
            use_of(
                "get_price_history",
                {"ticker": "NVDA", "start": "20240603", "end": A_WINDOW_END},
                "use_1",
            ),
        ),
        ctx,
    )

    second = await runner.run_all(
        (
            use_of(
                "get_price_history",
                {"ticker": "NVDA", "start": A_WINDOW_START, "end": A_WINDOW_END},
                "use_2",
            ),
        ),
        ctx,
    )

    assert first[0].record.cache_hit is False

    assert second[0].record.cache_hit is True

    assert first[0].record.args_hash == second[0].record.args_hash


async def test_shared_ticker_fetched_once() -> None:
    """Fifty members asking for NVDA in one turn cost one reading, and forty-nine are hits."""
    market = CountingMarket(FakeMarket())

    ctx = context_over(market, FakePortfolios())

    runner = ToolRunner(TOOL_DEFINITIONS)

    uses: list[ToolUseBlock] = []

    index = 0

    while index < CONCURRENT_CALLERS:
        uses.append(use_of("get_quote", {"ticker": "NVDA"}, f"use_{index}"))

        index = index + 1

    outcomes = await runner.run_all(tuple(uses), ctx)

    hit_count = 0

    for one_outcome in outcomes:
        assert one_outcome.result.is_error is False

        if one_outcome.record.cache_hit:
            hit_count = hit_count + 1

    assert market.quote_calls == 1

    assert hit_count == CONCURRENT_CALLERS - 1

    assert len(outcomes) == CONCURRENT_CALLERS


async def test_results_come_back_in_input_order_however_they_finish() -> None:
    """The model pairs a result to a call by position, so the quickest must not overtake."""
    market = GatedMarket(LITERAL_SERIES)

    clock = FakeClock(CLOCK_START)

    ctx = context_on(market, FakePortfolios(), clock)

    runner = ToolRunner(TOOL_DEFINITIONS)

    uses = (
        use_of(
            "compute_returns",
            {"ticker": "AAPL", "start": LITERAL_WINDOW_START, "end": LITERAL_WINDOW_END},
            "use_slow",
        ),
        use_of(
            "compute_returns",
            {"ticker": "AMD", "start": LITERAL_WINDOW_START, "end": LITERAL_WINDOW_END},
            "use_quick",
        ),
    )

    running = asyncio.ensure_future(runner.run_all(uses, ctx))

    await clock.run_until_idle()

    market.gates["AMD"].set()

    await clock.run_until_idle()

    assert market.finished == ["AMD"]

    market.gates["AAPL"].set()

    outcomes = await running

    assert market.finished == ["AMD", "AAPL"]

    assert outcomes[0].result.tool_use_id == "use_slow"

    assert outcomes[1].result.tool_use_id == "use_quick"

    assert payload_of(outcomes[0])["ticker"] == "AAPL"

    assert payload_of(outcomes[1])["ticker"] == "AMD"


async def test_a_turn_with_no_tool_calls_runs_nothing() -> None:
    """An empty turn is legal and must not be an error or a hang."""
    ctx = fake_context()

    runner = ToolRunner(TOOL_DEFINITIONS)

    no_uses: tuple[ToolUseBlock, ...] = ()

    outcomes = await runner.run_all(no_uses, ctx)

    assert outcomes == ()


async def test_equal_arguments_hash_alike_and_different_ones_do_not() -> None:
    """The hash is what makes a repeat visible in the log, so it is a fact about the arguments."""
    ctx = fake_context()

    nvidia = await run_one(ctx, "get_quote", {"ticker": "NVDA"})

    nvidia_again = await run_one(ctx, "get_quote", {"ticker": "nvda"})

    amd = await run_one(ctx, "get_quote", {"ticker": "AMD"})

    assert nvidia.record.args_hash == nvidia_again.record.args_hash

    assert nvidia.record.args_hash != amd.record.args_hash


async def test_every_refused_call_of_one_tool_shares_one_hash() -> None:
    """Arguments that never validated have no canonical form, so they are logged as one bucket."""
    ctx = fake_context()

    first = await run_one(ctx, "get_quote", {"ticker": "NV1"})

    second = await run_one(ctx, "get_quote", {"ticker": "NV2"})

    other_tool = await run_one(ctx, "get_fundamentals", {"ticker": "NV1"})

    assert first.record.args_hash == second.record.args_hash

    assert first.record.args_hash != other_tool.record.args_hash


def test_a_runner_refuses_two_tools_with_one_name() -> None:
    """A duplicate name would make which handler ran depend on the registry's order."""
    first_definition = TOOL_DEFINITIONS[0]

    doubled: tuple[ToolDefinition[Any], ...] = (first_definition, first_definition)

    with pytest.raises(ValueError, match="two tools are both called get_quote"):
        ToolRunner(doubled)


async def test_a_portfolio_is_read_again_every_time_it_is_asked_for() -> None:
    """A portfolio is never cached, so two calls in one turn are two readings."""
    ctx = fake_context()

    runner = ToolRunner(TOOL_DEFINITIONS)

    uses = (
        use_of("get_portfolio", {"user_id": "alice"}, "use_1"),
        use_of("get_portfolio", {"user_id": "alice"}, "use_2"),
    )

    outcomes = await runner.run_all(uses, ctx)

    assert outcomes[0].record.cache_hit is False

    assert outcomes[1].record.cache_hit is False

    assert ctx.cache.entry_count() == 0
