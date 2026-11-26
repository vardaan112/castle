"""The fakes' own rules, pinned directly.

Every scenario's meaning rests on these: which tickers a question names, what it costs, how long a
worker takes and which attempt fails. A golden shows the consequence, not the rule, so a rule that
quietly changed would move ten transcripts at once and look like a decision somebody had made.
"""

import asyncio
from datetime import UTC, datetime

import pytest

from chatagent.actor.chat_actor import ChatContext
from chatagent.actor.effects import StartWorker
from chatagent.actor.inputs import WorkerErrored, WorkerReported
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.domain.ids import ChatId, Revision, make_chat_id, make_request_id, make_worker_id
from chatagent.domain.requests import MAX_TICKERS, CostClass
from chatagent.sim.oracle_intake import cost_class_for, tickers_in
from chatagent.sim.worker_fake import (
    DEEP_SECONDS,
    MEDIUM_SECONDS,
    QUICK_SECONDS,
    FakeWorkerRunner,
    ScriptedFailure,
    answer_for,
)
from tests.builders import make_request_spec

START = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)

CHAT: ChatId = make_chat_id("fake-chat")

TICKER_CASES = [
    ("what is the price of NVDA?", ("NVDA",)),
    ("compare NVDA with AMD and AAPL", ("NVDA", "AMD", "AAPL")),
    ("NVDA and NVDA again", ("NVDA",)),
    ("I am SPYING on the market", ()),
    ("spy and qqq in lower case", ("SPY", "QQQ")),
    ("nothing to see here", ()),
    ("SPY, QQQ.", ("SPY", "QQQ")),
]

COST_CASES: list[tuple[str, CostClass]] = [
    ("what is the price of NVDA?", "quick"),
    ("do a deep dive on AMD", "deep"),
    ("I want an analysis of QQQ", "deep"),
    ("deep dive on the price of NVDA", "deep"),
    ("how did NVDA do last year?", "medium"),
    ("DEEP DIVE in capitals", "deep"),
]


@pytest.mark.parametrize(("text", "expected"), TICKER_CASES)
def test_the_ticker_scan_reads_whole_words_only(text: str, expected: tuple[str, ...]) -> None:
    """A ticker is a word of its own, named once, in order, and in any case."""
    found = tickers_in(text)

    assert found == expected


def test_the_ticker_scan_stops_at_the_cap_a_decision_allows() -> None:
    """A decision may not carry more tickers than its model accepts, so the scan truncates."""
    every_ticker = "NVDA AMD AAPL MSFT QQQ SPY TSM INTC"

    found = tickers_in(every_ticker)

    assert len(found) == 8

    assert len(found) <= MAX_TICKERS


@pytest.mark.parametrize(("text", "expected"), COST_CASES)
def test_the_cost_class_rule_puts_a_deep_phrase_ahead_of_a_price(
    text: str, expected: CostClass
) -> None:
    """Deep is checked before quick, so a deep dive that mentions a price is still deep."""
    cost_class = cost_class_for(text)

    assert cost_class == expected


def test_the_answer_quotes_the_question_and_names_the_revision() -> None:
    """The one sentence a transcript is read against."""
    answer = answer_for("what is the price of NVDA?", 2)

    assert answer == "Answer to: what is the price of NVDA? (rev 2)"


def start_for(question: str, cost_class: CostClass, attempt: int) -> StartWorker:
    """Return the effect that starts one worker on one question.

    Args:
        question: What the request asks.
        cost_class: What it was classified as costing.
        attempt: Which attempt this is.

    Returns:
        The effect.
    """
    spec = make_request_spec(question=question, tickers=(), as_of=START, cost_class=cost_class)

    effect = StartWorker(
        request_id=make_request_id("req_fake_0001"),
        worker_id=make_worker_id(f"wrk_fake_000{attempt}"),
        revision=Revision(1),
        attempt=attempt,
        spec=spec,
    )

    return effect


def empty_context() -> ChatContext:
    """Return a chat context with no messages in it."""
    context = ChatContext(chat_id=CHAT, recent_messages=())

    return context


@pytest.mark.parametrize(
    ("cost_class", "expected"),
    [("quick", QUICK_SECONDS), ("medium", MEDIUM_SECONDS), ("deep", DEEP_SECONDS)],
)
async def test_a_worker_spends_its_cost_classs_own_time(
    cost_class: CostClass, expected: float
) -> None:
    """Quick two seconds, medium twenty, deep a hundred and eighty, all on the injected clock."""
    clock = FakeClock(START)

    runner = FakeWorkerRunner(clock, SeededIdGen(3))

    started_at = clock.now()

    outcome = await _run_to_completion(clock, runner, start_for("a question", cost_class, 1))

    assert isinstance(outcome, WorkerReported)

    spent = (clock.now() - started_at).total_seconds()

    assert spent == expected


async def test_a_per_question_duration_overrides_its_cost_class() -> None:
    """A scenario can make one question slower or faster than its class without reclassifying."""
    clock = FakeClock(START)

    runner = FakeWorkerRunner(clock, SeededIdGen(3), durations={"a question": 7.0})

    started_at = clock.now()

    outcome = await _run_to_completion(clock, runner, start_for("a question", "deep", 1))

    assert isinstance(outcome, WorkerReported)

    spent = (clock.now() - started_at).total_seconds()

    assert spent == 7.0


async def test_the_failure_script_is_read_by_attempt_and_runs_out() -> None:
    """The nth entry fails the nth attempt, and an attempt past the end answers."""
    clock = FakeClock(START)

    script = (
        ScriptedFailure(reason="rate_limited", retry_after=None),
        ScriptedFailure(reason="timeout", retry_after=None),
    )

    runner = FakeWorkerRunner(
        clock, SeededIdGen(3), durations={"a question": 0.0}, failures={"a question": script}
    )

    first = await _run_to_completion(clock, runner, start_for("a question", "quick", 1))

    assert isinstance(first, WorkerErrored)

    assert first.reason == "rate_limited"

    second = await _run_to_completion(clock, runner, start_for("a question", "quick", 2))

    assert isinstance(second, WorkerErrored)

    assert second.reason == "timeout"

    third = await _run_to_completion(clock, runner, start_for("a question", "quick", 3))

    assert isinstance(third, WorkerReported)

    assert third.answer == answer_for("a question", 1)


async def test_a_failure_script_for_another_question_does_not_apply() -> None:
    """A script is keyed by the question, so a different question answers as usual."""
    clock = FakeClock(START)

    script = (ScriptedFailure(reason="timeout", retry_after=None),)

    runner = FakeWorkerRunner(
        clock,
        SeededIdGen(3),
        durations={"another question": 0.0},
        failures={"a question": script},
    )

    outcome = await _run_to_completion(clock, runner, start_for("another question", "quick", 1))

    assert isinstance(outcome, WorkerReported)


async def _run_to_completion(
    clock: FakeClock, runner: FakeWorkerRunner, effect: StartWorker
) -> WorkerReported | WorkerErrored:
    """Run one worker to its outcome, advancing the clock as far as it needs.

    Args:
        clock: The clock to advance.
        runner: The worker runner under test.
        effect: What to run.

    Returns:
        The worker's outcome.
    """
    task = asyncio.create_task(runner.run(effect, empty_context()))

    rounds = 0

    while rounds < 200:
        await clock.advance(1.0)

        rounds = rounds + 1

        if task.done():
            break

    outcome = await task

    return outcome
