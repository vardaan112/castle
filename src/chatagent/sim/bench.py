"""Measure what answering a backlog in parallel buys over answering it one at a time.

The baseline is not a second agent. It is this agent with both worker caps set to one, which makes
it serial by construction, so the difference between the two columns is scheduling and nothing
else: same actor, same fold, same policy, same fakes, same questions, same durations.

Time is virtual. Every clock here is a `FakeClock`, so a run takes the same number of simulated
seconds on a loaded laptop as on an idle one and the table is reproducible rather than indicative.
What is measured is how long a member waits, which is the only thing a backlog costs them.
"""

from __future__ import annotations

from dataclasses import dataclass

from chatagent.actor.decide import ActorConfig
from chatagent.actor.registry import ActorRegistry, ChatCollaborators, WindowedDebouncer
from chatagent.actor.slots import SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.ids import make_chat_id, make_user_id
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.rules import IntakeConfig
from chatagent.sim.driver import SIM_START, settle_until_quiet
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.worker_fake import FakeWorkerRunner

BENCH_CHAT_NAME = "bench"

BENCH_ID_SEED = 1

NO_NOISE = 0.0

ARRIVAL_GAP_SECONDS = 1.0
"""How far apart the backlog's questions arrive.

Wide enough to clear the burst window, because the debouncer is doing its job: two questions
inside one window are one burst and become one request, so an undelayed backlog of sixteen
measured a single request sixteen times over. Both columns get the identical arrival pattern, so
the gap costs each the same and the difference between them is still scheduling alone.
"""

FULL_POST_SUFFIX = ":full"

WORKER_STARTED_NAME = "WorkerStarted"

WORKER_ENDED_NAMES = ("ResultReady", "WorkerFailed", "ResultDiscarded")
"""The three ways a worker stops holding a slot, counted by name.

By name rather than by class, because importing the events would put `ports.event_store` on the
path from `cli.bench` and break the contract that only the actor appends events. The names are
held to the real classes by `test_the_peak_counter_names_real_event_classes`.
"""

BACKLOG_SIZES = (1, 2, 4, 8, 16)
"""The backlog depths the table reports, doubling so the shape of the curve is visible."""

SERIAL_CAP = 1
"""Both caps at one, which is what makes the baseline serial by construction."""

PARALLEL_GLOBAL_CAP = 8
"""The process-wide cap the parallel column runs under."""

QUICK_SHAPE_NAME = "all quick"

MIXED_SHAPE_NAME = "mixed quick and medium"

UNLIMITED_PER_CHAT = 64
"""Higher than any backlog measured here, so the parallel column is limited by the global cap."""

TICKERS = (
    "NVDA",
    "AMD",
    "MSFT",
    "QQQ",
    "AAPL",
    "SPY",
    "TSLA",
    "GOOG",
    "AMZN",
    "META",
    "INTC",
    "ARM",
    "AVGO",
    "SMCI",
    "CRM",
    "ORCL",
)
"""Sixteen distinct tickers, so no two questions share a cache entry and each pays its own fetch."""

QUICK_QUESTION = "what's the price of {ticker}?"
"""A question the oracle classifies `quick`, which the fake answers in two seconds."""

MEDIUM_QUESTION = "how did {ticker} do today?"
"""A question the oracle classifies `medium`, which the fake answers in twenty."""


def quick_backlog(question_count: int) -> list[str]:
    """Return a backlog of questions that all cost the same.

    Args:
        question_count: How many questions to build.

    Returns:
        The questions, each about a different ticker.
    """
    questions: list[str] = []

    for one_index in range(question_count):
        one_ticker = TICKERS[one_index]

        questions.append(QUICK_QUESTION.format(ticker=one_ticker))

    return questions


def mixed_backlog(question_count: int) -> list[str]:
    """Return a backlog that alternates a two-second question with a twenty-second one.

    This is the case worth measuring. A serial agent answers in arrival order, so one medium
    question holds up every quick one behind it however short those are, and the member who asked
    a two-second question waits out somebody else's twenty. That is head-of-line blocking, and
    being rid of it is most of what running questions at once buys.

    Args:
        question_count: How many questions to build.

    Returns:
        The questions, each about a different ticker.
    """
    questions: list[str] = []

    for one_index in range(question_count):
        one_ticker = TICKERS[one_index]

        if one_index % 2 == 0:
            questions.append(QUICK_QUESTION.format(ticker=one_ticker))
        else:
            questions.append(MEDIUM_QUESTION.format(ticker=one_ticker))

    return questions


@dataclass(frozen=True)
class BacklogResult:
    """What one backlog cost, in simulated seconds."""

    question_count: int

    per_chat_cap: int

    global_cap: int

    answers: int

    last_answer_seconds: float

    first_answer_seconds: float

    peak_concurrent: int


async def run_backlog(questions: list[str], per_chat_cap: int, global_cap: int) -> BacklogResult:
    """Deliver one chat a backlog of questions and time the answers.

    Args:
        questions: The backlog, in arrival order.
        per_chat_cap: The per-chat worker cap.
        global_cap: The process-wide worker cap.

    Returns:
        What the backlog cost in simulated seconds.
    """
    clock = FakeClock(SIM_START)

    gateway = MemoryGateway(clock)

    store = MemoryEventStore()

    ids = SeededIdGen(BENCH_ID_SEED)

    intake = OracleIntake(ids, NO_NOISE, None)

    workers = FakeWorkerRunner(clock, ids, None, {})

    slots = SimpleSlotManager(clock, ids, per_chat_cap, global_cap)

    window = ClockDebouncer(clock, IntakeConfig())

    debouncer = WindowedDebouncer(window)

    collaborators = ChatCollaborators(
        intake=intake, workers=workers, slots=slots, debouncer=debouncer
    )

    config = ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig())

    registry = ActorRegistry(gateway, store, clock, ids, collaborators, config)

    registry.start()

    chat_id = make_chat_id(BENCH_CHAT_NAME)

    asker = make_user_id("alice")

    try:
        for one_question in questions:
            gateway.inject(chat_id, asker, one_question, None)

            await clock.advance(ARRIVAL_GAP_SECONDS)

        await settle_until_quiet(clock, registry)
    finally:
        await registry.aclose()

        await slots.aclose()

    answer_seconds: list[float] = []

    for one_entry in gateway.transcript():
        post_key = one_entry.post_key

        if post_key is None:
            continue

        if not post_key.endswith(FULL_POST_SUFFIX):
            continue

        waited = (one_entry.at - SIM_START).total_seconds()

        answer_seconds.append(waited)

    sorted_seconds = sorted(answer_seconds)

    last_seconds = 0.0

    first_seconds = 0.0

    if len(sorted_seconds) > 0:
        first_seconds = sorted_seconds[0]

        last_seconds = sorted_seconds[-1]

    stored_events = await store.read(chat_id)

    running = 0

    peak = 0

    for one_stored in stored_events:
        type_name = type(one_stored.event).__name__

        if type_name == WORKER_STARTED_NAME:
            running = running + 1

            if running > peak:
                peak = running

        if type_name in WORKER_ENDED_NAMES:
            running = running - 1

    result = BacklogResult(
        question_count=len(questions),
        per_chat_cap=per_chat_cap,
        global_cap=global_cap,
        answers=len(sorted_seconds),
        last_answer_seconds=last_seconds,
        first_answer_seconds=first_seconds,
        peak_concurrent=peak,
    )

    return result


@dataclass(frozen=True)
class BacklogComparison:
    """One row of the table: the same backlog answered serially and in parallel."""

    question_count: int

    serial: BacklogResult

    parallel: BacklogResult

    speedup: float


async def compare_backlog(questions: list[str]) -> BacklogComparison:
    """Answer one backlog both ways and return the pair.

    Args:
        questions: The backlog, in arrival order.

    Returns:
        Both runs and the ratio of their last answers.
    """
    serial = await run_backlog(questions, SERIAL_CAP, SERIAL_CAP)

    parallel = await run_backlog(questions, UNLIMITED_PER_CHAT, PARALLEL_GLOBAL_CAP)

    speedup = serial.last_answer_seconds / parallel.last_answer_seconds

    comparison = BacklogComparison(
        question_count=len(questions),
        serial=serial,
        parallel=parallel,
        speedup=speedup,
    )

    return comparison


async def run_every_backlog() -> dict[str, list[BacklogComparison]]:
    """Run both backlog shapes at every size.

    Returns:
        The comparisons, keyed by the shape's name.
    """
    results: dict[str, list[BacklogComparison]] = {}

    quick_rows: list[BacklogComparison] = []

    for one_size in BACKLOG_SIZES:
        questions = quick_backlog(one_size)

        quick_rows.append(await compare_backlog(questions))

    results[QUICK_SHAPE_NAME] = quick_rows

    mixed_rows: list[BacklogComparison] = []

    for one_size in BACKLOG_SIZES:
        questions = mixed_backlog(one_size)

        mixed_rows.append(await compare_backlog(questions))

    results[MIXED_SHAPE_NAME] = mixed_rows

    return results
