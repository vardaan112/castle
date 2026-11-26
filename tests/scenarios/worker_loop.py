"""Plays a scenario with the real worker loop in place of the fake: a model, tools and a cache.

``runner.py`` plays one chat on ``FakeWorkerRunner``, which answers in a fixed sentence and calls
no tool. This module keeps all of that and swaps in ``ModelWorkerRunner`` over a real ``Worker``,
so the conversation, the tool calls and the shared cache are the ones the demo will run. The model
is a ``ScriptedModel`` whose every step reads the request and answers it the same way, so two
workers racing each other produce the same transcript whichever order they interleave in.

The rendered file is ``runner.py``'s three sections plus two of its own: the tool calls each
request made, with the cache hit beside each, and how many reads the market really served. Neither
is visible in the chat, and the fetched-once claim is only legible if a reader can see both.
``UPDATE_GOLDEN=1`` rewrites the goldens exactly as it does for the other suites.

``model_latency_seconds`` makes a model call take clock time, which is what lets a scenario put a
steer in a worker's queue with no boundary left to read it at.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

from chatagent.actor.chat_actor import ChatActor, PassThroughDebouncer
from chatagent.actor.decide import ActorConfig
from chatagent.actor.inputs import Incoming
from chatagent.actor.slots import DEFAULT_HEDGE_AFTER_S, SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.market_fake import FakeMarket, FakePortfolios
from chatagent.adapters.model_scripted import ScriptedModel, ScriptStep
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import Event, ToolCalled
from chatagent.domain.ids import MessageId, make_user_id
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.rules import IntakeConfig
from chatagent.ports.clock import Clock
from chatagent.ports.model import (
    ModelClient,
    ModelRequest,
    ModelResponse,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from chatagent.sim.invariants import check_invariants
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.worker_runner import ModelWorkerRunner
from chatagent.workers.cache import ToolCache
from chatagent.workers.tools import TOOL_DEFINITIONS, ToolRunner
from chatagent.workers.worker import FAST_TAKE_PURPOSE, Worker, WorkerConfig
from tests.builders import make_model_response, make_text_block, make_tool_use_block
from tests.fakes.market_counting import CountingMarket
from tests.scenarios.runner import (
    DRAIN_STEP_SECONDS,
    MAX_DRAIN_ROUNDS,
    NO_GAP,
    SCENARIO_CHAT,
    SCENARIO_SEED,
    SCENARIO_START,
    check_rendered,
    render_run,
    resolve_reply,
)
from tests.scenarios.scenario import At, timeline_of

__all__ = [
    "MODEL_STEP_COUNT",
    "QUOTE_TOOL",
    "ModelTurn",
    "SleepingModel",
    "WorkerScenario",
    "WorkerScenarioRun",
    "check_worker_golden",
    "render_worker_run",
    "run_worker_scenario",
    "scripted_turn",
    "tool_lines_of",
    "tool_results_in",
]

QUOTE_TOOL = "get_quote"

MODEL_STEP_COUNT = 40
"""How many turns the scripted model will serve before it runs out.

Every step is the same callable, so the number is only a ceiling on the whole scenario's turns:
running past it is a ``ScriptExhaustedError``, which is a scenario that has gone wrong rather than
a worker that has.
"""

TICKERS_PREFIX = "tickers: "

AS_OF_PREFIX = "as_of: "

NO_TICKERS_TEXT = "none"

NO_TOOL_CALLS_TEXT = "none"

TICKER_SEPARATOR = ", "

SECTION_BREAK = "\n\n"

NOTHING_PENDING = 0

SOME_INPUT_TOKENS = 120

SOME_OUTPUT_TOKENS = 40

NO_MODEL_LATENCY = 0.0


class SleepingModel:
    """A model client that spends clock time before answering, over any other client.

    It exists so that a scenario can put a steer into a worker's queue while the worker is inside
    a model call. The time is spent on the injected clock, so the wait is virtual and exact.
    """

    def __init__(self, clock: Clock, inner: ModelClient, seconds: float) -> None:
        """Hold the clock to spend time on, the client to defer to, and how long each call takes.

        Args:
            clock: The only place time is spent.
            inner: The client that decides what to answer.
            seconds: How long every call takes.
        """
        self._clock = clock

        self._inner = inner

        self._seconds = seconds

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Spend this call's time and then serve it.

        Args:
            request: The call the worker built.

        Returns:
            Whatever the inner client answers.
        """
        await self._clock.sleep(self._seconds)

        response = await self._inner.create(request)

        return response


def _line_starting_with(request: ModelRequest, prefix: str) -> str:
    """Return the tail of the first line of this request that starts with one prefix.

    Args:
        request: The call the worker built.
        prefix: The line's opening, such as ``tickers: ``.

    Returns:
        What follows the prefix, or an empty string when no line carries it.
    """
    for one_message in request.messages:
        for one_block in one_message.content:
            if not isinstance(one_block, TextBlock):
                continue

            for one_line in one_block.text.split("\n"):
                if one_line.startswith(prefix):
                    tail = one_line[len(prefix) :]

                    return tail

    nothing_found = ""

    return nothing_found


def _tickers_asked_about(request: ModelRequest) -> tuple[str, ...]:
    """Return the symbols this request names, read out of its own request block.

    Args:
        request: The call the worker built.

    Returns:
        The symbols, which is empty for a question naming none.
    """
    tickers_text = _line_starting_with(request, TICKERS_PREFIX)

    nothing_to_read = tickers_text in ("", NO_TICKERS_TEXT)

    if nothing_to_read:
        return ()

    tickers = tuple(tickers_text.split(TICKER_SEPARATOR))

    return tickers


def _results_are_in(request: ModelRequest) -> bool:
    """Report whether this conversation already carries a tool result.

    Args:
        request: The call the worker built.

    Returns:
        True once a turn's results have been handed back, which is this model's cue to answer.
    """
    results_so_far = tool_results_in(request)

    results_are_in = results_so_far > NOTHING_PENDING

    return results_are_in


def tool_results_in(request: ModelRequest) -> int:
    """Return how many tool results this conversation already carries.

    Args:
        request: The call the worker built.

    Returns:
        The count, which is how far into its loop a worker is.
    """
    found = 0

    for one_message in request.messages:
        for one_block in one_message.content:
            if isinstance(one_block, ToolResultBlock):
                found = found + 1

    return found


def _scripted_take(request: ModelRequest) -> ModelResponse:
    """Return one sentence for a quick take, which is a different call from an answer.

    A take is offered no tools, so answering it the way an answer is answered -- by asking for a
    quote -- returns a response with no text in it and the actor posts nothing. That is exactly
    what happened when the take was first wired: the `fast_then_full` golden came out with no
    `:fast` line and the scenario named for the behaviour did not show it.

    Args:
        request: The take call the worker built.

    Returns:
        A one-sentence take naming the symbols, and no figure, because a take reads no market.
    """
    tickers = _tickers_asked_about(request)

    named = TICKER_SEPARATOR.join(tickers)

    if len(tickers) == NOTHING_PENDING:
        named = NO_TICKERS_TEXT

    take_block = make_text_block(text=f"looking at {named} now, the full answer is still running")

    taken = make_model_response(
        stop_reason="end_turn",
        content=(take_block,),
        input_tokens=SOME_INPUT_TOKENS,
        output_tokens=SOME_OUTPUT_TOKENS,
    )

    return taken


def scripted_turn(request: ModelRequest) -> ModelResponse:
    """Return what this model says about one request: quote every symbol, then answer.

    It reads the request rather than counting calls, so two workers interleaving on one script
    cannot be served each other's turn.

    Args:
        request: The call the worker built.

    Returns:
        A turn asking for one quote per symbol, or the final answer once the quotes are in.
    """
    if request.purpose == FAST_TAKE_PURPOSE:
        return _scripted_take(request)

    tickers = _tickers_asked_about(request)

    ticker_count = len(tickers)

    results_are_in = _results_are_in(request)

    nothing_to_ask = ticker_count == NOTHING_PENDING

    if results_are_in or nothing_to_ask:
        as_of_text = _line_starting_with(request, AS_OF_PREFIX)

        day = as_of_text[:10]

        named = TICKER_SEPARATOR.join(tickers)

        if nothing_to_ask:
            named = NO_TICKERS_TEXT

        answer_block = make_text_block(text=f"Read {named} with {QUOTE_TOOL} as of {day}.")

        answered = make_model_response(
            stop_reason="end_turn",
            content=(answer_block,),
            input_tokens=SOME_INPUT_TOKENS,
            output_tokens=SOME_OUTPUT_TOKENS,
        )

        return answered

    calls: list[ToolUseBlock] = []

    for one_index in range(ticker_count):
        one_call = make_tool_use_block(
            id=f"call-{one_index + 1}",
            name=QUOTE_TOOL,
            input={"ticker": tickers[one_index]},
        )

        calls.append(one_call)

    asked = make_model_response(
        stop_reason="tool_use",
        content=tuple(calls),
        input_tokens=SOME_INPUT_TOKENS,
        output_tokens=SOME_OUTPUT_TOKENS,
    )

    return asked


type ModelTurn = Callable[[ModelRequest], ModelResponse]
"""What one model turn is: the request the worker built in, the response it answers with.

A scenario names its own, so a runaway model that never stops asking for a tool is a scenario's
choice rather than a second copy of this harness.
"""


@dataclass(frozen=True)
class WorkerScenario:
    """One scripted conversation answered by the real worker loop."""

    name: str

    steps: tuple[At, ...]

    fetch_latency_seconds: float

    model_latency_seconds: float = NO_MODEL_LATENCY

    turn: ModelTurn = scripted_turn

    hedge_after_s: float = DEFAULT_HEDGE_AFTER_S
    """How long a quick run may go before a second worker is offered.

    The default is the real threshold, so a scenario shows hedging wherever hedging would really
    happen. A scenario about something else that deliberately makes a quick question take far
    longer than its class allows raises this, because otherwise its golden records two features
    racing and the one it is named for gets lost.
    """


@dataclass(frozen=True)
class WorkerScenarioRun:
    """Everything one played worker scenario left behind."""

    scenario: WorkerScenario

    clock: FakeClock

    gateway: MemoryGateway

    store: MemoryEventStore

    model: ScriptedModel

    market: CountingMarket

    cache: ToolCache

    runner: ModelWorkerRunner

    state: ChatState

    events: tuple[Event, ...]

    entries: tuple[TranscriptEntry, ...]

    labels: dict[str, MessageId]

    rendered: str

    failure: BaseException | None

    drain_rounds: int


def _say_it(
    step: At, gateway: MemoryGateway, actor: ChatActor, labels: dict[str, MessageId]
) -> None:
    """Deliver one member's message and hand it to the actor.

    Args:
        step: What the member said.
        gateway: The platform to deliver through.
        actor: The actor that owns the chat.
        labels: The label table, which this step may add to.
    """
    reply_to: MessageId | None = None

    if step.reply_to is not None:
        reply_to = resolve_reply(actor.state, labels, step.reply_to)

    message = gateway.inject(SCENARIO_CHAT, make_user_id(step.user), step.text, reply_to)

    if step.label is not None:
        labels[step.label] = message.message_id

    actor.submit(Incoming(message=message))


async def _play(
    scenario: WorkerScenario,
    clock: FakeClock,
    gateway: MemoryGateway,
    actor: ChatActor,
    labels: dict[str, MessageId],
) -> None:
    """Walk the timeline, advancing the clock to each moment and saying what it says.

    Args:
        scenario: The scenario being played.
        clock: The clock to advance.
        gateway: The platform to inject into.
        actor: The actor to hand each message to.
        labels: The label table, filled in as steps are played.
    """
    moments = timeline_of(scenario.steps, ())

    for one_moment in moments:
        target_time = SCENARIO_START + timedelta(seconds=one_moment.time_seconds)

        gap_from_now = target_time - clock.now()

        gap = gap_from_now.total_seconds()

        if gap > NO_GAP:
            await clock.advance(gap)

        step = one_moment.step

        assert isinstance(step, At), "this runner plays messages only"

        _say_it(step, gateway, actor, labels)


async def _drain(clock: FakeClock, actor: ChatActor) -> int:
    """Advance time until the chat has nothing left to do, and say how long that took.

    Args:
        clock: The clock to advance.
        actor: The actor to wait for.

    Returns:
        How many rounds of advancing were needed.
    """
    rounds = 0

    while rounds < MAX_DRAIN_ROUNDS:
        await clock.advance(DRAIN_STEP_SECONDS)

        rounds = rounds + 1

        if actor.failure is not None:
            return rounds

        nothing_is_scheduled = clock.pending_count() == NOTHING_PENDING

        if actor.quiet() and nothing_is_scheduled:
            return rounds

    return rounds


def _entries_of(gateway: MemoryGateway) -> tuple[TranscriptEntry, ...]:
    """Return the transcript entries of the scenario's own chat.

    Args:
        gateway: The platform the scenario ran on.

    Returns:
        The entries, in the order the gateway recorded them.
    """
    collected: list[TranscriptEntry] = []

    for one_entry in gateway.transcript():
        if one_entry.chat_id != SCENARIO_CHAT:
            continue

        collected.append(one_entry)

    entries = tuple(collected)

    return entries


def tool_lines_of(events: tuple[Event, ...]) -> tuple[str, ...]:
    """Return one line per tool call the log recorded, with its cache hit.

    Args:
        events: The whole log, in version order.

    Returns:
        The lines, in log order.
    """
    lines: list[str] = []

    for one_event in events:
        if not isinstance(one_event, ToolCalled):
            continue

        lines.append(
            f"{one_event.request_id} {one_event.tool} cache_hit={one_event.cache_hit} "
            f"bucket={one_event.as_of_bucket}"
        )

    return tuple(lines)


def render_worker_run(
    name: str,
    state: ChatState,
    events: tuple[Event, ...],
    entries: tuple[TranscriptEntry, ...],
    market_reads: int,
) -> str:
    """Return the text one worker run is pinned by: the usual three sections and two more.

    Args:
        name: The scenario's name.
        state: The chat as it ended.
        events: The whole log, in version order.
        entries: The chat's transcript entries.
        market_reads: How many reads the market really served.

    Returns:
        The rendered run, with a trailing newline.
    """
    base = render_run(name, state, events, entries)

    lines = tool_lines_of(events)

    tool_text = NO_TOOL_CALLS_TEXT

    if len(lines) > NOTHING_PENDING:
        tool_text = "\n".join(lines)

    sections = [
        base.rstrip("\n"),
        f"-- tools --\n{tool_text}",
        f"-- fetches --\nmarket reads: {market_reads}",
    ]

    joined = SECTION_BREAK.join(sections)

    rendered = f"{joined}\n"

    return rendered


async def run_worker_scenario(scenario: WorkerScenario) -> WorkerScenarioRun:
    """Play one scenario on the real worker loop and return everything it left behind.

    Args:
        scenario: The scenario to play.

    Returns:
        The run, including the rendered transcript the golden is compared against.
    """
    clock = FakeClock(SCENARIO_START)

    gateway = MemoryGateway(clock)

    store = MemoryEventStore()

    ids = SeededIdGen(SCENARIO_SEED)

    intake = OracleIntake(ids)

    market = CountingMarket(FakeMarket(), clock, scenario.fetch_latency_seconds)

    cache = ToolCache(clock)

    steps: list[ScriptStep] = []

    for _ in range(MODEL_STEP_COUNT):
        steps.append(scenario.turn)

    model = ScriptedModel(tuple(steps))

    client: ModelClient = model

    model_is_slow = scenario.model_latency_seconds > NO_MODEL_LATENCY

    if model_is_slow:
        client = SleepingModel(clock, model, scenario.model_latency_seconds)

    worker = Worker(
        client,
        ToolRunner(TOOL_DEFINITIONS),
        market,
        FakePortfolios(),
        cache,
        clock,
        ids,
        WorkerConfig(),
    )

    runner = ModelWorkerRunner(worker)

    slots = SimpleSlotManager(clock, ids, hedge_after_s=scenario.hedge_after_s)

    debouncer = PassThroughDebouncer()

    config = ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig())

    actor = ChatActor(
        SCENARIO_CHAT, store, clock, ids, gateway, intake, runner, slots, debouncer, config
    )

    labels: dict[str, MessageId] = {}

    actor.start()

    try:
        await _play(scenario, clock, gateway, actor, labels)

        drain_rounds = await _drain(clock, actor)
    finally:
        await actor.aclose()

        cache.cancel_in_flight()

        await clock.run_until_idle()

        await slots.aclose()

    stored_events = await store.read(SCENARIO_CHAT)

    events: list[Event] = []

    for one_stored in stored_events:
        events.append(one_stored.event)

    whole_log = tuple(events)

    entries = _entries_of(gateway)

    if actor.failure is None:
        check_invariants(SCENARIO_CHAT, whole_log, actor.state)

    rendered = render_worker_run(
        scenario.name, actor.state, whole_log, entries, market.total_reads()
    )

    run = WorkerScenarioRun(
        scenario=scenario,
        clock=clock,
        gateway=gateway,
        store=store,
        model=model,
        market=market,
        cache=cache,
        runner=runner,
        state=actor.state,
        events=whole_log,
        entries=entries,
        labels=labels,
        rendered=rendered,
        failure=actor.failure,
        drain_rounds=drain_rounds,
    )

    return run


def check_worker_golden(run: WorkerScenarioRun) -> None:
    """Compare one run against its golden, or rewrite the golden when asked to.

    Args:
        run: The played scenario.

    Raises:
        AssertionError: If the golden is missing, or the run no longer renders the same way.
    """
    check_rendered(run.scenario.name, run.rendered)
