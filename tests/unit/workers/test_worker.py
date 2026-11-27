"""The worker loop: scripted conversations, concurrent tools, error mapping and cancellation."""

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import get_args

import pytest

from chatagent.actor.chat_actor import ChatContext
from chatagent.actor.effects import StartWorker
from chatagent.actor.inputs import WorkerErrored, WorkerReported
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.market_fake import FakeMarket, FakePortfolios
from chatagent.adapters.model_scripted import ScriptedModel, ScriptStep
from chatagent.domain.events import MAX_ANSWER_LENGTH, MAX_FAST_TAKE_LENGTH
from chatagent.domain.ids import (
    ChatId,
    Revision,
    WorkerId,
    make_chat_id,
    make_request_id,
    make_revision,
    make_worker_id,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import CostClass, RequestSpec
from chatagent.ports.model import (
    STRICT_SCHEMA_KEYWORDS,
    BadRequestError,
    ModelClient,
    ModelError,
    ModelRequest,
    ModelResponse,
    ModelTimeoutError,
    RateLimitedError,
    ServerError,
    TextBlock,
    ToolResultBlock,
)
from chatagent.sim.worker_runner import ModelWorkerRunner
from chatagent.workers.cache import ToolCache
from chatagent.workers.tools import (
    QUOTE_BUCKET_SECONDS,
    QUOTE_TTL_SECONDS,
    TOOL_DEFINITIONS,
    TOOL_SPECS,
    QuoteInput,
    ToolOutcome,
    ToolRunner,
)
from chatagent.workers.worker import (
    CONTEXT_HEADING,
    DEFAULT_BUDGETS,
    DEFAULT_WORKER_MODEL,
    FAST_TAKE_MAX_TOKENS,
    FAST_TAKE_REQUIRED_PHRASES,
    FAST_TAKE_SYSTEM_PROMPT,
    MAX_PROMPT_CHARACTERS,
    REQUIRED_PROMPT_PHRASES,
    WORKER_SYSTEM_PROMPT,
    Budget,
    Steer,
    SteerAck,
    SteerQueue,
    Worker,
    WorkerAnswer,
    WorkerConfig,
    WorkerFailure,
    WorkerJob,
    WorkerOutcome,
    answer_of,
    assistant_message_of,
    build_worker_request,
    chat_context_text,
    checked_fast_take_prompt,
    checked_worker_prompt,
    empty_answer_reason,
    failure_reason_for,
    one_line,
    opening_messages,
    request_text,
    retry_after_of,
    steer_text,
    tool_results_message,
    tool_uses_of,
)
from tests.builders import (
    make_chat_message,
    make_model_response,
    make_redacted_thinking_block,
    make_request_spec,
    make_text_block,
    make_thinking_block,
    make_tool_call_record,
    make_tool_result_block,
    make_tool_use_block,
)
from tests.fakes.market_counting import NO_LATENCY, CountingMarket

AS_OF = datetime(2026, 1, 2, 15, 0, tzinfo=UTC)

CLOCK_START = datetime(2026, 1, 2, 15, 0, tzinfo=UTC)

CHAT: ChatId = make_chat_id("demo-chat")

NVDA_QUESTION = "what's the price of NVDA?"

FETCH_LATENCY_SECONDS = 4.0

MAX_ADVANCES = 4

A_SEED = 7

PART_6_2_TURN_CAP = 16

ONE_SECOND = 1.0

ONE_TOKEN = 1

NO_TOKENS_AT_ALL = 0

THINKING_TEXT = "the member probably means the chipmaker and not the fund"

THINKING_SIGNATURE = "sig_a3"

REDACTED_DATA = "EncRypTeD"

SONNET_WORKER_MODEL = "claude-sonnet-5-5"


def spec_for(
    question: str, tickers: tuple[str, ...], cost_class: CostClass = "quick"
) -> RequestSpec:
    """Return a quick request spec for one question."""
    built = make_request_spec(
        question=question, tickers=tickers, as_of=AS_OF, cost_class=cost_class
    )

    return built


def message_from(sender: str, text: str, seq: int) -> ChatMessage:
    """Return one chat message at one arrival position."""
    built = make_chat_message(
        message_id=f"msg_{seq:06d}",
        chat_id=CHAT,
        sender=sender,
        text=text,
        reply_to=None,
        received_at=AS_OF,
        seq=seq,
    )

    return built


class SteerRecorder:
    """Collects the revisions one run says it has steered to, in the order it says them."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.revisions: list[Revision] = []

    def __call__(self, revision: Revision) -> None:
        """Record one revision a run has moved to.

        Args:
            revision: The revision the run is now answering.
        """
        self.revisions.append(revision)


def job_for(
    question: str,
    tickers: tuple[str, ...],
    revision: int,
    messages: tuple[ChatMessage, ...],
    worker_number: int,
    steer_applied: SteerAck | None = None,
) -> WorkerJob:
    """Return the job one run is given."""
    acknowledge = steer_applied

    if acknowledge is None:
        acknowledge = SteerRecorder()

    built = WorkerJob(
        chat_id=CHAT,
        request_id=make_request_id(f"req_0001_0000000{worker_number}"),
        worker_id=make_worker_id(f"wrk_0001_0000000{worker_number}"),
        revision=Revision(revision),
        spec=spec_for(question, tickers),
        recent_messages=messages,
        steer_applied=acknowledge,
    )

    return built


def a_job() -> WorkerJob:
    """Return the job every single-run test uses."""
    messages = (message_from("alice", NVDA_QUESTION, 0),)

    built = job_for(NVDA_QUESTION, ("NVDA",), 1, messages, 0)

    return built


def job_of_class(cost_class: CostClass, steer_applied: SteerAck | None = None) -> WorkerJob:
    """Return a job of one cost class, so the run reads that class's own budget."""
    acknowledge = steer_applied

    if acknowledge is None:
        acknowledge = SteerRecorder()

    spec = make_request_spec(
        question=NVDA_QUESTION, tickers=("NVDA",), as_of=AS_OF, cost_class=cost_class
    )

    messages = (message_from("alice", NVDA_QUESTION, 0),)

    built = WorkerJob(
        chat_id=CHAT,
        request_id=make_request_id("req_0001_00000000"),
        worker_id=make_worker_id("wrk_0001_00000000"),
        revision=Revision(1),
        spec=spec,
        recent_messages=messages,
        steer_applied=acknowledge,
    )

    return built


def text_turn(text: str) -> ModelResponse:
    """Return a final turn carrying one piece of text."""
    block = make_text_block(text=text)

    built = make_model_response(
        stop_reason="end_turn", content=(block,), input_tokens=10, output_tokens=5
    )

    return built


def quote_turn(call_id: str, ticker: str) -> ModelResponse:
    """Return a turn asking for one quote."""
    block = make_tool_use_block(id=call_id, name="get_quote", input={"ticker": ticker})

    built = make_model_response(
        stop_reason="tool_use", content=(block,), input_tokens=10, output_tokens=5
    )

    return built


def expensive_quote_turn(call_id: str, input_tokens: int, output_tokens: int) -> ModelResponse:
    """Return a turn asking for one quote and reporting what it cost."""
    block = make_tool_use_block(id=call_id, name="get_quote", input={"ticker": "NVDA"})

    built = make_model_response(
        stop_reason="tool_use",
        content=(block,),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return built


def reasoned_quote_turn(call_id: str, ticker: str) -> ModelResponse:
    """Return a turn that reasoned, had some reasoning redacted, and then asked for a quote."""
    thinking = make_thinking_block(thinking=THINKING_TEXT, signature=THINKING_SIGNATURE)

    redacted = make_redacted_thinking_block(data=REDACTED_DATA)

    call = make_tool_use_block(id=call_id, name="get_quote", input={"ticker": ticker})

    built = make_model_response(
        stop_reason="tool_use",
        content=(thinking, redacted, call),
        input_tokens=10,
        output_tokens=5,
    )

    return built


def reasoned_text_turn(text: str) -> ModelResponse:
    """Return a final turn that reasoned first and then said one piece of text."""
    thinking = make_thinking_block(thinking=THINKING_TEXT, signature=THINKING_SIGNATURE)

    said = make_text_block(text=text)

    built = make_model_response(
        stop_reason="end_turn", content=(thinking, said), input_tokens=10, output_tokens=5
    )

    return built


def two_quote_turn(first_ticker: str, second_ticker: str) -> ModelResponse:
    """Return a turn asking for two quotes at once."""
    first = make_tool_use_block(id="call-1", name="get_quote", input={"ticker": first_ticker})

    second = make_tool_use_block(id="call-2", name="get_quote", input={"ticker": second_ticker})

    built = make_model_response(
        stop_reason="tool_use", content=(first, second), input_tokens=10, output_tokens=5
    )

    return built


@dataclass
class Parts:
    """One wired worker and everything a test reads back off it."""

    worker: Worker

    clock: FakeClock

    market: CountingMarket

    cache: ToolCache

    ids: SeededIdGen


def parts_for(steps: tuple[ScriptStep, ...], latency_seconds: float) -> Parts:
    """Return a worker on a scripted model, a counting market and a fresh cache."""
    clock = FakeClock(CLOCK_START)

    market = CountingMarket(FakeMarket(), clock, latency_seconds)

    cache = ToolCache(clock)

    ids = SeededIdGen(A_SEED)

    model = ScriptedModel(steps)

    worker = Worker(
        model,
        ToolRunner(TOOL_DEFINITIONS),
        market,
        FakePortfolios(),
        cache,
        clock,
        ids,
        WorkerConfig(),
    )

    built = Parts(worker=worker, clock=clock, market=market, cache=cache, ids=ids)

    return built


def parts_on(model: ModelClient, latency_seconds: float) -> Parts:
    """Return a worker on a model a test built itself."""
    clock = FakeClock(CLOCK_START)

    market = CountingMarket(FakeMarket(), clock, latency_seconds)

    cache = ToolCache(clock)

    ids = SeededIdGen(A_SEED)

    worker = Worker(
        model,
        ToolRunner(TOOL_DEFINITIONS),
        market,
        FakePortfolios(),
        cache,
        clock,
        ids,
        WorkerConfig(),
    )

    built = Parts(worker=worker, clock=clock, market=market, cache=cache, ids=ids)

    return built


EVENT_WAIT_SECONDS = 2.0


async def reached(event: asyncio.Event) -> None:
    """Wait for one event, with a bound so a run that never gets there fails here.

    An unbounded wait on an event a mutated worker never sets turns a behaviour regression into a
    timeout stack dump two minutes later, which names nothing. This fails in two seconds and says
    what it was waiting for.

    Args:
        event: The event the run is expected to set.
    """
    try:
        await asyncio.wait_for(event.wait(), EVENT_WAIT_SECONDS)
    except TimeoutError:
        pytest.fail("the run never reached the point this test waits for")


async def finished(clock: FakeClock, running: "asyncio.Task[WorkerOutcome]") -> WorkerOutcome:
    """Return what one run came to, advancing the clock a bounded number of times.

    The bound is what keeps a test honest: a worker that needs more fetches than this test
    scripted fails here in a second, rather than waiting on a clock nobody will advance until
    pytest-timeout kills the whole run two minutes later.

    Args:
        clock: The clock to advance.
        running: The run to wait for.

    Returns:
        The run's outcome.
    """
    rounds = 0

    while rounds < MAX_ADVANCES:
        rounds = rounds + 1

        if running.done():
            break

        await clock.advance(FETCH_LATENCY_SECONDS)

    if not running.done():
        running.cancel()

        with pytest.raises(asyncio.CancelledError):
            await running

        pytest.fail(f"the run was still going after {MAX_ADVANCES} clock steps")

    outcome = await running

    return outcome


class SuspendingModel:
    """A model whose call never answers, so a test can cancel a worker inside it."""

    def __init__(self) -> None:
        """Start with nobody waiting."""
        self.entered = asyncio.Event()

        self.calls = 0

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Announce the call and then wait forever.

        Args:
            request: The call, which is recorded only by its count.

        Returns:
            Nothing: this never returns.
        """
        self.calls = self.calls + 1

        self.entered.set()

        forever = asyncio.Event()

        await forever.wait()

        raise AssertionError("the suspending model was released")


class QuoteThenSilentModel:
    """Asks for one quote, and then never answers again, so a run reaches its wall deadline.

    The second call is what a steer is read at, so a test can breach the wall budget with the run
    standing on the revision an amendment moved it to.
    """

    def __init__(self) -> None:
        """Start with nothing asked."""
        self.calls = 0

        self.second_call_started = asyncio.Event()

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Ask for a quote the first time, then wait forever.

        Args:
            request: The call, which is recorded only by its count.

        Returns:
            The quote turn, on the first call only.
        """
        self.calls = self.calls + 1

        first_call = self.calls == 1

        if first_call:
            return quote_turn("call-1", "NVDA")

        self.second_call_started.set()

        forever = asyncio.Event()

        await forever.wait()

        raise AssertionError("the silent model was released")


def test_the_prompt_is_under_its_character_cap() -> None:
    """The deliverable a person reads has one hard size, checked at import and here."""
    length = len(WORKER_SYSTEM_PROMPT)

    assert length < MAX_PROMPT_CHARACTERS, f"the worker prompt is {length} characters"


def test_the_prompt_states_every_rule_it_must() -> None:
    """Tools for every number, the as_of date, and no personal investment advice."""
    lowered = WORKER_SYSTEM_PROMPT.lower()

    for one_phrase in REQUIRED_PROMPT_PHRASES:
        assert one_phrase in lowered, f"the prompt no longer says {one_phrase!r}"


def test_a_prompt_over_the_cap_is_refused() -> None:
    """A prompt that grew past the cap fails the loader rather than reaching a model."""
    padding = "x" * MAX_PROMPT_CHARACTERS

    too_long = f"{WORKER_SYSTEM_PROMPT}{padding}"

    with pytest.raises(ValueError, match="over the 3500 cap"):
        checked_worker_prompt(too_long)


def test_a_prompt_that_lost_a_rule_is_refused() -> None:
    """Rewording the prompt out of one of its three rules fails the loader."""
    without_the_tool_rule = WORKER_SYSTEM_PROMPT.replace("tool for every number", "best guess")

    with pytest.raises(ValueError, match="tool for every number"):
        checked_worker_prompt(without_the_tool_rule)


def test_the_prompt_file_is_what_the_module_serves() -> None:
    """The prompt is data in the package, not a literal in the module."""
    assert WORKER_SYSTEM_PROMPT.startswith("# Castle research worker")


@pytest.mark.parametrize(
    ("raw", "limit", "expected"),
    [
        ("one line", 20, "one line"),
        ("two\nlines  here", 20, "two lines here"),
        ("abcdefghij", 5, "abcd…"),
    ],
)
def test_one_line_flattens_and_shortens(raw: str, limit: int, expected: str) -> None:
    """A question with newlines becomes one line, and a long one is cut with an ellipsis."""
    assert one_line(raw, limit) == expected


def test_a_configuration_with_no_model_name_is_refused() -> None:
    """A model name of spaces would build a request no provider could serve."""
    with pytest.raises(ValueError, match="needs a model name"):
        WorkerConfig(model="  ")


def test_a_configuration_with_no_room_to_answer_is_refused() -> None:
    """``max_tokens`` is a positive number, checked where it is set."""
    with pytest.raises(ValueError, match="max_tokens must be positive"):
        WorkerConfig(max_tokens=0)


def test_a_temperature_below_nought_is_refused() -> None:
    """The model port's bound is validated here too, so a bad config fails at construction."""
    with pytest.raises(ValueError, match="temperature must be between"):
        WorkerConfig(temperature=-0.1)


def test_a_temperature_above_one_is_refused() -> None:
    """The upper end of the range is checked as well as the lower."""
    with pytest.raises(ValueError, match="temperature must be between"):
        WorkerConfig(temperature=1.5)


def test_the_default_configuration_names_the_worker_model() -> None:
    """The model comes from config, and its default is the one part 6.4 will wire."""
    config = WorkerConfig()

    assert config.model == DEFAULT_WORKER_MODEL


def test_the_default_worker_model_is_the_sonnet_the_wiring_names() -> None:
    """One line decides which model every worker run calls, and this is the value it holds."""
    assert DEFAULT_WORKER_MODEL == SONNET_WORKER_MODEL

    config = WorkerConfig()

    assert config.model == SONNET_WORKER_MODEL


def test_a_steer_queue_hands_back_everything_put_in_it_once() -> None:
    """Draining takes every amendment in order and leaves the queue empty."""
    queue = SteerQueue()

    assert queue.drain() == ()

    first = Steer(spec=spec_for("first", ("NVDA",)), revision=Revision(2))

    second = Steer(spec=spec_for("second", ("AMD",)), revision=Revision(3))

    queue.put(first)

    queue.put(second)

    assert queue.drain() == (first, second)

    assert queue.drain() == ()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RateLimitedError(2.5), "rate_limited"),
        (ServerError("the provider fell over"), "server_error"),
        (ModelTimeoutError("it never answered"), "timeout"),
        (BadRequestError("it refused the request"), "bad_request"),
        (ModelError("something new"), "internal"),
    ],
)
def test_every_provider_error_maps_to_one_reason(error: ModelError, expected: str) -> None:
    """The four known failures are the spec's four; anything else is internal and not retried."""
    assert failure_reason_for(error) == expected


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RateLimitedError(9.0), 9.0),
        (RateLimitedError(None), None),
        (ServerError("no guidance"), None),
    ],
)
def test_only_a_rate_limit_carries_a_wait(error: ModelError, expected: float | None) -> None:
    """A retry delay is what the provider asked for, never a number this system invented."""
    assert retry_after_of(error) == expected


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [("max_tokens", "budget_tokens"), ("end_turn", "internal"), ("refusal", "internal")],
)
def test_a_final_turn_with_no_text_is_classified_by_its_stop_reason(
    stop_reason: str, expected: str
) -> None:
    """An answer cut off before it began is a token budget; anything else empty is a bug."""
    assert empty_answer_reason(stop_reason) == expected


def test_the_context_block_names_every_recent_message() -> None:
    """A worker is told who said what, oldest first."""
    messages = (message_from("alice", "morning", 0), message_from("bob", NVDA_QUESTION, 1))

    rendered = chat_context_text(messages)

    lines = rendered.split("\n")

    assert lines[0] == CONTEXT_HEADING

    assert lines[1] == "alice: morning"

    assert lines[2] == f"bob: {NVDA_QUESTION}"


def test_the_request_block_carries_the_question_tickers_as_of_and_revision() -> None:
    """Everything the worker must state in its answer is in the request block."""
    rendered = request_text(spec_for(NVDA_QUESTION, ("NVDA", "AMD")), Revision(3))

    assert f"question: {NVDA_QUESTION}" in rendered

    assert "tickers: NVDA, AMD" in rendered

    assert f"as_of: {AS_OF.isoformat()}" in rendered

    assert "revision: 3" in rendered


def test_a_request_with_no_tickers_says_so() -> None:
    """A question naming no symbol still renders a tickers line, so the field is never missing."""
    rendered = request_text(spec_for("how are markets today?", ()), Revision(1))

    assert "tickers: none" in rendered


def test_a_steer_tells_the_worker_which_revision_it_is_now_answering() -> None:
    """The wording is spec section 8's, because the model is being asked to drop work."""
    rendered = steer_text(spec_for("make it five years", ("NVDA",)), Revision(2))

    assert rendered == (
        "The request is now revision 2: make it five years. Discard anything that conflicts."
    )


def test_a_conversation_opens_with_the_chat_then_the_request() -> None:
    """The volatile half sits last, so two questions in one chat share a prefix."""
    messages = (message_from("alice", NVDA_QUESTION, 0),)

    opened = opening_messages(spec_for(NVDA_QUESTION, ("NVDA",)), Revision(1), messages)

    assert len(opened) == 2

    first_block = opened[0].content[0]

    assert isinstance(first_block, TextBlock)

    assert first_block.text.startswith(CONTEXT_HEADING)

    second_block = opened[1].content[0]

    assert isinstance(second_block, TextBlock)

    assert "question:" in second_block.text


def test_a_chat_with_no_messages_opens_with_the_request_alone() -> None:
    """An empty context is left out rather than sent as a heading with nothing under it."""
    opened = opening_messages(spec_for(NVDA_QUESTION, ("NVDA",)), Revision(1), ())

    assert len(opened) == 1

    only_block = opened[0].content[0]

    assert isinstance(only_block, TextBlock)

    assert "question:" in only_block.text


def test_a_worker_request_offers_every_tool_and_forces_none() -> None:
    """Part 5.1 measured a forced choice returning 400, and the last turn is text by design."""
    opened = opening_messages(spec_for(NVDA_QUESTION, ("NVDA",)), Revision(1), ())

    request = build_worker_request(opened, WorkerConfig())

    assert request.purpose == "worker"

    assert request.model == DEFAULT_WORKER_MODEL

    assert request.system == WORKER_SYSTEM_PROMPT

    assert request.tools == TOOL_SPECS

    assert request.tool_choice == "auto"

    assert request.temperature == 0.0


def test_the_tools_offered_carry_no_keyword_outside_the_confirmed_subset() -> None:
    """Pydantic emits a ``title`` per model and per field; the spec drops it on the way out.

    The provider accepts ``title``: a strict tool carrying one returned 200 when it was probed, so
    this is not about a request being refused. It is so that one list of permitted keywords
    describes what the model is actually offered.
    """
    first_schema = TOOL_SPECS[0].input_schema

    assert isinstance(first_schema, dict)

    assert "title" not in first_schema

    for one_keyword in first_schema:
        assert one_keyword in STRICT_SCHEMA_KEYWORDS


def test_a_response_is_read_for_its_calls_and_its_text() -> None:
    """A turn's tool calls come back in order, and its text comes back stripped and joined."""
    first_call = make_tool_use_block(id="call-1", name="get_quote", input={"ticker": "NVDA"})

    said = make_text_block(text="  thinking about it  ")

    second_call = make_tool_use_block(id="call-2", name="get_quote", input={"ticker": "AMD"})

    response = make_model_response(
        stop_reason="tool_use",
        content=(first_call, said, second_call),
        input_tokens=1,
        output_tokens=1,
    )

    calls = tool_uses_of(response)

    assert len(calls) == 2

    assert calls[0].id == "call-1"

    assert calls[1].id == "call-2"

    assert answer_of(response) == "thinking about it"


def test_a_turn_with_no_text_reads_as_no_answer() -> None:
    """An answer of nothing is distinguishable from an answer, which is what classifies it."""
    response = quote_turn("call-1", "NVDA")

    assert answer_of(response) == ""


def test_the_model_turn_and_its_results_go_back_as_two_messages() -> None:
    """Every result of one turn travels in a single user message, in call order."""
    response = two_quote_turn("NVDA", "AMD")

    assistant = assistant_message_of(response)

    assert assistant.role == "assistant"

    assert assistant.content == response.content


def test_results_of_one_turn_share_one_user_message() -> None:
    """Splitting them teaches the model to stop asking for several tools at once."""
    first = make_tool_result_block(tool_use_id="call-1", content="{}", is_error=False)

    second = make_tool_result_block(tool_use_id="call-2", content="{}", is_error=True)

    outcomes = outcomes_of((first, second))

    message = tool_results_message(outcomes)

    assert message.role == "user"

    assert len(message.content) == 2

    assert message.content[0] == first

    assert message.content[1] == second


def outcomes_of(results: tuple[ToolResultBlock, ...]) -> tuple[ToolOutcome, ...]:
    """Return one outcome per result, each with a record this test does not read."""
    collected: list[ToolOutcome] = []

    for one_result in results:
        record = make_tool_call_record(
            tool="get_quote", args_hash="a" * 16, cache_hit=False, as_of_bucket=0
        )

        collected.append(ToolOutcome(result=one_result, record=record))

    outcomes = tuple(collected)

    return outcomes


async def test_a_single_turn_conversation_answers_without_a_tool() -> None:
    """A model that asks for no tool has answered, and the answer is what it said."""
    parts = parts_for((text_turn("NVDA closed at nothing you should act on."),), NO_LATENCY)

    outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerAnswer)

    assert outcome.answer == "NVDA closed at nothing you should act on."

    assert outcome.revision == Revision(1)

    assert outcome.tool_calls == ()

    assert outcome.model_call_id is not None


async def test_a_two_turn_conversation_runs_the_tool_and_answers_from_its_result() -> None:
    """The result of the first turn is in the second turn's messages, under its own call id."""
    model = ScriptedModel((quote_turn("call-1", "NVDA"), text_turn("NVDA: read as of 2 January.")))

    parts = parts_on(model, NO_LATENCY)

    outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerAnswer)

    assert outcome.answer == "NVDA: read as of 2 January."

    assert len(outcome.tool_calls) == 1

    assert outcome.tool_calls[0].tool == "get_quote"

    assert outcome.tool_calls[0].cache_hit is False

    assert parts.market.quote_reads == 1

    second_call = model.calls[1]

    assert len(second_call.messages) == 4

    assert second_call.messages[2].role == "assistant"

    results_message = second_call.messages[3]

    assert results_message.role == "user"

    result_block = results_message.content[0]

    assert isinstance(result_block, ToolResultBlock)

    assert result_block.tool_use_id == "call-1"

    assert result_block.is_error is False

    assert "NVDA" in result_block.content


async def test_every_block_of_a_reasoned_turn_goes_back_in_the_next_turn() -> None:
    """The model's own turn travels back whole: reasoning, redacted reasoning and the call.

    The provider refuses a turn whose thinking was rewritten or dropped, so a loop that handed
    back only the blocks it reads itself would break the next call rather than save a token.
    """
    first_turn = reasoned_quote_turn("call-1", "NVDA")

    model = ScriptedModel((first_turn, text_turn("NVDA: read as of 2 January.")))

    parts = parts_on(model, NO_LATENCY)

    outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerAnswer)

    second_call = model.calls[1]

    assistant_message = second_call.messages[2]

    assert assistant_message.role == "assistant"

    assert assistant_message.content == first_turn.content


async def test_an_answer_and_every_log_line_leave_the_thinking_behind(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reasoning goes back to the model and nowhere else: not into the answer, not into a log."""
    model = ScriptedModel(
        (reasoned_quote_turn("call-1", "NVDA"), reasoned_text_turn("NVDA: read as of 2 January."))
    )

    parts = parts_on(model, NO_LATENCY)

    with caplog.at_level("DEBUG"):
        outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerAnswer)

    assert outcome.answer == "NVDA: read as of 2 January."

    assert THINKING_TEXT not in outcome.answer

    own_lines: list[str] = []

    for one_record in caplog.records:
        if one_record.name.startswith("chatagent"):
            own_lines.append(one_record.getMessage())

    own_text = "\n".join(own_lines)

    assert THINKING_TEXT not in own_text

    assert THINKING_SIGNATURE not in own_text

    assert REDACTED_DATA not in own_text


async def test_two_calls_in_one_turn_run_together_and_come_back_in_order() -> None:
    """One turn's calls overlap on the clock, and their records stay in the order asked."""
    model = ScriptedModel((two_quote_turn("NVDA", "AMD"), text_turn("Both read.")))

    parts = parts_on(model, FETCH_LATENCY_SECONDS)

    running = asyncio.ensure_future(parts.worker.run(a_job()))

    await reached(parts.market.first_read_started)

    outcome = await finished(parts.clock, running)

    assert isinstance(outcome, WorkerAnswer)

    assert parts.market.most_in_flight == 2, "the two calls of one turn did not overlap"

    assert parts.market.quote_reads == 2

    tools_called = (outcome.tool_calls[0].tool, outcome.tool_calls[1].tool)

    assert tools_called == ("get_quote", "get_quote")

    first_arguments = model.calls[1].messages[3].content[0]

    assert isinstance(first_arguments, ToolResultBlock)

    assert first_arguments.tool_use_id == "call-1"


async def test_a_tool_that_refuses_comes_back_as_a_result_the_loop_carries_on_from() -> None:
    """A typo'd symbol is an error result, not a dead worker."""
    model = ScriptedModel(
        (quote_turn("call-1", "NOPE"), text_turn("I could not read that symbol."))
    )

    parts = parts_on(model, NO_LATENCY)

    outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerAnswer)

    assert outcome.answer == "I could not read that symbol."

    assert len(outcome.tool_calls) == 1

    refusal = model.calls[1].messages[3].content[0]

    assert isinstance(refusal, ToolResultBlock)

    assert refusal.is_error is True


@pytest.mark.parametrize(
    ("error", "reason", "retry_after"),
    [
        (RateLimitedError(12.0), "rate_limited", 12.0),
        (ServerError("fell over"), "server_error", None),
        (ModelTimeoutError("never answered"), "timeout", None),
        (BadRequestError("refused"), "bad_request", None),
    ],
)
async def test_a_provider_failure_is_reported_not_raised(
    error: ModelError, reason: str, retry_after: float | None
) -> None:
    """Every ModelError becomes a failure the chat can decide about, carrying its own wait."""
    parts = parts_for((error,), NO_LATENCY)

    outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == reason

    assert outcome.retry_after == retry_after

    assert outcome.revision == Revision(1)


async def test_a_failure_logs_the_three_ids_every_line_carries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run that produced no answer is readable in the log by chat, request and revision."""
    parts = parts_for((ServerError("fell over"),), NO_LATENCY)

    job = a_job()

    with caplog.at_level("WARNING"):
        await parts.worker.run(job)

    assert "worker produced no answer" in caplog.text

    assert f"chat_id={job.chat_id}" in caplog.text

    assert f"request_id={job.request_id}" in caplog.text

    assert "revision=1" in caplog.text

    assert "reason=server_error" in caplog.text


async def test_a_cancellation_inside_a_model_call_is_re_raised() -> None:
    """The actor only cancels work nobody wants, so a cancelled run reports nothing at all."""
    model = SuspendingModel()

    parts = parts_on(model, NO_LATENCY)

    running = asyncio.ensure_future(parts.worker.run(a_job()))

    await reached(model.entered)

    running.cancel()

    with pytest.raises(asyncio.CancelledError):
        await running

    assert running.cancelled()


async def test_a_cancellation_inside_a_tool_call_is_re_raised() -> None:
    """A worker cancelled mid-fetch is cancelled, not a failure the chat would apologise for."""
    model = ScriptedModel((quote_turn("call-1", "NVDA"), text_turn("never reached")))

    parts = parts_on(model, FETCH_LATENCY_SECONDS)

    running = asyncio.ensure_future(parts.worker.run(a_job()))

    await reached(parts.market.first_read_started)

    running.cancel()

    with pytest.raises(asyncio.CancelledError):
        await running

    assert running.cancelled()

    await parts.clock.advance(FETCH_LATENCY_SECONDS)


@pytest.mark.parametrize(
    ("cost_class", "turns", "tokens", "wall_s"),
    [
        ("quick", 4, 12_000, 30.0),
        ("medium", 8, 15_000, 90.0),
        ("deep", 16, 22_000, 300.0),
    ],
)
def test_the_table_names_one_budget_per_cost_class(
    cost_class: CostClass, turns: int, tokens: int, wall_s: float
) -> None:
    """The three classes each have their own three limits, and these are the numbers."""
    budget = DEFAULT_BUDGETS[cost_class]

    assert budget.turns == turns

    assert budget.tokens == tokens

    assert budget.wall_s == wall_s


def test_the_table_covers_every_cost_class() -> None:
    """A class with no budget would be a request nothing stopped, so the table has all three."""
    every_cost_class = get_args(CostClass)

    assert len(every_cost_class) == 3

    for one_cost_class in every_cost_class:
        assert one_cost_class in DEFAULT_BUDGETS, f"{one_cost_class} has no budget"


def test_no_cost_class_may_run_longer_than_the_cap_part_6_2_shipped() -> None:
    """The hard cap this part replaced was sixteen turns, and no budget is allowed above it."""
    assert DEFAULT_BUDGETS["deep"].turns == PART_6_2_TURN_CAP

    for one_budget in DEFAULT_BUDGETS.values():
        assert one_budget.turns <= PART_6_2_TURN_CAP, "a cost class may now run longer than before"


@pytest.mark.parametrize(
    ("turns", "tokens", "wall_s", "message"),
    [
        (0, 20_000, 30.0, "at least one turn"),
        (4, 0, 30.0, "positive token limit"),
        (4, 20_000, 0.0, "positive wall limit"),
    ],
)
def test_a_budget_no_run_could_live_inside_is_refused(
    turns: int, tokens: int, wall_s: float, message: str
) -> None:
    """A budget of nothing would fail every request before it had asked anything."""
    with pytest.raises(ValueError, match=message):
        Budget(turns=turns, tokens=tokens, wall_s=wall_s)


def test_a_configuration_that_forgot_a_cost_class_is_refused() -> None:
    """The table is checked where it is set, not on the first request of the missing class."""
    half_a_table: dict[CostClass, Budget] = {
        "quick": DEFAULT_BUDGETS["quick"],
        "medium": DEFAULT_BUDGETS["medium"],
    }

    with pytest.raises(ValueError, match="no budget for the deep cost class"):
        WorkerConfig(budgets=half_a_table)


@pytest.mark.parametrize("cost_class", ["quick", "medium", "deep"])
async def test_the_turn_budget_of_each_class_stops_a_model_that_never_answers(
    cost_class: CostClass,
) -> None:
    """A model that asks for a tool on every turn is given its class's turns and no more."""
    budget = DEFAULT_BUDGETS[cost_class]

    steps: list[ScriptStep] = []

    for one_turn in range(budget.turns + 2):
        steps.append(quote_turn(f"call-{one_turn}", "NVDA"))

    model = ScriptedModel(tuple(steps))

    parts = parts_on(model, NO_LATENCY)

    outcome = await parts.worker.run(job_of_class(cost_class))

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == "budget_turns"

    assert outcome.retry_after is None

    assert len(model.calls) == budget.turns


async def test_the_token_budget_stops_a_run_that_has_spent_it() -> None:
    """One turn over the token budget is the last turn: the run does not ask again."""
    budget = DEFAULT_BUDGETS["quick"]

    over_the_budget = expensive_quote_turn("call-1", budget.tokens, ONE_TOKEN)

    model = ScriptedModel((over_the_budget, text_turn("never reached")))

    parts = parts_on(model, NO_LATENCY)

    outcome = await parts.worker.run(job_of_class("quick"))

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == "budget_tokens"

    assert outcome.retry_after is None

    assert len(model.calls) == 1, "the run asked again after its token budget was spent"


async def test_a_run_exactly_at_its_token_budget_may_ask_once_more() -> None:
    """The breach is spending *over* the budget, so a run that spent all of it is still allowed."""
    budget = DEFAULT_BUDGETS["quick"]

    exactly_the_budget = expensive_quote_turn("call-1", budget.tokens, NO_TOKENS_AT_ALL)

    model = ScriptedModel((exactly_the_budget, text_turn("NVDA: read as of 2 January.")))

    parts = parts_on(model, NO_LATENCY)

    outcome = await parts.worker.run(job_of_class("quick"))

    assert isinstance(outcome, WorkerAnswer)

    assert len(model.calls) == 2


async def test_an_answer_that_cost_more_than_the_budget_is_still_the_answer() -> None:
    """The budget is checked before a turn is spent, so an answer in hand is never discarded."""
    budget = DEFAULT_BUDGETS["quick"]

    said = make_text_block(text="NVDA: read as of 2 January.")

    costly = make_model_response(
        stop_reason="end_turn",
        content=(said,),
        input_tokens=budget.tokens,
        output_tokens=budget.tokens,
    )

    parts = parts_for((costly,), NO_LATENCY)

    outcome = await parts.worker.run(job_of_class("quick"))

    assert isinstance(outcome, WorkerAnswer)

    assert outcome.answer == "NVDA: read as of 2 January."


async def test_the_wall_budget_fires_on_the_clock_and_not_a_second_early() -> None:
    """Virtual time breaches a thirty-second budget in milliseconds, exactly at the deadline."""
    budget = DEFAULT_BUDGETS["quick"]

    model = SuspendingModel()

    parts = parts_on(model, NO_LATENCY)

    running = asyncio.ensure_future(parts.worker.run(job_of_class("quick")))

    await reached(model.entered)

    await parts.clock.advance(budget.wall_s - ONE_SECOND)

    assert not running.done(), "the wall budget fired before its deadline"

    await parts.clock.advance(ONE_SECOND)

    assert running.done(), "the wall budget never fired"

    outcome = await running

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == "budget_wall"

    assert outcome.retry_after is None

    elapsed = parts.clock.now() - CLOCK_START

    assert elapsed == timedelta(seconds=budget.wall_s)


async def test_a_wall_breach_reports_the_revision_the_run_had_steered_to() -> None:
    """The loop that knew the revision is cancelled, so the breach reads the run's progress."""
    budget = DEFAULT_BUDGETS["quick"]

    amended = spec_for("make it the last five years for NVDA", ("NVDA",))

    recorder = SteerRecorder()

    job = job_of_class("quick", recorder)

    model = QuoteThenSilentModel()

    parts = parts_on(model, FETCH_LATENCY_SECONDS)

    running = asyncio.ensure_future(parts.worker.run(job))

    await reached(parts.market.first_read_started)

    landed = parts.worker.steer(job.worker_id, amended, Revision(2))

    assert landed is True

    await parts.clock.advance(FETCH_LATENCY_SECONDS)

    await reached(model.second_call_started)

    assert recorder.revisions == [Revision(2)]

    await parts.clock.advance(budget.wall_s - FETCH_LATENCY_SECONDS)

    assert running.done(), "the wall budget never fired"

    outcome = await running

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == "budget_wall"

    assert outcome.revision == Revision(2)


async def test_a_wall_breach_logs_the_three_ids_every_line_carries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run killed by its own deadline is as readable in the log as a provider failure."""
    budget = DEFAULT_BUDGETS["quick"]

    model = SuspendingModel()

    parts = parts_on(model, NO_LATENCY)

    job = job_of_class("quick")

    with caplog.at_level("WARNING"):
        running = asyncio.ensure_future(parts.worker.run(job))

        await reached(model.entered)

        await parts.clock.advance(budget.wall_s)

        assert running.done(), "the wall budget never fired"

        await running

    assert "worker produced no answer" in caplog.text

    assert f"chat_id={job.chat_id}" in caplog.text

    assert f"request_id={job.request_id}" in caplog.text

    assert "reason=budget_wall" in caplog.text


async def test_a_finished_run_leaves_no_deadline_behind() -> None:
    """The wall timer is cancelled with the run, so a chat full of answers schedules nothing."""
    parts = parts_for((text_turn("NVDA closed at nothing you should act on."),), NO_LATENCY)

    outcome = await parts.worker.run(job_of_class("quick"))

    assert isinstance(outcome, WorkerAnswer)

    assert parts.clock.pending_count() == 0, "the wall deadline outlived the run"


async def test_a_turn_of_nothing_at_all_is_an_internal_failure() -> None:
    """A model that stopped with neither text nor a tool call has produced nothing usable."""
    nothing = make_model_response(
        stop_reason="end_turn", content=(), input_tokens=1, output_tokens=0
    )

    parts = parts_for((nothing,), NO_LATENCY)

    outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == "internal"


async def test_an_answer_cut_off_before_it_began_is_a_token_budget() -> None:
    """``max_tokens`` with no text is the one empty turn that is not a bug."""
    truncated = make_model_response(
        stop_reason="max_tokens", content=(), input_tokens=1, output_tokens=0
    )

    parts = parts_for((truncated,), NO_LATENCY)

    outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == "budget_tokens"


async def test_an_answer_longer_than_the_log_can_carry_is_refused() -> None:
    """``ResultReady`` caps an answer, so reporting a longer one would be dropped by the actor."""
    long_text = "x" * (MAX_ANSWER_LENGTH + 1)

    parts = parts_for((text_turn(long_text),), NO_LATENCY)

    outcome = await parts.worker.run(a_job())

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == "budget_tokens"


async def test_a_steer_does_not_give_a_run_the_new_cost_class_budget() -> None:
    """A run keeps the budget it started on, which is why a changed cost class restarts instead.

    The actor's steer rule refuses to steer across a cost class *because* of this: the budget is
    bound before the first turn and a steer never re-reads it. Nothing used to pin that, so a later
    change making the worker re-read it would have turned the actor's restart rule into dead weight
    with no test noticing. Here a quick run is steered onto a deep spec and still dies at quick's
    four turns.
    """
    quick_budget = DEFAULT_BUDGETS["quick"]

    deep_budget = DEFAULT_BUDGETS["deep"]

    assert deep_budget.turns > quick_budget.turns, "the case needs the deep budget to be larger"

    deep_amendment = spec_for("a full five year analysis of NVDA", ("NVDA",), "deep")

    job = job_of_class("quick")

    endless_turns = tuple(quote_turn(f"call-{one}", "NVDA") for one in range(deep_budget.turns + 2))

    model = ScriptedModel(endless_turns)

    parts = parts_on(model, FETCH_LATENCY_SECONDS)

    running = asyncio.ensure_future(parts.worker.run(job))

    await reached(parts.market.first_read_started)

    landed = parts.worker.steer(job.worker_id, deep_amendment, Revision(2))

    assert landed is True

    outcome = await finished(parts.clock, running)

    assert isinstance(outcome, WorkerFailure)

    assert outcome.reason == "budget_turns"

    assert len(model.calls) == quick_budget.turns, (
        "the steered run spent the deep budget, so the actor's restart rule guards nothing"
    )


async def test_a_steer_changes_the_revision_the_answer_is_reported_at() -> None:
    """The result carries the revision the worker last saw, which is the outbox's fence."""
    amended = spec_for("make it the last five years for NVDA", ("NVDA",))

    job = a_job()

    steered_worker_id: WorkerId = job.worker_id

    model = ScriptedModel((quote_turn("call-1", "NVDA"), text_turn("Five years, as asked.")))

    parts = parts_on(model, FETCH_LATENCY_SECONDS)

    running = asyncio.ensure_future(parts.worker.run(job))

    await reached(parts.market.first_read_started)

    landed = parts.worker.steer(steered_worker_id, amended, Revision(2))

    assert landed is True

    outcome = await finished(parts.clock, running)

    assert isinstance(outcome, WorkerAnswer)

    assert outcome.revision == Revision(2)

    steer_message = model.calls[1].messages[4]

    steer_block = steer_message.content[0]

    assert isinstance(steer_block, TextBlock)

    assert steer_block.text == steer_text(amended, Revision(2))


async def test_a_steer_is_acknowledged_at_the_boundary_it_was_read_at() -> None:
    """The actor learns the steer landed when the run really takes it, not when it was handed over.

    The acknowledgement comes before the answer, because the whole point of it is that the chat
    can say it is working on the new question while the work is still going.
    """
    amended = spec_for("make it the last five years for NVDA", ("NVDA",))

    recorder = SteerRecorder()

    messages = (message_from("alice", NVDA_QUESTION, 0),)

    job = job_for(NVDA_QUESTION, ("NVDA",), 1, messages, 0, recorder)

    model = ScriptedModel((quote_turn("call-1", "NVDA"), text_turn("Five years, as asked.")))

    parts = parts_on(model, FETCH_LATENCY_SECONDS)

    running = asyncio.ensure_future(parts.worker.run(job))

    await reached(parts.market.first_read_started)

    parts.worker.steer(job.worker_id, amended, Revision(2))

    assert recorder.revisions == [], "the steer was acknowledged before the run had read it"

    outcome = await finished(parts.clock, running)

    assert isinstance(outcome, WorkerAnswer)

    assert recorder.revisions == [Revision(2)]


async def test_a_run_that_reads_no_steer_acknowledges_nothing() -> None:
    """A run nobody steered must not report a steer, or the log would claim one that never was."""
    recorder = SteerRecorder()

    messages = (message_from("alice", NVDA_QUESTION, 0),)

    job = job_for(NVDA_QUESTION, ("NVDA",), 1, messages, 0, recorder)

    parts = parts_for((quote_turn("call-1", "NVDA"), text_turn("done")), NO_LATENCY)

    await parts.worker.run(job)

    assert recorder.revisions == []


def test_steering_a_worker_that_is_not_running_is_refused() -> None:
    """A steer aimed at no live run is refused rather than swallowed and silently lost."""
    parts = parts_for((text_turn("done"),), NO_LATENCY)

    landed = parts.worker.steer(
        make_worker_id("wrk_0001_00000099"), spec_for("late", ("NVDA",)), Revision(2)
    )

    assert landed is False


async def test_a_finished_run_can_no_longer_be_steered() -> None:
    """The queue goes with the run, so an amendment after the answer cannot be swallowed."""
    parts = parts_for((text_turn("done"),), NO_LATENCY)

    job = a_job()

    await parts.worker.run(job)

    landed = parts.worker.steer(job.worker_id, spec_for("too late", ("NVDA",)), Revision(2))

    assert landed is False


async def test_two_workers_asking_about_one_symbol_cost_one_fetch() -> None:
    """The cache is shared across the chat's requests, and the second caller joins the first."""
    first_model = ScriptedModel((quote_turn("call-1", "NVDA"), text_turn("First answer.")))

    second_model = ScriptedModel((quote_turn("call-2", "NVDA"), text_turn("Second answer.")))

    clock = FakeClock(CLOCK_START)

    market = CountingMarket(FakeMarket(), clock, FETCH_LATENCY_SECONDS)

    cache = ToolCache(clock)

    ids = SeededIdGen(A_SEED)

    tools = ToolRunner(TOOL_DEFINITIONS)

    first_worker = Worker(
        first_model, tools, market, FakePortfolios(), cache, clock, ids, WorkerConfig()
    )

    second_worker = Worker(
        second_model, tools, market, FakePortfolios(), cache, clock, ids, WorkerConfig()
    )

    first_messages = (message_from("alice", NVDA_QUESTION, 0),)

    second_messages = (message_from("bob", NVDA_QUESTION, 1),)

    first_running = asyncio.ensure_future(
        first_worker.run(job_for(NVDA_QUESTION, ("NVDA",), 1, first_messages, 0))
    )

    await market.first_read_started.wait()

    second_running = asyncio.ensure_future(
        second_worker.run(job_for(NVDA_QUESTION, ("NVDA",), 1, second_messages, 1))
    )

    first_outcome = await finished(clock, first_running)

    second_outcome = await finished(clock, second_running)

    assert isinstance(first_outcome, WorkerAnswer)

    assert isinstance(second_outcome, WorkerAnswer)

    assert market.quote_reads == 1, "the second worker started a second fetch"

    assert market.most_in_flight == 1

    assert first_outcome.tool_calls[0].cache_hit is False

    assert second_outcome.tool_calls[0].cache_hit is True


async def test_the_runner_reports_an_answer_in_the_actors_own_shape() -> None:
    """``ModelWorkerRunner`` fills the ids from the effect and the answer from the run."""
    parts = parts_for((text_turn("NVDA: read as of 2 January."),), NO_LATENCY)

    runner = ModelWorkerRunner(parts.worker)

    start = StartWorker(
        request_id=make_request_id("req_0001_00000000"),
        worker_id=make_worker_id("wrk_0001_00000000"),
        revision=Revision(1),
        attempt=2,
        spec=spec_for(NVDA_QUESTION, ("NVDA",)),
    )

    context = ChatContext(chat_id=CHAT, recent_messages=(message_from("alice", "hi", 0),))

    reported = await runner.run(start, context)

    assert isinstance(reported, WorkerReported)

    assert reported.request_id == start.request_id

    assert reported.worker_id == start.worker_id

    assert reported.attempt == 2

    assert reported.revision == Revision(1)

    assert reported.answer == "NVDA: read as of 2 January."

    assert runner.jobs[0].chat_id == CHAT


async def test_the_runner_reports_a_failure_in_the_actors_own_shape() -> None:
    """A provider failure reaches the actor as the input its retry rules read."""
    parts = parts_for((RateLimitedError(3.0),), NO_LATENCY)

    runner = ModelWorkerRunner(parts.worker)

    start = StartWorker(
        request_id=make_request_id("req_0001_00000000"),
        worker_id=make_worker_id("wrk_0001_00000000"),
        revision=Revision(1),
        attempt=1,
        spec=spec_for(NVDA_QUESTION, ("NVDA",)),
    )

    context = ChatContext(chat_id=CHAT, recent_messages=())

    errored = await runner.run(start, context)

    assert isinstance(errored, WorkerErrored)

    assert errored.reason == "rate_limited"

    assert errored.retry_after == 3.0

    assert errored.attempt == 1


async def test_closing_a_worker_cancels_the_fetches_its_cache_still_has_running() -> None:
    """The registry's shutdown reaches the cache through here, and nowhere else does.

    A fetch outlives the caller that started it on purpose, so one request's cancellation cannot
    take another request's wait down with it. That leaves the last fetch of a closing process
    running with nobody to read it. Before this, ``cancel_in_flight`` had no caller anywhere under
    ``src/`` at all, which an audit recorded as a limit accepted on the strength of an exit nothing
    wired.
    """
    parts = parts_for((), 0.0)

    async def never_finishes() -> str:
        await parts.clock.sleep(A_LONG_FETCH)

        return "too late"

    waiting = asyncio.ensure_future(
        parts.cache.get_or_fetch(
            tool="get_quote",
            args=QuoteInput(ticker="NVDA"),
            as_of=CLOCK_START,
            ttl_seconds=QUOTE_TTL_SECONDS,
            bucket_seconds=QUOTE_BUCKET_SECONDS,
            fetch=never_finishes,
        )
    )

    await parts.clock.run_until_idle()

    asked_count = await parts.worker.aclose()

    assert asked_count == 1, "the worker closed without asking its cache to stop"

    with pytest.raises(asyncio.CancelledError):
        await waiting


A_LONG_FETCH = 3600.0

A_SHORT_FETCH = 1.0


async def test_a_quick_take_is_one_sentence_with_no_tool_offered() -> None:
    """A take reads no market, so the call that makes one offers nothing to read it with."""
    take_text = "looking at NVDA now, the full answer is still running"

    take_block = make_text_block(text=take_text)

    response = make_model_response(
        stop_reason="end_turn",
        content=(take_block,),
        input_tokens=10,
        output_tokens=10,
    )

    model = ScriptedModel((response,))

    parts = parts_on(model, A_SHORT_FETCH)

    spec = spec_for("what's the price of NVDA?", ("NVDA",), "deep")

    taken = await parts.worker.fast_take(spec, make_revision(1))

    assert taken == take_text

    assert len(model.calls) == 1

    call = model.calls[0]

    assert call.purpose == "fast_take"

    assert call.tools == (), "a quick take was offered a tool"

    assert call.tool_choice == "none"

    assert call.max_tokens == FAST_TAKE_MAX_TOKENS


async def test_a_quick_take_whose_call_fails_says_nothing() -> None:
    """The real answer is already on its way, so a failed take loses a courtesy, not an answer."""
    model = ScriptedModel((ServerError("the provider fell over"),))

    parts = parts_on(model, A_SHORT_FETCH)

    spec = spec_for("what's the price of NVDA?", ("NVDA",), "deep")

    taken = await parts.worker.fast_take(spec, make_revision(1))

    assert taken is None


async def test_a_quick_take_that_comes_back_empty_says_nothing() -> None:
    """Posting an empty line in the chat is worse than posting nothing at all."""
    blank_block = make_text_block(text="   ")

    response = make_model_response(
        stop_reason="end_turn",
        content=(blank_block,),
        input_tokens=10,
        output_tokens=10,
    )

    model = ScriptedModel((response,))

    parts = parts_on(model, A_SHORT_FETCH)

    spec = spec_for("what's the price of NVDA?", ("NVDA",), "deep")

    taken = await parts.worker.fast_take(spec, make_revision(1))

    assert taken is None


async def test_a_quick_take_longer_than_the_event_allows_is_cut_to_fit() -> None:
    """`FastTakeReady` caps its text, so a chatty model must not fail the append instead."""
    overlong = "x" * (MAX_FAST_TAKE_LENGTH + 50)

    long_block = make_text_block(text=overlong)

    response = make_model_response(
        stop_reason="end_turn",
        content=(long_block,),
        input_tokens=10,
        output_tokens=10,
    )

    model = ScriptedModel((response,))

    parts = parts_on(model, A_SHORT_FETCH)

    spec = spec_for("what's the price of NVDA?", ("NVDA",), "deep")

    taken = await parts.worker.fast_take(spec, make_revision(1))

    assert taken is not None

    assert len(taken) == MAX_FAST_TAKE_LENGTH


def test_the_quick_take_prompt_must_keep_its_three_rules() -> None:
    """The first rule is the one that matters: a take with no tools must not invent a figure."""
    for one_phrase in FAST_TAKE_REQUIRED_PHRASES:
        without_it = FAST_TAKE_SYSTEM_PROMPT.replace(one_phrase, "")

        with pytest.raises(ValueError, match="no longer says"):
            checked_fast_take_prompt(without_it)

    kept = checked_fast_take_prompt(FAST_TAKE_SYSTEM_PROMPT)

    assert kept == FAST_TAKE_SYSTEM_PROMPT
