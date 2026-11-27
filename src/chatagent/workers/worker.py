"""The worker's tool loop: one request, one model conversation, and the revision it answered at.

Each turn drains the steer queue at the tool boundary, says so through the job's acknowledgement,
asks the model once, and runs every tool it asked for together. A turn that asks for no tool is the
answer. A provider failure becomes a failure the chat can decide to retry; a cancellation is
re-raised untouched, because the actor cancels only work nobody wants and an apology for it would
be worse than silence. A run that spends its cost class's budget of turns, tokens or wall seconds
is a failure the chat does not retry at the revision it was reported for, because a second attempt
would spend the same budget again. A breach reported at an older revision is retried, by the
actor's own fence rather than by anything here.
"""

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import resources
from types import MappingProxyType
from typing import Literal, get_args

from chatagent.domain.events import MAX_ANSWER_LENGTH, MAX_FAST_TAKE_LENGTH, FailureReason
from chatagent.domain.ids import ChatId, ModelCallId, RequestId, Revision, WorkerId
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import CostClass, RequestSpec
from chatagent.ports.clock import Clock
from chatagent.ports.ids import IdGen
from chatagent.ports.market_data import MarketData, PortfolioSource
from chatagent.ports.model import (
    BadRequestError,
    ModelClient,
    ModelError,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelTimeoutError,
    RateLimitedError,
    ServerError,
    TextBlock,
    ToolChoice,
    ToolResultBlock,
    ToolUseBlock,
)
from chatagent.workers.cache import ToolCache
from chatagent.workers.tools import TOOL_SPECS, ToolCallRecord, ToolContext, ToolOutcome, ToolRunner

__all__ = [
    "CONTEXT_HEADING",
    "DEFAULT_BUDGETS",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_WORKER_MODEL",
    "EMPTY_ANSWER_REASON",
    "MAX_CONTEXT_LINE_LENGTH",
    "MAX_PROMPT_CHARACTERS",
    "NO_RETRY_AFTER",
    "NO_TICKERS_TEXT",
    "REQUIRED_PROMPT_PHRASES",
    "TOKEN_BUDGET_REASON",
    "TRUNCATED_ANSWER_REASON",
    "TURN_BUDGET_REASON",
    "UNKNOWN_FAILURE_REASON",
    "WALL_BUDGET_REASON",
    "WORKER_PROMPT_FILE",
    "WORKER_SYSTEM_PROMPT",
    "WORKER_TOOL_CHOICE",
    "Budget",
    "Steer",
    "SteerAck",
    "SteerQueue",
    "Worker",
    "WorkerAnswer",
    "WorkerConfig",
    "WorkerFailure",
    "WorkerJob",
    "WorkerOutcome",
    "answer_of",
    "assistant_message_of",
    "build_worker_request",
    "chat_context_text",
    "checked_worker_prompt",
    "empty_answer_reason",
    "failure_reason_for",
    "one_line",
    "opening_messages",
    "request_text",
    "retry_after_of",
    "steer_text",
    "tool_results_message",
    "tool_uses_of",
]

LOGGER = logging.getLogger(__name__)

WORKER_PROMPT_PACKAGE = "chatagent.workers"

WORKER_PROMPT_DIRECTORY = "prompts"

WORKER_PROMPT_FILE = "worker.md"

FAST_TAKE_PROMPT_FILE = "fast_take.md"

FAST_TAKE_REQUIRED_PHRASES = (
    "no tools and no data",
    "personal investment advice",
    "One sentence",
)
"""The three rules the quick take's prompt may not lose, held to the file by its loader.

The first is the one that matters: a take is made with no tool call at all, so a prompt that stops
forbidding figures is a prompt that invites the model to invent one into the chat ahead of the
real answer. The other two keep it short and keep it out of advice.
"""

MAX_PROMPT_CHARACTERS = 3500
"""The longest the worker's system prompt may be, in characters.

Spec section 8 wants a concise prompt, and this is the one number that keeps it so. It is checked
when the file is loaded rather than in a test alone, so a prompt that grows past it fails every
run that imports this module instead of only the run that happens to look.
"""

REQUIRED_PROMPT_PHRASES = (
    "tool for every number",
    "as_of",
    "personal investment advice",
)
"""The three rules the prompt may not lose, held to the file by the loader.

Each is a phrase spec section 8 requires the prompt to state. A reworded prompt that drops one
fails at import, which is the only way a prose rule can be enforced at all.
"""

DEFAULT_WORKER_MODEL = "claude-sonnet-5-5"

DEFAULT_MAX_TOKENS = 2000

DEFAULT_TEMPERATURE = 0.0

WORKER_PURPOSE: Literal["worker"] = "worker"

FAST_TAKE_PURPOSE: Literal["fast_take"] = "fast_take"

FAST_TAKE_MAX_TOKENS = 200
"""Enough for one sentence and no more, so a take cannot run long enough to be the answer."""

WORKER_TOOL_CHOICE: ToolChoice = "auto"
"""The worker never forces a tool call.

Part 5.1 measured forced ``tool_choice`` returning 400 on the current frontier models, and a
worker's last turn is plain text by design, so a forced choice would be wrong even where it is
accepted. The tools carry ``strict`` instead, which is what keeps the arguments valid.
"""

CONTEXT_HEADING = "Recent messages in this chat, oldest first:"

REQUEST_HEADING = "Answer this question for the chat:"

MAX_CONTEXT_LINE_LENGTH = 400

MAX_QUESTION_LINE_LENGTH = 2000

NO_TICKERS_TEXT = "none"

TICKER_SEPARATOR = ", "

LINE_BREAK = "\n"

ELLIPSIS = "…"

NO_RETRY_AFTER: float | None = None

UNKNOWN_FAILURE_REASON: FailureReason = "internal"

EMPTY_ANSWER_REASON: FailureReason = "internal"

TRUNCATED_ANSWER_REASON: FailureReason = "budget_tokens"

TURN_BUDGET_REASON: FailureReason = "budget_turns"

TOKEN_BUDGET_REASON: FailureReason = "budget_tokens"

WALL_BUDGET_REASON: FailureReason = "budget_wall"

MAX_TOKENS_STOP_REASON = "max_tokens"

NOTHING = 0

NO_SECONDS = 0.0

FIRST_TURN = 0

NO_TOKENS = 0


@dataclass(frozen=True)
class Budget:
    """What one run of a cost class may spend: model turns, tokens, and seconds on the clock."""

    turns: int

    tokens: int

    wall_s: float

    def __post_init__(self) -> None:
        """Reject a budget that would stop a run before it had asked anything.

        Raises:
            ValueError: If any of the three limits is not positive.
        """
        turns_are_positive = self.turns > NOTHING

        if not turns_are_positive:
            turns_message = f"a budget needs at least one turn, got {self.turns}"

            raise ValueError(turns_message)

        tokens_are_positive = self.tokens > NOTHING

        if not tokens_are_positive:
            tokens_message = f"a budget needs a positive token limit, got {self.tokens}"

            raise ValueError(tokens_message)

        wall_is_positive = self.wall_s > NO_SECONDS

        if not wall_is_positive:
            wall_message = f"a budget needs a positive wall limit, got {self.wall_s}"

            raise ValueError(wall_message)


DEFAULT_BUDGETS: Mapping[CostClass, Budget] = MappingProxyType(
    {
        "quick": Budget(turns=4, tokens=12_000, wall_s=20.0),
        "medium": Budget(turns=8, tokens=15_000, wall_s=45.0),
        "deep": Budget(turns=16, tokens=22_000, wall_s=120.0),
    }
)
"""What a request of each cost class may spend before the run is given up on.

The token figures are calibrated from twelve live runs, four per class: the p95 doubled and rounded
up. ``deep`` keeps the sixteen turns that used to be the hard cap, so nothing is loosened, and the
turn figures are unchanged because the measured p95 doubled sat below every one of them.

The wall figures are now calibrated too, against ``MassiveMarket`` rather than the fixture. The
earlier run declined to set them because it read from ``FakeMarket``, which answers instantly and
so excludes exactly the tool latency a real run spends; part C3 measured the real thing. The rule
is the p95 doubled and rounded up, with a floor per class, and each floor sits above
``status_after_s`` and above the threshold a hedge starts at, or a budget would fire before either
could happen. Every floor won, because a real run turned out far quicker than the old figures
assumed. ``.reports/calibration-live.md`` has the measurements.
"""


def one_line(raw: str, limit: int) -> str:
    """Return one piece of text as a single line, no longer than a limit.

    Args:
        raw: The text, which may hold newlines and runs of space.
        limit: The longest the result may be, in characters.

    Returns:
        The text with its whitespace collapsed, shortened with an ellipsis when it was too long.
    """
    words = raw.split()

    flattened = " ".join(words)

    text_fits = len(flattened) <= limit

    if text_fits:
        return flattened

    kept = flattened[: limit - 1]

    shortened = f"{kept}{ELLIPSIS}"

    return shortened


def checked_worker_prompt(text: str) -> str:
    """Return the worker's system prompt, having held it to its length and its three rules.

    Args:
        text: The prompt as the file holds it.

    Returns:
        The same text, unchanged.

    Raises:
        ValueError: If the prompt is longer than ``MAX_PROMPT_CHARACTERS``, or has lost one of
            ``REQUIRED_PROMPT_PHRASES``.
    """
    length = len(text)

    prompt_is_too_long = length > MAX_PROMPT_CHARACTERS

    if prompt_is_too_long:
        length_message = (
            f"the worker prompt is {length} characters, over the {MAX_PROMPT_CHARACTERS} cap"
        )

        raise ValueError(length_message)

    lowered = text.lower()

    for one_phrase in REQUIRED_PROMPT_PHRASES:
        phrase_is_present = one_phrase in lowered

        if not phrase_is_present:
            missing_message = f"the worker prompt no longer says {one_phrase!r}"

            raise ValueError(missing_message)

    return text


def _load_worker_prompt() -> str:
    """Return the worker's system prompt, read from the package's own data and checked.

    Returns:
        The prompt text.
    """
    package_files = resources.files(WORKER_PROMPT_PACKAGE)

    prompt_file = package_files.joinpath(WORKER_PROMPT_DIRECTORY, WORKER_PROMPT_FILE)

    prompt_text = prompt_file.read_text(encoding="utf-8")

    checked = checked_worker_prompt(prompt_text)

    return checked


WORKER_SYSTEM_PROMPT = _load_worker_prompt()


def checked_fast_take_prompt(text: str) -> str:
    """Return the quick take's prompt, having held it to its three rules.

    Args:
        text: The prompt as the file holds it.

    Returns:
        The same text.

    Raises:
        ValueError: If the prompt has lost one of the phrases it may not lose.
    """
    for one_phrase in FAST_TAKE_REQUIRED_PHRASES:
        if one_phrase not in text:
            raise ValueError(f"the fast take prompt no longer says {one_phrase!r}")

    return text


def _load_fast_take_prompt() -> str:
    """Return the quick take's system prompt, read from the package's own data and checked.

    Returns:
        The prompt text.
    """
    package_files = resources.files(WORKER_PROMPT_PACKAGE)

    prompt_file = package_files.joinpath(WORKER_PROMPT_DIRECTORY, FAST_TAKE_PROMPT_FILE)

    prompt_text = prompt_file.read_text(encoding="utf-8")

    checked = checked_fast_take_prompt(prompt_text)

    return checked


FAST_TAKE_SYSTEM_PROMPT = _load_fast_take_prompt()


@dataclass(frozen=True)
class WorkerConfig:
    """The tunables one worker runs under: which model, how long an answer, how warm, what budget.

    ``budgets`` is a table rather than three numbers because each cost class has its own, and a
    run reads the entry for the class its request was given.
    """

    model: str = DEFAULT_WORKER_MODEL

    max_tokens: int = DEFAULT_MAX_TOKENS

    temperature: float = DEFAULT_TEMPERATURE

    budgets: Mapping[CostClass, Budget] = DEFAULT_BUDGETS

    def __post_init__(self) -> None:
        """Reject a configuration no model call could be built from.

        Raises:
            ValueError: If the model name is empty, the token cap is not positive, the
                temperature is outside nought to one, or a cost class has no budget.
        """
        model_is_empty = self.model.strip() == ""

        if model_is_empty:
            model_message = "a worker needs a model name"

            raise ValueError(model_message)

        tokens_are_positive = self.max_tokens > NOTHING

        if not tokens_are_positive:
            tokens_message = f"max_tokens must be positive, got {self.max_tokens}"

            raise ValueError(tokens_message)

        temperature_is_in_range = 0.0 <= self.temperature <= 1.0

        if not temperature_is_in_range:
            temperature_message = f"temperature must be between 0 and 1, got {self.temperature}"

            raise ValueError(temperature_message)

        every_cost_class = get_args(CostClass)

        for one_cost_class in every_cost_class:
            budget_is_present = one_cost_class in self.budgets

            if not budget_is_present:
                budget_message = f"no budget for the {one_cost_class} cost class"

                raise ValueError(budget_message)


type SteerAck = Callable[[Revision], None]
"""Where a run says it has applied a steer, called with the revision it is now answering.

A plain callable rather than a named port: ``workers`` sits below ``actor``, so it cannot name the
input this becomes, and the only thing it has to say is which revision it has moved to.
"""


@dataclass(frozen=True)
class WorkerJob:
    """One request to answer, as the worker needs it: the spec, the revision and the chat around it.

    It is the worker's own shape rather than the actor's ``StartWorker`` and ``ChatContext``,
    because ``workers`` sits below ``actor`` in the import layering and may not name either.

    ``steer_applied`` is called at the boundary a steer was read at, never when one was handed
    over: a run that answers before it reads its queue has applied nothing and says nothing.
    """

    chat_id: ChatId

    request_id: RequestId

    worker_id: WorkerId

    revision: Revision

    spec: RequestSpec

    recent_messages: tuple[ChatMessage, ...]

    steer_applied: SteerAck


@dataclass(frozen=True)
class WorkerAnswer:
    """An answer and the revision it was written against, which the outbox fences on."""

    revision: Revision

    answer: str

    model_call_id: ModelCallId | None

    tool_calls: tuple[ToolCallRecord, ...]


@dataclass(frozen=True)
class WorkerFailure:
    """A run that produced no answer, naming what went wrong and any wait the provider asked for."""

    revision: Revision

    reason: FailureReason

    retry_after: float | None


type WorkerOutcome = WorkerAnswer | WorkerFailure
"""What one run comes to: an answer, or a failure. A cancelled run comes to neither."""


@dataclass(frozen=True)
class Steer:
    """An amendment handed to a running worker, to be read at its next tool boundary."""

    spec: RequestSpec

    revision: Revision


class SteerQueue:
    """The amendments one running worker has not read yet.

    A list rather than an ``asyncio.Queue``: both ends run on one loop and neither waits, so a
    queue's awaiting half would be ceremony. Part 6.3 fills it; this part drains it.
    """

    def __init__(self) -> None:
        """Start with nothing queued."""
        self._pending: list[Steer] = []

    def put(self, steer: Steer) -> None:
        """Queue one amendment for the worker to read next.

        Args:
            steer: The new spec and the revision it belongs to.
        """
        self._pending.append(steer)

    def drain(self) -> tuple[Steer, ...]:
        """Take everything queued, leaving the queue empty.

        Returns:
            The amendments, in the order they were handed over.
        """
        taken = tuple(self._pending)

        self._pending.clear()

        return taken


def failure_reason_for(error: ModelError) -> FailureReason:
    """Return the failure reason one provider error becomes.

    Args:
        error: What the model client raised.

    Returns:
        The reason the chat's retry rules read. An error outside the four known kinds is
        ``internal``, which is not retried, because a failure nobody has classified is not one to
        repeat.
    """
    if isinstance(error, RateLimitedError):
        return "rate_limited"

    if isinstance(error, ServerError):
        return "server_error"

    if isinstance(error, ModelTimeoutError):
        return "timeout"

    if isinstance(error, BadRequestError):
        return "bad_request"

    return UNKNOWN_FAILURE_REASON


def retry_after_of(error: ModelError) -> float | None:
    """Return the wait one provider error asked for, or None when it asked for none.

    Args:
        error: What the model client raised.

    Returns:
        The seconds a rate limit named, or None.
    """
    if isinstance(error, RateLimitedError):
        return error.retry_after

    return NO_RETRY_AFTER


def empty_answer_reason(stop_reason: str) -> FailureReason:
    """Return the failure reason a final turn with no text at all becomes.

    Args:
        stop_reason: Why the model stopped.

    Returns:
        ``budget_tokens`` when the answer was cut off before it began, ``internal`` otherwise.
    """
    answer_was_cut_off = stop_reason == MAX_TOKENS_STOP_REASON

    if answer_was_cut_off:
        return TRUNCATED_ANSWER_REASON

    return EMPTY_ANSWER_REASON


def chat_context_text(messages: tuple[ChatMessage, ...]) -> str:
    """Return the chat-context block: who said what, oldest first.

    Args:
        messages: The chat's recent messages, in arrival order.

    Returns:
        The heading and one line per message.
    """
    lines = [CONTEXT_HEADING]

    for one_message in messages:
        text = one_line(one_message.text, MAX_CONTEXT_LINE_LENGTH)

        lines.append(f"{one_message.sender}: {text}")

    rendered = LINE_BREAK.join(lines)

    return rendered


def request_text(spec: RequestSpec, revision: Revision) -> str:
    """Return the request block: the question, its symbols, its instant and its revision.

    Args:
        spec: What the request asks for.
        revision: The revision this run is answering.

    Returns:
        The heading and one line per field.
    """
    question = one_line(spec.question, MAX_QUESTION_LINE_LENGTH)

    tickers_text = NO_TICKERS_TEXT

    ticker_count = len(spec.tickers)

    if ticker_count > NOTHING:
        tickers_text = TICKER_SEPARATOR.join(spec.tickers)

    lines = [
        REQUEST_HEADING,
        f"question: {question}",
        f"tickers: {tickers_text}",
        f"as_of: {spec.as_of.isoformat()}",
        f"revision: {revision}",
    ]

    rendered = LINE_BREAK.join(lines)

    return rendered


def steer_text(spec: RequestSpec, revision: Revision) -> str:
    """Return what a steered worker is told about the request it is now answering.

    Args:
        spec: The amended spec.
        revision: The revision the amendment produced.

    Returns:
        The one line spec section 8 names.
    """
    question = one_line(spec.question, MAX_QUESTION_LINE_LENGTH)

    rendered = (
        f"The request is now revision {revision}: {question}. Discard anything that conflicts."
    )

    return rendered


def opening_messages(
    spec: RequestSpec, revision: Revision, recent_messages: tuple[ChatMessage, ...]
) -> tuple[ModelMessage, ...]:
    """Return the messages one worker conversation starts from.

    The chat context comes first and the request second, so the request — the only part that
    differs between two questions in one chat — sits last and a shared prefix stays shared.

    Args:
        spec: What the request asks for.
        revision: The revision this run is answering.
        recent_messages: The chat's recent messages, which may be empty.

    Returns:
        One message for the context, when there is any, and one for the request.
    """
    collected: list[ModelMessage] = []

    message_count = len(recent_messages)

    if message_count > NOTHING:
        context_block = TextBlock(text=chat_context_text(recent_messages))

        collected.append(ModelMessage(role="user", content=(context_block,)))

    request_block = TextBlock(text=request_text(spec, revision))

    collected.append(ModelMessage(role="user", content=(request_block,)))

    messages = tuple(collected)

    return messages


def build_worker_request(messages: tuple[ModelMessage, ...], config: WorkerConfig) -> ModelRequest:
    """Return one model call of a worker's conversation.

    Args:
        messages: The conversation so far, starting with the opening messages.
        config: The tunables, which name the model.

    Returns:
        The request, offering every tool and forcing none.
    """
    request = ModelRequest(
        purpose=WORKER_PURPOSE,
        model=config.model,
        system=WORKER_SYSTEM_PROMPT,
        messages=messages,
        tools=TOOL_SPECS,
        tool_choice=WORKER_TOOL_CHOICE,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
    )

    return request


def build_fast_take_request(
    spec: RequestSpec, revision: Revision, config: WorkerConfig
) -> ModelRequest:
    """Return the single model call a quick take is.

    No tools, a short cap and the question as the only message. A take exists to say that the
    question was understood and the real answer is coming, so anything that let it read the market
    would make it a second answer racing the first.

    Args:
        spec: The request being taken a pass at.
        revision: Which revision of it.
        config: The tunables, which name the model.

    Returns:
        The request.
    """
    request_block = TextBlock(text=request_text(spec, revision))

    one_message = ModelMessage(role="user", content=(request_block,))

    request = ModelRequest(
        purpose=FAST_TAKE_PURPOSE,
        model=config.model,
        system=FAST_TAKE_SYSTEM_PROMPT,
        messages=(one_message,),
        tools=(),
        tool_choice="none",
        max_tokens=FAST_TAKE_MAX_TOKENS,
        temperature=config.temperature,
    )

    return request


def tool_uses_of(response: ModelResponse) -> tuple[ToolUseBlock, ...]:
    """Return the tool calls one response asked for, in the order it asked.

    Args:
        response: What the model returned.

    Returns:
        Its tool-use blocks, which is an empty tuple when it asked for none.
    """
    collected: list[ToolUseBlock] = []

    for one_block in response.content:
        if isinstance(one_block, ToolUseBlock):
            collected.append(one_block)

    tool_uses = tuple(collected)

    return tool_uses


def answer_of(response: ModelResponse) -> str:
    """Return the text of one response as the answer it is.

    Args:
        response: What the model returned.

    Returns:
        Its text blocks joined by newlines, stripped, which is empty when it returned no text.
    """
    texts: list[str] = []

    for one_block in response.content:
        if isinstance(one_block, TextBlock):
            texts.append(one_block.text)

    joined = LINE_BREAK.join(texts)

    answer = joined.strip()

    return answer


def assistant_message_of(response: ModelResponse) -> ModelMessage:
    """Return the model's own turn, to be handed back with the tool results.

    Every block travels back, in order and unchanged: a turn that kept only the blocks this loop
    reads would strip the model's reasoning, and the provider refuses a thinking block whose
    signature no longer matches the text it was written for.

    Args:
        response: What the model returned.

    Returns:
        The same content blocks, as an assistant message.
    """
    message = ModelMessage(role="assistant", content=response.content)

    return message


def tool_results_message(outcomes: tuple[ToolOutcome, ...]) -> ModelMessage:
    """Return one turn's tool results as the single user message they must travel in.

    Every result of a turn goes back in one message, in the order the calls were made: splitting
    them teaches the model to stop asking for several tools at once.

    Args:
        outcomes: What the tools returned, in call order.

    Returns:
        A user message holding one result block per call.
    """
    blocks: list[ToolResultBlock] = []

    for one_outcome in outcomes:
        blocks.append(one_outcome.result)

    message = ModelMessage(role="user", content=tuple(blocks))

    return message


class _RunProgress:
    """The revision one run has reached, readable after that run has been cancelled.

    A wall-time breach cancels the loop, so the loop's own local revision is gone by the time the
    failure has to be built. A steer the run really applied must still be the revision the failure
    names, or the chat would apologise about a question nobody asked last.
    """

    def __init__(self, revision: Revision) -> None:
        """Start at the revision the run was given.

        Args:
            revision: The revision the job was started at.
        """
        self.revision = revision


class Worker:
    """Answers one request at a time by running the model's tool loop to its final text."""

    def __init__(
        self,
        model: ModelClient,
        tools: ToolRunner,
        market: MarketData,
        portfolios: PortfolioSource,
        cache: ToolCache,
        clock: Clock,
        ids: IdGen,
        config: WorkerConfig,
    ) -> None:
        """Hold everything one worker needs for every run it will make.

        Args:
            model: The only way this system asks a model anything.
            tools: The runner that executes one turn's calls together.
            market: Where market figures come from.
            portfolios: Where a member's positions come from.
            cache: The shared tool cache, so two requests about one symbol cost one fetch.
            clock: The only place a wall budget is measured, so it is virtual in a simulation.
            ids: Where each model call's id comes from.
            config: The tunables, which name the model and carry the budget table.
        """
        self._model = model

        self._tools = tools

        self._market = market

        self._portfolios = portfolios

        self._cache = cache

        self._clock = clock

        self._ids = ids

        self._config = config

        self._steer_queues: dict[WorkerId, SteerQueue] = {}

    async def aclose(self) -> int:
        """Cancel every fetch still running, for a process that is coming down.

        A fetch deliberately outlives the caller that started it, so one request's cancellation
        cannot take another request's wait down with it. That leaves the last fetch of a closing
        process running with nobody to read it, which is what this is for. It is **not** safe per
        chat: the cache's key names the tool, the arguments and the bucket, not the chat, so one
        object serves every chat and cancelling here would reach another chat's work.

        Returns:
            How many fetches were asked to stop.
        """
        asked_count = self._cache.cancel_in_flight()

        return asked_count

    def steer(self, worker_id: WorkerId, spec: RequestSpec, revision: Revision) -> bool:
        """Hand an amendment to a running worker, for its next tool boundary.

        Args:
            worker_id: The run to steer.
            spec: The amended spec.
            revision: The revision the amendment produced.

        Returns:
            True when the run was still going and took it, False when there was nothing left to
            steer. A caller learns that a steer was *read* from the acknowledgement instead.
        """
        queue = self._steer_queues.get(worker_id)

        if queue is None:
            return False

        queue.put(Steer(spec=spec, revision=revision))

        return True

    async def fast_take(self, spec: RequestSpec, revision: Revision) -> str | None:
        """Return one sentence to post while the real answer is still being worked out.

        One model call, no tools, a short cap. A take that fails is not worth retrying or
        reporting: the real answer is already on its way, so the chat loses a courtesy rather than
        an answer. That is why every model error becomes ``None`` here instead of a failure the
        actor has to handle.

        A take whose text comes back empty is also ``None``, because posting an empty line is
        worse than posting nothing.

        Args:
            spec: The request being taken a pass at.
            revision: Which revision of it, so a take names the question as it now stands.

        Returns:
            The take's text, or ``None`` when there is nothing worth posting.
        """
        request = build_fast_take_request(spec, revision, self._config)

        try:
            response = await self._model.create(request)
        except ModelError:
            return None

        text = answer_of(response)

        trimmed = text.strip()

        if trimmed == "":
            return None

        if len(trimmed) > MAX_FAST_TAKE_LENGTH:
            return trimmed[:MAX_FAST_TAKE_LENGTH]

        return trimmed

    async def run(self, job: WorkerJob) -> WorkerOutcome:
        """Answer one request inside its budget, or say why it could not be answered.

        The wall budget is spent through the clock, so a simulation breaches it in virtual time.
        The revision a breach reports comes from the run's progress rather than from the job,
        because the loop that knew it has been cancelled by the time the failure is built.

        Args:
            job: The request, the revision and the chat around it.

        Returns:
            The answer with every tool call it made, or the failure.

        Raises:
            asyncio.CancelledError: If the actor cancelled this run, which records nothing.
        """
        steers = SteerQueue()

        self._steer_queues[job.worker_id] = steers

        budget = self._config.budgets[job.spec.cost_class]

        progress = _RunProgress(job.revision)

        try:
            outcome = await self._clock.wait_for(
                self._answer(job, steers, budget, progress), budget.wall_s
            )

            return outcome
        except TimeoutError:
            breached = self._out_of_wall_time(job, progress.revision, budget)

            return breached
        finally:
            self._steer_queues.pop(job.worker_id, None)

    async def _answer(
        self, job: WorkerJob, steers: SteerQueue, budget: Budget, progress: _RunProgress
    ) -> WorkerOutcome:
        """Run the loop: steer and say so, ask, run tools, repeat until an answer or a budget.

        The turn and token budgets are both read before a turn is spent rather than after, so an
        answer already in hand is never thrown away for an accounting breach the chat cannot undo.

        Args:
            job: The request, the revision and the chat around it.
            steers: This run's own queue of amendments.
            budget: What this request's cost class may spend.
            progress: Where the revision is published for a cancelled run's failure to read.

        Returns:
            The answer or the failure.

        Raises:
            asyncio.CancelledError: If the actor cancelled this run.
        """
        spec = job.spec

        revision = job.revision

        messages: list[ModelMessage] = []

        opening = opening_messages(spec, revision, job.recent_messages)

        for one_opening in opening:
            messages.append(one_opening)

        records: list[ToolCallRecord] = []

        model_call_id: ModelCallId | None = None

        turns_taken = FIRST_TURN

        tokens_spent = NO_TOKENS

        while turns_taken < budget.turns:
            tokens_are_spent = tokens_spent > budget.tokens

            if tokens_are_spent:
                drained = self._out_of_tokens(job, revision, tokens_spent, budget)

                return drained

            turns_taken = turns_taken + 1

            pending_steers = steers.drain()

            for one_steer in pending_steers:
                spec = one_steer.spec

                revision = one_steer.revision

                progress.revision = revision

                steer_block = TextBlock(text=steer_text(spec, revision))

                messages.append(ModelMessage(role="user", content=(steer_block,)))

                job.steer_applied(revision)

            request = build_worker_request(tuple(messages), self._config)

            model_call_id = self._ids.new_model_call_id()

            try:
                response = await self._model.create(request)
            except asyncio.CancelledError:
                raise
            except ModelError as error:
                refused = self._failed(job, revision, error)

                return refused

            tokens_spent = tokens_spent + response.input_tokens + response.output_tokens

            tool_uses = tool_uses_of(response)

            call_count = len(tool_uses)

            if call_count == NOTHING:
                finished = self._finished(job, response, revision, model_call_id, tuple(records))

                return finished

            context = ToolContext(
                as_of=spec.as_of,
                market=self._market,
                portfolios=self._portfolios,
                cache=self._cache,
            )

            outcomes = await self._tools.run_all(tool_uses, context)

            for one_outcome in outcomes:
                records.append(one_outcome.record)

            messages.append(assistant_message_of(response))

            messages.append(tool_results_message(outcomes))

        capped = self._out_of_turns(job, revision, budget)

        return capped

    def _out_of_turns(self, job: WorkerJob, revision: Revision, budget: Budget) -> WorkerFailure:
        """Return the failure a run that asked for a tool on every turn it had comes to.

        Args:
            job: The request being answered.
            revision: The revision the run had reached.
            budget: What this request's cost class may spend.

        Returns:
            The failure, which the chat does not retry at the revision it names.
        """
        self._log_failure(job, revision, TURN_BUDGET_REASON, f"took all {budget.turns} turns")

        failure = WorkerFailure(
            revision=revision, reason=TURN_BUDGET_REASON, retry_after=NO_RETRY_AFTER
        )

        return failure

    def _out_of_tokens(
        self, job: WorkerJob, revision: Revision, tokens_spent: int, budget: Budget
    ) -> WorkerFailure:
        """Return the failure a run that has spent its token budget comes to.

        Args:
            job: The request being answered.
            revision: The revision the run had reached.
            tokens_spent: Every input and output token the run's turns reported.
            budget: What this request's cost class may spend.

        Returns:
            The failure, which the chat does not retry at the revision it names.
        """
        detail = f"spent {tokens_spent} tokens of {budget.tokens}"

        self._log_failure(job, revision, TOKEN_BUDGET_REASON, detail)

        failure = WorkerFailure(
            revision=revision, reason=TOKEN_BUDGET_REASON, retry_after=NO_RETRY_AFTER
        )

        return failure

    def _out_of_wall_time(
        self, job: WorkerJob, revision: Revision, budget: Budget
    ) -> WorkerFailure:
        """Return the failure a run that passed its wall deadline comes to.

        Args:
            job: The request being answered.
            revision: The revision the run had reached, read from its progress.
            budget: What this request's cost class may spend.

        Returns:
            The failure, which the chat does not retry at the revision it names.
        """
        detail = f"ran past its {budget.wall_s} seconds"

        self._log_failure(job, revision, WALL_BUDGET_REASON, detail)

        failure = WorkerFailure(
            revision=revision, reason=WALL_BUDGET_REASON, retry_after=NO_RETRY_AFTER
        )

        return failure

    def _failed(self, job: WorkerJob, revision: Revision, error: ModelError) -> WorkerFailure:
        """Return the failure one provider error comes to, and log it.

        Args:
            job: The request being answered.
            revision: The revision the run had reached.
            error: What the model client raised.

        Returns:
            The failure, carrying any wait the provider asked for.
        """
        reason = failure_reason_for(error)

        retry_after = retry_after_of(error)

        self._log_failure(job, revision, reason, str(error))

        failure = WorkerFailure(revision=revision, reason=reason, retry_after=retry_after)

        return failure

    def _finished(
        self,
        job: WorkerJob,
        response: ModelResponse,
        revision: Revision,
        model_call_id: ModelCallId | None,
        records: tuple[ToolCallRecord, ...],
    ) -> WorkerOutcome:
        """Return what a turn that asked for no tool comes to.

        Args:
            job: The request being answered.
            response: The final turn.
            revision: The revision the run last saw.
            model_call_id: The call that produced this turn.
            records: Every tool call the run made.

        Returns:
            The answer, or a failure when the model returned nothing usable.
        """
        answer = answer_of(response)

        length = len(answer)

        if length == NOTHING:
            reason = empty_answer_reason(response.stop_reason)

            self._log_failure(job, revision, reason, f"stopped on {response.stop_reason}")

            empty = WorkerFailure(revision=revision, reason=reason, retry_after=NO_RETRY_AFTER)

            return empty

        if length > MAX_ANSWER_LENGTH:
            self._log_failure(
                job, revision, TRUNCATED_ANSWER_REASON, f"answered in {length} characters"
            )

            overlong = WorkerFailure(
                revision=revision, reason=TRUNCATED_ANSWER_REASON, retry_after=NO_RETRY_AFTER
            )

            return overlong

        reported = WorkerAnswer(
            revision=revision, answer=answer, model_call_id=model_call_id, tool_calls=records
        )

        return reported

    def _log_failure(
        self, job: WorkerJob, revision: Revision, reason: FailureReason, detail: str
    ) -> None:
        """Log one run that produced no answer, with the three ids every line carries.

        Args:
            job: The request being answered.
            revision: The revision the run had reached.
            reason: What the chat will record.
            detail: What happened, in one clause.
        """
        LOGGER.warning(
            "worker produced no answer: chat_id=%s request_id=%s revision=%s worker_id=%s "
            "reason=%s detail=%s",
            job.chat_id,
            job.request_id,
            revision,
            job.worker_id,
            reason,
            detail,
        )
