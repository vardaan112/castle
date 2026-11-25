"""Plays a scenario with the real classifier call in it, answered by a scripted model.

``runner.py`` plays one chat against ``FakeIntake``, whose three rules stand in for a classifier.
This module plays the same shape with part 5.1's real prompt, real tool and real validation in the
path, and only the provider replaced: a scripted classifier reads the burst out of the request it
was actually sent and answers with seven values the scenario wrote down. What a scenario pins is
therefore the whole of intake, validation included, rather than a fake's opinion of it.

``ModelBackedIntake`` is the one place a ``ResolvedBurst`` becomes an ``IntakeResolved``, because
``intake`` sits below ``actor`` in the import layers. Production needs the same wrapper in
``actor/registry.py``, beside ``WindowedDebouncer``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta

from pydantic import JsonValue

from chatagent.actor.chat_actor import ChatActor, PassThroughDebouncer
from chatagent.actor.decide import ActorConfig
from chatagent.actor.inputs import Incoming, IntakeResolved
from chatagent.actor.slots import SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import Event
from chatagent.domain.ids import MessageId, RequestId, make_chat_id, make_user_id
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.classifier import (
    CLASSIFY_TOOL_NAME,
    NO_TARGET,
    Clarify,
    ClassifierConfig,
)
from chatagent.intake.rules import IntakeConfig
from chatagent.intake.runner import ModelIntakeRunner, ResolvedBurst
from chatagent.ports.model import (
    ModelError,
    ModelRequest,
    ModelResponse,
    TextBlock,
    ToolUseBlock,
)
from tests.fakes.worker_fake import FakeWorkerRunner, ScriptedFailure
from tests.scenarios.invariants import check_invariants
from tests.scenarios.runner import (
    DRAIN_STEP_SECONDS,
    MAX_DRAIN_ROUNDS,
    NO_GAP,
    SCENARIO_CHAT,
    SCENARIO_SEED,
    SCENARIO_START,
    check_rendered,
    labelled,
    render_run,
)
from tests.scenarios.scenario import (
    NO_DURATION_OVERRIDES,
    NO_FAILURE_SCRIPTS,
    At,
    timeline_of,
)

__all__ = [
    "ModelBackedIntake",
    "ModelScenario",
    "ModelScenarioRun",
    "ScriptedAnswer",
    "ScriptedClassifier",
    "UnscriptedBurstError",
    "check_model_golden",
    "run_model_scenario",
]

NOTHING_PENDING = 0

NO_REFUSALS: tuple[()] = ()

TARGET_PROPERTY = "target_request_id"

FIRST_LIVE_REQUEST = 0


class UnscriptedBurstError(Exception):
    """The scripted classifier was asked about a burst no answer in the scenario matches."""


@dataclass(frozen=True)
class ScriptedAnswer:
    """The seven values the scripted classifier answers with for one burst.

    ``target`` is an index into the live requests the tool's own enum offered on this very call,
    not a request id: the ids come from a seeded generator at run time, so a scenario cannot write
    one down. ``None`` means the no-target word, which is what the schema asks for.
    """

    when_text_holds: str

    kind: str

    target: int | None

    standalone_question: str

    tickers: tuple[str, ...]

    depends_on: tuple[int, ...]

    cost_class: str

    confidence: str


@dataclass(frozen=True)
class ModelScenario:
    """One scripted conversation whose intake really builds and parses a classify call."""

    name: str

    steps: tuple[At, ...]

    answers: tuple[ScriptedAnswer, ...]

    worker_durations: Mapping[str, float] = NO_DURATION_OVERRIDES

    worker_failures: Mapping[str, tuple[ScriptedFailure, ...]] = NO_FAILURE_SCRIPTS

    require_mention: bool = False

    failures_before_each_answer: int = 0
    """How many provider failures the classifier raises before it answers each burst."""


def _user_text_of(request: ModelRequest) -> str:
    """Return the prompt text one classify call was built with.

    Args:
        request: The call the runner made.

    Returns:
        Every text block of every user turn, joined.

    Raises:
        AssertionError: If the call carries no text at all, which no classify call does.
    """
    texts: list[str] = []

    for one_message in request.messages:
        for one_block in one_message.content:
            if isinstance(one_block, TextBlock):
                texts.append(one_block.text)

    assert len(texts) > 0, "a classify call always carries the burst as text"

    joined = "\n".join(texts)

    return joined


def _live_ids_of(request: ModelRequest) -> tuple[str, ...]:
    """Return the live request ids this call's own tool enum offered, in order.

    Reading them off the schema is what lets a scenario name a target by position: the enum is
    built per call from the chat's live ledger, so it is the same list the model would see.

    Args:
        request: The call the runner made.

    Returns:
        The ids, without the no-target word.

    Raises:
        AssertionError: If the call's tool is not the classify tool in the shape part 5.1 builds.
    """
    assert len(request.tools) == 1, "a classify call offers exactly one tool"

    tool = request.tools[0]

    assert tool.name == CLASSIFY_TOOL_NAME

    schema = tool.input_schema

    assert isinstance(schema, dict)

    properties = schema["properties"]

    assert isinstance(properties, dict)

    target_property = properties[TARGET_PROPERTY]

    assert isinstance(target_property, dict)

    allowed = target_property["enum"]

    assert isinstance(allowed, list)

    collected: list[str] = []

    for one_value in allowed:
        assert isinstance(one_value, str)

        if one_value == NO_TARGET:
            continue

        collected.append(one_value)

    ids = tuple(collected)

    return ids


class ScriptedClassifier:
    """A ``ModelClient`` that answers a classify call from a scenario's written-down values."""

    def __init__(self, answers: tuple[ScriptedAnswer, ...], failures_before_each: int) -> None:
        """Hold the answers to match against, and how often to fail before each of them.

        Args:
            answers: The scenario's answers, tried in order; the first whose text is in the
                prompt wins.
            failures_before_each: How many provider failures to raise before answering a burst,
                which is how a scenario drives the runner's retries.
        """
        self._answers = answers

        self._failures_before_each = failures_before_each

        self._failures_served = 0

        self.calls: list[ModelRequest] = []

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Answer one classify call.

        Args:
            request: The call the runner built.

        Returns:
            A reply calling the classify tool with the matching answer's seven values.

        Raises:
            ServerError: While this burst still has scripted failures owing.
            UnscriptedBurstError: If no answer's text appears in the prompt.
        """
        self.calls.append(request)

        failures_are_owing = self._failures_served < self._failures_before_each

        if failures_are_owing:
            self._failures_served = self._failures_served + 1

            owed = ModelError("the scripted classifier was told to fail first")

            raise owed

        self._failures_served = 0

        prompt = _user_text_of(request)

        live_ids = _live_ids_of(request)

        for one_answer in self._answers:
            if one_answer.when_text_holds not in prompt:
                continue

            response = _reply_for(one_answer, live_ids)

            return response

        unscripted = UnscriptedBurstError(
            f"no scripted answer matches this burst; the prompt was:\n{prompt}"
        )

        raise unscripted


def _reply_for(answer: ScriptedAnswer, live_ids: tuple[str, ...]) -> ModelResponse:
    """Return the classify tool call one scripted answer is.

    Args:
        answer: What the scenario said the model concludes.
        live_ids: The ids this call's enum offered, which positions are resolved against.

    Returns:
        The response.
    """
    target_value = NO_TARGET

    if answer.target is not None:
        target_value = live_ids[answer.target]

    dependencies: list[JsonValue] = []

    for one_index in answer.depends_on:
        dependencies.append(live_ids[one_index])

    tickers: list[JsonValue] = []

    for one_ticker in answer.tickers:
        tickers.append(one_ticker)

    arguments: JsonValue = {
        "kind": answer.kind,
        "target_request_id": target_value,
        "standalone_question": answer.standalone_question,
        "tickers": tickers,
        "depends_on": dependencies,
        "cost_class": answer.cost_class,
        "confidence": answer.confidence,
    }

    call_block = ToolUseBlock(id="tu_scripted", name=CLASSIFY_TOOL_NAME, input=arguments)

    response = ModelResponse(
        stop_reason="tool_use", content=(call_block,), input_tokens=200, output_tokens=60
    )

    return response


class ModelBackedIntake:
    """The actor's ``IntakeRunner``, backed by ``intake/runner.py``'s real model-backed runner.

    It exists for the import layers and for nothing else. ``intake`` sits below ``actor``, so the
    runner cannot name ``IntakeResolved``; this is the one place a ``ResolvedBurst`` becomes one.
    The fallbacks are kept so a scenario can assert that one happened, which the actor's own input
    type has no field for.
    """

    def __init__(self, runner: ModelIntakeRunner) -> None:
        """Wrap one runner, which every chat this intake serves shares.

        Args:
            runner: The model-backed runner that does the classifying.
        """
        self._runner = runner

        self.resolutions: list[ResolvedBurst] = []

    @property
    def fallbacks(self) -> tuple[ResolvedBurst, ...]:
        """Every burst this intake had to fall back on, in the order it resolved them."""
        collected: list[ResolvedBurst] = []

        for one_resolution in self.resolutions:
            if one_resolution.fell_back:
                collected.append(one_resolution)

        return tuple(collected)

    @property
    def clarifications(self) -> tuple[ResolvedBurst, ...]:
        """Every burst the model answered with a question rather than a decision.

        A scenario needs these apart from the rest because they are answered bursts that record
        no ``IntakeDecided``: the log carries a ``ClarificationAsked`` instead.
        """
        collected: list[ResolvedBurst] = []

        for one_resolution in self.resolutions:
            if isinstance(one_resolution.decision, Clarify):
                collected.append(one_resolution)

        clarifications = tuple(collected)

        return clarifications

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
    ) -> IntakeResolved:
        """Classify one burst and hand the actor the input it understands.

        Args:
            state: The chat as it stood when the effect was decided.
            message_ids: The burst's messages, in arrival order.
            hint: The request a reply resolved to, or None.

        Returns:
            The decision, the burst it is about and the call that produced it.
        """
        resolved = await self._runner.run(state, message_ids, hint)

        self.resolutions.append(resolved)

        actor_input = IntakeResolved(
            message_ids=resolved.message_ids,
            decision=resolved.decision,
            model_call_id=resolved.model_call_id,
        )

        return actor_input


@dataclass(frozen=True)
class ModelScenarioRun:
    """Everything one played model-intake scenario left behind."""

    scenario: ModelScenario

    clock: FakeClock

    gateway: MemoryGateway

    store: MemoryEventStore

    intake: ModelBackedIntake

    classifier: ScriptedClassifier

    workers: FakeWorkerRunner

    slots: SimpleSlotManager

    state: ChatState

    version: int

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
    step_chat_id = make_chat_id(step.chat)

    assert step_chat_id == SCENARIO_CHAT, (
        f"this runner plays one chat, so the step {step.text!r} may not name {step.chat!r}"
    )

    reply_to: MessageId | None = None

    if step.reply_to is not None:
        reply_to = labelled(labels, step.reply_to)

    message = gateway.inject(SCENARIO_CHAT, make_user_id(step.user), step.text, reply_to)

    if step.label is not None:
        labels[step.label] = message.message_id

    actor.submit(Incoming(message=message))


async def _play(
    scenario: ModelScenario,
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
    moments = timeline_of(scenario.steps, NO_REFUSALS)

    for one_moment in moments:
        target_time = SCENARIO_START + timedelta(seconds=one_moment.time_seconds)

        gap_from_now = target_time - clock.now()

        gap = gap_from_now.total_seconds()

        if gap > NO_GAP:
            await clock.advance(gap)

        step = one_moment.step

        assert isinstance(step, At), "a model-intake scenario arms no send failures"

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
    """Return the transcript entries that belong to the scenario's own chat.

    Args:
        gateway: The platform the scenario ran on.

    Returns:
        That chat's entries, in the order the gateway recorded them.
    """
    collected: list[TranscriptEntry] = []

    for one_entry in gateway.transcript():
        if one_entry.chat_id != SCENARIO_CHAT:
            continue

        collected.append(one_entry)

    entries = tuple(collected)

    return entries


async def run_model_scenario(scenario: ModelScenario) -> ModelScenarioRun:
    """Play one scenario with the real classify call in the path and return what it left behind.

    Args:
        scenario: The scenario to play.

    Returns:
        The run, including the rendered transcript the golden is compared against.
    """
    clock = FakeClock(SCENARIO_START)

    gateway = MemoryGateway(clock)

    store = MemoryEventStore()

    ids = SeededIdGen(SCENARIO_SEED)

    classifier = ScriptedClassifier(scenario.answers, scenario.failures_before_each_answer)

    runner = ModelIntakeRunner(classifier, ids, ClassifierConfig())

    intake = ModelBackedIntake(runner)

    workers = FakeWorkerRunner(clock, ids, scenario.worker_durations, scenario.worker_failures)

    slots = SimpleSlotManager(clock, ids)

    debouncer = PassThroughDebouncer()

    config = ActorConfig(
        intake=IntakeConfig(require_mention=scenario.require_mention),
        outbox=OutboxConfig(),
    )

    actor = ChatActor(
        SCENARIO_CHAT, store, clock, ids, gateway, intake, workers, slots, debouncer, config
    )

    labels: dict[str, MessageId] = {}

    actor.start()

    try:
        await _play(scenario, clock, gateway, actor, labels)

        drain_rounds = await _drain(clock, actor)
    finally:
        await actor.aclose()

        await slots.aclose()

    stored_events = await store.read(SCENARIO_CHAT)

    events: list[Event] = []

    for one_stored in stored_events:
        events.append(one_stored.event)

    whole_log = tuple(events)

    entries = _entries_of(gateway)

    if actor.failure is None:
        check_invariants(SCENARIO_CHAT, whole_log, actor.state)

    rendered = render_run(scenario.name, actor.state, whole_log, entries)

    run = ModelScenarioRun(
        scenario=scenario,
        clock=clock,
        gateway=gateway,
        store=store,
        intake=intake,
        classifier=classifier,
        workers=workers,
        slots=slots,
        state=actor.state,
        version=actor.version,
        events=whole_log,
        entries=entries,
        labels=labels,
        rendered=rendered,
        failure=actor.failure,
        drain_rounds=drain_rounds,
    )

    return run


def check_model_golden(run: ModelScenarioRun) -> None:
    """Compare one run against its golden, or rewrite the golden when asked to.

    Args:
        run: The played scenario.

    Raises:
        AssertionError: If the golden is missing, or the run no longer renders the same way.
    """
    check_rendered(run.scenario.name, run.rendered)
