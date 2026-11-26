"""Plays a scenario through the registry: many chats, the real burst window, the fair scheduler.

``runner.py`` plays one chat by handing messages straight to one actor, with the pass-through
debouncer. This module plays the whole process instead: messages go in through the gateway and the
registry's router is what finds them, so a scenario here exercises the window's timers, the
round-robin over chats and one registry's shutdown. Both runners stay, for the reason
``DECISIONS.md`` records.

A rendered run is one ``render_run`` block per chat, so the single-chat format a reader already
knows is the format here too, and a golden is compared and rewritten exactly as ``runner.py``'s
are. ``UPDATE_GOLDEN=1`` rewrites them.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta

from chatagent.actor.decide import ActorConfig
from chatagent.actor.registry import ActorRegistry, ChatCollaborators, WindowedDebouncer
from chatagent.actor.scheduler import PriorityScheduler
from chatagent.actor.slots import (
    DEFAULT_MAX_WORKERS_GLOBAL,
    DEFAULT_MAX_WORKERS_PER_CHAT,
)
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import Event
from chatagent.domain.ids import ChatId, MessageId, PostKey, make_chat_id, make_user_id
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.rules import IntakeConfig
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.worker_fake import FakeWorkerRunner, ScriptedFailure
from tests.scenarios.invariants import check_invariants
from tests.scenarios.runner import (
    DRAIN_STEP_SECONDS,
    MAX_DRAIN_ROUNDS,
    NO_GAP,
    SCENARIO_SEED,
    SCENARIO_START,
    arm_the_platform,
    check_rendered,
    labelled,
    render_run,
)
from tests.scenarios.scenario import (
    NO_DURATION_OVERRIDES,
    NO_FAILURE_SCRIPTS,
    ArmSendFailure,
    At,
    timeline_of,
)

__all__ = [
    "ChatRun",
    "MultiScenario",
    "MultiScenarioRun",
    "check_multi_golden",
    "check_no_key_was_posted_in_two_chats",
    "render_multi_run",
    "run_multi_scenario",
]

BLOCK_BREAK = "\n"

NOTHING_PENDING = 0


@dataclass(frozen=True)
class MultiScenario:
    """One scripted conversation across one or more chats, with the caps it runs under."""

    name: str

    steps: tuple[At, ...]

    worker_durations: Mapping[str, float] = NO_DURATION_OVERRIDES

    worker_failures: Mapping[str, tuple[ScriptedFailure, ...]] = NO_FAILURE_SCRIPTS

    send_failures: tuple[ArmSendFailure, ...] = ()

    max_workers_per_chat: int = DEFAULT_MAX_WORKERS_PER_CHAT

    max_workers_global: int = DEFAULT_MAX_WORKERS_GLOBAL

    intake: IntakeConfig = field(default_factory=IntakeConfig)


@dataclass(frozen=True)
class ChatRun:
    """What one chat of a played scenario ended up with."""

    chat_id: ChatId

    state: ChatState

    version: int

    events: tuple[Event, ...]

    entries: tuple[TranscriptEntry, ...]


@dataclass(frozen=True)
class MultiScenarioRun:
    """Everything one played multi-chat scenario left behind."""

    scenario: MultiScenario

    clock: FakeClock

    gateway: MemoryGateway

    store: MemoryEventStore

    intake: OracleIntake

    workers: FakeWorkerRunner

    slots: PriorityScheduler

    window: ClockDebouncer

    registry: ActorRegistry

    chats: tuple[ChatRun, ...]

    labels: dict[str, MessageId]

    rendered: str

    failures: tuple[ChatId, ...]

    shutdown_failures: tuple[BaseException, ...]

    router_was_running: bool

    drain_rounds: int

    def chat(self, chat_id: ChatId) -> ChatRun:
        """Return one chat's share of the run.

        Args:
            chat_id: The chat to look up.

        Returns:
            That chat's state, log and transcript.

        Raises:
            AssertionError: If the scenario never reached that chat.
        """
        for one_chat in self.chats:
            if one_chat.chat_id == chat_id:
                return one_chat

        raise AssertionError(f"the scenario never created an actor for {chat_id}")


def _say_it(step: At, gateway: MemoryGateway, labels: dict[str, MessageId]) -> None:
    """Deliver one member's message to the platform, which the registry's router will find.

    Args:
        step: What the member said.
        gateway: The platform to deliver through.
        labels: The label table, which this step may add to.
    """
    reply_to: MessageId | None = None

    if step.reply_to is not None:
        reply_to = labelled(labels, step.reply_to)

    chat_id = make_chat_id(step.chat)

    message = gateway.inject(chat_id, make_user_id(step.user), step.text, reply_to)

    if step.label is not None:
        labels[step.label] = message.message_id


async def _play(
    scenario: MultiScenario,
    clock: FakeClock,
    gateway: MemoryGateway,
    labels: dict[str, MessageId],
) -> None:
    """Walk the timeline, advancing the clock to each moment and doing what it says.

    The loop settles after each step rather than only at the end: the router has to pick a message
    up before the next one is injected, or two messages a scenario wrote 200 ms apart would reach
    the window as one instant's worth of traffic.

    Args:
        scenario: The scenario being played.
        clock: The clock to advance.
        gateway: The platform to inject into and arm.
        labels: The label table, filled in as steps are played.
    """
    moments = timeline_of(scenario.steps, scenario.send_failures)

    for one_moment in moments:
        target_time = SCENARIO_START + timedelta(seconds=one_moment.time_seconds)

        gap_from_now = target_time - clock.now()

        gap = gap_from_now.total_seconds()

        if gap > NO_GAP:
            await clock.advance(gap)

        step = one_moment.step

        if isinstance(step, ArmSendFailure):
            arm_the_platform(gateway, step)

            continue

        _say_it(step, gateway, labels)

        await clock.run_until_idle()


async def _drain(clock: FakeClock, registry: ActorRegistry) -> int:
    """Advance time until every chat has nothing left to do, and say how long that took.

    A dead router ends the drain as surely as a dead actor does: ``quiet()`` reads the actors
    alone, so a router that has stopped reading the stream looks exactly like a chat with nothing
    left to do, and a scenario would otherwise render a golden with messages silently missing.

    Args:
        clock: The clock to advance.
        registry: The registry whose actors to wait for.

    Returns:
        How many rounds of advancing were needed.
    """
    rounds = 0

    while rounds < MAX_DRAIN_ROUNDS:
        await clock.advance(DRAIN_STEP_SECONDS)

        rounds = rounds + 1

        if len(registry.failed_chat_ids()) > NOTHING_PENDING:
            return rounds

        if not registry.is_running():
            return rounds

        nothing_is_scheduled = clock.pending_count() == NOTHING_PENDING

        if registry.quiet() and nothing_is_scheduled:
            return rounds

    return rounds


def _entries_of(gateway: MemoryGateway, chat_id: ChatId) -> tuple[TranscriptEntry, ...]:
    """Return the transcript entries that belong to one chat.

    Args:
        gateway: The platform the scenario ran on.
        chat_id: The chat to filter to.

    Returns:
        That chat's entries, in the order the gateway recorded them.
    """
    collected: list[TranscriptEntry] = []

    for one_entry in gateway.transcript():
        if one_entry.chat_id != chat_id:
            continue

        collected.append(one_entry)

    return tuple(collected)


def check_no_key_was_posted_in_two_chats(gateway: MemoryGateway) -> None:
    """Hold invariant 1 across the whole process, not one chat at a time.

    A ``post_key`` is ``request_id:revision:part``, with no chat in it, and one gateway dedups
    every chat against one set of keys. So two chats sharing a gateway is the first thing that
    could make one chat's answer swallow another's, and the per-chat check cannot see it.

    Args:
        gateway: The platform the scenario ran on.

    Raises:
        AssertionError: If one key was sent in two chats, or twice in one.
    """
    chat_by_key: dict[PostKey, ChatId] = {}

    for one_entry in gateway.transcript():
        one_key = one_entry.post_key

        if one_key is None:
            continue

        already_used_in = chat_by_key.get(one_key)

        assert already_used_in is None, (
            f"post key {one_key} was sent in {already_used_in} and again in {one_entry.chat_id}"
        )

        chat_by_key[one_key] = one_entry.chat_id


def render_multi_run(name: str, chats: tuple[ChatRun, ...]) -> str:
    """Return the text one multi-chat run is pinned by: one single-chat block per chat.

    Args:
        name: The scenario's name.
        chats: Each chat's share of the run, in the order the registry created them.

    Returns:
        The blocks joined by a blank line, each with a trailing newline of its own.
    """
    blocks: list[str] = []

    for one_chat in chats:
        block_name = f"{name} / {one_chat.chat_id}"

        block = render_run(block_name, one_chat.state, one_chat.events, one_chat.entries)

        blocks.append(block)

    rendered = BLOCK_BREAK.join(blocks)

    return rendered


async def _collect(
    registry: ActorRegistry, store: MemoryEventStore, gateway: MemoryGateway
) -> tuple[ChatRun, ...]:
    """Read back what every chat of a finished run ended up with.

    Args:
        registry: The registry whose actors held the chats.
        store: The log to read each chat from.
        gateway: The platform to take each chat's transcript from.

    Returns:
        One entry per chat the registry created, in first-seen order.
    """
    collected: list[ChatRun] = []

    for one_chat_id in registry.chat_ids():
        one_actor = registry.actor_for(one_chat_id)

        assert one_actor is not None

        stored_events = await store.read(one_chat_id)

        events: list[Event] = []

        for one_stored in stored_events:
            events.append(one_stored.event)

        one_run = ChatRun(
            chat_id=one_chat_id,
            state=one_actor.state,
            version=one_actor.version,
            events=tuple(events),
            entries=_entries_of(gateway, one_chat_id),
        )

        collected.append(one_run)

    return tuple(collected)


async def run_multi_scenario(scenario: MultiScenario) -> MultiScenarioRun:
    """Play one scenario through a registry and return everything it left behind.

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

    workers = FakeWorkerRunner(clock, ids, scenario.worker_durations, scenario.worker_failures)

    window = ClockDebouncer(clock, scenario.intake)

    debouncer = WindowedDebouncer(window)

    slots = PriorityScheduler(
        clock, ids, scenario.max_workers_per_chat, scenario.max_workers_global
    )

    collaborators = ChatCollaborators(
        intake=intake, workers=workers, slots=slots, debouncer=debouncer
    )

    config = ActorConfig(intake=scenario.intake, outbox=OutboxConfig())

    registry = ActorRegistry(gateway, store, clock, ids, collaborators, config)

    labels: dict[str, MessageId] = {}

    registry.start()

    try:
        await _play(scenario, clock, gateway, labels)

        drain_rounds = await _drain(clock, registry)

        chats = await _collect(registry, store, gateway)

        router_was_running = registry.is_running()
    finally:
        await registry.aclose()

    failures = registry.failed_chat_ids()

    if len(failures) == NOTHING_PENDING:
        for one_chat in chats:
            check_invariants(one_chat.chat_id, one_chat.events, one_chat.state)

        check_no_key_was_posted_in_two_chats(gateway)

    rendered = render_multi_run(scenario.name, chats)

    run = MultiScenarioRun(
        scenario=scenario,
        clock=clock,
        gateway=gateway,
        store=store,
        intake=intake,
        workers=workers,
        slots=slots,
        window=window,
        registry=registry,
        chats=chats,
        labels=labels,
        rendered=rendered,
        failures=failures,
        shutdown_failures=registry.shutdown_failures(),
        router_was_running=router_was_running,
        drain_rounds=drain_rounds,
    )

    return run


def check_multi_golden(run: MultiScenarioRun) -> None:
    """Compare one multi-chat run against its golden, or rewrite the golden when asked to.

    It goes through ``runner.py``'s own comparison, so a missing golden, a diff and
    ``UPDATE_GOLDEN=1`` all behave exactly as they do for a single-chat scenario.

    Args:
        run: The played scenario.

    Raises:
        AssertionError: If the golden is missing, or the run no longer renders the same way.
    """
    check_rendered(run.scenario.name, run.rendered)
