"""One seed, run end to end through the real actor, with the invariants checked at every step.

The driver's whole value is that it swaps nothing it does not have to. The registry, the actors,
the scheduler, the debouncer window, the state machine and the store are the objects a real process
uses. Only the four things that would otherwise reach the world are replaced: the clock, the ids,
the platform and the two models. A simulation that swapped more would be exercising a different
system from the one it claims to cover.

Invariants are checked after **every** step rather than at the end. An end-only check tells you a
run of two hundred messages is broken; a per-step check tells you which message broke it, and the
difference is an afternoon. The cost is paid in the same place it is earned: the checks are pure
functions over the log, so they are the cheapest part of a step.

A failure carries the seed, the step, and a command that reproduces exactly that run. A seed that
cannot be replayed is a bug report nobody can act on, which is why every source of nondeterminism
here is derived from the seed.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from chatagent.actor.decide import ActorConfig
from chatagent.actor.registry import ActorRegistry, ChatCollaborators, WindowedDebouncer
from chatagent.actor.slots import SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import Event
from chatagent.domain.ids import ChatId, MessageId, make_chat_id, make_user_id
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.rules import IntakeConfig
from chatagent.sim.invariants import check_invariants
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.rng import Rng
from chatagent.sim.timeline import Profile, Timeline, generate
from chatagent.sim.worker_fake import FakeWorkerRunner

__all__ = [
    "NO_NOISE",
    "SIM_START",
    "SeedFailure",
    "SeedRun",
    "repro_command",
    "run_seed",
]

SIM_START = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
"""One instant every run starts from, so a seed is the only thing that decides a run."""

NO_NOISE = 0.0

DRAIN_ROUND_LIMIT = 400
"""How many timers a step may fire before the run is called stuck.

A run that will not settle is a defect, not a reason to spin: the limit turns a hang into a named
failure with a seed, which is the difference between a report and a timeout. It counts timers
rather than seconds, because the clock jumps straight to the next one.
"""

NOISE_STREAM_OFFSET = 0x9E3779B97F4A7C15
"""What the noise generator's seed is mixed with, so noise and the timeline never share a stream.

Seeding both from the same number would couple the misclassifications to the message schedule, and
two runs meant to differ only in noise would differ in their timelines too.
"""


@dataclass(frozen=True)
class SeedFailure:
    """One invariant that broke, and everything needed to look at it again."""

    seed: int

    profile: Profile

    noise: float

    step: int

    chat_id: ChatId

    detail: str

    def command(self) -> str:
        """Return the command that reproduces this run.

        Returns:
            The command.
        """
        rebuilt = repro_command(self.seed, self.profile, self.noise)

        return rebuilt


@dataclass(frozen=True)
class SeedRun:
    """What one seed left behind."""

    seed: int

    profile: Profile

    noise: float

    timeline: Timeline

    steps: int

    event_count: int

    states: dict[ChatId, ChatState] = field(default_factory=dict[ChatId, ChatState])

    failure: SeedFailure | None = None


def repro_command(seed: int, profile: Profile, noise: float) -> str:
    """Return the command that runs exactly one seed again.

    Args:
        seed: The seed to replay.
        profile: Which profile it was generated under.
        noise: The misclassification rate it ran at.

    Returns:
        The command.
    """
    rebuilt = f"uv run simulate --seeds 1 --start {seed} --profile {profile} --noise {noise}"

    return rebuilt


def _chat_ids_of(timeline: Timeline) -> dict[str, ChatId]:
    """Return a chat id for every chat the timeline names.

    Args:
        timeline: The plan.

    Returns:
        The ids, keyed by the timeline's own chat name.
    """
    mapped: dict[str, ChatId] = {}

    for one_chat in timeline.chats:
        mapped[one_chat] = make_chat_id(one_chat)

    return mapped


async def _settle(clock: FakeClock, registry: ActorRegistry) -> bool:
    """Advance time until every chat has nothing left to do.

    Args:
        clock: The clock to advance.
        registry: The actors to wait for.

    Returns:
        Whether everything settled inside the round limit.
    """
    rounds = 0

    while rounds < DRAIN_ROUND_LIMIT:
        due_at = clock.next_due_at()

        if due_at is None:
            await clock.run_until_idle()
        else:
            jump_seconds = (due_at - clock.now()).total_seconds()

            if jump_seconds < 0:
                jump_seconds = 0.0

            await clock.advance(jump_seconds)

        rounds = rounds + 1

        everything_is_quiet = True

        for one_chat_id in registry.chat_ids():
            one_actor = registry.actor_for(one_chat_id)

            if one_actor is None:
                continue

            if one_actor.failure is not None:
                return True

            if not one_actor.quiet():
                everything_is_quiet = False

        nothing_is_scheduled = clock.pending_count() == 0

        if everything_is_quiet and nothing_is_scheduled:
            return True

    return False


async def _first_broken_invariant(
    store: MemoryEventStore,
    registry: ActorRegistry,
    chat_ids: dict[str, ChatId],
) -> tuple[ChatId, str] | None:
    """Return the first chat whose invariants do not hold, and what broke.

    An actor that has already failed is skipped: its log stops mid-step by design, so checking a
    half-written chat would report the stop rather than the cause.

    Args:
        store: The log to read.
        registry: The actors, for their folded state and their failures.
        chat_ids: Every chat the timeline names.

    Returns:
        The chat and the message, or None when everything holds.
    """
    for one_name in sorted(chat_ids):
        one_chat_id = chat_ids[one_name]

        one_actor = registry.actor_for(one_chat_id)

        if one_actor is None:
            continue

        if one_actor.failure is not None:
            continue

        stored = await store.read(one_chat_id)

        events: list[Event] = []

        for one_stored in stored:
            events.append(one_stored.event)

        try:
            check_invariants(one_chat_id, tuple(events), one_actor.state)
        except AssertionError as broken:
            return (one_chat_id, str(broken))

    return None


async def run_seed(seed: int, profile: Profile, noise: float = NO_NOISE) -> SeedRun:
    """Run one seed to the end, checking every invariant after every message.

    Args:
        seed: Which run to generate and replay.
        profile: How busy the chat is.
        noise: The share of bursts the classifier gets wrong.

    Returns:
        What the seed left behind, including the first invariant that broke.
    """
    timeline = generate(seed, profile)

    chat_ids = _chat_ids_of(timeline)

    clock = FakeClock(SIM_START)

    gateway = MemoryGateway(clock)

    store = MemoryEventStore()

    ids = SeededIdGen(seed)

    noise_rng: Rng | None = None

    if noise > NO_NOISE:
        noise_rng = Rng(seed ^ NOISE_STREAM_OFFSET)

    intake = OracleIntake(ids, noise, noise_rng)

    workers = FakeWorkerRunner(clock, ids)

    slots = SimpleSlotManager(clock, ids)

    window = ClockDebouncer(clock, IntakeConfig())

    debouncer = WindowedDebouncer(window)

    collaborators = ChatCollaborators(
        intake=intake, workers=workers, slots=slots, debouncer=debouncer
    )

    config = ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig())

    registry = ActorRegistry(gateway, store, clock, ids, collaborators, config)

    registry.start()

    failure: SeedFailure | None = None

    steps = 0

    sent_ids: dict[int, MessageId] = {}

    try:
        for one_planned in timeline.messages:
            target_time = SIM_START + timedelta(milliseconds=one_planned.at_ms)

            behind_by = (target_time - clock.now()).total_seconds()

            if behind_by > 0:
                await clock.advance(behind_by)

            reply_to: MessageId | None = None

            if one_planned.replies_to is not None:
                reply_to = sent_ids.get(one_planned.replies_to)

            delivered = gateway.inject(
                chat_ids[one_planned.chat],
                make_user_id(one_planned.sender),
                one_planned.text,
                reply_to,
            )

            sent_ids[one_planned.index] = delivered.message_id

            settled = await _settle(clock, registry)

            steps = steps + 1

            if not settled:
                failure = SeedFailure(
                    seed=seed,
                    profile=profile,
                    noise=noise,
                    step=steps,
                    chat_id=chat_ids[one_planned.chat],
                    detail=f"the run would not settle inside {DRAIN_ROUND_LIMIT} rounds",
                )

                break

            broken = await _first_broken_invariant(store, registry, chat_ids)

            if broken is not None:
                broken_chat, detail = broken

                failure = SeedFailure(
                    seed=seed,
                    profile=profile,
                    noise=noise,
                    step=steps,
                    chat_id=broken_chat,
                    detail=detail,
                )

                break
    finally:
        await registry.aclose()

        await slots.aclose()

    states: dict[ChatId, ChatState] = {}

    event_count = 0

    for one_name in sorted(chat_ids):
        one_chat_id = chat_ids[one_name]

        stored = await store.read(one_chat_id)

        event_count = event_count + len(stored)

        one_actor = registry.actor_for(one_chat_id)

        if one_actor is not None:
            states[one_chat_id] = one_actor.state

    run = SeedRun(
        seed=seed,
        profile=profile,
        noise=noise,
        timeline=timeline,
        steps=steps,
        event_count=event_count,
        states=states,
        failure=failure,
    )

    return run
