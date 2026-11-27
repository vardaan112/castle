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

import logging
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol

from chatagent.actor.chat_actor import ChatActor, WorkerRunner
from chatagent.actor.decide import ActorConfig
from chatagent.actor.registry import ActorRegistry, ChatCollaborators, WindowedDebouncer
from chatagent.actor.slots import SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.clock_real import RealClock
from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import Event, FailureReason
from chatagent.domain.ids import ChatId, MessageId, UserId, make_chat_id, make_user_id
from chatagent.domain.messages import InboundMessage, OutgoingPost, Reaction
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.rules import IntakeConfig
from chatagent.ports.event_store import EventStore, StoredEvent
from chatagent.sim.invariants import StepWatcher
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.rng import Rng
from chatagent.sim.timeline import FailureKind, Profile, Timeline, generate
from chatagent.sim.worker_fake import FakeWorkerRunner, ScriptedFailure

__all__ = [
    "NO_NOISE",
    "SIM_START",
    "SeedFailure",
    "SeedRun",
    "chat_ids_of",
    "repro_command",
    "run_seed",
    "settle_until_quiet",
]

LOGGER = logging.getLogger(__name__)

_REAL_CLOCK = RealClock()

SIM_START = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)
"""One instant every run starts from, so a seed is the only thing that decides a run."""

NO_NOISE = 0.0

DRAIN_ROUND_LIMIT = 5000
"""How many timers a step may fire before the run is called stuck.

A run that will not settle is a defect, not a reason to spin: the limit turns a hang into a named
failure with a seed, which is the difference between a report and a timeout. It counts timers
rather than seconds, because the clock jumps straight to the next one.

**It is a hang detector, not a budget**, and it was 400 until a crash seed failed with "recovery
would not settle" once in 500 and then passed on a re-run. A virtual clock ought to make a run
deterministic, and the round count is not: asyncio decides the order ready callbacks run in, and
that order changes which timers a step fires. Measured over 634 settle calls across 500 crash
seeds: median 18, p95 41, p99 66, max 270, none at or over 400 in that run — and other runs of the
same 500 crossed it. So the tail is long and varies between runs of the same seeds.

5000 is far past anything measured and still immediate against a real hang, which does not stop at
a number at all.
"""

WORKER_FAILURE_REASONS: Mapping[FailureKind, FailureReason] = {
    "rate_limited": "rate_limited",
    "server_error": "server_error",
    "timeout": "timeout",
    "budget_breach": "budget_turns",
}
"""Which planned failures a worker raises, and the reason each becomes.

The two ``send_*`` kinds are the platform refusing a post, not a worker failing, so they are not
here. They are armed on the gateway instead.
"""

RATE_LIMIT_RETRY_SECONDS = 5.0

ENDS_A_WORKER = ("ResultReady", "WorkerFailed", "ResultDiscarded")
"""The events that take a worker off the live count, for the overlap measure."""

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

    peak_concurrent_workers: int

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


def _worker_failures_of(timeline: Timeline) -> dict[str, tuple[ScriptedFailure, ...]]:
    """Return the failures to script, keyed by the question each one spoils.

    The timeline plans one to eight failures per run and the driver ignored every one of them,
    which left `WorkerFailed` absent from a census of forty-five runs. That matters beyond the
    missing coverage: a failure causes a retry, a retry puts a second worker on one request, and
    that interleaving is how a stale answer reaches the revision fence at all.

    ``FakeWorkerRunner`` keys its script by question text, and the timeline draws its questions
    from a fixed set of phrasings, so a failure planned against one message reaches every request
    asking the same thing. That makes failures commoner than planned rather than rarer, which is
    the safe direction for a fault injector, and it is why this is keyed rather than counted.

    Args:
        timeline: The plan.

    Returns:
        The script, keyed by question.
    """
    by_question: dict[str, list[ScriptedFailure]] = {}

    for one_failure in timeline.failures:
        reason = WORKER_FAILURE_REASONS.get(one_failure.kind)

        if reason is None:
            continue

        if one_failure.message_index >= len(timeline.messages):
            continue

        spoiled = timeline.messages[one_failure.message_index]

        retry_after = None

        if one_failure.kind == "rate_limited":
            retry_after = RATE_LIMIT_RETRY_SECONDS

        scripted = ScriptedFailure(reason=reason, retry_after=retry_after)

        if spoiled.text not in by_question:
            by_question[spoiled.text] = []

        by_question[spoiled.text].append(scripted)

    built: dict[str, tuple[ScriptedFailure, ...]] = {}

    for one_question in by_question:
        built[one_question] = tuple(by_question[one_question])

    return built


def chat_ids_of(timeline: Timeline) -> dict[str, ChatId]:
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


ROUNDS_BEFORE_WAITING = 50
"""How many rounds of no progress go by before any real time is spent.

The loop is cheap and the wait is not. Letting the wait fire on every busy round took `sim-ci`
from under two minutes to over ten, because most busy rounds are chats the loop can still drive.
Spinning fifty cheap rounds first costs nothing measurable and leaves the wait for the case it
was written for: a chat that has stopped moving because something off the loop holds it.
"""

OFF_LOOP_WAIT_SECONDS = 0.01

OFF_LOOP_WAIT_LIMIT = 200

OFF_LOOP_WAIT_CEILING = 3000

NO_PROGRESS_YET = 0


async def _wait_for_off_loop_work(registry: ActorRegistry) -> bool:
    """Spend a little **real** time when a chat is busy and the virtual clock has nothing to fire.

    This is the state CI kept failing in: a step marked half done with no worker, intake or
    delivery task tracked. It was first seen with no timers pending, so the wait was put in that
    branch alone -- and CI then failed the same way with `pending_timers=1`, because a stuck step
    is stuck whether or not some other chat has a timer due. The wait now runs every round and
    decides for itself. A step's only await is the event store's `append`, and
    `SqliteEventStore` runs that on a thread, so the work is off the event loop entirely. A fake
    clock cannot wait for a thread and `run_until_idle` returns the moment no callback is ready,
    so the drain burned all 5000 of its rounds in milliseconds while the append was still in
    flight -- a slower machine simply needs more wall time than zero.

    The time comes from a `RealClock` rather than from `asyncio.sleep`, which is what the rule
    about taking time from a clock is for, and the number of waits is capped so a genuine hang
    still fails rather than waiting forever.

    **The cap counts fruitless waits, not wall time, and that is the whole point.** A wall-clock
    budget was tried at two seconds and at twenty and broke the sweep at each end: two was not
    enough for a loaded CI runner, which truncated runs so the crash never reached its chosen
    append and the sweep reported almost nothing crashing; twenty was generous enough that a
    genuinely stuck run spent the suite's whole timeout waiting. A budget that must be both big
    enough for the slowest machine and small enough to catch a hang cannot exist. So the caller
    resets the count whenever the wait bought progress -- see ``settle_until_quiet`` -- and a slow
    machine simply takes more waits, each of which is paid for. Only a run making no progress at
    all spends the cap down, which is what a hang looks like.

    A busy chat qualifies whatever its task count says. The first version skipped chats with a
    live task, on the reasoning that a task is work the loop can drive -- but CI then failed with
    a **delivery** task live and nothing moving, because that task was itself waiting on the store
    running an append on a thread. `run_until_idle` has already drained everything the loop can
    do by this point, so a chat still not quiet with no timer due is waiting on something the loop
    cannot reach, whether or not it has a task of its own.

    Args:
        registry: The actors to check.

    Returns:
        Whether a wait was spent.
    """
    for one_chat_id in registry.chat_ids():
        one_actor = registry.actor_for(one_chat_id)

        if one_actor is None:
            continue

        if one_actor.failure is not None:
            continue

        if one_actor.quiet():
            continue

        await _REAL_CLOCK.sleep(OFF_LOOP_WAIT_SECONDS)

        return True

    return False


def _progress_so_far(registry: ActorRegistry) -> int:
    """Return a number that rises whenever any chat applies another event.

    It is what tells a wait that bought something from a wait that bought nothing, so the drain can
    cap fruitless waiting without capping a slow machine. Versions count events applied, so the sum
    over every chat only ever rises while the run is still moving.

    Args:
        registry: The actors to measure.

    Returns:
        The total of every chat's version.
    """
    total = NO_PROGRESS_YET

    for one_chat_id in registry.chat_ids():
        one_actor = registry.actor_for(one_chat_id)

        if one_actor is None:
            continue

        total = total + one_actor.version

    return total


async def settle_until_quiet(clock: FakeClock, registry: ActorRegistry) -> bool:
    """Advance time until every chat has nothing left to do.

    Args:
        clock: The clock to advance.
        registry: The actors to wait for.

    Returns:
        Whether everything settled inside the round limit.
    """
    rounds = 0

    waits_spent = 0

    waits_paid = 0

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

        if rounds % ROUNDS_BEFORE_WAITING == 0:
            fruitless_waiting_is_spent = waits_spent >= OFF_LOOP_WAIT_LIMIT

            all_waiting_is_spent = waits_paid >= OFF_LOOP_WAIT_CEILING

            if not fruitless_waiting_is_spent and not all_waiting_is_spent:
                progress_before = _progress_so_far(registry)

                waited_for_work_off_the_loop = await _wait_for_off_loop_work(registry)

                if waited_for_work_off_the_loop:
                    waits_paid = waits_paid + 1

                    progress_after = _progress_so_far(registry)

                    if progress_after > progress_before:
                        waits_spent = NO_PROGRESS_YET
                    else:
                        waits_spent = waits_spent + 1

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

    LOGGER.error(
        "settle gave up: chat_id=%s request_id=%s revision=%s rounds=%d pending_timers=%d "
        "busy_chats=%s",
        "-",
        "-",
        "-",
        rounds,
        clock.pending_count(),
        describe_busy_chats(registry),
    )

    return False


def describe_one_busy_chat(chat_id: ChatId, actor: ChatActor) -> str:
    """Return why one chat is not quiet, in the terms `quiet` itself decides by.

    "not quiet" was the first thing this said and it was not enough. CI showed chats not quiet
    with **no pending timers**, which rules out a worker sleeping on the clock and means a task is
    waiting on something that is not time, so which kind of task it is decides where to look.

    Args:
        chat_id: The chat.
        actor: Its actor.

    Returns:
        One short description.
    """
    states: list[str] = []

    for one_request in actor.state.requests.values():
        states.append(str(one_request.state.value))

    joined_states = "/".join(sorted(states))

    described = (
        f"{chat_id}[step={actor.step_in_progress()} inbox={actor.inbox_size()} "
        f"workers={actor.worker_task_count()} intakes={actor.intake_task_count()} "
        f"delivery={actor.delivery_is_live()} requests={joined_states}]"
    )

    return described


def describe_busy_chats(registry: ActorRegistry) -> str:
    """Return which chats were still not quiet when settling gave up, and what they held.

    A bare `False` from `settle_until_quiet` says a run would not converge and nothing about why,
    which is worth very little on a machine you cannot reach. CI hit this once at the
    `mid_delivery` boundary on 2026-11-27 and 120 local seeds across all four boundaries could not
    reproduce it, so the next occurrence should arrive with its cause attached.

    Args:
        registry: The actors to describe.

    Returns:
        A short description, one entry per chat that was still busy.
    """
    described: list[str] = []

    for one_chat_id in registry.chat_ids():
        one_actor = registry.actor_for(one_chat_id)

        if one_actor is None:
            continue

        if one_actor.quiet():
            continue

        described.append(describe_one_busy_chat(one_chat_id, one_actor))

    if len(described) == 0:
        return "none"

    joined = ",".join(described)

    return joined


async def _first_broken_invariant(
    store: EventStore,
    registry: ActorRegistry,
    chat_ids: dict[str, ChatId],
    watchers: dict[ChatId, StepWatcher],
) -> tuple[ChatId, str] | None:
    """Return the first chat whose invariants do not hold, and what broke.

    Each chat keeps a watcher across the whole run, so an event is applied once rather than once
    per step. Rebuilding the fold every step was measured at 962 ms per seed, 96% of a profiled
    simulation, because one step folded the log five times over.

    An actor that has already failed is skipped: its log stops mid-step by design, so checking a
    half-written chat would report the stop rather than the cause.

    Args:
        store: The log to read.
        registry: The actors, for their folded state and their failures.
        chat_ids: Every chat the timeline names.
        watchers: One carried watcher per chat.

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
            watchers[one_chat_id].observe(tuple(events), one_actor.state)
        except AssertionError as broken:
            return (one_chat_id, str(broken))

    return None


def _peak_workers_in(stored: Sequence[StoredEvent]) -> int:
    """Return the most workers one chat ever had running at once.

    This is reported so a run can be held to actually overlapping work. A simulation of a parallel
    agent that never ran two things at once would pass every invariant and mean nothing, which is
    not a hypothetical: an earlier driver did exactly that.

    Args:
        stored: One chat's log, in version order.

    Returns:
        The peak.
    """
    live = 0

    peak = 0

    for one_stored in stored:
        name = type(one_stored.event).__name__

        if name == "WorkerStarted":
            live = live + 1

            if live > peak:
                peak = live

        worker_ended = name in ENDS_A_WORKER

        if worker_ended and live > 0:
            live = live - 1

    return peak


async def _drain_and_finish(
    clock: FakeClock,
    registry: ActorRegistry,
    store: EventStore,
    chat_ids: dict[str, ChatId],
    watchers: dict[ChatId, StepWatcher],
    seed: int,
    profile: Profile,
    noise: float,
    steps: int,
) -> SeedFailure | None:
    """Let the run finish, then check the invariants that need a drained chat.

    Args:
        clock: The clock to advance.
        registry: The actors to wait for.
        store: The log to read.
        chat_ids: Every chat the timeline names.
        watchers: The carried watchers.
        seed: For the failure.
        profile: For the failure.
        noise: For the failure.
        steps: How many messages were delivered.

    Returns:
        The failure, or None when everything holds.
    """
    settled = await settle_until_quiet(clock, registry)

    first_chat = chat_ids[sorted(chat_ids)[0]]

    if not settled:
        unsettled = SeedFailure(
            seed=seed,
            profile=profile,
            noise=noise,
            step=steps,
            chat_id=first_chat,
            detail=f"the run would not drain inside {DRAIN_ROUND_LIMIT} timers",
        )

        return unsettled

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
            watchers[one_chat_id].finish(tuple(events), one_actor.state)
        except AssertionError as broken:
            at_the_end = SeedFailure(
                seed=seed,
                profile=profile,
                noise=noise,
                step=steps,
                chat_id=one_chat_id,
                detail=str(broken),
            )

            return at_the_end

    return None


MID_WORKER_BOUNDARY: str = "mid_worker"


class ProcessDied(BaseException):
    """The process died mid-delivery or mid-worker, which is not an application error.

    It inherits `BaseException` rather than `Exception` on purpose, and that is the whole point of
    the class. The actor is built to survive a worker that raises and a post that fails: both are
    caught, recorded and retried. So a `CrashError` raised inside a worker became a `WorkerErrored`
    and a `CrashError` raised inside a post became a `PostFailed` -- the run carried on and no seed
    ever actually died at either boundary, which is how `mid_delivery` and `mid_worker` stayed
    decorative through a 500-seed block.

    A process death is not something the application handles. `except Exception` must not catch it.
    """

    def __init__(self, boundary: str, event_number: int) -> None:
        """Carry where it died and on which event.

        Args:
            boundary: Which boundary was chosen.
            event_number: Which post or run it died on, counted from one.
        """
        message = f"the process died at {boundary} on {event_number}"

        super().__init__(message)

        self.boundary = boundary

        self.event_number = event_number


class SimGateway(Protocol):
    """What this driver needs of a gateway: the port, plus a way to deliver a message into it.

    `MemoryGateway` is the one the driver builds for itself. A crash seed passes a wrapper that
    dies on a chosen post, which is the only way to reach the `mid_delivery` boundary, so the
    parameter is typed by what is used rather than by the one class that used to be passed.
    """

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return the stream of messages arriving from the platform."""
        ...

    async def post(self, post: OutgoingPost) -> MessageId:
        """Put one message in a chat."""
        ...

    async def ack(self, message_id: MessageId) -> None:
        """Acknowledge one inbound message."""
        ...

    async def react(self, reaction: Reaction) -> None:
        """React to one message."""
        ...

    def inject(
        self, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None = None
    ) -> InboundMessage:
        """Deliver one message into the platform."""
        ...

    def transcript(self) -> tuple[TranscriptEntry, ...]:
        """Return the chat as the gateway saw it."""
        ...


async def run_seed(
    seed: int,
    profile: Profile,
    noise: float = NO_NOISE,
    store: EventStore | None = None,
    ids_seed: int | None = None,
    gateway: SimGateway | None = None,
    clock: FakeClock | None = None,
    workers: WorkerRunner | None = None,
    stop_when: Callable[[], bool] | None = None,
) -> SeedRun:
    """Run one seed to the end, checking every invariant after every message.

    Args:
        seed: Which run to generate and replay.
        profile: How busy the chat is.
        noise: The share of bursts the classifier gets wrong.
        store: The log to append to, or None for a fresh in-memory one. The crash driver passes a
            store over a real file, and one that stops working at a chosen append, which is how a
            crash is produced without a hook in production code.
        ids_seed: What to seed the id generator with, or None to use ``seed``. A restarted process
            mints fresh ids, so the half of a crash run that comes after the crash needs its own
            stream: reusing the first half's would mint event ids the log already holds, and the
            store would refuse them as the duplicates they are.
        gateway: The platform to deliver through, or None for a fresh one. A crash run passes the
            **same** gateway to both halves, because a platform outlives a process: it still holds
            every message the dead process saw, and a post that quotes one has to be accepted.
        clock: The clock to run on, or None for a fresh one at ``SIM_START``. A caller passing a
            gateway has to pass its clock too: a gateway stamps what it delivers from the clock it
            was built with, so two clocks in one run would have the platform timestamping messages
            from a clock that never moved.
        workers: The runner to answer with, or this driver's own fake. A crash seed passes one that
            dies mid-run, which is the only way to reach the ``mid_worker`` boundary.
        stop_when: Checked after every message, when the messages run out, **and once more after
            the drain**. A worker dies in a task of its own, so the moment it reports is not tied
            to the loop at all: the drain is where the last runs finish, and checking only before
            it left a run that really crashed recorded as surviving.
            Returning true stops the whole run at once, which
            is what a process death is. A crash seed needs this because the actor deliberately
            survives a worker that raises -- it becomes a ``WorkerErrored`` the retry rule reads --
            so a worker cannot kill this process and the harness has to.

    Raises:
        ProcessDied: When ``stop_when`` says the process is gone.

    Returns:
        What the seed left behind, including the first invariant that broke.
    """
    timeline = generate(seed, profile)

    chat_ids = chat_ids_of(timeline)

    if clock is None:
        clock = FakeClock(SIM_START)

    if gateway is None:
        gateway = MemoryGateway(clock)

    if store is None:
        store = MemoryEventStore()

    id_stream = seed

    if ids_seed is not None:
        id_stream = ids_seed

    ids = SeededIdGen(id_stream)

    noise_rng: Rng | None = None

    if noise > NO_NOISE:
        noise_rng = Rng(seed ^ NOISE_STREAM_OFFSET)

    intake = OracleIntake(ids, noise, noise_rng)

    chosen_workers: WorkerRunner = FakeWorkerRunner(clock, ids, None, _worker_failures_of(timeline))

    if workers is not None:
        chosen_workers = workers

    slots = SimpleSlotManager(clock, ids)

    window = ClockDebouncer(clock, IntakeConfig())

    debouncer = WindowedDebouncer(window)

    collaborators = ChatCollaborators(
        intake=intake, workers=chosen_workers, slots=slots, debouncer=debouncer
    )

    config = ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig())

    registry = ActorRegistry(gateway, store, clock, ids, collaborators, config)

    registry.start()

    failure: SeedFailure | None = None

    steps = 0

    sent_ids: dict[int, MessageId] = {}

    watchers: dict[ChatId, StepWatcher] = {}

    for one_name in sorted(chat_ids):
        watchers[chat_ids[one_name]] = StepWatcher(chat_ids[one_name])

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

            await clock.run_until_idle()

            steps = steps + 1

            if stop_when is not None and stop_when():
                raise ProcessDied(MID_WORKER_BOUNDARY, steps)

            broken = await _first_broken_invariant(store, registry, chat_ids, watchers)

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

        if stop_when is not None and stop_when():
            raise ProcessDied(MID_WORKER_BOUNDARY, steps)

        if failure is None:
            failure = await _drain_and_finish(
                clock, registry, store, chat_ids, watchers, seed, profile, noise, steps
            )

        if stop_when is not None and stop_when():
            raise ProcessDied(MID_WORKER_BOUNDARY, steps)
    finally:
        await registry.aclose()

        await slots.aclose()

    states: dict[ChatId, ChatState] = {}

    event_count = 0

    peak_workers = 0

    for one_name in sorted(chat_ids):
        one_chat_id = chat_ids[one_name]

        stored = await store.read(one_chat_id)

        event_count = event_count + len(stored)

        one_peak = _peak_workers_in(stored)

        if one_peak > peak_workers:
            peak_workers = one_peak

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
        peak_concurrent_workers=peak_workers,
        states=states,
        failure=failure,
    )

    return run
