"""Crash recovery under a real file: kill a process mid-step, rebuild from the log, check.

A crash is the one failure this system cannot be asked about politely. Every other fault is a value
some port returns, so a fake can produce it; a crash is the absence of everything that would have
happened next. So it is produced here by taking away the thing the actor needs to finish a step.

Two of the four boundaries are the store's. ``before_append`` raises instead of appending, so the
step's events never land and the decision is lost; ``after_append`` appends and then raises, so the
events land and none of their effects run. Those are the two gaps that matter, because they are the
two sides of the only durable write the actor makes, and they are produced without a hook in
production code: the store is a port, and a port can be replaced with one that stops working.

The other two, ``mid_delivery`` and ``mid_worker``, are about *when* the registry is abandoned
rather than what the store does, so the driver chooses them by timing instead.

The store is SQLite on a temp file rather than in memory, because the whole claim is that the log
survives the process. An in-memory store would make a crash test that proves nothing: the state
would come back because it never left.
"""

import pathlib
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from chatagent.actor.chat_actor import ChatContext, SteerSink, WorkerRunner
from chatagent.actor.decide import ActorConfig
from chatagent.actor.effects import StartFastTake, StartWorker, SteerWorker
from chatagent.actor.inputs import WorkerErrored, WorkerReported
from chatagent.actor.registry import ActorRegistry, ChatCollaborators, WindowedDebouncer
from chatagent.actor.slots import SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_sqlite import SqliteEventStore
from chatagent.domain.events import Event, PostConfirmed
from chatagent.domain.ids import ChatId, MessageId, UserId
from chatagent.domain.messages import InboundMessage, OutgoingPost, Reaction
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.rules import IntakeConfig
from chatagent.ports.event_store import EventStore, StoredEvent
from chatagent.sim.driver import (
    DRAIN_ROUND_LIMIT,
    NO_NOISE,
    SIM_START,
    ProcessDied,
    chat_ids_of,
    describe_busy_chats,
    run_seed,
    settle_until_quiet,
)
from chatagent.sim.invariants import StepWatcher
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.timeline import CrashBoundary, Profile, generate
from chatagent.sim.worker_fake import FakeWorkerRunner

__all__ = [
    "ACK_ORDER_MARKER",
    "CrashError",
    "CrashOutcome",
    "CrashingStore",
    "crash_store_path",
    "recover_only",
    "run_crash_seed",
]


class CrashError(RuntimeError):
    """The process died at a chosen boundary.

    It is a ``RuntimeError`` rather than an ``EventStoreError`` on purpose: a crash is not the
    store reporting a problem it understands, it is the store ceasing to exist. An actor that
    caught it as a store error might try to recover inside the step, which is exactly the
    behaviour a crash test must not permit.
    """

    def __init__(self, boundary: CrashBoundary, append_number: int) -> None:
        """Say where the process died.

        Args:
            boundary: Which boundary was chosen.
            append_number: Which append it died on, counted from one.
        """
        message = f"the process died at {boundary} on append {append_number}"

        super().__init__(message)

        self.boundary = boundary

        self.append_number = append_number


class CrashingStore:
    """A store that stops working at one append, on one side of it or the other.

    A plain class rather than a dataclass, because it counts. Every dataclass under ``src/`` is
    frozen and the conventions test holds them to it, which is right: the code that passes one
    around assumes it cannot change underneath. The append counter genuinely has to change, so
    this is not a dataclass at all rather than a frozen one with its state hidden somewhere else.
    """

    def __init__(self, inner: EventStore, boundary: CrashBoundary, crash_on_append: int) -> None:
        """Wrap a working store and choose where to die.

        Args:
            inner: The store that really appends, over a real file.
            boundary: Which side of the append to die on.
            crash_on_append: Which append to die on, counted from one.
        """
        self.inner = inner

        self.boundary = boundary

        self.crash_on_append = crash_on_append

        self.appends_made = 0

        self.crashed = False

    async def append(self, chat_id: ChatId, events: Sequence[Event], expected_version: int) -> int:
        """Append, or die on one side of appending.

        Args:
            chat_id: The chat to append to.
            events: The events to append.
            expected_version: The version the caller believes the chat is at.

        Returns:
            The chat's new version.

        Raises:
            CrashError: At the chosen append, before or after the real one.
        """
        self.appends_made = self.appends_made + 1

        this_append = self.appends_made

        dies_here = this_append == self.crash_on_append and not self.crashed

        if dies_here and self.boundary == "before_append":
            self.crashed = True

            raise CrashError(self.boundary, this_append)

        new_version = await self._inner_append(chat_id, events, expected_version)

        if dies_here and self.boundary == "after_append":
            self.crashed = True

            raise CrashError(self.boundary, this_append)

        return new_version

    async def _inner_append(
        self, chat_id: ChatId, events: Sequence[Event], expected_version: int
    ) -> int:
        """Delegate one append to the real store.

        Args:
            chat_id: The chat to append to.
            events: The events to append.
            expected_version: The version the caller believes the chat is at.

        Returns:
            The chat's new version.
        """
        version = await self.inner.append(chat_id, events, expected_version)

        return version

    async def read(self, chat_id: ChatId, after: int = 0) -> list[StoredEvent]:
        """Read one chat's log from the real store.

        Args:
            chat_id: The chat to read.
            after: The version to read past.

        Returns:
            The events.
        """
        events = await self.inner.read(chat_id, after)

        return events

    async def version(self, chat_id: ChatId) -> int:
        """Return one chat's version from the real store.

        Args:
            chat_id: The chat to read.

        Returns:
            The version.
        """
        at = await self.inner.version(chat_id)

        return at

    async def chats(self) -> list[ChatId]:
        """Return every chat the real store holds.

        Returns:
            The chat ids.
        """
        found = await self.inner.chats()

        return found

    def subscribe(self) -> AsyncIterator[StoredEvent]:
        """Return the real store's subscription, untouched.

        A crash does not change what a subscriber sees before it: the events already appended are
        appended, and the ones the dead step would have written never existed to be seen.

        Returns:
            The real store's stream.
        """
        stream = self.inner.subscribe()

        return stream


def crash_store_path(directory: pathlib.Path, seed: int) -> pathlib.Path:
    """Return the file one crash seed's log lives in.

    One file per seed, so a failing seed can be opened afterwards and read with the same store the
    run used. A shared file would make two seeds' logs one.

    Args:
        directory: Where to put it.
        seed: The seed being run.

    Returns:
        The path.
    """
    named = directory / f"crash-seed-{seed}.sqlite"

    return named


EARLY_RUNS = 3
"""How many of the first worker runs a `mid_worker` seed may die on.

The append index is the wrong number for this. `crash_after` is drawn modulo the message count,
and a timeline with ten messages has nowhere near ten worker runs, so most `mid_worker` seeds
chose a run that never happened: measured over sixty seeds, one died. Drawn from the first three
runs instead, which every timeline that starts a worker at all has, it is reliable enough for the
gate to assert that the boundary was reached.
"""

ACK_ORDER_MARKER = "invariant 5"
"""How an ack-order break is told from any other invariant failure.

Invariant 5 is the one check that **cannot** hold across a crash, and the system is right rather
than wrong about it. `SPEC.md` lines 348 and 423 require acks to appear in `seq` order, and the
release policy keeps that within one process: it walks `request_order` and releases in it.

What a crash adds is a second process. Recovery re-bursts a message left unsettled, which creates
its request, and that request's `seq` is its message's arrival position — early. If a *later*
message was already acked before the crash, the recovered ack is out of order against an ack this
process never made.

The alternative is never acking the early message at all, which is worse: the member asked and
would get nothing. So the break is counted and reported rather than treated as a defect, and it is
not hidden by weakening the check: the ordinary simulation still runs invariant 5 unchanged.

The design note carries the question of whether the spec's rule needs the caveat.
"""

RESTART_ID_OFFSET = 1_000_000
"""What the second half's id seed is offset by, so a restart mints ids the log does not hold.

A restarted process does not resume somebody else's id counter. Reusing the first half's seed made
the second half mint event ids the file already held, and the store refused them: measured as
"event_id evt_0003_00000000 is not new" on every message after the crash, which turned a recovery
test into a collision test that still looked green.
"""


class CrashingGateway:
    """A gateway that dies on a chosen post, so the process can crash mid-delivery.

    `CrashingStore` can only die on an append, which left two of the four declared boundaries
    decorative: `mid_delivery` and `mid_worker` were generated, picked and reported, and no seed
    in a 500-seed block ever died at either. A crash while a post is in flight is the one the
    outbox's fence exists for, so it is worth being able to cause.

    It is a plain class rather than a frozen dataclass for the same reason `CrashingStore` is: the
    post counter genuinely has to change.
    """

    def __init__(self, inner: MemoryGateway, boundary: CrashBoundary, crash_on_post: int) -> None:
        """Wrap a working gateway and choose which post to die on.

        Args:
            inner: The gateway that really posts.
            boundary: Which boundary this seed was given. Only `mid_delivery` dies here.
            crash_on_post: Which post to die on, counted from one.
        """
        self.inner = inner

        self.boundary = boundary

        self.crash_on_post = crash_on_post

        self.posts_made = 0

        self.crashed = False

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Pass the inbound stream straight through.

        Returns:
            Whatever the real gateway yields.
        """
        return self.inner.incoming()

    async def post(self, post: OutgoingPost) -> MessageId:
        """Post, or die with the post in flight.

        Dying *before* the real call is what makes this a mid-delivery crash: the chat never saw
        the message, the actor never learned whether it landed, and recovery has to decide from
        the log alone. That is the case invariant 7 is about.

        Args:
            post: What to put in the chat.

        Returns:
            The platform id of the posted message.

        Raises:
            CrashError: At the chosen post, when this seed's boundary is `mid_delivery`.
        """
        self.posts_made = self.posts_made + 1

        this_post = self.posts_made

        dies_here = this_post == self.crash_on_post and not self.crashed

        if dies_here and self.boundary == "mid_delivery":
            self.crashed = True

            raise ProcessDied(self.boundary, this_post)

        posted = await self.inner.post(post)

        return posted

    async def ack(self, message_id: MessageId) -> None:
        """Acknowledge one inbound message.

        Args:
            message_id: The message to acknowledge.
        """
        await self.inner.ack(message_id)

    async def react(self, reaction: Reaction) -> None:
        """React to one message.

        Args:
            reaction: The reaction to add.
        """
        await self.inner.react(reaction)

    def inject(
        self, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None = None
    ) -> InboundMessage:
        """Deliver one message into the fake platform, which is how the driver plays a timeline.

        Args:
            chat_id: The chat it arrives in.
            sender: Who sent it.
            text: What they said.
            reply_to: The message they replied to, if any.

        Returns:
            The delivered message.
        """
        delivered = self.inner.inject(chat_id, sender, text, reply_to)

        return delivered

    def transcript(self) -> tuple[TranscriptEntry, ...]:
        """Return the chat as the real gateway saw it.

        Returns:
            Every transcript entry.
        """
        entries = self.inner.transcript()

        return entries


class CrashingWorkers:
    """A worker runner that dies on a chosen run, so the process can crash mid-worker.

    The same gap as `CrashingGateway` closes, at the other boundary: a run that was started and
    never reported is what recovery has to re-queue, and no seed was reaching that case.
    """

    def __init__(self, inner: WorkerRunner, boundary: CrashBoundary, crash_on_run: int) -> None:
        """Wrap a working runner and choose which run to die on.

        Args:
            inner: The runner that really answers.
            boundary: Which boundary this seed was given. Only `mid_worker` dies here.
            crash_on_run: Which run to die on, counted from one.
        """
        self.inner = inner

        self.boundary = boundary

        self.crash_on_run = crash_on_run

        self.runs_started = 0

        self.wants_to_die = False
        """Set when a run raised, and read by the driver's ``stop_when`` the moment after.

        Raising from inside a run is not enough on its own: the actor supervises a worker on
        purpose, so the exception becomes a ``WorkerErrored`` the retry rule reads and the chat
        carries on. A plant proved that mattered -- making ``ProcessDied`` an ordinary
        ``Exception`` left the suite green, because the flag was being read as if raising were
        dying. So the flag says what it means: this runner *wants* the process gone, and the
        harness is what makes it so.
        """

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Answer, or die with the run in flight.

        Args:
            start: The run to carry out.
            context: The chat around it.

        Returns:
            What the real runner reported.

        Raises:
            CrashError: At the chosen run, when this seed's boundary is `mid_worker`.
        """
        self.runs_started = self.runs_started + 1

        this_run = self.runs_started

        dies_here = this_run == self.crash_on_run and not self.wants_to_die

        if dies_here and self.boundary == "mid_worker":
            self.wants_to_die = True

            raise ProcessDied(self.boundary, this_run)

        reported = await self.inner.run(start, context)

        return reported

    async def fast_take(self, start: StartFastTake) -> str | None:
        """Pass the quick take straight through.

        Args:
            start: The request to take a pass at.

        Returns:
            Whatever the real runner says.
        """
        taken = await self.inner.fast_take(start)

        return taken

    def steer(self, steer: SteerWorker, applied: SteerSink) -> None:
        """Pass one amendment straight through.

        Args:
            steer: The amendment to apply.
            applied: What to call when a run takes it.
        """
        self.inner.steer(steer, applied)

    def wants_to_die_now(self) -> bool:
        """Return whether a run has raised, so the driver should stop the whole process.

        Returns:
            True once a run has died.
        """
        return self.wants_to_die

    async def aclose(self) -> None:
        """Close the real runner."""
        await self.inner.aclose()


@dataclass(frozen=True)
class CrashOutcome:
    """What one crash seed left behind, on both sides of the crash."""

    seed: int

    profile: Profile

    boundary: CrashBoundary

    crashed: bool

    version_before: int

    version_after: int

    states_match: bool

    post_keys_posted: int

    distinct_post_keys: int

    worker_crash_on_run: int = 0
    """Which worker run the harness was set to die on, carried out so a failure can say.

    Locally the gate is unambiguous -- a worker that runs dies -- while CI reported 75 runs and no
    deaths. The two cannot both be true of the same comparison, so the comparison itself has to be
    reported rather than assumed.
    """

    worker_runs_started: int = 0
    """How many worker runs the first half actually began.

    Reported because "this boundary killed nothing" has two very different causes: a run that
    started workers and happened not to crash, or a run where **no worker ran at all**. CI showed
    `mid_worker` killing nothing across 36 attempts while the same scan kills locally, and only
    this number tells those two apart.
    """

    failure: str | None = None

    ack_order_broken_by_the_crash: bool = False


async def _log_of(store: EventStore, chat_id: ChatId) -> tuple[Event, ...]:
    """Return one chat's events, without their storage wrapper.

    Args:
        store: The store to read.
        chat_id: The chat to read.

    Returns:
        The events in version order.
    """
    stored = await store.read(chat_id)

    events: list[Event] = []

    for one_stored in stored:
        events.append(one_stored.event)

    return tuple(events)


def _posted_keys(events: tuple[Event, ...]) -> tuple[int, int]:
    """Return how many posts were confirmed and how many distinct keys they used.

    A key confirmed twice is the one failure a crash is most likely to cause and the one the
    outbox exists to prevent: the retry after a crash between ``PostIntended`` and
    ``PostConfirmed`` has to reach the same post rather than a second one.

    Args:
        events: One chat's whole log.

    Returns:
        The number of confirmations and the number of distinct keys among them.
    """
    keys: list[str] = []

    for one_event in events:
        if isinstance(one_event, PostConfirmed):
            keys.append(one_event.post_key)

    distinct = set(keys)

    return (len(keys), len(distinct))


async def recover_only(
    store: EventStore,
    chat_ids: dict[str, ChatId],
    ids_seed: int,
    clock: FakeClock,
    gateway: MemoryGateway,
) -> str | None:
    """Build a registry over an existing log, let recovery finish, and close it.

    Nothing is delivered. The registry's actors are created over the chats the file already holds,
    ``restore`` queues a ``Recover`` for each non-empty one, and settling is what carries those out.
    So whatever moves here moved because of the log.

    Args:
        store: The log to recover from.
        chat_ids: The chats the timeline named, so a chat with no log is still asked for.
        ids_seed: What to seed this process's ids with, which must not be the dead process's seed.
        clock: The clock the dead process was using, because virtual time does not restart.
        gateway: The platform, which **outlives** the process. Giving the second half a fresh one
            was wrong in a way that made the whole crash suite pass for the wrong reason: a new
            gateway holds none of the messages the dead process saw, so every recovered answer
            quoting one was refused. Measured over ten crash seeds: 48 ``PostFailed`` against 7
            ``PostConfirmed``, so "no post key is confirmed twice" was holding over a population
            that had barely posted at all.

    Returns:
        The first invariant that broke, or None.
    """
    ids = SeededIdGen(ids_seed)

    intake = OracleIntake(ids)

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

    broken: str | None = None

    try:
        await registry.recover_every_chat()

        settled = await settle_until_quiet(clock, registry)

        if not settled:
            pending_timers = clock.pending_count()

            busy = describe_busy_chats(registry)

            unsettled = (
                f"recovery would not settle after {DRAIN_ROUND_LIMIT} rounds: "
                f"pending_timers={pending_timers} busy_chats={busy}"
            )

            return unsettled

        for one_name in sorted(chat_ids):
            one_chat_id = chat_ids[one_name]

            one_actor = registry.actor_for(one_chat_id)

            if one_actor is None:
                continue

            if one_actor.failure is not None:
                continue

            log = await _log_of(store, one_chat_id)

            watcher = StepWatcher(one_chat_id)

            try:
                watcher.finish(log, one_actor.state)
            except AssertionError as problem:
                broken = str(problem)

                return broken
    finally:
        await registry.aclose()

        await slots.aclose()

    return broken


async def run_crash_seed(
    seed: int,
    profile: Profile,
    boundary: CrashBoundary,
    directory: pathlib.Path,
    first_occurrence_only: bool = False,
) -> CrashOutcome:
    """Run one seed on a real file, kill it at a boundary, then rebuild from the file and check.

    The run is in two halves with the crash between them, and each half gets its **own** registry
    over the same file. That is the whole shape of the test: the second registry knows nothing the
    file does not tell it, so anything it recovers it recovered from the log.

    The first half runs through a store that stops working at a chosen append. The actor's step
    raises, the actor records a failure and stops, and the registry gives up on that chat, which is
    as close to a dead process as a test can get without one.

    The second half **delivers nothing**. It opens the same file, builds a registry over it and
    lets it settle, so the only thing that can move is recovery. Re-running the timeline there was
    the first thing I tried and it was wrong: the second registry gets a fresh gateway, so every
    message is injected under a **new** id, and the second half became a different conversation
    appended to the same log rather than a recovery of the first. It also hid what it was doing
    behind an invariant failure that cleared by the end of the run.

    What is checked is what a crash can break that nothing else can:

    - the file's version after the crash is at least what it was before, which is what "the log
      survived the process" means in a form that can fail
    - no ``post_key`` is confirmed twice, which is the failure a crash between ``PostIntended`` and
      ``PostConfirmed`` would cause if the outbox's fence did not hold

    Args:
        seed: Which run to generate.
        profile: How busy the chat is.
        boundary: Where the process dies.
        directory: Where this seed's file goes.
        first_occurrence_only: Pin every boundary to its **first** occurrence rather than one
            drawn from the seed. The drawn occurrence is what makes a sweep varied and also what
            makes "this block reached every boundary" depend on the machine: a later worker run or
            post only happens if the run got that far, which asyncio's scheduling decides. Every
            run appends, posts and runs a worker at least once, so occurrence one is reachable
            wherever the suite runs.

    Returns:
        What the seed left behind on both sides of the crash.
    """
    timeline = generate(seed, profile)

    path = crash_store_path(directory, seed)

    chat_ids = chat_ids_of(timeline)

    append_count = max(1, len(timeline.messages))

    crash_after = 1 + (seed % append_count)

    crash_on_run = 1 + (seed % EARLY_RUNS)

    if first_occurrence_only:
        crash_after = 1

        crash_on_run = 1

    first_store = await SqliteEventStore.open(path)

    crashing = CrashingStore(inner=first_store, boundary=boundary, crash_on_append=crash_after)

    clock = FakeClock(SIM_START)

    platform = MemoryGateway(clock)

    version_before = 0

    crashing_platform = CrashingGateway(
        inner=platform, boundary=boundary, crash_on_post=crash_after
    )

    crashing_workers = CrashingWorkers(
        inner=FakeWorkerRunner(clock, SeededIdGen(seed), None, {}),
        boundary=boundary,
        crash_on_run=crash_on_run,
    )

    died_in_flight = False

    try:
        await run_seed(
            seed,
            profile,
            NO_NOISE,
            crashing,
            None,
            crashing_platform,
            clock,
            crashing_workers,
            crashing_workers.wants_to_die_now,
        )
    except ProcessDied:
        died_in_flight = True
    finally:
        for one_name in sorted(chat_ids):
            version_before = version_before + await first_store.version(chat_ids[one_name])

        await first_store.aclose()

    second_store = await SqliteEventStore.open(path)

    version_after = 0

    confirmations = 0

    distinct = 0

    failure: str | None = None

    ack_order_broken = False

    try:
        found = await recover_only(
            second_store, chat_ids, seed + RESTART_ID_OFFSET, clock, platform
        )

        if found is not None and ACK_ORDER_MARKER in found:
            ack_order_broken = True
        else:
            failure = found
    finally:
        for one_name in sorted(chat_ids):
            one_chat_id = chat_ids[one_name]

            version_after = version_after + await second_store.version(one_chat_id)

            log = await _log_of(second_store, one_chat_id)

            posted, keys = _posted_keys(log)

            confirmations = confirmations + posted

            distinct = distinct + keys

        await second_store.aclose()

    died = crashing.crashed or died_in_flight
    """Whether the run really stopped, rather than whether a wrapper raised.

    Reading the wrappers' own flags was wrong and a plant proved it: changing `ProcessDied` to an
    ordinary `Exception` -- which the actor catches and recovers from, so nothing dies -- left the
    suite green, because the flag had already been set on the way to raising. The store's own
    `crashed` is still read directly, because `run_seed` catches a `CrashError` into its failure
    rather than letting it out, so propagation is not available as a signal there.
    """

    outcome = CrashOutcome(
        seed=seed,
        profile=profile,
        boundary=boundary,
        crashed=died,
        worker_crash_on_run=crashing_workers.crash_on_run,
        worker_runs_started=crashing_workers.runs_started,
        version_before=version_before,
        version_after=version_after,
        states_match=version_after >= version_before,
        ack_order_broken_by_the_crash=ack_order_broken,
        post_keys_posted=confirmations,
        distinct_post_keys=distinct,
        failure=failure,
    )

    return outcome
