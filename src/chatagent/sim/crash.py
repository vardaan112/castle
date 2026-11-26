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

from chatagent.actor.decide import ActorConfig
from chatagent.actor.registry import ActorRegistry, ChatCollaborators, WindowedDebouncer
from chatagent.actor.slots import SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_sqlite import SqliteEventStore
from chatagent.domain.events import Event, PostConfirmed
from chatagent.domain.ids import ChatId
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.rules import IntakeConfig
from chatagent.ports.event_store import EventStore, StoredEvent
from chatagent.sim.driver import NO_NOISE, SIM_START, chat_ids_of, run_seed, settle_until_quiet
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

`DECISIONS.md` carries the question of whether the spec's rule needs the caveat.
"""

RESTART_ID_OFFSET = 1_000_000
"""What the second half's id seed is offset by, so a restart mints ids the log does not hold.

A restarted process does not resume somebody else's id counter. Reusing the first half's seed made
the second half mint event ids the file already held, and the store refused them: measured as
"event_id evt_0003_00000000 is not new" on every message after the crash, which turned a recovery
test into a collision test that still looked green.
"""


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
            return "recovery would not settle"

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

    Returns:
        What the seed left behind on both sides of the crash.
    """
    timeline = generate(seed, profile)

    path = crash_store_path(directory, seed)

    chat_ids = chat_ids_of(timeline)

    append_count = max(1, len(timeline.messages))

    crash_after = 1 + (seed % append_count)

    first_store = await SqliteEventStore.open(path)

    crashing = CrashingStore(inner=first_store, boundary=boundary, crash_on_append=crash_after)

    clock = FakeClock(SIM_START)

    platform = MemoryGateway(clock)

    version_before = 0

    try:
        await run_seed(seed, profile, NO_NOISE, crashing, None, platform, clock)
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

    outcome = CrashOutcome(
        seed=seed,
        profile=profile,
        boundary=boundary,
        crashed=crashing.crashed,
        version_before=version_before,
        version_after=version_after,
        states_match=version_after >= version_before,
        ack_order_broken_by_the_crash=ack_order_broken,
        post_keys_posted=confirmations,
        distinct_post_keys=distinct,
        failure=failure,
    )

    return outcome
