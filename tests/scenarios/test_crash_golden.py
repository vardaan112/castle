"""The crash golden: one readable transcript of a process dying mid-run and recovering.

The other crash tests assert properties over hundreds of seeds, which is the right shape for
catching a regression and the wrong shape for understanding one. This is the other half: a single
run, written down, that a person can read to see what recovery actually does.

What it shows is the shape of the whole part in twenty lines. Work starts and the log says so. The
process dies. A second process folds that log, sees a request RUNNING with no worker that will ever
report, and appends `RequestRequeued` -- the one event that gets it moving again. Then the work runs
and the answer goes out, once.

It renders the **log** rather than the chat, because what a crash changes is the log. The chat sees
one answer either way, which is the point and also why a chat transcript would make a poor golden
here: the interesting part would be invisible.
"""

import pathlib

import pytest

from chatagent.actor.decide import ActorConfig
from chatagent.actor.registry import ActorRegistry, ChatCollaborators, WindowedDebouncer
from chatagent.actor.slots import SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.events import Event, RequestRequeued
from chatagent.domain.ids import make_chat_id, make_user_id
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.rules import IntakeConfig
from chatagent.sim.driver import SIM_START, settle_until_quiet
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.worker_fake import FakeWorkerRunner
from tests.scenarios.runner import check_rendered

CRASH_GOLDEN_NAME = "crash_mid_run_recovers"

CRASH_CHAT = make_chat_id("chat-crash")

ALICE = make_user_id("alice")

A_SEED = 90

RESTART_SEED = 91

WINDOW_SECONDS = 1.0

MID_RUN_SECONDS = 5.0

DEEP_QUESTION = "do a deep dive on NVDA's last quarter"


def render_log(heading: str, events: tuple[Event, ...]) -> list[str]:
    """Return one readable line per event, under a heading.

    Args:
        heading: What this half of the run is.
        events: The events to render, in log order.

    Returns:
        The lines.
    """
    lines: list[str] = [heading, "-" * len(heading)]

    position = 0

    for one_event in events:
        name = type(one_event).__name__

        tail = ""

        if isinstance(one_event, RequestRequeued):
            tail = f"  reason={one_event.reason}"

        lines.append(f"{position:3d}  {name}{tail}")

        position = position + 1

    lines.append("")

    return lines


def build_registry(
    store: MemoryEventStore, clock: FakeClock, seed: int, gateway: MemoryGateway
) -> tuple[ActorRegistry, SimpleSlotManager]:
    """Return one registry over a store and a platform, with everything else it needs.

    The gateway is passed in because a platform **outlives** a process. Building a fresh one for
    the second half was wrong in a way that showed up in this golden's last line as `PostFailed`:
    a new gateway holds none of the messages the dead process saw, so the recovered answer quoted
    a message the platform had never heard of and was refused.

    Args:
        store: The log to append to.
        clock: The only source of time, which does not restart either.
        seed: What to seed this process's ids with.
        gateway: The platform, shared across the crash.

    Returns:
        The registry and its slot manager, so a caller can close both.
    """
    ids = SeededIdGen(seed)

    slots = SimpleSlotManager(clock, ids)

    window = ClockDebouncer(clock, IntakeConfig())

    collaborators = ChatCollaborators(
        intake=OracleIntake(ids),
        workers=FakeWorkerRunner(clock, ids),
        slots=slots,
        debouncer=WindowedDebouncer(window),
    )

    config = ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig())

    registry = ActorRegistry(gateway, store, clock, ids, collaborators, config)

    return (registry, slots)


async def events_of(store: MemoryEventStore) -> tuple[Event, ...]:
    """Return the chat's whole log.

    Args:
        store: The store to read.

    Returns:
        The events in version order.
    """
    stored = await store.read(CRASH_CHAT)

    events: list[Event] = []

    for one_stored in stored:
        events.append(one_stored.event)

    return tuple(events)


@pytest.mark.anyio
async def test_crash_mid_run_recovers() -> None:
    """One process dies mid-run, a second folds its log and finishes the work."""
    clock = FakeClock(SIM_START)

    store = MemoryEventStore()

    platform = MemoryGateway(clock)

    first, first_slots = build_registry(store, clock, A_SEED, platform)

    first.start()

    platform.inject(chat_id=CRASH_CHAT, sender=ALICE, text=DEEP_QUESTION, reply_to=None)

    await clock.advance(WINDOW_SECONDS)

    await clock.run_until_idle()

    await clock.advance(MID_RUN_SECONDS)

    before = await events_of(store)

    await first.aclose()

    await first_slots.aclose()

    second, second_slots = build_registry(store, clock, RESTART_SEED, platform)

    second.start()

    try:
        await second.recover_every_chat()

        await settle_until_quiet(clock, second)
    finally:
        await second.aclose()

        await second_slots.aclose()

    after = await events_of(store)

    lines: list[str] = ["# crash mid run, recovered", ""]

    lines.extend(render_log("before the crash", before))

    lines.extend(render_log("after recovery", after))

    rendered = "\n".join(lines)

    check_rendered(CRASH_GOLDEN_NAME, rendered)


def test_the_golden_shows_a_requeue() -> None:
    """A golden of a crash that recovered nothing would be a file about nothing.

    The golden is text and text can be rewritten by accident, so this reads it back and holds it to
    containing the one event the whole part is about.
    """
    path = pathlib.Path(__file__).resolve().parent / "golden" / f"{CRASH_GOLDEN_NAME}.txt"

    assert path.exists(), f"{path} is missing"

    written = path.read_text(encoding="utf-8")

    assert "RequestRequeued  reason=crash_recovery" in written

    assert "before the crash" in written

    assert "after recovery" in written
