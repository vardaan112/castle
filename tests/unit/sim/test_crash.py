"""The crashing store: that it dies where it says, and delegates everything else untouched.

A crash injector is a thing a test trusts, so it has to be worth trusting. Two properties matter.
It must die on the chosen side of the chosen append and nowhere else, because a store that died
early would make every crash test measure a different crash than it named. And it must be a real
store the rest of the time, because a wrapper that quietly answered `read` or `version` wrongly
would make recovery look broken when the injector was.
"""

import pathlib
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import cast

import pytest

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.ids import make_chat_id
from chatagent.ports.event_store import StoredEvent
from chatagent.sim.crash import CrashError, CrashingStore, crash_store_path
from tests.builders import make_chat_message, make_message_received

CRASH_CHAT = make_chat_id("crash-chat")

CRASH_INSTANT = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)


def one_event(position: int) -> object:
    """Return one appendable event.

    Args:
        position: Which event this is, used to name it.

    Returns:
        The event.
    """
    message = make_chat_message(
        message_id=f"msg-{position}",
        chat_id=CRASH_CHAT,
        sender="alice",
        text="what's the price of NVDA?",
        reply_to=None,
        received_at=CRASH_INSTANT,
        seq=position,
    )

    received = make_message_received(
        event_id=f"evt-{position}",
        chat_id=CRASH_CHAT,
        at=CRASH_INSTANT,
        causation_id=None,
        message=message,
    )

    return received


@pytest.mark.anyio
async def test_before_append_loses_the_step_it_dies_on() -> None:
    """The point of this boundary: the events never land, so the decision is lost."""
    inner = MemoryEventStore()

    crashing = CrashingStore(inner=inner, boundary="before_append", crash_on_append=2)

    first = await crashing.append(CRASH_CHAT, [one_event(0)], 0)  # pyright: ignore[reportArgumentType]

    assert first == 1

    with pytest.raises(CrashError, match="before_append on append 2"):
        await crashing.append(CRASH_CHAT, [one_event(1)], 1)  # pyright: ignore[reportArgumentType]

    assert await inner.version(CRASH_CHAT) == 1, "the dead step's events reached the store"

    assert crashing.crashed is True


@pytest.mark.anyio
async def test_after_append_keeps_the_step_and_loses_its_effects() -> None:
    """The other side: the events land, and the caller never gets to run their effects."""
    inner = MemoryEventStore()

    crashing = CrashingStore(inner=inner, boundary="after_append", crash_on_append=1)

    with pytest.raises(CrashError, match="after_append on append 1"):
        await crashing.append(CRASH_CHAT, [one_event(0)], 0)  # pyright: ignore[reportArgumentType]

    assert await inner.version(CRASH_CHAT) == 1, "the appended step did not survive"


@pytest.mark.anyio
async def test_it_dies_once_and_then_works() -> None:
    """A second process is not a second crash, and the file has to keep accepting writes.

    Without this, a store that raised on every append past the chosen one would make recovery
    impossible for a reason that has nothing to do with the system under test.
    """
    inner = MemoryEventStore()

    crashing = CrashingStore(inner=inner, boundary="before_append", crash_on_append=1)

    with pytest.raises(CrashError):
        await crashing.append(CRASH_CHAT, [one_event(0)], 0)  # pyright: ignore[reportArgumentType]

    recovered = await crashing.append(CRASH_CHAT, [one_event(1)], 0)  # pyright: ignore[reportArgumentType]

    assert recovered == 1


@pytest.mark.anyio
async def test_it_does_not_die_before_the_chosen_append() -> None:
    """A store that died early would measure a different crash than the one it named."""
    inner = MemoryEventStore()

    crashing = CrashingStore(inner=inner, boundary="before_append", crash_on_append=4)

    for one_position in range(3):
        await crashing.append(CRASH_CHAT, [one_event(one_position)], one_position)  # pyright: ignore[reportArgumentType]

    assert crashing.crashed is False

    assert await inner.version(CRASH_CHAT) == 3


@pytest.mark.anyio
async def test_reads_and_versions_and_chats_pass_straight_through() -> None:
    """A wrapper that answered these wrongly would make recovery look broken when it was not."""
    inner = MemoryEventStore()

    crashing = CrashingStore(inner=inner, boundary="mid_worker", crash_on_append=99)

    await crashing.append(CRASH_CHAT, [one_event(0)], 0)  # pyright: ignore[reportArgumentType]

    assert await crashing.version(CRASH_CHAT) == await inner.version(CRASH_CHAT)

    through = await crashing.read(CRASH_CHAT)

    directly = await inner.read(CRASH_CHAT)

    assert len(through) == len(directly)

    assert await crashing.chats() == await inner.chats()


@pytest.mark.anyio
async def test_the_subscription_is_the_real_one() -> None:
    """A crash does not change what a subscriber saw before it."""
    inner = MemoryEventStore()

    crashing = CrashingStore(inner=inner, boundary="mid_delivery", crash_on_append=99)

    stream = crashing.subscribe()

    assert stream is not None

    generator = cast(AsyncGenerator[StoredEvent, None], stream)

    await generator.aclose()


def test_each_seed_gets_its_own_file(tmp_path: pathlib.Path) -> None:
    """A shared file would make two seeds' logs one, and a failing seed unreadable afterwards."""
    first = crash_store_path(tmp_path, 1)

    second = crash_store_path(tmp_path, 2)

    assert first != second

    assert first.parent == tmp_path

    assert "1" in first.name


@pytest.mark.anyio
async def test_recovery_that_will_not_settle_is_reported_rather_than_waited_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recovery that never finishes is a defect, not a reason to spin.

    `settle_until_quiet` gives up after a bounded number of timers, and this is what turns that
    into a named failure with a seed instead of a suite that sits until `pytest-timeout` kills it.
    """
    import chatagent.sim.crash as crash_module

    async def never_settles(clock: object, registry: object) -> bool:
        return False

    monkeypatch.setattr(crash_module, "settle_until_quiet", never_settles)

    store = MemoryEventStore()

    clock = FakeClock(CRASH_INSTANT)

    found = await crash_module.recover_only(
        store, {"a": CRASH_CHAT}, 7, clock, MemoryGateway(clock)
    )

    assert found is not None

    assert found.startswith("recovery would not settle")

    assert "pending_timers=" in found

    assert "busy_chats=" in found


@pytest.mark.anyio
async def test_a_chat_whose_recovery_failed_is_not_checked_for_invariants() -> None:
    """A half-written chat would report its own stop rather than the cause.

    The recovering actor is given a store that dies on its first append, so the actor fails during
    recovery. Checking its invariants then would measure the interruption, not the system.
    """
    import chatagent.sim.crash as crash_module

    inner = MemoryEventStore()

    await inner.append(CRASH_CHAT, [one_event(0)], 0)  # pyright: ignore[reportArgumentType]

    dying = CrashingStore(inner=inner, boundary="before_append", crash_on_append=1)

    clock = FakeClock(CRASH_INSTANT)

    found = await crash_module.recover_only(
        dying, {"a": CRASH_CHAT}, 11, clock, MemoryGateway(clock)
    )

    assert found is None, f"a failed actor should be skipped, not reported: {found}"
