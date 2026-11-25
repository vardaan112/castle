"""SimpleSlotManager: the two caps, the queue order, the delay and the idempotent release."""

from datetime import UTC, datetime

import pytest

from chatagent.actor.chat_actor import SlotManager
from chatagent.actor.inputs import ActorInput, SlotGranted
from chatagent.actor.slots import (
    DEFAULT_MAX_WORKERS_GLOBAL,
    DEFAULT_MAX_WORKERS_PER_CHAT,
    SimpleSlotManager,
)
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.domain.ids import ChatId, RequestId, make_chat_id, make_request_id

START = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)

CHAT_A: ChatId = make_chat_id("chat-a")

CHAT_B: ChatId = make_chat_id("chat-b")

CHAT_C: ChatId = make_chat_id("chat-c")

CHAT_D: ChatId = make_chat_id("chat-d")

CHAT_E: ChatId = make_chat_id("chat-e")

QUICK = "quick"


class RecordingSink:
    """Keeps every input one chat's actor would have been handed."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.inputs: list[ActorInput] = []

    def __call__(self, actor_input: ActorInput) -> None:
        """Record one input.

        Args:
            actor_input: What the manager handed over.
        """
        self.inputs.append(actor_input)

    def grants(self) -> list[SlotGranted]:
        """Return just the grants, which is all this sink ever receives."""
        collected: list[SlotGranted] = []

        for one_input in self.inputs:
            assert isinstance(one_input, SlotGranted)

            collected.append(one_input)

        return collected


def request_number(index: int) -> RequestId:
    """Return a readable request id for one position in a test.

    Args:
        index: Which request this is.

    Returns:
        A request id of the right shape.
    """
    id_text = f"req_test_{index:04d}"

    request_id = make_request_id(id_text)

    return request_id


def build_manager(
    per_chat: int = DEFAULT_MAX_WORKERS_PER_CHAT, globally: int = DEFAULT_MAX_WORKERS_GLOBAL
) -> tuple[SimpleSlotManager, FakeClock]:
    """Return a manager and the clock it measures delays on.

    Args:
        per_chat: The per-chat cap.
        globally: The global cap.

    Returns:
        The manager and its clock.
    """
    clock = FakeClock(START)

    ids = SeededIdGen(7)

    manager = SimpleSlotManager(clock, ids, per_chat, globally)

    return manager, clock


def test_the_manager_is_a_slot_manager() -> None:
    """The protocol the actor depends on is the one this class implements."""
    manager, _clock = build_manager()

    assert isinstance(manager, SlotManager)


def test_a_request_with_room_is_granted_at_once() -> None:
    """A chat under both caps gets its slot in the same call, with a fresh worker id."""
    manager, _clock = build_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    grants = sink.grants()

    assert len(grants) == 1

    assert grants[0].request_id == request_number(1)

    assert grants[0].hedge is False

    assert manager.held_count(CHAT_A) == 1

    assert manager.waiting_count() == 0


def test_the_per_chat_cap_holds_the_fifth_request_until_a_slot_comes_back() -> None:
    """Four workers is the cap, and the fifth waits for one of them to finish."""
    manager, _clock = build_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    for one_index in range(5):
        manager.request(CHAT_A, request_number(one_index), QUICK, 0.0)

    assert len(sink.grants()) == 4

    assert manager.waiting_count() == 1

    assert manager.held_count(CHAT_A) == 4

    first_worker_id = sink.grants()[0].worker_id

    manager.release(CHAT_A, first_worker_id)

    grants = sink.grants()

    assert len(grants) == 5

    assert grants[4].request_id == request_number(4)

    assert manager.held_count(CHAT_A) == 4


def test_the_queue_within_a_chat_is_first_in_first_served() -> None:
    """Three queued requests are granted in the order they asked."""
    manager, _clock = build_manager(per_chat=1, globally=4)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    for one_index in range(3):
        manager.request(CHAT_A, request_number(one_index), QUICK, 0.0)

    assert len(sink.grants()) == 1

    manager.release(CHAT_A, sink.grants()[0].worker_id)

    manager.release(CHAT_A, sink.grants()[1].worker_id)

    granted_requests: list[RequestId] = []

    for one_grant in sink.grants():
        granted_requests.append(one_grant.request_id)

    assert granted_requests == [request_number(0), request_number(1), request_number(2)]


def test_the_global_cap_holds_a_second_chat_that_is_under_its_own_cap() -> None:
    """One chat's workers can fill the process, and another chat then waits."""
    manager, _clock = build_manager(per_chat=4, globally=2)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_A, request_number(2), QUICK, 0.0)

    manager.request(CHAT_B, request_number(3), QUICK, 0.0)

    assert len(sink_a.grants()) == 2

    assert sink_b.grants() == []

    assert manager.waiting_count() == 1

    manager.release(CHAT_A, sink_a.grants()[0].worker_id)

    assert len(sink_b.grants()) == 1


def test_one_detach_can_start_two_chats_that_were_both_waiting() -> None:
    """The pump keeps granting until no queued chat has room, not just once."""
    manager, _clock = build_manager(per_chat=4, globally=2)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    sink_c = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.attach(CHAT_C, sink_c)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_A, request_number(2), QUICK, 0.0)

    manager.request(CHAT_B, request_number(3), QUICK, 0.0)

    manager.request(CHAT_C, request_number(4), QUICK, 0.0)

    assert manager.waiting_count() == 2

    manager.detach(CHAT_A)

    assert len(sink_b.grants()) == 1

    assert len(sink_c.grants()) == 1

    assert manager.waiting_count() == 0


async def test_a_delayed_request_joins_the_queue_when_its_wait_is_over() -> None:
    """A retry's wait is a timer on the clock, so nothing is granted before it fires."""
    manager, clock = build_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 5.0)

    assert sink.grants() == []

    assert manager.pending_timer_count() == 1

    await clock.advance(4.0)

    assert sink.grants() == []

    await clock.advance(1.0)

    assert len(sink.grants()) == 1

    assert manager.pending_timer_count() == 0


async def test_aclose_cancels_a_delay_that_has_not_fired() -> None:
    """Nothing this manager scheduled outlives it."""
    manager, clock = build_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 5.0)

    await manager.aclose()

    assert manager.pending_timer_count() == 0

    await clock.advance(10.0)

    assert sink.grants() == []

    assert clock.pending_count() == 0


def test_a_negative_delay_is_refused() -> None:
    """A wait that runs backwards is a caller's bug, not a slot to grant at once."""
    manager, _clock = build_manager()

    with pytest.raises(ValueError, match="must not be negative"):
        manager.request(CHAT_A, request_number(1), QUICK, -1.0)


def test_releasing_a_slot_nobody_holds_does_nothing() -> None:
    """The actor releases a cancelled worker and then its report, so one of the two is a no-op."""
    manager, _clock = build_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    worker_id = sink.grants()[0].worker_id

    manager.release(CHAT_A, worker_id)

    manager.release(CHAT_A, worker_id)

    manager.release(CHAT_B, worker_id)

    assert manager.held_count(CHAT_A) == 0

    assert manager.held_count(CHAT_B) == 0

    assert len(sink.grants()) == 1


def test_a_chat_that_was_never_attached_is_granted_nothing() -> None:
    """A slot asked for before the actor attached is dropped rather than held for ever."""
    manager, _clock = build_manager()

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    assert manager.waiting_count() == 0

    assert manager.held_count(CHAT_A) == 0


def test_detaching_a_chat_frees_everything_it_held_and_everything_it_queued() -> None:
    """A closing actor takes its slots and its queue with it."""
    manager, _clock = build_manager(per_chat=1, globally=4)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_A, request_number(2), QUICK, 0.0)

    assert manager.held_count(CHAT_A) == 1

    assert manager.waiting_count() == 1

    manager.detach(CHAT_A)

    assert manager.held_count(CHAT_A) == 0

    assert manager.waiting_count() == 0

    manager.request(CHAT_A, request_number(3), QUICK, 0.0)

    assert len(sink.grants()) == 1, "a detached chat is served nothing more"


def test_detaching_a_chat_that_was_never_attached_is_not_an_error() -> None:
    """An actor that closes before it ever ran still detaches cleanly."""
    manager, _clock = build_manager()

    manager.detach(CHAT_A)

    assert manager.held_count(CHAT_A) == 0


def test_one_release_can_start_two_chats_that_were_both_waiting() -> None:
    """A release pumps the queue until nothing more fits, not only for the chat that released."""
    manager, _clock = build_manager(per_chat=4, globally=2)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    sink_c = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.attach(CHAT_C, sink_c)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_B, request_number(2), QUICK, 0.0)

    manager.request(CHAT_C, request_number(3), QUICK, 0.0)

    assert manager.waiting_count() == 1

    manager.release(CHAT_A, sink_a.grants()[0].worker_id)

    assert len(sink_c.grants()) == 1

    assert manager.waiting_count() == 0


async def test_detaching_a_chat_cancels_the_waits_it_was_owed() -> None:
    """A closing actor's retry delays go with it, and another chat's are left alone."""
    manager, clock = build_manager()

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, request_number(1), QUICK, 5.0)

    manager.request(CHAT_B, request_number(2), QUICK, 5.0)

    assert manager.pending_timer_count() == 2

    manager.detach(CHAT_A)

    assert manager.pending_timer_count() == 1

    assert clock.pending_count() == 1

    await clock.advance(5.0)

    assert sink_a.grants() == []

    assert len(sink_b.grants()) == 1

    await manager.aclose()

    assert clock.pending_count() == 0


def test_a_full_chat_at_the_head_of_the_queue_does_not_block_another_chat() -> None:
    """The queue is scanned for the first entry whose own chat has room, not just read."""
    manager, _clock = build_manager(per_chat=1, globally=4)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_A, request_number(2), QUICK, 0.0)

    assert len(sink_a.grants()) == 1

    assert manager.waiting_count() == 1, "chat A is at its cap with one entry queued"

    manager.request(CHAT_B, request_number(3), QUICK, 0.0)

    assert len(sink_b.grants()) == 1, "chat B has room, so it is served past A's queued entry"

    assert manager.waiting_count() == 1, "and A's entry is still waiting"

    manager.release(CHAT_A, sink_a.grants()[0].worker_id)

    assert len(sink_a.grants()) == 2

    assert manager.waiting_count() == 0


def test_the_default_global_cap_is_sixteen_workers() -> None:
    """Spec section 8's process-wide ceiling, pinned against the defaults rather than a fixture."""
    manager, _clock = build_manager()

    chat_ids = [CHAT_A, CHAT_B, CHAT_C, CHAT_D, CHAT_E]

    sinks: list[RecordingSink] = []

    for one_chat_id in chat_ids:
        one_sink = RecordingSink()

        sinks.append(one_sink)

        manager.attach(one_chat_id, one_sink)

    next_request = 0

    for one_index in range(4):
        for _one_of_four in range(4):
            manager.request(chat_ids[one_index], request_number(next_request), QUICK, 0.0)

            next_request = next_request + 1

    granted_count = 0

    for one_sink in sinks:
        granted_count = granted_count + len(one_sink.grants())

    assert granted_count == 16, "four chats at their own cap of four fill the process"

    assert manager.waiting_count() == 0

    manager.request(CHAT_E, request_number(next_request), QUICK, 0.0)

    assert sinks[4].grants() == [], "the fifth chat waits even though it holds nothing"

    assert manager.waiting_count() == 1

    manager.release(CHAT_A, sinks[0].grants()[0].worker_id)

    assert len(sinks[4].grants()) == 1

    assert manager.waiting_count() == 0
