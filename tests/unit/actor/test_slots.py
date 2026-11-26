"""The two slot managers: the caps, the queue order, the delay and the idempotent release.

The first half is ``SimpleSlotManager``, part 4.3's arrival-ordered queue. The second half, from
``build_fair_manager`` down, is ``FairSlotManager``: the same two caps with a round-robin over the
chats that are waiting, which is the manager the registry runs.
"""

from dataclasses import dataclass
from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.actor.chat_actor import SlotManager
from chatagent.actor.inputs import ActorInput, SlotGranted
from chatagent.actor.slots import (
    DEFAULT_HEDGE_AFTER_S,
    DEFAULT_MAX_WORKERS_GLOBAL,
    DEFAULT_MAX_WORKERS_PER_CHAT,
    FairSlotManager,
    SimpleSlotManager,
)
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.domain.ids import (
    ChatId,
    RequestId,
    WorkerId,
    make_chat_id,
    make_request_id,
    make_worker_id,
)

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


def worker_number(index: int) -> WorkerId:
    """Return a readable worker id for one position in a test.

    Args:
        index: Which worker this is.

    Returns:
        A worker id of the right shape.
    """
    id_text = f"wrk_test_{index:04d}"

    worker_id = make_worker_id(id_text)

    return worker_id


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
    per_chat: int = DEFAULT_MAX_WORKERS_PER_CHAT,
    globally: int = DEFAULT_MAX_WORKERS_GLOBAL,
    hedge_after_s: float = DEFAULT_HEDGE_AFTER_S,
) -> tuple[SimpleSlotManager, FakeClock]:
    """Return a manager and the clock it measures delays on.

    Args:
        per_chat: The per-chat cap.
        globally: The global cap.
        hedge_after_s: How long a quick run may go before a second worker is offered.

    Returns:
        The manager and its clock.
    """
    clock = FakeClock(START)

    ids = SeededIdGen(7)

    manager = SimpleSlotManager(clock, ids, per_chat, globally, hedge_after_s)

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


def build_fair_manager(
    per_chat: int = DEFAULT_MAX_WORKERS_PER_CHAT, globally: int = DEFAULT_MAX_WORKERS_GLOBAL
) -> tuple[FairSlotManager, FakeClock]:
    """Return a round-robin manager and the clock it measures delays on.

    Args:
        per_chat: The per-chat cap.
        globally: The global cap.

    Returns:
        The manager and its clock.
    """
    clock = FakeClock(START)

    ids = SeededIdGen(7)

    manager = FairSlotManager(clock, ids, per_chat, globally)

    return manager, clock


def test_the_fair_manager_is_a_slot_manager() -> None:
    """The protocol the actor depends on is the one this class implements."""
    manager, _clock = build_fair_manager()

    assert isinstance(manager, SlotManager)


def test_fair_grants_a_request_with_room_at_once() -> None:
    """A chat under both caps gets its slot in the same call, with a fresh worker id."""
    manager, _clock = build_fair_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    grants = sink.grants()

    assert len(grants) == 1

    assert grants[0].request_id == request_number(1)

    assert grants[0].hedge is False

    assert manager.held_count(CHAT_A) == 1

    assert manager.waiting_count() == 0

    assert manager.rotation() == ()


def test_fair_holds_the_fifth_request_of_one_chat() -> None:
    """Four workers is the per-chat cap, whatever the rotation says."""
    manager, _clock = build_fair_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    for one_index in range(5):
        manager.request(CHAT_A, request_number(one_index), QUICK, 0.0)

    assert len(sink.grants()) == 4

    assert manager.waiting_count() == 1

    assert manager.waiting_count_for(CHAT_A) == 1

    assert manager.waiting_count_for(CHAT_B) == 0

    assert manager.rotation() == (CHAT_A,)

    manager.release(CHAT_A, sink.grants()[0].worker_id)

    assert len(sink.grants()) == 5

    assert sink.grants()[4].request_id == request_number(4)

    assert manager.rotation() == (), "the chat leaves the rotation when its queue empties"


def test_fair_keeps_one_chat_s_queue_first_in_first_served() -> None:
    """Within a chat the order is arrival order, which is request order and so seq order."""
    manager, _clock = build_fair_manager(per_chat=1, globally=4)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    for one_index in range(3):
        manager.request(CHAT_A, request_number(one_index), QUICK, 0.0)

    manager.release(CHAT_A, sink.grants()[0].worker_id)

    manager.release(CHAT_A, sink.grants()[1].worker_id)

    granted_requests: list[RequestId] = []

    for one_grant in sink.grants():
        granted_requests.append(one_grant.request_id)

    assert granted_requests == [request_number(0), request_number(1), request_number(2)]


def test_fair_holds_a_second_chat_at_the_global_cap() -> None:
    """One chat's workers can fill the process, and another chat then waits its turn."""
    manager, _clock = build_fair_manager(per_chat=4, globally=2)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_A, request_number(2), QUICK, 0.0)

    manager.request(CHAT_B, request_number(3), QUICK, 0.0)

    assert len(sink_a.grants()) == 2

    assert sink_b.grants() == []

    manager.release(CHAT_A, sink_a.grants()[0].worker_id)

    assert len(sink_b.grants()) == 1


def test_one_chat_s_backlog_does_not_make_another_chat_wait_for_all_of_it() -> None:
    """The whole point of the round-robin, and the one thing the arrival queue gets wrong.

    Chat A queues eight questions before chat B asks one. Under one arrival-ordered queue B would
    be ninth. Here B waits for one grant per chat ahead of it, which is two releases.
    """
    manager, _clock = build_fair_manager(per_chat=4, globally=1)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    for one_index in range(8):
        manager.request(CHAT_A, request_number(one_index), QUICK, 0.0)

    manager.request(CHAT_B, request_number(100), QUICK, 0.0)

    assert len(sink_a.grants()) == 1

    assert sink_b.grants() == []

    manager.release(CHAT_A, sink_a.grants()[0].worker_id)

    assert len(sink_b.grants()) == 1, "B was served on the first release, not the ninth"

    assert len(sink_a.grants()) == 1

    assert manager.waiting_count() == 7


def test_a_stream_of_new_chats_starves_an_established_one_until_part_7_1() -> None:
    """A never-granted chat precedes **every** granted chat, so newcomers can starve a backlog.

    This pins behaviour the spec forbids and this part does not fix: section 8 gives aging to part
    7.1 and names "no starvation" as 7.1's bar, and 7.1 replaces this manager. The test exists so
    that the limit is enforced rather than described, and so 7.1 has to delete it deliberately
    rather than discover the case for itself.
    """
    manager, _clock = build_fair_manager(per_chat=4, globally=1)

    established_sink = RecordingSink()

    manager.attach(CHAT_A, established_sink)

    for one_index in range(4):
        manager.request(CHAT_A, request_number(one_index), QUICK, 0.0)

    assert len(established_sink.grants()) == 1

    newcomer_grants = 0

    holder_chat = CHAT_A

    holder_worker = established_sink.grants()[-1].worker_id

    for one_round in range(10):
        newcomer_chat = make_chat_id(f"chat-new-{one_round}")

        newcomer_sink = RecordingSink()

        manager.attach(newcomer_chat, newcomer_sink)

        manager.request(newcomer_chat, request_number(500 + one_round), QUICK, 0.0)

        manager.release(holder_chat, holder_worker)

        grants_to_this_newcomer = newcomer_sink.grants()

        assert len(grants_to_this_newcomer) == 1, (
            f"round {one_round}: the newcomer took the free slot ahead of the backlog"
        )

        newcomer_grants = newcomer_grants + len(grants_to_this_newcomer)

        holder_chat = newcomer_chat

        holder_worker = grants_to_this_newcomer[-1].worker_id

    assert newcomer_grants == 10, "every newcomer took the freed slot"

    assert len(established_sink.grants()) == 1, (
        "the established chat was granted once and then starved for ten rounds"
    )

    assert manager.waiting_count() == 3


def test_two_chats_that_have_never_been_granted_are_served_in_arrival_order() -> None:
    """Between two newcomers the older queue goes first, which is not the order of their names.

    ``chat-e`` asks before ``chat-a`` and both are waiting on a third chat's slot, so the only
    thing that can separate them is the ticket of their oldest queued request. Both chats sorted
    by name instead would read the same way in every other test in this file, because everywhere
    else the chat that asks first is also the one whose name sorts first.
    """
    manager, _clock = build_fair_manager(per_chat=4, globally=1)

    sink_holder = RecordingSink()

    sink_asked_first = RecordingSink()

    sink_asked_second = RecordingSink()

    manager.attach(CHAT_B, sink_holder)

    manager.attach(CHAT_E, sink_asked_first)

    manager.attach(CHAT_A, sink_asked_second)

    manager.request(CHAT_B, request_number(1), QUICK, 0.0)

    assert len(sink_holder.grants()) == 1, "chat B has filled the process"

    manager.request(CHAT_E, request_number(2), QUICK, 0.0)

    manager.request(CHAT_A, request_number(3), QUICK, 0.0)

    assert manager.rotation() == (CHAT_E, CHAT_A)

    manager.release(CHAT_B, sink_holder.grants()[0].worker_id)

    assert len(sink_asked_first.grants()) == 1, "the chat that asked first took the free slot"

    assert sink_asked_second.grants() == []


def test_a_chat_that_comes_back_is_served_as_one_that_has_never_been_granted() -> None:
    """A detach forgets the chat's place in the rotation, so a new actor starts at the front.

    Chat A ran once, closed, and is a new actor asking again. Keeping its old grant number would
    put it behind every chat that has never been granted, including one that asked after it.
    """
    manager, _clock = build_fair_manager(per_chat=4, globally=1)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    sink_c = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.attach(CHAT_C, sink_c)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.release(CHAT_A, sink_a.grants()[0].worker_id)

    manager.detach(CHAT_A)

    manager.request(CHAT_B, request_number(2), QUICK, 0.0)

    assert len(sink_b.grants()) == 1, "chat B now holds the only slot in the process"

    returning_sink = RecordingSink()

    manager.attach(CHAT_A, returning_sink)

    manager.request(CHAT_A, request_number(3), QUICK, 0.0)

    manager.request(CHAT_C, request_number(4), QUICK, 0.0)

    assert manager.rotation() == (CHAT_A, CHAT_C)

    manager.release(CHAT_B, sink_b.grants()[0].worker_id)

    assert len(returning_sink.grants()) == 1, "the returning chat was not sent to the back"

    assert sink_c.grants() == []


def test_fair_detaching_a_chat_frees_its_slots_its_queue_and_its_waits() -> None:
    """A closing actor takes everything it was holding and everything it had queued."""
    manager, clock = build_fair_manager(per_chat=1, globally=4)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_A, request_number(2), QUICK, 0.0)

    manager.request(CHAT_A, request_number(3), QUICK, 5.0)

    assert manager.held_count(CHAT_A) == 1

    assert manager.waiting_count() == 1

    assert manager.pending_timer_count() == 1

    manager.detach(CHAT_A)

    assert manager.held_count(CHAT_A) == 0

    assert manager.waiting_count() == 0

    assert manager.pending_timer_count() == 0

    assert manager.rotation() == ()

    assert clock.pending_count() == 0

    manager.request(CHAT_A, request_number(4), QUICK, 0.0)

    assert len(sink.grants()) == 1, "a detached chat is served nothing more"


def test_fair_detaching_a_chat_drops_its_queue_even_when_the_process_is_full() -> None:
    """A closing actor's queue goes whether or not the pump can reach it.

    When the global cap is already spent the pump grants nothing, so the entries a detach left
    behind would never be swept up by the sink-is-gone path: they would sit in the queue, in
    ``waiting_count`` and in the turn order, for the life of the process.
    """
    manager, _clock = build_fair_manager(per_chat=4, globally=1)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_B, request_number(1), QUICK, 0.0)

    assert len(sink_b.grants()) == 1, "chat B has filled the process"

    manager.request(CHAT_A, request_number(2), QUICK, 0.0)

    manager.request(CHAT_A, request_number(3), QUICK, 0.0)

    assert manager.waiting_count() == 2

    manager.detach(CHAT_A)

    assert manager.waiting_count() == 0

    assert manager.rotation() == ()

    assert manager.waiting_count_for(CHAT_A) == 0


def test_fair_detaching_a_chat_that_was_never_attached_is_not_an_error() -> None:
    """An actor that closes before it ever ran still detaches cleanly."""
    manager, _clock = build_fair_manager()

    manager.detach(CHAT_A)

    assert manager.held_count(CHAT_A) == 0

    assert manager.waiting_count_for(CHAT_A) == 0


def test_fair_releasing_a_slot_nobody_holds_does_nothing() -> None:
    """The actor releases a cancelled worker and then its report, so one of the two is a no-op."""
    manager, _clock = build_fair_manager()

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


def test_fair_grants_a_chat_that_was_never_attached_nothing() -> None:
    """A slot asked for before the actor attached is dropped rather than held for ever."""
    manager, _clock = build_fair_manager()

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    assert manager.waiting_count() == 0

    assert manager.held_count(CHAT_A) == 0

    assert manager.rotation() == ()


async def test_fair_serves_a_delayed_request_when_its_wait_is_over() -> None:
    """A retry's wait is a timer on the clock, so nothing is granted before it fires."""
    manager, clock = build_fair_manager()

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


async def test_fair_aclose_cancels_a_delay_that_has_not_fired() -> None:
    """Nothing this manager scheduled outlives it.

    The clock is asked before time is advanced as well as after. Letting go of the sinks means a
    timer that does fire grants nothing, so the count afterwards alone would pass a manager that
    had left every one of its callbacks on the clock.
    """
    manager, clock = build_fair_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 5.0)

    assert clock.pending_count() == 1

    await manager.aclose()

    assert manager.pending_timer_count() == 0

    assert clock.pending_count() == 0, "the timer was taken off the clock, not merely forgotten"

    await clock.advance(10.0)

    assert sink.grants() == []

    assert clock.pending_count() == 0


async def test_fair_detaching_a_chat_after_aclose_is_not_an_error() -> None:
    """``aclose`` leaves the two halves of a wait agreeing with each other.

    A timer and the entry it would have queued are written together and cleared together, and a
    detach of a chat that still has an entry with no timer raises. Nothing in the registry's own
    shutdown order detaches after the manager has closed, which is exactly why a later caller who
    does would find out the hard way.
    """
    manager, clock = build_fair_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 5.0)

    await manager.aclose()

    manager.detach(CHAT_A)

    assert manager.pending_timer_count() == 0

    assert manager.waiting_count() == 0

    await clock.advance(10.0)

    assert sink.grants() == []


async def test_fair_aclose_lets_go_of_every_chat_as_well_as_every_timer() -> None:
    """After shutdown nothing reaches an actor, because a grant then is a worker nobody closes.

    An actor whose own shutdown broke part way through is the caller that would still be
    releasing slots here, and before this it would have been handed a brand-new worker.
    """
    manager, _clock = build_fair_manager(per_chat=1, globally=1)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_A, request_number(2), QUICK, 0.0)

    assert len(sink.grants()) == 1

    assert manager.waiting_count() == 1

    held_worker_id = sink.grants()[0].worker_id

    await manager.aclose()

    assert manager.held_count(CHAT_A) == 0

    assert manager.waiting_count() == 0

    manager.release(CHAT_A, held_worker_id)

    assert len(sink.grants()) == 1, "the release after shutdown granted nothing"

    manager.request(CHAT_A, request_number(3), QUICK, 0.0)

    assert len(sink.grants()) == 1, "and neither did a request after shutdown"


def test_fair_refuses_a_negative_delay() -> None:
    """A wait that runs backwards is a caller's bug, not a slot to grant at once."""
    manager, _clock = build_fair_manager()

    with pytest.raises(ValueError, match="must not be negative"):
        manager.request(CHAT_A, request_number(1), QUICK, -1.0)


def test_fair_pumps_until_nothing_more_fits() -> None:
    """One release can start two chats, because a grant frees nothing by itself."""
    manager, _clock = build_fair_manager(per_chat=4, globally=2)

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


def test_fair_rotates_three_chats_in_turn() -> None:
    """Three chats with a backlog each are served one grant at a time, in rotation."""
    manager, _clock = build_fair_manager(per_chat=4, globally=1)

    sinks: dict[ChatId, RecordingSink] = {}

    chat_ids = [CHAT_A, CHAT_B, CHAT_C]

    for one_chat_id in chat_ids:
        one_sink = RecordingSink()

        sinks[one_chat_id] = one_sink

        manager.attach(one_chat_id, one_sink)

    next_request = 0

    for one_chat_id in chat_ids:
        for _one_of_three in range(3):
            manager.request(one_chat_id, request_number(next_request), QUICK, 0.0)

            next_request = next_request + 1

    served: list[ChatId] = []

    for _one_of_eight in range(8):
        for one_chat_id in chat_ids:
            if manager.held_count(one_chat_id) == 0:
                continue

            served.append(one_chat_id)

            manager.release(one_chat_id, sinks[one_chat_id].grants()[-1].worker_id)

            break

    assert served == [
        CHAT_A,
        CHAT_B,
        CHAT_C,
        CHAT_A,
        CHAT_B,
        CHAT_C,
        CHAT_A,
        CHAT_B,
    ]


def test_the_fair_manager_keeps_the_default_global_cap_of_sixteen() -> None:
    """Spec section 8's process-wide ceiling, pinned against the defaults rather than a fixture."""
    manager, _clock = build_fair_manager()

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

    manager.release(CHAT_A, sinks[0].grants()[0].worker_id)

    assert len(sinks[4].grants()) == 1


REQUEST_OP = "request"

RELEASE_OP = "release"

BOGUS_RELEASE_OP = "bogus-release"

DETACH_OP = "detach"

OPERATION_KINDS = (
    REQUEST_OP,
    REQUEST_OP,
    REQUEST_OP,
    REQUEST_OP,
    REQUEST_OP,
    REQUEST_OP,
    RELEASE_OP,
    RELEASE_OP,
    RELEASE_OP,
    BOGUS_RELEASE_OP,
    DETACH_OP,
)
"""What one generated step does, weighted so that queues build up before they are drained.

An unweighted draw spends a quarter of its steps detaching, which empties the manager before
either cap can bind, so the caps would never be tested and nothing would ever queue.
"""

PROPERTY_CHATS = (CHAT_A, CHAT_B, CHAT_C)

PROPERTY_PER_CHAT_CAP = 2

PROPERTY_GLOBAL_CAP = 3

PICKS = (0, 1, 2, 3)

MAX_DRAIN_RELEASES = 200

NEVER_HELD_WORKER: WorkerId = make_worker_id("wrk_test_999999")

SLOT_OPERATIONS = st.lists(
    st.tuples(
        st.sampled_from(OPERATION_KINDS),
        st.sampled_from(PROPERTY_CHATS),
        st.sampled_from(PICKS),
    ),
    min_size=1,
    max_size=30,
)
"""A run of slot traffic over three chats: ask, release, release something nobody holds, detach."""


@dataclass(frozen=True)
class Snapshot:
    """What the manager and the test's own model both said, at one step of a walk."""

    held_by_chat: tuple[int, ...]

    model_held_by_chat: tuple[int, ...]

    global_held: int

    waiting: int

    every_waiting_chat_is_full: bool


class FairWalk:
    """Plays a generated run of slot traffic and keeps a model of what it should have seen."""

    def __init__(self) -> None:
        """Attach three chats to a manager with small caps, so both caps bind often."""
        self.manager, self.clock = build_fair_manager(
            per_chat=PROPERTY_PER_CHAT_CAP, globally=PROPERTY_GLOBAL_CAP
        )

        self.sinks: dict[ChatId, RecordingSink] = {}

        self.consumed: dict[ChatId, int] = {}

        self.outstanding: dict[ChatId, list[RequestId]] = {}

        self.held_workers: dict[ChatId, list[WorkerId]] = {}

        self.gone: list[ChatId] = []

        self.granted_request_ids: list[RequestId] = []

        self.snapshots: list[Snapshot] = []

        self.next_request = 0

        for one_chat_id in PROPERTY_CHATS:
            one_sink = RecordingSink()

            self.sinks[one_chat_id] = one_sink

            self.consumed[one_chat_id] = 0

            self.outstanding[one_chat_id] = []

            self.held_workers[one_chat_id] = []

            self.manager.attach(one_chat_id, one_sink)

    def _take_the_new_grants(self) -> None:
        """Read every grant the manager has handed out since this was last called."""
        for one_chat_id in PROPERTY_CHATS:
            grants = self.sinks[one_chat_id].grants()

            already_read = self.consumed[one_chat_id]

            for one_index in range(already_read, len(grants)):
                one_grant = grants[one_index]

                self.granted_request_ids.append(one_grant.request_id)

                self.held_workers[one_chat_id].append(one_grant.worker_id)

                if one_grant.request_id in self.outstanding[one_chat_id]:
                    self.outstanding[one_chat_id].remove(one_grant.request_id)

            self.consumed[one_chat_id] = len(grants)

    def _snapshot(self) -> None:
        """Record what the manager and the model say, so a property can read it afterwards."""
        held: list[int] = []

        model_held: list[int] = []

        for one_chat_id in PROPERTY_CHATS:
            held.append(self.manager.held_count(one_chat_id))

            model_held.append(len(self.held_workers[one_chat_id]))

        global_held = 0

        for one_count in held:
            global_held = global_held + one_count

        every_waiting_chat_is_full = True

        for one_chat_id in self.manager.rotation():
            if self.manager.held_count(one_chat_id) < PROPERTY_PER_CHAT_CAP:
                every_waiting_chat_is_full = False

        snapshot = Snapshot(
            held_by_chat=tuple(held),
            model_held_by_chat=tuple(model_held),
            global_held=global_held,
            waiting=self.manager.waiting_count(),
            every_waiting_chat_is_full=every_waiting_chat_is_full,
        )

        self.snapshots.append(snapshot)

    def _ask(self, chat_id: ChatId) -> None:
        """Ask for one slot in one chat, unless that chat's actor has already closed.

        Args:
            chat_id: The chat asking.
        """
        if chat_id in self.gone:
            return

        number = self.next_request

        self.next_request = number + 1

        request_id = request_number(number)

        self.outstanding[chat_id].append(request_id)

        self.manager.request(chat_id, request_id, QUICK, 0.0)

    def _give_one_back(self, chat_id: ChatId, pick: int) -> None:
        """Release one of the slots a chat is holding, chosen by the generated number.

        Args:
            chat_id: The chat releasing.
            pick: Which of its workers to release.
        """
        workers = self.held_workers[chat_id]

        worker_count = len(workers)

        if worker_count == 0:
            return

        index = pick % worker_count

        worker_id = workers.pop(index)

        self.manager.release(chat_id, worker_id)

    def _close(self, chat_id: ChatId) -> None:
        """Close one chat's actor, which takes its slots and its queue with it.

        Args:
            chat_id: The chat closing.
        """
        self.manager.detach(chat_id)

        if chat_id not in self.gone:
            self.gone.append(chat_id)

        self.outstanding[chat_id] = []

        self.held_workers[chat_id] = []

    def play(self, operations: list[tuple[str, ChatId, int]]) -> None:
        """Run every generated step, taking a snapshot after each one.

        Args:
            operations: The generated run.
        """
        for one_kind, one_chat_id, one_pick in operations:
            if one_kind == REQUEST_OP:
                self._ask(one_chat_id)

            elif one_kind == RELEASE_OP:
                self._give_one_back(one_chat_id, one_pick)

            elif one_kind == BOGUS_RELEASE_OP:
                self.manager.release(one_chat_id, NEVER_HELD_WORKER)

            else:
                self._close(one_chat_id)

            self._take_the_new_grants()

            self._snapshot()

    def drain(self) -> int:
        """Free one slot at a time until nothing is queued, and say how long that took.

        Returns:
            How many releases it took to empty the queues.

        Raises:
            AssertionError: If something is waiting while nothing at all is held, which is a
                manager that will never grant again however long a caller waits.
        """
        releases = 0

        while releases < MAX_DRAIN_RELEASES:
            if self.manager.waiting_count() == 0:
                return releases

            released_one = False

            for one_chat_id in PROPERTY_CHATS:
                if len(self.held_workers[one_chat_id]) == 0:
                    continue

                self._give_one_back(one_chat_id, 0)

                released_one = True

                break

            assert released_one, (
                f"{self.manager.waiting_count()} requests are queued and nothing is held, so no "
                f"release can ever come: the manager is stuck"
            )

            releases = releases + 1

            self._take_the_new_grants()

            self._snapshot()

        return releases


def walk_through(operations: list[tuple[str, ChatId, int]]) -> FairWalk:
    """Play one generated run and return the walk it produced.

    Args:
        operations: The generated run.

    Returns:
        The finished walk, with its snapshots and its model.
    """
    walk = FairWalk()

    walk.play(operations)

    return walk


@given(SLOT_OPERATIONS)
def test_the_slot_caps_are_never_exceeded(operations: list[tuple[str, ChatId, int]]) -> None:
    """Spec section 8's two caps, after every single step of a generated run."""
    walk = walk_through(operations)

    walk.drain()

    for one_snapshot in walk.snapshots:
        assert one_snapshot.global_held <= PROPERTY_GLOBAL_CAP

        for one_count in one_snapshot.held_by_chat:
            assert one_count <= PROPERTY_PER_CHAT_CAP


@given(SLOT_OPERATIONS)
def test_no_grant_is_lost_or_doubled(operations: list[tuple[str, ChatId, int]]) -> None:
    """The manager's own count of what a chat holds matches the grants it handed that chat.

    A release of a worker nobody holds is in the generated run, because the actor really does
    release a cancelled worker twice: once when its work is thrown away and once if its report
    arrives anyway. Neither release may take a slot the manager is still counting.
    """
    walk = walk_through(operations)

    walk.drain()

    for one_snapshot in walk.snapshots:
        assert one_snapshot.held_by_chat == one_snapshot.model_held_by_chat

    granted = walk.granted_request_ids

    assert len(granted) == len(set(granted)), "a request was granted two slots"


@given(SLOT_OPERATIONS)
def test_no_capacity_is_wasted_while_a_request_waits(
    operations: list[tuple[str, ChatId, int]],
) -> None:
    """A request waits only because a cap says so, never because nobody looked again.

    This is the safety half of the liveness claim: if a queued request could be granted and is
    not, no later release will ever notice either.
    """
    walk = walk_through(operations)

    walk.drain()

    for one_snapshot in walk.snapshots:
        if one_snapshot.waiting == 0:
            continue

        global_cap_is_reached = one_snapshot.global_held >= PROPERTY_GLOBAL_CAP

        assert global_cap_is_reached or one_snapshot.every_waiting_chat_is_full


@given(SLOT_OPERATIONS)
def test_every_waiting_request_is_granted_once_capacity_frees(
    operations: list[tuple[str, ChatId, int]],
) -> None:
    """Freeing capacity until nothing is held grants every request that was still waiting.

    What this establishes: no queued request is dropped or forgotten, and the drain terminates, so
    there is no state this manager can reach in which a request waits for ever while slots come
    back. What it does not establish: anything about a chat that keeps asking for ever, which is
    ``test_a_chat_that_keeps_asking_cannot_starve_one_that_asked_once``'s job, and nothing about
    how long a request waits.
    """
    walk = walk_through(operations)

    releases = walk.drain()

    assert releases < MAX_DRAIN_RELEASES

    assert walk.manager.waiting_count() == 0

    for one_chat_id in PROPERTY_CHATS:
        assert walk.outstanding[one_chat_id] == [], (
            f"{one_chat_id} has requests that were never granted a slot"
        )


REQUEST_ONE: RequestId = make_request_id("req-one")


def test_a_repeated_request_while_one_is_queued_grants_only_one_slot() -> None:
    """Asking twice for the same request must not take two slots.

    The actor can reach ``request`` twice for one request: a recovery re-queues what the log says
    was running, and a retry asks again. A second ticket spends a slot on a worker that never
    starts, which costs a queue cycle and a worker id for nothing.
    """
    manager, _clock = build_manager(per_chat=1, globally=1)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(99), QUICK, 0.0)

    occupying_grant = sink.grants()[0]

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    assert manager.waiting_count() == 1, "the repeat was queued a second time"

    manager.release(CHAT_A, occupying_grant.worker_id)

    grants = sink.grants()

    assert len(grants) == 2, "the repeat took a second slot"

    assert grants[1].request_id == REQUEST_ONE

    assert manager.waiting_count() == 0


async def test_a_repeated_request_while_one_waits_out_a_delay_arms_one_timer() -> None:
    """A delayed repeat is pending too, so it must not arm a second wait."""
    manager, clock = build_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 5.0)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 5.0)

    assert manager.pending_timer_count() == 1, "the repeat armed a second wait"

    await clock.advance(5.0)

    grants = sink.grants()

    assert len(grants) == 1


def test_a_request_is_honoured_again_once_its_slot_has_been_released() -> None:
    """The guard is keyed on pending, not on ever-requested, so a retry still works.

    This is the half that would break if the guard remembered every request it had ever seen: a
    retryable failure releases the slot and asks again under the same request id.
    """
    manager, _clock = build_manager(per_chat=1, globally=1)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    first_grant = sink.grants()[0]

    manager.release(CHAT_A, first_grant.worker_id)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    grants = sink.grants()

    assert len(grants) == 2, "a retry under the same request id was refused a slot"

    assert grants[0].worker_id != grants[1].worker_id


def test_a_running_request_may_still_ask_for_a_second_slot() -> None:
    """A granted request is not pending, which is what leaves room for a hedge.

    ``SlotGranted`` already carries a ``hedge`` flag and the scheduler part will grant a second
    slot for one request. A guard keyed on ever-requested would forbid that outright, so this test
    pins the looser rule deliberately rather than by accident.
    """
    manager, _clock = build_manager(per_chat=2, globally=2)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    grants = sink.grants()

    assert len(grants) == 2, "a running request could not be given a second slot"


def test_a_repeated_request_is_honoured_again_after_the_chat_is_detached() -> None:
    """Detaching drops a chat's queue, so nothing is left behind to suppress the next ask."""
    manager, _clock = build_manager(per_chat=1, globally=1)

    first_sink = RecordingSink()

    manager.attach(CHAT_A, first_sink)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 5.0)

    manager.detach(CHAT_A)

    second_sink = RecordingSink()

    manager.attach(CHAT_A, second_sink)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    assert len(second_sink.grants()) == 1, "the detached chat's entry blocked the new ask"


def test_a_repeated_fair_request_while_one_is_queued_grants_only_one_slot() -> None:
    """The manager the registry actually runs has the same guard."""
    manager, _clock = build_fair_manager(per_chat=1, globally=1)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(99), QUICK, 0.0)

    occupying_grant = sink.grants()[0]

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    assert manager.waiting_count_for(CHAT_A) == 1, "the repeat was queued a second time"

    manager.release(CHAT_A, occupying_grant.worker_id)

    grants = sink.grants()

    assert len(grants) == 2, "the repeat took a second slot"

    assert grants[1].request_id == REQUEST_ONE


def test_two_chats_asking_for_the_same_request_id_are_not_confused() -> None:
    """The guard is keyed on the pair, so one chat's request never suppresses another's."""
    manager, _clock = build_fair_manager(per_chat=1, globally=2)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    manager.request(CHAT_B, REQUEST_ONE, QUICK, 0.0)

    assert len(sink_a.grants()) == 1

    assert len(sink_b.grants()) == 1, "the other chat's identical id suppressed this one"


async def test_a_repeated_fair_request_while_one_waits_out_a_delay_arms_one_timer() -> None:
    """The delayed half of the guard, on the manager the registry runs.

    A retry's wait lives in the delay table rather than in a chat's queue, so the two halves of
    the pending check are separate code paths and each needs its own case on each manager.
    """
    manager, clock = build_fair_manager()

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 5.0)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 5.0)

    assert manager.pending_timer_count() == 1, "the repeat armed a second wait"

    await clock.advance(5.0)

    assert len(sink.grants()) == 1


async def test_fair_detaching_one_chat_leaves_another_chats_delay_armed() -> None:
    """One chat's teardown must not cancel the retries another chat is waiting out.

    The registry now runs ``PriorityScheduler``, so this manager is no longer driven through it and
    this path needs its own case rather than arriving for free from a multi-chat scenario.
    """
    manager, clock = build_fair_manager()

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, request_number(1), QUICK, 5.0)

    manager.request(CHAT_B, request_number(2), QUICK, 5.0)

    assert manager.pending_timer_count() == 2

    manager.detach(CHAT_A)

    assert manager.pending_timer_count() == 1, "chat B's delay was cancelled with chat A's"

    await clock.advance(5.0)

    assert len(sink_b.grants()) == 1


async def test_a_quick_run_past_the_threshold_is_offered_a_hedge() -> None:
    """The case hedging is for: a quick question still going long after its class allows."""
    manager, clock = build_manager(hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    first_grants = sink.grants()

    assert len(first_grants) == 1

    assert first_grants[0].hedge is False

    await clock.advance(10.0)

    every_grant = sink.grants()

    assert len(every_grant) == 2, "no hedge was offered"

    assert every_grant[1].hedge is True

    assert every_grant[1].request_id == first_grants[0].request_id

    assert every_grant[1].worker_id != first_grants[0].worker_id

    await manager.aclose()


async def test_a_deep_run_is_never_offered_a_hedge() -> None:
    """A deep run takes minutes by design, so a second one doubles the dearest thing here."""
    manager, clock = build_manager(hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), "deep", 0.0)

    await clock.advance(60.0)

    assert len(sink.grants()) == 1

    assert clock.pending_count() == 0, "a deep run armed a hedge timer it will never use"

    await manager.aclose()


async def test_a_released_run_is_not_offered_a_hedge() -> None:
    """Whatever it was running answered or failed, so a second worker would run for nobody."""
    manager, clock = build_manager(hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    granted = sink.grants()[0]

    manager.release(CHAT_A, granted.worker_id)

    await clock.advance(30.0)

    assert len(sink.grants()) == 1

    await manager.aclose()


async def test_another_chat_waiting_is_preferred_over_a_hedge() -> None:
    """A free slot goes to a question with no worker before a second worker for one that has one.

    Arranging this takes care, and the care is the point. For the hedge's **own** chat the
    per-chat cap always catches it first: a request only waits because its chat is full, so a
    chat with something queued is a chat with no room for a hedge anyway. The check earns its
    place for a **different** chat's queued request, which is what this builds: chat B is at its
    own cap with one waiting, while chat A and the process both still have room.

    A delayed request is not waiting, which is what the first version of this test got wrong: it
    queued the second request with a thirty-second delay and then asserted at ten, when the entry
    was still in the delay table and competing for nothing.
    """
    manager, clock = build_manager(per_chat=2, globally=4, hedge_after_s=10.0)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_B, request_number(2), QUICK, 0.0)

    manager.request(CHAT_B, request_number(3), QUICK, 0.0)

    manager.request(CHAT_B, request_number(4), QUICK, 0.0)

    assert manager.waiting_count() == 1, "chat B should have one request queued"

    assert manager.held_count(CHAT_A) == 1, "chat A should have room for a hedge"

    await clock.advance(10.0)

    hedges: list[SlotGranted] = []

    for one_grant in sink_a.grants():
        if one_grant.hedge:
            hedges.append(one_grant)

    assert hedges == [], "a hedge took a slot another chat's queued question was waiting for"

    await manager.aclose()


async def test_a_chat_at_its_cap_is_not_offered_a_hedge() -> None:
    """A hedge is an ordinary extra worker as far as the caps are concerned."""
    manager, clock = build_manager(per_chat=1, hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    await clock.advance(30.0)

    assert len(sink.grants()) == 1

    await manager.aclose()


async def test_a_full_process_is_not_offered_a_hedge() -> None:
    """The global cap holds for a hedge too."""
    manager, clock = build_manager(per_chat=4, globally=1, hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    await clock.advance(30.0)

    assert len(sink.grants()) == 1

    await manager.aclose()


async def test_a_steer_pushes_the_hedge_back() -> None:
    """A run that just took an amendment is not stuck, so its clock starts again.

    Without this, hedging a steered run threw the steer away: the hedge ran the amended spec,
    finished first, and the worker that took the steer was the one cancelled.
    """
    manager, clock = build_manager(hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    granted = sink.grants()[0]

    await clock.advance(9.0)

    manager.hedge_later(CHAT_A, (granted.worker_id,))

    await clock.advance(5.0)

    assert len(sink.grants()) == 1, "the hedge fired on the old clock"

    await clock.advance(6.0)

    assert len(sink.grants()) == 2, "the hedge never fired on the new clock"

    await manager.aclose()


async def test_pushing_back_a_hedge_for_a_worker_this_manager_never_held_does_nothing() -> None:
    """A steer can name a run that has already reported, and a gone slot has no timer."""
    manager, clock = build_manager(hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.hedge_later(CHAT_B, (worker_number(9),))

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.hedge_later(CHAT_A, (worker_number(9),))

    await clock.advance(10.0)

    assert len(sink.grants()) == 2

    await manager.aclose()


async def test_detaching_a_chat_cancels_its_hedge_timer() -> None:
    """A timer left behind fires at a chat with no sink and no slots."""
    manager, clock = build_manager(hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    assert clock.pending_count() == 1

    manager.detach(CHAT_A)

    assert clock.pending_count() == 0

    await manager.aclose()


async def test_pushing_back_a_hedge_a_deep_run_never_armed_does_nothing() -> None:
    """A deep slot is held but has no hedge timer, so there is nothing to move.

    This is the public path into the "no such timer" branch: a deep run can be steered like any
    other, and when it is, ``hedge_later`` finds the slot and no timer behind it.
    """
    manager, clock = build_manager(hedge_after_s=10.0)

    sink = RecordingSink()

    manager.attach(CHAT_A, sink)

    manager.request(CHAT_A, request_number(1), "deep", 0.0)

    granted = sink.grants()[0]

    manager.hedge_later(CHAT_A, (granted.worker_id,))

    assert clock.pending_count() == 0, "a deep run came away with a hedge timer"

    await clock.advance(30.0)

    assert len(sink.grants()) == 1

    await manager.aclose()


async def test_detaching_one_chat_leaves_another_chats_hedge_timer_alone() -> None:
    """The hedge sweep is by chat, so it has to pass over the keys that are not its own."""
    manager, clock = build_manager(hedge_after_s=10.0)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, request_number(1), QUICK, 0.0)

    manager.request(CHAT_B, request_number(2), QUICK, 0.0)

    assert clock.pending_count() == 2

    manager.detach(CHAT_A)

    assert clock.pending_count() == 1, "chat B lost its hedge timer to chat A's detach"

    await clock.advance(10.0)

    assert len(sink_a.grants()) == 1

    assert len(sink_b.grants()) == 2, "chat B's own hedge never arrived"

    await manager.aclose()
