"""``SimpleSlotManager``: the caps, the queue order, the delay, the idempotent release, hedging.

The queue is arrival-ordered and scanned for the first entry whose own chat has room, so the cases
here pin that scan against both caps rather than a rotation. The order grants come out in when
cost and waiting time decide it is ``PriorityScheduler``'s, and ``test_scheduler.py`` holds that.
"""

from datetime import UTC, datetime

import pytest

from chatagent.actor.chat_actor import SlotManager
from chatagent.actor.inputs import ActorInput, SlotGranted
from chatagent.actor.slots import (
    DEFAULT_HEDGE_AFTER_S,
    DEFAULT_MAX_WORKERS_GLOBAL,
    DEFAULT_MAX_WORKERS_PER_CHAT,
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


def test_two_chats_asking_for_the_same_request_id_are_not_confused() -> None:
    """The guard is keyed on the pair, so one chat's request never suppresses another's."""
    manager, _clock = build_manager(per_chat=1, globally=2)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    manager.attach(CHAT_A, sink_a)

    manager.attach(CHAT_B, sink_b)

    manager.request(CHAT_A, REQUEST_ONE, QUICK, 0.0)

    manager.request(CHAT_B, REQUEST_ONE, QUICK, 0.0)

    assert len(sink_a.grants()) == 1

    assert len(sink_b.grants()) == 1, "the other chat's identical id suppressed this one"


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
