"""The priority scheduler: cost order, aging, the tie-breaks, the caps, delay and cancel.

The point of this file is the order grants come out in. Part 4.4's manager took turns between chats,
which let a stream of new chats starve an established one; here a waiting request's rank improves
with its own wait, so the starvation is gone rather than accepted. The newcomer-stream test below
is that difference, pinned.
"""

from dataclasses import dataclass
from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.actor.chat_actor import SlotManager
from chatagent.actor.inputs import ActorInput, SlotGranted
from chatagent.actor.scheduler import (
    COST_RANKS,
    DEFAULT_AGING_SECONDS,
    PriorityScheduler,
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
from chatagent.domain.requests import CostClass

START = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)

CHAT_A: ChatId = make_chat_id("chat-a")

CHAT_B: ChatId = make_chat_id("chat-b")

CHAT_C: ChatId = make_chat_id("chat-c")

A_SEED = 7

QUICK: CostClass = "quick"

MEDIUM: CostClass = "medium"

DEEP: CostClass = "deep"


class RecordingSink:
    """Keeps every grant one chat's actor would have been handed."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.inputs: list[ActorInput] = []

    def __call__(self, actor_input: ActorInput) -> None:
        """Record one grant.

        Args:
            actor_input: What the scheduler handed over.
        """
        self.inputs.append(actor_input)

    def granted_request_ids(self) -> list[RequestId]:
        """Return the requests granted, in the order they were granted.

        Returns:
            One request id per grant.
        """
        collected: list[RequestId] = []

        for one_input in self.inputs:
            assert isinstance(one_input, SlotGranted)

            collected.append(one_input.request_id)

        return collected

    def grants(self) -> list[SlotGranted]:
        """Return the grants themselves.

        Returns:
            Every grant this sink received.
        """
        collected: list[SlotGranted] = []

        for one_input in self.inputs:
            assert isinstance(one_input, SlotGranted)

            collected.append(one_input)

        return collected


def request_named(name: str) -> RequestId:
    """Return a readable request id.

    Args:
        name: What to call it.

    Returns:
        The id.
    """
    built = make_request_id(name)

    return built


def build(
    per_chat: int = 4, globally: int = 16, aging_s: float = DEFAULT_AGING_SECONDS
) -> tuple[PriorityScheduler, FakeClock]:
    """Return a scheduler and the clock its waits are measured on.

    Args:
        per_chat: The per-chat cap.
        globally: The global cap.
        aging_s: How long a request waits to gain a rank.

    Returns:
        The scheduler and its clock.
    """
    clock = FakeClock(START)

    scheduler = PriorityScheduler(clock, SeededIdGen(A_SEED), per_chat, globally, aging_s)

    return scheduler, clock


def test_the_scheduler_is_a_slot_manager() -> None:
    """The protocol the actor depends on is the one this class implements."""
    scheduler, _clock = build()

    assert isinstance(scheduler, SlotManager)


def test_the_cost_ranks_are_the_order_the_spec_names() -> None:
    """Quick beats medium beats deep, which is the whole starting order."""
    assert COST_RANKS["quick"] < COST_RANKS["medium"]

    assert COST_RANKS["medium"] < COST_RANKS["deep"]


@pytest.mark.parametrize(
    ("cost_class", "waited_s", "expected"),
    [
        (QUICK, 0.0, 0),
        (MEDIUM, 0.0, 1),
        (DEEP, 0.0, 2),
        (DEEP, 19.0, 2),
        (DEEP, 20.0, 1),
        (DEEP, 40.0, 0),
        (DEEP, 60.0, -1),
        (QUICK, 20.0, -1),
    ],
)
def test_a_rank_improves_by_one_for_every_whole_aging_window_waited(
    cost_class: CostClass, waited_s: float, expected: int
) -> None:
    """Aging is a whole-window step, so a rank is stable between windows and never fractional."""
    scheduler, _clock = build(aging_s=20.0)

    ranked = scheduler.effective_rank(cost_class, waited_s)

    assert ranked == expected


async def test_quick_work_is_granted_before_deep_work_that_arrived_first() -> None:
    """Shortest job first: a cheap question overtakes an expensive one waiting on the same slot."""
    scheduler, clock = build(per_chat=4, globally=1)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("deep-one"), DEEP, 0.0)

    await clock.advance(1.0)

    scheduler.request(CHAT_A, request_named("quick-one"), QUICK, 0.0)

    held = sink.grants()[0]

    scheduler.release(CHAT_A, held.worker_id)

    granted = sink.granted_request_ids()

    assert granted[1] == request_named("quick-one"), "the deep request was granted first"


async def test_a_deep_request_overtakes_new_quick_work_once_it_has_aged() -> None:
    """Aging is what stops shortest-job-first starving the expensive question for ever."""
    scheduler, clock = build(per_chat=4, globally=1, aging_s=20.0)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("deep-one"), DEEP, 0.0)

    await clock.advance(41.0)

    scheduler.request(CHAT_A, request_named("quick-late"), QUICK, 0.0)

    held = sink.grants()[0]

    scheduler.release(CHAT_A, held.worker_id)

    granted = sink.granted_request_ids()

    assert granted[1] == request_named("deep-one"), "the aged deep request was passed over again"


async def test_an_established_chat_is_not_starved_by_a_stream_of_newcomers() -> None:
    """The bug part 4.4 left behind, now the thing that cannot happen.

    The old rule sorted a chat that had never been granted ahead of every chat that had, so an
    established chat waited for as long as new chats kept arriving. Aging replaces that: the
    established chat's own wait is what earns it the next slot, and the bound below is what the
    limit row it retires never had.
    """
    scheduler, clock = build(per_chat=4, globally=1)

    established = RecordingSink()

    scheduler.attach(CHAT_A, established)

    scheduler.request(CHAT_A, request_named("a-first"), QUICK, 0.0)

    first_grant = established.grants()[0]

    scheduler.request(CHAT_A, request_named("a-second"), QUICK, 0.0)

    newcomer_sinks: list[RecordingSink] = []

    index = 0

    while index < 10:
        newcomer_chat = make_chat_id(f"chat-new-{index}")

        newcomer_sink = RecordingSink()

        scheduler.attach(newcomer_chat, newcomer_sink)

        newcomer_sinks.append(newcomer_sink)

        await clock.advance(1.0)

        scheduler.request(newcomer_chat, request_named(f"new-{index}"), QUICK, 0.0)

        index = index + 1

    scheduler.release(CHAT_A, first_grant.worker_id)

    assert established.granted_request_ids() == [
        request_named("a-first"),
        request_named("a-second"),
    ], "the established chat was passed over for a newcomer"

    for one_sink in newcomer_sinks:
        assert one_sink.granted_request_ids() == [], "a newcomer took the freed slot"


async def test_the_chat_granted_least_recently_goes_first() -> None:
    """The second half of fairness: one chat's backlog must not shut another chat out.

    Aging alone does not do this. Requests of one cost class age at the same rate, so arrival order
    would decide everything and a chat with four questions queued would run all four before a chat
    with one got its turn. Measured on the four-and-one scenario, that is exactly what happened.
    """
    scheduler, _clock = build(per_chat=4, globally=1)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    scheduler.attach(CHAT_A, sink_a)

    scheduler.attach(CHAT_B, sink_b)

    scheduler.request(CHAT_A, request_named("a-one"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("a-two"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("a-three"), QUICK, 0.0)

    scheduler.request(CHAT_B, request_named("b-only"), QUICK, 0.0)

    first = sink_a.grants()[0]

    scheduler.release(CHAT_A, first.worker_id)

    assert sink_b.granted_request_ids() == [request_named("b-only")], (
        "chat A's backlog took the freed slot ahead of a chat that had run nothing"
    )


async def test_a_newcomer_joins_the_rotation_at_the_back() -> None:
    """The correction to part 4.4, and the reason its starvation is gone.

    4.4 treated a chat that had never been granted as the most deserving of all, so every new chat
    jumped the rotation. A chat's counter is set when it attaches instead, to whatever the grant
    sequence has reached, so arriving late earns no precedence.
    """
    scheduler, _clock = build(per_chat=4, globally=1)

    established = RecordingSink()

    scheduler.attach(CHAT_A, established)

    scheduler.request(CHAT_A, request_named("a-one"), QUICK, 0.0)

    first = established.grants()[0]

    scheduler.request(CHAT_A, request_named("a-two"), QUICK, 0.0)

    newcomer = RecordingSink()

    scheduler.attach(CHAT_B, newcomer)

    scheduler.request(CHAT_B, request_named("b-one"), QUICK, 0.0)

    scheduler.release(CHAT_A, first.worker_id)

    assert established.granted_request_ids() == [
        request_named("a-one"),
        request_named("a-two"),
    ], "the newcomer jumped the rotation, which is part 4.4's starvation"


async def test_two_requests_of_one_chat_at_one_instant_are_granted_in_arrival_order() -> None:
    """Within one chat and one instant, the earlier ask wins, which is the spec's ``seq``.

    This test used to assert the opposite, and passed: the key read a wall-clock arrival stamp,
    which always ties under a fake clock, so order fell through to lexicographic request id and
    "alpha" beat "zeta" however they were asked for. It was correct only because both shipped id
    generators happen to be time-sortable, and nothing said so. The key reads the monotonic ticket
    now, so the names are deliberately chosen to disagree with arrival.
    """
    scheduler, _clock = build(per_chat=4, globally=1)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    held = sink.grants()[0]

    scheduler.request(CHAT_A, request_named("zeta-asked-first"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("alpha-asked-second"), QUICK, 0.0)

    scheduler.release(CHAT_A, held.worker_id)

    assert sink.granted_request_ids()[1] == request_named("zeta-asked-first"), (
        "the request asked for second was granted first"
    )


async def test_nothing_is_granted_after_the_scheduler_is_closed() -> None:
    """A grant after shutdown is a worker nobody will ever close.

    The manager this replaces had this behaviour and a test for it, and neither was carried over.
    It is reachable rather than hypothetical: the registry keeps a failed actor's shutdown going
    and closes the next one, so an actor whose own `aclose` raised still has its sink registered
    when the scheduler closes.
    """
    scheduler, clock = build(per_chat=1, globally=1)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("running"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("queued"), QUICK, 0.0)

    assert len(sink.grants()) == 1

    await scheduler.aclose()

    assert scheduler.held_count(CHAT_A) == 0, "aclose kept the chat's held slots"

    assert scheduler.waiting_count() == 0, "aclose kept the queue"

    scheduler.request(CHAT_A, request_named("after-close"), QUICK, 0.0)

    await clock.advance(30.0)

    assert len(sink.grants()) == 1, "a grant was handed out after shutdown"


async def test_a_retry_backoff_is_not_counted_as_time_spent_waiting_for_a_slot() -> None:
    """A provider's wait is not queue time, so a rate-limited request must not preempt everything.

    A ``retry_after`` of two minutes is ordinary for a 429, and counting it as waiting would hand
    the request back aged six windows, outranking every quick question that really had been
    queued - for ever, since its rank only improves.
    """
    scheduler, clock = build(per_chat=4, globally=1, aging_s=20.0)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    held = sink.grants()[0]

    scheduler.request(CHAT_A, request_named("deep-retry"), DEEP, 60.0)

    await clock.advance(60.0)

    scheduler.request(CHAT_A, request_named("fresh-quick"), QUICK, 0.0)

    scheduler.release(CHAT_A, held.worker_id)

    assert sink.granted_request_ids()[1] == request_named("fresh-quick"), (
        "a retry's backoff aged it past quick work that really was waiting for a slot"
    )


async def test_no_grant_is_marked_as_a_hedge() -> None:
    """Every grant here is the first one, and the flag is the only thing saying so.

    This is not cosmetic. The actor drops an unhedged grant for a request that is already running
    and **starts a second worker** on a hedged one, so with the flag set every repeat ask would
    become a duplicate worker on a live request: two answers, double spend. Part 7.2 is what sets
    it deliberately.
    """
    scheduler, _clock = build()

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("one"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("two"), DEEP, 0.0)

    grants = sink.grants()

    assert len(grants) == 2

    for one_grant in grants:
        assert one_grant.hedge is False


async def test_a_detached_chat_is_never_granted_again() -> None:
    """Detach drops the sink, so a chat given up on cannot be handed a worker nobody closes."""
    scheduler, _clock = build(per_chat=4, globally=4)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.detach(CHAT_A)

    scheduler.request(CHAT_A, request_named("after-detach"), QUICK, 0.0)

    assert sink.grants() == [], "a detached chat was handed a grant"

    assert scheduler.held_count(CHAT_A) == 0


async def test_a_chat_that_comes_back_rejoins_the_rotation_at_the_back() -> None:
    """Detach has to drop the rotation counter too, or a returning chat is "fresh" again.

    A stale low counter puts the returning chat at the **front** of the rotation, which is exactly
    part 4.4's bug under another name, and the limit row says a returning chat counts as fresh.
    """
    scheduler, _clock = build(per_chat=4, globally=1)

    first_visit = RecordingSink()

    scheduler.attach(CHAT_A, first_visit)

    scheduler.request(CHAT_A, request_named("a-first"), QUICK, 0.0)

    held = first_visit.grants()[0]

    scheduler.detach(CHAT_A)

    other = RecordingSink()

    scheduler.attach(CHAT_B, other)

    scheduler.request(CHAT_B, request_named("b-holder"), QUICK, 0.0)

    b_held = other.grants()[0]

    scheduler.request(CHAT_B, request_named("b-queued"), QUICK, 0.0)

    second_visit = RecordingSink()

    scheduler.attach(CHAT_A, second_visit)

    scheduler.request(CHAT_A, request_named("a-returned"), QUICK, 0.0)

    scheduler.release(CHAT_A, held.worker_id)

    scheduler.release(CHAT_B, b_held.worker_id)

    assert other.granted_request_ids() == [
        request_named("b-holder"),
        request_named("b-queued"),
    ], "the returning chat jumped the rotation, which is part 4.4's bug"


async def test_the_configured_aging_window_is_the_one_that_is_used() -> None:
    """Every other test passes the default, so the constructor argument was never exercised."""
    scheduler, _clock = build(aging_s=5.0)

    assert scheduler.effective_rank(DEEP, 5.0) == 1

    assert scheduler.effective_rank(DEEP, 10.0) == 0

    wider, _wider_clock = build(aging_s=100.0)

    assert wider.effective_rank(DEEP, 99.0) == 2


async def test_a_sinkless_entry_does_not_block_the_queue_behind_it() -> None:
    """Dropping an unattached chat's entry must keep the pump draining what is behind it."""
    scheduler, _clock = build(per_chat=4, globally=1)

    attached = RecordingSink()

    scheduler.attach(CHAT_A, attached)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    held = attached.grants()[0]

    scheduler.request(CHAT_B, request_named("orphan"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("behind-it"), QUICK, 0.0)

    scheduler.release(CHAT_A, held.worker_id)

    assert attached.granted_request_ids() == [
        request_named("holder"),
        request_named("behind-it"),
    ], "the unattached chat's entry ended the pump and stranded the request behind it"


async def test_a_repeat_while_one_is_queued_takes_no_second_slot() -> None:
    """A recovery can ask twice for one request, and a second ticket spends a slot for nothing."""
    scheduler, _clock = build(per_chat=1, globally=1)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("waiting"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("waiting"), QUICK, 0.0)

    assert scheduler.waiting_count() == 1, "the repeat was queued a second time"


async def test_a_repeat_while_one_waits_out_a_delay_arms_one_timer() -> None:
    """A delayed repeat is pending too, so it must not arm a second wait."""
    scheduler, clock = build()

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("retrying"), QUICK, 5.0)

    scheduler.request(CHAT_A, request_named("retrying"), QUICK, 5.0)

    assert scheduler.pending_timer_count() == 1

    await clock.advance(5.0)

    assert len(sink.grants()) == 1


async def test_a_delayed_request_joins_the_queue_when_its_wait_is_over() -> None:
    """A retry's wait is a timer on the injected clock, so nothing is granted early."""
    scheduler, clock = build()

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("retrying"), QUICK, 5.0)

    assert sink.grants() == []

    await clock.advance(4.0)

    assert sink.grants() == []

    await clock.advance(1.0)

    assert len(sink.grants()) == 1


async def test_cancelling_a_queued_request_drops_it() -> None:
    """A request cancelled before it starts must leave the queue, not be granted later."""
    scheduler, _clock = build(per_chat=1, globally=1)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    held = sink.grants()[0]

    scheduler.request(CHAT_A, request_named("doomed"), QUICK, 0.0)

    dropped = scheduler.cancel(CHAT_A, request_named("doomed"))

    assert dropped is True

    assert scheduler.waiting_count() == 0

    scheduler.release(CHAT_A, held.worker_id)

    assert sink.granted_request_ids() == [request_named("holder")]


async def test_cancelling_a_delayed_request_cancels_its_timer() -> None:
    """A cancelled retry must not wake up and ask for a slot after the request has gone."""
    scheduler, clock = build()

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("doomed"), QUICK, 5.0)

    dropped = scheduler.cancel(CHAT_A, request_named("doomed"))

    assert dropped is True

    assert scheduler.pending_timer_count() == 0

    await clock.advance(10.0)

    assert sink.grants() == []


async def test_cancelling_a_request_that_holds_a_slot_drops_nothing() -> None:
    """A held slot is released by worker id, because only the actor knows which worker spent it."""
    scheduler, _clock = build()

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("running"), QUICK, 0.0)

    dropped = scheduler.cancel(CHAT_A, request_named("running"))

    assert dropped is False

    assert scheduler.held_count(CHAT_A) == 1


async def test_neither_cap_is_ever_exceeded() -> None:
    """Both of spec section 8's caps hold however many requests arrive at once."""
    scheduler, _clock = build(per_chat=2, globally=3)

    sinks: dict[ChatId, RecordingSink] = {}

    for one_chat in [CHAT_A, CHAT_B, CHAT_C]:
        one_sink = RecordingSink()

        sinks[one_chat] = one_sink

        scheduler.attach(one_chat, one_sink)

    index = 0

    while index < 4:
        for one_chat in [CHAT_A, CHAT_B, CHAT_C]:
            scheduler.request(one_chat, request_named(f"{one_chat}-{index}"), QUICK, 0.0)

        index = index + 1

    total_held = 0

    for one_chat in [CHAT_A, CHAT_B, CHAT_C]:
        held = scheduler.held_count(one_chat)

        assert held <= 2, "the per-chat cap was exceeded"

        total_held = total_held + held

    assert total_held == 3, "the global cap was not filled, or was exceeded"


async def test_releasing_a_slot_this_scheduler_never_held_does_nothing() -> None:
    """The actor may release one worker twice, so a release has to be idempotent."""
    scheduler, _clock = build()

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("running"), QUICK, 0.0)

    held = sink.grants()[0]

    scheduler.release(CHAT_A, held.worker_id)

    scheduler.release(CHAT_A, held.worker_id)

    assert scheduler.held_count(CHAT_A) == 0


async def test_detaching_a_chat_frees_its_slots_its_queue_and_its_waits() -> None:
    """A chat given up on leaves nothing behind that a later grant could reach."""
    scheduler, clock = build(per_chat=4, globally=16)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("running"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("retrying"), QUICK, 5.0)

    scheduler.detach(CHAT_A)

    assert scheduler.held_count(CHAT_A) == 0

    assert scheduler.waiting_count_for(CHAT_A) == 0

    assert scheduler.pending_timer_count() == 0

    await clock.advance(10.0)

    assert len(sink.grants()) == 1, "a detached chat was handed a grant"


async def test_a_grant_for_a_chat_with_no_sink_is_dropped_and_the_slot_is_not_taken() -> None:
    """A chat that asked and then detached must not have a slot spent on nobody."""
    scheduler, _clock = build()

    scheduler.request(CHAT_A, request_named("orphan"), QUICK, 0.0)

    assert scheduler.held_count(CHAT_A) == 0

    assert scheduler.waiting_count() == 0


async def test_aclose_cancels_a_delay_that_has_not_fired() -> None:
    """A process coming down must not leave a timer that wakes into a closed scheduler."""
    scheduler, clock = build()

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("retrying"), QUICK, 5.0)

    await scheduler.aclose()

    assert scheduler.pending_timer_count() == 0

    await clock.advance(10.0)

    assert sink.grants() == []


@pytest.mark.parametrize(
    ("per_chat", "globally", "aging_s"),
    [(0, 16, 20.0), (4, 0, 20.0), (4, 16, 0.0), (-1, 16, 20.0)],
)
def test_a_cap_or_an_aging_window_that_is_not_positive_is_refused(
    per_chat: int, globally: int, aging_s: float
) -> None:
    """A zero cap would grant nothing for ever and a zero window would divide by zero."""
    clock = FakeClock(START)

    with pytest.raises(ValueError, match="must be positive"):
        PriorityScheduler(clock, SeededIdGen(A_SEED), per_chat, globally, aging_s)


async def test_a_negative_delay_is_refused() -> None:
    """A delay the clock cannot sleep is a caller mistake, not something to round to zero."""
    scheduler, _clock = build()

    with pytest.raises(ValueError, match="must not be negative"):
        scheduler.request(CHAT_A, request_named("bad"), QUICK, -1.0)


async def test_cancelling_one_request_leaves_the_others_queued() -> None:
    """A cancel is one request's, so the queue behind it has to survive."""
    scheduler, _clock = build(per_chat=4, globally=1)

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("doomed"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("survivor"), QUICK, 0.0)

    scheduler.cancel(CHAT_A, request_named("doomed"))

    assert scheduler.waiting_count() == 1

    held = sink.grants()[0]

    scheduler.release(CHAT_A, held.worker_id)

    assert sink.granted_request_ids()[1] == request_named("survivor")


async def test_a_cancel_is_scoped_to_one_chat_and_one_request() -> None:
    """Two chats may use the same request id, and one chat's cancel must not reach the other's."""
    scheduler, clock = build(per_chat=4, globally=1)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    scheduler.attach(CHAT_A, sink_a)

    scheduler.attach(CHAT_B, sink_b)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("shared-name"), QUICK, 5.0)

    scheduler.request(CHAT_B, request_named("shared-name"), QUICK, 5.0)

    scheduler.request(CHAT_B, request_named("other-name"), QUICK, 5.0)

    dropped = scheduler.cancel(CHAT_A, request_named("shared-name"))

    assert dropped is True

    assert scheduler.pending_timer_count() == 2, "another chat's timers were cancelled too"

    held = sink_a.grants()[0]

    scheduler.release(CHAT_A, held.worker_id)

    await clock.advance(5.0)

    assert sink_b.granted_request_ids() == [request_named("shared-name")]


async def test_releasing_for_a_chat_that_holds_nothing_does_nothing() -> None:
    """A release naming a chat this scheduler has never granted must not raise."""
    scheduler, _clock = build()

    scheduler.release(CHAT_C, make_worker_id("wrk-ghost"))

    assert scheduler.held_count(CHAT_C) == 0


async def test_detaching_one_chat_leaves_another_chats_queue_alone() -> None:
    """Giving up on one chat must not drop the work of every other chat waiting beside it."""
    scheduler, clock = build(per_chat=4, globally=1)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    scheduler.attach(CHAT_A, sink_a)

    scheduler.attach(CHAT_B, sink_b)

    scheduler.request(CHAT_A, request_named("holder"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("a-waiting"), QUICK, 0.0)

    scheduler.request(CHAT_B, request_named("b-waiting"), QUICK, 0.0)

    scheduler.request(CHAT_B, request_named("b-delayed"), QUICK, 5.0)

    scheduler.detach(CHAT_A)

    assert scheduler.waiting_count_for(CHAT_B) == 0, "chat B's queued request was not granted"

    assert scheduler.pending_timer_count() == 1, "chat B's delay was cancelled with chat A's"

    await clock.advance(5.0)

    assert sink_b.granted_request_ids() == [request_named("b-waiting")]


async def test_a_chat_at_its_cap_is_skipped_so_another_chat_is_granted() -> None:
    """The per-chat cap must not block the global queue: the next chat's work still starts."""
    scheduler, _clock = build(per_chat=1, globally=4)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    scheduler.attach(CHAT_A, sink_a)

    scheduler.attach(CHAT_B, sink_b)

    scheduler.request(CHAT_A, request_named("a-running"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("a-blocked"), QUICK, 0.0)

    scheduler.request(CHAT_B, request_named("b-ready"), QUICK, 0.0)

    assert sink_a.granted_request_ids() == [request_named("a-running")]

    assert sink_b.granted_request_ids() == [request_named("b-ready")], (
        "chat A at its cap blocked chat B behind it"
    )

    assert scheduler.waiting_count_for(CHAT_A) == 1


async def test_cancelling_one_delayed_request_leaves_the_chats_other_delays_armed() -> None:
    """One chat can have two retries waiting, and a cancel names only one of them."""
    scheduler, clock = build()

    sink = RecordingSink()

    scheduler.attach(CHAT_A, sink)

    scheduler.request(CHAT_A, request_named("doomed"), QUICK, 5.0)

    scheduler.request(CHAT_A, request_named("survivor"), QUICK, 5.0)

    dropped = scheduler.cancel(CHAT_A, request_named("doomed"))

    assert dropped is True

    assert scheduler.pending_timer_count() == 1, "the chat's other retry was cancelled too"

    await clock.advance(5.0)

    assert sink.granted_request_ids() == [request_named("survivor")]


async def test_detaching_a_chat_keeps_a_later_chats_queued_request() -> None:
    """The queue is one list across chats, so dropping one chat's entries must not shift another's.

    The detached chat's entry is deliberately **first** in the queue here: the loop that drops it
    has to carry on to the entry behind it, and a test where the match is last would not show that.
    """
    scheduler, _clock = build(per_chat=4, globally=1)

    sink_a = RecordingSink()

    sink_b = RecordingSink()

    scheduler.attach(CHAT_A, sink_a)

    scheduler.attach(CHAT_B, sink_b)

    scheduler.request(CHAT_B, request_named("holder"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("a-first-in-queue"), QUICK, 0.0)

    scheduler.request(CHAT_B, request_named("b-behind-it"), QUICK, 0.0)

    assert scheduler.waiting_count() == 2

    scheduler.detach(CHAT_A)

    assert scheduler.waiting_count_for(CHAT_B) == 1, "chat B's queued request was dropped with A's"

    assert scheduler.waiting_count_for(CHAT_A) == 0


async def test_freeing_several_slots_at_once_grants_several_waiting_requests() -> None:
    """The pump keeps granting until a cap stops it, which only a multi-slot free can show.

    One release frees one slot and one grant fills it, so a pump that granted exactly once would
    pass every test that releases one worker at a time - including the generated property runs,
    where it was measured passing. Detaching a chat gives back everything that chat held at once,
    and that is the case that tells a loop from a single shot.
    """
    scheduler, _clock = build(per_chat=2, globally=2)

    busy = RecordingSink()

    waiting = RecordingSink()

    scheduler.attach(CHAT_A, busy)

    scheduler.attach(CHAT_B, waiting)

    scheduler.request(CHAT_A, request_named("a-one"), QUICK, 0.0)

    scheduler.request(CHAT_A, request_named("a-two"), QUICK, 0.0)

    assert scheduler.held_count(CHAT_A) == 2, "the global cap was not filled by one chat"

    scheduler.request(CHAT_B, request_named("b-one"), QUICK, 0.0)

    scheduler.request(CHAT_B, request_named("b-two"), QUICK, 0.0)

    assert scheduler.waiting_count_for(CHAT_B) == 2

    scheduler.detach(CHAT_A)

    assert len(waiting.grants()) == 2, "freeing two slots at once granted only one waiting request"

    assert scheduler.waiting_count_for(CHAT_B) == 0


PROPERTY_PER_CHAT_CAP = 2

PROPERTY_GLOBAL_CAP = 3

PROPERTY_CHATS = [CHAT_A, CHAT_B, CHAT_C]

PROPERTY_REQUEST_NAMES = ["r0", "r1", "r2", "r3"]
"""A deliberately small pool, so a repeat for one pair really is drawn.

Part 4.4's harness minted a fresh id for every ask, which left its "a request was granted two
slots" assertion unable to fail: a duplicate was never generated. Four names across three chats
means repeats are common, so the assertion below has something to catch.
"""

REQUEST_OP = "request"

RELEASE_OP = "release"

BOGUS_RELEASE_OP = "bogus-release"

DETACH_OP = "detach"

OPERATION_KINDS = [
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
]
"""What one generated step does, weighted so that queues build up before they are drained.

An unweighted draw spends a quarter of its steps detaching, which empties the scheduler before
either cap can bind, so the caps would never be tested and nothing would ever queue.
"""

MAX_DRAIN_RELEASES = 200

NEVER_HELD_WORKER: WorkerId = make_worker_id("wrk-never-held")

SCHEDULER_OPERATIONS = st.lists(
    st.tuples(
        st.sampled_from(OPERATION_KINDS),
        st.sampled_from(PROPERTY_CHATS),
        st.sampled_from(PROPERTY_REQUEST_NAMES),
        st.sampled_from([QUICK, MEDIUM, DEEP]),
    ),
    min_size=1,
    max_size=24,
)


@dataclass(frozen=True)
class Snapshot:
    """What the scheduler and the test's own model both said, at one step of a walk."""

    global_held: int

    held_by_chat: tuple[int, ...]

    model_held_by_chat: tuple[int, ...]

    waiting_by_chat: tuple[int, ...]


class SchedulerWalk:
    """Plays a generated run of slot traffic and keeps a model of what it should have seen."""

    def __init__(self) -> None:
        """Attach three chats under caps small enough that both bind often."""
        self.scheduler, self.clock = build(
            per_chat=PROPERTY_PER_CHAT_CAP, globally=PROPERTY_GLOBAL_CAP
        )

        self.sinks: dict[ChatId, RecordingSink] = {}

        self.consumed: dict[ChatId, int] = {}

        self.held_workers: dict[ChatId, list[WorkerId]] = {}

        self.not_yet_granted: dict[ChatId, list[RequestId]] = {}

        self.gone: list[ChatId] = []

        self.snapshots: list[Snapshot] = []

        for one_chat in PROPERTY_CHATS:
            one_sink = RecordingSink()

            self.sinks[one_chat] = one_sink

            self.consumed[one_chat] = 0

            self.held_workers[one_chat] = []

            self.not_yet_granted[one_chat] = []

            self.scheduler.attach(one_chat, one_sink)

    def play(self, operations: list[tuple[str, ChatId, str, CostClass]]) -> None:
        """Run one generated sequence, snapshotting the caps after every step.

        Args:
            operations: The drawn run.
        """
        for one_operation in operations:
            kind = one_operation[0]

            chat_id = one_operation[1]

            request_name = one_operation[2]

            cost_class = one_operation[3]

            if kind == REQUEST_OP:
                self._ask(chat_id, request_name, cost_class)

            elif kind == RELEASE_OP:
                self._release_one_of(chat_id)

            elif kind == BOGUS_RELEASE_OP:
                self.scheduler.release(chat_id, NEVER_HELD_WORKER)

            else:
                self._close(chat_id)

            self._take_the_new_grants()

            self.snapshots.append(self._snapshot())

    def drain(self) -> int:
        """Free one slot at a time until nothing is queued, and say how long that took.

        Returns:
            How many releases it took to empty the queues.

        Raises:
            AssertionError: If something is waiting while nothing at all is held, which is a
                scheduler that will never grant again however long a caller waits.
        """
        releases = 0

        while releases < MAX_DRAIN_RELEASES:
            if self.scheduler.waiting_count() == 0:
                return releases

            released_one = False

            for one_chat in PROPERTY_CHATS:
                if len(self.held_workers[one_chat]) == 0:
                    continue

                self._release_one_of(one_chat)

                released_one = True

                break

            assert released_one, (
                f"{self.scheduler.waiting_count()} requests are queued and nothing is held, so no "
                f"release can ever come: the scheduler is stuck"
            )

            releases = releases + 1

            self._take_the_new_grants()

            self.snapshots.append(self._snapshot())

        return releases

    def _ask(self, chat_id: ChatId, request_name: str, cost_class: CostClass) -> None:
        """Ask for one slot, unless that chat's actor has already closed.

        A pair already waiting is not recorded twice, because the scheduler ignores the repeat and
        a second model entry would then be a request no grant could ever clear.

        Args:
            chat_id: The chat asking.
            request_name: Which of the small pool of names it asks under.
            cost_class: How expensive its question is.
        """
        if chat_id in self.gone:
            return

        request_id = request_named(request_name)

        already_waiting = request_id in self.not_yet_granted[chat_id]

        if not already_waiting:
            self.not_yet_granted[chat_id].append(request_id)

        self.scheduler.request(chat_id, request_id, cost_class, 0.0)

    def _release_one_of(self, chat_id: ChatId) -> None:
        """Release the oldest slot this chat still holds, if it holds one.

        Args:
            chat_id: The chat to release for.
        """
        workers = self.held_workers[chat_id]

        if len(workers) == 0:
            return

        worker_id = workers.pop(0)

        self.scheduler.release(chat_id, worker_id)

    def _close(self, chat_id: ChatId) -> None:
        """Close one chat's actor, which takes its slots and its queue with it.

        Args:
            chat_id: The chat closing.
        """
        self.scheduler.detach(chat_id)

        if chat_id not in self.gone:
            self.gone.append(chat_id)

        self.held_workers[chat_id] = []

        self.not_yet_granted[chat_id] = []

    def _take_the_new_grants(self) -> None:
        """Read every grant the scheduler has handed out since this was last called."""
        for one_chat in PROPERTY_CHATS:
            grants = self.sinks[one_chat].grants()

            already_read = self.consumed[one_chat]

            index = already_read

            while index < len(grants):
                one_grant = grants[index]

                self.held_workers[one_chat].append(one_grant.worker_id)

                if one_grant.request_id in self.not_yet_granted[one_chat]:
                    self.not_yet_granted[one_chat].remove(one_grant.request_id)

                index = index + 1

            self.consumed[one_chat] = len(grants)

    def _snapshot(self) -> Snapshot:
        """Return what the scheduler and the model both say at this step.

        The queue lengths are taken here rather than read at assertion time, because a property
        that compares a historical cap against the final queue is comparing two different moments.

        Returns:
            The totals the caps are checked against, and what was still waiting.
        """
        held: list[int] = []

        model_held: list[int] = []

        waiting: list[int] = []

        total = 0

        for one_chat in PROPERTY_CHATS:
            counted = self.scheduler.held_count(one_chat)

            held.append(counted)

            model_held.append(len(self.held_workers[one_chat]))

            waiting.append(self.scheduler.waiting_count_for(one_chat))

            total = total + counted

        snapshot = Snapshot(
            global_held=total,
            held_by_chat=tuple(held),
            model_held_by_chat=tuple(model_held),
            waiting_by_chat=tuple(waiting),
        )

        return snapshot

    def grant_order(self) -> list[tuple[ChatId, RequestId]]:
        """Return every grant in the order it was handed out.

        Returns:
            One (chat, request) pair per grant, across every chat.
        """
        collected: list[tuple[ChatId, RequestId]] = []

        for one_chat in PROPERTY_CHATS:
            for one_request_id in self.sinks[one_chat].granted_request_ids():
                collected.append((one_chat, one_request_id))

        return collected


def walk_through(operations: list[tuple[str, ChatId, str, CostClass]]) -> SchedulerWalk:
    """Play one generated run, drain it, and return the walk that produced the snapshots.

    Args:
        operations: The drawn run.

    Returns:
        The finished walk, with its snapshots and its model.
    """
    walk = SchedulerWalk()

    walk.play(operations)

    walk.drain()

    return walk


@given(SCHEDULER_OPERATIONS)
def test_neither_cap_is_exceeded_at_any_step_of_a_generated_run(
    operations: list[tuple[str, ChatId, str, CostClass]],
) -> None:
    """Spec section 8's two caps, after every single step rather than at the end.

    The drain's releases are steps too, and they are the ones a pump that granted twice for one
    freed slot would show up in, so the caps are checked across those as well.
    """
    walk = walk_through(operations)

    for one_snapshot in walk.snapshots:
        assert one_snapshot.global_held <= PROPERTY_GLOBAL_CAP, "the global cap was exceeded"

        for one_count in one_snapshot.held_by_chat:
            assert one_count <= PROPERTY_PER_CHAT_CAP, "a per-chat cap was exceeded"


@given(SCHEDULER_OPERATIONS)
def test_no_capacity_is_wasted_while_a_request_waits(
    operations: list[tuple[str, ChatId, str, CostClass]],
) -> None:
    """A queued request and a free slot it could use must never coexist.

    This is the invariant that would catch a pump that stopped early, a rank comparison that never
    chose anything, or a release that forgot to look again. A weaker property — "one request never
    holds two slots" — is **false on purpose**: a granted request is no longer pending, so asking
    again legitimately takes a second slot, which is the room part 7.2's hedge needs. Asserting it
    would read as correctness and would forbid a feature the spec asks for.
    """
    walk = walk_through(operations)

    for one_snapshot in walk.snapshots:
        global_has_room = one_snapshot.global_held < PROPERTY_GLOBAL_CAP

        if not global_has_room:
            continue

        index = 0

        while index < len(PROPERTY_CHATS):
            chat_has_room = one_snapshot.held_by_chat[index] < PROPERTY_PER_CHAT_CAP

            if chat_has_room:
                assert one_snapshot.waiting_by_chat[index] == 0, (
                    f"{PROPERTY_CHATS[index]} had a request queued with a slot free for it"
                )

            index = index + 1


@given(SCHEDULER_OPERATIONS)
def test_no_grant_is_lost_or_doubled(
    operations: list[tuple[str, ChatId, str, CostClass]],
) -> None:
    """The scheduler's own count of what a chat holds matches the grants it handed that chat.

    A release of a worker nobody holds is in the generated run, because the actor really does
    release a cancelled worker twice: once when its work is thrown away and once if its report
    arrives anyway. Neither release may take a slot the scheduler is still counting, and a detach
    must hand back every slot its chat held rather than leave the global cap short.

    Part 4.4's version of this property also asserted that no request was ever granted two slots.
    That half is deliberately not carried over: a granted request is no longer pending, so a
    second ask legitimately takes a second slot, which is the room part 7.2's hedge needs.
    """
    walk = walk_through(operations)

    for one_snapshot in walk.snapshots:
        assert one_snapshot.held_by_chat == one_snapshot.model_held_by_chat


@given(SCHEDULER_OPERATIONS)
def test_every_waiting_request_is_granted_once_capacity_frees(
    operations: list[tuple[str, ChatId, str, CostClass]],
) -> None:
    """Freeing capacity until nothing is held grants every request that was still waiting.

    What this establishes: no queued request is dropped or forgotten, and the drain terminates, so
    there is no state this scheduler can reach in which a request waits for ever while slots come
    back. What it does not establish: anything about a chat that keeps asking for ever, which is
    ``test_an_established_chat_is_not_starved_by_a_stream_of_newcomers``'s job, and nothing about
    how long a request waits.
    """
    walk = SchedulerWalk()

    walk.play(operations)

    releases = walk.drain()

    assert releases < MAX_DRAIN_RELEASES

    assert walk.scheduler.waiting_count() == 0

    for one_chat in PROPERTY_CHATS:
        assert walk.not_yet_granted[one_chat] == [], (
            f"{one_chat} has requests that were never granted a slot"
        )


@given(SCHEDULER_OPERATIONS)
def test_the_grant_order_is_the_same_every_time_a_run_is_replayed(
    operations: list[tuple[str, ChatId, str, CostClass]],
) -> None:
    """A simulation can only reproduce a seed if the scheduler is a function of its inputs.

    Aging is **not** exercised here: moving the clock needs an await and every property in this
    suite is synchronous. What this pins is that nothing else — dict order, id generation, the
    rotation counter — leaks nondeterminism in. Aging has the rank table and two scenarios instead.
    """
    first = walk_through(operations)

    second = walk_through(operations)

    assert first.grant_order() == second.grant_order()
