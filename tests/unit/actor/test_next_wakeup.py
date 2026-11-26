from datetime import datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import Event
from chatagent.domain.fields import evolve
from chatagent.domain.ids import make_request_id
from chatagent.domain.policy import (
    WAKEUP_RESOLUTION,
    OutboxConfig,
    next_wakeup,
    plan,
    post_key_for,
)
from chatagent.domain.requests import RequestState
from tests.builders import (
    make_outbox_config,
    make_outgoing_post,
    make_post_intended,
    make_request_amended,
    make_request_spec,
)
from tests.unit.actor.scenarios import (
    ALICE,
    BOB,
    START,
    EventIds,
    ack_posted_at,
    answer_posted_at,
    chat_with_request_in,
    clarification_asked_at,
    intake_decided_at,
    message_at,
    request_created_at,
    result_ready_at,
    state_from,
    status_posted_at,
    worker_started_at,
)

ACK_WAIT_S = 3.0

STATUS_AFTER_S = 5.0

CONFIG = make_outbox_config(
    order_per_requester=False,
    ack_wait_s=ACK_WAIT_S,
    status_after_s=STATUS_AFTER_S,
    min_post_gap_ms=300,
    ack_emoji="\N{EYES}",
    cancel_ack_emoji="\N{OK HAND SIGN}",
    max_post_chars=4000,
)

ACK_DEADLINE = START + timedelta(seconds=ACK_WAIT_S)

ACK_WAKEUP = ACK_DEADLINE + WAKEUP_RESOLUTION


def chat_with_an_unsettled_earlier_message() -> ChatState:
    """Return a chat whose only request is held from acking by an undecided earlier message.

    ``msg-0`` arrives at ``START`` and nothing is ever decided about it. ``msg-1`` arrives one
    second later and becomes a request, whose ack therefore waits on ``msg-0``.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "random chatter", None),
        message_at(1, BOB, "how did NVDA do?", None),
        request_created_at(event_ids, "req-one", 1, BOB, "quick", frozenset(), None),
    ]

    state = state_from(events)

    return state


def chat_with_a_waiting_deep_request(cost_class: str = "deep") -> ChatState:
    """Return a chat with one queued request of the given cost class, already acked.

    Its origin message arrives at ``START``, so its status line is due at
    ``START + status_after_s``.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "how did NVDA do?", None),
        request_created_at(event_ids, "req-one", 0, ALICE, cost_class, frozenset(), None),
    ]

    for one_event in ack_posted_at(event_ids, "req-one", 0):
        events.append(one_event)

    events.append(intake_decided_at(event_ids, ("msg-0",), "new", "how did NVDA do?", cost_class))

    state = state_from(events)

    return state


def test_nothing_time_bound_gives_no_wakeup() -> None:
    """A chat whose every request is posted and whose every message is settled waits for nothing."""
    scenario = chat_with_request_in(RequestState.POSTED)

    when = next_wakeup(scenario.state, START, CONFIG)

    assert when is None


def test_an_empty_chat_gives_no_wakeup() -> None:
    """There is no deadline in a chat that has not happened yet."""
    state = state_from([])

    when = next_wakeup(state, START, CONFIG)

    assert when is None


def test_an_ack_blocking_message_wakes_one_resolution_past_its_deadline() -> None:
    """The ack rule releases on a strict comparison, so the deadline itself releases nothing.

    Waking at the deadline would be a tick that changed nothing and set the same timer again.
    """
    state = chat_with_an_unsettled_earlier_message()

    when = next_wakeup(state, START, CONFIG)

    assert when == ACK_WAKEUP

    assert plan(state, ACK_DEADLINE, CONFIG) == ()

    assert len(plan(state, ACK_WAKEUP, CONFIG)) == 1


def test_a_settled_message_blocks_nothing() -> None:
    """A message intake has decided about holds up no later request's ack."""
    state = chat_with_an_unsettled_earlier_message()

    settling = intake_decided_at(EventIds(), ("msg-0",), "chatter", "", "quick")

    settled_state = state.apply(settling)

    assert next_wakeup(settled_state, START, CONFIG) is None


def test_a_message_later_than_every_unacked_request_blocks_nothing() -> None:
    """An unsettled message holds up only the acks of requests that came after it."""
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "how did NVDA do?", None),
        request_created_at(event_ids, "req-one", 0, ALICE, "quick", frozenset(), None),
        message_at(1, BOB, "unrelated chatter", None),
    ]

    state = state_from(events)

    assert next_wakeup(state, START, CONFIG) is None


def test_an_already_acked_request_is_owed_nothing() -> None:
    """Once the ack is out there is no ack deadline left to wake for."""
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "random chatter", None),
        message_at(1, BOB, "how did NVDA do?", None),
        request_created_at(event_ids, "req-one", 1, BOB, "quick", frozenset(), None),
    ]

    for one_event in ack_posted_at(event_ids, "req-one", 1):
        events.append(one_event)

    state = state_from(events)

    assert next_wakeup(state, START, CONFIG) is None


def test_an_answered_request_is_owed_no_ack() -> None:
    """A request whose answer is already out is too late to acknowledge."""
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "random chatter", None),
        message_at(1, BOB, "how did NVDA do?", None),
        request_created_at(event_ids, "req-one", 1, BOB, "quick", frozenset(), None),
        worker_started_at(event_ids, "req-one", "wrk-one", 1, False),
        result_ready_at(event_ids, "req-one", "wrk-one", 1, 1),
    ]

    for one_event in answer_posted_at(event_ids, "req-one", 1, 1):
        events.append(one_event)

    state = state_from(events)

    assert next_wakeup(state, START, CONFIG) is None


def test_a_cancelled_request_is_owed_no_ack() -> None:
    """A finished request is owed nothing, so it makes no earlier message a deadline."""
    scenario = chat_with_request_in(RequestState.CANCELLED, acked=False)

    assert next_wakeup(scenario.state, START, CONFIG) is None


def test_a_deep_request_wakes_at_its_status_deadline_exactly() -> None:
    """The status rule releases on a non-strict comparison, so the deadline itself is actionable."""
    state = chat_with_a_waiting_deep_request()

    when = next_wakeup(state, START, CONFIG)

    expected = START + timedelta(seconds=STATUS_AFTER_S)

    assert when == expected

    assert len(plan(state, expected, CONFIG)) == 1


@pytest.mark.parametrize("cost_class", ["quick", "medium"])
def test_a_cheap_request_gets_no_status_deadline(cost_class: str) -> None:
    """Only a deep request is worth saying "On it" about, so only a deep one has the deadline."""
    state = chat_with_a_waiting_deep_request(cost_class)

    assert next_wakeup(state, START, CONFIG) is None


def test_a_request_whose_status_is_already_out_gets_no_status_deadline() -> None:
    """The deadline is a deadline for work, so work already done is no deadline at all."""
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "how did NVDA do?", None),
        request_created_at(event_ids, "req-one", 0, ALICE, "deep", frozenset(), None),
    ]

    for one_event in ack_posted_at(event_ids, "req-one", 0):
        events.append(one_event)

    for one_event in status_posted_at(event_ids, "req-one", 0, 1):
        events.append(one_event)

    events.append(intake_decided_at(event_ids, ("msg-0",), "new", "how did NVDA do?", "deep"))

    state = state_from(events)

    assert next_wakeup(state, START, CONFIG) is None


def test_a_ready_request_gets_no_status_deadline() -> None:
    """A status line promising to work on it would land after the answer it promised."""
    scenario = chat_with_request_in(RequestState.READY, cost_class="deep")

    settled = scenario.state.apply(
        intake_decided_at(EventIds(), ("msg-0", "msg-1"), "new", "how did NVDA do?", "deep")
    )

    assert next_wakeup(settled, START, CONFIG) is None


def test_an_open_clarification_wakes_when_it_expires() -> None:
    """A question running out changes what should happen, and no event will announce it."""
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "how did NVDA do?", None),
        clarification_asked_at(event_ids, ALICE, 0, 30.0),
    ]

    state = state_from(events)

    when = next_wakeup(state, START, CONFIG)

    assert when == START + timedelta(seconds=30.0)


def test_an_expired_clarification_is_never_returned_again() -> None:
    """A deadline already reached is never offered, however long the state has held it.

    The actor expires a question in the same step the wakeup fires, so in a running chat this
    state does not last; the filter is what makes a wakeup for it impossible rather than merely
    unlikely, and a fold that held one for an hour would still get None.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "how did NVDA do?", None),
        clarification_asked_at(event_ids, ALICE, 0, 30.0),
    ]

    state = state_from(events)

    expiry = START + timedelta(seconds=30.0)

    assert next_wakeup(state, expiry, CONFIG) is None

    assert next_wakeup(state, expiry + timedelta(hours=1), CONFIG) is None


def test_the_earliest_deadline_wins() -> None:
    """The actor sets one timer, so the answer is the first thing that comes due.

    The clarification is about ``msg-2`` rather than ``msg-0`` so that all three candidates are
    really outstanding: asking settles the messages it is about, and a question about ``msg-0``
    would release the ack this test wants held.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "random chatter", None),
        message_at(1, BOB, "how did NVDA do?", None),
        request_created_at(event_ids, "req-one", 1, BOB, "deep", frozenset(), None),
        message_at(2, ALICE, "that one", None),
        clarification_asked_at(event_ids, ALICE, 2, 60.0),
    ]

    state = state_from(events)

    when = next_wakeup(state, START, CONFIG)

    assert when == ACK_WAKEUP

    assert when is not None

    assert when < START + timedelta(seconds=STATUS_AFTER_S)


def test_a_deadline_at_or_before_now_is_never_returned() -> None:
    """Returning a time already past would be a timer that fires at once and changes nothing."""
    state = chat_with_an_unsettled_earlier_message()

    assert next_wakeup(state, ACK_WAKEUP, CONFIG) is None

    assert next_wakeup(state, ACK_WAKEUP + timedelta(days=1), CONFIG) is None

    just_before = ACK_WAKEUP - WAKEUP_RESOLUTION

    assert next_wakeup(state, just_before, CONFIG) == ACK_WAKEUP


STATES_WITH_A_DEADLINE = [
    chat_with_an_unsettled_earlier_message,
    chat_with_a_waiting_deep_request,
]

OFFSETS_IN_SECONDS = st.sampled_from(
    [-10.0, -1.0, 0.0, 1.0, ACK_WAIT_S, STATUS_AFTER_S, 10.0, 1000.0]
)


@given(offset_s=OFFSETS_IN_SECONDS, builder_index=st.integers(min_value=0, max_value=1))
def test_a_wakeup_is_always_strictly_in_the_future(offset_s: float, builder_index: int) -> None:
    """Whatever the state and whatever the time, a wakeup the actor can act on is still to come."""
    state = STATES_WITH_A_DEADLINE[builder_index]()

    now = START + timedelta(seconds=offset_s)

    when = next_wakeup(state, now, CONFIG)

    if when is not None:
        assert when > now


@given(offset_s=OFFSETS_IN_SECONDS, builder_index=st.integers(min_value=0, max_value=1))
def test_a_wakeup_is_an_instant_that_really_releases_something(
    offset_s: float, builder_index: int
) -> None:
    """The anti-spin rule, stated as the thing it protects: waking there is worth it.

    A wakeup at an instant the release policy plans nothing at is a tick that changes nothing and
    sets the same timer again, which is the treadmill this is here to rule out.
    """
    state = STATES_WITH_A_DEADLINE[builder_index]()

    now = START + timedelta(seconds=offset_s)

    when = next_wakeup(state, now, CONFIG)

    if when is None:
        return

    plans_at_the_wakeup = plan(state, when, CONFIG)

    assert len(plans_at_the_wakeup) > 0


def test_a_wakeup_never_names_the_instant_before_it_releases_anything() -> None:
    """Spelled out at the boundary, because the boundary is where a strict rule bites."""
    state = chat_with_an_unsettled_earlier_message()

    when = next_wakeup(state, START, CONFIG)

    assert when is not None

    one_tick_earlier = when - WAKEUP_RESOLUTION

    assert plan(state, one_tick_earlier, CONFIG) == ()

    assert len(plan(state, when, CONFIG)) > 0


def test_the_resolution_is_the_smallest_step_a_datetime_can_take() -> None:
    """A larger step would skip instants; a smaller one does not exist."""
    assert timedelta(microseconds=1) == WAKEUP_RESOLUTION

    assert START + WAKEUP_RESOLUTION > START

    halved = WAKEUP_RESOLUTION / 2

    assert START + halved == START


def test_the_wakeup_is_pure() -> None:
    """Two calls on one state agree, which is what lets the actor trust the timer it set."""
    state = chat_with_an_unsettled_earlier_message()

    first = next_wakeup(state, START, CONFIG)

    second = next_wakeup(state, START, CONFIG)

    assert first == second


def test_a_longer_ack_wait_moves_the_deadline_out() -> None:
    """The deadline is read from the config, not hard-coded."""
    state = chat_with_an_unsettled_earlier_message()

    patient = OutboxConfig(ack_wait_s=60.0)

    when = next_wakeup(state, START, patient)

    assert when == START + timedelta(seconds=60.0) + WAKEUP_RESOLUTION


def test_a_wakeup_is_timezone_aware() -> None:
    """Every timestamp in this system carries a zone, and a timer is one."""
    state = chat_with_an_unsettled_earlier_message()

    when = next_wakeup(state, START, CONFIG)

    assert isinstance(when, datetime)

    assert when.tzinfo is not None


def test_a_request_whose_answer_is_already_out_is_owed_no_ack_deadline() -> None:
    """The one skip in the ack rule that no fold can reach, so it is scripted instead.

    Every route to a decided full answer moves its request to POSTED, which the check above this
    one already catches. The skip is kept all the same, because it is the skip ``_ack_plans``
    makes, and a ``next_wakeup`` that disagreed with the release policy about what is owed would
    be a timer firing for work the policy declines to do. ``tests/unit/domain/test_policy.py``
    covers the same rule the same way, with a state built rather than folded.
    """
    folded = chat_with_an_unsettled_earlier_message()

    assert next_wakeup(folded, START, CONFIG) == ACK_WAKEUP

    answer_key = post_key_for("req-one", 1, "full")

    payload = make_outgoing_post(
        post_key=answer_key,
        chat_id=folded.chat_id,
        text="an answer that is already out",
        reply_to="msg-1",
    )

    intended = make_post_intended(
        event_id="scripted-1",
        chat_id=folded.chat_id,
        at=START,
        causation_id=None,
        post_key=answer_key,
        request_id="req-one",
        revision=1,
        part="full",
        payload=payload,
        chunk_index=0,
        chunk_count=1,
    )

    scripted = evolve(folded, pending_posts={answer_key: intended})

    assert scripted.requests[make_request_id("req-one")].state == RequestState.QUEUED

    assert next_wakeup(scripted, START, CONFIG) is None


def test_a_later_source_can_still_be_the_earliest_deadline() -> None:
    """The earliest wins whichever source it came from, not whichever was collected first.

    The clarification is about ``msg-2`` so that the ack wakeup is still outstanding: asking
    settles the messages it is about, and a question about ``msg-0`` would release the ack and
    leave one candidate, which no ordering rule could be read off.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "random chatter", None),
        message_at(1, BOB, "how did NVDA do?", None),
        request_created_at(event_ids, "req-one", 1, BOB, "quick", frozenset(), None),
        message_at(2, ALICE, "that one", None),
        clarification_asked_at(event_ids, ALICE, 2, 1.0),
    ]

    state = state_from(events)

    when = next_wakeup(state, START, CONFIG)

    assert when == START + timedelta(seconds=1.0)

    assert when is not None

    assert when < ACK_WAKEUP


def test_an_unsettled_message_blocks_the_acks_of_every_later_request() -> None:
    """The deadline is compared against the *latest* request owed an ack, not the earliest.

    ``req-early`` sits before the undecided ``msg-1`` and ``req-late`` after it, and both are still
    owed an ack. Reading the earliest instead would decide that ``msg-1`` blocks nothing and leave
    ``req-late``'s ack with no timer to release it.

    Both origins are settled, because originating a request does not settle its message: only
    intake deciding about it does, and leaving them unsettled would make them blockers too and
    hide the difference behind an earlier deadline.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "how did NVDA do?", None),
        message_at(1, BOB, "unrelated chatter", None),
        message_at(2, BOB, "and AMD?", None),
        request_created_at(event_ids, "req-early", 0, ALICE, "quick", frozenset(), None),
        request_created_at(event_ids, "req-late", 2, BOB, "quick", frozenset(), None),
        intake_decided_at(event_ids, ("msg-0",), "new", "how did NVDA do?", "quick"),
        intake_decided_at(event_ids, ("msg-2",), "new", "and AMD?", "quick"),
    ]

    state = state_from(events)

    assert state.settled_messages == frozenset(["msg-0", "msg-2"])

    assert state.request_order == (
        make_request_id("req-early"),
        make_request_id("req-late"),
    )

    when = next_wakeup(state, START, CONFIG)

    expected = START + timedelta(seconds=1.0) + timedelta(seconds=ACK_WAIT_S) + WAKEUP_RESOLUTION

    assert when == expected


def test_an_amended_request_needs_no_status_timer() -> None:
    """Its "Updated" line is owed the moment the amendment lands, so the policy releases it now.

    A timer for it would fire at an instant the line had already gone out at, which is a tick that
    can only change nothing.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, "how did NVDA do?", None),
        message_at(1, ALICE, "make it 5 years", None),
        request_created_at(event_ids, "req-one", 0, ALICE, "deep", frozenset(), None),
    ]

    for one_event in ack_posted_at(event_ids, "req-one", 0):
        events.append(one_event)

    events.append(
        intake_decided_at(event_ids, ("msg-0", "msg-1"), "new", "how did NVDA do?", "deep")
    )

    events.append(
        make_request_amended(
            event_id=event_ids.next_id(),
            chat_id=events[0].chat_id,
            at=START,
            causation_id=None,
            request_id="req-one",
            new_revision=2,
            new_spec=make_request_spec(
                question="over 5 years?", tickers=("NVDA",), as_of=START, cost_class="deep"
            ),
            amend_message_id="msg-1",
            mode="in_place",
        )
    )

    state = state_from(events)

    assert state.requests[make_request_id("req-one")].revision == 2

    assert len(plan(state, START, CONFIG)) == 1

    assert next_wakeup(state, START, CONFIG) is None
