from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.actor.decide import (
    DEFAULT_MAX_ATTEMPTS,
    RETRYABLE_FAILURE_REASONS,
    ActorConfig,
    Step,
    decide,
)
from chatagent.actor.effects import (
    CancelWorkers,
    Debounce,
    Deliver,
    Effect,
    RequestSlot,
    RunIntakeModel,
    StartWorker,
    WakeAt,
)
from chatagent.actor.inputs import (
    ActorInput,
    BurstClosed,
    DeliveryFinished,
    Incoming,
    IntakeResolved,
    SlotGranted,
    Tick,
    WorkerErrored,
    WorkerReported,
)
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.domain.chat_state import ChatState
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import (
    AmendRejected,
    BurstCollected,
    FailureReason,
    IntakeDecided,
    PostConfirmed,
    PostIntended,
    RequestAmended,
    RequestCancelled,
    RequestCreated,
    ResultDiscarded,
    WorkerFailed,
    WorkerStarted,
)
from chatagent.domain.ids import (
    PostKey,
    RequestId,
    make_message_id,
    make_model_call_id,
    make_request_id,
    make_revision,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.policy import WAKEUP_RESOLUTION, OutboxConfig
from chatagent.domain.requests import RequestState
from chatagent.intake.rules import IntakeConfig
from chatagent.outbox.outbox import DeliveryOutcome, PermanentFailure, RetryAfter
from chatagent.workers.tools import ToolCallRecord
from tests.builders import (
    make_inbound_message,
    make_intake_decision,
    make_post_confirmed,
    make_tool_call_record,
)
from tests.conftest import slow_property
from tests.unit.actor.input_strategies import (
    NOW_OFFSETS_IN_SECONDS,
    draw_state_and_input,
)
from tests.unit.actor.scenarios import (
    ALICE,
    BOB,
    CHAT_ID,
    START,
    EventIds,
    Scenario,
    chat_with_a_waiting_request,
    chat_with_messages,
    chat_with_request_in,
    message_at,
    request_created_at,
    state_from,
)

SEED = 7

ACK_WAIT_S = 3.0

CONFIG = ActorConfig(
    intake=IntakeConfig(),
    outbox=OutboxConfig(ack_wait_s=ACK_WAIT_S, status_after_s=5.0),
    max_attempts=DEFAULT_MAX_ATTEMPTS,
)

NO_DELIVERY_RUNNING = False

DELIVERY_RUNNING = True


def run(
    state: ChatState,
    actor_input: ActorInput,
    offset_s: float = 0.0,
    delivery_in_flight: bool = NO_DELIVERY_RUNNING,
    config: ActorConfig = CONFIG,
) -> Step:
    """Decide one input against one state, at a time measured from the scenario's start."""
    now = START + timedelta(seconds=offset_s)

    step = decide(state, actor_input, now, config, SeededIdGen(SEED), delivery_in_flight)

    return step


def event_types(step: Step) -> list[str]:
    """Return the type of every event the step decided, in order."""
    types: list[str] = []

    for one_event in step.events:
        types.append(one_event.type)

    return types


def effect_types(step: Step) -> list[str]:
    """Return the class name of every effect the step decided, in order."""
    names: list[str] = []

    for one_effect in step.effects:
        names.append(type(one_effect).__name__)

    return names


def effects_of[T: Effect](step: Step, wanted: type[T]) -> list[T]:
    """Return the step's effects of one kind, in order."""
    found: list[T] = []

    for one_effect in step.effects:
        if isinstance(one_effect, wanted):
            found.append(one_effect)

    return found


def folds_cleanly(state: ChatState, step: Step) -> ChatState:
    """Apply every event the step decided to the state it was decided against, in order."""
    current = state

    for one_event in step.events:
        current = current.apply(one_event)

    return current


def decision(
    kind: str,
    target_request_id: str | None = None,
    question: str = "and over the last 5 years?",
    cost_class: str = "quick",
    depends_on: frozenset[str] = frozenset(),
) -> IntakeDecision:
    """Return one intake decision, with the fields a test does not care about fixed."""
    built = make_intake_decision(
        kind=kind,
        target_request_id=target_request_id,
        standalone_question=question,
        tickers=("NVDA",),
        depends_on=depends_on,
        cost_class=cost_class,
        confidence="high",
    )

    return built


def resolved(
    scenario: Scenario, built_decision: IntakeDecision, message_index: int = 1
) -> IntakeResolved:
    """Return the classifier's answer about a burst holding one of the scenario's messages."""
    message_id = scenario.message_ids[message_index]

    input_value = IntakeResolved(
        message_ids=(message_id,),
        decision=built_decision,
        model_call_id=make_model_call_id("mc_0001_00000000"),
    )

    return input_value


def test_an_incoming_message_is_stamped_with_the_next_position() -> None:
    """``seq`` is this chat's own arrival order, and only the actor that owns it can say what."""
    scenario = chat_with_messages(2, ALICE)

    inbound = make_inbound_message(
        message_id="msg-new",
        chat_id=CHAT_ID,
        sender=BOB,
        text="what about AMD?",
        reply_to=None,
        received_at=START,
    )

    step = run(scenario.state, Incoming(message=inbound))

    assert event_types(step) == ["MessageReceived"]

    assert scenario.state.next_seq == 2

    folded = folds_cleanly(scenario.state, step)

    assert folded.messages[make_message_id("msg-new")].seq == 2

    assert effects_of(step, Debounce)[0].message.seq == 2


def test_an_incoming_message_asks_for_its_senders_window() -> None:
    """Intake only ever sees bursts, so every message goes into one first."""
    scenario = chat_with_messages(1, ALICE)

    inbound = make_inbound_message(
        message_id="msg-new",
        chat_id=CHAT_ID,
        sender=ALICE,
        text="and AMD?",
        reply_to=None,
        received_at=START,
    )

    step = run(scenario.state, Incoming(message=inbound))

    assert effect_types(step) == ["Debounce"]


def test_a_message_delivered_twice_is_received_once() -> None:
    """The gateway may redeliver, and the fold refuses the second as the duplicate it is."""
    scenario = chat_with_messages(2, ALICE)

    inbound = make_inbound_message(
        message_id="msg-0",
        chat_id=CHAT_ID,
        sender=ALICE,
        text="how did NVDA do?",
        reply_to=None,
        received_at=START,
    )

    step = run(scenario.state, Incoming(message=inbound))

    assert event_types(step) == []

    assert effect_types(step) == []


def test_a_closed_burst_is_collected_then_sent_to_the_model() -> None:
    """The rules settle what they can; anything else is the classifier's to judge."""
    scenario = chat_with_messages(1, ALICE)

    step = run(
        scenario.state,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-0"),)),
    )

    assert event_types(step) == ["BurstCollected"]

    assert effect_types(step) == ["RunIntakeModel"]

    referral = effects_of(step, RunIntakeModel)[0]

    assert referral.message_ids == (make_message_id("msg-0"),)

    assert referral.target_hint is None


def test_a_burst_the_rules_settle_is_decided_without_the_model() -> None:
    """A stop phrase from the owner of exactly one live request is a cancel code can be sure of."""
    stop_state = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, ALICE, "and the last 5 years?", None),
            request_created_at(EventIds(), "req-one", 0, ALICE, "quick", frozenset(), None),
            message_at(2, ALICE, "never mind", None),
        ]
    )

    step = run(
        stop_state,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-2"),)),
    )

    assert "IntakeDecided" in event_types(step)

    assert "RequestCancelled" in event_types(step)

    decided = step.events[1]

    assert isinstance(decided, IntakeDecided)

    assert decided.source == "rule"

    assert decided.model_call_id is None


def test_a_burst_naming_no_message_this_chat_holds_decides_nothing() -> None:
    """A request may only come from a received message, so an unknown burst is dropped."""
    scenario = chat_with_messages(1, ALICE)

    step = run(
        scenario.state,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-nope"),)),
    )

    assert event_types(step) == []

    assert effect_types(step) == []


def test_a_resolved_intake_records_the_model_as_the_source() -> None:
    """A decision's source is how it was reached, which replay and the eval set both read."""
    scenario = chat_with_messages(2, ALICE)

    step = run(
        scenario.state,
        IntakeResolved(
            message_ids=(make_message_id("msg-1"),),
            decision=decision("new"),
            model_call_id=make_model_call_id("mc_0001_00000000"),
        ),
    )

    decided = step.events[0]

    assert isinstance(decided, IntakeDecided)

    assert decided.source == "model"

    assert decided.model_call_id == make_model_call_id("mc_0001_00000000")


def test_a_resolved_intake_naming_no_known_message_decides_nothing() -> None:
    """The same guard as a closed window: there is nothing to make a request from."""
    scenario = chat_with_messages(1, ALICE)

    step = run(
        scenario.state,
        IntakeResolved(
            message_ids=(make_message_id("msg-nope"),),
            decision=decision("new"),
            model_call_id=None,
        ),
    )

    assert event_types(step) == []


def test_a_new_decision_creates_a_queued_request_and_asks_for_a_slot() -> None:
    """A request with nothing to wait for is ready to run, so the scheduler is told at once."""
    scenario = chat_with_messages(2, ALICE)

    step = run(scenario.state, resolved(scenario, decision("new")))

    assert event_types(step)[:2] == ["IntakeDecided", "RequestCreated"]

    created = step.events[1]

    assert isinstance(created, RequestCreated)

    assert created.request.state == RequestState.QUEUED

    assert created.request.origin_message_id == make_message_id("msg-1")

    assert created.request.seq == 1

    assert created.request.requester == ALICE

    assert created.request.revision == 1

    assert created.request.replaces is None

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].request_id == created.request.request_id

    assert slots[0].cost_class == "quick"

    assert slots[0].delay_s == 0.0

    folds_cleanly(scenario.state, step)


def test_a_new_decision_freezes_the_market_data_at_the_deciding_time() -> None:
    """An amended rerun must see the same prices, which is what ``as_of`` is for."""
    scenario = chat_with_messages(2, ALICE)

    step = run(scenario.state, resolved(scenario, decision("new")), offset_s=42.0)

    created = step.events[1]

    assert isinstance(created, RequestCreated)

    assert created.request.spec.as_of == START + timedelta(seconds=42.0)


def test_a_new_decision_with_a_live_dependency_waits_and_asks_for_nothing() -> None:
    """A request that cannot start yet must not take a slot from one that can."""
    event_ids = EventIds()

    state = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, BOB, "and after that?", None),
            request_created_at(event_ids, "req-first", 0, ALICE, "quick", frozenset(), None),
        ]
    )

    step = run(
        state,
        IntakeResolved(
            message_ids=(make_message_id("msg-1"),),
            decision=decision("new", depends_on=frozenset(["req-first"])),
            model_call_id=None,
        ),
    )

    created = step.events[1]

    assert isinstance(created, RequestCreated)

    assert created.request.state == RequestState.WAITING

    assert created.request.depends_on == frozenset([make_request_id("req-first")])

    assert effects_of(step, RequestSlot) == []

    folds_cleanly(state, step)


@pytest.mark.parametrize(
    "named_dependency",
    ["req-never-created", "req-one"],
)
def test_a_dependency_that_is_unknown_or_finished_is_dropped(named_dependency: str) -> None:
    """Both are dependencies whose unblocking event could never legitimately arrive."""
    scenario = chat_with_request_in(RequestState.POSTED)

    step = run(
        scenario.state,
        resolved(scenario, decision("new", depends_on=frozenset([named_dependency]))),
    )

    created = step.events[1]

    assert isinstance(created, RequestCreated)

    assert created.request.depends_on == frozenset()

    assert created.request.state == RequestState.QUEUED

    folds_cleanly(scenario.state, step)


def test_a_dependency_that_is_not_earlier_is_dropped() -> None:
    """Two requests cannot each come before the other, which the fold refuses outright."""
    event_ids = EventIds()

    state = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, BOB, "and after that?", None),
            request_created_at(event_ids, "req-later", 1, BOB, "quick", frozenset(), None),
        ]
    )

    step = run(
        state,
        IntakeResolved(
            message_ids=(make_message_id("msg-0"),),
            decision=decision("new", depends_on=frozenset(["req-later"])),
            model_call_id=None,
        ),
    )

    created = step.events[1]

    assert isinstance(created, RequestCreated)

    assert created.request.depends_on == frozenset()

    folds_cleanly(state, step)


def test_an_answer_decision_is_treated_as_a_new_question() -> None:
    """Clarification routing arrives in part 5.4; until then the words still get answered."""
    scenario = chat_with_messages(2, ALICE)

    step = run(scenario.state, resolved(scenario, decision("answer")))

    assert event_types(step)[:2] == ["IntakeDecided", "RequestCreated"]


def test_an_answer_decision_with_no_question_creates_nothing() -> None:
    """A spec's question has a one-character floor, so there is nothing to build."""
    scenario = chat_with_messages(2, ALICE)

    step = run(scenario.state, resolved(scenario, decision("answer", question="")))

    assert event_types(step) == ["IntakeDecided"]

    assert effects_of(step, RequestSlot) == []


def test_a_burst_whose_first_message_already_made_a_request_makes_no_second_one() -> None:
    """Two requests at one position are two the outbox has no order between."""
    scenario = chat_with_request_in(RequestState.QUEUED)

    step = run(scenario.state, resolved(scenario, decision("new"), message_index=0))

    assert event_types(step) == ["IntakeDecided"]


def test_chatter_is_recorded_once_per_message() -> None:
    """The log says the bot chose to stay quiet, and about which messages."""
    scenario = chat_with_messages(3, ALICE)

    step = run(
        scenario.state,
        IntakeResolved(
            message_ids=(make_message_id("msg-0"), make_message_id("msg-1")),
            decision=decision("chatter", question=""),
            model_call_id=None,
        ),
    )

    assert event_types(step) == ["IntakeDecided", "ChatterIgnored", "ChatterIgnored"]

    assert effect_types(step) == []


@pytest.mark.parametrize("target_state", [RequestState.WAITING, RequestState.QUEUED])
def test_an_amendment_before_a_worker_starts_is_taken_in_place(
    target_state: RequestState,
) -> None:
    """Nothing has been done yet, so the request only needs its question replaced."""
    if target_state == RequestState.WAITING:
        scenario = chat_with_a_waiting_request(RequestState.QUEUED)
    else:
        scenario = chat_with_request_in(RequestState.QUEUED)

    assert scenario.request_id is not None

    assert scenario.state.requests[scenario.request_id].state == target_state

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    amendments: list[RequestAmended] = []

    for one_event in step.events:
        if isinstance(one_event, RequestAmended):
            amendments.append(one_event)

    assert len(amendments) == 1

    assert amendments[0].mode == "in_place"

    assert amendments[0].new_revision == 2

    assert amendments[0].amend_message_id == make_message_id("msg-1")

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == target_state

    assert effects_of(step, CancelWorkers) == []


def test_an_amendment_in_place_asks_for_no_second_slot() -> None:
    """A queued request already has a slot outstanding; a second would run two workers."""
    scenario = chat_with_request_in(RequestState.QUEUED)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    slots = effects_of(step, RequestSlot)

    assert slots == []


@pytest.mark.parametrize("target_state", [RequestState.RUNNING, RequestState.READY])
def test_an_amendment_to_started_work_restarts_it(target_state: RequestState) -> None:
    """The question moved on, so the work done against the old one is thrown away."""
    scenario = chat_with_request_in(target_state)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    amendments: list[RequestAmended] = []

    for one_event in step.events:
        if isinstance(one_event, RequestAmended):
            amendments.append(one_event)

    assert len(amendments) == 1

    assert amendments[0].mode == "restart"

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.QUEUED

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].request_id == scenario.request_id


def test_a_restart_cancels_the_workers_that_were_on_it() -> None:
    """Their work is discarded, so leaving them running would spend the budget for nothing."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    cancellations = effects_of(step, CancelWorkers)

    assert len(cancellations) == 1

    assert cancellations[0].request_id == scenario.request_id

    assert cancellations[0].worker_ids == (make_worker_id("wrk-one"),)


def test_a_restart_of_ready_work_cancels_nothing() -> None:
    """A ready request holds an answer and no worker, so there is nothing to cancel."""
    scenario = chat_with_request_in(RequestState.READY)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    assert effects_of(step, CancelWorkers) == []


def test_an_amendment_after_the_answer_is_rejected_and_becomes_a_follow_up() -> None:
    """A posted answer cannot be unsent, so the edit becomes a question naming what it replaces."""
    scenario = chat_with_request_in(RequestState.POSTED)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    types = event_types(step)

    assert types[:3] == ["IntakeDecided", "AmendRejected", "RequestCreated"]

    rejection = step.events[1]

    created = step.events[2]

    assert isinstance(rejection, AmendRejected)

    assert isinstance(created, RequestCreated)

    assert rejection.reason == "already_posted"

    assert rejection.follow_up_request_id == created.request.request_id

    folds_cleanly(scenario.state, step)


def test_a_follow_up_replaces_the_posted_request_rather_than_depending_on_it() -> None:
    """A dependency that has already finished is one the fold refuses, and POSTED is finished.

    The part brief says the follow-up depends on the original. It cannot: a created request may
    only wait on a dependency that can still finish, so ``depends_on`` would make the event
    unappendable. ``replaces`` records the same chain and folds.
    """
    scenario = chat_with_request_in(RequestState.POSTED)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    created = step.events[2]

    assert isinstance(created, RequestCreated)

    assert created.request.replaces == scenario.request_id

    assert created.request.depends_on == frozenset()

    assert created.request.state == RequestState.QUEUED

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].request_id == created.request.request_id

    folds_cleanly(scenario.state, step)


@pytest.mark.parametrize("target_state", [RequestState.CANCELLED, RequestState.FAILED])
def test_an_amendment_to_a_finished_request_becomes_a_new_question(
    target_state: RequestState,
) -> None:
    """There is nothing left to amend, and the user's words should still be answered."""
    scenario = chat_with_request_in(target_state)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    types = event_types(step)

    assert "AmendRejected" not in types

    assert "RequestAmended" not in types

    assert types[:2] == ["IntakeDecided", "RequestCreated"]

    created = step.events[1]

    assert isinstance(created, RequestCreated)

    assert created.request.replaces is None


@pytest.mark.parametrize("named_target", [None, "req-never-created"])
def test_an_amendment_naming_no_live_target_becomes_a_new_question(
    named_target: str | None,
) -> None:
    """A target the chat never created is the same answer as naming no target at all."""
    scenario = chat_with_messages(2, ALICE)

    step = run(
        scenario.state, resolved(scenario, decision("amend", target_request_id=named_target))
    )

    assert event_types(step)[:2] == ["IntakeDecided", "RequestCreated"]


@pytest.mark.parametrize(
    "target_state",
    [RequestState.QUEUED, RequestState.RUNNING, RequestState.READY],
)
def test_a_cancel_of_live_work_ends_it(target_state: RequestState) -> None:
    """A request can be cancelled from any state it has not finished in."""
    scenario = chat_with_request_in(target_state)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("cancel", target_request_id=scenario.request_id, question="")),
    )

    assert "RequestCancelled" in event_types(step)

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.CANCELLED

    cancelled = step.events[1]

    assert isinstance(cancelled, RequestCancelled)

    assert cancelled.cancel_message_id == make_message_id("msg-1")


def test_a_cancel_of_running_work_cancels_its_workers() -> None:
    """The actor owns the tasks, so the effect is how they are stopped."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("cancel", target_request_id=scenario.request_id, question="")),
    )

    cancellations = effects_of(step, CancelWorkers)

    assert len(cancellations) == 1

    assert cancellations[0].worker_ids == (make_worker_id("wrk-one"),)


@pytest.mark.parametrize(
    "target_state",
    [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED],
)
def test_a_cancel_of_finished_work_does_nothing(target_state: RequestState) -> None:
    """There is nothing to stop, and nothing in the log worth saying about it."""
    scenario = chat_with_request_in(target_state)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("cancel", target_request_id=scenario.request_id, question="")),
    )

    assert "RequestCancelled" not in event_types(step)

    assert effects_of(step, CancelWorkers) == []


@pytest.mark.parametrize("named_target", [None, "req-never-created"])
def test_a_cancel_naming_no_live_target_does_nothing(named_target: str | None) -> None:
    """Rules never guess: a cancel that resolves to nothing cancels nothing."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    step = run(
        scenario.state,
        resolved(scenario, decision("cancel", target_request_id=named_target, question="")),
    )

    assert event_types(step) == ["IntakeDecided"]


def test_a_granted_slot_starts_a_queued_request() -> None:
    """The attempt is the chat's own count plus one, which the fold checks against its ledger."""
    scenario = chat_with_request_in(RequestState.QUEUED)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id,
            worker_id=make_worker_id("wrk-new"),
            hedge=False,
        ),
    )

    assert "WorkerStarted" in event_types(step)

    started = step.events[0]

    assert isinstance(started, WorkerStarted)

    assert started.attempt == 1

    assert started.hedge is False

    assert started.revision == 1

    starts = effects_of(step, StartWorker)

    assert len(starts) == 1

    assert starts[0].worker_id == make_worker_id("wrk-new")

    assert starts[0].attempt == 1

    assert starts[0].revision == 1

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.RUNNING


def test_a_granted_hedge_joins_a_running_request() -> None:
    """A hedged pair races for one answer, and the budget has to see both attempts."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id,
            worker_id=make_worker_id("wrk-hedge"),
            hedge=True,
        ),
    )

    started = step.events[0]

    assert isinstance(started, WorkerStarted)

    assert started.hedge is True

    assert started.attempt == 2

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].active_workers == frozenset(
        [make_worker_id("wrk-one"), make_worker_id("wrk-hedge")]
    )


def test_a_grant_that_finds_a_queued_request_starts_it_even_when_it_asked_to_hedge() -> None:
    """There is no run for a hedge to race, and the slot is better spent than wasted."""
    scenario = chat_with_request_in(RequestState.QUEUED)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id,
            worker_id=make_worker_id("wrk-new"),
            hedge=True,
        ),
    )

    started = step.events[0]

    assert isinstance(started, WorkerStarted)

    assert started.hedge is False

    folds_cleanly(scenario.state, step)


def test_an_unhedged_grant_for_a_running_request_does_nothing() -> None:
    """An unhedged second start would mean the scheduler had forgotten the worker already there."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id,
            worker_id=make_worker_id("wrk-new"),
            hedge=False,
        ),
    )

    assert event_types(step) == []

    assert effects_of(step, StartWorker) == []


def test_a_hedge_grant_naming_a_worker_already_live_does_nothing() -> None:
    """One worker id must mean one worker, or the identity fence stops telling them apart."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id, worker_id=make_worker_id("wrk-one"), hedge=True
        ),
    )

    assert event_types(step) == []


@pytest.mark.parametrize(
    "target_state",
    [
        RequestState.READY,
        RequestState.POSTED,
        RequestState.CANCELLED,
        RequestState.FAILED,
    ],
)
def test_a_grant_for_a_request_that_cannot_run_does_nothing(target_state: RequestState) -> None:
    """The actor releases the slot as part of taking the input off its queue, not as an effect."""
    scenario = chat_with_request_in(target_state)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id,
            worker_id=make_worker_id("wrk-new"),
            hedge=False,
        ),
    )

    assert "WorkerStarted" not in event_types(step)

    assert effects_of(step, StartWorker) == []


def test_a_grant_for_a_waiting_request_does_nothing() -> None:
    """A waiting request's dependencies have not finished, so it is not ready to run."""
    scenario = chat_with_a_waiting_request(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id,
            worker_id=make_worker_id("wrk-new"),
            hedge=False,
        ),
    )

    assert "WorkerStarted" not in event_types(step)


def test_a_grant_for_a_request_this_chat_never_created_does_nothing() -> None:
    """A grant can outlive the chat's knowledge of the request, so it is dropped."""
    scenario = chat_with_request_in(RequestState.QUEUED)

    step = run(
        scenario.state,
        SlotGranted(
            request_id=make_request_id("req-nope"),
            worker_id=make_worker_id("wrk-new"),
            hedge=False,
        ),
    )

    assert event_types(step) == []


def report_for(
    scenario: Scenario,
    revision: int = 1,
    worker: str = "wrk-one",
    tool_call_count: int = 0,
) -> WorkerReported:
    """Return a worker's report about the scenario's request."""
    assert scenario.request_id is not None

    records: list[ToolCallRecord] = []

    index = 0

    while index < tool_call_count:
        records.append(make_tool_call_record(tool="get_quote", args_hash="a" * 16, cache_hit=False))

        index = index + 1

    built = WorkerReported(
        request_id=scenario.request_id,
        revision=make_revision(revision),
        worker_id=make_worker_id(worker),
        attempt=1,
        answer="NVDA rose 3%.",
        model_call_id=None,
        tool_calls=tuple(records),
    )

    return built


def test_a_live_report_records_its_tool_calls_then_its_answer() -> None:
    """The order is the rule: the calls happened before the answer they produced."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(scenario.state, report_for(scenario, tool_call_count=2))

    types = event_types(step)

    assert types[:3] == ["ToolCalled", "ToolCalled", "ResultReady"]

    assert "ResultDiscarded" not in types

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.POSTED

    answers: list[PostIntended] = []

    for one_event in step.events:
        if isinstance(one_event, PostIntended) and one_event.part == "full":
            answers.append(one_event)

    assert len(answers) == 1

    assert answers[0].revision == 1


def test_a_report_for_a_request_this_chat_never_created_does_nothing() -> None:
    """There is no state to fence it against, so there is nothing to write down."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    built = WorkerReported(
        request_id=make_request_id("req-nope"),
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-one"),
        attempt=1,
        answer="an answer to nothing",
        model_call_id=None,
        tool_calls=(),
    )

    step = run(scenario.state, built)

    assert event_types(step) == []


def test_a_report_from_a_worker_that_lost_its_race_is_discarded() -> None:
    """The winner's result released the loser's id and moved the request out of RUNNING."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    step = run(scenario.state, report_for(scenario, worker="wrk-other"))

    types = event_types(step)

    assert types[:2] == ["ResultReady", "ResultDiscarded"]

    discard = step.events[1]

    assert isinstance(discard, ResultDiscarded)

    assert discard.reason == "hedge_loser"

    assert discard.worker_id == make_worker_id("wrk-other")

    folds_cleanly(scenario.state, step)


def test_a_report_for_a_cancelled_request_is_discarded_as_cancelled() -> None:
    """Cancelling clears the workers, so reading this as a lost race would hide the cancel."""
    scenario = chat_with_request_in(RequestState.CANCELLED)

    step = run(scenario.state, report_for(scenario))

    discard = step.events[1]

    assert isinstance(discard, ResultDiscarded)

    assert discard.reason == "cancelled"

    assert discard.worker_id is None


def test_a_report_at_a_stale_revision_is_discarded_and_the_request_requeued() -> None:
    """The question moved on under the worker, so its answer goes and the request runs again."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    amend_step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    amended = folds_cleanly(scenario.state, amend_step)

    restarted = amended.requests[scenario.request_id]

    assert restarted.revision == 2

    assert restarted.state == RequestState.QUEUED

    running_again = amended.apply(step_event_for_restart(amended, scenario.request_id))

    stale_report = WorkerReported(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-two"),
        attempt=2,
        answer="an answer to the old question",
        model_call_id=None,
        tool_calls=(),
    )

    step = run(running_again, stale_report)

    types = event_types(step)

    assert "ResultDiscarded" in types

    discards: list[ResultDiscarded] = []

    for one_event in step.events:
        if isinstance(one_event, ResultDiscarded):
            discards.append(one_event)

    assert discards[0].reason == "stale_revision"

    folds_cleanly(running_again, step)


def step_event_for_restart(state: ChatState, request_id: RequestId):
    """Return the WorkerStarted that puts a restarted request back on a worker."""
    step = decide(
        state,
        SlotGranted(request_id=request_id, worker_id=make_worker_id("wrk-two"), hedge=False),
        START,
        CONFIG,
        SeededIdGen(SEED),
        NO_DELIVERY_RUNNING,
    )

    return step.events[0]


def errored_for(
    scenario: Scenario,
    reason: FailureReason = "timeout",
    retry_after: float | None = None,
    worker: str = "wrk-one",
) -> WorkerErrored:
    """Return a worker's failure about the scenario's request."""
    assert scenario.request_id is not None

    built = WorkerErrored(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=make_worker_id(worker),
        attempt=1,
        reason=reason,
        retry_after=retry_after,
    )

    return built


@pytest.mark.parametrize("reason", sorted(RETRYABLE_FAILURE_REASONS))
def test_a_retryable_failure_with_budget_left_retries(reason: FailureReason) -> None:
    """Both halves have to be yes: a reason a second attempt could survive, and budget for it."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(scenario.state, errored_for(scenario, reason=reason))

    failure = step.events[0]

    assert isinstance(failure, WorkerFailed)

    assert failure.will_retry is True

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.QUEUED

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].delay_s == 0.0


@pytest.mark.parametrize(
    "reason",
    ["budget_turns", "budget_tokens", "budget_wall", "bad_request", "internal"],
)
def test_a_final_failure_never_retries(reason: FailureReason) -> None:
    """A second identical attempt would reach the same state, so it only delays the apology."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(scenario.state, errored_for(scenario, reason=reason))

    failure = step.events[0]

    assert isinstance(failure, WorkerFailed)

    assert failure.will_retry is False

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.FAILED

    assert effects_of(step, RequestSlot) == []


def test_a_failure_waits_as_long_as_the_platform_asked() -> None:
    """The platform is the better judge of when it will answer again."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    step = run(scenario.state, errored_for(scenario, retry_after=2.5))

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].delay_s == 2.5


def test_a_failure_with_the_budget_spent_does_not_retry() -> None:
    """``max_attempts`` is spent against the chat's ledger, which the fold checks too."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    tight = ActorConfig(intake=IntakeConfig(), outbox=CONFIG.outbox, max_attempts=1)

    step = run(scenario.state, errored_for(scenario), config=tight)

    failure = step.events[0]

    assert isinstance(failure, WorkerFailed)

    assert failure.will_retry is False

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.FAILED


def test_a_failure_from_an_untracked_worker_requeues_nothing() -> None:
    """The report changed nothing, so asking for a slot would run a second worker."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    step = run(scenario.state, errored_for(scenario, worker="wrk-ghost"))

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.RUNNING

    assert effects_of(step, RequestSlot) == []


def test_a_failure_for_a_request_this_chat_never_created_does_nothing() -> None:
    """There is no request to move, so there is nothing to append."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    built = WorkerErrored(
        request_id=make_request_id("req-nope"),
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-one"),
        attempt=1,
        reason="timeout",
        retry_after=None,
    )

    step = run(scenario.state, built)

    assert event_types(step) == []


def test_a_failure_while_a_hedge_still_runs_keeps_the_request_running() -> None:
    """The other worker may still answer, so ``will_retry`` decides nothing yet."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    hedge_step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id,
            worker_id=make_worker_id("wrk-hedge"),
            hedge=True,
        ),
    )

    hedged = folds_cleanly(scenario.state, hedge_step)

    step = run(hedged, errored_for(scenario))

    folded = folds_cleanly(hedged, step)

    assert folded.requests[scenario.request_id].state == RequestState.RUNNING

    assert effects_of(step, RequestSlot) == []


def test_a_finished_delivery_confirms_every_post_it_sent() -> None:
    """Delivery earns the confirmations and the actor is the only thing that appends them."""
    scenario = chat_with_request_in(RequestState.READY, acked=False)

    ack_step = run(scenario.state, Tick())

    intended = folds_cleanly(scenario.state, ack_step)

    pending = intended.pending_in_order

    assert len(pending) > 0

    confirmations: list[PostConfirmed] = []

    index = 0

    while index < len(pending):
        confirmations.append(
            make_post_confirmed(
                event_id=f"cfm-{index}",
                chat_id=CHAT_ID,
                at=START,
                causation_id=pending[index].event_id,
                post_key=pending[index].post_key,
                platform_message_id=f"plat-{index}",
            )
        )

        index = index + 1

    step = run(
        intended,
        DeliveryFinished(
            outcome=DeliveryOutcome(confirmations=tuple(confirmations), halted_by=None)
        ),
    )

    assert event_types(step)[: len(pending)] == ["PostConfirmed"] * len(pending)

    folded = folds_cleanly(intended, step)

    assert len(folded.pending_posts) == 0


def test_a_permanently_refused_post_is_given_up_on() -> None:
    """The key leaves the queue so the posts behind it can move, and the log says why."""
    scenario = chat_with_request_in(RequestState.READY, acked=False)

    tick_step = run(scenario.state, Tick())

    intended = folds_cleanly(scenario.state, tick_step)

    refused_key: PostKey = intended.pending_in_order[0].post_key

    step = run(
        intended,
        DeliveryFinished(
            outcome=DeliveryOutcome(
                confirmations=(),
                halted_by=PermanentFailure(post_key=refused_key, reason="channel archived"),
            )
        ),
    )

    assert "PostFailed" in event_types(step)

    folded = folds_cleanly(intended, step)

    assert refused_key in folded.failed_posts

    assert refused_key not in folded.pending_posts


def test_a_transient_refusal_sets_a_timer_for_the_wait_it_asked_for() -> None:
    """The rest of the batch is still worth sending, and nothing else will come back to say so."""
    scenario = chat_with_request_in(RequestState.READY, acked=False)

    tick_step = run(scenario.state, Tick())

    intended = folds_cleanly(scenario.state, tick_step)

    step = run(
        intended,
        DeliveryFinished(
            outcome=DeliveryOutcome(confirmations=(), halted_by=RetryAfter(seconds=4.0))
        ),
        delivery_in_flight=DELIVERY_RUNNING,
    )

    wakeups = effects_of(step, WakeAt)

    assert len(wakeups) == 1

    assert wakeups[0].when == START + timedelta(seconds=4.0)


def test_a_tick_contributes_only_the_tail() -> None:
    """Nothing has happened, so a tick asks only what the passage of time made possible."""
    scenario = chat_with_request_in(RequestState.QUEUED, acked=False)

    step = run(scenario.state, Tick(), offset_s=10.0)

    for one_event in step.events:
        assert isinstance(one_event, PostIntended)


def test_a_tick_on_a_settled_chat_decides_nothing() -> None:
    """A chat with nothing owed and nothing pending is a chat a tick leaves alone."""
    scenario = chat_with_request_in(RequestState.POSTED)

    step = run(scenario.state, Tick(), offset_s=600.0)

    assert event_types(step) == []

    assert effect_types(step) == []


def test_the_tail_unblocks_a_request_whose_dependency_has_finished() -> None:
    """Spec section 4's "last dependency posted" row, as the one event that moves it."""
    scenario = chat_with_a_waiting_request(RequestState.POSTED)

    assert scenario.request_id is not None

    step = run(scenario.state, Tick())

    assert "RequestUnblocked" in event_types(step)

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.QUEUED

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].request_id == scenario.request_id


@pytest.mark.parametrize("blocker_state", [RequestState.QUEUED, RequestState.RUNNING])
def test_the_tail_leaves_a_request_whose_dependency_is_live(
    blocker_state: RequestState,
) -> None:
    """A dependency that may still answer is one the dependent still has to wait for."""
    scenario = chat_with_a_waiting_request(blocker_state)

    step = run(scenario.state, Tick())

    assert "RequestUnblocked" not in event_types(step)


def test_a_cancelled_dependency_still_unblocks_its_dependent() -> None:
    """Part 3.1 read "last dependency posted" as "terminal", or the dependent waits for ever."""
    scenario = chat_with_a_waiting_request(RequestState.CANCELLED)

    assert scenario.request_id is not None

    step = run(scenario.state, Tick())

    assert "RequestUnblocked" in event_types(step)


def test_the_tail_writes_the_ack_down_before_anything_is_sent() -> None:
    """``PostIntended`` before the send is the transactional outbox."""
    scenario = chat_with_request_in(RequestState.QUEUED, acked=False)

    step = run(scenario.state, Tick(), offset_s=10.0)

    intents: list[PostIntended] = []

    for one_event in step.events:
        if isinstance(one_event, PostIntended):
            intents.append(one_event)

    assert len(intents) == 1

    assert intents[0].part == "ack"

    assert "Deliver" in effect_types(step)


def test_the_tail_asks_for_no_delivery_while_one_is_running() -> None:
    """Spec section 9 puts one post in flight per chat, and delivery takes no lock of its own."""
    scenario = chat_with_request_in(RequestState.QUEUED, acked=False)

    step = run(scenario.state, Tick(), offset_s=10.0, delivery_in_flight=DELIVERY_RUNNING)

    assert "Deliver" not in effect_types(step)

    intents: list[PostIntended] = []

    for one_event in step.events:
        if isinstance(one_event, PostIntended):
            intents.append(one_event)

    assert len(intents) == 1


def test_the_tail_asks_for_no_delivery_when_nothing_waits() -> None:
    """A delivery with an empty queue is a call that can only do nothing."""
    scenario = chat_with_request_in(RequestState.POSTED)

    step = run(scenario.state, Tick())

    assert "Deliver" not in effect_types(step)


def test_the_tail_sets_a_timer_for_a_deadline_only_time_will_bring() -> None:
    """An undecided earlier message holds up a later ack, and no event will announce it."""
    event_ids = EventIds()

    state = state_from(
        [
            message_at(0, ALICE, "random chatter", None),
            message_at(1, BOB, "how did NVDA do?", None),
            request_created_at(event_ids, "req-one", 1, BOB, "quick", frozenset(), None),
        ]
    )

    step = run(state, Tick())

    wakeups = effects_of(step, WakeAt)

    assert len(wakeups) == 1

    assert wakeups[0].when > START


def test_the_tail_sets_no_timer_when_nothing_is_outstanding() -> None:
    """A timer that fires on a settled chat is a tick that can only change nothing."""
    scenario = chat_with_request_in(RequestState.POSTED)

    step = run(scenario.state, Tick())

    assert effects_of(step, WakeAt) == []


def test_an_amendment_releases_the_updated_status_line_at_once() -> None:
    """The edit is the news, and the user is waiting to know it was taken."""
    scenario = chat_with_request_in(RequestState.QUEUED)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
    )

    statuses: list[PostIntended] = []

    for one_event in step.events:
        if isinstance(one_event, PostIntended) and one_event.part == "status":
            statuses.append(one_event)

    assert len(statuses) == 1

    assert statuses[0].revision == 2


def test_the_tail_order_puts_an_unblocked_request_before_the_release_decision() -> None:
    """Planning against a state one event out of date is how an answer gets held for nothing."""
    scenario = chat_with_a_waiting_request(RequestState.POSTED)

    step = run(scenario.state, Tick(), offset_s=10.0)

    types = event_types(step)

    assert "RequestUnblocked" in types

    unblocked_at = types.index("RequestUnblocked")

    for one_index, one_type in enumerate(types):
        if one_type == "PostIntended":
            assert one_index > unblocked_at


def test_every_event_a_step_decides_carries_the_chat_it_belongs_to() -> None:
    """``apply`` refuses an event from another chat, so this is folded in by construction."""
    scenario = chat_with_request_in(RequestState.QUEUED, acked=False)

    step = run(scenario.state, Tick(), offset_s=10.0)

    assert len(step.events) > 0

    for one_event in step.events:
        assert one_event.chat_id == CHAT_ID


def test_every_event_after_the_first_is_caused_by_the_one_before_it() -> None:
    """The chain is within the step, because an input is not an event and has no id."""
    scenario = chat_with_messages(2, ALICE)

    step = run(scenario.state, resolved(scenario, decision("new")))

    assert len(step.events) >= 2

    assert step.events[0].causation_id is None

    index = 1

    while index < len(step.events):
        assert step.events[index].causation_id == step.events[index - 1].event_id

        index = index + 1


def test_a_step_is_pure_in_the_state_it_was_given() -> None:
    """``decide`` folds onto a copy, so the state the actor still holds is untouched."""
    scenario = chat_with_request_in(RequestState.QUEUED, acked=False)

    version_before = scenario.state.version

    pending_before = len(scenario.state.pending_posts)

    run(scenario.state, Tick(), offset_s=10.0)

    assert scenario.state.version == version_before

    assert len(scenario.state.pending_posts) == pending_before


def test_two_steps_from_one_state_agree() -> None:
    """Pure given ``ids``: the same inputs decide the same step, event ids and all."""
    scenario = chat_with_messages(2, ALICE)

    first = run(scenario.state, resolved(scenario, decision("new")))

    second = run(scenario.state, resolved(scenario, decision("new")))

    assert first == second


def queued_request_ids(state: ChatState) -> set[RequestId]:
    """Return the ids of every request the state holds in QUEUED."""
    queued: set[RequestId] = set()

    for one_request_id in state.request_order:
        if state.requests[one_request_id].state == RequestState.QUEUED:
            queued.add(one_request_id)

    return queued


def slotted_request_ids(step: Step) -> set[RequestId]:
    """Return the ids of every request the step asked the scheduler for a slot for."""
    slotted: set[RequestId] = set()

    for one_effect in step.effects:
        if isinstance(one_effect, RequestSlot):
            slotted.add(one_effect.request_id)

    return slotted


def post_keys_of(step: Step) -> list[PostKey]:
    """Return the key of every post the step decided to send, in order."""
    keys: list[PostKey] = []

    for one_event in step.events:
        if isinstance(one_event, PostIntended):
            keys.append(one_event.post_key)

    return keys


@slow_property
@given(drawn=draw_state_and_input())
def test_every_event_a_step_decides_folds_onto_the_state_it_was_decided_against(
    drawn: tuple[ChatState, ActorInput, float],
) -> None:
    """The contract this whole module is built around, over every legal history and every input.

    A step whose events do not apply is a step the actor cannot append: the store would take the
    batch or none of it, and the chat would stop.
    """
    state, actor_input, offset_s = drawn

    now = START + timedelta(seconds=offset_s)

    step = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    current = state

    for one_event in step.events:
        current = current.apply(one_event)

    assert current.version == state.version + len(step.events)


@slow_property
@given(drawn=draw_state_and_input())
def test_a_step_is_deterministic(drawn: tuple[ChatState, ActorInput, float]) -> None:
    """Two identical calls agree, which is what makes a replay of a session reproducible."""
    state, actor_input, offset_s = drawn

    now = START + timedelta(seconds=offset_s)

    first = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    second = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    assert first == second


@slow_property
@given(drawn=draw_state_and_input())
def test_no_step_decides_one_post_key_twice(
    drawn: tuple[ChatState, ActorInput, float],
) -> None:
    """A key decided twice is a post sent twice, which is the whole point of keying them."""
    state, actor_input, offset_s = drawn

    now = START + timedelta(seconds=offset_s)

    step = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    keys = post_keys_of(step)

    assert len(keys) == len(set(keys))

    for one_key in keys:
        assert one_key not in state.confirmed_posts

        assert one_key not in state.pending_posts


QUEUEING_COST_CLASSES = ("quick", "deep")


@st.composite
def draw_queueing_case(draw: st.DrawFn) -> tuple[ChatState, ActorInput, float]:
    """Draw a state and an input that between them really do put a request into QUEUED.

    The broad strategy almost never does: every example it drew left the queue exactly as it found
    it, so the property reading that move compared two empty sets and could not fail. This draws
    the four routes into QUEUED this part can take — a request created, an amendment restarting
    one, a retry after a failure, and a dependency finishing — which is what gives the property
    something to judge.
    """
    route = draw(st.sampled_from(["created", "restarted", "retried", "unblocked"]))

    cost_class = draw(st.sampled_from(QUEUEING_COST_CLASSES))

    offset_s = draw(st.sampled_from(NOW_OFFSETS_IN_SECONDS))

    if route == "created":
        message_count = draw(st.integers(min_value=2, max_value=4))

        sender = draw(st.sampled_from([ALICE, BOB]))

        scenario = chat_with_messages(message_count, sender)

        built = decision("new", cost_class=cost_class)

        return (scenario.state, resolved(scenario, built), offset_s)

    if route == "restarted":
        running_state = draw(st.sampled_from([RequestState.RUNNING, RequestState.READY]))

        scenario = chat_with_request_in(running_state)

        assert scenario.request_id is not None

        built = decision("amend", target_request_id=scenario.request_id, cost_class=cost_class)

        return (scenario.state, resolved(scenario, built), offset_s)

    if route == "unblocked":
        finished_state = draw(st.sampled_from([RequestState.POSTED, RequestState.CANCELLED]))

        scenario = chat_with_a_waiting_request(finished_state)

        return (scenario.state, Tick(), offset_s)

    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    assert scenario.worker_id is not None

    retry_reason: FailureReason = draw(st.sampled_from(["timeout", "rate_limited", "server_error"]))

    errored = WorkerErrored(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=scenario.worker_id,
        attempt=1,
        reason=retry_reason,
        retry_after=None,
    )

    return (scenario.state, errored, offset_s)


@slow_property
@given(drawn=draw_queueing_case())
def test_no_request_reaches_the_queue_without_a_slot_being_asked_for(
    drawn: tuple[ChatState, ActorInput, float],
) -> None:
    """A request that arrives in QUEUED and nobody asked a slot for is a request that never runs.

    The harness tracks the move rather than the destination: a request that was *already* queued
    has a slot outstanding, and asking twice would run two workers where one was granted.
    """
    state, actor_input, offset_s = drawn

    now = START + timedelta(seconds=offset_s)

    step = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    queued_before = queued_request_ids(state)

    after = state

    for one_event in step.events:
        after = after.apply(one_event)

    queued_after = queued_request_ids(after)

    newly_queued = queued_after - queued_before

    slotted = slotted_request_ids(step)

    assert newly_queued <= slotted


@slow_property
@given(drawn=draw_queueing_case())
def test_the_queueing_strategy_really_reaches_the_queue(
    drawn: tuple[ChatState, ActorInput, float],
) -> None:
    """The property beside this one is worthless if nothing it draws ever queues a request.

    This is the guard against that returning silently: it asserts the case itself, once per
    example, so a strategy that stopped reaching QUEUED would fail here rather than leave the
    property quietly comparing two empty sets.
    """
    state, actor_input, offset_s = drawn

    now = START + timedelta(seconds=offset_s)

    step = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    queued_before = queued_request_ids(state)

    after = state

    for one_event in step.events:
        after = after.apply(one_event)

    queued_after = queued_request_ids(after)

    newly_queued = queued_after - queued_before

    assert len(newly_queued) > 0


@slow_property
@given(drawn=draw_state_and_input())
def test_a_step_never_asks_for_a_slot_for_a_request_that_cannot_run(
    drawn: tuple[ChatState, ActorInput, float],
) -> None:
    """A slot for a finished request is a slot the scheduler grants and the actor throws away."""
    state, actor_input, offset_s = drawn

    now = START + timedelta(seconds=offset_s)

    step = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    after = state

    for one_event in step.events:
        after = after.apply(one_event)

    for one_request_id in slotted_request_ids(step):
        assert one_request_id in after.requests

        assert after.requests[one_request_id].state == RequestState.QUEUED


@slow_property
@given(drawn=draw_state_and_input())
def test_a_step_sets_at_most_one_timer_from_the_release_deadlines(
    drawn: tuple[ChatState, ActorInput, float],
) -> None:
    """The actor sets one timer for its deadlines, and it is always still to come."""
    state, actor_input, offset_s = drawn

    now = START + timedelta(seconds=offset_s)

    step = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    for one_wakeup in effects_of(step, WakeAt):
        assert one_wakeup.when > now


@slow_property
@given(drawn=draw_state_and_input())
def test_a_step_asks_to_deliver_exactly_when_something_waits(
    drawn: tuple[ChatState, ActorInput, float],
) -> None:
    """Delivery is asked for on the state the step leaves behind, not the one it started from.

    The one exception is a transient refusal, which asks the actor to wait: that step sets a timer
    instead, and retrying in the same step would ignore the wait it was given.
    """
    state, actor_input, offset_s = drawn

    now = START + timedelta(seconds=offset_s)

    step = decide(state, actor_input, now, CONFIG, SeededIdGen(SEED), NO_DELIVERY_RUNNING)

    after = state

    for one_event in step.events:
        after = after.apply(one_event)

    asked_to_deliver = len(effects_of(step, Deliver)) > 0

    something_waits = len(after.pending_posts) > 0

    delivery_was_asked_to_wait = False

    if isinstance(actor_input, DeliveryFinished):
        delivery_was_asked_to_wait = isinstance(actor_input.outcome.halted_by, RetryAfter)

    if delivery_was_asked_to_wait:
        assert not asked_to_deliver

        return

    assert asked_to_deliver == something_waits


def test_a_burst_naming_one_message_twice_collects_it_once() -> None:
    """``BurstCollected`` refuses a burst that names one message twice, so the repeat is dropped."""
    scenario = chat_with_messages(2, ALICE)

    step = run(
        scenario.state,
        BurstClosed(
            user_id=make_user_id(ALICE),
            message_ids=(
                make_message_id("msg-0"),
                make_message_id("msg-0"),
                make_message_id("msg-1"),
            ),
        ),
    )

    collected = step.events[0]

    assert isinstance(collected, BurstCollected)

    assert collected.message_ids == (make_message_id("msg-0"), make_message_id("msg-1"))

    folds_cleanly(scenario.state, step)


def test_an_amendment_after_the_answer_is_dropped_when_no_follow_up_can_be_created() -> None:
    """A rejection naming a follow-up that was never created would be a lie in the log.

    The amendment's burst here starts at the very message that produced the posted request, so the
    follow-up would claim an arrival position another request already holds, which the fold
    refuses. Neither event is appended rather than one of them.
    """
    scenario = chat_with_request_in(RequestState.POSTED)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(
            scenario,
            decision("amend", target_request_id=scenario.request_id),
            message_index=0,
        ),
    )

    types = event_types(step)

    assert "AmendRejected" not in types

    assert "RequestCreated" not in types

    folds_cleanly(scenario.state, step)


def test_a_cancel_names_every_hedged_worker_in_sorted_order() -> None:
    """``CancelWorkers`` is a value, so its order has to be the same on every run.

    ``active_workers`` is a frozenset and string hashing is salted per process, so the order it
    iterates in is not a thing a test can rely on. This pins the order the effect must carry, which
    catches any *other* fixed order outright. Three workers rather than two because the failure
    this guards against is itself nondeterministic: an unordered pair happens to come out sorted
    half the time, and an unordered triple only one time in six.
    """
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    hedged = scenario.state

    for one_worker in ["wrk-aaa-hedge", "wrk-bbb-hedge"]:
        hedge_step = run(
            hedged,
            SlotGranted(
                request_id=scenario.request_id,
                worker_id=make_worker_id(one_worker),
                hedge=True,
            ),
        )

        hedged = folds_cleanly(hedged, hedge_step)

    assert len(hedged.requests[scenario.request_id].active_workers) == 3

    step = run(
        hedged,
        resolved(scenario, decision("cancel", target_request_id=scenario.request_id, question="")),
    )

    cancellations = effects_of(step, CancelWorkers)

    assert len(cancellations) == 1

    assert cancellations[0].worker_ids == (
        make_worker_id("wrk-aaa-hedge"),
        make_worker_id("wrk-bbb-hedge"),
        make_worker_id("wrk-one"),
    )


def chat_with_two_pending_posts() -> tuple[ChatState, Step]:
    """Return a chat holding two intended posts, and the step that intended them."""
    scenario = chat_with_request_in(RequestState.READY, acked=False)

    tick_step = run(scenario.state, Tick())

    intended = folds_cleanly(scenario.state, tick_step)

    assert len(intended.pending_posts) == 2

    return (intended, tick_step)


def test_a_transient_refusal_asking_for_no_wait_still_sets_a_future_timer() -> None:
    """A timer at the current instant fires at once into a tick that changes nothing.

    Found by the deep profile: a platform may answer "retry in zero seconds", and
    ``now + 0`` is not a time the actor can wait for.
    """
    intended, _ = chat_with_two_pending_posts()

    step = run(
        intended,
        DeliveryFinished(
            outcome=DeliveryOutcome(confirmations=(), halted_by=RetryAfter(seconds=0.0))
        ),
    )

    wakeups = effects_of(step, WakeAt)

    assert len(wakeups) == 1

    assert wakeups[0].when > START

    assert wakeups[0].when == START + WAKEUP_RESOLUTION


def test_a_transient_refusal_does_not_retry_in_the_same_step() -> None:
    """The refused posts are still pending, so the tail would otherwise ignore the wait entirely.

    Asking to deliver here and setting a timer for later is a tight loop against a platform that
    is already refusing us, and it makes the timer meaningless.
    """
    intended, _ = chat_with_two_pending_posts()

    step = run(
        intended,
        DeliveryFinished(
            outcome=DeliveryOutcome(confirmations=(), halted_by=RetryAfter(seconds=30.0))
        ),
    )

    assert len(intended.pending_posts) == 2

    assert "Deliver" not in effect_types(step)

    assert effects_of(step, WakeAt)[0].when == START + timedelta(seconds=30.0)


def test_a_permanent_refusal_still_delivers_the_posts_behind_it() -> None:
    """Only a transient refusal is a reason to wait; a refused key is taken out of the queue."""
    intended, _ = chat_with_two_pending_posts()

    refused_key = intended.pending_in_order[0].post_key

    step = run(
        intended,
        DeliveryFinished(
            outcome=DeliveryOutcome(
                confirmations=(),
                halted_by=PermanentFailure(post_key=refused_key, reason="channel archived"),
            )
        ),
    )

    assert "Deliver" in effect_types(step)


def test_a_finished_delivery_with_posts_left_asks_to_carry_on() -> None:
    """A delivery that stopped for no reason leaves the queue to the next step."""
    intended, _ = chat_with_two_pending_posts()

    step = run(
        intended,
        DeliveryFinished(outcome=DeliveryOutcome(confirmations=(), halted_by=None)),
    )

    assert "Deliver" in effect_types(step)
