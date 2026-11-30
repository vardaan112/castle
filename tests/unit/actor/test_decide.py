from dataclasses import dataclass
from datetime import timedelta
from typing import get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.actor.decide import (
    DEFAULT_CLARIFY_TIMEOUT_S,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_RESTART_THRESHOLD_S,
    RETRY_BACKOFF_SECONDS,
    RETRYABLE_FAILURE_REASONS,
    ActorConfig,
    Step,
    backoff_delay_s,
    decide,
)
from chatagent.actor.effects import (
    AckMessage,
    CancelWorkers,
    Debounce,
    Deliver,
    Effect,
    RequestSlot,
    RunIntakeModel,
    StartWorker,
    SteerWorker,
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
    WorkerSteeredInput,
)
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.domain.chat_state import ChatState
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    AmendRejected,
    BurstCollected,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    Event,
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
    WorkerSteered,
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
from chatagent.domain.messages import OutgoingPost
from chatagent.domain.policy import (
    CLARIFY_EXPIRED_TEXT,
    KEEPING_BOTH_TEXT,
    KEEPING_THEM_TEXT,
    WAKEUP_RESOLUTION,
    OutboxConfig,
    clarify_post_key,
)
from chatagent.domain.requests import RequestSpec, RequestState
from chatagent.intake.classifier import Clarify
from chatagent.intake.rules import CANCEL_WHICH_QUESTION, IntakeConfig
from chatagent.outbox.outbox import DeliveryOutcome, PermanentFailure, RetryAfter
from chatagent.sim.invariants import ANSWERING_PARTS
from chatagent.sim.worker_fake import answer_for
from chatagent.workers.tools import ToolCallRecord
from tests.builders import (
    make_clarification_asked,
    make_inbound_message,
    make_intake_decision,
    make_post_confirmed,
    make_tool_call_record,
)
from tests.conftest import slow_property
from tests.unit.actor.input_strategies import (
    INPUT_KINDS,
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
    clarification_asked_at,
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


def events_of_type[EventType: Event](step: Step, wanted: type[EventType]) -> list[EventType]:
    """Return the step's events of one kind, in order."""
    found: list[EventType] = []

    for one_event in step.events:
        if isinstance(one_event, wanted):
            found.append(one_event)

    return found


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
    tickers: tuple[str, ...] = ("NVDA",),
) -> IntakeDecision:
    """Return one intake decision, with the fields a test does not care about fixed."""
    built = make_intake_decision(
        kind=kind,
        target_request_id=target_request_id,
        standalone_question=question,
        tickers=tickers,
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
        fell_back=False,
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

    assert effect_types(step) == ["AckMessage", "Debounce"]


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

    assert effect_types(step) == ["AckMessage"], (
        "a duplicate must still be acked, or the gateway hands it back on every restart for ever"
    )


def test_a_duplicate_is_acked_for_the_message_it_duplicates() -> None:
    """The ack has to name the redelivered id, not some other message of the chat.

    Acking the wrong id would leave the real duplicate unacked and forget a message that was
    never redelivered, so the fault would be two mistakes rather than one.
    """
    scenario = chat_with_messages(2, ALICE)

    inbound = make_inbound_message(
        message_id="msg-1",
        chat_id=CHAT_ID,
        sender=ALICE,
        text="how did NVDA do?",
        reply_to=None,
        received_at=START,
    )

    step = run(scenario.state, Incoming(message=inbound))

    acks: list[str] = []

    for one_effect in step.effects:
        if isinstance(one_effect, AckMessage):
            acks.append(one_effect.message_id)

    assert acks == ["msg-1"]


def test_a_new_message_is_acked_as_well_as_recorded() -> None:
    """The ordinary case: the ack is an effect, so it runs after the append rather than before.

    That ordering is the whole safety argument for at-least-once delivery. Acking first would turn
    a crash in the gap into a lost question instead of a duplicate the fold drops.
    """
    scenario = chat_with_messages(0, ALICE)

    inbound = make_inbound_message(
        message_id="msg-fresh",
        chat_id=CHAT_ID,
        sender=ALICE,
        text="what's the price of NVDA?",
        reply_to=None,
        received_at=START,
    )

    step = run(scenario.state, Incoming(message=inbound))

    assert event_types(step) == ["MessageReceived"]

    assert "AckMessage" in effect_types(step)

    assert "Debounce" in effect_types(step)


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


def test_a_bare_stop_phrase_with_two_live_requests_asks_which_one() -> None:
    """Nothing is cancelled on a guess: the sender named no request, so the sender is asked.

    The second ``PostIntended`` is the ack this scenario's hand-built log owes ``req-one`` and
    never posted. It is planned here whatever the burst says, so it belongs to the fixture rather
    than to this branch.
    """
    shared_ids = EventIds()

    ambiguous_state = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, ALICE, "and the last 5 years?", None),
            request_created_at(shared_ids, "req-one", 0, ALICE, "quick", frozenset(), None),
            request_created_at(shared_ids, "req-two", 1, ALICE, "quick", frozenset(), None),
            message_at(2, ALICE, "never mind", None),
        ]
    )

    step = run(
        ambiguous_state,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-2"),)),
    )

    assert event_types(step) == [
        "BurstCollected",
        "ClarificationAsked",
        "PostIntended",
        "PostIntended",
    ]

    asked = asked_clarifications(step)[0]

    assert asked.question == CANCEL_WHICH_QUESTION

    assert asked.user_id == ALICE

    assert asked.request_id is None


def test_asking_which_request_to_cancel_records_no_decision_and_cancels_nothing() -> None:
    """A question is not a decision, and the model is never asked to guess which one was meant."""
    shared_ids = EventIds()

    ambiguous_state = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, ALICE, "and the last 5 years?", None),
            request_created_at(shared_ids, "req-one", 0, ALICE, "quick", frozenset(), None),
            request_created_at(shared_ids, "req-two", 1, ALICE, "quick", frozenset(), None),
            message_at(2, ALICE, "never mind", None),
        ]
    )

    step = run(
        ambiguous_state,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-2"),)),
    )

    assert "IntakeDecided" not in event_types(step)

    assert "RequestCancelled" not in event_types(step)

    assert effects_of(step, RunIntakeModel) == []


def test_answering_a_cancel_clarification_reads_the_answer_without_the_stop_phrase() -> None:
    """A stop phrase carries no question, so folding it in would anchor a request to it.

    The question case still folds the original in, which is what keeps an unreadable request at
    its own arrival position; a cancel cannot, or the request it produces is acked out of turn.
    """
    shared_ids = EventIds()

    answering_state = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, ALICE, "and the last 5 years?", None),
            request_created_at(shared_ids, "req-one", 0, ALICE, "quick", frozenset(), None),
            request_created_at(shared_ids, "req-two", 1, ALICE, "quick", frozenset(), None),
            message_at(2, ALICE, "never mind", None),
            clarification_asked_at(shared_ids, ALICE, 2, CLARIFY_TIMEOUT_S, "cancel"),
            message_at(3, ALICE, "the NVDA one", None),
        ]
    )

    step = run(
        answering_state,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-3"),)),
    )

    assert "ClarificationAnswered" in event_types(step)

    reruns = effects_of(step, RunIntakeModel)

    assert len(reruns) == 1

    assert reruns[0].message_ids == (make_message_id("msg-3"),)

    assert make_message_id("msg-2") not in reruns[0].message_ids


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
            fell_back=False,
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
            fell_back=False,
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
            fell_back=False,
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
            fell_back=False,
        ),
    )

    created = step.events[1]

    assert isinstance(created, RequestCreated)

    assert created.request.depends_on == frozenset()

    folds_cleanly(state, step)


def test_an_answer_decision_from_a_sender_who_owes_nothing_is_treated_as_a_new_question() -> None:
    """An answer needs a question to answer, and this chat has asked none, so it is a question."""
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
            fell_back=False,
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


OLD_ENOUGH_S = DEFAULT_RESTART_THRESHOLD_S + 1.0

TICKER_CASES: list[tuple[tuple[str, ...], tuple[str, ...], str]] = [
    (("NVDA",), ("NVDA",), "steer"),
    (("NVDA", "AMD"), ("NVDA",), "steer"),
    (("NVDA", "AMD"), ("NVDA", "AMD"), "steer"),
    (("NVDA",), (), "steer"),
    (("NVDA",), ("NVDA", "AMD"), "restart"),
    (("NVDA",), ("AMD",), "restart"),
    ((), ("NVDA",), "restart"),
]

THRESHOLD_CASES: list[tuple[float, str]] = [
    (0.0, "restart"),
    (1.0, "restart"),
    (DEFAULT_RESTART_THRESHOLD_S - 0.001, "restart"),
    (DEFAULT_RESTART_THRESHOLD_S, "steer"),
    (DEFAULT_RESTART_THRESHOLD_S + 0.001, "steer"),
    (600.0, "steer"),
]


def amend_a_running_request(
    running_tickers: tuple[str, ...],
    amended_tickers: tuple[str, ...],
    offset_s: float,
    config: ActorConfig = CONFIG,
    running_cost_class: str = "quick",
    amended_cost_class: str = "quick",
) -> tuple[Scenario, Step]:
    """Amend one running request, and hand back the scenario and the step it came to."""
    scenario = chat_with_request_in(
        RequestState.RUNNING, tickers=running_tickers, cost_class=running_cost_class
    )

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(
            scenario,
            decision(
                "amend",
                target_request_id=scenario.request_id,
                tickers=amended_tickers,
                cost_class=amended_cost_class,
            ),
        ),
        offset_s=offset_s,
        config=config,
    )

    return (scenario, step)


COST_CLASS_CASES: list[tuple[str, str, str]] = [
    ("quick", "quick", "steer"),
    ("medium", "medium", "steer"),
    ("quick", "medium", "restart"),
    ("quick", "deep", "restart"),
    ("deep", "quick", "restart"),
]


@pytest.mark.parametrize(("running_cost", "amended_cost", "expected_mode"), COST_CLASS_CASES)
def test_a_running_request_is_steered_only_when_the_cost_class_is_unchanged(
    running_cost: str, amended_cost: str, expected_mode: str
) -> None:
    """A changed cost class restarts, because a run's budget is bound before its first turn.

    The worker reads the budget once from the starting class and a steer never re-reads it, so
    steering a quick run onto a deep question would answer it under the quick budget and breach it
    terminally: a budget failure is final, so the member would get an apology and no second
    attempt. The symbols and the age are held constant here, so the class is the only thing
    deciding. A lowered class restarts too, which is conservative rather than necessary.
    """
    _scenario, step = amend_a_running_request(
        ("NVDA",),
        ("NVDA",),
        OLD_ENOUGH_S,
        running_cost_class=running_cost,
        amended_cost_class=amended_cost,
    )

    amendment = only_amendment(step)

    assert amendment.mode == expected_mode


def only_amendment(step: Step) -> RequestAmended:
    """Return the one amendment a step decided, failing when it decided none or several."""
    amendments: list[RequestAmended] = []

    for one_event in step.events:
        if isinstance(one_event, RequestAmended):
            amendments.append(one_event)

    assert len(amendments) == 1

    return amendments[0]


@pytest.mark.parametrize(("running_tickers", "amended_tickers", "expected_mode"), TICKER_CASES)
def test_a_running_request_is_steered_only_when_the_tickers_are_a_subset(
    running_tickers: tuple[str, ...], amended_tickers: tuple[str, ...], expected_mode: str
) -> None:
    """The safety argument for steering: the run already fetched exactly these symbols.

    An added symbol is one the running worker holds nothing about, so a steered answer would be
    written as if the new symbol had been looked at. The run is old enough in every case here, so
    the symbols are the only thing deciding.
    """
    _scenario, step = amend_a_running_request(running_tickers, amended_tickers, OLD_ENOUGH_S)

    amendment = only_amendment(step)

    assert amendment.mode == expected_mode


@pytest.mark.parametrize(("offset_s", "expected_mode"), THRESHOLD_CASES)
def test_a_running_request_is_steered_only_once_its_run_is_old_enough(
    offset_s: float, expected_mode: str
) -> None:
    """A run younger than the threshold is cheap to throw away, so it is thrown away.

    The symbols are identical in every case here, so the age is the only thing deciding, and the
    threshold itself steers: the rule is "at least", not "more than".
    """
    _scenario, step = amend_a_running_request(("NVDA",), ("NVDA",), offset_s)

    amendment = only_amendment(step)

    assert amendment.mode == expected_mode


def test_the_default_threshold_is_the_number_the_spec_fixes() -> None:
    """Every other threshold test is relative to the constant, so only this holds the number itself.

    Spec section 8 names five seconds, and a deployment that configures nothing gets the default,
    so an edit to either would change what the bot does with nothing else failing.
    """
    spec_threshold_s = 5.0

    assert spec_threshold_s == DEFAULT_RESTART_THRESHOLD_S

    assert spec_threshold_s == CONFIG.restart_threshold_s

    default_config = ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig())

    assert spec_threshold_s == default_config.restart_threshold_s


def test_a_steered_run_is_steered_again_rather_than_restarted() -> None:
    """A steer does not restart the clock, so a second amendment measures the same run.

    It is the one path where the age and the revision have both already moved, and the run the
    second steer has to reach is the one the first left in flight.
    """
    scenario, steered = steered_chat()

    assert scenario.request_id is not None

    ack_step = run(steered, steered_input(scenario), offset_s=OLD_ENOUGH_S)

    acknowledged = folds_cleanly(steered, ack_step)

    step = run(
        acknowledged,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
        offset_s=OLD_ENOUGH_S + 1.0,
    )

    assert only_amendment(step).mode == "steer"

    steers = effects_of(step, SteerWorker)

    assert len(steers) == 1

    assert steers[0].revision == 3

    assert steers[0].worker_ids == (make_worker_id("wrk-one"),)

    assert effects_of(step, CancelWorkers) == []

    assert effects_of(step, RequestSlot) == []

    folded = folds_cleanly(acknowledged, step)

    assert folded.requests[scenario.request_id].state == RequestState.RUNNING

    assert folded.requests[scenario.request_id].revision == 3


def test_the_threshold_is_the_configured_one_and_not_a_number_in_the_code() -> None:
    """A deployment that raises the threshold must really get the longer wait it asked for."""
    patient = ActorConfig(
        intake=IntakeConfig(),
        outbox=OutboxConfig(ack_wait_s=ACK_WAIT_S, status_after_s=5.0),
        max_attempts=DEFAULT_MAX_ATTEMPTS,
        restart_threshold_s=60.0,
    )

    _scenario, step = amend_a_running_request(("NVDA",), ("NVDA",), 30.0, patient)

    assert only_amendment(step).mode == "restart"

    _later_scenario, later_step = amend_a_running_request(("NVDA",), ("NVDA",), 90.0, patient)

    assert only_amendment(later_step).mode == "steer"


def test_a_steer_hands_the_new_spec_to_the_running_worker_and_cancels_nothing() -> None:
    """The run keeps going, so nothing is cancelled and no second slot is asked for."""
    scenario, step = amend_a_running_request(("NVDA",), ("NVDA",), OLD_ENOUGH_S)

    assert scenario.request_id is not None

    steers = effects_of(step, SteerWorker)

    assert len(steers) == 1

    only_steer = steers[0]

    assert only_steer.request_id == scenario.request_id

    assert only_steer.worker_ids == (make_worker_id("wrk-one"),)

    assert only_steer.revision == 2

    assert only_steer.spec.question == "and over the last 5 years?"

    assert only_steer.spec.tickers == ("NVDA",)

    assert effects_of(step, CancelWorkers) == []

    assert effects_of(step, RequestSlot) == []


def test_a_steered_request_keeps_running_at_the_new_revision() -> None:
    """A steer is the one amendment that leaves the work in flight, so the fold must agree."""
    scenario, step = amend_a_running_request(("NVDA",), ("NVDA",), OLD_ENOUGH_S)

    assert scenario.request_id is not None

    folded = folds_cleanly(scenario.state, step)

    steered = folded.requests[scenario.request_id]

    assert steered.state == RequestState.RUNNING

    assert steered.revision == 2

    assert steered.active_workers == frozenset([make_worker_id("wrk-one")])


def test_a_restart_of_a_running_request_still_cancels_and_requeues() -> None:
    """The other half of the choice, pinned on the ticker reason rather than on the age."""
    scenario, step = amend_a_running_request(("NVDA",), ("NVDA", "AMD"), OLD_ENOUGH_S)

    assert scenario.request_id is not None

    assert effects_of(step, SteerWorker) == []

    cancellations = effects_of(step, CancelWorkers)

    assert len(cancellations) == 1

    assert cancellations[0].worker_ids == (make_worker_id("wrk-one"),)

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.QUEUED


def test_a_steer_reaches_every_hedged_worker_in_sorted_order() -> None:
    """Both halves of a hedged pair are on the old question, so both have to be told.

    The order is pinned for the same reason ``CancelWorkers`` pins it: ``active_workers`` is a
    frozenset, and an effect is a value a replay has to reproduce exactly.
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

    step = run(
        hedged,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
        offset_s=OLD_ENOUGH_S,
    )

    steers = effects_of(step, SteerWorker)

    assert len(steers) == 1

    assert steers[0].worker_ids == (
        make_worker_id("wrk-aaa-hedge"),
        make_worker_id("wrk-bbb-hedge"),
        make_worker_id("wrk-one"),
    )


def test_a_hedge_that_starts_later_is_what_the_age_is_measured_from() -> None:
    """``started_at`` is the latest start, so the pair is one run and the newer start rules.

    The first worker started at the scenario's own start and the hedge thirty seconds later, so an
    amendment at thirty-two seconds is two seconds into the run the chat is actually waiting on.
    """
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    hedge_step = run(
        scenario.state,
        SlotGranted(
            request_id=scenario.request_id,
            worker_id=make_worker_id("wrk-hedge"),
            hedge=True,
        ),
        offset_s=30.0,
    )

    hedged = folds_cleanly(scenario.state, hedge_step)

    step = run(
        hedged,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
        offset_s=32.0,
    )

    assert only_amendment(step).mode == "restart"


@pytest.mark.parametrize("offset_s", [0.0, OLD_ENOUGH_S, 600.0])
def test_an_amendment_to_ready_work_restarts_however_old_the_run_was(offset_s: float) -> None:
    """A ready request holds an answer and no worker: there is no run left for a steer to reach."""
    scenario = chat_with_request_in(RequestState.READY)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
        offset_s=offset_s,
    )

    assert only_amendment(step).mode == "restart"

    assert effects_of(step, SteerWorker) == []


@pytest.mark.parametrize("target_state", [RequestState.WAITING, RequestState.QUEUED])
def test_an_amendment_before_a_worker_starts_never_steers(target_state: RequestState) -> None:
    """There is no run to steer before one starts, whatever the symbols and the clock say."""
    if target_state == RequestState.WAITING:
        scenario = chat_with_a_waiting_request(RequestState.QUEUED)
    else:
        scenario = chat_with_request_in(RequestState.QUEUED)

    assert scenario.request_id is not None

    step = run(
        scenario.state,
        resolved(scenario, decision("amend", target_request_id=scenario.request_id)),
        offset_s=600.0,
    )

    assert only_amendment(step).mode == "in_place"

    assert effects_of(step, SteerWorker) == []


def steered_input(
    scenario: Scenario, revision: int = 2, worker: str = "wrk-one"
) -> WorkerSteeredInput:
    """Return one worker's acknowledgement that it has applied a steer."""
    assert scenario.request_id is not None

    built = WorkerSteeredInput(
        request_id=scenario.request_id,
        revision=make_revision(revision),
        worker_id=make_worker_id(worker),
    )

    return built


def steered_chat() -> tuple[Scenario, ChatState]:
    """Return a chat whose one request has been steered to revision 2 and is still running."""
    scenario, step = amend_a_running_request(("NVDA",), ("NVDA",), OLD_ENOUGH_S)

    steered = folds_cleanly(scenario.state, step)

    return (scenario, steered)


def test_a_worker_that_applied_a_steer_is_recorded_against_the_revision_it_took() -> None:
    """The acknowledgement is what tells a steer that landed from one the worker never read."""
    scenario, steered = steered_chat()

    assert scenario.request_id is not None

    step = run(steered, steered_input(scenario), offset_s=OLD_ENOUGH_S + 1.0)

    assert event_types(step) == ["WorkerSteered"]

    recorded = step.events[0]

    assert isinstance(recorded, WorkerSteered)

    assert recorded.request_id == scenario.request_id

    assert recorded.revision == 2

    assert recorded.worker_id == make_worker_id("wrk-one")

    folded = folds_cleanly(steered, step)

    assert folded.requests[scenario.request_id].state == RequestState.RUNNING

    assert folded.requests[scenario.request_id].revision == 2


FINAL_FAILURE_REASONS: list[FailureReason] = [
    "bad_request",
    "internal",
    "budget_turns",
    "budget_tokens",
    "budget_wall",
]


@pytest.mark.parametrize("reason", FINAL_FAILURE_REASONS)
def test_a_steered_run_that_gives_up_on_the_old_revision_does_not_end_the_request(
    reason: FailureReason,
) -> None:
    """A steer keeps the run, so the run can give up on a question the chat has moved off.

    Ending the request there would apologise for a revision nobody ever attempted. The reason is
    one no retry could survive, which is exactly the case the budget alone would send to FAILED.
    """
    scenario, steered = steered_chat()

    assert scenario.request_id is not None

    errored = WorkerErrored(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-one"),
        attempt=1,
        reason=reason,
        retry_after=None,
    )

    step = run(steered, errored, offset_s=OLD_ENOUGH_S + 1.0)

    assert event_types(step) == ["WorkerFailed"], "the chat said something about a dead revision"

    failure = step.events[0]

    assert isinstance(failure, WorkerFailed)

    assert failure.will_retry is True

    folded = folds_cleanly(steered, step)

    assert folded.requests[scenario.request_id].state == RequestState.QUEUED

    assert folded.requests[scenario.request_id].revision == 2

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].delay_s == backoff_delay_s(1), "the forced retry was granted a slot at once"


def test_a_running_run_that_gives_up_on_the_current_revision_still_ends_the_request() -> None:
    """The fence is on the revision alone, so a final failure of the live question still fails."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    errored = WorkerErrored(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-one"),
        attempt=1,
        reason="bad_request",
        retry_after=None,
    )

    step = run(scenario.state, errored)

    failure = step.events[0]

    assert isinstance(failure, WorkerFailed)

    assert failure.will_retry is False

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == RequestState.FAILED


def test_a_steered_run_that_gives_up_past_the_budget_is_still_run_again() -> None:
    """The amended question has never been attempted, so the old run's spent budget cannot end it.

    A request whose attempts are all gone would otherwise be apologised for at a revision no
    worker ever saw, which is the same hole from the budget's side rather than the reason's.
    """
    scenario, steered = steered_chat()

    assert scenario.request_id is not None

    spent = ActorConfig(
        intake=IntakeConfig(),
        outbox=OutboxConfig(ack_wait_s=ACK_WAIT_S, status_after_s=5.0),
        max_attempts=1,
    )

    errored = WorkerErrored(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-one"),
        attempt=1,
        reason="timeout",
        retry_after=None,
    )

    step = run(steered, errored, offset_s=OLD_ENOUGH_S + 1.0, config=spent)

    folded = folds_cleanly(steered, step)

    assert folded.requests[scenario.request_id].state == RequestState.QUEUED


def test_an_acknowledgement_for_a_request_this_chat_never_created_does_nothing() -> None:
    """A steer acknowledged for a request the chat does not hold is dropped, not appended."""
    _scenario, steered = steered_chat()

    unknown = WorkerSteeredInput(
        request_id=make_request_id("req-not-here"),
        revision=make_revision(2),
        worker_id=make_worker_id("wrk-one"),
    )

    step = run(steered, unknown, offset_s=OLD_ENOUGH_S + 1.0)

    assert event_types(step) == []


def test_an_acknowledgement_from_a_worker_that_is_no_longer_live_does_nothing() -> None:
    """A run cancelled while its acknowledgement was in flight has nothing left to record."""
    scenario, steered = steered_chat()

    assert scenario.request_id is not None

    cancel_step = run(
        steered,
        resolved(scenario, decision("cancel", target_request_id=scenario.request_id, question="")),
        offset_s=OLD_ENOUGH_S,
    )

    cancelled = folds_cleanly(steered, cancel_step)

    step = run(cancelled, steered_input(scenario), offset_s=OLD_ENOUGH_S + 1.0)

    assert event_types(step) == []


def test_an_acknowledgement_naming_a_worker_this_request_never_had_does_nothing() -> None:
    """A worker id the request is not tracking is a report the state machine would ignore anyway."""
    scenario, steered = steered_chat()

    step = run(
        steered, steered_input(scenario, worker="wrk-never-started"), offset_s=OLD_ENOUGH_S + 1.0
    )

    assert event_types(step) == []


def test_an_acknowledgement_at_a_revision_the_chat_has_moved_off_does_nothing() -> None:
    """A second amendment landed first, so the worker is acknowledging a question already gone."""
    scenario, steered = steered_chat()

    step = run(steered, steered_input(scenario, revision=1), offset_s=OLD_ENOUGH_S + 1.0)

    assert event_types(step) == []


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
        records.append(
            make_tool_call_record(
                tool="get_quote", args_hash="a" * 16, cache_hit=False, as_of_bucket=0
            )
        )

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

    assert slots[0].delay_s == backoff_delay_s(1)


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

    assert slots[0].delay_s != backoff_delay_s(1), "the table was used where a wait was given"


def test_the_backoff_table_doubles_from_one_second() -> None:
    """The three waits are the ones the part names, in the order the attempts spend them."""
    assert RETRY_BACKOFF_SECONDS == (1.0, 2.0, 4.0)


@pytest.mark.parametrize(
    ("attempt", "delay_s"),
    [(1, 1.0), (2, 2.0), (3, 4.0)],
)
def test_the_backoff_of_each_attempt_is_exact(attempt: int, delay_s: float) -> None:
    """Indexed by the attempt that failed, counted from one."""
    assert backoff_delay_s(attempt) == delay_s


OUT_OF_TABLE_CASES: list[tuple[int, float]] = [
    (0, 1.0),
    (4, 4.0),
    (99, 4.0),
]


@pytest.mark.parametrize(("attempt", "expected_delay_s"), OUT_OF_TABLE_CASES)
def test_an_attempt_outside_the_table_takes_its_nearest_entry(
    attempt: int, expected_delay_s: float
) -> None:
    """A fence or a hedge can produce a retry past the budget, and it still has to wait.

    Each case names the entry it must clamp to, rather than only that *some* entry comes back.
    The weaker form could not fail: inverting either clamp left it green, because an inverted
    clamp still returns a member of the table.
    """
    delay_s = backoff_delay_s(attempt)

    assert delay_s == expected_delay_s


@pytest.mark.parametrize(
    ("attempt", "delay_s"),
    [(1, 1.0), (2, 2.0)],
)
def test_a_retry_the_platform_said_nothing_about_waits_the_table(
    attempt: int, delay_s: float
) -> None:
    """A provider that gave no guidance is backed off rather than retried at once."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    errored = WorkerErrored(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-one"),
        attempt=attempt,
        reason="server_error",
        retry_after=None,
    )

    step = run(scenario.state, errored)

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].delay_s == delay_s


def test_a_platform_asking_for_a_negative_wait_is_floored_at_none() -> None:
    """A delay the scheduler would refuse to sleep must not stop the whole chat."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    step = run(scenario.state, errored_for(scenario, retry_after=-5.0))

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].delay_s == 0.0


def test_a_platform_asking_for_no_wait_at_all_is_taken_at_its_word() -> None:
    """Zero is a wait the platform named, so the table does not overrule it."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    step = run(scenario.state, errored_for(scenario, retry_after=0.0))

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].delay_s == 0.0


@pytest.mark.parametrize("reason", ["budget_turns", "budget_tokens", "budget_wall"])
def test_no_budget_reason_is_retryable(reason: FailureReason) -> None:
    """A retried breach would spend the same budget again and apologise three times slower."""
    assert reason not in RETRYABLE_FAILURE_REASONS


def test_the_retryable_set_is_the_three_the_part_names() -> None:
    """Rate limit, server error and timeout: everything else in the taxonomy is final."""
    expected = frozenset(["rate_limited", "server_error", "timeout"])

    missing = expected - RETRYABLE_FAILURE_REASONS

    extra = RETRYABLE_FAILURE_REASONS - expected

    assert missing == frozenset(), f"these reasons are no longer retried: {missing}"

    assert extra == frozenset(), f"these reasons are retried and should not be: {extra}"


def test_a_stale_budget_breach_is_requeued_and_waits_its_attempts_backoff() -> None:
    """The amended question has never been tried, so a spent budget cannot end it — but it waits.

    This is the revision fence of part 6.3 meeting this part's backoff: the retry the fence forces
    is still a retry, so it is delayed like any other rather than granted a slot at once.
    """
    scenario, steered = steered_chat()

    assert scenario.request_id is not None

    errored = WorkerErrored(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-one"),
        attempt=2,
        reason="budget_wall",
        retry_after=None,
    )

    step = run(steered, errored, offset_s=OLD_ENOUGH_S + 1.0)

    failure = step.events[0]

    assert isinstance(failure, WorkerFailed)

    assert failure.will_retry is True

    folded = folds_cleanly(steered, step)

    assert folded.requests[scenario.request_id].state == RequestState.QUEUED

    slots = effects_of(step, RequestSlot)

    assert len(slots) == 1

    assert slots[0].delay_s == backoff_delay_s(2)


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


TERMINAL_STATES_A_FAILURE_CAN_ARRIVE_AT = [
    RequestState.CANCELLED,
    RequestState.FAILED,
    RequestState.POSTED,
]


@pytest.mark.parametrize("terminal_state", TERMINAL_STATES_A_FAILURE_CAN_ARRIVE_AT)
def test_a_failure_for_a_request_that_has_already_finished_appends_nothing(
    terminal_state: RequestState,
) -> None:
    """A late failure for a finished request is absorbed by the fold, so appending it is noise.

    The state machine already drops a report from a worker the request no longer tracks, and a
    terminal request tracks none, so the event changed nothing except the chat's version. A FAILED
    request may still be owed its apology, which `plan` decides independently, so this holds the
    failure event itself absent rather than the whole step empty. The guard is keyed on the request
    being finished rather than on the worker being live, deliberately: a
    stale failure on a request that is **still running** must still be read, because part 6.3 turns
    it into a retry rather than an ending, and a liveness-keyed guard would swallow it.
    """
    scenario = chat_with_request_in(terminal_state)

    assert scenario.request_id is not None

    step = run(scenario.state, errored_for(scenario))

    assert "WorkerFailed" not in event_types(step), (
        "a finished request was given a second failure event"
    )

    assert effects_of(step, RequestSlot) == []

    folded = folds_cleanly(scenario.state, step)

    assert folded.requests[scenario.request_id].state == terminal_state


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


def test_the_input_strategy_draws_every_shape_the_union_holds() -> None:
    """An input nobody taught the strategy would leave every property below drawing one fewer.

    The union is the source of truth, and the strategy is held to its *size*: a kind whose name
    the draw does not answer raises there, so the count is the whole of what can drift.
    """
    union_members = list(get_args(ActorInput.__value__))

    assert len(INPUT_KINDS) == len(union_members)

    assert len(INPUT_KINDS) == len(set(INPUT_KINDS))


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

STEERABLE_TICKERS = ("NVDA",)
"""An amendment naming exactly what the running request already named, so symbols never stop it."""

RESTARTING_TICKERS = ("NVDA", "AMD")
"""An amendment naming a symbol the running request did not, which no run can be steered onto."""

RESTART_REASONS = ("new_ticker", "young_run")
"""The two independent reasons a running request is restarted rather than steered."""

YOUNG_RUN_OFFSETS_IN_SECONDS = [0.0, 0.5, 1.0, 3.0]
"""Times at which a run started at the scenario's own start is younger than the threshold."""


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

        amended_tickers = RESTARTING_TICKERS

        if running_state == RequestState.RUNNING:
            restart_reason = draw(st.sampled_from(RESTART_REASONS))

            if restart_reason == "young_run":
                amended_tickers = STEERABLE_TICKERS

                offset_s = draw(st.sampled_from(YOUNG_RUN_OFFSETS_IN_SECONDS))

        built = decision(
            "amend",
            target_request_id=scenario.request_id,
            cost_class=cost_class,
            tickers=amended_tickers,
        )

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


MAX_DRIVER_INPUTS = 40

DRIVER_STEP_SECONDS = 1.0

RUNNING_TICKER_SETS = [("NVDA",), ("NVDA", "AMD")]

AMENDED_TICKER_SETS = [("NVDA",), ("NVDA", "AMD"), ("NVDA", "TSM"), ()]

AMEND_OFFSETS_IN_SECONDS = [0.0, 1.0, 3.0, 5.0, 30.0, 600.0]


@dataclass(frozen=True)
class DrivenRun:
    """One played-out amendment: the state it started from and every step it came to.

    ``stale_endings`` is what the fences caught: an answer thrown away, or a failure the chat
    refused to end the request on. Both are a run finishing at a revision the chat has left.
    """

    start: ChatState

    steps: tuple[Step, ...]

    stale_endings: tuple[Event, ...]

    answers: tuple[PostIntended, ...]


def _driven_worker_reported(effect: StartWorker) -> WorkerReported:
    """Return the report the worker one ``StartWorker`` names would hand back.

    The answer names the question and the revision it was written against, so a post carrying one
    run's words under another run's stamp is legible rather than invisible.

    Args:
        effect: The start the step decided.

    Returns:
        A report at the revision that worker was started on, which is what a worker that was
        never steered says.
    """
    written_answer = answer_for(effect.spec.question, effect.revision)

    built = WorkerReported(
        request_id=effect.request_id,
        revision=effect.revision,
        worker_id=effect.worker_id,
        attempt=effect.attempt,
        answer=written_answer,
        model_call_id=None,
        tool_calls=(),
    )

    return built


def _stale_worker_reported(scenario: Scenario, spec: RequestSpec) -> WorkerReported:
    """Return the revision 1 answer the run that was already going goes on to give.

    Args:
        scenario: The chat the run belongs to.
        spec: The spec that run was started on, whose question its words quote.

    Returns:
        A report at revision 1 from the worker the scenario started.
    """
    assert scenario.request_id is not None

    written_answer = answer_for(spec.question, make_revision(1))

    built = WorkerReported(
        request_id=scenario.request_id,
        revision=make_revision(1),
        worker_id=make_worker_id("wrk-one"),
        attempt=1,
        answer=written_answer,
        model_call_id=None,
        tool_calls=(),
    )

    return built


def drive(state: ChatState, seeds: tuple[ActorInput, ...], offset_s: float) -> DrivenRun:
    """Play some inputs and everything they lead to, until the chat asks for nothing more.

    It is the actor's effect loop with the asynchrony taken out: a slot asked for is granted, a
    worker started reports at the revision it was started on, and each step is a second later than
    the one before so a release deadline can come due. No worker here ever reads a steer, which is
    what makes every run's answer stale once an amendment has landed.

    Args:
        state: The chat to start from.
        seeds: The inputs to play first, in order.
        offset_s: How far past the scenario's start the first step is decided.

    Returns:
        The run, with every step and the discards and answers it produced.
    """
    pending: list[ActorInput] = []

    for one_seed in seeds:
        pending.append(one_seed)

    step_request_id = state.request_order[0]

    collected: list[Step] = []

    stale_endings: list[Event] = []

    answers: list[PostIntended] = []

    current = state

    worker_number = 0

    played = 0

    while len(pending) > 0 and played < MAX_DRIVER_INPUTS:
        one_input = pending.pop(0)

        elapsed_s = played * DRIVER_STEP_SECONDS

        step_offset_s = offset_s + elapsed_s

        step = run(current, one_input, offset_s=step_offset_s)

        played = played + 1

        collected.append(step)

        standing_revision = current.requests[step_request_id].revision

        for one_event in step.events:
            if isinstance(one_event, ResultDiscarded) and one_event.revision < standing_revision:
                stale_endings.append(one_event)

            failure_was_fenced = (
                isinstance(one_event, WorkerFailed)
                and one_event.revision < standing_revision
                and one_event.will_retry
            )

            if failure_was_fenced:
                stale_endings.append(one_event)

            if isinstance(one_event, PostIntended) and one_event.part in ANSWERING_PARTS:
                answers.append(one_event)

        current = folds_cleanly(current, step)

        for one_effect in step.effects:
            if isinstance(one_effect, RequestSlot):
                worker_number = worker_number + 1

                pending.append(
                    SlotGranted(
                        request_id=one_effect.request_id,
                        worker_id=make_worker_id(f"wrk-driven-{worker_number}"),
                        hedge=False,
                    )
                )

            if isinstance(one_effect, StartWorker):
                pending.append(_driven_worker_reported(one_effect))

    driven = DrivenRun(
        start=state,
        steps=tuple(collected),
        stale_endings=tuple(stale_endings),
        answers=tuple(answers),
    )

    return driven


@st.composite
def draw_stale_result_case(draw: st.DrawFn) -> tuple[ChatState, tuple[ActorInput, ...], float]:
    """Draw an amendment to a running worker that is bound to leave a stale answer behind.

    It lands on both sides of both halves of the rule — the symbols are sometimes a subset and
    sometimes not, the run sometimes older than the threshold and sometimes younger — so some
    examples steer and some restart. The run that was already going then ends at revision 1 either
    way, because it is given no chance to read a steer: sometimes with an answer, sometimes by
    giving up for a reason no retry could survive.
    """
    running_tickers = draw(st.sampled_from(RUNNING_TICKER_SETS))

    amended_tickers = draw(st.sampled_from(AMENDED_TICKER_SETS))

    cost_class = draw(st.sampled_from(QUEUEING_COST_CLASSES))

    offset_s = draw(st.sampled_from(AMEND_OFFSETS_IN_SECONDS))

    scenario = chat_with_request_in(
        RequestState.RUNNING, cost_class=cost_class, tickers=running_tickers
    )

    assert scenario.request_id is not None

    built = decision(
        "amend",
        target_request_id=scenario.request_id,
        cost_class=cost_class,
        tickers=amended_tickers,
    )

    running_spec = scenario.state.requests[scenario.request_id].spec

    old_run_ends: ActorInput = _stale_worker_reported(scenario, running_spec)

    old_run_gives_up = draw(st.booleans())

    if old_run_gives_up:
        old_run_ends = WorkerErrored(
            request_id=scenario.request_id,
            revision=make_revision(1),
            worker_id=make_worker_id("wrk-one"),
            attempt=1,
            reason=draw(st.sampled_from(FINAL_FAILURE_REASONS)),
            retry_after=None,
        )

    seeds: tuple[ActorInput, ...] = (resolved(scenario, built), old_run_ends)

    return (scenario.state, seeds, offset_s)


@slow_property
@given(drawn=draw_stale_result_case())
def test_no_answer_at_an_old_revision_ever_posts(
    drawn: tuple[ChatState, tuple[ActorInput, ...], float],
) -> None:
    """The guarantee this part exists for: the chat never states an answer it has moved off.

    The stamp and the words are checked separately. A post's revision must be the one its request
    stood at when the post was decided, which is spec section 11's invariant 2; and the words must
    be the ones a worker wrote for *that* question at *that* revision, because a current stamp on
    an old run's text is what a stamp check alone cannot see. Every driven answer names its own
    question and revision, which is what makes the second check able to fail.
    """
    state, seeds, offset_s = drawn

    driven = drive(state, seeds, offset_s)

    current = state

    for one_step in driven.steps:
        for one_event in one_step.events:
            post_says_something_about_a_request = (
                isinstance(one_event, PostIntended) and one_event.part in ANSWERING_PARTS
            )

            if post_says_something_about_a_request:
                assert isinstance(one_event, PostIntended)

                request_id = one_event.request_id

                assert request_id is not None

                standing_revision = current.requests[request_id].revision

                assert one_event.revision == standing_revision, (
                    f"a {one_event.part} post for {request_id} was decided at revision "
                    f"{one_event.revision} while the request stood at {standing_revision}"
                )

                post_carries_an_answer = (
                    one_event.part == "full" and one_event.chunk_index == FIRST_CHUNK_INDEX
                )

                if post_carries_an_answer:
                    standing_question = current.requests[request_id].spec.question

                    posted_revision = one_event.revision

                    assert posted_revision is not None

                    expected_words = answer_for(standing_question, posted_revision)

                    posted = one_event.payload

                    assert isinstance(posted, OutgoingPost)

                    assert expected_words in posted.text, (
                        f"the answer posted for {request_id} at revision {one_event.revision} "
                        f"carries the words of another question or another revision: "
                        f"{posted.text!r}"
                    )

            current = current.apply(one_event)


@slow_property
@given(drawn=draw_stale_result_case())
def test_the_stale_result_strategy_really_leaves_a_stale_answer_behind(
    drawn: tuple[ChatState, tuple[ActorInput, ...], float],
) -> None:
    """The property beside this one is worthless if nothing it draws is ever stale.

    Every example must fence exactly one revision 1 ending — a discarded answer, or a failure the
    chat refused to end the request on — and must still answer exactly once at revision 2. A
    strategy that stopped reaching the case fails here rather than leaving the property checking
    posts that were never in danger.
    """
    state, seeds, offset_s = drawn

    driven = drive(state, seeds, offset_s)

    assert len(driven.stale_endings) == 1, (
        f"this example fenced nothing, so nothing was ever stale: {driven.stale_endings}"
    )

    full_answers: list[PostIntended] = []

    for one_answer in driven.answers:
        if one_answer.part == "full":
            full_answers.append(one_answer)

    assert len(full_answers) == 1, "the chat did not end up answering exactly once"

    assert full_answers[0].revision == 2


CLARIFY_TIMEOUT_S = 90.0
"""The window these tests configure, deliberately not the default.

Equal to ``DEFAULT_CLARIFY_TIMEOUT_S`` it would not show that the field is read at all, so an
implementation that ignored the config and used the module constant would pass every one of them.
"""

CLARIFY_CONFIG = ActorConfig(
    intake=IntakeConfig(),
    outbox=OutboxConfig(ack_wait_s=ACK_WAIT_S, status_after_s=5.0),
    max_attempts=DEFAULT_MAX_ATTEMPTS,
    clarify_timeout_s=CLARIFY_TIMEOUT_S,
)

A_CLARIFYING_QUESTION = "Which one do you mean?"

ANOTHER_CLARIFYING_QUESTION = "Which of your questions do you mean?"

ANSWER_MESSAGE_ID = "msg-answer"

BOBS_MESSAGE_ID = "msg-bob"

MAX_SPIN_STEPS = 20

EXPECTED_SPIN_STEPS = 2


@dataclass
class ClarifyChat:
    """A chat part way through a clarification, and the id generator its next step must use.

    The generator is held because a clarification's post key is its own event's id: ``run`` builds
    a fresh generator per call, so two steps that each took the first id would collide on a key the
    fold refuses. That is the harness, not the chat — one actor has one generator for its life.
    """

    state: ChatState

    scenario: Scenario

    ids: SeededIdGen


def advance(chat: ClarifyChat, actor_input: ActorInput, offset_s: float = 0.0) -> Step:
    """Decide one input against a chat, fold what it decided back in, and hand back the step."""
    now = START + timedelta(seconds=offset_s)

    step = decide(chat.state, actor_input, now, CLARIFY_CONFIG, chat.ids, NO_DELIVERY_RUNNING)

    chat.state = folds_cleanly(chat.state, step)

    return step


def clarify_of(question_text: str, message_id: str) -> IntakeResolved:
    """Return the classifier answering that it could not tell what one message meant."""
    input_value = IntakeResolved(
        message_ids=(make_message_id(message_id),),
        decision=Clarify(question_text=question_text, about="question"),
        model_call_id=make_model_call_id("mc_0001_00000000"),
        fell_back=False,
    )

    return input_value


def clarify_posts(step: Step) -> list[PostIntended]:
    """Return every clarification post the step wrote down, in order."""
    found: list[PostIntended] = []

    for one_event in step.events:
        if isinstance(one_event, PostIntended) and one_event.part == "clarify":
            found.append(one_event)

    return found


def asked_clarifications(step: Step) -> list[ClarificationAsked]:
    """Return every question the step put to a member, in order."""
    found: list[ClarificationAsked] = []

    for one_event in step.events:
        if isinstance(one_event, ClarificationAsked):
            found.append(one_event)

    return found


def chat_with_an_open_question() -> ClarifyChat:
    """Return a chat in which alice has been asked about her second message and not answered.

    It is reached by deciding the clarification rather than by scripting the state, so the open
    question and its post are exactly what the actor would really have written down.
    """
    scenario = chat_with_messages(2, ALICE)

    chat = ClarifyChat(state=scenario.state, scenario=scenario, ids=SeededIdGen(SEED))

    advance(chat, clarify_of(A_CLARIFYING_QUESTION, scenario.message_ids[1]))

    return chat


def test_a_clarify_resolution_asks_the_sender_and_records_no_intake_decision() -> None:
    """There is no decision to record, so the log carries the question in its place."""
    scenario = chat_with_messages(2, ALICE)

    chat = ClarifyChat(state=scenario.state, scenario=scenario, ids=SeededIdGen(SEED))

    step = advance(chat, clarify_of(A_CLARIFYING_QUESTION, scenario.message_ids[1]))

    assert event_types(step) == ["ClarificationAsked", "PostIntended"]

    asked = asked_clarifications(step)[0]

    assert asked.user_id == ALICE

    assert asked.request_id is None

    assert asked.message_ids == (chat.scenario.message_ids[1],)

    assert asked.question == A_CLARIFYING_QUESTION

    assert asked.expires_at == START + timedelta(seconds=CLARIFY_TIMEOUT_S)


def test_a_question_the_model_asked_names_the_call_that_asked_it() -> None:
    """A clarification is a model output, and nothing else in the log links it to its call."""
    scenario = chat_with_messages(2, ALICE)

    chat = ClarifyChat(state=scenario.state, scenario=scenario, ids=SeededIdGen(SEED))

    step = advance(chat, clarify_of(A_CLARIFYING_QUESTION, scenario.message_ids[1]))

    asked = asked_clarifications(step)[0]

    assert asked.model_call_id == make_model_call_id("mc_0001_00000000")


def test_a_question_a_rule_asked_names_no_call() -> None:
    """The rules spend nothing, so a call id on one would point at a call that never happened."""
    shared_ids = EventIds()

    ambiguous_state = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, ALICE, "and the last 5 years?", None),
            request_created_at(shared_ids, "req-one", 0, ALICE, "quick", frozenset(), None),
            request_created_at(shared_ids, "req-two", 1, ALICE, "quick", frozenset(), None),
            message_at(2, ALICE, "never mind", None),
        ]
    )

    step = run(
        ambiguous_state,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-2"),)),
    )

    asked = asked_clarifications(step)[0]

    assert asked.model_call_id is None

    assert asked.about == "cancel"


def test_the_question_is_posted_quoting_the_message_it_is_about() -> None:
    """A clarification with no quote reads as a non sequitur in a chat with four threads in it."""
    scenario = chat_with_messages(2, ALICE)

    chat = ClarifyChat(state=scenario.state, scenario=scenario, ids=SeededIdGen(SEED))

    step = advance(chat, clarify_of(A_CLARIFYING_QUESTION, scenario.message_ids[1]))

    asked = asked_clarifications(step)[0]

    posted = clarify_posts(step)

    assert len(posted) == 1

    assert posted[0].post_key == clarify_post_key(asked.event_id)

    assert posted[0].request_id is None

    assert posted[0].revision is None

    payload = posted[0].payload

    assert isinstance(payload, OutgoingPost)

    assert payload.text == A_CLARIFYING_QUESTION

    assert payload.reply_to == scenario.message_ids[1]

    assert posted[0].post_key in chat.state.pending_posts


def test_asking_settles_the_messages_it_is_about() -> None:
    """Nothing else ever would if the question ran out, and a later ack would wait for ever."""
    chat = chat_with_an_open_question()

    assert chat.scenario.message_ids[1] in chat.state.settled_messages

    assert chat.scenario.message_ids[0] not in chat.state.settled_messages


def test_a_second_question_to_a_member_who_owes_an_answer_is_refused() -> None:
    """One open question per member.

    Two bursts from one sender can be in the model at once, which is the only way this arm is
    reached. The second is dropped: the fold raises on a second question, so a step that decided
    one would kill the chat.
    """
    chat = chat_with_an_open_question()

    second = IntakeResolved(
        message_ids=(chat.scenario.message_ids[0],),
        decision=Clarify(question_text=ANOTHER_CLARIFYING_QUESTION, about="question"),
        model_call_id=make_model_call_id("mc_0001_00000001"),
        fell_back=False,
    )

    step = advance(chat, second)

    assert asked_clarifications(step) == []

    assert clarify_posts(step) == []

    assert len(chat.state.open_questions) == 1


def test_the_first_question_stands_rather_than_being_replaced() -> None:
    """Refused and replaced are different behaviours, and only one of them is right.

    The second question is about a different message, so a replacement would show up in the open
    question's own ``message_ids``: equality to what was already there is what tells them apart.
    """
    chat = chat_with_an_open_question()

    before = chat.state.open_questions[make_user_id(ALICE)]

    second = IntakeResolved(
        message_ids=(chat.scenario.message_ids[0],),
        decision=Clarify(question_text=ANOTHER_CLARIFYING_QUESTION, about="question"),
        model_call_id=None,
        fell_back=False,
    )

    advance(chat, second)

    after = chat.state.open_questions[make_user_id(ALICE)]

    assert after == before

    assert after.message_ids == (chat.scenario.message_ids[1],)


def two_open_questions() -> ClarifyChat:
    """Return a chat in which bob and then alice have each been asked something.

    Bob is asked first on purpose: ``open_questions`` keeps insertion order, so a chat that asked
    alice first could not tell an expiry order that is sorted from one that is merely the order
    the questions were asked in.
    """
    scenario = chat_with_messages(2, ALICE)

    chat = ClarifyChat(state=scenario.state, scenario=scenario, ids=SeededIdGen(SEED))

    bobs_message = make_inbound_message(
        message_id=BOBS_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=BOB,
        text="that one",
        reply_to=None,
        received_at=START,
    )

    advance(chat, Incoming(message=bobs_message))

    advance(chat, clarify_of(A_CLARIFYING_QUESTION, BOBS_MESSAGE_ID))

    advance(chat, clarify_of(A_CLARIFYING_QUESTION, scenario.message_ids[1]))

    return chat


def test_a_question_to_another_member_is_asked_while_one_is_open() -> None:
    """The cap is one per member, not one per chat: two people can each be mid-question."""
    chat = two_open_questions()

    assert len(chat.state.open_questions) == 2

    assert make_user_id(BOB) in chat.state.open_questions

    assert make_user_id(ALICE) in chat.state.open_questions

    asked_in_order: list[str] = []

    for one_user_id in chat.state.open_questions:
        asked_in_order.append(one_user_id)

    assert asked_in_order == [BOB, ALICE], "the fixture no longer asks bob first"


def test_a_clarify_timeout_of_zero_is_refused_at_construction() -> None:
    """A window that is not a window would be an event the fold refuses and an actor that dies."""
    with pytest.raises(ValueError, match="clarify_timeout_s must be at least"):
        ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig(), clarify_timeout_s=0.0)


def test_a_clarify_timeout_under_one_microsecond_is_refused() -> None:
    """``timedelta`` rounds it to nothing, so the window would close the instant it opened."""
    with pytest.raises(ValueError, match="clarify_timeout_s must be at least"):
        ActorConfig(intake=IntakeConfig(), outbox=OutboxConfig(), clarify_timeout_s=1e-7)


def test_a_clarify_timeout_of_one_microsecond_is_accepted() -> None:
    """The floor is inclusive, which is what distinguishes it from a stricter comparison."""
    config = ActorConfig(
        intake=IntakeConfig(),
        outbox=OutboxConfig(),
        clarify_timeout_s=WAKEUP_RESOLUTION.total_seconds(),
    )

    assert config.clarify_timeout_s == WAKEUP_RESOLUTION.total_seconds()


def test_the_default_clarify_timeout_is_the_number_the_part_names() -> None:
    """A default that drifts changes how long every chat waits, so it is pinned here."""
    assert DEFAULT_CLARIFY_TIMEOUT_S == 120.0

    assert CONFIG.clarify_timeout_s == DEFAULT_CLARIFY_TIMEOUT_S

    assert CLARIFY_TIMEOUT_S != DEFAULT_CLARIFY_TIMEOUT_S, (
        "the tests above would not notice an implementation that ignored the config"
    )


def answered_chat() -> tuple[ClarifyChat, Step]:
    """Return the chat after alice has answered her question, and the step that read the answer."""
    chat = chat_with_an_open_question()

    answer_message = make_inbound_message(
        message_id=ANSWER_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=ALICE,
        text="the NVDA one",
        reply_to=None,
        received_at=START,
    )

    advance(chat, Incoming(message=answer_message))

    closed = BurstClosed(
        user_id=make_user_id(ALICE), message_ids=(make_message_id(ANSWER_MESSAGE_ID),)
    )

    step = advance(chat, closed)

    return chat, step


def test_an_answer_to_an_open_question_closes_it_and_reruns_intake_over_both() -> None:
    """The brief's answer path: the question closes and the whole exchange is read again."""
    chat, step = answered_chat()

    assert event_types(step) == ["BurstCollected", "IntakeDecided", "ClarificationAnswered"]

    reruns = effects_of(step, RunIntakeModel)

    assert len(reruns) == 1

    assert reruns[0].message_ids == (
        chat.scenario.message_ids[1],
        make_message_id(ANSWER_MESSAGE_ID),
    )

    assert reruns[0].target_hint is None

    assert chat.state.open_questions == {}

    assert chat.state.request_order == ()


def test_the_answer_event_names_the_message_that_answered() -> None:
    """A reader of the log has to be able to see which message closed the question."""
    _chat, step = answered_chat()

    answered: list[ClarificationAnswered] = []

    for one_event in step.events:
        if isinstance(one_event, ClarificationAnswered):
            answered.append(one_event)

    assert len(answered) == 1

    assert answered[0].user_id == ALICE

    assert answered[0].answer_message_id == ANSWER_MESSAGE_ID


def test_an_answer_decision_from_a_sender_who_owes_nothing_reruns_nothing() -> None:
    """Only an open question makes a burst an answer, and this chat has asked none."""
    scenario = chat_with_messages(2, ALICE)

    step = run(scenario.state, resolved(scenario, decision("answer")), config=CLARIFY_CONFIG)

    assert effects_of(step, RunIntakeModel) == []

    assert "ClarificationAnswered" not in event_types(step)


BOBS_ANSWER_MESSAGE_ID = "msg-2"


def chat_where_bob_owes_a_question_about_alices_request() -> ChatState:
    """Return a chat where bob has been asked a question that names alice's request.

    The state is folded by hand because the actor cannot reach it: every ``ClarificationAsked``
    under ``src/`` is built with no request id, so a question naming one is not producible today.
    What makes it worth guarding is that a later part sets that field, and then nothing else would
    stop one member's answer steering another member's request.
    """
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    state = scenario.state.apply(message_at(2, BOB, "the five year one", None))

    asked = make_clarification_asked(
        event_id="ev-crossed",
        chat_id=state.chat_id,
        at=START,
        causation_id=None,
        user_id=BOB,
        request_id=scenario.request_id,
        message_ids=(BOBS_ANSWER_MESSAGE_ID,),
        question="which five years?",
        about="question",
        model_call_id=None,
        expires_at=START + timedelta(seconds=CLARIFY_TIMEOUT_S),
        candidates=(),
    )

    return state.apply(asked)


def test_an_answer_to_a_question_naming_another_members_request_becomes_a_new_question() -> None:
    """Bob may not steer alice's request by answering a question that happens to name it.

    The question is looked up by sender, so it is always bob's own; the hole is the request it
    names. Without this check the answer re-runs intake with ``target_hint`` set to alice's
    request, and the amendment that follows is attributed to her.
    """
    state = chat_where_bob_owes_a_question_about_alices_request()

    answered = IntakeResolved(
        message_ids=(make_message_id(BOBS_ANSWER_MESSAGE_ID),),
        decision=decision("answer"),
        model_call_id=make_model_call_id("mc_0001_00000000"),
        fell_back=False,
    )

    step = run(state, answered, config=CLARIFY_CONFIG)

    assert "ClarificationAnswered" not in event_types(step), (
        "bob's answer closed a question about a request that is not his"
    )

    reruns = effects_of(step, RunIntakeModel)

    assert reruns == [], "the answer was sent back to intake pointing at alice's request"

    assert "RequestCreated" in event_types(step), "the answer did not become a new question"


def test_an_answer_to_a_question_naming_a_request_this_chat_never_created_becomes_new() -> None:
    """A hint nobody can resolve is refused rather than trusted.

    This is the third arm of the ownership check and the one a fold can actually reach: a log
    holding a question about a request whose creation was never applied. There is no requester to
    compare against, so the answer cannot be shown to be the sender's business, and it becomes a
    new question like any other unowned one.
    """
    scenario = chat_with_request_in(RequestState.RUNNING)

    state = scenario.state.apply(message_at(2, ALICE, "the five year one", None))

    asked = make_clarification_asked(
        event_id="ev-ghost",
        chat_id=state.chat_id,
        at=START,
        causation_id=None,
        user_id=ALICE,
        request_id="req-never-created",
        message_ids=(BOBS_ANSWER_MESSAGE_ID,),
        question="which five years?",
        about="question",
        model_call_id=None,
        expires_at=START + timedelta(seconds=CLARIFY_TIMEOUT_S),
        candidates=(),
    )

    state = state.apply(asked)

    answered = IntakeResolved(
        message_ids=(make_message_id(BOBS_ANSWER_MESSAGE_ID),),
        decision=decision("answer"),
        model_call_id=make_model_call_id("mc_0001_00000000"),
        fell_back=False,
    )

    step = run(state, answered, config=CLARIFY_CONFIG)

    assert "ClarificationAnswered" not in event_types(step)

    assert effects_of(step, RunIntakeModel) == []

    assert "RequestCreated" in event_types(step)


def test_an_answer_to_a_question_naming_the_senders_own_request_is_still_applied() -> None:
    """The looser half: a question that names the answerer's own request still closes normally.

    Without this, a guard that refused every question carrying a request id would read as correct
    and would quietly break the clarification path the moment a later part sets that field.
    """
    scenario = chat_with_request_in(RequestState.RUNNING)

    assert scenario.request_id is not None

    state = scenario.state.apply(message_at(2, ALICE, "the five year one", None))

    asked = make_clarification_asked(
        event_id="ev-owned",
        chat_id=state.chat_id,
        at=START,
        causation_id=None,
        user_id=ALICE,
        request_id=scenario.request_id,
        message_ids=(BOBS_ANSWER_MESSAGE_ID,),
        question="which five years?",
        about="question",
        model_call_id=None,
        expires_at=START + timedelta(seconds=CLARIFY_TIMEOUT_S),
        candidates=(),
    )

    state = state.apply(asked)

    answered = IntakeResolved(
        message_ids=(make_message_id(BOBS_ANSWER_MESSAGE_ID),),
        decision=decision("answer"),
        model_call_id=make_model_call_id("mc_0001_00000000"),
        fell_back=False,
    )

    step = run(state, answered, config=CLARIFY_CONFIG)

    assert "ClarificationAnswered" in event_types(step)

    reruns = effects_of(step, RunIntakeModel)

    assert len(reruns) == 1

    assert reruns[0].target_hint == scenario.request_id


def test_a_question_at_its_expiry_is_dropped_and_the_chat_is_told() -> None:
    """The brief's timeout path, and the one thing that makes the wake-up productive."""
    chat = chat_with_an_open_question()

    step = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    assert event_types(step) == ["ClarificationExpired", "PostIntended"]

    posted = clarify_posts(step)

    assert len(posted) == 1

    payload = posted[0].payload

    assert isinstance(payload, OutgoingPost)

    assert payload.text == CLARIFY_EXPIRED_TEXT

    assert payload.reply_to == chat.scenario.message_ids[1]

    assert chat.state.open_questions == {}


def test_the_expiry_notice_is_keyed_apart_from_the_question_it_drops() -> None:
    """Two posts need two keys, or the gateway would drop the notice as a repeat."""
    chat = chat_with_an_open_question()

    asked_keys: list[PostKey] = []

    for one_key in chat.state.pending_posts:
        asked_keys.append(one_key)

    step = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    notice_key = clarify_posts(step)[0].post_key

    assert notice_key not in asked_keys


def test_the_notice_quotes_the_last_message_of_the_burst_that_was_queried() -> None:
    """The question was a reply to the last of the burst, so the notice that drops it is too."""
    scenario = chat_with_messages(2, ALICE)

    chat = ClarifyChat(state=scenario.state, scenario=scenario, ids=SeededIdGen(SEED))

    both_messages = IntakeResolved(
        message_ids=scenario.message_ids,
        decision=Clarify(question_text=A_CLARIFYING_QUESTION, about="question"),
        model_call_id=None,
        fell_back=False,
    )

    asking = advance(chat, both_messages)

    asked = asked_clarifications(asking)[0]

    assert asked.message_ids == scenario.message_ids

    question_payload = clarify_posts(asking)[0].payload

    assert isinstance(question_payload, OutgoingPost)

    assert question_payload.reply_to == scenario.message_ids[1]

    step = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    notice_payload = clarify_posts(step)[0].payload

    assert isinstance(notice_payload, OutgoingPost)

    assert notice_payload.reply_to == scenario.message_ids[1]


def test_a_question_just_before_its_expiry_is_left_alone() -> None:
    """The window is half open, so the last instant inside it still belongs to the member."""
    chat = chat_with_an_open_question()

    just_inside = CLARIFY_TIMEOUT_S - WAKEUP_RESOLUTION.total_seconds()

    step = advance(chat, Tick(), offset_s=just_inside)

    assert event_types(step) == []

    wakeups = effects_of(step, WakeAt)

    assert len(wakeups) == 1

    assert wakeups[0].when == START + timedelta(seconds=CLARIFY_TIMEOUT_S)


def test_an_expired_question_is_never_dropped_twice() -> None:
    """The expiry removes what it reads, so a later tick finds nothing left to announce."""
    chat = chat_with_an_open_question()

    advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    second_step = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S * 2)

    assert event_types(second_step) == []

    assert effects_of(second_step, WakeAt) == []


def test_two_members_questions_expire_together_in_one_fixed_order() -> None:
    """``open_questions`` is a mapping, so without a sort the log order would vary by run."""
    chat = two_open_questions()

    step = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S * 2)

    expired_users: list[str] = []

    for one_event in step.events:
        if isinstance(one_event, ClarificationExpired):
            expired_users.append(one_event.user_id)

    assert expired_users == [ALICE, BOB]

    notices = clarify_posts(step)

    assert len(notices) == 2

    assert notices[0].post_key != notices[1].post_key

    assert chat.state.open_questions == {}


def test_waking_for_a_clarification_terminates_rather_than_spinning() -> None:
    """Waking at exactly the instant the last step asked for has to terminate.

    Three things together: the loop stops, every wakeup is strictly after the step that set it,
    and the step that stops the loop is the one that announced the expiry.
    """
    chat = chat_with_an_open_question()

    now = START

    steps_taken = 0

    expiries_announced = 0

    while steps_taken < MAX_SPIN_STEPS:
        offset_s = (now - START).total_seconds()

        step = advance(chat, Tick(), offset_s=offset_s)

        steps_taken = steps_taken + 1

        for one_event in step.events:
            if isinstance(one_event, ClarificationExpired):
                expiries_announced = expiries_announced + 1

        wakeups = effects_of(step, WakeAt)

        if len(wakeups) == 0:
            break

        assert wakeups[0].when > now, (
            f"step {steps_taken} asked to wake at {wakeups[0].when}, not after {now}"
        )

        now = wakeups[0].when

    assert expiries_announced == 1

    assert steps_taken == EXPECTED_SPIN_STEPS, (
        f"the chat took {steps_taken} steps to run one question out"
    )


ANSWER_INSIDE_THE_WINDOW_S = CLARIFY_TIMEOUT_S - 0.1

BURST_CLOSES_AT_S = CLARIFY_TIMEOUT_S + 0.5

STOP_MESSAGE_ID = "msg-stop"

QUESTION_PLATFORM_MESSAGE_ID = "plat-question"

UNKNOWN_MESSAGE_ID = "msg-nope"


def test_a_clarify_naming_no_known_message_asks_nothing() -> None:
    """The empty-burst guard covers this arm too, which would raise rather than return.

    ``_ask_for_clarification`` reads the burst's last message twice, so a burst the chat holds
    none of would be an ``IndexError`` the actor does not catch.
    """
    scenario = chat_with_messages(1, ALICE)

    unknown = IntakeResolved(
        message_ids=(make_message_id(UNKNOWN_MESSAGE_ID),),
        decision=Clarify(question_text=A_CLARIFYING_QUESTION, about="question"),
        model_call_id=None,
        fell_back=False,
    )

    step = run(scenario.state, unknown, config=CLARIFY_CONFIG)

    assert event_types(step) == []

    assert effect_types(step) == []


def test_an_answer_still_inside_its_burst_window_is_not_dropped_by_the_expiry() -> None:
    """A member who answered before the deadline must not be told the question was dropped.

    The debounce holds her answer for her window, and the wakeup lands on the deadline itself, so
    the tick falls between her message arriving and intake ever seeing it.
    """
    chat = chat_with_an_open_question()

    answer_message = make_inbound_message(
        message_id=ANSWER_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=ALICE,
        text="the NVDA one",
        reply_to=None,
        received_at=START + timedelta(seconds=ANSWER_INSIDE_THE_WINDOW_S),
    )

    advance(chat, Incoming(message=answer_message), offset_s=ANSWER_INSIDE_THE_WINDOW_S)

    expiring = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    assert event_types(expiring) == [], "the question was dropped while the answer was in flight"

    closed = BurstClosed(
        user_id=make_user_id(ALICE), message_ids=(make_message_id(ANSWER_MESSAGE_ID),)
    )

    step = advance(chat, closed, offset_s=BURST_CLOSES_AT_S)

    assert "ClarificationAnswered" in event_types(step)

    assert len(effects_of(step, RunIntakeModel)) == 1


def test_a_question_expires_once_the_message_that_held_it_has_settled() -> None:
    """The hold is on an answer intake has not read, not on the member having ever spoken.

    The tail's pass is what expires it in the same step the message settles: the head's pass ran
    before the decision that settled it, and no timer is left for a deadline already past.
    """
    chat = chat_with_an_open_question()

    stop_message = make_inbound_message(
        message_id=STOP_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=ALICE,
        text="lunch at one?",
        reply_to=None,
        received_at=START + timedelta(seconds=5.0),
    )

    advance(chat, Incoming(message=stop_message), offset_s=5.0)

    held = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    assert event_types(held) == []

    settling = IntakeResolved(
        message_ids=(make_message_id(STOP_MESSAGE_ID),),
        decision=decision("chatter", question=""),
        model_call_id=None,
        fell_back=False,
    )

    step = advance(chat, settling, offset_s=CLARIFY_TIMEOUT_S)

    assert event_types(step) == [
        "IntakeDecided",
        "ChatterIgnored",
        "ClarificationExpired",
        "PostIntended",
    ]

    assert chat.state.open_questions == {}


def test_another_members_unsettled_message_does_not_hold_the_question_open() -> None:
    """The hold is per member: bob saying something is not alice answering."""
    chat = chat_with_an_open_question()

    bobs_message = make_inbound_message(
        message_id=BOBS_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=BOB,
        text="unrelated",
        reply_to=None,
        received_at=START + timedelta(seconds=5.0),
    )

    advance(chat, Incoming(message=bobs_message), offset_s=5.0)

    step = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    assert "ClarificationExpired" in event_types(step)


def test_a_message_older_than_the_question_does_not_hold_it_open() -> None:
    """``msg-0`` arrived before the question and was never settled, which is not an answer."""
    chat = chat_with_an_open_question()

    assert chat.scenario.message_ids[0] not in chat.state.settled_messages

    step = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    assert "ClarificationExpired" in event_types(step)


def test_an_expiry_due_in_the_same_step_does_not_swallow_an_arriving_question() -> None:
    """The expiry pass runs before the input, so the second question is asked rather than lost.

    Two bursts from one sender can be in the classifier at once, and the second can come back
    after the first question's window has closed.
    """
    chat = chat_with_an_open_question()

    second_message = make_inbound_message(
        message_id=ANSWER_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=ALICE,
        text="the other one",
        reply_to=None,
        received_at=START,
    )

    advance(chat, Incoming(message=second_message))

    settling = IntakeResolved(
        message_ids=(make_message_id(ANSWER_MESSAGE_ID),),
        decision=Clarify(question_text=ANOTHER_CLARIFYING_QUESTION, about="question"),
        model_call_id=None,
        fell_back=False,
    )

    step = advance(chat, settling, offset_s=CLARIFY_TIMEOUT_S)

    assert event_types(step) == [
        "ClarificationExpired",
        "PostIntended",
        "ClarificationAsked",
        "PostIntended",
    ]

    standing = chat.state.open_questions[make_user_id(ALICE)]

    assert standing.message_ids == (make_message_id(ANSWER_MESSAGE_ID),)


def chat_whose_question_was_posted() -> ClarifyChat:
    """Return the chat of ``chat_with_an_open_question`` after the platform took its post."""
    chat = chat_with_an_open_question()

    pending = chat.state.pending_in_order

    assert len(pending) == 1

    confirmed = make_post_confirmed(
        event_id="cfm-clarify",
        chat_id=CHAT_ID,
        at=START,
        causation_id=pending[0].event_id,
        post_key=pending[0].post_key,
        platform_message_id=QUESTION_PLATFORM_MESSAGE_ID,
    )

    outcome = DeliveryOutcome(confirmations=(confirmed,), halted_by=None)

    advance(chat, DeliveryFinished(outcome=outcome))

    return chat


def test_an_answer_that_replies_to_the_question_post_still_closes_the_question() -> None:
    """Replying to the bot is how a chat answers, and rule 1 must not read it as an amendment.

    It works because the question's post names no request, so the reply resolves to nothing and
    falls through to rule 3.
    """
    chat = chat_whose_question_was_posted()

    question_key = chat.state.bot_messages[make_message_id(QUESTION_PLATFORM_MESSAGE_ID)]

    assert chat.state.post_requests[question_key] is None

    answer_message = make_inbound_message(
        message_id=ANSWER_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=ALICE,
        text="the NVDA one",
        reply_to=QUESTION_PLATFORM_MESSAGE_ID,
        received_at=START,
    )

    advance(chat, Incoming(message=answer_message))

    closed = BurstClosed(
        user_id=make_user_id(ALICE), message_ids=(make_message_id(ANSWER_MESSAGE_ID),)
    )

    step = advance(chat, closed)

    assert "ClarificationAnswered" in event_types(step)

    reruns = effects_of(step, RunIntakeModel)

    assert len(reruns) == 1

    assert reruns[0].message_ids == (
        chat.scenario.message_ids[1],
        make_message_id(ANSWER_MESSAGE_ID),
    )

    assert chat.state.open_questions == {}


def test_a_rerun_names_a_message_once_even_when_the_answer_burst_repeats_it() -> None:
    """``BurstCollected`` refuses a repeated id, so the two id lists are merged rather than joined.

    A window that re-collected the message the question was about would otherwise produce a burst
    naming it twice, which is an append the fold would refuse.
    """
    chat = chat_with_an_open_question()

    answer_message = make_inbound_message(
        message_id=ANSWER_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=ALICE,
        text="the NVDA one",
        reply_to=None,
        received_at=START,
    )

    advance(chat, Incoming(message=answer_message))

    queried_id = chat.scenario.message_ids[1]

    closed = BurstClosed(
        user_id=make_user_id(ALICE),
        message_ids=(queried_id, make_message_id(ANSWER_MESSAGE_ID)),
    )

    step = advance(chat, closed)

    reruns = effects_of(step, RunIntakeModel)

    assert len(reruns) == 1

    assert reruns[0].message_ids == (queried_id, make_message_id(ANSWER_MESSAGE_ID))


def test_a_stop_phrase_from_a_member_who_owes_an_answer_leaves_the_question_open() -> None:
    """Rule 2 cancels rather than answers, so the question is still outstanding afterwards.

    The notice therefore reaches her a whole window after she said she was done, which is the
    cost of rule 2 running before rule 3; the known-limits note carries the row.
    """
    chat = chat_with_an_open_question()

    stop_message = make_inbound_message(
        message_id=STOP_MESSAGE_ID,
        chat_id=CHAT_ID,
        sender=ALICE,
        text="nvm",
        reply_to=None,
        received_at=START + timedelta(seconds=5.0),
    )

    advance(chat, Incoming(message=stop_message), offset_s=5.0)

    closed = BurstClosed(
        user_id=make_user_id(ALICE), message_ids=(make_message_id(STOP_MESSAGE_ID),)
    )

    stopping = advance(chat, closed, offset_s=5.6)

    assert "ClarificationAnswered" not in event_types(stopping)

    assert make_user_id(ALICE) in chat.state.open_questions

    step = advance(chat, Tick(), offset_s=CLARIFY_TIMEOUT_S)

    assert event_types(step) == ["ClarificationExpired", "PostIntended"]


def cancel_clarification_state(answer_text: str, answer_reply_to: str | None) -> ChatState:
    """Return a chat where Alice has two live requests, was asked which to cancel, and answered.

    Args:
        answer_text: What Alice said when asked which one.
        answer_reply_to: The message her answer quotes, or None for a plain line.

    Returns:
        The folded chat, ready for the answering burst to be decided.
    """
    shared_ids = EventIds()

    history = [
        message_at(0, ALICE, "how did NVDA do?", None),
        message_at(1, ALICE, "and how did AMD do?", None),
        request_created_at(shared_ids, "req-one", 0, ALICE, "quick", frozenset(), None),
        request_created_at(shared_ids, "req-two", 1, ALICE, "quick", frozenset(), None),
        message_at(2, ALICE, "never mind", None),
        clarification_asked_at(
            shared_ids,
            ALICE,
            2,
            CLARIFY_TIMEOUT_S,
            "cancel",
            ("req-one", "req-two"),
        ),
        message_at(3, ALICE, answer_text, answer_reply_to),
    ]

    state = state_from(history)

    return state


def cancelled_request_ids(step: Step) -> list[str]:
    """Return the id of every request the step cancelled, in order."""
    cancelled: list[str] = []

    for one_event in step.events:
        if isinstance(one_event, RequestCancelled):
            cancelled.append(str(one_event.request_id))

    return cancelled


def answer_the_cancel_question(state: ChatState) -> Step:
    """Decide the burst holding the answer to a cancel clarification.

    Args:
        state: The chat with the answer already received.

    Returns:
        The step the answer produced.
    """
    step = run(
        state,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-3"),)),
    )

    return step


def test_asking_which_to_cancel_records_the_requests_it_is_choosing_between() -> None:
    """The candidates are what makes the answer checkable, so they are written down when asked."""
    shared_ids = EventIds()

    ambiguous = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, ALICE, "and how did AMD do?", None),
            request_created_at(shared_ids, "req-one", 0, ALICE, "quick", frozenset(), None),
            request_created_at(shared_ids, "req-two", 1, ALICE, "quick", frozenset(), None),
            message_at(2, ALICE, "never mind", None),
        ]
    )

    step = run(
        ambiguous,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-2"),)),
    )

    asked = asked_clarifications(step)[0]

    assert asked.about == "cancel"

    assert asked.candidates == (make_request_id("req-one"), make_request_id("req-two"))


def test_a_reply_to_one_of_the_candidates_cancels_exactly_that_request() -> None:
    """A reply is the one signal that cannot be misread, so no model is asked about it."""
    state = cancel_clarification_state("that one", "msg-0")

    step = answer_the_cancel_question(state)

    assert cancelled_request_ids(step) == ["req-one"]

    assert effects_of(step, RunIntakeModel) == []

    answered = events_of_type(step, ClarificationAnswered)[0]

    assert answered.chosen_by == "rule"

    assert answered.cancel_targets == (make_request_id("req-one"),)


def test_answering_both_cancels_every_candidate() -> None:
    """A member who says both means both, and cancelling one of the two would be worse than none."""
    state = cancel_clarification_state("both", None)

    step = answer_the_cancel_question(state)

    assert cancelled_request_ids(step) == ["req-one", "req-two"]

    assert effects_of(step, RunIntakeModel) == []


def test_answering_neither_cancels_nothing_and_says_so() -> None:
    """Silence after a question reads as the question having been forgotten, so it is answered."""
    state = cancel_clarification_state("neither", None)

    step = answer_the_cancel_question(state)

    assert cancelled_request_ids(step) == []

    assert effects_of(step, RunIntakeModel) == []

    answered = events_of_type(step, ClarificationAnswered)[0]

    assert answered.chosen_by == "rule"

    assert answered.cancel_targets == ()

    spoken = events_of_type(step, PostIntended)

    said_it = False

    for one_post in spoken:
        if KEEPING_BOTH_TEXT in str(one_post.payload):
            said_it = True

    assert said_it, "a deliberate keep was not said out loud"


def test_an_answer_the_rules_cannot_read_goes_to_the_model_and_cancels_nothing_yet() -> None:
    """Guessing is worse than asking, so a sentence the rules cannot settle cancels nothing."""
    state = cancel_clarification_state("hmm, the one about the chip company", None)

    step = answer_the_cancel_question(state)

    assert cancelled_request_ids(step) == []

    assert len(effects_of(step, RunIntakeModel)) == 1

    answered = events_of_type(step, ClarificationAnswered)[0]

    assert answered.chosen_by is None


@pytest.mark.parametrize(
    "answer_text",
    ["both", "neither", "all of them", "keep them", "the one about chips", "yes"],
)
def test_no_answer_ever_cancels_a_request_that_was_not_a_candidate(answer_text: str) -> None:
    """The property the whole candidate list exists for: a cancel may only hit what was offered.

    Args:
        answer_text: The answer to put to the open question.
    """
    state = cancel_clarification_state(answer_text, None)

    step = answer_the_cancel_question(state)

    offered = ["req-one", "req-two"]

    for one_cancelled in cancelled_request_ids(step):
        assert one_cancelled in offered


def test_a_reply_quoting_nothing_the_question_offered_is_left_to_the_model() -> None:
    """A reply only settles the answer when it points at one of the candidates, not at any line."""
    state = cancel_clarification_state("that one", "msg-2")

    step = answer_the_cancel_question(state)

    assert cancelled_request_ids(step) == []

    assert len(effects_of(step, RunIntakeModel)) == 1


def test_keeping_three_questions_is_said_without_calling_them_both() -> None:
    """ "Both" is the word for two, so a sender with three live questions is told something true."""
    shared_ids = EventIds()

    three_live = state_from(
        [
            message_at(0, ALICE, "how did NVDA do?", None),
            message_at(1, ALICE, "and how did AMD do?", None),
            message_at(2, ALICE, "and INTC?", None),
            request_created_at(shared_ids, "req-one", 0, ALICE, "quick", frozenset(), None),
            request_created_at(shared_ids, "req-two", 1, ALICE, "quick", frozenset(), None),
            request_created_at(shared_ids, "req-three", 2, ALICE, "quick", frozenset(), None),
            message_at(3, ALICE, "never mind", None),
            clarification_asked_at(
                shared_ids,
                ALICE,
                3,
                CLARIFY_TIMEOUT_S,
                "cancel",
                ("req-one", "req-two", "req-three"),
            ),
            message_at(4, ALICE, "neither", None),
        ]
    )

    step = run(
        three_live,
        BurstClosed(user_id=make_user_id(ALICE), message_ids=(make_message_id("msg-4"),)),
    )

    assert cancelled_request_ids(step) == []

    said: list[str] = []

    for one_post in events_of_type(step, PostIntended):
        said.append(str(one_post.payload))

    joined = " ".join(said)

    assert KEEPING_THEM_TEXT in joined

    assert KEEPING_BOTH_TEXT not in joined


def test_every_request_a_model_answer_names_is_cancelled_not_only_the_first() -> None:
    """A decision holds one target and an answer may name several, so the rest cannot be dropped.

    Leaving the second running after a member said in plain words to stop both is worse than
    cancelling neither: they are told it is handled and then answered anyway.
    """
    state = cancel_clarification_state("all of them please", None)

    step = run(
        state,
        IntakeResolved(
            message_ids=(make_message_id("msg-3"),),
            decision=decision("cancel", target_request_id="req-one"),
            model_call_id=make_model_call_id("mc_0001_00000000"),
            fell_back=False,
            cancel_targets=(make_request_id("req-one"), make_request_id("req-two")),
        ),
    )

    assert cancelled_request_ids(step) == ["req-one", "req-two"]
