"""Recovery: what a log a dead process left behind still owes, decided purely.

`Recover` carries nothing, so everything these tests set up is state the log folded to. That is the
point of making recovery an input rather than a method on the actor: a crash is hard to arrange and
a folded state is not, so the seven steps are tested without killing anything.

The order is the part worth protecting. A RUNNING request is requeued **before** the pass that
slots every QUEUED request, so the requeued one is slotted in the same step. Slotting first would
miss exactly the requests recovery exists for, and the suite would still be green.
"""

from chatagent.actor.effects import CancelWorkers, Debounce, RequestSlot, StartFastTake
from chatagent.actor.inputs import FastTakeDelivered, Recover, SlotGranted, WorkerReported
from chatagent.domain.events import RequestRequeued
from chatagent.domain.fields import evolve
from chatagent.domain.ids import make_request_id, make_revision, make_worker_id
from chatagent.domain.requests import RequestState
from tests.unit.actor.scenarios import ALICE, chat_with_messages, chat_with_request_in
from tests.unit.actor.test_decide import effect_types, event_types, run


def test_a_log_with_nothing_live_owes_nothing() -> None:
    """A clean shutdown leaves a log that needs no repair, so recovery must be quiet."""
    scenario = chat_with_messages(0, ALICE)

    step = run(scenario.state, Recover())

    assert event_types(step) == []

    assert effect_types(step) == []


def test_a_running_request_is_requeued() -> None:
    """Nothing will ever report on a worker whose process is gone."""
    scenario = chat_with_request_in(RequestState.RUNNING)

    step = run(scenario.state, Recover())

    requeued: list[str] = []

    for one_event in step.events:
        if isinstance(one_event, RequestRequeued):
            requeued.append(one_event.request_id)

            assert one_event.reason == "crash_recovery"

    assert len(requeued) == 1


def test_a_requeued_request_is_slotted_in_the_same_step() -> None:
    """The ordering test, and the one a wrong order would still pass without.

    If the slotting pass ran before the requeue, a RUNNING request would be requeued and never
    slotted, so it would sit in QUEUED for ever with no worker coming.
    """
    scenario = chat_with_request_in(RequestState.RUNNING)

    step = run(scenario.state, Recover())

    slotted: list[str] = []

    for one_effect in step.effects:
        if isinstance(one_effect, RequestSlot):
            slotted.append(one_effect.request_id)

    requeued_ids: list[str] = []

    for one_event in step.events:
        if isinstance(one_event, RequestRequeued):
            requeued_ids.append(one_event.request_id)

    assert requeued_ids == slotted, "a requeued request was not slotted in the same step"


def test_an_unsettled_message_is_handed_back_to_the_debouncer() -> None:
    """A burst collected without a decision cannot be found in the state, so this is how it returns.

    `BurstCollected` folds to no changes, so nothing records that a window closed. What the fold
    does keep is `settled_messages`, and a message in an undecided burst is not in it.
    """
    scenario = chat_with_messages(2, ALICE)

    step = run(scenario.state, Recover())

    debounced: list[str] = []

    for one_effect in step.effects:
        if isinstance(one_effect, Debounce):
            debounced.append(one_effect.message.message_id)

    assert len(debounced) == 2, "both unsettled messages should be re-debounced"


def test_a_deep_request_asks_for_a_fast_take_when_its_first_worker_starts() -> None:
    """The case the feature is for: a slow question gets something said early."""
    scenario = chat_with_request_in(RequestState.QUEUED, cost_class="deep")

    only_id = sorted(scenario.state.requests)[0]

    step = run(
        scenario.state,
        SlotGranted(request_id=only_id, worker_id=make_worker_id("wrk-fast"), hedge=False),
    )

    takes: list[StartFastTake] = []

    for one_effect in step.effects:
        if isinstance(one_effect, StartFastTake):
            takes.append(one_effect)

    assert len(takes) == 1

    assert takes[0].request_id == only_id


def test_a_quick_request_asks_for_no_fast_take() -> None:
    """A quick answer arrives in seconds, so a take of it would say less and arrive with it."""
    scenario = chat_with_request_in(RequestState.QUEUED, cost_class="quick")

    only_id = sorted(scenario.state.requests)[0]

    step = run(
        scenario.state,
        SlotGranted(request_id=only_id, worker_id=make_worker_id("wrk-quick"), hedge=False),
    )

    assert "StartFastTake" not in effect_types(step)


def test_a_hedge_asks_for_no_fast_take() -> None:
    """A hedge joins a run already going, so that request already had its take."""
    scenario = chat_with_request_in(RequestState.RUNNING, cost_class="deep")

    only_id = sorted(scenario.state.requests)[0]

    step = run(
        scenario.state,
        SlotGranted(request_id=only_id, worker_id=make_worker_id("wrk-hedge"), hedge=True),
    )

    assert "StartFastTake" not in effect_types(step)


def test_a_fast_take_for_a_request_the_chat_never_had_is_dropped() -> None:
    """Writing it down would put an event in the log naming a request the fold cannot find."""
    scenario = chat_with_messages(1, ALICE)

    step = run(
        scenario.state,
        FastTakeDelivered(
            request_id=make_request_id("req-never"),
            revision=make_revision(1),
            text="first look at nothing",
        ),
    )

    assert event_types(step) == []


def test_a_fast_take_for_a_finished_request_is_dropped() -> None:
    """A take has no state to clean up, so the only thing to do is not write it down."""
    scenario = chat_with_request_in(RequestState.CANCELLED, cost_class="deep")

    only_id = sorted(scenario.state.requests)[0]

    step = run(
        scenario.state,
        FastTakeDelivered(
            request_id=only_id, revision=make_revision(1), text="first look at the question"
        ),
    )

    assert "FastTakeReady" not in event_types(step)


def test_a_fast_take_for_a_live_request_is_recorded() -> None:
    """The ordinary case, and the one the policy reads to decide whether to post it."""
    scenario = chat_with_request_in(RequestState.RUNNING, cost_class="deep")

    only_id = sorted(scenario.state.requests)[0]

    step = run(
        scenario.state,
        FastTakeDelivered(
            request_id=only_id, revision=make_revision(1), text="first look at the question"
        ),
    )

    assert "FastTakeReady" in event_types(step)


def test_a_winning_result_cancels_the_hedge_loser() -> None:
    """`_accept_result`'s docstring promised this and nothing did it.

    Accepting a result clears the whole worker set, so the sibling's own answer is discarded as a
    `hedge_loser` when it arrives. That is correct but wasteful on its own: the loser runs to the
    end first. Cancelling it is what makes a hedge cost less than two full runs.
    """
    scenario = chat_with_request_in(RequestState.RUNNING, cost_class="quick")

    only_id = sorted(scenario.state.requests)[0]

    only_request = scenario.state.requests[only_id]

    winner = sorted(only_request.active_workers)[0]

    hedged = evolve(
        only_request,
        active_workers=frozenset([winner, make_worker_id("wrk-hedge")]),
    )

    with_a_hedge = evolve(scenario.state, requests={only_id: hedged}, attempts={only_id: 2})

    step = run(
        with_a_hedge,
        WorkerReported(
            request_id=only_id,
            revision=make_revision(1),
            worker_id=winner,
            attempt=1,
            answer="NVDA closed at 143.85.",
            model_call_id=None,
            tool_calls=(),
        ),
    )

    cancelled: list[tuple[str, ...]] = []

    for one_effect in step.effects:
        if isinstance(one_effect, CancelWorkers):
            cancelled.append(one_effect.worker_ids)

    assert cancelled == [("wrk-hedge",)], f"the loser was not cancelled: {step.effects}"


def test_a_lone_worker_is_not_cancelled_by_its_own_result() -> None:
    """A request with no hedge has no sibling, and cancelling the winner would be absurd."""
    scenario = chat_with_request_in(RequestState.RUNNING, cost_class="quick")

    only_id = sorted(scenario.state.requests)[0]

    only_request = scenario.state.requests[only_id]

    lone = sorted(only_request.active_workers)[0]

    step = run(
        scenario.state,
        WorkerReported(
            request_id=only_id,
            revision=make_revision(1),
            worker_id=lone,
            attempt=1,
            answer="NVDA closed at 143.85.",
            model_call_id=None,
            tool_calls=(),
        ),
    )

    assert "CancelWorkers" not in effect_types(step)
