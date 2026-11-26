"""Recovery: what a log a dead process left behind still owes, decided purely.

`Recover` carries nothing, so everything these tests set up is state the log folded to. That is the
point of making recovery an input rather than a method on the actor: a crash is hard to arrange and
a folded state is not, so the seven steps are tested without killing anything.

The order is the part worth protecting. A RUNNING request is requeued **before** the pass that
slots every QUEUED request, so the requeued one is slotted in the same step. Slotting first would
miss exactly the requests recovery exists for, and the suite would still be green.
"""

from chatagent.actor.effects import Debounce, RequestSlot
from chatagent.actor.inputs import Recover
from chatagent.domain.events import RequestRequeued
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
