import dataclasses
from datetime import UTC, datetime
from typing import Any, get_args

import pytest

from chatagent.actor.effects import (
    NO_DELAY,
    AckMessage,
    CancelWorkers,
    Debounce,
    Deliver,
    Effect,
    RequestSlot,
    RunIntakeModel,
    StartFastTake,
    StartWorker,
    SteerWorker,
    WakeAt,
)
from chatagent.domain.ids import (
    make_message_id,
    make_request_id,
    make_revision,
    make_worker_id,
)
from tests.builders import make_chat_message, make_request_spec

NOW = datetime(2026, 6, 1, tzinfo=UTC)

EFFECT_CLASSES = [
    AckMessage,
    StartFastTake,
    Debounce,
    RunIntakeModel,
    RequestSlot,
    StartWorker,
    CancelWorkers,
    SteerWorker,
    Deliver,
    WakeAt,
]

EXPECTED_FIELDS: list[tuple[type[Any], list[str]]] = [
    (AckMessage, ["message_id"]),
    (StartFastTake, ["request_id", "revision", "spec"]),
    (Debounce, ["message"]),
    (RunIntakeModel, ["message_ids", "target_hint", "cancel_candidate_ids"]),
    (RequestSlot, ["request_id", "cost_class", "delay_s"]),
    (StartWorker, ["request_id", "worker_id", "revision", "attempt", "spec"]),
    (CancelWorkers, ["request_id", "worker_ids"]),
    (SteerWorker, ["request_id", "worker_ids", "spec", "revision"]),
    (Deliver, []),
    (WakeAt, ["when"]),
]


def one_of_each() -> list[Effect]:
    """Return one of every effect, built so each carries a plausible value in every field."""
    message = make_chat_message(
        message_id="msg-0",
        chat_id="chat-1",
        sender="alice",
        text="how did NVDA do?",
        reply_to=None,
        received_at=NOW,
        seq=0,
    )

    spec = make_request_spec(
        question="how did NVDA do?",
        tickers=("NVDA",),
        as_of=NOW,
        cost_class="quick",
    )

    every_effect: list[Effect] = [
        AckMessage(message_id=make_message_id("msg-0")),
        Debounce(message=message),
        RunIntakeModel(message_ids=(make_message_id("msg-0"),), target_hint=None),
        RequestSlot(request_id=make_request_id("req-1"), cost_class="quick"),
        StartWorker(
            request_id=make_request_id("req-1"),
            worker_id=make_worker_id("wrk-1"),
            revision=make_revision(1),
            attempt=1,
            spec=spec,
        ),
        CancelWorkers(request_id=make_request_id("req-1"), worker_ids=(make_worker_id("wrk-1"),)),
        SteerWorker(
            request_id=make_request_id("req-1"),
            worker_ids=(make_worker_id("wrk-1"),),
            spec=spec,
            revision=make_revision(2),
        ),
        Deliver(),
        StartFastTake(request_id=make_request_id("req-1"), revision=make_revision(1), spec=spec),
        WakeAt(when=NOW),
    ]

    return every_effect


@pytest.mark.parametrize("effect_class", EFFECT_CLASSES)
def test_every_effect_is_frozen(effect_class: type[Any]) -> None:
    """An effect the actor is about to run must not be editable while it runs it."""
    assert dataclasses.is_dataclass(effect_class)

    assert effect_class.__dataclass_params__.frozen is True


@pytest.mark.parametrize(("effect_class", "field_names"), EXPECTED_FIELDS)
def test_every_effect_declares_exactly_the_fields_the_spec_gives_it(
    effect_class: type[Any], field_names: list[str]
) -> None:
    """The eight effects' shapes are the other half of this part's interface."""
    declared_names: list[str] = []

    for one_field in dataclasses.fields(effect_class):
        declared_names.append(one_field.name)

    assert declared_names == field_names


def test_assigning_to_an_effect_raises() -> None:
    """Frozen is checked by trying it, not only by reading the dataclass flag."""
    deliver = Deliver()

    with pytest.raises(dataclasses.FrozenInstanceError):
        deliver.unexpected = 1  # type: ignore[attr-defined]


def test_a_slot_defaults_to_no_delay() -> None:
    """Most slots are asked for at once, so the delay a retry needs is the exception."""
    slot = RequestSlot(request_id=make_request_id("req-1"), cost_class="deep")

    assert slot.delay_s == NO_DELAY

    assert NO_DELAY == 0.0


def test_the_union_names_every_effect_class_and_nothing_else() -> None:
    """An effect nobody added to the union would be one the actor never runs."""
    union_members = list(get_args(Effect.__value__))

    assert sorted(one.__name__ for one in union_members) == sorted(
        one.__name__ for one in EFFECT_CLASSES
    )


def test_one_of_each_effect_can_be_built() -> None:
    """Every effect is constructible with the types its fields declare."""
    every_effect = one_of_each()

    built_names: list[str] = []

    for one_effect in every_effect:
        built_names.append(type(one_effect).__name__)

    assert sorted(built_names) == sorted(one.__name__ for one in EFFECT_CLASSES)


def test_two_identical_effects_are_equal() -> None:
    """Value equality is what lets a test assert a step's effects as a plain list."""
    first = CancelWorkers(
        request_id=make_request_id("req-1"),
        worker_ids=(make_worker_id("wrk-1"), make_worker_id("wrk-2")),
    )

    second = CancelWorkers(
        request_id=make_request_id("req-1"),
        worker_ids=(make_worker_id("wrk-1"), make_worker_id("wrk-2")),
    )

    assert first == second

    assert first != CancelWorkers(
        request_id=make_request_id("req-1"),
        worker_ids=(make_worker_id("wrk-2"), make_worker_id("wrk-1")),
    )
