import dataclasses
from datetime import UTC, datetime
from typing import Any, get_args

import pytest

from chatagent.actor.inputs import (
    ActorInput,
    BurstClosed,
    DeliveryFinished,
    FastTakeDelivered,
    Incoming,
    IntakeResolved,
    Recover,
    SlotGranted,
    Tick,
    WorkerErrored,
    WorkerReported,
    WorkerSteeredInput,
)
from chatagent.domain.ids import (
    make_message_id,
    make_request_id,
    make_revision,
    make_user_id,
    make_worker_id,
)
from chatagent.outbox.outbox import DeliveryOutcome
from tests.builders import make_inbound_message, make_intake_decision, make_tool_call_record

NOW = datetime(2026, 6, 1, tzinfo=UTC)

INPUT_CLASSES = [
    Incoming,
    BurstClosed,
    IntakeResolved,
    SlotGranted,
    WorkerReported,
    WorkerErrored,
    WorkerSteeredInput,
    Tick,
    DeliveryFinished,
    FastTakeDelivered,
    Recover,
]

EXPECTED_FIELDS: list[tuple[type[Any], list[str]]] = [
    (Recover, []),
    (FastTakeDelivered, ["request_id", "revision", "text"]),
    (Incoming, ["message"]),
    (BurstClosed, ["user_id", "message_ids"]),
    (IntakeResolved, ["message_ids", "decision", "model_call_id", "fell_back", "cancel_targets"]),
    (SlotGranted, ["request_id", "worker_id", "hedge"]),
    (
        WorkerReported,
        [
            "request_id",
            "revision",
            "worker_id",
            "attempt",
            "answer",
            "model_call_id",
            "tool_calls",
        ],
    ),
    (
        WorkerErrored,
        ["request_id", "revision", "worker_id", "attempt", "reason", "retry_after"],
    ),
    (WorkerSteeredInput, ["request_id", "revision", "worker_id"]),
    (Tick, []),
    (DeliveryFinished, ["outcome"]),
]


def one_of_each() -> list[ActorInput]:
    """Return one of every input, built so each carries a plausible value in every field."""
    inbound = make_inbound_message(
        message_id="msg-0",
        chat_id="chat-1",
        sender="alice",
        text="how did NVDA do?",
        reply_to=None,
        received_at=NOW,
    )

    decision = make_intake_decision(
        kind="new",
        target_request_id=None,
        standalone_question="how did NVDA do?",
        tickers=("NVDA",),
        depends_on=frozenset(),
        cost_class="quick",
        confidence="high",
    )

    record = make_tool_call_record(
        tool="get_quote", args_hash="a" * 16, cache_hit=False, as_of_bucket=0
    )

    every_input: list[ActorInput] = [
        Incoming(message=inbound),
        BurstClosed(user_id=make_user_id("alice"), message_ids=(make_message_id("msg-0"),)),
        IntakeResolved(
            message_ids=(make_message_id("msg-0"),),
            decision=decision,
            model_call_id=None,
            fell_back=False,
        ),
        SlotGranted(
            request_id=make_request_id("req-1"), worker_id=make_worker_id("wrk-1"), hedge=False
        ),
        WorkerReported(
            request_id=make_request_id("req-1"),
            revision=make_revision(1),
            worker_id=make_worker_id("wrk-1"),
            attempt=1,
            answer="it rose",
            model_call_id=None,
            tool_calls=(record,),
        ),
        WorkerErrored(
            request_id=make_request_id("req-1"),
            revision=make_revision(1),
            worker_id=make_worker_id("wrk-1"),
            attempt=1,
            reason="timeout",
            retry_after=None,
        ),
        WorkerSteeredInput(
            request_id=make_request_id("req-1"),
            revision=make_revision(2),
            worker_id=make_worker_id("wrk-1"),
        ),
        Tick(),
        DeliveryFinished(outcome=DeliveryOutcome(confirmations=(), halted_by=None)),
        Recover(),
        FastTakeDelivered(
            request_id=make_request_id("req-1"),
            revision=make_revision(1),
            text="first look at the question",
        ),
    ]

    return every_input


@pytest.mark.parametrize("input_class", INPUT_CLASSES)
def test_every_input_is_frozen(input_class: type[Any]) -> None:
    """A frozen input cannot be edited after the actor took it off the queue."""
    parameters = dataclasses.fields(input_class)

    assert dataclasses.is_dataclass(input_class)

    assert input_class.__dataclass_params__.frozen is True

    assert isinstance(parameters, tuple)


@pytest.mark.parametrize(("input_class", "field_names"), EXPECTED_FIELDS)
def test_every_input_declares_exactly_the_fields_the_spec_gives_it(
    input_class: type[Any], field_names: list[str]
) -> None:
    """The nine inputs' shapes are the part's interface, so each is pinned field by field."""
    declared_names: list[str] = []

    for one_field in dataclasses.fields(input_class):
        declared_names.append(one_field.name)

    assert declared_names == field_names


def test_assigning_to_an_input_raises() -> None:
    """Frozen is checked by trying it, not only by reading the dataclass flag."""
    tick = Tick()

    with pytest.raises(dataclasses.FrozenInstanceError):
        tick.unexpected = 1  # type: ignore[attr-defined]


def test_the_union_names_every_input_class_and_nothing_else() -> None:
    """An input nobody added to the union would be one ``decide`` never sees."""
    union_members = list(get_args(ActorInput.__value__))

    assert sorted(one.__name__ for one in union_members) == sorted(
        one.__name__ for one in INPUT_CLASSES
    )


def test_one_of_each_input_can_be_built() -> None:
    """Every input is constructible with the types its fields declare."""
    every_input = one_of_each()

    assert len(every_input) == len(INPUT_CLASSES)

    built_names: list[str] = []

    for one_input in every_input:
        built_names.append(type(one_input).__name__)

    assert sorted(built_names) == sorted(one.__name__ for one in INPUT_CLASSES)


def test_two_identical_inputs_are_equal() -> None:
    """Value equality is what lets a test assert on a step's inputs without identity games."""
    first = SlotGranted(
        request_id=make_request_id("req-1"), worker_id=make_worker_id("wrk-1"), hedge=True
    )

    second = SlotGranted(
        request_id=make_request_id("req-1"), worker_id=make_worker_id("wrk-1"), hedge=True
    )

    assert first == second

    assert first != SlotGranted(
        request_id=make_request_id("req-1"), worker_id=make_worker_id("wrk-1"), hedge=False
    )
