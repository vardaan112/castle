"""Tests for the Pydantic field aliases, the UTC datetime rule and the evolve helper."""

from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from chatagent.domain.fields import (
    ArgsHashField,
    ChatIdField,
    EventIdField,
    MessageIdField,
    ModelCallIdField,
    PostKeyField,
    RequestIdField,
    RevisionField,
    SeqField,
    UserIdField,
    UtcDatetime,
    WorkerIdField,
    canonical_json,
    evolve,
    validated_utc_datetime,
)
from chatagent.domain.ids import (
    make_chat_id,
    make_message_id,
    make_request_id,
    make_revision,
    make_seq,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import Request, RequestSpec, RequestState

NON_UTC_OFFSET = timedelta(hours=5, minutes=30)

NON_UTC_ZONE = timezone(NON_UTC_OFFSET)

ZERO_OFFSET_ZONE = timezone(timedelta(0), "Zulu")

FIELD_ALIAS_CASES: list[tuple[Any, Any, str]] = [
    (ChatIdField, "   ", "ChatId must not be empty"),
    (RequestIdField, "   ", "RequestId must not be empty"),
    (MessageIdField, "   ", "MessageId must not be empty"),
    (UserIdField, "   ", "UserId must not be empty"),
    (EventIdField, "   ", "EventId must not be empty"),
    (WorkerIdField, "   ", "WorkerId must not be empty"),
    (ModelCallIdField, "   ", "ModelCallId must not be empty"),
    (PostKeyField, "   ", "PostKey must not be empty"),
    (ArgsHashField, "   ", "ArgsHash must not be empty"),
    (SeqField, -1, "Seq must be at least 0"),
    (RevisionField, 0, "Revision must be at least 1"),
]


class FieldProbe(BaseModel):
    """A throwaway model used to check the aliases behave inside a real model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chat_id: ChatIdField

    at: UtcDatetime


def test_validated_utc_datetime_accepts_an_aware_utc_value() -> None:
    """An aware UTC datetime passes through unchanged."""
    aware_value = datetime(2026, 11, 21, 12, 30, tzinfo=UTC)

    returned_value = validated_utc_datetime(aware_value)

    assert returned_value == aware_value


def test_validated_utc_datetime_rejects_a_naive_value() -> None:
    """A datetime with no timezone is rejected, because the clock port always supplies one."""
    naive_value = datetime(2026, 11, 21, 12, 30)

    with pytest.raises(ValueError, match="timezone-aware and in UTC"):
        validated_utc_datetime(naive_value)


def test_validated_utc_datetime_rejects_a_non_utc_offset() -> None:
    """An aware datetime in another zone is rejected rather than silently converted."""
    shifted_value = datetime(2026, 11, 21, 12, 30, tzinfo=NON_UTC_ZONE)

    with pytest.raises(ValueError, match="must be in UTC, got offset"):
        validated_utc_datetime(shifted_value)


def test_field_aliases_validate_inside_a_model() -> None:
    """A model validated from an untyped payload accepts good values and names the bad field."""
    good_payload: dict[str, Any] = {
        "chat_id": "chat-1",
        "at": datetime(2026, 1, 1, tzinfo=UTC),
    }

    good_probe = FieldProbe.model_validate(good_payload)

    assert good_probe.chat_id == "chat-1"

    blank_payload: dict[str, Any] = {
        "chat_id": "   ",
        "at": datetime(2026, 1, 1, tzinfo=UTC),
    }

    with pytest.raises(ValidationError, match="chat_id"):
        FieldProbe.model_validate(blank_payload)

    naive_payload: dict[str, Any] = {
        "chat_id": "chat-1",
        "at": datetime(2026, 1, 1),
    }

    with pytest.raises(ValidationError, match="at"):
        FieldProbe.model_validate(naive_payload)


def test_field_aliases_require_a_constructed_id_in_typed_code() -> None:
    """Building the model with keywords needs a real ChatId, which is the point of the alias."""
    chat_id = make_chat_id("chat-1")

    typed_probe = FieldProbe(chat_id=chat_id, at=datetime(2026, 1, 1, tzinfo=UTC))

    assert typed_probe.chat_id == chat_id


def test_validated_utc_datetime_returns_the_value_unconverted() -> None:
    """A zero-offset value comes back as the object given, never silently re-zoned to UTC."""
    aware_value = datetime(2026, 11, 21, 12, 30, tzinfo=ZERO_OFFSET_ZONE)

    returned_value = validated_utc_datetime(aware_value)

    assert returned_value is aware_value

    assert returned_value.tzinfo is ZERO_OFFSET_ZONE


@pytest.mark.parametrize(("field_alias", "bad_value", "expected_message"), FIELD_ALIAS_CASES)
def test_field_alias_validates_through_its_own_constructor(
    field_alias: Any, bad_value: Any, expected_message: str
) -> None:
    """Each alias runs the make_* constructor of its own type, which the error names."""
    alias_adapter: TypeAdapter[Any] = TypeAdapter(field_alias)

    with pytest.raises(ValidationError, match=expected_message):
        alias_adapter.validate_python(bad_value)


def build_chat_message() -> ChatMessage:
    """Return a valid ChatMessage the evolve tests can change one field of."""
    built_message = ChatMessage(
        message_id=make_message_id("msg-1"),
        chat_id=make_chat_id("chat-1"),
        sender=make_user_id("user-1"),
        text="what is the price",
        reply_to=None,
        received_at=datetime(2026, 11, 21, 12, 0, tzinfo=UTC),
        seq=make_seq(0),
    )

    return built_message


def build_request() -> Request:
    """Return a valid Request with a nested spec, a non-empty depends_on and two tickers."""
    built_spec = RequestSpec(
        question="what is the price",
        tickers=("AAPL", "MSFT"),
        as_of=datetime(2026, 11, 21, 12, 0, tzinfo=UTC),
        cost_class="quick",
    )

    built_request = Request(
        request_id=make_request_id("req-1"),
        chat_id=make_chat_id("chat-1"),
        requester=make_user_id("user-1"),
        origin_message_id=make_message_id("msg-1"),
        seq=make_seq(2),
        revision=make_revision(3),
        spec=built_spec,
        state=RequestState.RUNNING,
        depends_on=frozenset([make_request_id("req-0")]),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset([make_worker_id("worker-1")]),
    )

    return built_request


def test_evolve_applies_a_valid_change() -> None:
    """A valid change comes back on a new model of the same concrete type."""
    chat_message = build_chat_message()

    evolved_message = evolve(chat_message, text="what is the close")

    assert isinstance(evolved_message, ChatMessage)

    assert evolved_message.text == "what is the close"

    assert evolved_message.message_id == chat_message.message_id

    assert chat_message.text == "what is the price"


def test_evolve_rejects_a_change_model_copy_would_have_accepted() -> None:
    """model_copy writes a blank id and an empty text straight in, and evolve refuses both."""
    chat_message = build_chat_message()

    bad_changes: dict[str, Any] = {"chat_id": "   ", "text": ""}

    copied_message = chat_message.model_copy(update=bad_changes)

    assert copied_message.chat_id == "   "

    assert copied_message.text == ""

    with pytest.raises(ValidationError):
        evolve(chat_message, **bad_changes)


def test_evolve_re_runs_model_level_validators() -> None:
    """A change no field validator could catch is still rejected by the model validators."""
    chat_message = build_chat_message()

    self_reply_id = chat_message.message_id

    copied_message = chat_message.model_copy(update={"reply_to": self_reply_id})

    assert copied_message.reply_to == copied_message.message_id

    with pytest.raises(ValidationError, match="reply_to must not equal message_id"):
        evolve(chat_message, reply_to=self_reply_id)

    request = build_request()

    with pytest.raises(ValidationError, match="posted_revision must be None"):
        evolve(request, posted_revision=make_revision(3))


def test_evolve_with_no_changes_returns_an_equal_model() -> None:
    """An unchanged evolve round-trips a nested spec, a frozenset and a tuple of tickers."""
    request = build_request()

    evolved_request = evolve(request)

    assert evolved_request == request

    assert evolved_request is not request

    assert evolved_request.spec == request.spec

    assert evolved_request.depends_on == request.depends_on

    assert evolved_request.spec.tickers == request.spec.tickers


class CanonicalProbe(BaseModel):
    """A throwaway model whose dump holds one value of every kind ``canonical_json`` renders.

    ``canonical_json`` works on whatever ``model_dump()`` produces rather than on the fields it
    came from, so the only way to reach its rendering rules is through a model that really
    carries each shape. No domain model carries bytes, a naive timestamp or a bare date, which is
    why this probe does: those are the three shapes the canonical form refuses, and a refusal
    nothing exercises is a refusal nobody has checked.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    nothing: str | None

    flag: bool

    count: int

    ratio: float

    label: str

    moment: UtcDatetime

    state: RequestState

    tags: frozenset[str]

    order: tuple[int, ...]

    index: dict[str, int]


def build_canonical_probe_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for the canonical probe."""
    arguments: dict[str, Any] = {
        "nothing": None,
        "flag": True,
        "count": 7,
        "ratio": 1.5,
        "label": 'he said "hi"\n',
        "moment": datetime(2026, 3, 1, 12, 0, tzinfo=UTC),
        "state": RequestState.QUEUED,
        "tags": frozenset({"b", "a"}),
        "order": (3, 1, 2),
        "index": {"z": 1, "a": 2},
    }

    return arguments


EXPECTED_CANONICAL_TEXT = (
    '{"count":7,"flag":true,"index":{"a":2,"z":1},"label":"he said \\"hi\\"\\n",'
    '"moment":"2026-03-01T12:00:00.000000Z","nothing":null,"order":[3,1,2],'
    '"ratio":1.5,"state":"QUEUED","tags":["a","b"]}'
)


def test_canonical_json_renders_every_shape_a_dumped_model_can_hold() -> None:
    """One text, with sorted object keys, sorted set elements and the sequence's own order."""
    probe = CanonicalProbe(**build_canonical_probe_arguments())

    canonical_text = canonical_json(probe)

    assert canonical_text == EXPECTED_CANONICAL_TEXT


def test_canonical_json_renders_a_false_flag_as_false() -> None:
    """``bool`` is rendered before ``int``, so False must not come out as the integer zero."""
    arguments = build_canonical_probe_arguments()

    arguments["flag"] = False

    probe = CanonicalProbe(**arguments)

    canonical_text = canonical_json(probe)

    assert '"flag":false' in canonical_text


def test_canonical_json_gives_two_equal_models_the_same_text() -> None:
    """Which is the whole point: a frozenset dumps in iteration order and equal must mean equal.

    ``model_dump_json()`` does not promise this and part 1.5 reproduced two equal models dumping
    different bytes, which is why comparisons and hashes of model content go through this form.
    """
    first_arguments = build_canonical_probe_arguments()

    first_arguments["tags"] = frozenset({"a", "b", "c"})

    second_arguments = build_canonical_probe_arguments()

    second_arguments["tags"] = frozenset({"c", "b", "a"})

    first_probe = CanonicalProbe(**first_arguments)

    second_probe = CanonicalProbe(**second_arguments)

    assert first_probe == second_probe

    assert canonical_json(first_probe) == canonical_json(second_probe)


def test_canonical_json_keeps_a_sequence_in_its_own_order() -> None:
    """A list's order is part of its value, so two orders are two different values."""
    first_arguments = build_canonical_probe_arguments()

    first_arguments["order"] = (1, 2)

    second_arguments = build_canonical_probe_arguments()

    second_arguments["order"] = (2, 1)

    first_text = canonical_json(CanonicalProbe(**first_arguments))

    second_text = canonical_json(CanonicalProbe(**second_arguments))

    assert first_text != second_text


def test_canonical_json_writes_every_timestamp_in_utc_with_six_digits() -> None:
    """One instant has one spelling, whatever offset it arrived with."""
    arguments = build_canonical_probe_arguments()

    arguments["moment"] = datetime(2026, 3, 1, 12, 0, 0, 123456, tzinfo=UTC)

    canonical_text = canonical_json(CanonicalProbe(**arguments))

    assert '"moment":"2026-03-01T12:00:00.123456Z"' in canonical_text


class NaiveMomentProbe(BaseModel):
    """A model whose timestamp carries no zone, which no domain model allows."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    moment: datetime


def test_canonical_json_refuses_a_naive_timestamp() -> None:
    """A naive timestamp means whatever zone the reader is in, which is the opposite of stable."""
    probe = NaiveMomentProbe(moment=datetime(2026, 3, 1, 12, 0))

    with pytest.raises(ValueError, match="aware datetime"):
        canonical_json(probe)


def test_canonical_json_converts_a_timestamp_that_arrived_in_another_zone() -> None:
    """The refusal is about being naive, not about being elsewhere: an offset is converted."""
    elsewhere = datetime(2026, 3, 1, 17, 30, tzinfo=NON_UTC_ZONE)

    probe = NaiveMomentProbe(moment=elsewhere)

    canonical_text = canonical_json(probe)

    assert canonical_text == '{"moment":"2026-03-01T12:00:00.000000Z"}'


class RatioProbe(BaseModel):
    """A model carrying one float, so the non-finite cases are reachable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ratio: float


NON_FINITE_RATIOS = [float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("ratio", NON_FINITE_RATIOS)
def test_canonical_json_refuses_a_float_json_cannot_hold(ratio: float) -> None:
    """JSON has no NaN and no infinity, so there is no canonical text to give."""
    probe = RatioProbe(ratio=ratio)

    with pytest.raises(ValueError, match="finite float"):
        canonical_json(probe)


class BytesProbe(BaseModel):
    """A model carrying bytes, which the canonical form has no spelling for."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    blob: bytes


def test_canonical_json_refuses_bytes() -> None:
    """Bytes could be base64, hex or a string, and picking one silently is worse than refusing."""
    probe = BytesProbe(blob=b"abc")

    with pytest.raises(ValueError, match="bytes"):
        canonical_json(probe)


class DateProbe(BaseModel):
    """A model carrying a bare date, which is neither a datetime nor a string."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    day: date


def test_canonical_json_refuses_a_value_it_has_no_rendering_for() -> None:
    """A bare date is the readiest example, and the message names the type it could not render."""
    probe = DateProbe(day=date(2026, 3, 1))

    with pytest.raises(ValueError, match="date"):
        canonical_json(probe)


class NumberKeyedProbe(BaseModel):
    """A model whose mapping is keyed by numbers rather than by strings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: dict[int, str]


def test_canonical_json_refuses_an_object_key_that_is_not_a_string() -> None:
    """A non-string key has no JSON spelling and no obvious order, so it is refused."""
    probe = NumberKeyedProbe(index={1: "a"})

    with pytest.raises(ValueError, match="string object keys"):
        canonical_json(probe)


class MixedSetProbe(BaseModel):
    """A model whose set holds something other than strings, to pin how a set is ordered."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    numbers: frozenset[int]


def test_canonical_json_sorts_a_set_by_its_rendered_text() -> None:
    """Rendering first and sorting the texts is what gives a set of anything one order.

    Sorting the elements themselves would work for strings and numbers and fail for a set of
    mixed or nested values, so the order is by text: ``"10"`` sorts before ``"9"``.
    """
    probe = MixedSetProbe(numbers=frozenset({9, 10}))

    canonical_text = canonical_json(probe)

    assert canonical_text == '{"numbers":[10,9]}'


def test_canonical_json_renders_a_real_domain_model() -> None:
    """The form exists for the domain's own models, so one of those is rendered too."""
    request_spec = RequestSpec(
        question="what is the price",
        tickers=("NVDA",),
        as_of=datetime(2026, 3, 1, tzinfo=UTC),
        cost_class="quick",
    )

    canonical_text = canonical_json(request_spec)

    expected_text = (
        '{"as_of":"2026-03-01T00:00:00.000000Z","cost_class":"quick",'
        '"question":"what is the price","tickers":["NVDA"]}'
    )

    assert canonical_text == expected_text


def test_evolve_can_change_a_field_named_model() -> None:
    """A model with a field called ``model`` must still be evolvable.

    ``evolve``'s first parameter is named ``model`` too, so without the positional-only slash the
    keyword collides with it and the call raises ``TypeError``. ``ModelRequest`` in the model port
    has exactly that field, and because ``model_copy(update=...)`` is banned under ``src/`` there
    would be no sanctioned way to change it at all. A ``pydantic`` model is used here rather than
    importing a port, so the test stays inside ``domain/``.
    """

    class CarriesAModelField(BaseModel):
        model_config = ConfigDict(frozen=True, extra="forbid")

        model: str

        label: str

    original = CarriesAModelField(model="first", label="unchanged")

    changed = evolve(original, model="second")

    assert changed.model == "second"

    assert changed.label == "unchanged"
