"""Tests for the Pydantic field aliases, the UTC datetime rule and the evolve helper."""

from datetime import UTC, datetime, timedelta, timezone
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
