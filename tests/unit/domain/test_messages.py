"""Table-driven tests for InboundMessage, ChatMessage, OutgoingPost and Reaction."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from hypothesis import given
from pydantic import BaseModel, ValidationError

from chatagent.domain.messages import (
    MAX_EMOJI_LENGTH,
    MAX_TEXT_LENGTH,
    ChatMessage,
    InboundMessage,
    OutgoingPost,
    Reaction,
)
from tests.strategies import CHAT_MESSAGES, INBOUND_MESSAGES, OUTGOING_POSTS, REACTIONS

ArgumentBuilder = Callable[[], dict[str, Any]]

RECEIVED_AT = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)


def first_field_name_of(model_class: type[BaseModel]) -> str:
    """Return the name of the first declared field on a model."""
    for field_name in model_class.model_fields:
        return field_name

    missing_fields_message = "model has no fields"

    raise AssertionError(missing_fields_message)


def build_chat_message_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for ChatMessage."""
    arguments: dict[str, Any] = {
        "message_id": "message-1",
        "chat_id": "chat-1",
        "sender": "alice",
        "text": "NVDA price?",
        "reply_to": None,
        "received_at": RECEIVED_AT,
        "seq": 0,
    }

    return arguments


def build_outgoing_post_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for OutgoingPost."""
    arguments: dict[str, Any] = {
        "post_key": "request-1:1:ack",
        "chat_id": "chat-1",
        "text": "On it.",
        "reply_to": "message-1",
    }

    return arguments


def build_reaction_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for Reaction."""
    arguments: dict[str, Any] = {
        "post_key": "request-1:1:ack",
        "chat_id": "chat-1",
        "message_id": "message-1",
        "emoji": "eyes",
    }

    return arguments


BAD_CHAT_MESSAGE_CASES = [
    ("text", {"text": ""}),
    ("text", {"text": "a" * (MAX_TEXT_LENGTH + 1)}),
    ("reply_to", {"reply_to": "message-1"}),
    ("chat_id", {"chat_id": "   "}),
    ("seq", {"seq": -1}),
    ("received_at", {"received_at": datetime(2026, 11, 21, 12, 0)}),
]


def test_chat_message_accepts_a_valid_payload() -> None:
    """A well-formed message keeps every value it was given."""
    arguments = build_chat_message_arguments()

    chat_message = ChatMessage(**arguments)

    assert chat_message.message_id == "message-1"

    assert chat_message.text == "NVDA price?"

    assert chat_message.reply_to is None

    assert chat_message.received_at == RECEIVED_AT

    assert chat_message.seq == 0


@pytest.mark.parametrize(("field_name", "override"), BAD_CHAT_MESSAGE_CASES)
def test_chat_message_rejects_bad_field(field_name: str, override: dict[str, Any]) -> None:
    """Each validator rejects its own bad case, and the error names the field."""
    arguments = build_chat_message_arguments()

    arguments.update(override)

    with pytest.raises(ValidationError, match=field_name):
        ChatMessage(**arguments)


def test_chat_message_keeps_text_untrimmed() -> None:
    """Message text is stored exactly as the platform delivered it."""
    arguments = build_chat_message_arguments()

    arguments["text"] = "  spaced  "

    chat_message = ChatMessage(**arguments)

    assert chat_message.text == "  spaced  "


def test_chat_message_text_limit_is_four_thousand_characters() -> None:
    """The spec limit is 4000: a message of exactly that length is kept, one more is refused."""
    arguments = build_chat_message_arguments()

    arguments["text"] = "a" * 4000

    chat_message = ChatMessage(**arguments)

    assert len(chat_message.text) == 4000

    arguments["text"] = "a" * 4001

    with pytest.raises(ValidationError, match="text"):
        ChatMessage(**arguments)


def test_reaction_emoji_limit_is_sixteen_characters() -> None:
    """The spec limit is 16: an emoji of exactly that length is kept, one more is refused."""
    arguments = build_reaction_arguments()

    arguments["emoji"] = "e" * 16

    reaction = Reaction(**arguments)

    assert len(reaction.emoji) == 16

    arguments["emoji"] = "e" * 17

    with pytest.raises(ValidationError, match="emoji"):
        Reaction(**arguments)


def test_outgoing_post_accepts_a_valid_payload_and_rejects_empty_text() -> None:
    """An outgoing post carries its key and quotes a message, and needs real text."""
    arguments = build_outgoing_post_arguments()

    outgoing_post = OutgoingPost(**arguments)

    assert outgoing_post.post_key == "request-1:1:ack"

    assert outgoing_post.reply_to == "message-1"

    arguments["text"] = ""

    with pytest.raises(ValidationError, match="text"):
        OutgoingPost(**arguments)


def test_reaction_accepts_a_valid_payload_and_rejects_an_oversized_emoji() -> None:
    """A reaction names the message it decorates and keeps the emoji short."""
    arguments = build_reaction_arguments()

    reaction = Reaction(**arguments)

    assert reaction.message_id == "message-1"

    arguments["emoji"] = "e" * (MAX_EMOJI_LENGTH + 1)

    with pytest.raises(ValidationError, match="emoji"):
        Reaction(**arguments)


MODEL_ARGUMENT_BUILDERS = [
    (ChatMessage, build_chat_message_arguments),
    (OutgoingPost, build_outgoing_post_arguments),
    (Reaction, build_reaction_arguments),
]


@pytest.mark.parametrize(("model_class", "builder"), MODEL_ARGUMENT_BUILDERS)
def test_model_is_frozen_and_forbids_unknown_fields(
    model_class: type[BaseModel], builder: ArgumentBuilder
) -> None:
    """Every message model refuses mutation and refuses a field it does not declare."""
    arguments = builder()

    built_model = model_class(**arguments)

    first_field_name = first_field_name_of(model_class)

    with pytest.raises(ValidationError):
        setattr(built_model, first_field_name, "anything")

    arguments["surprise"] = "value"

    with pytest.raises(ValidationError, match="surprise"):
        model_class(**arguments)


@pytest.mark.parametrize(("model_class", "builder"), MODEL_ARGUMENT_BUILDERS)
def test_model_survives_a_json_round_trip(
    model_class: type[BaseModel], builder: ArgumentBuilder
) -> None:
    """Dumping to JSON mode and validating back returns an equal model."""
    arguments = builder()

    built_model = model_class(**arguments)

    dumped = built_model.model_dump(mode="json")

    rebuilt_model = model_class.model_validate(dumped)

    assert rebuilt_model == built_model


@given(CHAT_MESSAGES)
def test_generated_chat_message_survives_a_json_round_trip(chat_message: ChatMessage) -> None:
    """Any generated message round trips through JSON unchanged."""
    dumped = chat_message.model_dump(mode="json")

    rebuilt_message = ChatMessage.model_validate(dumped)

    assert rebuilt_message == chat_message


@given(OUTGOING_POSTS)
def test_generated_outgoing_post_survives_a_json_round_trip(outgoing_post: OutgoingPost) -> None:
    """Any generated post round trips through JSON unchanged."""
    dumped = outgoing_post.model_dump(mode="json")

    rebuilt_post = OutgoingPost.model_validate(dumped)

    assert rebuilt_post == outgoing_post


@given(REACTIONS)
def test_generated_reaction_survives_a_json_round_trip(reaction: Reaction) -> None:
    """Any generated reaction round trips through JSON unchanged."""
    dumped = reaction.model_dump(mode="json")

    rebuilt_reaction = Reaction.model_validate(dumped)

    assert rebuilt_reaction == reaction


def test_inbound_message_is_a_chat_message_without_a_seq() -> None:
    """The two models differ by exactly one field, and that field is the chat's to stamp.

    A gateway reports what it saw; only the actor that owns the chat knows the message's place in
    that chat's arrival order. If this ever drifts, something has either taught a gateway to guess a
    seq or dropped a field the log needs, and both are worth a failing test.
    """
    inbound_fields = set(InboundMessage.model_fields)

    chat_fields = set(ChatMessage.model_fields)

    only_in_chat = chat_fields - inbound_fields

    assert only_in_chat == {"seq"}

    only_in_inbound = inbound_fields - chat_fields

    assert only_in_inbound == set()


def test_inbound_message_rejects_a_message_that_quotes_itself() -> None:
    """The self-reply rule is the one validator the model carries, so it is pinned here too.

    The rule lives on both models rather than on a shared base, because sharing a base would make
    the seq difference a subclass relationship, and an ``InboundMessage`` is not a kind of
    ``ChatMessage``: it is the same message before the chat has placed it.
    """
    arguments: dict[str, Any] = {
        "message_id": "m-1",
        "chat_id": "c-1",
        "sender": "alice",
        "text": "hello",
        "reply_to": "m-1",
        "received_at": RECEIVED_AT,
    }

    with pytest.raises(ValidationError, match="reply_to must not equal message_id"):
        InboundMessage(**arguments)


def test_inbound_message_accepts_a_quote_of_another_message() -> None:
    """A reply that names a different message is the ordinary case and must be accepted."""
    arguments: dict[str, Any] = {
        "message_id": "m-2",
        "chat_id": "c-1",
        "sender": "bob",
        "text": "what about NVDA?",
        "reply_to": "m-1",
        "received_at": RECEIVED_AT,
    }

    inbound_message = InboundMessage(**arguments)

    assert inbound_message.reply_to == "m-1"


@given(inbound_message=INBOUND_MESSAGES)
def test_generated_inbound_message_survives_a_json_round_trip(
    inbound_message: InboundMessage,
) -> None:
    """Anything the strategy can draw survives a trip through JSON unchanged."""
    serialised = inbound_message.model_dump_json()

    restored = InboundMessage.model_validate_json(serialised)

    assert restored == inbound_message
