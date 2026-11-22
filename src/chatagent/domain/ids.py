"""Identifier and counter value types for the chat domain.

Every identifier is a ``typing.NewType`` over ``str`` rather than a bare ``str``, so pyright
rejects a ``RequestId`` passed where a ``ChatId`` is expected even though both are strings at
runtime. The distinction is static only: it has no representation on the value, so an id is still
just a string in memory, and Pydantic v2 validates ``NewType`` natively.

``Seq`` and ``Revision`` are ``NewType`` over ``int`` for the same reason. A ``NewType`` cannot
carry methods, so the successor of a counter is a module-level function rather than ``next()``.
"""

from typing import NewType

__all__ = [
    "FIRST_REVISION",
    "FIRST_SEQ",
    "MAX_ID_LENGTH",
    "ArgsHash",
    "ChatId",
    "EventId",
    "MessageId",
    "ModelCallId",
    "PostKey",
    "RequestId",
    "Revision",
    "Seq",
    "UserId",
    "WorkerId",
    "make_args_hash",
    "make_chat_id",
    "make_event_id",
    "make_message_id",
    "make_model_call_id",
    "make_post_key",
    "make_request_id",
    "make_revision",
    "make_seq",
    "make_user_id",
    "make_worker_id",
    "next_revision",
    "next_seq",
]

ChatId = NewType("ChatId", str)

RequestId = NewType("RequestId", str)

MessageId = NewType("MessageId", str)

UserId = NewType("UserId", str)

EventId = NewType("EventId", str)

WorkerId = NewType("WorkerId", str)

ModelCallId = NewType("ModelCallId", str)

PostKey = NewType("PostKey", str)

ArgsHash = NewType("ArgsHash", str)

Seq = NewType("Seq", int)

Revision = NewType("Revision", int)

FIRST_SEQ: Seq = Seq(0)

FIRST_REVISION: Revision = Revision(1)

MAX_ID_LENGTH = 128


def _validated_id_text(raw: str, type_name: str) -> str:
    """Return the raw text when it is a usable id, naming the type in any error.

    Args:
        raw: The candidate identifier text.
        type_name: The identifier type, used in the error message.

    Returns:
        The raw text, unchanged.

    Raises:
        ValueError: If the text is empty, whitespace only, or longer than MAX_ID_LENGTH.
    """
    stripped_text = raw.strip()

    stripped_length = len(stripped_text)

    if stripped_length == 0:
        empty_message = f"{type_name} must not be empty or whitespace only"

        raise ValueError(empty_message)

    raw_length = len(raw)

    if raw_length > MAX_ID_LENGTH:
        long_message = f"{type_name} must be at most {MAX_ID_LENGTH} characters, got {raw_length}"

        raise ValueError(long_message)

    return raw


def make_chat_id(raw: str) -> ChatId:
    """Return a validated ChatId, or raise ValueError when the text is not a usable id."""
    validated_text = _validated_id_text(raw, ChatId.__name__)

    chat_id = ChatId(validated_text)

    return chat_id


def make_request_id(raw: str) -> RequestId:
    """Return a validated RequestId, or raise ValueError when the text is not a usable id."""
    validated_text = _validated_id_text(raw, RequestId.__name__)

    request_id = RequestId(validated_text)

    return request_id


def make_message_id(raw: str) -> MessageId:
    """Return a validated MessageId, or raise ValueError when the text is not a usable id."""
    validated_text = _validated_id_text(raw, MessageId.__name__)

    message_id = MessageId(validated_text)

    return message_id


def make_user_id(raw: str) -> UserId:
    """Return a validated UserId, or raise ValueError when the text is not a usable id."""
    validated_text = _validated_id_text(raw, UserId.__name__)

    user_id = UserId(validated_text)

    return user_id


def make_event_id(raw: str) -> EventId:
    """Return a validated EventId, or raise ValueError when the text is not a usable id."""
    validated_text = _validated_id_text(raw, EventId.__name__)

    event_id = EventId(validated_text)

    return event_id


def make_worker_id(raw: str) -> WorkerId:
    """Return a validated WorkerId, or raise ValueError when the text is not a usable id."""
    validated_text = _validated_id_text(raw, WorkerId.__name__)

    worker_id = WorkerId(validated_text)

    return worker_id


def make_model_call_id(raw: str) -> ModelCallId:
    """Return a validated ModelCallId, or raise ValueError when the text is not a usable id."""
    validated_text = _validated_id_text(raw, ModelCallId.__name__)

    model_call_id = ModelCallId(validated_text)

    return model_call_id


def make_post_key(raw: str) -> PostKey:
    """Return a validated PostKey, or raise ValueError when the text is not a usable key."""
    validated_text = _validated_id_text(raw, PostKey.__name__)

    post_key = PostKey(validated_text)

    return post_key


def make_args_hash(raw: str) -> ArgsHash:
    """Return a validated ArgsHash, or raise ValueError when the text is not a usable hash."""
    validated_text = _validated_id_text(raw, ArgsHash.__name__)

    args_hash = ArgsHash(validated_text)

    return args_hash


def make_seq(n: int) -> Seq:
    """Return a validated Seq.

    Args:
        n: The candidate arrival position.

    Returns:
        The validated Seq.

    Raises:
        ValueError: If n is negative.
    """
    if n < 0:
        negative_message = f"Seq must be at least 0, got {n}"

        raise ValueError(negative_message)

    sequence_number = Seq(n)

    return sequence_number


def make_revision(n: int) -> Revision:
    """Return a validated Revision.

    Args:
        n: The candidate revision number.

    Returns:
        The validated Revision.

    Raises:
        ValueError: If n is below the first revision.
    """
    if n < 1:
        below_first_message = f"Revision must be at least 1, got {n}"

        raise ValueError(below_first_message)

    revision_number = Revision(n)

    return revision_number


def next_seq(s: Seq) -> Seq:
    """Return the Seq that immediately follows s."""
    incremented_value = s + 1

    following_seq = Seq(incremented_value)

    return following_seq


def next_revision(r: Revision) -> Revision:
    """Return the Revision that immediately follows r."""
    incremented_value = r + 1

    following_revision = Revision(incremented_value)

    return following_revision
