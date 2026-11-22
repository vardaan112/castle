"""Pydantic field aliases that validate through the id constructors.

Every id and timestamp field uses one of these aliases instead of the bare ``NewType``, so a value
that arrives from JSON or from a test fixture passes exactly the same validation the ``make_*``
constructors apply. Without them a model would accept an empty ``ChatId`` that the constructor
would have rejected. Fields that are not ids or timestamps, such as ``text`` and ``tickers``, carry
their own constraints on the model instead.

Two routes skip these aliases entirely and are known limits rather than defended paths:
``model_construct()`` runs no validation at all, and ``model_copy(update=...)`` does not re-validate
the fields it replaces.
"""

from datetime import datetime, timedelta
from typing import Annotated

from pydantic import AfterValidator

from chatagent.domain.ids import (
    ArgsHash,
    ChatId,
    EventId,
    MessageId,
    ModelCallId,
    PostKey,
    RequestId,
    Revision,
    Seq,
    UserId,
    WorkerId,
    make_args_hash,
    make_chat_id,
    make_event_id,
    make_message_id,
    make_model_call_id,
    make_post_key,
    make_request_id,
    make_revision,
    make_seq,
    make_user_id,
    make_worker_id,
)

__all__ = [
    "UTC_OFFSET",
    "ArgsHashField",
    "ChatIdField",
    "EventIdField",
    "MessageIdField",
    "ModelCallIdField",
    "PostKeyField",
    "RequestIdField",
    "RevisionField",
    "SeqField",
    "UserIdField",
    "UtcDatetime",
    "WorkerIdField",
    "validated_utc_datetime",
]

UTC_OFFSET = timedelta(0)


def validated_utc_datetime(value: datetime) -> datetime:
    """Return the value when it is an aware UTC datetime.

    Args:
        value: The candidate timestamp.

    Returns:
        The value, unchanged.

    Raises:
        ValueError: If the value is naive or carries an offset other than UTC.
    """
    value_offset = value.utcoffset()

    if value_offset is None:
        naive_message = "datetime must be timezone-aware and in UTC, got a naive value"

        raise ValueError(naive_message)

    if value_offset != UTC_OFFSET:
        offset_message = f"datetime must be in UTC, got offset {value_offset}"

        raise ValueError(offset_message)

    return value


ChatIdField = Annotated[ChatId, AfterValidator(make_chat_id)]

RequestIdField = Annotated[RequestId, AfterValidator(make_request_id)]

MessageIdField = Annotated[MessageId, AfterValidator(make_message_id)]

UserIdField = Annotated[UserId, AfterValidator(make_user_id)]

EventIdField = Annotated[EventId, AfterValidator(make_event_id)]

WorkerIdField = Annotated[WorkerId, AfterValidator(make_worker_id)]

ModelCallIdField = Annotated[ModelCallId, AfterValidator(make_model_call_id)]

PostKeyField = Annotated[PostKey, AfterValidator(make_post_key)]

ArgsHashField = Annotated[ArgsHash, AfterValidator(make_args_hash)]

SeqField = Annotated[Seq, AfterValidator(make_seq)]

RevisionField = Annotated[Revision, AfterValidator(make_revision)]

UtcDatetime = Annotated[datetime, AfterValidator(validated_utc_datetime)]
