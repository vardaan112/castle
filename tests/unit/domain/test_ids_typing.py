# pyright: reportUnnecessaryTypeIgnoreComment=true
"""Static proof that the identifier types are not interchangeable.

Each misuse below is a pyright error that is silenced with a targeted ignore. This file also turns
on reportUnnecessaryTypeIgnoreComment, so if any of these ever stops being an error, pyright fails
on the now-unneeded ignore. That is what keeps the proof honest.
"""

from chatagent.domain.ids import (
    ChatId,
    EventId,
    MessageId,
    ModelCallId,
    RequestId,
    Revision,
    Seq,
    UserId,
    WorkerId,
    make_chat_id,
    make_event_id,
    make_message_id,
    make_model_call_id,
    make_request_id,
    make_revision,
    make_seq,
    make_user_id,
    make_worker_id,
)


def accepts_chat_id(chat_id: ChatId) -> ChatId:
    """Return the ChatId it was given."""
    return chat_id


def accepts_request_id(request_id: RequestId) -> RequestId:
    """Return the RequestId it was given."""
    return request_id


def accepts_message_id(message_id: MessageId) -> MessageId:
    """Return the MessageId it was given."""
    return message_id


def accepts_event_id(event_id: EventId) -> EventId:
    """Return the EventId it was given."""
    return event_id


def accepts_worker_id(worker_id: WorkerId) -> WorkerId:
    """Return the WorkerId it was given."""
    return worker_id


def accepts_model_call_id(model_call_id: ModelCallId) -> ModelCallId:
    """Return the ModelCallId it was given."""
    return model_call_id


def accepts_user_id(user_id: UserId) -> UserId:
    """Return the UserId it was given."""
    return user_id


def accepts_seq(sequence_number: Seq) -> Seq:
    """Return the Seq it was given."""
    return sequence_number


def accepts_revision(revision_number: Revision) -> Revision:
    """Return the Revision it was given."""
    return revision_number


def test_correct_usage_type_checks_without_any_ignore() -> None:
    """Passing each value to its own parameter needs no ignore comment."""
    chat_id = make_chat_id("chat-1")

    request_id = make_request_id("request-1")

    message_id = make_message_id("message-1")

    user_id = make_user_id("user-1")

    event_id = make_event_id("event-1")

    worker_id = make_worker_id("worker-1")

    model_call_id = make_model_call_id("model-call-1")

    sequence_number = make_seq(0)

    revision_number = make_revision(1)

    assert accepts_chat_id(chat_id) == chat_id

    assert accepts_request_id(request_id) == request_id

    assert accepts_message_id(message_id) == message_id

    assert accepts_user_id(user_id) == user_id

    assert accepts_event_id(event_id) == event_id

    assert accepts_worker_id(worker_id) == worker_id

    assert accepts_model_call_id(model_call_id) == model_call_id

    assert accepts_seq(sequence_number) == sequence_number

    assert accepts_revision(revision_number) == revision_number


def test_misuse_is_a_type_error() -> None:
    """Each line here is a pyright error; the ignores prove the ids are distinct types."""
    request_id = make_request_id("request-1")

    revision_number = make_revision(1)

    assert accepts_chat_id(request_id) == request_id  # pyright: ignore[reportArgumentType]

    assert accepts_chat_id("chat-1") == "chat-1"  # pyright: ignore[reportArgumentType]

    assert accepts_seq(revision_number) == revision_number  # pyright: ignore[reportArgumentType]
