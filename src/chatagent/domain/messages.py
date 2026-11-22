"""The ChatMessage, OutgoingPost and Reaction models.

Every model is frozen and forbids unknown fields, so a message cannot be mutated after ingest and a
typo in a payload is a validation error rather than a silently dropped value.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chatagent.domain.fields import (
    ChatIdField,
    MessageIdField,
    PostKeyField,
    SeqField,
    UserIdField,
    UtcDatetime,
)

__all__ = [
    "MAX_EMOJI_LENGTH",
    "MAX_TEXT_LENGTH",
    "MIN_EMOJI_LENGTH",
    "MIN_TEXT_LENGTH",
    "ChatMessage",
    "OutgoingPost",
    "Reaction",
]

MIN_TEXT_LENGTH = 1

MAX_TEXT_LENGTH = 4000

MIN_EMOJI_LENGTH = 1

MAX_EMOJI_LENGTH = 16


class ChatMessage(BaseModel):
    """One message delivered by the gateway, stamped with its per-chat arrival position."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: MessageIdField

    chat_id: ChatIdField

    sender: UserIdField

    text: str = Field(min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH)

    reply_to: MessageIdField | None

    received_at: UtcDatetime

    seq: SeqField

    @model_validator(mode="after")
    def check_reply_to_is_not_self(self) -> "ChatMessage":
        """Reject a message that quotes itself.

        Returns:
            The validated message.

        Raises:
            ValueError: If reply_to equals message_id.
        """
        if self.reply_to is None:
            return self

        if self.reply_to == self.message_id:
            self_reply_message = "reply_to must not equal message_id"

            raise ValueError(self_reply_message)

        return self


class OutgoingPost(BaseModel):
    """A post the outbox intends to send, keyed so a retry cannot duplicate it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    post_key: PostKeyField

    chat_id: ChatIdField

    text: str = Field(min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH)

    reply_to: MessageIdField | None


class Reaction(BaseModel):
    """An emoji acknowledgement attached to a message, keyed like any other post."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    post_key: PostKeyField

    chat_id: ChatIdField

    message_id: MessageIdField

    emoji: str = Field(min_length=MIN_EMOJI_LENGTH, max_length=MAX_EMOJI_LENGTH)
