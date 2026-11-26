"""The chat platform as the system sees it: messages in, posts and reactions out.

The protocol is deliberately the weakest shape a real group chat offers. There is **no** ``edit``
and no typing indicator, matching an iMessage group, because a design that can edit a post would
answer "the answer changed" by rewriting history, and this system answers it by posting a revision
that quotes the question again. A platform that can edit is free to; nothing here may depend on it.

``post`` and ``react`` both take a domain model rather than loose arguments. The models already
carry and validate every field, and both carry the ``post_key`` that makes the call idempotent:
``PostIntended`` is appended, then the gateway is called, then ``PostConfirmed`` is appended, so a
crash between the first two leaves a post that will be retried under the same key. The gateway, not
the caller, is what makes that retry safe.

**A send that raises must either have reached nobody, or have recorded its key.** This is what
makes a retry safe. An adapter that recorded the key only after a successful round trip would be
reading the rest of this docstring correctly and would still post twice when a request times out
after the platform accepted it. ``tests/contracts/gateway_contract.py`` checks both halves on every
gateway: its refusal tests assert the record did not grow, and its harness can arm a send the
platform takes before the answer is lost, which is the half that costs a duplicate in the chat.

The seen keys are **one namespace, not one per kind**. A key carries one send, so a key a post has
used is refused for a reaction and the other way round, as a `RejectedSendError`. `SPEC.md` gives
the gateway *a set* of seen keys, and two namespaces would let one key carry both — reachable today
by any hand-built key, because `PostKey` does not yet enforce the outbox's format. Reusing a key
for the **same** kind is still the idempotent replay the outbox depends on.

The error split is the part later code keys on. ``TransientSendError`` means try again, and carries
``retry_after`` when the platform said how long to wait. ``RejectedSendError`` means never: the
platform refused this post and will refuse it again, so a retry only loops for ever. The retry
rules read exactly that distinction, which is why it lives in the type rather than in a message a
caller has to parse.
"""

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from chatagent.domain.ids import MessageId
from chatagent.domain.messages import InboundMessage, OutgoingPost, Reaction

__all__ = [
    "ChatGateway",
    "GatewayError",
    "RejectedSendError",
    "TransientSendError",
]


class GatewayError(Exception):
    """Base for every refusal that comes from the chat platform rather than from this system.

    It is deliberately not a ``DomainError``: a platform refusing a post is a fact about the
    platform, not a breach of a chat's own rules, and the two are handled in different places.
    """


class TransientSendError(GatewayError):
    """A send failed in a way that may well succeed on the next attempt."""

    retry_after: float | None

    def __init__(self, retry_after: float | None = None) -> None:
        """Record how long the platform asked the caller to wait, when it said.

        Args:
            retry_after: Seconds the platform asked for before a retry, or None when it gave no
                guidance and the caller's own backoff decides.
        """
        self.retry_after = retry_after

        if retry_after is None:
            message = "the platform refused this send for now, with no retry guidance"
        else:
            message = f"the platform refused this send for now, retry after {retry_after} seconds"

        super().__init__(message)


class RejectedSendError(GatewayError):
    """A send failed permanently, so retrying it can only waste the attempt."""

    reason: str

    def __init__(self, reason: str) -> None:
        """Record why the platform refused the send for good.

        Args:
            reason: What the platform objected to, in words a log reader can act on.
        """
        self.reason = reason

        message = f"the platform rejected this send permanently: {reason}"

        super().__init__(message)


@runtime_checkable
class ChatGateway(Protocol):
    """One chat platform, as the only surface through which messages enter or leave."""

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return a stream of the messages the platform has delivered.

        Every message arrives without a ``seq``: the position in a chat's arrival order belongs to
        the actor that owns the chat, and a gateway stamping its own would be guessing.

        Returns:
            An async iterator over messages, in the order the platform delivered them.
        """
        ...

    async def post(self, post: OutgoingPost) -> MessageId:
        """Send one post, at most once per ``post_key``.

        Calling this twice with the same ``post_key`` returns the **same** ``MessageId`` and posts
        nothing the second time. That is what makes the outbox's retry safe after a crash between
        ``PostIntended`` and ``PostConfirmed``.

        A raise does not weaken that promise. If ``post`` raises after the platform accepted the
        send, a later call with the same ``post_key`` returns the original id and does not send
        again. An adapter that cannot tell an accepted send from a refused one has to make the
        platform answer the question, which is what a platform-side idempotency key is for.

        Args:
            post: What to send, carrying the key that fences it.

        Returns:
            The platform's id for the message, the same one every time for one key.

        Raises:
            TransientSendError: If the send failed but may succeed on a retry.
            RejectedSendError: If the platform refused the send permanently, including a
                ``reply_to`` naming a message it does not know, and a ``post_key`` a reaction has
                already used.
        """
        ...

    async def ack(self, message_id: MessageId) -> None:
        """Tell the platform one inbound message has been durably recorded.

        Delivery is **at least once**. A message the actor has not acked is redelivered after a
        restart, because the alternative is losing a question somebody asked: a gateway that
        dropped an unacked message would make a crash between delivery and ``MessageReceived``
        silently lose work, and nothing downstream could tell.

        At-least-once is only safe because ingest is idempotent. The actor appends
        ``MessageReceived`` first and acks after, so a crash in that gap redelivers a message the
        log already holds, and the actor drops it by id. Acking first would turn the same gap into
        a loss.

        Acking a message twice, or one this gateway never delivered, does nothing. A platform that
        answers an ack with an error about an unknown id is reporting its own forgetting, not a
        caller's mistake.

        Args:
            message_id: The message that is now safe to forget.
        """
        ...

    async def react(self, reaction: Reaction) -> None:
        """Attach one emoji to a message, at most once per ``post_key``.

        A raise does not weaken that. If ``react`` raises after the platform accepted the emoji, a
        later call with the same ``post_key`` does not react again. There is no id to return here,
        so the count is the whole promise: the chat shows the ack once.

        Args:
            reaction: The emoji and the message it belongs on, carrying the key that fences it.

        Raises:
            TransientSendError: If the reaction failed but may succeed on a retry.
            RejectedSendError: If the platform refused the reaction permanently, including a
                ``post_key`` a post has already used.
        """
        ...
