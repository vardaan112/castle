"""The web gateway: a browser is the platform, and HTTP is how messages arrive and leave.

A message arrives by `accept`, which the HTTP layer calls for a typed line, and `incoming` is the
queue the actor reads. A post goes out by being appended to a per-chat feed the page polls, so the
gateway owns the transcript and the server owns only the routes.

The part that matters is that posting is idempotent on `post_key`. A browser refresh, a retried
request or a process that died between intending a post and confirming it must not produce two
answers, so a `post_key` already in the feed hands back the id it got the first time.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

from chatagent.domain.ids import (
    ChatId,
    MessageId,
    PostKey,
    UserId,
    make_chat_id,
    make_message_id,
    make_user_id,
)
from chatagent.domain.messages import InboundMessage, OutgoingPost, Reaction
from chatagent.ports.clock import Clock
from chatagent.ports.gateway import RejectedSendError, TransientSendError

__all__ = ["FeedEntry", "WebGateway"]

MESSAGE_ID_WIDTH = 6

INBOUND_PREFIX = "web"

CROSS_KIND_REUSE_REASON = "post_key reused across kinds"
"""The words the gateway contract requires when one kind reuses the other's `post_key`.

The same literal is in `gateway_memory.py` and in the contract suite, deliberately: a shared
constant would let all three drift together and still agree, which is the one thing the suite is
meant to catch.
"""


@dataclass(frozen=True)
class FeedEntry:
    """One thing that happened in a chat, as the page renders it.

    A reaction and a post are both entries because the page shows both, and a reader has to be
    able to tell them apart without asking the server what kind of thing it is looking at.
    """

    kind: str

    message_id: str

    chat_id: str

    sender: str

    text: str

    reply_to: str | None

    post_key: str | None

    at: str


class WebGateway:
    """A `ChatGateway` whose platform is a browser polling a feed over HTTP."""

    def __init__(self, clock: Clock, id_namespace: str = "") -> None:
        """Start a gateway that has seen nothing.

        Args:
            clock: Where every entry's timestamp comes from, so a test can hold time still.
            id_namespace: A string that makes this gateway's platform ids unrepeatable, for a
                process whose log outlives it. Empty keeps the plain numbering a fresh run and
                every transcript golden expects.
        """
        self._clock = clock

        self._id_namespace = id_namespace

        self._inbound: asyncio.Queue[InboundMessage] = asyncio.Queue()

        self._feeds: dict[str, list[FeedEntry]] = {}

        self._ids_by_post_key: dict[str, MessageId] = {}

        self._keys_used_by_posts: set[str] = set()

        self._keys_used_by_reactions: set[str] = set()

        self._armed_lost_answers: list[TransientSendError] = []

        self._seen_message_ids: set[str] = set()

        self._unacked: set[str] = set()

        self._minted = 0

        self._closed = False

    def inject(
        self, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None = None
    ) -> InboundMessage:
        """Take one message a person typed into the page and queue it for the actor.

        Named `inject` to match `MemoryGateway`, so one `Runtime` can hold either and a surface
        can speak to both without asking which platform it got.

        Args:
            chat_id: The chat it arrived in.
            sender: Who sent it.
            text: What they said.
            reply_to: The message they replied to, when they did.

        Returns:
            The message as this gateway recorded it.

        Raises:
            RejectedSendError: If `reply_to` names a message this gateway has not seen.
        """
        if reply_to is not None and str(reply_to) not in self._seen_message_ids:
            unknown = f"reply_to names a message this gateway has not seen: {reply_to}"

            raise RejectedSendError(unknown)

        message_id = self._mint_message_id()

        arrived = InboundMessage(
            message_id=message_id,
            chat_id=chat_id,
            sender=sender,
            text=text,
            reply_to=reply_to,
            received_at=self._clock.now(),
        )

        self._seen_message_ids.add(str(message_id))

        self._unacked.add(str(message_id))

        self._append(
            FeedEntry(
                kind="inbound",
                message_id=str(message_id),
                chat_id=str(chat_id),
                sender=str(sender),
                text=text,
                reply_to=self._as_text(reply_to),
                post_key=None,
                at=self._clock.now().isoformat(),
            )
        )

        self._inbound.put_nowait(arrived)

        return arrived

    async def incoming(self) -> AsyncIterator[InboundMessage]:
        """Yield every message that arrives, in the order the page sent them.

        Yields:
            Each inbound message.
        """
        while not self._closed:
            arrived = await self._inbound.get()

            yield arrived

    async def post(self, post: OutgoingPost) -> MessageId:
        """Send one post, at most once per `post_key`.

        A `post_key` already in the feed hands back the id it got the first time rather than
        posting again. That is the whole reason a browser refresh or a crash between intending and
        confirming cannot show a member two copies of one answer.

        Args:
            post: What to send.

        Returns:
            The platform id the post has, new or from the first time.

        Raises:
            RejectedSendError: If `reply_to` names a message this gateway has not seen.
        """
        if str(post.post_key) in self._keys_used_by_reactions:
            raise RejectedSendError(CROSS_KIND_REUSE_REASON)

        already = self._ids_by_post_key.get(str(post.post_key))

        if already is not None:
            return already

        if post.reply_to is not None and str(post.reply_to) not in self._seen_message_ids:
            unknown = f"reply_to names a message this gateway has not seen: {post.reply_to}"

            raise RejectedSendError(unknown)

        message_id = self._mint_message_id()

        self._ids_by_post_key[str(post.post_key)] = message_id

        self._keys_used_by_posts.add(str(post.post_key))

        self._seen_message_ids.add(str(message_id))

        self._append(
            FeedEntry(
                kind="post",
                message_id=str(message_id),
                chat_id=str(post.chat_id),
                sender="bot",
                text=post.text,
                reply_to=self._as_text(post.reply_to),
                post_key=str(post.post_key),
                at=self._clock.now().isoformat(),
            )
        )

        self._raise_if_the_answer_is_armed_to_be_lost()

        return message_id

    async def ack(self, message_id: MessageId) -> None:
        """Tell the platform this message has been taken care of.

        Args:
            message_id: The message to acknowledge.
        """
        self._unacked.discard(str(message_id))

    async def react(self, reaction: Reaction) -> None:
        """Put one reaction on a message, at most once per `post_key`.

        Args:
            reaction: What to react with.

        Raises:
            RejectedSendError: If the message is one this gateway has not seen.
        """
        if str(reaction.post_key) in self._keys_used_by_posts:
            raise RejectedSendError(CROSS_KIND_REUSE_REASON)

        if str(reaction.post_key) in self._ids_by_post_key:
            return

        if str(reaction.message_id) not in self._seen_message_ids:
            unknown = f"react names a message this gateway has not seen: {reaction.message_id}"

            raise RejectedSendError(unknown)

        message_id = self._mint_message_id()

        self._ids_by_post_key[str(reaction.post_key)] = message_id

        self._keys_used_by_reactions.add(str(reaction.post_key))

        self._append(
            FeedEntry(
                kind="reaction",
                message_id=str(reaction.message_id),
                chat_id=str(reaction.chat_id),
                sender="bot",
                text=reaction.emoji,
                reply_to=None,
                post_key=str(reaction.post_key),
                at=self._clock.now().isoformat(),
            )
        )

        self._raise_if_the_answer_is_armed_to_be_lost()

    def fail_after_accept_next(self, count: int) -> None:
        """Arm the next `count` sends to be recorded and *then* raise.

        This is the fault that costs a duplicate if the gateway gets it wrong: the entry, the key
        and the id are all in place before the raise, which is what a network gateway meets as a
        timeout on a request the platform already took. A retry under the same key must find that
        key and hand back the same id rather than posting again.

        Args:
            count: How many of the next sends are accepted and then raise. Zero or less arms
                nothing.
        """
        armed: list[TransientSendError] = []

        for _ in range(count):
            armed.append(TransientSendError())

        self._armed_lost_answers = armed

    def _raise_if_the_answer_is_armed_to_be_lost(self) -> None:
        """Raise one armed failure, after the send has already been recorded.

        Raises:
            TransientSendError: Whatever `fail_after_accept_next` armed.
        """
        if len(self._armed_lost_answers) == 0:
            return

        armed_error = self._armed_lost_answers.pop(0)

        raise armed_error

    def feed(self, chat_id: ChatId, after: int = 0) -> tuple[FeedEntry, ...]:
        """Return one chat's entries from a position onward, which is what the page polls.

        Args:
            chat_id: The chat to read.
            after: How many entries the page already has.

        Returns:
            The entries it does not have yet.
        """
        held = self._feeds.get(str(chat_id), [])

        return tuple(held[after:])

    def chat_ids(self) -> tuple[str, ...]:
        """Return every chat this gateway has seen, in the order it first saw them.

        Returns:
            The chat ids.
        """
        return tuple(self._feeds.keys())

    def unacked_count(self) -> int:
        """Return how many inbound messages have not been acknowledged.

        Returns:
            The count.
        """
        return len(self._unacked)

    def redeliver(self) -> int:
        """Queue every unacknowledged message again, as a platform does after a restart.

        A post already in the feed keeps its `post_key`, so the answers a restart re-sends land on
        the entries they landed on before rather than beside them.

        Returns:
            How many messages were queued again.
        """
        queued = 0

        for one_feed in self._feeds.values():
            for one_entry in one_feed:
                if one_entry.kind != "inbound":
                    continue

                if one_entry.message_id not in self._unacked:
                    continue

                self._inbound.put_nowait(self._rebuilt(one_entry))

                queued = queued + 1

        return queued

    async def aclose(self) -> None:
        """Stop yielding from `incoming`, so a server can shut down."""
        self._closed = True

    def _rebuilt(self, entry: FeedEntry) -> InboundMessage:
        """Return one feed entry as the inbound message it was.

        Args:
            entry: The entry to rebuild.

        Returns:
            The message.
        """
        rebuilt = InboundMessage(
            message_id=make_message_id(entry.message_id),
            chat_id=make_chat_id(entry.chat_id),
            sender=make_user_id(entry.sender),
            text=entry.text,
            reply_to=None,
            received_at=self._clock.now(),
        )

        return rebuilt

    def _append(self, entry: FeedEntry) -> None:
        """Add one entry to its chat's feed, creating the feed when it is the first.

        Args:
            entry: The entry to add.
        """
        held = self._feeds.get(entry.chat_id)

        if held is None:
            held = []

            self._feeds[entry.chat_id] = held

        held.append(entry)

    def _mint_message_id(self) -> MessageId:
        """Return the next platform id, numbered in the order this gateway accepted things.

        **The number restarts at one in every process, so the number alone is not an id.** A
        process over a log that outlives it would otherwise mint an id the log already holds, and
        the actor's duplicate guard would drop that message without a trace. ``id_namespace`` is
        what makes the id unrepeatable; see ``build_gateway``, which sets it for exactly that case.

        Returns:
            The id.
        """
        self._minted = self._minted + 1

        numbered = str(self._minted).zfill(MESSAGE_ID_WIDTH)

        namespace_is_empty = len(self._id_namespace) == 0

        if namespace_is_empty:
            plain = make_message_id(f"{INBOUND_PREFIX}_{numbered}")

            return plain

        namespaced = make_message_id(f"{INBOUND_PREFIX}_{self._id_namespace}_{numbered}")

        return namespaced

    def _as_text(self, value: MessageId | PostKey | None) -> str | None:
        """Return one optional id as text, or None.

        Args:
            value: The id.

        Returns:
            The text, or None.
        """
        if value is None:
            return None

        return str(value)
