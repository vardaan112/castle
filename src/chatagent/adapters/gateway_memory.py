"""The in-memory chat platform: scripted messages in, an ordered transcript out.

This is the gateway every unit test, scenario and simulation runs against, and the reference the
web gateway of part 10.1 will be read against once it joins the shared contract suite, whose
factories hold this gateway alone today. It holds one process's worth of chat: nothing is durable,
nothing reaches a network, and the only time it knows is the time the injected ``Clock`` reports.

**One id counter, shared.** A platform hands out message ids in the order it accepted messages,
and it does not keep one sequence for the humans and another for the bot. So one counter serves
``inject`` and ``post`` alike, formatted ``msg_000001``, ``msg_000002`` and on, zero-padded to six
digits so that the ids of one gateway sort as strings in exactly the order the platform accepted
them. The first message of a gateway is number one, which is what a human reading the first line
of a transcript expects it to say, and ``FIRST_MESSAGE_NUMBER`` below is the single line that says
so. A reaction mints nothing, because a reaction is not a message on any platform this gateway
stands in for, which is also why ``react`` returns nothing.

**Idempotency has two halves.** A repeat ``post_key`` returns the same ``MessageId`` *and* leaves
the transcript the length it already was. The second half is the one an implementation drops: a
gateway that remembered the id but appended a second entry has posted twice, and the chat shows
it. So the key is looked up first and answered from the record, and only a key this gateway has
never seen reaches the part that mints an id and appends an entry.

**One key, one kind.** The seen keys are a single namespace, one mapping from key to the transcript
entry that key produced, because `SPEC.md` line 356 gives the gateway *a set* of seen keys rather
than one set per kind. A key a post has used is therefore refused for a reaction, and a key a
reaction has used is refused for a post, both as a ``RejectedSendError``: the record it collides
with does not go away, so the same call retried under the same key is refused again for the same
reason, which is exactly what the permanent error type means. Holding the entry rather than a kind
beside an optional id is what keeps ``post``'s replay returning that entry's own ``message_id``,
and it makes the write order structural rather than remembered — a key cannot be recorded before
its entry exists, because the entry is the thing recorded.

**What a failure budget may be spent on.** ``fail_next`` arms the next sends to raise, and a test
that arms one failure is testing one retry. Two kinds of call never spend from that budget. A send
this gateway refuses permanently is one: a ``reply_to`` or a reaction target it has not seen, and a
key the other kind of send has already taken. The gateway refused those rather than attempting
them, so there was no send for the platform to fail, and a budget quietly eaten by a typo in a
test's ``reply_to`` would mean the retry that test was really writing never happens. A repeat
``post_key`` of the same kind is the other: it is answered from the record without reaching the
platform at all, so it cannot fail either.

**Two budgets, for the two sides of a send.** ``fail_next`` raises before anything is minted or
recorded, which models a platform that never saw the message. ``fail_after_accept_next`` records
the entry, the key and the id and raises after, which models a platform that took the message and
an answer that was lost on the way back — the one failure a retry can turn into a duplicate, and
the one a network gateway cannot avoid by accident. The order inside the critical section is
therefore: refuse what is permanently wrong, replay what is already sent, spend one armed failure,
send, then lose the answer if one is armed. Both budgets reach ``post`` and ``react`` alike, and a
call with both armed spends only the first: there was no accepted send for the second to lose.

**The lock, and what a racing test can and cannot show.** ``post`` and ``react`` hold one
gateway-wide ``asyncio.Lock`` around a critical section that is a plain synchronous method.
Nothing in a single-threaded event loop preempts a coroutine between two statements, so the
check-then-append below is already safe with no lock at all, and a hundred concurrent posts on
fifty keys give fifty entries either way. That safety is an accident of the current body rather
than a property of the method: the first ``await`` placed inside the section, a real platform's
round trip or a disk write, lets a second post read the same missing key and both append. The lock
and the synchronous section are what keep that from being a future rewrite's surprise, and a test
that takes the lock away today will not notice. The lock covers post against post and post
against react, and **nothing else**: ``inject`` is synchronous, so it can never take an
``asyncio.Lock``, and post against inject is covered by no lock at all. What keeps that safe is the
invariant rather than the lock — every writer of ``_next_message_number`` and ``_entries`` is
synchronous end to end. A future ``await`` therefore goes *outside* the mint-and-append, never
between them: an id reserved before a suspension point and an entry appended after one leaves the
transcript and the ids disagreeing about which message the platform took first, and that shape
passed every test in this repo until the contract's ordering property started comparing neighbours.

**One stream, every chat, and it never ends.** ``incoming`` hands back an iterator over every
message injected into this gateway, in inject order, and each message carries its own ``chat_id``:
this is one platform rather than one per chat, and a consumer that cares about a single chat reads
that field. Messages injected before ``incoming`` was ever called are already buffered, so a test
can script a whole conversation and then consume it. The stream does not end, because a chat does
not: a consumer takes as many messages as it expects rather than iterating to exhaustion. Two
iterators over one gateway share the stream and split it, exactly as two readers of one platform
would.

**``render_transcript`` is a product surface.** Scenarios print it and reports quote it, and the
question a human asks of it is whether the bot answered the right question. So every line that
quotes another message shows that message's text and not only its id. It is pinned by a golden
test as well, which makes every space in it part of the format.

**Known limits, recorded rather than defended.** A message is "seen" gateway-wide rather than per
chat, so a post in one chat may quote a message from another. Nothing in this system posts across
chats, and the check that would catch it needs a branch no test here could reach honestly.
``fail_next`` and ``fail_after_accept_next`` each replace whatever budget was left rather than
adding to it, and a count of zero or less arms nothing. The millionth message of one gateway
widens the six-digit field and breaks the string ordering, which is the limit ``ids_fake`` records
for its own counter.
"""

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from chatagent.domain.fields import (
    ChatIdField,
    MessageIdField,
    PostKeyField,
    UserIdField,
    UtcDatetime,
)
from chatagent.domain.ids import (
    ChatId,
    MessageId,
    PostKey,
    UserId,
    make_message_id,
    make_user_id,
)
from chatagent.domain.messages import (
    MAX_TEXT_LENGTH,
    MIN_TEXT_LENGTH,
    InboundMessage,
    OutgoingPost,
    Reaction,
)
from chatagent.ports.clock import Clock
from chatagent.ports.gateway import (
    ChatGateway,
    GatewayError,
    RejectedSendError,
    TransientSendError,
)

__all__ = [
    "BOT_SENDER",
    "FIRST_MESSAGE_NUMBER",
    "MESSAGE_ID_PREFIX",
    "MISSING_QUOTE_TEXT",
    "MemoryGateway",
    "TranscriptEntry",
    "TranscriptKind",
    "render_transcript",
]

MESSAGE_ID_PREFIX = "msg_"

FIRST_MESSAGE_NUMBER = 1

BOT_SENDER: UserId = make_user_id("bot")

MISSING_QUOTE_TEXT = "(not in this transcript)"

CROSS_KIND_REUSE_REASON = "post_key reused across kinds"

TIMESTAMP_FORMAT = "%H:%M:%S"


TranscriptKind = Literal["inbound", "post", "reaction"]

SendKind = Literal["post", "reaction"]


class TranscriptEntry(BaseModel):
    """One line of the chat as this gateway saw it: a delivery, a post or a reaction.

    ``message_id`` is the platform id of the message the entry is about. For an ``inbound`` or a
    ``post`` that is the message itself. For a ``reaction`` it is the message the emoji was
    attached to, because a reaction has no platform id of its own, and ``text`` carries the emoji
    rather than a message body.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: TranscriptKind

    message_id: MessageIdField

    chat_id: ChatIdField

    sender: UserIdField

    text: str = Field(min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH)

    reply_to: MessageIdField | None

    post_key: PostKeyField | None

    at: UtcDatetime


def _render_timestamp(at: datetime) -> str:
    """Return one entry's instant as ``[09:00:00]``.

    Args:
        at: The entry's timestamp, which is timezone-aware.

    Returns:
        The UTC time of day in brackets, to the second. No date: a chat log is read as one
        conversation, and a date repeated on every line is noise. Seconds are as fine as a chat log
        needs, and the fixed width keeps every line in the same columns.
    """
    utc_at = at.astimezone(UTC)

    time_text = utc_at.strftime(TIMESTAMP_FORMAT)

    timestamp_text = f"[{time_text}]"

    return timestamp_text


def _message_texts_by_id(entries: Sequence[TranscriptEntry]) -> dict[MessageId, str]:
    """Return the text of every message in a transcript, keyed by its platform id.

    Reaction entries are left out. A reaction's ``message_id`` is the message it was attached to
    and its ``text`` is an emoji, so counting it here would overwrite that message's own words
    with the emoji and every quote of it would show the emoji instead.

    Args:
        entries: The transcript to index, in order.

    Returns:
        One entry in the mapping per delivered or posted message.
    """
    texts_by_id: dict[MessageId, str] = {}

    for one_entry in entries:
        if one_entry.kind == "reaction":
            continue

        texts_by_id[one_entry.message_id] = one_entry.text

    return texts_by_id


def _key_segment(post_key: PostKey | None) -> str:
    """Return the rendered post key of one entry, or nothing when it has none.

    Args:
        post_key: The key that fenced this send, or None for a message the platform delivered.

    Returns:
        The key in square brackets, with its leading space, or an empty string.
    """
    if post_key is None:
        no_key_segment = ""

        return no_key_segment

    key_segment = f" [{post_key}]"

    return key_segment


def _quote_segment(reply_to: MessageId | None, texts_by_id: Mapping[MessageId, str]) -> str:
    """Return the rendered quote of one entry, or nothing when it quotes nothing.

    The quoted message's own words are rendered, not just its id, because the whole reason a
    human reads this transcript is to see whether an answer went to the right question.

    Args:
        reply_to: The message this entry quotes, or None.
        texts_by_id: Every message in the transcript, keyed by platform id.

    Returns:
        The quoted id and text, with a leading space, or an empty string. A quote of a message
        that is not in the given entries renders ``MISSING_QUOTE_TEXT`` rather than failing, so a
        slice of a transcript still renders.
    """
    if reply_to is None:
        no_quote_segment = ""

        return no_quote_segment

    quoted_text = texts_by_id.get(reply_to, MISSING_QUOTE_TEXT)

    quote_segment = f' (reply to {reply_to} "{quoted_text}")'

    return quote_segment


def _render_entry(entry: TranscriptEntry, texts_by_id: Mapping[MessageId, str]) -> str:
    """Return one transcript entry as one line of chat log.

    Args:
        entry: The entry to render.
        texts_by_id: Every message in the transcript, keyed by platform id.

    Returns:
        The line, with no trailing newline.
    """
    timestamp_text = _render_timestamp(entry.at)

    key_segment = _key_segment(entry.post_key)

    if entry.kind == "reaction":
        reaction_line = (
            f"{timestamp_text} {entry.message_id} {entry.sender}{key_segment} reacted {entry.text}"
        )

        return reaction_line

    quote_segment = _quote_segment(entry.reply_to, texts_by_id)

    message_line = (
        f"{timestamp_text} {entry.message_id} {entry.sender}"
        f"{key_segment}{quote_segment}: {entry.text}"
    )

    return message_line


def render_transcript(entries: Sequence[TranscriptEntry]) -> str:
    """Return one gateway's transcript as a chat log a human can read.

    One line per entry, in transcript order, each line beginning with the time of day and the
    platform id so the columns line up. The time carries no date, because a chat log is read as a
    conversation and a date on every line is noise; a run spanning midnight is the one case that
    reads badly, and the known-limits note records it.

    A post or a delivery that quotes another message renders that message's id **and its words**,
    which is what makes the log answer "did the bot answer the question it was asked". A reaction
    renders only its emoji: an ack means "I saw this" while an answer means "this answers that",
    and only the second needs checking against a question.

    Every line the bot sent carries its ``post_key``. In a system whose whole subject is ordered
    multi-part answers, a report line that cannot be told from a different part or revision of the
    same answer is most of the way to useless, and the key is the only thing that distinguishes an
    ack from a fast take from a full answer for one request.

    No line carries a ``chat_id``, because a reader of a chat log is reading one chat. A gateway
    that holds more than one chat should be filtered by ``chat_id`` before it is rendered, or the
    two chats read as one conversation.

    Args:
        entries: The entries to render, in order, usually one chat's share of one gateway's
            ``transcript()``.

    Returns:
        The lines joined by newlines, with no trailing newline. An empty transcript renders as an
        empty string.
    """
    texts_by_id = _message_texts_by_id(entries)

    rendered_lines: list[str] = []

    for one_entry in entries:
        one_line = _render_entry(one_entry, texts_by_id)

        rendered_lines.append(one_line)

    rendered_text = "\n".join(rendered_lines)

    return rendered_text


class MemoryGateway:
    """A chat platform held in this process, scripted by a test and read back as a transcript."""

    def __init__(self, clock: Clock) -> None:
        """Start an empty platform that reads its time from the given clock.

        Args:
            clock: The only source of time this gateway has. Every ``received_at`` and every
                transcript ``at`` is one reading of it.
        """
        self._clock = clock

        self._next_message_number = FIRST_MESSAGE_NUMBER

        self._inbound_messages: asyncio.Queue[InboundMessage] = asyncio.Queue()

        self._unacked: dict[MessageId, InboundMessage] = {}

        self._entries: list[TranscriptEntry] = []

        self._seen_message_ids: set[MessageId] = set()

        self._entries_by_post_key: dict[PostKey, TranscriptEntry] = {}

        self._armed_errors: list[GatewayError] = []

        self._armed_lost_answers: list[TransientSendError] = []

        self._send_lock = asyncio.Lock()

    def inject(
        self, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None = None
    ) -> InboundMessage:
        """Deliver one message from a chat member, as the platform would.

        The message takes the next id from the gateway's one counter, so an injected message and a
        posted one are numbered in the single order the platform accepted them. It is appended to
        the transcript and queued for ``incoming``, and its id is one this gateway has now seen,
        so a later post may quote it.

        Args:
            chat_id: The chat the message arrived in.
            sender: The member who sent it.
            text: What they said.
            reply_to: The message they were replying to, or None. It is taken as given rather
                than checked: this is the platform presenting what a member did, not a send this
                gateway may refuse.

        Returns:
            The delivered message, carrying the id and the arrival time this gateway stamped.

        Raises:
            pydantic.ValidationError: If the arguments do not make a valid InboundMessage, such
                as an empty text or an id longer than the limit.
        """
        received_at = self._clock.now()

        message_id = self._mint_message_id()

        message = InboundMessage(
            message_id=message_id,
            chat_id=chat_id,
            sender=sender,
            text=text,
            reply_to=reply_to,
            received_at=received_at,
        )

        self._seen_message_ids.add(message_id)

        self._record(
            kind="inbound",
            message_id=message_id,
            chat_id=chat_id,
            sender=sender,
            text=text,
            reply_to=reply_to,
            post_key=None,
            at=received_at,
        )

        self._inbound_messages.put_nowait(message)

        return message

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return the stream of messages this gateway has delivered.

        Returns:
            An async iterator over every injected message, in inject order and across every chat,
            each carrying its own ``chat_id``. Messages injected before this call are already
            buffered. The stream never ends, so a consumer takes the number of messages it
            expects; two iterators over one gateway split the stream between them.
        """
        delivery_iterator = self._deliver()

        return delivery_iterator

    async def post(self, post: OutgoingPost) -> MessageId:
        """Send one post, at most once per ``post_key``.

        Args:
            post: What to send, carrying the key that fences it.

        Returns:
            The platform id of the message, which is the same id every time for one key and is
            minted only on the first send of that key.

        Raises:
            RejectedSendError: If ``reply_to`` names a message this gateway has not seen, or if a
                reaction has already taken this ``post_key``.
            GatewayError: Whatever ``fail_next`` armed, when a failure is still armed and this
                call is a send rather than a replay.
            TransientSendError: Whatever ``fail_after_accept_next`` armed, raised after this send
                has been recorded in full.
        """
        async with self._send_lock:
            message_id = self._post_while_locked(post)

        return message_id

    async def ack(self, message_id: MessageId) -> None:
        """Forget one delivered message, so a restart will not hand it over again.

        Acking twice, or acking something never delivered, does nothing. A platform that errors on
        an unknown id is reporting its own forgetting rather than a caller's mistake, and a
        gateway that raised here would turn a harmless duplicate ack into a crash.

        Args:
            message_id: The message that is now durably recorded.
        """
        self._unacked.pop(message_id, None)

    def redeliver(self) -> int:
        """Hand every unacked message back to the stream, as a restart would.

        This stands in for a process restart, which an in-memory gateway cannot have. The crash
        driver calls it at the point a real platform would start redelivering, so recovery is
        tested against the at-least-once promise the port makes rather than against a tidier one
        this fake could have offered.

        Messages go back in the order they were first delivered, because a chat's arrival order is
        the one thing a redelivery must not invent.

        Returns:
            How many messages were handed back.
        """
        waiting = list(self._unacked.values())

        for one_message in waiting:
            self._inbound_messages.put_nowait(one_message)

        handed_back = len(waiting)

        return handed_back

    def unacked_count(self) -> int:
        """Return how many delivered messages have not been acked.

        Returns:
            The count.
        """
        return len(self._unacked)

    async def react(self, reaction: Reaction) -> None:
        """Attach one emoji to a message, at most once per ``post_key``.

        Args:
            reaction: The emoji and the message it belongs on, carrying the key that fences it.

        Raises:
            RejectedSendError: If the reaction names a message this gateway has not seen, or if a
                post has already taken this ``post_key``.
            GatewayError: Whatever ``fail_next`` armed, when a failure is still armed and this
                call is a send rather than a replay.
            TransientSendError: Whatever ``fail_after_accept_next`` armed, raised after this send
                has been recorded in full.
        """
        async with self._send_lock:
            self._react_while_locked(reaction)

    def fail_next(self, count: int, error: GatewayError) -> None:
        """Arm the next ``count`` sends to raise the given error instead of sending.

        Only a call that would otherwise have reached the platform spends one of them: a send
        this gateway refuses permanently, and a repeat of a key it has already posted, both leave
        the budget where it was. The failing send changes nothing at all, so nothing lands in the
        transcript, no id is minted and the same key succeeds on a retry.

        Args:
            count: How many of the next sends raise. Zero or less arms nothing.
            error: The error to raise, usually a ``TransientSendError``. Every armed send raises
                this same error object.
        """
        armed_errors: list[GatewayError] = []

        for _one_failure in range(count):
            armed_errors.append(error)

        self._armed_errors = armed_errors

    def fail_after_accept_next(self, count: int) -> None:
        """Arm the next ``count`` sends to be recorded and *then* raise.

        This is the opposite order from ``fail_next``, and it models the opposite failure: the
        platform took the message and the answer carrying its id was lost. So the entry, the key
        and the new id are all in place before the raise, and a retry under the same key is
        answered from the record. The error is always a ``TransientSendError`` with no guidance,
        because a retry is both safe and worth it, and whatever the platform might have advised
        was lost with the answer.

        Args:
            count: How many of the next sends are accepted and then raise. Zero or less arms
                nothing, exactly as in ``fail_next``.
        """
        armed_lost_answers: list[TransientSendError] = []

        for _one_lost_answer in range(count):
            one_error = TransientSendError()

            armed_lost_answers.append(one_error)

        self._armed_lost_answers = armed_lost_answers

    def transcript(self) -> tuple[TranscriptEntry, ...]:
        """Return every delivery, post and reaction this gateway has recorded.

        Returns:
            The entries in the order the gateway recorded them, which under concurrency is the
            order the calls completed in. The tuple is a snapshot: a later send does not change
            one already taken.
        """
        entries_snapshot = tuple(self._entries)

        return entries_snapshot

    async def _deliver(self) -> AsyncIterator[InboundMessage]:
        """Yield each injected message as it becomes available.

        Yields:
            Every message injected into this gateway, in inject order.
        """
        while True:
            message = await self._inbound_messages.get()

            self._unacked[message.message_id] = message

            yield message

    def _post_while_locked(self, post: OutgoingPost) -> MessageId:
        """Refuse, replay, fail or post, with no await anywhere in between.

        Being a synchronous method is the point: a post cannot be interleaved with another part
        way through, because the event loop has no suspension point to interleave at, and it
        cannot be cancelled part way through either, so a cancelled task cannot leave a key
        recorded with no entry in the transcript.

        The entry is built before any state is mutated, and the key record holds that entry, so a
        key can never name a post the chat never saw: there is nothing to record a key as until the
        entry exists. That makes the write order a type error rather than something to remember.

        Args:
            post: What to send, carrying the key that fences it.

        Returns:
            The platform id of the message for this key.

        Raises:
            RejectedSendError: If ``reply_to`` names a message this gateway has not seen, or if a
                reaction has already taken this ``post_key``.
            GatewayError: Whatever ``fail_next`` armed, when this call is a real send.
            TransientSendError: Whatever ``fail_after_accept_next`` armed, after recording.
        """
        self._check_message_is_known(post.reply_to)

        already_sent = self._entries_by_post_key.get(post.post_key)

        if already_sent is not None:
            self._check_key_kind_matches(already_sent, "post")

            already_posted_id = already_sent.message_id

            return already_posted_id

        self._spend_one_armed_failure()

        sent_at = self._clock.now()

        message_id = self._mint_message_id()

        entry = self._record(
            kind="post",
            message_id=message_id,
            chat_id=post.chat_id,
            sender=BOT_SENDER,
            text=post.text,
            reply_to=post.reply_to,
            post_key=post.post_key,
            at=sent_at,
        )

        self._entries_by_post_key[post.post_key] = entry

        self._seen_message_ids.add(message_id)

        self._spend_one_lost_answer()

        return message_id

    def _react_while_locked(self, reaction: Reaction) -> None:
        """Refuse, replay, fail or react, with no await anywhere in between.

        Args:
            reaction: The emoji and the message it belongs on, carrying the key that fences it.

        Raises:
            RejectedSendError: If the reaction names a message this gateway has not seen, or if a
                post has already taken this ``post_key``.
            GatewayError: Whatever ``fail_next`` armed, when this call is a real send.
            TransientSendError: Whatever ``fail_after_accept_next`` armed, after recording.
        """
        self._check_message_is_known(reaction.message_id)

        already_sent = self._entries_by_post_key.get(reaction.post_key)

        if already_sent is not None:
            self._check_key_kind_matches(already_sent, "reaction")

            return

        self._spend_one_armed_failure()

        reacted_at = self._clock.now()

        entry = self._record(
            kind="reaction",
            message_id=reaction.message_id,
            chat_id=reaction.chat_id,
            sender=BOT_SENDER,
            text=reaction.emoji,
            reply_to=None,
            post_key=reaction.post_key,
            at=reacted_at,
        )

        self._entries_by_post_key[reaction.post_key] = entry

        self._spend_one_lost_answer()

    def _check_key_kind_matches(
        self, already_sent: TranscriptEntry, sending_kind: SendKind
    ) -> None:
        """Refuse a ``post_key`` that the other kind of send has already taken.

        One namespace holds every key this gateway has sent under, so the kind of the send a key
        already carries is the kind every later send under that key has to be. A repeat of the same
        kind is the outbox's retry and is answered from the record by the caller; the other kind is
        a different send wearing a key that is already spoken for, and no later attempt can make it
        free again, which is why the refusal is the permanent error rather than the transient one.

        Args:
            already_sent: The entry this key already produced.
            sending_kind: The kind of the send now reusing the key.

        Raises:
            RejectedSendError: If the two kinds differ.
        """
        kinds_match = already_sent.kind == sending_kind

        if kinds_match:
            return

        raise RejectedSendError(CROSS_KIND_REUSE_REASON)

    def _check_message_is_known(self, message_id: MessageId | None) -> None:
        """Refuse a send that names a message this gateway never handed out.

        Both the ``reply_to`` of a post and the target of a reaction come through here, because a
        platform refuses them for the same reason and a caller retrying either one would be
        refused again.

        Args:
            message_id: The message the send names, or None when it names none.

        Raises:
            RejectedSendError: If the message is one this gateway has not seen.
        """
        if message_id is None:
            return

        message_is_known = message_id in self._seen_message_ids

        if message_is_known:
            return

        reason = f"this gateway has not seen the message {message_id}"

        raise RejectedSendError(reason)

    def _spend_one_armed_failure(self) -> None:
        """Raise one armed failure, if a test armed any, and spend it.

        Raises:
            GatewayError: The error the oldest unspent ``fail_next`` armed.
        """
        armed_count = len(self._armed_errors)

        if armed_count == 0:
            return

        armed_error = self._armed_errors.pop(0)

        raise armed_error

    def _spend_one_lost_answer(self) -> None:
        """Raise one armed lost answer, if a test armed any, and spend it.

        Every caller reaches this *after* its entry, its key and its id are recorded, so the send
        it loses is one the platform kept. Only a real send gets here at all: a replay returns
        from the record above, and a refusal raises before it.

        Raises:
            TransientSendError: The oldest unspent failure ``fail_after_accept_next`` armed.
        """
        armed_count = len(self._armed_lost_answers)

        if armed_count == 0:
            return

        armed_error = self._armed_lost_answers.pop(0)

        raise armed_error

    def _mint_message_id(self) -> MessageId:
        """Return the next platform id from the one counter inbound and outbound share.

        Returns:
            The id, such as ``msg_000001`` for the first message of this gateway.
        """
        message_number = self._next_message_number

        self._next_message_number = message_number + 1

        id_text = f"{MESSAGE_ID_PREFIX}{message_number:06d}"

        message_id = make_message_id(id_text)

        return message_id

    def _record(
        self,
        *,
        kind: TranscriptKind,
        message_id: MessageId,
        chat_id: ChatId,
        sender: UserId,
        text: str,
        reply_to: MessageId | None,
        post_key: PostKey | None,
        at: datetime,
    ) -> TranscriptEntry:
        """Append one entry to the transcript and hand it back.

        The entry is returned so that a send can record its key *as* the entry it produced, which
        is the one namespace of seen keys. Nothing else can be recorded for a key, so no key can be
        recorded before the entry it stands for has been built.

        Args:
            kind: Whether the platform delivered this, the bot posted it or the bot reacted.
            message_id: The message the entry is about, which for a reaction is the message the
                emoji was attached to.
            chat_id: The chat it belongs to.
            sender: Who sent it, which is ``BOT_SENDER`` for anything this system sent.
            text: The words, or the emoji for a reaction.
            reply_to: The message it quotes, or None.
            post_key: The key that fenced it, or None for a delivery.
            at: The instant it happened, already read from the clock by the caller so that a
                delivered message's ``received_at`` and its transcript ``at`` are one reading.

        Returns:
            The entry that was appended.
        """
        entry = TranscriptEntry(
            kind=kind,
            message_id=message_id,
            chat_id=chat_id,
            sender=sender,
            text=text,
            reply_to=reply_to,
            post_key=post_key,
            at=at,
        )

        self._entries.append(entry)

        return entry


_IMPLEMENTS_CHAT_GATEWAY: type[ChatGateway] = MemoryGateway
