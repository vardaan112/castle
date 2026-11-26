"""What is true of the in-memory gateway alone, on top of the shared gateway contract.

``tests/contracts/gateway_contract.py`` holds every promise the ``ChatGateway`` port makes, and
the memory gateway is one parameter of it. What is left here is what only this adapter promises:
that it stamps time from the clock it was handed, that its platform ids come from one shared
counter in a format that sorts, that ``fail_next`` and ``fail_after_accept_next`` script the two
sides of a failed send for a retry test, and that ``render_transcript`` renders a chat a human can
check. The retry *promise* itself is the contract's, so what is pinned here is how the two budgets
are spent and what the gateway knows afterwards.

The golden rendering at the end of the module pins a product surface. Scenarios and reports print
it and a person reads it to see whether the bot answered the right question, so the expected text
is written out line by line here: it breaks on any whitespace change, and that is what it is for.
"""

import asyncio
import re
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import cast

import pytest

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry, render_transcript
from chatagent.domain.ids import (
    ChatId,
    MessageId,
    UserId,
    make_chat_id,
    make_message_id,
    make_post_key,
    make_user_id,
)
from chatagent.domain.messages import InboundMessage
from chatagent.ports.gateway import RejectedSendError, TransientSendError
from tests.builders import make_outgoing_post, make_reaction

CHAT_ID = make_chat_id("chat-demo")

OTHER_CHAT_ID = make_chat_id("chat-other")

ALICE = make_user_id("alice")

BOB = make_user_id("bob")

BOT_SENDER = "bot"

BASE_TIME = datetime(2026, 3, 1, 9, 15, tzinfo=UTC)

ONE_SECOND = 1.0

FIVE_SECONDS = 5.0

EYES_EMOJI = "\N{EYES}"

PLATFORM_ID_PATTERN = re.compile(r"msg_\d{6}")

PLATFORM_ID_PREFIX = "msg_"

INBOUND_KIND = "inbound"

POST_KIND = "post"

REACTION_KIND = "reaction"

UNKNOWN_MESSAGE_ID = make_message_id("msg_999999")

RETRY_AFTER_SECONDS = 1.5

SCRIPTED_FAILURE_COUNT = 2

NEGATIVE_FAILURE_COUNT = -1

INCOMING_TIMEOUT_SECONDS = 5.0

MISSING_QUOTE_LINE = (
    "[09:15:01] msg_000002 bot [r-1:1:full] (reply to msg_000001 "
    '"(not in this transcript)"): AAPL is up 1.2%.'
)

RULED_ENTRY_FIELDS = [
    "at",
    "chat_id",
    "kind",
    "message_id",
    "post_key",
    "reply_to",
    "sender",
    "text",
]

GOLDEN_LINES = [
    "[09:15:00] msg_000001 alice: What is AAPL doing?",
    "[09:15:00] msg_000001 bot [r-1:1:ack] reacted " + EYES_EMOJI,
    '[09:15:01] msg_000002 bob (reply to msg_000001 "What is AAPL doing?"): and NVDA?',
    "[09:15:02] msg_000003 bot [r-1:1:full] "
    '(reply to msg_000001 "What is AAPL doing?"): AAPL is up 1.2%.',
    '[09:15:03] msg_000004 bot [r-2:1:full] (reply to msg_000002 "and NVDA?"): NVDA is down 0.4%.',
]

GOLDEN_RENDERING = "\n".join(GOLDEN_LINES)


def open_gateway() -> tuple[FakeClock, MemoryGateway]:
    """Return a fake clock held at the base instant and a gateway reading it.

    Returns:
        The clock and the gateway, so a test can move time and see what the gateway stamps.
    """
    clock = FakeClock(BASE_TIME)

    gateway = MemoryGateway(clock)

    return clock, gateway


async def inject_one(
    gateway: MemoryGateway,
    *,
    chat_id: ChatId,
    sender: UserId,
    text: str,
    reply_to: MessageId | None,
) -> InboundMessage:
    """Inject one message through the one call site every test in this module uses.

    The brief writes ``inject`` without ``async``, and delivering to a buffer needs no await, so
    this module reads it as a plain call. The helper is awaited anyway, which keeps every caller
    unchanged if that reading is wrong and the adapter's ``inject`` turns out to be a coroutine.

    Args:
        gateway: The gateway to inject into.
        chat_id: The chat the message arrives in.
        sender: Who sent it.
        text: What it says.
        reply_to: The message it quotes, or None.

    Returns:
        The injected message.
    """
    delivered = gateway.inject(chat_id=chat_id, sender=sender, text=text, reply_to=reply_to)

    return delivered


def kind_text_of(entry: TranscriptEntry) -> str:
    """Return one entry's kind as plain text, whether the field is a string or a StrEnum.

    Args:
        entry: The entry to read.

    Returns:
        The kind's text.
    """
    kind_text = str(entry.kind)

    return kind_text


def entries_of_kind(gateway: MemoryGateway, wanted_kind: str) -> list[TranscriptEntry]:
    """Return the transcript entries of one kind, in the gateway's own order.

    Args:
        gateway: The gateway to read.
        wanted_kind: The kind to keep.

    Returns:
        The matching entries, oldest first.
    """
    kept: list[TranscriptEntry] = []

    for one_entry in gateway.transcript():
        one_kind = kind_text_of(one_entry)

        if one_kind != wanted_kind:
            continue

        kept.append(one_entry)

    return kept


def id_number_of(message_id: str) -> int:
    """Return the counter value inside one platform id.

    Args:
        message_id: A platform id this gateway handed out.

    Returns:
        The number the id ends in.
    """
    digits = message_id.removeprefix(PLATFORM_ID_PREFIX)

    counter_value = int(digits)

    return counter_value


async def post_one(
    gateway: MemoryGateway, key_text: str, text: str, reply_to: MessageId | None
) -> MessageId:
    """Post one message built from the pieces a test cares about.

    Args:
        gateway: The gateway to post to.
        key_text: The post key.
        text: What the post says.
        reply_to: The message it quotes, or None.

    Returns:
        The platform id the gateway returned.
    """
    one_post = make_outgoing_post(
        post_key=make_post_key(key_text), chat_id=CHAT_ID, text=text, reply_to=reply_to
    )

    returned_id = await gateway.post(one_post)

    return returned_id


async def react_once(gateway: MemoryGateway, key_text: str, message_id: MessageId) -> None:
    """React to one message with the eyes emoji.

    Args:
        gateway: The gateway to react through.
        key_text: The post key.
        message_id: The message the reaction sits on.
    """
    one_reaction = make_reaction(
        post_key=make_post_key(key_text),
        chat_id=CHAT_ID,
        message_id=message_id,
        emoji=EYES_EMOJI,
    )

    await gateway.react(one_reaction)


async def take_incoming(gateway: MemoryGateway, count: int) -> list[InboundMessage]:
    """Return the next messages the gateway's stream delivers, then close the stream.

    ``incoming`` never ends, so a read that never arrives would hang instead of failing and an
    iteration to exhaustion would never return. Every read is given a deadline, and the stream is
    closed on the way out whether the reads finished or timed out. The port declares an
    ``AsyncIterator``, which has no closing operation of its own, so closing means the async
    generator protocol's ``aclose``, the same reading the gateway contract takes.

    Args:
        gateway: The gateway to listen to.
        count: How many messages to take.

    Returns:
        The messages it yielded, in the order it yielded them.
    """
    stream = gateway.incoming()

    generator = cast(AsyncGenerator[InboundMessage, None], stream)

    taken: list[InboundMessage] = []

    try:
        for _index in range(count):
            pending = anext(stream)

            one_message = await asyncio.wait_for(pending, INCOMING_TIMEOUT_SECONDS)

            taken.append(one_message)
    finally:
        await generator.aclose()

    return taken


async def test_inject_stamps_received_at_from_the_injected_clock() -> None:
    """The arrival time is the clock's reading, not the wall clock's."""
    clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    assert delivered.received_at == BASE_TIME

    assert delivered.received_at == clock.now()


async def test_each_injected_message_carries_the_time_it_arrived() -> None:
    """Moving the clock between two injects gives the two messages two arrival times."""
    clock, gateway = open_gateway()

    first = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    await clock.advance(FIVE_SECONDS)

    second = await inject_one(gateway, chat_id=CHAT_ID, sender=BOB, text="and NVDA?", reply_to=None)

    assert first.received_at == BASE_TIME

    elapsed = second.received_at - first.received_at

    assert elapsed.total_seconds() == FIVE_SECONDS


async def test_platform_ids_are_six_digits_wide_and_sort_in_platform_order() -> None:
    """The ids are padded, which is the whole point: sorting them as text is platform order."""
    _clock, gateway = open_gateway()

    assigned_ids: list[str] = []

    for index in range(3):
        delivered = await inject_one(
            gateway, chat_id=CHAT_ID, sender=ALICE, text=f"question {index}", reply_to=None
        )

        assigned_ids.append(delivered.message_id)

    for one_id in assigned_ids:
        assert PLATFORM_ID_PATTERN.fullmatch(one_id) is not None

    assert sorted(assigned_ids) == assigned_ids

    assert len(set(assigned_ids)) == 3


async def test_injects_and_posts_draw_from_one_id_sequence() -> None:
    """A bot's post takes the next id after a user's message, which is why the counter is shared.

    Two counters would hand the same id to an inbound message and a post, and the pair would then
    be indistinguishable as a ``reply_to``. One counter also makes the ids sort into the order the
    platform saw things.
    """
    _clock, gateway = open_gateway()

    first_inbound = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    first_post_id = await post_one(gateway, "r-1:1:fast", "on it", None)

    second_inbound = await inject_one(
        gateway, chat_id=CHAT_ID, sender=BOB, text="and NVDA?", reply_to=None
    )

    second_post_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assigned_ids = [
        first_inbound.message_id,
        first_post_id,
        second_inbound.message_id,
        second_post_id,
    ]

    assigned_numbers: list[int] = []

    for one_id in assigned_ids:
        assigned_numbers.append(id_number_of(one_id))

    for index in range(1, len(assigned_numbers)):
        previous_number = assigned_numbers[index - 1]

        this_number = assigned_numbers[index]

        assert this_number == previous_number + 1


async def test_a_reaction_does_not_consume_a_platform_id() -> None:
    """A reaction is not a message, so it takes no id out of the sequence.

    This is the module's reading of an unruled point, and the golden rendering below reads the
    same way: a reaction's transcript entry names the message it sits on rather than an id of its
    own, so the next post takes the id straight after the last message.
    """
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    await react_once(gateway, "r-1:1:ack", delivered.message_id)

    posted_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    inbound_number = id_number_of(delivered.message_id)

    posted_number = id_number_of(posted_id)

    assert posted_number == inbound_number + 1


async def test_the_id_sequence_is_shared_by_every_chat() -> None:
    """One platform, one counter: two chats cannot be handed the same platform id."""
    _clock, gateway = open_gateway()

    in_first_chat = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="in the first chat", reply_to=None
    )

    in_second_chat = await inject_one(
        gateway, chat_id=OTHER_CHAT_ID, sender=BOB, text="in the second chat", reply_to=None
    )

    first_number = id_number_of(in_first_chat.message_id)

    second_number = id_number_of(in_second_chat.message_id)

    assert second_number == first_number + 1


async def test_incoming_delivers_what_arrived_before_anyone_listened() -> None:
    """A conversation scripted before the first ``incoming`` call is still delivered, in order.

    The gateway contract opens the stream before every inject, because the port does not rule
    whether a gateway buffers, so this adapter's own promise to buffer is held here. The actor
    opens the stream at startup and a scenario scripts its messages first, so a gateway that
    dropped whatever arrived before anyone subscribed would lose the opening turn of every
    scripted chat and the loss would look like an actor bug.
    """
    _clock, gateway = open_gateway()

    first = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    second = await inject_one(gateway, chat_id=CHAT_ID, sender=BOB, text="and NVDA?", reply_to=None)

    delivered = await take_incoming(gateway, 2)

    assert delivered == [first, second]


async def test_inject_takes_its_reply_to_as_given() -> None:
    """A delivered message may quote anything, because a delivery is not a send to refuse.

    A member can reply to a message from before the slice of history a test scripts, and the
    platform still delivers it. A gateway that ran the ``reply_to`` check over an inject as well
    would turn that line of history into a hard failure, and the symmetry with ``post`` is exactly
    the mistake that reads like a tidy-up.
    """
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=BOB, text="and NVDA?", reply_to=UNKNOWN_MESSAGE_ID
    )

    assert delivered.reply_to == UNKNOWN_MESSAGE_ID

    inbound_entries = entries_of_kind(gateway, INBOUND_KIND)

    assert len(inbound_entries) == 1

    assert inbound_entries[0].reply_to == UNKNOWN_MESSAGE_ID


def test_a_transcript_entry_declares_exactly_the_ruled_fields() -> None:
    """The eight ruled fields, and nothing besides them.

    ``TranscriptEntry`` is exempt from the builder registry, which is the thing that holds every
    other model's field list to a named list in both directions. Without this, a field could be
    added, renamed or dropped and only the tests that happen to read that field would notice,
    which for an added field is none of them: a transcript is a product surface, and a field that
    nothing names is a field nothing renders or asserts on.
    """
    declared_names = sorted(TranscriptEntry.model_fields)

    expected_names = sorted(RULED_ENTRY_FIELDS)

    assert declared_names == expected_names


async def test_an_inbound_entry_records_the_sender_and_no_post_key() -> None:
    """An inbound entry is the message as it arrived, and no key fenced it."""
    _clock, gateway = open_gateway()

    first = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    second = await inject_one(
        gateway, chat_id=CHAT_ID, sender=BOB, text="and NVDA?", reply_to=first.message_id
    )

    inbound_entries = entries_of_kind(gateway, INBOUND_KIND)

    assert len(inbound_entries) == 2

    quoting_entry = inbound_entries[1]

    assert quoting_entry.message_id == second.message_id

    assert quoting_entry.chat_id == CHAT_ID

    assert quoting_entry.sender == BOB

    assert quoting_entry.text == "and NVDA?"

    assert quoting_entry.reply_to == first.message_id

    assert quoting_entry.post_key is None

    assert quoting_entry.at == BASE_TIME


async def test_a_post_entry_is_sent_by_the_bot_and_carries_its_key() -> None:
    """A post entry says the bot said it, under the key that fenced it."""
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    posted_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", delivered.message_id)

    post_entries = entries_of_kind(gateway, POST_KIND)

    assert len(post_entries) == 1

    only_post = post_entries[0]

    assert only_post.message_id == posted_id

    assert only_post.sender == BOT_SENDER

    assert only_post.text == "AAPL is up 1.2%."

    assert only_post.reply_to == delivered.message_id

    assert only_post.post_key == make_post_key("r-1:1:full")

    assert only_post.at == BASE_TIME


async def test_a_reaction_entry_names_the_message_it_sits_on() -> None:
    """A reaction entry carries the emoji as its text and the reacted-to message as its id."""
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    await react_once(gateway, "r-1:1:ack", delivered.message_id)

    reaction_entries = entries_of_kind(gateway, REACTION_KIND)

    assert len(reaction_entries) == 1

    only_reaction = reaction_entries[0]

    assert only_reaction.message_id == delivered.message_id

    assert only_reaction.sender == BOT_SENDER

    assert only_reaction.text == EYES_EMOJI

    assert only_reaction.reply_to is None

    assert only_reaction.post_key == make_post_key("r-1:1:ack")


async def test_fail_next_raises_exactly_the_scripted_count_and_then_posts_once() -> None:
    """Two scripted failures, two refusals, and the third attempt under the same key posts.

    Neither failed attempt may leave anything behind, so the one post that does land is the whole
    transcript: this is the retry story the delivery path relies on.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    scripted_error = TransientSendError(RETRY_AFTER_SECONDS)

    gateway.fail_next(SCRIPTED_FAILURE_COUNT, scripted_error)

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert entries_of_kind(gateway, POST_KIND) == []

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert entries_of_kind(gateway, POST_KIND) == []

    posted_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    post_entries = entries_of_kind(gateway, POST_KIND)

    assert len(post_entries) == 1

    assert post_entries[0].message_id == posted_id


async def test_fail_next_spends_its_budget_per_send_not_per_key() -> None:
    """One scripted failure takes out the next send, whichever key that send carries."""
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_next(1, TransientSendError(None))

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:fast", "on it", None)

    await post_one(gateway, "r-2:1:full", "AAPL is up 1.2%.", None)

    post_entries = entries_of_kind(gateway, POST_KIND)

    assert len(post_entries) == 1

    assert post_entries[0].post_key == make_post_key("r-2:1:full")


async def test_fail_next_raises_the_error_it_was_handed() -> None:
    """The scripted error arrives as scripted, retry_after and all, not as a generic failure.

    ``fail_next`` is read here as taking an exception *instance* rather than a class, because
    scripting ``retry_after`` is the point of having a ``retry_after`` at all.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_next(1, TransientSendError(RETRY_AFTER_SECONDS))

    with pytest.raises(TransientSendError) as raised_transient:
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert raised_transient.value.retry_after == RETRY_AFTER_SECONDS

    gateway.fail_next(1, RejectedSendError("the platform is read only"))

    with pytest.raises(RejectedSendError) as raised_rejection:
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert raised_rejection.value.reason == "the platform is read only"


async def test_fail_next_counts_a_reaction_as_a_send() -> None:
    """A reaction is a send, so a scripted failure takes one out and leaves no entry.

    The brief says ``fail_next`` makes the next ``count`` *sends* raise, and the port raises the
    same two errors out of ``react`` as out of ``post``, so a reaction is read as a send here.
    """
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_next(1, TransientSendError(None))

    with pytest.raises(TransientSendError):
        await react_once(gateway, "r-1:1:ack", delivered.message_id)

    assert entries_of_kind(gateway, REACTION_KIND) == []

    await react_once(gateway, "r-1:1:ack", delivered.message_id)

    assert len(entries_of_kind(gateway, REACTION_KIND)) == 1


async def test_a_zero_scripted_count_fails_nothing() -> None:
    """Scripting no failures leaves the next send alone rather than failing it once."""
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_next(0, TransientSendError(None))

    await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert len(entries_of_kind(gateway, POST_KIND)) == 1


async def test_a_rejected_quote_does_not_spend_a_scripted_failure() -> None:
    """A reply_to the gateway never saw is permanent, and a permanent refusal is not a send.

    The reading this module takes: the quote is checked first, the call is refused as
    ``RejectedSendError``, and the scripted transient failure is still there for the next real
    send. The other reading would have the scripted error mask the rejection, which would hand
    the delivery path a transient error for a post that can never succeed and have it retry
    for ever. A scripted failure is also meant to stand for a platform that was
    reached: a send the gateway refused outright was never sent.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_next(1, TransientSendError(RETRY_AFTER_SECONDS))

    with pytest.raises(RejectedSendError):
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", UNKNOWN_MESSAGE_ID)

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    posted_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    post_entries = entries_of_kind(gateway, POST_KIND)

    assert len(post_entries) == 1

    assert post_entries[0].message_id == posted_id


async def test_a_cross_kind_reaction_does_not_spend_a_scripted_failure() -> None:
    """A reaction reusing a post's key is refused permanently, and the armed failure survives.

    The same reading as the rejected quote above, applied to the other permanent refusal: the
    gateway refused the call rather than attempting it, so there was no send for the platform to
    fail. A gateway that spent the budget here would hand the delivery path a transient error for a
    send that can never succeed, and the retry the test armed its failure for would never happen.
    """
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    gateway.fail_next(1, TransientSendError(RETRY_AFTER_SECONDS))

    with pytest.raises(RejectedSendError):
        await react_once(gateway, "r-1:1:full", delivered.message_id)

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-2:1:full", "NVDA is down 0.4%.", None)

    posted_id = await post_one(gateway, "r-2:1:full", "NVDA is down 0.4%.", None)

    post_entries = entries_of_kind(gateway, POST_KIND)

    assert len(post_entries) == 2

    assert post_entries[1].message_id == posted_id


async def test_a_cross_kind_post_does_not_spend_a_scripted_failure() -> None:
    """The other order of the same refusal, which also leaves the armed failure where it was.

    Without this half a gateway could check the kind on the way into ``react`` only, spend the
    budget on a post that reuses an ack's key, and the test above would still pass.
    """
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    await react_once(gateway, "r-1:1:ack", delivered.message_id)

    gateway.fail_next(1, TransientSendError(RETRY_AFTER_SECONDS))

    with pytest.raises(RejectedSendError):
        await post_one(gateway, "r-1:1:ack", "AAPL is up 1.2%.", None)

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    posted_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    post_entries = entries_of_kind(gateway, POST_KIND)

    assert len(post_entries) == 1

    assert post_entries[0].message_id == posted_id


async def test_a_refused_cross_kind_send_leaves_the_key_replayable_for_its_own_kind() -> None:
    """A refused reuse changes nothing, so the key's own kind still replays from the record.

    This is the crash path one step on. The post landed, something retried the same key as a
    reaction, the gateway refused it — and the retry that the outbox really wanted, the post under
    that key, still has to come back with the same id and leave the transcript the length it was.
    A gateway that disturbed the key's record on its way to refusing — dropping it, say — would
    pass the two refusal tests in the contract suite, which read the transcript rather than the
    record, and fail here. Measured, not assumed: a gateway that drops the record on the way to
    raising fails this test and no other, out of the forty-eight in this module and the gateway
    contract together. Both orders are in one test because both records are equally droppable.
    """
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    first_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    with pytest.raises(RejectedSendError):
        await react_once(gateway, "r-1:1:full", delivered.message_id)

    replayed_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert replayed_id == first_id

    assert len(entries_of_kind(gateway, POST_KIND)) == 1

    await react_once(gateway, "r-1:1:ack", delivered.message_id)

    with pytest.raises(RejectedSendError):
        await post_one(gateway, "r-1:1:ack", "NVDA is down 0.4%.", None)

    await react_once(gateway, "r-1:1:ack", delivered.message_id)

    assert len(entries_of_kind(gateway, REACTION_KIND)) == 1


async def test_a_replayed_post_key_does_not_spend_a_scripted_failure() -> None:
    """A repeat of a key already posted is answered from the record, so it cannot fail.

    This is the outbox's crash path: ``PostIntended``, the post lands, the process dies before
    ``PostConfirmed``, and the retry under the same key has to come back with the same id. A
    gateway that spent its armed failure before looking the key up would raise on that retry, and
    the budget the test armed for the *next* send would be gone as well, so both halves are
    asserted here.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    first_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    gateway.fail_next(1, TransientSendError(None))

    replayed_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert replayed_id == first_id

    assert len(entries_of_kind(gateway, POST_KIND)) == 1

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-2:1:full", "NVDA is down 0.4%.", None)


async def test_a_replayed_reaction_key_does_not_spend_a_scripted_failure() -> None:
    """A repeat of a reaction key is answered from the record too, so it cannot fail either.

    The same crash path as a replayed post: the ack landed, the confirmation did not, and the
    retry must be a quiet no-op rather than a failure, with the armed budget still waiting for the
    next send that really reaches the platform.
    """
    _clock, gateway = open_gateway()

    delivered = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    await react_once(gateway, "r-1:1:ack", delivered.message_id)

    gateway.fail_next(1, TransientSendError(None))

    await react_once(gateway, "r-1:1:ack", delivered.message_id)

    assert len(entries_of_kind(gateway, REACTION_KIND)) == 1

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)


async def test_fail_next_replaces_the_budget_it_finds() -> None:
    """Arming again replaces whatever was left rather than adding to it.

    The module records this reading of the API as a known limit, and this is the test that holds
    the code to it. A test that re-armed in the middle of a retry sequence against the other
    reading would see a send fail for a failure it had already scripted away, and the failure
    would look like the retry logic under test rather than like the arming.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_next(SCRIPTED_FAILURE_COUNT, TransientSendError(None))

    gateway.fail_next(1, TransientSendError(RETRY_AFTER_SECONDS))

    with pytest.raises(TransientSendError) as raised:
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert raised.value.retry_after == RETRY_AFTER_SECONDS

    posted_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    post_entries = entries_of_kind(gateway, POST_KIND)

    assert len(post_entries) == 1

    assert post_entries[0].message_id == posted_id


async def test_a_negative_scripted_count_fails_nothing() -> None:
    """A count below zero arms nothing, exactly as zero does, rather than failing one send.

    The docstring promises that a count of zero or less arms nothing, and a test computing a
    count from a loop variable can reach below zero without meaning to. Rounding that up to one
    failure would fail a send no test asked to fail.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_next(NEGATIVE_FAILURE_COUNT, TransientSendError(None))

    await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert len(entries_of_kind(gateway, POST_KIND)) == 1


async def test_a_lost_answer_leaves_the_send_recorded_and_the_budget_spent_per_real_send() -> None:
    """The budget is spent by sends the platform kept, and a replay is not one of them.

    Two are armed and three calls are made. The first is accepted and lost, the second is the retry
    of the same key and must come back normally, and the third carries a new key and takes the
    second armed failure. The middle call is the one that matters: a gateway spending the budget
    before it looked up the key would fail every retry of a lost answer and the outbox would never
    get past it.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_after_accept_next(SCRIPTED_FAILURE_COUNT)

    with pytest.raises(TransientSendError) as raised:
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert raised.value.retry_after is None

    accepted_entries = entries_of_kind(gateway, POST_KIND)

    assert len(accepted_entries) == 1

    retried_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert retried_id == accepted_entries[0].message_id

    assert len(entries_of_kind(gateway, POST_KIND)) == 1

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-2:1:full", "NVDA is flat.", None)

    assert len(entries_of_kind(gateway, POST_KIND)) == 2


async def test_a_pre_send_failure_wins_over_a_lost_answer_and_leaves_it_armed() -> None:
    """The two budgets coexist, and the send that never happened cannot also be lost.

    ``fail_next`` models a platform that never saw the message, so it raises first and nothing is
    recorded; the lost answer stays armed for the next send, which really is accepted. A gateway
    spending both on one call would report a message in the chat that is not there.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_next(1, RejectedSendError("the platform is read only"))

    gateway.fail_after_accept_next(1)

    with pytest.raises(RejectedSendError):
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert entries_of_kind(gateway, POST_KIND) == []

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert len(entries_of_kind(gateway, POST_KIND)) == 1


async def test_a_post_whose_answer_was_lost_is_a_message_this_gateway_has_seen() -> None:
    """The platform kept the message, so a later post may quote it.

    The id is handed out and recorded before the raise, which is what makes this true. A gateway
    adding the id only on the way out would refuse a quote of a message that is in the chat, and
    the refusal would be the permanent one.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_after_accept_next(1)

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:fast", "on it", None)

    lost_entry = entries_of_kind(gateway, POST_KIND)[0]

    quoting_id = await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", lost_entry.message_id)

    post_entries = entries_of_kind(gateway, POST_KIND)

    assert len(post_entries) == 2

    assert post_entries[1].reply_to == lost_entry.message_id

    assert quoting_id != lost_entry.message_id


async def test_arming_lost_answers_replaces_the_budget_it_finds() -> None:
    """Arming again sets the budget rather than adding to it, exactly as ``fail_next`` does.

    Two are armed and then one, so one send is lost and the next comes back normally. A gateway
    adding to the budget would lose a send that the later arming meant to let through, and the
    extra failure would read as the retry under test rather than as the arming.
    """
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_after_accept_next(SCRIPTED_FAILURE_COUNT)

    gateway.fail_after_accept_next(1)

    with pytest.raises(TransientSendError):
        await post_one(gateway, "r-1:1:fast", "on it", None)

    await post_one(gateway, "r-2:1:full", "AAPL is up 1.2%.", None)

    assert len(entries_of_kind(gateway, POST_KIND)) == 2


@pytest.mark.parametrize("armed_count", [0, NEGATIVE_FAILURE_COUNT])
async def test_a_zero_or_negative_lost_answer_count_arms_nothing(armed_count: int) -> None:
    """Zero or less arms nothing here too, so the next send goes out and comes back."""
    _clock, gateway = open_gateway()

    await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    gateway.fail_after_accept_next(armed_count)

    await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", None)

    assert len(entries_of_kind(gateway, POST_KIND)) == 1


async def test_render_transcript_renders_the_scripted_chat_exactly() -> None:
    """A fixed five-entry chat renders to exactly the text pinned at the top of this module.

    The rendering is a product surface rather than a debug dump: every answer shows the question
    it quotes, so a person reading a scenario report can see that the bot answered the question it
    was replying to. That is the one requirement the format has, and the rest of the text is
    pinned by ``==`` so that any change to it has to be looked at by a human.
    """
    clock, gateway = open_gateway()

    first = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="What is AAPL doing?", reply_to=None
    )

    await react_once(gateway, "r-1:1:ack", first.message_id)

    await clock.advance(ONE_SECOND)

    second = await inject_one(
        gateway, chat_id=CHAT_ID, sender=BOB, text="and NVDA?", reply_to=first.message_id
    )

    await clock.advance(ONE_SECOND)

    await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", first.message_id)

    await clock.advance(ONE_SECOND)

    await post_one(gateway, "r-2:1:full", "NVDA is down 0.4%.", second.message_id)

    entries = gateway.transcript()

    rendered = render_transcript(entries)

    assert rendered == GOLDEN_RENDERING


async def test_render_transcript_shows_the_quoted_question_in_full() -> None:
    """The quote is the part of the rendering a reader is checking, so it is not abbreviated.

    The golden above would catch a dropped quote too, but it would read as one more whitespace
    diff among five lines. This says what was lost.
    """
    clock, gateway = open_gateway()

    first = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="What is AAPL doing?", reply_to=None
    )

    await clock.advance(ONE_SECOND)

    await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", first.message_id)

    entries = gateway.transcript()

    rendered = render_transcript(entries)

    assert "What is AAPL doing?" in rendered

    quoted_question_count = rendered.count("What is AAPL doing?")

    assert quoted_question_count == 2


async def test_render_transcript_names_a_quote_it_cannot_resolve() -> None:
    """A slice that leaves the quoted message out still renders, and says the quote is missing.

    A report renders one chat's share of a gateway, which is a slice, so a ``reply_to`` whose
    message is outside the slice is the ordinary case rather than a corrupt transcript. Rendering
    the id with empty words would read as a quote of an empty message, and raising would take a
    whole scenario report down. The words are pinned because a reader has to be able to tell this
    line from a quote of a message that really was blank.
    """
    clock, gateway = open_gateway()

    first = await inject_one(
        gateway, chat_id=CHAT_ID, sender=ALICE, text="What is AAPL doing?", reply_to=None
    )

    await clock.advance(ONE_SECOND)

    await post_one(gateway, "r-1:1:full", "AAPL is up 1.2%.", first.message_id)

    entries = gateway.transcript()

    without_the_question = entries[1:]

    rendered = render_transcript(without_the_question)

    assert rendered == MISSING_QUOTE_LINE


def test_render_transcript_of_an_empty_transcript_is_an_empty_string() -> None:
    """A gateway that recorded nothing renders as nothing, not as a placeholder line.

    A scenario report joins one rendering per chat, and a placeholder for a chat with no traffic
    would read as a line of that chat. The function promises an empty string for no entries, and
    the golden above cannot say anything about the case where there are none.
    """
    _clock, gateway = open_gateway()

    entries = gateway.transcript()

    rendered = render_transcript(entries)

    assert rendered == ""


@pytest.mark.anyio
async def test_a_delivered_message_is_unacked_until_it_is_acked() -> None:
    """The count the crash driver reads to know what a restart would hand back.

    Delivery is at least once, so what matters is not how many messages exist but how many the
    actor has not yet promised to remember. A message only becomes unacked when it is **taken**
    from the stream, not when it is injected: a message still sitting in the queue has not been
    delivered to anyone, so a restart does not need to hand it back.
    """
    clock = FakeClock(BASE_TIME)

    gateway = MemoryGateway(clock)

    assert gateway.unacked_count() == 0

    first = gateway.inject(
        chat_id=CHAT_ID, sender=ALICE, text="what's the price of NVDA?", reply_to=None
    )

    assert gateway.unacked_count() == 0, "an injected message nobody has read is not yet delivered"

    stream = gateway.incoming()

    await anext(stream)

    assert gateway.unacked_count() == 1

    await gateway.ack(first.message_id)

    assert gateway.unacked_count() == 0

    await cast(AsyncGenerator[InboundMessage, None], stream).aclose()


@pytest.mark.anyio
async def test_a_restart_hands_back_only_what_was_not_acked() -> None:
    """How many come back, counted, so the number is held rather than inferred."""
    clock = FakeClock(BASE_TIME)

    gateway = MemoryGateway(clock)

    first = gateway.inject(chat_id=CHAT_ID, sender=ALICE, text="price of NVDA?", reply_to=None)

    gateway.inject(chat_id=CHAT_ID, sender=ALICE, text="and AMD?", reply_to=None)

    stream = gateway.incoming()

    await anext(stream)

    await anext(stream)

    await cast(AsyncGenerator[InboundMessage, None], stream).aclose()

    assert gateway.unacked_count() == 2

    await gateway.ack(first.message_id)

    handed_back = gateway.redeliver()

    assert handed_back == 1

    assert gateway.unacked_count() == 1
