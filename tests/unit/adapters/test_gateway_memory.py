"""What is true of the in-memory gateway alone, on top of the shared gateway contract.

``tests/contracts/gateway_contract.py`` holds every promise the ``ChatGateway`` port makes, and
the memory gateway is one parameter of it. What is left here is what only this adapter promises:
that it stamps time from the clock it was handed, that its platform ids come from one shared
counter in a format that sorts, that ``fail_next`` scripts failures for a retry test, and that
``render_transcript`` renders a chat a human can check.

The golden rendering at the end of the module pins a product surface. Scenarios and reports print
it and a person reads it to see whether the bot answered the right question, so the expected text
is written out line by line here: it breaks on any whitespace change, and that is what it is for.
"""

import re
from datetime import UTC, datetime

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
    transcript: this is the retry story part 6.5 will rely on.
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
    part 6.5's retry rules a transient error for a post that can never succeed and have it retry
    until the budget ran out. A scripted failure is also meant to stand for a platform that was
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
