"""The ChatGateway contract: every promise the port makes, checked against every gateway.

The suite is parametrized by ``GATEWAY_HARNESS_FACTORIES``, so the web gateway of part 10.1 joins
it by adding one ``pytest.param`` to that list, naming an opener of the same shape as
``open_memory_gateway`` below.

Two idioms were available and the choice is not arbitrary. ``clock_contract.py`` is a class each
adapter subclasses, because what differs between two clocks is a *method*: only the adapter's own
module knows how to make its time pass. ``event_store_contract.py`` is module-level functions
behind a factory fixture, because what differs between two stores is *data*: one callable that
opens one store.

A gateway is the second kind. What differs between two gateways is how an inbound message is put
in and how what reached the platform is read back, and both of those fall out of how the gateway
was constructed rather than out of a test's method: a ``MemoryGateway`` is handed a ``FakeClock``,
and a WebSocket gateway will need a server opened before the test and closed after it. So the
parameter is a factory that yields a harness, the harness carries those two operations by
composition, and a gateway that must be opened and closed fits the async context manager without
this suite knowing that it does.

Nothing here reads a gateway's internals. ``GatewayRecord`` is the suite's own shape for one thing
that reached the platform, and each harness maps its own gateway's record onto it, so the single
place in this file that names an adapter's field names is that harness.

Every test that reads ``incoming()`` opens the stream *before* injecting. Whether a gateway
buffers a message delivered before anyone was listening is not ruled, and a test that assumed it
did would be testing one gateway's queue rather than the port.

The seen post keys are **one** namespace for every gateway, not one per kind: ``SPEC.md`` line 356
gives the gateway a set of seen keys, so a key a post has used is refused for a reaction and the
other way round. ``CROSS_KIND_REUSE_REASON`` below is this suite's own copy of the required words
rather than an import from an adapter, which is the point: the wording is a promise of the port
that a new gateway has to meet, and a suite reading one implementation's constant would pass
whatever that implementation happened to say.

The failure path is part of the contract too, and it has two halves. A send that raises must either
have reached nobody, which the four refusal tests check by asserting the record did not grow, or
have recorded its key, which is what ``arm_accept_then_fail`` reaches: the next sends raise *after*
the platform accepted them, the shape a network gateway meets as a timeout on an accepted request.
A gateway joining this suite has to be able to arm that fault, because a harness that cannot has no
way to show its gateway keeps the retry promise on the one path that costs a duplicate.
"""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol, cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.gateway_web import WebGateway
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
from chatagent.ports.gateway import ChatGateway, RejectedSendError, TransientSendError
from tests.builders import make_outgoing_post, make_reaction

CHAT_ID = make_chat_id("chat-a")

OTHER_CHAT_ID = make_chat_id("chat-b")

ALICE = make_user_id("alice")

BOB = make_user_id("bob")

BASE_TIME = datetime(2026, 3, 1, 9, 15, tzinfo=UTC)

INBOUND_KIND = "inbound"

POST_KIND = "post"

REACTION_KIND = "reaction"

EYES_EMOJI = "\N{EYES}"

UNKNOWN_MESSAGE_ID = make_message_id("msg_999999")

CROSS_KIND_REUSE_REASON = "post_key reused across kinds"

ONE_ACCEPTED_FAILURE = 1

INCOMING_TIMEOUT_SECONDS = 5.0

POST_BUDGET_SECONDS = 30.0

CONCURRENT_POST_COUNT = 100

DISTINCT_POST_KEY_COUNT = 50

MAX_SCRIPT_LENGTH = 6


@dataclass(frozen=True)
class GatewayRecord:
    """One thing that reached the platform, in the shape this suite compares.

    It is deliberately not any adapter's own record type. A gateway records what it likes; what
    every gateway has to be able to say is what kind of thing this was, which platform id it
    carries, which chat it belongs to, who sent it, what it said, what it quotes and which key
    fenced it.
    """

    kind: str

    message_id: str

    chat_id: str

    sender: str

    body: str

    reply_to: str | None

    post_key: str | None


class GatewayHarness(Protocol):
    """One gateway under test, with the two operations a contract test needs around it."""

    @property
    def gateway(self) -> ChatGateway:
        """Return the gateway itself, as the port describes it."""
        ...

    async def deliver(
        self, *, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None
    ) -> InboundMessage:
        """Make one inbound message arrive, however this gateway's platform delivers one.

        Args:
            chat_id: The chat the message arrives in.
            sender: Who sent it.
            text: What it says.
            reply_to: The message it quotes, or None.

        Returns:
            The message as the gateway reports it, carrying the platform id it was given.
        """
        ...

    def records(self) -> tuple[GatewayRecord, ...]:
        """Return everything that reached the platform, in the order the gateway recorded it.

        Returns:
            One record per inbound message, post and reaction, oldest first.
        """
        ...

    async def restart(self) -> None:
        """Do whatever a restart is for this platform, after which unacked messages come back.

        The port promises at-least-once delivery: a message the actor has not acked is redelivered
        after a restart. There is no operation on ``ChatGateway`` that causes one, so it lives
        here, which is what this suite's harness shape is for. For the in-memory gateway a restart
        is a method call; for a WebSocket gateway it will be a reconnection.
        """
        ...

    def arm_accept_then_fail(self, count: int) -> None:
        """Make the next ``count`` sends raise *after* the platform has accepted them.

        This is the one fault a gateway cannot survive by accident: the message is in the chat and
        the answer that carried its id was lost. Every gateway in this suite has to be able to arm
        it, because the alternative is a retry promise checked on no path that could break it.

        Args:
            count: How many of the next sends the platform takes and then fails to answer.
        """
        ...


class MemoryGatewayHarness:
    """The in-memory gateway, with its transcript mapped onto this suite's record shape."""

    def __init__(self, gateway: MemoryGateway) -> None:
        """Hold the gateway this harness drives.

        Args:
            gateway: The in-memory gateway under test.
        """
        self._gateway = gateway

    @property
    def gateway(self) -> ChatGateway:
        """Return the gateway itself, as the port describes it."""
        under_test = self._gateway

        return under_test

    async def deliver(
        self, *, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None
    ) -> InboundMessage:
        """Inject one message, which is how a message arrives on this gateway.

        Args:
            chat_id: The chat the message arrives in.
            sender: Who sent it.
            text: What it says.
            reply_to: The message it quotes, or None.

        Returns:
            The injected message.
        """
        delivered = self._gateway.inject(
            chat_id=chat_id, sender=sender, text=text, reply_to=reply_to
        )

        return delivered

    async def restart(self) -> None:
        """Hand every unacked message back, which is this gateway's whole restart."""
        self._gateway.redeliver()

    def records(self) -> tuple[GatewayRecord, ...]:
        """Return the transcript, one entry at a time, in this suite's shape.

        ``str()`` is taken of the entry's kind because a ``StrEnum`` member and a plain string
        both render to the value, so the suite's three kind constants compare equal either way.

        Returns:
            One record per transcript entry, oldest first.
        """
        entries = self._gateway.transcript()

        mapped: list[GatewayRecord] = []

        for one_entry in entries:
            kind_text = str(one_entry.kind)

            one_record = GatewayRecord(
                kind=kind_text,
                message_id=one_entry.message_id,
                chat_id=one_entry.chat_id,
                sender=one_entry.sender,
                body=one_entry.text,
                reply_to=one_entry.reply_to,
                post_key=one_entry.post_key,
            )

            mapped.append(one_record)

        frozen_records = tuple(mapped)

        return frozen_records

    def arm_accept_then_fail(self, count: int) -> None:
        """Arm the in-memory gateway's record-then-raise failures.

        Args:
            count: How many of the next sends the platform takes and then fails to answer.
        """
        self._gateway.fail_after_accept_next(count)


HarnessFactory = Callable[[], AbstractAsyncContextManager[GatewayHarness]]


class WebGatewayHarness:
    """One web gateway under test, driven the way its own platform drives it."""

    def __init__(self, gateway: WebGateway) -> None:
        """Hold the gateway this harness drives.

        Args:
            gateway: The web gateway under test.
        """
        self._gateway = gateway

    @property
    def gateway(self) -> ChatGateway:
        """Return the gateway itself, as the port describes it."""
        under_test = self._gateway

        return under_test

    async def deliver(
        self, *, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None
    ) -> InboundMessage:
        """Inject one message, which is how a message arrives from a browser.

        Args:
            chat_id: The chat the message arrives in.
            sender: Who sent it.
            text: What it says.
            reply_to: The message it quotes, or None.

        Returns:
            The accepted message.
        """
        delivered = self._gateway.inject(chat_id, sender, text, reply_to)

        return delivered

    async def restart(self) -> None:
        """Hand every unacked message back, which is this gateway's whole restart."""
        self._gateway.redeliver()

    def arm_accept_then_fail(self, count: int) -> None:
        """Arm the next sends to be recorded and then raise.

        Args:
            count: How many sends are accepted and then raise.
        """
        self._gateway.fail_after_accept_next(count)

    def records(self) -> tuple[GatewayRecord, ...]:
        """Return every chat's feed in this suite's shape, in the order things happened.

        Args:
            None.

        Returns:
            The records.
        """
        collected: list[GatewayRecord] = []

        for one_chat_id in self._gateway.chat_ids():
            for one_entry in self._gateway.feed(make_chat_id(one_chat_id)):
                one_record = GatewayRecord(
                    kind=str(one_entry.kind),
                    message_id=one_entry.message_id,
                    chat_id=one_entry.chat_id,
                    sender=one_entry.sender,
                    body=one_entry.text,
                    reply_to=one_entry.reply_to,
                    post_key=one_entry.post_key,
                )

                collected.append(one_record)

        frozen_records = tuple(collected)

        return frozen_records


@asynccontextmanager
async def open_web_gateway() -> AsyncGenerator[GatewayHarness]:
    """Open the web gateway on a fake clock held at one instant.

    Yields:
        A harness over a gateway that has seen nothing.
    """
    clock = FakeClock(BASE_TIME)

    gateway = WebGateway(clock)

    harness = WebGatewayHarness(gateway)

    yield harness

    await gateway.aclose()


@asynccontextmanager
async def open_memory_gateway() -> AsyncGenerator[GatewayHarness]:
    """Open the in-memory gateway on a fake clock held at one instant.

    Yields:
        A harness over a gateway that has seen nothing.
    """
    clock = FakeClock(BASE_TIME)

    gateway = MemoryGateway(clock)

    harness = MemoryGatewayHarness(gateway)

    yield harness


GATEWAY_HARNESS_FACTORIES = [
    pytest.param(open_memory_gateway, id="memory"),
    pytest.param(open_web_gateway, id="web"),
]


@pytest.fixture(scope="module", params=GATEWAY_HARNESS_FACTORIES)
def gateway_harness_factory(request: pytest.FixtureRequest) -> HarnessFactory:
    """Return one gateway's factory, which opens a gateway that has seen nothing.

    The fixture is module scoped because a Hypothesis property may not take a function-scoped
    fixture, and the ordering property needs a fresh gateway for every example rather than one for
    the whole test. A factory carries no state, so sharing it across the module shares nothing.

    Args:
        request: The parametrized request carrying one factory from GATEWAY_HARNESS_FACTORIES.

    Returns:
        The factory for this parameter.
    """
    factory = cast(HarnessFactory, request.param)

    return factory


@pytest.fixture
async def harness(gateway_harness_factory: HarnessFactory) -> AsyncIterator[GatewayHarness]:
    """Open one empty gateway for one test and close it afterwards.

    Args:
        gateway_harness_factory: The factory for the gateway under test.

    Yields:
        A harness over a gateway that has seen nothing.
    """
    async with gateway_harness_factory() as one_harness:
        yield one_harness


async def close_incoming(stream: AsyncIterator[InboundMessage]) -> None:
    """Close one inbound stream.

    The port declares ``incoming`` as returning an ``AsyncIterator``, which has no closing
    operation of its own, so closing means the async generator protocol's ``aclose``. That is the
    reading of "closing the stream" this suite takes, the same one the event store contract takes
    of closing a subscriber.

    Args:
        stream: The iterator to close.
    """
    generator = cast(AsyncGenerator[InboundMessage, None], stream)

    await generator.aclose()


@asynccontextmanager
async def open_incoming(gateway: ChatGateway) -> AsyncGenerator[AsyncIterator[InboundMessage]]:
    """Start listening on entry and stop listening on exit, however the test ends.

    Args:
        gateway: The gateway to listen to.

    Yields:
        The inbound stream.
    """
    stream = gateway.incoming()

    try:
        yield stream
    finally:
        await close_incoming(stream)


async def next_inbound(stream: AsyncIterator[InboundMessage]) -> InboundMessage:
    """Return the next message the stream delivers, failing rather than hanging.

    Args:
        stream: The inbound stream to read.

    Returns:
        The next message it yields.
    """
    pending = anext(stream)

    delivered = await asyncio.wait_for(pending, INCOMING_TIMEOUT_SECONDS)

    return delivered


async def take_inbound(stream: AsyncIterator[InboundMessage], count: int) -> list[InboundMessage]:
    """Return the next several messages the stream delivers, in its own order.

    Args:
        stream: The inbound stream to read.
        count: How many messages to take.

    Returns:
        The messages it yielded, in the order it yielded them.
    """
    taken: list[InboundMessage] = []

    for _ in range(count):
        one_message = await next_inbound(stream)

        taken.append(one_message)

    return taken


def records_of_kind(records: tuple[GatewayRecord, ...], wanted_kind: str) -> list[GatewayRecord]:
    """Return only the records of one kind, keeping the gateway's order.

    Args:
        records: Everything the gateway recorded.
        wanted_kind: The kind to keep.

    Returns:
        The matching records, oldest first.
    """
    kept: list[GatewayRecord] = []

    for one_record in records:
        if one_record.kind != wanted_kind:
            continue

        kept.append(one_record)

    return kept


def records_in_chat(records: tuple[GatewayRecord, ...], wanted_chat: str) -> list[GatewayRecord]:
    """Return only the records belonging to one chat, keeping the gateway's order.

    Args:
        records: Everything the gateway recorded.
        wanted_chat: The chat to keep.

    Returns:
        The matching records, oldest first.
    """
    kept: list[GatewayRecord] = []

    for one_record in records:
        if one_record.chat_id != wanted_chat:
            continue

        kept.append(one_record)

    return kept


def record_identity(record: GatewayRecord) -> str:
    """Return the one name that picks this record out of a whole transcript.

    An inbound message is named by the platform id it was given; a post and a reaction are named
    by the key that fenced them. The two spaces cannot collide, because a post key is chosen by
    the caller and a platform id is handed out by the gateway.

    Args:
        record: The record to name.

    Returns:
        The record's identity.
    """
    if record.kind == INBOUND_KIND:
        inbound_identity = record.message_id

        return inbound_identity

    sending_key = record.post_key

    assert sending_key is not None, "a post or a reaction must record the key that fenced it"

    return sending_key


def identities_of(records: tuple[GatewayRecord, ...]) -> list[str]:
    """Return every record's identity, in the gateway's own order.

    Args:
        records: Everything the gateway recorded.

    Returns:
        One identity per record, oldest first.
    """
    identities: list[str] = []

    for one_record in records:
        one_identity = record_identity(one_record)

        identities.append(one_identity)

    return identities


def bodies_of(records: list[GatewayRecord]) -> list[str]:
    """Return what each record said, in order.

    Args:
        records: The records to read.

    Returns:
        One body per record.
    """
    bodies: list[str] = []

    for one_record in records:
        bodies.append(one_record.body)

    return bodies


def texts_of(messages: list[InboundMessage]) -> list[str]:
    """Return what each message said, in order.

    Args:
        messages: The messages to read.

    Returns:
        One text per message.
    """
    texts: list[str] = []

    for one_message in messages:
        texts.append(one_message.text)

    return texts


def messages_in_chat(messages: list[InboundMessage], wanted_chat: str) -> list[InboundMessage]:
    """Return only the messages belonging to one chat, keeping the delivery order.

    The port's ``incoming`` carries every chat the gateway serves, so isolation between two chats
    is not two streams: it is that each message names its own chat and one chat's messages never
    appear as the other's.

    Args:
        messages: The messages the stream delivered.
        wanted_chat: The chat to keep.

    Returns:
        The matching messages, in delivery order.
    """
    kept: list[InboundMessage] = []

    for one_message in messages:
        if one_message.chat_id != wanted_chat:
            continue

        kept.append(one_message)

    return kept


async def establish_chat(one_harness: GatewayHarness, chat_id: ChatId) -> InboundMessage:
    """Deliver one message into a chat, so the gateway has seen the chat and that message.

    Every test that posts starts a chat this way rather than posting into a chat the gateway has
    never heard of. In the running system a post is always an answer to something, so a chat the
    outbox posts into has always delivered a message first, and whether a gateway will post into a
    chat it has never seen is not ruled either way.

    Args:
        one_harness: The gateway under test.
        chat_id: The chat to start.

    Returns:
        The delivered message.
    """
    delivered = await one_harness.deliver(
        chat_id=chat_id, sender=ALICE, text="what is AAPL doing?", reply_to=None
    )

    return delivered


async def race_posts(
    gateway: ChatGateway, chat_id: ChatId, total: int, distinct: int
) -> list[MessageId]:
    """Start many posts over a smaller number of keys at once and let them all run.

    Every post is created as a task before any of them is awaited, so the whole batch is on the
    loop together. The keys repeat on a cycle, so the two calls that share a key are as far apart
    in launch order as the batch allows.

    Args:
        gateway: The gateway to post to.
        chat_id: The chat to post into.
        total: How many calls to make.
        distinct: How many different keys to spread them over.

    Returns:
        The id each call returned, in launch order.
    """
    post_tasks: list[asyncio.Task[MessageId]] = []

    for index in range(total):
        key_number = index % distinct

        post_key = make_post_key(f"race-{key_number}:1:full")

        one_post = make_outgoing_post(
            post_key=post_key,
            chat_id=chat_id,
            text=f"answer number {key_number}",
            reply_to=None,
        )

        coroutine = gateway.post(one_post)

        one_task = asyncio.create_task(coroutine)

        post_tasks.append(one_task)

    await asyncio.wait(post_tasks)

    returned_ids: list[MessageId] = []

    for one_task in post_tasks:
        one_id = one_task.result()

        returned_ids.append(one_id)

    return returned_ids


async def run_one_scripted_call(
    one_harness: GatewayHarness,
    completions: list[str],
    kind: str,
    index: int,
    seed_id: MessageId,
) -> None:
    """Make one call of one kind and record its identity at the moment the call returns.

    The identity goes on the list after the call has come back, so the list is the order the calls
    *finished* in and not the order they were launched in. The two are the same only for a gateway
    that never suspends inside a call, and the port does not promise that.

    Args:
        one_harness: The gateway under test.
        completions: The list to record this call's identity on when it returns.
        kind: Which call to make.
        index: This call's place in the script, used to keep every key and text distinct.
        seed_id: A message the gateway has already seen, for a reaction to sit on.
    """
    if kind == INBOUND_KIND:
        delivered = await one_harness.deliver(
            chat_id=CHAT_ID, sender=BOB, text=f"question {index}", reply_to=None
        )

        completions.append(delivered.message_id)

        return

    if kind == POST_KIND:
        post_key = make_post_key(f"script-{index}:1:full")

        one_post = make_outgoing_post(
            post_key=post_key, chat_id=CHAT_ID, text=f"answer {index}", reply_to=None
        )

        await one_harness.gateway.post(one_post)

        completions.append(post_key)

        return

    reaction_key = make_post_key(f"script-{index}:1:ack")

    one_reaction = make_reaction(
        post_key=reaction_key, chat_id=CHAT_ID, message_id=seed_id, emoji=EYES_EMOJI
    )

    await one_harness.gateway.react(one_reaction)

    completions.append(reaction_key)


SCRIPTED_CALL_KINDS = st.sampled_from([INBOUND_KIND, POST_KIND, REACTION_KIND])

SCRIPTS = st.lists(SCRIPTED_CALL_KINDS, min_size=1, max_size=MAX_SCRIPT_LENGTH)


async def test_the_gateway_satisfies_the_chat_gateway_protocol(harness: GatewayHarness) -> None:
    """Whatever is under test answers to the whole ChatGateway protocol."""
    under_test = harness.gateway

    assert isinstance(under_test, ChatGateway)


async def test_a_gateway_that_has_seen_nothing_records_nothing(harness: GatewayHarness) -> None:
    """A fresh gateway's record is empty, so every later count starts from zero."""
    records = harness.records()

    assert records == ()


async def test_post_returns_a_platform_id_and_records_one_post(harness: GatewayHarness) -> None:
    """One post comes back with the platform's id for it and leaves exactly one record."""
    seed = await establish_chat(harness, CHAT_ID)

    post_key = make_post_key("r-1:1:full")

    one_post = make_outgoing_post(
        post_key=post_key, chat_id=CHAT_ID, text="AAPL is up 1.2%.", reply_to=seed.message_id
    )

    returned_id = await harness.gateway.post(one_post)

    assert len(returned_id) > 0

    posts = records_of_kind(harness.records(), POST_KIND)

    assert len(posts) == 1

    only_post = posts[0]

    assert only_post.message_id == returned_id

    assert only_post.chat_id == CHAT_ID

    assert only_post.body == "AAPL is up 1.2%."

    assert only_post.reply_to == seed.message_id

    assert only_post.post_key == post_key


async def test_a_repeated_post_key_returns_the_same_id_and_posts_once(
    harness: GatewayHarness,
) -> None:
    """Both halves of idempotency: the same id comes back and the record does not grow.

    A gateway that posted twice and happened to return the first id would pass an assertion on the
    returned id alone, which is why the count is asserted in the same test.
    """
    await establish_chat(harness, CHAT_ID)

    post_key = make_post_key("r-1:1:full")

    one_post = make_outgoing_post(
        post_key=post_key, chat_id=CHAT_ID, text="AAPL is up 1.2%.", reply_to=None
    )

    first_id = await harness.gateway.post(one_post)

    posts_after_first = records_of_kind(harness.records(), POST_KIND)

    assert len(posts_after_first) == 1

    second_id = await harness.gateway.post(one_post)

    assert second_id == first_id

    posts_after_second = records_of_kind(harness.records(), POST_KIND)

    assert len(posts_after_second) == 1


async def test_a_repeated_post_key_with_different_text_still_posts_once(
    harness: GatewayHarness,
) -> None:
    """The key alone decides a repeat, so the second call's text is ignored, not posted.

    The outbox retries under the same key after a crash, and it rebuilds the text from the same
    result, so the two texts agree in practice. What this pins is that the gateway is keyed on the
    key: a gateway comparing content would post the second call as a new message.
    """
    await establish_chat(harness, CHAT_ID)

    post_key = make_post_key("r-1:1:full")

    first_post = make_outgoing_post(
        post_key=post_key, chat_id=CHAT_ID, text="AAPL is up 1.2%.", reply_to=None
    )

    second_post = make_outgoing_post(
        post_key=post_key, chat_id=CHAT_ID, text="AAPL is down 1.2%.", reply_to=None
    )

    first_id = await harness.gateway.post(first_post)

    second_id = await harness.gateway.post(second_post)

    assert second_id == first_id

    posts = records_of_kind(harness.records(), POST_KIND)

    assert len(posts) == 1

    assert bodies_of(posts) == ["AAPL is up 1.2%."]


async def test_two_posts_with_the_same_text_and_different_keys_both_post(
    harness: GatewayHarness,
) -> None:
    """Identical text under two keys is two posts: the key is the only thing that dedups."""
    await establish_chat(harness, CHAT_ID)

    first_post = make_outgoing_post(
        post_key=make_post_key("r-1:1:full"), chat_id=CHAT_ID, text="on it", reply_to=None
    )

    second_post = make_outgoing_post(
        post_key=make_post_key("r-2:1:full"), chat_id=CHAT_ID, text="on it", reply_to=None
    )

    first_id = await harness.gateway.post(first_post)

    second_id = await harness.gateway.post(second_post)

    assert second_id != first_id

    posts = records_of_kind(harness.records(), POST_KIND)

    assert len(posts) == 2

    assert bodies_of(posts) == ["on it", "on it"]


async def test_a_repeated_reaction_key_reacts_once(harness: GatewayHarness) -> None:
    """A reaction is idempotent on its key: the second call leaves no second record."""
    seed = await establish_chat(harness, CHAT_ID)

    one_reaction = make_reaction(
        post_key=make_post_key("r-1:1:ack"),
        chat_id=CHAT_ID,
        message_id=seed.message_id,
        emoji=EYES_EMOJI,
    )

    await harness.gateway.react(one_reaction)

    reactions_after_first = records_of_kind(harness.records(), REACTION_KIND)

    assert len(reactions_after_first) == 1

    await harness.gateway.react(one_reaction)

    reactions_after_second = records_of_kind(harness.records(), REACTION_KIND)

    assert len(reactions_after_second) == 1

    only_reaction = reactions_after_second[0]

    assert only_reaction.body == EYES_EMOJI

    assert only_reaction.chat_id == CHAT_ID


async def test_two_reactions_with_the_same_emoji_and_different_keys_both_react(
    harness: GatewayHarness,
) -> None:
    """The same emoji on the same message under two keys is two reactions, not one."""
    seed = await establish_chat(harness, CHAT_ID)

    first_reaction = make_reaction(
        post_key=make_post_key("r-1:1:ack"),
        chat_id=CHAT_ID,
        message_id=seed.message_id,
        emoji=EYES_EMOJI,
    )

    second_reaction = make_reaction(
        post_key=make_post_key("r-2:1:ack"),
        chat_id=CHAT_ID,
        message_id=seed.message_id,
        emoji=EYES_EMOJI,
    )

    await harness.gateway.react(first_reaction)

    await harness.gateway.react(second_reaction)

    reactions = records_of_kind(harness.records(), REACTION_KIND)

    assert len(reactions) == 2

    assert bodies_of(reactions) == [EYES_EMOJI, EYES_EMOJI]


async def test_a_post_that_raised_after_the_platform_accepted_it_posts_once_on_retry(
    harness: GatewayHarness,
) -> None:
    """A lost answer to an accepted post leaves one message and one id, not two.

    The refusal tests below cover the other half of the rule, where the send reached nobody and the
    record did not grow. This is the half that costs a duplicate in the chat. The count asserted
    *before* the retry is what keeps this honest: it holds the harness to having armed a send the
    platform really took, so a harness that quietly armed a failure the platform never saw fails
    here rather than passing vacuously. The error has to be the transient one, because the post
    landed: a gateway calling it permanent would have the outbox abandon a key already in the chat.
    """
    await establish_chat(harness, CHAT_ID)

    post_key = make_post_key("r-1:1:full")

    one_post = make_outgoing_post(
        post_key=post_key, chat_id=CHAT_ID, text="AAPL is up 1.2%.", reply_to=None
    )

    harness.arm_accept_then_fail(ONE_ACCEPTED_FAILURE)

    with pytest.raises(TransientSendError):
        await harness.gateway.post(one_post)

    accepted_posts = records_of_kind(harness.records(), POST_KIND)

    assert len(accepted_posts) == 1

    retried_id = await harness.gateway.post(one_post)

    posts_after_retry = records_of_kind(harness.records(), POST_KIND)

    assert len(posts_after_retry) == 1

    assert posts_after_retry[0].message_id == retried_id

    assert posts_after_retry[0].post_key == post_key

    assert bodies_of(posts_after_retry) == ["AAPL is up 1.2%."]


async def test_a_reaction_that_raised_after_the_platform_accepted_it_reacts_once_on_retry(
    harness: GatewayHarness,
) -> None:
    """The same rule for a reaction, which has no id of its own for the retry to agree on.

    ``react`` returns nothing, so the whole promise here is the count: the emoji the platform took
    stays one emoji after the retry. Without this half a gateway could record its keys on the way
    out of ``post`` alone and still ack twice on every lost answer, and the chat would show it.
    """
    seed = await establish_chat(harness, CHAT_ID)

    reaction_key = make_post_key("r-1:1:ack")

    one_reaction = make_reaction(
        post_key=reaction_key, chat_id=CHAT_ID, message_id=seed.message_id, emoji=EYES_EMOJI
    )

    harness.arm_accept_then_fail(ONE_ACCEPTED_FAILURE)

    with pytest.raises(TransientSendError):
        await harness.gateway.react(one_reaction)

    accepted_reactions = records_of_kind(harness.records(), REACTION_KIND)

    assert len(accepted_reactions) == 1

    await harness.gateway.react(one_reaction)

    reactions_after_retry = records_of_kind(harness.records(), REACTION_KIND)

    assert len(reactions_after_retry) == 1

    assert reactions_after_retry[0].post_key == reaction_key

    assert bodies_of(reactions_after_retry) == [EYES_EMOJI]


async def test_a_key_a_post_has_used_is_refused_for_a_reaction(harness: GatewayHarness) -> None:
    """One key carries one send: a reaction reusing a post's key is refused for good.

    The refusal is permanent rather than transient because the record it collides with does not go
    away: the same call retried under the same key is refused again for the same reason, and the
    delivery path reads exactly that out of the error type. A gateway raising a transient error
    here would be retried for ever.

    The reason text is asserted exactly rather than merely non-empty, which is what the two
    unknown-message tests below do. There the words name the message, so only the author of the
    message knows them; here the words are the same for every gateway, and they are the one thing
    that tells a log reader this refusal from a quote of a message the platform never delivered.
    """
    seed = await establish_chat(harness, CHAT_ID)

    shared_key = make_post_key("r-1:1:full")

    one_post = make_outgoing_post(
        post_key=shared_key, chat_id=CHAT_ID, text="AAPL is up 1.2%.", reply_to=None
    )

    await harness.gateway.post(one_post)

    records_before = harness.records()

    one_reaction = make_reaction(
        post_key=shared_key, chat_id=CHAT_ID, message_id=seed.message_id, emoji=EYES_EMOJI
    )

    with pytest.raises(RejectedSendError) as raised:
        await harness.gateway.react(one_reaction)

    assert raised.value.reason == CROSS_KIND_REUSE_REASON

    assert harness.records() == records_before


async def test_a_key_a_reaction_has_used_is_refused_for_a_post(harness: GatewayHarness) -> None:
    """The same rule in the other order, which is the half a one-sided check would pass.

    A gateway that keeps its reactions in their own namespace and looks only at its posted keys on
    the way into ``react`` passes the post-then-reaction case above and lets this one through, so
    the key here is the one a *reaction* took and the post is the send that has to be refused. What
    is asserted is the same pair: the permanent error with its reason, and a record that did not
    grow. Whether a refused send quietly consumed a platform id is not asserted, because the port
    promises nothing about how ids are handed out.
    """
    seed = await establish_chat(harness, CHAT_ID)

    shared_key = make_post_key("r-1:1:ack")

    one_reaction = make_reaction(
        post_key=shared_key, chat_id=CHAT_ID, message_id=seed.message_id, emoji=EYES_EMOJI
    )

    await harness.gateway.react(one_reaction)

    records_before = harness.records()

    one_post = make_outgoing_post(
        post_key=shared_key, chat_id=CHAT_ID, text="AAPL is up 1.2%.", reply_to=None
    )

    with pytest.raises(RejectedSendError) as raised:
        await harness.gateway.post(one_post)

    assert raised.value.reason == CROSS_KIND_REUSE_REASON

    assert harness.records() == records_before


async def test_a_post_quoting_a_message_the_gateway_never_saw_is_rejected(
    harness: GatewayHarness,
) -> None:
    """A reply_to the platform does not know is permanent, and nothing is recorded for it."""
    await establish_chat(harness, CHAT_ID)

    records_before = harness.records()

    one_post = make_outgoing_post(
        post_key=make_post_key("r-1:1:full"),
        chat_id=CHAT_ID,
        text="AAPL is up 1.2%.",
        reply_to=UNKNOWN_MESSAGE_ID,
    )

    with pytest.raises(RejectedSendError) as raised:
        await harness.gateway.post(one_post)

    rejection_reason = raised.value.reason

    assert len(rejection_reason) > 0

    assert harness.records() == records_before


async def test_a_reaction_to_a_message_the_gateway_never_saw_is_rejected(
    harness: GatewayHarness,
) -> None:
    """An emoji on a message the platform does not know is permanent, and records nothing.

    The post half of this is pinned above, and the two are one rule: a send naming a message the
    platform never delivered is refused for good. Without this half a gateway could drop the check
    on ``react`` alone and no test would notice, and the delivery path would retry an ack that can
    never land, for ever.
    """
    await establish_chat(harness, CHAT_ID)

    records_before = harness.records()

    one_reaction = make_reaction(
        post_key=make_post_key("r-1:1:ack"),
        chat_id=CHAT_ID,
        message_id=UNKNOWN_MESSAGE_ID,
        emoji=EYES_EMOJI,
    )

    with pytest.raises(RejectedSendError) as raised:
        await harness.gateway.react(one_reaction)

    rejection_reason = raised.value.reason

    assert len(rejection_reason) > 0

    assert harness.records() == records_before


async def test_a_post_may_quote_a_message_the_gateway_delivered(harness: GatewayHarness) -> None:
    """Answering the question that was asked is the normal case, so it must be allowed."""
    seed = await establish_chat(harness, CHAT_ID)

    one_post = make_outgoing_post(
        post_key=make_post_key("r-1:1:full"),
        chat_id=CHAT_ID,
        text="AAPL is up 1.2%.",
        reply_to=seed.message_id,
    )

    returned_id = await harness.gateway.post(one_post)

    assert returned_id != seed.message_id

    posts = records_of_kind(harness.records(), POST_KIND)

    assert len(posts) == 1

    assert posts[0].reply_to == seed.message_id


async def test_a_post_may_quote_the_bots_own_earlier_post(harness: GatewayHarness) -> None:
    """A message the gateway handed an id to is one it has seen, its own posts included."""
    await establish_chat(harness, CHAT_ID)

    first_post = make_outgoing_post(
        post_key=make_post_key("r-1:1:fast"), chat_id=CHAT_ID, text="on it", reply_to=None
    )

    first_id = await harness.gateway.post(first_post)

    second_post = make_outgoing_post(
        post_key=make_post_key("r-1:1:full"),
        chat_id=CHAT_ID,
        text="AAPL is up 1.2%.",
        reply_to=first_id,
    )

    await harness.gateway.post(second_post)

    posts = records_of_kind(harness.records(), POST_KIND)

    assert len(posts) == 2

    assert posts[1].reply_to == first_id


async def test_inbound_messages_arrive_on_incoming_in_inject_order(
    harness: GatewayHarness,
) -> None:
    """The stream hands over what arrived, in the order it arrived, with what it arrived with."""
    async with open_incoming(harness.gateway) as stream:
        first = await harness.deliver(
            chat_id=CHAT_ID, sender=ALICE, text="what is AAPL doing?", reply_to=None
        )

        second = await harness.deliver(
            chat_id=CHAT_ID, sender=BOB, text="and NVDA?", reply_to=first.message_id
        )

        third = await harness.deliver(chat_id=CHAT_ID, sender=ALICE, text="thanks", reply_to=None)

        delivered = await take_inbound(stream, 3)

    assert texts_of(delivered) == ["what is AAPL doing?", "and NVDA?", "thanks"]

    assert delivered[0] == first

    assert delivered[1] == second

    assert delivered[2] == third

    assert delivered[1].sender == BOB

    assert delivered[1].reply_to == first.message_id


async def test_two_chats_are_isolated_in_incoming(harness: GatewayHarness) -> None:
    """One stream carries both chats, and neither chat's messages show up as the other's."""
    async with open_incoming(harness.gateway) as stream:
        await harness.deliver(chat_id=CHAT_ID, sender=ALICE, text="a first", reply_to=None)

        await harness.deliver(chat_id=OTHER_CHAT_ID, sender=BOB, text="b first", reply_to=None)

        await harness.deliver(chat_id=CHAT_ID, sender=BOB, text="a second", reply_to=None)

        delivered = await take_inbound(stream, 3)

    in_first_chat = messages_in_chat(delivered, CHAT_ID)

    in_second_chat = messages_in_chat(delivered, OTHER_CHAT_ID)

    assert texts_of(in_first_chat) == ["a first", "a second"]

    assert texts_of(in_second_chat) == ["b first"]


async def test_two_chats_are_isolated_in_the_record(harness: GatewayHarness) -> None:
    """Every record names its own chat, so one chat's traffic never reads as the other's."""
    first_seed = await establish_chat(harness, CHAT_ID)

    second_seed = await establish_chat(harness, OTHER_CHAT_ID)

    first_post = make_outgoing_post(
        post_key=make_post_key("r-1:1:full"),
        chat_id=CHAT_ID,
        text="answer for a",
        reply_to=first_seed.message_id,
    )

    second_post = make_outgoing_post(
        post_key=make_post_key("r-2:1:full"),
        chat_id=OTHER_CHAT_ID,
        text="answer for b",
        reply_to=second_seed.message_id,
    )

    await harness.gateway.post(first_post)

    await harness.gateway.post(second_post)

    second_reaction = make_reaction(
        post_key=make_post_key("r-2:1:ack"),
        chat_id=OTHER_CHAT_ID,
        message_id=second_seed.message_id,
        emoji=EYES_EMOJI,
    )

    await harness.gateway.react(second_reaction)

    all_records = harness.records()

    in_first_chat = records_in_chat(all_records, CHAT_ID)

    in_second_chat = records_in_chat(all_records, OTHER_CHAT_ID)

    assert len(in_first_chat) == 2

    assert len(in_second_chat) == 3

    assert bodies_of(in_first_chat) == ["what is AAPL doing?", "answer for a"]

    assert bodies_of(in_second_chat) == [
        "what is AAPL doing?",
        "answer for b",
        EYES_EMOJI,
    ]


async def test_a_hundred_concurrent_posts_over_fifty_keys_record_fifty_posts(
    harness: GatewayHarness,
) -> None:
    """Two hundred calls' worth of pressure on fifty keys still leaves fifty posts.

    Both halves again: fifty records, and the pair of calls sharing a key agreeing on the id. A
    gateway handing out a second id for the second call of a pair would leave a hundred distinct
    ids even if it only recorded fifty.
    """
    await establish_chat(harness, CHAT_ID)

    racing = race_posts(harness.gateway, CHAT_ID, CONCURRENT_POST_COUNT, DISTINCT_POST_KEY_COUNT)

    returned_ids = await asyncio.wait_for(racing, POST_BUDGET_SECONDS)

    posts = records_of_kind(harness.records(), POST_KIND)

    assert len(posts) == DISTINCT_POST_KEY_COUNT

    distinct_returned = set(returned_ids)

    assert len(distinct_returned) == DISTINCT_POST_KEY_COUNT

    for key_number in range(DISTINCT_POST_KEY_COUNT):
        first_call_id = returned_ids[key_number]

        second_call_id = returned_ids[key_number + DISTINCT_POST_KEY_COUNT]

        assert second_call_id == first_call_id

    recorded_keys: list[str | None] = []

    for one_post in posts:
        recorded_keys.append(one_post.post_key)

    assert len(set(recorded_keys)) == DISTINCT_POST_KEY_COUNT


@given(script=SCRIPTS)
async def test_the_record_is_in_call_completion_order_with_rising_ids(
    gateway_harness_factory: HarnessFactory, script: list[str]
) -> None:
    """However calls interleave, the record is in the order they finished, with ids that rise.

    Distinct is not enough, and this is the half the shared counter exists for. Ids that are all
    different but out of platform order would mean the transcript and the ids disagree about which
    message the platform took first, so a reader sorting by id would get a different conversation
    from a reader reading the transcript. A gateway that mints an id before a suspension point and
    appends its entry after one has exactly that defect while keeping every id distinct, so only
    comparing neighbours catches it — and that shape passed all 2043 tests before this assertion.

    The expected order is built by the calls themselves as each one returns, so the property holds
    a gateway to completion order rather than to the order this test launched the calls in. A
    gateway that suspends inside a call, which the port allows, finishes in an order of the loop's
    choosing, and its record has to follow that order rather than the launch order.

    The property builds its own gateway per example rather than taking the function-scoped
    ``harness`` fixture, which Hypothesis would reuse across every example and which would
    therefore see the same post keys twice.
    """
    async with gateway_harness_factory() as one_harness:
        seed = await establish_chat(one_harness, CHAT_ID)

        completions: list[str] = [seed.message_id]

        call_tasks: list[asyncio.Task[None]] = []

        for index in range(len(script)):
            one_kind = script[index]

            coroutine = run_one_scripted_call(
                one_harness, completions, one_kind, index, seed.message_id
            )

            one_task = asyncio.create_task(coroutine)

            call_tasks.append(one_task)

        await asyncio.wait(call_tasks)

        for one_task in call_tasks:
            one_task.result()

        records = one_harness.records()

        assert identities_of(records) == completions

        assigned_ids: list[str] = []

        for one_record in records:
            if one_record.kind == REACTION_KIND:
                continue

            assigned_ids.append(one_record.message_id)

        distinct_assigned = set(assigned_ids)

        assert len(distinct_assigned) == len(assigned_ids)

        for one_index in range(1, len(assigned_ids)):
            previous_id = assigned_ids[one_index - 1]

            this_id = assigned_ids[one_index]

            assert this_id > previous_id


REDELIVERY_WAIT_SECONDS = 2.0


async def next_within(stream: AsyncIterator[InboundMessage]) -> InboundMessage | None:
    """Return the next message on a stream, or None if none arrives promptly.

    A redelivery test that simply awaited the stream would **hang** when redelivery is broken
    rather than fail, because nothing ever arrives. Measured against a gateway whose `redeliver`
    was planted as a no-op, the suite stopped at the 120-second `pytest-timeout` with a traceback
    into the selector. A bounded wait turns that into a named assertion in two seconds.

    Args:
        stream: The stream to read.

    Returns:
        The message, or None on timeout.
    """
    try:
        taken = await asyncio.wait_for(anext(stream), REDELIVERY_WAIT_SECONDS)
    except TimeoutError:
        return None

    return taken


async def test_acking_a_delivered_message_is_accepted(harness: GatewayHarness) -> None:
    """The actor acks every message it records, so the ordinary case must not raise."""
    delivered = await harness.deliver(
        chat_id=CHAT_ID, sender=ALICE, text="what's the price of NVDA?", reply_to=None
    )

    stream = harness.gateway.incoming()

    taken = await anext(stream)

    await close_incoming(stream)

    assert taken.message_id == delivered.message_id

    await harness.gateway.ack(delivered.message_id)


async def test_acking_twice_does_nothing(harness: GatewayHarness) -> None:
    """At-least-once delivery means a duplicate ack is ordinary, not an error.

    A gateway that raised here would turn the harmless case into a crash: after a redelivery the
    actor acks a message it has already acked, because its own log is what it trusts.
    """
    delivered = await harness.deliver(
        chat_id=CHAT_ID, sender=ALICE, text="what's the price of NVDA?", reply_to=None
    )

    stream = harness.gateway.incoming()

    await anext(stream)

    await close_incoming(stream)

    await harness.gateway.ack(delivered.message_id)

    await harness.gateway.ack(delivered.message_id)


async def test_acking_a_message_the_gateway_never_delivered_does_nothing(
    harness: GatewayHarness,
) -> None:
    """A platform that errors on an unknown id is reporting its own forgetting."""
    await harness.gateway.ack(make_message_id("never-delivered"))


async def test_an_unacked_message_comes_back_after_a_restart(harness: GatewayHarness) -> None:
    """The at-least-once promise: a crash between delivery and the log must not lose a question."""
    delivered = await harness.deliver(
        chat_id=CHAT_ID, sender=ALICE, text="what's the price of NVDA?", reply_to=None
    )

    stream = harness.gateway.incoming()

    first = await anext(stream)

    await close_incoming(stream)

    assert first.message_id == delivered.message_id

    await harness.restart()

    again = harness.gateway.incoming()

    second = await next_within(again)

    await close_incoming(again)

    assert second is not None, "nothing was redelivered, so an unacked message would be lost"

    assert second.message_id == delivered.message_id


async def test_an_acked_message_does_not_come_back(harness: GatewayHarness) -> None:
    """The other half of the promise: acking is what stops a message arriving for ever.

    Without this, a gateway could pass the redelivery test by redelivering everything always, and
    the actor would re-read its whole history on every restart.
    """
    first_message = await harness.deliver(
        chat_id=CHAT_ID, sender=ALICE, text="what's the price of NVDA?", reply_to=None
    )

    second_message = await harness.deliver(
        chat_id=CHAT_ID, sender=ALICE, text="and AMD?", reply_to=None
    )

    stream = harness.gateway.incoming()

    await anext(stream)

    await anext(stream)

    await close_incoming(stream)

    await harness.gateway.ack(first_message.message_id)

    await harness.restart()

    again = harness.gateway.incoming()

    came_back = await next_within(again)

    await close_incoming(again)

    assert came_back is not None, "the unacked message was not redelivered"

    assert came_back.message_id == second_message.message_id, (
        "the acked message was redelivered, so acking does not stop redelivery"
    )
