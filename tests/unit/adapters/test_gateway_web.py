"""Tests for the web gateway's own edges, beyond the shared contract suite.

The contract suite covers everything two gateways must agree on. These cover what is this
gateway's alone: the feed a page polls, the unacked count, and the refusals the contract reaches
only through a post.
"""

import asyncio
from datetime import UTC, datetime

import pytest

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_web import WebGateway
from chatagent.domain.ids import make_chat_id, make_message_id, make_post_key, make_user_id
from chatagent.domain.messages import OutgoingPost
from chatagent.ports.gateway import RejectedSendError

AT = datetime(2026, 1, 2, 21, 0, tzinfo=UTC)

CHAT = make_chat_id("c1")

ALICE = make_user_id("alice")


def a_gateway() -> WebGateway:
    """Return a gateway that has seen nothing.

    Returns:
        The gateway.
    """
    made = WebGateway(FakeClock(AT))

    return made


def test_a_reply_to_a_message_this_gateway_never_saw_is_refused() -> None:
    """A page cannot invent a message to reply to.

    The contract reaches this through `post`; a typed line can carry a `reply_to` too, and the
    same rule has to hold on the way in.
    """
    gateway = a_gateway()

    with pytest.raises(RejectedSendError):
        gateway.inject(CHAT, ALICE, "about that one", make_message_id("never_seen"))


def test_a_reply_to_a_message_it_did_see_is_accepted() -> None:
    """The other half, so the check above is not passing for the wrong reason."""
    gateway = a_gateway()

    first = gateway.inject(CHAT, ALICE, "what is the price of NVDA?", None)

    second = gateway.inject(CHAT, ALICE, "and the year?", first.message_id)

    assert second.reply_to == first.message_id


def test_the_feed_grows_and_can_be_read_from_a_position() -> None:
    """What the page polls, which no other gateway offers."""
    gateway = a_gateway()

    gateway.inject(CHAT, ALICE, "one", None)

    gateway.inject(CHAT, ALICE, "two", None)

    everything = gateway.feed(CHAT)

    later = gateway.feed(CHAT, 1)

    assert len(everything) == 2

    assert len(later) == 1

    assert later[0].text == "two"


def test_an_unknown_chat_has_an_empty_feed() -> None:
    """A page polling a chat nobody has spoken in gets nothing, not an error."""
    gateway = a_gateway()

    assert gateway.feed(make_chat_id("quiet")) == ()


def test_a_message_is_unacked_until_it_is_acked() -> None:
    """The count a restart reads to decide what to hand back."""
    gateway = a_gateway()

    arrived = gateway.inject(CHAT, ALICE, "one", None)

    before = gateway.unacked_count()

    asyncio.run(gateway.ack(arrived.message_id))

    after = gateway.unacked_count()

    assert before == 1

    assert after == 0


def test_a_restart_hands_back_only_what_was_never_acked() -> None:
    """An acked message is finished with, and must not arrive twice."""
    gateway = a_gateway()

    first = gateway.inject(CHAT, ALICE, "one", None)

    gateway.inject(CHAT, ALICE, "two", None)

    asyncio.run(gateway.ack(first.message_id))

    queued = gateway.redeliver()

    assert queued == 1


@pytest.mark.asyncio
async def test_incoming_stops_when_the_gateway_closes() -> None:
    """A server shutting down has to be able to end the stream it is reading."""
    gateway = a_gateway()

    gateway.inject(CHAT, ALICE, "one", None)

    received: list[str] = []

    stream = gateway.incoming()

    async for one_message in stream:
        received.append(one_message.text)

        await gateway.aclose()

        break

    assert received == ["one"]


@pytest.mark.asyncio
async def test_a_restart_hands_back_no_posts_only_messages() -> None:
    """A restart re-delivers what members said, never what the bot already answered.

    Handing a post back would ask the actors to treat their own answer as an arriving message.
    """
    gateway = a_gateway()

    arrived = gateway.inject(CHAT, ALICE, "what is the price of NVDA?", None)

    posted = OutgoingPost(
        post_key=make_post_key("r-1:1:full"),
        chat_id=CHAT,
        text="NVDA is up 1.7%.",
        reply_to=arrived.message_id,
    )

    await gateway.post(posted)

    queued = gateway.redeliver()

    kinds: list[str] = []

    for one_entry in gateway.feed(CHAT):
        kinds.append(one_entry.kind)

    assert queued == 1, "only the member's message should come back"

    assert kinds == ["inbound", "post"]


@pytest.mark.asyncio
async def test_a_closed_gateway_yields_nothing_at_all() -> None:
    """The stream ends rather than waiting forever, which is how a server shuts down cleanly."""
    gateway = a_gateway()

    await gateway.aclose()

    received: list[str] = []

    async for one_message in gateway.incoming():
        received.append(one_message.text)

    assert received == []
