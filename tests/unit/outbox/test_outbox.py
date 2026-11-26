"""Delivery: one post at a time, oldest first, paced on the injected clock.

Two clocks appear here and the difference matters. ``RecordingClock`` wraps a ``FakeClock``, writes
down every ``sleep`` it is asked for and spends it by advancing the clock it wraps, so a test can
assert on the exact gaps rather than on wall time, which is what the part brief asks for.
``FakeClock`` itself records no sleeps and this track may not add that to it, so the recorder lives
here.

A recorder that advances instantly would, on its own, pass even if ``deliver`` never suspended at
all, so one test drives a bare ``FakeClock`` from outside and checks that the second post really is
waiting on the clock. The other half of that guarantee is the conventions scanner, which bans
``asyncio.sleep`` everywhere under ``src/`` outside ``adapters/``.

Nothing here appends anything. ``deliver`` returns the confirmations and the actor appends them, so
a test that wants the state after a partial delivery applies them itself, exactly as the actor
would.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime

import pytest

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import BOT_SENDER, MemoryGateway, TranscriptEntry
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.domain.chat_state import ChatState, empty
from chatagent.domain.events import PostConfirmed, PostIntended
from chatagent.domain.fields import evolve
from chatagent.domain.ids import (
    MessageId,
    PostKey,
    make_chat_id,
    make_message_id,
    make_post_key,
    make_request_id,
    make_user_id,
)
from chatagent.domain.messages import OutgoingPost, Reaction
from chatagent.domain.policy import OutboxConfig
from chatagent.outbox.outbox import (
    MILLISECONDS_PER_SECOND,
    DeliveryOutcome,
    PermanentFailure,
    RetryAfter,
    deliver,
)
from chatagent.ports.clock import TimerHandle
from chatagent.ports.gateway import RejectedSendError, TransientSendError
from tests.builders import (
    make_outbox_config,
    make_outgoing_post,
    make_post_failed,
    make_post_intended,
    make_reaction,
)

CHAT_ID = make_chat_id("chat-demo")

ALICE = make_user_id("alice")

BASE_TIME = datetime(2026, 3, 1, 9, 15, tzinfo=UTC)

REQUEST_ID = make_request_id("req_000001")

FIRST_REVISION_NUMBER = 1

FIRST_CHUNK = 0

ONE_CHUNK = 1

EYES_EMOJI = "\N{EYES}"

DEFAULT_GAP_SECONDS = 0.3

GATE_CONFIG = make_outbox_config(
    order_per_requester=False,
    ack_wait_s=3.0,
    status_after_s=3.0,
    min_post_gap_ms=300,
    ack_emoji="\N{EYES}",
    cancel_ack_emoji="\N{OK HAND SIGN}",
    max_post_chars=4000,
)
"""The config these tests pace against, with every field named rather than defaulted.

``DEFAULT_GAP_SECONDS`` above is pinned as a literal on purpose — a test that compares a constant
to itself catches nothing — but pinning the expectation while leaving the *config* implicit made
the pairing invisible. Measured: moving ``min_post_gap_ms``'s default from 300 to 500 left this
module's clock advance short, so a delivery never returned and the run died at the pytest timeout
with a stack dump naming neither the default that moved nor the file holding it. Naming the six
fields here turns that into an ordinary failing assertion, and matches what the property module
beside this one already does.
"""

SLOW_GAP_MS = 750

FAST_GAP_MS = 50

NO_GAP_MS = 0

PLATFORM_RETRY_SECONDS = 2.5

REJECTION_REASON = "the platform refused that text"

ONE_FAILURE = 1

ID_SEED = 7


class RecordingClock:
    """A clock that writes down every sleep it is asked for and spends it on the clock it wraps."""

    def __init__(self, inner: FakeClock) -> None:
        """Wrap one fake clock and start with nothing recorded."""
        self.inner = inner

        self.recorded_sleeps: list[float] = []

    def now(self) -> datetime:
        """Return the wrapped clock's current virtual time."""
        reading = self.inner.now()

        return reading

    async def sleep(self, seconds: float) -> None:
        """Record the sleep and move the wrapped clock forward by exactly that much."""
        self.recorded_sleeps.append(seconds)

        await self.inner.advance(seconds)

    def call_at(self, when: datetime, callback: Callable[[], None]) -> TimerHandle:
        """Schedule a callback on the wrapped clock."""
        handle = self.inner.call_at(when, callback)

        return handle

    async def wait_for[T](self, awaitable: Awaitable[T], seconds: float) -> T:
        """Wait on the wrapped clock, so the port is satisfied in full."""
        result = await self.inner.wait_for(awaitable, seconds)

        return result


def status_post(*, number: int, text: str, reply_to: MessageId | None) -> PostIntended:
    """Return one intended message post, numbered so its key and event id are distinct."""
    post_key = make_post_key(f"{REQUEST_ID}:{number}:status")

    payload = make_outgoing_post(
        post_key=post_key,
        chat_id=CHAT_ID,
        text=text,
        reply_to=reply_to,
    )

    event = make_post_intended(
        event_id=f"evt_post_{number:02d}",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=None,
        post_key=post_key,
        request_id=REQUEST_ID,
        revision=number,
        part="status",
        payload=payload,
        chunk_index=FIRST_CHUNK,
        chunk_count=ONE_CHUNK,
    )

    return event


def ack_post(*, number: int, message_id: MessageId) -> PostIntended:
    """Return one intended reaction, keyed like any other post."""
    post_key = make_post_key(f"{REQUEST_ID}:{number}:ack")

    payload = make_reaction(
        post_key=post_key,
        chat_id=CHAT_ID,
        message_id=message_id,
        emoji=EYES_EMOJI,
    )

    event = make_post_intended(
        event_id=f"evt_ack_{number:02d}",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=None,
        post_key=post_key,
        request_id=REQUEST_ID,
        revision=FIRST_REVISION_NUMBER,
        part="ack",
        payload=payload,
        chunk_index=FIRST_CHUNK,
        chunk_count=ONE_CHUNK,
    )

    return event


def pending_state(posts: Sequence[PostIntended]) -> ChatState:
    """Return a chat whose pending posts are exactly these, in the order they were appended.

    ``pending_posts`` is built by copying the previous mapping and adding one key, so insertion
    order is append order and that is what ``pending_in_order`` reads. Inserting them here in the
    order given is the same thing a fold would have left behind.
    """
    base_state = empty(CHAT_ID)

    pending: dict[str, PostIntended] = {}

    post_requests: dict[str, str | None] = {}

    for one_post in posts:
        pending[one_post.post_key] = one_post

        post_requests[one_post.post_key] = one_post.request_id

    built_state = evolve(base_state, pending_posts=pending, post_requests=post_requests)

    return built_state


def apply_confirmations(state: ChatState, confirmations: Sequence[PostConfirmed]) -> ChatState:
    """Append the confirmations the way the actor would, so a resumed delivery sees them."""
    rolling_state = state

    for one_confirmation in confirmations:
        rolling_state = rolling_state.apply(one_confirmation)

    return rolling_state


def posted_texts(gateway: MemoryGateway) -> list[str]:
    """Return the text of every post and reaction the gateway recorded, in transcript order."""
    texts: list[str] = []

    for one_entry in gateway.transcript():
        if one_entry.sender != BOT_SENDER:
            continue

        texts.append(one_entry.text)

    return texts


def bot_entry_count(gateway: MemoryGateway) -> int:
    """Return how many of the gateway's transcript entries the bot put there."""
    counted = len(posted_texts(gateway))

    return counted


def the_entry_under(gateway: MemoryGateway, post_key: PostKey) -> TranscriptEntry:
    """Return the single transcript entry the gateway recorded under one post key.

    Finding exactly one is part of what the caller is asking: a key the gateway recorded twice is
    the duplicate post these tests exist to rule out, and it fails here rather than later.
    """
    matching: list[TranscriptEntry] = []

    for one_entry in gateway.transcript():
        if one_entry.post_key != post_key:
            continue

        matching.append(one_entry)

    assert len(matching) == 1, f"expected one entry under {post_key}, found {len(matching)}"

    found_entry = matching[0]

    return found_entry


async def test_an_empty_outbox_delivers_nothing() -> None:
    """Nothing pending is no sends, no confirmations and no waiting."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    chat_state = pending_state([])

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert outcome == DeliveryOutcome(confirmations=(), halted_by=None)

    assert recorder.recorded_sleeps == []

    assert gateway.transcript() == ()


async def test_pending_posts_are_delivered_oldest_first() -> None:
    """The outbox sends in the order it decided to post, which is append order."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert posted_texts(gateway) == ["first", "second", "third"]

    confirmed_keys: list[str] = []

    for one_confirmation in outcome.confirmations:
        confirmed_keys.append(one_confirmation.post_key)

    assert confirmed_keys == [posts[0].post_key, posts[1].post_key, posts[2].post_key]

    assert outcome.halted_by is None


async def test_the_gap_is_slept_once_between_each_pair_of_sends() -> None:
    """Three posts are two gaps: the pacing is between sends, so the first one is not delayed."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert recorder.recorded_sleeps == [DEFAULT_GAP_SECONDS, DEFAULT_GAP_SECONDS]


async def test_one_post_is_not_paced_at_all() -> None:
    """A single answer has nothing to be paced against, so it goes out at once."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    chat_state = pending_state([status_post(number=1, text="only", reply_to=None)])

    await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert recorder.recorded_sleeps == []

    assert clock.now() == BASE_TIME


@pytest.mark.parametrize(("gap_ms", "expected_seconds"), [(SLOW_GAP_MS, 0.75), (NO_GAP_MS, 0.0)])
async def test_the_gap_comes_from_the_config_rather_than_a_constant(
    gap_ms: int, expected_seconds: float
) -> None:
    """``min_post_gap_ms`` is the knob, and zero is a value it is allowed to take."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
    ]

    chat_state = pending_state(posts)

    config = OutboxConfig(min_post_gap_ms=gap_ms)

    await deliver(chat_state, gateway, recorder, ids, config)

    assert recorder.recorded_sleeps == [expected_seconds]

    assert bot_entry_count(gateway) == 2


async def test_the_gap_is_spent_on_the_injected_clock_and_shows_in_the_transcript() -> None:
    """The gap is virtual time, so the two posts are stamped exactly one gap apart."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
    ]

    chat_state = pending_state(posts)

    config = OutboxConfig(min_post_gap_ms=FAST_GAP_MS)

    await deliver(chat_state, gateway, recorder, ids, config)

    entries = gateway.transcript()

    gap_between_posts = entries[1].at - entries[0].at

    expected_gap_seconds = FAST_GAP_MS / MILLISECONDS_PER_SECOND

    assert gap_between_posts.total_seconds() == expected_gap_seconds


async def test_a_delivery_really_waits_on_the_injected_clock() -> None:
    """A recorder that advances instantly cannot tell a real wait from no wait, so this does.

    Driving a bare ``FakeClock`` from outside, the second post must not be in the transcript until
    the test has moved time past the gap.
    """
    clock = FakeClock(BASE_TIME)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
    ]

    chat_state = pending_state(posts)

    delivery = asyncio.ensure_future(deliver(chat_state, gateway, clock, ids, GATE_CONFIG))

    await clock.run_until_idle()

    assert posted_texts(gateway) == ["first"]

    assert not delivery.done()

    await clock.advance(DEFAULT_GAP_SECONDS)

    outcome = await delivery

    assert posted_texts(gateway) == ["first", "second"]

    assert len(outcome.confirmations) == 2


async def test_a_reaction_is_confirmed_with_the_message_it_reacted_to() -> None:
    """``react`` returns no id, so the only id a reaction can be confirmed with is its target's."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    injected = gateway.inject(CHAT_ID, ALICE, "how did RBLX do?")

    chat_state = pending_state([ack_post(number=1, message_id=injected.message_id)])

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert len(outcome.confirmations) == 1

    confirmation = outcome.confirmations[0]

    assert confirmation.platform_message_id == injected.message_id

    assert posted_texts(gateway) == [EYES_EMOJI]


async def test_a_confirmation_names_the_intent_that_caused_it() -> None:
    """A confirmation is caused by the intent it closes, which is what makes the log explainable."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    one_post = status_post(number=1, text="only", reply_to=None)

    chat_state = pending_state([one_post])

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    confirmation = outcome.confirmations[0]

    assert confirmation.causation_id == one_post.event_id

    assert confirmation.chat_id == CHAT_ID

    assert confirmation.at == clock.now()


async def test_a_transient_failure_stops_and_returns_the_platform_s_own_retry_hint() -> None:
    """A transient refusal means try again later, and the platform's guidance is passed through."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    gateway.fail_next(ONE_FAILURE, TransientSendError(PLATFORM_RETRY_SECONDS))

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert outcome.confirmations == ()

    assert outcome.halted_by == RetryAfter(seconds=PLATFORM_RETRY_SECONDS)

    assert posted_texts(gateway) == []


async def test_a_transient_failure_with_no_guidance_falls_back_to_one_second() -> None:
    """A platform that says only "not now" still has to leave the caller a number to wait."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    chat_state = pending_state([status_post(number=1, text="first", reply_to=None)])

    gateway.fail_next(ONE_FAILURE, TransientSendError())

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert outcome.halted_by == RetryAfter(seconds=1.0)


async def test_a_transient_failure_stops_after_the_posts_that_did_get_through() -> None:
    """The confirmations earned before the failure come back, because the posts really happened."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    first_payload = posts[0].payload

    assert isinstance(first_payload, OutgoingPost)

    await gateway.post(first_payload)

    gateway.fail_next(ONE_FAILURE, TransientSendError(PLATFORM_RETRY_SECONDS))

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert len(outcome.confirmations) == 1

    assert outcome.confirmations[0].post_key == posts[0].post_key

    assert outcome.halted_by == RetryAfter(seconds=PLATFORM_RETRY_SECONDS)

    assert posted_texts(gateway) == ["first"]


async def test_a_transient_failure_resumes_on_a_later_call_with_no_duplicates() -> None:
    """The point of the pending list: a second call finishes the job and posts nothing twice."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    gateway.fail_next(ONE_FAILURE, TransientSendError(PLATFORM_RETRY_SECONDS))

    first_outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert first_outcome.confirmations == ()

    assert first_outcome.halted_by == RetryAfter(seconds=PLATFORM_RETRY_SECONDS)

    state_after_first = apply_confirmations(chat_state, first_outcome.confirmations)

    second_outcome = await deliver(state_after_first, gateway, recorder, ids, GATE_CONFIG)

    assert second_outcome.halted_by is None

    assert len(second_outcome.confirmations) == 3

    assert posted_texts(gateway) == ["first", "second", "third"]

    state_after_second = apply_confirmations(state_after_first, second_outcome.confirmations)

    assert state_after_second.pending_posts == {}

    assert len(state_after_second.confirmed_posts) == 3


async def test_a_delivery_that_got_part_way_resumes_from_where_it_stopped() -> None:
    """A failure in the middle leaves the earlier posts confirmed and the rest still pending."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    first_payload = posts[0].payload

    assert isinstance(first_payload, OutgoingPost)

    await gateway.post(first_payload)

    gateway.fail_next(ONE_FAILURE, TransientSendError(PLATFORM_RETRY_SECONDS))

    first_outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    state_after_first = apply_confirmations(chat_state, first_outcome.confirmations)

    assert len(state_after_first.pending_posts) == 2

    second_outcome = await deliver(state_after_first, gateway, recorder, ids, GATE_CONFIG)

    assert second_outcome.halted_by is None

    resumed_keys: list[str] = []

    for one_confirmation in second_outcome.confirmations:
        resumed_keys.append(one_confirmation.post_key)

    assert resumed_keys == [posts[1].post_key, posts[2].post_key]

    assert posted_texts(gateway) == ["first", "second", "third"]


async def test_a_permanent_rejection_stops_and_names_the_key_and_the_reason() -> None:
    """A rejection means never, so the outbox stops rather than spending the rest of the batch."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
    ]

    chat_state = pending_state(posts)

    gateway.fail_next(ONE_FAILURE, RejectedSendError(REJECTION_REASON))

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert outcome.confirmations == ()

    expected_failure = PermanentFailure(post_key=posts[0].post_key, reason=REJECTION_REASON)

    assert outcome.halted_by == expected_failure

    assert posted_texts(gateway) == []


async def test_a_post_quoting_a_message_the_platform_does_not_know_is_a_permanent_failure() -> None:
    """The gateway's own refusal of an unknown ``reply_to`` arrives as a permanent failure."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    unknown_message = make_message_id("msg_999999")

    one_post = status_post(number=1, text="first", reply_to=unknown_message)

    chat_state = pending_state([one_post])

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert outcome.confirmations == ()

    assert isinstance(outcome.halted_by, PermanentFailure)

    assert outcome.halted_by.post_key == one_post.post_key

    assert unknown_message in outcome.halted_by.reason


async def test_a_key_a_reaction_has_taken_is_a_permanent_failure_for_a_post() -> None:
    """One namespace of keys, so a key already spent on the other kind can never come free."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    injected = gateway.inject(CHAT_ID, ALICE, "how did RBLX do?")

    reaction_post = ack_post(number=1, message_id=injected.message_id)

    reaction_payload = reaction_post.payload

    assert isinstance(reaction_payload, Reaction)

    await gateway.react(reaction_payload)

    clashing_payload = make_outgoing_post(
        post_key=reaction_post.post_key,
        chat_id=CHAT_ID,
        text="a post wearing the ack's key",
        reply_to=None,
    )

    clashing_post = make_post_intended(
        event_id="evt_clash_01",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=None,
        post_key=reaction_post.post_key,
        request_id=REQUEST_ID,
        revision=FIRST_REVISION_NUMBER,
        part="status",
        payload=clashing_payload,
        chunk_index=FIRST_CHUNK,
        chunk_count=ONE_CHUNK,
    )

    chat_state = pending_state([clashing_post])

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert isinstance(outcome.halted_by, PermanentFailure)

    assert outcome.halted_by.post_key == reaction_post.post_key

    assert posted_texts(gateway) == [EYES_EMOJI]


async def test_delivering_the_same_pending_list_twice_posts_nothing_twice() -> None:
    """The gateway is idempotent on the key, which is what makes a lost confirmation harmless."""
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    injected = gateway.inject(CHAT_ID, ALICE, "how did RBLX do?")

    posts = [
        ack_post(number=1, message_id=injected.message_id),
        status_post(number=2, text="second", reply_to=injected.message_id),
    ]

    chat_state = pending_state(posts)

    first_outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    second_outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert posted_texts(gateway) == [EYES_EMOJI, "second"]

    assert len(second_outcome.confirmations) == 2

    first_ids: list[MessageId] = []

    second_ids: list[MessageId] = []

    for one_confirmation in first_outcome.confirmations:
        first_ids.append(one_confirmation.platform_message_id)

    for one_confirmation in second_outcome.confirmations:
        second_ids.append(one_confirmation.platform_message_id)

    assert second_ids == first_ids


async def test_cancelling_a_delivery_part_way_through_posts_nothing_twice() -> None:
    """Cancellation loses the confirmations it had earned, and that is safe rather than lossy.

    The confirmations were only ever return values, so a cancelled delivery leaves every key it
    sent still pending. The next delivery re-sends those keys, the gateway answers each from its
    record, and the transcript gains nothing. What the cancellation costs is one redundant call per
    already-sent key, not a duplicate post.
    """
    clock = FakeClock(BASE_TIME)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    delivery = asyncio.ensure_future(deliver(chat_state, gateway, clock, ids, GATE_CONFIG))

    await clock.run_until_idle()

    assert posted_texts(gateway) == ["first"]

    delivery.cancel()

    with pytest.raises(asyncio.CancelledError):
        await delivery

    recorder = RecordingClock(clock)

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert posted_texts(gateway) == ["first", "second", "third"]

    assert len(outcome.confirmations) == 3

    assert outcome.halted_by is None


async def test_delivery_moves_past_a_refused_key_once_the_actor_has_written_it_off() -> None:
    """``PostFailed`` is what unwedges the queue, and both halves are measured here.

    Delivery stops at a permanent rejection and leaves the key pending, so until something takes
    that key out of ``pending_posts`` every later post is stuck behind a send that will be
    refused again. The first resumed delivery below is that state: it re-sends the refused key,
    halts on it a second time and never reaches the third post. Folding ``PostFailed`` the way
    the actor would is what lets the next delivery send the third post and finish.
    """
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    refused_key = posts[1].post_key

    first_payload = posts[0].payload

    assert isinstance(first_payload, OutgoingPost)

    await gateway.post(first_payload)

    gateway.fail_next(ONE_FAILURE, RejectedSendError(REJECTION_REASON))

    first_outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert first_outcome.halted_by == PermanentFailure(
        post_key=refused_key, reason=REJECTION_REASON
    )

    after_first = apply_confirmations(chat_state, first_outcome.confirmations)

    assert refused_key in after_first.pending_posts

    gateway.fail_next(ONE_FAILURE, RejectedSendError(REJECTION_REASON))

    second_outcome = await deliver(after_first, gateway, recorder, ids, GATE_CONFIG)

    assert second_outcome.confirmations == ()

    assert second_outcome.halted_by == PermanentFailure(
        post_key=refused_key, reason=REJECTION_REASON
    )

    assert posted_texts(gateway) == ["first"]

    written_off = make_post_failed(
        event_id="evt_failed_01",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=posts[1].event_id,
        post_key=refused_key,
        reason=REJECTION_REASON,
    )

    after_failure = after_first.apply(written_off)

    assert refused_key not in after_failure.pending_posts

    third_outcome = await deliver(after_failure, gateway, recorder, ids, GATE_CONFIG)

    assert third_outcome.halted_by is None

    assert len(third_outcome.confirmations) == 1

    assert third_outcome.confirmations[0].post_key == posts[2].post_key

    assert posted_texts(gateway) == ["first", "third"]


async def test_a_permanent_rejection_mid_batch_names_that_post_and_keeps_the_earlier_ones() -> None:
    """A rejection of the second post must name the second key and still return the first's.

    The three rejection tests above all refuse the *first* send, where "the post that failed" and
    "the first pending post" are the same key and an empty confirmation tuple is the right answer
    either way. Nothing pinned the pair apart, so a ``PermanentFailure`` built from
    ``pending_posts[0]`` instead of the refused post, or a halt that threw its earned
    confirmations away, both passed the whole suite. Either one costs a real post: the actor is
    told the wrong key is dead for good, and the one that is really dead is retried for ever.
    """
    clock = FakeClock(BASE_TIME)

    recorder = RecordingClock(clock)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    first_payload = posts[0].payload

    assert isinstance(first_payload, OutgoingPost)

    await gateway.post(first_payload)

    gateway.fail_next(ONE_FAILURE, RejectedSendError(REJECTION_REASON))

    outcome = await deliver(chat_state, gateway, recorder, ids, GATE_CONFIG)

    assert len(outcome.confirmations) == 1

    assert outcome.confirmations[0].post_key == posts[0].post_key

    expected_failure = PermanentFailure(post_key=posts[1].post_key, reason=REJECTION_REASON)

    assert outcome.halted_by == expected_failure

    assert posted_texts(gateway) == ["first"]


async def test_a_send_accepted_then_failed_mid_batch_resumes_with_no_duplicate() -> None:
    """A lost answer to the batch's *second* post must not put that post in the chat twice.

    Every other failure test here refuses a send the platform never took, where nothing landed and
    stopping costs nothing. This one has the platform take the second post and lose the answer, so
    its key is still pending and the resumed delivery sends it again. What keeps the chat clean is
    the gateway's own record, and what this pins is that delivery leans on it: one "second" in the
    transcript, and a confirmation carrying the id the lost send minted rather than a fresh one. The
    failure is armed while the delivery is parked in its pacing gap, so the post before it is a real
    send by ``deliver`` rather than a replay of one the test made first.
    """
    clock = FakeClock(BASE_TIME)

    gateway = MemoryGateway(clock)

    ids = SeededIdGen(ID_SEED)

    posts = [
        status_post(number=1, text="first", reply_to=None),
        status_post(number=2, text="second", reply_to=None),
        status_post(number=3, text="third", reply_to=None),
    ]

    chat_state = pending_state(posts)

    delivery = asyncio.ensure_future(deliver(chat_state, gateway, clock, ids, GATE_CONFIG))

    await clock.run_until_idle()

    assert posted_texts(gateway) == ["first"]

    gateway.fail_after_accept_next(ONE_FAILURE)

    await clock.advance(DEFAULT_GAP_SECONDS)

    first_outcome = await delivery

    assert isinstance(first_outcome.halted_by, RetryAfter)

    assert len(first_outcome.confirmations) == 1

    assert first_outcome.confirmations[0].post_key == posts[0].post_key

    assert posted_texts(gateway) == ["first", "second"]

    accepted_entry = the_entry_under(gateway, posts[1].post_key)

    state_after_first = apply_confirmations(chat_state, first_outcome.confirmations)

    assert len(state_after_first.pending_posts) == 2

    recorder = RecordingClock(clock)

    second_outcome = await deliver(state_after_first, gateway, recorder, ids, GATE_CONFIG)

    assert second_outcome.halted_by is None

    assert posted_texts(gateway) == ["first", "second", "third"]

    resumed_keys: list[str] = []

    for one_confirmation in second_outcome.confirmations:
        resumed_keys.append(one_confirmation.post_key)

    assert resumed_keys == [posts[1].post_key, posts[2].post_key]

    assert second_outcome.confirmations[0].platform_message_id == accepted_entry.message_id
