"""ClockDebouncer: the sliding window, the two hard caps, the two immediate closes, and shutdown.

Every timing test drives a ``FakeClock`` and advances it by an exact amount, so each one asserts a
property of the code rather than of the machine it ran on.
"""

from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.adapters.clock_fake import FakeClock
from chatagent.domain.ids import ChatId, MessageId, UserId, make_chat_id, make_user_id
from chatagent.domain.messages import ChatMessage
from chatagent.intake.debounce import ClockDebouncer, ClosedBurst
from chatagent.intake.rules import (
    DEFAULT_BURST_WINDOW_MS,
    DEFAULT_MAX_BURST_MESSAGES,
    DEFAULT_MAX_BURST_WINDOW_MS,
    DEFAULT_STOP_PHRASES,
    IntakeConfig,
    text_is_a_stop_phrase,
)
from tests.builders import make_chat_message

START = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)

CHAT_A: ChatId = make_chat_id("chat-a")

CHAT_B: ChatId = make_chat_id("chat-b")

ALICE: UserId = make_user_id("alice")

BOB: UserId = make_user_id("bob")

CAROL: UserId = make_user_id("carol")

SOMETHING_TO_REPLY_TO = "msg_000999"

WINDOW_SECONDS = DEFAULT_BURST_WINDOW_MS / 1000.0

HARD_CAP_SECONDS = DEFAULT_MAX_BURST_WINDOW_MS / 1000.0

A_HAIR = 0.001


class RecordingSink:
    """Keeps every burst one chat's actor would have been handed."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.bursts: list[ClosedBurst] = []

    def __call__(self, burst: ClosedBurst) -> None:
        """Record one closed burst.

        Args:
            burst: What the debouncer closed.
        """
        self.bursts.append(burst)

    def message_ids(self) -> list[tuple[MessageId, ...]]:
        """Return the message ids of each burst, in the order the bursts closed."""
        collected: list[tuple[MessageId, ...]] = []

        for one_burst in self.bursts:
            collected.append(one_burst.message_ids)

        return collected


class Timeline:
    """One debouncer under test, with a clock, a message counter and a sink per chat."""

    def __init__(self, config: IntakeConfig | None = None) -> None:
        """Build a debouncer on a fresh fake clock, attached to nothing yet.

        Args:
            config: The tunables to use, or None for the defaults.
        """
        chosen_config = IntakeConfig()

        if config is not None:
            chosen_config = config

        self.clock = FakeClock(START)

        self.debouncer = ClockDebouncer(self.clock, chosen_config)

        self.sinks: dict[ChatId, RecordingSink] = {}

        self.next_number = 1

        self.added_at: dict[MessageId, datetime] = {}

        self.sender_of: dict[MessageId, UserId] = {}

        self.chat_of: dict[MessageId, ChatId] = {}

    def attach(self, chat_id: ChatId) -> RecordingSink:
        """Attach a recording sink for one chat and return it.

        Args:
            chat_id: The chat to serve.

        Returns:
            The sink now receiving that chat's bursts.
        """
        sink = RecordingSink()

        self.sinks[chat_id] = sink

        self.debouncer.attach(chat_id, sink)

        return sink

    def build(
        self, chat_id: ChatId, sender: UserId, text: str, reply_to: str | None = None
    ) -> ChatMessage:
        """Return the next message in this timeline, without adding it.

        Args:
            chat_id: The chat it arrived in.
            sender: Who sent it.
            text: What they said.
            reply_to: The message they replied to, or None.

        Returns:
            The stamped message.
        """
        number = self.next_number

        self.next_number = number + 1

        message = make_chat_message(
            message_id=f"msg_{number:06d}",
            chat_id=chat_id,
            sender=sender,
            text=text,
            reply_to=reply_to,
            received_at=self.clock.now(),
            seq=number - 1,
        )

        return message

    def say(
        self, chat_id: ChatId, sender: UserId, text: str, reply_to: str | None = None
    ) -> ChatMessage:
        """Add one message to its sender's window and return it.

        Args:
            chat_id: The chat it arrived in.
            sender: Who sent it.
            text: What they said.
            reply_to: The message they replied to, or None.

        Returns:
            The message that was added.
        """
        message = self.build(chat_id, sender, text, reply_to)

        self.added_at[message.message_id] = self.clock.now()

        self.sender_of[message.message_id] = message.sender

        self.chat_of[message.message_id] = message.chat_id

        self.debouncer.add(message)

        return message


async def test_three_messages_in_four_hundred_milliseconds_close_as_one() -> None:
    """Three messages 200 ms apart close together, 600 ms after the last of them."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    first = timeline.say(CHAT_A, ALICE, "how did NVDA do")

    await timeline.clock.advance(0.2)

    second = timeline.say(CHAT_A, ALICE, "over the last year")

    await timeline.clock.advance(0.2)

    third = timeline.say(CHAT_A, ALICE, "versus AMD")

    await timeline.clock.advance(WINDOW_SECONDS - A_HAIR)

    assert sink.bursts == [], "nothing closes before the window has run out"

    await timeline.clock.advance(A_HAIR)

    assert sink.message_ids() == [(first.message_id, second.message_id, third.message_id)]

    assert sink.bursts[0].user_id == ALICE

    assert timeline.debouncer.open_window_count() == 0


async def test_the_window_slides_with_each_new_message() -> None:
    """A message 500 ms in pushes the close out to 500 ms plus the window, not to the window."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    first = timeline.say(CHAT_A, ALICE, "how did NVDA do")

    await timeline.clock.advance(0.5)

    second = timeline.say(CHAT_A, ALICE, "last year I mean")

    await timeline.clock.advance(0.5)

    assert sink.bursts == [], "the first message's own deadline has passed and closed nothing"

    await timeline.clock.advance(0.1)

    assert sink.message_ids() == [(first.message_id, second.message_id)]


async def test_the_window_is_timed_by_the_clock_and_not_by_the_platform_s_stamp() -> None:
    """Both deadlines are measured from the injected clock, not from ``received_at``.

    ``received_at`` is whatever the platform said, and a platform that stamps the sender's own
    clock can hand over a message that claims to be an hour old. Measured from that stamp, this
    window would be due before it opened and would close on the next advance, so a member's two
    lines would be two questions.
    """
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    an_hour_ago = START - timedelta(hours=1)

    backdated = make_chat_message(
        message_id="msg_000001",
        chat_id=CHAT_A,
        sender=ALICE,
        text="how did NVDA do",
        reply_to=None,
        received_at=an_hour_ago,
        seq=0,
    )

    timeline.debouncer.add(backdated)

    await timeline.clock.advance(WINDOW_SECONDS - A_HAIR)

    assert sink.bursts == [], "the window is not due until 600 ms after the message arrived"

    await timeline.clock.advance(A_HAIR)

    assert sink.message_ids() == [(backdated.message_id,)]


async def test_the_hard_cap_closes_a_window_a_fast_talker_keeps_extending() -> None:
    """A message every 500 ms would slide the window for ever; the cap closes it at 3 s."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    timeline.say(CHAT_A, ALICE, "one")

    for _one_of_five in range(5):
        await timeline.clock.advance(0.5)

        timeline.say(CHAT_A, ALICE, "more")

    assert sink.bursts == [], "at 2.5 s the sliding window has not run out and the cap has not hit"

    await timeline.clock.advance(0.5)

    assert len(sink.bursts) == 1, "the cap closed it at exactly three seconds from the first"

    closed_ids = sink.message_ids()[0]

    assert len(closed_ids) == 6

    first_id = closed_ids[0]

    last_id = closed_ids[-1]

    span = timeline.added_at[last_id] - timeline.added_at[first_id]

    assert span <= timedelta(milliseconds=DEFAULT_MAX_BURST_WINDOW_MS)


async def test_the_message_count_cap_closes_the_window_at_once() -> None:
    """The twentieth message closes its burst there and then, with no timer left to wait for."""
    config = IntakeConfig(max_burst_messages=3)

    timeline = Timeline(config)

    sink = timeline.attach(CHAT_A)

    timeline.say(CHAT_A, ALICE, "one")

    timeline.say(CHAT_A, ALICE, "two")

    assert sink.bursts == []

    timeline.say(CHAT_A, ALICE, "three")

    assert len(sink.bursts) == 1, "the message that reached the cap closed the burst"

    assert len(sink.message_ids()[0]) == 3

    assert timeline.clock.pending_count() == 0, "and left no timer behind"


def test_a_reply_closes_its_burst_immediately_and_is_in_it() -> None:
    """Spec section 6: a reply-to closes the window at once, with the reply inside the burst."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    first = timeline.say(CHAT_A, ALICE, "how did NVDA do")

    reply = timeline.say(CHAT_A, ALICE, "five years instead", reply_to=SOMETHING_TO_REPLY_TO)

    assert sink.message_ids() == [(first.message_id, reply.message_id)]

    assert timeline.clock.pending_count() == 0


def test_a_reply_that_is_the_only_message_closes_a_burst_of_one() -> None:
    """A reply with nothing before it still closes at once, as a burst of itself."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    reply = timeline.say(CHAT_A, ALICE, "five years instead", reply_to=SOMETHING_TO_REPLY_TO)

    assert sink.message_ids() == [(reply.message_id,)]


def test_every_configured_stop_phrase_closes_its_burst_immediately() -> None:
    """The phrases come from ``rules.py``, so a phrase added there closes a window here too."""
    for one_phrase in DEFAULT_STOP_PHRASES:
        timeline = Timeline()

        sink = timeline.attach(CHAT_A)

        said = timeline.say(CHAT_A, ALICE, one_phrase)

        assert sink.message_ids() == [(said.message_id,)], f"{one_phrase!r} did not close a window"


def test_a_stop_phrase_closes_its_burst_through_case_and_punctuation() -> None:
    """The comparison is against normalised text, so "Stop!!" is the same word as "stop"."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    first = timeline.say(CHAT_A, ALICE, "how did NVDA do")

    stopped = timeline.say(CHAT_A, ALICE, "  Stop!! ")

    assert sink.message_ids() == [(first.message_id, stopped.message_id)]


def test_a_stop_phrase_inside_a_longer_sentence_does_not_close_the_window() -> None:
    """ "stop loss on NVDA?" is a question, so the window keeps collecting."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    timeline.say(CHAT_A, ALICE, "stop loss on NVDA?")

    assert sink.bursts == []

    assert timeline.debouncer.open_window_count() == 1


async def test_two_users_in_one_chat_never_merge() -> None:
    """Interleaved typing is two questions, each carrying only its own sender's messages."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    alice_first = timeline.say(CHAT_A, ALICE, "how did NVDA do")

    await timeline.clock.advance(0.1)

    bob_first = timeline.say(CHAT_A, BOB, "what about AMD")

    await timeline.clock.advance(0.1)

    alice_second = timeline.say(CHAT_A, ALICE, "last year I mean")

    assert timeline.debouncer.open_window_count() == 2

    await timeline.clock.advance(HARD_CAP_SECONDS)

    assert sink.message_ids() == [
        (bob_first.message_id,),
        (alice_first.message_id, alice_second.message_id),
    ]


async def test_two_chats_never_merge() -> None:
    """One debouncer serves every chat, and each chat's burst goes only to its own sink."""
    timeline = Timeline()

    sink_a = timeline.attach(CHAT_A)

    sink_b = timeline.attach(CHAT_B)

    in_a = timeline.say(CHAT_A, ALICE, "how did NVDA do")

    in_b = timeline.say(CHAT_B, ALICE, "and AMD")

    assert timeline.debouncer.open_window_count() == 2

    await timeline.clock.advance(HARD_CAP_SECONDS)

    assert sink_a.message_ids() == [(in_a.message_id,)]

    assert sink_b.message_ids() == [(in_b.message_id,)]


async def test_a_sender_who_asks_twice_gets_two_bursts() -> None:
    """A window that has closed is gone, so the next message opens a new one."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    first = timeline.say(CHAT_A, ALICE, "how did NVDA do")

    await timeline.clock.advance(WINDOW_SECONDS)

    second = timeline.say(CHAT_A, ALICE, "what about AMD")

    await timeline.clock.advance(WINDOW_SECONDS)

    assert sink.message_ids() == [(first.message_id,), (second.message_id,)]


async def test_two_messages_at_the_same_instant_merge() -> None:
    """A zero gap is inside any window, so nothing depends on time having moved."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    first = timeline.say(CHAT_A, ALICE, "how did NVDA do")

    second = timeline.say(CHAT_A, ALICE, "last year")

    await timeline.clock.advance(WINDOW_SECONDS)

    assert sink.message_ids() == [(first.message_id, second.message_id)]


async def test_detaching_a_chat_drops_its_open_window_and_cancels_its_timer() -> None:
    """A closing actor's half-collected burst goes with it, and another chat's is left alone."""
    timeline = Timeline()

    sink_a = timeline.attach(CHAT_A)

    sink_b = timeline.attach(CHAT_B)

    timeline.say(CHAT_A, ALICE, "how did NVDA do")

    in_b = timeline.say(CHAT_B, BOB, "and AMD")

    assert timeline.clock.pending_count() == 2

    timeline.debouncer.detach(CHAT_A)

    assert timeline.debouncer.open_window_count() == 1

    assert timeline.clock.pending_count() == 1

    await timeline.clock.advance(HARD_CAP_SECONDS)

    assert sink_a.bursts == []

    assert sink_b.message_ids() == [(in_b.message_id,)]


async def test_detaching_a_chat_drops_every_one_of_its_senders() -> None:
    """Two members typing in a closing chat leave no window and no timer behind."""
    timeline = Timeline()

    timeline.attach(CHAT_A)

    timeline.say(CHAT_A, ALICE, "how did NVDA do")

    timeline.say(CHAT_A, BOB, "and AMD")

    timeline.say(CHAT_A, CAROL, "and QQQ")

    assert timeline.debouncer.open_window_count() == 3

    timeline.debouncer.detach(CHAT_A)

    assert timeline.debouncer.open_window_count() == 0

    assert timeline.clock.pending_count() == 0


def test_detaching_a_chat_that_was_never_attached_is_not_an_error() -> None:
    """An actor that closes before anyone spoke in its chat still detaches cleanly."""
    timeline = Timeline()

    timeline.debouncer.detach(CHAT_A)

    assert timeline.debouncer.open_window_count() == 0


async def test_a_burst_for_a_chat_with_no_sink_is_dropped() -> None:
    """A window whose chat detached while it was collecting closes into nothing."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    message = timeline.build(CHAT_A, ALICE, "how did NVDA do")

    timeline.debouncer.add(message)

    timeline.debouncer.detach(CHAT_A)

    message_two = timeline.build(CHAT_A, ALICE, "and AMD")

    timeline.debouncer.add(message_two)

    await timeline.clock.advance(WINDOW_SECONDS)

    assert sink.bursts == [], "the sink went away with the detach"

    assert timeline.debouncer.open_window_count() == 0, "and the window still closed and cleared"


async def test_aclose_drops_every_window_and_cancels_every_timer() -> None:
    """Nothing this debouncer scheduled outlives it."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    timeline.say(CHAT_A, ALICE, "how did NVDA do")

    timeline.say(CHAT_A, BOB, "and AMD")

    await timeline.debouncer.aclose()

    assert timeline.debouncer.open_window_count() == 0

    assert timeline.clock.pending_count() == 0

    await timeline.clock.advance(HARD_CAP_SECONDS)

    assert sink.bursts == []


async def test_a_window_still_opens_after_aclose_but_reaches_nobody() -> None:
    """``aclose`` forgets the sinks as well, so a late message cannot reach a closed actor."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    await timeline.debouncer.aclose()

    timeline.say(CHAT_A, ALICE, "how did NVDA do")

    await timeline.clock.advance(WINDOW_SECONDS)

    assert sink.bursts == []


PLAIN_KIND = "plain"

REPLY_KIND = "reply"

STOP_KIND = "stop"

PROPERTY_WINDOW_MS = 600

PROPERTY_HARD_CAP_MS = 1000

PROPERTY_MAX_BURST_MESSAGES = 3

PROPERTY_CONFIG = IntakeConfig(
    burst_window_ms=PROPERTY_WINDOW_MS,
    max_burst_window_ms=PROPERTY_HARD_CAP_MS,
    max_burst_messages=PROPERTY_MAX_BURST_MESSAGES,
)
"""The caps the generated timelines run under: both small enough to be reached by the traffic.

The defaults are not usable here. A timeline that fills a twenty-message burst inside three
seconds is one this generator effectively never draws, so a property run against the defaults
could not fail on either cap. Their values are pinned by
``test_the_defaults_are_the_ones_the_spec_names`` instead.
"""

GAPS_MS = (0, 0, 0, 0, 0, 0, 120, 480, 480, 550, 600, 601, 1300)
"""Gaps straddling every boundary, weighted toward the small ones that keep a window open.

Repeats are the weighting: drawn uniformly, most windows would close after one message, and a
burst of one cannot break a rule about bursts.
"""

SENDERS = (ALICE, ALICE, ALICE, BOB, CAROL)

CHATS = (CHAT_A, CHAT_A, CHAT_A, CHAT_B)

KINDS = (PLAIN_KIND, PLAIN_KIND, PLAIN_KIND, PLAIN_KIND, REPLY_KIND, STOP_KIND)

ARRIVALS = st.lists(
    st.tuples(
        st.sampled_from(GAPS_MS),
        st.sampled_from(SENDERS),
        st.sampled_from(CHATS),
        st.sampled_from(KINDS),
    ),
    min_size=1,
    max_size=20,
)
"""An interleaved timeline: each entry is a gap, a sender, a chat and what kind of message it is.

The sender and the chat are drawn per message rather than per run, so two members typing over each
other and two chats running at once are the common case. Both pools are weighted, because the
interesting traffic is a *run* from one sender rather than a perfect round of three: an unweighted
draw spends most of its messages opening windows that never collect a second one.
"""


def _text_for(kind: str) -> str:
    """Return the text one generated message says.

    Args:
        kind: Which of the three kinds of message this is.

    Returns:
        A stop phrase for a stop, and an ordinary question otherwise.
    """
    if kind == STOP_KIND:
        stop_phrase = "never mind"

        return stop_phrase

    ordinary_question = "how did NVDA do"

    return ordinary_question


def _reply_for(kind: str) -> str | None:
    """Return what one generated message replies to.

    Args:
        kind: Which of the three kinds of message this is.

    Returns:
        A message id for a reply, and None otherwise.
    """
    if kind == REPLY_KIND:
        return SOMETHING_TO_REPLY_TO

    nothing_replied_to = None

    return nothing_replied_to


async def _play(arrivals: list[tuple[int, UserId, ChatId, str]]) -> Timeline:
    """Add every generated message on the clock it names and flush whatever is still open.

    Args:
        arrivals: The generated timeline.

    Returns:
        The timeline, with every burst recorded in its chat's sink.
    """
    timeline = Timeline(PROPERTY_CONFIG)

    for one_chat_id in CHATS:
        timeline.attach(one_chat_id)

    for one_gap_ms, one_sender, one_chat_id, one_kind in arrivals:
        gap_seconds = one_gap_ms / 1000.0

        await timeline.clock.advance(gap_seconds)

        timeline.say(one_chat_id, one_sender, _text_for(one_kind), _reply_for(one_kind))

    flush_seconds = (PROPERTY_HARD_CAP_MS + PROPERTY_WINDOW_MS) / 1000.0

    await timeline.clock.advance(flush_seconds)

    return timeline


def _every_closed_burst(timeline: Timeline) -> list[tuple[ChatId, ClosedBurst]]:
    """Return every burst every chat closed, each paired with the chat it closed in.

    Args:
        timeline: The played timeline.

    Returns:
        One entry per closed burst.
    """
    collected: list[tuple[ChatId, ClosedBurst]] = []

    for one_chat_id in timeline.sinks:
        for one_burst in timeline.sinks[one_chat_id].bursts:
            collected.append((one_chat_id, one_burst))

    return collected


@given(ARRIVALS)
async def test_every_message_lands_in_exactly_one_burst(
    arrivals: list[tuple[int, UserId, ChatId, str]],
) -> None:
    """Lose one and a member is ignored; duplicate one and the bot answers the same thing twice."""
    timeline = await _play(arrivals)

    closed = _every_closed_burst(timeline)

    delivered_ids: list[MessageId] = []

    for _one_chat_id, one_burst in closed:
        for one_message_id in one_burst.message_ids:
            delivered_ids.append(one_message_id)

    added_ids: list[MessageId] = []

    for one_message_id in timeline.added_at:
        added_ids.append(one_message_id)

    assert sorted(delivered_ids) == sorted(added_ids)

    assert len(delivered_ids) == len(set(delivered_ids))

    assert timeline.debouncer.open_window_count() == 0


@given(ARRIVALS)
async def test_no_burst_spans_two_senders_or_two_chats(
    arrivals: list[tuple[int, UserId, ChatId, str]],
) -> None:
    """A burst is one member's run of messages in one chat, whatever else was going on."""
    timeline = await _play(arrivals)

    closed = _every_closed_burst(timeline)

    for one_chat_id, one_burst in closed:
        for one_message_id in one_burst.message_ids:
            assert timeline.sender_of[one_message_id] == one_burst.user_id

            assert timeline.chat_of[one_message_id] == one_chat_id


@given(ARRIVALS)
async def test_no_burst_exceeds_its_caps(
    arrivals: list[tuple[int, UserId, ChatId, str]],
) -> None:
    """Neither cap can be slid past: not the message count, not the window from the first."""
    timeline = await _play(arrivals)

    closed = _every_closed_burst(timeline)

    window = timedelta(milliseconds=PROPERTY_WINDOW_MS)

    hard_cap = timedelta(milliseconds=PROPERTY_HARD_CAP_MS)

    for _one_chat_id, one_burst in closed:
        message_ids = one_burst.message_ids

        assert len(message_ids) <= PROPERTY_MAX_BURST_MESSAGES

        first_at = timeline.added_at[message_ids[0]]

        last_at = timeline.added_at[message_ids[-1]]

        assert last_at - first_at <= hard_cap

        for one_index in range(1, len(message_ids)):
            previous_at = timeline.added_at[message_ids[one_index - 1]]

            this_at = timeline.added_at[message_ids[one_index]]

            assert this_at - previous_at <= window


@given(ARRIVALS)
async def test_every_burst_keeps_its_messages_in_arrival_order(
    arrivals: list[tuple[int, UserId, ChatId, str]],
) -> None:
    """Intake joins a burst into one question, so the order the lines arrived in is the meaning."""
    timeline = await _play(arrivals)

    closed = _every_closed_burst(timeline)

    for _one_chat_id, one_burst in closed:
        message_ids = one_burst.message_ids

        for one_index in range(1, len(message_ids)):
            previous_at = timeline.added_at[message_ids[one_index - 1]]

            this_at = timeline.added_at[message_ids[one_index]]

            assert previous_at <= this_at

            assert message_ids[one_index - 1] < message_ids[one_index]


def test_the_defaults_are_the_ones_the_spec_names() -> None:
    """Spec section 6's 600 ms, and the two caps the part brief adds to it."""
    assert DEFAULT_BURST_WINDOW_MS == 600

    assert DEFAULT_MAX_BURST_WINDOW_MS == 3000

    assert DEFAULT_MAX_BURST_MESSAGES == 20


def test_a_window_that_could_never_behave_is_refused() -> None:
    """The three burst bounds are the window's to enforce, because it is what reads them."""
    clock = FakeClock(START)

    negative_window = IntakeConfig(burst_window_ms=-1)

    with pytest.raises(ValueError, match="burst_window_ms must not be negative"):
        ClockDebouncer(clock, negative_window)

    short_cap = IntakeConfig(burst_window_ms=600, max_burst_window_ms=500)

    with pytest.raises(ValueError, match="must not be shorter than burst_window_ms"):
        ClockDebouncer(clock, short_cap)

    empty_burst = IntakeConfig(max_burst_messages=0)

    with pytest.raises(ValueError, match="max_burst_messages must be at least 1"):
        ClockDebouncer(clock, empty_burst)


def test_a_window_as_wide_as_its_cap_is_accepted() -> None:
    """The hard cap may equal the sliding window: that is one window that never extends."""
    clock = FakeClock(START)

    config = IntakeConfig(burst_window_ms=600, max_burst_window_ms=600, max_burst_messages=1)

    debouncer = ClockDebouncer(clock, config)

    assert debouncer.open_window_count() == 0


def test_the_stop_phrase_rule_is_the_one_the_intake_rules_use() -> None:
    """One rule, one implementation: the window closes on exactly what the rules call a stop."""
    timeline = Timeline()

    sink = timeline.attach(CHAT_A)

    config = IntakeConfig()

    said = timeline.say(CHAT_A, ALICE, " Cancel. ")

    assert text_is_a_stop_phrase(" Cancel. ", config) is True

    assert sink.message_ids() == [(said.message_id,)]

    assert text_is_a_stop_phrase("stop loss on NVDA?", config) is False
