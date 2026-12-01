"""Tests for the player: the gaps it waits, the order it injects in, and the quotes it resolves.

The player is the only part of the demo that touches time, so the gaps are read from a clock that
records them rather than measured against the wall: a test that slept real milliseconds would be
slower and occasionally wrong about the one thing it is checking.
"""

import pytest

from chatagent.demo.player import play_scenario
from chatagent.demo.scenario import DemoScenario, ScenarioMessage
from chatagent.domain.ids import ChatId, MessageId, UserId, make_chat_id, make_message_id
from tests.builders import (
    make_demo_scenario,
    make_scenario_expectation,
    make_scenario_message,
)
from tests.unit.demo.clock_stub import RecordingClock

A_CHAT = "demo-fast-beats-slow-1"


class RecordingSender:
    """Takes every line the player injects and hands back a platform id of its own."""

    def __init__(self) -> None:
        """Start with nothing injected."""
        self.taken: list[tuple[ChatId, UserId, str, MessageId | None]] = []

    def __call__(
        self, chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None
    ) -> MessageId:
        """Record one line and name it.

        Args:
            chat_id: The chat it went to.
            sender: Who said it.
            text: What they said.
            reply_to: What they quoted.

        Returns:
            The id this stub gave the message.
        """
        self.taken.append((chat_id, sender, text, reply_to))

        position = len(self.taken)

        given = make_message_id(f"w{position}")

        return given


def a_message(
    at_ms: int, sender: str, text: str, label: str | None = None, reply_to: str | None = None
) -> ScenarioMessage:
    """Return one line of a scenario.

    Args:
        at_ms: When it is said.
        sender: Who says it.
        text: What they say.
        label: The name a later line quotes it by.
        reply_to: The label this line quotes.

    Returns:
        The message.
    """
    message = make_scenario_message(
        at_ms=at_ms,
        sender=sender,
        text=text,
        label=label,
        reply_to=reply_to,
        clarify_with=None,
        decide_as=None,
    )

    return message


def a_scenario(messages: tuple[ScenarioMessage, ...]) -> DemoScenario:
    """Return a scenario carrying these lines.

    Args:
        messages: The lines.

    Returns:
        The scenario.
    """
    expectation = make_scenario_expectation(posts=1, events=(), absent_events=())

    scenario = make_demo_scenario(
        name="fast-beats-slow",
        label="Fast beats slow",
        description="Written by a test.",
        point_at="Nothing.",
        users=("alice", "bob"),
        messages=messages,
        workers=(),
        pinned_speed=None,
        expect=expectation,
    )

    return scenario


async def test_every_line_is_injected_in_order() -> None:
    """The lines reach the platform in file order, each from its own sender."""
    first = a_message(0, "bob", "deep dive on chip tariffs")

    second = a_message(900, "alice", "NVDA price?")

    sender = RecordingSender()

    clock = RecordingClock()

    injected = await play_scenario(a_scenario((first, second)), make_chat_id(A_CHAT), sender, clock)

    said: list[str] = []

    senders: list[str] = []

    for one_line in sender.taken:
        senders.append(str(one_line[1]))

        said.append(one_line[2])

    assert said == ["deep dive on chip tariffs", "NVDA price?"]

    assert senders == ["bob", "alice"]

    assert injected == (make_message_id("w1"), make_message_id("w2"))


async def test_the_gaps_between_lines_are_waited_on_the_clock() -> None:
    """A line at 900 ms waits 0.9 s after one at 0, and the next at 1500 waits 0.6 s more."""
    first = a_message(0, "bob", "deep dive on chip tariffs")

    second = a_message(900, "alice", "NVDA price?")

    third = a_message(1500, "alice", "and how does that compare to AMD?")

    sender = RecordingSender()

    clock = RecordingClock()

    await play_scenario(a_scenario((first, second, third)), make_chat_id(A_CHAT), sender, clock)

    assert clock.slept == [0.9, 0.6]


async def test_two_lines_at_the_same_instant_wait_for_nothing() -> None:
    """A burst written at one instant is injected with no wait at all between its lines."""
    first = a_message(0, "alice", "hey")

    second = a_message(0, "alice", "what's up with NVDA")

    sender = RecordingSender()

    clock = RecordingClock()

    await play_scenario(a_scenario((first, second)), make_chat_id(A_CHAT), sender, clock)

    assert clock.slept == []

    assert len(sender.taken) == 2


async def test_a_reply_quotes_the_message_the_label_stood_for() -> None:
    """A file quotes a label; the player quotes the platform id that label turned into."""
    first = a_message(0, "bob", "deep dive on chip tariffs", label="tariffs")

    second = a_message(900, "alice", "NVDA price?")

    third = a_message(1800, "bob", "actually only the last 5 years", reply_to="tariffs")

    sender = RecordingSender()

    clock = RecordingClock()

    await play_scenario(a_scenario((first, second, third)), make_chat_id(A_CHAT), sender, clock)

    quoted = sender.taken[2][3]

    assert quoted == make_message_id("w1")

    assert sender.taken[0][3] is None


async def test_the_chat_every_line_goes_to_is_the_one_asked_for() -> None:
    """A run plays in the fresh chat it was given, and nothing reaches another."""
    first = a_message(0, "alice", "NVDA price?")

    sender = RecordingSender()

    clock = RecordingClock()

    await play_scenario(a_scenario((first,)), make_chat_id(A_CHAT), sender, clock)

    assert str(sender.taken[0][0]) == A_CHAT


async def test_a_quote_of_a_label_that_was_never_injected_is_refused() -> None:
    """Validation already refuses this, so the player is built through `model_construct` to
    reach the branch: the rule evaded is `check_the_messages_hang_together`, which would have
    rejected a `reply_to` naming no earlier label. The branch exists so a quote is never
    silently dropped, which would turn an amendment into a new question mid-demo.
    """
    dangling = a_message(0, "bob", "actually only the last 5 years", reply_to="nothing")

    expectation = make_scenario_expectation(posts=0, events=(), absent_events=())

    broken = DemoScenario.model_construct(
        name="edit-steer",
        label="Edit mid-run (steer)",
        description="Written by a test.",
        point_at="Nothing.",
        users=("bob",),
        messages=(dangling,),
        workers=(),
        pinned_speed=None,
        expect=expectation,
    )

    sender = RecordingSender()

    clock = RecordingClock()

    with pytest.raises(ValueError, match="not a label this scenario injected"):
        await play_scenario(broken, make_chat_id(A_CHAT), sender, clock)

    assert sender.taken == []
