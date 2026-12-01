"""Tests for the scenario file format: what it accepts, and what it refuses before anything plays.

A scenario is data a reviewer clicks on, so the cost of a bad file is a demo that does the wrong
thing in front of somebody. Every rule here is one that a typo would otherwise turn into a live
surprise: a sender nobody introduced, a quote of a line further down, a label used twice, times
that go backwards, and an expected event no event class answers to.
"""

import pytest
from pydantic import ValidationError

from chatagent.demo.scenario import DemoScenario, ScenarioMessage, event_type_names
from tests.builders import (
    make_demo_scenario,
    make_scenario_decision,
    make_scenario_expectation,
    make_scenario_message,
)

A_DESCRIPTION = "Two questions, and the quick one is answered first."

A_POINTER = "The lanes: the quick request opens and closes inside the deep one."


def a_message(
    at_ms: int, sender: str, text: str, label: str | None = None, reply_to: str | None = None
) -> ScenarioMessage:
    """Return one line, with the fields this module's tests do not vary left empty.

    Args:
        at_ms: When it is said.
        sender: Who says it.
        text: What they say.
        label: The name a later line can quote it by.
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


def a_scenario(
    messages: tuple[ScenarioMessage, ...], users: tuple[str, ...] = ("alice", "bob")
) -> DemoScenario:
    """Return a scenario carrying these messages and nothing else of interest.

    Args:
        messages: The lines.
        users: Who is in the chat.

    Returns:
        The scenario.
    """
    expectation = make_scenario_expectation(posts=1, events=("RequestCreated",), absent_events=())

    scenario = make_demo_scenario(
        name="fast-beats-slow",
        label="Fast beats slow",
        description=A_DESCRIPTION,
        point_at=A_POINTER,
        users=users,
        messages=messages,
        workers=(),
        pinned_speed=None,
        expect=expectation,
    )

    return scenario


def test_a_whole_scenario_validates() -> None:
    """A file with a quote, a label and two senders is accepted as written."""
    first = a_message(0, "bob", "deep dive on chip tariffs", label="tariffs")

    second = a_message(900, "alice", "NVDA price?")

    third = a_message(1800, "bob", "actually only the last 5 years", reply_to="tariffs")

    scenario = a_scenario((first, second, third))

    assert scenario.messages[2].reply_to == "tariffs"

    assert scenario.pinned_speed is None

    assert scenario.workers == ()


def test_a_sender_nobody_introduced_is_refused() -> None:
    """A line from somebody outside `users` fails validation rather than appearing live."""
    stranger = a_message(0, "dave", "NVDA price?")

    with pytest.raises(ValidationError, match="not one of this scenario's users"):
        a_scenario((stranger,))


def test_two_messages_may_not_share_a_label() -> None:
    """A repeated label is refused, because a quote of it would mean two different lines."""
    first = a_message(0, "bob", "NVDA price?", label="ask")

    second = a_message(900, "bob", "AMD price?", label="ask")

    with pytest.raises(ValidationError, match="share the label"):
        a_scenario((first, second))


def test_time_may_not_go_backwards() -> None:
    """Lines are played in file order, so a time behind the one above it is a mistake."""
    first = a_message(900, "bob", "NVDA price?")

    second = a_message(100, "alice", "AMD price?")

    with pytest.raises(ValidationError, match="time order"):
        a_scenario((first, second))


def test_a_reply_may_only_quote_a_line_above_it() -> None:
    """A quote of a label defined further down is refused: the player could not resolve it."""
    first = a_message(0, "bob", "NVDA price?", reply_to="later")

    second = a_message(900, "bob", "AMD price?", label="later")

    with pytest.raises(ValidationError, match="not above it"):
        a_scenario((first, second))


def test_an_expected_event_must_be_a_real_event_type() -> None:
    """A promise about `RequestFailed`, which no event class answers to, is refused."""
    with pytest.raises(ValidationError, match="not an event type"):
        make_scenario_expectation(posts=0, events=("RequestFailed",), absent_events=())


def test_a_forbidden_event_must_also_be_a_real_event_type() -> None:
    """The absent list is held to the same rule, so a typo cannot silently never fire."""
    with pytest.raises(ValidationError, match="not an event type"):
        make_scenario_expectation(posts=0, events=(), absent_events=("RequestNeverHappened",))


def test_an_unknown_key_is_refused() -> None:
    """`extra="forbid"` means a misspelled field fails the file rather than being ignored."""
    body = {
        "name": "fast-beats-slow",
        "label": "Fast beats slow",
        "description": A_DESCRIPTION,
        "point_at": A_POINTER,
        "users": ["alice"],
        "messages": [{"at_ms": 0, "sender": "alice", "text": "NVDA price?"}],
        "speed": 0.25,
        "expect": {"posts": 1},
    }

    with pytest.raises(ValidationError, match="speed"):
        DemoScenario.model_validate(body)


def test_the_event_names_come_from_the_event_classes() -> None:
    """The names a scenario may promise are read from the log's own types, not a second list."""
    names = event_type_names()

    assert "RequestCreated" in names

    assert "ClarificationAsked" in names

    assert "EventBase" not in names


def test_a_scripted_dependency_must_name_a_line_somebody_said() -> None:
    """A scenario cannot wait on words no line carries: nothing would ever unblock it."""
    asking = a_message(0, "bob", "how did NVDA do over the last 5 years?")

    waiting_on_nothing = make_scenario_message(
        at_ms=900,
        sender="alice",
        text="how does that compare to AMD?",
        label=None,
        reply_to=None,
        clarify_with=None,
        decide_as=make_scenario_decision(cost_class=None, depends_on_text="a line nobody said"),
    )

    with pytest.raises(ValidationError, match="which no earlier line says"):
        a_scenario((asking, waiting_on_nothing))


def test_a_scripted_dependency_may_not_name_a_line_below_it() -> None:
    """The line waited on has to have become a request already, so it must come first."""
    waiting_early = make_scenario_message(
        at_ms=0,
        sender="alice",
        text="how does that compare to AMD?",
        label=None,
        reply_to=None,
        clarify_with=None,
        decide_as=make_scenario_decision(
            cost_class=None, depends_on_text="how did NVDA do over the last 5 years?"
        ),
    )

    asking_later = a_message(900, "bob", "how did NVDA do over the last 5 years?")

    with pytest.raises(ValidationError, match="which no earlier line says"):
        a_scenario((waiting_early, asking_later))


def test_a_scripted_dependency_on_an_earlier_line_is_accepted() -> None:
    """The shape the one cross-member scenario needs, accepted as written."""
    asking = a_message(0, "bob", "how did NVDA do over the last 5 years?")

    waiting = make_scenario_message(
        at_ms=2000,
        sender="alice",
        text="how does that compare to AMD?",
        label=None,
        reply_to=None,
        clarify_with=None,
        decide_as=make_scenario_decision(
            cost_class="medium", depends_on_text="how did NVDA do over the last 5 years?"
        ),
    )

    scenario = a_scenario((asking, waiting))

    assert scenario.messages[1].decide_as is not None

    assert scenario.messages[1].decide_as.cost_class == "medium"
