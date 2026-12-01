"""The scenario file format: one frozen model per part of a scripted demo chat.

A scenario is read from a JSON file and validated here before anything plays it, so a typo in a
file fails the test suite rather than the demo. The times are milliseconds from the start of the
run and are deliberately **not** scaled by the speed slider: the burst window is what decides
whether two lines are one request or two, and a scenario that slid with the slider would mean
something different at every speed. Worker seconds are virtual and are scaled.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chatagent.domain.events import EventBase, FailureReason
from chatagent.domain.requests import CostClass

__all__ = [
    "MAX_SCENARIO_SECONDS",
    "DemoScenario",
    "ScenarioDecision",
    "ScenarioExpectation",
    "ScenarioFailure",
    "ScenarioMessage",
    "ScenarioWorker",
    "event_type_names",
]

MAX_SCENARIO_SECONDS = 600.0

MIN_SCENARIO_SPEED = 0.001

MAX_SCENARIO_SPEED = 4.0

NAME_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"


def event_type_names() -> frozenset[str]:
    """Return the name of every event type the log can carry.

    A scenario names the events it expects to see, and a name no event class answers to would be
    a promise nothing could keep. The names are read from the classes themselves so a new event
    type needs no second list.

    Returns:
        Every event class name under `domain.events`.
    """
    found: set[str] = set()

    for one_class in EventBase.__subclasses__():
        found.add(one_class.__name__)

    names = frozenset(found)

    return names


class ScenarioFailure(BaseModel):
    """One attempt a scenario scripts to fail, and what the platform asked the caller to wait."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: FailureReason

    retry_after: float | None = Field(default=None, ge=0.0, le=MAX_SCENARIO_SECONDS)


class ScenarioDecision(BaseModel):
    """What a scenario overrides on the classifier's answer for one line.

    The oracle classifies fake mode, and two of the things it concludes are read off the words:
    a question is deep only when it says "deep dive" or "analysis", and a dependency is only ever
    on the sender's **own** earlier question. A demo that has to show one member waiting on
    another cannot be written in words the oracle would read that way, so the scenario says what
    it needs and the wrapper overlays it on everything else the oracle worked out.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    cost_class: CostClass | None = None

    depends_on_text: str | None = Field(default=None, min_length=1, max_length=400)


class ScenarioMessage(BaseModel):
    """One line somebody types, when they type it, and what it is a reply to.

    `label` is how a later message points at this one: the player does not know a platform
    message id until it has injected the message, so a file quotes a name it chose itself.
    `clarify_with` makes intake unsure about this line on purpose, and `decide_as` overrides what
    the classifier concluded about it. Both exist for the same reason: the oracle that classifies
    fake mode is never unsure, and it never makes one member's question wait on another's.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    at_ms: int = Field(ge=0)

    sender: str = Field(min_length=1, max_length=24)

    text: str = Field(min_length=1, max_length=400)

    label: str | None = Field(default=None, min_length=1, max_length=40)

    reply_to: str | None = Field(default=None, min_length=1, max_length=40)

    clarify_with: str | None = Field(default=None, min_length=1, max_length=400)

    decide_as: ScenarioDecision | None = None


class ScenarioWorker(BaseModel):
    """What the fake worker spends and says for one question, and which attempts fail first.

    The question is the key the fake worker looks itself up by, so it has to read exactly as the
    request's question does: the burst's text, joined by a space when the burst holds more than
    one line.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1, max_length=400)

    seconds: float = Field(gt=0.0, le=MAX_SCENARIO_SECONDS)

    answer: str | None = Field(default=None, min_length=1, max_length=600)

    failures: tuple[ScenarioFailure, ...] = ()


class ScenarioExpectation(BaseModel):
    """What the log and the transcript must show once a scenario has finished playing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    posts: int = Field(ge=0, le=20)

    events: tuple[str, ...] = ()

    absent_events: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_the_event_names_exist(self) -> "ScenarioExpectation":
        """Reject a name no event class answers to.

        Returns:
            This expectation.

        Raises:
            ValueError: If an expected or forbidden name is not an event type.
        """
        known = event_type_names()

        named: list[str] = []

        named.extend(self.events)

        named.extend(self.absent_events)

        for one_name in named:
            name_is_known = one_name in known

            if not name_is_known:
                unknown_message = f"{one_name} is not an event type"

                raise ValueError(unknown_message)

        return self


class DemoScenario(BaseModel):
    """One scripted chat: who is in it, what they say and when, and what it must show.

    `pinned_speed` is the speed the scenario was written for, and every scenario names one. Three
    of the thresholds a scenario turns on are real seconds that no speed scales -- the status
    line, the restart cutoff and the retry backoff -- so a scenario played faster than it was
    written for does something other than what its label says. The slider still governs what a
    person types; a scripted run sets the speed it needs and hands it back.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=40, pattern=NAME_PATTERN)

    label: str = Field(min_length=1, max_length=40)

    description: str = Field(min_length=1, max_length=200)

    point_at: str = Field(min_length=1, max_length=300)

    users: tuple[str, ...] = Field(min_length=1, max_length=6)

    messages: tuple[ScenarioMessage, ...] = Field(min_length=1, max_length=20)

    workers: tuple[ScenarioWorker, ...] = ()

    pinned_speed: float | None = Field(default=None, ge=MIN_SCENARIO_SPEED, le=MAX_SCENARIO_SPEED)

    expect: ScenarioExpectation

    @model_validator(mode="after")
    def check_the_messages_hang_together(self) -> "DemoScenario":
        """Reject a sender nobody introduced, a repeated label, or a quote of a later line.

        Returns:
            This scenario.

        Raises:
            ValueError: If a message names a sender outside `users`, two messages share a label,
                a message quotes a label no earlier message carries, the times go backwards, or a
                scripted decision waits on a line no earlier message says.
        """
        seen_labels: set[str] = set()

        seen_texts: set[str] = set()

        last_at_ms = -1

        for one_message in self.messages:
            sender_is_in_the_chat = one_message.sender in self.users

            if not sender_is_in_the_chat:
                stranger_message = f"{one_message.sender} is not one of this scenario's users"

                raise ValueError(stranger_message)

            time_went_backwards = one_message.at_ms < last_at_ms

            if time_went_backwards:
                order_message = "messages must be in time order"

                raise ValueError(order_message)

            last_at_ms = one_message.at_ms

            if one_message.reply_to is not None:
                target_is_earlier = one_message.reply_to in seen_labels

                if not target_is_earlier:
                    quote_message = f"reply_to names {one_message.reply_to}, which is not above it"

                    raise ValueError(quote_message)

            if one_message.label is not None:
                label_is_taken = one_message.label in seen_labels

                if label_is_taken:
                    label_message = f"two messages share the label {one_message.label}"

                    raise ValueError(label_message)

                seen_labels.add(one_message.label)

            if one_message.decide_as is not None:
                wanted = one_message.decide_as.depends_on_text

                if wanted is not None:
                    waits_on_a_line_above = wanted in seen_texts

                    if not waits_on_a_line_above:
                        waiting_message = (
                            f"decide_as waits on {wanted!r}, which no earlier line says"
                        )

                        raise ValueError(waiting_message)

            seen_texts.add(one_message.text)

        return self
