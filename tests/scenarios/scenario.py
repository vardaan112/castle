"""What a scenario is: a scripted timeline, the worker's script, and the platform's refusals.

A scenario is data and nothing else. ``runner.py`` turns one into a run, and
``tests/scenarios/golden/<name>.txt`` is the transcript that run is expected to produce, so a
change in behaviour shows up as a diff a person can read rather than as a failed assertion about
one field.

``reply_to`` names what a member replied to in the words a reader of the scenario has: a label of
an earlier step, ``answer:<label>`` for the bot's answer to that step's question, or ``ack:<label>``
for the eyes reaction on it. The last two differ in the chat and not in the platform's id, because
a reaction is not a message and carries the id of the message it sits on. ``multi.py`` resolves a
plain label only, which is all a scenario of its own needs.

``timeline_of`` is here rather than in either runner because both play the same order, and an
ordering rule written twice is one that drifts.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from chatagent.actor.slots import DEFAULT_HEDGE_AFTER_S
from chatagent.sim.worker_fake import ScriptedFailure

__all__ = [
    "ACK_REFERENCE_PREFIX",
    "ANSWER_REFERENCE_PREFIX",
    "DEFAULT_CHAT_NAME",
    "MESSAGE_RANK",
    "NO_DURATION_OVERRIDES",
    "NO_FAILURE_SCRIPTS",
    "REFUSAL_RANK",
    "ArmSendFailure",
    "At",
    "Moment",
    "Scenario",
    "timeline_of",
]

ANSWER_REFERENCE_PREFIX = "answer:"

ACK_REFERENCE_PREFIX = "ack:"

DEFAULT_CHAT_NAME = "demo-chat"

REFUSAL_RANK = 0

MESSAGE_RANK = 1

NO_DURATION_OVERRIDES: Mapping[str, float] = MappingProxyType({})

NO_FAILURE_SCRIPTS: Mapping[str, tuple[ScriptedFailure, ...]] = MappingProxyType({})


@dataclass(frozen=True)
class At:
    """One member saying one thing in one chat, at one moment of the scenario's timeline.

    ``chat`` is the chat they said it in. A single-chat scenario leaves it alone and ``runner.py``
    refuses a step that names another, so the field cannot be set and silently ignored.
    """

    t_seconds: float

    user: str

    text: str

    chat: str = DEFAULT_CHAT_NAME

    label: str | None = None

    reply_to: str | None = None


@dataclass(frozen=True)
class ArmSendFailure:
    """The platform is made to refuse the next sends, from one moment of the timeline on."""

    t_seconds: float

    count: int

    permanent: bool

    reason: str = ""

    retry_after: float | None = None


@dataclass(frozen=True)
class Scenario:
    """One scripted conversation, with everything the fakes need to replay it exactly."""

    name: str

    steps: tuple[At, ...]

    worker_durations: Mapping[str, float] = NO_DURATION_OVERRIDES

    worker_failures: Mapping[str, tuple[ScriptedFailure, ...]] = NO_FAILURE_SCRIPTS

    send_failures: tuple[ArmSendFailure, ...] = ()

    require_mention: bool = False

    hedge_after_s: float = DEFAULT_HEDGE_AFTER_S
    """How long a quick run may go before a second worker is offered.

    The default is the real threshold, so a scenario shows hedging wherever hedging would really
    happen. A scenario about something else that deliberately makes a quick question take far
    longer than its class allows raises this, because otherwise its golden records two features
    racing and the one it is named for gets lost.
    """


@dataclass(frozen=True)
class Moment:
    """One scripted thing to do, with the time and the rank that order it."""

    time_seconds: float

    rank: int

    step: At | ArmSendFailure


def _moment_order(moment: Moment) -> tuple[float, int]:
    """Return the sort key of one scripted moment.

    Args:
        moment: The moment to order.

    Returns:
        Its time and its rank, which is all the order depends on.
    """
    key = (moment.time_seconds, moment.rank)

    return key


def timeline_of(steps: tuple[At, ...], send_failures: tuple[ArmSendFailure, ...]) -> list[Moment]:
    """Return every scripted moment of one scenario in the order it is played.

    A refusal armed at the same instant as a message is applied first, so that the sends that
    message causes are the ones it refuses.

    Args:
        steps: What the members said.
        send_failures: The refusals the platform is armed with.

    Returns:
        One moment per scripted step, in play order.
    """
    moments: list[Moment] = []

    for one_arm in send_failures:
        moments.append(Moment(time_seconds=one_arm.t_seconds, rank=REFUSAL_RANK, step=one_arm))

    for one_step in steps:
        moments.append(Moment(time_seconds=one_step.t_seconds, rank=MESSAGE_RANK, step=one_step))

    moments.sort(key=_moment_order)

    return moments
