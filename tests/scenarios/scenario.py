"""What a scenario is: a scripted timeline, the worker's script, and the platform's refusals.

A scenario is data and nothing else. ``runner.py`` turns one into a run, and
``tests/scenarios/golden/<name>.txt`` is the transcript that run is expected to produce, so a
change in behaviour shows up as a diff a person can read rather than as a failed assertion about
one field.

``reply_to`` names what a member replied to in the words a reader of the scenario has: a label of
an earlier step, ``answer:<label>`` for the bot's answer to that step's question, or ``ack:<label>``
for the eyes reaction on it. The last two differ in the chat and not in the platform's id, because
a reaction is not a message and carries the id of the message it sits on.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from tests.fakes.worker_fake import ScriptedFailure

__all__ = [
    "ACK_REFERENCE_PREFIX",
    "ANSWER_REFERENCE_PREFIX",
    "ArmSendFailure",
    "At",
    "Scenario",
]

ANSWER_REFERENCE_PREFIX = "answer:"

ACK_REFERENCE_PREFIX = "ack:"

NO_DURATION_OVERRIDES: Mapping[str, float] = MappingProxyType({})

NO_FAILURE_SCRIPTS: Mapping[str, tuple[ScriptedFailure, ...]] = MappingProxyType({})


@dataclass(frozen=True)
class At:
    """One member saying one thing at one moment of the scenario's timeline."""

    t_seconds: float

    user: str

    text: str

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
