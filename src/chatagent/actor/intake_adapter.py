"""Turns what the intake runner resolved into the input the actor reads.

The runner answers with a ``ResolvedBurst``, which carries two fields beyond the actor's input: the
fallback flag and how many model calls were spent. This module is the one place that conversion
happens, and it lives under ``src/`` because the flag is load-bearing: a fallback decision is
shaped exactly like a low-confidence ``new`` the model chose for itself, so a conversion that drops
it leaves a member's amendment quietly becoming a new question with nothing in the log to say so.

``attempts`` is still dropped, because nothing reads it: the retry count the actor fences on is its
own, counted from ``WorkerStarted``, and the runner's is about model calls inside one resolution.
``KNOWN_LIMITS.md`` carries that.
"""

from chatagent.actor.inputs import IntakeResolved
from chatagent.intake.runner import ResolvedBurst

__all__ = ["as_actor_input"]


def as_actor_input(resolved: ResolvedBurst) -> IntakeResolved:
    """Return the actor input one resolved burst becomes.

    Args:
        resolved: What the intake runner concluded, with the fields only it knows.

    Returns:
        The input the actor's own loop reads.
    """
    actor_input = IntakeResolved(
        message_ids=resolved.message_ids,
        decision=resolved.decision,
        model_call_id=resolved.model_call_id,
        fell_back=resolved.fell_back,
    )

    return actor_input
