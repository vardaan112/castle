"""Turns what the intake runner resolved into the input the actor reads.

The runner answers with a ``ResolvedBurst``, which carries two fields beyond the actor's input: the
fallback flag and how many model calls were spent. This module is the one place that conversion
happens, and it lives under ``src/`` because the flag is load-bearing: a fallback decision is
shaped exactly like a low-confidence ``new`` the model chose for itself, so a conversion that drops
it leaves a member's amendment quietly becoming a new question with nothing in the log to say so.

``attempts`` is still dropped, because nothing reads it: the retry count the actor fences on is its
own, counted from ``WorkerStarted``, and the runner's is about model calls inside one resolution.
The known-limits note carries that.
"""

from chatagent.actor.inputs import IntakeResolved
from chatagent.domain.chat_state import ChatState
from chatagent.domain.ids import MessageId, RequestId
from chatagent.intake.classifier import cancel_candidates_named
from chatagent.intake.runner import ModelIntakeRunner, ResolvedBurst

__all__ = ["ModelBackedIntake", "as_actor_input"]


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
        cancel_targets=resolved.cancel_targets,
    )

    return actor_input


class ModelBackedIntake:
    """Presents a `ModelIntakeRunner` as the `IntakeRunner` the actor's queue expects.

    The runner answers with a `ResolvedBurst` because `intake` sits below `actor` and cannot name
    the actor's input, so something above both has to convert. The scenarios have carried their own
    copy of this wrapper; the composition root needs the same thing in `src/`, and one wrapper is
    better than two that can drift.
    """

    def __init__(self, runner: ModelIntakeRunner) -> None:
        """Wrap one model-backed runner.

        Args:
            runner: The classifier every burst is handed to.
        """
        self._runner = runner

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Classify one burst and hand back the actor's own input type.

        Args:
            state: The chat as it stood when the effect was decided.
            message_ids: The burst's messages, in arrival order.
            hint: The request a reply resolved to.
            cancel_candidate_ids: What an open cancel question was choosing between.

        Returns:
            What the actor's queue takes.
        """
        candidates = cancel_candidates_named(state, cancel_candidate_ids)

        resolved = await self._runner.run(state, message_ids, hint, candidates)

        actor_input = as_actor_input(resolved)

        return actor_input
