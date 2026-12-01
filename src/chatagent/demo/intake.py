"""ScenarioIntake: the oracle classifier, with the lines a scenario marked unclear taken out.

Fake mode classifies with `OracleIntake`, whose three rules cover every decision a demo needs but
one: the oracle is never unsure, so the bot never asks what somebody meant. A scenario that has to
show "safe when unsure" names the line it wants read as unclear and the question to put back, and
this wrapper answers that one burst with a `Clarify` and hands every other burst straight through.
"""

from collections.abc import Mapping

from chatagent.actor.chat_actor import IntakeRunner
from chatagent.actor.inputs import IntakeResolved
from chatagent.domain.chat_state import ChatState
from chatagent.domain.ids import MessageId, RequestId
from chatagent.intake.classifier import Clarify

__all__ = ["CLARIFY_ABOUT_A_QUESTION", "ScenarioIntake"]

CLARIFY_ABOUT_A_QUESTION = "question"


class ScenarioIntake:
    """Serves a scenario's scripted clarification, and delegates every other burst to the oracle."""

    def __init__(self, inner: IntakeRunner, clarifications: Mapping[str, str]) -> None:
        """Hold the classifier to fall back on and the live table of scripted clarifications.

        Args:
            inner: The classifier every unscripted burst goes to. Public rather than private
                because what stands behind this wrapper is the claim fake mode rests on -- no
                model, no API key -- and the composition root's own test reads it there.
            clarifications: The question to put back, keyed by the exact line that triggers it.
                The table is the running scenario's and changes under this object by design.
        """
        self.inner = inner

        self._clarifications = clarifications

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Classify one burst, asking back when the scenario said this line is unclear.

        Args:
            state: The chat as it stood when the effect was decided.
            message_ids: The burst's messages, in arrival order.
            hint: The request a reply resolved to, or None when nothing resolved.
            cancel_candidate_ids: What an open cancel question was choosing between.

        Returns:
            The scripted clarification, or whatever the oracle concluded.
        """
        scripted_question = self._clarification_for(state, message_ids)

        if scripted_question is not None:
            unclear = Clarify(question_text=scripted_question, about=CLARIFY_ABOUT_A_QUESTION)

            asked = IntakeResolved(
                message_ids=message_ids,
                decision=unclear,
                model_call_id=None,
                fell_back=False,
            )

            return asked

        resolved = await self.inner.run(state, message_ids, hint, cancel_candidate_ids)

        return resolved

    def _clarification_for(
        self, state: ChatState, message_ids: tuple[MessageId, ...]
    ) -> str | None:
        """Return the question this burst was scripted to be asked back, or None.

        Args:
            state: The chat, which is where a message's text is read from.
            message_ids: The burst's messages.

        Returns:
            The scripted question, or None when no line in the burst has one.
        """
        for one_id in message_ids:
            one_message = state.messages.get(one_id)

            if one_message is None:
                continue

            scripted = self._clarifications.get(one_message.text)

            if scripted is not None:
                return scripted

        return None
