"""ScenarioIntake: the oracle classifier, with the two answers a demo cannot ask it for.

Fake mode classifies with `OracleIntake`, whose three rules cover every decision a demo needs but
two. It is never unsure, so the bot never asks what somebody meant. And it only ever makes a
question wait on **the sender's own** earlier one, so one member's question never waits on
another member's: a reply across a thread is resolved and then dropped, because the requester
differs.

So a scenario may say two things about one line. `clarify_with` answers that burst with a
`Clarify` instead of a decision. `decide_as` keeps the oracle's decision and overlays what the
scenario needs on it -- the cost class, and the earlier line this one waits for -- which is an
overlay rather than a replacement so the tickers, the question and the kind stay the oracle's.
Every other burst is handed straight through.
"""

from collections.abc import Mapping

from chatagent.actor.chat_actor import IntakeRunner
from chatagent.actor.inputs import IntakeResolved
from chatagent.demo.scenario import ScenarioDecision
from chatagent.domain.chat_state import ChatState
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.fields import evolve
from chatagent.domain.ids import MessageId, RequestId
from chatagent.intake.classifier import Clarify

__all__ = ["CLARIFY_ABOUT_A_QUESTION", "ScenarioIntake"]

CLARIFY_ABOUT_A_QUESTION = "question"


class ScenarioIntake:
    """Serves a scenario's scripted clarification, and delegates every other burst to the oracle."""

    def __init__(
        self,
        inner: IntakeRunner,
        clarifications: Mapping[str, str],
        decisions: Mapping[str, ScenarioDecision],
    ) -> None:
        """Hold the classifier to fall back on and the live tables a scenario installs.

        Args:
            inner: The classifier every unscripted burst goes to. Public rather than private
                because what stands behind this wrapper is the claim fake mode rests on -- no
                model, no API key -- and the composition root's own test reads it there.
            clarifications: The question to put back, keyed by the exact line that triggers it.
                The table is the running scenario's and changes under this object by design.
            decisions: What to overlay on the oracle's decision, keyed the same way.
        """
        self.inner = inner

        self._clarifications = clarifications

        self._decisions = decisions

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
            The scripted clarification, or whatever the oracle concluded with this scenario's
            overlay applied to it.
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

        overlaid = self._with_the_scripted_overlay(state, message_ids, resolved)

        return overlaid

    def _with_the_scripted_overlay(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        resolved: IntakeResolved,
    ) -> IntakeResolved:
        """Return the oracle's answer with this scenario's cost class and dependency on it.

        Args:
            state: The chat, which is where a line's request is looked up.
            message_ids: The burst's messages.
            resolved: What the oracle concluded.

        Returns:
            The same answer when nothing is scripted for this burst, and the overlaid one when
            something is.
        """
        scripted = self._decision_for(state, message_ids)

        if scripted is None:
            return resolved

        decided = resolved.decision

        if not isinstance(decided, IntakeDecision):
            return resolved

        changes: dict[str, object] = {}

        if scripted.cost_class is not None:
            changes["cost_class"] = scripted.cost_class

        if scripted.depends_on_text is not None:
            waited_on = self._request_behind(state, scripted.depends_on_text)

            if waited_on is not None:
                changes["depends_on"] = frozenset([waited_on])

        nothing_to_change = len(changes) == 0

        if nothing_to_change:
            return resolved

        overlaid = evolve(decided, **changes)

        carried = IntakeResolved(
            message_ids=resolved.message_ids,
            decision=overlaid,
            model_call_id=resolved.model_call_id,
            fell_back=resolved.fell_back,
            cancel_targets=resolved.cancel_targets,
        )

        return carried

    def _decision_for(
        self, state: ChatState, message_ids: tuple[MessageId, ...]
    ) -> ScenarioDecision | None:
        """Return what this scenario scripted for this burst, or None.

        Args:
            state: The chat, which is where a message's text is read from.
            message_ids: The burst's messages.

        Returns:
            The scripted overlay, or None when no line in the burst has one.
        """
        for one_id in message_ids:
            one_message = state.messages.get(one_id)

            if one_message is None:
                continue

            scripted = self._decisions.get(one_message.text)

            if scripted is not None:
                return scripted

        return None

    def _request_behind(self, state: ChatState, text: str) -> RequestId | None:
        """Return the request the earliest line with this text became, or None.

        Both lookups are indexed rather than guarded: the fold keeps `request_order`,
        `requests` and `messages` in step, and a request whose origin message the chat does not
        hold is refused at creation. A missing key here would be a torn state, which is worth
        a loud failure rather than a dependency silently dropped.

        Args:
            state: The chat to look in.
            text: The line a scripted dependency names.

        Returns:
            The request id, or None when no such line has a request yet.
        """
        for one_id in state.request_order:
            one_request = state.requests[one_id]

            origin = state.messages[one_request.origin_message_id]

            if origin.text == text:
                return one_id

        return None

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
