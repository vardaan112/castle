"""Tests for the scenario classifier: the scripted clarification, and everything else delegated.

The oracle is never unsure, so a demo that has to show the bot asking what somebody meant needs
one burst answered differently. These tests pin that it is exactly one burst: a line the running
scenario marked unclear, and nothing else.
"""

from datetime import UTC, datetime

from chatagent.actor.inputs import IntakeResolved
from chatagent.demo.intake import ScenarioIntake
from chatagent.domain.chat_state import ChatState, fold
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import MessageReceived
from chatagent.domain.ids import (
    MessageId,
    RequestId,
    make_chat_id,
    make_message_id,
    make_model_call_id,
)
from chatagent.intake.classifier import Clarify
from tests.builders import make_chat_message, make_intake_decision, make_message_received

A_CHAT = "demo-vague-question-1"

A_VAGUE_LINE = "what do you think?"

A_CLEAR_LINE = "NVDA price?"

THE_QUESTION_BACK = "Happy to dig in. Which holding did you mean?"

AN_INSTANT = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)


class RecordingIntake:
    """An inner classifier that records what it was handed and answers with one fixed decision."""

    def __init__(self, decision: IntakeDecision) -> None:
        """Hold the decision to answer with.

        Args:
            decision: What every burst is decided as.
        """
        self._decision = decision

        self.calls: list[tuple[tuple[MessageId, ...], RequestId | None, tuple[RequestId, ...]]] = []

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Record the burst and answer with the fixed decision.

        Args:
            state: Ignored.
            message_ids: The burst.
            hint: The reply target, when a reply resolved one.
            cancel_candidate_ids: What an open cancel question was choosing between.

        Returns:
            The fixed decision, carrying this burst.
        """
        self.calls.append((message_ids, hint, cancel_candidate_ids))

        resolved = IntakeResolved(
            message_ids=message_ids,
            decision=self._decision,
            model_call_id=make_model_call_id("mc_1"),
            fell_back=False,
        )

        return resolved


def a_state_holding(texts: tuple[str, ...]) -> tuple[ChatState, tuple[MessageId, ...]]:
    """Return a chat whose log delivered these lines, and their platform ids.

    Args:
        texts: What was said, in order.

    Returns:
        The state and the message ids.
    """
    chat_id = make_chat_id(A_CHAT)

    events: list[MessageReceived] = []

    ids: list[MessageId] = []

    position = -1

    for one_text in texts:
        position = position + 1

        message_id = f"m{position}"

        message = make_chat_message(
            message_id=message_id,
            chat_id=A_CHAT,
            sender="carol",
            text=one_text,
            reply_to=None,
            received_at=AN_INSTANT,
            seq=position,
        )

        event = make_message_received(
            event_id=f"e{position}",
            chat_id=A_CHAT,
            at=AN_INSTANT,
            causation_id=None,
            message=message,
        )

        events.append(event)

        ids.append(make_message_id(message_id))

    state = fold(chat_id, events)

    return state, tuple(ids)


def a_decision() -> IntakeDecision:
    """Return the decision the inner classifier answers with.

    Returns:
        A plain new question.
    """
    decision = make_intake_decision(
        kind="new",
        target_request_id=None,
        standalone_question=A_CLEAR_LINE,
        tickers=("NVDA",),
        depends_on=frozenset(),
        cost_class="quick",
        confidence="high",
    )

    return decision


async def test_a_scripted_line_is_answered_with_a_question() -> None:
    """A line the scenario marked unclear comes back as a Clarify, not a decision."""
    inner = RecordingIntake(a_decision())

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK})

    state, ids = a_state_holding((A_VAGUE_LINE,))

    resolved = await intake.run(state, ids, None)

    assert isinstance(resolved.decision, Clarify)

    assert resolved.decision.question_text == THE_QUESTION_BACK

    assert resolved.decision.about == "question"

    assert resolved.model_call_id is None

    assert resolved.fell_back is False

    assert inner.calls == []


async def test_every_other_burst_reaches_the_oracle_unchanged() -> None:
    """An unscripted line is the oracle's to decide, and its answer is passed straight back."""
    inner = RecordingIntake(a_decision())

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK})

    state, ids = a_state_holding((A_CLEAR_LINE,))

    resolved = await intake.run(state, ids, None)

    assert resolved.decision == a_decision()

    assert inner.calls == [(ids, None, ())]


async def test_the_hint_and_the_candidates_are_handed_on() -> None:
    """The wrapper must not swallow a reply target or an open cancel question's candidates."""
    inner = RecordingIntake(a_decision())

    intake = ScenarioIntake(inner, {})

    state, ids = a_state_holding((A_CLEAR_LINE,))

    hint = RequestId("req_1")

    candidates = (RequestId("req_1"), RequestId("req_2"))

    await intake.run(state, ids, hint, candidates)

    assert inner.calls == [(ids, hint, candidates)]


async def test_a_scripted_line_anywhere_in_the_burst_asks_back() -> None:
    """A burst that merged an unclear line with another is still unclear."""
    inner = RecordingIntake(a_decision())

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK})

    state, ids = a_state_holding((A_CLEAR_LINE, A_VAGUE_LINE))

    resolved = await intake.run(state, ids, None)

    assert isinstance(resolved.decision, Clarify)

    assert inner.calls == []


async def test_a_message_the_state_never_saw_is_skipped() -> None:
    """A burst naming a message this state does not hold is handed on rather than crashing."""
    inner = RecordingIntake(a_decision())

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK})

    state, _ = a_state_holding((A_CLEAR_LINE,))

    stranger = (make_message_id("m99"),)

    resolved = await intake.run(state, stranger, None)

    assert resolved.decision == a_decision()

    assert inner.calls == [(stranger, None, ())]
