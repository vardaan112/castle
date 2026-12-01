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
from chatagent.domain.events import Event, MessageReceived
from chatagent.domain.ids import (
    MessageId,
    RequestId,
    make_chat_id,
    make_message_id,
    make_model_call_id,
)
from chatagent.domain.requests import RequestState
from chatagent.intake.classifier import Clarify
from tests.builders import (
    make_chat_message,
    make_intake_decision,
    make_message_received,
    make_request,
    make_request_created,
    make_request_spec,
    make_scenario_decision,
)

A_CHAT = "demo-vague-question-1"

A_VAGUE_LINE = "what do you think?"

A_CLEAR_LINE = "NVDA price?"

A_DECOY_LINE = "AMD price?"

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

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK}, {})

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

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK}, {})

    state, ids = a_state_holding((A_CLEAR_LINE,))

    resolved = await intake.run(state, ids, None)

    assert resolved.decision == a_decision()

    assert inner.calls == [(ids, None, ())]


async def test_the_hint_and_the_candidates_are_handed_on() -> None:
    """The wrapper must not swallow a reply target or an open cancel question's candidates."""
    inner = RecordingIntake(a_decision())

    intake = ScenarioIntake(inner, {}, {})

    state, ids = a_state_holding((A_CLEAR_LINE,))

    hint = RequestId("req_1")

    candidates = (RequestId("req_1"), RequestId("req_2"))

    await intake.run(state, ids, hint, candidates)

    assert inner.calls == [(ids, hint, candidates)]


async def test_a_scripted_line_anywhere_in_the_burst_asks_back() -> None:
    """A burst that merged an unclear line with another is still unclear."""
    inner = RecordingIntake(a_decision())

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK}, {})

    state, ids = a_state_holding((A_CLEAR_LINE, A_VAGUE_LINE))

    resolved = await intake.run(state, ids, None)

    assert isinstance(resolved.decision, Clarify)

    assert inner.calls == []


async def test_a_message_the_state_never_saw_is_skipped() -> None:
    """A burst naming a message this state does not hold is handed on rather than crashing."""
    inner = RecordingIntake(a_decision())

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK}, {})

    state, _ = a_state_holding((A_CLEAR_LINE,))

    stranger = (make_message_id("m99"),)

    resolved = await intake.run(state, stranger, None)

    assert resolved.decision == a_decision()

    assert inner.calls == [(stranger, None, ())]


def a_state_with_a_request_from(text_said: str) -> tuple[ChatState, tuple[MessageId, ...]]:
    """Return a chat holding two earlier requests, one of them from the line named.

    The second request is a decoy: the lookup walks every request in arrival order, so a chat
    with only the wanted one would never show whether it reads the text at all.

    Args:
        text_said: What the wanted line said.

    Returns:
        The state, and the ids of the first and the following message.
    """
    chat_id = make_chat_id(A_CHAT)

    first = make_chat_message(
        message_id="m0",
        chat_id=A_CHAT,
        sender="bob",
        text=text_said,
        reply_to=None,
        received_at=AN_INSTANT,
        seq=1,
    )

    second = make_chat_message(
        message_id="m1",
        chat_id=A_CHAT,
        sender="carol",
        text=A_CLEAR_LINE,
        reply_to="m0",
        received_at=AN_INSTANT,
        seq=2,
    )

    decoy_line = make_chat_message(
        message_id="m2",
        chat_id=A_CHAT,
        sender="bob",
        text=A_DECOY_LINE,
        reply_to=None,
        received_at=AN_INSTANT,
        seq=0,
    )

    decoy_spec = make_request_spec(
        question=A_DECOY_LINE, tickers=("AMD",), as_of=AN_INSTANT, cost_class="quick"
    )

    decoy = make_request(
        request_id="req_decoy",
        chat_id=A_CHAT,
        requester="bob",
        origin_message_id="m2",
        seq=0,
        revision=1,
        spec=decoy_spec,
        state=RequestState.QUEUED,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    spec = make_request_spec(
        question=text_said, tickers=("NVDA",), as_of=AN_INSTANT, cost_class="deep"
    )

    running = make_request(
        request_id="req_bob",
        chat_id=A_CHAT,
        requester="bob",
        origin_message_id="m0",
        seq=1,
        revision=1,
        spec=spec,
        state=RequestState.QUEUED,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    events: list[Event] = [
        make_message_received(
            event_id="e3", chat_id=A_CHAT, at=AN_INSTANT, causation_id=None, message=decoy_line
        ),
        make_message_received(
            event_id="e0", chat_id=A_CHAT, at=AN_INSTANT, causation_id=None, message=first
        ),
        make_request_created(
            event_id="e4", chat_id=A_CHAT, at=AN_INSTANT, causation_id=None, request=decoy
        ),
        make_request_created(
            event_id="e1", chat_id=A_CHAT, at=AN_INSTANT, causation_id=None, request=running
        ),
        make_message_received(
            event_id="e2", chat_id=A_CHAT, at=AN_INSTANT, causation_id=None, message=second
        ),
    ]

    state = fold(chat_id, events)

    ids = (make_message_id("m0"), make_message_id("m1"))

    return state, ids


async def test_a_scripted_cost_class_overlays_the_one_the_oracle_read() -> None:
    """The oracle reads a cost class off the words, and a demo may need a different one."""
    inner = RecordingIntake(a_decision())

    scripted = make_scenario_decision(cost_class="deep", depends_on_text=None)

    intake = ScenarioIntake(inner, {}, {A_CLEAR_LINE: scripted})

    state, ids = a_state_holding((A_CLEAR_LINE,))

    resolved = await intake.run(state, ids, None)

    assert isinstance(resolved.decision, IntakeDecision)

    assert resolved.decision.cost_class == "deep"

    assert resolved.decision.standalone_question == A_CLEAR_LINE

    assert resolved.decision.tickers == ("NVDA",)


async def test_a_scripted_dependency_makes_one_member_wait_on_another() -> None:
    """The oracle only ever waits on the sender's own earlier question, and a demo needs more.

    The whole point of the overlay: carol's line is made to wait on bob's request, which is the
    one thing fake mode cannot reach, because the oracle drops a reply whose requester differs.
    """
    inner = RecordingIntake(a_decision())

    bobs_line = "how did NVDA do over the last 5 years?"

    scripted = make_scenario_decision(cost_class=None, depends_on_text=bobs_line)

    intake = ScenarioIntake(inner, {}, {A_CLEAR_LINE: scripted})

    state, ids = a_state_with_a_request_from(bobs_line)

    resolved = await intake.run(state, (ids[1],), None)

    assert isinstance(resolved.decision, IntakeDecision)

    assert resolved.decision.depends_on == frozenset([RequestId("req_bob")])

    assert resolved.decision.kind == "new"


async def test_a_dependency_on_a_line_with_no_request_yet_is_left_alone() -> None:
    """An overlay cannot invent a request, so it leaves the oracle's answer as it found it."""
    inner = RecordingIntake(a_decision())

    scripted = make_scenario_decision(cost_class=None, depends_on_text="a line nobody said")

    intake = ScenarioIntake(inner, {}, {A_CLEAR_LINE: scripted})

    state, ids = a_state_holding((A_CLEAR_LINE,))

    resolved = await intake.run(state, ids, None)

    assert resolved.decision == a_decision()


async def test_an_unscripted_line_keeps_the_oracle_s_own_decision() -> None:
    """A scenario that scripts one line must not change what the oracle said about another."""
    inner = RecordingIntake(a_decision())

    scripted = make_scenario_decision(cost_class="deep", depends_on_text=None)

    intake = ScenarioIntake(inner, {}, {A_VAGUE_LINE: scripted})

    state, ids = a_state_holding((A_CLEAR_LINE,))

    resolved = await intake.run(state, ids, None)

    assert resolved.decision == a_decision()


async def test_a_scripted_overlay_never_touches_a_clarification() -> None:
    """A line that is both unclear and scripted is asked about, not decided and then overlaid."""
    inner = RecordingIntake(a_decision())

    scripted = make_scenario_decision(cost_class="deep", depends_on_text=None)

    intake = ScenarioIntake(inner, {A_VAGUE_LINE: THE_QUESTION_BACK}, {A_VAGUE_LINE: scripted})

    state, ids = a_state_holding((A_VAGUE_LINE,))

    resolved = await intake.run(state, ids, None)

    assert isinstance(resolved.decision, Clarify)


class AlwaysUnsureIntake:
    """An inner classifier that is itself unsure, whatever the scenario scripted for the line."""

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Answer every burst with a question rather than a decision.

        Args:
            state: Ignored.
            message_ids: The burst.
            hint: Ignored.
            cancel_candidate_ids: Ignored.

        Returns:
            A clarification.
        """
        unsure = Clarify(question_text="Which one did you mean?", about="question")

        resolved = IntakeResolved(
            message_ids=message_ids, decision=unsure, model_call_id=None, fell_back=False
        )

        return resolved


async def test_an_overlay_has_nothing_to_overlay_on_a_question() -> None:
    """A scripted cost class cannot be written onto a clarification: there is no decision yet."""
    inner = AlwaysUnsureIntake()

    scripted = make_scenario_decision(cost_class="deep", depends_on_text=None)

    intake = ScenarioIntake(inner, {}, {A_CLEAR_LINE: scripted})

    state, ids = a_state_holding((A_CLEAR_LINE,))

    resolved = await intake.run(state, ids, None)

    assert isinstance(resolved.decision, Clarify)

    assert resolved.decision.question_text == "Which one did you mean?"
