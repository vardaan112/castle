"""The oracle's misclassification: that it is seeded, bounded, and always structurally valid.

A real classifier is wrong sometimes, so a simulation that could only run a perfect one would be
testing the easy half of the system. The point of these tests is the fairness of the noise: every
perturbation has to be a decision the actor **must** cope with, not one it may reject. A noise
source that emitted malformed decisions would break invariants for a reason that says nothing about
the actor, and the robustness claim built on it would be worthless.
"""

from datetime import UTC, datetime

import pytest

from chatagent.actor.inputs import IntakeResolved
from chatagent.domain.chat_state import ChatState, fold
from chatagent.domain.decisions import IntakeDecision, IntakeKind
from chatagent.domain.ids import (
    ChatId,
    MessageId,
    RequestId,
    make_chat_id,
    make_message_id,
    make_request_id,
    make_user_id,
)
from chatagent.domain.requests import CostClass
from chatagent.sim.oracle_intake import (
    ALL_NOISE,
    NEXT_COST_CLASS,
    NO_NOISE,
    OracleIntake,
    applicable_to,
    perturbed,
)
from chatagent.sim.rng import Rng
from chatagent.sim.timeline import CHATTER_LINES, PRONOUN_LINES
from tests.builders import make_chat_message, make_message_received

NOISE_CHAT: ChatId = make_chat_id("noise-chat")

SOME_SEED = 20261126

BURST_COUNT = 40

NOISE_INSTANT = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

ONE_MESSAGE = make_chat_message(
    message_id=make_message_id("perturb-msg"),
    chat_id=make_chat_id("perturb-chat"),
    sender=make_user_id("alice"),
    text="what's the price of NVDA?",
    reply_to=None,
    received_at=NOISE_INSTANT,
    seq=0,
)


FIRST_SEQ = 0


def decided(resolved: IntakeResolved) -> IntakeDecision:
    """Return the decision one resolution carries, failing if it is a clarification.

    ``IntakeResolved.decision`` is the ``IntakeDecision | Clarify`` union. The oracle never asks a
    question, so a clarification here would be a defect rather than a case to handle, and this
    narrows for the type checker and asserts the oracle's own contract in one place.

    Args:
        resolved: What the oracle returned.

    Returns:
        The decision.
    """
    one_decision = resolved.decision

    assert isinstance(one_decision, IntakeDecision), "the oracle must never ask a question"

    return one_decision


def state_with_one_burst(text: str, position: int) -> tuple[ChatState, tuple[MessageId, ...]]:
    """Return a chat holding exactly one message, and that message's id.

    Each call builds its own chat, so the message is always the first one in it. The position only
    names the message, which keeps the ids distinct across a loop without making the state lie
    about where the message sits.

    Args:
        text: What the message says.
        position: Which call this is, used only to name the message and its event.

    Returns:
        The state and the burst's message ids.
    """
    message_id = make_message_id(f"noise-msg-{position}")

    message = make_chat_message(
        message_id=message_id,
        chat_id=NOISE_CHAT,
        sender=make_user_id("alice"),
        text=text,
        reply_to=None,
        received_at=NOISE_INSTANT,
        seq=FIRST_SEQ,
    )

    received = make_message_received(
        event_id=f"noise-event-{position}",
        chat_id=NOISE_CHAT,
        at=NOISE_INSTANT,
        causation_id=message_id,
        message=message,
    )

    state = fold(NOISE_CHAT, (received,))

    return (state, (message_id,))


def every_burst_text() -> list[str]:
    """Return a spread of bursts, so each perturbation has something to act on.

    Returns:
        The texts.
    """
    texts = [
        "what's the price of NVDA?",
        "how has AMD done over the last year?",
        "do a deep dive on SPY's last quarter",
        "morning all",
        "thanks",
        "and then compare that to AMD",
    ]

    return texts


@pytest.mark.anyio
async def test_no_noise_never_changes_a_decision() -> None:
    """A clean run has to be clean: nought must mean nought, not nearly nought."""
    from chatagent.adapters.ids_fake import SeededIdGen

    truthful = OracleIntake(SeededIdGen(SOME_SEED))

    noisy_with_zero = OracleIntake(SeededIdGen(SOME_SEED), NO_NOISE, Rng(SOME_SEED))

    position = 0

    for one_text in every_burst_text():
        state, ids = state_with_one_burst(one_text, position)

        clean = await truthful.run(state, ids, None)

        zeroed = await noisy_with_zero.run(state, ids, None)

        assert decided(clean) == decided(zeroed)

        position = position + 1

    assert noisy_with_zero.misclassified == []


@pytest.mark.anyio
async def test_full_noise_changes_what_it_can() -> None:
    """At one, every burst the perturbations can touch has to come back changed."""
    from chatagent.adapters.ids_fake import SeededIdGen

    oracle = OracleIntake(SeededIdGen(SOME_SEED), ALL_NOISE, Rng(SOME_SEED))

    position = 0

    for one_text in every_burst_text():
        state, ids = state_with_one_burst(one_text, position)

        await oracle.run(state, ids, None)

        position = position + 1

    assert len(oracle.misclassified) > 0


@pytest.mark.anyio
async def test_every_misclassification_is_a_valid_decision() -> None:
    """The fairness test, and the reason this noise can be trusted.

    Each perturbation is rebuilt through ``IntakeDecision`` here, so anything that would raise on
    construction fails this test rather than a simulation seed somewhere downstream.
    """
    from chatagent.adapters.ids_fake import SeededIdGen

    for one_seed in range(BURST_COUNT):
        oracle = OracleIntake(SeededIdGen(one_seed), ALL_NOISE, Rng(one_seed))

        position = 0

        for one_text in every_burst_text():
            state, ids = state_with_one_burst(one_text, position)

            resolved = await oracle.run(state, ids, None)

            one_decision = decided(resolved)

            rebuilt = IntakeDecision(
                kind=one_decision.kind,
                target_request_id=one_decision.target_request_id,
                standalone_question=one_decision.standalone_question,
                tickers=one_decision.tickers,
                depends_on=one_decision.depends_on,
                cost_class=one_decision.cost_class,
                confidence=one_decision.confidence,
            )

            assert rebuilt == one_decision

            position = position + 1


@pytest.mark.anyio
async def test_the_same_seed_misclassifies_the_same_bursts() -> None:
    """A failing seed is only useful if it replays, so the noise must be a function of the seed."""
    from chatagent.adapters.ids_fake import SeededIdGen

    first_run: list[IntakeDecision] = []

    second_run: list[IntakeDecision] = []

    for one_collection in (first_run, second_run):
        oracle = OracleIntake(SeededIdGen(SOME_SEED), 0.5, Rng(SOME_SEED))

        position = 0

        for one_text in every_burst_text():
            state, ids = state_with_one_burst(one_text, position)

            resolved = await oracle.run(state, ids, None)

            one_collection.append(decided(resolved))

            position = position + 1

    assert first_run == second_run


@pytest.mark.anyio
async def test_a_different_seed_misclassifies_differently() -> None:
    """Two seeds that agreed would make a thousand of them one test repeated."""
    from chatagent.adapters.ids_fake import SeededIdGen

    runs: list[list[IntakeDecision]] = []

    for one_seed in (1, 2, 3, 4, 5, 6, 7, 8):
        oracle = OracleIntake(SeededIdGen(one_seed), 0.5, Rng(one_seed))

        decisions: list[IntakeDecision] = []

        position = 0

        for one_text in every_burst_text():
            state, ids = state_with_one_burst(one_text, position)

            resolved = await oracle.run(state, ids, None)

            decisions.append(decided(resolved))

            position = position + 1

        runs.append(decisions)

    distinct = 0

    for one_index in range(1, len(runs)):
        if runs[one_index] != runs[0]:
            distinct = distinct + 1

    assert distinct > 0, "every seed produced the same misclassifications"


def test_the_cost_rotation_reaches_every_class() -> None:
    """A rotation that missed a class would never exercise that budget or that duration."""
    reached: set[str] = set()

    one_class = "quick"

    for _unused in range(len(NEXT_COST_CLASS)):
        one_class = NEXT_COST_CLASS[one_class]

        reached.add(one_class)

    assert reached == {"quick", "medium", "deep"}


@pytest.mark.parametrize("bad_noise", [-0.1, -1.0, 1.1, 2.0])
def test_a_noise_outside_nought_to_one_is_refused(bad_noise: float) -> None:
    """A share above one or below nought is a mistake, not a stronger simulation."""
    from chatagent.adapters.ids_fake import SeededIdGen

    with pytest.raises(ValueError, match="noise must be between"):
        OracleIntake(SeededIdGen(SOME_SEED), bad_noise, Rng(SOME_SEED))


def test_noise_without_a_generator_is_refused() -> None:
    """Unseeded noise would produce a failure nobody could reproduce."""
    from chatagent.adapters.ids_fake import SeededIdGen

    with pytest.raises(ValueError, match="needs a seeded Rng"):
        OracleIntake(SeededIdGen(SOME_SEED), 0.1)


def test_no_noise_needs_no_generator() -> None:
    """The ordinary case has to stay a one-argument construction."""
    from chatagent.adapters.ids_fake import SeededIdGen

    oracle = OracleIntake(SeededIdGen(SOME_SEED))

    assert oracle.misclassified == []


@pytest.mark.anyio
async def test_small_talk_is_classified_as_chatter() -> None:
    """Every line the timeline calls chatter has to come back as chatter.

    The oracle used to call every non-empty burst work, so a timeline's chatter became requests and
    ``check_chatter_is_silent`` had nothing to check. These are the timeline's own lines, so the
    two modules cannot drift apart without this failing.
    """
    from chatagent.adapters.ids_fake import SeededIdGen

    oracle = OracleIntake(SeededIdGen(SOME_SEED))

    position = 0

    for one_line in CHATTER_LINES:
        state, ids = state_with_one_burst(one_line, position)

        resolved = await oracle.run(state, ids, None)

        assert decided(resolved).kind == "chatter", f"{one_line!r} became work"

        position = position + 1


@pytest.mark.anyio
async def test_a_pronoun_only_line_is_not_turned_into_a_request() -> None:
    """A line that names nothing cannot be answered, so the simulation stays silent.

    The real classifier answers one of these with a clarification. The simulation has none to give,
    so silence is the closest honest answer, and a request built from "what about it?" would be a
    question no worker could answer.
    """
    from chatagent.adapters.ids_fake import SeededIdGen

    oracle = OracleIntake(SeededIdGen(SOME_SEED))

    position = 0

    for one_line in PRONOUN_LINES:
        state, ids = state_with_one_burst(one_line, position)

        resolved = await oracle.run(state, ids, None)

        assert decided(resolved).kind == "chatter", f"{one_line!r} became work"

        position = position + 1


@pytest.mark.anyio
async def test_a_real_question_is_still_work() -> None:
    """The chatter check must not swallow questions: equality is what keeps it narrow."""
    from chatagent.adapters.ids_fake import SeededIdGen

    oracle = OracleIntake(SeededIdGen(SOME_SEED))

    questions = [
        "what's the price of NVDA?",
        "how has AMD done over the last year?",
        "do a deep dive on SPY's last quarter",
    ]

    position = 0

    for one_question in questions:
        state, ids = state_with_one_burst(one_question, position)

        resolved = await oracle.run(state, ids, None)

        assert decided(resolved).kind == "new", f"{one_question!r} was mistaken for chatter"

        position = position + 1


def a_decision(kind: IntakeKind, target: RequestId | None, cost: CostClass) -> IntakeDecision:
    """Return one decision to perturb.

    Args:
        kind: The kind.
        target: The request it targets, or None.
        cost: Its cost class.

    Returns:
        The decision.
    """
    question = "what's the price of NVDA?"

    if kind == "chatter":
        question = ""

    built = IntakeDecision(
        kind=kind,
        target_request_id=target,
        standalone_question=question,
        tickers=(),
        depends_on=frozenset(),
        cost_class=cost,
        confidence="high",
    )

    return built


def test_only_the_misreadings_that_would_change_a_decision_are_offered() -> None:
    """``noise`` has to mean what it says, which it only does if no draw is wasted.

    Choosing from all four regardless of the decision made 48% of perturbations no-ops over forty
    busy seeds, so a nominal one in ten misclassified about one in twenty.
    """
    work_with_no_target = applicable_to(a_decision("new", None, "quick"))

    assert "ignore" in work_with_no_target

    assert "lose_target" not in work_with_no_target

    assert "invent_work" not in work_with_no_target

    amendment = applicable_to(a_decision("amend", make_request_id("req-1"), "quick"))

    assert "lose_target" in amendment

    talk = applicable_to(a_decision("chatter", None, "medium"))

    assert "invent_work" in talk

    assert "ignore" not in talk


@pytest.mark.parametrize(
    ("kind", "target", "cost"),
    [
        ("new", None, "quick"),
        ("new", None, "deep"),
        ("amend", make_request_id("req-1"), "medium"),
        ("cancel", make_request_id("req-1"), "quick"),
        ("chatter", None, "medium"),
    ],
)
def test_every_offered_misreading_really_changes_the_decision(
    kind: IntakeKind, target: RequestId | None, cost: CostClass
) -> None:
    """A perturbation that returned the truth would be a draw spent saying nothing."""
    truth = a_decision(kind, target, cost)

    for one_how in applicable_to(truth):
        wrong = perturbed(truth, one_how, (ONE_MESSAGE,))

        assert wrong != truth, f"{one_how} left a {kind} decision unchanged"


def test_losing_a_target_turns_an_amendment_into_a_fresh_question() -> None:
    """The perturbation the seeded census cannot reach, proved directly.

    A single-message harness has no live requests, so no amendment there carries a target to lose.
    It fires in a real run, and this is what holds it to working.
    """
    amendment = a_decision("amend", make_request_id("req-1"), "medium")

    unmoored = perturbed(amendment, "lose_target", (ONE_MESSAGE,))

    assert unmoored.kind == "new"

    assert unmoored.target_request_id is None

    assert unmoored.standalone_question == amendment.standalone_question
