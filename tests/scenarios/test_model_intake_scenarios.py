"""The four scenarios of part 5.2: one chat whose intake really builds and parses a model call.

Each one is a scripted timeline, a scripted classifier answer, a golden transcript, the invariants
held over the log, and the handful of assertions its name promises. The golden is the part a person
reads; the assertions are what says what the golden is for, so a golden rewritten by accident still
fails on the thing the scenario exists to show.

Nothing here reaches a provider. The classifier is scripted, but the prompt, the per-call tool
schema, the parser and the validation in the path are part 5.1's own.
"""

import pytest

from chatagent.domain.events import ChatterIgnored, IntakeDecided, RequestAmended, RequestCreated
from chatagent.domain.requests import RequestState
from tests.scenarios.model_intake import (
    ModelScenario,
    ModelScenarioRun,
    ScriptedAnswer,
    check_model_golden,
    run_model_scenario,
)
from tests.scenarios.scenario import At

NVDA_PRICE = "what's the price of NVDA?"

FIVE_YEARS = "and over the last five years"

AMENDED_QUESTION = "do a deep dive on NVDA margins over the last five years"

LUNCH = "lunch at one?"

NEVER_MIND = "actually never mind that one"

DEEP_NVDA = "do a deep dive on NVDA margins"

FIRST_LIVE = 0

RETRIES_THAT_EXHAUST_THE_BUDGET = 3

AMEND_BY_REPLY_MODEL = ModelScenario(
    name="amend_by_reply_model",
    steps=(
        At(t_seconds=0.0, user="alice", text=DEEP_NVDA, label="q1"),
        At(t_seconds=5.0, user="alice", text=FIVE_YEARS, reply_to="q1"),
    ),
    answers=(
        ScriptedAnswer(
            when_text_holds=FIVE_YEARS,
            kind="amend",
            target=None,
            standalone_question=AMENDED_QUESTION,
            tickers=("NVDA",),
            depends_on=(),
            cost_class="deep",
            confidence="high",
        ),
        ScriptedAnswer(
            when_text_holds=DEEP_NVDA,
            kind="new",
            target=None,
            standalone_question=DEEP_NVDA,
            tickers=("NVDA",),
            depends_on=(),
            cost_class="deep",
            confidence="high",
        ),
    ),
)
"""Alice asks for a deep dive, then replies to her own question to narrow it.

What it shows: the rules refer the reply to the model with a hint, the model's ``amend`` names no
target of its own so only the hint can supply one, and the running worker is steered or restarted
rather than a second request made.
What it does not show: anything about low confidence, which is what the third scenario is for.
The answers are ordered longest-match-first, because the amendment's prompt also quotes the
original question.
"""

CHATTER_MODEL = ModelScenario(
    name="chatter_model",
    steps=(At(t_seconds=0.0, user="alice", text=LUNCH, label="c1"),),
    answers=(
        ScriptedAnswer(
            when_text_holds=LUNCH,
            kind="chatter",
            target=None,
            standalone_question="",
            tickers=(),
            depends_on=(),
            cost_class="quick",
            confidence="high",
        ),
    ),
)
"""Alice talks about lunch with no mention gate on, so the rules hand it to the model.

What it shows: a model that says ``chatter`` leaves the chat silent and makes no request.
What it does not show: the mention gate, which settles chatter without a call at all.
"""

LOW_CONFIDENCE_CANCEL_BECOMES_NEW = ModelScenario(
    name="low_confidence_cancel_becomes_new",
    steps=(
        At(t_seconds=0.0, user="alice", text=DEEP_NVDA, label="q1"),
        At(t_seconds=5.0, user="alice", text=NEVER_MIND, label="q2"),
    ),
    answers=(
        ScriptedAnswer(
            when_text_holds=NEVER_MIND,
            kind="cancel",
            target=FIRST_LIVE,
            standalone_question=NEVER_MIND,
            tickers=(),
            depends_on=(),
            cost_class="quick",
            confidence="low",
        ),
        ScriptedAnswer(
            when_text_holds=DEEP_NVDA,
            kind="new",
            target=None,
            standalone_question=DEEP_NVDA,
            tickers=("NVDA",),
            depends_on=(),
            cost_class="deep",
            confidence="high",
        ),
    ),
)
"""Alice says something that reads like a cancel, and the model itself says it is guessing.

What it shows: a low-confidence ``cancel`` is demoted to a ``new`` request rather than killing
work the sender may still want. The text is deliberately longer than a bare stop phrase, so the
rules refer it to the model instead of cancelling it themselves.
What it does not show: a confident cancel, which ``cancel_mid_run`` in part 4.3 already pins.
"""

MODEL_FALLBACK_BECOMES_NEW = ModelScenario(
    name="model_fallback_becomes_new",
    steps=(At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),),
    answers=(
        ScriptedAnswer(
            when_text_holds=NVDA_PRICE,
            kind="chatter",
            target=None,
            standalone_question="",
            tickers=(),
            depends_on=(),
            cost_class="quick",
            confidence="high",
        ),
    ),
    failures_before_each_answer=RETRIES_THAT_EXHAUST_THE_BUDGET,
)
"""The provider fails three times, which is one call and both retries.

What it shows: the burst becomes a ``new`` request carrying Alice's own words, the chat answers it
rather than going quiet, and the runner has recorded that it fell back. The scripted answer is
``chatter`` on purpose: had the budget not run out, the chat would have stayed silent, so the
question being answered at all is the fallback and nothing else.
What it does not show: the ledger telling a fallback apart from a low-confidence ``new`` the model
chose, which it cannot; ``KNOWN_LIMITS.md`` carries that row.
"""

EVERY_SCENARIO = (
    AMEND_BY_REPLY_MODEL,
    CHATTER_MODEL,
    LOW_CONFIDENCE_CANCEL_BECOMES_NEW,
    MODEL_FALLBACK_BECOMES_NEW,
)


def scenario_name(scenario: ModelScenario) -> str:
    """Return the name pytest shows for one parametrised scenario.

    Args:
        scenario: The scenario being run.

    Returns:
        Its own name.
    """
    name = scenario.name

    return name


async def play(scenario: ModelScenario) -> ModelScenarioRun:
    """Play one scenario, hold it to its golden and hand it back for its own assertions.

    Args:
        scenario: The scenario to play.

    Returns:
        The run.
    """
    run = await run_model_scenario(scenario)

    assert run.failure is None, f"the actor died: {run.failure!r}"

    check_model_golden(run)

    return run


def decisions_of(run: ModelScenarioRun) -> tuple[IntakeDecided, ...]:
    """Return every intake decision one run recorded, in log order.

    Args:
        run: The played scenario.

    Returns:
        The decisions.
    """
    collected: list[IntakeDecided] = []

    for one_event in run.events:
        if isinstance(one_event, IntakeDecided):
            collected.append(one_event)

    return tuple(collected)


def events_of_type[EventType](
    run: ModelScenarioRun, wanted: type[EventType]
) -> tuple[EventType, ...]:
    """Return every event of one type one run recorded, in log order.

    Args:
        run: The played scenario.
        wanted: The event class to collect.

    Returns:
        The events.
    """
    collected: list[EventType] = []

    for one_event in run.events:
        if isinstance(one_event, wanted):
            collected.append(one_event)

    return tuple(collected)


@pytest.mark.parametrize("scenario", EVERY_SCENARIO, ids=scenario_name)
async def test_every_scenario_matches_its_golden(scenario: ModelScenario) -> None:
    """Every scenario renders exactly the way its golden says, with the invariants held."""
    await play(scenario)


async def test_every_decision_in_these_scenarios_came_from_the_model() -> None:
    """The point of this suite is that the classify call is really in the path.

    A decision the model answered is recorded with its call id, which is what makes
    ``IntakeDecided.source`` say ``model``; a fallback has no answer and so records neither.
    """
    for one_scenario in EVERY_SCENARIO:
        run = await run_model_scenario(one_scenario)

        decisions = decisions_of(run)

        assert len(decisions) > 0, f"{one_scenario.name} recorded no intake decision"

        assert len(run.classifier.calls) > 0, f"{one_scenario.name} made no classify call"

        answered_count = len(run.intake.resolutions) - len(run.intake.fallbacks)

        model_sourced: list[IntakeDecided] = []

        for one_decision in decisions:
            if one_decision.source == "model":
                model_sourced.append(one_decision)

                assert one_decision.model_call_id is not None

        assert len(model_sourced) == answered_count, (
            f"{one_scenario.name} recorded {len(model_sourced)} model-sourced decisions for "
            f"{answered_count} answered bursts"
        )


async def test_amend_by_reply_model_keeps_the_hinted_target() -> None:
    """The reply's own request is amended, and no second request is created for it."""
    run = await play(AMEND_BY_REPLY_MODEL)

    assert len(run.state.request_order) == 1

    amendments = events_of_type(run, RequestAmended)

    assert len(amendments) == 1

    target_id = run.state.request_order[0]

    assert amendments[0].request_id == target_id

    assert run.state.requests[target_id].spec.question == AMENDED_QUESTION

    assert run.intake.fallbacks == ()


async def test_chatter_model_leaves_the_chat_silent() -> None:
    """A chatter decision creates nothing and posts nothing."""
    run = await play(CHATTER_MODEL)

    assert run.state.request_order == ()

    ignored = events_of_type(run, ChatterIgnored)

    assert len(ignored) == 1

    for one_entry in run.entries:
        assert one_entry.kind == "inbound", f"the bot said something: {one_entry!r}"

    assert run.intake.fallbacks == ()


async def test_low_confidence_cancel_becomes_a_new_request() -> None:
    """Nothing is cancelled, and the guess becomes a question of its own."""
    run = await play(LOW_CONFIDENCE_CANCEL_BECOMES_NEW)

    decisions = decisions_of(run)

    assert len(decisions) == 2

    assert decisions[1].decision.kind == "new"

    assert decisions[1].decision.target_request_id is None

    assert len(run.state.request_order) == 2

    first_id = run.state.request_order[0]

    assert run.state.requests[first_id].state != RequestState.CANCELLED


async def test_a_fallback_reaches_the_chat_and_is_recorded() -> None:
    """Three provider failures turn the burst into Alice's own words, and intake says it did."""
    run = await play(MODEL_FALLBACK_BECOMES_NEW)

    assert len(run.classifier.calls) == 3

    fallbacks = run.intake.fallbacks

    assert len(fallbacks) == 1

    assert fallbacks[0].attempts == 3

    assert fallbacks[0].model_call_id is None

    assert fallbacks[0].decision.kind == "new"

    assert fallbacks[0].decision.confidence == "low"

    assert fallbacks[0].decision.standalone_question == NVDA_PRICE

    created = events_of_type(run, RequestCreated)

    assert len(created) == 1

    assert created[0].request.spec.question == NVDA_PRICE
