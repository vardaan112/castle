"""Tests for the tables a scenario installs, which the fake worker reads while it runs.

The tables are the one mutable thing under `src/`, so these tests pin the two properties that
makes safe: installing a scenario replaces everything the last one left behind, and a chat a
person types into afterwards finds nothing scripted at all.
"""

from chatagent.demo.scenario import DemoScenario, ScenarioWorker
from chatagent.demo.scripts import ScenarioScripts
from tests.builders import (
    make_demo_scenario,
    make_scenario_decision,
    make_scenario_expectation,
    make_scenario_failure,
    make_scenario_message,
    make_scenario_worker,
)

A_QUESTION = "NVDA price?"

ANOTHER_QUESTION = "AMD price?"


def a_scenario(workers: tuple[ScenarioWorker, ...], clarify_with: str | None) -> DemoScenario:
    """Return a scenario carrying these workers and, when asked, one unclear line.

    Args:
        workers: The scripted workers.
        clarify_with: The question an unclear line is answered with, or None.

    Returns:
        The scenario.
    """
    message = make_scenario_message(
        at_ms=0,
        sender="alice",
        text=A_QUESTION,
        label=None,
        reply_to=None,
        clarify_with=clarify_with,
        decide_as=None,
    )

    expectation = make_scenario_expectation(posts=1, events=(), absent_events=())

    scenario = make_demo_scenario(
        name="rush-hour",
        label="Rush hour",
        description="Written by a test.",
        point_at="Nothing.",
        users=("alice",),
        messages=(message,),
        workers=workers,
        pinned_speed=None,
        expect=expectation,
    )

    return scenario


def test_installing_a_scenario_fills_every_table() -> None:
    """A worker with a duration, an answer and a failure reaches all three tables."""
    failure = make_scenario_failure(reason="rate_limited", retry_after=2.0)

    worker = make_scenario_worker(
        question=A_QUESTION, seconds=3.0, answer="NVDA is $138.20.", failures=(failure,)
    )

    scripts = ScenarioScripts()

    scripts.install(a_scenario((worker,), "Which holding did you mean?"))

    assert scripts.durations == {A_QUESTION: 3.0}

    assert scripts.answers == {A_QUESTION: "NVDA is $138.20."}

    assert scripts.failures[A_QUESTION][0].reason == "rate_limited"

    assert scripts.failures[A_QUESTION][0].retry_after == 2.0

    assert scripts.clarifications == {A_QUESTION: "Which holding did you mean?"}


def test_a_worker_with_no_answer_and_no_failures_leaves_those_tables_empty() -> None:
    """Scripting only a duration leaves the fake's own answer and no failures, as written."""
    worker = make_scenario_worker(question=A_QUESTION, seconds=1.5, answer=None, failures=())

    scripts = ScenarioScripts()

    scripts.install(a_scenario((worker,), None))

    assert scripts.durations == {A_QUESTION: 1.5}

    assert scripts.answers == {}

    assert scripts.failures == {}

    assert scripts.clarifications == {}


def test_installing_a_second_scenario_forgets_the_first() -> None:
    """One click after another must not leave the last scenario's durations in place."""
    first = make_scenario_worker(question=A_QUESTION, seconds=1.0, answer="first", failures=())

    second = make_scenario_worker(
        question=ANOTHER_QUESTION, seconds=2.0, answer="second", failures=()
    )

    scripts = ScenarioScripts()

    scripts.install(a_scenario((first,), None))

    scripts.install(a_scenario((second,), None))

    assert scripts.durations == {ANOTHER_QUESTION: 2.0}

    assert scripts.answers == {ANOTHER_QUESTION: "second"}


def test_a_scripted_decision_reaches_the_table_the_classifier_reads() -> None:
    """A line whose decision the scenario overrides is keyed by its own text, like the rest."""
    decision = make_scenario_decision(cost_class="deep", depends_on_text=None)

    message = make_scenario_message(
        at_ms=0,
        sender="alice",
        text=A_QUESTION,
        label=None,
        reply_to=None,
        clarify_with=None,
        decide_as=decision,
    )

    expectation = make_scenario_expectation(posts=1, events=(), absent_events=())

    scenario = make_demo_scenario(
        name="rush-hour",
        label="Rush hour",
        description="Written by a test.",
        point_at="Nothing.",
        users=("alice",),
        messages=(message,),
        workers=(),
        pinned_speed=None,
        expect=expectation,
    )

    scripts = ScenarioScripts()

    scripts.install(scenario)

    assert scripts.decisions == {A_QUESTION: decision}

    scripts.clear()

    assert scripts.decisions == {}


def test_clearing_leaves_an_unscripted_chat() -> None:
    """Reset hands back a chat where a typed question behaves as it does with no demo at all."""
    worker = make_scenario_worker(question=A_QUESTION, seconds=1.0, answer="x", failures=())

    scripts = ScenarioScripts()

    scripts.install(a_scenario((worker,), "unclear?"))

    scripts.clear()

    assert scripts.durations == {}

    assert scripts.answers == {}

    assert scripts.failures == {}

    assert scripts.clarifications == {}
