"""Table-driven tests for the IntakeDecision the intake step returns."""

from typing import Any, get_args

import pytest
from hypothesis import given
from pydantic import ValidationError

from chatagent.domain.decisions import (
    KINDS_REQUIRING_A_QUESTION,
    IntakeDecision,
    IntakeKind,
)
from tests.strategies import INTAKE_DECISIONS

KIND_VALUES = ["new", "amend", "cancel", "answer", "chatter"]

CONFIDENCE_VALUES = ["high", "low"]

COST_CLASS_VALUES = ["quick", "medium", "deep"]


def build_unique_tickers(count: int) -> tuple[str, ...]:
    """Return the requested number of unique tickers, each the full ten characters long."""
    ticker_list: list[str] = []

    for index in range(count):
        index_text = str(index)

        padded_text = index_text.rjust(9, "0")

        one_ticker = "T" + padded_text

        ticker_list.append(one_ticker)

    ticker_tuple = tuple(ticker_list)

    return ticker_tuple


def build_intake_decision_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for IntakeDecision."""
    arguments: dict[str, Any] = {
        "kind": "new",
        "target_request_id": None,
        "standalone_question": "What is the NVDA price?",
        "tickers": ("NVDA", "AMD"),
        "depends_on": frozenset(),
        "cost_class": "quick",
        "confidence": "high",
    }

    return arguments


BAD_INTAKE_DECISION_CASES = [
    ("kind", {"kind": "maybe"}),
    ("cost_class", {"cost_class": "instant"}),
    ("confidence", {"confidence": "medium"}),
    ("standalone_question", {"standalone_question": "q" * 2001}),
    ("tickers", {"tickers": ("nvda",)}),
    ("tickers", {"tickers": ("NVDA", "NVDA")}),
    ("tickers", {"tickers": ("ABCDEFGHIJK",)}),
    ("tickers", {"tickers": build_unique_tickers(11)}),
    ("target_request_id", {"target_request_id": "   "}),
    ("depends_on", {"depends_on": frozenset([" "])}),
]


def test_intake_decision_accepts_a_valid_payload() -> None:
    """A well-formed decision keeps its tickers as a tuple and its dependencies as a frozenset."""
    arguments = build_intake_decision_arguments()

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.kind == "new"

    assert intake_decision.target_request_id is None

    assert intake_decision.standalone_question == "What is the NVDA price?"

    assert intake_decision.tickers == ("NVDA", "AMD")

    assert intake_decision.depends_on == frozenset()

    assert intake_decision.cost_class == "quick"

    assert intake_decision.confidence == "high"


def test_intake_decision_accepts_an_empty_standalone_question() -> None:
    """A chatter decision asks nothing, so an empty standalone question is valid."""
    arguments = build_intake_decision_arguments()

    arguments["kind"] = "chatter"

    arguments["standalone_question"] = ""

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.standalone_question == ""


def test_intake_decision_accepts_no_tickers() -> None:
    """A decision that names no ticker keeps an empty tuple."""
    arguments = build_intake_decision_arguments()

    arguments["tickers"] = ()

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.tickers == ()


def test_intake_decision_accepts_a_target_and_dependencies() -> None:
    """An amend decision carries the request it targets and the requests it waits on."""
    arguments = build_intake_decision_arguments()

    arguments["kind"] = "amend"

    arguments["target_request_id"] = "request-1"

    arguments["depends_on"] = frozenset(["request-2", "request-3"])

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.target_request_id == "request-1"

    assert intake_decision.depends_on == frozenset(["request-2", "request-3"])


@pytest.mark.parametrize("kind", KIND_VALUES)
def test_intake_decision_accepts_every_kind(kind: str) -> None:
    """Each of the five classifier kinds is a legal decision."""
    arguments = build_intake_decision_arguments()

    arguments["kind"] = kind

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.kind == kind


@pytest.mark.parametrize("confidence", CONFIDENCE_VALUES)
def test_intake_decision_accepts_every_confidence(confidence: str) -> None:
    """Confidence is high or low and nothing else."""
    arguments = build_intake_decision_arguments()

    arguments["confidence"] = confidence

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.confidence == confidence


@pytest.mark.parametrize("cost_class", COST_CLASS_VALUES)
def test_intake_decision_accepts_every_cost_class(cost_class: str) -> None:
    """A decision carries the same three cost classes a request spec does."""
    arguments = build_intake_decision_arguments()

    arguments["cost_class"] = cost_class

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.cost_class == cost_class


@pytest.mark.parametrize(("field_name", "override"), BAD_INTAKE_DECISION_CASES)
def test_intake_decision_rejects_bad_field(field_name: str, override: dict[str, Any]) -> None:
    """Each decision validator rejects its own bad case, and the error names the field."""
    arguments = build_intake_decision_arguments()

    arguments.update(override)

    with pytest.raises(ValidationError, match=field_name):
        IntakeDecision(**arguments)


def test_intake_decision_question_limit_is_two_thousand_characters() -> None:
    """The limit is 2000: a question of exactly that length is kept, one more is refused."""
    arguments = build_intake_decision_arguments()

    arguments["standalone_question"] = "q" * 2000

    intake_decision = IntakeDecision(**arguments)

    assert len(intake_decision.standalone_question) == 2000

    arguments["standalone_question"] = "q" * 2001

    with pytest.raises(ValidationError, match="standalone_question"):
        IntakeDecision(**arguments)


def test_intake_decision_accepts_ten_tickers_and_rejects_eleven() -> None:
    """The limit is 10 tickers of up to 10 characters each, and 11 of either is refused."""
    arguments = build_intake_decision_arguments()

    arguments["tickers"] = build_unique_tickers(10)

    intake_decision = IntakeDecision(**arguments)

    assert len(intake_decision.tickers) == 10

    assert len(intake_decision.tickers[0]) == 10

    arguments["tickers"] = build_unique_tickers(11)

    with pytest.raises(ValidationError, match="tickers"):
        IntakeDecision(**arguments)


def test_intake_decision_is_frozen_and_forbids_unknown_fields() -> None:
    """A decision refuses mutation and refuses a field it does not declare."""
    arguments = build_intake_decision_arguments()

    intake_decision = IntakeDecision(**arguments)

    mutated_field_name = "kind"

    with pytest.raises(ValidationError):
        setattr(intake_decision, mutated_field_name, "amend")

    arguments["surprise"] = "value"

    with pytest.raises(ValidationError, match="surprise"):
        IntakeDecision(**arguments)


def test_intake_decision_survives_a_json_round_trip() -> None:
    """Dumping to JSON mode and validating back returns an equal decision."""
    arguments = build_intake_decision_arguments()

    intake_decision = IntakeDecision(**arguments)

    dumped = intake_decision.model_dump(mode="json")

    rebuilt_decision = IntakeDecision.model_validate(dumped)

    assert rebuilt_decision == intake_decision


@given(INTAKE_DECISIONS)
def test_generated_intake_decision_survives_a_json_round_trip(
    intake_decision: IntakeDecision,
) -> None:
    """Any generated decision round trips through JSON unchanged."""
    dumped = intake_decision.model_dump(mode="json")

    rebuilt_decision = IntakeDecision.model_validate(dumped)

    assert rebuilt_decision == intake_decision


KINDS_THAT_NEED_A_QUESTION = ["new", "amend"]

KINDS_THAT_DO_NOT = ["cancel", "answer", "chatter"]


@pytest.mark.parametrize("kind", KINDS_THAT_NEED_A_QUESTION)
def test_intake_decision_rejects_an_empty_question_for_a_kind_that_needs_one(kind: str) -> None:
    """A ``new`` and an ``amend`` both become a RequestSpec, whose question cannot be empty.

    Until this part the rule was reached only through the Hypothesis strategy, which drew the
    question independently of the kind and so produced the invalid pair by accident. The strategy
    now derives one from the other, as every cross-field rule in it does, which is what makes
    this an explicit test rather than a side effect of a generator.
    """
    arguments = build_intake_decision_arguments()

    arguments["kind"] = kind

    arguments["standalone_question"] = ""

    with pytest.raises(ValidationError, match="standalone_question"):
        IntakeDecision(**arguments)


@pytest.mark.parametrize("kind", KINDS_THAT_NEED_A_QUESTION)
def test_intake_decision_accepts_a_one_character_question_for_a_kind_that_needs_one(
    kind: str,
) -> None:
    """Emptiness is measured in characters, so a single space is a question as far as this goes."""
    arguments = build_intake_decision_arguments()

    arguments["kind"] = kind

    arguments["standalone_question"] = " "

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.standalone_question == " "


@pytest.mark.parametrize("kind", KINDS_THAT_DO_NOT)
def test_intake_decision_accepts_an_empty_question_for_every_other_kind(kind: str) -> None:
    """A cancel, an answer and a chatter burst ask nothing, so there is nothing to carry."""
    arguments = build_intake_decision_arguments()

    arguments["kind"] = kind

    arguments["standalone_question"] = ""

    intake_decision = IntakeDecision(**arguments)

    assert intake_decision.standalone_question == ""


def test_the_kinds_that_need_a_question_are_the_two_the_domain_names() -> None:
    """The two lists this file parametrizes over partition the five kinds, as the domain says."""
    required_kinds = sorted(KINDS_REQUIRING_A_QUESTION)

    assert required_kinds == sorted(KINDS_THAT_NEED_A_QUESTION)

    every_kind = sorted(KINDS_THAT_NEED_A_QUESTION + KINDS_THAT_DO_NOT)

    assert every_kind == sorted(get_args(IntakeKind))
