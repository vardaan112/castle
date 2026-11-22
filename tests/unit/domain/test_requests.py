"""Table-driven tests for RequestState, RequestSpec and Request."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from hypothesis import given
from pydantic import BaseModel, ValidationError

from chatagent.domain.requests import (
    MAX_QUESTION_LENGTH,
    MAX_TICKERS,
    TERMINAL_STATES,
    Request,
    RequestSpec,
    RequestState,
    is_terminal,
)
from tests.strategies import REQUEST_SPECS, REQUESTS

ArgumentBuilder = Callable[[], dict[str, Any]]

AS_OF = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)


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


def build_too_many_tickers() -> tuple[str, ...]:
    """Return one more unique ticker than a spec is allowed to name."""
    ticker_tuple = build_unique_tickers(MAX_TICKERS + 1)

    return ticker_tuple


def first_field_name_of(model_class: type[BaseModel]) -> str:
    """Return the name of the first declared field on a model."""
    for field_name in model_class.model_fields:
        return field_name

    missing_fields_message = "model has no fields"

    raise AssertionError(missing_fields_message)


TERMINAL_STATE_LIST = sorted(TERMINAL_STATES)

NON_TERMINAL_STATES = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
]


def build_request_spec_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for RequestSpec."""
    arguments: dict[str, Any] = {
        "question": "What is the NVDA price?",
        "tickers": ("NVDA", "AMD"),
        "as_of": AS_OF,
        "cost_class": "quick",
    }

    return arguments


def build_request_arguments() -> dict[str, Any]:
    """Return a valid keyword argument set for Request."""
    spec_arguments = build_request_spec_arguments()

    request_spec = RequestSpec(**spec_arguments)

    arguments: dict[str, Any] = {
        "request_id": "request-1",
        "chat_id": "chat-1",
        "requester": "alice",
        "origin_message_id": "message-1",
        "seq": 0,
        "revision": 1,
        "spec": request_spec,
        "state": RequestState.QUEUED,
        "depends_on": frozenset(),
        "replaces": None,
        "posted_revision": None,
    }

    return arguments


BAD_REQUEST_SPEC_CASES = [
    ("question", {"question": ""}),
    ("question", {"question": "q" * (MAX_QUESTION_LENGTH + 1)}),
    ("tickers", {"tickers": ("nvda",)}),
    ("tickers", {"tickers": ("TOOLONGTICKER",)}),
    ("tickers", {"tickers": ("NVDA", "NVDA")}),
    ("tickers", {"tickers": ("ABCDEFGHIJK",)}),
    ("tickers", {"tickers": ("n",)}),
    ("tickers", {"tickers": build_too_many_tickers()}),
    ("as_of", {"as_of": datetime(2026, 11, 21, 12, 0)}),
    ("cost_class", {"cost_class": "instant"}),
]

BAD_REQUEST_CASES = [
    ("depends_on", {"depends_on": frozenset(["request-1"])}),
    ("replaces", {"replaces": "request-1"}),
    ("posted_revision", {"posted_revision": 1}),
    ("posted_revision", {"state": RequestState.POSTED, "posted_revision": None}),
    ("posted_revision", {"state": RequestState.POSTED, "posted_revision": 2}),
    ("revision", {"revision": 0}),
    ("seq", {"seq": -1}),
]


def test_request_state_has_the_seven_spec_states() -> None:
    """The enum holds exactly the states spec section 4 defines."""
    state_values: list[str] = []

    for one_state in RequestState:
        state_values.append(one_state.value)

    expected_values = [
        "WAITING",
        "QUEUED",
        "RUNNING",
        "READY",
        "POSTED",
        "CANCELLED",
        "FAILED",
    ]

    assert state_values == expected_values


def test_terminal_states_are_posted_cancelled_and_failed() -> None:
    """POSTED, CANCELLED and FAILED are terminal and nothing else is."""
    expected_terminal = frozenset(
        [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED]
    )

    assert expected_terminal == TERMINAL_STATES


@pytest.mark.parametrize("state", TERMINAL_STATE_LIST)
def test_is_terminal_is_true_for_a_terminal_state(state: RequestState) -> None:
    """A terminal state reports itself as terminal."""
    assert is_terminal(state) is True


@pytest.mark.parametrize("state", NON_TERMINAL_STATES)
def test_is_terminal_is_false_for_a_live_state(state: RequestState) -> None:
    """A state a request can still leave is not terminal."""
    assert is_terminal(state) is False


def test_request_spec_accepts_a_valid_payload() -> None:
    """A well-formed spec keeps its tickers as a tuple, untouched."""
    arguments = build_request_spec_arguments()

    request_spec = RequestSpec(**arguments)

    assert request_spec.tickers == ("NVDA", "AMD")

    assert request_spec.as_of == AS_OF

    assert request_spec.cost_class == "quick"


@pytest.mark.parametrize(("field_name", "override"), BAD_REQUEST_SPEC_CASES)
def test_request_spec_rejects_bad_field(field_name: str, override: dict[str, Any]) -> None:
    """Each spec validator rejects its own bad case, and the error names the field."""
    arguments = build_request_spec_arguments()

    arguments.update(override)

    with pytest.raises(ValidationError, match=field_name):
        RequestSpec(**arguments)


def test_request_spec_question_limit_is_two_thousand_characters() -> None:
    """The spec limit is 2000: a question of exactly that length is kept, one more is refused."""
    arguments = build_request_spec_arguments()

    arguments["question"] = "q" * 2000

    request_spec = RequestSpec(**arguments)

    assert len(request_spec.question) == 2000

    arguments["question"] = "q" * 2001

    with pytest.raises(ValidationError, match="question"):
        RequestSpec(**arguments)


def test_request_spec_accepts_ten_tickers_and_rejects_eleven() -> None:
    """The spec limit is 10 tickers of up to 10 characters each, and 11 of either is refused."""
    arguments = build_request_spec_arguments()

    arguments["tickers"] = build_unique_tickers(10)

    request_spec = RequestSpec(**arguments)

    assert len(request_spec.tickers) == 10

    assert len(request_spec.tickers[0]) == 10

    arguments["tickers"] = build_unique_tickers(11)

    with pytest.raises(ValidationError, match="tickers"):
        RequestSpec(**arguments)


def test_request_accepts_a_valid_payload() -> None:
    """A well-formed request starts at revision one with no posted revision."""
    arguments = build_request_arguments()

    request = Request(**arguments)

    assert request.revision == 1

    assert request.posted_revision is None

    assert request.state == RequestState.QUEUED


def test_request_accepts_a_posted_payload() -> None:
    """A POSTED request carries the revision it was posted at."""
    arguments = build_request_arguments()

    arguments["state"] = RequestState.POSTED

    arguments["posted_revision"] = 1

    request = Request(**arguments)

    assert request.posted_revision == request.revision


def test_posted_request_without_a_posted_revision_says_it_is_missing() -> None:
    """The missing case and the mismatch case are different faults, so they read differently."""
    arguments = build_request_arguments()

    arguments["state"] = RequestState.POSTED

    arguments["posted_revision"] = None

    with pytest.raises(ValidationError, match="posted_revision must be set when state is POSTED"):
        Request(**arguments)


@pytest.mark.parametrize(("field_name", "override"), BAD_REQUEST_CASES)
def test_request_rejects_bad_field(field_name: str, override: dict[str, Any]) -> None:
    """Each request validator rejects its own bad case, and the error names the field."""
    arguments = build_request_arguments()

    arguments.update(override)

    with pytest.raises(ValidationError, match=field_name):
        Request(**arguments)


MODEL_ARGUMENT_BUILDERS = [
    (RequestSpec, build_request_spec_arguments),
    (Request, build_request_arguments),
]


@pytest.mark.parametrize(("model_class", "builder"), MODEL_ARGUMENT_BUILDERS)
def test_model_is_frozen_and_forbids_unknown_fields(
    model_class: type[BaseModel], builder: ArgumentBuilder
) -> None:
    """Both request models refuse mutation and refuse a field they do not declare."""
    arguments = builder()

    built_model = model_class(**arguments)

    first_field_name = first_field_name_of(model_class)

    with pytest.raises(ValidationError):
        setattr(built_model, first_field_name, "anything")

    arguments["surprise"] = "value"

    with pytest.raises(ValidationError, match="surprise"):
        model_class(**arguments)


@pytest.mark.parametrize(("model_class", "builder"), MODEL_ARGUMENT_BUILDERS)
def test_model_survives_a_json_round_trip(
    model_class: type[BaseModel], builder: ArgumentBuilder
) -> None:
    """Dumping to JSON mode and validating back returns an equal model."""
    arguments = builder()

    built_model = model_class(**arguments)

    dumped = built_model.model_dump(mode="json")

    rebuilt_model = model_class.model_validate(dumped)

    assert rebuilt_model == built_model


@given(REQUEST_SPECS)
def test_generated_request_spec_survives_a_json_round_trip(request_spec: RequestSpec) -> None:
    """Any generated spec round trips through JSON unchanged."""
    dumped = request_spec.model_dump(mode="json")

    rebuilt_spec = RequestSpec.model_validate(dumped)

    assert rebuilt_spec == request_spec


@given(REQUESTS)
def test_generated_request_survives_a_json_round_trip(request: Request) -> None:
    """Any generated request round trips through JSON unchanged."""
    dumped = request.model_dump(mode="json")

    rebuilt_request = Request.model_validate(dumped)

    assert rebuilt_request == request


@given(REQUESTS)
def test_generated_request_respects_the_posted_revision_rule(request: Request) -> None:
    """A generated request only carries a posted revision when it is POSTED."""
    state_is_posted = request.state == RequestState.POSTED

    if state_is_posted:
        assert request.posted_revision == request.revision
    else:
        assert request.posted_revision is None
