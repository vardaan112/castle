"""The numeric bounds the model port declares on a request's settings and a response's cost.

``max_tokens`` is ``gt=0`` and ``temperature`` is ``ge=0.0, le=1.0``, and a response's two token
counts are ``ge=0``. Nothing else in the suite refuses a value outside any of them, so dropping a
bound would leave the port accepting a call no provider would take: a zero-token budget, a
temperature of two, a response that claims it cost minus one token. The port is where a bad value
has to stop, because by the time one reaches a provider it is a live call and a bill.

The other direction, a bound made *tighter*, is already covered: ``tests/strategies.py`` draws
``max_tokens`` from one upwards and ``temperature`` across the whole closed range, so a bound that
excluded either edge fails the hash and round-trip properties instead.
"""

import pydantic
import pytest

from tests.builders import make_model_request, make_model_response, make_text_block

REFUSED_REQUEST_SETTINGS = [
    (0, 0.0),
    (1024, -0.25),
    (1024, 1.25),
]

REFUSED_TOKEN_COUNTS = [
    (-1, 7),
    (11, -1),
]


@pytest.mark.parametrize(("max_tokens", "temperature"), REFUSED_REQUEST_SETTINGS)
def test_a_request_refuses_a_budget_or_a_temperature_outside_its_bounds(
    max_tokens: int, temperature: float
) -> None:
    """A request no provider would accept must not be constructible in the first place.

    If this fails, ``ModelRequest`` has lost a bound and a worker can build a call that asks for no
    tokens at all, or for a temperature outside the range the provider documents.
    """
    with pytest.raises(pydantic.ValidationError):
        make_model_request(
            purpose="worker",
            model="claude-opus-5",
            system="answer in one line",
            messages=(),
            tools=(),
            tool_choice="auto",
            max_tokens=max_tokens,
            temperature=temperature,
        )


@pytest.mark.parametrize(("input_tokens", "output_tokens"), REFUSED_TOKEN_COUNTS)
def test_a_response_refuses_a_negative_token_count(input_tokens: int, output_tokens: int) -> None:
    """A recorded cost is a count, so a negative one is a corrupt recording, not a cheap call.

    If this fails, ``ModelResponse`` has lost a bound and a hand-edited or truncated recording can
    load with a negative cost, which any later accounting would add up.
    """
    answer_block = make_text_block(text="NVDA is up 1.4%")

    with pytest.raises(pydantic.ValidationError):
        make_model_response(
            stop_reason="end_turn",
            content=(answer_block,),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
