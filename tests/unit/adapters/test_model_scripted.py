"""The scripted model: a test says what the model said, in order, and nothing is improvised.

Four things are pinned here, because each one is a way a scripted model can quietly stop being a
test double and start being a source of invented answers.

**Order.** Step *n* answers call *n*, whatever kind of step it is. An error step consumes its turn
like a response does, so a script that raises in the middle still lines up afterwards.

**Exhaustion.** A call past the end of the script raises. The alternative, repeating the last
answer, makes an over-eager worker look correct: it would loop twice and pass.

**The expectation.** The optional check runs on every request, before its step is served, and its
own failure is what reaches the caller. A check that only ran on the first call, or whose failure
was swallowed, would let a test assert on an answer to a question it never asked.

**The record.** Every request that arrives is kept, in arrival order, so a test can assert on what
the system asked rather than only on what it did with the answer.
"""

import pytest

from chatagent.adapters.model_scripted import (
    ExpectationFailedError,
    ScriptedModel,
    ScriptExhaustedError,
    ScriptStep,
)
from chatagent.ports.model import (
    BadRequestError,
    ModelClient,
    ModelRequest,
    ModelResponse,
    RateLimitedError,
    TextBlock,
)
from tests.builders import (
    make_model_message,
    make_model_request,
    make_model_response,
    make_text_block,
)

RETRY_AFTER_SECONDS = 1.5


class ExpectationRejectedError(Exception):
    """Raised by a test's expectation to show that its own failure reaches the caller."""


def request_asking(question: str) -> ModelRequest:
    """Return a request carrying one user question.

    Args:
        question: The text of the question.

    Returns:
        A request that differs from another only in that text.
    """
    question_block = make_text_block(text=question)

    question_message = make_model_message(role="user", content=(question_block,))

    request = make_model_request(
        purpose="worker",
        model="claude-opus-5",
        system="answer in one line",
        messages=(question_message,),
        tools=(),
        tool_choice="auto",
        max_tokens=256,
        temperature=0.0,
    )

    return request


def response_saying(answer: str) -> ModelResponse:
    """Return a response carrying one line of text.

    Args:
        answer: The text the model said.

    Returns:
        The response.
    """
    answer_block = make_text_block(text=answer)

    response = make_model_response(
        stop_reason="end_turn", content=(answer_block,), input_tokens=11, output_tokens=7
    )

    return response


def text_of(response: ModelResponse) -> str:
    """Return the text of a response's first block, which a test built as a text block.

    Args:
        response: The response to read.

    Returns:
        The text.
    """
    first_block = response.content[0]

    assert isinstance(first_block, TextBlock)

    block_text = first_block.text

    return block_text


def echo_the_question(request: ModelRequest) -> ModelResponse:
    """Return a response built from the request, which is what a callable step is for.

    Args:
        request: The call being answered.

    Returns:
        A response quoting the first block of the first message.
    """
    first_message = request.messages[0]

    first_block = first_message.content[0]

    quoted_text = f"you asked: {first_block!r}"

    response = response_saying(quoted_text)

    return response


async def test_a_scripted_model_is_a_model_client() -> None:
    """Whatever takes a ``ModelClient`` must accept this, or it is not a test double at all."""
    scripted = ScriptedModel(())

    assert isinstance(scripted, ModelClient)


async def test_responses_are_served_in_script_order() -> None:
    """Call one gets step one. A double that answered out of order would pass the wrong test."""
    first_response = response_saying("NVDA is up 1.4%")

    second_response = response_saying("AMD is down 0.3%")

    steps: tuple[ScriptStep, ...] = (first_response, second_response)

    scripted = ScriptedModel(steps)

    first_served = await scripted.create(request_asking("NVDA?"))

    second_served = await scripted.create(request_asking("AMD?"))

    assert first_served == first_response

    assert second_served == second_response


async def test_an_error_step_is_raised_as_itself() -> None:
    """A script says "fail here", and the failure is the very exception the script holds."""
    scripted_error = RateLimitedError(RETRY_AFTER_SECONDS)

    steps: tuple[ScriptStep, ...] = (scripted_error,)

    scripted = ScriptedModel(steps)

    with pytest.raises(RateLimitedError) as raised:
        await scripted.create(request_asking("NVDA?"))

    assert raised.value.retry_after == RETRY_AFTER_SECONDS


async def test_an_error_step_consumes_its_turn() -> None:
    """A raise in the middle of a script must not leave the rest of the script off by one."""
    scripted_error = BadRequestError("tool_choice names an unknown tool")

    later_response = response_saying("the answer after the failure")

    steps: tuple[ScriptStep, ...] = (scripted_error, later_response)

    scripted = ScriptedModel(steps)

    with pytest.raises(BadRequestError):
        await scripted.create(request_asking("first"))

    served = await scripted.create(request_asking("second"))

    assert served == later_response


async def test_a_callable_step_reads_the_request_it_is_answering() -> None:
    """A callable step is the one kind that can answer differently per request."""
    steps: tuple[ScriptStep, ...] = (echo_the_question,)

    scripted = ScriptedModel(steps)

    served = await scripted.create(request_asking("what is NVDA doing?"))

    served_text = text_of(served)

    assert "what is NVDA doing?" in served_text


async def test_a_script_mixing_all_three_kinds_of_step_keeps_its_order() -> None:
    """The three kinds share one sequence, so the order has to hold across the kinds."""
    first_response = response_saying("first")

    scripted_error = RateLimitedError(None)

    last_response = response_saying("last")

    steps: tuple[ScriptStep, ...] = (
        first_response,
        scripted_error,
        echo_the_question,
        last_response,
    )

    scripted = ScriptedModel(steps)

    first_served = await scripted.create(request_asking("one"))

    assert first_served == first_response

    with pytest.raises(RateLimitedError):
        await scripted.create(request_asking("two"))

    third_served = await scripted.create(request_asking("three"))

    third_text = text_of(third_served)

    assert "three" in third_text

    fourth_served = await scripted.create(request_asking("four"))

    assert fourth_served == last_response


async def test_every_request_is_recorded_in_arrival_order() -> None:
    """What the system asked is as much a test subject as what it did with the answer."""
    steps: tuple[ScriptStep, ...] = (response_saying("a"), response_saying("b"))

    scripted = ScriptedModel(steps)

    first_request = request_asking("first question")

    second_request = request_asking("second question")

    await scripted.create(first_request)

    await scripted.create(second_request)

    recorded_calls = list(scripted.calls)

    assert recorded_calls == [first_request, second_request]


async def test_a_call_past_the_end_of_the_script_raises_rather_than_repeating() -> None:
    """One call too many is a failing test, not the last answer served twice.

    A double that repeated its last answer would make a worker that looped twice look correct,
    which is the defect this adapter exists to catch.
    """
    steps: tuple[ScriptStep, ...] = (response_saying("the only answer"),)

    scripted = ScriptedModel(steps)

    await scripted.create(request_asking("first"))

    with pytest.raises(ScriptExhaustedError):
        await scripted.create(request_asking("second"))


async def test_an_exhausted_script_says_how_long_it_was_and_which_call_overran() -> None:
    """The message has to be readable without opening the test that wrote the script."""
    steps: tuple[ScriptStep, ...] = (response_saying("one"), response_saying("two"))

    scripted = ScriptedModel(steps)

    await scripted.create(request_asking("first"))

    await scripted.create(request_asking("second"))

    with pytest.raises(ScriptExhaustedError) as raised:
        await scripted.create(request_asking("third"))

    message = str(raised.value)

    assert "2" in message

    assert "3" in message


async def test_an_empty_script_refuses_its_first_call() -> None:
    """A script of no steps is exhausted from the start rather than answering once."""
    scripted = ScriptedModel(())

    with pytest.raises(ScriptExhaustedError):
        await scripted.create(request_asking("anything"))


async def test_a_request_past_the_end_of_the_script_is_still_recorded() -> None:
    """Every request the model receives is recorded, including the one that found no step.

    The request that overran is the one a developer most wants to see, because it is the call the
    script did not expect. Recording it is the reading taken of "records every request it
    receives": the overrunning request was received.
    """
    scripted = ScriptedModel(())

    overrunning_request = request_asking("the unexpected question")

    with pytest.raises(ScriptExhaustedError):
        await scripted.create(overrunning_request)

    recorded_calls = list(scripted.calls)

    assert recorded_calls == [overrunning_request]


async def test_the_expectation_runs_on_every_request() -> None:
    """A check that only saw the first call would let later calls ask anything at all."""
    seen_requests: list[ModelRequest] = []

    def record_the_request(request: ModelRequest) -> None:
        seen_requests.append(request)

    steps: tuple[ScriptStep, ...] = (response_saying("a"), response_saying("b"))

    scripted = ScriptedModel(steps, expectation=record_the_request)

    first_request = request_asking("first question")

    second_request = request_asking("second question")

    await scripted.create(first_request)

    await scripted.create(second_request)

    assert seen_requests == [first_request, second_request]


async def test_an_expectation_that_refuses_a_request_stops_the_call() -> None:
    """The expectation's own failure is what the caller sees, unwrapped and unswallowed.

    An expectation that raises is the reading taken of "checks each request": the adapter's own
    error taxonomy names ``ScriptExhaustedError`` and nothing for a failed expectation, so the
    check reports its own failure the way an assertion in a test does.
    """

    def refuse_everything(request: ModelRequest) -> None:
        refusal = ExpectationRejectedError(f"did not want purpose {request.purpose}")

        raise refusal

    steps: tuple[ScriptStep, ...] = (response_saying("never served"),)

    scripted = ScriptedModel(steps, expectation=refuse_everything)

    with pytest.raises(ExpectationRejectedError) as raised:
        await scripted.create(request_asking("anything"))

    assert "worker" in str(raised.value)


async def test_a_script_without_an_expectation_checks_nothing() -> None:
    """The expectation is optional, so a script given none serves every request it is handed."""
    only_response = response_saying("served anyway")

    steps: tuple[ScriptStep, ...] = (only_response,)

    scripted = ScriptedModel(steps)

    served = await scripted.create(request_asking("an unexamined question"))

    assert served == only_response


async def test_an_expectation_that_returns_false_stops_the_call() -> None:
    """A predicate style of expectation is supported as well as a raising one.

    The requirement says only that a script "optionally checks each request with an expectation
    callable", and both styles are natural in a test: an assertion that raises for itself, and a
    predicate that returns a verdict. The adapter supports both, so a suite written either way
    works — this pins the half the rest of this file does not use, because an unexercised branch
    under a gate-enforced 100% bar is a branch nobody has thought about.
    """

    def refuse_everything(request: ModelRequest) -> bool:
        verdict = False

        return verdict

    one_response = response_saying("never reached")

    scripted = ScriptedModel([one_response], expectation=refuse_everything)

    with pytest.raises(ExpectationFailedError):
        await scripted.create(request_asking("anything"))

    assert len(scripted.calls) == 1


async def test_a_rejected_request_leaves_its_step_for_the_next_call() -> None:
    """A rejection says nothing about the script, so the step it did not serve is still there.

    ``create`` records the request, then checks it, then serves a step, and the order is the whole
    claim: a rejected call consumes no step. If a rejection took one, a suite whose expectation
    caught one bad request would then fail on an exhausted script several calls later, and the
    developer would be told the script is too short rather than that one request was wrong.

    The message is pinned here too, because it is what a developer reads: it names which call was
    rejected and what the request was for, the way the exhaustion message names its own two
    numbers.
    """

    def refuse_the_unwanted_question(request: ModelRequest) -> bool:
        first_message = request.messages[0]

        first_block = first_message.content[0]

        assert isinstance(first_block, TextBlock)

        verdict = first_block.text != "unwanted"

        return verdict

    only_response = response_saying("the only answer")

    steps: tuple[ScriptStep, ...] = (only_response,)

    scripted = ScriptedModel(steps, expectation=refuse_the_unwanted_question)

    with pytest.raises(ExpectationFailedError) as raised:
        await scripted.create(request_asking("unwanted"))

    message = str(raised.value)

    assert "1" in message

    assert "worker" in message

    served = await scripted.create(request_asking("wanted"))

    assert served == only_response

    assert len(scripted.calls) == 2
