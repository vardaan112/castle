"""The model-backed intake runner: its retry budget, and the fallback it must never hide.

The retry count is pinned by giving the script more failures than the budget and counting the
calls, so "two retries" cannot drift into "about two". The fallback is pinned three ways at once
— the flag on the result, the counter on the runner and the warning line — because a fallback that
nobody can see is a user's amendment quietly becoming a new question.
"""

from datetime import UTC, datetime

import pytest
from pydantic import JsonValue

from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.model_scripted import ScriptedModel, ScriptStep
from chatagent.domain.chat_state import ChatState, empty
from chatagent.domain.decisions import MAX_STANDALONE_QUESTION_LENGTH, IntakeDecision
from chatagent.domain.fields import evolve
from chatagent.domain.ids import (
    MessageId,
    RequestId,
    make_chat_id,
    make_message_id,
    make_request_id,
    make_user_id,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import Request, RequestState
from chatagent.intake.classifier import (
    CANCEL_TARGETS_PROPERTY,
    CLASSIFY_TOOL_NAME,
    CancelCandidate,
    ClassifierConfig,
    RawDecision,
    build_classify_request,
    validate,
)
from chatagent.intake.runner import (
    FALLBACK_CONFIDENCE,
    FALLBACK_COST_CLASS,
    FALLBACK_KIND,
    MAX_MODEL_RETRIES,
    ModelIntakeRunner,
    ResolvedBurst,
    burst_text_of,
    fallback_decision_for,
)
from chatagent.ports.model import (
    BadRequestError,
    ModelError,
    ModelResponse,
    ModelTimeoutError,
    RateLimitedError,
    ServerError,
)
from tests.builders import (
    make_chat_message,
    make_model_response,
    make_request,
    make_request_spec,
    make_text_block,
    make_tool_use_block,
)

CHAT_ID = make_chat_id("chat-runner")

ALICE = make_user_id("alice")

BOB = make_user_id("bob")

BASE_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

SEED = 7

ONLY_REVISION = 1

FIRST_SEQ = 0

BURST_MESSAGE_ID = make_message_id("m-burst")

BURST_TEXT = "and what about MSFT?"

ALICE_REQUEST_ID = make_request_id("REQ-ALICE")

A_QUESTION = "what is the dividend yield on AAPL"

ANOTHER_QUESTION = "what is the max drawdown on NVDA since 2020"

SECOND_REQUEST_ID = make_request_id("REQ-ALICE-2")

NO_TARGET = "none"

DEFAULT_CONFIG = ClassifierConfig()

TOOL_USE_ID = "tu_classify"


def chat_message(
    *, text: str, sender: str, message_id: str, seq: int, reply_to: str | None = None
) -> ChatMessage:
    """Return one message of this module's chat.

    The defaults live here rather than in ``tests/builders.py``, which has none on purpose: this
    helper is read by one file, so nothing else can disagree with the fields it chooses.

    Args:
        text: What was said.
        sender: Who said it.
        message_id: Its platform id.
        seq: Its position in the chat.
        reply_to: What it replied to, or None.

    Returns:
        The message.
    """
    message = make_chat_message(
        message_id=message_id,
        chat_id=CHAT_ID,
        sender=sender,
        text=text,
        reply_to=reply_to,
        received_at=BASE_TIME,
        seq=seq,
    )

    return message


def alices_live_request() -> Request:
    """Return one running request of Alice's, so an amend has something to aim at.

    Returns:
        The request.
    """
    spec = make_request_spec(
        question=A_QUESTION, tickers=("AAPL",), as_of=BASE_TIME, cost_class="medium"
    )

    request = make_request(
        request_id=ALICE_REQUEST_ID,
        chat_id=CHAT_ID,
        requester=ALICE,
        origin_message_id="m-origin",
        seq=FIRST_SEQ,
        revision=ONLY_REVISION,
        spec=spec,
        state=RequestState.RUNNING,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    return request


def state_with(
    *, messages: tuple[ChatMessage, ...], requests: tuple[Request, ...] = ()
) -> ChatState:
    """Return the state these messages and requests add up to.

    Args:
        messages: The chat's messages, in arrival order.
        requests: The chat's requests, in creation order.

    Returns:
        The folded state.
    """
    message_index: dict[str, ChatMessage] = {}

    for one_message in messages:
        message_index[one_message.message_id] = one_message

    request_index: dict[str, Request] = {}

    request_order: list[str] = []

    for one_request in requests:
        request_index[one_request.request_id] = one_request

        request_order.append(one_request.request_id)

    built = evolve(
        empty(CHAT_ID),
        messages=message_index,
        requests=request_index,
        request_order=tuple(request_order),
    )

    return built


def one_message_state() -> ChatState:
    """Return a chat holding the single burst message every test here classifies.

    Returns:
        The state.
    """
    burst_message = chat_message(
        text=BURST_TEXT, sender=ALICE, message_id=BURST_MESSAGE_ID, seq=FIRST_SEQ
    )

    built = state_with(messages=(burst_message,))

    return built


def burst_ids() -> tuple[MessageId, ...]:
    """Return the burst every test classifies.

    Returns:
        The one message id.
    """
    return (BURST_MESSAGE_ID,)


def classify_reply(
    *,
    kind: str = "new",
    target_request_id: str = NO_TARGET,
    standalone_question: str = BURST_TEXT,
    confidence: str = "high",
    cost_class: str = "medium",
    cancel_targets: tuple[str, ...] | None = None,
) -> ModelResponse:
    """Return a reply that calls the classify tool with the values the schema asks for.

    Args:
        kind: What the model says the burst is.
        target_request_id: The request it aims at, or the no-target word.
        standalone_question: The rewrite it sends.
        confidence: How sure it says it is.
        cost_class: What it says the answer will cost.
        cancel_targets: The questions it says to cancel, when the call offered the field, or None
            for the ordinary reply that was never shown it.

    Returns:
        The response.
    """
    arguments: dict[str, JsonValue] = {
        "kind": kind,
        "target_request_id": target_request_id,
        "standalone_question": standalone_question,
        "tickers": [],
        "depends_on": [],
        "cost_class": cost_class,
        "confidence": confidence,
    }

    if cancel_targets is not None:
        arguments[CANCEL_TARGETS_PROPERTY] = list(cancel_targets)

    tool_call = make_tool_use_block(id=TOOL_USE_ID, name=CLASSIFY_TOOL_NAME, input=arguments)

    response = make_model_response(
        stop_reason="tool_use", content=(tool_call,), input_tokens=120, output_tokens=40
    )

    return response


def unreadable_reply() -> ModelResponse:
    """Return a reply with no classify tool call at all, which strict tool use should prevent.

    Returns:
        The response.
    """
    block = make_text_block(text="I'd rather not say")

    response = make_model_response(
        stop_reason="end_turn", content=(block,), input_tokens=11, output_tokens=5
    )

    return response


def runner_over(
    steps: list[ScriptStep], max_retries: int = MAX_MODEL_RETRIES
) -> tuple[ModelIntakeRunner, ScriptedModel]:
    """Return a runner over one script, and the script's model so a test can count the calls.

    Args:
        steps: What the model answers, one step per call.
        max_retries: The budget to build the runner with.

    Returns:
        The runner and its model.
    """
    model = ScriptedModel(steps)

    ids = SeededIdGen(SEED)

    runner = ModelIntakeRunner(model, ids, DEFAULT_CONFIG, max_retries=max_retries)

    return (runner, model)


async def test_one_answer_becomes_one_decision() -> None:
    """The happy path: one call, the model's own decision, and no fallback."""
    runner, model = runner_over([classify_reply()])

    state = one_message_state()

    resolved = await runner.run(state, burst_ids(), None)

    assert resolved.message_ids == burst_ids()

    assert decided(resolved).kind == "new"

    assert decided(resolved).standalone_question == BURST_TEXT

    assert resolved.fell_back is False

    assert resolved.attempts == 1

    assert resolved.model_call_id is not None

    assert len(model.calls) == 1

    assert runner.fallback_count == 0


async def test_the_request_is_the_one_the_classifier_builds() -> None:
    """The runner adds nothing of its own to the call part 5.1 specified."""
    runner, model = runner_over([classify_reply()])

    state = one_message_state()

    await runner.run(state, burst_ids(), None)

    burst_message = state.messages[BURST_MESSAGE_ID]

    expected = build_classify_request(state, (burst_message,), DEFAULT_CONFIG)

    assert model.calls[0] == expected

    assert model.calls[0].temperature == 0.0

    assert model.calls[0].purpose == "intake"


def decided(resolved: ResolvedBurst) -> IntakeDecision:
    """Return the decision one resolution carries, failing the test if it carries a question.

    ``ResolvedBurst.decision`` is an outcome, because the classifier may answer with a
    ``Clarify``. Every case below is about a decision, so narrowing once here keeps each of them
    reading as one assertion about one field.
    """
    outcome = resolved.decision

    assert isinstance(outcome, IntakeDecision), f"intake asked a question instead: {outcome}"

    return outcome


def replying_state() -> ChatState:
    """Return a chat where Alice has one live request and the burst is a reply to it.

    Returns:
        The state.
    """
    burst_message = chat_message(
        text=BURST_TEXT,
        sender=ALICE,
        message_id=BURST_MESSAGE_ID,
        seq=1,
        reply_to="m-origin",
    )

    built = state_with(messages=(burst_message,), requests=(alices_live_request(),))

    return built


async def test_the_hint_supplies_a_target_the_model_left_open() -> None:
    """An ``amend`` naming no target keeps the request the reply resolved, and only via the hint."""
    reply = classify_reply(kind="amend", target_request_id=NO_TARGET)

    runner, _ = runner_over([reply])

    resolved = await runner.run(replying_state(), burst_ids(), ALICE_REQUEST_ID)

    assert decided(resolved).kind == "amend"

    assert decided(resolved).target_request_id == ALICE_REQUEST_ID

    assert resolved.fell_back is False


async def test_the_same_reply_without_a_hint_becomes_a_new_request() -> None:
    """The other half of the hint: with nothing resolved there is nothing to amend."""
    reply = classify_reply(kind="amend", target_request_id=NO_TARGET)

    runner, _ = runner_over([reply])

    resolved = await runner.run(replying_state(), burst_ids(), None)

    assert decided(resolved).kind == "new"

    assert decided(resolved).target_request_id is None


async def test_a_target_the_model_names_itself_is_kept() -> None:
    """A model that repeats the id does not need the hint at all."""
    reply = classify_reply(kind="amend", target_request_id=ALICE_REQUEST_ID)

    runner, _ = runner_over([reply])

    resolved = await runner.run(replying_state(), burst_ids(), None)

    assert decided(resolved).kind == "amend"

    assert decided(resolved).target_request_id == ALICE_REQUEST_ID


@pytest.mark.parametrize("failures_before_success", [1, 2])
async def test_a_failure_inside_the_budget_is_retried(failures_before_success: int) -> None:
    """One or two failures are spent on retries and the answer is still the model's."""
    steps: list[ScriptStep] = []

    for _ in range(failures_before_success):
        steps.append(ServerError("the provider fell over"))

    steps.append(classify_reply())

    runner, model = runner_over(steps)

    resolved = await runner.run(one_message_state(), burst_ids(), None)

    assert resolved.fell_back is False

    assert resolved.attempts == failures_before_success + 1

    assert len(model.calls) == failures_before_success + 1

    assert runner.fallback_count == 0


async def test_the_budget_is_exactly_two_retries_and_not_about_two() -> None:
    """Four failures are scripted and exactly three calls are made, so the budget is the limit."""
    assert MAX_MODEL_RETRIES == 2

    steps: list[ScriptStep] = [
        ServerError("one"),
        ServerError("two"),
        ServerError("three"),
        ServerError("four"),
    ]

    runner, model = runner_over(steps)

    resolved = await runner.run(one_message_state(), burst_ids(), None)

    assert len(model.calls) == 3

    assert resolved.attempts == 3

    assert resolved.fell_back is True


async def test_an_exhausted_budget_falls_back_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The fallback is a low-confidence new request, flagged, counted and logged."""
    steps: list[ScriptStep] = [
        RateLimitedError(30.0),
        ServerError("still down"),
        ModelTimeoutError("too slow"),
    ]

    runner, model = runner_over(steps)

    with caplog.at_level("WARNING"):
        resolved = await runner.run(one_message_state(), burst_ids(), None)

    assert resolved.fell_back is True

    assert resolved.model_call_id is None

    assert decided(resolved).kind == FALLBACK_KIND

    assert decided(resolved).confidence == FALLBACK_CONFIDENCE

    assert decided(resolved).cost_class == FALLBACK_COST_CLASS

    assert decided(resolved).standalone_question == BURST_TEXT

    assert decided(resolved).target_request_id is None

    assert decided(resolved).depends_on == frozenset()

    assert len(model.calls) == 3

    assert runner.fallback_count == 1

    assert "intake fell back to a new request" in caplog.text

    assert "attempts=3" in caplog.text

    assert CHAT_ID in caplog.text


@pytest.mark.parametrize(
    "failure",
    [
        RateLimitedError(None),
        RateLimitedError(5.0),
        ServerError("down"),
        ModelTimeoutError("slow"),
        BadRequestError("refused"),
    ],
)
async def test_no_provider_failure_ever_reaches_the_actor(failure: ModelError) -> None:
    """The actor stops the chat if intake raises, so every error in the taxonomy ends as a flag."""
    steps: list[ScriptStep] = [failure, failure, failure]

    runner, _ = runner_over(steps)

    resolved = await runner.run(one_message_state(), burst_ids(), None)

    assert resolved.fell_back is True

    assert decided(resolved).kind == FALLBACK_KIND


async def test_a_reply_whose_shape_cannot_be_read_falls_back_at_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A reply with no tool call is not retried, and the call that made it is still recorded."""
    runner, model = runner_over([unreadable_reply(), classify_reply()])

    with caplog.at_level("WARNING"):
        resolved = await runner.run(one_message_state(), burst_ids(), None)

    assert resolved.fell_back is True

    assert resolved.model_call_id is not None

    assert resolved.attempts == 1

    assert len(model.calls) == 1

    assert runner.fallback_count == 1

    assert CLASSIFY_TOOL_NAME in caplog.text


async def test_a_burst_this_chat_holds_nothing_for_asks_the_model_nothing() -> None:
    """There is no question to classify, so no call is made and nothing is started."""
    runner, model = runner_over([])

    resolved = await runner.run(empty(CHAT_ID), burst_ids(), None)

    assert decided(resolved).kind == "chatter"

    assert resolved.fell_back is False

    assert resolved.attempts == 0

    assert resolved.model_call_id is None

    assert model.calls == ()


async def test_a_zero_budget_makes_one_call_and_then_falls_back() -> None:
    """The budget is a parameter, so a caller can switch retrying off and still get a decision."""
    runner, model = runner_over([ServerError("down"), classify_reply()], max_retries=0)

    resolved = await runner.run(one_message_state(), burst_ids(), None)

    assert len(model.calls) == 1

    assert resolved.attempts == 1

    assert resolved.fell_back is True


def test_a_negative_budget_is_refused() -> None:
    """A budget nobody could spend is a mistake at construction rather than at the first call."""
    model = ScriptedModel([])

    ids = SeededIdGen(SEED)

    with pytest.raises(ValueError, match="max_retries"):
        ModelIntakeRunner(model, ids, DEFAULT_CONFIG, max_retries=-1)


async def test_every_fallback_is_counted() -> None:
    """The counter is how a run reports that intake is degraded rather than merely unlucky."""
    steps: list[ScriptStep] = []

    for _ in range(6):
        steps.append(ServerError("down"))

    runner, _ = runner_over(steps)

    state = one_message_state()

    await runner.run(state, burst_ids(), None)

    await runner.run(state, burst_ids(), None)

    assert runner.fallback_count == 2


def test_the_runner_s_fallback_is_the_classifier_s_own() -> None:
    """Two copies of one shape drift, so this holds the runner's fallback to ``validate``'s.

    ``validate`` is total: a kind this build has never heard of is an illegal result, and part
    5.1's documented answer to every illegal result is a new request carrying the burst's words.
    """
    state = one_message_state()

    burst = (state.messages[BURST_MESSAGE_ID],)

    illegal = RawDecision(
        kind="not-a-kind",
        target_request_id=NO_TARGET,
        standalone_question="",
        tickers=(),
        depends_on=(),
        cost_class="medium",
        confidence="high",
        cancel_targets=(),
    )

    from_the_classifier = validate(illegal, state, burst, None)

    from_the_runner = fallback_decision_for(burst)

    assert from_the_runner == from_the_classifier


def test_the_fallback_question_is_the_whole_burst_joined_by_lines() -> None:
    """Every message of the burst is in the question, so nothing a member wrote is dropped."""
    first = chat_message(text="what about MSFT", sender=BOB, message_id="m-1", seq=0)

    second = chat_message(text="and over five years", sender=BOB, message_id="m-2", seq=1)

    text = burst_text_of((first, second))

    assert text == "what about MSFT\nand over five years"

    decision = fallback_decision_for((first, second))

    assert decision.standalone_question == text


def test_a_burst_longer_than_a_decision_may_carry_is_cut_rather_than_refused() -> None:
    """``IntakeDecision`` caps the question, so the fallback trims instead of raising."""
    long_text = "x" * (MAX_STANDALONE_QUESTION_LENGTH + 500)

    message = chat_message(text=long_text[:4000], sender=ALICE, message_id="m-long", seq=0)

    decision = fallback_decision_for((message, message))

    assert len(decision.standalone_question) == MAX_STANDALONE_QUESTION_LENGTH

    assert isinstance(decision, IntakeDecision)


async def test_the_runner_takes_its_three_arguments_in_the_protocol_s_order() -> None:
    """The actor calls ``run(state, message_ids, hint)`` positionally, so the order matters."""
    runner, _ = runner_over([classify_reply()])

    state = one_message_state()

    hint: RequestId | None = None

    resolved = await runner.run(state, burst_ids(), hint)

    assert resolved.message_ids == burst_ids()


def alices_second_live_request() -> Request:
    """Return a second running request of Alice's, so a cancel answer has two to choose between.

    Returns:
        The request.
    """
    spec = make_request_spec(
        question=ANOTHER_QUESTION, tickers=("NVDA",), as_of=BASE_TIME, cost_class="quick"
    )

    request = make_request(
        request_id=SECOND_REQUEST_ID,
        chat_id=CHAT_ID,
        requester=ALICE,
        origin_message_id="m-origin-2",
        seq=FIRST_SEQ + 1,
        revision=ONLY_REVISION,
        spec=spec,
        state=RequestState.RUNNING,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    return request


def two_live_requests_state() -> ChatState:
    """Return the chat a cancel clarification is answered in: two live questions of Alice's.

    Returns:
        The state.
    """
    burst_message = chat_message(
        text="the NVDA one", sender=ALICE, message_id=BURST_MESSAGE_ID, seq=FIRST_SEQ
    )

    built = state_with(
        messages=(burst_message,),
        requests=(alices_live_request(), alices_second_live_request()),
    )

    return built


def alices_candidates() -> tuple[CancelCandidate, ...]:
    """Return the candidates the actor would carry for Alice's two live questions.

    Returns:
        Both candidates, in arrival order.
    """
    first = CancelCandidate(request_id=ALICE_REQUEST_ID, short_text=A_QUESTION, entities=("AAPL",))

    second = CancelCandidate(
        request_id=SECOND_REQUEST_ID, short_text=ANOTHER_QUESTION, entities=("NVDA",)
    )

    candidates = (first, second)

    return candidates


async def test_the_candidates_reach_the_classify_call() -> None:
    """The actor's list is what the model is shown, so a runner that dropped it would ask blind."""
    runner, model = runner_over(
        [classify_reply(kind="cancel", cancel_targets=(SECOND_REQUEST_ID,))]
    )

    await runner.run(two_live_requests_state(), burst_ids(), None, alices_candidates())

    asked = model.calls[0]

    schema = asked.tools[0].input_schema

    assert isinstance(schema, dict)

    properties = schema["properties"]

    assert isinstance(properties, dict)

    assert CANCEL_TARGETS_PROPERTY in properties


async def test_the_cancel_an_answer_chose_comes_back_on_the_resolved_burst() -> None:
    """The decision names one request and the list names them all, so both are carried back."""
    runner, _ = runner_over(
        [
            classify_reply(
                kind="cancel",
                standalone_question="",
                cancel_targets=(SECOND_REQUEST_ID, ALICE_REQUEST_ID),
            )
        ]
    )

    resolved = await runner.run(two_live_requests_state(), burst_ids(), None, alices_candidates())

    assert resolved.cancel_targets == (SECOND_REQUEST_ID, ALICE_REQUEST_ID)

    assert decided(resolved).kind == "cancel"

    assert decided(resolved).target_request_id == SECOND_REQUEST_ID

    assert resolved.fell_back is False


async def test_a_burst_nobody_was_asked_about_cancels_nothing() -> None:
    """Every ordinary resolution has to come back with an empty list."""
    runner, model = runner_over([classify_reply()])

    resolved = await runner.run(one_message_state(), burst_ids(), None)

    assert resolved.cancel_targets == ()

    schema = model.calls[0].tools[0].input_schema

    assert isinstance(schema, dict)

    properties = schema["properties"]

    assert isinstance(properties, dict)

    assert CANCEL_TARGETS_PROPERTY not in properties


async def test_a_fallback_cancels_nothing_even_when_candidates_were_offered() -> None:
    """A reply nobody could read is not a reply anybody should cancel work on."""
    runner, _ = runner_over([unreadable_reply()])

    resolved = await runner.run(two_live_requests_state(), burst_ids(), None, alices_candidates())

    assert resolved.fell_back is True

    assert resolved.cancel_targets == ()

    assert decided(resolved).kind == FALLBACK_KIND
