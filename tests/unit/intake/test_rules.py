"""The five deterministic intake rules: each rule, the order they run in, and what never happens.

Every rule gets a case that matches and one that falls through, each adjacent pair gets a case only
its own order settles, and normalisation is checked directly and through ``apply_rules``. The
states are scripted with ``evolve`` over ``chat_state.empty``, which names in one place the four
indexes a rule reads; the properties fold the real generators instead.

The property with teeth is that no rule touches a request its sender does not own. It runs over
both a scripted strategy, built to put two owners in one chat, and the folded histories, and the
two surveys beside them count what each really reached rather than trusting that it did.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.domain.chat_state import ChatState, OpenQuestion, empty, fold
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.fields import evolve
from chatagent.domain.ids import (
    RequestId,
    UserId,
    make_chat_id,
    make_message_id,
    make_request_id,
    make_user_id,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import Request, RequestState, is_terminal
from chatagent.intake.rules import (
    BARE_REFERENCE_LEADS,
    BARE_REFERENCE_PHRASES,
    CANCEL_WHICH_QUESTION,
    DEFAULT_BOT_HANDLE,
    DEFAULT_BURST_WINDOW_MS,
    DEFAULT_MAX_BURST_MESSAGES,
    DEFAULT_MAX_BURST_WINDOW_MS,
    DEFAULT_REQUIRE_MENTION,
    DEFAULT_STOP_PHRASES,
    IntakeConfig,
    NeedsModel,
    RuleClarify,
    RuleDecided,
    RuleOutcome,
    apply_rules,
    bare_reference_forms,
    normalised_text,
    text_is_a_bare_reference,
)
from tests.builders import make_chat_message, make_request, make_request_spec
from tests.conftest import slow_property
from tests.histories import CHAT_HISTORIES, CHAT_USER_ID_VALUES, ChatHistory

CHAT_ID = make_chat_id("chat-1")

ALICE = make_user_id("alice")

BOB = make_user_id("bob")

BASE_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

QUESTION_WINDOW = timedelta(minutes=5)

A_QUESTION = "what is the dividend yield on AAPL"

ONLY_REVISION = 1

BURST_MESSAGE_ID = "BURST-1"
"""An id the history generators cannot draw, since their alphabet carries no capitals."""

SECOND_BURST_MESSAGE_ID = "BURST-2"

UNKNOWN_MESSAGE_ID = "NOT-IN-THIS-CHAT"

FULL_ANSWER_POST_KEY = "r-1:1:full"

OUR_ANSWER_MESSAGE_ID = "bot-1"

ACK_POST_KEY = "r-1:ack"

OUR_ACK_MESSAGE_ID = "bot-2"

DEFAULT_CONFIG = IntakeConfig()

MENTION_CONFIG = IntakeConfig(require_mention=True)

LIVE_STATES = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
]

TERMINAL_STATES = [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED]

ALL_REQUEST_STATES = list(RequestState)

PLAIN_STATEMENT = "that was the one i meant"

EMBEDDED_STOP_PHRASES = [
    "don't stop",
    "stop loss on NVDA?",
    "never mind the gap, what is AAPL doing",
    "nevermind that, i still want the number",
    "nvm i found it, but what about MSFT",
    "cancel my order on NVDA",
    "please stop the clock when you answer",
    "cancel that trade for me",
    "forget it i will ask again later",
]


def chat_message(
    *,
    text: str,
    sender: UserId = ALICE,
    message_id: str = BURST_MESSAGE_ID,
    reply_to: str | None = None,
) -> ChatMessage:
    """Return one message of a burst, with the fields no rule reads left fixed."""
    built_message = make_chat_message(
        message_id=message_id,
        chat_id=CHAT_ID,
        sender=sender,
        text=text,
        reply_to=reply_to,
        received_at=BASE_TIME,
        seq=0,
    )

    return built_message


def burst_of(
    text: str, *, sender: UserId = ALICE, reply_to: str | None = None
) -> tuple[ChatMessage, ...]:
    """Return a one-message burst, which is what most rules are about."""
    one_message = chat_message(text=text, sender=sender, reply_to=reply_to)

    burst = (one_message,)

    return burst


def request_of(
    *,
    request_id: str,
    requester: UserId,
    state: RequestState = RequestState.RUNNING,
    seq: int = 0,
) -> Request:
    """Return one request of a chat, with its origin message named after it.

    A POSTED request carries its posted revision, because ``Request`` refuses one without it and
    refuses one with it in any other state.
    """
    built_spec = make_request_spec(
        question=A_QUESTION, tickers=("AAPL",), as_of=BASE_TIME, cost_class="quick"
    )

    posted_revision = None

    if state == RequestState.POSTED:
        posted_revision = ONLY_REVISION

    built_request = make_request(
        request_id=request_id,
        chat_id=CHAT_ID,
        requester=requester,
        origin_message_id=f"origin-{request_id}",
        seq=seq,
        revision=ONLY_REVISION,
        spec=built_spec,
        state=state,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=posted_revision,
        active_workers=frozenset(),
    )

    return built_request


def open_question_about(request_id: str | None) -> OpenQuestion:
    """Return one unanswered clarifying question, about a request or about nothing in particular."""
    about_request: RequestId | None = None

    if request_id is not None:
        about_request = make_request_id(request_id)

    asked_about = (make_message_id(BURST_MESSAGE_ID),)

    built_question = OpenQuestion(
        request_id=about_request,
        message_ids=asked_about,
        about="question",
        asked_at=BASE_TIME,
        expires_at=BASE_TIME + QUESTION_WINDOW,
    )

    return built_question


def scripted_state(
    *,
    requests: tuple[Request, ...] = (),
    open_questions: tuple[tuple[UserId, OpenQuestion], ...] = (),
    bot_messages: tuple[tuple[str, str], ...] = (),
    post_requests: tuple[tuple[str, str | None], ...] = (),
) -> ChatState:
    """Return the state these four indexes add up to, with the requests taken as the arrival order.

    The defaults carry no values at all, so each test names only the index its own rule turns on.
    The no-default rule in ``CLAUDE.md`` is about ``tests/builders.py``, whose job is to stop
    several files disagreeing about one model's field list; this helper lives in the only file
    that calls it.
    """
    request_index: dict[str, Request] = {}

    request_order: list[str] = []

    for one_request in requests:
        request_index[one_request.request_id] = one_request

        request_order.append(one_request.request_id)

    question_index: dict[str, OpenQuestion] = {}

    for one_pair in open_questions:
        question_index[one_pair[0]] = one_pair[1]

    bot_message_index: dict[str, str] = {}

    for one_message_pair in bot_messages:
        bot_message_index[one_message_pair[0]] = one_message_pair[1]

    post_request_index: dict[str, str | None] = {}

    for one_post_pair in post_requests:
        post_request_index[one_post_pair[0]] = one_post_pair[1]

    built_state = evolve(
        empty(CHAT_ID),
        requests=request_index,
        request_order=tuple(request_order),
        open_questions=question_index,
        bot_messages=bot_message_index,
        post_requests=post_request_index,
    )

    return built_state


def state_with_our_answer_to(request: Request) -> ChatState:
    """Return a state in which the bot has posted one answer to one request."""
    built_state = scripted_state(
        requests=(request,),
        bot_messages=((OUR_ANSWER_MESSAGE_ID, FULL_ANSWER_POST_KEY),),
        post_requests=((FULL_ANSWER_POST_KEY, request.request_id),),
    )

    return built_state


def decision_of(outcome: RuleOutcome) -> IntakeDecision:
    """Return the decision a rule made, failing when the burst was referred to the model instead."""
    assert isinstance(outcome, RuleDecided), f"expected a rule to decide, got {outcome}"

    return outcome.decision


def hint_of(outcome: RuleOutcome) -> RequestId | None:
    """Return the hint a referral carries, failing when a rule decided instead."""
    assert isinstance(outcome, NeedsModel), f"expected a referral to the model, got {outcome}"

    return outcome.target_hint


def question_of(outcome: RuleOutcome) -> str:
    """Return the question a rule put back, failing when it decided or referred instead."""
    assert isinstance(outcome, RuleClarify), f"expected a question to the sender, got {outcome}"

    return outcome.question_text


def run_property(decorated: object) -> None:
    """Run one ``@given`` property to completion.

    A ``@given``-decorated function is an ordinary callable that takes no arguments and spends its
    whole example budget when called, which is what lets a survey measure across every example and
    then assert once. pyright reads the undecorated signature, so the call goes through here, as it
    does in ``tests/unit/domain/test_generator_coverage.py``.
    """
    runnable = cast(Callable[[], None], decorated)

    runnable()


def test_the_config_defaults_are_the_ones_the_spec_names() -> None:
    config = IntakeConfig()

    assert config.bot_handle == "@castle"

    assert config.require_mention is False

    assert config.stop_phrases == (
        "never mind",
        "nevermind",
        "nvm",
        "cancel",
        "stop",
        "cancel that",
        "forget it",
    )

    assert config.burst_window_ms == 600

    assert config.max_burst_window_ms == 3000

    assert config.max_burst_messages == 20


def test_the_config_constants_and_the_field_defaults_agree() -> None:
    config = IntakeConfig()

    assert config.bot_handle == DEFAULT_BOT_HANDLE

    assert config.require_mention == DEFAULT_REQUIRE_MENTION

    assert config.stop_phrases == DEFAULT_STOP_PHRASES

    assert config.burst_window_ms == DEFAULT_BURST_WINDOW_MS

    assert config.max_burst_window_ms == DEFAULT_MAX_BURST_WINDOW_MS

    assert config.max_burst_messages == DEFAULT_MAX_BURST_MESSAGES


def test_the_config_cannot_be_changed_after_it_is_built() -> None:
    config = IntakeConfig()

    with pytest.raises(AttributeError):
        config.require_mention = True  # pyright: ignore[reportAttributeAccessIssue]


def test_the_config_refuses_a_field_it_does_not_declare() -> None:
    with pytest.raises(TypeError):
        IntakeConfig(bot_handel="@castle")  # pyright: ignore[reportCallIssue]


def test_the_config_refuses_an_empty_handle() -> None:
    with pytest.raises(ValueError, match="bot_handle must not be empty"):
        IntakeConfig(bot_handle="")


@pytest.mark.parametrize("phrase", ["Cancel", " cancel", "cancel!", "cancel "])
def test_the_config_refuses_a_stop_phrase_that_would_match_nothing(phrase: str) -> None:
    with pytest.raises(ValueError, match="is not normalised"):
        IntakeConfig(stop_phrases=(phrase,))


@pytest.mark.parametrize("phrase", ["", "   ", "!!!"])
def test_the_config_refuses_a_stop_phrase_that_normalises_to_nothing(phrase: str) -> None:
    with pytest.raises(ValueError, match="must not be empty once normalised"):
        IntakeConfig(stop_phrases=(phrase,))


def test_a_config_with_no_stop_phrases_is_allowed() -> None:
    config = IntakeConfig(stop_phrases=())

    assert config.stop_phrases == ()


def test_an_empty_burst_is_a_caller_mistake_rather_than_a_decision() -> None:
    state = scripted_state()

    with pytest.raises(ValueError, match="at least one message"):
        apply_rules(state, (), DEFAULT_CONFIG)


NORMALISATION_CASES = [
    ("stop", "stop"),
    ("STOP", "stop"),
    ("Never Mind", "never mind"),
    ("  cancel  ", "cancel"),
    ("stop!!", "stop"),
    ("cancel .", "cancel"),
    ("nvm?!", "nvm"),
    ("forget it…", "forget it"),
    ("nvm\n", "nvm"),
    ("...stop", "...stop"),
    ("!!!", ""),
    ("stop loss", "stop loss"),
]


@pytest.mark.parametrize(("raw", "expected"), NORMALISATION_CASES)
def test_normalisation_lowercases_and_trims_only_the_end(raw: str, expected: str) -> None:
    normalised = normalised_text(raw)

    assert normalised == expected


CANCELLING_FORMS = ["cancel", "CANCEL", "  cancel  ", "Cancel.", "stop!!", "nvm", "Never Mind!"]


@pytest.mark.parametrize("text", CANCELLING_FORMS)
def test_every_normalising_form_of_a_stop_phrase_still_cancels(text: str) -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    outcome = apply_rules(state, burst_of(text), DEFAULT_CONFIG)

    decision = decision_of(outcome)

    assert decision.kind == "cancel"

    assert decision.target_request_id == "r-1"


NON_CANCELLING_FORMS = ["...stop", "stopp", "cancelled", "stop stop", "sto p", "cancel it"]


@pytest.mark.parametrize("text", NON_CANCELLING_FORMS)
def test_a_form_that_is_not_the_whole_phrase_never_cancels(text: str) -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    outcome = apply_rules(state, burst_of(text), DEFAULT_CONFIG)

    assert hint_of(outcome) is None


@pytest.mark.parametrize("text", EMBEDDED_STOP_PHRASES)
def test_a_stop_phrase_inside_a_longer_sentence_never_cancels(text: str) -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    outcome = apply_rules(state, burst_of(text), DEFAULT_CONFIG)

    assert isinstance(outcome, NeedsModel), f"{text!r} was settled by a rule: {outcome}"

    assert outcome.target_hint is None


def test_a_stop_phrase_in_an_earlier_message_of_the_burst_does_not_cancel() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    first_message = chat_message(text="cancel", message_id=BURST_MESSAGE_ID)

    second_message = chat_message(text="actually what is the yield", message_id="BURST-2")

    outcome = apply_rules(state, (first_message, second_message), DEFAULT_CONFIG)

    assert hint_of(outcome) is None


def test_a_stop_phrase_as_the_last_message_of_a_burst_cancels() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    first_message = chat_message(text="actually what is the yield", message_id=BURST_MESSAGE_ID)

    second_message = chat_message(text="nvm", message_id=SECOND_BURST_MESSAGE_ID)

    outcome = apply_rules(state, (first_message, second_message), DEFAULT_CONFIG)

    decision = decision_of(outcome)

    assert decision.kind == "cancel"

    assert decision.target_request_id == "r-1"


def test_a_rule_made_decision_invents_nothing() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    outcome = apply_rules(state, burst_of("cancel"), DEFAULT_CONFIG)

    decision = decision_of(outcome)

    assert decision.standalone_question == ""

    assert decision.tickers == ()

    assert decision.depends_on == frozenset()

    assert decision.cost_class == "quick"

    assert decision.confidence == "high"


def test_rule_1_hints_the_request_a_reply_to_our_answer_points_at() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = state_with_our_answer_to(request)

    burst = burst_of("what about the downside", reply_to=OUR_ANSWER_MESSAGE_ID)

    outcome = apply_rules(state, burst, DEFAULT_CONFIG)

    assert hint_of(outcome) == "r-1"


def test_rule_1_cancels_the_request_a_reply_carrying_a_stop_phrase_points_at() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = state_with_our_answer_to(request)

    burst = burst_of("never mind", reply_to=OUR_ANSWER_MESSAGE_ID)

    decision = decision_of(apply_rules(state, burst, DEFAULT_CONFIG))

    assert decision.kind == "cancel"

    assert decision.target_request_id == "r-1"


def test_rule_1_resolves_a_reply_to_the_message_a_request_came_from() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    burst = burst_of("what about the downside", reply_to="origin-r-1")

    outcome = apply_rules(state, burst, DEFAULT_CONFIG)

    assert hint_of(outcome) == "r-1"


def test_rule_1_falls_through_when_the_quoted_message_resolves_to_nothing() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    burst = burst_of("what about the downside", reply_to=UNKNOWN_MESSAGE_ID)

    outcome = apply_rules(state, burst, DEFAULT_CONFIG)

    assert hint_of(outcome) is None


def test_rule_1_falls_through_when_our_own_post_answered_no_single_request() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(
        requests=(request,),
        bot_messages=((OUR_ACK_MESSAGE_ID, ACK_POST_KEY),),
        post_requests=((ACK_POST_KEY, None),),
    )

    burst = burst_of("what about the downside", reply_to=OUR_ACK_MESSAGE_ID)

    outcome = apply_rules(state, burst, DEFAULT_CONFIG)

    assert hint_of(outcome) is None


@pytest.mark.parametrize("state_value", TERMINAL_STATES)
def test_rule_1_falls_through_when_the_target_has_already_finished(
    state_value: RequestState,
) -> None:
    request = request_of(request_id="r-1", requester=ALICE, state=state_value)

    state = state_with_our_answer_to(request)

    burst = burst_of("what about the downside", reply_to=OUR_ANSWER_MESSAGE_ID)

    outcome = apply_rules(state, burst, DEFAULT_CONFIG)

    assert hint_of(outcome) is None


def test_rule_1_falls_through_when_the_target_belongs_to_someone_else() -> None:
    request = request_of(request_id="r-1", requester=BOB)

    state = state_with_our_answer_to(request)

    burst = burst_of("what about the downside", sender=ALICE, reply_to=OUR_ANSWER_MESSAGE_ID)

    outcome = apply_rules(state, burst, DEFAULT_CONFIG)

    assert hint_of(outcome) is None


def test_a_stop_phrase_replying_to_someone_elses_request_never_cancels_it() -> None:
    bobs_request = request_of(request_id="r-1", requester=BOB)

    state = state_with_our_answer_to(bobs_request)

    burst = burst_of("cancel", sender=ALICE, reply_to=OUR_ANSWER_MESSAGE_ID)

    decision = decision_of(apply_rules(state, burst, DEFAULT_CONFIG))

    assert decision.kind == "chatter"

    assert decision.target_request_id is None


@pytest.mark.parametrize("state_value", LIVE_STATES)
def test_rule_2_cancels_the_senders_only_live_request(state_value: RequestState) -> None:
    request = request_of(request_id="r-1", requester=ALICE, state=state_value)

    state = scripted_state(requests=(request,))

    decision = decision_of(apply_rules(state, burst_of("cancel"), DEFAULT_CONFIG))

    assert decision.kind == "cancel"

    assert decision.target_request_id == "r-1"


def test_rule_2_reads_a_stop_phrase_with_no_live_request_as_chatter() -> None:
    finished_request = request_of(request_id="r-1", requester=ALICE, state=RequestState.POSTED)

    state = scripted_state(requests=(finished_request,))

    decision = decision_of(apply_rules(state, burst_of("stop"), DEFAULT_CONFIG))

    assert decision.kind == "chatter"

    assert decision.target_request_id is None


def test_rule_2_counts_only_the_senders_own_requests() -> None:
    bobs_request = request_of(request_id="r-1", requester=BOB, seq=0)

    state = scripted_state(requests=(bobs_request,))

    decision = decision_of(apply_rules(state, burst_of("cancel", sender=ALICE), DEFAULT_CONFIG))

    assert decision.kind == "chatter"

    assert decision.target_request_id is None


def test_rule_2_asks_which_request_an_ambiguous_stop_phrase_means() -> None:
    first_request = request_of(request_id="r-1", requester=ALICE, seq=0)

    second_request = request_of(request_id="r-2", requester=ALICE, seq=1)

    state = scripted_state(requests=(first_request, second_request))

    outcome = apply_rules(state, burst_of("cancel"), DEFAULT_CONFIG)

    assert question_of(outcome) == CANCEL_WHICH_QUESTION


def test_rule_2_cancels_nothing_while_the_sender_has_not_said_which() -> None:
    first_request = request_of(request_id="r-1", requester=ALICE, seq=0)

    second_request = request_of(request_id="r-2", requester=ALICE, seq=1)

    third_request = request_of(request_id="r-3", requester=ALICE, seq=2)

    state = scripted_state(requests=(first_request, second_request, third_request))

    outcome = apply_rules(state, burst_of("never mind"), DEFAULT_CONFIG)

    assert not isinstance(outcome, RuleDecided)

    assert not isinstance(outcome, NeedsModel)


def test_rule_2_asks_rather_than_guessing_when_only_one_request_is_the_sender_s() -> None:
    sender_first = request_of(request_id="r-1", requester=ALICE, seq=0)

    sender_second = request_of(request_id="r-2", requester=ALICE, seq=1)

    somebody_else = request_of(request_id="r-3", requester=BOB, seq=2)

    state = scripted_state(requests=(sender_first, sender_second, somebody_else))

    outcome = apply_rules(state, burst_of("stop"), DEFAULT_CONFIG)

    assert question_of(outcome) == CANCEL_WHICH_QUESTION


def test_rule_2_falls_through_when_the_text_is_not_a_stop_phrase() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    outcome = apply_rules(state, burst_of("what is the yield"), DEFAULT_CONFIG)

    assert hint_of(outcome) is None


def test_rule_3_reads_a_burst_from_a_sender_we_asked_as_the_answer() -> None:
    state = scripted_state(open_questions=((ALICE, open_question_about("r-1")),))

    decision = decision_of(apply_rules(state, burst_of(PLAIN_STATEMENT), DEFAULT_CONFIG))

    assert decision.kind == "answer"

    assert decision.target_request_id == "r-1"


def test_rule_3_answers_a_question_that_names_no_request_with_no_target() -> None:
    state = scripted_state(open_questions=((ALICE, open_question_about(None)),))

    decision = decision_of(apply_rules(state, burst_of(PLAIN_STATEMENT), DEFAULT_CONFIG))

    assert decision.kind == "answer"

    assert decision.target_request_id is None


def test_rule_3_falls_through_when_the_question_was_put_to_someone_else() -> None:
    state = scripted_state(open_questions=((BOB, open_question_about("r-1")),))

    outcome = apply_rules(state, burst_of(PLAIN_STATEMENT, sender=ALICE), DEFAULT_CONFIG)

    assert hint_of(outcome) is None


def test_rule_4_ignores_an_unmentioned_statement_when_a_mention_is_required() -> None:
    state = scripted_state()

    decision = decision_of(apply_rules(state, burst_of(PLAIN_STATEMENT), MENTION_CONFIG))

    assert decision.kind == "chatter"

    assert decision.target_request_id is None


def test_rule_4_falls_through_when_a_mention_is_not_required() -> None:
    state = scripted_state()

    outcome = apply_rules(state, burst_of(PLAIN_STATEMENT), DEFAULT_CONFIG)

    assert hint_of(outcome) is None


@pytest.mark.parametrize("text", ["@castle have a look", "@CASTLE have a look"])
def test_rule_4_falls_through_when_the_burst_names_the_bot(text: str) -> None:
    state = scripted_state()

    outcome = apply_rules(state, burst_of(text), MENTION_CONFIG)

    assert hint_of(outcome) is None


def test_rule_4_falls_through_when_the_burst_asks_a_question() -> None:
    state = scripted_state()

    outcome = apply_rules(state, burst_of("anyone know the yield?"), MENTION_CONFIG)

    assert hint_of(outcome) is None


def test_rule_4_falls_through_when_the_sender_already_has_a_live_request() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(requests=(request,))

    outcome = apply_rules(state, burst_of(PLAIN_STATEMENT), MENTION_CONFIG)

    assert hint_of(outcome) is None


def test_rule_4_reads_the_whole_burst_and_not_only_its_last_message() -> None:
    state = scripted_state()

    first_message = chat_message(text="@castle one moment", message_id=BURST_MESSAGE_ID)

    second_message = chat_message(text=PLAIN_STATEMENT, message_id=SECOND_BURST_MESSAGE_ID)

    outcome = apply_rules(state, (first_message, second_message), MENTION_CONFIG)

    assert hint_of(outcome) is None


def test_rule_4_counts_a_live_request_of_the_senders_own_only() -> None:
    bobs_request = request_of(request_id="r-1", requester=BOB)

    state = scripted_state(requests=(bobs_request,))

    decision = decision_of(apply_rules(state, burst_of(PLAIN_STATEMENT), MENTION_CONFIG))

    assert decision.kind == "chatter"


def test_rule_5_refers_an_ordinary_question_to_the_model() -> None:
    state = scripted_state()

    outcome = apply_rules(state, burst_of("what is the yield on AAPL?"), DEFAULT_CONFIG)

    assert hint_of(outcome) is None


def test_rule_1_beats_rule_2_by_naming_the_request_the_reply_pointed_at() -> None:
    first_request = request_of(request_id="r-1", requester=ALICE, seq=0)

    second_request = request_of(request_id="r-2", requester=ALICE, seq=1)

    state = scripted_state(
        requests=(first_request, second_request),
        bot_messages=((OUR_ANSWER_MESSAGE_ID, FULL_ANSWER_POST_KEY),),
        post_requests=((FULL_ANSWER_POST_KEY, "r-1"),),
    )

    ambiguous_outcome = apply_rules(state, burst_of("cancel"), DEFAULT_CONFIG)

    assert question_of(ambiguous_outcome) == CANCEL_WHICH_QUESTION

    replying_burst = burst_of("cancel", reply_to=OUR_ANSWER_MESSAGE_ID)

    decision = decision_of(apply_rules(state, replying_burst, DEFAULT_CONFIG))

    assert decision.kind == "cancel"

    assert decision.target_request_id == "r-1"


def test_rule_2_beats_rule_3_by_cancelling_rather_than_answering() -> None:
    request = request_of(request_id="r-1", requester=ALICE)

    state = scripted_state(
        requests=(request,), open_questions=((ALICE, open_question_about("r-1")),)
    )

    decision = decision_of(apply_rules(state, burst_of("cancel"), DEFAULT_CONFIG))

    assert decision.kind == "cancel"

    assert decision.target_request_id == "r-1"


def test_rule_3_beats_rule_4_by_answering_rather_than_ignoring() -> None:
    state = scripted_state(open_questions=((ALICE, open_question_about("r-1")),))

    decision = decision_of(apply_rules(state, burst_of(PLAIN_STATEMENT), MENTION_CONFIG))

    assert decision.kind == "answer"

    assert decision.target_request_id == "r-1"


def test_rule_4_beats_rule_5_only_for_a_burst_aimed_at_no_one() -> None:
    state = scripted_state()

    ignored = decision_of(apply_rules(state, burst_of(PLAIN_STATEMENT), MENTION_CONFIG))

    assert ignored.kind == "chatter"

    asking_burst = burst_of(f"{PLAIN_STATEMENT}?")

    referred = apply_rules(state, asking_burst, MENTION_CONFIG)

    assert hint_of(referred) is None


OWNERSHIP_TEXTS = [
    "what is the yield on AAPL?",
    "cancel",
    PLAIN_STATEMENT,
    "stop",
    "don't stop",
    "never mind",
    "@castle are you there",
    "nvm",
    "cancel my order on NVDA",
    "cancel that",
    "CANCEL!",
    "forget it",
]
"""Six phrases that cancel and six that must not, interleaved rather than grouped.

Hypothesis draws a ``sampled_from`` index with a bias towards the front of the list, so grouping
the stop phrases first starves every rule below rule 2.
"""

NO_REPLY = "no_reply"

OWN_ORIGIN = "own_origin"

OTHER_ORIGIN = "other_origin"

OWN_ANSWER = "own_answer"

OTHER_ANSWER = "other_answer"

UNKNOWN_REPLY = "unknown_reply"

REPLY_CHOICES = [
    OWN_ORIGIN,
    NO_REPLY,
    OWN_ANSWER,
    OTHER_ORIGIN,
    OWN_ORIGIN,
    OTHER_ANSWER,
    OWN_ANSWER,
    UNKNOWN_REPLY,
]
"""The six reply shapes, with the two that quote the sender's own request listed twice.

Rule 1 acts only on a reply to a request the sender owns, which an evenly weighted list reaches
too rarely to check. The weight is a repeat in the list rather than a filter in the draw, so what
is legal and what is likely stay separate, as they do in ``tests/histories.py``.
"""

OWNERSHIP_USERS = [ALICE, BOB]

MAX_REQUESTS_PER_USER = 2

ALICE_ANSWER_MESSAGE_ID = "ANSWER-ALICE"

BOB_ANSWER_MESSAGE_ID = "ANSWER-BOB"


@dataclass(frozen=True)
class OwnershipCase:
    """One scripted chat, one burst and the tunables to judge it under."""

    state: ChatState

    burst: tuple[ChatMessage, ...]

    sender: UserId

    config: IntakeConfig


def requests_for_ownership_case(
    alice_states: list[RequestState], bob_states: list[RequestState]
) -> tuple[Request, ...]:
    """Return one request per drawn state, alternating owners so both users can hold several."""
    built_requests: list[Request] = []

    next_seq = 0

    for one_state in alice_states:
        one_request = request_of(
            request_id=f"r-alice-{next_seq}",
            requester=ALICE,
            state=one_state,
            seq=next_seq,
        )

        built_requests.append(one_request)

        next_seq = next_seq + 1

    for one_state in bob_states:
        one_request = request_of(
            request_id=f"r-bob-{next_seq}",
            requester=BOB,
            state=one_state,
            seq=next_seq,
        )

        built_requests.append(one_request)

        next_seq = next_seq + 1

    requests = tuple(built_requests)

    return requests


def first_request_of(requests: tuple[Request, ...], requester: UserId) -> Request | None:
    """Return the first request one user holds in a scripted chat, or None when they hold none."""
    for one_request in requests:
        if one_request.requester == requester:
            return one_request

    no_request = None

    return no_request


def reply_target_for(choice: str, requests: tuple[Request, ...], sender: UserId) -> str | None:
    """Return the message id a drawn reply choice quotes, or None when it quotes nothing."""
    if choice == NO_REPLY:
        return None

    if choice == UNKNOWN_REPLY:
        return UNKNOWN_MESSAGE_ID

    other_user = BOB

    if sender == BOB:
        other_user = ALICE

    if choice == OWN_ORIGIN:
        own_request = first_request_of(requests, sender)

        if own_request is None:
            return UNKNOWN_MESSAGE_ID

        return own_request.origin_message_id

    if choice == OTHER_ORIGIN:
        other_request = first_request_of(requests, other_user)

        if other_request is None:
            return UNKNOWN_MESSAGE_ID

        return other_request.origin_message_id

    if choice == OWN_ANSWER:
        if sender == ALICE:
            return ALICE_ANSWER_MESSAGE_ID

        return BOB_ANSWER_MESSAGE_ID

    if sender == ALICE:
        return BOB_ANSWER_MESSAGE_ID

    return ALICE_ANSWER_MESSAGE_ID


def answer_indexes_for(
    requests: tuple[Request, ...],
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str | None], ...]]:
    """Return the bot-message and post-request indexes for one answer posted to each user."""
    bot_messages: list[tuple[str, str]] = []

    post_requests: list[tuple[str, str | None]] = []

    alices_request = first_request_of(requests, ALICE)

    if alices_request is not None:
        bot_messages.append((ALICE_ANSWER_MESSAGE_ID, "alice:1:full"))

        post_requests.append(("alice:1:full", alices_request.request_id))

    bobs_request = first_request_of(requests, BOB)

    if bobs_request is not None:
        bot_messages.append((BOB_ANSWER_MESSAGE_ID, "bob:1:full"))

        post_requests.append(("bob:1:full", bobs_request.request_id))

    message_index = tuple(bot_messages)

    request_index = tuple(post_requests)

    return message_index, request_index


@st.composite
def draw_ownership_case(draw: st.DrawFn) -> OwnershipCase:
    """Draw a chat in which two users hold requests, and one burst from one of them.

    Both users get between nought and two requests in drawn states, so a state in which the sender
    and someone else both hold a live request is the ordinary case rather than a rare one, which is
    what the ownership property needs in order to be able to fail.
    """
    state_choices = st.lists(
        st.sampled_from(ALL_REQUEST_STATES), min_size=0, max_size=MAX_REQUESTS_PER_USER
    )

    alice_states = draw(state_choices)

    bob_states = draw(state_choices)

    requests = requests_for_ownership_case(alice_states, bob_states)

    sender = draw(st.sampled_from(OWNERSHIP_USERS))

    text = draw(st.sampled_from(OWNERSHIP_TEXTS))

    reply_choice = draw(st.sampled_from(REPLY_CHOICES))

    reply_to = reply_target_for(reply_choice, requests, sender)

    question_owner = draw(st.sampled_from([None, ALICE, BOB]))

    question_request_id = draw(st.sampled_from([None, "r-alice-0", "r-bob-0"]))

    open_questions: tuple[tuple[UserId, OpenQuestion], ...] = ()

    if question_owner is not None:
        open_questions = ((question_owner, open_question_about(question_request_id)),)

    bot_messages, post_requests = answer_indexes_for(requests)

    state = scripted_state(
        requests=requests,
        open_questions=open_questions,
        bot_messages=bot_messages,
        post_requests=post_requests,
    )

    require_mention = draw(st.booleans())

    config = IntakeConfig(require_mention=require_mention)

    burst = burst_of(text, sender=sender, reply_to=reply_to)

    case = OwnershipCase(state=state, burst=burst, sender=sender, config=config)

    return case


OWNERSHIP_CASES = draw_ownership_case()


def check_no_other_users_request_is_touched(
    state: ChatState, sender: UserId, outcome: RuleOutcome
) -> None:
    """Assert that whatever the rules concluded, it points at no request this sender does not own.

    Two claims, not one. A cancel must name a live request of the sender's, because cancelling
    another person's work is the worst thing these rules could do. A referral's hint must be the
    sender's too, because rule 1 is the only rule that sets one and it sets it only after checking
    ownership, so a hint naming someone else would mean that check had stopped running. A question
    put back carries no request id at all, so it cannot point at anyone's work.
    """
    if isinstance(outcome, RuleClarify):
        return

    if isinstance(outcome, NeedsModel):
        hinted_id = outcome.target_hint

        if hinted_id is None:
            return

        hinted_request = state.requests[hinted_id]

        hint_failure = (
            f"the model was hinted at request {hinted_id}, owned by {hinted_request.requester}, "
            f"for a burst from {sender}"
        )

        assert hinted_request.requester == sender, hint_failure

        return

    decision = outcome.decision

    if decision.kind != "cancel":
        return

    cancelled_id = decision.target_request_id

    assert cancelled_id is not None, "a rule-made cancel must name the request it cancels"

    cancelled_request = state.requests[cancelled_id]

    ownership_failure = (
        f"{sender} cancelled request {cancelled_id}, which belongs to {cancelled_request.requester}"
    )

    assert cancelled_request.requester == sender, ownership_failure

    request_has_finished = is_terminal(cancelled_request.state)

    liveness_failure = (
        f"{sender} cancelled request {cancelled_id}, already in {cancelled_request.state}"
    )

    assert not request_has_finished, liveness_failure


@given(OWNERSHIP_CASES)
def test_a_rule_never_touches_a_request_the_sender_does_not_own(case: OwnershipCase) -> None:
    outcome = apply_rules(case.state, case.burst, case.config)

    check_no_other_users_request_is_touched(case.state, case.sender, outcome)


def live_request_counts(state: ChatState, sender: UserId) -> tuple[int, int]:
    """Return how many unfinished requests this sender holds, and how many everyone else holds."""
    own_count = 0

    other_count = 0

    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        if one_request.requester == sender:
            own_count = own_count + 1

            continue

        other_count = other_count + 1

    return own_count, other_count


@dataclass
class RuleTally:
    """What a strategy really reached, so a property that cannot fail fails here instead."""

    examples: int = 0

    contested_states: int = 0

    cancels: int = 0

    contested_cancels: int = 0

    hints: int = 0

    clarifies: int = 0

    answers: int = 0

    chatter: int = 0


def record_outcome(
    tally: RuleTally, state: ChatState, sender: UserId, outcome: RuleOutcome
) -> None:
    """Add one example to a tally, counting what the rules did and what they had to work with."""
    tally.examples = tally.examples + 1

    own_count, other_count = live_request_counts(state, sender)

    state_is_contested = own_count > 0 and other_count > 0

    if state_is_contested:
        tally.contested_states = tally.contested_states + 1

    if isinstance(outcome, RuleClarify):
        tally.clarifies = tally.clarifies + 1

        return

    if isinstance(outcome, NeedsModel):
        if outcome.target_hint is not None:
            tally.hints = tally.hints + 1

        return

    decision = outcome.decision

    if decision.kind == "cancel":
        tally.cancels = tally.cancels + 1

        if other_count > 0:
            tally.contested_cancels = tally.contested_cancels + 1

    if decision.kind == "answer":
        tally.answers = tally.answers + 1

    if decision.kind == "chatter":
        tally.chatter = tally.chatter + 1


SCRIPTED_MINIMUM_CONTESTED_STATES = 20

SCRIPTED_MINIMUM_CANCELS = 10

SCRIPTED_MINIMUM_CONTESTED_CANCELS = 5

SCRIPTED_MINIMUM_HINTS = 10

SCRIPTED_MINIMUM_CHATTER = 10


def test_the_scripted_strategy_reaches_a_cancel_beside_another_owners_live_work() -> None:
    """Measure the strategy the ownership property runs on, and fail if its teeth fall out.

    The property above cannot fail unless someone other than the sender sometimes holds live work
    and something is sometimes cancelled, so both are counted rather than assumed. Each floor sits
    well under what two independent streams reached, so a stream that varies does not fail it.
    """
    tally = RuleTally()

    @given(OWNERSHIP_CASES)
    def survey(case: OwnershipCase) -> None:
        outcome = apply_rules(case.state, case.burst, case.config)

        record_outcome(tally, case.state, case.sender, outcome)

    run_property(survey)

    assert tally.contested_states >= SCRIPTED_MINIMUM_CONTESTED_STATES, (
        f"only {tally.contested_states} of {tally.examples} examples had the sender and someone "
        "else both holding live work, so the ownership property is close to vacuous"
    )

    assert tally.cancels >= SCRIPTED_MINIMUM_CANCELS, (
        f"only {tally.cancels} of {tally.examples} examples cancelled anything"
    )

    assert tally.contested_cancels >= SCRIPTED_MINIMUM_CONTESTED_CANCELS, (
        f"only {tally.contested_cancels} cancels happened while another user held live work, "
        "which is the case the property exists to check"
    )

    assert tally.hints >= SCRIPTED_MINIMUM_HINTS, (
        f"only {tally.hints} examples hinted a request to the model, so rule 1's ownership check "
        "is barely exercised"
    )

    assert tally.chatter >= SCRIPTED_MINIMUM_CHATTER, (
        f"only {tally.chatter} examples read a burst as chatter"
    )


@dataclass(frozen=True)
class HistoryCase:
    """One state a legal history really produces, and one burst to judge against it."""

    state: ChatState

    burst: tuple[ChatMessage, ...]

    sender: UserId


@st.composite
def draw_history_case(draw: st.DrawFn) -> HistoryCase:
    """Draw a folded chat state from the shared generators, and a burst aimed at it.

    The burst is not part of the history: it is the next thing to arrive, so its sender is drawn
    from the three users the chat walk uses and its reply quotes a message of the chat, one of the
    bot's own messages, or nothing.
    """
    history: ChatHistory = draw(CHAT_HISTORIES)

    state = fold(history.chat_id, history.events)

    sender_text = draw(st.sampled_from(CHAT_USER_ID_VALUES))

    sender = UserId(sender_text)

    text = draw(st.sampled_from(OWNERSHIP_TEXTS))

    quotable_ids: list[str | None] = [None, UNKNOWN_MESSAGE_ID]

    for one_message_id in state.messages:
        quotable_ids.append(one_message_id)

    for one_bot_message_id in state.bot_messages:
        quotable_ids.append(one_bot_message_id)

    reply_to = draw(st.sampled_from(quotable_ids))

    message_count = draw(st.integers(min_value=1, max_value=2))

    first_message = chat_message(
        text=text, sender=sender, message_id=BURST_MESSAGE_ID, reply_to=reply_to
    )

    burst = (first_message,)

    if message_count == 2:
        second_message = chat_message(
            text=text, sender=sender, message_id=SECOND_BURST_MESSAGE_ID, reply_to=reply_to
        )

        burst = (first_message, second_message)

    case = HistoryCase(state=state, burst=burst, sender=sender)

    return case


HISTORY_CASES = draw_history_case()


@given(HISTORY_CASES)
@slow_property
def test_apply_rules_never_raises_on_a_state_a_history_can_reach(case: HistoryCase) -> None:
    apply_rules(case.state, case.burst, DEFAULT_CONFIG)

    apply_rules(case.state, case.burst, MENTION_CONFIG)


@given(HISTORY_CASES)
@slow_property
def test_apply_rules_is_deterministic_on_a_state_a_history_can_reach(case: HistoryCase) -> None:
    first_outcome = apply_rules(case.state, case.burst, DEFAULT_CONFIG)

    second_outcome = apply_rules(case.state, case.burst, DEFAULT_CONFIG)

    assert first_outcome == second_outcome


@given(HISTORY_CASES)
@slow_property
def test_a_rule_never_touches_another_users_request_in_a_real_history(case: HistoryCase) -> None:
    default_outcome = apply_rules(case.state, case.burst, DEFAULT_CONFIG)

    check_no_other_users_request_is_touched(case.state, case.sender, default_outcome)

    mention_outcome = apply_rules(case.state, case.burst, MENTION_CONFIG)

    check_no_other_users_request_is_touched(case.state, case.sender, mention_outcome)


@given(HISTORY_CASES)
@slow_property
def test_apply_rules_does_not_touch_the_state_it_was_given(case: HistoryCase) -> None:
    state_before = case.state.model_copy(deep=True)

    apply_rules(case.state, case.burst, DEFAULT_CONFIG)

    assert case.state == state_before


HISTORY_MINIMUM_CONTESTED_STATES = 5

HISTORY_MINIMUM_CANCELS = 5

HISTORY_MINIMUM_CONTESTED_CANCELS = 3


def test_the_folded_histories_reach_a_cancel_beside_another_owners_live_work() -> None:
    """Measure what the shared generators really put in front of the rules.

    It takes no ``slow_property``, for the reason ``survey_chat_histories`` in
    ``tests/unit/domain/test_generator_coverage.py`` gives for the same exception: a floor is a
    claim about the distribution a run of walks reaches, and the slow budget puts that number in a
    band wide enough to make the floor either useless or flaky. The properties above keep the slow
    budget, because each has to hold of every example rather than of the run. At that budget these
    states reach a contested cancel too rarely to pin, and no hint at all, which is why the
    scripted strategy exists; the report has the counts.
    """
    tally = RuleTally()

    @given(HISTORY_CASES)
    def survey(case: HistoryCase) -> None:
        outcome = apply_rules(case.state, case.burst, DEFAULT_CONFIG)

        record_outcome(tally, case.state, case.sender, outcome)

    run_property(survey)

    assert tally.contested_states >= HISTORY_MINIMUM_CONTESTED_STATES, (
        f"only {tally.contested_states} of {tally.examples} folded histories had the sender and "
        "someone else both holding live work"
    )

    assert tally.cancels >= HISTORY_MINIMUM_CANCELS, (
        f"only {tally.cancels} of {tally.examples} folded histories cancelled anything, so the "
        "ownership property has nothing to judge"
    )

    assert tally.contested_cancels >= HISTORY_MINIMUM_CONTESTED_CANCELS, (
        f"only {tally.contested_cancels} cancels happened while another user held live work"
    )


BARE_REFERENCE_FORMS = [
    "that one",
    "THAT ONE",
    "  that one  ",
    "That one?",
    "it",
    "It.",
    "this",
    "This!!",
    "that",
    "the other one",
    "The Other One…",
]


@pytest.mark.parametrize("text", BARE_REFERENCE_FORMS)
def test_every_normalising_form_of_a_bare_reference_is_one(text: str) -> None:
    assert text_is_a_bare_reference(text) is True


NOT_BARE_REFERENCES = [
    "what's the price of it and NVDA?",
    "is this a good buy?",
    "that one over there",
    "do it",
    "it is",
    "itinerary",
    "this week's return on NVDA",
    "the other one's yield",
    "",
    "!!!",
    "that one\nand the other one",
]


@pytest.mark.parametrize("text", NOT_BARE_REFERENCES)
def test_a_reference_inside_longer_text_is_not_a_bare_one(text: str) -> None:
    assert text_is_a_bare_reference(text) is False, f"{text!r} was read as a bare reference"


def test_every_configured_bare_reference_phrase_is_already_normalised() -> None:
    """A phrase that is not normalised is compared against text that is, and matches nothing."""
    unnormalised: list[str] = []

    for one_phrase in BARE_REFERENCE_PHRASES:
        if normalised_text(one_phrase) != one_phrase:
            unnormalised.append(one_phrase)

    assert unnormalised == [], f"these phrases would match nothing: {unnormalised}"


def test_a_bare_reference_is_not_a_stop_phrase_and_a_stop_phrase_is_not_a_reference() -> None:
    """The two whole-text tables are disjoint, so no text could be read as both."""
    stop_phrases: tuple[str, ...] = DEFAULT_STOP_PHRASES

    overlapping: list[str] = []

    for one_phrase in BARE_REFERENCE_PHRASES:
        if one_phrase in stop_phrases:
            overlapping.append(one_phrase)

    assert overlapping == [], f"these texts are both a stop phrase and a reference: {overlapping}"


PHRASES_THE_LIST_HELD_BEFORE_THE_PATTERN = (
    "that one",
    "it",
    "this",
    "that",
    "the other one",
)
"""Every reference the whole-text list held before the pattern widened it, written out here.

A loop over ``BARE_REFERENCE_PHRASES`` would still pass if one of the five were quietly dropped
from it, so they are named rather than read: the pattern has to go on catching everything the
list it replaced caught.
"""


def test_every_phrase_the_list_held_before_the_pattern_is_still_a_bare_reference() -> None:
    """The widening may add forms; losing one is a regression the eval would score as a miss."""
    missed: list[str] = []

    for one_phrase in PHRASES_THE_LIST_HELD_BEFORE_THE_PATTERN:
        if not text_is_a_bare_reference(one_phrase):
            missed.append(one_phrase)

    assert missed == [], f"the pattern no longer reads these as references: {missed}"


def test_every_reference_the_list_holds_is_a_bare_reference_on_its_own() -> None:
    """A reference with no lead is the pattern's shortest form, for every reference there is."""
    missed: list[str] = []

    for one_phrase in BARE_REFERENCE_PHRASES:
        if not text_is_a_bare_reference(one_phrase):
            missed.append(one_phrase)

    assert missed == [], f"these references match nothing: {missed}"


def test_every_lead_in_front_of_every_reference_is_a_bare_reference() -> None:
    """The pattern is the product of the two lists, so the whole product is checked."""
    missed: list[str] = []

    for one_lead in BARE_REFERENCE_LEADS:
        for one_phrase in BARE_REFERENCE_PHRASES:
            led_text = one_lead + " " + one_phrase

            if not text_is_a_bare_reference(led_text):
                missed.append(led_text)

    assert missed == [], f"these led references match nothing: {missed}"


LED_BARE_REFERENCE_FORMS = [
    "and that one?",
    "What about it?",
    "how about this one!",
    "same for the other one",
    "  AND THAT  ",
    "what about that one...",
]


@pytest.mark.parametrize("text", LED_BARE_REFERENCE_FORMS)
def test_a_lead_in_front_of_a_reference_is_still_a_bare_reference(text: str) -> None:
    """The case, the spaces and the trailing mark are normalised away before the pattern runs."""
    assert text_is_a_bare_reference(text) is True


NOT_LED_BARE_REFERENCES = [
    "and that one over there",
    "what about NVDA?",
    "and then compare that to AMD",
    "same for it and NVDA",
    "and",
    "what about",
    "but that one",
    "and that one and this one",
]
"""Bursts a lead does not turn into a reference.

"how about it now?" was in this list until 2026-11-27 and is now the opposite: a trailing
qualifier that names no new subject leaves a reference bare, so it moved to
`TRAILING_QUALIFIER_BURSTS` below. The case was moved rather than the assertion relaxed, because
the behaviour genuinely changed and the A2 ruling's own required outcome is what changed it.
"""


@pytest.mark.parametrize("text", NOT_LED_BARE_REFERENCES)
def test_a_lead_does_not_make_a_longer_sentence_a_reference(text: str) -> None:
    """A lead counts only immediately in front of a whole reference and nothing after it."""
    assert text_is_a_bare_reference(text) is False, f"{text!r} was read as a bare reference"


def test_every_configured_lead_is_already_normalised() -> None:
    """A lead that is not normalised is compared against text that is, and matches nothing."""
    unnormalised: list[str] = []

    for one_lead in BARE_REFERENCE_LEADS:
        if normalised_text(one_lead) != one_lead:
            unnormalised.append(one_lead)

    assert unnormalised == [], f"these leads would match nothing: {unnormalised}"


def test_no_form_of_the_reference_pattern_is_also_a_stop_phrase() -> None:
    """A text read as both would cancel work and ask about it, so the two tables stay disjoint."""
    stop_phrases: tuple[str, ...] = DEFAULT_STOP_PHRASES

    overlapping: list[str] = []

    for one_lead in BARE_REFERENCE_LEADS:
        for one_phrase in BARE_REFERENCE_PHRASES:
            led_text = one_lead + " " + one_phrase

            if led_text in stop_phrases:
                overlapping.append(led_text)

    assert overlapping == [], f"these texts are both a stop phrase and a reference: {overlapping}"


TRAILING_QUALIFIER_BURSTS = [
    "how about it now?",
    "how about it now",
    "and that one too",
    "what about this then",
    "that one as well",
    "it now",
]


@pytest.mark.parametrize("burst_text", TRAILING_QUALIFIER_BURSTS)
def test_a_trailing_qualifier_leaves_a_reference_bare(burst_text: str) -> None:
    """A word qualifying *when* names no new subject, so the reference is still bare.

    The A2 ruling fixed the grammar as an optional lead plus a reference, and separately required
    the `pronoun-only-ambiguous` eval case to become stable. That case is "how about it now?", so
    the two could not both hold: the trailing "now" put it outside the grammar, which left it on
    the model's confidence, and it scored `chatter` against a `clarify` label live.
    """
    assert text_is_a_bare_reference(burst_text)


NOT_BARE_DESPITE_A_TAIL = [
    "that one but for AMD",
    "how about AMD now",
    "what is the price of it and NVDA?",
    "and that one now please tell me about margins",
]


@pytest.mark.parametrize("burst_text", NOT_BARE_DESPITE_A_TAIL)
def test_a_tail_does_not_widen_the_pattern_to_real_questions(burst_text: str) -> None:
    """The whole normalised text must still equal one accepted form, tail included."""
    assert not text_is_a_bare_reference(burst_text)


def test_every_accepted_form_is_itself_a_bare_reference() -> None:
    """The form list and the matcher cannot disagree, since one is built from the other."""
    accepted_forms = bare_reference_forms()

    assert len(accepted_forms) > len(BARE_REFERENCE_PHRASES)

    for one_form in accepted_forms:
        assert text_is_a_bare_reference(one_form), one_form
