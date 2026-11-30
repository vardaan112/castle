"""The post key builder, the plan values the release policy produces, and ``plan`` itself.

The plan models build their own subjects rather than going through ``tests/builders.py``, because
the validation a builder routes around is what several of those tests are about. Every value
``plan`` is *given* is built through the shared builders instead, since none of those tests is
about how a request or a result validates.

The states ``plan`` reads are assembled with ``evolve`` over ``chat_state.empty`` rather than
folded from events, and the local helpers below carry defaults. Both are deliberate. Several of
the guards ``plan`` has to hold are unreachable by any legal event log — a READY request whose
answer key is already pending, a dependency the chat never created — so a state built only from
events could not exercise them, and a guard with no test is the finding this part is meant to
avoid. The defaults keep each test naming only the fields its own rule turns on; the no-default
rule in the conventions note is about ``tests/builders.py``, whose job is to stop four files
disagreeing about one model's field list, and these helpers live in the single file that calls
them.

The totality and determinism properties at the end do the opposite: they fold the real generators
in ``tests/histories.py``, so every state they reach is one some event log really produces.
"""

import copy
import json
import pathlib
from datetime import UTC, datetime, timedelta
from typing import Any, get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from chatagent.domain.chat_state import ChatState, OpenQuestion, empty, fold
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    MAX_ANSWER_LENGTH,
    MIN_CHUNK_COUNT,
    FailureReason,
    FastTakeReady,
    PostIntended,
    PostPart,
    ResultReady,
)
from chatagent.domain.fields import canonical_json, evolve
from chatagent.domain.ids import (
    FIRST_REVISION,
    make_chat_id,
    make_event_id,
    make_message_id,
    make_request_id,
    make_revision,
)
from chatagent.domain.messages import MAX_TEXT_LENGTH, ChatMessage
from chatagent.domain.policy import (
    ACK_REVISION,
    APOLOGY_REASON_WORDS,
    APOLOGY_WITH_REASON,
    APOLOGY_WITHOUT_REASON,
    CLARIFY_KEY_PREFIX,
    FAST_TAKE_PREFIX,
    LINE_BREAK,
    MIN_MAX_POST_CHARS,
    PARAGRAPH_BREAK,
    STATUS_UPDATED_PREFIX,
    STATUS_WORKING_PREFIX,
    AckPlan,
    AnswerPlan,
    ApologyPlan,
    ClarifyPlan,
    FastTakePlan,
    OutboxConfig,
    StatusPlan,
    clarify_post_key,
    plan,
    post_key_for,
)
from chatagent.domain.requests import Request, RequestSpec, RequestState
from tests.builders import (
    make_chat_message,
    make_fast_take_ready,
    make_outgoing_post,
    make_post_intended,
    make_reaction,
    make_request,
    make_request_spec,
    make_result_ready,
)
from tests.conftest import slow_property
from tests.histories import (
    BUSY_CHAT_HISTORIES,
    CHAT_HISTORIES,
    HISTORY_START,
    ChatHistory,
)

A_REQUEST = make_request_id("req-7")

AN_ORIGIN = make_message_id("msg-000001")

KEY_CASES: list[tuple[str, int, PostPart, int, str]] = [
    ("req-7", 1, "full", 0, "req-7:1:full"),
    ("req-7", 3, "full", 0, "req-7:3:full"),
    ("req-7", 3, "full", 1, "req-7:3:full:1"),
    ("req-7", 3, "full", 12, "req-7:3:full:12"),
    ("req-7", 1, "status", 0, "req-7:1:status"),
    ("req-7", 4, "status", 0, "req-7:4:status"),
    ("req-7", 2, "apology", 0, "req-7:2:apology"),
]


@pytest.mark.parametrize(("request_id", "revision", "part", "chunk_index", "expected"), KEY_CASES)
def test_a_post_key_is_built_from_the_request_the_revision_and_the_part(
    request_id: str, revision: int, part: PostPart, chunk_index: int, expected: str
) -> None:
    """Only an ack ignores its revision, and only a chunk above the first adds a suffix."""
    built_key = post_key_for(request_id, revision, part, chunk_index)

    assert built_key == expected


def test_an_ack_keys_at_the_first_revision_whatever_revision_it_is_given() -> None:
    """The ack-once rule is a property of the key, not a rule the planner has to remember.

    An ack says the question arrived, which is true of the question rather than of one revision of
    it. If the key carried the current revision, every amendment would make a key that is neither
    pending nor confirmed, and the request would be acked again for each edit.
    """
    key_at_the_first_revision = post_key_for(A_REQUEST, FIRST_REVISION, "ack")

    key_after_five_amendments = post_key_for(A_REQUEST, 6, "ack")

    assert key_after_five_amendments == key_at_the_first_revision

    assert key_at_the_first_revision == f"{A_REQUEST}:{ACK_REVISION}:ack"


def test_the_first_chunk_of_a_long_answer_keys_exactly_as_a_short_one_would() -> None:
    """The fence an answer posts behind does not change because the answer turned out to be long."""
    unsplit_key = post_key_for(A_REQUEST, 2, "full")

    first_chunk_key = post_key_for(A_REQUEST, 2, "full", FIRST_CHUNK_INDEX)

    assert first_chunk_key == unsplit_key


def test_two_chunks_of_one_answer_get_two_different_keys() -> None:
    """Chunks must not collide, or the chat state would refuse the second as a duplicate post."""
    first_key = post_key_for(A_REQUEST, 1, "full", 0)

    second_key = post_key_for(A_REQUEST, 1, "full", 1)

    third_key = post_key_for(A_REQUEST, 1, "full", 2)

    distinct_keys = {first_key, second_key, third_key}

    assert len(distinct_keys) == 3


def test_a_stale_revision_keys_differently_from_the_current_one() -> None:
    """A post for an old revision is a different post, not a duplicate of the current one."""
    stale_key = post_key_for(A_REQUEST, 1, "full")

    current_key = post_key_for(A_REQUEST, 2, "full")

    assert stale_key != current_key


def test_a_negative_chunk_index_is_refused() -> None:
    """A negative index would build a key that looks unsplit while claiming to be a chunk."""
    with pytest.raises(ValueError, match="cannot be negative"):
        post_key_for(A_REQUEST, 1, "full", -1)


ASKED_EVENT_ID = make_event_id("evt_000007")

EXPIRED_EVENT_ID = make_event_id("evt_000008")

EVERY_POST_PART_NAME = get_args(PostPart)

EVERY_POST_PART: list[PostPart] = list(EVERY_POST_PART_NAME)

DRAWN_REVISIONS = st.integers(min_value=1, max_value=9)

DRAWN_CHUNK_INDEXES = st.integers(min_value=0, max_value=4)


def test_a_clarification_is_keyed_by_the_event_it_announces_and_nothing_else() -> None:
    """One event, one post, one key: there is no request or revision in it to disagree with."""
    built_key = clarify_post_key(ASKED_EVENT_ID)

    assert built_key == f"{CLARIFY_KEY_PREFIX}{ASKED_EVENT_ID}"

    assert clarify_post_key(ASKED_EVENT_ID) == built_key


def test_two_clarification_events_never_share_a_key() -> None:
    """The question and the notice that drops it are two posts, so they must not collapse."""
    asked_key = clarify_post_key(ASKED_EVENT_ID)

    expired_key = clarify_post_key(EXPIRED_EVENT_ID)

    assert asked_key != expired_key


@given(
    request_id=st.sampled_from(["req-7", "clarify", "evt_000007", f"{CLARIFY_KEY_PREFIX}x"]),
    revision=DRAWN_REVISIONS,
    part=st.sampled_from(EVERY_POST_PART),
    chunk_index=DRAWN_CHUNK_INDEXES,
)
def test_no_request_can_produce_a_key_a_clarification_could_also_produce(
    request_id: str, revision: int, part: PostPart, chunk_index: int
) -> None:
    """The two key families must not meet, because the gateway drops a repeated key.

    The request ids drawn include the prefix itself and an event-shaped id, so a request named
    after a clarification is covered rather than assumed away.
    """
    request_key = post_key_for(request_id, revision, part, chunk_index)

    assert request_key != clarify_post_key(ASKED_EVENT_ID)

    assert request_key != clarify_post_key(EXPIRED_EVENT_ID)


def test_a_clarification_key_is_not_a_request_key_taken_apart() -> None:
    """Splitting one on a colon hands a caller an event id where a request id is expected.

    This is the whole reason the key is documented as opaque: ``request_id`` is a field of
    ``PostIntended`` and is ``None`` for a clarification, which is the typed answer.
    """
    built_key = clarify_post_key(ASKED_EVENT_ID)

    key_segments = built_key.split(":")

    leading_segment = key_segments[0]

    expected_segment = CLARIFY_KEY_PREFIX.rstrip(":")

    assert leading_segment != ASKED_EVENT_ID

    assert leading_segment == expected_segment


def test_the_config_defaults_are_the_policy_the_spec_names() -> None:
    """A default that drifts changes behaviour everywhere at once, so they are pinned here."""
    config = OutboxConfig()

    assert config.order_per_requester is False

    assert config.ack_wait_s == 3.0

    assert config.status_after_s == 3.0

    assert config.min_post_gap_ms == 300

    assert config.ack_emoji == "\N{EYES}"

    assert config.max_post_chars == MAX_TEXT_LENGTH


def test_the_post_limit_has_a_floor_a_real_platform_could_accept() -> None:
    """A limit below ``MIN_MAX_POST_CHARS`` is refused, and the floor itself is accepted.

    The floor is what keeps the chunker's output a readable post rather than one character and a
    ``(n/m)`` marker, and it is pinned on both sides here because only the boundary distinguishes
    ``ge`` from ``gt``.
    """
    with pytest.raises(ValidationError):
        OutboxConfig(max_post_chars=MIN_MAX_POST_CHARS - 1)

    at_the_floor = OutboxConfig(max_post_chars=MIN_MAX_POST_CHARS)

    assert at_the_floor.max_post_chars == MIN_MAX_POST_CHARS

    assert MIN_MAX_POST_CHARS == 500

    default_config = OutboxConfig()

    assert default_config.max_post_chars >= MIN_MAX_POST_CHARS


def test_the_config_rejects_an_unknown_field() -> None:
    """``extra="forbid"`` is what stops a misspelled tunable from being silently ignored."""
    with pytest.raises(ValidationError):
        OutboxConfig(ack_wait_seconds=3.0)  # pyright: ignore[reportCallIssue]


def test_the_config_is_frozen() -> None:
    """A config read twice during one plan must not have changed in between."""
    config = OutboxConfig()

    with pytest.raises(ValidationError):
        config.ack_wait_s = 9.0


def test_an_answer_plan_needs_at_least_one_chunk() -> None:
    """A plan to post nothing should be expressed by returning no plan at all."""
    with pytest.raises(ValidationError, match="at least one chunk"):
        AnswerPlan(request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, chunks=())


def test_an_answer_plan_rejects_an_empty_chunk() -> None:
    """An empty chunk fails the outgoing post's own length rule later, further from the cause."""
    with pytest.raises(ValidationError, match="chunk 1 of an answer plan is empty"):
        AnswerPlan(
            request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, chunks=("ok", "")
        )


def test_an_answer_plan_rejects_a_chunk_longer_than_a_post() -> None:
    """Chunking exists to stay under the limit, so a chunk over it means the split did not work."""
    too_long = "x" * (MAX_TEXT_LENGTH + 1)

    with pytest.raises(ValidationError, match="longer than a post"):
        AnswerPlan(
            request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, chunks=(too_long,)
        )


def test_an_answer_plan_holds_its_chunks_in_order() -> None:
    """The order is the order they will be posted in, so it is part of the plan, not incidental."""
    plan = AnswerPlan(
        request_id=A_REQUEST,
        revision=make_revision(2),
        reply_to=AN_ORIGIN,
        chunks=("first", "second", "third"),
    )

    assert plan.chunks == ("first", "second", "third")

    assert len(plan.chunks) > MIN_CHUNK_COUNT


def test_an_ack_plan_names_the_message_it_will_react_to_and_no_revision() -> None:
    """An ack carries no revision because its key never does."""
    plan = AckPlan(request_id=A_REQUEST, origin_message_id=AN_ORIGIN)

    assert plan.request_id == A_REQUEST

    assert plan.origin_message_id == AN_ORIGIN

    assert not hasattr(plan, "revision")


def test_a_status_plan_and_an_apology_plan_carry_a_revision_and_a_quote() -> None:
    """Both are one message replying to the question, at the revision they are talking about."""
    status = StatusPlan(
        request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, text="On it: why?"
    )

    apology = ApologyPlan(
        request_id=A_REQUEST, revision=make_revision(2), reply_to=AN_ORIGIN, text="Sorry."
    )

    assert status.revision == 1

    assert status.reply_to == AN_ORIGIN

    assert apology.revision == 2

    assert apology.reply_to == AN_ORIGIN


def test_a_status_plan_rejects_empty_text() -> None:
    """A status line with nothing in it would be a post the platform refuses."""
    with pytest.raises(ValidationError):
        StatusPlan(request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, text="")


def test_an_apology_plan_rejects_an_unknown_field() -> None:
    """Every plan forbids extras, which is what stops a renamed field being silently dropped."""
    with pytest.raises(ValidationError):
        ApologyPlan(
            request_id=A_REQUEST,
            revision=make_revision(1),
            reply_to=AN_ORIGIN,
            message="Sorry.",  # pyright: ignore[reportCallIssue]
        )


CHAT_ID = make_chat_id("chat-release")

ALICE = "alice"

BOB = "bob"

BASE_TIME = datetime(2026, 5, 1, 9, 0, 0, tzinfo=UTC)

AS_OF = datetime(2026, 5, 1, 8, 0, 0, tzinfo=UTC)

A_QUESTION = "how did AAPL do?"

REFUSAL_REASON = "the platform refused that text"

AN_ANSWER = "It rose four percent."

DEFAULT_CONFIG = OutboxConfig()

PER_REQUESTER_CONFIG = evolve(DEFAULT_CONFIG, order_per_requester=True)

GOLDEN_DIRECTORY = "golden"

SMALLEST_LIMIT = MIN_MAX_POST_CHARS

GOLDEN_ANSWER_LENGTH = 9000

GOLDEN_PARAGRAPH_COUNT = 18

GOLDEN_PARAGRAPH_BASE = 400

GOLDEN_PARAGRAPH_SPREAD = 200

GOLDEN_PARAGRAPH_STEP = 37

GOLDEN_ALPHABET = "abcdefghijklmnopqrstuvwxyz"

NON_TERMINAL_WORKING_STATES = [RequestState.WAITING, RequestState.QUEUED, RequestState.RUNNING]

TERMINAL_REQUEST_STATES = [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED]


def spec_for(*, question: str = A_QUESTION, cost_class: str = "quick") -> RequestSpec:
    """Return a spec carrying one question at one cost class, with no tickers."""
    no_tickers: tuple[str, ...] = ()

    built_spec = make_request_spec(
        question=question, tickers=no_tickers, as_of=AS_OF, cost_class=cost_class
    )

    return built_spec


def message_at(
    *,
    message_id: str,
    seq: int,
    sender: str = ALICE,
    received_at: datetime = BASE_TIME,
) -> ChatMessage:
    """Return one received message at one arrival position."""
    built_message = make_chat_message(
        message_id=message_id,
        chat_id=CHAT_ID,
        sender=sender,
        text=A_QUESTION,
        reply_to=None,
        received_at=received_at,
        seq=seq,
    )

    return built_message


def request_at(
    *,
    request_id: str,
    origin_message_id: str,
    seq: int,
    state: RequestState,
    revision: int = FIRST_REVISION,
    requester: str = ALICE,
    cost_class: str = "quick",
    question: str = A_QUESTION,
    depends_on: frozenset[str] = frozenset(),
) -> Request:
    """Return one request as it stands, with the posted revision its state demands."""
    posted_revision: int | None = None

    state_is_posted = state == RequestState.POSTED

    if state_is_posted:
        posted_revision = revision

    built_request = make_request(
        request_id=request_id,
        chat_id=CHAT_ID,
        requester=requester,
        origin_message_id=origin_message_id,
        seq=seq,
        revision=revision,
        spec=spec_for(question=question, cost_class=cost_class),
        state=state,
        depends_on=depends_on,
        replaces=None,
        posted_revision=posted_revision,
        active_workers=frozenset(),
    )

    return built_request


def result_for(*, request_id: str, revision: int, answer: str = AN_ANSWER) -> ResultReady:
    """Return the answer a worker handed back for one revision of one request."""
    built_result = make_result_ready(
        event_id=f"ev-result-{request_id}-{revision}",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=None,
        request_id=request_id,
        revision=revision,
        worker_id="w-1",
        attempt=1,
        answer=answer,
        model_call_id=None,
    )

    return built_result


def pending_text_post(*, post_key: str, part: str, request_id: str, revision: int) -> PostIntended:
    """Return an intended text post sitting unconfirmed under one key."""
    payload = make_outgoing_post(
        post_key=post_key, chat_id=CHAT_ID, text="already going out", reply_to=None
    )

    built_event = make_post_intended(
        event_id=f"ev-intend-{post_key}",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=None,
        post_key=post_key,
        request_id=request_id,
        revision=revision,
        part=part,
        payload=payload,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return built_event


def pending_reaction_post(*, post_key: str, message_id: str) -> PostIntended:
    """Return an intended reaction sitting unconfirmed under one key."""
    payload = make_reaction(
        post_key=post_key, chat_id=CHAT_ID, message_id=message_id, emoji=DEFAULT_CONFIG.ack_emoji
    )

    built_event = make_post_intended(
        event_id=f"ev-intend-{post_key}",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=None,
        post_key=post_key,
        request_id=None,
        revision=None,
        part="ack",
        payload=payload,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return built_event


def scripted_state(
    *,
    messages: tuple[ChatMessage, ...] = (),
    requests: tuple[Request, ...] = (),
    results: tuple[ResultReady, ...] = (),
    pending_posts: tuple[PostIntended, ...] = (),
    confirmed_keys: tuple[str, ...] = (),
    failed_keys: tuple[str, ...] = (),
    settled_message_ids: tuple[str, ...] = (),
    failure_reasons: tuple[tuple[str, str], ...] = (),
    fast_takes: tuple[FastTakeReady, ...] = (),
) -> ChatState:
    """Return the state these values add up to, with the requests taken as the arrival order.

    ``requests`` must already be in ascending ``seq``, which is what ``ChatState.request_order``
    holds for every state a fold produces, and the assertion below is here so a test that lists
    them in another order fails rather than quietly measuring the wrong order.
    """
    message_index: dict[str, ChatMessage] = {}

    for one_message in messages:
        message_index[one_message.message_id] = one_message

    request_index: dict[str, Request] = {}

    request_order: list[str] = []

    highest_seq = -1

    for one_request in requests:
        assert one_request.seq > highest_seq, "scripted requests must be in ascending seq"

        highest_seq = one_request.seq

        request_index[one_request.request_id] = one_request

        request_order.append(one_request.request_id)

    result_index: dict[str, ResultReady] = {}

    fast_take_index: dict[str, FastTakeReady] = {}

    for one_take in fast_takes:
        fast_take_index[one_take.request_id] = one_take

    for one_result in results:
        result_index[one_result.request_id] = one_result

    pending_index: dict[str, PostIntended] = {}

    for one_post in pending_posts:
        pending_index[one_post.post_key] = one_post

    confirmed_index: dict[str, str] = {}

    for one_key in confirmed_keys:
        confirmed_index[one_key] = "bot-1"

    failed_index: dict[str, str] = {}

    for one_key in failed_keys:
        failed_index[one_key] = REFUSAL_REASON

    settled_index = frozenset(settled_message_ids)

    failure_index: dict[str, str] = {}

    for one_pair in failure_reasons:
        failed_request_id = one_pair[0]

        failed_reason = one_pair[1]

        failure_index[failed_request_id] = failed_reason

    built_state = evolve(
        empty(CHAT_ID),
        messages=message_index,
        requests=request_index,
        request_order=tuple(request_order),
        results=result_index,
        fast_takes=fast_take_index,
        pending_posts=pending_index,
        confirmed_posts=confirmed_index,
        failed_posts=failed_index,
        settled_messages=settled_index,
        failure_reasons=failure_index,
    )

    return built_state


def one_request_chat(
    *,
    state: RequestState,
    revision: int = FIRST_REVISION,
    cost_class: str = "quick",
    question: str = A_QUESTION,
    results: tuple[ResultReady, ...] = (),
    pending_posts: tuple[PostIntended, ...] = (),
    confirmed_keys: tuple[str, ...] = (),
    failed_keys: tuple[str, ...] = (),
    failure_reasons: tuple[tuple[str, str], ...] = (),
    fast_takes: tuple[FastTakeReady, ...] = (),
) -> ChatState:
    """Return the simplest chat there is: one message at seq 0 and the request it created."""
    only_message = message_at(message_id="m-0", seq=0)

    only_request = request_at(
        request_id="r-0",
        origin_message_id="m-0",
        seq=0,
        state=state,
        revision=revision,
        cost_class=cost_class,
        question=question,
    )

    built_state = scripted_state(
        messages=(only_message,),
        requests=(only_request,),
        results=results,
        pending_posts=pending_posts,
        confirmed_keys=confirmed_keys,
        failed_keys=failed_keys,
        settled_message_ids=("m-0",),
        failure_reasons=failure_reasons,
        fast_takes=fast_takes,
    )

    return built_state


def fast_takes_in(plans: tuple[Any, ...]) -> list[FastTakePlan]:
    """Return every quick take one plan carries.

    Args:
        plans: What the policy planned.

    Returns:
        The fast-take plans, in plan order.
    """
    collected: list[FastTakePlan] = []

    for one_plan in plans:
        if isinstance(one_plan, FastTakePlan):
            collected.append(one_plan)

    return collected


def a_fast_take(revision: int = FIRST_REVISION) -> FastTakeReady:
    """Return a fast take for the one request these tests build.

    Args:
        revision: The revision it is a take of.

    Returns:
        The event.
    """
    built = make_fast_take_ready(
        event_id="e-fast",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=None,
        request_id="r-0",
        revision=revision,
        text="NVDA is up on the day.",
    )

    return built


def acks_in(plans: tuple[Any, ...]) -> list[AckPlan]:
    """Return only the ack plans, in the order they came out."""
    collected: list[AckPlan] = []

    for one_plan in plans:
        if isinstance(one_plan, AckPlan):
            collected.append(one_plan)

    return collected


def answers_in(plans: tuple[Any, ...]) -> list[AnswerPlan]:
    """Return only the answer plans, in the order they came out."""
    collected: list[AnswerPlan] = []

    for one_plan in plans:
        if isinstance(one_plan, AnswerPlan):
            collected.append(one_plan)

    return collected


def statuses_in(plans: tuple[Any, ...]) -> list[StatusPlan]:
    """Return only the status plans, in the order they came out."""
    collected: list[StatusPlan] = []

    for one_plan in plans:
        if isinstance(one_plan, StatusPlan):
            collected.append(one_plan)

    return collected


def apologies_in(plans: tuple[Any, ...]) -> list[ApologyPlan]:
    """Return only the apology plans, in the order they came out."""
    collected: list[ApologyPlan] = []

    for one_plan in plans:
        if isinstance(one_plan, ApologyPlan):
            collected.append(one_plan)

    return collected


def test_an_ack_is_planned_for_a_fresh_request() -> None:
    """The first thing a request earns is the reaction that says the question arrived."""
    state = one_request_chat(state=RequestState.QUEUED)

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    assert len(planned_acks) == 1

    assert planned_acks[0].request_id == "r-0"

    assert planned_acks[0].origin_message_id == "m-0"


@pytest.mark.parametrize("terminal_state", TERMINAL_REQUEST_STATES)
def test_an_ack_is_not_planned_for_a_terminal_request(terminal_state: RequestState) -> None:
    """A request that has finished is past the point where saying "it arrived" means anything."""
    state = one_request_chat(state=terminal_state)

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    assert planned_acks == []


def test_an_ack_is_not_planned_once_the_answer_has_been_intended() -> None:
    """An ack after the answer is noise: the answer is the stronger acknowledgement."""
    answer_key = post_key_for("r-0", 1, "full")

    intended_answer = pending_text_post(
        post_key=answer_key, part="full", request_id="r-0", revision=1
    )

    state = one_request_chat(state=RequestState.RUNNING, pending_posts=(intended_answer,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    assert planned_acks == []


def test_an_ack_is_not_planned_once_an_earlier_revision_was_answered() -> None:
    """The answer that was already posted answered the question, whatever revision it was at."""
    answered_key = post_key_for("r-0", 2, "full")

    state = one_request_chat(state=RequestState.RUNNING, revision=3, confirmed_keys=(answered_key,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    assert planned_acks == []


def test_an_ack_waits_while_an_earlier_message_is_unsettled_and_recent() -> None:
    """Intake may still turn that earlier message into a request that belongs ahead of this one."""
    undecided_message = message_at(message_id="m-0", seq=0)

    acked_message = message_at(message_id="m-1", seq=1)

    waiting_request = request_at(
        request_id="r-1", origin_message_id="m-1", seq=1, state=RequestState.QUEUED
    )

    state = scripted_state(
        messages=(undecided_message, acked_message),
        requests=(waiting_request,),
        settled_message_ids=("m-1",),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    assert planned_acks == []


def test_an_ack_goes_out_once_the_earlier_message_has_settled() -> None:
    """Settling is intake's answer, and it is what releases the ack without any wait."""
    settled_message = message_at(message_id="m-0", seq=0)

    acked_message = message_at(message_id="m-1", seq=1)

    waiting_request = request_at(
        request_id="r-1", origin_message_id="m-1", seq=1, state=RequestState.QUEUED
    )

    state = scripted_state(
        messages=(settled_message, acked_message),
        requests=(waiting_request,),
        settled_message_ids=("m-0", "m-1"),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    assert len(planned_acks) == 1

    assert planned_acks[0].request_id == "r-1"


def test_the_ack_wait_is_a_strict_boundary_on_the_configured_window() -> None:
    """Exactly ``ack_wait_s`` old is not yet "more than", so the ack waits one microsecond longer.

    The boundary is pinned on both sides in one test because an off-by-one here is the whole
    rule: a window checked with ``>=`` would release the ack a tick early for every message the
    classifier is still thinking about.
    """
    undecided_message = message_at(message_id="m-0", seq=0)

    acked_message = message_at(message_id="m-1", seq=1)

    waiting_request = request_at(
        request_id="r-1", origin_message_id="m-1", seq=1, state=RequestState.QUEUED
    )

    state = scripted_state(
        messages=(undecided_message, acked_message),
        requests=(waiting_request,),
        settled_message_ids=("m-1",),
    )

    exactly_the_window = BASE_TIME + timedelta(seconds=DEFAULT_CONFIG.ack_wait_s)

    at_the_boundary = plan(state, exactly_the_window, DEFAULT_CONFIG)

    assert acks_in(at_the_boundary) == []

    one_tick_later = exactly_the_window + timedelta(microseconds=1)

    just_past_the_boundary = plan(state, one_tick_later, DEFAULT_CONFIG)

    assert len(acks_in(just_past_the_boundary)) == 1


def test_an_ack_is_not_planned_while_its_own_key_is_pending() -> None:
    """The key is the fence: an ack already written down is an ack already decided."""
    ack_key = post_key_for("r-0", 1, "ack")

    intended_ack = pending_reaction_post(post_key=ack_key, message_id="m-0")

    state = one_request_chat(state=RequestState.QUEUED, pending_posts=(intended_ack,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert acks_in(plans) == []


def test_an_ack_is_not_planned_again_once_its_key_is_confirmed() -> None:
    """A confirmed ack has reached the chat, so planning it again would react twice."""
    ack_key = post_key_for("r-0", 1, "ack")

    state = one_request_chat(state=RequestState.QUEUED, confirmed_keys=(ack_key,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert acks_in(plans) == []


def test_an_ack_the_platform_refused_for_good_is_not_planned_again() -> None:
    """A key the platform will refuse every time is as decided as one it accepted.

    This is the half of ``PostFailed`` that lives in the planner. The fold takes the key out of
    ``pending_posts``, which is what lets delivery move on, and a planner that asked only about
    pending and confirmed keys would then see the ack as owed again: plan it, intend it under the
    same key, have it refused again, and append that pair for ever.
    """
    ack_key = post_key_for("r-0", 1, "ack")

    state = one_request_chat(state=RequestState.QUEUED, failed_keys=(ack_key,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert acks_in(plans) == []

    assert plans == ()


def test_an_apology_the_platform_refused_for_good_is_not_planned_again() -> None:
    """The same rule on the other kind of post, which is the one a failed request cannot retry."""
    apology_key = post_key_for("r-0", 1, "apology")

    state = one_request_chat(
        state=RequestState.FAILED,
        failed_keys=(apology_key,),
        failure_reasons=(("r-0", "timeout"),),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert apologies_in(plans) == []

    assert plans == ()


def test_an_amended_request_is_not_acked_again() -> None:
    """The ack key is pinned at the first revision, so five edits still buy one reaction."""
    ack_key = post_key_for("r-0", FIRST_REVISION, "ack")

    state = one_request_chat(state=RequestState.QUEUED, revision=6, confirmed_keys=(ack_key,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert acks_in(plans) == []


def test_a_request_created_after_a_later_one_was_acked_is_still_acked() -> None:
    """The ruling's second half: ascending seq is claimed only over the requests that existed.

    Intake runs one task per burst, so a decision about an earlier message can come back after a
    later message has already become a request and been acked. The ack that is already out cannot
    be unsent, and the only alternative to acking this request late is never acking it at all.
    So the inversion is allowed, and what is pinned here is that the planner neither refuses the
    ack nor tries to reorder anything.
    """
    earlier_message = message_at(message_id="m-0", seq=0)

    later_message = message_at(message_id="m-1", seq=1)

    late_request = request_at(
        request_id="r-0", origin_message_id="m-0", seq=0, state=RequestState.QUEUED
    )

    acked_request = request_at(
        request_id="r-1", origin_message_id="m-1", seq=1, state=RequestState.QUEUED
    )

    later_ack_key = post_key_for("r-1", 1, "ack")

    state = scripted_state(
        messages=(earlier_message, later_message),
        requests=(late_request, acked_request),
        confirmed_keys=(later_ack_key,),
        settled_message_ids=("m-0", "m-1"),
    )

    planned_acks = acks_in(plan(state, BASE_TIME, DEFAULT_CONFIG))

    assert len(planned_acks) == 1

    assert planned_acks[0].request_id == "r-0"

    acked_seq = state.requests[planned_acks[0].request_id].seq

    assert acked_seq < state.requests[make_request_id("r-1")].seq


def test_acks_come_out_in_ascending_seq() -> None:
    """Every ack a step releases is in arrival order, whatever order the ids sort in.

    This is the half of the ack ruling the planner can keep on its own: ascending ``seq`` among
    the requests that exist when the acks are released.
    """
    first_message = message_at(message_id="m-9", seq=0)

    second_message = message_at(message_id="m-5", seq=1)

    third_message = message_at(message_id="m-1", seq=2)

    first_request = request_at(
        request_id="r-z", origin_message_id="m-9", seq=0, state=RequestState.QUEUED
    )

    second_request = request_at(
        request_id="r-m", origin_message_id="m-5", seq=1, state=RequestState.QUEUED
    )

    third_request = request_at(
        request_id="r-a", origin_message_id="m-1", seq=2, state=RequestState.QUEUED
    )

    state = scripted_state(
        messages=(first_message, second_message, third_message),
        requests=(first_request, second_request, third_request),
        settled_message_ids=("m-9", "m-5", "m-1"),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    acked_ids: list[str] = []

    for one_ack in planned_acks:
        acked_ids.append(one_ack.request_id)

    assert acked_ids == ["r-z", "r-m", "r-a"]


def test_a_later_request_is_not_acked_while_an_earlier_message_is_undecided() -> None:
    """One undecided message ahead of both requests holds both acks, not just the nearer one."""
    undecided_message = message_at(message_id="m-0", seq=0)

    first_message = message_at(message_id="m-1", seq=1)

    second_message = message_at(message_id="m-2", seq=2)

    first_request = request_at(
        request_id="r-1", origin_message_id="m-1", seq=1, state=RequestState.QUEUED
    )

    second_request = request_at(
        request_id="r-2", origin_message_id="m-2", seq=2, state=RequestState.QUEUED
    )

    state = scripted_state(
        messages=(undecided_message, first_message, second_message),
        requests=(first_request, second_request),
        settled_message_ids=("m-1", "m-2"),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert acks_in(plans) == []


def test_an_already_acked_earlier_request_does_not_hold_a_later_ack() -> None:
    """Only an ack still owed holds the queue; one already out is not owed."""
    first_message = message_at(message_id="m-0", seq=0)

    second_message = message_at(message_id="m-1", seq=1)

    first_request = request_at(
        request_id="r-0", origin_message_id="m-0", seq=0, state=RequestState.QUEUED
    )

    second_request = request_at(
        request_id="r-1", origin_message_id="m-1", seq=1, state=RequestState.QUEUED
    )

    first_ack_key = post_key_for("r-0", 1, "ack")

    state = scripted_state(
        messages=(first_message, second_message),
        requests=(first_request, second_request),
        confirmed_keys=(first_ack_key,),
        settled_message_ids=("m-0", "m-1"),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    assert len(planned_acks) == 1

    assert planned_acks[0].request_id == "r-1"


def test_an_answer_is_planned_for_a_ready_request_whose_result_is_current() -> None:
    """A READY request with the answer it asked for is released as soon as it is READY."""
    held_result = result_for(request_id="r-0", revision=1)

    state = one_request_chat(state=RequestState.READY, results=(held_result,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_answers = answers_in(plans)

    assert len(planned_answers) == 1

    assert planned_answers[0].request_id == "r-0"

    assert planned_answers[0].revision == 1

    assert planned_answers[0].chunks == (AN_ANSWER,)


@pytest.mark.parametrize("unready_state", NON_TERMINAL_WORKING_STATES)
def test_an_answer_is_not_planned_before_the_request_is_ready(
    unready_state: RequestState,
) -> None:
    """An answer held by a request that is still working is an answer for an older revision."""
    held_result = result_for(request_id="r-0", revision=1)

    state = one_request_chat(state=unready_state, results=(held_result,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert answers_in(plans) == []


def test_an_answer_is_not_planned_when_no_result_is_held() -> None:
    """READY without a result is a state no worker produced, and there is nothing to post."""
    state = one_request_chat(state=RequestState.READY)

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert answers_in(plans) == []


def test_an_answer_is_not_planned_for_a_result_from_an_older_revision() -> None:
    """This is the fencing-token rule: nothing stale ever reaches the chat."""
    stale_result = result_for(request_id="r-0", revision=1)

    state = one_request_chat(state=RequestState.READY, revision=2, results=(stale_result,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert answers_in(plans) == []


def test_an_answer_waits_while_a_dependency_has_not_finished() -> None:
    """Spec section 9 rule 3: a request is held while anything it depends on is still live."""
    first_message = message_at(message_id="m-0", seq=0)

    second_message = message_at(message_id="m-1", seq=1)

    live_dependency = request_at(
        request_id="r-0", origin_message_id="m-0", seq=0, state=RequestState.RUNNING
    )

    dependent_request = request_at(
        request_id="r-1",
        origin_message_id="m-1",
        seq=1,
        state=RequestState.READY,
        depends_on=frozenset({"r-0"}),
    )

    held_result = result_for(request_id="r-1", revision=1)

    state = scripted_state(
        messages=(first_message, second_message),
        requests=(live_dependency, dependent_request),
        results=(held_result,),
        settled_message_ids=("m-0", "m-1"),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert answers_in(plans) == []


@pytest.mark.parametrize("finished_state", TERMINAL_REQUEST_STATES)
def test_an_answer_goes_out_once_every_dependency_has_finished(
    finished_state: RequestState,
) -> None:
    """A cancelled or failed dependency has finished too, or its dependent would wait forever."""
    first_message = message_at(message_id="m-0", seq=0)

    second_message = message_at(message_id="m-1", seq=1)

    finished_dependency = request_at(
        request_id="r-0", origin_message_id="m-0", seq=0, state=finished_state
    )

    dependent_request = request_at(
        request_id="r-1",
        origin_message_id="m-1",
        seq=1,
        state=RequestState.READY,
        depends_on=frozenset({"r-0"}),
    )

    held_result = result_for(request_id="r-1", revision=1)

    state = scripted_state(
        messages=(first_message, second_message),
        requests=(finished_dependency, dependent_request),
        results=(held_result,),
        settled_message_ids=("m-0", "m-1"),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_answers = answers_in(plans)

    assert len(planned_answers) == 1

    assert planned_answers[0].request_id == "r-1"


def test_an_answer_waits_on_a_dependency_this_chat_never_created() -> None:
    """An id in no request's place has not finished, so its dependent stays held rather than out.

    A legal log cannot reach this, because ``ChatState`` refuses a request created on an unknown
    dependency. It is held anyway: a corrupted log should stall one answer, not post it as if the
    thing it waits for had happened.
    """
    only_message = message_at(message_id="m-0", seq=0)

    dependent_request = request_at(
        request_id="r-0",
        origin_message_id="m-0",
        seq=0,
        state=RequestState.READY,
        depends_on=frozenset({"r-missing"}),
    )

    held_result = result_for(request_id="r-0", revision=1)

    state = scripted_state(
        messages=(only_message,),
        requests=(dependent_request,),
        results=(held_result,),
        settled_message_ids=("m-0",),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert answers_in(plans) == []


def two_questions_from_one_user(*, earlier_state: RequestState) -> ChatState:
    """Return a chat where Alice asked twice and only the later question is READY."""
    first_message = message_at(message_id="m-0", seq=0, sender=ALICE)

    second_message = message_at(message_id="m-1", seq=1, sender=ALICE)

    earlier_request = request_at(
        request_id="r-0",
        origin_message_id="m-0",
        seq=0,
        state=earlier_state,
        requester=ALICE,
    )

    later_request = request_at(
        request_id="r-1",
        origin_message_id="m-1",
        seq=1,
        state=RequestState.READY,
        requester=ALICE,
    )

    held_result = result_for(request_id="r-1", revision=1)

    built_state = scripted_state(
        messages=(first_message, second_message),
        requests=(earlier_request, later_request),
        results=(held_result,),
        settled_message_ids=("m-0", "m-1"),
    )

    return built_state


def test_per_requester_order_holds_an_answer_behind_that_user_earlier_question() -> None:
    """With the option on, a user's answers come out in the order that user asked."""
    state = two_questions_from_one_user(earlier_state=RequestState.RUNNING)

    plans = plan(state, BASE_TIME, PER_REQUESTER_CONFIG)

    assert answers_in(plans) == []


def test_per_requester_order_releases_the_answer_once_the_earlier_one_has_finished() -> None:
    """The hold lifts the moment the earlier question is no longer owed an answer."""
    state = two_questions_from_one_user(earlier_state=RequestState.POSTED)

    plans = plan(state, BASE_TIME, PER_REQUESTER_CONFIG)

    planned_answers = answers_in(plans)

    assert len(planned_answers) == 1

    assert planned_answers[0].request_id == "r-1"


def test_per_requester_order_is_off_by_default() -> None:
    """The same chat releases the later answer at once when the option is not set."""
    state = two_questions_from_one_user(earlier_state=RequestState.RUNNING)

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_answers = answers_in(plans)

    assert len(planned_answers) == 1

    assert planned_answers[0].request_id == "r-1"


def test_per_requester_order_does_not_hold_an_answer_behind_another_user() -> None:
    """The rule is per requester, so Bob's unfinished question never delays Alice's answer."""
    first_message = message_at(message_id="m-0", seq=0, sender=BOB)

    second_message = message_at(message_id="m-1", seq=1, sender=ALICE)

    bobs_request = request_at(
        request_id="r-0",
        origin_message_id="m-0",
        seq=0,
        state=RequestState.RUNNING,
        requester=BOB,
    )

    alices_request = request_at(
        request_id="r-1",
        origin_message_id="m-1",
        seq=1,
        state=RequestState.READY,
        requester=ALICE,
    )

    held_result = result_for(request_id="r-1", revision=1)

    state = scripted_state(
        messages=(first_message, second_message),
        requests=(bobs_request, alices_request),
        results=(held_result,),
        settled_message_ids=("m-0", "m-1"),
    )

    plans = plan(state, BASE_TIME, PER_REQUESTER_CONFIG)

    planned_answers = answers_in(plans)

    assert len(planned_answers) == 1

    assert planned_answers[0].request_id == "r-1"


def test_per_requester_order_ignores_a_later_question_from_the_same_user() -> None:
    """Only *earlier* questions hold an answer, or two READY requests would deadlock each other."""
    first_message = message_at(message_id="m-0", seq=0, sender=ALICE)

    second_message = message_at(message_id="m-1", seq=1, sender=ALICE)

    ready_request = request_at(
        request_id="r-0",
        origin_message_id="m-0",
        seq=0,
        state=RequestState.READY,
        requester=ALICE,
    )

    later_request = request_at(
        request_id="r-1",
        origin_message_id="m-1",
        seq=1,
        state=RequestState.RUNNING,
        requester=ALICE,
    )

    held_result = result_for(request_id="r-0", revision=1)

    state = scripted_state(
        messages=(first_message, second_message),
        requests=(ready_request, later_request),
        results=(held_result,),
        settled_message_ids=("m-0", "m-1"),
    )

    plans = plan(state, BASE_TIME, PER_REQUESTER_CONFIG)

    planned_answers = answers_in(plans)

    assert len(planned_answers) == 1

    assert planned_answers[0].request_id == "r-0"


def test_an_answer_is_not_planned_while_its_key_is_pending() -> None:
    """A READY request whose answer is already written down must not be answered twice."""
    answer_key = post_key_for("r-0", 1, "full")

    intended_answer = pending_text_post(
        post_key=answer_key, part="full", request_id="r-0", revision=1
    )

    held_result = result_for(request_id="r-0", revision=1)

    state = one_request_chat(
        state=RequestState.READY, results=(held_result,), pending_posts=(intended_answer,)
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert answers_in(plans) == []


def test_an_answer_is_not_planned_once_its_key_is_confirmed() -> None:
    """A confirmed answer has reached the chat; the same key must never be decided twice."""
    answer_key = post_key_for("r-0", 1, "full")

    held_result = result_for(request_id="r-0", revision=1)

    state = one_request_chat(
        state=RequestState.READY, results=(held_result,), confirmed_keys=(answer_key,)
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert answers_in(plans) == []


def test_an_amended_answer_restates_the_question_before_the_answer() -> None:
    """Spec section 9 rule 5: an amended answer opens with a one-line restatement."""
    held_result = result_for(request_id="r-0", revision=2)

    state = one_request_chat(
        state=RequestState.READY, revision=2, results=(held_result,), question="only last 5 years"
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_answers = answers_in(plans)

    expected_text = f"(updated: only last 5 years){PARAGRAPH_BREAK}{AN_ANSWER}"

    assert planned_answers[0].chunks == (expected_text,)


def test_an_unamended_answer_carries_no_restatement() -> None:
    """A first answer has nothing to restate, so the text is the answer and nothing else."""
    held_result = result_for(request_id="r-0", revision=1)

    state = one_request_chat(state=RequestState.READY, results=(held_result,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_answers = answers_in(plans)

    assert planned_answers[0].chunks == (AN_ANSWER,)


def test_every_answer_quotes_the_message_the_question_arrived_on() -> None:
    """Spec section 9 rule 5: every answer is a reply to ``origin_message_id``."""
    long_answer = "p" * 5000

    held_result = result_for(request_id="r-0", revision=1, answer=long_answer)

    state = one_request_chat(state=RequestState.READY, results=(held_result,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_answers = answers_in(plans)

    assert planned_answers[0].reply_to == "m-0"

    assert len(planned_answers[0].chunks) > 1


def test_answers_come_out_in_ascending_seq() -> None:
    """Two answers released at once still reach the chat in the order the questions arrived."""
    first_message = message_at(message_id="m-9", seq=0)

    second_message = message_at(message_id="m-1", seq=1)

    first_request = request_at(
        request_id="r-z", origin_message_id="m-9", seq=0, state=RequestState.READY
    )

    second_request = request_at(
        request_id="r-a", origin_message_id="m-1", seq=1, state=RequestState.READY
    )

    first_result = result_for(request_id="r-z", revision=1)

    second_result = result_for(request_id="r-a", revision=1)

    state = scripted_state(
        messages=(first_message, second_message),
        requests=(first_request, second_request),
        results=(first_result, second_result),
        settled_message_ids=("m-9", "m-1"),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_answers = answers_in(plans)

    answered_ids: list[str] = []

    for one_answer in planned_answers:
        answered_ids.append(one_answer.request_id)

    assert answered_ids == ["r-z", "r-a"]


def chunks_for(*, answer: str, limit: int) -> tuple[str, ...]:
    """Return the chunks ``plan`` splits one answer into at one post limit."""
    held_result = result_for(request_id="r-0", revision=1, answer=answer)

    state = one_request_chat(state=RequestState.READY, results=(held_result,))

    config = evolve(DEFAULT_CONFIG, max_post_chars=limit)

    plans = plan(state, BASE_TIME, config)

    planned_answers = answers_in(plans)

    chunks = planned_answers[0].chunks

    return chunks


def marker_for(*, chunk_index: int, chunk_count: int) -> str:
    """Return the ``(i/n)`` suffix the chunk at one index of one batch carries."""
    chunk_number = chunk_index + 1

    marker = f" ({chunk_number}/{chunk_count})"

    return marker


def every_chunk_is_marked(chunks: tuple[str, ...]) -> bool:
    """Report whether every chunk ends with the marker its position in the batch implies."""
    chunk_count = len(chunks)

    chunk_index = 0

    while chunk_index < chunk_count:
        marker = marker_for(chunk_index=chunk_index, chunk_count=chunk_count)

        if not chunks[chunk_index].endswith(marker):
            batch_is_unmarked = False

            return batch_is_unmarked

        chunk_index = chunk_index + 1

    batch_is_marked = True

    return batch_is_marked


def bodies_without_markers(chunks: tuple[str, ...]) -> tuple[str, ...]:
    """Return the chunk texts with their ``(i/n)`` suffixes taken back off."""
    batch_is_marked = every_chunk_is_marked(chunks)

    if not batch_is_marked:
        return chunks

    chunk_count = len(chunks)

    bodies: list[str] = []

    chunk_index = 0

    while chunk_index < chunk_count:
        marker = marker_for(chunk_index=chunk_index, chunk_count=chunk_count)

        one_chunk = chunks[chunk_index]

        body_length = len(one_chunk) - len(marker)

        bodies.append(one_chunk[:body_length])

        chunk_index = chunk_index + 1

    return tuple(bodies)


def test_a_short_answer_is_one_chunk_and_carries_no_marker() -> None:
    """A single post is not part of a batch, so numbering it would be noise."""
    chunks = chunks_for(answer=AN_ANSWER, limit=SMALLEST_LIMIT)

    assert chunks == (AN_ANSWER,)


def test_the_chunk_marker_is_counted_inside_the_limit() -> None:
    """The suffix must not push a chunk over the limit, which a split-then-label does.

    The arithmetic is the same shape it was at a limit of ten, measured at the smallest limit a
    config may now carry: counting the six-character suffix leaves bodies of 494, so four chunks
    land on exactly the limit and the fifth is short. Splitting first and labelling afterwards
    would give a first chunk of 506, so the two implementations disagree on both the chunk count
    and the longest chunk.
    """
    body_budget = SMALLEST_LIMIT - len(" (5/5)")

    chunks = chunks_for(answer="x" * (4 * body_budget + body_budget - 2), limit=SMALLEST_LIMIT)

    assert chunks == (
        "x" * body_budget + " (1/5)",
        "x" * body_budget + " (2/5)",
        "x" * body_budget + " (3/5)",
        "x" * body_budget + " (4/5)",
        "x" * (body_budget - 2) + " (5/5)",
    )

    assert len(chunks[0]) == SMALLEST_LIMIT


def test_a_marker_that_grows_a_digit_is_still_counted_inside_the_limit() -> None:
    """Eleven chunks need a wider suffix than two, and the budget has to follow it round.

    This length settles only after the assumed count has been raised twice, because the first
    round's ten bodies need a two-digit marker and that narrower budget then makes eleven. The
    budget is held to the *widest* marker in the batch, so the chunk carrying the two-digit index
    lands on exactly the limit and the one-digit ones come out a character short.
    """
    chunks = chunks_for(answer="x" * 4940, limit=SMALLEST_LIMIT)

    assert len(chunks) == 11

    longest_chunk_length = 0

    for one_chunk in chunks:
        if len(one_chunk) > longest_chunk_length:
            longest_chunk_length = len(one_chunk)

    assert longest_chunk_length == SMALLEST_LIMIT

    assert chunks[0] == "x" * 492 + " (1/11)"

    assert chunks[9] == "x" * 492 + " (10/11)"

    assert chunks[10] == "x" * 20 + " (11/11)"


def test_a_split_at_paragraphs_keeps_each_break_with_the_chunk_before_it() -> None:
    """The common shape: a text of plain paragraphs is cut at every paragraph it can be.

    This case says nothing about *preferring* paragraphs, and the test below is the one that
    does. Both rules cut a ``\\n\\n`` at the same index, because the second newline of the pair
    is the last newline before the break: the last line break and the end of the last paragraph
    are the same place, so this text cannot tell the two apart.
    """
    answer = "a" * 250 + PARAGRAPH_BREAK + "b" * 250 + PARAGRAPH_BREAK + "c" * 250

    chunks = chunks_for(answer=answer, limit=SMALLEST_LIMIT)

    assert chunks == (
        "a" * 250 + PARAGRAPH_BREAK + " (1/3)",
        "b" * 250 + PARAGRAPH_BREAK + " (2/3)",
        "c" * 250 + " (3/3)",
    )


def test_a_split_prefers_a_paragraph_boundary_over_a_later_line_break() -> None:
    """Paragraphs first, even when a line break would fit more into the chunk.

    The two rules only differ when a lone newline falls *after* the last paragraph break and
    still inside the budget: the paragraph cut is then the shorter one, and a cut-at-the-last-
    newline rule would take the longer. A mutation that deleted the paragraph search entirely
    survived the paragraph test above for exactly this reason, so this text is built to separate
    them: the budget is 494 characters and holds the paragraph break at 400, fifty more
    characters, and a lone newline at 452.
    """
    answer = "a" * 400 + PARAGRAPH_BREAK + "b" * 50 + LINE_BREAK + "c" * 600

    chunks = chunks_for(answer=answer, limit=SMALLEST_LIMIT)

    assert chunks == (
        "a" * 400 + PARAGRAPH_BREAK + " (1/4)",
        "b" * 50 + LINE_BREAK + " (2/4)",
        "c" * 494 + " (3/4)",
        "c" * 106 + " (4/4)",
    )


def test_a_split_falls_back_to_a_line_break() -> None:
    """With no paragraph inside the budget, the last line break is the next best cut."""
    answer = "a" * 250 + LINE_BREAK + "b" * 250 + LINE_BREAK + "c" * 250

    chunks = chunks_for(answer=answer, limit=SMALLEST_LIMIT)

    assert chunks == (
        "a" * 250 + LINE_BREAK + " (1/3)",
        "b" * 250 + LINE_BREAK + " (2/3)",
        "c" * 250 + " (3/3)",
    )


def test_a_split_falls_back_to_a_hard_cut() -> None:
    """Text with no break at all is still posted, cut at the budget rather than refused."""
    chunks = chunks_for(answer="x" * 1482, limit=SMALLEST_LIMIT)

    rejoined = "".join(bodies_without_markers(chunks))

    assert rejoined == "x" * 1482

    assert len(chunks) == 3


def test_the_longest_answer_there_is_still_carries_its_numbering() -> None:
    """At the smallest limit a config may carry, no answer is too long for a marker to fit.

    The marker is counted inside the limit, so a small enough limit would have to give up the
    numbering to stay under it. ``MIN_MAX_POST_CHARS`` is what makes that unreachable, and this
    is the boundary: the longest answer the log can hold, split at the lowest limit a config can
    ask for, still numbers every chunk and still fits.
    """
    longest_answer = "x" * MAX_ANSWER_LENGTH

    chunks = chunks_for(answer=longest_answer, limit=SMALLEST_LIMIT)

    assert every_chunk_is_marked(chunks) is True

    for one_chunk in chunks:
        assert len(one_chunk) <= SMALLEST_LIMIT

    assert "".join(bodies_without_markers(chunks)) == longest_answer

    widest_marker = f" ({len(chunks)}/{len(chunks)})"

    assert len(widest_marker) < SMALLEST_LIMIT


def test_a_post_limit_above_what_a_post_allows_is_capped() -> None:
    """``max_post_chars`` is bounded only below, and an over-long chunk cannot be posted."""
    chunks = chunks_for(answer="x" * 5000, limit=10000)

    assert len(chunks) == 2

    for one_chunk in chunks:
        assert len(one_chunk) <= MAX_TEXT_LENGTH

    assert len(chunks[0]) == MAX_TEXT_LENGTH


SHORT_CHUNKING_TEXTS = st.text(alphabet="ab\n", min_size=1, max_size=40)

LONG_CHUNKING_TEXTS = st.text(alphabet="ab\n", min_size=MIN_MAX_POST_CHARS, max_size=5000)

NUMBERED_CHUNKING_TEXTS = st.text(alphabet="ab\n", min_size=4940, max_size=5000)

CHUNKING_TEXTS = st.one_of(SHORT_CHUNKING_TEXTS, LONG_CHUNKING_TEXTS, NUMBERED_CHUNKING_TEXTS)
"""The answers the four chunking properties run over, drawn from three bands on purpose.

``MIN_MAX_POST_CHARS`` refuses the limits part 1.6 drew from, and at a limit of 500 a plain
``st.text(max_size=5000)`` is vacuous: measured at the gate's profile, the longest text it drew
in 200 examples was 41 characters, so **no draw split at all**. The short band keeps the
single-chunk case the marker property needs, the long band forces a split, and the third forces
enough chunks for a two-digit marker, which the long band reached in no draw.
"""

CHUNKING_LIMITS = st.integers(min_value=MIN_MAX_POST_CHARS, max_value=MIN_MAX_POST_CHARS + 20)


@given(CHUNKING_TEXTS, CHUNKING_LIMITS)
def test_chunks_join_back_to_the_text_they_came_from(answer: str, limit: int) -> None:
    """Chunking may only move where the text is cut, never what the text says."""
    chunks = chunks_for(answer=answer, limit=limit)

    rejoined = "".join(bodies_without_markers(chunks))

    assert rejoined == answer


@given(CHUNKING_TEXTS, CHUNKING_LIMITS)
def test_every_chunk_is_within_the_limit(answer: str, limit: int) -> None:
    """The whole point of chunking is that no chunk is longer than a post may be."""
    chunks = chunks_for(answer=answer, limit=limit)

    for one_chunk in chunks:
        assert len(one_chunk) <= limit


@given(CHUNKING_TEXTS, CHUNKING_LIMITS)
def test_chunking_is_deterministic(answer: str, limit: int) -> None:
    """The same answer at the same limit splits the same way every time it is planned."""
    first_chunks = chunks_for(answer=answer, limit=limit)

    second_chunks = chunks_for(answer=answer, limit=limit)

    assert first_chunks == second_chunks


@given(CHUNKING_TEXTS, CHUNKING_LIMITS)
def test_a_single_chunk_never_carries_a_marker(answer: str, limit: int) -> None:
    """A batch of one is not a batch, so nothing is numbered one of one."""
    chunks = chunks_for(answer=answer, limit=limit)

    chunk_count = len(chunks)

    if chunk_count == MIN_CHUNK_COUNT:
        assert chunks[0] == answer


def test_a_deep_request_gets_a_status_line_once_it_has_waited_long_enough() -> None:
    """Spec section 9: a deep request says "On it" after ``status_after_s``, measured from arrival.

    The boundary is pinned on both sides here, because "or more" is the rule and a window checked
    with a strict ``>`` would hold the only reassurance the chat gets for one extra tick.
    """
    state = one_request_chat(state=RequestState.RUNNING, cost_class="deep")

    one_tick_early = (
        BASE_TIME + timedelta(seconds=DEFAULT_CONFIG.status_after_s) - timedelta(microseconds=1)
    )

    before_the_window = plan(state, one_tick_early, DEFAULT_CONFIG)

    assert statuses_in(before_the_window) == []

    exactly_the_window = BASE_TIME + timedelta(seconds=DEFAULT_CONFIG.status_after_s)

    at_the_window = plan(state, exactly_the_window, DEFAULT_CONFIG)

    planned_statuses = statuses_in(at_the_window)

    assert len(planned_statuses) == 1

    assert planned_statuses[0].text == f"{STATUS_WORKING_PREFIX}{A_QUESTION}"

    assert planned_statuses[0].reply_to == "m-0"

    assert planned_statuses[0].revision == 1


@pytest.mark.parametrize("cheap_cost_class", ["quick", "medium"])
def test_only_a_deep_request_gets_a_working_status_line(cheap_cost_class: str) -> None:
    """A quick answer arrives before a status line would help, so the line is only noise."""
    state = one_request_chat(state=RequestState.RUNNING, cost_class=cheap_cost_class)

    plans = plan(state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    assert statuses_in(plans) == []


def test_a_ready_request_gets_no_status_line() -> None:
    """The answer is one step away, so promising to work on it would land after the answer."""
    held_result = result_for(request_id="r-0", revision=1)

    state = one_request_chat(state=RequestState.READY, cost_class="deep", results=(held_result,))

    plans = plan(state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    assert statuses_in(plans) == []


@pytest.mark.parametrize("terminal_state", TERMINAL_REQUEST_STATES)
def test_a_terminal_request_gets_no_status_line(terminal_state: RequestState) -> None:
    """Nothing is being worked on any more, whichever way the request finished."""
    state = one_request_chat(state=terminal_state, cost_class="deep", revision=2)

    plans = plan(state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    assert statuses_in(plans) == []


def test_an_amended_request_says_so_without_waiting() -> None:
    """An edit needs acknowledging now: the user is waiting to know it was taken."""
    state = one_request_chat(state=RequestState.QUEUED, revision=2, question="only last 5 years")

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_statuses = statuses_in(plans)

    assert len(planned_statuses) == 1

    assert planned_statuses[0].text == f"{STATUS_UPDATED_PREFIX} #2: only last 5 years"

    assert planned_statuses[0].revision == 2


def test_an_amended_deep_request_says_updated_rather_than_on_it() -> None:
    """Both rules fit, one key: the edit is the news, so the amendment line wins.

    ``post_key_for`` keys both lines at ``{request}:{revision}:status``, so only one of them can
    ever be posted for a revision. Choosing here rather than letting the key decide is what makes
    which one it is a rule instead of an accident of order.
    """
    state = one_request_chat(state=RequestState.RUNNING, revision=3, cost_class="deep")

    plans = plan(state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    planned_statuses = statuses_in(plans)

    assert len(planned_statuses) == 1

    assert planned_statuses[0].text == f"{STATUS_UPDATED_PREFIX} #3: {A_QUESTION}"


def test_a_status_line_is_not_planned_while_its_key_is_pending() -> None:
    """The ``status`` part is what makes these idempotent, and the key is the whole fence."""
    status_key = post_key_for("r-0", 1, "status")

    intended_status = pending_text_post(
        post_key=status_key, part="status", request_id="r-0", revision=1
    )

    state = one_request_chat(
        state=RequestState.RUNNING, cost_class="deep", pending_posts=(intended_status,)
    )

    plans = plan(state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    assert statuses_in(plans) == []


def test_a_status_line_is_planned_once_per_revision() -> None:
    """A confirmed line for revision one does not cover revision two, which is new news."""
    first_status_key = post_key_for("r-0", 1, "status")

    state = one_request_chat(
        state=RequestState.RUNNING,
        revision=2,
        cost_class="deep",
        confirmed_keys=(first_status_key,),
    )

    plans = plan(state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    planned_statuses = statuses_in(plans)

    assert len(planned_statuses) == 1

    assert planned_statuses[0].revision == 2

    second_status_key = post_key_for("r-0", 2, "status")

    settled_state = one_request_chat(
        state=RequestState.RUNNING,
        revision=2,
        cost_class="deep",
        confirmed_keys=(first_status_key, second_status_key),
    )

    settled_plans = plan(settled_state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    assert statuses_in(settled_plans) == []


def test_every_failure_reason_has_words_a_member_can_read() -> None:
    """A reason with no phrase would reach a chat as its own slug, which is the whole point.

    The apology interpolates the reason deliberately, so two requests that died of different
    causes do not read alike. That only works while every reason has words, so the table is held
    exhaustive here rather than trusted: a reason added without a phrase fails this test instead of
    telling a member "budget_turns".
    """
    every_reason = get_args(FailureReason)

    for one_reason in every_reason:
        assert one_reason in APOLOGY_REASON_WORDS, (
            f"{one_reason} has no member-facing words, so it would reach a chat as a slug"
        )

    assert len(APOLOGY_REASON_WORDS) == len(every_reason), "the table names a reason that is gone"


def test_a_failed_request_gets_one_apology_quoting_its_question() -> None:
    """Spec section 4: retries exhausted posts a short apology quoting the question."""
    state = one_request_chat(
        state=RequestState.FAILED,
        question="how did TSLA do?",
        failure_reasons=(("r-0", "timeout"),),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_apologies = apologies_in(plans)

    assert len(planned_apologies) == 1

    assert planned_apologies[0].text == APOLOGY_WITH_REASON.format(
        reason=APOLOGY_REASON_WORDS["timeout"]
    )

    assert APOLOGY_REASON_WORDS["timeout"] in planned_apologies[0].text

    assert "timeout" not in planned_apologies[0].text, "the slug itself must not reach the chat"

    assert planned_apologies[0].reply_to == "m-0"

    assert planned_apologies[0].revision == 1


@pytest.mark.parametrize(
    "other_state",
    [
        RequestState.WAITING,
        RequestState.QUEUED,
        RequestState.RUNNING,
        RequestState.READY,
        RequestState.POSTED,
        RequestState.CANCELLED,
    ],
)
def test_a_request_that_has_not_failed_gets_no_apology(other_state: RequestState) -> None:
    """Only exhausted retries owe an apology; a cancel was asked for and a post succeeded."""
    state = one_request_chat(state=other_state)

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert apologies_in(plans) == []


def test_an_apology_is_planned_only_once() -> None:
    """A FAILED request is terminal, so its revision never moves and its key never changes."""
    apology_key = post_key_for("r-0", 1, "apology")

    state = one_request_chat(state=RequestState.FAILED, confirmed_keys=(apology_key,))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert apologies_in(plans) == []


def test_nothing_at_all_is_planned_for_a_cancelled_request() -> None:
    """A cancel is the user saying they no longer want it, so no post of any kind is owed.

    The chat is set up so that every other rule would fire: the result is held at the current
    revision, the request is deep and long past its status window, and no key has been taken.
    """
    held_result = result_for(request_id="r-0", revision=1)

    state = one_request_chat(
        state=RequestState.CANCELLED, cost_class="deep", results=(held_result,)
    )

    plans = plan(state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    assert plans == ()


def test_an_empty_chat_plans_nothing() -> None:
    """Totality starts here: no requests, no messages, no plans and no exception."""
    plans = plan(empty(CHAT_ID), BASE_TIME, DEFAULT_CONFIG)

    assert plans == ()


def test_the_output_is_acks_then_answers_then_statuses_then_apologies() -> None:
    """One order for the whole batch, so the chat reads the same whatever fired in one step."""
    messages = (
        message_at(message_id="m-0", seq=0),
        message_at(message_id="m-1", seq=1),
        message_at(message_id="m-2", seq=2),
        message_at(message_id="m-3", seq=3),
    )

    requests = (
        request_at(request_id="r-0", origin_message_id="m-0", seq=0, state=RequestState.QUEUED),
        request_at(request_id="r-1", origin_message_id="m-1", seq=1, state=RequestState.READY),
        request_at(
            request_id="r-2",
            origin_message_id="m-2",
            seq=2,
            state=RequestState.RUNNING,
            cost_class="deep",
        ),
        request_at(request_id="r-3", origin_message_id="m-3", seq=3, state=RequestState.FAILED),
    )

    held_result = result_for(request_id="r-1", revision=1)

    state = scripted_state(
        messages=messages,
        requests=requests,
        results=(held_result,),
        settled_message_ids=("m-0", "m-1", "m-2", "m-3"),
    )

    plans = plan(state, BASE_TIME + timedelta(hours=1), DEFAULT_CONFIG)

    plan_kinds: list[str] = []

    for one_plan in plans:
        plan_kinds.append(type(one_plan).__name__)

    assert plan_kinds == [
        "AckPlan",
        "AckPlan",
        "AckPlan",
        "AnswerPlan",
        "StatusPlan",
        "ApologyPlan",
    ]


GOLDEN_PARAGRAPH_FILE = "policy_chunking_paragraphs.json"

GOLDEN_UNBROKEN_FILE = "policy_chunking_hard_cut.json"


def golden_paragraph_answer() -> str:
    """Return a 9,000 character answer made of paragraphs of differing lengths.

    The lengths come from a fixed arithmetic step rather than a random draw, so the golden file
    below pins one text and not one seed, and the last paragraph takes whatever length makes the
    whole answer exactly 9,000 characters.
    """
    paragraphs: list[str] = []

    separator_length = len(PARAGRAPH_BREAK)

    used_length = 0

    paragraph_index = 0

    last_paragraph_index = GOLDEN_PARAGRAPH_COUNT - 1

    while paragraph_index < last_paragraph_index:
        letter_position = paragraph_index % len(GOLDEN_ALPHABET)

        letter = GOLDEN_ALPHABET[letter_position]

        extra_length = (paragraph_index * GOLDEN_PARAGRAPH_STEP) % GOLDEN_PARAGRAPH_SPREAD

        paragraph_length = GOLDEN_PARAGRAPH_BASE + extra_length

        paragraphs.append(letter * paragraph_length)

        used_length = used_length + paragraph_length + separator_length

        paragraph_index = paragraph_index + 1

    last_letter_position = last_paragraph_index % len(GOLDEN_ALPHABET)

    last_letter = GOLDEN_ALPHABET[last_letter_position]

    last_length = GOLDEN_ANSWER_LENGTH - used_length

    paragraphs.append(last_letter * last_length)

    answer = PARAGRAPH_BREAK.join(paragraphs)

    return answer


def golden_unbroken_answer() -> str:
    """Return a 9,000 character answer with no paragraph break and no line break anywhere."""
    letters: list[str] = []

    position = 0

    while position < GOLDEN_ANSWER_LENGTH:
        letter_position = position % len(GOLDEN_ALPHABET)

        letters.append(GOLDEN_ALPHABET[letter_position])

        position = position + 1

    answer = "".join(letters)

    return answer


def read_golden_chunks(name: str) -> dict[str, Any]:
    """Return one recorded chunking, read from ``tests/golden``."""
    tests_root = pathlib.Path(__file__).parents[2]

    golden_file = tests_root / GOLDEN_DIRECTORY / name

    golden_text = golden_file.read_text(encoding="utf-8")

    recorded = json.loads(golden_text)

    return recorded


def test_a_nine_thousand_character_answer_with_paragraphs_matches_its_golden_chunks() -> None:
    """The whole paragraph path is pinned byte for byte, not just its shape.

    Each chunk but the last ends on a paragraph break, which is the claim the golden file exists
    to keep: a future change to the cut order would still produce three chunks of a legal length,
    and only the recorded text would notice.
    """
    answer = golden_paragraph_answer()

    assert len(answer) == GOLDEN_ANSWER_LENGTH

    chunks = chunks_for(answer=answer, limit=DEFAULT_CONFIG.max_post_chars)

    recorded = read_golden_chunks(GOLDEN_PARAGRAPH_FILE)

    assert recorded["answer_length"] == GOLDEN_ANSWER_LENGTH

    assert recorded["limit"] == DEFAULT_CONFIG.max_post_chars

    assert list(chunks) == recorded["chunks"]

    bodies = bodies_without_markers(chunks)

    assert "".join(bodies) == answer

    body_index = 0

    last_body_index = len(bodies) - 1

    while body_index < last_body_index:
        assert bodies[body_index].endswith(PARAGRAPH_BREAK)

        body_index = body_index + 1


def test_a_nine_thousand_character_answer_with_no_break_points_matches_its_golden_chunks() -> None:
    """The hard-cut path is pinned too, and it is the path that lands exactly on the limit."""
    answer = golden_unbroken_answer()

    assert len(answer) == GOLDEN_ANSWER_LENGTH

    assert LINE_BREAK not in answer

    chunks = chunks_for(answer=answer, limit=DEFAULT_CONFIG.max_post_chars)

    recorded = read_golden_chunks(GOLDEN_UNBROKEN_FILE)

    assert recorded["answer_length"] == GOLDEN_ANSWER_LENGTH

    assert recorded["limit"] == DEFAULT_CONFIG.max_post_chars

    assert list(chunks) == recorded["chunks"]

    assert len(chunks[0]) == DEFAULT_CONFIG.max_post_chars

    bodies = bodies_without_markers(chunks)

    assert "".join(bodies) == answer


def keys_for_plan(one_plan: Any) -> list[str]:
    """Return every post key one plan would be sent under."""
    if isinstance(one_plan, AckPlan):
        ack_key = post_key_for(one_plan.request_id, ACK_REVISION, "ack")

        return [ack_key]

    if isinstance(one_plan, AnswerPlan):
        answer_keys: list[str] = []

        chunk_index = 0

        while chunk_index < len(one_plan.chunks):
            answer_keys.append(
                post_key_for(one_plan.request_id, one_plan.revision, "full", chunk_index)
            )

            chunk_index = chunk_index + 1

        return answer_keys

    if isinstance(one_plan, StatusPlan):
        status_key = post_key_for(one_plan.request_id, one_plan.revision, "status")

        return [status_key]

    apology_key = post_key_for(one_plan.request_id, one_plan.revision, "apology")

    return [apology_key]


def plan_rendering(plans: tuple[Any, ...]) -> list[str]:
    """Return one canonical text per plan, so two runs can be compared byte for byte."""
    rendered: list[str] = []

    for one_plan in plans:
        rendered.append(f"{type(one_plan).__name__}:{canonical_json(one_plan)}")

    return rendered


ANY_HISTORIES = st.one_of(CHAT_HISTORIES, BUSY_CHAT_HISTORIES)

PLAN_OFFSETS = st.integers(min_value=-5, max_value=600)

PLAN_POST_LIMITS = st.integers(min_value=MIN_MAX_POST_CHARS, max_value=MAX_TEXT_LENGTH)


@slow_property
@given(ANY_HISTORIES, PLAN_OFFSETS, st.booleans(), PLAN_POST_LIMITS)
def test_plan_never_raises_on_any_state_a_history_can_reach(
    history: ChatHistory, offset_seconds: int, order_per_requester: bool, max_post_chars: int
) -> None:
    """Totality is the property the outbox rests on: it calls ``plan`` after every single event."""
    state = fold(history.chat_id, history.events)

    now = HISTORY_START + timedelta(seconds=offset_seconds)

    config = evolve(
        DEFAULT_CONFIG,
        order_per_requester=order_per_requester,
        max_post_chars=max_post_chars,
    )

    plans = plan(state, now, config)

    assert isinstance(plans, tuple)


@slow_property
@given(ANY_HISTORIES, PLAN_OFFSETS, st.booleans())
def test_plan_is_deterministic_on_any_state_a_history_can_reach(
    history: ChatHistory, offset_seconds: int, order_per_requester: bool
) -> None:
    """Two folds of one log plan the same posts, down to the canonical bytes of each plan."""
    first_state = fold(history.chat_id, history.events)

    second_state = fold(history.chat_id, history.events)

    now = HISTORY_START + timedelta(seconds=offset_seconds)

    config = evolve(DEFAULT_CONFIG, order_per_requester=order_per_requester)

    first_plans = plan(first_state, now, config)

    second_plans = plan(second_state, now, config)

    assert plan_rendering(first_plans) == plan_rendering(second_plans)


@slow_property
@given(ANY_HISTORIES, PLAN_OFFSETS, st.booleans())
def test_plan_never_decides_a_key_that_is_already_taken_or_taken_twice(
    history: ChatHistory, offset_seconds: int, order_per_requester: bool
) -> None:
    """Spec section 9's idempotency rests on this: one key, one post, decided once.

    A key the platform refused for good counts as decided, because ``PostFailed`` is what frees
    it from ``pending_posts`` and nothing else would stop the planner deciding it again.
    """
    state = fold(history.chat_id, history.events)

    now = HISTORY_START + timedelta(seconds=offset_seconds)

    config = evolve(DEFAULT_CONFIG, order_per_requester=order_per_requester)

    plans = plan(state, now, config)

    decided_keys: list[str] = []

    for one_plan in plans:
        for one_key in keys_for_plan(one_plan):
            assert one_key not in state.pending_posts

            assert one_key not in state.confirmed_posts

            assert one_key not in state.failed_posts

            assert one_key not in decided_keys

            decided_keys.append(one_key)


@slow_property
@given(ANY_HISTORIES, PLAN_OFFSETS, st.booleans())
def test_plan_never_plans_anything_for_a_cancelled_request(
    history: ChatHistory, offset_seconds: int, order_per_requester: bool
) -> None:
    """The cancel fence has to hold on every path, not only the one a scripted test walks."""
    state = fold(history.chat_id, history.events)

    now = HISTORY_START + timedelta(seconds=offset_seconds)

    config = evolve(DEFAULT_CONFIG, order_per_requester=order_per_requester)

    plans = plan(state, now, config)

    for one_plan in plans:
        assert not isinstance(one_plan, ClarifyPlan), (
            f"plan released a clarification, which it never does: {one_plan}"
        )

        planned_request = state.requests[one_plan.request_id]

        assert planned_request.state != RequestState.CANCELLED


@slow_property
@given(ANY_HISTORIES, PLAN_OFFSETS)
def test_acks_are_always_planned_in_ascending_seq(
    history: ChatHistory, offset_seconds: int
) -> None:
    """The ack ruling over every log the generators build, not only the scripted states.

    Every ack one call releases is in ascending ``seq``, which is the claim stated over the
    requests a state holds. The inversion the ruling allows is between two *calls*, so no single
    plan can show it and this property is not weakened by it.
    """
    state = fold(history.chat_id, history.events)

    now = HISTORY_START + timedelta(seconds=offset_seconds)

    plans = plan(state, now, DEFAULT_CONFIG)

    highest_seq = -1

    for one_ack in acks_in(plans):
        acked_request = state.requests[one_ack.request_id]

        assert acked_request.seq > highest_seq

        highest_seq = acked_request.seq


@slow_property
@given(ANY_HISTORIES, PLAN_OFFSETS, st.booleans())
def test_plan_never_releases_an_answer_whose_dependencies_are_unfinished(
    history: ChatHistory, offset_seconds: int, order_per_requester: bool
) -> None:
    """Spec section 11 invariant 4, as the property part 3.1 is asked for.

    The scripted dependency tests build states no event log reaches, so this is the half of the
    claim that holds over logs the generators really produce.
    """
    state = fold(history.chat_id, history.events)

    now = HISTORY_START + timedelta(seconds=offset_seconds)

    config = evolve(DEFAULT_CONFIG, order_per_requester=order_per_requester)

    plans = plan(state, now, config)

    for one_answer in answers_in(plans):
        answered_request = state.requests[one_answer.request_id]

        for one_dependency_id in answered_request.depends_on:
            one_dependency = state.requests[one_dependency_id]

            assert one_dependency.state in TERMINAL_REQUEST_STATES


@slow_property
@given(ANY_HISTORIES, PLAN_OFFSETS, st.booleans())
def test_plan_does_not_touch_the_state_it_was_given(
    history: ChatHistory, offset_seconds: int, order_per_requester: bool
) -> None:
    """Purity is a test, not a type: the dicts inside a frozen model are still mutable.

    The comparison is a deep copy rather than the canonical bytes, for the reason part 1.5
    recorded: ``Request.depends_on`` is a frozenset and a deep copy of one does not always
    iterate in the same order, so two equal states can render differently.
    """
    state = fold(history.chat_id, history.events)

    before = copy.deepcopy(state)

    now = HISTORY_START + timedelta(seconds=offset_seconds)

    config = evolve(DEFAULT_CONFIG, order_per_requester=order_per_requester)

    plan(state, now, config)

    assert state == before


def test_two_requests_that_failed_differently_get_different_apologies() -> None:
    """The reason is on the event the request died from, so the chat should not lose it.

    A request that failed because the market API was rate limited and one that failed on a model
    timeout are different news for the person who asked, and the log already knows which was which.
    """
    rate_limited_state = one_request_chat(
        state=RequestState.FAILED, failure_reasons=(("r-0", "rate_limited"),)
    )

    timed_out_state = one_request_chat(
        state=RequestState.FAILED, failure_reasons=(("r-0", "timeout"),)
    )

    rate_limited_apology = apologies_in(plan(rate_limited_state, BASE_TIME, DEFAULT_CONFIG))[0]

    timed_out_apology = apologies_in(plan(timed_out_state, BASE_TIME, DEFAULT_CONFIG))[0]

    assert rate_limited_apology.text != timed_out_apology.text

    assert APOLOGY_REASON_WORDS["rate_limited"] in rate_limited_apology.text

    assert APOLOGY_REASON_WORDS["timeout"] in timed_out_apology.text


def test_a_failed_request_with_no_recorded_reason_still_gets_an_apology() -> None:
    """``plan`` stays total on a state that holds no reason, without inventing one.

    No folded state reaches this: FAILED is entered only through a ``WorkerFailed``, whose reason
    the fold records. It is reachable only by building the state directly, as this test does, and
    the alternative to the branch is either raising inside a pure function or naming a cause the
    log does not support.
    """
    state = one_request_chat(state=RequestState.FAILED, failure_reasons=())

    planned_apologies = apologies_in(plan(state, BASE_TIME, DEFAULT_CONFIG))

    assert len(planned_apologies) == 1

    assert planned_apologies[0].text == APOLOGY_WITHOUT_REASON

    assert "\u2014" not in planned_apologies[0].text


def test_a_requests_own_unsettled_message_does_not_hold_its_ack() -> None:
    """Only a message *ahead* of the request holds its ack, and its own is not ahead of it.

    A request is stamped with its origin message's own ``seq`` -- ``chat_state`` refuses any other
    -- so the earlier-message loop is one comparison away from counting the request's own message
    as an obstacle to its own ack. Every other ack test settles that message, so turning
    ``one_message.seq < request.seq`` into ``<=`` passed the whole suite while holding every first
    ack for the full ``ack_wait_s``: a request created before intake's decision was folded would
    be acked three seconds late instead of at once.
    """
    only_message = message_at(message_id="m-0", seq=0)

    only_request = request_at(
        request_id="r-0", origin_message_id="m-0", seq=0, state=RequestState.QUEUED
    )

    state = scripted_state(
        messages=(only_message,),
        requests=(only_request,),
        settled_message_ids=(),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned_acks = acks_in(plans)

    assert len(planned_acks) == 1

    assert planned_acks[0].request_id == "r-0"


def test_an_answer_exactly_at_the_limit_is_one_unmarked_post() -> None:
    """The limit is inclusive, so the longest answer that still fits is a single post.

    ``len(text) <= limit`` is the whole of what keeps an answer of exactly ``max_post_chars`` out
    of the chunker, and nothing pinned it: turning it into ``<`` passed the entire suite while
    splitting an answer of exactly the limit into two numbered posts. The four chunking properties
    hold either way -- both rejoin to the text, both stay inside the limit, both are deterministic,
    and neither is a lone marked chunk -- and every scripted case sits well short of the boundary
    or well past it.
    """
    exact_answer = "x" * SMALLEST_LIMIT

    chunks = chunks_for(answer=exact_answer, limit=SMALLEST_LIMIT)

    assert chunks == (exact_answer,)

    one_character_longer = chunks_for(answer="x" * (SMALLEST_LIMIT + 1), limit=SMALLEST_LIMIT)

    assert len(one_character_longer) == 2

    assert one_character_longer[0] == "x" * (SMALLEST_LIMIT - len(" (1/2)")) + " (1/2)"


def test_plan_never_releases_a_clarification_even_with_a_question_open() -> None:
    """A clarification is announced by the step that decides it, never by the release policy."""
    open_question = OpenQuestion(
        request_id=None,
        message_ids=(AN_ORIGIN,),
        about="question",
        asked_at=BASE_TIME,
        expires_at=BASE_TIME + timedelta(seconds=120.0),
    )

    state = evolve(empty(CHAT_ID), open_questions={"alice": open_question})

    released = plan(state, BASE_TIME, OutboxConfig())

    for one_plan in released:
        assert not isinstance(one_plan, ClarifyPlan), f"plan released a clarification: {one_plan}"

    assert released == ()


def test_a_quick_take_is_planned_for_a_running_deep_request() -> None:
    """The case the whole feature is for: something true to say while a deep run is going."""
    state = one_request_chat(
        state=RequestState.RUNNING, cost_class="deep", fast_takes=(a_fast_take(),)
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    planned = fast_takes_in(plans)

    assert len(planned) == 1

    assert planned[0].text.startswith(FAST_TAKE_PREFIX)

    assert planned[0].reply_to == "m-0"


def test_a_quick_take_of_a_superseded_revision_is_not_planned() -> None:
    """An amendment makes the take an answer to a question nobody is asking."""
    state = one_request_chat(
        state=RequestState.RUNNING,
        revision=2,
        cost_class="deep",
        fast_takes=(a_fast_take(revision=1),),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert fast_takes_in(plans) == []


def test_a_quick_take_is_not_planned_once_the_answer_is_decided() -> None:
    """A quick take after the real answer is noise, and the race is real.

    A deep run can finish while its own take is still in flight, so this is not a hypothetical
    ordering: it is the one the key has to fence.
    """
    answer_key = post_key_for("r-0", FIRST_REVISION, "full")

    state = one_request_chat(
        state=RequestState.READY,
        cost_class="deep",
        fast_takes=(a_fast_take(),),
        confirmed_keys=(answer_key,),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert fast_takes_in(plans) == []


def test_a_quick_take_is_planned_only_once() -> None:
    """The key is the fence here as it is for every other part."""
    fast_key = post_key_for("r-0", FIRST_REVISION, "fast")

    state = one_request_chat(
        state=RequestState.RUNNING,
        cost_class="deep",
        fast_takes=(a_fast_take(),),
        confirmed_keys=(fast_key,),
    )

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert fast_takes_in(plans) == []


@pytest.mark.parametrize("terminal_state", TERMINAL_REQUEST_STATES)
def test_a_quick_take_is_not_planned_for_a_request_that_is_over(
    terminal_state: RequestState,
) -> None:
    """A quick take of a question somebody withdrew is the worst post there is.

    This was missing in the first version and `test_plan_never_plans_anything_for_a_cancelled
    _request` caught it, which is what that property exists for.
    """
    state = one_request_chat(state=terminal_state, cost_class="deep", fast_takes=(a_fast_take(),))

    plans = plan(state, BASE_TIME, DEFAULT_CONFIG)

    assert fast_takes_in(plans) == []
