"""The result fence and the post intent it produces.

``classify_result`` is four overlapping rules tried in one order, so this module tests each reason
once and then tests the order itself: every pair of rules that can hold at the same time has a
case of its own, because the order is the rule and a reordering would otherwise pass.

``intend`` is tested against ``ChatState`` as well as against its own output. A chunked answer's
batch has to *apply*: the first chunk moves the request to POSTED and the rest have to land on a
POSTED request without moving it again, which is a rule in ``state_machine.py`` rather than
anything this module can promise on its own.

The id source here is a counter written out in this file rather than ``SeededIdGen``, so that
nothing under ``tests/unit/domain/`` imports an adapter, and so that the structural protocol
``intend`` takes is exercised by something that is not the port.
"""

from collections.abc import Sequence
from datetime import UTC, datetime

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.domain.chat_state import ChatState, empty
from chatagent.domain.errors import StateError
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    MIN_CHUNK_COUNT,
    PostIntended,
    ResultReady,
)
from chatagent.domain.fields import evolve
from chatagent.domain.ids import (
    FIRST_REVISION,
    EventId,
    make_chat_id,
    make_event_id,
    make_message_id,
    make_request_id,
    make_revision,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.messages import OutgoingPost, Reaction
from chatagent.domain.policy import (
    ACK_REVISION,
    CLARIFY_EXPIRED_TEXT,
    Accept,
    AckPlan,
    AnswerPlan,
    ApologyPlan,
    ClarifyPlan,
    Discard,
    OutboxConfig,
    PostPlan,
    StatusPlan,
    clarify_post_key,
    classify_result,
    intend,
    post_key_for,
)
from chatagent.domain.requests import Request, RequestState
from tests.builders import make_request, make_request_spec, make_result_ready

CHAT_ID = make_chat_id("chat-demo")

REQUEST_ID = make_request_id("req_000001")

OTHER_REQUEST_ID = make_request_id("req_000002")

UNKNOWN_REQUEST_ID = make_request_id("req_000099")

ORIGIN_MESSAGE_ID = make_message_id("msg_000001")

ALICE = make_user_id("alice")

LIVE_WORKER = make_worker_id("wrk_000001")

LOST_WORKER = make_worker_id("wrk_000002")

CAUSATION_ID = make_event_id("evt_000001")

BASE_TIME = datetime(2026, 3, 1, 9, 15, tzinfo=UTC)

AS_OF = datetime(2026, 2, 28, 21, 0, tzinfo=UTC)

CURRENT_REVISION = make_revision(3)

STALE_REVISION = make_revision(2)

FUTURE_REVISION = make_revision(4)

FIRST_SEQ_NUMBER = 1

FIRST_ATTEMPT = 1

NO_DEPENDENCIES: frozenset[str] = frozenset()

LIVE_WORKERS = frozenset([LIVE_WORKER])

NO_WORKERS: frozenset[str] = frozenset()

ANSWER_TEXT = "RBLX is up 2 percent today."

CONFIG = OutboxConfig()

PARTY_EMOJI = "\N{PARTY POPPER}"

MAX_DRAWN_REVISION = 9

MIN_DRAWN_CHUNK_LENGTH = 1

MAX_DRAWN_CHUNK_LENGTH = 20

MAX_DRAWN_CHUNK_COUNT = 5


class CountingIds:
    """An event id source that counts, so a batch's ids are predictable and provably distinct."""

    def __init__(self) -> None:
        """Start the counter at zero and record nothing yet."""
        self.minted: list[EventId] = []

        self._next_number = 0

    def new_event_id(self) -> EventId:
        """Return the next event id in this counter's sequence."""
        number = self._next_number

        self._next_number = number + 1

        id_text = f"evt_test_{number:06d}"

        event_id = make_event_id(id_text)

        self.minted.append(event_id)

        return event_id


def build_request(
    *,
    state: RequestState,
    revision: int,
    active_workers: frozenset[str],
    posted_revision: int | None,
) -> Request:
    """Return one request in the state, revision and worker set a fence case needs."""
    spec = make_request_spec(
        question="How did RBLX do today?",
        tickers=("RBLX",),
        as_of=AS_OF,
        cost_class="quick",
    )

    request = make_request(
        request_id=REQUEST_ID,
        chat_id=CHAT_ID,
        requester=ALICE,
        origin_message_id=ORIGIN_MESSAGE_ID,
        seq=FIRST_SEQ_NUMBER,
        revision=revision,
        spec=spec,
        state=state,
        depends_on=NO_DEPENDENCIES,
        replaces=None,
        posted_revision=posted_revision,
        active_workers=active_workers,
    )

    return request


def build_result(*, revision: int, worker_id: str) -> ResultReady:
    """Return the result one worker reported for one revision of the request under test."""
    result = make_result_ready(
        event_id="evt_result_01",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=CAUSATION_ID,
        request_id=REQUEST_ID,
        revision=revision,
        worker_id=worker_id,
        attempt=FIRST_ATTEMPT,
        answer=ANSWER_TEXT,
        model_call_id=None,
    )

    return result


def state_holding(request: Request, *, hold_answer: bool) -> ChatState:
    """Return a chat whose only request is this one, with its answer held when READY needs it.

    ``results`` holds the answer of every request that is currently READY, and leaving READY drops
    that entry, so a READY request built without one makes ``apply`` raise ``KeyError`` rather than
    a domain error. The flag is explicit so each caller says which it wants.
    """
    base_state = empty(CHAT_ID)

    requests = {request.request_id: request}

    order = (request.request_id,)

    results = {}

    if hold_answer:
        held_result = build_result(revision=request.revision, worker_id=LIVE_WORKER)

        results[request.request_id] = held_result

    built_state = evolve(base_state, requests=requests, request_order=order, results=results)

    return built_state


def running_state(*, revision: int, active_workers: frozenset[str]) -> ChatState:
    """Return a chat holding one RUNNING request at the given revision."""
    request = build_request(
        state=RequestState.RUNNING,
        revision=revision,
        active_workers=active_workers,
        posted_revision=None,
    )

    built_state = state_holding(request, hold_answer=False)

    return built_state


def terminal_state(*, state: RequestState, revision: int) -> ChatState:
    """Return a chat holding one request that has finished without posting."""
    request = build_request(
        state=state,
        revision=revision,
        active_workers=NO_WORKERS,
        posted_revision=None,
    )

    built_state = state_holding(request, hold_answer=False)

    return built_state


def test_a_result_for_a_request_this_chat_never_created_raises() -> None:
    """Rule one: there is no state to fence an unknown request against, so this is a caller bug.

    A ``ResultDiscarded`` naming a request nothing else in the log explains would be worse than a
    raise: it would read as a fence that fired rather than as a mis-routed result.
    """
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    stray_result = make_result_ready(
        event_id="evt_result_02",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=CAUSATION_ID,
        request_id=UNKNOWN_REQUEST_ID,
        revision=CURRENT_REVISION,
        worker_id=LIVE_WORKER,
        attempt=FIRST_ATTEMPT,
        answer=ANSWER_TEXT,
        model_call_id=None,
    )

    with pytest.raises(ValueError, match="never created"):
        classify_result(chat_state, stray_result)


def test_the_unknown_request_rule_looks_up_the_result_s_own_request() -> None:
    """A cancelled request elsewhere in the chat does not answer for a result about another one."""
    cancelled_request = build_request(
        state=RequestState.CANCELLED,
        revision=CURRENT_REVISION,
        active_workers=NO_WORKERS,
        posted_revision=None,
    )

    chat_state = state_holding(cancelled_request, hold_answer=False)

    stray_result = make_result_ready(
        event_id="evt_result_03",
        chat_id=CHAT_ID,
        at=BASE_TIME,
        causation_id=CAUSATION_ID,
        request_id=OTHER_REQUEST_ID,
        revision=CURRENT_REVISION,
        worker_id=LIVE_WORKER,
        attempt=FIRST_ATTEMPT,
        answer=ANSWER_TEXT,
        model_call_id=None,
    )

    with pytest.raises(ValueError, match=OTHER_REQUEST_ID):
        classify_result(chat_state, stray_result)


def test_a_live_worker_s_result_at_the_current_revision_is_accepted() -> None:
    """Rule five: nothing is wrong with this result, so the outbox may post it."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    live_result = build_result(revision=CURRENT_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, live_result)

    assert classification == Accept()


def test_a_cancelled_request_discards_its_result_as_cancelled() -> None:
    """Rule two: the chat stopped waiting for this answer, so nothing may post it."""
    chat_state = terminal_state(state=RequestState.CANCELLED, revision=CURRENT_REVISION)

    live_result = build_result(revision=CURRENT_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, live_result)

    assert classification == Discard(reason="cancelled", worker_id=None)


def test_a_failed_request_discards_its_result_as_cancelled() -> None:
    """Rule two covers FAILED as well: both are terminal and neither will ever post."""
    chat_state = terminal_state(state=RequestState.FAILED, revision=CURRENT_REVISION)

    live_result = build_result(revision=CURRENT_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, live_result)

    assert classification == Discard(reason="cancelled", worker_id=None)


def test_a_result_from_a_worker_the_request_no_longer_tracks_is_a_hedge_loser() -> None:
    """Rule three, first limb: the winner's result released this worker's id."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    losing_result = build_result(revision=CURRENT_REVISION, worker_id=LOST_WORKER)

    classification = classify_result(chat_state, losing_result)

    assert classification == Discard(reason="hedge_loser", worker_id=LOST_WORKER)


def test_a_result_arriving_at_a_request_that_is_already_ready_is_a_hedge_loser() -> None:
    """Rule three, second limb alone: the worker is still tracked and the answer is already in.

    The two limbs of rule three are the same fact seen from two sides, and this is the side the
    first limb cannot see: a request can hold an answer while still naming the worker that is
    reporting, and a reordering that dropped this limb would accept a second answer.
    """
    ready_request = build_request(
        state=RequestState.READY,
        revision=CURRENT_REVISION,
        active_workers=LIVE_WORKERS,
        posted_revision=None,
    )

    chat_state = state_holding(ready_request, hold_answer=True)

    second_result = build_result(revision=CURRENT_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, second_result)

    assert classification == Discard(reason="hedge_loser", worker_id=LIVE_WORKER)


def test_a_result_arriving_at_a_request_that_is_already_posted_is_a_hedge_loser() -> None:
    """Rule three, second limb: the answer has already reached the chat."""
    posted_request = build_request(
        state=RequestState.POSTED,
        revision=CURRENT_REVISION,
        active_workers=LIVE_WORKERS,
        posted_revision=CURRENT_REVISION,
    )

    chat_state = state_holding(posted_request, hold_answer=False)

    late_result = build_result(revision=CURRENT_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, late_result)

    assert classification == Discard(reason="hedge_loser", worker_id=LIVE_WORKER)


def test_an_older_revision_from_a_live_worker_is_stale() -> None:
    """Rule four: the question moved on while this worker was answering the old one."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    stale_result = build_result(revision=STALE_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, stale_result)

    assert classification == Discard(reason="stale_revision", worker_id=None)


def test_a_revision_newer_than_the_request_s_raises_rather_than_classifying() -> None:
    """A future revision is a caller bug, so it leaves by the same door as an unknown request.

    Telling a race from a bug is this function's job, and a worker that answers a revision the
    chat has not reached is neither a race nor something the outbox may post. Returning
    ``Accept`` left the loudness to the ``IllegalTransition`` the actor's own append would raise,
    one step further from the mistake and only if the actor appended.
    """
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    future_result = build_result(revision=FUTURE_REVISION, worker_id=LIVE_WORKER)

    with pytest.raises(ValueError, match="revision 4 while revision 3 is current"):
        classify_result(chat_state, future_result)


def test_a_cancelled_request_with_a_future_revision_is_still_a_discard() -> None:
    """The cancel fence stays ahead of the revision check, as it is in the state machine too.

    ``transition``'s own clauses answer a report from a worker the request no longer tracks
    before they look at the revision, and cancelling a request clears its workers. Raising for a
    cancelled request's late result would crash the actor on a step the machine treats as a
    non-event.
    """
    chat_state = terminal_state(state=RequestState.CANCELLED, revision=CURRENT_REVISION)

    future_result = build_result(revision=FUTURE_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, future_result)

    assert classification == Discard(reason="cancelled", worker_id=None)


def test_an_untracked_worker_with_a_future_revision_is_still_a_hedge_loser() -> None:
    """The lost-race fence stays ahead of the revision check as well, for the same reason."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    future_loser = build_result(revision=FUTURE_REVISION, worker_id=LOST_WORKER)

    classification = classify_result(chat_state, future_loser)

    assert classification == Discard(reason="hedge_loser", worker_id=LOST_WORKER)


def test_a_cancelled_request_whose_worker_is_untracked_reads_as_cancelled() -> None:
    """Rule two beats rule three, and this pair is the reachable one rather than a contrived one.

    Cancelling a request clears ``active_workers``, so *every* cancelled request's result is also
    an untracked worker's result. Trying rule three first would hide every cancellation in the log
    behind ``hedge_loser``.
    """
    chat_state = terminal_state(state=RequestState.CANCELLED, revision=CURRENT_REVISION)

    orphan_result = build_result(revision=CURRENT_REVISION, worker_id=LOST_WORKER)

    classification = classify_result(chat_state, orphan_result)

    assert classification == Discard(reason="cancelled", worker_id=None)


def test_a_failed_request_whose_worker_is_untracked_reads_as_cancelled() -> None:
    """The same pair on the other terminal state, which is reached with its workers cleared too."""
    chat_state = terminal_state(state=RequestState.FAILED, revision=CURRENT_REVISION)

    orphan_result = build_result(revision=CURRENT_REVISION, worker_id=LOST_WORKER)

    classification = classify_result(chat_state, orphan_result)

    assert classification == Discard(reason="cancelled", worker_id=None)


def test_a_cancelled_request_with_a_stale_revision_reads_as_cancelled() -> None:
    """Rule two beats rule four: an amended question that was then cancelled is still cancelled."""
    chat_state = terminal_state(state=RequestState.CANCELLED, revision=CURRENT_REVISION)

    stale_result = build_result(revision=STALE_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, stale_result)

    assert classification == Discard(reason="cancelled", worker_id=None)


def test_an_untracked_worker_with_a_stale_revision_reads_as_a_hedge_loser() -> None:
    """Rule three beats rule four, and the worker is what the log needs to name.

    A restart amendment releases the old revision's worker, so this pair is every amended rerun's
    loser. ``stale_revision`` would be true as well, and it would lose the worker id.
    """
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    stale_loser = build_result(revision=STALE_REVISION, worker_id=LOST_WORKER)

    classification = classify_result(chat_state, stale_loser)

    assert classification == Discard(reason="hedge_loser", worker_id=LOST_WORKER)


def test_a_posted_request_with_a_stale_revision_reads_as_a_hedge_loser() -> None:
    """Rule three's second limb beats rule four as well, not only its first."""
    posted_request = build_request(
        state=RequestState.POSTED,
        revision=CURRENT_REVISION,
        active_workers=LIVE_WORKERS,
        posted_revision=CURRENT_REVISION,
    )

    chat_state = state_holding(posted_request, hold_answer=False)

    stale_result = build_result(revision=STALE_REVISION, worker_id=LIVE_WORKER)

    classification = classify_result(chat_state, stale_result)

    assert classification == Discard(reason="hedge_loser", worker_id=LIVE_WORKER)


def test_every_fence_holding_at_once_still_reads_as_cancelled() -> None:
    """Rules two, three and four all hold here, and the earliest one is the one reported."""
    chat_state = terminal_state(state=RequestState.CANCELLED, revision=CURRENT_REVISION)

    everything_wrong = build_result(revision=STALE_REVISION, worker_id=LOST_WORKER)

    classification = classify_result(chat_state, everything_wrong)

    assert classification == Discard(reason="cancelled", worker_id=None)


def test_an_ack_is_intended_as_a_reaction_keyed_at_the_first_revision() -> None:
    """An ack keys at ``ACK_REVISION`` whatever revision the request has reached."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    ack_plan = AckPlan(request_id=REQUEST_ID, origin_message_id=ORIGIN_MESSAGE_ID)

    ids = CountingIds()

    intended = intend([ack_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert len(intended) == 1

    ack_event = intended[0]

    assert ack_event.part == "ack"

    assert ack_event.post_key == post_key_for(REQUEST_ID, ACK_REVISION, "ack")

    assert ack_event.revision == ACK_REVISION

    assert ack_event.revision == FIRST_REVISION

    assert ack_event.request_id == REQUEST_ID

    assert isinstance(ack_event.payload, Reaction)

    assert ack_event.payload.message_id == ORIGIN_MESSAGE_ID

    assert ack_event.chunk_index == FIRST_CHUNK_INDEX

    assert ack_event.chunk_count == MIN_CHUNK_COUNT


def test_an_ack_reacts_with_the_emoji_the_config_names() -> None:
    """``OutboxConfig.ack_emoji`` is what configures the ack, so it has to be read here."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    ack_plan = AckPlan(request_id=REQUEST_ID, origin_message_id=ORIGIN_MESSAGE_ID)

    party_config = OutboxConfig(ack_emoji=PARTY_EMOJI)

    ids = CountingIds()

    intended = intend([ack_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, party_config)

    ack_event = intended[0]

    assert isinstance(ack_event.payload, Reaction)

    assert ack_event.payload.emoji == PARTY_EMOJI


def test_a_status_plan_is_intended_as_one_message_keyed_at_its_own_part() -> None:
    """A status line is one post at the revision it reports on."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    status_plan = StatusPlan(
        request_id=REQUEST_ID,
        revision=CURRENT_REVISION,
        reply_to=ORIGIN_MESSAGE_ID,
        text="On it: RBLX today",
    )

    ids = CountingIds()

    intended = intend([status_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert len(intended) == 1

    status_event = intended[0]

    assert status_event.part == "status"

    assert status_event.post_key == post_key_for(REQUEST_ID, CURRENT_REVISION, "status")

    assert status_event.revision == CURRENT_REVISION

    assert isinstance(status_event.payload, OutgoingPost)

    assert status_event.payload.text == "On it: RBLX today"

    assert status_event.payload.reply_to == ORIGIN_MESSAGE_ID


def test_an_apology_plan_is_intended_as_one_message_keyed_at_its_own_part() -> None:
    """An apology shares the status line's shape and differs only in the part it keys under."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    apology_plan = ApologyPlan(
        request_id=REQUEST_ID,
        revision=CURRENT_REVISION,
        reply_to=ORIGIN_MESSAGE_ID,
        text="Sorry, I could not answer that one.",
    )

    ids = CountingIds()

    intended = intend([apology_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert len(intended) == 1

    apology_event = intended[0]

    assert apology_event.part == "apology"

    assert apology_event.post_key == post_key_for(REQUEST_ID, CURRENT_REVISION, "apology")

    assert isinstance(apology_event.payload, OutgoingPost)

    assert apology_event.payload.text == "Sorry, I could not answer that one."


def test_a_clarify_plan_is_intended_as_one_message_naming_no_request() -> None:
    """A clarification is about a burst, so the event names neither request nor revision."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    clarify_plan = ClarifyPlan(
        source_event_id=CAUSATION_ID,
        reply_to=ORIGIN_MESSAGE_ID,
        text="Which one do you mean?",
    )

    ids = CountingIds()

    intended = intend([clarify_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert len(intended) == 1

    clarify_event = intended[0]

    assert clarify_event.part == "clarify"

    assert clarify_event.request_id is None

    assert clarify_event.revision is None

    assert clarify_event.post_key == clarify_post_key(CAUSATION_ID)

    assert isinstance(clarify_event.payload, OutgoingPost)

    assert clarify_event.payload.text == "Which one do you mean?"

    assert clarify_event.payload.reply_to == ORIGIN_MESSAGE_ID


def test_a_clarify_plan_is_never_split_into_chunks() -> None:
    """Only a full answer may be split, and the event carries the numbering that says so."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    clarify_plan = ClarifyPlan(
        source_event_id=CAUSATION_ID,
        reply_to=ORIGIN_MESSAGE_ID,
        text=CLARIFY_EXPIRED_TEXT,
    )

    ids = CountingIds()

    intended = intend([clarify_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert intended[0].chunk_index == FIRST_CHUNK_INDEX

    assert intended[0].chunk_count == MIN_CHUNK_COUNT


def test_two_clarifications_of_one_chat_are_keyed_apart() -> None:
    """The expiry notice and the question it drops are two posts, so they are two keys."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    asked_plan = ClarifyPlan(
        source_event_id=make_event_id("evt_asked"),
        reply_to=ORIGIN_MESSAGE_ID,
        text="Which one do you mean?",
    )

    expired_plan = ClarifyPlan(
        source_event_id=make_event_id("evt_expired"),
        reply_to=ORIGIN_MESSAGE_ID,
        text=CLARIFY_EXPIRED_TEXT,
    )

    ids = CountingIds()

    intended = intend([asked_plan, expired_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert intended[0].post_key != intended[1].post_key


def test_a_clarification_applies_to_a_chat_without_moving_any_request() -> None:
    """It answers no request, so the fold must take it without the state machine seeing one."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    clarify_plan = ClarifyPlan(
        source_event_id=CAUSATION_ID,
        reply_to=ORIGIN_MESSAGE_ID,
        text="Which one do you mean?",
    )

    ids = CountingIds()

    intended = intend([clarify_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    applied = chat_state.apply(intended[0])

    assert applied.requests[REQUEST_ID].state == RequestState.RUNNING

    assert applied.post_requests[intended[0].post_key] is None

    assert intended[0].post_key in applied.pending_posts


def test_a_clarify_plan_with_no_text_is_refused() -> None:
    """A post with nothing in it would fail at the gateway, where it no longer names its cause."""
    with pytest.raises(ValueError, match="at least 1 character"):
        ClarifyPlan(source_event_id=CAUSATION_ID, reply_to=ORIGIN_MESSAGE_ID, text="")


def test_an_answer_is_intended_as_one_event_per_chunk_in_chunk_order() -> None:
    """Every chunk of one answer is intended in the same batch, chunk zero first."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    answer_plan = AnswerPlan(
        request_id=REQUEST_ID,
        revision=CURRENT_REVISION,
        reply_to=ORIGIN_MESSAGE_ID,
        chunks=("part one (1/3)", "part two (2/3)", "part three (3/3)"),
    )

    ids = CountingIds()

    intended = intend([answer_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert len(intended) == 3

    seen_indexes: list[int] = []

    seen_keys: list[str] = []

    seen_texts: list[str] = []

    for one_event in intended:
        assert one_event.part == "full"

        assert one_event.chunk_count == 3

        assert one_event.revision == CURRENT_REVISION

        assert isinstance(one_event.payload, OutgoingPost)

        seen_indexes.append(one_event.chunk_index)

        seen_keys.append(one_event.post_key)

        seen_texts.append(one_event.payload.text)

    assert seen_indexes == [0, 1, 2]

    assert seen_texts == ["part one (1/3)", "part two (2/3)", "part three (3/3)"]

    expected_keys = [
        post_key_for(REQUEST_ID, CURRENT_REVISION, "full", 0),
        post_key_for(REQUEST_ID, CURRENT_REVISION, "full", 1),
        post_key_for(REQUEST_ID, CURRENT_REVISION, "full", 2),
    ]

    assert seen_keys == expected_keys


def test_a_single_chunk_answer_keys_exactly_as_an_unsplit_one() -> None:
    """One chunk is the ordinary answer, so its key carries no chunk suffix and no split count."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    answer_plan = AnswerPlan(
        request_id=REQUEST_ID,
        revision=CURRENT_REVISION,
        reply_to=ORIGIN_MESSAGE_ID,
        chunks=(ANSWER_TEXT,),
    )

    ids = CountingIds()

    intended = intend([answer_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert len(intended) == 1

    answer_event = intended[0]

    assert answer_event.post_key == post_key_for(REQUEST_ID, CURRENT_REVISION, "full")

    assert answer_event.chunk_index == FIRST_CHUNK_INDEX

    assert answer_event.chunk_count == MIN_CHUNK_COUNT


def test_every_intended_event_carries_the_chat_and_key_its_payload_carries() -> None:
    """The two ``PostIntended`` validators that compare event and payload pass by construction."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    plans: Sequence[PostPlan] = [
        AckPlan(request_id=REQUEST_ID, origin_message_id=ORIGIN_MESSAGE_ID),
        StatusPlan(
            request_id=REQUEST_ID,
            revision=CURRENT_REVISION,
            reply_to=ORIGIN_MESSAGE_ID,
            text="On it",
        ),
        AnswerPlan(
            request_id=REQUEST_ID,
            revision=CURRENT_REVISION,
            reply_to=ORIGIN_MESSAGE_ID,
            chunks=("one", "two"),
        ),
        ApologyPlan(
            request_id=REQUEST_ID,
            revision=CURRENT_REVISION,
            reply_to=ORIGIN_MESSAGE_ID,
            text="Sorry",
        ),
        ClarifyPlan(
            source_event_id=CAUSATION_ID,
            reply_to=ORIGIN_MESSAGE_ID,
            text="Which one do you mean?",
        ),
    ]

    ids = CountingIds()

    intended = intend(plans, chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert len(intended) == 6

    for one_event in intended:
        assert one_event.chat_id == CHAT_ID

        assert one_event.payload.chat_id == CHAT_ID

        assert one_event.payload.post_key == one_event.post_key

        assert one_event.at == BASE_TIME

        assert one_event.causation_id == CAUSATION_ID


def test_plans_are_intended_in_the_order_they_were_released() -> None:
    """The outbox sends in the order it decided to post, so the batch keeps the plans' order."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    plans: Sequence[PostPlan] = [
        AckPlan(request_id=REQUEST_ID, origin_message_id=ORIGIN_MESSAGE_ID),
        AnswerPlan(
            request_id=REQUEST_ID,
            revision=CURRENT_REVISION,
            reply_to=ORIGIN_MESSAGE_ID,
            chunks=("one", "two"),
        ),
        ApologyPlan(
            request_id=REQUEST_ID,
            revision=CURRENT_REVISION,
            reply_to=ORIGIN_MESSAGE_ID,
            text="Sorry",
        ),
    ]

    ids = CountingIds()

    intended = intend(plans, chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    seen_parts: list[str] = []

    for one_event in intended:
        seen_parts.append(one_event.part)

    assert seen_parts == ["ack", "full", "full", "apology"]


def test_every_event_in_a_batch_takes_a_fresh_event_id() -> None:
    """Two events sharing an id would make the store refuse the append and the version wrong."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    answer_plan = AnswerPlan(
        request_id=REQUEST_ID,
        revision=CURRENT_REVISION,
        reply_to=ORIGIN_MESSAGE_ID,
        chunks=("one", "two", "three"),
    )

    ids = CountingIds()

    intended = intend([answer_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    seen_ids: list[str] = []

    for one_event in intended:
        seen_ids.append(one_event.event_id)

    assert len(set(seen_ids)) == 3

    assert seen_ids == ids.minted


def test_an_empty_release_intends_nothing() -> None:
    """No plans is no posts, and no event ids spent."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    ids = CountingIds()

    intended = intend([], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    assert intended == ()

    assert ids.minted == []


def ready_chat_for_posting() -> ChatState:
    """Return a chat holding one READY request with its answer held, ready to be posted."""
    ready_request = build_request(
        state=RequestState.READY,
        revision=CURRENT_REVISION,
        active_workers=NO_WORKERS,
        posted_revision=None,
    )

    built_state = state_holding(ready_request, hold_answer=True)

    return built_state


def chunked_answer_batch(chat_state: ChatState) -> tuple[PostIntended, ...]:
    """Return the three-chunk batch one long answer is intended as."""
    answer_plan = AnswerPlan(
        request_id=REQUEST_ID,
        revision=CURRENT_REVISION,
        reply_to=ORIGIN_MESSAGE_ID,
        chunks=("part one (1/3)", "part two (2/3)", "part three (3/3)"),
    )

    ids = CountingIds()

    intended = intend([answer_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    return intended


def test_a_chunked_answer_s_batch_applies_cleanly_and_posts_the_request_once() -> None:
    """The whole point of the POSTED-plus-chunk rule, checked rather than assumed.

    The first chunk finds the request in READY and moves it to POSTED. The rest arrive at a POSTED
    request, which is terminal, and the state machine lets them through only because their chunk
    index is above the first. Each event raises the version, so three chunks are three events, and
    exactly one of the three changes the request's state.
    """
    chat_state = ready_chat_for_posting()

    batch = chunked_answer_batch(chat_state)

    states_after: list[RequestState] = []

    rolling_state = chat_state

    for one_event in batch:
        rolling_state = rolling_state.apply(one_event)

        states_after.append(rolling_state.requests[REQUEST_ID].state)

    assert states_after == [RequestState.POSTED, RequestState.POSTED, RequestState.POSTED]

    changes_of_state = 0

    previous_state = chat_state.requests[REQUEST_ID].state

    for one_state in states_after:
        if one_state != previous_state:
            changes_of_state = changes_of_state + 1

        previous_state = one_state

    assert changes_of_state == 1

    final_request = rolling_state.requests[REQUEST_ID]

    assert final_request.state == RequestState.POSTED

    assert final_request.posted_revision == CURRENT_REVISION

    assert final_request.active_workers == frozenset()

    assert rolling_state.version == chat_state.version + 3

    assert len(rolling_state.pending_posts) == 3

    assert REQUEST_ID not in rolling_state.results


def test_a_chunked_batch_puts_its_chunks_in_pending_order() -> None:
    """``pending_in_order`` is what the outbox delivers from, so chunk zero has to be first."""
    chat_state = ready_chat_for_posting()

    batch = chunked_answer_batch(chat_state)

    rolling_state = chat_state

    for one_event in batch:
        rolling_state = rolling_state.apply(one_event)

    pending = rolling_state.pending_in_order

    seen_indexes: list[int] = []

    for one_post in pending:
        seen_indexes.append(one_post.chunk_index)

    assert seen_indexes == [0, 1, 2]


def test_the_same_batch_intended_twice_is_refused_by_the_post_key_fence() -> None:
    """``intend`` is deterministic, so a second attempt builds the keys the first one already used.

    This is the duplicate the fence is for: the state refuses the key before the state machine's
    own duplicate-chunk rule is ever reached, which is why that rule is belt and braces rather
    than the only guard.
    """
    chat_state = ready_chat_for_posting()

    first_batch = chunked_answer_batch(chat_state)

    rolling_state = chat_state

    for one_event in first_batch:
        rolling_state = rolling_state.apply(one_event)

    second_batch = chunked_answer_batch(chat_state)

    assert second_batch[0].post_key == first_batch[0].post_key

    with pytest.raises(StateError, match="already waiting to be confirmed"):
        rolling_state.apply(second_batch[0])


def test_an_ack_batch_applies_to_a_running_request_without_moving_it() -> None:
    """An ack is the outbox talking to the chat, so it changes nothing about the request."""
    chat_state = running_state(revision=CURRENT_REVISION, active_workers=LIVE_WORKERS)

    ack_plan = AckPlan(request_id=REQUEST_ID, origin_message_id=ORIGIN_MESSAGE_ID)

    ids = CountingIds()

    intended = intend([ack_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    applied_state = chat_state.apply(intended[0])

    assert applied_state.requests[REQUEST_ID].state == RequestState.RUNNING

    assert applied_state.requests[REQUEST_ID].revision == CURRENT_REVISION

    assert applied_state.post_requests[intended[0].post_key] == REQUEST_ID


@given(
    revision_number=st.integers(min_value=FIRST_REVISION, max_value=MAX_DRAWN_REVISION),
    chunk_texts=st.lists(
        st.text(min_size=MIN_DRAWN_CHUNK_LENGTH, max_size=MAX_DRAWN_CHUNK_LENGTH),
        min_size=MIN_CHUNK_COUNT,
        max_size=MAX_DRAWN_CHUNK_COUNT,
    ),
)
def test_no_two_chunks_of_one_answer_are_ever_keyed_the_same(
    revision_number: int, chunk_texts: list[str]
) -> None:
    """Spec section 3.2's property, for the half of it ``intend`` owns: no key is decided twice.

    ``test_no_two_posts_of_one_chat_share_a_post_key`` already holds this over whole generated
    histories. What that property cannot see is the one place keys are now *decided*: a batch
    whose chunks collided would be refused by the fold, so the property above would pass while
    every long answer broke. This draws the revision and the chunks instead, and checks both that
    the keys are distinct and that the batch applies.
    """
    drawn_revision = make_revision(revision_number)

    ready_request = build_request(
        state=RequestState.READY,
        revision=drawn_revision,
        active_workers=NO_WORKERS,
        posted_revision=None,
    )

    chat_state = state_holding(ready_request, hold_answer=True)

    answer_plan = AnswerPlan(
        request_id=REQUEST_ID,
        revision=drawn_revision,
        reply_to=ORIGIN_MESSAGE_ID,
        chunks=tuple(chunk_texts),
    )

    ids = CountingIds()

    intended = intend([answer_plan], chat_state, ids, BASE_TIME, CAUSATION_ID, CONFIG)

    seen_keys: list[str] = []

    for one_event in intended:
        assert one_event.post_key not in seen_keys

        seen_keys.append(one_event.post_key)

    assert len(seen_keys) == len(chunk_texts)

    rolling_state = chat_state

    for one_event in intended:
        rolling_state = rolling_state.apply(one_event)

    assert rolling_state.requests[REQUEST_ID].state == RequestState.POSTED

    assert rolling_state.requests[REQUEST_ID].posted_revision == drawn_revision

    assert len(rolling_state.pending_posts) == len(chunk_texts)
