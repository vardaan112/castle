"""Additions that cover ground the Part 1.4 suite leaves untouched.

Each test here answers a measurement rather than a rule. The random walk in ``tests/histories.py``
chooses uniformly among the steps a state allows, and under the gate's own Hypothesis profile
(derandomized, 200 examples) that walk never once draws ``result_ready``, ``post_full`` or
``amend_rejected``: in 200 histories it never reaches READY and never reaches POSTED. So the
property that folds ``transition`` over a legal history only ever sees the half of the machine
that gives up, and its "posted_revision is set iff POSTED" assertion only ever compares False with
False. The chains below walk the same builders through to POSTED by hand, so that invariant is
observed in the state it is about.

The second gap is what a handler may quietly rewrite. ``tests/strategies.py`` draws a request's
revision and each event's revision independently from the same wide range, so an event almost
never names the revision a transition requires: measured over the arbitrary-history property's
200 examples, 470 calls to ``transition`` entered 5 of the 16 handlers and ran only ``_cancel`` to
completion. Every per-rule test uses a request with no dependencies, nothing replaced and an
arrival order of zero, so a handler that overwrote one of those fields would change nothing any
test looks at. The request built here carries all three, and every step the walker calls legal is
applied to it.

The last two tests pin reachability in the walker's own builders: a late worker report may name a
revision the request has not reached, and a partial post may name its request. Both distinguish
one dispatch clause from another, and narrowing either one would leave every test green.
"""

from datetime import UTC, datetime
from typing import cast

import pytest
from hypothesis import find, given
from hypothesis import strategies as st
from hypothesis.strategies import DataObject, SearchStrategy

from chatagent.domain.events import PostIntended, RequestAmended, RequestCreated, ResultReady
from chatagent.domain.ids import ChatId, MessageId, RequestId, UserId, WorkerId
from chatagent.domain.requests import Request, RequestState
from chatagent.domain.state_machine import create, transition
from tests.builders import make_request, make_request_created, make_request_spec
from tests.histories import (
    UNCHANGED_STEP_TOKENS,
    HistoryContext,
    WalkState,
    draw_partial_post,
    draw_progress_step,
    draw_unchanged_step,
    legal_step_tokens,
)

ADVERSARIAL_CHAT_ID = ChatId("chat-adv")

ADVERSARIAL_REQUEST_ID = RequestId("req-adv")

ADVERSARIAL_USER_ID = UserId("user-adv")

ADVERSARIAL_MESSAGE_ID = MessageId("msg-adv")

ADVERSARIAL_WORKER_ID = WorkerId("worker-adv")

HISTORY_START_TIME = datetime(2026, 1, 1, tzinfo=UTC)

BASE_SPEC = make_request_spec(
    question="what happened to the stock",
    tickers=("AAPL",),
    as_of=HISTORY_START_TIME,
    cost_class="quick",
)

ADVERSARIAL_CONTEXT = HistoryContext(
    chat_id=ADVERSARIAL_CHAT_ID,
    request_id=ADVERSARIAL_REQUEST_ID,
    requester=ADVERSARIAL_USER_ID,
    origin_message_id=ADVERSARIAL_MESSAGE_ID,
    worker_id=ADVERSARIAL_WORKER_ID,
)

FINISHED_STATES: list[RequestState] = [
    RequestState.POSTED,
    RequestState.CANCELLED,
    RequestState.FAILED,
]

UNFINISHED_STATES: list[RequestState] = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
]

ALL_WALK_STATES: list[RequestState] = UNFINISHED_STATES + FINISHED_STATES

LOADED_REQUEST_SEQ = 4

LOADED_REQUEST_REVISION = 3

LOADED_DEPENDENCY_ID = RequestId("dep-earlier")

REPLACED_REQUEST_ID = RequestId("req-older")

OLD_RESULT_TOKEN = "old_result_ready"

UNTRACKED_RESULT_TOKEN = "untracked_result_ready"

ADVERSARIAL_TRACKED_WORKER = WorkerId(f"{ADVERSARIAL_WORKER_ID}-3")

POSTED_WALK = WalkState(state=RequestState.POSTED, revision=3, posted_revision=3, active_workers=())

AMENDED_WALK_THROUGH_TO_POSTED: list[str] = [
    "amend_in_place",
    "unblock",
    "worker_started",
    "hedge_started",
    "amend_steer",
    "old_result_ready",
    "untracked_worker_failed",
    "result_ready",
    "post_full",
    "untracked_worker_failed",
    "amend_rejected",
]

RETRIED_WALK_THROUGH_TO_POSTED: list[str] = [
    "worker_started",
    "worker_failed_retry",
    "worker_started",
    "requeue",
    "worker_started",
    "result_ready",
    "amend_restart",
    "worker_started",
    "result_ready",
    "post_full",
    "untracked_result_ready",
]

POSTED_WALK_CHAINS: list[tuple[int, list[str]]] = [
    (1, AMENDED_WALK_THROUGH_TO_POSTED),
    (0, RETRIED_WALK_THROUGH_TO_POSTED),
]


def build_history_start(dependency_count: int) -> tuple[Request, RequestCreated]:
    """Return a history's first request and the event that created it.

    Args:
        dependency_count: How many unfinished dependencies the request waits on, which decides
            whether it starts in WAITING or in QUEUED.

    Returns:
        The request at its first revision, beside the RequestCreated that carries it.
    """
    dependency_ids: list[RequestId] = []

    for index in range(dependency_count):
        one_dependency = RequestId(f"dep-{index}")

        dependency_ids.append(one_dependency)

    depends_on = frozenset(dependency_ids)

    initial_state = RequestState.QUEUED

    if dependency_count > 0:
        initial_state = RequestState.WAITING

    initial_request = make_request(
        request_id=ADVERSARIAL_REQUEST_ID,
        chat_id=ADVERSARIAL_CHAT_ID,
        requester=ADVERSARIAL_USER_ID,
        origin_message_id=ADVERSARIAL_MESSAGE_ID,
        seq=0,
        revision=1,
        spec=BASE_SPEC,
        state=initial_state,
        depends_on=depends_on,
        replaces=None,
        posted_revision=None,
        active_workers=frozenset(),
    )

    created_event = make_request_created(
        event_id="ev-0",
        chat_id=ADVERSARIAL_CHAT_ID,
        at=HISTORY_START_TIME,
        causation_id=None,
        request=initial_request,
    )

    start = (initial_request, created_event)

    return start


def build_loaded_request_in(state: RequestState) -> Request:
    """Return a request in one state carrying every field no transition rule mentions.

    ``seq``, ``depends_on`` and ``replaces`` are all set to something a handler could overwrite
    without any rule in the table noticing, which is the point of the request.

    Args:
        state: The state the request sits in.

    Returns:
        The request, at the third revision so a stale and a future revision both exist.
    """
    posted_revision = None

    if state == RequestState.POSTED:
        posted_revision = LOADED_REQUEST_REVISION

    loaded_request = make_request(
        request_id=ADVERSARIAL_REQUEST_ID,
        chat_id=ADVERSARIAL_CHAT_ID,
        requester=ADVERSARIAL_USER_ID,
        origin_message_id=ADVERSARIAL_MESSAGE_ID,
        seq=LOADED_REQUEST_SEQ,
        revision=LOADED_REQUEST_REVISION,
        spec=BASE_SPEC,
        state=state,
        depends_on=frozenset({LOADED_DEPENDENCY_ID}),
        replaces=REPLACED_REQUEST_ID,
        posted_revision=posted_revision,
        active_workers=frozenset({ADVERSARIAL_TRACKED_WORKER}),
    )

    return loaded_request


@st.composite
def draw_late_result_on_a_posted_request(draw: st.DrawFn) -> ResultReady:
    """Draw the walker's late result for a request that has already posted."""
    event = draw_unchanged_step(draw, ADVERSARIAL_CONTEXT, POSTED_WALK, 1, UNTRACKED_RESULT_TOKEN)

    late_result = cast(ResultReady, event)

    return late_result


@st.composite
def draw_partial_post_on_a_posted_request(draw: st.DrawFn) -> PostIntended:
    """Draw the walker's partial post for a request that has already posted."""
    partial_post = draw_partial_post(draw, ADVERSARIAL_CONTEXT, POSTED_WALK, 1)

    return partial_post


LATE_RESULTS_ON_A_POSTED_REQUEST: SearchStrategy[ResultReady] = (
    draw_late_result_on_a_posted_request()
)

PARTIAL_POSTS_ON_A_POSTED_REQUEST: SearchStrategy[PostIntended] = (
    draw_partial_post_on_a_posted_request()
)


def result_comes_from_a_worker_the_request_is_not_tracking(event: ResultReady) -> bool:
    """Report whether an untracked result names a worker that no step of the walk ever started."""
    worker_is_a_stray = event.worker_id.startswith(f"{ADVERSARIAL_WORKER_ID}-x")

    return worker_is_a_stray


def post_names_its_request(event: PostIntended) -> bool:
    """Report whether a partial post says which request and revision it belongs to."""
    post_is_linked = event.request_id is not None

    return post_is_linked


@pytest.mark.parametrize(("dependency_count", "tokens"), POSTED_WALK_CHAINS)
@given(drawn=st.data())
def test_a_walk_driven_to_posted_keeps_every_invariant(
    dependency_count: int, tokens: list[str], drawn: DataObject
) -> None:
    """A legal walk that really answers and posts the request keeps all four invariants."""
    initial_request, created_event = build_history_start(dependency_count)

    current_request = create(created_event)

    assert current_request == initial_request

    walk = WalkState(
        state=current_request.state,
        revision=current_request.revision,
        posted_revision=current_request.posted_revision,
        active_workers=(),
    )

    draw_function = cast(st.DrawFn, drawn.draw)

    previous_revision = current_request.revision

    finished_state: RequestState | None = None

    reached_posted = False

    step_index = 0

    for one_token in tokens:
        step_index = step_index + 1

        offered_tokens = legal_step_tokens(walk)

        assert one_token in offered_tokens

        token_changes_nothing = one_token in UNCHANGED_STEP_TOKENS

        if token_changes_nothing:
            one_event = draw_unchanged_step(
                draw_function, ADVERSARIAL_CONTEXT, walk, step_index, one_token
            )

            next_walk = walk
        else:
            one_event, next_walk = draw_progress_step(
                draw_function, ADVERSARIAL_CONTEXT, walk, step_index, one_token
            )

        next_request = transition(current_request, one_event)

        assert next_request.state == next_walk.state

        assert next_request.revision == next_walk.revision

        assert next_request.posted_revision == next_walk.posted_revision

        assert next_request.active_workers == frozenset(next_walk.active_workers)

        assert next_request.revision >= previous_revision

        if finished_state is not None:
            assert next_request.state == finished_state

        state_is_finished = next_request.state in FINISHED_STATES

        if state_is_finished and finished_state is None:
            finished_state = next_request.state

        posted_revision_is_set = next_request.posted_revision is not None

        state_is_posted = next_request.state == RequestState.POSTED

        assert posted_revision_is_set == state_is_posted

        if state_is_posted:
            reached_posted = True

        previous_revision = next_request.revision

        walk = next_walk

        current_request = next_request

    assert reached_posted

    assert current_request.state == RequestState.POSTED

    assert current_request.posted_revision == current_request.revision


def test_the_walker_offers_an_out_of_date_result_from_the_second_revision_onwards() -> None:
    """The second revision is the first with an older revision for a tracked worker to answer."""
    second_revision_walk = WalkState(
        state=RequestState.RUNNING,
        revision=2,
        posted_revision=None,
        active_workers=(ADVERSARIAL_TRACKED_WORKER,),
    )

    second_revision_tokens = legal_step_tokens(second_revision_walk)

    assert OLD_RESULT_TOKEN in second_revision_tokens

    later_revision_walk = WalkState(
        state=RequestState.RUNNING,
        revision=7,
        posted_revision=None,
        active_workers=(ADVERSARIAL_TRACKED_WORKER,),
    )

    later_revision_tokens = legal_step_tokens(later_revision_walk)

    assert sorted(second_revision_tokens) == sorted(later_revision_tokens)


def test_the_walker_names_a_worker_no_request_is_tracking() -> None:
    """The untracked reports must really come from a worker the request never started.

    If the walker reused the request's own worker id, every one of those steps would take the
    tracked branch instead and the untracked rule would never be exercised at all. The id scheme
    is what guarantees it, so the guarantee is checked rather than assumed.
    """
    stray_result = find(
        LATE_RESULTS_ON_A_POSTED_REQUEST, result_comes_from_a_worker_the_request_is_not_tracking
    )

    assert stray_result.worker_id not in POSTED_WALK.active_workers

    assert stray_result.revision <= POSTED_WALK.revision


def test_the_walker_can_link_a_partial_post_to_its_request() -> None:
    """A partial post that names its request takes a different dispatch clause than one that does
    not, so the walker has to be able to draw both."""
    linked_post = find(PARTIAL_POSTS_ON_A_POSTED_REQUEST, post_names_its_request)

    assert linked_post.request_id == ADVERSARIAL_REQUEST_ID

    assert linked_post.revision == POSTED_WALK.revision


@pytest.mark.parametrize("state", ALL_WALK_STATES)
@given(drawn=st.data())
def test_every_legal_step_leaves_a_loaded_request_valid_and_its_other_fields_alone(
    state: RequestState, drawn: DataObject
) -> None:
    """Identity, arrival order, dependencies and what a request replaces survive every step."""
    request = build_loaded_request_in(state)

    walk = WalkState(
        state=state,
        revision=request.revision,
        posted_revision=request.posted_revision,
        active_workers=(ADVERSARIAL_TRACKED_WORKER,),
    )

    draw_function = cast(st.DrawFn, drawn.draw)

    offered_tokens = legal_step_tokens(walk)

    step_index = 0

    for one_token in offered_tokens:
        step_index = step_index + 1

        token_changes_nothing = one_token in UNCHANGED_STEP_TOKENS

        if token_changes_nothing:
            one_event = draw_unchanged_step(
                draw_function, ADVERSARIAL_CONTEXT, walk, step_index, one_token
            )
        else:
            progress_step = draw_progress_step(
                draw_function, ADVERSARIAL_CONTEXT, walk, step_index, one_token
            )

            one_event = progress_step[0]

        next_request = transition(request, one_event)

        revalidated_request = Request.model_validate(next_request.model_dump())

        assert revalidated_request == next_request

        posted_revision_is_set = next_request.posted_revision is not None

        state_is_posted = next_request.state == RequestState.POSTED

        assert posted_revision_is_set == state_is_posted

        assert next_request.request_id == request.request_id

        assert next_request.chat_id == request.chat_id

        assert next_request.requester == request.requester

        assert next_request.origin_message_id == request.origin_message_id

        assert next_request.seq == request.seq

        assert next_request.depends_on == request.depends_on

        assert next_request.replaces == request.replaces

        event_is_an_amendment = isinstance(one_event, RequestAmended)

        if event_is_an_amendment:
            continue

        assert next_request.spec == request.spec

        assert next_request.revision == request.revision
