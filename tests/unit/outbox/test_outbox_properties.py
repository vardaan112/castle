"""The nine properties of the outbox, checked after every step of a history with no posts in it.

The first five tests are about the generator option the rest of the file depends on: a history drawn
from ``POSTLESS_CHAT_HISTORIES`` must be legal, must carry no post of its own, must leave the walk's
own rule table alone, and must still reach the states an outbox has to make decisions about. They
need nothing from parts 3.1 and 3.2 and run today. If the postless option ever stopped withholding a
post — because a fourth post-building step was added to the walk and not to
``POST_INTENDING_TOKENS`` — the first of them fails, which is what keeps that list honest.

The nine properties then run the whole outbox over such a history, through the driver in
``tests/outbox_harness.py``, and check after **every** step that the thing they are named for still
holds. Each failure message names the property, the step it broke on, and the values that broke it,
because the reader is whoever trips it two parts from now.

**Two tests here are deliberately not among the nine**, and both exist because of what the nine
cannot see. ``ChatState``'s fold already enforces much of the outbox's correctness — the state
machine refuses an answer at the wrong revision, refuses a post key twice, and clears a held answer
when a request is cancelled — so a bug in the outbox often shows up first as an event the fold would
not take. ``test_the_fold_accepts_every_event_the_outbox_produced`` is that line of defence, and
``test_the_result_fence_accepts_only_the_result_the_fold_made_current`` is the one check here that
can see the revision fence at all: a fence that waves a stale result through emits nothing and
changes no state, so not one of the nine would notice.

**The forced generators, and the survey over them.** Four generators force a shape the uniform
walk reaches rarely or never: the spine, the contended spine, the held-ack spine and the
one-requester spine. ``test_every_property_reaches_its_case_under_the_default_tunables`` counts how
often each property reaches the case it is named for, at the gate's own budget, and fails below a
measured floor, so a property cannot quietly go vacuous again.

**What the properties take as given.** A request that is READY has every dependency terminal and
holds an answer at its own revision, both because the fold enforces it rather than because the
outbox arranges it. Property 4 is therefore a guard against a future change to the state machine
rather than a check with teeth today; its own docstring says so.
"""

import asyncio
from collections.abc import Callable
from typing import cast

from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from chatagent.domain.chat_state import ChatState, fold
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    ChatterIgnored,
    Event,
    PostConfirmed,
    PostIntended,
    RequestCancelled,
    ResultReady,
)
from chatagent.domain.ids import ChatId, MessageId, RequestId, Seq, WorkerId
from chatagent.domain.messages import Reaction
from chatagent.domain.policy import (
    DEFAULT_ACK_EMOJI,
    DEFAULT_ACK_WAIT_SECONDS,
    DEFAULT_CANCEL_ACK_EMOJI,
    DEFAULT_MAX_POST_CHARS,
    DEFAULT_MIN_POST_GAP_MS,
    DEFAULT_STATUS_AFTER_SECONDS,
    AnswerPlan,
    OutboxConfig,
    plan,
)
from chatagent.domain.requests import RequestState, is_terminal
from chatagent.ports.gateway import TransientSendError
from tests.builders import make_outbox_config
from tests.conftest import slow_property
from tests.histories import (
    AMEND_STEER,
    CANCEL,
    CHAT_HISTORIES,
    DECIDE_INTAKE,
    IGNORE_CHATTER,
    INGEST_MESSAGE,
    OLD_RESULT_READY,
    POST_FULL,
    POST_INTENDING_TOKENS,
    POST_NEXT_CHUNK,
    POST_PARTIAL,
    POSTLESS_CHAT_HISTORIES,
    RESULT_READY,
    SIMPLE_IDS,
    UNBLOCK,
    WORKER_FAILED_FINAL,
    WORKER_STARTED,
    ChatHistory,
    WalkState,
    build_chat_history,
    chat_request_step_tokens,
    draw_chat_create_named_request,
    draw_chat_request_step,
    draw_chat_step,
    draw_chat_token_step,
    empty_chat_walk,
    tokens_without_post_intentions,
    unused_origin_messages,
)
from tests.outbox_harness import (
    HARNESS_START,
    HarnessRun,
    HarnessStep,
    default_policy,
    drive,
    new_harness,
    run_history,
)
from tests.outbox_spines import (
    DEPENDENCY_RELEASE_CASES,
    HELD_ACK_CANCELLED_REQUEST_INDEXES,
    POSTLESS_HELD_ACK_HISTORIES,
    POSTLESS_ONE_REQUESTER_HISTORIES,
    DependencyCase,
)

ANSWER_PARTS = ["full", "fast"]
"""The parts that say something about a request's own answer: the answer, and the take before it.

Properties 2 and 6 use this. A take carries a revision, so the fence applies to it exactly as it
applies to an answer, and a take must still come after the ack.
"""

ORDERED_ANSWER_PARTS = ["full"]
"""The parts whose **order** against other requests is a rule. Only the answer itself.

Properties 4 and 7 use this, and the distinction is what `make deep` found at 2,000 examples after
200 had passed for weeks. A quick take is not an answer: it states no figure, it reads no market,
and the full answer supersedes it. Two rules follow.

Property 4 says an answer waits for its dependencies. A take must not: it exists to go out while
the real work is still running, so holding it behind a dependency chain would make it arrive with
the answer it was meant to precede, which the worker's own fast-take docstring calls worthless.
The deep run posted `r-18:1:fast` while `r-18`'s dependency `r-2` was still QUEUED.

Property 7 says each requester's answers keep their `seq` order. A take and its answer are two
posts for *one* request, so including takes compared a request against itself: the deep run failed
on "alice was answered about request r-3 at seq 0 after request r-3 at seq 0", which is `0 > 0`.
"""


def intention_is_an_ordered_answer(intention: PostIntended) -> bool:
    """Report whether one intended post is subject to the ordering rules.

    Args:
        intention: The post to judge.

    Returns:
        True for a request's answer, false for the take that precedes it.
    """
    part_is_ordered = intention.part in ORDERED_ANSWER_PARTS

    return part_is_ordered


ACK_PART = "ack"

APOLOGY_PART = "apology"

FIRST_WALK_REVISION = 1

RETRY_SEED = 2

BACKLOG_SEED = 3

TWO_ACKS_AT_ONCE = 2

TWO_ANSWERS_AT_ONCE = 2

ONE_ANSWER_PAIR = 1

ONE_STALE_RESULT = 1

STALE_REVISION_REASON = "stale_revision"

ONE_FAILED_SEND = 1

NO_INTENTIONS = 0

NO_APOLOGIES = 0

ONE_APOLOGY = 1

SPINE_CHAT_TOKENS = [
    INGEST_MESSAGE,
    INGEST_MESSAGE,
    INGEST_MESSAGE,
    INGEST_MESSAGE,
    DECIDE_INTAKE,
    IGNORE_CHATTER,
]

FIRST_REQUEST = 0

SECOND_REQUEST = 1

THIRD_REQUEST = 2

FOURTH_REQUEST = 3

NO_DEPENDENCY = "no_dependency"

DEPENDS_ON_FIRST = "depends_on_first"

SPINE_CREATION_PLAN = [NO_DEPENDENCY, NO_DEPENDENCY, DEPENDS_ON_FIRST, NO_DEPENDENCY]

SPINE_REQUEST_STEPS = [
    (FIRST_REQUEST, WORKER_STARTED),
    (FIRST_REQUEST, WORKER_FAILED_FINAL),
    (THIRD_REQUEST, UNBLOCK),
    (THIRD_REQUEST, WORKER_STARTED),
    (THIRD_REQUEST, RESULT_READY),
    (SECOND_REQUEST, WORKER_STARTED),
    (SECOND_REQUEST, RESULT_READY),
    (FOURTH_REQUEST, WORKER_STARTED),
    (FOURTH_REQUEST, CANCEL),
]

SPINE_TAIL_STEPS = 4

CONTENDED_MESSAGE_COUNT = 4

CONTENDED_CREATION_OFFSETS = [3, 2, 1]
"""Which spare message each contended request comes from: the latest first, so seq descends."""

CONTENDED_FIRST = 0

CONTENDED_MIDDLE = 1

CONTENDED_REQUEST_STEPS = [
    (CONTENDED_FIRST, WORKER_STARTED),
    (CONTENDED_FIRST, AMEND_STEER),
    (CONTENDED_FIRST, OLD_RESULT_READY),
    (CONTENDED_MIDDLE, CANCEL),
]

CONTENDED_TAIL_STEPS = 0
"""This spine takes no tail of weighted steps, and the reason is the backlog it exists to build.

A weighted step may settle the first message, and settling it releases the acks it was holding —
one per step, as they are owed. Measured over three examples, two of them did exactly that and the
backlog the spine is for never formed. So this spine is fully scripted and the variety comes from
the senders, the texts and the specs the draws still choose.
"""

LONG_ACK_WAIT_SECONDS = 600.0
"""An ack wait no history here can outlast, so the acks behind an unsettled message pile up."""

SURVEY_MINIMUM_READY_HISTORIES = 1

SURVEY_MINIMUM_CANCELLED_HISTORIES = 1

SPINE_WORKER: tuple[WorkerId, ...] = (WorkerId("w-1"),)


def run_property(decorated: object) -> None:
    """Run one ``@given`` property to completion.

    A ``@given``-decorated function is an ordinary callable that takes no arguments and spends its
    whole example budget when called, which is what lets a test measure across every example and
    then assert once. pyright reads the undecorated signature, so the call goes through here, as it
    does in ``tests/unit/domain/test_generator_coverage.py``.

    Args:
        decorated: The decorated property, which takes no arguments of its own any more.
    """
    runnable = cast(Callable[[], None], decorated)

    runnable()


def default_config() -> OutboxConfig:
    """Return the outbox tunables with every C0 default named, so a change here is deliberate."""
    config = make_outbox_config(
        order_per_requester=False,
        ack_wait_s=DEFAULT_ACK_WAIT_SECONDS,
        status_after_s=DEFAULT_STATUS_AFTER_SECONDS,
        min_post_gap_ms=DEFAULT_MIN_POST_GAP_MS,
        ack_emoji=DEFAULT_ACK_EMOJI,
        cancel_ack_emoji=DEFAULT_CANCEL_ACK_EMOJI,
        max_post_chars=DEFAULT_MAX_POST_CHARS,
    )

    return config


def backlog_config() -> OutboxConfig:
    """Return the tunables with an ack wait no history here can outlast.

    An ack may only overtake an earlier message that has settled or has waited long enough, so a
    wait this long keeps every ack behind an unsettled message owed but unreleased. That is what
    turns "several acks are released at once, in some order" from a thing no history here produced
    into the ordinary case, which is what properties 3 and 5 need to have teeth.
    """
    config = make_outbox_config(
        order_per_requester=False,
        ack_wait_s=LONG_ACK_WAIT_SECONDS,
        status_after_s=DEFAULT_STATUS_AFTER_SECONDS,
        min_post_gap_ms=DEFAULT_MIN_POST_GAP_MS,
        ack_emoji=DEFAULT_ACK_EMOJI,
        cancel_ack_emoji=DEFAULT_CANCEL_ACK_EMOJI,
        max_post_chars=DEFAULT_MAX_POST_CHARS,
    )

    return config


def ordered_config() -> OutboxConfig:
    """Return the same tunables with per-requester ordering on, which property 7 needs."""
    config = make_outbox_config(
        order_per_requester=True,
        ack_wait_s=DEFAULT_ACK_WAIT_SECONDS,
        status_after_s=DEFAULT_STATUS_AFTER_SECONDS,
        min_post_gap_ms=DEFAULT_MIN_POST_GAP_MS,
        ack_emoji=DEFAULT_ACK_EMOJI,
        cancel_ack_emoji=DEFAULT_CANCEL_ACK_EMOJI,
        max_post_chars=DEFAULT_MAX_POST_CHARS,
    )

    return config


@st.composite
def draw_postless_spine_history(draw: st.DrawFn) -> ChatHistory:
    """Draw a postless history forced through every shape the outbox has to decide about.

    The uniform postless walk is thin where it matters most. Measured over the gate's own budget of
    forty examples it left a request READY in one history, failed one in none and created a
    dependent request in one, because reaching READY takes a created request plus two particular
    request-level steps in a row and failing one takes a step whose weight is one. Eight of the
    nine properties would have been very nearly vacuous on it, which is the exact failure this
    repo's generator-coverage test exists to catch.

    So this spine forces the shapes and leaves the rest to chance: four messages, an intake
    decision, a deliberate silence, then four requests of which the third waits on the first. The
    first request fails outright, which is what an apology is owed for. The third is unblocked once
    it has, runs, and goes READY holding an answer whose one dependency is terminal but was never
    posted. The second simply goes READY. The fourth is cancelled while running. A cancel from
    WAITING or QUEUED survives this harness too; the shape that does not survive is a cancel
    aimed at a request that reached READY, because the outbox posts it in that same step and a
    cancel arriving afterwards is a move POSTED does not allow. A
    tail of ordinary postless steps follows, so the spine is a floor rather than a script.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        A legal history with no post in it, carrying a failed, a cancelled, two ready and one
        dependent request.
    """
    chat_text = draw(SIMPLE_IDS)

    chat_id = ChatId(chat_text)

    walk = empty_chat_walk(chat_id)

    collected_events: list[Event] = []

    step_index = 0

    for one_token in SPINE_CHAT_TOKENS:
        step_index = step_index + 1

        one_event, walk = draw_chat_token_step(draw, walk, step_index, one_token, False)

        collected_events.append(one_event)

    for one_creation in SPINE_CREATION_PLAN:
        step_index = step_index + 1

        spare_messages = unused_origin_messages(walk)

        origin = spare_messages[0]

        depends_on: frozenset[RequestId] = frozenset()

        if one_creation == DEPENDS_ON_FIRST:
            first_request_id = walk.requests[FIRST_REQUEST].context.request_id

            depends_on = frozenset([first_request_id])

        one_event, walk = draw_chat_create_named_request(draw, walk, step_index, origin, depends_on)

        collected_events.append(one_event)

    for one_request_index, one_token in SPINE_REQUEST_STEPS:
        step_index = step_index + 1

        one_event, walk = draw_chat_request_step(
            draw, walk, step_index, one_request_index, one_token
        )

        collected_events.append(one_event)

    for _one_tail_step in range(SPINE_TAIL_STEPS):
        step_index = step_index + 1

        one_event, walk = draw_chat_step(draw, walk, step_index, False)

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = build_chat_history(walk, events)

    return history


POSTLESS_SPINE_HISTORIES: SearchStrategy[ChatHistory] = draw_postless_spine_history()


@st.composite
def draw_postless_contended_history(draw: st.DrawFn) -> ChatHistory:
    """Draw a postless history that contends for the three things no other history here reaches.

    Three of the five planted bugs this harness was built to catch were measured against the real
    policy and caught by nothing, and in all three cases the reason was the same: the histories
    never reached the situation the bug needs. Counted over the gate's budget and again over the
    profile's, the other two strategies produced **no** stale result from a worker a request was
    still tracking, **no** step that released two acks at once, and **no** request cancelled while
    its ack was still owed. This spine produces all three on every example.

    * The first message is never settled by this spine, so every ack behind it waits on
      ``ack_wait_s``. Under a config whose wait is long enough, the acks pile up instead of going
      out one per step, and the order they are finally released in becomes observable.
    * The three requests are created in **descending** ``seq``, which is legal — intake runs one
      task per burst, so decisions come back in any order — and is what makes releasing acks in
      creation order differ from releasing them by ``seq``.
    * The middle request is cancelled from QUEUED, while its own ack is still held.
    * The first request takes a steering amendment and then reports its *old* revision from the
      worker that amendment left in place, which is the one shape the revision fence exists for.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        A legal history with no post in it, holding an ack backlog, a cancel inside it and a stale
        result from a tracked worker.
    """
    chat_text = draw(SIMPLE_IDS)

    chat_id = ChatId(chat_text)

    walk = empty_chat_walk(chat_id)

    collected_events: list[Event] = []

    step_index = 0

    for _one_message in range(CONTENDED_MESSAGE_COUNT):
        step_index = step_index + 1

        one_event, walk = draw_chat_token_step(draw, walk, step_index, INGEST_MESSAGE, False)

        collected_events.append(one_event)

    for one_origin_offset in CONTENDED_CREATION_OFFSETS:
        step_index = step_index + 1

        spare_messages = unused_origin_messages(walk)

        origin = spare_messages[one_origin_offset]

        one_event, walk = draw_chat_create_named_request(
            draw, walk, step_index, origin, frozenset()
        )

        collected_events.append(one_event)

    for one_request_index, one_token in CONTENDED_REQUEST_STEPS:
        step_index = step_index + 1

        one_event, walk = draw_chat_request_step(
            draw, walk, step_index, one_request_index, one_token
        )

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = build_chat_history(walk, events)

    return history


POSTLESS_CONTENDED_HISTORIES: SearchStrategy[ChatHistory] = draw_postless_contended_history()

HARNESS_HISTORIES: SearchStrategy[ChatHistory] = st.one_of(
    POSTLESS_CHAT_HISTORIES,
    POSTLESS_SPINE_HISTORIES,
    POSTLESS_CONTENDED_HISTORIES,
    POSTLESS_HELD_ACK_HISTORIES,
)
"""What the nine properties run over: the uniform postless walk and the three forced spines.

``one_of`` spreads the budget evenly, so each strategy gets about a quarter of the gate's forty
examples and the floors in ``test_every_property_reaches_its_case_under_the_default_tunables`` are
measured over this mix rather than over any one branch. A fifth branch would thin every floor,
which is the cost of adding one.
"""


@slow_property
@given(POSTLESS_CHAT_HISTORIES)
def test_a_postless_history_carries_no_post_intended_and_no_post_confirmed(
    history: ChatHistory,
) -> None:
    """The option withholds every post, and this is the guard that keeps the token list honest.

    A fourth post-building step added to the walk and not to ``POST_INTENDING_TOKENS`` trips this.
    It folds nothing, because what it asserts is about the events the walk built rather than about
    any state they add up to, so it runs at the profile's own budget rather than the slow one.
    """
    step_index = 0

    for one_event in history.events:
        step_index = step_index + 1

        post_failure = (
            f"the postless chat walk built a {one_event.type} at step {step_index} of chat "
            f"{history.chat_id}; every step that builds one is supposed to be in "
            f"POST_INTENDING_TOKENS, which holds {POST_INTENDING_TOKENS}"
        )

        assert not isinstance(one_event, PostIntended | PostConfirmed), post_failure

    pending_failure = (
        f"a postless history ended with pending post keys {history.pending_post_keys}, so "
        f"something intended a post after all"
    )

    assert history.pending_post_keys == (), pending_failure

    confirmed_failure = (
        f"a postless history ended with confirmed post keys {history.confirmed_post_keys}, so "
        f"something posted after all"
    )

    assert history.confirmed_post_keys == (), confirmed_failure


@slow_property
@given(POSTLESS_CHAT_HISTORIES)
def test_a_postless_history_is_still_a_legal_history(history: ChatHistory) -> None:
    """Withholding a step may not produce a history the fold refuses."""
    folded = fold(history.chat_id, history.events)

    event_count = len(history.events)

    version_failure = (
        f"folding a postless history of {event_count} events gave version {folded.version}"
    )

    assert folded.version == event_count, version_failure


@slow_property
@given(POSTLESS_SPINE_HISTORIES)
def test_the_forced_postless_spine_reaches_every_shape_it_claims_to(
    history: ChatHistory,
) -> None:
    """The spine is only worth running if it really forces what its docstring says it forces.

    Every example, not most of them: a failed request, a cancelled one, a request left holding an
    answer in READY, and a request with a dependency that finished without being posted.

    **The shapes are asserted on the scripted prefix, not on the final fold**, and the difference
    is not a technicality. The spine ends with four freely drawn tail steps so that it is a floor
    rather than a script, and a tail step is free to cancel or amend a request the script left
    READY — which takes that shape back out of the final state. `make deep` found exactly that at
    2000 examples, where forty never did: a history whose final fold held only CANCELLED and
    FAILED. The scripted prefix is where the spine's guarantee actually lives, and the properties
    see every intermediate state anyway, because the driver runs them after every event. So this
    folds the prefix and asserts there; the tail's only job is variety, and the final history is
    still checked for legality below.
    """
    scripted_event_count = (
        len(SPINE_CHAT_TOKENS) + len(SPINE_CREATION_PLAN) + len(SPINE_REQUEST_STEPS)
    )

    scripted_events = history.events[:scripted_event_count]

    folded = fold(history.chat_id, scripted_events)

    reached: set[RequestState] = set()

    dependent_count = 0

    for one_id in folded.request_order:
        one_request = folded.requests[one_id]

        reached.add(one_request.state)

        dependency_count = len(one_request.depends_on)

        if dependency_count > 0:
            dependent_count = dependent_count + 1

    failed_failure = f"the spine stopped failing a request: it reached {sorted(reached)}"

    assert RequestState.FAILED in reached, failed_failure

    cancelled_failure = f"the spine stopped cancelling a request: it reached {sorted(reached)}"

    assert RequestState.CANCELLED in reached, cancelled_failure

    ready_failure = f"the spine stopped leaving a request READY: it reached {sorted(reached)}"

    assert RequestState.READY in reached, ready_failure

    held_count = len(folded.results)

    held_failure = f"the spine left no answer held in READY: results holds {held_count}"

    assert held_count > 0, held_failure

    whole_history = fold(history.chat_id, history.events)

    legality_failure = (
        f"the spine's tail left an illegal history: {len(history.events)} events folded to "
        f"version {whole_history.version}"
    )

    assert whole_history.version == len(history.events), legality_failure

    dependent_failure = (
        f"the spine stopped creating a dependent request: {dependent_count} of them have one"
    )

    assert dependent_count > 0, dependent_failure

    for one_event in history.events:
        post_failure = f"the spine built a {one_event.type}, so it is not postless"

        assert not isinstance(one_event, PostIntended | PostConfirmed), post_failure


def test_withholding_posts_does_not_change_the_rule_table() -> None:
    """The option is a choice of subset, not a change to what the walk says is legal.

    ``chat_request_step_tokens`` has to keep offering the post steps, because a test elsewhere
    diffs that table against the rules ``ChatState`` enforces, in both directions. The withholding
    lives in a filter instead, and this pins both halves on the three states that between them
    offer all three post steps: the table still offers them, and the filter removes exactly those
    and keeps every other token in its original order.
    """
    ready_walk = WalkState(
        state=RequestState.READY,
        revision=FIRST_WALK_REVISION,
        posted_revision=None,
    )

    posted_walk = WalkState(
        state=RequestState.POSTED,
        revision=FIRST_WALK_REVISION,
        posted_revision=FIRST_WALK_REVISION,
    )

    running_walk = WalkState(
        state=RequestState.RUNNING,
        revision=FIRST_WALK_REVISION,
        posted_revision=None,
        active_workers=SPINE_WORKER,
        attempts=1,
    )

    cases = [
        (ready_walk, [POST_PARTIAL, POST_FULL]),
        (posted_walk, [POST_PARTIAL, POST_NEXT_CHUNK]),
        (running_walk, [POST_PARTIAL]),
    ]

    for one_walk, expected_post_tokens in cases:
        offered = chat_request_step_tokens(one_walk)

        for one_post_token in expected_post_tokens:
            offered_failure = (
                f"the rule table stopped offering {one_post_token} in {one_walk.state}: it "
                f"offered {offered}"
            )

            assert one_post_token in offered, offered_failure

        filtered = tokens_without_post_intentions(offered)

        expected: list[str] = []

        for one_token in offered:
            if one_token in POST_INTENDING_TOKENS:
                continue

            expected.append(one_token)

        filter_failure = (
            f"the post filter changed more than the post steps in {one_walk.state}: from "
            f"{offered} it left {filtered} rather than {expected}"
        )

        assert filtered == expected, filter_failure

        empty_failure = f"the post filter left nothing to draw in {one_walk.state}"

        assert len(filtered) > 0, empty_failure


def test_the_ordinary_chat_walk_still_produces_posts() -> None:
    """The control for the first test: the walk with posts left in really does build them.

    Without this, "the postless walk built no post" would be satisfied just as well by a generator
    that had stopped building posts at all, and the option would be proving nothing.
    """
    post_counts: list[int] = []

    @given(CHAT_HISTORIES)
    def survey(history: ChatHistory) -> None:
        for one_event in history.events:
            if isinstance(one_event, PostIntended):
                post_counts.append(1)

    run_property(survey)

    total_posts = len(post_counts)

    assert total_posts > 0, "the ordinary chat walk built no PostIntended at all"


def test_the_postless_walk_still_reaches_the_states_the_outbox_must_decide_about() -> None:
    """A floor under the uniform postless walk, measured at the profile's own budget.

    These are floors rather than equalities, for the reason the generator-coverage test gives: the
    walk is weighted and random, and pinning its exact reach would fail on any change to a weight.
    The numbers behind them, measured over the profile's two hundred examples, were a READY request
    in 33 histories and a cancelled one in 40. At the gate's *slow* budget of forty the same walk
    reached READY once and a failure never, which is why the nine properties also run over the
    forced spine and why this floor is deliberately low: it is a liveness check on the uniform
    walk, not the coverage the properties rely on.
    """
    ready_histories: list[ChatId] = []

    cancelled_histories: list[ChatId] = []

    @given(POSTLESS_CHAT_HISTORIES)
    def survey(history: ChatHistory) -> None:
        reached: set[RequestState] = set()

        folded = fold(history.chat_id, history.events)

        for one_request in folded.requests.values():
            reached.add(one_request.state)

        if RequestState.READY in reached:
            ready_histories.append(history.chat_id)

        if RequestState.CANCELLED in reached:
            cancelled_histories.append(history.chat_id)

    run_property(survey)

    ready_count = len(ready_histories)

    ready_failure = (
        f"the postless chat walk left a request READY in only {ready_count} histories, so the "
        f"outbox would have nothing to answer"
    )

    assert ready_count >= SURVEY_MINIMUM_READY_HISTORIES, ready_failure

    cancelled_count = len(cancelled_histories)

    cancelled_failure = (
        f"the postless chat walk cancelled a request in only {cancelled_count} histories, so "
        f"property 3 would have nothing to check"
    )

    assert cancelled_count >= SURVEY_MINIMUM_CANCELLED_HISTORIES, cancelled_failure


async def run_default(history: ChatHistory) -> HarnessRun:
    """Drive one history through the real outbox with the C0 default tunables."""
    policy = default_policy()

    run = await run_history(history, config=default_config(), policy=policy)

    return run


async def run_with_one_failed_send(history: ChatHistory) -> HarnessRun:
    """Drive one history with the platform refusing the very first send it is given.

    The failure is transient, so the post stays pending and the next step sends it again under the
    same key. That retry is the path property 1 is really about, and arming it needs the gateway
    before the run starts, which is what ``new_harness`` is for.
    """
    policy = default_policy()

    harness = new_harness(seed=RETRY_SEED, config=default_config(), policy=policy)

    harness.gateway.fail_next(ONE_FAILED_SEND, TransientSendError())

    run = await drive(harness, history)

    return run


def check_no_key_was_intended_twice(run: HarnessRun, label: str) -> None:
    """Fail naming the step and the key when one post key is intended more than once.

    Args:
        run: The finished run.
        label: What to call the run in the failure message, since two tests share this check.
    """
    step_for_key: dict[str, str] = {}

    for one_step in run.steps:
        for one_intention in one_step.intentions:
            one_key = str(one_intention.post_key)

            earlier_step = step_for_key.get(one_key)

            duplicate_failure = (
                f"property 1 (no post_key is ever intended twice) broke {label} at "
                f"{one_step.describe()}: post_key {one_key} was already intended at "
                f"{earlier_step}"
            )

            assert earlier_step is None, duplicate_failure

            step_for_key[one_key] = one_step.describe()


async def run_ordered(history: ChatHistory) -> HarnessRun:
    """Drive one history through the real outbox with per-requester ordering on."""
    policy = default_policy()

    run = await run_history(history, config=ordered_config(), policy=policy)

    return run


def request_id_for_intention(state: ChatState, intention: PostIntended) -> RequestId | None:
    """Return the request one intended post is about, without reading its key.

    Most posts name their request outright. An ack is the exception: its plan carries no revision,
    and the event's ``request_id`` and ``revision`` are both-or-neither, so an ack may legitimately
    name neither. What it always has is a reaction target, and that target is the request's origin
    message, which no two requests share.

    Args:
        state: The state to resolve the origin message against.
        intention: The intended post.

    Returns:
        The request the post is about, or None when it is about no single request.
    """
    named_id = intention.request_id

    if named_id is not None:
        return named_id

    payload = intention.payload

    if not isinstance(payload, Reaction):
        no_request = None

        return no_request

    for one_id in state.request_order:
        one_request = state.requests[one_id]

        if one_request.origin_message_id == payload.message_id:
            return one_id

    unmatched = None

    return unmatched


def intention_is_an_answer(intention: PostIntended) -> bool:
    """Report whether one intended post carries a request's answer."""
    part_is_an_answer = intention.part in ANSWER_PARTS

    return part_is_an_answer


def message_a_post_is_about(intention: PostIntended) -> MessageId | None:
    """Return the message one post names: its reaction target, or the message it quotes."""
    payload = intention.payload

    if isinstance(payload, Reaction):
        reacted_to = payload.message_id

        return reacted_to

    quoted = payload.reply_to

    return quoted


def posts_in_transcript(run: HarnessRun, step: HarnessStep) -> list[tuple[int, PostIntended]]:
    """Return the posts of ours in one step's transcript, each with its line number.

    Args:
        run: The finished run, which knows which intention each key belongs to.
        step: The step whose transcript prefix is being read.

    Returns:
        One pair per entry this system sent, in transcript order, counting lines from one.
    """
    found: list[tuple[int, PostIntended]] = []

    position = 0

    for one_entry in step.transcript_after:
        position = position + 1

        one_intention = run.intention_for(one_entry.post_key)

        if one_intention is None:
            continue

        found.append((position, one_intention))

    return found


def seq_of_acked_message(run: HarnessRun, intention: PostIntended) -> Seq | None:
    """Return the arrival position of the message one ack reacted to.

    Args:
        run: The finished run.
        intention: An ack's intention, whose payload is the reaction.

    Returns:
        The ``seq`` of the message the ack is on, or None when the ack is on nothing this chat
        ingested.
    """
    payload = intention.payload

    if not isinstance(payload, Reaction):
        not_a_reaction = None

        return not_a_reaction

    message = run.final_state.messages.get(payload.message_id)

    if message is None:
        unknown_message = None

        return unknown_message

    acked_seq = message.seq

    return acked_seq


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_1_no_post_key_is_ever_intended_twice(history: ChatHistory) -> None:
    """Property 1: one post key is intended once in a run, retries and all.

    The key is the fence, so a key intended twice is a post the chat can see twice. The run it is
    checked over includes the retry after a delivery that failed: a transient send failure leaves
    the post pending, the next step asks the policy again, and asking again must produce the same
    key rather than a second intention of it.

    What this cannot see is a *second key for the same post*, which is what an ack keyed at the
    current revision instead of ``ACK_REVISION`` would produce. Property 5 is where that shows up.
    """
    run = await run_default(history)

    check_no_key_was_intended_twice(run, "in a run with no send failures")


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_1_holds_across_a_send_that_failed_and_was_retried(
    history: ChatHistory,
) -> None:
    """Property 1 again, over a run whose first send the platform refused.

    This is the half of property 1 that the ordinary run cannot reach. A transient failure leaves
    the post written down and unconfirmed, so the next step is asked about it again, and asking
    again has to produce the same key rather than a second intention of it. The gateway answers a
    repeat of a key it has already sent from its own record, so a post that did reach the platform
    before the failure is not sent twice either.
    """
    run = await run_with_one_failed_send(history)

    check_no_key_was_intended_twice(run, "in a run with one refused send")

    failed_steps = 0

    for one_step in run.steps:
        if one_step.delivery_halt is not None:
            failed_steps = failed_steps + 1

    intention_count = len(run.intentions)

    if intention_count > NO_INTENTIONS:
        quiet_failure = (
            f"the armed send failure never fired although this run intended {intention_count} "
            f"posts, so nothing here exercised a retry; chat {run.chat_id}"
        )

        assert failed_steps >= ONE_FAILED_SEND, quiet_failure


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_2_an_answer_posts_the_revision_the_request_stood_at(
    history: ChatHistory,
) -> None:
    """Property 2: an answer's revision is the request's revision when it was intended.

    The state machine refuses a full answer at any other revision, so a breach shows up twice: here
    with both revisions named, and as an event the fold would not take. Both are wanted. This one
    says which revision was posted and which was current; the other says the fold caught it.
    """
    run = await run_default(history)

    for one_step in run.steps:
        for one_intention in one_step.intentions:
            if not intention_is_an_answer(one_intention):
                continue

            request_id = one_intention.request_id

            unnamed_failure = (
                f"property 2 (an answer posts the request's revision) broke at "
                f"{one_step.describe()}: the {one_intention.part} post {one_intention.post_key} "
                f"names no request, so no revision can be checked against one"
            )

            assert request_id is not None, unnamed_failure

            request = one_step.state_at_decision.requests.get(request_id)

            unknown_failure = (
                f"property 2 (an answer posts the request's revision) broke at "
                f"{one_step.describe()}: post {one_intention.post_key} answers request "
                f"{request_id}, which this chat has not created"
            )

            assert request is not None, unknown_failure

            revision_failure = (
                f"property 2 (an answer posts the request's revision) broke at "
                f"{one_step.describe()}: post {one_intention.post_key} posts revision "
                f"{one_intention.revision} while request {request_id} stood at revision "
                f"{request.revision}"
            )

            assert one_intention.revision == request.revision, revision_failure


def check_nothing_was_intended_for_a_cancelled_request(run: HarnessRun) -> None:
    """Fail naming the step and the post when the outbox spoke about a cancelled request.

    Shared by property 3 and by the backlog test, which reaches the case property 3 is really
    about: a request cancelled while its own ack was still being held back.

    Args:
        run: The finished run.
    """
    for one_step in run.steps:
        for one_intention in one_step.intentions:
            request_id = request_id_for_intention(one_step.state_at_decision, one_intention)

            if request_id is None:
                continue

            request = one_step.state_at_decision.requests.get(request_id)

            if request is None:
                continue

            cancelled_failure = (
                f"property 3 (nothing is intended for a cancelled request) broke at "
                f"{one_step.describe()}: the {one_intention.part} post {one_intention.post_key} "
                f"was intended for request {request_id}, which is {request.state}"
            )

            assert request.state != RequestState.CANCELLED, cancelled_failure


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_3_nothing_is_intended_for_a_cancelled_request(
    history: ChatHistory,
) -> None:
    """Property 3: once a request is CANCELLED, the outbox has nothing more to say about it.

    Every part counts, not only answers. An *answer* for a cancelled request is unreachable anyway,
    because the fold drops the held result when a request leaves READY, so what this really guards
    is the ack and the status line: a request cancelled before its ack was released must not then
    be acked.
    """
    run = await run_default(history)

    check_nothing_was_intended_for_a_cancelled_request(run)


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_4_an_answer_waits_for_every_dependency_to_finish(
    history: ChatHistory,
) -> None:
    """Property 4: an answer is not intended while a request it depends on is still live.

    **This property cannot fail today, and that is a finding rather than a comfort.** A request has
    to be READY before its answer can be intended, and the only way into READY from WAITING is a
    ``RequestUnblocked`` that the fold itself refuses unless every dependency has finished. So the
    condition is already true of every request the outbox is ever offered, whatever the release
    policy does, and dropping the dependency check from the policy would not make this fail.

    It is kept because it is cheap and because it guards the state machine rather than the outbox:
    if a later part makes READY reachable another way, this is what notices. The claim that it
    cannot fail is measured rather than argued: across 160 runs of the four generators, no step
    reached a READY request holding a current answer behind a dependency that was still live.

    The version with teeth is ``test_property_4_holds_an_answer_while_any_dependency_is_still_live``
    at the foot of this file, which draws the state instead of folding one and does fail when the
    guard is dropped from ``_answer_plans``.

    ``is_terminal`` rather than a POSTED comparison is deliberate and is part 3.1's decision:
    `SPEC.md` section 9 rule 3 says "not POSTED", and a dependency that was cancelled or failed is
    terminal and will never be posted, so holding its dependent on POSTED alone would hold it for
    ever. ``policy._every_dependency_is_terminal`` and ``chat_state.unblockable`` both record that
    reading, and the forced spine reaches that exact shape — a dependency that FAILED — on purpose.
    """
    run = await run_default(history)

    for one_step in run.steps:
        for one_intention in one_step.intentions:
            if not intention_is_an_ordered_answer(one_intention):
                continue

            request_id = one_intention.request_id

            if request_id is None:
                continue

            request = one_step.state_at_decision.requests.get(request_id)

            if request is None:
                continue

            for one_dependency_id in sorted(request.depends_on):
                dependency = one_step.state_at_decision.requests.get(one_dependency_id)

                missing_failure = (
                    f"property 4 (an answer waits for its dependencies) broke at "
                    f"{one_step.describe()}: request {request_id} depends on {one_dependency_id}, "
                    f"which this chat has not created"
                )

                assert dependency is not None, missing_failure

                live_failure = (
                    f"property 4 (an answer waits for its dependencies) broke at "
                    f"{one_step.describe()}: post {one_intention.post_key} answers request "
                    f"{request_id} while its dependency {one_dependency_id} is still "
                    f"{dependency.state}"
                )

                assert is_terminal(dependency.state), live_failure


def step_that_intended(run: HarnessRun, intention: PostIntended) -> HarnessStep | None:
    """Return the step one post was intended on, which is where the policy chose to send it.

    Args:
        run: The finished run.
        intention: The intended post to locate.

    Returns:
        The step whose ``intentions`` hold that post, or None when no step did.
    """
    for one_step in run.steps:
        for one_intention in one_step.intentions:
            if one_intention.post_key == intention.post_key:
                return one_step

    not_intended = None

    return not_intended


def acks_in_transcript_order(run: HarnessRun) -> list[tuple[Seq, PostIntended]]:
    """Return every ack this run sent, in transcript order, with the seq it acknowledges.

    Args:
        run: The finished run.

    Returns:
        One pair per ack in the transcript, in the order the platform recorded them. An ack on a
        message this chat has no record of is left out, and the property below refuses that case
        separately.
    """
    found: list[tuple[Seq, PostIntended]] = []

    for one_entry in run.transcript:
        one_intention = run.intention_for(one_entry.post_key)

        if one_intention is None:
            continue

        if one_intention.part != ACK_PART:
            continue

        acked_seq = seq_of_acked_message(run, one_intention)

        if acked_seq is None:
            continue

        found.append((acked_seq, one_intention))

    return found


def check_acks_came_out_in_arrival_order(run: HarnessRun) -> None:
    """Fail naming both acks when one request was acked twice or two acks came out inverted.

    Shared by property 5 and by the backlog test, which is where several acks are released in
    one step and the order they come out in is the policy's choice rather than forced by when
    each request appeared.

    Args:
        run: The finished run.
    """
    for one_entry in run.transcript:
        one_intention = run.intention_for(one_entry.post_key)

        if one_intention is None:
            continue

        if one_intention.part != ACK_PART:
            continue

        acked_seq = seq_of_acked_message(run, one_intention)

        unknown_failure = (
            f"property 5 (acks come out in arrival order) broke: ack {one_intention.post_key} is "
            f"on message {message_a_post_is_about(one_intention)}, which this chat has no record of"
        )

        assert acked_seq is not None, unknown_failure

    released_acks = acks_in_transcript_order(run)

    checked_index = 0

    for one_seq, one_intention in released_acks:
        earlier_index = 0

        while earlier_index < checked_index:
            earlier_seq, earlier_intention = released_acks[earlier_index]

            earlier_index = earlier_index + 1

            repeat_failure = (
                f"property 5 (acks come out in arrival order) broke: acks "
                f"{earlier_intention.post_key} and {one_intention.post_key} both acknowledge seq "
                f"{one_seq}, so one request was acked twice"
            )

            assert one_seq != earlier_seq, repeat_failure

            if one_seq > earlier_seq:
                continue

            earlier_step = step_that_intended(run, earlier_intention)

            missing_step_failure = (
                f"property 5 (acks come out in arrival order) broke: ack "
                f"{earlier_intention.post_key} is in the transcript but no step intended it"
            )

            assert earlier_step is not None, missing_step_failure

            later_request_id = request_id_for_intention(run.final_state, one_intention)

            known_requests = earlier_step.state_at_decision.requests

            order_failure = (
                f"property 5 (acks come out in arrival order) broke: ack "
                f"{one_intention.post_key} acknowledges seq {one_seq} after ack "
                f"{earlier_intention.post_key} acknowledged seq {earlier_seq}, and its request "
                f"{later_request_id} already existed at {earlier_step.describe()}"
            )

            assert later_request_id not in known_requests, order_failure

        checked_index = checked_index + 1


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_5_acks_appear_in_ascending_seq(history: ChatHistory) -> None:
    """Property 5: acks are released in ascending seq among the requests that existed.

    That sentence is the ack ruling, and it is weaker than `SPEC.md` section 9 rule 1's "strictly
    by ``seq``" because the literal form is unachievable: intake runs one task per burst, so a
    request can be created at a lower ``seq`` than one already acked, and an ack that has reached
    the chat cannot be unsent. Waiting does not mend it either, because the ack wait expires.

    The ruling is checked here as two claims, which keep the teeth of the original:

    * no two acks acknowledge the same ``seq``, which is a request acked twice. This is the check
      that catches an ack keyed at the current revision instead of ``ACK_REVISION``: the second ack
      has a *different* key, so property 1 cannot see it, and only this can.
    * where a later ack does acknowledge an earlier ``seq``, the request it acknowledges must not
      have existed when the earlier ack was intended. An out-of-order ack between two requests the
      policy could both see is the real bug, and it still fails here.

    A transcript is append-only, so reading the finished one is the same claim as reading every
    prefix of it; the failure names the step each ack was intended on, which is more useful than
    the step it became visible on.
    """
    run = await run_default(history)

    check_acks_came_out_in_arrival_order(run)


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_6_a_request_is_acked_before_it_is_answered(history: ChatHistory) -> None:
    """Property 6: no request's ack arrives after its own answer.

    An ack that follows its answer reads as the bot noticing a question it has already answered,
    which is the one ordering mistake a reader of the chat cannot explain away.
    """
    run = await run_default(history)

    for one_step in run.steps:
        ack_lines: dict[str, int] = {}

        answer_lines: dict[str, int] = {}

        for one_position, one_intention in posts_in_transcript(run, one_step):
            request_id = request_id_for_intention(one_step.state_after, one_intention)

            if request_id is None:
                continue

            request_text = str(request_id)

            if one_intention.part == ACK_PART and request_text not in ack_lines:
                ack_lines[request_text] = one_position

            if intention_is_an_answer(one_intention) and request_text not in answer_lines:
                answer_lines[request_text] = one_position

        for one_request_text in answer_lines:
            ack_line = ack_lines.get(one_request_text)

            if ack_line is None:
                continue

            answer_line = answer_lines[one_request_text]

            order_failure = (
                f"property 6 (a request is acked before it is answered) broke at "
                f"{one_step.describe()}: request {one_request_text} was acked on transcript line "
                f"{ack_line} and answered on line {answer_line}"
            )

            assert ack_line < answer_line, order_failure


def check_each_requesters_answers_keep_their_order(run: HarnessRun) -> None:
    """Fail naming both requests when one person's answers came out in the wrong order.

    Shared by property 7 and by the one-requester test, which is where the shape that can break
    the rule — two answers for one person — is forced rather than hoped for.

    Args:
        run: The finished run, driven with ``order_per_requester`` on.
    """
    for one_step in run.steps:
        last_seq: dict[str, Seq] = {}

        last_request: dict[str, str] = {}

        for _position, one_intention in posts_in_transcript(run, one_step):
            if not intention_is_an_ordered_answer(one_intention):
                continue

            if one_intention.chunk_index != FIRST_CHUNK_INDEX:
                continue

            request_id = one_intention.request_id

            if request_id is None:
                continue

            request = one_step.state_after.requests.get(request_id)

            if request is None:
                continue

            requester_text = str(request.requester)

            previous_seq = last_seq.get(requester_text)

            if previous_seq is not None:
                previous_request = last_request[requester_text]

                order_failure = (
                    f"property 7 (each requester's answers keep their order) broke at "
                    f"{one_step.describe()}: {requester_text} was answered about request "
                    f"{request_id} at seq {request.seq} after request {previous_request} at seq "
                    f"{previous_seq}"
                )

                assert request.seq > previous_seq, order_failure

            last_seq[requester_text] = request.seq

            last_request[requester_text] = str(request_id)


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_7_each_requesters_answers_keep_their_own_order(
    history: ChatHistory,
) -> None:
    """Property 7: with ``order_per_requester`` on, one person's answers come out as they asked.

    Only the first chunk of an answer counts. A long answer posts as several entries at one
    revision, and the later ones continue a position in the order rather than taking a new one.

    Over this mix the shape that can break the rule is reached in about two runs in three, because
    it needs two of one person's requests to reach READY; the one-requester spine below forces it
    in every example, and that test is where this property's teeth are.
    """
    run = await run_ordered(history)

    check_each_requesters_answers_keep_their_order(run)


@slow_property
@given(POSTLESS_ONE_REQUESTER_HISTORIES)
async def test_property_7_holds_when_one_person_is_answered_twice(
    history: ChatHistory,
) -> None:
    """Property 7 again, over the one shape that can break it, forced every example.

    The first assertion is on the test itself, as in the backlog test: if the spine stops putting
    two of one person's answers in one transcript, the check below it goes quiet rather than
    failing, and a check that cannot fail is what this file exists to avoid.
    """
    run = await run_ordered(history)

    pair_count = count_answer_pairs_for_one_requester(run)

    vacuity_failure = (
        f"no step of this run held two answers for one requester, so the shape property 7 is "
        f"about did not arise and the check below it proves nothing; chat {run.chat_id}"
    )

    assert pair_count >= ONE_ANSWER_PAIR, vacuity_failure

    check_each_requesters_answers_keep_their_order(run)


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_8_nothing_is_posted_for_a_chatter_message(history: ChatHistory) -> None:
    """Property 8: a message the bot deliberately stayed quiet about gets no post of any kind.

    "A chatter message" is read as a message intake settled as chatter **and** which originated no
    request. The reading matters: nothing in the fold stops a history from ignoring a message as
    chatter and also creating a request from it, and the uniform walk does produce that pair, so
    the stricter reading would fail on a generator artifact rather than on a bug. A message that
    originated a request is a message the bot had something to say about, whatever else was
    recorded against it.
    """
    run = await run_default(history)

    chatter_ids: set[MessageId] = set()

    for one_event in history.events:
        if isinstance(one_event, ChatterIgnored):
            chatter_ids.add(one_event.message_id)

    origin_ids: set[MessageId] = set()

    for one_id in run.final_state.request_order:
        one_request = run.final_state.requests[one_id]

        origin_ids.add(one_request.origin_message_id)

    chatter_only_ids = chatter_ids - origin_ids

    for one_step in run.steps:
        for one_intention in one_step.intentions:
            targeted_id = message_a_post_is_about(one_intention)

            if targeted_id is None:
                continue

            chatter_failure = (
                f"property 8 (nothing is posted for a chatter message) broke at "
                f"{one_step.describe()}: the {one_intention.part} post {one_intention.post_key} "
                f"is about message {targeted_id}, which intake settled as chatter and which "
                f"originated no request"
            )

            assert targeted_id not in chatter_only_ids, chatter_failure


@slow_property
@given(HARNESS_HISTORIES)
async def test_property_9_every_failed_request_gets_exactly_one_apology(
    history: ChatHistory,
) -> None:
    """Property 9: a request that failed is apologised for once, and nothing else is.

    "Exactly one" is a question about a finished run, so the harness drains the outbox after the
    history ends: the clock moves past every wait in the config and the policy is asked again until
    it stops producing posts. Without that, a request that failed on the last event of the history
    would be owed an apology nobody had asked for yet.

    The second half — that only a failed request is apologised for — is the direction a miscounted
    retry budget would break. Should a later part apologise for something else, such as a send the
    platform refused permanently, this is the assertion that has to be widened rather than dropped.
    """
    run = await run_default(history)

    apology_counts: dict[str, int] = {}

    for one_step in run.steps:
        for one_intention in one_step.intentions:
            if one_intention.part != APOLOGY_PART:
                continue

            request_id = request_id_for_intention(one_step.state_at_decision, one_intention)

            unnamed_failure = (
                f"property 9 (every failed request gets exactly one apology) broke at "
                f"{one_step.describe()}: apology {one_intention.post_key} names no request"
            )

            assert request_id is not None, unnamed_failure

            request_text = str(request_id)

            previous_count = apology_counts.get(request_text, NO_APOLOGIES)

            one_more = previous_count + 1

            apology_counts[request_text] = one_more

            repeat_failure = (
                f"property 9 (every failed request gets exactly one apology) broke at "
                f"{one_step.describe()}: request {request_text} has now been apologised for "
                f"{one_more} times"
            )

            assert one_more == ONE_APOLOGY, repeat_failure

    for one_id in run.final_state.request_order:
        one_request = run.final_state.requests[one_id]

        request_text = str(one_id)

        apology_count = apology_counts.get(request_text, NO_APOLOGIES)

        request_failed = one_request.state == RequestState.FAILED

        if request_failed:
            missing_failure = (
                f"property 9 (every failed request gets exactly one apology) broke at the end of "
                f"the run: request {request_text} is FAILED and was apologised for "
                f"{apology_count} times"
            )

            assert apology_count == ONE_APOLOGY, missing_failure

        if not request_failed:
            spurious_failure = (
                f"property 9 (every failed request gets exactly one apology) broke at the end of "
                f"the run: request {request_text} is {one_request.state} and was apologised for "
                f"{apology_count} times"
            )

            assert apology_count == NO_APOLOGIES, spurious_failure


async def run_with_a_backlog(history: ChatHistory) -> HarnessRun:
    """Drive one history under an ack wait no history here can outlast."""
    policy = default_policy()

    run = await run_history(history, config=backlog_config(), policy=policy, seed=BACKLOG_SEED)

    return run


def acks_released_together(run: HarnessRun) -> int:
    """Return the largest number of acks this run released in any one step.

    Args:
        run: The finished run.

    Returns:
        How many acks came out of the busiest single step, which is one when nothing ever piled up.
    """
    largest_batch = 0

    for one_step in run.steps:
        ack_count = 0

        for one_intention in one_step.intentions:
            if one_intention.part == ACK_PART:
                ack_count = ack_count + 1

        if ack_count > largest_batch:
            largest_batch = ack_count

    return largest_batch


@slow_property
@given(POSTLESS_CONTENDED_HISTORIES)
async def test_properties_3_and_5_hold_when_several_acks_are_released_at_once(
    history: ChatHistory,
) -> None:
    """Properties 3 and 5 again, over the one shape that makes the policy's own choices visible.

    Measured against the real policy, neither property could be broken by its planted bug, and in
    both cases the reason was that the situation never arose: every ack went out in the step that
    earned it, so there was never a second ack to order it against and never a cancel that beat one.
    This test holds the acks back — one unsettled message and a wait no history here outlasts — so
    that a whole backlog is released in one step, with one of its requests cancelled meanwhile.

    The first assertion is on the test itself. If the backlog stops forming, the two checks below
    it go quiet rather than failing, and a check that cannot fail is the thing this file exists to
    avoid.
    """
    run = await run_with_a_backlog(history)

    largest_batch = acks_released_together(run)

    vacuous_failure = (
        f"no step of this run released more than {largest_batch} ack, so the backlog this test is "
        f"built on did not form and the two checks below it prove nothing; chat {run.chat_id}"
    )

    assert largest_batch >= TWO_ACKS_AT_ONCE, vacuous_failure

    check_nothing_was_intended_for_a_cancelled_request(run)

    check_acks_came_out_in_arrival_order(run)


@slow_property
@given(POSTLESS_CONTENDED_HISTORIES)
async def test_the_contended_spine_reaches_the_stale_result_the_fence_exists_for(
    history: ChatHistory,
) -> None:
    """The contended spine is only worth running if it really reaches the fence's own case.

    A stale result is one a worker reports for a revision the request has moved past, from a worker
    the request is *still* tracking: a steering amendment raises the revision and leaves the worker
    in place, and the worker then answers the question it was asked before the edit. Every other
    history in this file produced none, counted over both budgets, so this asserts the spine does.
    """
    run = await run_default(history)

    stale_discards = 0

    for one_step in run.steps:
        for one_discard in one_step.discards:
            if one_discard.reason == STALE_REVISION_REASON:
                stale_discards = stale_discards + 1

    stale_failure = (
        f"the contended spine stopped producing a stale result: {stale_discards} were discarded as "
        f"{STALE_REVISION_REASON} over chat {run.chat_id}"
    )

    assert stale_discards >= ONE_STALE_RESULT, stale_failure


@slow_property
@given(HARNESS_HISTORIES)
async def test_the_fold_accepts_every_event_the_outbox_produced(history: ChatHistory) -> None:
    """Not one of the nine: the fold must take every event the outbox hands it.

    The driver drops a *history* event the fold refuses, because the history was drawn against a
    chat that never posts and because `SPEC.md` section 4 has the actor drop a move no rule allows.
    An intention or a confirmation is the outbox's own output, so a fold that refuses one has caught
    the outbox, and the reason it gives is usually more precise than any property here: "post X is
    already waiting to be confirmed", "only revision 3 may be posted".
    """
    run = await run_default(history)

    for one_step in run.steps:
        refusal_descriptions: list[str] = []

        for one_refusal in one_step.refusals:
            refusal_descriptions.append(f"{one_refusal.event.type} -> {one_refusal.reason}")

        refusal_failure = (
            f"the fold refused an event the outbox produced at {one_step.describe()}: "
            f"{refusal_descriptions}"
        )

        assert len(refusal_descriptions) == 0, refusal_failure


@slow_property
@given(HARNESS_HISTORIES)
async def test_the_outbox_settles_once_the_history_has_ended(history: ChatHistory) -> None:
    """Not one of the nine: the outbox must stop having things to post.

    The harness drains the outbox after the history ends, asking the policy again with the clock
    moved past every wait in the config, until a round produces nothing. A policy that never stops
    is usually a policy that is re-intending something it already intended, so the drain running out
    is recorded on the run rather than raised: that way property 1 fails with the key it saw twice,
    and this test says separately that the run never went quiet.
    """
    run = await run_default(history)

    step_count = len(run.steps)

    busy_failure = (
        f"the outbox was still posting when the drain budget ran out, after {step_count} steps of "
        f"chat {run.chat_id}; the last step was {run.steps[-1].describe()}"
    )

    assert not run.drain_exhausted, busy_failure


@slow_property
@given(HARNESS_HISTORIES)
async def test_the_result_fence_accepts_only_the_result_the_fold_made_current(
    history: ChatHistory,
) -> None:
    """Not one of the nine: the only check here that can see the revision fence at all.

    The fence the spec describes — post a result only when its revision is the request's — is
    enforced by the state machine before the outbox is consulted: a stale ``ResultReady`` leaves its
    request RUNNING or re-queues it, so it never becomes an answer whatever the outbox thinks of it.
    ``classify_result`` therefore has no effect on any state the nine properties read; its only
    output is a ``ResultDiscarded``, which is telemetry. A fence that waved every result through
    would pass all nine.

    So this is the question that does see it: a result the fence accepted has to be the one the fold
    made current. If it is not, the fence let a stale result past, and the only reason nothing worse
    happened is that the state machine caught what the outbox did not.
    """
    run = await run_default(history)

    for one_step in run.steps:
        source_event = one_step.source_event

        if not isinstance(source_event, ResultReady):
            continue

        if one_step.source_drop_reason is not None:
            continue

        discard_count = len(one_step.discards)

        if discard_count > 0:
            continue

        held_result = one_step.state_at_decision.results.get(source_event.request_id)

        fence_failure = (
            f"the result fence accepted a result the fold did not make current, at "
            f"{one_step.describe()}: request {source_event.request_id} got a result at revision "
            f"{source_event.revision} from worker {source_event.worker_id}, and the state holds "
            f"{held_result} for it"
        )

        assert held_result == source_event, fence_failure


def acks_intended_before(run: HarnessRun, step_index: int) -> set[str]:
    """Return the requests this run had already acked before one step.

    Args:
        run: The finished run.
        step_index: The step to look back from, which is not itself read.

    Returns:
        The id of every request an earlier step intended an ack for, as text.
    """
    acked: set[str] = set()

    for one_step in run.steps:
        if one_step.index >= step_index:
            continue

        for one_intention in one_step.intentions:
            if one_intention.part != ACK_PART:
                continue

            request_id = request_id_for_intention(one_step.state_at_decision, one_intention)

            if request_id is None:
                continue

            acked.add(str(request_id))

    return acked


def cancels_that_beat_their_own_ack(run: HarnessRun) -> list[str]:
    """Return the requests this run cancelled while their ack was still owed.

    This is the situation property 3 is really about: a request the chat has not acked yet, and
    which the policy must now never ack, because it is CANCELLED. A request whose ack went out
    before the cancel arrived cannot catch the bug property 3 exists for.

    Args:
        run: The finished run.

    Returns:
        One id per cancel that landed before its own ack, as text, in step order.
    """
    found: list[str] = []

    for one_step in run.steps:
        source_event = one_step.source_event

        if not isinstance(source_event, RequestCancelled):
            continue

        if one_step.source_drop_reason is not None:
            continue

        request_text = str(source_event.request_id)

        already_acked = acks_intended_before(run, one_step.index)

        if request_text in already_acked:
            continue

        found.append(request_text)

    return found


@slow_property
@given(POSTLESS_HELD_ACK_HISTORIES)
async def test_the_held_ack_spine_cancels_two_requests_before_their_acks_go_out(
    history: ChatHistory,
) -> None:
    """The held-ack spine is only worth running if it really holds the acks it claims to.

    Two cancels per example, one from QUEUED and one from WAITING, both landing while the request's
    own ack is still owed. The whole spine depends on arithmetic that nothing else pins: the walk
    stamps its steps one second apart and ``ack_wait_s`` defaults to three, so a request created
    two steps after an unsettled message is held and a cancel the step after still beats the ack.
    Should either number change, this fails and says so, rather than leaving property 3 quietly
    vacuous again.
    """
    run = await run_default(history)

    beaten_acks = cancels_that_beat_their_own_ack(run)

    expected_count = len(HELD_ACK_CANCELLED_REQUEST_INDEXES)

    vacuity_failure = (
        f"the held-ack spine cancelled {len(beaten_acks)} requests before their acks went out, "
        f"not {expected_count}, so the case property 3 needs did not arise; chat {run.chat_id}"
    )

    assert len(beaten_acks) == expected_count, vacuity_failure

    cancelled_states: set[RequestState] = set()

    for one_id in run.final_state.request_order:
        one_request = run.final_state.requests[one_id]

        if str(one_id) in beaten_acks:
            cancelled_states.add(one_request.state)

    state_failure = f"the spine's two beaten acks ended in {sorted(cancelled_states)}"

    assert cancelled_states == {RequestState.CANCELLED}, state_failure

    check_nothing_was_intended_for_a_cancelled_request(run)

    check_acks_came_out_in_arrival_order(run)


def answer_plans_for(case: DependencyCase) -> list[AnswerPlan]:
    """Return the answers the release policy plans in one constructed state.

    Args:
        case: The state to put to ``plan``, and what the rule owes it.

    Returns:
        Every answer plan the policy produced for the dependent request.
    """
    plans = plan(case.state, HARNESS_START, default_config())

    found: list[AnswerPlan] = []

    for one_plan in plans:
        if not isinstance(one_plan, AnswerPlan):
            continue

        if one_plan.request_id != case.dependent_request_id:
            continue

        found.append(one_plan)

    return found


@given(DEPENDENCY_RELEASE_CASES)
def test_property_4_holds_an_answer_while_any_dependency_is_still_live(
    case: DependencyCase,
) -> None:
    """Property 4 with teeth: the release policy's own dependency guard, over drawn states.

    The history-level property 4 above cannot fail, and the reason is worth stating once more
    here: ``ChatState`` refuses a ``RequestUnblocked`` whose dependencies have not finished, and no
    transition leads out of a terminal state, so every READY request a fold can produce has
    terminal dependencies already. Dropping the guard from ``_answer_plans`` changes nothing the
    harness can see, which was measured: over 160 runs of the four generators, no step reached a
    READY request holding a current answer behind a live dependency.

    So this property draws the state instead of folding it, exactly as
    ``tests/unit/domain/test_policy.py`` draws its own and for the reason that file records. It
    asserts both directions, because the guard has two ways to be wrong: an answer released while
    something it waits for is live, and an answer held behind a dependency that has finished and
    will therefore never finish again.
    """
    found_plans = answer_plans_for(case)

    answer_was_planned = len(found_plans) > 0

    released_failure = (
        f"property 4 (an answer waits for every dependency) broke: {case.description} and the "
        f"policy planned {len(found_plans)} answer(s) for {case.dependent_request_id}, although "
        f"not every dependency has finished"
    )

    held_failure = (
        f"property 4 (an answer waits for every dependency) broke the other way: "
        f"{case.description} and the policy planned no answer for "
        f"{case.dependent_request_id}, although every dependency has finished"
    )

    if case.answer_is_due:
        assert answer_was_planned, held_failure

    if not case.answer_is_due:
        assert not answer_was_planned, released_failure


TWO_INTENTIONS = 2

P1_TWO_POSTS = "property 1: runs that intended two posts, so a repeated key could show"

P2_ANSWERS = "property 2: answers intended, each at a revision this checks"

P3_BEATEN_ACKS = "property 3: requests cancelled while their own ack was still owed"

P4_DEPENDENT_ANSWERS = "property 4: answers intended for a request that has dependencies"

P5_TWO_ACKS = "property 5: runs that released two acks, so an order exists to check"

P6_ACK_AND_ANSWER = "property 6: steps whose transcript holds one request's ack and its answer"

P7_ORDERED_PAIRS = "property 7: steps whose transcript holds two answers for one requester"

P8_CHATTER = "property 8: runs holding a message settled as chatter that began no request"

P9_APOLOGIES = "property 9: requests that failed and were apologised for"

FENCE_CLASSIFIED = "the fence: results the fence was asked about"

FOLD_EVENTS = "the fold: events the outbox produced for the fold to accept"

SURVEYED_STRATEGIES = [
    POSTLESS_CHAT_HISTORIES,
    POSTLESS_SPINE_HISTORIES,
    POSTLESS_CONTENDED_HISTORIES,
    POSTLESS_HELD_ACK_HISTORIES,
    POSTLESS_ONE_REQUESTER_HISTORIES,
]
"""The generators the vacuity survey counts over: each one separately, at the gate's own budget.

Surveying each in turn rather than ``HARNESS_HISTORIES`` is the whole reason the floors below are
numbers anyone can rely on. ``one_of`` does not split a budget evenly: measured over ten
randomised samples of forty examples, the forced spine's share of the mix ranged from 1 example to
20, so a floor taken over the mix has to survive a run in which one generator appears once, which
makes every floor 1 and says nothing. Per generator the same counts varied by about a quarter.

What this therefore pins is that **every generator still reaches every property's case**. It is
not a claim about any one run of a property over the mix, and the three tests that force a shape
in every example — the held-ack, backlog and one-requester tests — are what pin that.
"""

DEFAULT_TUNABLE_FLOORS = {
    P1_TWO_POSTS: 100,
    P2_ANSWERS: 110,
    P3_BEATEN_ACKS: 60,
    P4_DEPENDENT_ANSWERS: 30,
    P5_TWO_ACKS: 90,
    P6_ACK_AND_ANSWER: 650,
    P8_CHATTER: 28,
    P9_APOLOGIES: 28,
    FENCE_CLASSIFIED: 150,
    FOLD_EVENTS: 550,
}
"""How often each property must reach its own case across the five generators, at least.

Every floor is a measured minimum cut back by about a third, never a wish. Over eight randomised
samples of the five generators at the gate's forty examples each, the smallest totals seen were:
142 runs intending two posts, 161 answers, 80 beaten acks, 40 dependent answers, 131 runs with two
acks, 963 ack-and-answer steps, 41 chatter runs, 40 apologies, 216 classified results and 792
outbox events.

The margin is not timidity. A derandomized property's examples come from ``function_digest``,
which hashes the test's own **source text**, so editing a docstring in this file redraws every
example this survey draws, and a floor at the measured value would fail on a typo fix.

Two counts came out the same in all eight samples, and both are arithmetic rather than luck:
``P3_BEATEN_ACKS`` is two per example of the held-ack spine and nothing else produces one, and
``P4_DEPENDENT_ANSWERS`` is one per example of the forced spine and nothing else produces one.

No floor is zero. ``P3_BEATEN_ACKS`` was zero for all three generators that existed before this
part, which is what the held-ack spine was written for. Property 4's floor counts the answers the
*history* property evaluates rather than the bug it can catch: that bug is unreachable by any
fold, and ``test_property_4_holds_an_answer_while_any_dependency_is_still_live`` is what catches
it.
"""

ORDERED_TUNABLE_FLOORS = {P7_ORDERED_PAIRS: 90}
"""Property 7's floor, counted under ``order_per_requester`` because only that run has it on.

The smallest of eight randomised samples was 129 steps, most of them from the one-requester spine,
whose four messages cannot come from three senders without repeating one. Before that spine the
same count over the mix was zero in four of twelve samples.
"""


def new_case_counters(floor_table: dict[str, int]) -> dict[str, int]:
    """Return a counter at zero for every case one floor table names.

    Args:
        floor_table: The floors this survey is about to measure against.

    Returns:
        One counter per floor, all at zero.
    """
    counters: dict[str, int] = {}

    for one_name in floor_table:
        counters[one_name] = 0

    return counters


def add_to_counter(counters: dict[str, int], name: str, amount: int) -> None:
    """Add to one counter of a survey.

    Args:
        counters: The counters being filled.
        name: Which case was reached.
        amount: How many times it was reached.
    """
    previous = counters[name]

    counters[name] = previous + amount


def count_ack_and_answer_steps(run: HarnessRun) -> int:
    """Return how many steps hold both an ack and an answer for one request in the transcript.

    This reads the transcript the way property 6 reads it, cumulatively, because that is the lens
    whose count says whether property 6 had anything to order.

    Args:
        run: The finished run.

    Returns:
        One per request that is both acked and answered, summed over every step.
    """
    found = 0

    for one_step in run.steps:
        ack_requests: set[str] = set()

        answer_requests: set[str] = set()

        for _position, one_intention in posts_in_transcript(run, one_step):
            request_id = request_id_for_intention(one_step.state_after, one_intention)

            if request_id is None:
                continue

            if one_intention.part == ACK_PART:
                ack_requests.add(str(request_id))

            if intention_is_an_answer(one_intention):
                answer_requests.add(str(request_id))

        shared = ack_requests & answer_requests

        found = found + len(shared)

    return found


def count_answer_pairs_for_one_requester(run: HarnessRun) -> int:
    """Return how many steps hold two first-chunk answers for one requester in the transcript.

    Args:
        run: The finished run, driven with ``order_per_requester`` on.

    Returns:
        One per requester who is twice answered in one step's transcript, summed over the steps.
    """
    found = 0

    for one_step in run.steps:
        answers_per_requester: dict[str, int] = {}

        for _position, one_intention in posts_in_transcript(run, one_step):
            if not intention_is_an_answer(one_intention):
                continue

            if one_intention.chunk_index != FIRST_CHUNK_INDEX:
                continue

            request_id = one_intention.request_id

            if request_id is None:
                continue

            one_request = one_step.state_after.requests.get(request_id)

            if one_request is None:
                continue

            requester_text = str(one_request.requester)

            previous = answers_per_requester.get(requester_text, 0)

            answers_per_requester[requester_text] = previous + 1

        for one_requester in answers_per_requester:
            if answers_per_requester[one_requester] >= TWO_ANSWERS_AT_ONCE:
                found = found + 1

    return found


def count_default_cases(run: HarnessRun, history: ChatHistory, counters: dict[str, int]) -> None:
    """Fill one survey's counters from one run under the C0 default tunables.

    Args:
        run: The finished run.
        history: The history it was driven from, which property 8 reads chatter out of.
        counters: The counters being filled.
    """
    intention_count = len(run.intentions)

    add_to_counter(counters, FOLD_EVENTS, intention_count)

    if intention_count >= TWO_INTENTIONS:
        add_to_counter(counters, P1_TWO_POSTS, 1)

    beaten_acks = cancels_that_beat_their_own_ack(run)

    add_to_counter(counters, P3_BEATEN_ACKS, len(beaten_acks))

    ack_count = 0

    for one_step in run.steps:
        result_was_fenced = isinstance(one_step.source_event, ResultReady)

        if result_was_fenced and one_step.classification is not None:
            add_to_counter(counters, FENCE_CLASSIFIED, 1)

        for one_intention in one_step.intentions:
            if one_intention.part == ACK_PART:
                ack_count = ack_count + 1

            if one_intention.part == APOLOGY_PART:
                add_to_counter(counters, P9_APOLOGIES, 1)

            if not intention_is_an_answer(one_intention):
                continue

            add_to_counter(counters, P2_ANSWERS, 1)

            request_id = one_intention.request_id

            if request_id is None:
                continue

            one_request = one_step.state_at_decision.requests.get(request_id)

            if one_request is None:
                continue

            if len(one_request.depends_on) > 0:
                add_to_counter(counters, P4_DEPENDENT_ANSWERS, 1)

    if ack_count >= TWO_ACKS_AT_ONCE:
        add_to_counter(counters, P5_TWO_ACKS, 1)

    add_to_counter(counters, P6_ACK_AND_ANSWER, count_ack_and_answer_steps(run))

    chatter_ids: set[MessageId] = set()

    for one_event in history.events:
        if isinstance(one_event, ChatterIgnored):
            chatter_ids.add(one_event.message_id)

    origin_ids: set[MessageId] = set()

    for one_id in run.final_state.request_order:
        origin_ids.add(run.final_state.requests[one_id].origin_message_id)

    chatter_only_ids = chatter_ids - origin_ids

    if len(chatter_only_ids) > 0:
        add_to_counter(counters, P8_CHATTER, 1)


def count_ordered_cases(run: HarnessRun, counters: dict[str, int]) -> None:
    """Fill the ordered survey's counter from one run with per-requester ordering on.

    Args:
        run: The finished run.
        counters: The counters being filled.
    """
    pair_count = count_answer_pairs_for_one_requester(run)

    add_to_counter(counters, P7_ORDERED_PAIRS, pair_count)


def check_every_floor_was_met(counters: dict[str, int], floor_table: dict[str, int]) -> None:
    """Fail naming every case a survey did not reach often enough.

    Args:
        counters: What the survey counted.
        floor_table: The floor each case must clear.
    """
    shortfalls: list[str] = []

    for one_name in floor_table:
        one_floor = floor_table[one_name]

        one_count = counters[one_name]

        if one_count < one_floor:
            shortfalls.append(f"{one_name}: {one_count} of a required {one_floor}")

    failure_message = (
        f"these properties did not reach their own case often enough over the gate's budget, so "
        f"they are passing on examples that cannot break them: {shortfalls}"
    )

    assert shortfalls == [], failure_message


def test_every_property_reaches_its_case_under_the_default_tunables() -> None:
    """Count what each property's examples really reach, and fail below a measured floor.

    A property that never meets the situation it is named for passes for the wrong reason, and
    nothing else in this file can tell. Every count is taken at the budget the properties run at,
    so a weight change, a token change or a generator that stops forcing its shape fails here with
    the number it fell to rather than quietly making eight properties vacuous.

    One pass per generator serves all ten counts, because driving the harness is what costs.
    """
    counters = new_case_counters(DEFAULT_TUNABLE_FLOORS)

    for one_strategy in SURVEYED_STRATEGIES:

        @slow_property
        @given(one_strategy)
        def survey(history: ChatHistory) -> None:
            run = asyncio.run(run_default(history))

            count_default_cases(run, history, counters)

        run_property(survey)

    check_every_floor_was_met(counters, DEFAULT_TUNABLE_FLOORS)


def test_property_7_reaches_two_answers_for_one_requester() -> None:
    """Property 7's own survey, because only its run turns per-requester ordering on."""
    counters = new_case_counters(ORDERED_TUNABLE_FLOORS)

    for one_strategy in SURVEYED_STRATEGIES:

        @slow_property
        @given(one_strategy)
        def survey(history: ChatHistory) -> None:
            run = asyncio.run(run_ordered(history))

            count_ordered_cases(run, counters)

        run_property(survey)

    check_every_floor_was_met(counters, ORDERED_TUNABLE_FLOORS)
