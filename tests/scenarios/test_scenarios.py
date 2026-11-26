"""The eleven scenarios of part 4.3: the first conversations this bot holds end to end.

Each one is a scripted timeline, a golden transcript, the invariants the runner holds its log to,
and the handful of assertions its name promises. The golden is the part a person reads; the
assertions are the part that says what the golden is for, so that a golden rewritten by accident
still fails on the thing the scenario exists to show.
"""

import pathlib

import pytest

from chatagent.domain.events import (
    AmendRejected,
    ChatterIgnored,
    Event,
    PostFailed,
    PostIntended,
    RequestAmended,
    RequestCancelled,
    RequestUnblocked,
    ResultReady,
    WorkerFailed,
    WorkerStarted,
)
from chatagent.domain.fields import evolve
from chatagent.domain.ids import MessageId, RequestId
from chatagent.domain.messages import OutgoingPost
from chatagent.domain.policy import APOLOGY_REASON_WORDS, APOLOGY_WITH_REASON, post_key_for
from chatagent.domain.requests import RequestState
from chatagent.sim.invariants import (
    ANSWERING_PARTS,
    check_acks_are_in_seq_order,
    check_answer_revisions,
    check_chatter_is_silent,
    check_dependencies_came_first,
    check_every_question_ended,
    check_no_key_twice,
    check_no_post_was_refused_and_confirmed,
    check_nothing_follows_a_cancel,
    check_the_fold_reproduces_the_state,
    check_the_running_cap,
)
from chatagent.sim.worker_fake import ScriptedFailure
from tests.builders import (
    make_outgoing_post,
    make_post_confirmed,
    make_post_intended,
    make_reaction,
)
from tests.scenarios import runner
from tests.scenarios.runner import (
    LOGGED_EVENT_TYPES,
    SCENARIO_CHAT,
    SCENARIO_START,
    UNLOGGED_EVENT_TYPES,
    ScenarioRun,
    check_golden,
    golden_path,
    goldens_are_being_rewritten,
    run_scenario,
)
from tests.scenarios.scenario import ArmSendFailure, At, Scenario
from tests.scenarios.test_budget_scenarios import (
    EVERY_SCENARIO as EVERY_BUDGET_SCENARIO,
)
from tests.scenarios.test_crash_golden import CRASH_GOLDEN_NAME
from tests.scenarios.test_hedge_scenarios import (
    EVERY_SCENARIO as EVERY_HEDGE_SCENARIO,
)
from tests.scenarios.test_model_intake_scenarios import (
    EVERY_SCENARIO as EVERY_MODEL_SCENARIO,
)
from tests.scenarios.test_multi_scenarios import EVERY_SCENARIO as EVERY_MULTI_SCENARIO
from tests.scenarios.test_steering_scenarios import (
    EVERY_SCENARIO as EVERY_STEERING_SCENARIO,
)
from tests.scenarios.test_worker_scenarios import (
    EVERY_SCENARIO as EVERY_WORKER_SCENARIO,
)
from tests.unit.domain.test_events import union_member_names_of_event

NVDA_PRICE = "what's the price of NVDA?"

AMD_PRICE = "what's the price of AMD?"

TSM_PRICE = "what's the price of TSM?"

LAST_YEAR = "how did NVDA do last year?"

FIVE_YEARS = "make it the last five years for NVDA instead"

MEANT_AMD = "actually I meant AMD, what is the price of AMD?"

DEEP_AMD = "do a deep dive on AMD's last quarter"

DEEP_NVDA = "deep dive on NVDA margins"

DEEP_QQQ = "deep dive on QQQ holdings"

COMPARE_AMD = "and compare it with AMD"

OVERLAP_QUICK_FIRST = Scenario(
    name="overlap_quick_first",
    steps=(
        At(t_seconds=0.0, user="bob", text=DEEP_AMD, label="deep"),
        At(t_seconds=1.0, user="alice", text=NVDA_PRICE, label="quick"),
    ),
)

CANCEL_MID_RUN = Scenario(
    name="cancel_mid_run",
    steps=(
        At(t_seconds=0.0, user="alice", text=DEEP_NVDA, label="q1"),
        At(t_seconds=1.0, user="alice", text="cancel"),
    ),
)

AMEND_MID_RUN_RESTART = Scenario(
    name="amend_mid_run_restart",
    steps=(
        At(t_seconds=0.0, user="alice", text=LAST_YEAR, label="q1"),
        At(t_seconds=3.0, user="alice", text=FIVE_YEARS, reply_to="ack:q1"),
    ),
)
"""Alice narrows her own question three seconds in, which is sooner than a steer is worth.

The symbols never change, so the run's age is the only reason it restarts. ``amend_restart`` is
the half where the symbols change instead.
"""

AMEND_TOO_LATE = Scenario(
    name="amend_too_late",
    steps=(
        At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
        At(t_seconds=5.0, user="alice", text=MEANT_AMD, reply_to="answer:q1"),
    ),
)

CHATTER_REQUIRE_MENTION = Scenario(
    name="chatter_require_mention",
    steps=(
        At(t_seconds=0.0, user="alice", text="morning all"),
        At(t_seconds=1.0, user="bob", text="same here, coffee first"),
        At(t_seconds=2.0, user="alice", text="@castle what's the price of NVDA", label="q1"),
    ),
    require_mention=True,
)

RETRY_THEN_SUCCESS = Scenario(
    name="retry_then_success",
    steps=(At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),),
    worker_failures={NVDA_PRICE: (ScriptedFailure(reason="rate_limited"),)},
)

RETRIES_EXHAUSTED_APOLOGY = Scenario(
    name="retries_exhausted_apology",
    steps=(At(t_seconds=0.0, user="alice", text=TSM_PRICE, label="q1"),),
    worker_failures={
        TSM_PRICE: (
            ScriptedFailure(reason="timeout"),
            ScriptedFailure(reason="timeout"),
            ScriptedFailure(reason="timeout"),
        )
    },
)

DEPENDENCY_WAITS = Scenario(
    name="dependency_waits",
    steps=(
        At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
        At(t_seconds=1.0, user="alice", text=COMPARE_AMD, label="q2"),
    ),
)

DEEP_STATUS_MESSAGE = Scenario(
    name="deep_status_message",
    steps=(At(t_seconds=0.0, user="alice", text=DEEP_QQQ, label="q1"),),
)

PERMANENT_POST_FAILURE_MOVES_ON = Scenario(
    name="permanent_post_failure_moves_on",
    steps=(
        At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
        At(t_seconds=1.0, user="bob", text=AMD_PRICE, label="q2"),
    ),
    send_failures=(
        ArmSendFailure(
            t_seconds=1.5, count=1, permanent=True, reason="the platform blocked this post"
        ),
    ),
)

FIVE_OVERLAP_ONE_WAITS = Scenario(
    name="five_overlap_one_waits",
    steps=(
        At(t_seconds=0.0, user="alice", text=f"{LAST_YEAR} 1", label="q1"),
        At(t_seconds=0.0, user="bob", text=f"{LAST_YEAR} 2", label="q2"),
        At(t_seconds=0.0, user="carol", text=f"{LAST_YEAR} 3", label="q3"),
        At(t_seconds=0.0, user="dave", text=f"{LAST_YEAR} 4", label="q4"),
        At(t_seconds=0.0, user="erin", text=f"{LAST_YEAR} 5", label="q5"),
    ),
)

EVERY_SCENARIO = (
    OVERLAP_QUICK_FIRST,
    CANCEL_MID_RUN,
    AMEND_MID_RUN_RESTART,
    AMEND_TOO_LATE,
    CHATTER_REQUIRE_MENTION,
    RETRY_THEN_SUCCESS,
    RETRIES_EXHAUSTED_APOLOGY,
    DEPENDENCY_WAITS,
    DEEP_STATUS_MESSAGE,
    PERMANENT_POST_FAILURE_MOVES_ON,
    FIVE_OVERLAP_ONE_WAITS,
)


async def played(scenario: Scenario) -> ScenarioRun:
    """Play one scenario and hold it to its golden and to every invariant.

    Args:
        scenario: The scenario to play.

    Returns:
        The finished run, for the scenario's own assertions.
    """
    run = await run_scenario(scenario)

    assert run.failure is None, f"the actor stopped during {scenario.name}: {run.failure!r}"

    assert run.drain_rounds < runner.MAX_DRAIN_ROUNDS, (
        f"{scenario.name} never went quiet within {runner.MAX_DRAIN_ROUNDS} rounds"
    )

    check_golden(run)

    return run


def request_from(run: ScenarioRun, label: str) -> RequestId:
    """Return the request one labelled message asked for.

    Args:
        run: The finished run.
        label: The label the scenario gave that message.

    Returns:
        The request created from it.
    """
    origin_id = run.labels[label]

    for one_request_id in run.state.request_order:
        if run.state.requests[one_request_id].origin_message_id == origin_id:
            return one_request_id

    raise AssertionError(f"no request came from the message labelled {label!r}")


def intentions_for(run: ScenarioRun, request_id: RequestId, part: str) -> list[PostIntended]:
    """Return every post of one part this run decided for one request.

    Args:
        run: The finished run.
        request_id: The request to look at.
        part: Which post of that request to collect.

    Returns:
        The intentions, in log order.
    """
    collected: list[PostIntended] = []

    for one_event in run.events:
        if not isinstance(one_event, PostIntended):
            continue

        if one_event.request_id != request_id:
            continue

        if one_event.part != part:
            continue

        collected.append(one_event)

    return collected


def events_of_type[EventType: Event](run: ScenarioRun, wanted: type[EventType]) -> list[EventType]:
    """Return every event of one type in this run's log.

    Args:
        run: The finished run.
        wanted: The event class to collect.

    Returns:
        The events, in log order.
    """
    collected: list[EventType] = []

    for one_event in run.events:
        if isinstance(one_event, wanted):
            collected.append(one_event)

    return collected


def answer_text_of(intention: PostIntended) -> str:
    """Return the text of one answer post.

    Args:
        intention: The intention to read.

    Returns:
        The post's text.

    Raises:
        AssertionError: If the intention is a reaction rather than a post.
    """
    payload = intention.payload

    assert isinstance(payload, OutgoingPost), "an answer must be a post, not a reaction"

    return payload.text


def post_index_of(run: ScenarioRun, platform_message_id: MessageId) -> int:
    """Return where one posted message sits in the transcript.

    Args:
        run: The finished run.
        platform_message_id: The message to find.

    Returns:
        Its index among the run's transcript entries.
    """
    for one_index in range(len(run.entries)):
        if run.entries[one_index].message_id == platform_message_id:
            return one_index

    raise AssertionError(f"{platform_message_id} is not in the transcript")


def confirmed_answer_id(run: ScenarioRun, request_id: RequestId, revision: int) -> MessageId:
    """Return the platform id of a confirmed answer.

    Args:
        run: The finished run.
        request_id: The request answered.
        revision: The revision answered.

    Returns:
        The platform message id of that answer.
    """
    key = post_key_for(request_id, revision, "full")

    confirmed_id = run.state.confirmed_posts.get(key)

    assert confirmed_id is not None, f"the answer {key} was never confirmed"

    return confirmed_id


async def test_overlap_quick_first() -> None:
    """The quick answer overtakes the deep one, and each quotes the question it answers."""
    run = await played(OVERLAP_QUICK_FIRST)

    deep_id = request_from(run, "deep")

    quick_id = request_from(run, "quick")

    quick_answer = intentions_for(run, quick_id, "full")[0]

    deep_answer = intentions_for(run, deep_id, "full")[0]

    assert quick_answer.at < deep_answer.at, "the quick answer must come out first"

    quick_message_id = confirmed_answer_id(run, quick_id, 1)

    deep_message_id = confirmed_answer_id(run, deep_id, 1)

    assert post_index_of(run, quick_message_id) < post_index_of(run, deep_message_id)

    quick_payload = quick_answer.payload

    deep_payload = deep_answer.payload

    assert isinstance(quick_payload, OutgoingPost)

    assert isinstance(deep_payload, OutgoingPost)

    assert quick_payload.reply_to == run.labels["quick"]

    assert deep_payload.reply_to == run.labels["deep"]

    assert NVDA_PRICE in answer_text_of(quick_answer)

    assert DEEP_AMD in answer_text_of(deep_answer)


async def test_cancel_mid_run() -> None:
    """A cancelled request has nothing said about it, and its worker is cancelled mid-run."""
    run = await played(CANCEL_MID_RUN)

    request_id = request_from(run, "q1")

    assert run.state.requests[request_id].state == RequestState.CANCELLED

    for one_part in ANSWERING_PARTS:
        assert intentions_for(run, request_id, one_part) == [], (
            f"a {one_part} post was decided for a cancelled request"
        )

    cancellations = events_of_type(run, RequestCancelled)

    assert len(cancellations) == 1

    assert run.workers.cancelled == [run.workers.started[0].worker_id]

    assert run.slots_held_at_the_end == 0


async def test_amend_mid_run_restart() -> None:
    """An amendment mid-run posts exactly one answer, at revision 2, marked as updated."""
    run = await played(AMEND_MID_RUN_RESTART)

    request_id = request_from(run, "q1")

    answers = intentions_for(run, request_id, "full")

    assert len(answers) == 1, "exactly one answer must reach the chat"

    only_answer = answers[0]

    assert only_answer.revision == 2

    text = answer_text_of(only_answer)

    assert text.startswith(f"(updated: {FIVE_YEARS})")

    assert FIVE_YEARS in text

    started = run.workers.started

    assert len(started) == 2, "the amendment restarts the worker"

    assert started[0].revision == 1

    assert started[1].revision == 2

    assert run.workers.cancelled == [started[0].worker_id]

    assert run.state.requests[request_id].state == RequestState.POSTED


async def test_amend_too_late() -> None:
    """An amendment after the answer is rejected and becomes a follow-up question."""
    run = await played(AMEND_TOO_LATE)

    original_id = request_from(run, "q1")

    rejections = events_of_type(run, AmendRejected)

    assert len(rejections) == 1

    rejection = rejections[0]

    assert rejection.request_id == original_id

    assert rejection.reason == "already_posted"

    follow_up_id = rejection.follow_up_request_id

    follow_up = run.state.requests[follow_up_id]

    assert follow_up.replaces == original_id

    assert follow_up.state == RequestState.POSTED

    original = run.state.requests[original_id]

    assert original.state == RequestState.POSTED

    assert original.revision == 1

    assert len(intentions_for(run, original_id, "full")) == 1

    assert len(intentions_for(run, follow_up_id, "full")) == 1


async def test_chatter_require_mention() -> None:
    """With the mention gate on, small talk is ignored and a mentioned question is answered."""
    run = await played(CHATTER_REQUIRE_MENTION)

    ignored = events_of_type(run, ChatterIgnored)

    assert len(ignored) == 2

    assert len(run.state.requests) == 1

    request_id = request_from(run, "q1")

    assert run.state.requests[request_id].state == RequestState.POSTED

    decisions = run.intake.decisions

    assert len(decisions) == 1, "only the mentioned question reaches the classifier"

    assert decisions[0].kind == "new"

    assert decisions[0].cost_class == "quick"


async def test_retry_then_success() -> None:
    """A retryable failure spends one attempt and the next attempt answers."""
    run = await played(RETRY_THEN_SUCCESS)

    request_id = request_from(run, "q1")

    failures = events_of_type(run, WorkerFailed)

    assert len(failures) == 1

    assert failures[0].attempt == 1

    assert failures[0].reason == "rate_limited"

    assert failures[0].will_retry is True

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 2

    assert starts[1].attempt == 2

    answers = intentions_for(run, request_id, "full")

    assert len(answers) == 1

    assert run.state.requests[request_id].state == RequestState.POSTED

    assert run.slots_held_at_the_end == 0


async def test_retries_exhausted_apology() -> None:
    """Three failures end the request and the chat is told so, quoting the question."""
    run = await played(RETRIES_EXHAUSTED_APOLOGY)

    request_id = request_from(run, "q1")

    failures = events_of_type(run, WorkerFailed)

    assert len(failures) == 3

    assert failures[2].will_retry is False

    assert run.state.requests[request_id].state == RequestState.FAILED

    apologies = intentions_for(run, request_id, "apology")

    assert len(apologies) == 1

    apology = apologies[0]

    assert answer_text_of(apology) == (
        APOLOGY_WITH_REASON.format(reason=APOLOGY_REASON_WORDS["timeout"])
    )

    payload = apology.payload

    assert isinstance(payload, OutgoingPost)

    assert payload.reply_to == run.labels["q1"]

    assert intentions_for(run, request_id, "full") == []

    assert run.slots_held_at_the_end == 0


async def test_dependency_waits() -> None:
    """A follow-on question waits for the question it depends on to be answered."""
    run = await played(DEPENDENCY_WAITS)

    first_id = request_from(run, "q1")

    second_id = request_from(run, "q2")

    second = run.state.requests[second_id]

    assert second.depends_on == frozenset([first_id])

    unblockings = events_of_type(run, RequestUnblocked)

    assert len(unblockings) == 1

    assert unblockings[0].request_id == second_id

    first_answer = intentions_for(run, first_id, "full")[0]

    second_answer = intentions_for(run, second_id, "full")[0]

    assert first_answer.at < second_answer.at

    second_start = events_of_type(run, WorkerStarted)[1]

    assert second_start.request_id == second_id

    assert second_start.at >= first_answer.at, "the waiting request starts only once unblocked"


async def test_deep_status_message() -> None:
    """A deep question gets a status line while it runs, then its answer."""
    run = await played(DEEP_STATUS_MESSAGE)

    request_id = request_from(run, "q1")

    statuses = intentions_for(run, request_id, "status")

    assert len(statuses) == 1

    status = statuses[0]

    assert answer_text_of(status) == f"On it: {DEEP_QQQ}"

    answers = intentions_for(run, request_id, "full")

    assert len(answers) == 1

    assert status.at < answers[0].at

    origin_message = run.state.messages[run.labels["q1"]]

    waited_for = status.at - origin_message.received_at

    waited_seconds = waited_for.total_seconds()

    assert waited_seconds == pytest.approx(3.0), (
        "the status line waits the configured three seconds"
    )


async def test_permanent_post_failure_moves_on() -> None:
    """A post the platform refuses for good is given up on, and the next answer still goes out."""
    run = await played(PERMANENT_POST_FAILURE_MOVES_ON)

    first_id = request_from(run, "q1")

    second_id = request_from(run, "q2")

    refusals = events_of_type(run, PostFailed)

    assert len(refusals) == 1

    refused_key = refusals[0].post_key

    assert refused_key == post_key_for(first_id, 1, "full")

    assert refused_key in run.state.failed_posts

    assert refused_key not in run.state.pending_posts

    assert run.state.requests[first_id].state == RequestState.POSTED, (
        "a request reaches POSTED when its answer is written down, which the refusal came after"
    )

    assert post_key_for(first_id, 1, "full") not in run.state.confirmed_posts

    assert run.state.requests[second_id].state == RequestState.POSTED

    second_answer_key = post_key_for(second_id, 1, "full")

    assert second_answer_key in run.state.confirmed_posts


def test_every_scenario_has_a_golden_on_disk() -> None:
    """Every scenario the suite names must have a golden file checked in beside it."""
    missing: list[str] = []

    for one_scenario in EVERY_SCENARIO:
        path = golden_path(one_scenario.name)

        if not path.exists():
            missing.append(one_scenario.name)

    assert missing == [], f"these scenarios have no golden file: {missing}"


def test_every_golden_on_disk_belongs_to_a_scenario() -> None:
    """A golden left behind by a renamed scenario is a file nobody reads, so it fails here.

    One directory holds every suite's goldens — this one, part 4.4's multi-chat one, 5.2's
    model-intake one, 6.2's worker one, 6.3's steering one, 6.5's budget one and 9.1's crash one —
    so all of them are asked what they are named before a file is called an orphan.

    The crash golden is named rather than generated from a scenario list, because it is not a
    ``Scenario``: a scenario plays one chat through one registry, and a crash needs two.
    """
    named: list[str] = []

    for one_scenario in EVERY_SCENARIO:
        named.append(one_scenario.name)

    for one_multi_scenario in EVERY_MULTI_SCENARIO:
        named.append(one_multi_scenario.name)

    for one_model_scenario in EVERY_MODEL_SCENARIO:
        named.append(one_model_scenario.name)

    for one_worker_scenario in EVERY_WORKER_SCENARIO:
        named.append(one_worker_scenario.name)

    for one_steering_scenario in EVERY_STEERING_SCENARIO:
        named.append(one_steering_scenario.name)

    for one_budget_scenario in EVERY_BUDGET_SCENARIO:
        named.append(one_budget_scenario.name)

    for one_hedge_scenario in EVERY_HEDGE_SCENARIO:
        named.append(one_hedge_scenario.name)

    named.append(CRASH_GOLDEN_NAME)

    directory = golden_path("probe").parent

    orphans: list[str] = []

    found_paths = directory.glob("*.txt")

    golden_paths = sorted(found_paths)

    for one_path in golden_paths:
        if one_path.stem not in named:
            orphans.append(one_path.name)

    assert orphans == [], f"these golden files belong to no scenario: {orphans}"


def test_the_update_flag_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``UPDATE_GOLDEN`` turns the comparison into a rewrite, and nothing else does."""
    monkeypatch.delenv(runner.UPDATE_ENVIRONMENT_VARIABLE, raising=False)

    assert goldens_are_being_rewritten() is False

    monkeypatch.setenv(runner.UPDATE_ENVIRONMENT_VARIABLE, "")

    assert goldens_are_being_rewritten() is False

    monkeypatch.setenv(runner.UPDATE_ENVIRONMENT_VARIABLE, "0")

    assert goldens_are_being_rewritten() is False

    monkeypatch.setenv(runner.UPDATE_ENVIRONMENT_VARIABLE, "1")

    assert goldens_are_being_rewritten() is True


async def test_the_golden_mechanism_writes_compares_and_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A rewrite writes the file, a comparison passes against it, and a change fails."""
    probe = Scenario(
        name="golden_mechanism_probe",
        steps=(At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),),
    )

    written_path = tmp_path / "golden_mechanism_probe.txt"

    def fake_golden_path(name: str) -> pathlib.Path:
        path = tmp_path / f"{name}.txt"

        return path

    monkeypatch.setattr(runner, "golden_path", fake_golden_path)

    monkeypatch.setenv(runner.UPDATE_ENVIRONMENT_VARIABLE, "1")

    run = await run_scenario(probe)

    check_golden(run)

    assert written_path.read_text(encoding="utf-8") == run.rendered

    monkeypatch.setenv(runner.UPDATE_ENVIRONMENT_VARIABLE, "0")

    check_golden(run)

    written_path.write_text("something else\n", encoding="utf-8")

    with pytest.raises(AssertionError, match="no longer renders"):
        check_golden(run)

    written_path.unlink()

    with pytest.raises(AssertionError, match="no golden for scenario"):
        check_golden(run)


def fabricated_answer(request_id: RequestId, reply_to: MessageId, key: str) -> PostIntended:
    """Return an answer post that no release policy decided, for a tampering test.

    Args:
        request_id: The request the post claims to answer.
        reply_to: The message it claims to quote.
        key: The post key to send it under.

    Returns:
        The event, which is deliberately not one the outbox would have produced.
    """
    payload = make_outgoing_post(
        post_key=key, chat_id=SCENARIO_CHAT, text="a post nobody decided on", reply_to=reply_to
    )

    event = make_post_intended(
        event_id="evt_tamper_0001",
        chat_id=SCENARIO_CHAT,
        at=SCENARIO_START,
        causation_id=None,
        post_key=key,
        request_id=request_id,
        revision=1,
        part="full",
        payload=payload,
        chunk_index=0,
        chunk_count=1,
    )

    return event


async def test_invariant_1_catches_a_post_key_decided_twice() -> None:
    """The duplicate-post check fails when a key really is decided twice."""
    run = await run_scenario(RETRY_THEN_SUCCESS)

    intentions = events_of_type(run, PostIntended)

    tampered = (*run.events, intentions[-1])

    with pytest.raises(AssertionError, match="invariant 1"):
        check_no_key_twice(tampered)


async def test_invariant_3_catches_an_answer_after_a_cancel() -> None:
    """The cancellation check fails when a cancelled request is answered anyway."""
    run = await run_scenario(CANCEL_MID_RUN)

    request_id = request_from(run, "q1")

    origin_id = run.labels["q1"]

    tampered = (
        *run.events,
        fabricated_answer(request_id, origin_id, post_key_for(request_id, 1, "full")),
    )

    with pytest.raises(AssertionError, match="invariant 3"):
        check_nothing_follows_a_cancel(tampered)


async def test_invariant_6_catches_a_message_intake_never_decided() -> None:
    """The outcome check fails when a message was never classified."""
    run = await run_scenario(RETRY_THEN_SUCCESS)

    forgetful = evolve(run.state, settled_messages=frozenset())

    with pytest.raises(AssertionError, match="invariant 6"):
        check_every_question_ended(forgetful)


async def test_invariant_7_catches_a_log_that_does_not_rebuild_the_state() -> None:
    """The rebuild check fails when the log and the state disagree by one event."""
    run = await run_scenario(RETRY_THEN_SUCCESS)

    shortened = run.events[:-1]

    with pytest.raises(AssertionError, match="invariant 7"):
        check_the_fold_reproduces_the_state(SCENARIO_CHAT, shortened, run.state)


async def test_invariant_9_catches_a_post_about_a_chatter_message() -> None:
    """The chatter check fails when the bot posts about a message it decided to ignore."""
    run = await run_scenario(CHATTER_REQUIRE_MENTION)

    ignored = events_of_type(run, ChatterIgnored)

    request_id = request_from(run, "q1")

    tampered = (
        *run.events,
        fabricated_answer(request_id, ignored[0].message_id, "req_tamper_0001:1:full"),
    )

    with pytest.raises(AssertionError, match="invariant 9"):
        check_chatter_is_silent(run.state, tampered)


def log_up_to(events: tuple[Event, ...], marker: Event) -> tuple[Event, ...]:
    """Return the log up to and including one event.

    Args:
        events: The whole log.
        marker: The event to stop after.

    Returns:
        The prefix, which folds cleanly because it is a prefix.
    """
    kept: list[Event] = []

    for one_event in events:
        kept.append(one_event)

        if one_event is marker:
            break

    return tuple(kept)


def fabricated_ack(request_id: RequestId, origin_message_id: MessageId) -> PostIntended:
    """Return a second ack for one request, under a key no run would build.

    Args:
        request_id: The request it claims to ack.
        origin_message_id: The message it sits on.

    Returns:
        The event, which is deliberately not one the outbox would have produced.
    """
    payload = make_reaction(
        post_key="req_tamper_0002:1:ack",
        chat_id=SCENARIO_CHAT,
        message_id=origin_message_id,
        emoji="\N{EYES}",
    )

    event = make_post_intended(
        event_id="evt_tamper_0004",
        chat_id=SCENARIO_CHAT,
        at=SCENARIO_START,
        causation_id=None,
        post_key="req_tamper_0002:1:ack",
        request_id=request_id,
        revision=1,
        part="ack",
        payload=payload,
        chunk_index=0,
        chunk_count=1,
    )

    return event


def log_without(events: tuple[Event, ...], unwanted: Event) -> tuple[Event, ...]:
    """Return one log with a single event taken out of it.

    Args:
        events: The whole log.
        unwanted: The event to drop.

    Returns:
        The log without it, in the same order.
    """
    kept: list[Event] = []

    for one_event in events:
        if one_event is unwanted:
            continue

        kept.append(one_event)

    return tuple(kept)


async def test_invariant_2_catches_an_answer_at_a_revision_the_request_had_left() -> None:
    """The fencing check fails when an answer claims a revision the request has moved off."""
    run = await run_scenario(AMEND_MID_RUN_RESTART)

    request_id = request_from(run, "q1")

    amendments = events_of_type(run, RequestAmended)

    prefix = log_up_to(run.events, amendments[0])

    stale = fabricated_answer(request_id, run.labels["q1"], post_key_for(request_id, 1, "full"))

    tampered = (*prefix, stale)

    with pytest.raises(AssertionError, match="invariant 2"):
        check_answer_revisions(SCENARIO_CHAT, tampered)


async def test_invariant_4_catches_an_answer_that_overtook_its_dependency() -> None:
    """The dependency check fails when an answer is decided before what it waits for finishes."""
    run = await run_scenario(DEPENDENCY_WAITS)

    second_id = request_from(run, "q2")

    second_answer = intentions_for(run, second_id, "full")[0]

    first_id = request_from(run, "q1")

    first_answer = intentions_for(run, first_id, "full")[0]

    moved_early: list[Event] = []

    for one_event in run.events:
        if one_event is second_answer:
            continue

        if one_event is first_answer:
            moved_early.append(second_answer)

        moved_early.append(one_event)

    with pytest.raises(AssertionError, match="invariant 4"):
        check_dependencies_came_first(SCENARIO_CHAT, tuple(moved_early))


async def test_invariant_5_catches_two_acks_out_of_arrival_order() -> None:
    """The ack-order check fails when a later question is acked before an earlier one."""
    run = await run_scenario(FIVE_OVERLAP_ONE_WAITS)

    acks: list[PostIntended] = []

    for one_event in run.events:
        if isinstance(one_event, PostIntended) and one_event.part == "ack":
            acks.append(one_event)

    assert len(acks) == 5

    prefix = log_up_to(run.events, acks[4])

    first_request_id = request_from(run, "q1")

    late_ack = fabricated_ack(first_request_id, run.labels["q1"])

    tampered = (*prefix, late_ack)

    with pytest.raises(AssertionError, match="invariant 5"):
        check_acks_are_in_seq_order(SCENARIO_CHAT, tampered)


async def test_invariant_8_catches_a_chat_running_more_workers_than_the_cap() -> None:
    """The cap check fails when a log folds past the per-chat limit."""
    run = await run_scenario(FIVE_OVERLAP_ONE_WAITS)

    check_the_running_cap(SCENARIO_CHAT, run.events)

    with pytest.raises(AssertionError, match="invariant 8"):
        check_the_running_cap(SCENARIO_CHAT, run.events, 3)


async def test_the_refused_and_confirmed_check_catches_a_key_that_ended_both_ways() -> None:
    """A post key may end refused or confirmed, and the check fails when one ends as both."""
    run = await run_scenario(PERMANENT_POST_FAILURE_MOVES_ON)

    refusals = events_of_type(run, PostFailed)

    confirmed = make_post_confirmed(
        event_id="evt_tamper_0003",
        chat_id=SCENARIO_CHAT,
        at=SCENARIO_START,
        causation_id=None,
        post_key=refusals[0].post_key,
        platform_message_id="msg_999998",
    )

    tampered = (*run.events, confirmed)

    with pytest.raises(AssertionError, match="both confirmed and given up on"):
        check_no_post_was_refused_and_confirmed(tampered)


async def test_five_overlap_one_waits() -> None:
    """Four workers is the chat's limit, so a fifth question waits for one of them to finish."""
    run = await played(FIVE_OVERLAP_ONE_WAITS)

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 5

    first_result = events_of_type(run, ResultReady)[0]

    assert starts[3].at == run.state.messages[run.labels["q1"]].received_at, (
        "the first four start at once"
    )

    assert starts[4].at >= first_result.at, "the fifth waits for a slot to come back"

    for one_label in ("q1", "q2", "q3", "q4", "q5"):
        one_request_id = request_from(run, one_label)

        assert run.state.requests[one_request_id].state == RequestState.POSTED

    assert run.slots_held_at_the_end == 0


async def test_a_reply_to_someone_elses_question_asks_a_new_one() -> None:
    """Only the asker can amend their own request, so a bystander's reply is a question of its own.

    This has no golden: it is here to pin the rule the two amend scenarios cannot, because in both
    of those the member replying is the member who asked.
    """
    intruding = Scenario(
        name="reply_by_another_member_probe",
        steps=(
            At(t_seconds=0.0, user="alice", text=LAST_YEAR, label="q1"),
            At(t_seconds=1.0, user="bob", text=FIVE_YEARS, reply_to="q1"),
        ),
    )

    run = await run_scenario(intruding)

    assert run.failure is None

    decisions = run.intake.decisions

    assert len(decisions) == 2

    assert decisions[1].kind == "new", "a reply to someone else's question is not an amendment"

    assert decisions[1].target_request_id is None

    assert len(run.state.requests) == 2

    alice_request_id = request_from(run, "q1")

    assert run.state.requests[alice_request_id].revision == 1, "alice's request was not amended"

    amendments = events_of_type(run, RequestAmended)

    assert amendments == []


async def test_a_follow_on_without_the_word_compare_still_depends_on_the_last_question() -> None:
    """The "and ..." half of the follow-on rule carries its own weight."""
    following = Scenario(
        name="and_without_compare_probe",
        steps=(
            At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
            At(t_seconds=1.0, user="alice", text="and what about AMD?", label="q2"),
        ),
    )

    run = await run_scenario(following)

    first_id = request_from(run, "q1")

    second_id = request_from(run, "q2")

    assert run.state.requests[second_id].depends_on == frozenset([first_id])


async def test_a_comparison_that_does_not_open_with_and_still_depends_on_it() -> None:
    """And so does the "compare" half."""
    comparing = Scenario(
        name="compare_without_and_probe",
        steps=(
            At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
            At(t_seconds=1.0, user="alice", text="please compare that with AMD", label="q2"),
        ),
    )

    run = await run_scenario(comparing)

    first_id = request_from(run, "q1")

    second_id = request_from(run, "q2")

    assert run.state.requests[second_id].depends_on == frozenset([first_id])


async def test_a_plain_question_depends_on_nothing() -> None:
    """A question that neither follows on nor compares stands alone, however many came before."""
    plain = Scenario(
        name="plain_question_probe",
        steps=(
            At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
            At(t_seconds=1.0, user="alice", text=AMD_PRICE, label="q2"),
        ),
    )

    run = await run_scenario(plain)

    second_id = request_from(run, "q2")

    assert run.state.requests[second_id].depends_on == frozenset()


def test_every_event_type_is_either_logged_or_deliberately_not() -> None:
    """A new event type must be a decision about the goldens, not an omission from them.

    The log section is curated, which is right: a golden that showed every event would bury the one
    line a reader came for. But a curated list with nothing holding it to the union is a list that
    silently stops covering the union, and this repo guards every other enumeration that way.
    """
    union_names = sorted(union_member_names_of_event())

    accounted: list[str] = []

    for one_name in LOGGED_EVENT_TYPES:
        accounted.append(one_name)

    for one_name in UNLOGGED_EVENT_TYPES:
        accounted.append(one_name)

    assert sorted(accounted) == union_names, (
        "an event type is in neither LOGGED_EVENT_TYPES nor UNLOGGED_EVENT_TYPES, "
        "so no golden would ever show it and nothing said that was meant"
    )

    assert len(accounted) == len(set(accounted)), "an event type is in both tuples"
