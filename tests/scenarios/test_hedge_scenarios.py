"""Part 7.2's hedge, played end to end and recorded in a golden.

A quick question whose run drags on gets a second worker at the threshold. Whichever reports first
answers the chat and the other is cancelled, so the member waits for the faster of two rather than
for the one that happened to be started.

The simulation never reaches this: its quick runs take two seconds against a ten-second threshold,
so nothing there is ever slow enough. The known-limits note carries that, and this file covers it.
"""

from chatagent.domain.events import Event, ResultDiscarded, ResultReady, WorkerStarted
from tests.scenarios import worker_loop
from tests.scenarios.scenario import At
from tests.scenarios.worker_loop import (
    SCENARIO_START,
    WorkerScenario,
    WorkerScenarioRun,
    check_worker_golden,
    run_worker_scenario,
)

NVDA_PRICE = "what's the price of NVDA?"

HEDGE_THRESHOLD_UNDER_TEST = 10.0
"""The threshold these two scenarios are about, pinned rather than taken from production.

They read `DEFAULT_HEDGE_AFTER_S` until part C3 recalibrated it, and both goldens changed for a
reason that was nothing to do with hedging behaviour. A scenario about a threshold has to state
the threshold, or every recalibration rewrites it.
"""

SLOW_FETCH_SECONDS = 16.0
"""Past the threshold above, so the run is still going when the hedge falls due."""

HEDGE_SLOW_WORKER = WorkerScenario(
    name="hedge_slow_worker",
    steps=(At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),),
    fetch_latency_seconds=SLOW_FETCH_SECONDS,
    hedge_after_s=HEDGE_THRESHOLD_UNDER_TEST,
)


def events_of_type[EventType: Event](
    run: WorkerScenarioRun, wanted: type[EventType]
) -> list[EventType]:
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


DEEP_QQQ = "deep dive on QQQ holdings"

FAST_THEN_FULL = WorkerScenario(
    name="fast_then_full",
    steps=(At(t_seconds=0.0, user="alice", text=DEEP_QQQ, label="q1"),),
    fetch_latency_seconds=SLOW_FETCH_SECONDS,
    hedge_after_s=HEDGE_THRESHOLD_UNDER_TEST,
)
"""A deep question, which gets a quick take while the real answer is still running.

The spec names this scenario beside `hedge_slow_worker`, and it is its own file rather than a note
that `deep_status_message` already shows the behaviour. It does show it -- but a scenario the spec
names by name should exist by that name, so a reader looking for it finds it.
"""


EVERY_SCENARIO = (HEDGE_SLOW_WORKER, FAST_THEN_FULL)


async def played(scenario: WorkerScenario) -> WorkerScenarioRun:
    """Play one scenario and hold it to its golden.

    Args:
        scenario: The scenario to play.

    Returns:
        The finished run, for the scenario's own assertions.
    """
    run = await run_worker_scenario(scenario)

    assert run.failure is None, f"the actor stopped during {scenario.name}: {run.failure!r}"

    assert run.drain_rounds < worker_loop.MAX_DRAIN_ROUNDS, (
        f"{scenario.name} never went quiet within {worker_loop.MAX_DRAIN_ROUNDS} rounds"
    )

    check_worker_golden(run)

    return run


async def test_a_slow_quick_run_is_hedged() -> None:
    """The threshold passes while the run is still fetching, so a second worker is offered."""
    run = await played(HEDGE_SLOW_WORKER)

    starts = events_of_type(run, WorkerStarted)

    first_starts: list[WorkerStarted] = []

    hedged_starts: list[WorkerStarted] = []

    for one_start in starts:
        if one_start.hedge:
            hedged_starts.append(one_start)
        else:
            first_starts.append(one_start)

    assert len(first_starts) == 1

    assert len(hedged_starts) == 1, "the slow run was never hedged"

    assert hedged_starts[0].request_id == first_starts[0].request_id

    assert hedged_starts[0].worker_id != first_starts[0].worker_id


async def test_the_chat_is_answered_once_even_though_two_workers_ran() -> None:
    """The member sees one answer: the loser reports, and its work is thrown away unposted.

    Both workers do report. That is the point of a hedge rather than a restart -- the slow one is
    not killed on sight, it is raced -- so the count that matters is of answers in the chat, not of
    results in the log.
    """
    run = await played(HEDGE_SLOW_WORKER)

    results = events_of_type(run, ResultReady)

    assert len(results) == 2, "only one worker reported, so nothing was raced"

    discarded = events_of_type(run, ResultDiscarded)

    assert len(discarded) == 1

    assert discarded[0].reason == "hedge_loser"

    full_answers: list[str] = []

    for one_entry in run.gateway.transcript():
        post_key = one_entry.post_key

        if post_key is None:
            continue

        if post_key.endswith(":full"):
            full_answers.append(one_entry.text)

    assert len(full_answers) == 1, "the chat was answered twice"


async def test_a_deep_question_gets_a_take_before_its_answer() -> None:
    """The take arrives while the work is still going, which is the whole point of one."""
    run = await played(FAST_THEN_FULL)

    fast_at: list[float] = []

    full_at: list[float] = []

    for one_entry in run.gateway.transcript():
        post_key = one_entry.post_key

        if post_key is None:
            continue

        seconds = (one_entry.at - SCENARIO_START).total_seconds()

        if post_key.endswith(":fast"):
            fast_at.append(seconds)

        if post_key.endswith(":full"):
            full_at.append(seconds)

    assert len(fast_at) == 1, "no quick take was posted"

    assert len(full_at) == 1

    assert fast_at[0] < full_at[0], "the take arrived no earlier than the answer it covers for"


async def test_the_take_and_the_answer_quote_the_same_question() -> None:
    """The spec's own words: fast and full share the question quote.

    A member reading the chat should see both posts hanging off the message they asked, so the
    take and the answer that supersedes it are plainly about one question.
    """
    run = await played(FAST_THEN_FULL)

    quoted: list[str] = []

    for one_entry in run.gateway.transcript():
        post_key = one_entry.post_key

        if post_key is None:
            continue

        if post_key.endswith(":fast") or post_key.endswith(":full"):
            reply_to = one_entry.reply_to

            assert reply_to is not None, f"{post_key} replied to nothing"

            quoted.append(reply_to)

    assert len(quoted) == 2

    assert quoted[0] == quoted[1], "the take and the answer quote different messages"


async def test_the_hedge_loser_never_posts() -> None:
    """Part 7.2's invariant, asserted on the race rather than on the discard event alone.

    `test_the_chat_is_answered_once_even_though_two_workers_ran` counts the answers. This checks
    the other half: that the worker whose result was discarded put nothing in the chat under any
    key, not just no `:full` post.
    """
    run = await played(HEDGE_SLOW_WORKER)

    discarded = events_of_type(run, ResultDiscarded)

    assert len(discarded) == 1

    loser_worker_id = discarded[0].worker_id

    assert loser_worker_id is not None

    for one_entry in run.gateway.transcript():
        text = one_entry.text

        assert loser_worker_id not in text, "the hedge loser's worker id reached the chat"

    posts = 0

    for one_entry in run.gateway.transcript():
        if one_entry.post_key is not None:
            posts = posts + 1

    assert posts == 2, (
        "a hedged quick request should post an ack and one answer: no status, because a status is "
        "for a deep run, and no second answer, because the loser's result was thrown away"
    )
