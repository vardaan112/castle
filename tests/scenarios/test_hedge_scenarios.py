"""Part 7.2's hedge, played end to end and recorded in a golden.

A quick question whose run drags on gets a second worker at the threshold. Whichever reports first
answers the chat and the other is cancelled, so the member waits for the faster of two rather than
for the one that happened to be started.

The simulation never reaches this: its quick runs take two seconds against a ten-second threshold,
so nothing there is ever slow enough. `KNOWN_LIMITS.md` carries that, and this file is the cover.
"""

from chatagent.domain.events import Event, ResultDiscarded, ResultReady, WorkerStarted
from tests.scenarios import worker_loop
from tests.scenarios.scenario import At
from tests.scenarios.worker_loop import (
    WorkerScenario,
    WorkerScenarioRun,
    check_worker_golden,
    run_worker_scenario,
)

NVDA_PRICE = "what's the price of NVDA?"

SLOW_FETCH_SECONDS = 16.0
"""Past the ten-second threshold, so the run is still going when the hedge falls due."""

HEDGE_SLOW_WORKER = WorkerScenario(
    name="hedge_slow_worker",
    steps=(At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),),
    fetch_latency_seconds=SLOW_FETCH_SECONDS,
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


EVERY_SCENARIO = (HEDGE_SLOW_WORKER,)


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
