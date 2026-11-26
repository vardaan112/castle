"""The two scenarios of part 6.2: a worker cancelled inside a tool call, and one shared fetch.

Both run the real tool loop on a scripted model, so what they pin is the worker's own behaviour
rather than a fake's sentence: a cancelled run posts nothing at all, and two members asking about
one symbol cost the market a single read. The golden is the part a person reads; the assertions
below say what each golden is for, so a golden rewritten by accident still fails here.
"""

from chatagent.domain.events import (
    Event,
    PostIntended,
    RequestCancelled,
    ResultReady,
    ToolCalled,
    WorkerStarted,
)
from chatagent.domain.ids import RequestId
from chatagent.domain.requests import RequestState
from tests.scenarios import worker_loop
from tests.scenarios.runner import golden_path
from tests.scenarios.scenario import At
from tests.scenarios.worker_loop import (
    QUOTE_TOOL,
    WorkerScenario,
    WorkerScenarioRun,
    check_worker_golden,
    run_worker_scenario,
)

DEEP_TWO_TICKERS = "deep dive on NVDA and AMD margins"

ALICE_PRICE = "what's the price of NVDA?"

BOB_PRICE = "NVDA price please?"

SLOW_FETCH_SECONDS = 4.0

CANCEL_MID_TOOL_CALL = WorkerScenario(
    name="cancel_mid_tool_call",
    steps=(
        At(t_seconds=0.0, user="alice", text=DEEP_TWO_TICKERS, label="q1"),
        At(t_seconds=1.0, user="alice", text="cancel"),
    ),
    fetch_latency_seconds=SLOW_FETCH_SECONDS,
)

SHARED_TICKER_FETCHED_ONCE = WorkerScenario(
    name="shared_ticker_fetched_once",
    steps=(
        At(t_seconds=0.0, user="alice", text=ALICE_PRICE, label="q1"),
        At(t_seconds=0.0, user="bob", text=BOB_PRICE, label="q2"),
    ),
    fetch_latency_seconds=SLOW_FETCH_SECONDS,
)

EVERY_SCENARIO = (CANCEL_MID_TOOL_CALL, SHARED_TICKER_FETCHED_ONCE)


async def played(scenario: WorkerScenario) -> WorkerScenarioRun:
    """Play one scenario and hold it to its golden and to every invariant.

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


def request_from(run: WorkerScenarioRun, label: str) -> RequestId:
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


async def test_cancel_mid_tool_call() -> None:
    """A worker cancelled with two quotes in flight reports nothing and answers nothing.

    It does post a quick take, and that is not a leak. The question is deep, so a take goes out at
    once; the cancel arrives a second later. A take already in the chat cannot be recalled, and it
    is not an answer. What would be wrong is a take posted *after* the cancel, so that is what is
    asserted: the policy's terminal-request guard is what prevents it.
    """
    run = await played(CANCEL_MID_TOOL_CALL)

    request_id = request_from(run, "q1")

    assert run.state.requests[request_id].state is RequestState.CANCELLED

    assert len(events_of_type(run, WorkerStarted)) == 1

    assert events_of_type(run, RequestCancelled) != []

    assert events_of_type(run, ResultReady) == [], "a cancelled worker reported an answer"

    assert events_of_type(run, ToolCalled) == [], "a cancelled worker logged its tool calls"

    answers: list[PostIntended] = []

    takes: list[PostIntended] = []

    for one_intention in events_of_type(run, PostIntended):
        if one_intention.part == "fast":
            takes.append(one_intention)

            continue

        if one_intention.part not in ("ack", "cancel_ack"):
            answers.append(one_intention)

    assert answers == [], "a cancelled request still had an answer posted about it"

    cancelled_at = events_of_type(run, RequestCancelled)[0].at

    for one_take in takes:
        assert one_take.at < cancelled_at, (
            "a quick take was posted after the request was cancelled, which the policy's "
            "terminal-request guard is supposed to prevent"
        )

    assert run.market.most_in_flight == 2, "the two quotes of one turn did not overlap"

    assert run.market.total_reads() == 2

    assert run.cache.in_flight_count() == 0, "a fetch was still running when the chat closed"

    assert run.cache.entry_count() == 2, (
        "the two fetches the cancelled worker started did not finish, so one was orphaned"
    )


async def test_shared_ticker_fetched_once() -> None:
    """Two members asking about NVDA cost one market read, and the second call is a hit."""
    run = await played(SHARED_TICKER_FETCHED_ONCE)

    first_id = request_from(run, "q1")

    second_id = request_from(run, "q2")

    assert run.state.requests[first_id].state is RequestState.POSTED

    assert run.state.requests[second_id].state is RequestState.POSTED

    calls = events_of_type(run, ToolCalled)

    assert len(calls) == 2, "each worker should have called one tool"

    for one_call in calls:
        assert one_call.tool == QUOTE_TOOL

    hits: list[bool] = []

    for one_call in calls:
        hits.append(one_call.cache_hit)

    assert hits.count(False) == 1, "more than one worker paid for a fetch"

    assert hits.count(True) == 1, "the second worker did not join the first one's fetch"

    assert run.market.quote_reads == 1, "NVDA was read from the market twice"

    assert run.market.most_in_flight == 1

    assert calls[0].args_hash == calls[1].args_hash, "the two calls did not share a cache key"


async def test_both_workers_were_running_when_the_fetch_was_served() -> None:
    """The second worker joined a fetch in flight: both runs started before the read finished."""
    run = await played(SHARED_TICKER_FETCHED_ONCE)

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 2

    results = events_of_type(run, ResultReady)

    assert len(results) == 2

    latest_start = starts[0].at

    if starts[1].at > latest_start:
        latest_start = starts[1].at

    earliest_result = results[0].at

    if results[1].at < earliest_result:
        earliest_result = results[1].at

    assert latest_start < earliest_result, (
        "one worker finished before the other started, so nothing was shared"
    )

    assert results[0].at == results[1].at, "the two answers did not come from one fetch"


async def test_the_answer_quotes_the_tool_and_the_as_of_day() -> None:
    """The prompt requires the as_of date in the answer, and the scripted model obeys it."""
    run = await played(SHARED_TICKER_FETCHED_ONCE)

    results = events_of_type(run, ResultReady)

    for one_result in results:
        assert QUOTE_TOOL in one_result.answer

        assert "as of 2026-01-01" in one_result.answer


async def test_the_model_was_asked_as_the_worker_builds_it() -> None:
    """Every call is a worker call, on the configured model, with the tools offered and free."""
    run = await played(SHARED_TICKER_FETCHED_ONCE)

    assert len(run.model.calls) == 4, "two workers of two turns each"

    for one_call in run.model.calls:
        assert one_call.purpose == "worker"

        assert one_call.tool_choice == "auto"

        assert one_call.system.startswith("# Castle research worker")

        assert len(one_call.tools) == 8


def test_every_scenario_has_a_golden_on_disk() -> None:
    """Every scenario this suite names must have a golden file checked in beside it."""
    missing: list[str] = []

    for one_scenario in EVERY_SCENARIO:
        path = golden_path(one_scenario.name)

        if not path.exists():
            missing.append(one_scenario.name)

    assert missing == [], f"these scenarios have no golden file: {missing}"
