"""The three steering scenarios: an amendment nudged into a run, one that restarts it, and the race.

All three run the real tool loop, because what they show happens inside it: a steer is only real if
the worker reads it at a tool boundary, and the race is only real if the worker can finish without
reaching one. The fetch and the model both take clock time, which is what puts each amendment in a
known place relative to the run.
"""

from chatagent.domain.events import (
    Event,
    PostIntended,
    RequestAmended,
    ResultDiscarded,
    ResultReady,
    WorkerStarted,
    WorkerSteered,
)
from chatagent.domain.ids import RequestId
from chatagent.domain.requests import RequestState
from tests.scenarios import worker_loop
from tests.scenarios.runner import golden_path
from tests.scenarios.scenario import At
from tests.scenarios.worker_loop import (
    WorkerScenario,
    WorkerScenarioRun,
    check_worker_golden,
    run_worker_scenario,
)

NVDA_PRICE = "what's the price of NVDA?"

NARROW_TO_NVDA_CLOSE = "make that the NVDA close price please"

SWITCH_TO_AMD = "actually make it the price of AMD"

DEEPEN_TO_NVDA_ANALYSIS = "actually give me the full analysis of NVDA"
"""Same symbol as the question it amends, and a cost class the running budget cannot pay for."""

STEERABLE_FETCH_SECONDS = 12.0
"""Long enough that an amendment six seconds in arrives with the tools still in flight."""

RACING_FETCH_SECONDS = 4.0

PATIENT_MODEL_SECONDS = 2.0

RACING_MODEL_SECONDS = 6.0
"""Long enough that an amendment twelve seconds in arrives inside the answering call."""


STEERING_NOT_HEDGING = 600.0
"""A hedge threshold these three scenarios will never reach, which is the point.

Each makes a quick question take far longer than its class allows so that an amendment can land
mid-run, which is also exactly what part 7.2's hedge is for. With the real threshold their goldens
record a hedge starting beside the steer, and the feature each is named for gets lost in the race.
`hedge_slow_worker` is the scenario whose golden shows hedging.
"""

AMEND_STEER = WorkerScenario(
    name="amend_steer",
    steps=(
        At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
        At(t_seconds=6.0, user="alice", text=NARROW_TO_NVDA_CLOSE, reply_to="ack:q1"),
    ),
    fetch_latency_seconds=STEERABLE_FETCH_SECONDS,
    model_latency_seconds=PATIENT_MODEL_SECONDS,
    hedge_after_s=STEERING_NOT_HEDGING,
)

AMEND_RESTART = WorkerScenario(
    name="amend_restart",
    steps=(
        At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
        At(t_seconds=6.0, user="alice", text=SWITCH_TO_AMD, reply_to="ack:q1"),
    ),
    fetch_latency_seconds=STEERABLE_FETCH_SECONDS,
    model_latency_seconds=PATIENT_MODEL_SECONDS,
    hedge_after_s=STEERING_NOT_HEDGING,
)

AMEND_STEER_RACE = WorkerScenario(
    name="amend_steer_race",
    steps=(
        At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
        At(t_seconds=12.0, user="alice", text=NARROW_TO_NVDA_CLOSE, reply_to="ack:q1"),
    ),
    fetch_latency_seconds=RACING_FETCH_SECONDS,
    model_latency_seconds=RACING_MODEL_SECONDS,
    hedge_after_s=STEERING_NOT_HEDGING,
)

AMEND_DEEPENS_RESTARTS = WorkerScenario(
    name="amend_deepens_restarts",
    steps=(
        At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),
        At(t_seconds=6.0, user="alice", text=DEEPEN_TO_NVDA_ANALYSIS, reply_to="ack:q1"),
    ),
    fetch_latency_seconds=STEERABLE_FETCH_SECONDS,
    model_latency_seconds=PATIENT_MODEL_SECONDS,
    hedge_after_s=STEERING_NOT_HEDGING,
)
"""Every timing here matches ``AMEND_STEER``, so only the cost class can change the outcome.

Its three siblings pin `hedge_after_s` and this one did not, which only showed when part C3
recalibrated the production threshold: a steering scenario started hedging and its golden changed
for a reason that has nothing to do with steering.
"""

EVERY_SCENARIO = (AMEND_STEER, AMEND_RESTART, AMEND_STEER_RACE, AMEND_DEEPENS_RESTARTS)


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


def answers_of(run: WorkerScenarioRun, request_id: RequestId) -> list[PostIntended]:
    """Return every full answer the chat decided to post about one request.

    Args:
        run: The finished run.
        request_id: The request to look at.

    Returns:
        The answer intentions, in log order.
    """
    collected: list[PostIntended] = []

    for one_intention in events_of_type(run, PostIntended):
        if one_intention.part != "full":
            continue

        if one_intention.request_id != request_id:
            continue

        collected.append(one_intention)

    return collected


async def test_amend_steer() -> None:
    """One run answers the amended question, and the log says it took the steer on itself."""
    run = await played(AMEND_STEER)

    request_id = request_from(run, "q1")

    amendments = events_of_type(run, RequestAmended)

    assert len(amendments) == 1

    assert amendments[0].mode == "steer"

    steers = events_of_type(run, WorkerSteered)

    assert len(steers) == 1, "the worker never acknowledged the steer"

    assert steers[0].revision == 2

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 1, "a steered request started a second worker"

    assert steers[0].worker_id == starts[0].worker_id

    results = events_of_type(run, ResultReady)

    assert len(results) == 1

    assert results[0].revision == 2, "the steered run answered the question it was started on"

    assert events_of_type(run, ResultDiscarded) == []

    answers = answers_of(run, request_id)

    assert len(answers) == 1

    assert answers[0].revision == 2

    assert run.state.requests[request_id].state is RequestState.POSTED


async def test_the_steer_was_read_after_the_tools_came_back() -> None:
    """A steer is read at a tool boundary, so the acknowledgement follows the fetch it waited on.

    The saving is that the run kept the quote it had already paid for, which the read count below
    is what pins.
    """
    run = await played(AMEND_STEER)

    amendments = events_of_type(run, RequestAmended)

    steers = events_of_type(run, WorkerSteered)

    assert amendments[0].at < steers[0].at, "the steer was taken before it was handed over"

    assert run.market.quote_reads == 1, "the steered run paid for a second read"

    assert len(run.model.calls) == 2, (
        "one turn asked for the quote and one answered after the steer"
    )

    assert len(run.runner.steers_taken) == 1, "the runner never saw the steer land"


async def test_amend_restart() -> None:
    """A symbol the run holds nothing about cannot be steered onto, so the work is thrown away."""
    run = await played(AMEND_RESTART)

    request_id = request_from(run, "q1")

    amendments = events_of_type(run, RequestAmended)

    assert len(amendments) == 1

    assert amendments[0].mode == "restart"

    assert amendments[0].new_spec.tickers == ("AMD",)

    assert events_of_type(run, WorkerSteered) == [], "a restarted request was steered as well"

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 2, "the amendment did not restart the run"

    assert starts[0].revision == 1

    assert starts[1].revision == 2

    results = events_of_type(run, ResultReady)

    assert len(results) == 1, "the cancelled run still reported"

    assert results[0].revision == 2

    assert results[0].worker_id == starts[1].worker_id

    answers = answers_of(run, request_id)

    assert len(answers) == 1

    assert answers[0].revision == 2

    assert run.state.requests[request_id].state is RequestState.POSTED


async def test_the_restarted_run_asked_about_the_new_symbol() -> None:
    """The point of restarting: the second run really does fetch what the amendment asked for."""
    run = await played(AMEND_RESTART)

    assert run.market.quote_reads == 2, "the two runs did not read two different symbols"

    results = events_of_type(run, ResultReady)

    assert "AMD" in results[0].answer

    assert "NVDA" not in results[0].answer


async def test_amend_steer_race() -> None:
    """The steer was queued and never read, so the stale answer is fenced and the work redone.

    This is the shape a double post would live in: two answers were produced for one request, the
    first at the revision the amendment had already moved off. Exactly one reaches the chat.
    """
    run = await played(AMEND_STEER_RACE)

    request_id = request_from(run, "q1")

    amendments = events_of_type(run, RequestAmended)

    assert len(amendments) == 1

    assert amendments[0].mode == "steer", "the amendment itself was not a steer"

    assert events_of_type(run, WorkerSteered) == [], (
        "the worker acknowledged a steer it had no boundary left to read"
    )

    results = events_of_type(run, ResultReady)

    assert len(results) == 2, "the race needs two answers to exist for one question"

    assert results[0].revision == 1, "the first answer was not the stale one"

    assert results[1].revision == 2

    discards = events_of_type(run, ResultDiscarded)

    assert len(discards) == 1

    assert discards[0].revision == 1

    assert discards[0].reason == "stale_revision"

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 2, "the requeued request did not run again"

    answers = answers_of(run, request_id)

    assert len(answers) == 1, "exactly one answer must reach the chat"

    assert answers[0].revision == 2

    assert run.state.requests[request_id].state is RequestState.POSTED


async def test_the_racing_steer_really_was_handed_over_before_the_run_ended() -> None:
    """The race is only a race if the steer was accepted into the queue and then missed.

    A steer the runner refused outright would exercise nothing: the whole point is a worker that
    took the amendment on and answered the old question anyway.
    """
    run = await played(AMEND_STEER_RACE)

    assert len(run.runner.steers_accepted) == 1, "the run never took the steer into its queue"

    assert run.runner.steers_taken == [], "a run reported applying the steer after all"

    assert run.market.quote_reads == 1, "the second run paid for a read the cache should have had"


def test_every_scenario_has_a_golden_on_disk() -> None:
    """Every scenario this suite names must have a golden file checked in beside it."""
    missing: list[str] = []

    for one_scenario in EVERY_SCENARIO:
        path = golden_path(one_scenario.name)

        if not path.exists():
            missing.append(one_scenario.name)

    assert missing == [], f"these scenarios have no golden file: {missing}"


async def test_amend_deepens_restarts() -> None:
    """Deepening a running question restarts it, because a steer would keep the quick budget.

    A steered run binds its budget from the cost class it started on and never re-reads it, so a
    quick run steered onto a deep question would answer with quick's turns and fail terminally. The
    restart is what makes the broadened question answerable at all.
    """
    run = await played(AMEND_DEEPENS_RESTARTS)

    request_id = request_from(run, "q1")

    amendments = events_of_type(run, RequestAmended)

    assert len(amendments) == 1

    assert amendments[0].mode == "restart"

    assert events_of_type(run, WorkerSteered) == [], "a deepened request was steered"

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 2, "the deepened amendment did not restart the run"

    assert starts[0].revision == 1

    assert starts[1].revision == 2

    results = events_of_type(run, ResultReady)

    assert len(results) == 1, "the cancelled run still reported"

    assert results[0].revision == 2

    assert results[0].worker_id == starts[1].worker_id

    answers = answers_of(run, request_id)

    assert len(answers) == 1

    assert answers[0].revision == 2

    assert run.state.requests[request_id].state is RequestState.POSTED


async def test_the_cost_class_is_the_only_reason_the_deepened_run_restarted() -> None:
    """Hold the other two restart triggers still, so this test cannot pass for the wrong reason.

    ``AMEND_RESTART`` restarts on a changed symbol and ``AMEND_MID_RUN_RESTART`` on a young run.
    This scenario shares every timing with ``AMEND_STEER``, which steers, and amends the symbol it
    already holds, so neither of those explanations is available.
    """
    run = await played(AMEND_DEEPENS_RESTARTS)

    request_id = request_from(run, "q1")

    amendments = events_of_type(run, RequestAmended)

    amended_spec = amendments[0].new_spec

    assert amended_spec.cost_class == "deep", "the amendment was not read as a deeper question"

    assert amended_spec.tickers == ("NVDA",), "the symbols changed, so tickers could explain it"

    started_spec = run.state.requests[request_id].spec

    assert started_spec.cost_class == "deep", "the restart did not adopt the deeper class"

    assert AMEND_DEEPENS_RESTARTS.steps[1].t_seconds == AMEND_STEER.steps[1].t_seconds, (
        "the amendment does not land where the steering scenario's does, so age could explain it"
    )

    assert AMEND_DEEPENS_RESTARTS.fetch_latency_seconds == AMEND_STEER.fetch_latency_seconds

    assert AMEND_DEEPENS_RESTARTS.model_latency_seconds == AMEND_STEER.model_latency_seconds
