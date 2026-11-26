"""Part 6.5's three scenarios: a runaway worker, an honoured Retry-After, and a spent budget.

``runaway_worker_capped`` runs the real tool loop on a model that never stops asking for a tool, so
what it pins is the worker's own turn budget rather than a fake's sentence: the run is given its
cost class's turns, the breach is final, and the chat is apologised to once. The other two run on
``FakeWorkerRunner``, because what they pin is the actor's waiting rather than the loop: a platform
that named a wait is waited for exactly, and a platform that named none is backed off by the table.

The goldens carry the timestamps, so every wait in this part is legible in a file a person reads.
"""

from datetime import timedelta

from chatagent.domain.events import (
    Event,
    PostIntended,
    ResultReady,
    WorkerFailed,
    WorkerStarted,
)
from chatagent.domain.ids import RequestId
from chatagent.domain.messages import OutgoingPost
from chatagent.domain.policy import APOLOGY_REASON_WORDS
from chatagent.domain.requests import RequestState
from chatagent.ports.model import ModelRequest, ModelResponse
from chatagent.sim.worker_fake import ScriptedFailure
from chatagent.workers.worker import DEFAULT_BUDGETS
from tests.builders import make_model_response, make_tool_use_block
from tests.scenarios import runner, worker_loop
from tests.scenarios.runner import ScenarioRun, check_golden, golden_path, run_scenario
from tests.scenarios.scenario import At, Scenario
from tests.scenarios.worker_loop import (
    QUOTE_TOOL,
    WorkerScenario,
    WorkerScenarioRun,
    check_worker_golden,
    run_worker_scenario,
    tool_results_in,
)

NVDA_PRICE = "what's the price of NVDA?"

TSM_PRICE = "what's the price of TSM?"

NO_FETCH_LATENCY = 0.0

RETRY_AFTER_SECONDS = 7.0

SOME_INPUT_TOKENS = 120

SOME_OUTPUT_TOKENS = 40

FIRST_CALL = 1


def runaway_turn(request: ModelRequest) -> ModelResponse:
    """Return a turn asking for the same quote again, however many times it has been asked.

    Args:
        request: The call the worker built.

    Returns:
        A turn asking for one quote, under a call id no earlier turn used.
    """
    results_so_far = tool_results_in(request)

    call_number = results_so_far + FIRST_CALL

    block = make_tool_use_block(id=f"call-{call_number}", name=QUOTE_TOOL, input={"ticker": "NVDA"})

    asked = make_model_response(
        stop_reason="tool_use",
        content=(block,),
        input_tokens=SOME_INPUT_TOKENS,
        output_tokens=SOME_OUTPUT_TOKENS,
    )

    return asked


RUNAWAY_WORKER_CAPPED = WorkerScenario(
    name="runaway_worker_capped",
    steps=(At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),),
    fetch_latency_seconds=NO_FETCH_LATENCY,
    turn=runaway_turn,
)

RATE_LIMITED_THEN_OK = Scenario(
    name="rate_limited_then_ok",
    steps=(At(t_seconds=0.0, user="alice", text=NVDA_PRICE, label="q1"),),
    worker_failures={
        NVDA_PRICE: (ScriptedFailure(reason="rate_limited", retry_after=RETRY_AFTER_SECONDS),)
    },
)

RETRIES_EXHAUSTED_APOLOGY_V2 = Scenario(
    name="retries_exhausted_apology_v2",
    steps=(At(t_seconds=0.0, user="alice", text=TSM_PRICE, label="q1"),),
    worker_failures={
        TSM_PRICE: (
            ScriptedFailure(reason="rate_limited"),
            ScriptedFailure(reason="server_error"),
            ScriptedFailure(reason="timeout"),
        )
    },
)

EVERY_SCENARIO = (RUNAWAY_WORKER_CAPPED, RATE_LIMITED_THEN_OK, RETRIES_EXHAUSTED_APOLOGY_V2)


async def played(scenario: Scenario) -> ScenarioRun:
    """Play one actor-level scenario and hold it to its golden and to every invariant.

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


async def played_on_the_loop(scenario: WorkerScenario) -> WorkerScenarioRun:
    """Play one real-worker scenario and hold it to its golden and to every invariant.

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


def request_from(run: ScenarioRun | WorkerScenarioRun, label: str) -> RequestId:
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
    run: ScenarioRun | WorkerScenarioRun, wanted: type[EventType]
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


def intentions_for(
    run: ScenarioRun | WorkerScenarioRun, request_id: RequestId, part: str
) -> list[PostIntended]:
    """Return every post of one part this run decided for one request.

    Args:
        run: The finished run.
        request_id: The request to look at.
        part: Which post of that request to collect.

    Returns:
        The intentions, in log order.
    """
    collected: list[PostIntended] = []

    for one_intention in events_of_type(run, PostIntended):
        if one_intention.request_id != request_id:
            continue

        if one_intention.part != part:
            continue

        collected.append(one_intention)

    return collected


async def test_runaway_worker_capped() -> None:
    """A model that never stops asking for a tool is given its turns, then apologised for once."""
    run = await played_on_the_loop(RUNAWAY_WORKER_CAPPED)

    request_id = request_from(run, "q1")

    budget = DEFAULT_BUDGETS["quick"]

    assert len(run.model.calls) == budget.turns, "the runaway was not held to its turn budget"

    failures = events_of_type(run, WorkerFailed)

    assert len(failures) == 1

    assert failures[0].reason == "budget_turns"

    assert failures[0].will_retry is False, "a budget breach was retried"

    assert len(events_of_type(run, WorkerStarted)) == 1, "a budget breach started a second worker"

    assert run.state.requests[request_id].state is RequestState.FAILED

    assert events_of_type(run, ResultReady) == []

    apologies = intentions_for(run, request_id, "apology")

    assert len(apologies) == 1

    assert intentions_for(run, request_id, "full") == []

    assert run.market.quote_reads == 1, "every turn paid for its own fetch"


async def test_rate_limited_then_ok() -> None:
    """A platform that asked to be left for seven seconds is left for exactly seven seconds."""
    run = await played(RATE_LIMITED_THEN_OK)

    request_id = request_from(run, "q1")

    failures = events_of_type(run, WorkerFailed)

    assert len(failures) == 1

    assert failures[0].reason == "rate_limited"

    assert failures[0].will_retry is True

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 2

    assert starts[1].attempt == 2

    waited = starts[1].at - failures[0].at

    assert waited == timedelta(seconds=RETRY_AFTER_SECONDS), "the platform's own wait was ignored"

    assert run.state.requests[request_id].state == RequestState.POSTED

    assert len(intentions_for(run, request_id, "full")) == 1

    assert run.slots_held_at_the_end == 0


async def test_retries_exhausted_apology_v2() -> None:
    """Three failures that named no wait take the table's waits, in order, and then apologise."""
    run = await played(RETRIES_EXHAUSTED_APOLOGY_V2)

    request_id = request_from(run, "q1")

    failures = events_of_type(run, WorkerFailed)

    assert len(failures) == 3

    starts = events_of_type(run, WorkerStarted)

    assert len(starts) == 3

    first_wait = starts[1].at - failures[0].at

    second_wait = starts[2].at - failures[1].at

    assert first_wait == timedelta(seconds=1.0)

    assert second_wait == timedelta(seconds=2.0)

    assert failures[2].will_retry is False

    assert run.state.requests[request_id].state == RequestState.FAILED

    apologies = intentions_for(run, request_id, "apology")

    assert len(apologies) == 1

    payload = apologies[0].payload

    assert isinstance(payload, OutgoingPost), "an apology must be a post, not a reaction"

    assert APOLOGY_REASON_WORDS["timeout"] in payload.text, (
        "the apology did not name the last reason"
    )

    assert "timeout" not in payload.text, "the slug itself must not reach the chat"


def test_every_scenario_has_a_golden_on_disk() -> None:
    """Every scenario this suite names must have a golden file checked in beside it."""
    missing: list[str] = []

    for one_scenario in EVERY_SCENARIO:
        path = golden_path(one_scenario.name)

        if not path.exists():
            missing.append(one_scenario.name)

    assert missing == [], f"these scenarios have no golden file: {missing}"
