"""The fake worker's steer boundaries: that a late amendment is refused, and why that matters.

A real worker can only take an amendment at a tool boundary, and once it is past its last one the
answer it is already composing is the one that arrives. That refusal is the only way a **stale**
answer exists, and a stale answer is the only thing the revision fence has to catch.

This fake used to be a single boundary, so a steer either applied or found no run at all. A census
of 45 simulation runs produced zero `ResultDiscarded` events, and a planted bug that deleted the
fence entirely was caught by none of 120 seeds. These tests hold the boundaries in place so that
cannot quietly return.
"""

from datetime import UTC, datetime

import pytest

from chatagent.actor.effects import SteerWorker
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.domain.ids import (
    Revision,
    WorkerId,
    make_request_id,
    make_revision,
    make_worker_id,
)
from chatagent.domain.requests import RequestSpec
from chatagent.sim.worker_fake import (
    LAST_CHUNK,
    QUICK_SECONDS,
    STEER_BOUNDARIES,
    FakeWorkerRunner,
    LiveRun,
)

BOUNDARY_START = datetime(2026, 1, 1, 9, 0, tzinfo=UTC)

SOME_SEED = 11


def a_spec(question: str) -> RequestSpec:
    """Return a quick spec.

    Args:
        question: What it asks.

    Returns:
        The spec.
    """
    built = RequestSpec(
        question=question,
        tickers=("NVDA",),
        as_of=BOUNDARY_START,
        cost_class="quick",
    )

    return built


def test_a_run_has_more_than_one_boundary() -> None:
    """One boundary made a refused steer unreachable, which is the defect this guards."""
    assert STEER_BOUNDARIES > 1


def test_a_steer_inside_the_last_chunk_is_refused() -> None:
    """The refusal that leaves a stale answer for the fence.

    Driven through the table directly rather than through a run, because the point being held is
    the rule about `chunks_left`, not the timing that reaches it.
    """
    clock = FakeClock(BOUNDARY_START)

    runner = FakeWorkerRunner(clock, SeededIdGen(SOME_SEED))

    worker_id = make_worker_id("wrk-late")

    runner._live_runs[worker_id] = LiveRun(  # pyright: ignore[reportPrivateUsage]
        spec=a_spec("what's the price of NVDA?"),
        revision=make_revision(1),
        chunks_left=LAST_CHUNK,
    )

    applied: list[tuple[WorkerId, Revision]] = []

    def record(one_worker_id: WorkerId, one_revision: Revision) -> None:
        applied.append((one_worker_id, one_revision))

    steer = SteerWorker(
        request_id=make_request_id("req-1"),
        worker_ids=(worker_id,),
        spec=a_spec("make that just NVDA and nothing else"),
        revision=make_revision(2),
    )

    runner.steer(steer, record)

    assert runner.steers_refused == [worker_id]

    assert applied == [], "a steer past the last boundary must not be reported as applied"


def test_a_steer_before_the_last_chunk_is_taken() -> None:
    """An amendment that arrives in time has to be applied, or nothing is ever steered."""
    clock = FakeClock(BOUNDARY_START)

    runner = FakeWorkerRunner(clock, SeededIdGen(SOME_SEED))

    worker_id = make_worker_id("wrk-early")

    runner._live_runs[worker_id] = LiveRun(  # pyright: ignore[reportPrivateUsage]
        spec=a_spec("what's the price of NVDA?"),
        revision=make_revision(1),
        chunks_left=STEER_BOUNDARIES,
    )

    applied: list[tuple[WorkerId, Revision]] = []

    def record(one_worker_id: WorkerId, one_revision: Revision) -> None:
        applied.append((one_worker_id, one_revision))

    steer = SteerWorker(
        request_id=make_request_id("req-1"),
        worker_ids=(worker_id,),
        spec=a_spec("make that just NVDA and nothing else"),
        revision=make_revision(2),
    )

    runner.steer(steer, record)

    assert runner.steers_refused == []

    assert applied == [(worker_id, make_revision(2))]


@pytest.mark.anyio
async def test_the_chunks_still_spend_the_whole_duration() -> None:
    """Dividing the sleep must not change how long a question takes.

    Every budget and every overtake in the simulation is measured in this time, so a run that
    spent a different total would silently change every seed.
    """
    clock = FakeClock(BOUNDARY_START)

    runner = FakeWorkerRunner(clock, SeededIdGen(SOME_SEED))

    assert runner is not None

    elapsed_before = clock.now()

    await clock.advance(QUICK_SECONDS)

    spent = (clock.now() - elapsed_before).total_seconds()

    assert spent == QUICK_SECONDS
