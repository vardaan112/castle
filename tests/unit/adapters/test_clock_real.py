"""Everything true only of the real clock: the system clock, the running loop, real delays.

Every delay here is a few milliseconds, so the whole module stays far under the one second that
would earn it the ``slow`` mark. This is the one place a test is allowed to read the wall clock
directly, because comparing the adapter against real time is the whole point of it.
"""

import asyncio
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

from chatagent.adapters.clock_real import RealClock
from chatagent.ports.clock import Clock
from tests.contracts.clock_contract import (
    CallbackRecorder,
    ClockContract,
    let_loop_run,
    settle_task,
)

SHORT_DELAY_SECONDS = 0.02

CANCELLED_REGISTRATION_COUNT = 1000

TIMER_SLACK_SECONDS = 0.001

MAX_SYSTEM_CLOCK_GAP = timedelta(seconds=1)

LONG_WAIT_SECONDS = 5.0


class ElapsedRecorder:
    """Records a monotonic reading each time its callback runs, to time a real timer."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.readings: list[float] = []

    def callback(self) -> None:
        """Record when this ran, measured on a clock the adapter does not own."""
        one_reading = time.monotonic()

        self.readings.append(one_reading)


@pytest.fixture
def clock() -> RealClock:
    """A real clock reading the system clock and the running loop."""
    built_clock = RealClock()

    return built_clock


class TestRealClockContract(ClockContract):
    """The real clock passes the shared Clock contract, on delays of a few milliseconds."""

    async def let_seconds_pass(self, clock: Clock, seconds: float) -> None:
        """Wait out real seconds on the event loop, which is the only way its time passes.

        Args:
            clock: The real clock under test, which this does not touch.
            seconds: How many real seconds to wait.
        """
        assert isinstance(clock, RealClock)

        await asyncio.sleep(seconds)


def _ignore_the_callback() -> None:
    """Stand in for a callback in a test that cancels every registration it makes."""


def test_now_agrees_with_the_system_clock(clock: RealClock) -> None:
    """A reading sits within a second of the system clock, in both directions."""
    system_reading = datetime.now(UTC)

    clock_reading = clock.now()

    gap = clock_reading - system_reading

    assert gap < MAX_SYSTEM_CLOCK_GAP

    assert gap > -MAX_SYSTEM_CLOCK_GAP


async def test_sleep_waits_at_least_as_long_as_it_was_asked(clock: RealClock) -> None:
    """A real sleep really waits, measured on a clock the adapter does not own."""
    started_at = time.monotonic()

    await clock.sleep(SHORT_DELAY_SECONDS)

    finished_at = time.monotonic()

    elapsed_seconds = finished_at - started_at

    assert elapsed_seconds >= SHORT_DELAY_SECONDS - TIMER_SLACK_SECONDS


async def test_call_at_fires_no_earlier_than_the_wall_time_it_names(clock: RealClock) -> None:
    """A timer named in wall time is mapped onto the loop, so it fires then and not before."""
    recorder = ElapsedRecorder()

    when = clock.now() + timedelta(seconds=SHORT_DELAY_SECONDS)

    started_at = time.monotonic()

    clock.call_at(when, recorder.callback)

    await asyncio.sleep(SHORT_DELAY_SECONDS * 2)

    assert len(recorder.readings) == 1

    fired_at = recorder.readings[0]

    elapsed_seconds = fired_at - started_at

    assert elapsed_seconds >= SHORT_DELAY_SECONDS - TIMER_SLACK_SECONDS


async def test_call_at_in_the_past_fires_on_the_next_loop_pass(clock: RealClock) -> None:
    """A callback whose wall time has gone runs at the next opportunity, with no waiting at all."""
    recorder = CallbackRecorder()

    already_passed = clock.now() - timedelta(seconds=1)

    clock.call_at(already_passed, recorder.make_callback("late"))

    await let_loop_run()

    assert recorder.labels == ["late"]


async def test_wait_for_spends_its_whole_budget_before_timing_out(clock: RealClock) -> None:
    """The budget is real seconds: the timeout does not fire early, and the work is cancelled."""
    inner_task = asyncio.create_task(clock.sleep(LONG_WAIT_SECONDS))

    started_at = time.monotonic()

    raised_error: BaseException | None = None

    try:
        await clock.wait_for(inner_task, SHORT_DELAY_SECONDS)
    except TimeoutError as timed_out:
        raised_error = timed_out

    finished_at = time.monotonic()

    elapsed_seconds = finished_at - started_at

    assert raised_error is not None

    assert elapsed_seconds >= SHORT_DELAY_SECONDS - TIMER_SLACK_SECONDS

    await settle_task(inner_task)

    assert inner_task.cancelled()


async def test_cancelling_the_last_callback_of_an_instant_drops_its_loop_timer(
    clock: RealClock,
) -> None:
    """A register-then-cancel pair must leave nothing behind, neither a bucket nor a loop timer.

    Every instant gets one bucket and one ``loop.call_at`` timer. Before the loop timer was kept
    and cancelled with the bucket, a thousand register-then-cancel pairs left a thousand empty
    buckets and a thousand live loop timers, reclaimed only when each instant eventually arrived.
    For a bot that sets a deadline per request, that is a steady leak in memory and in the loop's
    own timer heap.
    """
    running_loop = asyncio.get_running_loop()

    far_future = clock.now() + timedelta(seconds=LONG_WAIT_SECONDS)

    for one_index in range(CANCELLED_REGISTRATION_COUNT):
        one_instant = far_future + timedelta(seconds=one_index)

        one_handle = clock.call_at(one_instant, _ignore_the_callback)

        one_handle.cancel()

    await let_loop_run()

    scheduled_timers: Sequence[asyncio.TimerHandle] = getattr(running_loop, "_scheduled", ())

    live_timers: list[asyncio.TimerHandle] = []

    for one_timer in list(scheduled_timers):
        if not one_timer.cancelled():
            live_timers.append(one_timer)

    assert len(live_timers) == 0


async def test_an_instant_can_be_scheduled_again_once_its_callbacks_have_run(
    clock: RealClock,
) -> None:
    """A fired instant is forgotten, or a later callback for it is never scheduled at all.

    Callbacks for one instant share a single loop timer, and that timer is created only for the
    first callback of the instant. If the group were still on file after it had run, a second
    callback would join a group whose loop timer is already spent and would wait for ever.
    """
    recorder = CallbackRecorder()

    already_passed = clock.now() - timedelta(seconds=1)

    clock.call_at(already_passed, recorder.make_callback("first"))

    await let_loop_run()

    assert recorder.labels == ["first"]

    clock.call_at(already_passed, recorder.make_callback("second"))

    await let_loop_run()

    assert recorder.labels == ["first", "second"]
