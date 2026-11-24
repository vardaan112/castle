"""The Clock contract: every promise the port makes, checked against every implementation.

An adapter's own test module subclasses :class:`ClockContract`, supplies a ``clock`` fixture and
says how time is made to pass on that clock. The fake passes the suite in virtual time; the real
clock passes it on delays of a few milliseconds, so the whole suite stays far below the one second
that would make it ``slow``.

Only behaviour the protocol promises of *every* clock belongs here. What is left to the fake's own
module is anything asserting an exact number of seconds, or an exact loop pass, which only virtual
time can deliver. Tie-breaking by registration order is **not** in that category and does belong
here: a real clock gets it only by giving every callback registered for one instant a single loop
timer, because ``asyncio.TimerHandle`` compares on its deadline alone and the loop's heap is not
stable for equal keys. Testing it here is what holds an implementation to that.
"""

import asyncio
import inspect
from collections.abc import Callable
from datetime import datetime, timedelta

import pytest

from chatagent.ports.clock import Clock, TimerHandle

ANY_NON_EMPTY_MESSAGE = "."

LOOP_PASSES = 5

SETTLE_BACKSTOP_SECONDS = 2.0

TINY_DELAY_SECONDS = 0.01

SHORT_DELAY_SECONDS = 0.02

MEDIUM_DELAY_SECONDS = 0.03

WINDOW_SECONDS = 0.05

LONG_WAIT_SECONDS = 5.0

NEGATIVE_SECONDS = -1.0

TIE_CALLBACK_COUNT = 12


def _do_nothing_at_all() -> None:
    """Stand in for a callback in a test that asserts registration is refused."""


class CallbackRecorder:
    """Records the label of every callback that ran, in the order they ran."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.labels: list[str] = []

    def make_callback(self, label: str) -> Callable[[], None]:
        """Return a callback that records one label when it runs.

        Args:
            label: What to record when the returned callback is called.

        Returns:
            A callback taking nothing and returning nothing.
        """

        def callback() -> None:
            self.labels.append(label)

        return callback


async def let_loop_run() -> None:
    """Give the event loop a few passes, without letting any clock's time move."""
    for _pass_number in range(LOOP_PASSES):
        await asyncio.sleep(0)


async def settle_task[T](task: asyncio.Task[T]) -> None:
    """Wait for one task under a real-time backstop, so a stuck clock fails instead of hanging.

    Args:
        task: The task that should already be finishable.
    """
    waited_tasks = {task}

    _finished, unfinished = await asyncio.wait(waited_tasks, timeout=SETTLE_BACKSTOP_SECONDS)

    unfinished_count = len(unfinished)

    assert unfinished_count == 0, "the task never finished: the clock left it waiting"


class ClockContract:
    """Every behaviour the Clock port promises, whichever implementation is under test."""

    async def let_seconds_pass(self, clock: Clock, seconds: float) -> None:
        """Bring the clock under test to the instant this many seconds ahead of now.

        Args:
            clock: The clock under test.
            seconds: How far forward to take it.
        """
        not_implemented = NotImplementedError(
            "a ClockContract subclass must say how its own clock's time passes"
        )

        raise not_implemented

    async def test_callbacks_due_at_one_instant_fire_in_registration_order(
        self, clock: Clock
    ) -> None:
        """Every clock keeps registration order for callbacks that fall due at the same instant.

        ``asyncio`` gives no help here: ``TimerHandle`` compares on its deadline alone and the
        loop's heap is not stable for ties, so giving each same-instant callback its own timer
        scrambles them. Measured on a draft that did, six callbacks came out of order in 200 of 200
        trials. Twelve are used because scrambling starts at three and a dozen makes an accidental
        pass vanishingly unlikely.
        """
        recorder = CallbackRecorder()

        due_at = clock.now() + timedelta(seconds=SHORT_DELAY_SECONDS)

        expected_labels: list[str] = []

        for one_index in range(TIE_CALLBACK_COUNT):
            one_label = f"callback-{one_index:02d}"

            expected_labels.append(one_label)

            clock.call_at(due_at, recorder.make_callback(one_label))

        await self.let_seconds_pass(clock, SHORT_DELAY_SECONDS * 2)

        assert recorder.labels == expected_labels

    async def test_a_callback_may_cancel_a_sibling_due_at_the_same_instant(
        self, clock: Clock
    ) -> None:
        """Cancelling from inside a callback stops only that sibling, and the rest still run.

        The real clock holds every callback for one instant in one collection and used to iterate it
        while a cancel removed from it, which raised out of the firing, was swallowed by the event
        loop's exception handler, and silently dropped every callback after the cancelled one. The
        fake had the same scenario covered, so the divergence was invisible until this went here.
        """
        recorder = CallbackRecorder()

        due_at = clock.now() + timedelta(seconds=SHORT_DELAY_SECONDS)

        handles: dict[str, TimerHandle] = {}

        def cancel_the_sibling() -> None:
            recorder.labels.append("canceller")

            handles["sibling"].cancel()

        clock.call_at(due_at, cancel_the_sibling)

        handles["sibling"] = clock.call_at(due_at, recorder.make_callback("sibling"))

        clock.call_at(due_at, recorder.make_callback("third"))

        await self.let_seconds_pass(clock, SHORT_DELAY_SECONDS * 2)

        assert recorder.labels == ["canceller", "third"]

    def test_a_naive_timer_time_is_refused(self, clock: Clock) -> None:
        """A naive instant names no instant at all, so every clock refuses it the same way.

        The two adapters once disagreed on how: one raised ``ValueError`` from the domain validator
        and the other a ``TypeError`` out of a datetime subtraction. Nothing tested either, so a
        third adapter could have picked a third answer.
        """
        naive_when = datetime(2026, 1, 1, 12, 0, 1)

        with pytest.raises(ValueError, match="naive"):
            clock.call_at(naive_when, _do_nothing_at_all)

    async def test_a_negative_budget_closes_the_coroutine_it_refuses(self, clock: Clock) -> None:
        """Refusing a negative budget must not leave the caller's coroutine un-awaited.

        The error is right either way, but a coroutine that is never awaited raises a
        ``RuntimeWarning`` when it is collected, and the collection can happen during an unrelated
        later test. Under ``filterwarnings = ["error"]`` that turns one clear failure into a second
        confusing one somewhere else, so the coroutine's state is asserted here rather than the
        warning, which would be timing-dependent.
        """

        async def never_runs() -> str:
            answer = "unreachable"

            return answer

        pending_coroutine = never_runs()

        with pytest.raises(ValueError, match=ANY_NON_EMPTY_MESSAGE):
            await clock.wait_for(pending_coroutine, NEGATIVE_SECONDS)

        coroutine_state = inspect.getcoroutinestate(pending_coroutine)

        assert coroutine_state == inspect.CORO_CLOSED

    def test_the_adapter_satisfies_the_clock_protocol(self, clock: Clock) -> None:
        """Whatever is under test answers to the whole Clock protocol."""
        assert isinstance(clock, Clock)

    def test_now_is_timezone_aware_and_in_utc(self, clock: Clock) -> None:
        """A reading is never naive and never in another zone."""
        reading = clock.now()

        assert reading.tzinfo is not None

        assert reading.utcoffset() == timedelta(0)

    async def test_call_at_returns_a_timer_handle(self, clock: Clock) -> None:
        """Scheduling hands back something that answers to the TimerHandle protocol."""
        recorder = CallbackRecorder()

        when = clock.now() + timedelta(seconds=WINDOW_SECONDS)

        handle = clock.call_at(when, recorder.make_callback("never"))

        assert isinstance(handle, TimerHandle)

        handle.cancel()

        await let_loop_run()

        assert recorder.labels == []

    async def test_now_never_goes_backwards_and_moves_when_time_passes(self, clock: Clock) -> None:
        """Two readings taken together agree, and a reading after time passes is later."""
        first_reading = clock.now()

        second_reading = clock.now()

        assert second_reading >= first_reading

        await self.let_seconds_pass(clock, SHORT_DELAY_SECONDS)

        third_reading = clock.now()

        assert third_reading > second_reading

    async def test_sleep_zero_does_not_wait(self, clock: Clock) -> None:
        """A zero sleep returns promptly instead of waiting on anything."""
        before_reading = clock.now()

        await clock.sleep(0)

        after_reading = clock.now()

        elapsed = after_reading - before_reading

        assert elapsed >= timedelta(0)

        assert elapsed < timedelta(seconds=TINY_DELAY_SECONDS)

    async def test_negative_sleep_raises_value_error(self, clock: Clock) -> None:
        """A negative sleep is refused rather than treated as zero."""
        with pytest.raises(ValueError, match=ANY_NON_EMPTY_MESSAGE):
            await clock.sleep(NEGATIVE_SECONDS)

    async def test_negative_wait_for_raises_value_error(self, clock: Clock) -> None:
        """A negative budget is refused rather than timing out at once."""
        running_loop = asyncio.get_running_loop()

        never_finishes = running_loop.create_future()

        with pytest.raises(ValueError, match=ANY_NON_EMPTY_MESSAGE):
            await clock.wait_for(never_finishes, NEGATIVE_SECONDS)

        never_finishes.cancel()

    async def test_sleep_finishes_only_once_its_time_has_passed(self, clock: Clock) -> None:
        """A sleeper stays asleep while the loop runs, and wakes once its delay has passed."""
        sleeper_task = asyncio.create_task(clock.sleep(SHORT_DELAY_SECONDS))

        await let_loop_run()

        assert not sleeper_task.done()

        await self.let_seconds_pass(clock, SHORT_DELAY_SECONDS)

        await settle_task(sleeper_task)

        assert sleeper_task.done()

    async def test_timers_fire_in_time_order(self, clock: Clock) -> None:
        """Three timers registered out of order still run earliest first."""
        recorder = CallbackRecorder()

        base_reading = clock.now()

        clock.call_at(
            base_reading + timedelta(seconds=MEDIUM_DELAY_SECONDS),
            recorder.make_callback("third"),
        )

        clock.call_at(
            base_reading + timedelta(seconds=TINY_DELAY_SECONDS),
            recorder.make_callback("first"),
        )

        clock.call_at(
            base_reading + timedelta(seconds=SHORT_DELAY_SECONDS),
            recorder.make_callback("second"),
        )

        await self.let_seconds_pass(clock, WINDOW_SECONDS)

        await let_loop_run()

        assert recorder.labels == ["first", "second", "third"]

    async def test_a_timer_whose_time_already_passed_still_runs(self, clock: Clock) -> None:
        """A callback registered for the past is not dropped: it runs at the next opportunity."""
        recorder = CallbackRecorder()

        already_passed = clock.now() - timedelta(seconds=1)

        clock.call_at(already_passed, recorder.make_callback("late"))

        await self.let_seconds_pass(clock, TINY_DELAY_SECONDS)

        await let_loop_run()

        assert recorder.labels == ["late"]

    async def test_a_cancelled_timer_never_runs(self, clock: Clock) -> None:
        """A handle cancelled before its time fires nothing, and cancelling twice is harmless."""
        recorder = CallbackRecorder()

        when = clock.now() + timedelta(seconds=SHORT_DELAY_SECONDS)

        handle = clock.call_at(when, recorder.make_callback("cancelled"))

        handle.cancel()

        handle.cancel()

        await self.let_seconds_pass(clock, WINDOW_SECONDS)

        await let_loop_run()

        assert recorder.labels == []

    async def test_cancelling_a_timer_that_already_ran_is_harmless(self, clock: Clock) -> None:
        """Cancelling a spent handle is not an error and does not run the callback again."""
        recorder = CallbackRecorder()

        when = clock.now() + timedelta(seconds=TINY_DELAY_SECONDS)

        handle = clock.call_at(when, recorder.make_callback("once"))

        await self.let_seconds_pass(clock, SHORT_DELAY_SECONDS)

        await let_loop_run()

        assert recorder.labels == ["once"]

        handle.cancel()

        await self.let_seconds_pass(clock, TINY_DELAY_SECONDS)

        await let_loop_run()

        assert recorder.labels == ["once"]

    async def test_wait_for_returns_the_value_when_the_work_finishes_first(
        self, clock: Clock
    ) -> None:
        """Work that finishes inside its budget hands its value back untouched."""

        async def produce_value() -> str:
            produced = "finished"

            return produced

        returned_value = await clock.wait_for(produce_value(), SHORT_DELAY_SECONDS)

        assert returned_value == "finished"

    async def test_wait_for_does_not_time_out_before_its_deadline(self, clock: Clock) -> None:
        """Work that ends well inside the budget is not cut off by the deadline."""
        inner_task = asyncio.create_task(clock.sleep(TINY_DELAY_SECONDS))

        waiter_task = asyncio.create_task(clock.wait_for(inner_task, WINDOW_SECONDS))

        await let_loop_run()

        await self.let_seconds_pass(clock, SHORT_DELAY_SECONDS)

        await settle_task(waiter_task)

        raised_error = waiter_task.exception()

        assert raised_error is None

    async def test_wait_for_times_out_and_cancels_the_work(self, clock: Clock) -> None:
        """Once the budget is gone the waiter raises and the work is cancelled, not left running."""
        inner_task = asyncio.create_task(clock.sleep(LONG_WAIT_SECONDS))

        waiter_task = asyncio.create_task(clock.wait_for(inner_task, SHORT_DELAY_SECONDS))

        await let_loop_run()

        await self.let_seconds_pass(clock, SHORT_DELAY_SECONDS)

        await settle_task(waiter_task)

        await settle_task(inner_task)

        with pytest.raises(TimeoutError):
            waiter_task.result()

        assert inner_task.cancelled()

    async def test_an_overdue_timer_does_not_set_the_clock_back(self, clock: Clock) -> None:
        """A clock that stepped back inside a callback would break every ordering built on it.

        The timer is overdue, so it fires at once, and its own instant is in the past: writing that
        instant onto the clock would make a reading taken inside the callback earlier than one
        taken before the timer was ever scheduled.
        """
        readings: list[datetime] = []

        def record_the_reading() -> None:
            one_reading = clock.now()

            readings.append(one_reading)

        reading_before = clock.now()

        already_passed = reading_before - timedelta(seconds=1)

        clock.call_at(already_passed, record_the_reading)

        await self.let_seconds_pass(clock, TINY_DELAY_SECONDS)

        await let_loop_run()

        assert len(readings) == 1

        reading_inside = readings[0]

        assert reading_inside >= reading_before

    async def test_work_that_ignores_its_cancellation_still_wins(self, clock: Clock) -> None:
        """Both clocks hand back a value from work that swallowed the deadline's cancellation.

        A deadline cancels the work; it cannot force work that catches the cancellation and
        returns a value anyway. Both adapters let that value through, and a change that turned it
        into a timeout on one of them would make the simulation disagree with production for any
        worker with a cleanup path that answers.
        """

        async def swallow_and_answer() -> str:
            try:
                await clock.sleep(LONG_WAIT_SECONDS)
            except asyncio.CancelledError:
                swallowed_answer = "answered anyway"

                return swallowed_answer

            early_answer = "answered early"

            return early_answer

        waiting_for_the_answer = clock.wait_for(swallow_and_answer(), SHORT_DELAY_SECONDS)

        waiter_task = asyncio.create_task(waiting_for_the_answer)

        await let_loop_run()

        await self.let_seconds_pass(clock, WINDOW_SECONDS)

        await settle_task(waiter_task)

        returned_value = waiter_task.result()

        assert returned_value == "answered anyway"
