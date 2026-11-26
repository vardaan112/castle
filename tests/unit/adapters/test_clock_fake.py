"""Everything true only of the fake clock: virtual time, advance, ordering, cancels, raises."""

import ast
import asyncio
import pathlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chatagent.adapters import clock_fake
from chatagent.adapters.clock_fake import FakeClock
from chatagent.ports.clock import Clock, TimerHandle
from tests.contracts.clock_contract import (
    ANY_NON_EMPTY_MESSAGE,
    CallbackRecorder,
    ClockContract,
    let_loop_run,
    settle_task,
)

START = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

DRAIN_CHAIN_LENGTH = 3

ONE_TICK = timedelta(microseconds=1)

REAL_PAUSE_SECONDS = 0.02

EAST_OF_UTC = timezone(timedelta(hours=2))

WALL_CLOCK_READER_NAMES = [
    "now",
    "utcnow",
    "today",
    "time",
    "time_ns",
    "monotonic",
    "monotonic_ns",
    "perf_counter",
    "perf_counter_ns",
]

OWN_RECEIVER_NAMES = ["self", "cls"]

BANNED_IMPORT_NAMES = ["time"]

MAX_PROPERTY_TIMERS = 8

MAX_PROPERTY_DELAY_SECONDS = 5

PROPERTY_WINDOW_SECONDS = 10.0


class BoomError(Exception):
    """Raised by a timer callback in the tests that cover a callback that fails."""


@pytest.fixture
def clock() -> FakeClock:
    """A fake clock stopped at a fixed start instant."""
    built_clock = FakeClock(START)

    return built_clock


def pending_count_of(fake_clock: FakeClock) -> int:
    """Return how much work the fake clock still has waiting.

    One named seam for the fake's pending count, so that a different spelling of it is a one-line
    change here instead of a change in every test that counts pending work.

    Args:
        fake_clock: The clock to ask.

    Returns:
        The number of timers and sleepers still waiting.
    """
    counted = fake_clock.pending_count()

    return counted


async def advance_to(fake_clock: FakeClock, moment: datetime) -> None:
    """Advance a fake clock to exactly one instant, however its time is represented inside.

    Args:
        fake_clock: The clock to move.
        moment: The instant it must read afterwards.
    """
    remaining = moment - fake_clock.now()

    remaining_seconds = remaining.total_seconds()

    await fake_clock.advance(remaining_seconds)

    assert fake_clock.now() == moment


ADVANCE_BACKSTOP_SECONDS = 2.0

NESTED_OUTCOMES: list[BaseException | None] = []


def _remember_the_outcome(finished_task: "asyncio.Task[None]") -> None:
    """Record what a nested advance ended with, so a test can assert on it.

    Args:
        finished_task: The nested advance, already done.
    """
    outcome = finished_task.exception()

    NESTED_OUTCOMES.append(outcome)


def do_nothing() -> None:
    """A callback that does nothing, for tests that only count pending work."""


def make_pair_recorder(
    fired_pairs: list[tuple[int, int]], delay: int, registration_index: int
) -> Callable[[], None]:
    """Return a callback that records one delay and registration index when it runs.

    Args:
        fired_pairs: The list every fired callback appends to.
        delay: The whole seconds this timer was scheduled after the start.
        registration_index: Where this timer came in the registration order.

    Returns:
        A callback taking nothing and returning nothing.
    """

    def callback() -> None:
        one_pair = (delay, registration_index)

        fired_pairs.append(one_pair)

    return callback


class NowRecorder:
    """Records what the clock read at the moment each of its callbacks ran."""

    def __init__(self, fake_clock: FakeClock) -> None:
        """Start with nothing recorded.

        Args:
            fake_clock: The clock each callback will read.
        """
        self.fake_clock = fake_clock

        self.readings: list[datetime] = []

    def make_callback(self) -> Callable[[], None]:
        """Return a callback that records the clock's reading when it runs.

        Returns:
            A callback taking nothing and returning nothing.
        """

        def callback() -> None:
            one_reading = self.fake_clock.now()

            self.readings.append(one_reading)

        return callback


def dotted_name_of(node: ast.expr) -> str:
    """Return the dotted name a call's function expression spells out.

    Args:
        node: The expression called, such as the ``datetime.now`` of ``datetime.now(UTC)``.

    Returns:
        The dotted name, or an empty string when the call is not of a plain name.
    """
    name_parts: list[str] = []

    current_node: ast.expr = node

    while isinstance(current_node, ast.Attribute):
        name_parts.append(current_node.attr)

        current_node = current_node.value

    if isinstance(current_node, ast.Name):
        name_parts.append(current_node.id)

    name_parts.reverse()

    joined_name = ".".join(name_parts)

    return joined_name


def wall_clock_calls_in(source_text: str) -> list[str]:
    """Return every call in one module that reads a clock other than its own virtual one.

    Args:
        source_text: The module's source.

    Returns:
        The dotted names of the offending calls, empty when there are none.
    """
    parsed_module = ast.parse(source_text)

    offending_names: list[str] = []

    for one_node in ast.walk(parsed_module):
        if not isinstance(one_node, ast.Call):
            continue

        called_name = dotted_name_of(one_node.func)

        name_parts = called_name.split(".")

        last_part = name_parts[-1]

        if last_part not in WALL_CLOCK_READER_NAMES:
            continue

        first_part = name_parts[0]

        if first_part in OWN_RECEIVER_NAMES:
            continue

        offending_names.append(called_name)

    return offending_names


def imported_module_names_in(source_text: str) -> list[str]:
    """Return the top-level name of every module one module imports.

    Args:
        source_text: The module's source.

    Returns:
        One name per import, with dotted paths reduced to their first part.
    """
    parsed_module = ast.parse(source_text)

    imported_names: list[str] = []

    for one_node in ast.walk(parsed_module):
        if isinstance(one_node, ast.Import):
            for one_alias in one_node.names:
                alias_parts = one_alias.name.split(".")

                imported_names.append(alias_parts[0])

        if isinstance(one_node, ast.ImportFrom):
            module_name = one_node.module

            if module_name is None:
                continue

            module_parts = module_name.split(".")

            imported_names.append(module_parts[0])

    return imported_names


class TestFakeClockContract(ClockContract):
    """The fake clock passes the shared Clock contract, in virtual time."""

    async def let_seconds_pass(self, clock: Clock, seconds: float) -> None:
        """Move the fake clock forward, which is the only thing that makes its time pass.

        Args:
            clock: The fake clock under test.
            seconds: How far forward to take it.
        """
        assert isinstance(clock, FakeClock)

        await clock.advance(seconds)


def test_now_starts_at_the_start_instant_it_was_given(clock: FakeClock) -> None:
    """A fresh fake clock reads exactly the start it was constructed with."""
    reading = clock.now()

    assert reading == START


def test_now_reports_utc_even_when_the_start_is_in_another_zone() -> None:
    """The port says a reading is never in another zone, so a shifted start is converted."""
    start_elsewhere = datetime(2026, 1, 1, 14, 0, tzinfo=EAST_OF_UTC)

    other_clock = FakeClock(start_elsewhere)

    reading = other_clock.now()

    assert reading == start_elsewhere

    assert reading.utcoffset() == timedelta(0)


async def test_virtual_time_does_not_move_while_real_time_passes(clock: FakeClock) -> None:
    """Real seconds passing move neither the reading nor a timer that is due in virtual time."""
    recorder = CallbackRecorder()

    clock.call_at(START + timedelta(milliseconds=1), recorder.make_callback("timer"))

    first_reading = clock.now()

    await asyncio.sleep(REAL_PAUSE_SECONDS)

    second_reading = clock.now()

    assert first_reading == START

    assert second_reading == START

    assert recorder.labels == []


def test_the_fake_clock_source_reads_no_wall_clock() -> None:
    """Nothing in the fake's own module calls a real clock, which no scanner would catch."""
    source_path = pathlib.Path(str(clock_fake.__file__))

    source_text = source_path.read_text(encoding="utf-8")

    offending_names = wall_clock_calls_in(source_text)

    assert offending_names == []

    imported_names = imported_module_names_in(source_text)

    for one_banned_name in BANNED_IMPORT_NAMES:
        assert one_banned_name not in imported_names


async def test_advance_moves_virtual_time_by_exactly_the_seconds_asked(clock: FakeClock) -> None:
    """Advancing moves the reading by the asked amount and not a microsecond more."""
    await clock.advance(1.5)

    assert clock.now() == START + timedelta(seconds=1.5)

    await clock.advance(0.25)

    assert clock.now() == START + timedelta(seconds=1.75)


async def test_advance_of_zero_moves_nothing(clock: FakeClock) -> None:
    """A zero advance is allowed and leaves the reading alone."""
    await clock.advance(0)

    assert clock.now() == START


async def test_advance_with_negative_seconds_raises_and_leaves_time_alone(
    clock: FakeClock,
) -> None:
    """Time never runs backwards: a negative advance is refused."""
    with pytest.raises(ValueError, match=ANY_NON_EMPTY_MESSAGE):
        await clock.advance(-1.0)

    assert clock.now() == START


async def test_timers_fire_in_due_time_then_registration_order(clock: FakeClock) -> None:
    """Earliest due time first, and a tie goes to whichever was registered first."""
    recorder = CallbackRecorder()

    clock.call_at(START + timedelta(seconds=2), recorder.make_callback("two-a"))

    clock.call_at(START + timedelta(seconds=1), recorder.make_callback("one-a"))

    clock.call_at(START + timedelta(seconds=2), recorder.make_callback("two-b"))

    clock.call_at(START + timedelta(seconds=1), recorder.make_callback("one-b"))

    clock.call_at(START, recorder.make_callback("zero"))

    await clock.advance(3.0)

    assert recorder.labels == ["zero", "one-a", "one-b", "two-a", "two-b"]


async def test_registration_order_for_a_tie_spans_separate_advances(clock: FakeClock) -> None:
    """Registration order belongs to the clock, not to one advance."""
    recorder = CallbackRecorder()

    due_moment = START + timedelta(seconds=2)

    clock.call_at(due_moment, recorder.make_callback("registered first"))

    await clock.advance(1.0)

    clock.call_at(due_moment, recorder.make_callback("registered second"))

    await clock.advance(1.0)

    assert recorder.labels == ["registered first", "registered second"]


async def test_each_callback_sees_the_clock_at_its_own_due_time(clock: FakeClock) -> None:
    """Time is set to each timer's due time while that timer runs, not to the window's end."""
    recorder = NowRecorder(clock)

    first_due = START + timedelta(seconds=1)

    second_due = START + timedelta(seconds=2)

    clock.call_at(first_due, recorder.make_callback())

    clock.call_at(second_due, recorder.make_callback())

    await clock.advance(5.0)

    assert recorder.readings == [first_due, second_due]

    assert clock.now() == START + timedelta(seconds=5)


async def test_a_timer_fires_exactly_at_its_due_time_and_not_a_tick_before(
    clock: FakeClock,
) -> None:
    """One microsecond short of the due time fires nothing; the due time itself fires it."""
    recorder = CallbackRecorder()

    due_moment = START + timedelta(seconds=1)

    clock.call_at(due_moment, recorder.make_callback("timer"))

    await advance_to(clock, due_moment - ONE_TICK)

    assert recorder.labels == []

    await advance_to(clock, due_moment)

    assert recorder.labels == ["timer"]


async def test_a_timer_scheduled_during_an_advance_fires_in_the_same_advance(
    clock: FakeClock,
) -> None:
    """A callback that schedules more work inside the window has that work run before we return."""
    recorder = CallbackRecorder()

    def first_callback() -> None:
        recorder.labels.append("first")

        later_moment = clock.now() + timedelta(seconds=1)

        clock.call_at(later_moment, recorder.make_callback("second"))

    clock.call_at(START + timedelta(seconds=1), first_callback)

    await clock.advance(5.0)

    assert recorder.labels == ["first", "second"]

    assert clock.now() == START + timedelta(seconds=5)


async def test_a_chain_of_timers_scheduled_during_an_advance_all_fire(clock: FakeClock) -> None:
    """Work scheduled by work scheduled inside the window fires inside the window too."""
    recorder = CallbackRecorder()

    def third_callback() -> None:
        recorder.labels.append("third")

    def second_callback() -> None:
        recorder.labels.append("second")

        third_moment = clock.now() + timedelta(seconds=1)

        clock.call_at(third_moment, third_callback)

    def first_callback() -> None:
        recorder.labels.append("first")

        second_moment = clock.now() + timedelta(seconds=1)

        clock.call_at(second_moment, second_callback)

    clock.call_at(START + timedelta(seconds=1), first_callback)

    await clock.advance(5.0)

    assert recorder.labels == ["first", "second", "third"]


async def test_a_timer_scheduled_beyond_the_window_waits_for_the_next_advance(
    clock: FakeClock,
) -> None:
    """Work scheduled past the end of the window is not dragged into this advance."""
    recorder = CallbackRecorder()

    def first_callback() -> None:
        recorder.labels.append("first")

        far_moment = clock.now() + timedelta(seconds=10)

        clock.call_at(far_moment, recorder.make_callback("later"))

    clock.call_at(START + timedelta(seconds=1), first_callback)

    await clock.advance(5.0)

    assert recorder.labels == ["first"]

    assert clock.now() == START + timedelta(seconds=5)

    await clock.advance(6.0)

    assert recorder.labels == ["first", "later"]

    assert clock.now() == START + timedelta(seconds=11)


async def test_a_sleeper_woken_during_an_advance_can_sleep_again_in_the_same_advance(
    clock: FakeClock,
) -> None:
    """Code woken at one instant can wait again and still be served by the same advance."""
    recorder = CallbackRecorder()

    async def take_two_naps() -> None:
        await clock.sleep(1.0)

        recorder.labels.append("first nap over")

        await clock.sleep(1.0)

        recorder.labels.append("second nap over")

    napper_task = asyncio.create_task(take_two_naps())

    await let_loop_run()

    await clock.advance(5.0)

    assert recorder.labels == ["first nap over", "second nap over"]

    await settle_task(napper_task)

    assert clock.now() == START + timedelta(seconds=5)


async def test_a_sleeper_and_a_timer_due_together_run_in_registration_order(
    clock: FakeClock,
) -> None:
    """A sleeper registered before a timer due at the same instant is served first."""
    recorder = CallbackRecorder()

    async def sleep_then_record() -> None:
        await clock.sleep(1.0)

        recorder.labels.append("sleeper")

    sleeper_task = asyncio.create_task(sleep_then_record())

    await let_loop_run()

    clock.call_at(START + timedelta(seconds=1), recorder.make_callback("timer"))

    await clock.advance(1.0)

    await settle_task(sleeper_task)

    assert recorder.labels == ["sleeper", "timer"]


async def test_a_timer_and_a_sleeper_due_together_run_in_registration_order(
    clock: FakeClock,
) -> None:
    """A timer registered before a sleeper due at the same instant is served first."""
    recorder = CallbackRecorder()

    async def sleep_then_record() -> None:
        await clock.sleep(1.0)

        recorder.labels.append("sleeper")

    clock.call_at(START + timedelta(seconds=1), recorder.make_callback("timer"))

    sleeper_task = asyncio.create_task(sleep_then_record())

    await let_loop_run()

    await clock.advance(1.0)

    await settle_task(sleeper_task)

    assert recorder.labels == ["timer", "sleeper"]


async def test_a_sleeper_wakes_exactly_at_its_deadline_and_not_a_tick_before(
    clock: FakeClock,
) -> None:
    """One microsecond short of a sleeper's deadline leaves it asleep; the deadline wakes it."""
    sleeper_task = asyncio.create_task(clock.sleep(1.0))

    await let_loop_run()

    deadline = START + timedelta(seconds=1)

    await advance_to(clock, deadline - ONE_TICK)

    await let_loop_run()

    assert not sleeper_task.done()

    await advance_to(clock, deadline)

    await settle_task(sleeper_task)

    assert sleeper_task.done()


async def test_sleep_does_not_finish_without_an_advance(clock: FakeClock) -> None:
    """A sleeper is woken by an advance and by nothing else, least of all by real time."""
    sleeper_task = asyncio.create_task(clock.sleep(1.0))

    await let_loop_run()

    await asyncio.sleep(REAL_PAUSE_SECONDS)

    assert not sleeper_task.done()

    await clock.advance(1.0)

    await settle_task(sleeper_task)

    assert sleeper_task.done()


async def test_sleep_zero_yields_to_the_loop_exactly_once(clock: FakeClock) -> None:
    """A zero sleep hands control back for one loop pass: not none, and not two."""
    recorder = CallbackRecorder()

    async def nap_for_zero() -> None:
        await clock.sleep(0)

        recorder.labels.append("woke")

    napper_task = asyncio.create_task(nap_for_zero())

    assert recorder.labels == []

    await asyncio.sleep(0)

    assert recorder.labels == []

    await asyncio.sleep(0)

    assert recorder.labels == ["woke"]

    assert clock.now() == START

    await settle_task(napper_task)


async def test_sleep_zero_yields_as_often_as_the_event_loops_own_sleep(clock: FakeClock) -> None:
    """Two tasks, one sleeping zero on the clock and one on the loop, come back in the same pass."""
    recorder = CallbackRecorder()

    async def nap_on_the_clock() -> None:
        await clock.sleep(0)

        recorder.labels.append("clock")

    async def nap_on_the_loop() -> None:
        await asyncio.sleep(0)

        recorder.labels.append("loop")

    clock_task = asyncio.create_task(nap_on_the_clock())

    loop_task = asyncio.create_task(nap_on_the_loop())

    await settle_task(clock_task)

    await settle_task(loop_task)

    assert recorder.labels == ["clock", "loop"]


async def test_negative_sleep_raises_and_registers_no_waiter(clock: FakeClock) -> None:
    """A refused sleep leaves nothing behind for a later advance to wake."""
    with pytest.raises(ValueError, match=ANY_NON_EMPTY_MESSAGE):
        await clock.sleep(-0.5)

    assert pending_count_of(clock) == 0

    assert clock.now() == START


async def test_pending_count_tracks_timers_and_sleepers(clock: FakeClock) -> None:
    """The pending count rises with every timer and sleeper and falls back to zero."""
    assert pending_count_of(clock) == 0

    clock.call_at(START + timedelta(seconds=1), do_nothing)

    clock.call_at(START + timedelta(seconds=2), do_nothing)

    assert pending_count_of(clock) == 2

    sleeper_task = asyncio.create_task(clock.sleep(3.0))

    await let_loop_run()

    assert pending_count_of(clock) == 3

    await clock.advance(5.0)

    await settle_task(sleeper_task)

    assert pending_count_of(clock) == 0


async def test_a_cancelled_timer_is_no_longer_pending(clock: FakeClock) -> None:
    """Work that can never run is not waiting work, or nothing could tell when a run is over."""
    assert pending_count_of(clock) == 0

    kept_handle = clock.call_at(START + timedelta(seconds=1), do_nothing)

    cancelled_handle = clock.call_at(START + timedelta(seconds=2), do_nothing)

    assert pending_count_of(clock) == 2

    cancelled_handle.cancel()

    assert pending_count_of(clock) == 1

    kept_handle.cancel()

    assert pending_count_of(clock) == 0


async def test_cancelling_a_waiter_from_outside_is_not_a_timeout(clock: FakeClock) -> None:
    """A waiter cancelled by someone else stays cancelled: a cancel must not read as a timeout."""
    inner_task = asyncio.create_task(clock.sleep(100.0))

    waiter_task = asyncio.create_task(clock.wait_for(inner_task, 50.0))

    await let_loop_run()

    waiter_task.cancel()

    await let_loop_run()

    assert waiter_task.cancelled()

    await settle_task(inner_task)

    assert inner_task.cancelled()


async def test_run_until_idle_finishes_ready_work_without_moving_time(clock: FakeClock) -> None:
    """Draining the loop runs what is ready, moves no time and fires nothing that is not due."""
    recorder = CallbackRecorder()

    async def nap_for_zero() -> None:
        await clock.sleep(0)

        recorder.labels.append("woke")

    napper_task = asyncio.create_task(nap_for_zero())

    clock.call_at(START + timedelta(seconds=1), recorder.make_callback("not due yet"))

    await clock.run_until_idle()

    assert recorder.labels == ["woke"]

    assert clock.now() == START

    await settle_task(napper_task)


async def test_a_callback_cancelled_by_an_earlier_callback_never_fires(clock: FakeClock) -> None:
    """A handle cancelled from inside another callback, mid-advance, still never runs."""
    recorder = CallbackRecorder()

    later_handle = clock.call_at(START + timedelta(seconds=2), recorder.make_callback("later"))

    def cancel_the_later_one() -> None:
        recorder.labels.append("canceller")

        later_handle.cancel()

    clock.call_at(START + timedelta(seconds=1), cancel_the_later_one)

    await clock.advance(5.0)

    assert recorder.labels == ["canceller"]


async def test_a_callback_cancelled_at_the_same_due_time_never_fires(clock: FakeClock) -> None:
    """A handle already due, cancelled by a sibling due at the same instant, still never runs."""
    recorder = CallbackRecorder()

    due_moment = START + timedelta(seconds=1)

    sibling_handle_holder: list[TimerHandle] = []

    def cancel_the_sibling() -> None:
        recorder.labels.append("canceller")

        held_handle = sibling_handle_holder[0]

        held_handle.cancel()

    clock.call_at(due_moment, cancel_the_sibling)

    sibling_handle = clock.call_at(due_moment, recorder.make_callback("sibling"))

    sibling_handle_holder.append(sibling_handle)

    await clock.advance(2.0)

    assert recorder.labels == ["canceller"]


async def test_a_callback_already_due_can_still_be_cancelled(clock: FakeClock) -> None:
    """A handle whose time passed before it was cancelled is still never called."""
    recorder = CallbackRecorder()

    already_passed = START - timedelta(seconds=1)

    handle = clock.call_at(already_passed, recorder.make_callback("overdue"))

    handle.cancel()

    await clock.advance(1.0)

    assert recorder.labels == []


async def test_cancelling_a_sleeping_task_leaves_later_advances_working(clock: FakeClock) -> None:
    """A task cancelled while it sleeps does not break the advance that would have woken it."""
    recorder = CallbackRecorder()

    sleeper_task = asyncio.create_task(clock.sleep(1.0))

    await let_loop_run()

    sleeper_task.cancel()

    await let_loop_run()

    clock.call_at(START + timedelta(seconds=1), recorder.make_callback("timer"))

    await clock.advance(2.0)

    assert recorder.labels == ["timer"]

    assert sleeper_task.cancelled()

    assert clock.now() == START + timedelta(seconds=2)


async def test_a_sleeper_cancelled_without_a_loop_pass_does_not_break_the_next_advance(
    clock: FakeClock,
) -> None:
    """Cancelling and advancing with nothing in between still leaves the advance able to run."""
    recorder = CallbackRecorder()

    sleeper_task = asyncio.create_task(clock.sleep(1.0))

    await let_loop_run()

    clock.call_at(START + timedelta(seconds=1), recorder.make_callback("timer"))

    sleeper_task.cancel()

    await clock.advance(2.0)

    assert recorder.labels == ["timer"]

    assert sleeper_task.cancelled()

    assert clock.now() == START + timedelta(seconds=2)


async def test_a_raising_callback_stops_the_advance_at_its_due_time(clock: FakeClock) -> None:
    """The failure comes out of advance, and the clock is left reading that timer's due time."""
    recorder = CallbackRecorder()

    first_due = START + timedelta(seconds=1)

    failing_due = START + timedelta(seconds=2)

    last_due = START + timedelta(seconds=3)

    def raise_boom() -> None:
        boom = BoomError("the callback failed")

        raise boom

    clock.call_at(first_due, recorder.make_callback("first"))

    clock.call_at(failing_due, raise_boom)

    clock.call_at(last_due, recorder.make_callback("last"))

    with pytest.raises(BoomError):
        await clock.advance(10.0)

    assert recorder.labels == ["first"]

    assert clock.now() == failing_due


async def test_wait_for_times_out_exactly_at_its_deadline_and_not_a_tick_before(
    clock: FakeClock,
) -> None:
    """One microsecond short of the budget nothing has happened; at the budget it times out."""
    inner_task = asyncio.create_task(clock.sleep(100.0))

    waiter_task = asyncio.create_task(clock.wait_for(inner_task, 1.0))

    await let_loop_run()

    deadline = START + timedelta(seconds=1)

    await advance_to(clock, deadline - ONE_TICK)

    await let_loop_run()

    assert not waiter_task.done()

    assert not inner_task.done()

    await advance_to(clock, deadline)

    await settle_task(waiter_task)

    await settle_task(inner_task)

    with pytest.raises(TimeoutError):
        waiter_task.result()

    assert inner_task.cancelled()


async def test_wait_for_does_not_fire_its_deadline_after_the_work_finishes(
    clock: FakeClock,
) -> None:
    """A budget that was never spent leaves nothing behind to go off in a later advance."""

    async def nap_and_answer() -> str:
        await clock.sleep(1.0)

        answer = "answered"

        return answer

    waiter_task = asyncio.create_task(clock.wait_for(nap_and_answer(), 2.0))

    await let_loop_run()

    await clock.advance(1.0)

    await settle_task(waiter_task)

    assert waiter_task.result() == "answered"

    await clock.advance(10.0)

    assert clock.now() == START + timedelta(seconds=11)


@given(
    st.lists(
        st.integers(min_value=0, max_value=MAX_PROPERTY_DELAY_SECONDS),
        max_size=MAX_PROPERTY_TIMERS,
    )
)
async def test_any_set_of_timers_fires_sorted_by_delay_then_registration(
    delays: list[int],
) -> None:
    """For any set of timers, one advance past them all fires them sorted by delay then order."""
    property_clock = FakeClock(START)

    fired_pairs: list[tuple[int, int]] = []

    expected_pairs: list[tuple[int, int]] = []

    for registration_index in range(len(delays)):
        one_delay = delays[registration_index]

        due_moment = START + timedelta(seconds=one_delay)

        one_callback = make_pair_recorder(fired_pairs, one_delay, registration_index)

        property_clock.call_at(due_moment, one_callback)

        one_pair = (one_delay, registration_index)

        expected_pairs.append(one_pair)

    expected_order = sorted(expected_pairs)

    await property_clock.advance(PROPERTY_WINDOW_SECONDS)

    assert fired_pairs == expected_order


def test_a_naive_start_is_refused() -> None:
    """A start with no offset names no instant, so the clock refuses it rather than guessing.

    A start in another zone is normalised instead, because it does name an instant. The asymmetry
    is the point: guessing that a naive value means UTC would read the host's idea of time into a
    clock whose whole purpose is to have none.
    """
    naive_start = datetime(2026, 1, 1, 12, 0)

    with pytest.raises(ValueError, match="naive"):
        FakeClock(naive_start)


async def test_settling_drains_a_callback_that_keeps_requeueing_itself() -> None:
    """The drain loops while the loop still has work ready, rather than yielding once and moving on.

    A self-requeueing callback is the shape that distinguishes the two: each pass leaves something
    ready the moment the yield returns, so a drain that yields once settles nothing and a drain that
    loops settles all of it. A chain queued from a timer does not test this, because the advance's
    own outer loop drains again after each firing and would hide a one-pass drain.
    """
    drain_clock = FakeClock(START)

    recorder = CallbackRecorder()

    remaining_links = [DRAIN_CHAIN_LENGTH]

    def requeue_until_done() -> None:
        running_loop = asyncio.get_running_loop()

        links_left = remaining_links[0]

        if links_left == 0:
            return

        remaining_links[0] = links_left - 1

        one_label = f"link-{links_left}"

        recorder.make_callback(one_label)()

        running_loop.call_soon(requeue_until_done)

    running_loop = asyncio.get_running_loop()

    running_loop.call_soon(requeue_until_done)

    await drain_clock.run_until_idle()

    assert recorder.labels == ["link-3", "link-2", "link-1"]

    assert drain_clock.now() == START


async def test_a_timer_time_in_another_zone_does_not_leak_into_the_clock() -> None:
    """A callback must see ``now`` in UTC even when its timer was registered at another offset.

    The due time goes straight into ``now`` when a timer fires, so an instant kept at its original
    offset would make ``now`` return that offset for as long as the callback ran, against the port's
    promise. It was invisible because an advance assigns its own target at the end, so the wrong
    offset vanished the moment the callback returned.
    """
    zone_clock = FakeClock(START)

    readings: list[datetime] = []

    def read_the_clock() -> None:
        readings.append(zone_clock.now())

    two_hours_ahead = timezone(timedelta(hours=2))

    same_instant_elsewhere = (START + timedelta(seconds=1)).astimezone(two_hours_ahead)

    zone_clock.call_at(same_instant_elsewhere, read_the_clock)

    await zone_clock.advance(5)

    assert len(readings) == 1

    reading_offset = readings[0].utcoffset()

    assert reading_offset == timedelta(0)

    assert readings[0] == START + timedelta(seconds=1)


def test_a_naive_timer_time_is_refused_at_the_call_site() -> None:
    """A naive instant is refused where it was passed, not deep inside a later advance.

    Before this was checked, a naive ``when`` was stored and then raised ``TypeError`` out of the
    comparison inside ``advance``, a long way from the code that caused it. The real clock refuses
    one immediately, so the fake does too.
    """
    naive_clock = FakeClock(START)

    naive_when = datetime(2026, 1, 1, 12, 0, 1)

    with pytest.raises(ValueError, match="naive"):
        naive_clock.call_at(naive_when, do_nothing)

    assert naive_clock.pending_count() == 0


async def test_work_that_finishes_exactly_on_the_budget_times_out() -> None:
    """A budget of n seconds means finishing strictly inside n, so landing on the deadline loses.

    The deadline timer is registered before the work starts, so at a tie it holds the earlier
    registration and the merged ordering runs it first. That is a choice, not an accident, and
    without this test a later change could flip it silently.
    """
    tie_clock = FakeClock(START)

    async def nap_then_answer() -> str:
        await tie_clock.sleep(1)

        answer = "done"

        return answer

    waiter_task = asyncio.create_task(tie_clock.wait_for(nap_then_answer(), 1))

    await let_loop_run()

    await tie_clock.advance(1)

    await settle_task(waiter_task)

    assert waiter_task.done()

    with pytest.raises(TimeoutError):
        waiter_task.result()


def test_the_fake_clock_signatures_satisfy_the_clock_protocol() -> None:
    """Binding the adapter to a ``Clock``-typed name makes pyright check its method signatures.

    ``isinstance`` against a runtime-checkable Protocol only looks for attribute names, so an
    adapter whose ``now`` took an argument would pass it. This binding is what turns the gate's
    type check into a real check of the signatures.
    """
    typed_clock: Clock = FakeClock(START)

    reading = typed_clock.now()

    assert reading == START


async def test_two_advances_on_one_clock_run_one_after_the_other() -> None:
    """Two advances must serialise, because two overlapping drains never finish at all.

    Each drain's own pending yield is the other's ready callback, so neither ever sees an empty
    queue. Measured before the lock, two advances on one clock sat at a ready count of exactly one
    for two thousand passes each, fired nothing, and left virtual time where it started. Nothing
    bounds that: the gate has no test timeout, so it would hang with no output.
    """
    shared_clock = FakeClock(START)

    recorder = CallbackRecorder()

    shared_clock.call_at(START + timedelta(seconds=1), recorder.make_callback("timer"))

    left_advance = asyncio.create_task(shared_clock.advance(5))

    right_advance = asyncio.create_task(shared_clock.advance(5))

    finished, still_running = await asyncio.wait(
        [left_advance, right_advance], timeout=ADVANCE_BACKSTOP_SECONDS
    )

    for one_task in still_running:
        one_task.cancel()

    assert len(still_running) == 0

    assert len(finished) == 2

    assert recorder.labels == ["timer"]

    assert shared_clock.now() == START + timedelta(seconds=10)


async def test_a_second_clock_advancing_on_one_loop_is_refused() -> None:
    """Two clocks draining one event loop are told so, rather than left to hang.

    A per-clock lock cannot cover this case: two unrelated clocks deadlock each other exactly as
    one clock's two advances did. There is no sensible interleaving of two drains, so the second
    caller gets an error. A loud failure is worth more than an unbounded wait.
    """
    first_clock = FakeClock(START)

    second_clock = FakeClock(START)

    def advance_the_other_clock() -> None:
        nested = asyncio.create_task(second_clock.advance(1))

        nested.add_done_callback(_remember_the_outcome)

    first_clock.call_at(START + timedelta(seconds=1), advance_the_other_clock)

    await first_clock.advance(2)

    await let_loop_run()

    assert len(NESTED_OUTCOMES) == 1

    nested_error = NESTED_OUTCOMES[0]

    assert isinstance(nested_error, RuntimeError)

    NESTED_OUTCOMES.clear()


async def test_a_timer_whose_time_has_already_passed_still_counts_as_pending(
    clock: FakeClock,
) -> None:
    """Work that is due and has not run is still waiting work, or nothing can tell a run is over.

    The count is how a caller knows there is nothing left to do. A count that only looks ahead
    reads zero while an overdue callback is still sitting on the clock waiting to be fired.
    """
    already_passed = START - timedelta(seconds=1)

    clock.call_at(already_passed, do_nothing)

    assert pending_count_of(clock) == 1

    clock.call_at(START, do_nothing)

    assert pending_count_of(clock) == 2

    await clock.advance(0)

    assert pending_count_of(clock) == 0


async def test_a_cancelled_sleeper_leaves_no_wake_up_on_the_clock(clock: FakeClock) -> None:
    """A cancelled sleeper's wake-up comes off the clock, or it never reads as idle again.

    Nothing will ever wake that sleeper, so a timer left behind for it is work that cannot run and
    would hold the pending count above zero for the rest of the run.
    """
    sleeper_task = asyncio.create_task(clock.sleep(1.0))

    await let_loop_run()

    assert pending_count_of(clock) == 1

    sleeper_task.cancel()

    await let_loop_run()

    assert sleeper_task.cancelled()

    assert pending_count_of(clock) == 0


async def test_a_finished_wait_for_leaves_no_deadline_on_the_clock(clock: FakeClock) -> None:
    """An unspent budget comes off the clock, or every later advance carries a dead timer."""

    async def answer_at_once() -> str:
        answer = "answered"

        return answer

    returned_value = await clock.wait_for(answer_at_once(), 5.0)

    assert returned_value == "answered"

    assert pending_count_of(clock) == 0


async def test_a_wait_for_cancelled_from_outside_leaves_no_deadline_on_the_clock(
    clock: FakeClock,
) -> None:
    """A cancel is the third way out of wait_for, and it has to clear the budget's timer too.

    The timeout path takes its own timer off the clock by firing it and the happy path cancels it.
    A waiter cancelled by someone else takes neither route, so only a cancel on every way out
    leaves the clock clean.
    """
    inner_task = asyncio.create_task(clock.sleep(100.0))

    waiter_task = asyncio.create_task(clock.wait_for(inner_task, 50.0))

    await let_loop_run()

    assert pending_count_of(clock) == 2

    waiter_task.cancel()

    await let_loop_run()

    await settle_task(inner_task)

    assert waiter_task.cancelled()

    assert pending_count_of(clock) == 0


async def test_a_callback_that_raises_does_not_stay_pending(clock: FakeClock) -> None:
    """A timer that has run comes off the clock first, so a failure cannot make it run twice.

    The exception leaves the advance, so anything done after the callback is never reached. Taking
    the timer off before calling it is what stops a later advance from firing the same callback
    again.
    """
    recorder = CallbackRecorder()

    def raise_boom() -> None:
        recorder.labels.append("boom")

        boom = BoomError("the callback failed")

        raise boom

    clock.call_at(START + timedelta(seconds=1), raise_boom)

    with pytest.raises(BoomError):
        await clock.advance(2.0)

    assert recorder.labels == ["boom"]

    assert pending_count_of(clock) == 0

    await clock.advance(1.0)

    assert recorder.labels == ["boom"]


async def test_run_until_idle_fires_what_is_already_due(clock: FakeClock) -> None:
    """Settling runs overdue work, or the clock reads as idle with work still waiting on it.

    Draining the event loop alone is not enough: a timer due at or before the current instant is
    ready, and run_until_idle is the one call that promises to finish everything that is ready.
    """
    recorder = CallbackRecorder()

    clock.call_at(START - timedelta(seconds=1), recorder.make_callback("overdue"))

    clock.call_at(START, recorder.make_callback("due now"))

    await clock.run_until_idle()

    assert recorder.labels == ["overdue", "due now"]

    assert clock.now() == START

    assert pending_count_of(clock) == 0


@pytest.mark.anyio
async def test_next_due_at_is_none_when_nothing_is_pending() -> None:
    """A clock with no timers has nothing to jump to, and must say so rather than guess."""
    clock = FakeClock(START)

    assert clock.next_due_at() is None


@pytest.mark.anyio
async def test_next_due_at_names_the_only_pending_timer() -> None:
    """One timer is the earliest timer."""
    clock = FakeClock(START)

    due = START + timedelta(seconds=30)

    clock.call_at(due, lambda: None)

    assert clock.next_due_at() == due


@pytest.mark.anyio
async def test_next_due_at_finds_the_earliest_whichever_order_they_were_set() -> None:
    """The earliest timer has to win even when it was registered last.

    This is the whole point of the method: a driver jumps to it to avoid stepping through virtual
    seconds, and jumping past a timer would fire things out of order.
    """
    later = START + timedelta(seconds=90)

    sooner = START + timedelta(seconds=5)

    registered_late = FakeClock(START)

    registered_late.call_at(later, lambda: None)

    registered_late.call_at(sooner, lambda: None)

    assert registered_late.next_due_at() == sooner

    registered_early = FakeClock(START)

    registered_early.call_at(sooner, lambda: None)

    registered_early.call_at(later, lambda: None)

    assert registered_early.next_due_at() == sooner


@pytest.mark.anyio
async def test_next_due_at_forgets_a_cancelled_timer() -> None:
    """A cancelled timer must not hold a driver at an instant nothing will happen at."""
    clock = FakeClock(START)

    sooner = START + timedelta(seconds=5)

    later = START + timedelta(seconds=50)

    handle = clock.call_at(sooner, lambda: None)

    clock.call_at(later, lambda: None)

    handle.cancel()

    assert clock.next_due_at() == later
