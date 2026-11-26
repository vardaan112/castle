"""Hold the backlog benchmark to the claims it is published under.

A benchmark nobody tests is a number nobody should believe. These are the properties that make the
table mean what `docs/benchmark.md` says it means: both columns answer every question, the serial
column really is serial, and the parallel column is never the slower of the two.
"""

import sys

import pytest

from chatagent.sim.bench import (
    BACKLOG_SIZES,
    MIXED_SHAPE_NAME,
    PARALLEL_GLOBAL_CAP,
    QUICK_SHAPE_NAME,
    SERIAL_CAP,
    UNLIMITED_PER_CHAT,
    WORKER_ENDED_NAMES,
    WORKER_STARTED_NAME,
    BacklogComparison,
    BacklogResult,
    compare_backlog,
    mixed_backlog,
    quick_backlog,
    run_backlog,
    run_every_backlog,
)
from chatagent.sim.bench_report import (
    EXIT_OK,
    main,
    parse_arguments,
    render_chart,
    render_report,
    render_table,
)
from tests.unit.domain.test_events import union_member_names_of_event


def await_nothing(one_size: int) -> BacklogComparison:
    """Return a comparison built from two fixed times, for the renderers alone.

    The chart tests are about rendering, not about scheduling, so they build their rows rather
    than run a backlog for them: the extreme ratio one of them needs is the mixed table's own
    2.6s against 176.6s, and running sixteen questions to get it would be slow and indirect.

    Args:
        one_size: Which of the two fixed rows to return, 1 or 16.

    Returns:
        The comparison.
    """
    serial_seconds = 2.6

    parallel_seconds = 2.6

    if one_size == 16:
        serial_seconds = 176.6

        parallel_seconds = 36.6

    serial = BacklogResult(
        question_count=one_size,
        per_chat_cap=SERIAL_CAP,
        global_cap=SERIAL_CAP,
        answers=one_size,
        last_answer_seconds=serial_seconds,
        first_answer_seconds=2.6,
        peak_concurrent=1,
    )

    parallel = BacklogResult(
        question_count=one_size,
        per_chat_cap=UNLIMITED_PER_CHAT,
        global_cap=PARALLEL_GLOBAL_CAP,
        answers=one_size,
        last_answer_seconds=parallel_seconds,
        first_answer_seconds=2.6,
        peak_concurrent=1,
    )

    built = BacklogComparison(
        question_count=one_size,
        serial=serial,
        parallel=parallel,
        speedup=serial_seconds / parallel_seconds,
    )

    return built


HEAD_OF_LINE_SIZE = 8
"""Deep enough that a serial agent has queued several questions behind a medium one."""


def test_a_quick_backlog_asks_about_a_different_ticker_each_time() -> None:
    """Two questions about one ticker would share a cache entry and not pay their own fetch."""
    questions = quick_backlog(16)

    assert len(questions) == 16

    assert len(set(questions)) == 16


def test_a_mixed_backlog_alternates_the_two_costs() -> None:
    """The shape is the whole point of the mixed table, so it is asserted rather than assumed."""
    questions = mixed_backlog(4)

    assert "price" in questions[0]

    assert "do today" in questions[1]

    assert "price" in questions[2]

    assert "do today" in questions[3]


async def test_every_question_in_a_backlog_is_answered_both_ways() -> None:
    """A column that quietly dropped a question would report a flattering time."""
    questions = quick_backlog(4)

    serial = await run_backlog(questions, SERIAL_CAP, SERIAL_CAP)

    parallel = await run_backlog(questions, UNLIMITED_PER_CHAT, PARALLEL_GLOBAL_CAP)

    assert serial.answers == 4

    assert parallel.answers == 4


async def test_the_serial_baseline_never_runs_two_workers_at_once() -> None:
    """It is called serial because both caps are one, and this is what checks that it is."""
    questions = mixed_backlog(HEAD_OF_LINE_SIZE)

    serial = await run_backlog(questions, SERIAL_CAP, SERIAL_CAP)

    assert serial.peak_concurrent == 1


async def test_running_questions_at_once_is_never_slower() -> None:
    """The claim the whole document rests on, at every size and in both shapes."""
    for one_size in BACKLOG_SIZES:
        quick_comparison = await compare_backlog(quick_backlog(one_size))

        assert quick_comparison.speedup >= 1.0, f"all quick, n={one_size}"

        mixed_comparison = await compare_backlog(mixed_backlog(one_size))

        assert mixed_comparison.speedup >= 1.0, f"mixed, n={one_size}"


async def test_a_single_question_costs_the_same_either_way() -> None:
    """Parallelism should cost nothing when there is nothing to overlap."""
    comparison = await compare_backlog(quick_backlog(1))

    assert comparison.serial.last_answer_seconds == comparison.parallel.last_answer_seconds


async def test_a_mixed_backlog_shows_head_of_line_blocking() -> None:
    """The regime the design is for: a medium question must not hold up the quick ones behind it."""
    comparison = await compare_backlog(mixed_backlog(HEAD_OF_LINE_SIZE))

    assert comparison.speedup > 2.0, (
        "a serial agent should be far behind on a backlog that alternates a two-second question "
        "with a twenty-second one"
    )


async def test_the_first_answer_does_not_wait_for_the_backlog() -> None:
    """Whoever asked first is answered first, however much arrived behind them."""
    comparison = await compare_backlog(mixed_backlog(HEAD_OF_LINE_SIZE))

    assert comparison.parallel.first_answer_seconds < comparison.parallel.last_answer_seconds


async def test_the_report_names_both_shapes_and_every_size() -> None:
    """A table missing a row is a table a reader would draw the wrong curve from."""
    results = await run_every_backlog()

    assert sorted(results) == sorted((QUICK_SHAPE_NAME, MIXED_SHAPE_NAME))

    for one_name in results:
        assert len(results[one_name]) == len(BACKLOG_SIZES)


async def test_the_rendered_report_carries_the_figures_and_the_caveats() -> None:
    """What `make bench` writes is what a reader sees, so its shape is asserted."""
    report = await render_report()

    assert "# Backlog benchmark" in report

    assert QUICK_SHAPE_NAME in report

    assert MIXED_SHAPE_NAME in report

    assert "simulated" in report

    assert "| questions |" in report

    assert "x |" in report


async def test_a_table_and_a_chart_render_from_one_shape() -> None:
    """Both renderers, on real rows rather than made-up ones."""
    rows: list[BacklogComparison] = []

    for one_size in (1, 2):
        rows.append(await compare_backlog(quick_backlog(one_size)))

    table = render_table(rows)

    assert table.count("\n") == 3

    chart = render_chart(rows)

    assert "lower is better" in chart

    assert "#" in chart

    assert "serial" in chart

    assert "parallel" in chart


def test_a_chart_of_no_rows_is_empty_rather_than_a_fence_around_nothing() -> None:
    """An empty table should not render a chart frame with no bars in it."""
    chart = render_chart([])

    assert chart == ""


def test_the_shortest_run_in_a_shape_still_draws_a_bar() -> None:
    """A bar that rounded to nothing would read as a missing row rather than a fast one."""
    rows: list[BacklogComparison] = []

    for one_size in (1, 16):
        rows.append(await_nothing(one_size))

    chart = render_chart(rows)

    for one_line in chart.splitlines():
        if "serial" in one_line or "parallel" in one_line:
            assert "#" in one_line, one_line


def test_the_command_line_takes_no_options() -> None:
    """It prints one report and takes nothing, so an argument is a mistake worth reporting."""
    options = parse_arguments(())

    assert options is not None

    with pytest.raises(SystemExit):
        parse_arguments(("--unexpected",))


def test_main_prints_the_report_and_succeeds(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """What `make bench` redirects into a file is what this prints.

    `sys.argv` is replaced because under pytest it holds pytest's own arguments, and this command
    rejects arguments it does not know.
    """
    monkeypatch.setattr(sys, "argv", ["bench"])

    code = main()

    assert code == EXIT_OK

    printed = capsys.readouterr().out

    assert "# Backlog benchmark" in printed

    assert MIXED_SHAPE_NAME in printed


def test_the_peak_counter_names_real_event_classes() -> None:
    """The counter matches event classes by name, so the names must be real ones.

    `sim/bench.py` cannot import the events: that would put `ports.event_store` on the path from a
    command line and break the contract that only the actor appends events. Matching by string is
    the way round it, and a typo in one of those strings would silently count nothing, so the
    strings are held to the classes here, where importing them is free.
    """
    every_name = [WORKER_STARTED_NAME]

    for one_name in WORKER_ENDED_NAMES:
        every_name.append(one_name)

    union_names = union_member_names_of_event()

    for one_name in every_name:
        assert one_name in union_names, f"{one_name} is not an event class"
