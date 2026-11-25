"""The guard that fails a test which orphans an asyncio task, checked against a planted orphan."""

import asyncio
import logging
import pathlib
import subprocess
import sys

import pytest

from tests.orphan_tasks import (
    ASYNCIO_LOGGER_NAME,
    LoopReportRecorder,
    drain_reports,
    failure_message_for,
    install_recorder,
    item_ran_on_an_event_loop,
    remove_recorder,
)

PLANTED_CONFTEST_SOURCE = """from tests.orphan_tasks import fail_on_unretrieved_task_exception

__all__ = ["fail_on_unretrieved_task_exception"]
"""

PLANTED_TEST_SOURCE = """import asyncio


async def explode() -> None:
    raise RuntimeError("planted orphan failure")


async def test_drops_a_task_that_raises() -> None:
    asyncio.get_running_loop().create_task(explode())

    await asyncio.sleep(0)

    await asyncio.sleep(0)
"""

PLANTED_CYCLE_TEST_SOURCE = """import asyncio


async def explode() -> None:
    raise RuntimeError("planted orphan failure")


async def test_drops_a_task_that_raises_inside_a_cycle() -> None:
    holder = {}

    holder["task"] = asyncio.get_running_loop().create_task(explode())

    holder["itself"] = holder

    del holder

    await asyncio.sleep(0)

    await asyncio.sleep(0)
"""

UNGUARDED_CONFTEST_SOURCE = ""

EXPECTED_ORPHAN_FRAGMENT = "Task exception was never retrieved"

PYTEST_SUCCESS_CODE = 0

A_REPORT = "Task exception was never retrieved"

ANOTHER_REPORT = "Task was destroyed but it is pending"

NO_GARBAGE_COLLECTION = False


def repository_root() -> pathlib.Path:
    """Return the checkout this test is running out of."""
    this_file = pathlib.Path(__file__).resolve()

    root = this_file.parents[2]

    return root


def run_pytest_in(directory: pathlib.Path) -> subprocess.CompletedProcess[str]:
    """Run a fresh pytest over one throwaway directory and return what it reported.

    The run is given its own rootdir, so this repository's own addopts, coverage and timeout do not
    apply to it, and ``asyncio_mode`` is passed explicitly because the planted test is a coroutine.

    Args:
        directory: The directory holding the planted conftest and the planted test.

    Returns:
        The finished subprocess, with its output captured.
    """
    command = [
        sys.executable,
        "-m",
        "pytest",
        str(directory),
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        "-o",
        "asyncio_mode=auto",
        "-q",
    ]

    environment = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": str(repository_root()),
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    finished = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(directory),
        check=False,
    )

    return finished


def plant_orphan_test(
    directory: pathlib.Path, conftest_source: str, test_source: str = PLANTED_TEST_SOURCE
) -> None:
    """Write a test that drops a failing task, beside the conftest to run it under.

    Args:
        directory: Where to write the two files.
        conftest_source: The conftest the planted run gets, which either installs the guard or
            installs nothing.
        test_source: Which planted test to write, dropping the task outright or inside a cycle.
    """
    conftest_path = directory / "conftest.py"

    conftest_path.write_text(conftest_source, encoding="utf-8")

    test_path = directory / "test_planted_orphan.py"

    test_path.write_text(test_source, encoding="utf-8")


def clear_installed_recorders() -> None:
    """Throw away what every installed recorder has heard.

    One test below emits a report of its own on the asyncio logger, which the autouse guard is
    listening to, so it would fail that test at teardown for a report the test planted on purpose.
    This is the only place that reaches into the guard, and it reaches in to undo a deliberate
    plant rather than to excuse a real one.
    """
    asyncio_logger = logging.getLogger(ASYNCIO_LOGGER_NAME)

    for one_handler in asyncio_logger.handlers:
        if isinstance(one_handler, LoopReportRecorder):
            one_handler.reports.clear()


def test_an_orphaned_task_exception_passes_without_the_guard(tmp_path: pathlib.Path) -> None:
    """The hole this guard closes: a dropped failing task is green on its own.

    This is the control. ``filterwarnings = ["error"]`` cannot catch it, because asyncio reports an
    unretrieved task exception through ``loop.call_exception_handler``, which logs rather than
    warns, so without the guard the run exits 0 and says nothing.
    """
    planted_directory = tmp_path / "unguarded"

    planted_directory.mkdir()

    plant_orphan_test(planted_directory, UNGUARDED_CONFTEST_SOURCE)

    finished = run_pytest_in(planted_directory)

    failure_message = (
        f"a dropped failing task was expected to pass without the guard, and the planted run "
        f"exited {finished.returncode}: {finished.stdout}"
    )

    assert finished.returncode == PYTEST_SUCCESS_CODE, failure_message


def test_an_orphaned_task_exception_fails_the_test_under_the_guard(
    tmp_path: pathlib.Path,
) -> None:
    """The guard's whole point: the same planted test now fails, naming what the loop reported."""
    planted_directory = tmp_path / "guarded"

    planted_directory.mkdir()

    plant_orphan_test(planted_directory, PLANTED_CONFTEST_SOURCE)

    finished = run_pytest_in(planted_directory)

    reported_output = finished.stdout + finished.stderr

    status_failure = (
        f"the planted orphan was expected to fail under the guard, and the run exited "
        f"{finished.returncode}: {reported_output}"
    )

    assert finished.returncode != PYTEST_SUCCESS_CODE, status_failure

    fragment_failure = (
        f"the guard failed the planted orphan without saying what the loop reported: "
        f"{reported_output}"
    )

    assert EXPECTED_ORPHAN_FRAGMENT in reported_output, fragment_failure


def test_an_orphan_held_in_a_reference_cycle_is_caught_as_well(tmp_path: pathlib.Path) -> None:
    """The collection in the guard's teardown is load-bearing, and this is what proves it.

    A task dropped outright is destroyed by reference counting, which reports it before the guard
    even looks. A task held in a cycle is not: nothing destroys it until the collector runs, so
    without the ``gc.collect()`` in ``drain_reports`` the report arrives during some later test, or
    never. Measured: with that collection disabled this planted run exits 0.
    """
    planted_directory = tmp_path / "cyclic"

    planted_directory.mkdir()

    plant_orphan_test(planted_directory, PLANTED_CONFTEST_SOURCE, PLANTED_CYCLE_TEST_SOURCE)

    finished = run_pytest_in(planted_directory)

    reported_output = finished.stdout + finished.stderr

    status_failure = (
        f"an orphan held in a reference cycle was expected to fail under the guard, and the run "
        f"exited {finished.returncode}: {reported_output}"
    )

    assert finished.returncode != PYTEST_SUCCESS_CODE, status_failure

    fragment_failure = (
        f"the guard failed the cyclic orphan without saying what the loop reported: "
        f"{reported_output}"
    )

    assert EXPECTED_ORPHAN_FRAGMENT in reported_output, fragment_failure


async def test_a_cancelled_task_does_not_trip_the_guard() -> None:
    """A task cancelled and awaited is the ordinary case all over this suite, and must stay green.

    The guard is autouse, so this test is its own assertion: if cancelling tripped it, this test
    would fail at teardown.
    """

    async def wait_for_ever() -> None:
        await asyncio.sleep(3600)

    running_task = asyncio.get_running_loop().create_task(wait_for_ever())

    await asyncio.sleep(0)

    running_task.cancel()

    cancellation_was_seen = False

    try:
        await running_task
    except asyncio.CancelledError:
        cancellation_was_seen = True

    assert cancellation_was_seen


def test_the_recorder_keeps_an_error_and_drops_a_warning() -> None:
    """Only the loop's own error reports count, so a warning line is not a failure."""
    recorder = LoopReportRecorder()

    asyncio_logger = logging.getLogger(ASYNCIO_LOGGER_NAME)

    no_arguments: tuple[object, ...] = ()

    error_record = asyncio_logger.makeRecord(
        ASYNCIO_LOGGER_NAME, logging.ERROR, "x", 1, A_REPORT, no_arguments, None
    )

    warning_record = asyncio_logger.makeRecord(
        ASYNCIO_LOGGER_NAME, logging.WARNING, "x", 1, "slow callback", no_arguments, None
    )

    recorder.emit(error_record)

    recorder.emit(warning_record)

    assert recorder.reports == [A_REPORT]


def test_an_installed_recorder_hears_the_asyncio_logger_and_a_removed_one_does_not() -> None:
    """The install and the remove are what scope one recorder to one test."""
    recorder = install_recorder()

    asyncio_logger = logging.getLogger(ASYNCIO_LOGGER_NAME)

    asyncio_logger.error(A_REPORT)

    remove_recorder(recorder)

    asyncio_logger.error(ANOTHER_REPORT)

    clear_installed_recorders()

    drained = drain_reports(recorder, NO_GARBAGE_COLLECTION)

    assert drained == [A_REPORT]


def test_the_failure_message_names_every_report() -> None:
    """The reader of a failure needs the loop's own words, not a count."""
    message = failure_message_for([A_REPORT, ANOTHER_REPORT])

    assert A_REPORT in message

    assert ANOTHER_REPORT in message

    assert "2 unretrieved task error(s)" in message


def test_a_synchronous_test_is_not_worth_collecting_garbage_for(
    request: pytest.FixtureRequest,
) -> None:
    """A test with no event loop cannot orphan a task, so the guard skips the collection."""
    collect_garbage = item_ran_on_an_event_loop(request.node)

    assert collect_garbage is False


async def test_an_asynchronous_test_is_worth_collecting_garbage_for(
    request: pytest.FixtureRequest,
) -> None:
    """A coroutine test ran on a loop, so the guard forces a collection before it reads reports."""
    collect_garbage = item_ran_on_an_event_loop(request.node)

    assert collect_garbage is True
