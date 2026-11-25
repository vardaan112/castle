"""Fails a test that leaves the event loop with something to report about an asyncio task.

An orphaned task's exception is reported through ``loop.call_exception_handler``, which logs on the
``asyncio`` logger; it is not a warning, so ``filterwarnings = ["error"]`` never sees it. This
module records those reports around every test and fails the test that caused one.
"""

import gc
import logging
from collections.abc import Iterator

import pytest

ASYNCIO_LOGGER_NAME = "asyncio"

ASYNCIO_MARKER_NAME = "asyncio"

NO_REPORTS = 0

REPORT_SEPARATOR = "; "


class LoopReportRecorder(logging.Handler):
    """Keeps every message the asyncio logger emits at error level while one test runs."""

    def __init__(self) -> None:
        """Start with nothing recorded, listening only at error level."""
        super().__init__(level=logging.ERROR)

        self.reports: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Record one message the loop's exception handler wrote.

        Args:
            record: The log record the asyncio logger emitted.
        """
        record_is_a_report = record.levelno >= logging.ERROR

        if not record_is_a_report:
            return

        self.reports.append(record.getMessage())


def install_recorder() -> LoopReportRecorder:
    """Attach a fresh recorder to the asyncio logger and return it.

    Returns:
        The recorder now listening to the loop's own reports.
    """
    recorder = LoopReportRecorder()

    asyncio_logger = logging.getLogger(ASYNCIO_LOGGER_NAME)

    asyncio_logger.addHandler(recorder)

    return recorder


def remove_recorder(recorder: LoopReportRecorder) -> None:
    """Detach one recorder from the asyncio logger.

    Args:
        recorder: The recorder to stop listening.
    """
    asyncio_logger = logging.getLogger(ASYNCIO_LOGGER_NAME)

    asyncio_logger.removeHandler(recorder)


def item_ran_on_an_event_loop(item: pytest.Item) -> bool:
    """Report whether one test could have left a task behind.

    A synchronous test with no event loop cannot orphan a task, and collecting garbage after every
    one of those costs the gate time it has nothing to buy with.

    Args:
        item: The test pytest is running.

    Returns:
        True when the test ran on an event loop.
    """
    asyncio_marker = item.get_closest_marker(ASYNCIO_MARKER_NAME)

    test_is_asynchronous = asyncio_marker is not None

    return test_is_asynchronous


def drain_reports(recorder: LoopReportRecorder, collect_garbage: bool) -> list[str]:
    """Return everything the loop reported during one test.

    A task that nobody holds reports its unretrieved exception from ``__del__``, so the collection
    below is what makes a dropped task's report arrive while the test that dropped it is still the
    one being blamed.

    Args:
        recorder: The recorder that listened during the test.
        collect_garbage: Whether to force a collection before reading the reports.

    Returns:
        One message per report, in the order the loop made them.
    """
    if collect_garbage:
        gc.collect()

    drained: list[str] = []

    for one_report in recorder.reports:
        drained.append(one_report)

    return drained


def failure_message_for(reports: list[str]) -> str:
    """Return the failure one or more loop reports deserve.

    Args:
        reports: The messages the loop made during the test.

    Returns:
        One line naming every report, for the test's own failure.
    """
    joined = REPORT_SEPARATOR.join(reports)

    message = (
        f"the event loop reported {len(reports)} unretrieved task error(s) during this test, "
        f"which no warning filter can catch because asyncio logs them instead of warning: "
        f"{joined}"
    )

    return message


@pytest.fixture(autouse=True)
def fail_on_unretrieved_task_exception(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail this test if the event loop had to report an asyncio task error.

    Args:
        request: The fixture request, which names the test being run.

    Yields:
        None, once the recorder is listening.
    """
    recorder = install_recorder()

    yield

    collect_garbage = item_ran_on_an_event_loop(request.node)

    reports = drain_reports(recorder, collect_garbage)

    remove_recorder(recorder)

    report_count = len(reports)

    if report_count > NO_REPORTS:
        pytest.fail(failure_message_for(reports), pytrace=False)
