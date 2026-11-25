"""Hypothesis profiles, the slow-property budget, and the guard over the guardrail suites."""

import os
import pathlib

import pytest
from hypothesis import HealthCheck, settings

from tests.orphan_tasks import fail_on_unretrieved_task_exception

__all__ = ["fail_on_unretrieved_task_exception"]

DEFAULT_PROFILE_NAME = "default"

DEEP_PROFILE_NAME = "deep"

PROFILE_ENVIRONMENT_VARIABLE = "HYPOTHESIS_PROFILE"

DEFAULT_MAX_EXAMPLES = 200

DEEP_MAX_EXAMPLES = 2000

SLOW_GATE_MAX_EXAMPLES = 40

LOAD_TOLERANT_HEALTH_CHECKS = [HealthCheck.too_slow]
"""Health checks silenced because they measure the machine rather than the code.

``make check`` runs pytest under ``-n auto``, which saturates every core by design, so Hypothesis'
``too_slow`` check — "input generation is slow", judged in wall-clock seconds — starts failing the
slowest history property purely because eleven workers are competing for CPU. It fires on a loaded
laptop and not on an idle one, which makes it a flake rather than a finding. Nothing about the
property's own assertions is relaxed: only Hypothesis' advisory about how long generation took.

This is deliberately set on the profiles rather than on one test, because any property that
generates a whole chat history can reach it, and a per-test ``@settings`` would be one more place
for a future budget to be hardcoded.

``deadline`` is switched off for the same reason, and leaving it on was the other half of this
problem coming back through a second door: Hypothesis defaults to failing any example that takes
over 200 ms, which an outbox property routinely exceeds because one example folds a whole history,
runs a delivery and advances a clock. Measured here at 414 ms on an idle machine. It is a wall-clock
judgement, so under ``-n auto`` on a loaded machine it fails examples that are doing nothing wrong,
and it made the gate pass or fail depending on what else was running. Nothing guards against a real
hang being silently tolerated: ``pytest-timeout`` does that, at 120 s for the gate and 900 s for
the deep profile, and it fails the run rather than one example.
"""

settings.register_profile(
    DEFAULT_PROFILE_NAME,
    derandomize=True,
    max_examples=DEFAULT_MAX_EXAMPLES,
    suppress_health_check=LOAD_TOLERANT_HEALTH_CHECKS,
    deadline=None,
)

settings.register_profile(
    DEEP_PROFILE_NAME,
    derandomize=False,
    max_examples=DEEP_MAX_EXAMPLES,
    suppress_health_check=LOAD_TOLERANT_HEALTH_CHECKS,
    deadline=None,
)

REQUESTED_PROFILE_NAME = os.environ.get(PROFILE_ENVIRONMENT_VARIABLE, DEFAULT_PROFILE_NAME)

settings.load_profile(REQUESTED_PROFILE_NAME)


def slow_budget_for(profile_name: str) -> int:
    """Return the example budget a history-generating property runs at under one profile.

    Generating a chat history is two orders of magnitude dearer than drawing one value, and part
    1.5's spine properties took the gate from 24 seconds to 98. The budget below is the whole
    answer to that, and it is read off the profile rather than written on a test, because
    ``@settings(max_examples=N)`` on a test *overrides* the profile: a number hardcoded there
    would cap the same property under ``make deep`` and make the deep run shallower for exactly
    the properties the spec wants deepest. So the deep profile keeps its own full budget here and
    only the gate's profile is cut.

    Args:
        profile_name: The registered Hypothesis profile this run loaded.

    Returns:
        The number of examples a property decorated with ``slow_property`` takes.
    """
    profile_is_deep = profile_name == DEEP_PROFILE_NAME

    if profile_is_deep:
        deep_budget = DEEP_MAX_EXAMPLES

        return deep_budget

    gate_budget = SLOW_GATE_MAX_EXAMPLES

    return gate_budget


SLOW_MAX_EXAMPLES = slow_budget_for(REQUESTED_PROFILE_NAME)

SLOW_PROPERTY_SETTINGS = settings(max_examples=SLOW_MAX_EXAMPLES)


def slow_property[TestFunction](test: TestFunction) -> TestFunction:
    """Run one history-generating property at the budget its profile allows.

    Args:
        test: The property to decorate, below any ``@given``.

    Returns:
        The same property, carrying the slow budget instead of the profile's own.
    """
    decorated = SLOW_PROPERTY_SETTINGS(test)

    return decorated


SMOKE_TEST_FILE_NAME = "test_smoke_imports.py"

CONVENTIONS_TEST_FILE_NAME = "test_conventions.py"

GUARDED_TEST_FILE_NAMES = [SMOKE_TEST_FILE_NAME, CONVENTIONS_TEST_FILE_NAME]

GUARDED_TEST_DIRECTORY = "unit"

LIVE_MARK_EXPRESSION = "live"

collected_file_names: set[str] = set()


def pytest_itemcollected(item: pytest.Item) -> None:
    """Record which guarded files were collected, before any deselection runs."""
    collected_file_name = item.path.name

    if collected_file_name in GUARDED_TEST_FILE_NAMES:
        collected_file_names.add(collected_file_name)


def item_is_unconditionally_skipped(item: pytest.Item) -> bool:
    """Report whether an item carries a plain skip mark, so it never really runs."""
    skip_marker = item.get_closest_marker("skip")

    item_is_skipped = skip_marker is not None

    return item_is_skipped


def count_runnable_items(items: list[pytest.Item], wanted_file_name: str) -> int:
    """Return how many selected items come from one file and are not marked skip."""
    runnable_count = 0

    for one_item in items:
        item_file_name = one_item.path.name

        if item_file_name != wanted_file_name:
            continue

        item_is_skipped = item_is_unconditionally_skipped(one_item)

        if item_is_skipped:
            continue

        runnable_count = runnable_count + 1

    return runnable_count


def run_targets_an_explicit_subset(config: pytest.Config) -> bool:
    """Report whether the run named its own paths instead of taking the configured ones."""
    requested_paths: list[str] = []

    for one_argument in config.args:
        requested_paths.append(str(one_argument))

    configured_paths: list[str] = []

    for one_path in config.getini("testpaths"):
        configured_paths.append(str(one_path))

    paths_were_named = requested_paths != configured_paths

    return paths_were_named


def guarded_file_exists(config: pytest.Config, wanted_file_name: str) -> bool:
    """Report whether a guarded test file is still present on disk."""
    root_directory = pathlib.Path(str(config.rootpath))

    guarded_path = root_directory / "tests" / GUARDED_TEST_DIRECTORY / wanted_file_name

    file_exists = guarded_path.exists()

    return file_exists


def failure_reason_for_guarded_file(
    config: pytest.Config, items: list[pytest.Item], wanted_file_name: str
) -> str | None:
    """Return why a guarded file will not run in this session, or None when it will."""
    runnable_count = count_runnable_items(items, wanted_file_name)

    if runnable_count > 0:
        return None

    file_was_collected = wanted_file_name in collected_file_names

    if file_was_collected:
        reason = (
            f"{wanted_file_name} was collected but not one of its tests will run; "
            "every one of them was deselected or marked skip"
        )

        return reason

    file_exists = guarded_file_exists(config, wanted_file_name)

    if not file_exists:
        reason = (
            f"{wanted_file_name} is missing from tests/{GUARDED_TEST_DIRECTORY}/; "
            "the guardrail suites may not be renamed or deleted"
        )

        return reason

    subset_was_named = run_targets_an_explicit_subset(config)

    if subset_was_named:
        return None

    reason = (
        f"{wanted_file_name} exists but contributed no tests to this run; "
        "it was ignored at collection time or skipped at module level"
    )

    return reason


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Fail the run when a guardrail suite was silently emptied instead of run."""
    requested_mark_expression = config.getoption("markexpr", default="")

    mark_expression_text = str(requested_mark_expression)

    stripped_mark_expression = mark_expression_text.strip()

    if stripped_mark_expression == LIVE_MARK_EXPRESSION:
        return

    failure_reasons: list[str] = []

    for wanted_file_name in GUARDED_TEST_FILE_NAMES:
        one_reason = failure_reason_for_guarded_file(config, items, wanted_file_name)

        if one_reason is None:
            continue

        failure_reasons.append(one_reason)

    reason_count = len(failure_reasons)

    if reason_count == 0:
        return

    joined_reasons = "; ".join(failure_reasons)

    failure_message = (
        f"{joined_reasons}. The import smoke suite and the conventions suite must run on "
        "every check"
    )

    guard_error = pytest.UsageError(failure_message)

    raise guard_error
