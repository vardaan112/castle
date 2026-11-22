"""Hypothesis profiles and the guard that keeps the guardrail suites from being skipped."""

import os
import pathlib

import pytest
from hypothesis import settings

DEFAULT_PROFILE_NAME = "default"

DEEP_PROFILE_NAME = "deep"

PROFILE_ENVIRONMENT_VARIABLE = "HYPOTHESIS_PROFILE"

DEFAULT_MAX_EXAMPLES = 200

DEEP_MAX_EXAMPLES = 2000

settings.register_profile(DEFAULT_PROFILE_NAME, derandomize=True, max_examples=DEFAULT_MAX_EXAMPLES)

settings.register_profile(DEEP_PROFILE_NAME, derandomize=False, max_examples=DEEP_MAX_EXAMPLES)

REQUESTED_PROFILE_NAME = os.environ.get(PROFILE_ENVIRONMENT_VARIABLE, DEFAULT_PROFILE_NAME)

settings.load_profile(REQUESTED_PROFILE_NAME)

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
