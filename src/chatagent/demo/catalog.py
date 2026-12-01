"""The catalog: the sixteen scenario files, in the order the buttons appear in.

The order and the button labels live here rather than in the files, because the brief fixes both
and a file that renamed its own button would move it without anything noticing. A file whose
label does not match the one named here fails to load, which is the point.
"""

import json
from collections.abc import Mapping
from functools import cache
from importlib import resources

from chatagent.demo.scenario import DemoScenario

__all__ = [
    "BUTTON_LABELS",
    "SCENARIO_ORDER",
    "ScenarioFileError",
    "load_scenarios",
    "read_scenario_file",
    "scenario_from_text",
    "scenario_named",
]

SCENARIO_PACKAGE = "chatagent.demo"

SCENARIO_DIRECTORY = "scenarios"

SCENARIO_SUFFIX = ".json"

SCENARIO_ORDER: tuple[str, ...] = (
    "fast-beats-slow",
    "rush-hour",
    "split-message",
    "friends-chatting",
    "edit-steer",
    "edit-restart",
    "edit-at-the-wire",
    "edit-too-late",
    "never-mind-one",
    "never-mind-two",
    "follow-up-waits",
    "waits-on-someone-else",
    "someone-else-edits",
    "vague-question",
    "flaky-api",
    "api-down",
    "slow-quick-question",
)

BUTTON_LABELS: Mapping[str, str] = {
    "fast-beats-slow": "Fast beats slow",
    "rush-hour": "Rush hour",
    "split-message": "Split message",
    "friends-chatting": "Friends chatting",
    "edit-steer": "Edit mid-run (steer)",
    "edit-restart": "Edit mid-run (restart)",
    "edit-at-the-wire": "Edit just as it finishes",
    "edit-too-late": "Edit too late",
    "never-mind-one": "Never mind (one question)",
    "never-mind-two": "Never mind (two questions)",
    "follow-up-waits": "Follow-up waits",
    "waits-on-someone-else": "Waits on someone else",
    "someone-else-edits": "Someone else edits",
    "vague-question": "Vague question",
    "flaky-api": "Flaky API",
    "api-down": "API down",
    "slow-quick-question": "Slow quick question",
}


class ScenarioFileError(Exception):
    """A scenario file is missing, unreadable, or does not say what the catalog says it says."""


def scenario_from_text(name: str, written: str) -> DemoScenario:
    """Parse one scenario file's text and hold it to what the catalog says about it.

    Args:
        name: The slug the file was found under.
        written: The file's text.

    Returns:
        The scenario.

    Raises:
        ScenarioFileError: If the text is not JSON, or names a slug or a button label other than
            the catalog's, which would move or rename a button with nothing noticing.
    """
    try:
        body = json.loads(written)
    except json.JSONDecodeError as broken:
        broken_message = f"scenario {name} is not valid JSON"

        raise ScenarioFileError(broken_message) from broken

    scenario = DemoScenario.model_validate(body)

    slug_matches = scenario.name == name

    if not slug_matches:
        slug_message = f"scenario file {name} calls itself {scenario.name}"

        raise ScenarioFileError(slug_message)

    expected_label = BUTTON_LABELS.get(name)

    if expected_label is None:
        stranger_message = f"{name} is not a button this catalog lists"

        raise ScenarioFileError(stranger_message)

    label_matches = scenario.label == expected_label

    if not label_matches:
        label_message = (
            f"scenario {name} must be labelled {expected_label!r}, not {scenario.label!r}"
        )

        raise ScenarioFileError(label_message)

    return scenario


def read_scenario_file(name: str) -> DemoScenario:
    """Read and validate one scenario file by its slug.

    Args:
        name: The slug, which is also the file's stem.

    Returns:
        The scenario.

    Raises:
        ScenarioFileError: If the file is missing, or says something the catalog disagrees with.
    """
    package_files = resources.files(SCENARIO_PACKAGE)

    scenario_file = package_files.joinpath(SCENARIO_DIRECTORY, f"{name}{SCENARIO_SUFFIX}")

    try:
        written = scenario_file.read_text(encoding="utf-8")
    except OSError as unreadable:
        missing_message = f"scenario {name} has no file"

        raise ScenarioFileError(missing_message) from unreadable

    scenario = scenario_from_text(name, written)

    return scenario


@cache
def load_scenarios() -> tuple[DemoScenario, ...]:
    """Read every scenario file once, in button order.

    Returns:
        The scenarios, in the order the page lists them.

    Raises:
        ScenarioFileError: If any file is missing or disagrees with the catalog.
    """
    loaded: list[DemoScenario] = []

    for one_name in SCENARIO_ORDER:
        one_scenario = read_scenario_file(one_name)

        loaded.append(one_scenario)

    scenarios = tuple(loaded)

    return scenarios


def scenario_named(name: str) -> DemoScenario | None:
    """Return the scenario with this slug, or None when the catalog has no such button.

    Args:
        name: The slug a request asked for.

    Returns:
        The scenario, or None.
    """
    scenarios = load_scenarios()

    for one_scenario in scenarios:
        if one_scenario.name == name:
            return one_scenario

    return None
