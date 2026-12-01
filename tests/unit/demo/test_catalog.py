"""Tests for the catalog: sixteen files, in button order, saying what the catalog says they say.

The brief fixes both the order of the buttons and their labels, so those two facts are checked
against the catalog rather than against the files: a file that renamed its own button would
otherwise move it in front of a reviewer with nothing to catch it.
"""

import json

import pytest

from chatagent.demo.catalog import (
    BUTTON_LABELS,
    SCENARIO_ORDER,
    ScenarioFileError,
    load_scenarios,
    read_scenario_file,
    scenario_from_text,
    scenario_named,
)

EXPECTED_COUNT = 16


def a_file_body(name: str, label: str) -> str:
    """Return the text of a smallest valid scenario file.

    Args:
        name: The slug the file calls itself.
        label: The button label the file claims.

    Returns:
        The JSON text.
    """
    body = {
        "name": name,
        "label": label,
        "description": "A scenario written by a test.",
        "point_at": "Nothing: this one exists to be parsed.",
        "users": ["alice"],
        "messages": [{"at_ms": 0, "sender": "alice", "text": "NVDA price?"}],
        "expect": {"posts": 1},
    }

    written = json.dumps(body)

    return written


def test_the_catalog_lists_sixteen_scenarios_in_button_order() -> None:
    """Every slug in the order has a file, and they come back in that order."""
    scenarios = load_scenarios()

    assert len(scenarios) == EXPECTED_COUNT

    found: list[str] = []

    for one_scenario in scenarios:
        found.append(one_scenario.name)

    assert tuple(found) == SCENARIO_ORDER


def test_every_slug_has_a_label_and_every_label_a_slug() -> None:
    """The order and the label table are two views of one list, so they cannot drift apart."""
    ordered = frozenset(SCENARIO_ORDER)

    labelled = frozenset(BUTTON_LABELS.keys())

    assert ordered == labelled

    assert len(SCENARIO_ORDER) == EXPECTED_COUNT


def test_every_file_carries_the_label_the_brief_fixed() -> None:
    """A file's label is the button's text, so it is held to the catalog's word for word."""
    scenarios = load_scenarios()

    for one_scenario in scenarios:
        expected = BUTTON_LABELS[one_scenario.name]

        assert one_scenario.label == expected


def test_a_scenario_can_be_found_by_name() -> None:
    """The run endpoint looks a scenario up by slug, and an unknown slug is not an error."""
    found = scenario_named("never-mind-two")

    assert found is not None

    assert found.label == "Never mind (two questions)"

    missing = scenario_named("no-such-scenario")

    assert missing is None


def test_text_that_is_not_json_is_refused() -> None:
    """A half-saved file fails loudly rather than reaching the page as a broken button."""
    with pytest.raises(ScenarioFileError, match="not valid JSON"):
        scenario_from_text("rush-hour", "{not json")


def test_a_file_that_renames_itself_is_refused() -> None:
    """A file whose `name` is not its own slug would answer to the wrong button."""
    written = a_file_body("fast-beats-slow", "Rush hour")

    with pytest.raises(ScenarioFileError, match="calls itself"):
        scenario_from_text("rush-hour", written)


def test_a_file_that_renames_its_button_is_refused() -> None:
    """The brief fixes the labels, so a file may not choose its own."""
    written = a_file_body("rush-hour", "Busy hour")

    with pytest.raises(ScenarioFileError, match="must be labelled"):
        scenario_from_text("rush-hour", written)


def test_a_slug_the_catalog_does_not_list_is_refused() -> None:
    """A file nobody put in the order has no button, which is a mistake rather than a spare."""
    written = a_file_body("extra-one", "Extra one")

    with pytest.raises(ScenarioFileError, match="not a button this catalog lists"):
        scenario_from_text("extra-one", written)


def test_a_missing_file_is_refused_by_name() -> None:
    """A slug with no file on disk says which slug, because that is the whole fault."""
    with pytest.raises(ScenarioFileError, match="no-such-scenario has no file"):
        read_scenario_file("no-such-scenario")
