"""Tests for the demo-scenario endpoints: the list, the run, the reset, and the real-mode 404.

The endpoints are the one place a click reaches the system, so these tests check the two things a
reviewer would notice if they broke: a run really does inject its scenario's lines into the fresh
chat it names, and a real-mode server offers no scenarios at all rather than a broken button.
"""

import time

from fastapi.testclient import TestClient

from chatagent.app.config import Settings
from chatagent.app.server import ServerState, build_app
from chatagent.demo.catalog import BUTTON_LABELS, SCENARIO_ORDER, load_scenarios

FAST_ENOUGH = 0.01

MESSAGE_TRIES = 200

MESSAGE_STEP = 0.05

NOT_FOUND = 404


def fake_settings() -> Settings:
    """Return settings for a fake-mode web run.

    Returns:
        The settings.
    """
    made = Settings(mode="fake", store="memory", gateway="web", fake_speed=FAST_ENOUGH)

    return made


def real_settings() -> Settings:
    """Return settings for a real-mode web run, which has no fake to script.

    Returns:
        The settings.
    """
    made = Settings(mode="real", store="memory", gateway="web", api_key="not-used-by-this-test")

    return made


def wait_for_messages(client: TestClient, chat_id: str, wanted: int) -> list[dict[str, str]]:
    """Poll a chat's feed until it holds at least this many inbound lines, or give up.

    Args:
        client: The test client.
        chat_id: The chat to poll.
        wanted: How many inbound lines to wait for.

    Returns:
        The inbound entries seen, which may be fewer than wanted when it gave up.
    """
    inbound: list[dict[str, str]] = []

    for _ in range(MESSAGE_TRIES):
        page = client.get(f"/chats/{chat_id}/feed", params={"after": 0}).json()

        inbound = []

        for one_entry in page["entries"]:
            if one_entry["kind"] == "inbound":
                inbound.append(one_entry)

        if len(inbound) >= wanted:
            return inbound

        time.sleep(MESSAGE_STEP)

    return inbound


def test_the_list_holds_every_button_in_order() -> None:
    """The page builds its buttons straight from this list, so order and labels come from here."""
    app = build_app(fake_settings())

    with TestClient(app) as client:
        listed = client.get("/api/demo/scenarios")

    assert listed.status_code == 200

    cards = listed.json()["scenarios"]

    names: list[str] = []

    for one_card in cards:
        names.append(one_card["name"])

        assert one_card["label"] == BUTTON_LABELS[one_card["name"]]

        assert one_card["description"] != ""

        assert one_card["point_at"] != ""

    assert tuple(names) == SCENARIO_ORDER


def test_a_run_plays_its_lines_into_the_fresh_chat_it_names() -> None:
    """A click starts the scenario: the chat it hands back really fills up with the script."""
    scenarios = load_scenarios()

    chosen = scenarios[0]

    app = build_app(fake_settings())

    with TestClient(app) as client:
        started = client.post(f"/api/demo/run/{chosen.name}")

        assert started.status_code == 200

        run = started.json()

        assert run["name"] == chosen.name

        assert run["label"] == chosen.label

        assert run["chat_id"].startswith(f"demo-{chosen.name}-")

        wanted = len(chosen.messages)

        inbound = wait_for_messages(client, run["chat_id"], wanted)

    assert len(inbound) == wanted

    said: list[str] = []

    for one_entry in inbound:
        said.append(one_entry["text"])

    first_line = chosen.messages[0].text

    assert said[0] == first_line


def test_two_runs_play_in_two_chats() -> None:
    """Nothing one scenario says may reach another's transcript."""
    app = build_app(fake_settings())

    with TestClient(app) as client:
        first = client.post("/api/demo/run/friends-chatting").json()

        second = client.post("/api/demo/run/friends-chatting").json()

    assert first["chat_id"] != second["chat_id"]


def test_a_run_installs_its_scripts_and_reset_forgets_them() -> None:
    """The fake worker reads these tables live, so a reset must leave an unscripted chat."""
    state = ServerState()

    app = build_app(fake_settings(), state)

    with TestClient(app) as client:
        scripted = None

        for one_scenario in load_scenarios():
            if len(one_scenario.workers) > 0:
                scripted = one_scenario

        assert scripted is not None

        client.post(f"/api/demo/run/{scripted.name}")

        runtime = state.require()

        assert runtime.demo_scripts is not None

        assert len(runtime.demo_scripts.durations) > 0

        fresh = client.post("/api/demo/reset")

        assert fresh.status_code == 200

        assert fresh.json()["chat_id"].startswith("demo-reset-")

        assert runtime.demo_scripts.durations == {}


def test_a_scenario_that_pins_its_speed_sets_it() -> None:
    """One scenario needs a known speed to land its edit, and the controls say so afterwards."""
    pinned = None

    for one_scenario in load_scenarios():
        if one_scenario.pinned_speed is not None:
            pinned = one_scenario

    assert pinned is not None

    app = build_app(fake_settings())

    with TestClient(app) as client:
        client.post(f"/api/demo/run/{pinned.name}")

        controls = client.get("/controls").json()

    assert controls["fake_speed"] == pinned.pinned_speed


def test_a_slug_the_catalog_does_not_hold_is_not_found() -> None:
    """A stale button or a hand-typed URL is a 404, not a 500."""
    app = build_app(fake_settings())

    with TestClient(app) as client:
        asked = client.post("/api/demo/run/no-such-scenario")

    assert asked.status_code == NOT_FOUND


def test_real_mode_offers_no_scenarios_at_all() -> None:
    """A scenario's durations, answers and failures have nowhere to go when a provider answers."""
    app = build_app(real_settings())

    with TestClient(app) as client:
        listed = client.get("/api/demo/scenarios")

        started = client.post("/api/demo/run/friends-chatting")

        reset = client.post("/api/demo/reset")

    assert listed.status_code == NOT_FOUND

    assert started.status_code == NOT_FOUND

    assert reset.status_code == NOT_FOUND
