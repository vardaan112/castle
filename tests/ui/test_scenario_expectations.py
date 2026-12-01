"""Every scenario, played through the running server, held to what its own file promises.

This is the data-driven half of the scenario suite and it drives no browser: it clicks the same
endpoint the page clicks and reads the same event log and transcript the page reads. The named
Playwright tests next door say what each scenario must look like to a person; this one says that
no scenario file can promise an event it does not produce, which is the failure a reviewer would
otherwise find by clicking.
"""

import time

import httpx
import pytest

from chatagent.demo.catalog import load_scenarios
from chatagent.demo.scenario import DemoScenario

pytestmark = [pytest.mark.ui]

POLL_STEP_SECONDS = 0.25

CONFIRM_POLLS = 6

MAX_POLLS = 160

REQUEST_TIMEOUT = 10.0


def scenario_ids() -> list[str]:
    """Return a readable id per scenario, so a failure names the button that broke.

    Returns:
        The slugs, in button order.
    """
    names: list[str] = []

    for one_scenario in load_scenarios():
        names.append(one_scenario.name)

    return names


def start_the_scenario(live_server: str, name: str) -> str:
    """Click one scenario's button through the endpoint the page uses.

    Args:
        live_server: The server's base URL.
        name: The scenario's slug.

    Returns:
        The fresh chat id it is playing in.
    """
    started = httpx.post(f"{live_server}/api/demo/run/{name}", timeout=REQUEST_TIMEOUT)

    assert started.status_code == 200, f"{name} did not start: {started.text}"

    run = started.json()

    chat_id = str(run["chat_id"])

    return chat_id


def read_the_chat(live_server: str, chat_id: str) -> tuple[list[str], list[str]]:
    """Return every event kind in log order and every bot post in transcript order.

    Args:
        live_server: The server's base URL.
        chat_id: The chat to read.

    Returns:
        The event kinds and the posts.
    """
    events = httpx.get(
        f"{live_server}/chats/{chat_id}/events", params={"after": 0}, timeout=REQUEST_TIMEOUT
    ).json()

    feed = httpx.get(
        f"{live_server}/chats/{chat_id}/feed", params={"after": 0}, timeout=REQUEST_TIMEOUT
    ).json()

    kinds: list[str] = []

    for one_event in events["events"]:
        kinds.append(str(one_event["kind"]))

    posts: list[str] = []

    for one_entry in feed["entries"]:
        if one_entry["kind"] == "post":
            posts.append(str(one_entry["text"]))

    return kinds, posts


def everything_promised_has_happened(
    kinds: list[str], posts: list[str], scenario: DemoScenario
) -> bool:
    """Report whether the log and the transcript already hold everything the file promises.

    Args:
        kinds: The event kinds seen so far.
        posts: The bot posts seen so far.
        scenario: The scenario being played.

    Returns:
        True when every promised event has appeared and the posts have arrived.
    """
    for one_expected in scenario.expect.events:
        if one_expected not in kinds:
            return False

    enough_posts = len(posts) >= scenario.expect.posts

    return enough_posts


def play_to_the_end(
    live_server: str, chat_id: str, scenario: DemoScenario
) -> tuple[list[str], list[str]]:
    """Poll a chat until the scenario has done what it promised, then watch a little longer.

    Waiting for the promise rather than for the log to go quiet is what keeps this honest about
    two scenarios: `api-down` goes silent for four seconds between retries, so quiet means
    nothing there, and a scenario whose point is that nothing is posted has nothing to wait for
    at all. The extra polls afterwards are what gives an unwanted event time to show up.

    Args:
        live_server: The server's base URL.
        chat_id: The chat to read.
        scenario: The scenario being played.

    Returns:
        The event kinds and the bot posts, as they stood at the end.
    """
    kinds: list[str] = []

    posts: list[str] = []

    for _ in range(MAX_POLLS):
        time.sleep(POLL_STEP_SECONDS)

        kinds, posts = read_the_chat(live_server, chat_id)

        if everything_promised_has_happened(kinds, posts, scenario):
            break

    for _ in range(CONFIRM_POLLS):
        time.sleep(POLL_STEP_SECONDS)

    kinds, posts = read_the_chat(live_server, chat_id)

    return kinds, posts


@pytest.mark.parametrize("scenario", load_scenarios(), ids=scenario_ids())
def test_a_scenario_produces_what_its_file_promises(
    live_server: str, scenario: DemoScenario
) -> None:
    """Every promised event appears, every forbidden one does not, and the posts are counted.

    Args:
        live_server: The server the scenario plays on.
        scenario: The scenario under test.
    """
    chat_id = start_the_scenario(live_server, scenario.name)

    kinds, posts = play_to_the_end(live_server, chat_id, scenario)

    for one_expected in scenario.expect.events:
        assert one_expected in kinds, (
            f"{scenario.name} promises {one_expected}; the log held {sorted(set(kinds))}"
        )

    for one_forbidden in scenario.expect.absent_events:
        assert one_forbidden not in kinds, (
            f"{scenario.name} forbids {one_forbidden}; the log held it"
        )

    assert len(posts) == scenario.expect.posts, (
        f"{scenario.name} promises {scenario.expect.posts} posts; the transcript held {posts}"
    )
