"""The pipeline map and the request lanes, driven through a real browser.

Two views over the same fold. `map.js` answers "where is the work right now" by putting one token
per request at one of six stations, each station named for the module that really does that job.
`lanes.js` answers "what happened to each question" by drawing one row per request in arrival
order, with an arrow from a request to whatever it waits for and a mark on any lane the revision
fence threw a result away from.

Half of these tests drive the live server and half hand a module a crafted projection and read the
DOM it builds. Both are worth having: a station mapping has seven cases and a fenced discard needs
a race the fake worker will not reliably lose, so those are asserted against crafted input, while
a token really moving and an amendment really drawing two lanes are only true end to end.
"""

from typing import Any, cast

import httpx
import pytest
from playwright.sync_api import Page, expect

ANSWER_TIMEOUT_MS = 20_000

SHORT_TIMEOUT_MS = 6_000

BETWEEN_MESSAGES_MS = 900
"""Comfortably past the 600ms burst window, so each line is its own intake decision."""

LIVE_WINDOW_SPEED = 1.5
"""Fake durations multiplied by one and a half, for the scenario that has to catch work in flight.

The conftest runs the server at 0.02, which answers a quick question in forty milliseconds -- less
than one poll of the page, so a token would be on the done rail before anything could see it at a
station. At 1.5 a quick question takes three seconds and the page redraws about seven times while
it runs. Set per scenario and put back afterwards, because one server serves every test in this
directory and slowing all of them turns a short suite into a long one.
"""

SETTLED_SPEED = 0.02
"""What `tests/ui/conftest.py` builds the server with, restored after a scenario borrows it."""

A_PRICE_QUESTION = "what's the price of NVDA?"

A_SECOND_QUESTION = "what's the price of AMD?"

PYTEST_PLAYWRIGHT_DEPRECATION = (
    "ignore:Session-scoped fixtures defined as instance methods are deprecated:Warning"
)

pytestmark = [pytest.mark.ui, pytest.mark.filterwarnings(PYTEST_PLAYWRIGHT_DEPRECATION)]

STATIONS = (
    ("gateway", "adapters/gateway_web.py"),
    ("intake", "intake/rules.py"),
    ("ledger", "domain/chat_state.py"),
    ("scheduler", "actor/scheduler.py"),
    ("workers", "workers/worker.py"),
    ("outbox", "outbox/outbox.py"),
)
"""The six stations and the module each one stands for, taken from `.reports/F-inventory.md`.

Every path was checked against the tree. `SPEC.md` is stale here: it puts the scheduler at
`workers/scheduler.py`, which does not exist.
"""

STATION_FOR_STATE = (
    ("WAITING", "ledger"),
    ("QUEUED", "scheduler"),
    ("RUNNING", "workers"),
    ("READY", "outbox"),
)

TERMINAL_STATES = ("POSTED", "CANCELLED", "FAILED")

A_TIMESTAMP = "2026-11-30T12:00:00+00:00"

CRAFTED_RENDER = """
  async (asked) => {
    const module = await import(asked.base + "/static/" + asked.module);
    let holder = document.getElementById(asked.holderId);
    if (holder === null) {
      holder = document.createElement("div");
      holder.id = asked.holderId;
      holder.className = asked.holderClass;
      document.body.append(holder);
    }
    module[asked.call](holder, asked.projection, asked.rows);
    return holder.children.length;
  }
"""
"""Hand one view module a projection the test wrote and let it build its DOM in its own holder.

The holder is its own element with its own id, so the page's poll keeps redrawing the real views
and never touches what the test is reading.
"""


def set_fake_speed(base: str, speed: float) -> None:
    """Change how long the fake worker takes, through the control the server already offers.

    Args:
        base: The server's base URL.
        speed: The multiplier every fake duration is scaled by.
    """
    response = httpx.post(f"{base}/controls/speed", json={"fake_speed": speed}, timeout=10.0)

    response.raise_for_status()


def open_page(page: Page, base: str, chat_id: str) -> None:
    """Open the demo on its own chat and wait until it has drawn itself.

    Args:
        page: The browser page.
        base: The server's base URL.
        chat_id: The chat this test speaks into.
    """
    page.goto(f"{base}/?chat={chat_id}", wait_until="domcontentloaded")

    expect(page.locator("#userSwitcher button").first).to_be_visible(timeout=SHORT_TIMEOUT_MS)


def say(page: Page, sender: str, text: str) -> None:
    """Say one line as one member, then wait out the burst window.

    Args:
        page: The browser page.
        sender: The member to speak as.
        text: What to say.
    """
    page.locator("#userSwitcher button", has_text=sender).click()

    box = page.locator("#message")

    box.click()

    box.fill(text)

    page.locator("#send").click()

    page.wait_for_timeout(BETWEEN_MESSAGES_MS)


def crafted_request(
    request_id: str,
    seq: int,
    depends_on: tuple[str, ...],
    discarded: int,
) -> dict[str, Any]:
    """Return one request shaped exactly as `projection.js` folds it.

    Args:
        request_id: The request's id.
        seq: Its arrival position.
        depends_on: The ids it waits for.
        discarded: How many of its results the fence threw away.

    Returns:
        The request, as plain JSON.
    """
    named: list[str] = []

    for one_dependency in depends_on:
        named.append(one_dependency)

    folded = {
        "requestId": request_id,
        "requester": "alice",
        "seq": seq,
        "costClass": "quick",
        "question": A_PRICE_QUESTION,
        "originMessageId": f"msg_for_{request_id}",
        "dependsOn": named,
        "kind": "new",
        "postedParts": ["ack"],
        "discardedResults": discarded,
        "enteredAt": {"RequestCreated": A_TIMESTAMP},
    }

    return folded


def crafted_row(request_id: str, state: str, revision: int) -> dict[str, Any]:
    """Return one row shaped exactly as `GET /chats/{chat_id}/requests` serves it.

    Args:
        request_id: The request's id.
        state: The state the server reports.
        revision: The revision the server reports.

    Returns:
        The row, as plain JSON.
    """
    no_workers: list[str] = []

    no_dependencies: list[str] = []

    served: dict[str, Any] = {
        "request_id": request_id,
        "requester": "alice",
        "seq": 1,
        "state": state,
        "revision": revision,
        "posted_revision": None,
        "cost_class": "quick",
        "question": A_PRICE_QUESTION,
        "origin_message_id": f"msg_for_{request_id}",
        "active_workers": no_workers,
        "depends_on": no_dependencies,
    }

    return served


def render_crafted(
    page: Page,
    base: str,
    module: str,
    call: str,
    holder_id: str,
    holder_class: str,
    requests: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> int:
    """Render one view module against a crafted projection and return how many children it made.

    Args:
        page: The browser page.
        base: The server's base URL.
        module: The module's file name under `/static/`.
        call: The exported function to call.
        holder_id: The id of the element to render into, created if it is not there yet.
        holder_class: The class that element carries, so the stylesheet applies to it.
        requests: The folded requests to hand the module.
        rows: The server rows to hand the module.

    Returns:
        How many children the holder ended up with.
    """
    asked = {
        "base": base,
        "module": module,
        "call": call,
        "holderId": holder_id,
        "holderClass": holder_class,
        "projection": {"version": len(requests), "requests": requests, "clarifications": []},
        "rows": rows,
    }

    made = page.evaluate(CRAFTED_RENDER, asked)

    count = cast(int, made)

    return count


def lane_ids(page: Page, holder: str) -> list[str]:
    """Return the request id of every lane in the order they are drawn.

    Args:
        page: The browser page.
        holder: The css selector of the element holding the lanes.

    Returns:
        The ids.
    """
    lanes = page.locator(f"{holder} .lane")

    found: list[str] = []

    position = 0

    while position < lanes.count():
        named = lanes.nth(position).get_attribute("data-request-id")

        assert named is not None, f"the lane at position {position} names no request"

        found.append(named)

        position = position + 1

    return found


def test_the_map_draws_six_stations_each_naming_the_module_it_stands_for(
    page: Page, live_server: str
) -> None:
    """A station nobody can trace to code is decoration, so each one carries its module path.

    The paths come from the inventory rather than from `SPEC.md`, which names a scheduler module
    that does not exist. Six and exactly six, because a seventh station would mean the map and the
    pipeline had drifted apart.
    """
    open_page(page, live_server, "map-stations")

    expect(page.locator("#pipelineMap .station")).to_have_count(
        len(STATIONS), timeout=SHORT_TIMEOUT_MS
    )

    for one_station, one_module in STATIONS:
        box = page.locator(f'#pipelineMap .station[data-station="{one_station}"]')

        expect(box).to_have_count(1)

        expect(box).to_have_attribute("data-module", one_module)


def test_each_state_puts_a_token_at_the_station_that_state_implies(
    page: Page, live_server: str
) -> None:
    """Seven states and six stations, so the mapping is the one thing worth a table.

    Driving all seven through the server would mean provoking a crash and a cancel for two rows of
    it, so the view is handed a projection naming each state instead.
    """
    open_page(page, live_server, "map-states")

    requests: list[dict[str, Any]] = []

    rows: list[dict[str, Any]] = []

    position = 0

    for one_state, _ in STATION_FOR_STATE:
        position = position + 1

        request_id = f"req_crafted_{one_state.lower()}"

        requests.append(crafted_request(request_id, position, (), 0))

        rows.append(crafted_row(request_id, one_state, 1))

    for one_state in TERMINAL_STATES:
        position = position + 1

        request_id = f"req_crafted_{one_state.lower()}"

        requests.append(crafted_request(request_id, position, (), 0))

        rows.append(crafted_row(request_id, one_state, 1))

    render_crafted(
        page, live_server, "map.js", "renderMap", "craftedMap", "pipelineMap", requests, rows
    )

    for one_state, one_station in STATION_FOR_STATE:
        request_id = f"req_crafted_{one_state.lower()}"

        token = page.locator(
            f'#craftedMap .station[data-station="{one_station}"] '
            f'.token[data-request-id="{request_id}"]'
        )

        expect(token).to_have_count(1)

        expect(token).to_have_attribute("data-state", one_state)

        expect(token).to_have_attribute("data-station", one_station)

        expect(token).to_have_attribute("data-revision", "1")

    for one_state in TERMINAL_STATES:
        request_id = f"req_crafted_{one_state.lower()}"

        finished = page.locator(f'#craftedMap .doneRail .token[data-request-id="{request_id}"]')

        expect(finished).to_have_count(1)

        expect(finished).to_have_attribute("data-station", "done")

    expect(page.locator("#craftedMap .doneRail")).to_have_attribute(
        "data-count", str(len(TERMINAL_STATES))
    )


def test_a_station_holding_more_than_three_tokens_says_how_many_it_is_hiding(
    page: Page, live_server: str
) -> None:
    """A station that silently drops the fourth token would under-report a busy chat."""
    open_page(page, live_server, "map-crowded")

    requests: list[dict[str, Any]] = []

    rows: list[dict[str, Any]] = []

    position = 0

    while position < 5:
        position = position + 1

        request_id = f"req_crowded_{position}"

        requests.append(crafted_request(request_id, position, (), 0))

        rows.append(crafted_row(request_id, "RUNNING", 1))

    render_crafted(
        page, live_server, "map.js", "renderMap", "craftedCrowd", "pipelineMap", requests, rows
    )

    workers = page.locator('#craftedCrowd .station[data-station="workers"]')

    expect(workers).to_have_attribute("data-count", "5")

    expect(workers.locator(".token")).to_have_count(3)

    expect(workers.locator(".moreTokens")).to_have_attribute("data-hidden", "2")


def test_a_real_question_moves_a_token_through_the_map_and_onto_the_done_rail(
    page: Page, live_server: str
) -> None:
    """The map's whole claim is that a token moves, which only the real pipeline can show.

    The speed is raised for this one scenario so a quick question takes three seconds: at the
    conftest's speed the answer lands inside a single poll and the token is never seen at a
    station at all.
    """
    set_fake_speed(live_server, LIVE_WINDOW_SPEED)

    try:
        open_page(page, live_server, "map-in-flight")

        say(page, "alice", A_PRICE_QUESTION)

        in_flight = page.locator("#pipelineMap .station .token")

        expect(in_flight).to_have_count(1, timeout=ANSWER_TIMEOUT_MS)

        named = in_flight.get_attribute("data-request-id")

        assert named is not None, "a token on the map carries no request id at all"

        assert named != "", "a token on the map names an empty request id"
    finally:
        set_fake_speed(live_server, SETTLED_SPEED)

    finished = page.locator("#pipelineMap .doneRail .token")

    expect(finished).to_have_count(1, timeout=ANSWER_TIMEOUT_MS)

    expect(finished).to_have_attribute("data-state", "POSTED")


def test_the_lanes_draw_one_lane_per_request_in_arrival_order(page: Page, live_server: str) -> None:
    """Two members, two questions, two lanes, and the first one asked is the first one drawn."""
    open_page(page, live_server, "lanes-order")

    say(page, "alice", A_PRICE_QUESTION)

    say(page, "bob", A_SECOND_QUESTION)

    expect(page.locator("#requestLanes .lane")).to_have_count(2, timeout=ANSWER_TIMEOUT_MS)

    first = page.locator("#requestLanes .lane").nth(0)

    second = page.locator("#requestLanes .lane").nth(1)

    earlier = first.get_attribute("data-seq")

    later = second.get_attribute("data-seq")

    assert earlier is not None

    assert later is not None

    assert int(earlier) < int(later), (
        f"the lanes are drawn in positions {earlier} then {later}, which is not arrival order"
    )

    expect(first.locator(".laneWho")).to_contain_text("alice")

    expect(second.locator(".laneWho")).to_contain_text("bob")


def test_an_amendment_that_changes_the_subject_draws_both_lanes_of_the_pair(
    page: Page, live_server: str
) -> None:
    """A subject change is a replacement, so it is two requests and the lanes have to show both.

    This is measured behaviour rather than a fault: the fake intake resolves an amendment only
    against a reply target, so a bare "actually make that AMD" becomes a request of its own. A
    reader seeing one lane would think the first question had been edited in place.
    """
    open_page(page, live_server, "lanes-pair")

    say(page, "alice", A_PRICE_QUESTION)

    say(page, "alice", "actually make that AMD")

    expect(page.locator("#requestLanes .lane")).to_have_count(2, timeout=ANSWER_TIMEOUT_MS)

    drawn = lane_ids(page, "#requestLanes")

    assert drawn[0] != drawn[1], "the pair was drawn as one lane twice"

    expect(page.locator("#requestLanes .lane").nth(1).locator(".laneQuestion")).to_contain_text(
        "AMD"
    )


def test_a_follow_on_question_draws_an_arrow_to_the_request_it_waits_for(
    page: Page, live_server: str
) -> None:
    """A dependency nobody can see reads as two unrelated questions answered in a strange order.

    The speed is raised here for a reason that is easy to get wrong: a dependency on a request
    that has already finished is dropped at creation (`_usable_dependencies`), and at the
    conftest's speed the first question is answered inside the burst window of the second. So the
    follow-on has to arrive while its target is still running, or there is no dependency to draw
    and the fault is the test's.
    """
    set_fake_speed(live_server, LIVE_WINDOW_SPEED)

    try:
        open_page(page, live_server, "lanes-arrow")

        say(page, "alice", A_PRICE_QUESTION)

        say(page, "alice", "and what's the price of AMD?")

        expect(page.locator("#requestLanes .lane")).to_have_count(2, timeout=ANSWER_TIMEOUT_MS)

        drawn = lane_ids(page, "#requestLanes")

        waits_for = drawn[0]

        waiter = drawn[1]

        expect(page.locator(f'#requestLanes .lane[data-request-id="{waiter}"]')).to_have_attribute(
            "data-depends-on", waits_for, timeout=SHORT_TIMEOUT_MS
        )

        arrow = page.locator(f'#requestLanes .laneArrow[data-from="{waiter}"]')

        expect(arrow).to_have_count(1, timeout=SHORT_TIMEOUT_MS)

        expect(arrow).to_have_attribute("data-to", waits_for)
    finally:
        set_fake_speed(live_server, SETTLED_SPEED)


def test_a_fenced_result_marks_the_lane_and_flashes_only_while_the_count_is_new(
    page: Page, live_server: str
) -> None:
    """A discard the fence made is the one thing on a lane that no later state records.

    The mark is folded from the log, so it survives a reload; the flash is the view's own and has
    to stop, or every redraw would blink for the rest of the session. Driving a real stale-revision
    discard needs a worker to lose a race to an amendment, which the fake worker will not do on
    demand, so the count is handed to the view instead.
    """
    open_page(page, live_server, "lanes-fenced")

    quiet = [crafted_request("req_fenced_1", 1, (), 0)]

    served = [crafted_row("req_fenced_1", "RUNNING", 1)]

    render_crafted(
        page, live_server, "lanes.js", "renderLanes", "craftedLanes", "lanes", quiet, served
    )

    expect(page.locator("#craftedLanes .laneFence")).to_have_count(0)

    fenced = [crafted_request("req_fenced_1", 1, (), 1)]

    render_crafted(
        page, live_server, "lanes.js", "renderLanes", "craftedLanes", "lanes", fenced, served
    )

    mark = page.locator("#craftedLanes .laneFence")

    expect(mark).to_have_count(1)

    expect(mark).to_have_attribute("data-discarded", "1")

    expect(mark).to_have_class("laneFence flashing")

    expect(page.locator("#craftedLanes .lane")).to_have_class("lane fenced")

    redraws = 0

    while redraws < 4:
        render_crafted(
            page, live_server, "lanes.js", "renderLanes", "craftedLanes", "lanes", fenced, served
        )

        redraws = redraws + 1

    settled = page.locator("#craftedLanes .laneFence")

    expect(settled).to_have_count(1)

    expect(settled).to_have_class("laneFence")
