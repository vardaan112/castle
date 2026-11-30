"""The right pane's fold against the server's own, over the same page of events.

`projection.js` folds the log in the browser, which is the decision part F0 records: a UI is
another fold over the same events. This holds that fold to the server's projection wherever the
two overlap, on three scenarios driven through a real browser against a real process.

**What it proves and what it does not.** The seven fields compared are the ones the log states
outright - identity, arrival position, requester, cost class, question text, origin message and
dependencies - plus the request set and its order. It does **not** re-derive `state`, `revision`,
`posted_revision` or `active_workers` in JavaScript, because those come out of an eighteen-row
state machine with branching handlers, and a second implementation of it would diverge in the
cases nobody drove while passing the three that were. Those four stay the server's, and the page
reads them from `/chats/{id}/requests`. What this test catches is the pane folding the log wrongly,
losing a request, or ordering them by something other than arrival.
"""

from typing import Any, cast

import httpx
import pytest
from playwright.sync_api import Page, expect

SHORT_TIMEOUT_MS = 6_000

BURST_WINDOW_MS = 600
"""`DEFAULT_BURST_WINDOW_MS`. Messages closer together than this are one burst, not two."""

BETWEEN_MESSAGES_MS = 900
"""Comfortably past the burst window, so each line is intake's own decision.

The first version of this waited 400ms and every scenario coalesced into one burst: intake decided
once for all three lines, read the trailing stop phrase against a sender with nothing live yet, and
called the whole thing chatter. Three messages, no requests, and the fault was the test's.
"""

LIVE_WINDOW_SPEED = 1.5
"""Fake durations multiplied by one and a half, for the scenarios whose later lines need a target.

The conftest runs this server at 0.02, which answers a quick question in forty milliseconds. Any
scenario whose second or third line has to find an earlier request **still live** therefore fails
on timing alone: a bare stop phrase with nothing live is chatter rather than a question about
which request to cancel, and an amendment with nothing live is a new request rather than an
amendment. Both of those were observed before this constant existed. At 1.5 a quick answer takes
three seconds, so a line nine hundred milliseconds later still has something to point at.

Set per scenario and put back afterwards rather than for the module, because one server serves
every test here and slowing all of them turned a twelve-second suite into two minutes.
"""

SETTLED_SPEED = 0.02
"""What `tests/ui/conftest.py` builds the server with, restored after a scenario borrows it."""

PYTEST_PLAYWRIGHT_DEPRECATION = (
    "ignore:Session-scoped fixtures defined as instance methods are deprecated:Warning"
)

pytestmark = [pytest.mark.ui, pytest.mark.filterwarnings(PYTEST_PLAYWRIGHT_DEPRECATION)]

COMPARED_FIELDS = (
    ("requestId", "request_id"),
    ("requester", "requester"),
    ("seq", "seq"),
    ("costClass", "cost_class"),
    ("question", "question"),
    ("originMessageId", "origin_message_id"),
)

SCENARIOS = (
    (
        "overlapping",
        (("alice", "what's the price of NVDA?"), ("bob", "what's the price of AMD?")),
        2,
        SETTLED_SPEED,
    ),
    (
        "amended",
        (
            ("alice", "what's the price of NVDA?"),
            ("alice", "actually make that AMD"),
        ),
        2,
        SETTLED_SPEED,
    ),
    (
        "cancel-which",
        (
            ("carol", "what's the price of MSFT?"),
            ("carol", "what's the price of QQQ?"),
            ("carol", "never mind"),
        ),
        2,
        LIVE_WINDOW_SPEED,
    ),
)
"""Each scenario names its lines, how many requests they should create, and the fake speed.

Only quick questions wherever the speed is raised: a medium question takes twenty fake seconds,
and at 1.5 that is half a minute of real waiting for nothing.

**`amended` expects two requests, not one.** That was measured rather than assumed, and the cause
is the oracle's own rule rather than anything about restarts: it resolves an amendment only against
a reply target, so a bare "actually make that AMD" that replies to nothing falls through and
becomes a new request. Raising the speed to 1.5 and then to 3.0 changed nothing, which is what
ruled timing out as the cause - at both speeds the first request was posted and a second was
running. The lanes have to draw that pair, so it is a better
third scenario than the one-request shape this was originally written to expect.
"""


def set_fake_speed(base: str, speed: float) -> None:
    """Change how long the fake worker takes, through the control the server already offers.

    Args:
        base: The server's base URL.
        speed: The multiplier every fake duration is scaled by.
    """
    response = httpx.post(f"{base}/controls/speed", json={"fake_speed": speed}, timeout=10.0)

    response.raise_for_status()


TERMINAL_STATES = ("POSTED", "CANCELLED", "FAILED")

SETTLE_TRIES = 60

SETTLE_STEP_MS = 400


def wait_until_settled(page: Page, base: str, chat_id: str, expected: int) -> list[dict[str, Any]]:
    """Poll the server until the chat holds the expected requests and none is still working.

    Counting bot turns on screen was the first thing tried and it was wrong: a clarification is a
    turn and not a request, so the two numbers differ exactly where this test is most interesting.

    Args:
        page: The browser page, used only as an HTTP client in the right origin.
        base: The server's base URL.
        chat_id: The chat to watch.
        expected: How many requests the scenario should create.

    Returns:
        The server's projection rows, once they have settled.
    """
    script = (
        "async (where) => {"
        "  const response = await fetch(where.base + '/chats/' + where.chat + '/requests');"
        "  return await response.json();"
        "}"
    )

    rows: list[dict[str, Any]] = []

    one_try = 0

    while one_try < SETTLE_TRIES:
        served = cast(dict[str, Any], page.evaluate(script, {"base": base, "chat": chat_id}))

        rows = cast(list[dict[str, Any]], served["requests"])

        settled = len(rows) == expected

        for one_row in rows:
            if one_row["state"] not in TERMINAL_STATES:
                settled = False

        if settled:
            return rows

        page.wait_for_timeout(SETTLE_STEP_MS)

        one_try = one_try + 1

    states: list[str] = []

    for one_row in rows:
        states.append(f"{one_row['request_id']}={one_row['state']}")

    raise AssertionError(
        f"{chat_id} never settled: expected {expected} requests, saw {len(rows)} as "
        + ", ".join(states)
    )


def drive(page: Page, base: str, chat_id: str, lines: tuple[tuple[str, str], ...]) -> None:
    """Open the page on its own chat and say each line as the member who says it.

    Args:
        page: The browser page.
        base: The server's base URL.
        chat_id: The chat this scenario speaks into.
        lines: The sender and text of each message, in order.
    """
    page.goto(f"{base}/?chat={chat_id}", wait_until="domcontentloaded")

    expect(page.locator("#userSwitcher button").first).to_be_visible(timeout=SHORT_TIMEOUT_MS)

    for one_sender, one_text in lines:
        page.locator("#userSwitcher button", has_text=one_sender).click()

        box = page.locator("#message")

        box.click()

        box.fill(one_text)

        page.locator("#send").click()

        page.wait_for_timeout(BETWEEN_MESSAGES_MS)


def folded_in_the_browser(page: Page, base: str, chat_id: str) -> dict[str, Any]:
    """Run the page's own fold over the events the server serves, and return what it made.

    Args:
        page: The browser page.
        base: The server's base URL.
        chat_id: The chat to fold.

    Returns:
        The projection, as plain JSON.
    """
    script = """
      async (where) => {
        const module = await import(where.base + "/static/projection.js");
        const response = await fetch(where.base + "/chats/" + where.chat + "/events?after=0");
        const page = await response.json();
        return module.foldEvents(page.events);
      }
    """

    raw = page.evaluate(script, {"base": base, "chat": chat_id})

    folded = cast(dict[str, Any], raw)

    return folded


@pytest.mark.parametrize(("name", "lines", "expected_requests", "speed"), SCENARIOS)
def test_the_page_s_fold_agrees_with_the_server_s_projection(
    page: Page,
    live_server: str,
    name: str,
    lines: tuple[tuple[str, str], ...],
    expected_requests: int,
    speed: float,
) -> None:
    """Both folds read the same `after=0` page, so a disagreement means one of them is wrong."""
    chat_id = f"projection-{name}"

    set_fake_speed(live_server, speed)

    try:
        drive(page, live_server, chat_id, lines)

        wait_until_settled(page, live_server, chat_id, expected_requests)
    finally:
        set_fake_speed(live_server, SETTLED_SPEED)

    client = folded_in_the_browser(page, live_server, chat_id)

    raw_server = page.evaluate(
        "async (where) => {"
        "  const response = await fetch(where.base + '/chats/' + where.chat + '/requests');"
        "  return await response.json();"
        "}",
        {"base": live_server, "chat": chat_id},
    )

    server = cast(dict[str, Any], raw_server)

    client_requests = cast(list[dict[str, Any]], client["requests"])

    server_requests = cast(list[dict[str, Any]], server["requests"])

    assert len(server_requests) == expected_requests, (
        f"{name}: the server reports {len(server_requests)} requests, not {expected_requests}"
    )

    assert len(client_requests) == len(server_requests), (
        f"{name}: the page folded {len(client_requests)} requests and the server reports "
        f"{len(server_requests)}"
    )

    position = 0

    while position < len(server_requests):
        one_server = server_requests[position]

        one_client = client_requests[position]

        for client_field, server_field in COMPARED_FIELDS:
            mismatch = (
                f"{name}: at position {position} the page's {client_field} is "
                f"{one_client[client_field]!r} and the server's {server_field} is "
                f"{one_server[server_field]!r}"
            )

            assert one_client[client_field] == one_server[server_field], mismatch

        server_dependencies = cast(list[str], one_server["depends_on"])

        assert one_client["dependsOn"] == server_dependencies, (
            f"{name}: the two folds disagree about what request {one_server['request_id']} "
            f"waits for"
        )

        position = position + 1


def test_the_page_s_fold_reads_what_the_server_cannot_give_it(page: Page, live_server: str) -> None:
    """The four fields the server's projection has no column for are the fold's whole reason.

    `ChatState` keeps no intake kind, no posted parts, no count of fenced discards and no per-state
    timestamps, so if the fold produced only what `/requests` already serves there would be no
    reason to fold in the browser at all.
    """
    chat_id = "projection-richer"

    drive(page, live_server, chat_id, (("alice", "what's the price of NVDA?"),))

    wait_until_settled(page, live_server, chat_id, 1)

    client = folded_in_the_browser(page, live_server, chat_id)

    requests = cast(list[dict[str, Any]], client["requests"])

    assert len(requests) == 1

    only = requests[0]

    assert only["kind"] == "new", f"the fold read the intake kind as {only['kind']!r}"

    assert "ack" in only["postedParts"], f"posted parts were {only['postedParts']!r}"

    assert only["discardedResults"] == 0

    assert "RequestCreated" in only["enteredAt"]


def test_a_cancel_the_rules_asked_about_is_folded_as_asking_nobody_s_model(
    page: Page, live_server: str
) -> None:
    """Part B1 made a rule able to ask a clarification, so the pane has to be able to draw one."""
    chat_id = "projection-clarify"

    set_fake_speed(live_server, LIVE_WINDOW_SPEED)

    try:
        drive(
            page,
            live_server,
            chat_id,
            (
                ("carol", "what's the price of MSFT?"),
                ("carol", "what's the price of QQQ?"),
                ("carol", "never mind"),
            ),
        )

        wait_until_settled(page, live_server, chat_id, 2)
    finally:
        set_fake_speed(live_server, SETTLED_SPEED)

    client = folded_in_the_browser(page, live_server, chat_id)

    clarifications = cast(list[dict[str, Any]], client["clarifications"])

    assert len(clarifications) >= 1, "the rules asked which request to cancel and the fold lost it"

    asked = clarifications[0]

    assert asked["about"] == "cancel"

    assert asked["askedByTheModel"] is False
