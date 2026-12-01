"""The UI tests: what a person actually does, driven through a real browser.

These are the only tests that exercise the page's own JavaScript. Everything below them is held by
the unit and contract suites, so what is left for a browser is the part no other test can reach:
that the markup, the stylesheet and the script together turn a typed line into a visible answer.

They carry the `ui` marker and are deselected by default, because they need a browser binary that
`make check` does not install.
"""

import pytest
from playwright.sync_api import Page, expect

ANSWER_TIMEOUT_MS = 20_000

SHORT_TIMEOUT_MS = 6_000

A_PRICE_QUESTION = "what's the price of NVDA?"

A_SECOND_QUESTION = "how did AMD do last year?"

PYTEST_PLAYWRIGHT_DEPRECATION = (
    "ignore:Session-scoped fixtures defined as instance methods are deprecated:Warning"
)
"""One warning raised inside `pytest-playwright`, suppressed here and nowhere else.

The suite turns warnings into errors and `test_conventions.py` holds `pyproject.toml` to that, so
this is scoped to the module that provokes it rather than loosened for everything. It is the
plugin's own fixture style under a future pytest, which no change here can fix.
"""

pytestmark = [pytest.mark.ui, pytest.mark.filterwarnings(PYTEST_PLAYWRIGHT_DEPRECATION)]


def open_demo(page: Page, base: str, chat_id: str) -> None:
    """Open the page on its own chat and wait until it has drawn itself.

    The chat id goes in the URL because one server serves the whole module: without it every test
    would speak into the same transcript, and a test that counts messages would read the ones the
    test before it sent.

    Args:
        page: The browser page.
        base: The server's base URL.
        chat_id: The chat this test speaks into.
    """
    page.goto(f"{base}/?chat={chat_id}", wait_until="domcontentloaded")

    expect(page.locator("#userSwitcher button").first).to_be_visible(timeout=SHORT_TIMEOUT_MS)


def say(page: Page, text: str) -> None:
    """Type one line and send it.

    Args:
        page: The browser page.
        text: What to say.
    """
    box = page.locator("#message")

    box.click()

    box.fill(text)

    page.locator("#send").click()


def test_a_question_gets_an_acknowledgement_and_an_answer(page: Page, live_server: str) -> None:
    """The whole point, through the surface a person uses.

    The acknowledgement matters as much as the answer: it is what tells somebody the bot heard
    them while a worker is still running.
    """
    open_demo(page, live_server, "ack-and-answer")

    say(page, A_PRICE_QUESTION)

    expect(page.locator(".turn.fromMember").first).to_contain_text("NVDA")

    expect(page.locator(".reaction").first).to_be_visible(timeout=ANSWER_TIMEOUT_MS)

    expect(page.locator(".turn.fromBot").first).to_contain_text("NVDA", timeout=ANSWER_TIMEOUT_MS)


def test_a_reply_shows_the_message_it_quotes(page: Page, live_server: str) -> None:
    """A quote above a reply is how a reader tells which question an answer belongs to."""
    open_demo(page, live_server, "reply-quote")

    say(page, A_PRICE_QUESTION)

    expect(page.locator(".turn.fromBot").first).to_be_visible(timeout=ANSWER_TIMEOUT_MS)

    page.locator(".turn.fromMember .replyButton").first.click()

    expect(page.locator("#replyingTo")).to_be_visible()

    say(page, "make that the last 3 months")

    quoted = page.locator(".turn.fromMember .quote").first

    expect(quoted).to_be_visible(timeout=SHORT_TIMEOUT_MS)

    expect(quoted).to_contain_text("NVDA")


def test_two_members_overlapping_both_get_answered(page: Page, live_server: str) -> None:
    """The claim the project exists for: a second question does not wait for the first.

    The quick one is asked second and is expected to land first, which is what the scheduler is
    for. Both answers have to arrive, which is the part a reader would notice if it broke.
    """
    open_demo(page, live_server, "overlapping")

    say(page, "compare NVDA and AMD over 2025 on return and drawdown")

    page.locator("#userSwitcher button", has_text="bob").click()

    say(page, A_PRICE_QUESTION)

    expect(page.locator(".turn.fromBot")).to_have_count(2, timeout=ANSWER_TIMEOUT_MS)


def test_the_event_panel_shows_the_request_and_can_be_hidden(page: Page, live_server: str) -> None:
    """The panel is what makes the ordering visible, and it has to get out of the way."""
    open_demo(page, live_server, "event-panel")

    say(page, A_PRICE_QUESTION)

    expect(page.locator("#requestRows tr").first).to_contain_text(
        "alice", timeout=ANSWER_TIMEOUT_MS
    )

    expect(page.locator("#events li").first).to_be_visible()

    toggle = page.locator("#panelToggle")

    toggle.click()

    expect(page.locator("#eventPanel")).to_be_hidden()

    expect(toggle).to_have_attribute("aria-expanded", "false")

    toggle.click()

    expect(page.locator("#eventPanel")).to_be_visible()


def test_an_event_row_prints_the_field_that_explains_it(page: Page, live_server: str) -> None:
    """An event's name alone does not say what it decided, so the row carries the field too.

    Six of the demo scenarios point at a payload value -- the kind a burst was decided as, the
    mode an amendment took, the reason a result was thrown away. Those used to be reachable only
    through the inspector, which chatter and clarification events do not even have, because they
    carry no request id. The row prints them now, and this is the test that says so.
    """
    open_demo(page, live_server, "event-notes")

    say(page, A_PRICE_QUESTION)

    decided = page.locator("#events li", has_text="IntakeDecided").first

    expect(decided, "no IntakeDecided reached the log").to_be_visible(timeout=ANSWER_TIMEOUT_MS)

    note = decided.locator(".eventNote")

    expect(note, "the decided row does not say what the burst was decided as").to_have_text(
        "kind=new", timeout=SHORT_TIMEOUT_MS
    )


def test_the_speed_control_changes_what_the_server_reports(page: Page, live_server: str) -> None:
    """A toggle that changes nothing is decoration, so this reads the value back off the server."""
    open_demo(page, live_server, "speed")

    page.locator("#speed").fill("2")

    page.locator("#speed").dispatch_event("change")

    expect(page.locator("#speedOut")).to_contain_text("2.00")

    answered = page.request.get(live_server + "/controls")

    assert answered.json()["fake_speed"] == 2.0


def test_a_reload_restores_the_transcript(page: Page, live_server: str) -> None:
    """The page holds no state of its own: everything it shows came from the log.

    A transcript that lived in the browser would vanish on reload, and a member rejoining a chat
    would see an empty room.
    """
    open_demo(page, live_server, "reload")

    say(page, A_PRICE_QUESTION)

    expect(page.locator(".turn.fromBot").first).to_be_visible(timeout=ANSWER_TIMEOUT_MS)

    before = page.locator(".turn").count()

    page.reload(wait_until="domcontentloaded")

    expect(page.locator(".turn")).to_have_count(before, timeout=ANSWER_TIMEOUT_MS)

    expect(page.locator(".turn.fromBot").first).to_contain_text("NVDA")


def test_a_new_member_can_be_added_and_speaks_as_themselves(page: Page, live_server: str) -> None:
    """The switcher is not a fixed list of three, which the demo script needs."""
    open_demo(page, live_server, "new-member")

    page.locator("#newUser").fill("dave")

    page.locator("#addUserForm button").click()

    expect(page.locator("#userSwitcher button", has_text="dave")).to_have_attribute(
        "aria-pressed", "true"
    )

    say(page, A_SECOND_QUESTION)

    expect(page.locator(".turn.fromMember .sender").last).to_contain_text("dave")


def test_clicking_a_request_opens_its_own_history_and_nobody_else_s(
    page: Page, live_server: str
) -> None:
    """A reader asking what happened to one question gets that question's log and only that one.

    Two members ask different things, so a leak between them is visible as a word: the inspector
    opened on the AMD request must not mention NVDA anywhere. The first step has to be
    `RequestCreated`, which is the event the panel used to drop because it carries its request
    nested rather than named, and a `PostConfirmed` has to be there, which is the event the
    server cannot attribute at all and the page pairs to its intent through the post key.
    """
    open_demo(page, live_server, "inspect-one-request")

    say(page, A_SECOND_QUESTION)

    page.locator("#userSwitcher button", has_text="bob").click()

    say(page, A_PRICE_QUESTION)

    expect(page.locator(".turn.fromBot")).to_have_count(2, timeout=ANSWER_TIMEOUT_MS)

    page.locator("#requestRows tr", has_text="alice").click()

    expect(page.locator("#inspector")).to_be_visible(timeout=SHORT_TIMEOUT_MS)

    expect(page.locator("#inspectorQuestion")).to_contain_text("AMD", timeout=SHORT_TIMEOUT_MS)

    expect(page.locator("#inspectorEvents .step").first).to_contain_text(
        "RequestCreated", timeout=SHORT_TIMEOUT_MS
    )

    expect(page.locator("#inspectorEvents")).to_contain_text("PostConfirmed")

    expect(page.locator("#inspectorEvents")).not_to_contain_text("NVDA")


def test_the_inspector_can_be_closed_again(page: Page, live_server: str) -> None:
    """The panel has to give the table back, since it sits between the rows and the controls."""
    open_demo(page, live_server, "inspect-close")

    say(page, A_PRICE_QUESTION)

    expect(page.locator("#requestRows tr").first).to_contain_text(
        "alice", timeout=ANSWER_TIMEOUT_MS
    )

    page.locator("#requestRows tr").first.click()

    expect(page.locator("#inspector")).to_be_visible(timeout=SHORT_TIMEOUT_MS)

    page.locator("#inspectorClose").click()

    expect(page.locator("#inspector")).to_be_hidden()
