"""One test per demo scenario, driven through the panel a presenter really clicks.

Each test opens an empty chat of its own, clicks one scenario button and then reads the two
surfaces a room watches: the transcript and the event log. Nothing here reads the scenario files,
so a test fails when the page stops showing what `.reports/scenario-table.md` promises rather than
when the data behind it is edited. Nothing here touches the speed control either: a run sets the
pace its own scenario was written for, and three of the thresholds these scenarios turn on are
real seconds that no speed scales. Every wait is bounded and carries its own message, because a
scenario that never finishes has to say so.
"""

import re

import pytest
from playwright.sync_api import Locator, Page, expect

SCENARIO_TIMEOUT_MS = 30_000
"""How long a whole scenario may take to play out before the test gives up on it.

Generous rather than tight, and well short of the per-test timeout, so a scenario that stalls
fails with the message of the wait it stalled in rather than being killed from outside.
"""

SHORT_TIMEOUT_MS = 6_000

QUIET_MS = 2_000
"""How long to keep watching after the last request finished, before asserting an absence.

The page polls several times inside this, so a post that was coming has arrived by the end of it.
"""

WORKING_STATES = ("WAITING", "QUEUED", "RUNNING", "READY")
"""The four states a request can sit in while there is still work to do.

A chat with none of them left is a chat that has stopped, which is what makes an absence worth
asserting. The other three states - POSTED, CANCELLED and FAILED - are terminal.
"""

RUSH_HOUR_QUESTIONS = 5
"""How many questions arrive at once in the rush-hour scenario, as the table describes it."""

MENTIONS_AMD = re.compile("AMD", re.IGNORECASE)

MENTIONS_SORRY = re.compile("sorry", re.IGNORECASE)

MARKED_STATUS = re.compile(r"\bstatus\b")

MARKED_FENCED = re.compile(r"\bfenced\b")

PYTEST_PLAYWRIGHT_DEPRECATION = (
    "ignore:Session-scoped fixtures defined as instance methods are deprecated:Warning"
)

pytestmark = [pytest.mark.ui, pytest.mark.filterwarnings(PYTEST_PLAYWRIGHT_DEPRECATION)]


def member_turns(page: Page) -> Locator:
    """Return every message a member sent, in the order the transcript draws them.

    Args:
        page: The browser page.

    Returns:
        The member turns.
    """
    found = page.locator(".turn.fromMember")

    return found


def turns_from(page: Page, sender: str) -> Locator:
    """Return every message one named member sent.

    Args:
        page: The browser page.
        sender: The member's name, as the transcript prints it.

    Returns:
        That member's turns.
    """
    found = page.locator(f'.turn.fromMember:has(.sender:text-is("{sender}"))')

    return found


def bot_turns(page: Page) -> Locator:
    """Return everything the bot posted, holding lines included.

    Args:
        page: The browser page.

    Returns:
        The bot's turns.
    """
    found = page.locator(".turn.fromBot")

    return found


def answers(page: Page) -> Locator:
    """Return the bot's real posts: everything it said that is not a holding line.

    The page marks a post a status when it opens with one of the holding prefixes, which is how an
    "On it", an "Updated #2" and a "Quick take" are told apart from the answer itself. An apology
    for a failed request is not a holding line, so it counts here.

    Args:
        page: The browser page.

    Returns:
        The bot's non-status turns.
    """
    found = page.locator(".turn.fromBot:not(.status)")

    return found


def status_posts(page: Page) -> Locator:
    """Return the bot's holding lines.

    Args:
        page: The browser page.

    Returns:
        The bot's status turns.
    """
    found = page.locator(".turn.fromBot.status")

    return found


def events_named(page: Page, kind: str) -> Locator:
    """Return every line of the event log recording one kind of event.

    Args:
        page: The browser page.
        kind: The event type's name, as the log prints it.

    Returns:
        The matching log lines.

    """
    found = page.locator("#events li:not(.empty)", has_text=kind)

    return found


def request_rows(page: Page) -> Locator:
    """Return the live-requests table's rows, without its "nothing running" placeholder.

    Args:
        page: The browser page.

    Returns:
        The request rows.
    """
    found = page.locator("#requestRows tr:not(.empty)")

    return found


def state_badges(page: Page) -> Locator:
    """Return every state badge in the live-requests table, whatever state it names.

    Args:
        page: The browser page.

    Returns:
        The badges.
    """
    found = page.locator("#requestRows .state")

    return found


def rows_in_state(page: Page, state: str) -> Locator:
    """Return the live-requests rows sitting in one state.

    Args:
        page: The browser page.
        state: The state's name, as the badge prints it.

    Returns:
        The badges of the rows in that state.
    """
    found = page.locator(f"#requestRows .state.{state}")

    return found


def attempts_cell(page: Page, row: int) -> Locator:
    """Return the attempts cell of one request row, which the table heads "Tries".

    Args:
        page: The browser page.
        row: Which row, counted from zero in arrival order.

    Returns:
        The cell.
    """
    line = request_rows(page).nth(row)

    found = line.locator("td").nth(5)

    return found


def lanes(page: Page) -> Locator:
    """Return one lane per request, in arrival order.

    Args:
        page: The browser page.

    Returns:
        The lanes.
    """
    found = page.locator("#requestLanes .lane")

    return found


def posted_parts(page: Page, part: str) -> Locator:
    """Return the chips recording one kind of post, across every lane.

    A lane carries one chip per post the chat decided to send for that request, named by its part:
    an answer is "full", a holding take is "fast", an apology is "apology". Counting chips is how a
    test says what was posted and what was not without reading any of the words.

    Args:
        page: The browser page.
        part: The part to count.

    Returns:
        The chips for that part.
    """
    found = page.locator(f'#requestLanes .lanePart[data-part="{part}"]')

    return found


def body_text(turn: Locator) -> str:
    """Return what one turn actually says, without the quote above it.

    Args:
        turn: The turn to read.

    Returns:
        The message's own words.
    """
    body = turn.locator(".bubble > span")

    text = body.inner_text()

    return text


def quote_text(turn: Locator) -> str:
    """Return the line quoted above one turn, which is how a reader pairs an answer to a question.

    Args:
        turn: The turn to read.

    Returns:
        The quoted line, as "who: what".
    """
    quote = turn.locator(".quote")

    expect(
        quote, "that turn quotes nothing, so no reader could tell what it answers"
    ).to_be_visible(timeout=SHORT_TIMEOUT_MS)

    text = quote.inner_text()

    return text


def answer_quotes(page: Page) -> list[str]:
    """Return the quoted line above every answer, in transcript order.

    Args:
        page: The browser page.

    Returns:
        One quoted line per answer.
    """
    posts = answers(page)

    total = posts.count()

    collected: list[str] = []

    position = 0

    while position < total:
        collected.append(quote_text(posts.nth(position)))

        position = position + 1

    return collected


def quoted_somewhere(quotes: list[str], line: str) -> bool:
    """Say whether one message is quoted by any of the answers.

    Args:
        quotes: The quoted lines, as `answer_quotes` returns them.
        line: The message to look for.

    Returns:
        True if some answer quotes it.
    """
    found = False

    for one_quote in quotes:
        if line in one_quote:
            found = True

    return found


def version_of_event(page: Page, kind: str, which: int) -> int:
    """Return the chat version one event was logged at, so two events can be put in order.

    The log prints the version beside every line and versions only ever climb, so comparing two of
    them is how a test asserts that one thing happened before another.

    Args:
        page: The browser page.
        kind: The event type's name.
        which: Which event of that kind, counted from zero.

    Returns:
        The version it was logged at.
    """
    logged = events_named(page, kind)

    total = logged.count()

    assert total > which, (
        f"the event log holds {total} {kind} events, so there is no number {which + 1}"
    )

    chip = logged.nth(which).locator(".version")

    printed = chip.inner_text()

    version = int(printed)

    return version


def wait_for_event(page: Page, kind: str) -> None:
    """Wait until one kind of event has reached the log at least once.

    Args:
        page: The browser page.
        kind: The event type's name.
    """
    logged = events_named(page, kind)

    expect(logged, f"no {kind} ever reached the event log").not_to_have_count(
        0, timeout=SCENARIO_TIMEOUT_MS
    )


def wait_for_member_lines(page: Page, how_many: int) -> None:
    """Wait until the scenario has said every line the table gives it.

    Args:
        page: The browser page.
        how_many: How many member messages the scenario table describes.
    """
    expect(
        member_turns(page),
        f"the scenario never reached {how_many} member messages in the transcript",
    ).to_have_count(how_many, timeout=SCENARIO_TIMEOUT_MS)


def wait_until_quiet(page: Page) -> None:
    """Wait until no request is working any more, then keep watching a little longer.

    An absence is only worth asserting once the chat has stopped: every request has reached a
    terminal state and several polls have gone by with nothing new. The extra watching is what
    turns "nothing has arrived yet" into "nothing is going to".

    Args:
        page: The browser page.
    """
    for one_state in WORKING_STATES:
        still_working = rows_in_state(page, one_state)

        expect(
            still_working,
            f"a request was still {one_state} long after the scenario should have finished",
        ).to_have_count(0, timeout=SCENARIO_TIMEOUT_MS)

    page.wait_for_timeout(QUIET_MS)


def open_demo(page: Page, base: str, chat_id: str) -> None:
    """Open the page on a chat of this test's own and wait until it has drawn itself.

    The chat id goes in the URL so that a panel which never switches chats fails on an empty
    transcript rather than on whatever the test before it said.

    Args:
        page: The browser page.
        base: The server's base URL.
        chat_id: The chat to open before the panel hands this test another.
    """
    page.goto(f"{base}/?chat={chat_id}", wait_until="domcontentloaded")

    expect(
        page.locator("#userSwitcher button").first, "the page never drew its member switcher"
    ).to_be_visible(timeout=SHORT_TIMEOUT_MS)


def start_scenario(page: Page, slug: str, label: str) -> None:
    """Click one scenario's button and wait until its own chat has started playing.

    The click starts the scenario in a fresh chat and switches to it, which the page does by
    loading itself again on a new query string, so the wait after it has to survive a navigation.
    A member message is that proof: the chat this test opened for itself was empty.

    Args:
        page: The browser page.
        slug: The scenario's slug, which its button names.
        label: The label the scenario table gives that button.
    """
    button = page.locator(f'#demoScenarios .scenarioButton[data-scenario="{slug}"]')

    expect(button, f"the demo panel offers no button for {slug}").to_be_visible(
        timeout=SHORT_TIMEOUT_MS
    )

    expect(button, f"the {slug} button is not the one the table labels {label!r}").to_contain_text(
        label
    )

    described = button.get_attribute("title")

    assert described is not None, f"the {slug} button carries no description to hover"

    assert described != "", f"the {slug} button's description is empty"

    button.click()

    expect(
        member_turns(page).first,
        f"{slug} put no member message in a transcript, so its chat never started",
    ).to_be_visible(timeout=SCENARIO_TIMEOUT_MS)


def test_fast_beats_slow_answers_the_question_asked_second_first(
    page: Page, live_server: str
) -> None:
    """The claim the project exists for: the quick answer overtakes the one asked first.

    The overtake is asserted against the messages themselves rather than against any word in them.
    The first answer must quote the question asked second and the second answer the question asked
    first, which is the whole inversion. The lanes show the quick request opening and closing
    inside the deep one, and no settled page keeps that, so the transcript carries the claim.
    """
    open_demo(page, live_server, "demo-fast-beats-slow")

    start_scenario(page, "fast-beats-slow", "Fast beats slow")

    wait_for_member_lines(page, 2)

    expect(answers(page), "the two questions did not both get an answer").to_have_count(
        2, timeout=SCENARIO_TIMEOUT_MS
    )

    wait_until_quiet(page)

    asked_first = body_text(member_turns(page).nth(0))

    asked_second = body_text(member_turns(page).nth(1))

    first_quote = quote_text(answers(page).nth(0))

    second_quote = quote_text(answers(page).nth(1))

    assert asked_second in first_quote, (
        f"the first answer quotes {first_quote!r}, which is not the question asked second"
    )

    assert asked_first in second_quote, (
        f"the second answer quotes {second_quote!r}, which is not the question asked first"
    )

    expect(answers(page), "an answer arrived after the scenario had finished").to_have_count(2)


def test_rush_hour_answers_all_five_and_makes_the_fourth_wait_for_a_slot(
    page: Page, live_server: str
) -> None:
    """Five questions at once: everybody is answered and the last one waits for a slot to free.

    Which requests are RUNNING and which are QUEUED is a moment nothing records, so the cap is
    read off the order of the log instead: the last worker cannot have started until a result was
    ready to free a slot for it. That holds whatever the cap is, which the table gives two
    different ways. The end state carries the rest - five requests, five posted rows, five
    answers, and one worker each.
    """
    open_demo(page, live_server, "demo-rush-hour")

    start_scenario(page, "rush-hour", "Rush hour")

    wait_for_member_lines(page, RUSH_HOUR_QUESTIONS)

    wait_until_quiet(page)

    expect(
        events_named(page, "RequestCreated"), "the five questions did not make five requests"
    ).to_have_count(RUSH_HOUR_QUESTIONS)

    expect(rows_in_state(page, "POSTED"), "not all five requests reached POSTED").to_have_count(
        RUSH_HOUR_QUESTIONS
    )

    expect(answers(page), "the five questions did not all get an answer").to_have_count(
        RUSH_HOUR_QUESTIONS
    )

    expect(
        events_named(page, "WorkerStarted"), "the five requests did not run one worker each"
    ).to_have_count(RUSH_HOUR_QUESTIONS)

    last_worker_started = version_of_event(page, "WorkerStarted", RUSH_HOUR_QUESTIONS - 1)

    first_result_ready = version_of_event(page, "ResultReady", 0)

    assert last_worker_started > first_result_ready, (
        f"the last worker started at version {last_worker_started}, before any result was ready at "
        f"version {first_result_ready}, so all five ran at once and nothing ever queued"
    )


def test_split_message_turns_three_lines_into_one_request(page: Page, live_server: str) -> None:
    """Three lines inside the burst window are one question, not three.

    The event log is where this is visible and where it would be visible if it broke: three
    messages arrived and exactly one request came out of them, answered once.
    """
    open_demo(page, live_server, "demo-split-message")

    start_scenario(page, "split-message", "Split message")

    wait_for_member_lines(page, 3)

    wait_until_quiet(page)

    expect(
        events_named(page, "MessageReceived"), "the three lines did not all reach the log"
    ).to_have_count(3)

    expect(
        events_named(page, "RequestCreated"),
        "the three lines of one burst did not become exactly one request",
    ).to_have_count(1)

    expect(answers(page), "one burst was not answered exactly once").to_have_count(1)

    expect(posted_parts(page, "full"), "one burst posted more than one answer").to_have_count(1)


def test_friends_chatting_leaves_the_bot_silent(page: Page, live_server: str) -> None:
    """Two members talking to each other is not a question, and the bot says nothing at all.

    This is the scenario whose point is an absence, so it waits for the chat to stop before
    asserting one: intake recorded that it was ignoring the talk, no request was ever created, the
    table is empty and the transcript holds nothing from the bot.
    """
    open_demo(page, live_server, "demo-friends-chatting")

    start_scenario(page, "friends-chatting", "Friends chatting")

    expect(turns_from(page, "alice").first, "alice never said anything").to_be_visible(
        timeout=SCENARIO_TIMEOUT_MS
    )

    expect(turns_from(page, "carol").first, "carol never said anything").to_be_visible(
        timeout=SCENARIO_TIMEOUT_MS
    )

    wait_for_event(page, "ChatterIgnored")

    wait_until_quiet(page)

    expect(
        events_named(page, "IntakeDecided"), "intake never recorded a decision about the talk"
    ).not_to_have_count(0)

    expect(
        events_named(page, "RequestCreated"), "chatter between two members created a request"
    ).to_have_count(0)

    expect(bot_turns(page), "the bot joined a conversation nobody asked it about").to_have_count(0)

    expect(state_badges(page), "the live-requests table is not empty").to_have_count(0)

    expect(lanes(page), "a lane was drawn for a chat with no requests in it").to_have_count(0)


def test_edit_steer_takes_the_amendment_into_the_running_worker(
    page: Page, live_server: str
) -> None:
    """An edit early in a run steers the worker instead of starting again.

    The amendment has to be recorded before the steer, which is the pair of events the log shows,
    and the request must end up posted at revision 2 with one answer behind it. One "full" chip on
    the lane is how the test says the first version was never posted.
    """
    open_demo(page, live_server, "demo-edit-steer")

    start_scenario(page, "edit-steer", "Edit mid-run (steer)")

    wait_for_member_lines(page, 2)

    wait_for_event(page, "RequestAmended")

    wait_for_event(page, "WorkerSteered")

    wait_until_quiet(page)

    amended_at = version_of_event(page, "RequestAmended", 0)

    steered_at = version_of_event(page, "WorkerSteered", 0)

    assert amended_at < steered_at, (
        f"the worker was steered at version {steered_at}, before the amendment at {amended_at}"
    )

    expect(events_named(page, "RequestCreated"), "the edit started a second request").to_have_count(
        1
    )

    expect(answers(page), "a steered request was not answered exactly once").to_have_count(1)

    expect(
        posted_parts(page, "full"), "more than one version of the answer was posted"
    ).to_have_count(1)

    expect(
        lanes(page).first.locator(".lanePosted"), "the answer that posted was not revision 2"
    ).to_contain_text("posted at 2")


def test_edit_restart_runs_a_second_worker_and_posts_once(page: Page, live_server: str) -> None:
    """An edit that changes the tickers cannot be steered, so the run starts again.

    Two workers for one request and no steer at all is the restart. Only one answer may post, it
    has to be the one at revision 2, and it has to be about the ticker the edit asked for.
    """
    open_demo(page, live_server, "demo-edit-restart")

    start_scenario(page, "edit-restart", "Edit mid-run (restart)")

    wait_for_member_lines(page, 2)

    wait_until_quiet(page)

    expect(events_named(page, "RequestCreated"), "the edit started a second request").to_have_count(
        1
    )

    expect(
        events_named(page, "WorkerStarted"), "the subject change did not start a second worker"
    ).to_have_count(2)

    expect(
        events_named(page, "WorkerSteered"), "a changed subject was steered instead of restarted"
    ).to_have_count(0)

    expect(answers(page), "a restarted request was not answered exactly once").to_have_count(1)

    expect(
        posted_parts(page, "full"), "both the original run and the restart posted an answer"
    ).to_have_count(1)

    expect(
        lanes(page).first.locator(".lanePosted"), "the answer that posted was not revision 2"
    ).to_contain_text("posted at 2")

    expect(
        answers(page).first, "the answer is not about the ticker the edit asked for"
    ).to_contain_text(MENTIONS_AMD)


def test_edit_at_the_wire_fences_the_stale_answer_and_posts_once(
    page: Page, live_server: str
) -> None:
    """An edit landing in the run's last moment loses its race, and nobody sees two answers.

    This is the one scenario that pins its own speed, because an edit that has to arrive in the
    final quarter of a run cannot be timed at every speed at once, so the test leaves the control
    alone. What it reads is the discard: a result thrown away, the fence mark on the lane, and
    still exactly one answer, posted at revision 2.
    """
    open_demo(page, live_server, "demo-edit-at-the-wire")

    start_scenario(page, "edit-at-the-wire", "Edit just as it finishes")

    wait_for_member_lines(page, 2)

    wait_for_event(page, "ResultDiscarded")

    wait_until_quiet(page)

    expect(
        events_named(page, "RequestCreated"), "the late edit started a second request"
    ).to_have_count(1)

    fence = page.locator("#requestLanes .laneFence")

    expect(fence, "the lane carries no fence mark for the result it threw away").to_have_count(1)

    expect(fence, "the fence mark says nothing was discarded").not_to_have_attribute(
        "data-discarded", "0"
    )

    expect(lanes(page).first, "the fenced lane is not marked as one").to_have_class(MARKED_FENCED)

    expect(answers(page), "the fenced run posted an answer of its own").to_have_count(1)

    expect(
        posted_parts(page, "full"), "a stale answer was posted alongside the fresh one"
    ).to_have_count(1)

    expect(
        lanes(page).first.locator(".lanePosted"), "the answer that posted was not revision 2"
    ).to_contain_text("posted at 2")


def test_edit_too_late_becomes_a_follow_up_question(page: Page, live_server: str) -> None:
    """An edit arriving after the answer cannot change it, so it is answered as its own question.

    The posted request keeps revision 1 and is never amended; the edit gets a second request and a
    second answer, and that answer has to quote the edit rather than the question before it.
    """
    open_demo(page, live_server, "demo-edit-too-late")

    start_scenario(page, "edit-too-late", "Edit too late")

    wait_for_member_lines(page, 2)

    wait_for_event(page, "AmendRejected")

    wait_until_quiet(page)

    expect(
        events_named(page, "RequestAmended"), "a posted request was amended after it had answered"
    ).to_have_count(0)

    expect(
        events_named(page, "RequestCreated"), "the late edit was not answered as its own question"
    ).to_have_count(2)

    expect(
        answers(page), "the question and the late edit did not both get an answer"
    ).to_have_count(2)

    edit_line = body_text(member_turns(page).nth(1))

    second_quote = quote_text(answers(page).nth(1))

    assert edit_line in second_quote, (
        f"the second answer quotes {second_quote!r}, which is not the edit that came after it"
    )

    expect(
        lanes(page).first.locator(".laneRevision"), "the first request moved off revision 1"
    ).to_contain_text("rev 1")


def test_never_mind_one_cancels_the_request_and_posts_nothing(page: Page, live_server: str) -> None:
    """Saying never mind to a single question drops it, and the chat stays empty of answers.

    The point of this one is the absence, so the test waits for the chat to stop and then asserts
    it: the request was cancelled, its row says CANCELLED, and no answer was ever even planned.
    """
    open_demo(page, live_server, "demo-never-mind-one")

    start_scenario(page, "never-mind-one", "Never mind (one question)")

    wait_for_member_lines(page, 2)

    wait_for_event(page, "RequestCancelled")

    wait_until_quiet(page)

    expect(
        events_named(page, "RequestCancelled"), "one question was not cancelled exactly once"
    ).to_have_count(1)

    expect(rows_in_state(page, "CANCELLED"), "no row says the request was cancelled").to_have_count(
        1
    )

    expect(answers(page), "a cancelled question was answered anyway").to_have_count(0)

    expect(
        posted_parts(page, "full"), "an answer was planned for a cancelled question"
    ).to_have_count(0)


def test_never_mind_two_asks_which_one_and_cancels_only_that_one(
    page: Page, live_server: str
) -> None:
    """With two questions open, "never mind" is ambiguous, so the bot asks and the reply decides.

    The log has to show the question asked, the reply recorded and then one cancel, in that order.
    Two requests and no more: settling an ambiguity is not a new question. One of the pair ends
    CANCELLED, the other POSTED, and exactly one answer goes out between them.
    """
    open_demo(page, live_server, "demo-never-mind-two")

    start_scenario(page, "never-mind-two", "Never mind (two questions)")

    wait_for_event(page, "ClarificationAsked")

    wait_for_event(page, "ClarificationAnswered")

    wait_for_event(page, "RequestCancelled")

    wait_until_quiet(page)

    expect(
        events_named(page, "ClarificationAsked"), "the bot did not ask which question to drop"
    ).to_have_count(1)

    expect(
        events_named(page, "ClarificationAnswered"), "the reply did not settle the clarification"
    ).to_have_count(1)

    expect(
        events_named(page, "RequestCancelled"), "the reply did not cancel exactly one request"
    ).to_have_count(1)

    expect(
        events_named(page, "RequestCreated"), "settling the clarification created a third request"
    ).to_have_count(2)

    asked_at = version_of_event(page, "ClarificationAsked", 0)

    answered_at = version_of_event(page, "ClarificationAnswered", 0)

    cancelled_at = version_of_event(page, "RequestCancelled", 0)

    assert asked_at < answered_at, (
        f"the clarification was answered at version {answered_at}, before it was asked at "
        f"{asked_at}"
    )

    assert answered_at < cancelled_at, (
        f"a request was cancelled at version {cancelled_at}, before the reply at {answered_at}"
    )

    expect(rows_in_state(page, "CANCELLED"), "neither question was cancelled").to_have_count(1)

    expect(rows_in_state(page, "POSTED"), "the question she kept was not answered").to_have_count(1)

    expect(posted_parts(page, "full"), "the pair posted more than one answer").to_have_count(1)


def test_follow_up_waits_for_the_answer_it_builds_on(page: Page, live_server: str) -> None:
    """A question about the last answer waits for it, and the lanes show what it waits for.

    The dependency is drawn as an arrow from the follow-up to the request it needs, and the two
    answers have to come out in that order: the first quoting the first question, the second
    quoting the follow-up.
    """
    open_demo(page, live_server, "demo-follow-up-waits")

    start_scenario(page, "follow-up-waits", "Follow-up waits")

    wait_for_member_lines(page, 2)

    wait_until_quiet(page)

    expect(lanes(page), "the two questions did not draw two lanes").to_have_count(2)

    waits_for = lanes(page).nth(0).get_attribute("data-request-id")

    waiter = lanes(page).nth(1).get_attribute("data-request-id")

    assert waits_for is not None, "the first lane names no request"

    assert waiter is not None, "the second lane names no request"

    expect(
        lanes(page).nth(1), "the follow-up does not say it depends on the question before it"
    ).to_have_attribute("data-depends-on", waits_for)

    arrow = page.locator(f'#requestLanes .laneArrow[data-from="{waiter}"]')

    expect(arrow, "no arrow was drawn from the follow-up to what it waits for").to_have_count(1)

    expect(arrow, "the follow-up's arrow points somewhere else").to_have_attribute(
        "data-to", waits_for
    )

    expect(
        answers(page), "the question and its follow-up did not both get an answer"
    ).to_have_count(2)

    asked_first = body_text(member_turns(page).nth(0))

    asked_second = body_text(member_turns(page).nth(1))

    first_quote = quote_text(answers(page).nth(0))

    second_quote = quote_text(answers(page).nth(1))

    assert asked_first in first_quote, (
        f"the first answer quotes {first_quote!r}, so the follow-up was released out of order"
    )

    assert asked_second in second_quote, (
        f"the second answer quotes {second_quote!r}, so the follow-up was released out of order"
    )


def test_someone_else_editing_asks_a_question_of_their_own(page: Page, live_server: str) -> None:
    """Only the member who asked may edit, so another member's reply is a question, not an edit.

    Nothing may be amended anywhere. There have to be two requests, one lane for each member in
    the order they spoke, and two answers between them quoting both lines.
    """
    open_demo(page, live_server, "demo-someone-else-edits")

    start_scenario(page, "someone-else-edits", "Someone else edits")

    wait_for_member_lines(page, 2)

    wait_until_quiet(page)

    expect(
        events_named(page, "RequestAmended"),
        "somebody else's reply amended another member's request",
    ).to_have_count(0)

    expect(
        events_named(page, "RequestCreated"), "the second member's reply did not become a request"
    ).to_have_count(2)

    expect(lanes(page), "the two questions did not draw two lanes").to_have_count(2)

    expect(
        lanes(page).nth(0).locator(".laneWho"), "the first lane does not belong to bob"
    ).to_contain_text("bob")

    expect(
        lanes(page).nth(1).locator(".laneWho"), "the second lane does not belong to alice"
    ).to_contain_text("alice")

    expect(answers(page), "both members' questions did not both get an answer").to_have_count(2)

    quotes = answer_quotes(page)

    asked_by_bob = body_text(member_turns(page).nth(0))

    asked_by_alice = body_text(member_turns(page).nth(1))

    assert quoted_somewhere(quotes, asked_by_bob), (
        f"no answer quotes bob's question; the answers quote {quotes!r}"
    )

    assert quoted_somewhere(quotes, asked_by_alice), (
        f"no answer quotes alice's question; the answers quote {quotes!r}"
    )


def test_a_vague_question_is_asked_about_rather_than_guessed_at(
    page: Page, live_server: str
) -> None:
    """A line intake cannot read as a question gets a question back, not an answer.

    Nothing may be created from the vague line, so the live-requests table stays empty and the
    lanes stay empty with it, and the bot's single post is the clarification it asked for.
    """
    open_demo(page, live_server, "demo-vague-question")

    start_scenario(page, "vague-question", "Vague question")

    wait_for_member_lines(page, 1)

    wait_for_event(page, "ClarificationAsked")

    wait_until_quiet(page)

    expect(
        events_named(page, "ClarificationAsked"), "the bot did not ask about the vague line once"
    ).to_have_count(1)

    expect(
        events_named(page, "RequestCreated"), "a request was created from a line nobody understood"
    ).to_have_count(0)

    expect(bot_turns(page), "the bot posted something other than its one question").to_have_count(1)

    expect(state_badges(page), "the live-requests table is not empty").to_have_count(0)

    expect(lanes(page), "a lane was drawn for a question that was never created").to_have_count(0)


def test_a_flaky_api_is_retried_and_still_answers_once(page: Page, live_server: str) -> None:
    """A failed attempt is retried, and the retry does not mean the question is answered twice.

    Two tries in the table is the retry, one answer in the transcript is the point, and one "full"
    chip on the lane says the second attempt did not post an answer of its own.
    """
    open_demo(page, live_server, "demo-flaky-api")

    start_scenario(page, "flaky-api", "Flaky API")

    wait_for_member_lines(page, 1)

    wait_for_event(page, "WorkerFailed")

    wait_until_quiet(page)

    expect(request_rows(page), "one question did not make exactly one request").to_have_count(1)

    expect(attempts_cell(page, 0), "the table does not show a second attempt").to_have_text("2")

    expect(rows_in_state(page, "POSTED"), "the retried question was not posted").to_have_count(1)

    expect(answers(page), "a retried question was not answered exactly once").to_have_count(1)

    expect(posted_parts(page, "full"), "the retry posted an answer of its own").to_have_count(1)


def test_an_api_that_is_down_ends_in_an_apology_rather_than_silence(
    page: Page, live_server: str
) -> None:
    """When every attempt fails the bot says so, because going quiet looks the same as forgetting.

    The request has to end FAILED, the lane has to carry the apology and no answer, and the one
    thing the bot posted has to read as an apology.
    """
    open_demo(page, live_server, "demo-api-down")

    start_scenario(page, "api-down", "API down")

    wait_for_member_lines(page, 1)

    wait_for_event(page, "WorkerFailed")

    wait_until_quiet(page)

    expect(rows_in_state(page, "FAILED"), "an exhausted request did not end FAILED").to_have_count(
        1
    )

    expect(posted_parts(page, "apology"), "no apology was planned for the failure").to_have_count(1)

    expect(posted_parts(page, "full"), "a failed request posted an answer").to_have_count(0)

    expect(answers(page), "the bot went quiet instead of apologising").to_have_count(1)

    expect(answers(page).first, "what the bot posted does not read as an apology").to_contain_text(
        MENTIONS_SORRY
    )


def test_a_slow_quick_question_gets_a_holding_reply_then_the_answer(
    page: Page, live_server: str
) -> None:
    """A quick question running long is held, and the holding line is not mistaken for the answer.

    The table calls this two posts for one request. The page shows a third, because a run this
    long is also owed a status line, so what the test pins is the pair the scenario is about: one
    quick take and one answer, the holding lines all before it, their words different, both of
    them quoting the question.
    """
    open_demo(page, live_server, "demo-slow-quick-question")

    start_scenario(page, "slow-quick-question", "Slow quick question")

    wait_for_member_lines(page, 1)

    wait_for_event(page, "FastTakeReady")

    wait_until_quiet(page)

    expect(
        events_named(page, "RequestCreated"), "one slow question did not make exactly one request"
    ).to_have_count(1)

    expect(status_posts(page), "nothing was posted to hold the asker").not_to_have_count(0)

    expect(bot_turns(page).first, "the first post is not marked as a holding line").to_have_class(
        MARKED_STATUS
    )

    expect(bot_turns(page).last, "a holding line was posted after the answer").not_to_have_class(
        MARKED_STATUS
    )

    expect(answers(page), "one request did not post exactly one answer").to_have_count(1)

    expect(posted_parts(page, "fast"), "no quick take was planned").to_have_count(1)

    expect(posted_parts(page, "full"), "the real answer was never planned").to_have_count(1)

    holding = body_text(bot_turns(page).first)

    answer = body_text(bot_turns(page).last)

    assert holding != answer, f"the holding line and the answer say the same thing: {holding!r}"

    asked = body_text(member_turns(page).nth(0))

    holding_quote = quote_text(bot_turns(page).first)

    answer_quote = quote_text(bot_turns(page).last)

    assert asked in holding_quote, (
        f"the holding line quotes {holding_quote!r}, which is not the question"
    )

    assert asked in answer_quote, f"the answer quotes {answer_quote!r}, which is not the question"


WAITS_ON_SOMEONE_ELSE_HOVER = "Alice's follow-up in Bob's thread waits for Bob's long answer first."
"""What the scenario table promises the button says when a presenter hovers it."""


def events_for_request(page: Page, kind: str, request_id: str) -> Locator:
    """Return the log lines of one kind that belong to one named request.

    Every line the log draws for an event that carries a request hangs that request's id off the
    line as its hover title, which is the only place the page says whose event a line is. Reading
    it is how a test tells two members' requests apart when both produce the same kinds of event.

    Args:
        page: The browser page.
        kind: The event type's name, as the log prints it.
        request_id: The request whose lines to keep.

    Returns:
        That request's lines of that kind.
    """
    found = page.locator(f'#events li[title="{request_id}"]', has_text=kind)

    return found


def versions_for_request(page: Page, kind: str, request_id: str) -> list[int]:
    """Return the versions one request's events of one kind were logged at, oldest first.

    The log is drawn in the order the chat applied the events, so the list climbs: its first
    entry is that request's earliest event of the kind and its last entry the latest.

    Args:
        page: The browser page.
        kind: The event type's name.
        request_id: The request to read.

    Returns:
        One version per matching line.
    """
    logged = events_for_request(page, kind, request_id)

    total = logged.count()

    collected: list[int] = []

    position = 0

    while position < total:
        chip = logged.nth(position).locator(".version")

        printed = chip.inner_text()

        version = int(printed)

        collected.append(version)

        position = position + 1

    return collected


def versions_of_kind(page: Page, kind: str) -> list[int]:
    """Return the versions every event of one kind was logged at, whoever it belongs to.

    Args:
        page: The browser page.
        kind: The event type's name.

    Returns:
        One version per line of that kind, oldest first.
    """
    logged = events_named(page, kind)

    total = logged.count()

    collected: list[int] = []

    position = 0

    while position < total:
        version = version_of_event(page, kind, position)

        collected.append(version)

        position = position + 1

    return collected


def how_many_below(versions: list[int], limit: int) -> int:
    """Count the versions that come before one other version.

    Args:
        versions: The versions to count.
        limit: The version to count below.

    Returns:
        How many of them are lower than the limit.
    """
    counted = 0

    for one_version in versions:
        if one_version < limit:
            counted = counted + 1

    return counted


def test_waits_on_someone_else_holds_her_question_until_his_answer_is_confirmed(
    page: Page, live_server: str
) -> None:
    """Alice's question in bob's thread is her own question, and it waits for his answer to land.

    The wait is read off the versions the log prints rather than off the clock: no worker may
    start for her request until every post his request intended has been confirmed. The
    transcript carries the rest - both acks in asking order, his holding line and his answer
    before hers, and her answer last, quoting her own question rather than his.
    """
    open_demo(page, live_server, "demo-waits-on-someone-else")

    start_scenario(page, "waits-on-someone-else", "Waits on someone else")

    button = page.locator('#demoScenarios .scenarioButton[data-scenario="waits-on-someone-else"]')

    expect(
        button, "the button's hover text is not the one the scenario table promises"
    ).to_have_attribute("title", WAITS_ON_SOMEONE_ELSE_HOVER)

    wait_for_member_lines(page, 2)

    blocked_while_he_runs = page.locator(
        "#requestRows"
        ':has(tr:has(.state.RUNNING):has(td:text-is("bob")))'
        ':has(tr:has(.state.WAITING):has(td:text-is("alice")))'
    )

    expect(
        blocked_while_he_runs,
        "alice's request was never WAITING while bob's was still RUNNING, so nothing held her back",
    ).to_have_count(1, timeout=SCENARIO_TIMEOUT_MS)

    wait_until_quiet(page)

    expect(
        events_named(page, "RequestCreated"),
        "bob's question and alice's reply did not make exactly two requests",
    ).to_have_count(2)

    expect(
        events_named(page, "RequestAmended"),
        "alice's reply in bob's thread was taken as an edit of his question",
    ).to_have_count(0)

    expect(
        events_named(page, "IntakeDecided").nth(1).locator(".eventNote"),
        "alice's reply was not classified as a new question of her own",
    ).to_contain_text("kind=new")

    expect(lanes(page), "the two questions did not draw two lanes").to_have_count(2)

    expect(
        lanes(page).nth(0).locator(".laneWho"), "the first lane does not belong to bob"
    ).to_contain_text("bob")

    expect(
        lanes(page).nth(1).locator(".laneWho"), "the second lane does not belong to alice"
    ).to_contain_text("alice")

    expect(
        lanes(page).nth(0).locator(".laneRevision"),
        "bob's request moved off revision 1, so her reply edited his question",
    ).to_contain_text("rev 1")

    his_request = lanes(page).nth(0).get_attribute("data-request-id")

    her_request = lanes(page).nth(1).get_attribute("data-request-id")

    assert his_request is not None, "the first lane names no request"

    assert her_request is not None, "the second lane names no request"

    expect(lanes(page).nth(1), "her question does not say it depends on his").to_have_attribute(
        "data-depends-on", his_request
    )

    expect(member_turns(page).nth(0).locator(".sender"), "bob did not ask first").to_have_text(
        "bob"
    )

    expect(member_turns(page).nth(1).locator(".sender"), "alice did not ask second").to_have_text(
        "alice"
    )

    expect(
        member_turns(page).nth(0).locator(".reaction"),
        "bob's question was never acknowledged",
    ).to_have_count(1)

    expect(
        member_turns(page).nth(1).locator(".reaction"),
        "alice's question was never acknowledged",
    ).to_have_count(1)

    asked_by_him = body_text(member_turns(page).nth(0))

    asked_by_her = body_text(member_turns(page).nth(1))

    her_quote = quote_text(member_turns(page).nth(1))

    assert asked_by_him in her_quote, (
        f"alice's question quotes {her_quote!r}, so she did not reply in bob's thread"
    )

    expect(
        bot_turns(page).first, "bob's deep question got no holding reply before anything else"
    ).to_have_class(MARKED_STATUS)

    expect(
        bot_turns(page).last, "a holding line was posted after the last answer"
    ).not_to_have_class(MARKED_STATUS)

    expect(answers(page), "both questions did not both get an answer").to_have_count(2)

    expect(
        posted_parts(page, "full"), "the two requests did not post one answer each"
    ).to_have_count(2)

    first_answer_quote = quote_text(answers(page).nth(0))

    last_answer_quote = quote_text(bot_turns(page).last)

    assert asked_by_him in first_answer_quote, (
        f"the first answer quotes {first_answer_quote!r}, which is not bob's question"
    )

    assert asked_by_her in last_answer_quote, (
        f"the last post quotes {last_answer_quote!r}, so alice's answer did not come last"
    )

    assert asked_by_him not in last_answer_quote, (
        f"alice's answer quotes {last_answer_quote!r}, which is bob's question rather than hers"
    )

    expect(
        events_for_request(page, "RequestCreated", her_request),
        "alice's question was not created exactly once",
    ).to_have_count(1)

    expect(
        events_for_request(page, "ResultReady", his_request),
        "bob's question did not produce exactly one answer",
    ).to_have_count(1)

    expect(
        events_for_request(page, "RequestUnblocked", her_request),
        "alice's question was not unblocked exactly once",
    ).to_have_count(1)

    expect(
        events_for_request(page, "WorkerStarted", her_request),
        "alice's question did not run exactly one worker",
    ).to_have_count(1)

    expect(
        events_for_request(page, "ResultReady", her_request),
        "alice's question did not produce exactly one answer",
    ).to_have_count(1)

    her_created_at = versions_for_request(page, "RequestCreated", her_request)[0]

    his_result_ready_at = versions_for_request(page, "ResultReady", his_request)[0]

    her_unblocked_at = versions_for_request(page, "RequestUnblocked", her_request)[0]

    her_worker_started_at = versions_for_request(page, "WorkerStarted", her_request)[0]

    her_result_ready_at = versions_for_request(page, "ResultReady", her_request)[0]

    his_post_versions = versions_for_request(page, "PostIntended", his_request)

    her_post_versions = versions_for_request(page, "PostIntended", her_request)

    assert len(his_post_versions) > 1, (
        "bob's request posted fewer than two things, so it has no holding reply and no answer"
    )

    assert len(her_post_versions) > 1, (
        "alice's request posted fewer than two things, so it has no acknowledgement and no answer"
    )

    his_ack_at = his_post_versions[0]

    her_ack_at = her_post_versions[0]

    his_answer_posted_at = his_post_versions[len(his_post_versions) - 1]

    her_answer_posted_at = her_post_versions[len(her_post_versions) - 1]

    assert his_ack_at < her_ack_at, (
        f"alice's question was acknowledged at version {her_ack_at} and bob's at {his_ack_at}, so "
        "they were not acknowledged in the order they were asked"
    )

    assert her_ack_at < his_result_ready_at, (
        f"alice's question was acknowledged at version {her_ack_at}, after bob's answer was ready "
        f"at {his_result_ready_at}, so she was left waiting without a sign it had been heard"
    )

    assert her_created_at < his_result_ready_at, (
        f"alice's question was created at version {her_created_at}, after bob's answer was ready "
        f"at {his_result_ready_at}, so she never waited on anything"
    )

    assert his_result_ready_at < his_answer_posted_at, (
        f"bob's last post was intended at version {his_answer_posted_at}, before his answer was "
        f"ready at {his_result_ready_at}"
    )

    assert his_answer_posted_at < her_unblocked_at, (
        f"alice's question was unblocked at version {her_unblocked_at}, before bob's answer was "
        f"even intended at {his_answer_posted_at}"
    )

    assert her_unblocked_at < her_worker_started_at, (
        f"alice's worker started at version {her_worker_started_at}, before her question was "
        f"unblocked at {her_unblocked_at}"
    )

    assert her_worker_started_at < her_result_ready_at, (
        f"alice's answer was ready at version {her_result_ready_at}, before her worker started at "
        f"{her_worker_started_at}"
    )

    assert her_result_ready_at < her_answer_posted_at, (
        f"alice's answer was intended at version {her_answer_posted_at}, before it was ready at "
        f"{her_result_ready_at}"
    )

    her_workers_before_his_answer = how_many_below(
        versions_for_request(page, "WorkerStarted", her_request), his_answer_posted_at
    )

    assert her_workers_before_his_answer == 0, (
        f"{her_workers_before_his_answer} worker(s) started for alice's question before bob's "
        f"answer was intended at version {his_answer_posted_at}, so she was never held"
    )

    intended_before_she_ran = how_many_below(
        versions_of_kind(page, "PostIntended"), her_worker_started_at
    )

    confirmed_before_she_ran = how_many_below(
        versions_of_kind(page, "PostConfirmed"), her_worker_started_at
    )

    assert confirmed_before_she_ran == intended_before_she_ran, (
        f"{intended_before_she_ran} posts had been intended by version {her_worker_started_at}, "
        f"when alice's worker started, but only {confirmed_before_she_ran} had been confirmed, so "
        "bob's answer was still unconfirmed when she was released"
    )
