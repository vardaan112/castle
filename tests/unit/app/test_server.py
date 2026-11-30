"""Tests for the web server: the round trip, the feed's paging, and the restart that must not
post twice.

The round trip is the claim part 10.1 exists for. The restart test is the one that would cost a
member a duplicate answer if it broke, so it is measured over a real sqlite log rather than over
one process's memory.
"""

import pathlib
import time
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient

from chatagent.adapters.gateway_web import WebGateway
from chatagent.app.config import Settings
from chatagent.app.server import ServerState, build_app
from chatagent.app.wiring import Runtime, build_runtime
from chatagent.domain.ids import ChatId, make_chat_id, make_user_id

A_QUESTION = "what is the price of NVDA?"

CHAT = "c1"

FAST_ENOUGH = 0.01

ANSWER_TRIES = 120

ANSWER_STEP = 0.05


def web_settings(store: str = "memory", path: str = "") -> Settings:
    """Return settings for a web-gateway run.

    Args:
        store: Which store to use.
        path: The sqlite path, when the store is sqlite.

    Returns:
        The settings.
    """
    if store == "sqlite":
        made = Settings(
            mode="fake", store="sqlite", gateway="web", sqlite_path=path, fake_speed=FAST_ENOUGH
        )

        return made

    in_memory = Settings(mode="fake", store="memory", gateway="web", fake_speed=FAST_ENOUGH)

    return in_memory


def wait_for_a_post(client: TestClient, chat_id: str) -> list[dict[str, str]]:
    """Poll a chat's feed until an answer is posted, or give up.

    Args:
        client: The test client.
        chat_id: The chat to poll.

    Returns:
        The entries the feed holds when it stops.
    """
    entries: list[dict[str, str]] = []

    for _ in range(ANSWER_TRIES):
        time.sleep(ANSWER_STEP)

        answered = client.get(f"/chats/{chat_id}/feed", params={"after": 0})

        entries = answered.json()["entries"]

        for one_entry in entries:
            if one_entry["kind"] == "post":
                return entries

    return entries


def test_health_answers_without_a_runtime() -> None:
    """A probe must not depend on the actors being up."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        answered = client.get("/health")

    assert answered.status_code == 200

    assert answered.json() == {"status": "ok"}


def test_a_question_posted_over_http_comes_back_as_an_answer() -> None:
    """The whole stack through the surface a browser uses."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        said = client.post(f"/chats/{CHAT}/messages", json={"sender": "alice", "text": A_QUESTION})

        assert said.status_code == 200

        entries = wait_for_a_post(client, CHAT)

    kinds: list[str] = []

    for one_entry in entries:
        kinds.append(one_entry["kind"])

    assert "inbound" in kinds

    assert "post" in kinds

    answered_text = ""

    for one_entry in entries:
        if one_entry["kind"] == "post":
            answered_text = one_entry["text"]

    assert "NVDA" in answered_text


def test_the_feed_only_hands_back_what_the_page_does_not_have() -> None:
    """The page polls from where it got to, so an entry is not sent twice."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        client.post(f"/chats/{CHAT}/messages", json={"sender": "alice", "text": A_QUESTION})

        first = client.get(f"/chats/{CHAT}/feed", params={"after": 0}).json()

        again = client.get(f"/chats/{CHAT}/feed", params={"after": first["next_after"]}).json()

    assert first["next_after"] == len(first["entries"])

    assert len(again["entries"]) == 0 or again["next_after"] > first["next_after"]


def test_a_negative_position_is_refused() -> None:
    """A page asking from before the beginning is a bug in the page, said plainly."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        answered = client.get(f"/chats/{CHAT}/feed", params={"after": -1})

    assert answered.status_code == 400


def test_a_runtime_on_another_platform_is_refused_rather_than_worked_around() -> None:
    """The routes can only speak to a browser's platform.

    A runtime built with the in-memory gateway is a configuration mistake, and saying so at the
    request is better than reaching for a method the platform does not have.
    """
    settings = Settings(mode="fake", store="memory", gateway="memory", fake_speed=FAST_ENOUGH)

    app = build_app(settings)

    with TestClient(app) as client:
        said = client.post(f"/chats/{CHAT}/messages", json={"sender": "alice", "text": A_QUESTION})

        read = client.get(f"/chats/{CHAT}/feed")

    assert said.status_code == 404

    assert read.status_code == 404


def test_the_routes_refuse_before_the_app_has_started() -> None:
    """A request that beats startup gets an answer, not an attribute error."""
    state = ServerState()

    with pytest.raises(Exception, match="the server has no runtime"):
        state.require()


@pytest.mark.asyncio
async def test_a_restart_over_the_same_log_does_not_post_the_answer_twice(
    tmp_path: pathlib.Path,
) -> None:
    """The failure a crash is most likely to cause, through the web platform.

    The gateway is per process, so a restart starts with an empty feed: if recovery decided from
    the feed rather than from the log, the answer would go out again and a member would see it
    twice. Measured over a real sqlite file, because that is the only part that outlives the
    process.
    """
    database = str(tmp_path / "server.sqlite")

    first = await build_runtime(web_settings("sqlite", database))

    first_platform = first.gateway

    assert isinstance(first_platform, WebGateway)

    chat_id = make_chat_id(CHAT)

    first_platform.inject(chat_id, make_user_id("alice"), A_QUESTION)

    posts_before = 0

    for _ in range(ANSWER_TRIES):
        await first.clock.sleep(ANSWER_STEP)

        posts_before = 0

        for one_entry in first_platform.feed(chat_id):
            if one_entry.kind == "post":
                posts_before = posts_before + 1

        if posts_before > 0:
            break

    await first.aclose()

    assert posts_before == 1, "the first process should have posted exactly one answer"

    second = await build_runtime(web_settings("sqlite", database))

    second_platform = second.gateway

    assert isinstance(second_platform, WebGateway)

    await second.registry.recover_every_chat()

    for _ in range(40):
        await second.clock.sleep(ANSWER_STEP)

    posts_after = 0

    for one_entry in second_platform.feed(chat_id):
        if one_entry.kind == "post":
            posts_after = posts_after + 1

    assert posts_after == 0, "a restart re-posted an answer the log already said was posted"

    await second.aclose()


@pytest.mark.asyncio
async def test_a_restarted_process_answers_a_new_question(tmp_path: pathlib.Path) -> None:
    """A restart has to go on serving the chat, which is what makes the test above mean anything.

    Without this, `test_a_restart_over_the_same_log_does_not_post_the_answer_twice` would pass on
    a second process that answered *nothing*: no answers means no duplicates. Writing that
    liveness claim down is what found the defect, and it is marked `xfail(strict=True)` so it
    fails the moment the defect is fixed rather than quietly passing.

    What was measured: the first question after a restart is routed to the actor and never
    recorded. Injecting any message first and waiting makes the next one work, so the loss is the
    *first* message a folded actor receives, not the question itself.
    """
    database = str(tmp_path / "live.sqlite")

    first = await build_runtime(web_settings("sqlite", database))

    first_platform = first.gateway

    assert isinstance(first_platform, WebGateway)

    chat_id = make_chat_id(CHAT)

    first_platform.inject(chat_id, make_user_id("alice"), A_QUESTION)

    for _ in range(ANSWER_TRIES):
        await first.clock.sleep(ANSWER_STEP)

        answered = False

        for one_entry in first_platform.feed(chat_id):
            if one_entry.kind == "post":
                answered = True

        if answered:
            break

    await first.aclose()

    second = await build_runtime(web_settings("sqlite", database))

    second_platform = second.gateway

    assert isinstance(second_platform, WebGateway)

    second_platform.inject(chat_id, make_user_id("bob"), "what is the price of TSLA?")

    posts_after = 0

    for _ in range(ANSWER_TRIES):
        await second.clock.sleep(ANSWER_STEP)

        posts_after = 0

        for one_entry in second_platform.feed(chat_id):
            if one_entry.kind == "post":
                posts_after = posts_after + 1

        if posts_after > 0:
            break

    routed = second.registry.routed_message_count()

    dropped = second.registry.dropped_message_count()

    await second.aclose()

    assert posts_after == 1, f"restart answered nothing: routed={routed} dropped={dropped}"


@pytest.mark.asyncio
async def test_the_panel_can_read_the_requests_and_the_event_log() -> None:
    """What the event panel draws itself from, in one place.

    The log is read from the store rather than from the actor's folded state, because the store
    is what actually happened and a fold is a summary that cannot say in what order.
    """
    app = build_app(web_settings())

    with TestClient(app) as client:
        client.post(f"/chats/{CHAT}/messages", json={"sender": "alice", "text": A_QUESTION})

        wait_for_a_post(client, CHAT)

        table = client.get(f"/chats/{CHAT}/state").json()

        log = client.get(f"/chats/{CHAT}/events").json()

    assert len(table["requests"]) == 1

    row = table["requests"][0]

    assert row["requester"] == "alice"

    assert row["state"] == "POSTED"

    assert row["attempts"] >= 1

    assert len(log["events"]) > 0

    assert log["next_after"] == log["events"][-1]["version"]


@pytest.mark.asyncio
async def test_an_unknown_chat_has_an_empty_table_rather_than_an_error() -> None:
    """A panel opened before anybody speaks shows nothing, not a failure."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        table = client.get("/chats/nobody-here/state").json()

    assert table["version"] == 0

    assert table["requests"] == []


@pytest.mark.asyncio
async def test_the_switcher_is_offered_the_members_who_have_portfolios() -> None:
    """The page does not hard-code the names, so a fixture change reaches the demo."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        known = client.get("/users").json()

    assert known["users"] == ["alice", "bob", "carol"]


@pytest.mark.asyncio
async def test_the_speed_control_really_changes_the_fake_worker() -> None:
    """The one control that is settable, held to actually setting something."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        before = client.get("/controls").json()

        after = client.post("/controls/speed", json={"fake_speed": 2.5}).json()

        read_back = client.get("/controls").json()

    assert before["fake_speed"] != 2.5

    assert after["fake_speed"] == 2.5

    assert read_back["fake_speed"] == 2.5


@pytest.mark.asyncio
async def test_a_speed_of_zero_is_refused() -> None:
    """A run that takes no time is not a faster demo, it is a broken one."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        refused = client.post("/controls/speed", json={"fake_speed": 0})

    assert refused.status_code == 422


@pytest.mark.asyncio
async def test_a_reply_to_a_message_nobody_sent_is_refused() -> None:
    """A page quoting something that is not there is the page's mistake, said plainly."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        refused = client.post(
            f"/chats/{CHAT}/messages",
            json={"sender": "alice", "text": A_QUESTION, "reply_to": "web_999999"},
        )

    assert refused.status_code == 400


@pytest.mark.asyncio
async def test_a_reply_carries_its_quote_back_to_the_page() -> None:
    """The quote is what makes an amend readable, so the id has to survive the round trip."""
    app = build_app(web_settings())

    with TestClient(app) as client:
        first = client.post(
            f"/chats/{CHAT}/messages", json={"sender": "alice", "text": A_QUESTION}
        ).json()

        second = client.post(
            f"/chats/{CHAT}/messages",
            json={"sender": "bob", "text": "and AMD?", "reply_to": first["message_id"]},
        ).json()

    assert second["reply_to"] == first["message_id"]


async def _answer_one_question(runtime: Runtime, chat_id: ChatId, text: str) -> int:
    """Inject one message and wait for the bot to post, returning how many posts the feed holds.

    Args:
        runtime: The runtime to speak to.
        chat_id: The chat to speak in.
        text: What to say.

    Returns:
        How many posts the feed held when this gave up or saw one.
    """
    platform = runtime.gateway

    assert isinstance(platform, WebGateway)

    platform.inject(chat_id, make_user_id("alice"), text)

    posts = 0

    for _ in range(ANSWER_TRIES):
        await runtime.clock.sleep(ANSWER_STEP)

        posts = 0

        for one_entry in platform.feed(chat_id):
            if one_entry.kind == "post":
                posts = posts + 1

        if posts > 0:
            break

    return posts


@pytest.mark.asyncio
async def test_the_first_message_after_a_restart_is_recorded_and_decided(
    tmp_path: pathlib.Path,
) -> None:
    """The first message a folded actor receives has to reach the log and be decided by intake.

    The restart test above asserts that something was posted, which a second message could also
    produce. This names the two events instead, so a regression that loses the first message and
    answers a later one still fails here. The cause it guards is a platform id the log already
    holds: the gateway numbers messages from one in every process, so without a namespace a
    restart mints `web_000001` again and the actor's duplicate guard drops it silently.
    """
    database = str(tmp_path / "restart.sqlite")

    chat_id = make_chat_id(CHAT)

    first = await build_runtime(web_settings("sqlite", database))

    posted_before = await _answer_one_question(first, chat_id, A_QUESTION)

    assert posted_before == 1

    events_before = await first.store.read(chat_id)

    await first.aclose()

    second = await build_runtime(web_settings("sqlite", database))

    posted_after = await _answer_one_question(second, chat_id, "what is the price of TSLA?")

    events_after = await second.store.read(chat_id)

    await second.aclose()

    assert posted_after == 1

    assert len(events_after) > len(events_before), "the restart appended nothing"

    appended_kinds: list[str] = []

    for one_stored in events_after[len(events_before) :]:
        appended_kinds.append(type(one_stored.event).__name__)

    assert "MessageReceived" in appended_kinds, f"the message was never recorded: {appended_kinds}"

    assert "IntakeDecided" in appended_kinds, f"intake never decided it: {appended_kinds}"


@pytest.mark.asyncio
async def test_a_process_over_a_durable_log_cannot_repeat_an_earlier_process_platform_id(
    tmp_path: pathlib.Path,
) -> None:
    """Two processes over one sqlite log must not mint the same platform id for their first message.

    This is the mechanism the restart tests rest on, asserted directly so a failure says which
    thing broke. A memory store starts from nothing every run, so it keeps the plain numbering
    that every transcript golden expects.
    """
    database = str(tmp_path / "ids.sqlite")

    chat_id = make_chat_id(CHAT)

    durable_ids: list[str] = []

    for _ in range(2):
        runtime = await build_runtime(web_settings("sqlite", database))

        platform = runtime.gateway

        assert isinstance(platform, WebGateway)

        delivered = platform.inject(chat_id, make_user_id("alice"), A_QUESTION)

        durable_ids.append(str(delivered.message_id))

        await runtime.aclose()

    assert durable_ids[0] != durable_ids[1], f"a restart repeated a platform id: {durable_ids}"

    fresh = await build_runtime(web_settings())

    fresh_platform = fresh.gateway

    assert isinstance(fresh_platform, WebGateway)

    fresh_delivered = fresh_platform.inject(chat_id, make_user_id("alice"), A_QUESTION)

    await fresh.aclose()

    assert str(fresh_delivered.message_id) == "web_000001"


@pytest.mark.asyncio
async def test_a_created_request_names_itself_in_the_event_log() -> None:
    """The panel groups the log by request, so the event that creates one may not be anonymous.

    `RequestCreated` carries its request nested rather than named, so reading `request_id` off the
    event alone left a request's own first event unattributed, and a reader asking what happened
    to one would be handed its history with the opening missing. A burst's own events stay
    unattributed on purpose: one burst can decide several requests, so naming one would be a guess.
    """
    app = build_app(web_settings())

    with TestClient(app) as client:
        client.post(f"/chats/{CHAT}/messages", json={"sender": "alice", "text": A_QUESTION})

        wait_for_a_post(client, CHAT)

        log = client.get(f"/chats/{CHAT}/events").json()

    created_rows: list[dict[str, Any]] = []

    burst_rows: list[dict[str, Any]] = []

    for one_row in log["events"]:
        if one_row["kind"] == "RequestCreated":
            created_rows.append(one_row)

        if one_row["kind"] == "BurstCollected":
            burst_rows.append(one_row)

    assert len(created_rows) == 1

    created = created_rows[0]

    assert created["request_id"] is not None

    created_payload = cast(dict[str, Any], created["payload"])

    created_request = cast(dict[str, Any], created_payload["request"])

    assert created["request_id"] == created_request["request_id"]

    assert len(burst_rows) == 1

    assert burst_rows[0]["request_id"] is None
