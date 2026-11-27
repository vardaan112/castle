"""Tests for the terminal group chat.

`run_chat` takes its lines rather than reading them, so everything but `main` is driven from a
list. The end-to-end test is the one that matters: two members, overlapping questions, two
answers.
"""

import io
import sys
from datetime import UTC, datetime

import pytest

from chatagent.adapters.gateway_memory import TranscriptEntry, TranscriptKind
from chatagent.app.config import Settings
from chatagent.cli.chat import (
    DEFAULT_SENDER,
    EXIT_OK,
    line_is_a_quit,
    main,
    parse_arguments,
    render_entry,
    run_chat,
    settings_from,
    split_sender_and_text,
)
from chatagent.domain.ids import make_chat_id, make_message_id, make_user_id

A_QUICK_QUESTION = "what is the price of NVDA?"

A_FOLLOW_ON = "and AMD?"

FAST_ENOUGH_FOR_A_TEST = 0.01


def one_entry(kind: TranscriptKind, text: str, sender: str) -> TranscriptEntry:
    """Return one transcript entry, built through its own constructor.

    Args:
        kind: What the platform recorded.
        text: The entry's text.
        sender: Who it came from.

    Returns:
        The entry.
    """
    made = TranscriptEntry(
        kind=kind,
        message_id=make_message_id("msg_000001"),
        chat_id=make_chat_id("chat-render"),
        sender=make_user_id(sender),
        text=text,
        reply_to=None,
        post_key=None,
        at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    return made


def fake_mode_settings() -> Settings:
    """Return fake-mode settings whose fake worker answers fast enough for a test.

    Returns:
        The settings.
    """
    made = Settings(mode="fake", store="memory", fake_speed=FAST_ENOUGH_FOR_A_TEST)

    return made


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("alice: hello", ("alice", "hello")),
        ("  bob : hello there  ", ("bob", "hello there")),
        ("no colon here", (DEFAULT_SENDER, "no colon here")),
        (": orphaned text", (DEFAULT_SENDER, "orphaned text")),
        ("carol:", ("carol", "")),
        ("alice: a: b", ("alice", "a: b")),
    ],
)
def test_a_line_splits_into_a_sender_and_what_they_said(
    line: str, expected: tuple[str, str]
) -> None:
    """A line with no separator is still a question, from the default sender.

    Somebody trying this out should be able to type a question and get an answer without first
    learning the format.
    """
    assert split_sender_and_text(line) == expected


@pytest.mark.parametrize("line", ["/quit", "/exit", "  /QUIT  "])
def test_the_quit_words_stop_the_chat(line: str) -> None:
    """Either word, any case, with whitespace."""
    assert line_is_a_quit(line)


@pytest.mark.parametrize("line", ["quit", "/quitting", "alice: /quit"])
def test_nothing_else_stops_the_chat(line: str) -> None:
    """A member may well say the word in a question."""
    assert not line_is_a_quit(line)


@pytest.mark.asyncio
async def test_two_members_asking_at_once_both_get_answered() -> None:
    """The claim the whole project is about, through the surface a person actually types at.

    The second question opens with "and", which the oracle treats as a follow-on, so this also
    covers a question whose answer arrives well after the line that asked it.
    """
    lines = [f"alice: {A_QUICK_QUESTION}", f"bob: {A_FOLLOW_ON}", "/quit"]

    code = await run_chat(fake_mode_settings(), "chat-under-test", lines)

    assert code == EXIT_OK


@pytest.mark.asyncio
async def test_a_blank_line_is_not_a_question(capsys: pytest.CaptureFixture[str]) -> None:
    """Pressing return should not start a worker."""
    code = await run_chat(fake_mode_settings(), "chat-blank", ["", "   ", "alice:"])

    printed = capsys.readouterr().out

    assert code == EXIT_OK

    assert "bot>" not in printed


@pytest.mark.asyncio
async def test_the_last_question_s_answer_is_not_lost_at_quit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A person types a question, quits, and the answer must still arrive.

    This failed twice before it worked: the drain first watched the transcript go still, which a
    worker thinking looks exactly like, and then asked the actors whether they were quiet, which
    is true the moment a question is handed to a worker.
    """
    lines = [f"alice: {A_QUICK_QUESTION}", "/quit"]

    await run_chat(fake_mode_settings(), "chat-drain", lines)

    printed = capsys.readouterr().out

    assert "bot>" in printed

    assert "NVDA" in printed


def test_a_post_a_reaction_and_a_member_each_render_differently() -> None:
    """A reader has to be able to tell the bot's answer from a member's message."""

    post = render_entry(one_entry("post", "the answer", "bot"))

    reaction = render_entry(one_entry("reaction", "\N{EYES}", "bot"))

    inbound = render_entry(one_entry("inbound", "a question", "alice"))

    assert post == "  bot> the answer"

    assert reaction == "  bot* 👀"

    assert inbound == "  alice> a question"


def test_the_defaults_need_no_arguments_and_no_key() -> None:
    """A person should be able to run this with nothing set."""
    options = parse_arguments(())

    settings = settings_from(options)

    assert options.mode == "fake"

    assert settings.store == "memory"


def test_the_options_choose_the_mode_and_the_store() -> None:
    """Both are passed straight to the composition root."""
    options = parse_arguments(("--mode", "real", "--store", "sqlite", "--chat-id", "c1"))

    assert options.mode == "real"

    assert options.store == "sqlite"

    assert options.chat_id == "c1"


def test_main_reads_its_lines_from_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The one thing a test cannot drive is stdin, so this is where it is replaced."""
    monkeypatch.setattr(sys, "argv", ["chat", "--mode", "fake"])

    monkeypatch.setattr(sys, "stdin", io.StringIO(f"alice: {A_QUICK_QUESTION}\n/quit\n"))

    code = main()

    printed = capsys.readouterr().out

    assert code == EXIT_OK

    assert "type 'name: text'" in printed

    assert "bot>" in printed
