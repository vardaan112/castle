"""A terminal group chat: type as several members at once and watch the answers arrive.

One process, one chat, many senders. A line is `name: text`, so one terminal can act as the whole
group and the overlapping questions the spec is about can be typed by hand. Answers, reactions and
edits print as the platform receives them, which is what makes the ordering visible.

Reading stdin is the only thing here that cannot be driven from a test, so it sits in one function
and everything else takes the lines as an argument.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Iterable

from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry
from chatagent.app.config import Settings
from chatagent.app.wiring import Runtime, build_runtime
from chatagent.domain.ids import make_chat_id, make_user_id
from chatagent.domain.requests import is_terminal

EXIT_OK = 0

EXIT_BAD_USAGE = 2

SENDER_SEPARATOR = ":"

DEFAULT_SENDER = "alice"

DEFAULT_CHAT = "chat-terminal"

QUIT_WORDS = ("/quit", "/exit")

SETTLE_STEP_SECONDS = 0.05

SETTLE_STEPS_PER_LINE = 40

DRAIN_STEPS = 120


def split_sender_and_text(line: str) -> tuple[str, str]:
    """Split one typed line into a sender and what they said.

    A line with no separator is attributed to the default sender, so a person trying the thing out
    can type a question and get an answer without first learning the format.

    Args:
        line: The raw line, without its newline.

    Returns:
        The sender's name and their text, both stripped.
    """
    stripped = line.strip()

    if SENDER_SEPARATOR not in stripped:
        return (DEFAULT_SENDER, stripped)

    before, after = stripped.split(SENDER_SEPARATOR, 1)

    sender = before.strip()

    text = after.strip()

    if sender == "":
        return (DEFAULT_SENDER, text)

    if text == "":
        return (sender, "")

    return (sender, text)


def line_is_a_quit(line: str) -> bool:
    """Return whether this line asks the chat to stop.

    Args:
        line: The raw line.

    Returns:
        Whether to stop.
    """
    lowered = line.strip().lower()

    asked_to_stop = lowered in QUIT_WORDS

    return asked_to_stop


def render_entry(entry: TranscriptEntry) -> str:
    """Return one transcript entry as a line a person can read.

    Args:
        entry: What the platform recorded.

    Returns:
        The line.
    """
    if entry.kind == "post":
        return f"  bot> {entry.text}"

    if entry.kind == "reaction":
        return f"  bot* {entry.text}"

    return f"  {entry.sender}> {entry.text}"


async def drive_one_line(
    runtime: Runtime, platform: MemoryGateway, chat_id: str, line: str, shown: int
) -> int:
    """Inject one typed line, wait for what it produces, and print that.

    Args:
        runtime: The wired process.
        platform: The in-memory platform this chat is spoken into.
        chat_id: The chat to speak into.
        line: The raw typed line.
        shown: How many transcript entries have already been printed.

    Returns:
        The new count of printed entries.
    """
    sender, text = split_sender_and_text(line)

    if text == "":
        return shown

    platform.inject(make_chat_id(chat_id), make_user_id(sender), text)

    printed = shown

    for _ in range(SETTLE_STEPS_PER_LINE):
        await runtime.clock.sleep(SETTLE_STEP_SECONDS)

        entries = platform.transcript()

        while printed < len(entries):
            print(render_entry(entries[printed]), flush=True)

            printed = printed + 1

    return printed


async def run_chat(settings: Settings, chat_id: str, lines: Iterable[str]) -> int:
    """Run one terminal chat over a sequence of typed lines.

    Taking the lines rather than reading them is what makes this testable: a test hands it a list,
    and the terminal hands it stdin.

    Args:
        settings: What to build the process from.
        chat_id: The chat every line is spoken into.
        lines: The typed lines, in order.

    Returns:
        The process exit code.
    """
    runtime = await build_runtime(settings)

    platform = runtime.gateway

    if not isinstance(platform, MemoryGateway):
        wrong = "the terminal chat runs on the in-memory platform, not the web one"

        await runtime.aclose()

        raise ValueError(wrong)

    shown = 0

    try:
        for one_line in lines:
            if line_is_a_quit(one_line):
                break

            shown = await drive_one_line(runtime, platform, chat_id, one_line, shown)

        shown = await drain_what_is_left(runtime, platform, shown)
    finally:
        await runtime.aclose()

    return EXIT_OK


async def drain_what_is_left(runtime: Runtime, platform: MemoryGateway, shown: int) -> int:
    """Print whatever arrives after the last line, before the process goes away.

    Without this the last question's answer is lost: a person types two questions, quits, and the
    second answer was still in flight. It waits the same budget one line gets, and stops early
    once nothing new has arrived for a while.

    Args:
        runtime: The wired process.
        platform: The in-memory platform to read.
        shown: How many entries have already been printed.

    Returns:
        The new count of printed entries.
    """
    printed = shown

    for _ in range(DRAIN_STEPS):
        await runtime.clock.sleep(SETTLE_STEP_SECONDS)

        entries = platform.transcript()

        while printed < len(entries):
            print(render_entry(entries[printed]), flush=True)

            printed = printed + 1

        if every_question_is_answered(runtime):
            return printed

    return printed


def every_question_is_answered(runtime: Runtime) -> bool:
    """Return whether no request is still on its way to an answer.

    Two weaker signals were tried first and both end the drain early. The transcript going still
    looks the same as a worker thinking, and `ChatActor.quiet()` means the actor's own loop has
    nothing to do, which is true the moment it hands a question to a worker: a request observed
    `RUNNING` with the actor quiet is what sent this looking for the right question to ask.

    Args:
        runtime: The wired process.

    Returns:
        Whether every request has reached a terminal state.
    """
    for one_chat_id in runtime.registry.chat_ids():
        one_actor = runtime.registry.actor_for(one_chat_id)

        if one_actor is None:
            continue

        if one_actor.failure is not None:
            continue

        for one_request in one_actor.state.requests.values():
            if not is_terminal(one_request.state):
                return False

    return True


def parse_arguments(argv: tuple[str, ...]) -> argparse.Namespace:
    """Return the parsed options.

    Args:
        argv: The arguments, without the program name.

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(
        prog="chat",
        description="A terminal group chat. Type 'name: text' to speak as that member.",
    )

    parser.add_argument("--mode", choices=("fake", "real"), default="fake")

    parser.add_argument("--store", choices=("memory", "sqlite"), default="memory")

    parser.add_argument("--chat-id", default=DEFAULT_CHAT)

    options = parser.parse_args(argv)

    return options


def settings_from(options: argparse.Namespace) -> Settings:
    """Return the settings one invocation asks for.

    Args:
        options: The parsed options.

    Returns:
        The settings, with the key coming from the environment as usual.

    Raises:
        ValueError: If real mode was asked for with no key, raised by the composition root.
    """
    made = Settings(mode=options.mode, store=options.store)

    return made


def main() -> int:
    """Read lines from stdin and run the chat over them.

    Returns:
        The process exit code.
    """
    options = parse_arguments(tuple(sys.argv[1:]))

    settings = settings_from(options)

    print("type 'name: text', or /quit to stop", flush=True)

    code = asyncio.run(run_chat(settings, options.chat_id, sys.stdin))

    return code


if __name__ == "__main__":
    raise SystemExit(main())
