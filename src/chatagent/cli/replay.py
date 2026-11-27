"""Replay the recorded worker sessions offline and show what changed, if anything.

A recording is only worth keeping if it still plays. This replays each session through a real
`Worker` whose model is the recording, renders the answers, and holds them against a rendered
golden beside the raw calls. An empty diff means the worker still turns those exact model
responses into those exact answers.

Nothing here reaches the network: `RecordedModel` serves every call from the file, and a request
the recording does not hold is a miss rather than a live call.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import pathlib
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.market_fake import FakeMarket, FakePortfolios
from chatagent.adapters.model_recorded import RecordedCall, RecordedModel, load_recorded_calls
from chatagent.app.config import WorkerConfig
from chatagent.domain.ids import make_chat_id, make_request_id, make_revision, make_worker_id
from chatagent.domain.requests import RequestSpec
from chatagent.workers.cache import ToolCache
from chatagent.workers.tools import TOOL_DEFINITIONS, ToolRunner
from chatagent.workers.worker import (
    NO_TICKERS_TEXT,
    REQUEST_HEADING,
    TICKER_SEPARATOR,
    Worker,
    WorkerAnswer,
    WorkerFailure,
    WorkerJob,
)

EXIT_OK = 0

EXIT_DIFFERED = 1

RAW_DIRECTORY = pathlib.Path("tests/golden_sessions/raw")

RENDERED_DIRECTORY = pathlib.Path("tests/golden_sessions")

REPLAY_AS_OF = datetime(2026, 1, 2, 21, 0, tzinfo=UTC)

REPLAY_SEED = 1

ANSWER_SEPARATOR = "-" * 72

QUESTION_PREFIX = "question: "

TICKERS_PREFIX = "tickers: "

AS_OF_PREFIX = "as_of: "


def session_names() -> list[str]:
    """Return every recorded session on disk, in a stable order.

    Returns:
        The session names, without the file extension.
    """
    found: list[str] = []

    for one_path in sorted(RAW_DIRECTORY.glob("*.jsonl")):
        found.append(one_path.stem)

    return found


def specs_of(name: str) -> list[RequestSpec]:
    """Return the request specs one session asked, parsed back out of its recorded prompts.

    The spec is not stored beside the calls, so it is recovered from the prompt the worker built:
    `question:`, `tickers:` and `as_of:`, each on its own line under a fixed heading. Rebuilding
    the spec exactly is the whole game, because a request's hash covers the prompt text, so a
    spec that differs by one character misses every call in the file.

    Args:
        name: The session's name.

    Returns:
        The specs, in the order they were asked, without repeats.
    """
    calls = load_recorded_calls(RAW_DIRECTORY / f"{name}.jsonl")

    seen: list[str] = []

    collected: list[RequestSpec] = []

    for one_call in calls:
        for one_message in one_call.request.messages:
            if one_message.role != "user":
                continue

            text = first_text_of(one_message)

            if REQUEST_HEADING not in text:
                continue

            parsed = spec_from_prompt(text)

            if parsed is None:
                continue

            if parsed.question in seen:
                continue

            seen.append(parsed.question)

            collected.append(parsed)

    return collected


def spec_from_prompt(text: str) -> RequestSpec | None:
    """Return the spec one recorded prompt was built from, or None when it holds no question.

    Args:
        text: The prompt's text.

    Returns:
        The spec, or None.
    """
    question = ""

    tickers_text = ""

    as_of_text = ""

    for one_line in text.splitlines():
        if one_line.startswith(QUESTION_PREFIX):
            question = one_line[len(QUESTION_PREFIX) :]

        if one_line.startswith(TICKERS_PREFIX):
            tickers_text = one_line[len(TICKERS_PREFIX) :]

        if one_line.startswith(AS_OF_PREFIX):
            as_of_text = one_line[len(AS_OF_PREFIX) :]

    if question == "":
        return None

    if as_of_text == "":
        return None

    tickers = tickers_from(tickers_text)

    made = RequestSpec(
        question=question,
        tickers=tickers,
        as_of=datetime.fromisoformat(as_of_text),
        cost_class="quick",
    )

    return made


def tickers_from(tickers_text: str) -> tuple[str, ...]:
    """Return the tickers one prompt line named.

    Args:
        tickers_text: What followed `tickers:` on that line.

    Returns:
        The tickers, empty when the line said there were none.
    """
    if tickers_text == NO_TICKERS_TEXT:
        return ()

    if tickers_text == "":
        return ()

    collected: list[str] = []

    for one_ticker in tickers_text.split(TICKER_SEPARATOR):
        stripped = one_ticker.strip()

        if stripped == "":
            continue

        collected.append(stripped)

    return tuple(collected)


def first_text_of(message: object) -> str:
    """Return the first text block of one message, or an empty string.

    Args:
        message: The recorded message.

    Returns:
        The text.
    """
    blocks = getattr(message, "content", ())

    for one_block in blocks:
        if getattr(one_block, "type", "") == "text":
            return str(getattr(one_block, "text", ""))

    return ""


def _no_steer(revision: object) -> None:
    """Accept a steer and do nothing, because a replay has nobody to steer it.

    Args:
        revision: The revision the worker reached.
    """
    return None


def model_of(calls: Sequence[RecordedCall]) -> str:
    """Return the model a recording was made with, so a replay asks for that one.

    A request's hash covers the model name, so replaying with today's default misses every call
    the moment the default changes -- which part A3 of this job did, from `claude-opus-5-5` to
    `claude-sonnet-5-5`. Nothing caught it, because the suite replays recorded *calls* straight
    through `RecordedModel` and never rebuilds a request from a `Worker`. Reading the model back
    out of the recording makes a replay immune to the next such change.

    Args:
        calls: The recorded calls.

    Returns:
        The model name the first call asked for.

    Raises:
        ValueError: If the recording holds no call to read a model from.
    """
    for one_call in calls:
        return str(one_call.request.model)

    empty = "a recording with no calls cannot be replayed"

    raise ValueError(empty)


async def replay_session(name: str) -> str:
    """Replay one session and return its rendered answers.

    Args:
        name: The session's name.

    Returns:
        The rendering, one block per question.
    """
    calls = load_recorded_calls(RAW_DIRECTORY / f"{name}.jsonl")

    model = RecordedModel(calls)

    clock_seed = SeededIdGen(REPLAY_SEED)

    clock = FakeClock(REPLAY_AS_OF)

    worker = Worker(
        model,
        ToolRunner(TOOL_DEFINITIONS),
        FakeMarket(),
        FakePortfolios(),
        ToolCache(clock),
        clock,
        clock_seed,
        WorkerConfig(model=model_of(calls)),
    )

    chat_id = make_chat_id(f"chat-{name}")

    lines: list[str] = [f"# {name}"]

    asked = specs_of(name)

    for one_index in range(len(asked)):
        spec = asked[one_index]

        job = WorkerJob(
            chat_id=chat_id,
            request_id=make_request_id(f"req-{name}-{one_index}"),
            worker_id=make_worker_id(f"wrk-{name}-{one_index}"),
            revision=make_revision(1),
            spec=spec,
            recent_messages=(),
            steer_applied=_no_steer,
        )

        reported = await worker.run(job)

        lines.append(ANSWER_SEPARATOR)

        lines.append(f"Q: {spec.question}")

        lines.append(f"A: {rendered_answer(reported)}")

    joined = "\n".join(lines)

    return joined + "\n"


def rendered_answer(reported: WorkerAnswer | WorkerFailure) -> str:
    """Return one worker outcome as a line a diff can compare.

    Dispatching on the type rather than reaching for attributes with `getattr` is what makes this
    honest. The first version read `.result.answer` and `.error`, which belong to the actor's input
    types rather than the worker's own, so every question rendered "<no result>" and the goldens
    would have diffed clean while proving nothing.

    Args:
        reported: What the worker handed back.

    Returns:
        The answer, or the failure's reason.
    """
    if isinstance(reported, WorkerAnswer):
        return reported.answer.strip()

    return f"<failed: {reported.reason}>"


def rendered_path(name: str) -> pathlib.Path:
    """Return where one session's rendered golden lives.

    Args:
        name: The session's name.

    Returns:
        The path.
    """
    made = RENDERED_DIRECTORY / f"{name}.txt"

    return made


def diff_against_golden(name: str, produced: str) -> list[str]:
    """Return the diff between what a replay produced and the golden on disk.

    Args:
        name: The session's name.
        produced: What the replay rendered.

    Returns:
        The unified diff's lines, empty when they match.
    """
    path = rendered_path(name)

    if not path.exists():
        return [f"--- {path} is missing; run with --write to create it"]

    stored = path.read_text(encoding="utf-8")

    difference = difflib.unified_diff(
        stored.splitlines(keepends=True),
        produced.splitlines(keepends=True),
        fromfile=f"{path} (golden)",
        tofile=f"{name} (replayed)",
    )

    collected: list[str] = []

    for one_line in difference:
        collected.append(one_line)

    return collected


async def replay_every_session(write: bool) -> tuple[int, list[str]]:
    """Replay every session, writing or diffing each one.

    Args:
        write: Whether to overwrite the goldens instead of comparing them.

    Returns:
        The exit code and the lines to print.
    """
    printed: list[str] = []

    differed = False

    for one_name in session_names():
        produced = await replay_session(one_name)

        if write:
            rendered_path(one_name).write_text(produced, encoding="utf-8")

            printed.append(f"wrote {rendered_path(one_name)}")

            continue

        difference = diff_against_golden(one_name, produced)

        if len(difference) == 0:
            printed.append(f"{one_name}: no diff")

            continue

        differed = True

        printed.append(f"{one_name}: DIFFERS")

        for one_line in difference:
            printed.append(one_line.rstrip("\n"))

    if differed:
        return (EXIT_DIFFERED, printed)

    return (EXIT_OK, printed)


def parse_arguments(argv: tuple[str, ...]) -> argparse.Namespace:
    """Return the parsed options.

    Args:
        argv: The arguments, without the program name.

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(
        prog="replay",
        description="Replay the recorded worker sessions offline and diff them.",
    )

    parser.add_argument("--write", action="store_true")

    options = parser.parse_args(argv)

    return options


def main() -> int:
    """Replay every session and print the result.

    Returns:
        The process exit code: zero when nothing differed.
    """
    options = parse_arguments(tuple(sys.argv[1:]))

    code, printed = asyncio.run(replay_every_session(options.write))

    for one_line in printed:
        print(one_line)

    return code


if __name__ == "__main__":
    raise SystemExit(main())
