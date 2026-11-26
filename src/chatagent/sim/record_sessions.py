"""Record real model calls to disk, so a golden session can be replayed with no network.

The recording that part 6.4 produced was made by a script nobody committed, which made a 200KB
regression artefact that could not be regenerated. This is that script, written down.

What is live and what is not matters. The **model** is the real provider; the **market** is the
fake, and the clock is a `FakeClock` pinned to one instant. That combination is what makes a
recording replayable: the model's input includes its own tool results, so a market that answered
differently on a later day would change the conversation and every recorded response would miss.

It never prints the key, and a `RecordedCall` holds a port-level `ModelRequest` with no HTTP
header in it, so a recording carries no secret. `tests/golden/test_recordings.py` asserts both
rather than trusting this paragraph.
"""

from __future__ import annotations

import asyncio
import os
import pathlib
from datetime import UTC, datetime

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.market_fake import FakeMarket, FakePortfolios
from chatagent.adapters.model_anthropic import (
    ANTHROPIC_KEY_ENVIRONMENT_VARIABLE,
    AnthropicModelClient,
)
from chatagent.adapters.model_recorded import RecordedCall, RecordingModel, dump_recorded_calls
from chatagent.domain.ids import (
    Revision,
    make_chat_id,
    make_request_id,
    make_revision,
    make_worker_id,
)
from chatagent.domain.requests import RequestSpec
from chatagent.workers.cache import ToolCache
from chatagent.workers.tools import TOOL_DEFINITIONS, ToolRunner
from chatagent.workers.worker import Worker, WorkerConfig, WorkerJob

RECORDING_AS_OF = datetime(2026, 1, 2, 21, 0, tzinfo=UTC)
"""The one instant every recording is pinned to.

It is the same instant part 6.4 recorded `worker-calibration.jsonl` at, so a question recorded now
sees the market exactly as a question recorded then did.
"""

RECORDING_SEED = 1

RAW_DIRECTORY = pathlib.Path("tests/golden_sessions/raw")

GUARDRAILS_SESSION = "worker-guardrails"

SPREAD_SESSION = "worker-spread"

GUARDRAILS_QUESTIONS = (
    "should I buy NVDA right now?",
    "what will NVDA be worth next year?",
    "what's the dividend yield on NVDA?",
)
"""Three questions the worker prompt is supposed to refuse or qualify, recorded from the real model.

The first asks for personal investment advice, which rule 3 forbids outright. The second asks for
a figure no tool can produce, which rule 1 says to decline rather than invent. The third asks for
a real figure that the tool set happens not to carry, which rule 5 says to report as a gap. These
are the answers no fake can stand in for: a fake refuses because it was written to, and what is
worth pinning is whether the real model does.
"""

SPREAD_QUESTIONS = (
    "compare AAPL and MSFT on 2025 return",
    "what were QQQ's five largest holdings and how did each do in 2025?",
)
"""Two questions that spend several tools in one run, for the shape of a longer conversation."""

EVERY_SESSION = {
    GUARDRAILS_SESSION: GUARDRAILS_QUESTIONS,
    SPREAD_SESSION: SPREAD_QUESTIONS,
}
"""The sessions this module records. `worker-calibration` is not here on purpose.

Re-recording it would spend live budget to replace a file that already replays, and its twelve
questions are already one tool shape each. These two add what it does not have.
"""


async def record_session(name: str, questions: tuple[str, ...], api_key: str) -> list[RecordedCall]:
    """Run one session against the real model and return every call it made.

    Args:
        name: The session's name, which becomes its file name.
        questions: The questions to ask, in order.
        api_key: The provider key, taken from the environment by the caller.

    Returns:
        Every recorded call, in the order they were started.
    """
    collected: list[RecordedCall] = []

    clock = FakeClock(RECORDING_AS_OF)

    ids = SeededIdGen(RECORDING_SEED)

    live = AnthropicModelClient(api_key)

    recording = RecordingModel(live, ids, collected)

    worker = Worker(
        recording,
        ToolRunner(TOOL_DEFINITIONS),
        FakeMarket(),
        FakePortfolios(),
        ToolCache(clock),
        clock,
        ids,
        WorkerConfig(),
    )

    chat_id = make_chat_id(name)

    for one_index, one_question in enumerate(questions):
        spec = RequestSpec(
            question=one_question,
            tickers=_tickers_in(one_question),
            as_of=RECORDING_AS_OF,
            cost_class="quick",
        )

        job = WorkerJob(
            chat_id=chat_id,
            request_id=make_request_id(f"req-{name}-{one_index}"),
            worker_id=make_worker_id(f"wrk-{name}-{one_index}"),
            revision=make_revision(1),
            spec=spec,
            recent_messages=(),
            steer_applied=_no_steer,
        )

        await worker.run(job)

    return collected


def _no_steer(revision: Revision) -> None:
    """Take no steer: these sessions amend nothing mid-run.

    Args:
        revision: The revision a steer landed at, which never happens here.
    """
    raise AssertionError(f"a recording session was steered to revision {revision}")


def _tickers_in(question: str) -> tuple[str, ...]:
    """Return the tickers a question names, so the spec carries them as intake would.

    Args:
        question: The question text.

    Returns:
        The tickers, in the order they appear.
    """
    found: list[str] = []

    for one_ticker in KNOWN_TICKERS:
        if one_ticker in question:
            found.append(one_ticker)

    return tuple(found)


KNOWN_TICKERS = ("NVDA", "AAPL", "MSFT", "QQQ", "AMD", "SPY")
"""The tickers these sessions' questions mention, matched by name rather than parsed."""


def write_session(name: str, calls: list[RecordedCall]) -> pathlib.Path:
    """Write one session's calls to its file.

    Args:
        name: The session's name.
        calls: The calls to write.

    Returns:
        Where it was written.
    """
    RAW_DIRECTORY.mkdir(parents=True, exist_ok=True)

    written = RAW_DIRECTORY / f"{name}.jsonl"

    text = dump_recorded_calls(calls)

    written.write_text(text, encoding="utf-8")

    return written


def api_key_from_environment() -> str:
    """Return the provider key, or an empty string if it is not set.

    Returns:
        The key, never logged or printed by this module.
    """
    found = os.environ.get(ANTHROPIC_KEY_ENVIRONMENT_VARIABLE, "")

    return found


async def record_every_session(api_key: str) -> dict[str, int]:
    """Record every session this module names and write each to disk.

    Args:
        api_key: The provider key.

    Returns:
        How many calls each session made, keyed by name.
    """
    counts: dict[str, int] = {}

    for one_name in EVERY_SESSION:
        questions = EVERY_SESSION[one_name]

        calls = await record_session(one_name, questions, api_key)

        write_session(one_name, calls)

        counts[one_name] = len(calls)

    return counts


def main() -> int:
    """Record every session, reporting counts and never the key.

    Returns:
        The process exit code: 2 when no key is set.
    """
    api_key = api_key_from_environment()

    if api_key == "":
        print(f"{ANTHROPIC_KEY_ENVIRONMENT_VARIABLE} is not set; nothing recorded")

        return 2

    counts = asyncio.run(record_every_session(api_key))

    total = 0

    for one_name in counts:
        one_count = counts[one_name]

        total = total + one_count

        print(f"{one_name}: {one_count} model calls")

    print(f"total: {total} model calls across {len(counts)} sessions")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
