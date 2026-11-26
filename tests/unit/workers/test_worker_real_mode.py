"""The model-backed worker end to end in real mode, with no network.

Part 6.4 asks for this through the composition root, which cannot be committed: the "only the actor
appends events" contract forbids `app` from reaching `ports.event_store` even indirectly, and a
root must build a store. See `.reports/contract-blocks-the-spec.md`. So the worker is assembled here
the way the root would assemble it, with the one difference that the store is absent because this
test does not need one.

What it holds is the real path: the real `AnthropicModelClient`, over a real `httpx2.AsyncClient`,
over a `MockTransport` that serves the wire bytes a provider would. Nothing is faked above the
socket, so the request shape, the tool schema, the parse and the tool loop are all exercised as
they are in production.
"""

import json
from collections.abc import Mapping
from datetime import UTC, datetime

import httpx2
import pytest

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.market_fake import FakeMarket, FakePortfolios
from chatagent.adapters.model_anthropic import AnthropicModelClient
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
from chatagent.workers.worker import (
    DEFAULT_WORKER_MODEL,
    Worker,
    WorkerAnswer,
    WorkerConfig,
    WorkerJob,
)

REAL_MODE_START = datetime(2026, 1, 2, 21, 0, tzinfo=UTC)

OFFLINE_KEY = "sk-ant-offline-not-a-real-key"

A_SEED = 64

THE_ANSWER = "NVDA closed at 143.85 as of 2 January 2026, up 1.2% on the day."


def no_steer_expected(revision: Revision) -> None:
    """Fail if a steer is acknowledged in a run that never had one.

    Args:
        revision: The revision a steer claimed to reach.

    Raises:
        AssertionError: Always, because nothing steers these runs.
    """
    never = f"a steer was acknowledged at revision {revision} in a run with no amendment"

    raise AssertionError(never)


def body_of(content: list[Mapping[str, object]], stop_reason: str) -> Mapping[str, object]:
    """Return one provider message as the wire sends it.

    Args:
        content: The content blocks.
        stop_reason: What stopped the turn.

    Returns:
        The response body.
    """
    built: Mapping[str, object] = {
        "id": "msg_offline",
        "type": "message",
        "role": "assistant",
        "model": DEFAULT_WORKER_MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 5000, "output_tokens": 120},
    }

    return built


class TwoTurnProvider:
    """A provider that asks for one quote and then answers, recording what it was sent."""

    def __init__(self) -> None:
        """Start before the first turn."""
        self.turns = 0

        self.sent: list[Mapping[str, object]] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Serve the next turn.

        Args:
            request: What the adapter sent.

        Returns:
            The provider's reply.
        """
        self.sent.append(json.loads(request.content))

        self.turns = self.turns + 1

        if self.turns == 1:
            asked = body_of(
                [
                    {
                        "type": "tool_use",
                        "id": "toolu_offline_1",
                        "name": "get_quote",
                        "input": {"ticker": "NVDA"},
                    }
                ],
                "tool_use",
            )

            return httpx2.Response(200, json=asked)

        answered = body_of([{"type": "text", "text": THE_ANSWER}], "end_turn")

        return httpx2.Response(200, json=answered)


@pytest.mark.anyio
async def test_the_real_worker_runs_a_tool_loop_to_an_answer() -> None:
    """One request, through the real adapter, to a final answer with its tool call recorded."""
    provider = TwoTurnProvider()

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(provider.handle))

    model = AnthropicModelClient(OFFLINE_KEY, http_client=http_client)

    clock = FakeClock(REAL_MODE_START)

    worker = Worker(
        model,
        ToolRunner(TOOL_DEFINITIONS),
        FakeMarket(),
        FakePortfolios(),
        ToolCache(clock),
        clock,
        SeededIdGen(A_SEED),
        WorkerConfig(),
    )

    job = WorkerJob(
        chat_id=make_chat_id("real-mode-chat"),
        request_id=make_request_id("req-real-1"),
        worker_id=make_worker_id("wrk-real-1"),
        revision=make_revision(1),
        spec=RequestSpec(
            question="what's the price of NVDA?",
            tickers=("NVDA",),
            as_of=REAL_MODE_START,
            cost_class="quick",
        ),
        recent_messages=(),
        steer_applied=no_steer_expected,
    )

    try:
        outcome = await worker.run(job)
    finally:
        await worker.aclose()

    assert isinstance(outcome, WorkerAnswer), f"the worker did not answer: {outcome}"

    assert outcome.answer == THE_ANSWER

    assert provider.turns == 2, "a tool loop is two turns: ask for the tool, then answer"

    called: list[str] = []

    for one_call in outcome.tool_calls:
        called.append(one_call.tool)

    assert called == ["get_quote"]


@pytest.mark.anyio
async def test_the_real_worker_sends_every_tool_in_its_first_request() -> None:
    """The model cannot call a tool it was not offered, so the whole set goes on turn one."""
    provider = TwoTurnProvider()

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(provider.handle))

    model = AnthropicModelClient(OFFLINE_KEY, http_client=http_client)

    clock = FakeClock(REAL_MODE_START)

    worker = Worker(
        model,
        ToolRunner(TOOL_DEFINITIONS),
        FakeMarket(),
        FakePortfolios(),
        ToolCache(clock),
        clock,
        SeededIdGen(A_SEED),
        WorkerConfig(),
    )

    job = WorkerJob(
        chat_id=make_chat_id("real-mode-chat"),
        request_id=make_request_id("req-real-2"),
        worker_id=make_worker_id("wrk-real-2"),
        revision=make_revision(1),
        spec=RequestSpec(
            question="what's the price of NVDA?",
            tickers=("NVDA",),
            as_of=REAL_MODE_START,
            cost_class="quick",
        ),
        recent_messages=(),
        steer_applied=no_steer_expected,
    )

    try:
        await worker.run(job)
    finally:
        await worker.aclose()

    first_request = provider.sent[0]

    offered = first_request.get("tools")

    assert isinstance(offered, list)

    offered_count = len(offered)  # pyright: ignore[reportUnknownArgumentType]

    assert offered_count == len(TOOL_DEFINITIONS)

    assert first_request.get("model") == DEFAULT_WORKER_MODEL


@pytest.mark.anyio
async def test_the_tool_result_goes_back_to_the_provider() -> None:
    """The loop is only a loop if the second turn carries what the first turn's tool returned."""
    provider = TwoTurnProvider()

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(provider.handle))

    model = AnthropicModelClient(OFFLINE_KEY, http_client=http_client)

    clock = FakeClock(REAL_MODE_START)

    worker = Worker(
        model,
        ToolRunner(TOOL_DEFINITIONS),
        FakeMarket(),
        FakePortfolios(),
        ToolCache(clock),
        clock,
        SeededIdGen(A_SEED),
        WorkerConfig(),
    )

    job = WorkerJob(
        chat_id=make_chat_id("real-mode-chat"),
        request_id=make_request_id("req-real-3"),
        worker_id=make_worker_id("wrk-real-3"),
        revision=make_revision(1),
        spec=RequestSpec(
            question="what's the price of NVDA?",
            tickers=("NVDA",),
            as_of=REAL_MODE_START,
            cost_class="quick",
        ),
        recent_messages=(),
        steer_applied=no_steer_expected,
    )

    try:
        await worker.run(job)
    finally:
        await worker.aclose()

    second_request = provider.sent[1]

    as_text = json.dumps(second_request)

    assert "toolu_offline_1" in as_text, "the second turn did not answer the first turn's tool call"

    assert "tool_result" in as_text
