"""Tests for the composition root: what it builds, what it refuses, and that a chat works.

The end-to-end test here is the one that matters most. Part 6.6 is the first place the real
adapters, the actor and the collaborators are assembled, and the three parts before it each
reported done while nothing had ever run them together.
"""

import asyncio
import logging
import pathlib

import pytest

from chatagent.actor.intake_adapter import ModelBackedIntake
from chatagent.actor.registry import ChatCollaborators
from chatagent.actor.scheduler import PriorityScheduler
from chatagent.adapters.clock_real import RealClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.ids_real import UuidGen
from chatagent.adapters.market_fake import FakeMarket
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.adapters.store_sqlite import SqliteEventStore
from chatagent.app.config import Settings
from chatagent.app.wiring import (
    PROVIDER_LOG_NAME,
    build_clock,
    build_collaborators,
    build_fake_clock_runtime_clock,
    build_ids,
    build_market,
    build_runtime,
    build_store,
    quiet_the_provider_logger,
)
from chatagent.demo.intake import ScenarioIntake
from chatagent.demo.scripts import ScenarioScripts
from chatagent.domain.ids import make_chat_id, make_user_id
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.workers.cache import ToolCache

ANSWER_WAIT_TRIES = 200

ANSWER_WAIT_STEP = 0.05

A_KEY_THAT_IS_NOT_USED = "not-a-real-key"


def built_collaborators(settings: Settings) -> ChatCollaborators:
    """Return what the root would hand the actors for these settings.

    Reading this rather than the registry's own field keeps the assertion on the composition
    root's choice, which is what these tests are about, and spares the registry a public accessor
    that only a test would ever call.

    Args:
        settings: The run's settings.

    Returns:
        The collaborators.
    """
    clock = build_clock(settings)

    ids = build_ids(settings, clock)

    cache = ToolCache(clock)

    scripts = ScenarioScripts()

    made = build_collaborators(settings, clock, ids, cache, scripts)

    return made


def fake_settings() -> Settings:
    """Return settings for a fake-mode, in-memory run.

    Returns:
        The settings.
    """
    made = Settings(mode="fake", store="memory")

    return made


@pytest.mark.asyncio
async def test_a_fake_mode_runtime_answers_a_question_end_to_end() -> None:
    """One question through a wired process comes back as one posted answer.

    This is the claim part 6.6 exists for: the registry, the collaborators, the gateway and the
    store work together in a real process rather than only in the simulation's harness.
    """
    runtime = await build_runtime(fake_settings())

    chat_id = make_chat_id("chat-wiring")

    sender = make_user_id("alice")

    platform = runtime.gateway

    assert isinstance(platform, MemoryGateway)

    platform.inject(chat_id, sender, "what is the price of NVDA?")

    posted: list[str] = []

    for _ in range(ANSWER_WAIT_TRIES):
        await asyncio.sleep(ANSWER_WAIT_STEP)

        posted = []

        for one_entry in platform.transcript():
            if one_entry.kind == "post":
                posted.append(one_entry.text)

        if len(posted) > 0:
            break

    await runtime.aclose()

    assert len(posted) == 1, f"expected one answer, got {posted}"

    assert "NVDA" in posted[0]


def test_the_wired_process_runs_the_priority_scheduler() -> None:
    """The scheduler part 7.1 built is the one the process uses.

    Part A4 found that nothing in `src/` ever constructed `PriorityScheduler`, so the priority
    queue, the aging and the shortest-job-first were tested and then not used. This holds the
    composition root to wiring it rather than the simpler manager.
    """
    collaborators = built_collaborators(fake_settings())

    assert isinstance(collaborators.slots, PriorityScheduler)


def test_fake_mode_uses_the_simulation_s_own_intake() -> None:
    """Fake mode needs no API key, so the classifier behind the demo wrapper is the oracle.

    The wrapper is what lets a demo scenario script one burst as unclear, and it is the only
    thing between the actor and the oracle. Both layers are named here: a wrapper standing in
    front of a model would need a key, which is the thing fake mode promises not to want.
    """
    collaborators = built_collaborators(fake_settings())

    assert isinstance(collaborators.intake, ScenarioIntake)

    assert isinstance(collaborators.intake.inner, OracleIntake)


@pytest.mark.asyncio
async def test_real_mode_without_a_key_is_refused_at_startup() -> None:
    """A missing key fails here rather than inside the first model call.

    The alternative is a process that starts, accepts a question, and only then discovers it
    cannot answer, which is a worse message and a worse place to read it.
    """
    settings = Settings(mode="real", store="memory", api_key="")

    with pytest.raises(ValueError, match="real mode needs an API key"):
        await build_runtime(settings)


def test_real_mode_wires_the_model_backed_classifier() -> None:
    """Real mode's classifier is the model one, wrapped so the actor's queue can take it.

    No call is made: the key is never used because nothing asks the client for anything.
    """
    settings = Settings(mode="real", store="memory", api_key=A_KEY_THAT_IS_NOT_USED)

    collaborators = built_collaborators(settings)

    assert isinstance(collaborators.intake, ModelBackedIntake)


@pytest.mark.asyncio
async def test_a_sqlite_runtime_opens_its_file_and_closes_it(tmp_path: pathlib.Path) -> None:
    """The sqlite store is opened by the root and closed by `aclose`."""
    database_path = f"{tmp_path}/wiring.sqlite"

    settings = Settings(mode="fake", store="sqlite", sqlite_path=database_path)

    runtime = await build_runtime(settings)

    assert isinstance(runtime.store, SqliteEventStore)

    await runtime.aclose()


@pytest.mark.asyncio
async def test_a_memory_runtime_closes_without_a_store_to_close() -> None:
    """The memory store has no `aclose`, and shutting down must not look for one."""
    runtime = await build_runtime(fake_settings())

    assert isinstance(runtime.store, MemoryEventStore)

    await runtime.aclose()


def test_both_modes_run_on_a_real_clock() -> None:
    """A demo has to be watchable, so neither mode speeds time up."""
    fake_clock = build_clock(Settings(mode="fake", store="memory"))

    real_clock = build_clock(Settings(mode="real", store="memory", api_key=A_KEY_THAT_IS_NOT_USED))

    assert isinstance(fake_clock, RealClock)

    assert isinstance(real_clock, RealClock)


def test_fake_mode_mints_reproducible_ids_and_real_mode_mints_uuids() -> None:
    """A demo reproduces; a real process does not have to."""
    clock = RealClock()

    fake_ids = build_ids(Settings(mode="fake", store="memory"), clock)

    real_settings = Settings(mode="real", store="memory", api_key=A_KEY_THAT_IS_NOT_USED)

    real_ids = build_ids(real_settings, clock)

    assert isinstance(fake_ids, SeededIdGen)

    assert isinstance(real_ids, UuidGen)


@pytest.mark.asyncio
async def test_the_store_choice_follows_the_setting(tmp_path: pathlib.Path) -> None:
    """`store` picks the adapter, and nothing else does."""
    in_memory = await build_store(Settings(mode="fake", store="memory"))

    database_path = f"{tmp_path}/chosen.sqlite"

    on_disk = await build_store(Settings(mode="fake", store="sqlite", sqlite_path=database_path))

    assert isinstance(in_memory, MemoryEventStore)

    assert isinstance(on_disk, SqliteEventStore)

    await on_disk.aclose()


def test_the_market_is_the_fixture_when_no_massive_key_is_set() -> None:
    """With no key the fixture answers, so a run with nothing exported still works.

    Part 11.1 has landed, so this is no longer "until the adapter exists": the choice is real, and
    `tests/unit/adapters/test_portfolio_lookthrough.py` holds the other half of it.
    """
    settings = Settings(mode="fake", store="memory", massive_api_key="")

    chosen = build_market(settings, RealClock())

    assert isinstance(chosen, FakeMarket)


def test_the_provider_logger_is_raised_above_debug() -> None:
    """The SDK logs whole request bodies at DEBUG, the model's thinking included."""
    provider_logger = logging.getLogger(PROVIDER_LOG_NAME)

    provider_logger.setLevel(logging.DEBUG)

    quiet_the_provider_logger()

    assert provider_logger.level == logging.INFO


def test_a_test_can_ask_for_a_virtual_clock_by_name() -> None:
    """`build_runtime` always gives a real clock, so a deterministic test needs its own."""
    first = build_fake_clock_runtime_clock()

    second = build_fake_clock_runtime_clock()

    assert first.now() == second.now()
