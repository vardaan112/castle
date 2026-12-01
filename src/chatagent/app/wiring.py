"""The composition root: the one place that chooses adapters and hands them to the actors.

Everything above this module takes its collaborators as arguments, so this is the only file that
decides what a `Clock` or a `ModelClient` really is. Part 6.6 could not exist until the A1 ruling,
because the "only the actor appends events" contract counted any path to `ports.event_store` and
building an `ActorRegistry` is such a path.

Two modes. `fake` is the simulation's own fakes driven by a `RealClock`, so a person can watch a
demo at human speed with no API key and no network; `CASTLE_FAKE_SPEED` scales the fake worker's
durations. `real` is the Anthropic classifier and the model-backed worker. The market is
Massive when `MASSIVE_API_KEY` is present and `FakeMarket` otherwise.

The slot manager is `PriorityScheduler`, not `SimpleSlotManager`. Part 7.1 built the priority
queue, aging and shortest-job-first and part A4 found that nothing in `src/` ever constructed it,
so the process ran the simpler manager and the spec's scheduling was tested but never on the path.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from chatagent.actor.decide import ActorConfig
from chatagent.actor.intake_adapter import ModelBackedIntake
from chatagent.actor.registry import ActorRegistry, ChatCollaborators, WindowedDebouncer
from chatagent.actor.scheduler import PriorityScheduler
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.clock_real import RealClock
from chatagent.adapters.gateway_memory import MemoryGateway
from chatagent.adapters.gateway_web import WebGateway
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.ids_real import UuidGen
from chatagent.adapters.market_fake import FakeMarket, FakePortfolios
from chatagent.adapters.market_massive import MassiveMarket
from chatagent.adapters.model_anthropic import AnthropicModelClient
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.adapters.store_sqlite import SqliteEventStore
from chatagent.app.config import Settings
from chatagent.demo.intake import ScenarioIntake
from chatagent.demo.scripts import ScenarioScripts
from chatagent.intake.debounce import ClockDebouncer
from chatagent.intake.runner import ModelIntakeRunner
from chatagent.ports.clock import Clock
from chatagent.ports.ids import IdGen
from chatagent.ports.market_data import MarketData
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.worker_fake import FakeWorkerRunner
from chatagent.sim.worker_runner import ModelWorkerRunner
from chatagent.workers.cache import ToolCache
from chatagent.workers.tools import TOOL_DEFINITIONS, ToolRunner
from chatagent.workers.worker import Worker

LOGGER = logging.getLogger(__name__)

type OpenedPlatform = MemoryGateway | WebGateway
"""The two platforms this process can run on, both offering `inject` and a transcript."""

type OpenedStore = MemoryEventStore | SqliteEventStore
"""The two stores this process can be built with, named as adapters rather than as the port.

The A1 ruling lets the composition root *reach* `ports.event_store` through a module that owns it,
such as `actor.registry`, and still forbids **naming** it here. Writing the annotation as the port
broke the contract on the first attempt, which is the ruling working exactly as intended: a
composition root knows its concrete adapters, so it does not need the port's name.
"""

FAKE_SEED = 1

MICROSECONDS_PER_SECOND = 1_000_000

NO_NOISE = 0.0

NO_FAILURES = None

NO_DURATIONS = None

PROVIDER_LOG_NAME = "anthropic"


@dataclass(frozen=True)
class Runtime:
    """One wired process: the registry that serves chats, and everything it was built from.

    The parts are kept rather than hidden because a command line and a web server both need them:
    the chat surface needs the gateway to inject a message, the event panel needs the store to
    subscribe, and `aclose` needs all of them in the right order.
    """

    registry: ActorRegistry

    gateway: OpenedPlatform
    """The platform this process runs on.

    Named as the adapter rather than as `ChatGateway` because a terminal chat and a web server
    both have to *inject* a message and read the transcript, which the port does not offer: the
    port is what the actors post through, not what a surface drives the platform with.
    """

    store: OpenedStore

    clock: Clock

    ids: IdGen

    settings: Settings

    cache: ToolCache

    demo_scripts: ScenarioScripts | None = None
    """The tables a demo scenario installs, or None when this runtime has no fake to script.

    Real mode has nothing to script: the worker calls a provider and the classifier is a model, so
    a scenario's durations and answers would have nowhere to go. The web server reads this to
    decide whether the scenario endpoints exist at all.
    """

    async def aclose(self) -> None:
        """Close everything this runtime owns, actors before the things they were using.

        The order is the point. Actors are closed first so no step is mid-flight when its store or
        gateway goes; the tool cache is cancelled next so no abandoned fetch outlives the process;
        the store is closed last because an actor's final append must land before the file does.

        Only the sqlite store has a file to close; the memory store has no `aclose` at all, which
        is why this asks what the store is rather than whether it has the method.
        """
        await self.registry.aclose()

        self.cache.cancel_in_flight()

        if isinstance(self.store, SqliteEventStore):
            await self.store.aclose()


def quiet_the_provider_logger() -> None:
    """Stop the provider SDK logging whole request bodies, the model's thinking included.

    `anthropic._base_client` logs at DEBUG, and nothing inside the adapter can prevent it, which
    the known-limits note records. The composition root is the one place entitled to set a library's
    level, so it is set here rather than left to whoever runs the process.
    """
    provider_logger = logging.getLogger(PROVIDER_LOG_NAME)

    provider_logger.setLevel(logging.INFO)


async def build_runtime(settings: Settings) -> Runtime:
    """Build one wired runtime from settings, choosing every adapter here and nowhere else.

    Args:
        settings: What to build. `mode` picks fake or real collaborators, `store` picks memory or
            sqlite, and `api_key` decides whether real mode can be built at all.

    Returns:
        The runtime, with its registry started.

    Raises:
        ValueError: If real mode is asked for with no API key, which would otherwise fail later
            inside the first model call rather than at startup.
    """
    quiet_the_provider_logger()

    clock = build_clock(settings)

    ids = build_ids(settings, clock)

    store = await build_store(settings)

    gateway = build_gateway(settings, clock)

    cache = ToolCache(clock)

    scripts = ScenarioScripts()

    collaborators = build_collaborators(settings, clock, ids, cache, scripts)

    config = ActorConfig(intake=settings.intake, outbox=settings.outbox)

    registry = ActorRegistry(gateway, store, clock, ids, collaborators, config)

    registry.start()

    scriptable = None

    if settings.mode == "fake":
        scriptable = scripts

    runtime = Runtime(
        registry=registry,
        gateway=gateway,
        store=store,
        clock=clock,
        ids=ids,
        settings=settings,
        cache=cache,
        demo_scripts=scriptable,
    )

    return runtime


def build_gateway(settings: Settings, clock: Clock) -> OpenedPlatform:
    """Return the platform this process runs on.

    **A gateway over a log that outlives the process gets a namespace for its platform ids**, for
    the same reason `build_ids` stops seeding them: the gateway numbers messages from one in every
    process, so a second process mints `web_000001` again, the fold already holds that id, and the
    actor's duplicate guard drops the first message anybody sends after a restart. The namespace
    is a reading of the clock, which no later process repeats.

    Args:
        settings: The run's settings, whose `gateway` decides this.
        clock: The clock every message and post is stamped from, and the namespace is read from.

    Returns:
        The gateway.
    """
    if settings.gateway == "web":
        over_http: OpenedPlatform = WebGateway(clock, _id_namespace_for(settings, clock))

        return over_http

    in_memory: OpenedPlatform = MemoryGateway(clock)

    return in_memory


def _id_namespace_for(settings: Settings, clock: Clock) -> str:
    """Return a per-process namespace for platform ids, or empty when the log cannot hold them.

    Args:
        settings: The run's settings, whose `store` says whether the log outlives this process.
        clock: The clock the namespace is read from.

    Returns:
        The namespace, empty for a store that starts from nothing every run.
    """
    log_outlives_this_process = settings.store == "sqlite"

    if not log_outlives_this_process:
        return ""

    started_at = clock.now()

    microseconds = int(started_at.timestamp() * MICROSECONDS_PER_SECOND)

    namespace = format(microseconds, "x")

    return namespace


def build_clock(settings: Settings) -> Clock:
    """Return the clock this mode runs on.

    Both modes use a real clock, which is what makes a demo watchable. The fake mode's speed knob
    scales the fake worker's durations instead of the clock, so a demo can be sped up without the
    outbox's own waits becoming untestably short.

    Args:
        settings: The run's settings.

    Returns:
        The clock.
    """
    chosen: Clock = RealClock()

    return chosen


def build_ids(settings: Settings, clock: Clock) -> IdGen:
    """Return the id source: seeded only when the log cannot already hold those ids.

    A seeded generator restarts at the same id every time, so a second process over a **persistent**
    log mints `evt_0001_00000000` again, the store refuses an id it already holds, and the actor is
    given up on -- every question after a restart silently dropped. The crash simulation offsets
    its seed for exactly this reason; a composition root cannot, because it does not know what a
    file already contains. So reproducible ids are for a run that starts from nothing, and a log
    that outlives the process gets ids that cannot collide.

    Args:
        settings: The run's settings.
        clock: The clock the real generator takes each id's timestamp half from.

    Returns:
        The id generator.
    """
    log_outlives_this_process = settings.store == "sqlite"

    if settings.mode == "fake" and not log_outlives_this_process:
        seeded: IdGen = SeededIdGen(FAKE_SEED)

        return seeded

    unique: IdGen = UuidGen(clock)

    return unique


async def build_store(settings: Settings) -> OpenedStore:
    """Return the event store, opened and ready.

    Args:
        settings: The run's settings, whose `store` and `sqlite_path` decide this.

    Returns:
        The store.
    """
    if settings.store == "sqlite":
        opened: OpenedStore = await SqliteEventStore.open(settings.sqlite_path)

        return opened

    in_memory: OpenedStore = MemoryEventStore()

    return in_memory


def build_market(settings: Settings, clock: Clock) -> MarketData:
    """Return the market data source: Massive when its key is present, the fixture otherwise.

    One line decides this, so there is one place to look when an answer quotes a number nobody
    expected. The fixture is not a lesser fallback: every scenario, golden and simulation runs on
    it, so a run with no key still answers every question the demo asks.

    Args:
        settings: The run's settings, whose `massive_api_key` decides this.
        clock: The clock a backoff spends while the real source is throttling.

    Returns:
        The market.
    """
    if settings.massive_api_key.strip() != "":
        live: MarketData = MassiveMarket(settings.massive_api_key, clock)

        return live

    fake: MarketData = FakeMarket()

    return fake


def build_collaborators(
    settings: Settings, clock: Clock, ids: IdGen, cache: ToolCache, scripts: ScenarioScripts
) -> ChatCollaborators:
    """Return the four collaborators every actor in this process shares.

    Args:
        settings: The run's settings.
        clock: The process's only clock.
        ids: The process's only id source.
        cache: The tool cache the workers share, so two members asking one question fetch once.
        scripts: The tables a demo scenario installs, which the fake worker and the fake
            classifier read live. Real mode ignores them.

    Returns:
        The collaborators.

    Raises:
        ValueError: If real mode is asked for with no API key.
    """
    window = ClockDebouncer(clock, settings.intake)

    debouncer = WindowedDebouncer(window)

    slots = PriorityScheduler(clock, ids)

    if settings.mode == "fake":
        oracle = OracleIntake(ids, NO_NOISE, None)

        fake_intake = ScenarioIntake(oracle, scripts.clarifications, scripts.decisions)

        fake_workers = FakeWorkerRunner(
            clock,
            ids,
            scripts.durations,
            scripts.failures,
            settings.fake_speed,
            scripts.answers,
        )

        fake_collaborators = ChatCollaborators(
            intake=fake_intake, workers=fake_workers, slots=slots, debouncer=debouncer
        )

        return fake_collaborators

    if settings.api_key == "":
        no_key_message = "real mode needs an API key; set ANTHROPIC_API_KEY or pass --mode fake"

        raise ValueError(no_key_message)

    model = AnthropicModelClient(settings.api_key)

    real_runner = ModelIntakeRunner(model, ids, settings.classifier)

    real_intake = ModelBackedIntake(real_runner)

    market = build_market(settings, clock)

    worker = Worker(
        model,
        ToolRunner(TOOL_DEFINITIONS),
        market,
        FakePortfolios(),
        cache,
        clock,
        ids,
        settings.worker,
    )

    real_workers = ModelWorkerRunner(worker)

    real_collaborators = ChatCollaborators(
        intake=real_intake, workers=real_workers, slots=slots, debouncer=debouncer
    )

    return real_collaborators


def build_fake_clock_runtime_clock() -> FakeClock:
    """Return a fake clock for a test that wants one, named so nothing production reaches for it.

    `build_runtime` always gives a real clock, because a demo has to be watchable. A test driving
    the whole runtime deterministically needs a virtual one, and this is where it comes from.

    Returns:
        A fresh fake clock at the simulation's own start instant.
    """
    from chatagent.sim.driver import SIM_START

    fake = FakeClock(SIM_START)

    return fake
