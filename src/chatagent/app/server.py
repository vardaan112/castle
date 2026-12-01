"""The web server: routes over one wired runtime, so a browser can be the platform.

Three things a page needs and nothing more. It posts a typed line, it polls a chat's feed from the
position it already has, and it reads the static files. The actors are reached only through the
`WebGateway`, so the server holds no chat logic at all: a route either hands the gateway a message
or reads its feed.

The runtime is built on startup and closed on shutdown, which is what makes the kill-and-restart
test possible: the gateway outlives nothing, the store outlives everything, and a post key already
in the log is not posted twice.
"""

from __future__ import annotations

import asyncio
import contextlib
import pathlib

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from chatagent.adapters.gateway_web import WebGateway
from chatagent.adapters.market_fake import FAKE_PORTFOLIO_USER_IDS
from chatagent.app.config import Settings
from chatagent.app.wiring import Runtime, build_runtime
from chatagent.demo.catalog import load_scenarios, scenario_named
from chatagent.demo.player import MessageSender, play_scenario
from chatagent.demo.scripts import ScenarioScripts
from chatagent.domain.ids import (
    ChatId,
    MessageId,
    UserId,
    make_chat_id,
    make_message_id,
    make_user_id,
)
from chatagent.domain.messages import MAX_TEXT_LENGTH, MIN_TEXT_LENGTH
from chatagent.ports.clock import Clock
from chatagent.ports.gateway import RejectedSendError
from chatagent.sim.worker_fake import FakeWorkerRunner

__all__ = [
    "ChatStatePage",
    "Controls",
    "EventPage",
    "FeedPage",
    "FreshChat",
    "KnownUsers",
    "RuntimeLifespan",
    "SaidSomething",
    "ScenarioCard",
    "ScenarioList",
    "ScenarioRun",
    "ServerState",
    "SpeedChange",
    "app_from_environment",
    "build_app",
]

STATIC_DIRECTORY = pathlib.Path(__file__).parent / "static"

NOT_FOUND = 404

BAD_REQUEST = 400

MAX_FAKE_SPEED = 10.0

RESET_SLUG = "reset"

NO_SCENARIOS_MESSAGE = "the demo scenarios need fake mode"

MAX_SCENARIO_FIELD_LENGTH = 300


class ScenarioCard(BaseModel):
    """One demo scenario as the page lists it: the button's name, label and hover text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=40)

    label: str = Field(min_length=1, max_length=40)

    description: str = Field(min_length=1, max_length=MAX_SCENARIO_FIELD_LENGTH)

    point_at: str = Field(min_length=1, max_length=MAX_SCENARIO_FIELD_LENGTH)


class ScenarioList(BaseModel):
    """Every demo scenario, in the order the buttons appear in."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenarios: tuple[ScenarioCard, ...]


class ScenarioRun(BaseModel):
    """A scenario that has just started, and the fresh chat it is playing in."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chat_id: str = Field(min_length=1)

    name: str = Field(min_length=1, max_length=40)

    label: str = Field(min_length=1, max_length=40)


class FreshChat(BaseModel):
    """An empty chat nothing has been said in yet."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chat_id: str = Field(min_length=1)


class SaidSomething(BaseModel):
    """One line a person typed into the page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sender: str = Field(min_length=1, max_length=64)

    text: str = Field(min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH)

    reply_to: str | None = None


class FeedItem(BaseModel):
    """One entry the page renders."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str

    message_id: str

    sender: str

    text: str

    reply_to: str | None

    at: str


class FeedPage(BaseModel):
    """A chat's entries from a position onward, with the new position to ask from next."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entries: tuple[FeedItem, ...]

    next_after: int


class Controls(BaseModel):
    """What a viewer may change, and what they may only see.

    Only `fake_speed` is settable. The rest are read from the configuration the runtime was built
    with: they live on frozen models the actors were handed at construction, so changing one would
    mean rebuilding the runtime and losing the chat. Showing them read-only is honest -- a viewer
    can see whether hedging is on without the page pretending it can switch it off.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fake_speed: float = Field(gt=0.0)

    mode: str

    store: str

    require_mention: bool

    hedging_on: bool

    fast_take_on: bool


class SpeedChange(BaseModel):
    """A new speed for the fake worker."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fake_speed: float = Field(gt=0.0, le=MAX_FAKE_SPEED)


class RequestRow(BaseModel):
    """One live request, as the event panel's table shows it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str

    requester: str

    state: str

    revision: int

    cost_class: str

    attempts: int

    question: str


class RequestProjection(BaseModel):
    """One request as the right pane's lanes draw it, folded from the log by the server.

    This is the half of the pane's model that ``ChatState`` already holds. Four of the twelve
    fields the lanes want are absent from it - a request's intake kind, its posted parts, how many
    results the revision fence discarded, and when it entered each state - so the client fold is
    strictly richer and those four are compared against a projection over raw events instead.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str

    requester: str

    seq: int

    state: str

    revision: int

    posted_revision: int | None

    cost_class: str

    question: str

    origin_message_id: str

    active_workers: tuple[str, ...]

    depends_on: tuple[str, ...]


class RequestProjectionPage(BaseModel):
    """Every request in one chat, in the order the lanes stack them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int

    requests: tuple[RequestProjection, ...]


class EventRow(BaseModel):
    """One applied event, as the event log shows it, payload and all.

    ``payload`` is the whole event as JSON, because the right pane folds the log itself rather
    than reading a view somebody computed for it. Naming the fields it wants here would mean
    widening this model every time an event gains one, which happened twice in Phase B alone.
    ``kind`` and ``request_id`` stay as their own fields even though the payload repeats them: the
    chat page reads them by name and this endpoint is not allowed to break it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int

    kind: str

    request_id: str | None

    payload: JsonValue


class ChatStatePage(BaseModel):
    """What the panel needs to draw itself once."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int

    requests: tuple[RequestRow, ...]


def request_named_by(event: object) -> str | None:
    """Return the request an event belongs to, for an event panel to group by.

    Most events carry a ``request_id`` outright. ``RequestCreated`` instead carries the whole
    request, so its id is read from there rather than left unattributed, which would hide a
    request's own first event from a reader asking what happened to it. A ``post_key`` is never
    split to find one: `policy.clarify_post_key` says a clarification's key holds an event id
    where a reader would expect a request, so pairing a confirmation with its intent is a fold
    over the log and not a parse of a key.

    Args:
        event: The applied event.

    Returns:
        The request's id, or None when the event belongs to no single request.
    """
    named = getattr(event, "request_id", None)

    if named is not None:
        return str(named)

    carried_request = getattr(event, "request", None)

    if carried_request is not None:
        return str(carried_request.request_id)

    return None


class EventPage(BaseModel):
    """The events a panel does not have yet, with the position to ask from next."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    events: tuple[EventRow, ...]

    next_after: int


class KnownUsers(BaseModel):
    """The members a demo can speak as."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    users: tuple[str, ...]


class ServerState:
    """What the app holds between requests: one runtime, or none before startup.

    A plain class rather than a dataclass on purpose. Every dataclass under `src/` is held frozen
    by `test_conventions.py`, because the code passes them around assuming they cannot change,
    and this one has to change: the runtime is set when the app starts and taken away when it
    stops. Writing it as a dataclass and unfreezing it would weaken a rule that protects
    everything else.
    """

    def __init__(self, runtime: Runtime | None = None) -> None:
        """Hold a runtime, or none until the app starts.

        Args:
            runtime: The runtime, when there already is one.
        """
        self.runtime = runtime

        self.playing: asyncio.Task[tuple[MessageId, ...]] | None = None

        self.runs_started = 0

    async def stop_playing(self) -> None:
        """Stop whatever scenario is still injecting messages, and wait for it to let go.

        Only the player is stopped. The chat it has already fed carries on answering in its own
        chat id, which is what a viewer who clicks the next button expects: the run they were
        watching does not unwind, it just stops being typed into.
        """
        playing = self.playing

        self.playing = None

        if playing is None:
            return

        if playing.done():
            return

        playing.cancel()

        with contextlib.suppress(asyncio.CancelledError):
            await playing

    def fresh_demo_chat_id(self, slug: str, clock: Clock) -> ChatId:
        """Return a chat id nothing has used yet, named after what is about to play in it.

        The instant is in the id as well as the counter, so a restart over a store that outlives
        the process cannot land a new run on an old run's log.

        Args:
            slug: The scenario's name, or `RESET_SLUG` for an empty chat.
            clock: The only place the instant comes from.

        Returns:
            The chat id.
        """
        self.runs_started = self.runs_started + 1

        now = clock.now()

        stamp = int(now.timestamp())

        chat_id = make_chat_id(f"demo-{slug}-{stamp}-{self.runs_started}")

        return chat_id

    def require(self) -> Runtime:
        """Return the runtime, or say plainly that the app has not started.

        Returns:
            The runtime.

        Raises:
            HTTPException: If the app has no runtime, which a request before startup would hit.
        """
        if self.runtime is None:
            raise HTTPException(status_code=NOT_FOUND, detail="the server has no runtime")

        return self.runtime

    def require_web_gateway(self) -> WebGateway:
        """Return the web gateway, or say plainly that this runtime is not on one.

        The routes can only speak to a browser's platform, so a runtime built with the in-memory
        gateway is a configuration mistake rather than something to work around at request time.

        Returns:
            The web gateway.

        Raises:
            HTTPException: If the app has no runtime, or its runtime is on another platform.
        """
        runtime = self.require()

        if not isinstance(runtime.gateway, WebGateway):
            raise HTTPException(
                status_code=NOT_FOUND, detail="this runtime is not on the web gateway"
            )

        return runtime.gateway


def _scripts_of(state: ServerState) -> ScenarioScripts:
    """Return the scenario tables this runtime can install, or refuse outside fake mode.

    Args:
        state: Where the running runtime is kept.

    Returns:
        The tables.

    Raises:
        HTTPException: 404 when the runtime is a real one, because a scenario's durations,
            answers and failures have nothing to script when the worker calls a provider.
    """
    runtime = state.require()

    scripts = runtime.demo_scripts

    if scripts is None:
        raise HTTPException(status_code=NOT_FOUND, detail=NO_SCENARIOS_MESSAGE)

    return scripts


def _sender_through(gateway: WebGateway) -> MessageSender:
    """Return the one call a player needs: inject a line, and say which message it became.

    Args:
        gateway: The platform the page is on.

    Returns:
        The sender.
    """

    def send(chat_id: ChatId, sender: UserId, text: str, reply_to: MessageId | None) -> MessageId:
        accepted = gateway.inject(chat_id, sender, text, reply_to)

        return accepted.message_id

    return send


def _speed_of(runtime: Runtime) -> float:
    """Return the fake worker's current speed, or the settings' value when there is none.

    Args:
        runtime: The wired process.

    Returns:
        The speed.
    """
    workers = runtime.registry.collaborators_for_demo().workers

    if isinstance(workers, FakeWorkerRunner):
        return workers.speed()

    return runtime.settings.fake_speed


class RuntimeLifespan:
    """Builds the runtime when the app starts and closes it when the app stops.

    Written as a class rather than with `@asynccontextmanager` because the decorator is reported
    deprecated under this project's type settings, and an explicit `__aenter__`/`__aexit__` says
    the same thing in two obvious methods.
    """

    def __init__(self, settings: Settings, state: ServerState) -> None:
        """Hold what to build and where to put it.

        Args:
            settings: What the runtime is built from.
            state: Where the running runtime is kept.
        """
        self._settings = settings

        self._state = state

        self._started: Runtime | None = None

    def __call__(self, app: FastAPI) -> RuntimeLifespan:
        """Return this lifespan, which is what the framework asks the callable for.

        Args:
            app: The app starting up.

        Returns:
            This lifespan.
        """
        return self

    async def __aenter__(self) -> None:
        """Build the runtime and publish it to the routes."""
        started = await build_runtime(self._settings)

        self._started = started

        self._state.runtime = started

    async def __aexit__(self, *details: object) -> None:
        """Close the runtime and take it away from the routes.

        Args:
            details: The exception that ended the app, if any, which is not handled here.
        """
        closing = self._started

        self._started = None

        self._state.runtime = None

        await self._state.stop_playing()

        if closing is not None:
            await closing.aclose()


def build_app(settings: Settings, state: ServerState | None = None) -> FastAPI:
    """Return the app, wired to a runtime it builds on startup.

    Args:
        settings: What to build the runtime from.
        state: The state to use, which a test passes so it can reach the runtime directly.

    Returns:
        The app.
    """
    held = state

    if held is None:
        held = ServerState()

    app = FastAPI(title="Rook", lifespan=RuntimeLifespan(settings, held))

    app.state.rook = held

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Say the server is up, without touching the runtime.

        Returns:
            A tiny body a probe can read.
        """
        return {"status": "ok"}

    @app.post("/chats/{chat_id}/messages")
    async def say(chat_id: str, said: SaidSomething) -> FeedItem:
        """Take one typed line and hand it to the actors.

        Args:
            chat_id: The chat it was typed into.
            said: Who said what.

        Returns:
            The message as the platform recorded it.

        Raises:
            HTTPException: If `reply_to` names a message this platform has not seen, which is a
                page quoting something that is not there rather than a fault in the server.
        """
        gateway = held.require_web_gateway()

        quoted = None

        if said.reply_to is not None:
            quoted = make_message_id(said.reply_to)

        try:
            accepted = gateway.inject(
                make_chat_id(chat_id),
                make_user_id(said.sender),
                said.text,
                quoted,
            )
        except RejectedSendError as refused:
            raise HTTPException(status_code=BAD_REQUEST, detail=str(refused)) from refused

        item = FeedItem(
            kind="inbound",
            message_id=str(accepted.message_id),
            sender=str(accepted.sender),
            text=accepted.text,
            reply_to=said.reply_to,
            at=accepted.received_at.isoformat(),
        )

        return item

    @app.get("/chats/{chat_id}/feed")
    async def feed(chat_id: str, after: int = 0) -> FeedPage:
        """Return what the page does not have yet.

        Args:
            chat_id: The chat to read.
            after: How many entries the page already has.

        Returns:
            The entries after that position.
        """
        gateway = held.require_web_gateway()

        if after < 0:
            raise HTTPException(status_code=BAD_REQUEST, detail="after may not be negative")

        entries = gateway.feed(make_chat_id(chat_id), after)

        collected: list[FeedItem] = []

        for one_entry in entries:
            collected.append(
                FeedItem(
                    kind=one_entry.kind,
                    message_id=one_entry.message_id,
                    sender=one_entry.sender,
                    text=one_entry.text,
                    reply_to=one_entry.reply_to,
                    at=one_entry.at,
                )
            )

        page = FeedPage(entries=tuple(collected), next_after=after + len(collected))

        return page

    @app.get("/users")
    async def users() -> KnownUsers:
        """Return the members the demo can speak as.

        Returns:
            Their names, so the switcher is not hard-coded in the page.
        """
        named: list[str] = []

        for one_id in FAKE_PORTFOLIO_USER_IDS:
            named.append(str(one_id))

        return KnownUsers(users=tuple(named))

    @app.get("/chats/{chat_id}/state")
    async def chat_state(chat_id: str) -> ChatStatePage:
        """Return the chat's live requests, which is the panel's table.

        Args:
            chat_id: The chat to read.

        Returns:
            The requests and the version they were folded at.
        """
        runtime = held.require()

        actor = runtime.registry.actor_for(make_chat_id(chat_id))

        if actor is None:
            return ChatStatePage(version=0, requests=())

        folded = actor.state

        rows: list[RequestRow] = []

        for one_request in folded.requests.values():
            attempts = folded.attempts.get(one_request.request_id, 0)

            rows.append(
                RequestRow(
                    request_id=str(one_request.request_id),
                    requester=str(one_request.requester),
                    state=str(one_request.state.value),
                    revision=int(one_request.revision),
                    cost_class=str(one_request.spec.cost_class),
                    attempts=attempts,
                    question=one_request.spec.question,
                )
            )

        return ChatStatePage(version=folded.version, requests=tuple(rows))

    @app.get("/chats/{chat_id}/requests")
    async def chat_requests(chat_id: str) -> RequestProjectionPage:
        """Return every request this chat holds, as the right pane's lanes need them.

        Separate from ``/chats/{chat_id}/state`` on purpose: that one is the chat page's table and
        the page reads its fields by name, so the two consumers are kept independent rather than
        one shape being stretched to serve both.

        Args:
            chat_id: The chat to read.

        Returns:
            The requests, ordered by arrival position, and the version they were folded at.
        """
        runtime = held.require()

        actor = runtime.registry.actor_for(make_chat_id(chat_id))

        if actor is None:
            return RequestProjectionPage(version=0, requests=())

        folded = actor.state

        rows: list[RequestProjection] = []

        for one_request_id in folded.request_order:
            one_request = folded.requests[one_request_id]

            worker_names: list[str] = []

            for one_worker in sorted(one_request.active_workers):
                worker_names.append(str(one_worker))

            dependency_names: list[str] = []

            for one_dependency in sorted(one_request.depends_on):
                dependency_names.append(str(one_dependency))

            posted_at = None

            if one_request.posted_revision is not None:
                posted_at = int(one_request.posted_revision)

            rows.append(
                RequestProjection(
                    request_id=str(one_request.request_id),
                    requester=str(one_request.requester),
                    seq=int(one_request.seq),
                    state=str(one_request.state.value),
                    revision=int(one_request.revision),
                    posted_revision=posted_at,
                    cost_class=str(one_request.spec.cost_class),
                    question=one_request.spec.question,
                    origin_message_id=str(one_request.origin_message_id),
                    active_workers=tuple(worker_names),
                    depends_on=tuple(dependency_names),
                )
            )

        return RequestProjectionPage(version=folded.version, requests=tuple(rows))

    @app.get("/chats/{chat_id}/events")
    async def events(chat_id: str, after: int = 0) -> EventPage:
        """Return the applied events a panel has not seen yet.

        The log is read from the store rather than from the actor, because the store is what
        actually happened: an actor's folded state is a summary and cannot say in what order.

        Args:
            chat_id: The chat to read.
            after: The version the panel already has.

        Returns:
            The events after that version.
        """
        runtime = held.require()

        if after < 0:
            raise HTTPException(status_code=BAD_REQUEST, detail="after may not be negative")

        stored = await runtime.store.read(make_chat_id(chat_id), after)

        rows: list[EventRow] = []

        highest = after

        for one_stored in stored:
            request_text = request_named_by(one_stored.event)

            as_json = one_stored.event.model_dump(mode="json")

            rows.append(
                EventRow(
                    version=one_stored.version,
                    kind=type(one_stored.event).__name__,
                    request_id=request_text,
                    payload=as_json,
                )
            )

            highest = one_stored.version

        return EventPage(events=tuple(rows), next_after=highest)

    @app.get("/controls")
    async def controls() -> Controls:
        """Return what a viewer may change and what they may only see.

        Returns:
            The controls.
        """
        runtime = held.require()

        current = _speed_of(runtime)

        return Controls(
            fake_speed=current,
            mode=runtime.settings.mode,
            store=runtime.settings.store,
            require_mention=runtime.settings.intake.require_mention,
            hedging_on=True,
            fast_take_on=True,
        )

    @app.post("/controls/speed")
    async def set_speed(change: SpeedChange) -> Controls:
        """Change how long the fake worker takes, which is the one control that really works.

        Args:
            change: The new speed.

        Returns:
            The controls as they now stand.

        Raises:
            HTTPException: If this runtime has no fake worker to slow down.
        """
        runtime = held.require()

        workers = runtime.registry.collaborators_for_demo().workers

        if not isinstance(workers, FakeWorkerRunner):
            raise HTTPException(
                status_code=BAD_REQUEST, detail="this runtime has no fake worker to speed up"
            )

        workers.set_speed(change.fake_speed)

        return await controls()

    @app.get("/api/demo/scenarios")
    async def demo_scenarios() -> ScenarioList:
        """List the scripted demo chats a click can start, in button order.

        Returns:
            The scenarios.

        Raises:
            HTTPException: 404 outside fake mode, which is how the page knows to hide the panel.
        """
        _scripts_of(held)

        scenarios = load_scenarios()

        cards: list[ScenarioCard] = []

        for one_scenario in scenarios:
            cards.append(
                ScenarioCard(
                    name=one_scenario.name,
                    label=one_scenario.label,
                    description=one_scenario.description,
                    point_at=one_scenario.point_at,
                )
            )

        listed = ScenarioList(scenarios=tuple(cards))

        return listed

    @app.post("/api/demo/run/{name}")
    async def run_demo_scenario(name: str) -> ScenarioRun:
        """Install one scenario's scripts and start playing it into a fresh chat.

        A click while another scenario is still being typed in stops that player rather than
        refusing the new one: a viewer who moves on has moved on, and the chat already fed keeps
        answering in its own id.

        Every run sets the worker's speed, to the scenario's own when it names one and to this
        process's default otherwise. A scenario that did not reset it would leave the last
        scenario's speed behind, and three of the thresholds these scenarios turn on -- the status
        line, the restart cutoff and the retry backoff -- are real seconds that no speed scales.

        Args:
            name: The scenario's slug.

        Returns:
            The run, carrying the chat id the page should switch to.

        Raises:
            HTTPException: 404 outside fake mode, for a slug the catalog does not hold, or when
                this runtime has no fake worker to script.
        """
        scripts = _scripts_of(held)

        runtime = held.require()

        gateway = held.require_web_gateway()

        scenario = scenario_named(name)

        if scenario is None:
            raise HTTPException(status_code=NOT_FOUND, detail=f"no demo scenario called {name}")

        workers = runtime.registry.collaborators_for_demo().workers

        if not isinstance(workers, FakeWorkerRunner):
            raise HTTPException(status_code=NOT_FOUND, detail=NO_SCENARIOS_MESSAGE)

        await held.stop_playing()

        scripts.install(scenario)

        speed = runtime.settings.fake_speed

        if scenario.pinned_speed is not None:
            speed = scenario.pinned_speed

        workers.set_speed(speed)

        chat_id = held.fresh_demo_chat_id(scenario.name, runtime.clock)

        send = _sender_through(gateway)

        playing = asyncio.create_task(play_scenario(scenario, chat_id, send, runtime.clock))

        held.playing = playing

        started = ScenarioRun(chat_id=str(chat_id), name=scenario.name, label=scenario.label)

        return started

    @app.post("/api/demo/reset")
    async def reset_demo_chat() -> FreshChat:
        """Stop any scenario, forget its scripts, and hand back an empty chat to type into.

        Returns:
            The fresh chat.

        Raises:
            HTTPException: 404 outside fake mode.
        """
        scripts = _scripts_of(held)

        runtime = held.require()

        await held.stop_playing()

        scripts.clear()

        chat_id = held.fresh_demo_chat_id(RESET_SLUG, runtime.clock)

        fresh = FreshChat(chat_id=str(chat_id))

        return fresh

    if STATIC_DIRECTORY.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")

        @app.get("/")
        async def index() -> FileResponse:
            """Serve the page.

            Returns:
                The page's file.
            """
            return FileResponse(STATIC_DIRECTORY / "index.html")

    return app


def app_from_environment() -> FastAPI:
    """Return an app built from the environment, which is what a server runner asks for.

    `uvicorn --factory` wants a callable taking nothing, and `build_app` needs settings, so this
    is the one line between them. It reads the same `CASTLE_` variables everything else does.

    Returns:
        The app.
    """
    settings = Settings()

    made = build_app(settings)

    return made
