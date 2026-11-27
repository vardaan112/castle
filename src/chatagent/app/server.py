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

import pathlib

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from chatagent.adapters.gateway_web import WebGateway
from chatagent.app.config import Settings
from chatagent.app.wiring import Runtime, build_runtime
from chatagent.domain.ids import make_chat_id, make_user_id
from chatagent.domain.messages import MAX_TEXT_LENGTH, MIN_TEXT_LENGTH

__all__ = ["FeedPage", "RuntimeLifespan", "SaidSomething", "ServerState", "build_app"]

STATIC_DIRECTORY = pathlib.Path(__file__).parent / "static"

NOT_FOUND = 404

BAD_REQUEST = 400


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

    app = FastAPI(title="Castle", lifespan=RuntimeLifespan(settings, held))

    app.state.castle = held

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
        """
        gateway = held.require_web_gateway()

        accepted = gateway.inject(
            make_chat_id(chat_id),
            make_user_id(said.sender),
            said.text,
            None,
        )

        item = FeedItem(
            kind="inbound",
            message_id=str(accepted.message_id),
            sender=str(accepted.sender),
            text=accepted.text,
            reply_to=None,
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
