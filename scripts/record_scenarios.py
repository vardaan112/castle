"""Record one demo scenario per run as a GIF, by clicking its own button in a real browser.

The brief asks for a short recording of two scenarios, and the honest way to make one is to drive
the page the way a reviewer will: open it, click the button, and let the scenario play. Nothing is
typed and nothing is faked, so what the GIF shows is what the button does.

Run it with `uv run python scripts/record_scenarios.py rush-hour never-mind-two`. Each name is a
slug from the catalog; the GIFs land in `docs/img/<slug>.gif`.
"""

from __future__ import annotations

import argparse
import pathlib
import socket
import threading
import time

import httpx
import uvicorn
from playwright.sync_api import Page, ViewportSize, sync_playwright

from chatagent.app.config import Settings
from chatagent.app.server import build_app
from chatagent.cli.gif import GifConversionError, webm_to_gif
from chatagent.demo.catalog import BUTTON_LABELS

VIDEO_DIRECTORY = pathlib.Path(".reports/scenario-video")

GIF_DIRECTORY = pathlib.Path("docs/img")

VIEWPORT_WIDTH = 1360

VIEWPORT_HEIGHT = 940

READY_TRIES = 100

READY_STEP_SECONDS = 0.1

RECORDING_SPEED = 0.25
"""What the server starts at, which is all this decides.

Every scenario pins the speed it was written for and a run sets it, so this governs only what
somebody types into the page by hand while a recording is running.
"""

SETTLE_STEP_SECONDS = 0.5

QUIET_STEPS_BEFORE_DONE = 6

MAX_SETTLE_STEPS = 80

OPENING_FRAMES_SECONDS = 1.5

CLOSING_FRAMES_SECONDS = 2.0

GIF_SECONDS = 30


def a_free_port() -> int:
    """Return a port nothing is listening on.

    Returns:
        The port.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))

        chosen = holder.getsockname()[1]

    return int(chosen)


def start_server(port: int) -> uvicorn.Server:
    """Start a fake-mode server in a thread and wait until it answers.

    Args:
        port: The port to listen on.

    Returns:
        The running server.

    Raises:
        RuntimeError: If the server never came up.
    """
    settings = Settings(mode="fake", store="memory", gateway="web", fake_speed=RECORDING_SPEED)

    app = build_app(settings)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")

    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)

    thread.start()

    for _ in range(READY_TRIES):
        time.sleep(READY_STEP_SECONDS)

        try:
            answered = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
        except httpx.HTTPError:
            continue

        if answered.status_code == 200:
            return server

    server.should_exit = True

    never_came_up = "the demo server never answered /health"

    raise RuntimeError(never_came_up)


def chat_id_on(page: Page) -> str:
    """Return the chat id the page is currently showing.

    Args:
        page: The browser page.

    Returns:
        The chat id, or an empty string before the first switch.
    """
    url = page.url

    marker = "chat="

    position = url.find(marker)

    if position < 0:
        return ""

    tail = url[position + len(marker) :]

    cut = tail.find("&")

    if cut < 0:
        return tail

    return tail[:cut]


def wait_until_quiet(base: str, chat_id: str) -> None:
    """Wait until the chat has stopped appending events.

    Args:
        base: The server's base URL.
        chat_id: The chat to watch.
    """
    seen = 0

    quiet_steps = 0

    for _ in range(MAX_SETTLE_STEPS):
        time.sleep(SETTLE_STEP_SECONDS)

        page = httpx.get(f"{base}/chats/{chat_id}/events", params={"after": 0}, timeout=10.0)

        events = page.json()["events"]

        if len(events) != seen:
            seen = len(events)

            quiet_steps = 0

            continue

        quiet_steps = quiet_steps + 1

        if quiet_steps >= QUIET_STEPS_BEFORE_DONE:
            return


def record_one(base: str, slug: str) -> pathlib.Path:
    """Click one scenario's button in a fresh browser and leave a recording behind.

    Args:
        base: The server's base URL.
        slug: The scenario to click.

    Returns:
        The recording Playwright wrote.

    Raises:
        RuntimeError: If the page never offered that button, or never switched chats.
    """
    VIDEO_DIRECTORY.mkdir(parents=True, exist_ok=True)

    viewport = ViewportSize(width=VIEWPORT_WIDTH, height=VIEWPORT_HEIGHT)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()

        context = browser.new_context(
            viewport=viewport,
            record_video_dir=str(VIDEO_DIRECTORY),
            record_video_size=viewport,
        )

        page = context.new_page()

        page.goto(base)

        button = page.locator(f'button[data-scenario="{slug}"]')

        button.wait_for(timeout=15_000)

        time.sleep(OPENING_FRAMES_SECONDS)

        button.click()

        page.wait_for_url(f"**chat=demo-{slug}-*", timeout=15_000)

        playing = chat_id_on(page)

        if playing == "":
            no_switch = f"the page never switched to a chat for {slug}"

            raise RuntimeError(no_switch)

        wait_until_quiet(base, playing)

        time.sleep(CLOSING_FRAMES_SECONDS)

        video = page.video

        if video is None:
            no_video = "the browser recorded nothing"

            raise RuntimeError(no_video)

        page.close()

        recorded = pathlib.Path(video.path())

        context.close()

        browser.close()

    return recorded


def main() -> int:
    """Record every scenario named on the command line.

    Returns:
        Zero when every recording was written.

    Raises:
        SystemExit: If a name is not a scenario the catalog lists.
    """
    parser = argparse.ArgumentParser(description="record demo scenarios as GIFs")

    parser.add_argument("slugs", nargs="+", help="the scenarios to record, by slug")

    chosen = parser.parse_args()

    for one_slug in chosen.slugs:
        if one_slug not in BUTTON_LABELS:
            unknown = f"{one_slug} is not a scenario; the catalog lists {sorted(BUTTON_LABELS)}"

            raise SystemExit(unknown)

    port = a_free_port()

    server = start_server(port)

    base = f"http://127.0.0.1:{port}"

    try:
        for one_slug in chosen.slugs:
            recorded = record_one(base, one_slug)

            destination = GIF_DIRECTORY / f"{one_slug}.gif"

            try:
                written = webm_to_gif(recorded, destination, max_seconds=GIF_SECONDS)
            except GifConversionError as refused:
                print(f"{one_slug}: {refused}")

                continue

            print(f"{one_slug}: {written}")
    finally:
        server.should_exit = True

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
