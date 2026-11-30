"""Drive the demo page through the spec's demo script, recording a video of it.

Six of the spec's nine steps happen in the chat and are driven here. The last three are not
chat actions -- killing the server, replaying a session, and running the simulator in a terminal --
so they are named in the printed summary rather than mimed in the browser.

Run it with `uv run python scripts/demo.py`. It starts its own server, so nothing needs to be
running first, and leaves a video behind.

`--gif` converts that recording to `docs/demo.gif`. `--gif --from <webm>` converts a recording
that already exists and launches no browser, which is how the pipeline is exercised without
spending three minutes driving the page. **The GIF is deliberately not committed here**: Phase F
records the one that ships, because it has to show the new split-screen UI.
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

VIDEO_DIRECTORY = pathlib.Path(".reports/demo-video")

SCREENSHOT_DIRECTORY = pathlib.Path("docs/img")

KEPT_VIDEO = pathlib.Path("docs/demo.webm")

KEPT_GIF = pathlib.Path("docs/demo.gif")

VIEWPORT_WIDTH = 1360

VIEWPORT_HEIGHT = 940

DEMO_CHAT = "demo"

READY_TRIES = 100

READY_STEP_SECONDS = 0.1

DEMO_SPEED = 0.25

SETTLE_SECONDS = 2.5

BEAT_SECONDS = 1.2

SETTLE_FRAME_MS = 250

ANSWER_TIMEOUT_MS = 25_000

THE_SCRIPT: tuple[tuple[str, str], ...] = (
    ("bob", "deep dive on how chip tariffs hit my portfolio"),
    ("alice", "what's the price of NVDA?"),
    ("bob", "actually only the last 5 years"),
    ("carol", "how's my portfolio?"),
    ("carol", "and how did TSLA do this year?"),
    ("carol", "never mind"),
    ("carol", "both"),
    ("alice", "and how does that compare to AMD?"),
    ("alice", "anyone want lunch?"),
    ("carol", "yes, in ten minutes"),
)

STEPS_NOT_IN_THE_BROWSER = (
    "kill the server mid-run and restart: answers finish, no duplicates",
    "click Replay: the same transcript, zero model calls",
    "terminal: uv run simulate --seeds 10000, then plant a bug and show the failing seed",
)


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
    """Start the demo server in a thread and wait until it answers.

    Args:
        port: The port to listen on.

    Returns:
        The running server, so the caller can stop it.

    Raises:
        RuntimeError: If the server never came up.
    """
    settings = Settings(mode="fake", store="memory", gateway="web", fake_speed=DEMO_SPEED)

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

    never_came_up = f"the demo server did not come up on port {port}"

    raise RuntimeError(never_came_up)


def speak_as(page: Page, who: str) -> None:
    """Switch the active member, adding them when the switcher does not have them.

    Args:
        page: The browser page.
        who: The member to speak as.
    """
    existing = page.locator("#userSwitcher button", has_text=who)

    if existing.count() > 0:
        existing.first.click()

        return

    page.locator("#newUser").fill(who)

    page.locator("#addUserForm button").click()


def say(page: Page, who: str, text: str) -> None:
    """Say one line as one member, at a pace a viewer can follow.

    Args:
        page: The browser page.
        who: Who is speaking.
        text: What they say.
    """
    speak_as(page, who)

    box = page.locator("#message")

    box.click()

    box.type(text, delay=18)

    page.locator("#send").click()

    page.wait_for_timeout(int(BEAT_SECONDS * 1000))


def run_the_script(page: Page, base: str) -> int:
    """Play the demo and return how many bot answers landed.

    Args:
        page: The browser page.
        base: The server's base URL.

    Returns:
        The number of bot turns on screen at the end.
    """
    page.goto(f"{base}/?chat={DEMO_CHAT}", wait_until="domcontentloaded")

    page.wait_for_selector("#userSwitcher button", timeout=ANSWER_TIMEOUT_MS)

    page.wait_for_timeout(int(BEAT_SECONDS * 1000))

    shot = 0

    for one_index in range(len(THE_SCRIPT)):
        one_who, one_text = THE_SCRIPT[one_index]

        say(page, one_who, one_text)

        if one_index == 1:
            shot = shot + 1

            capture(page, shot, "overlapping-questions")

    page.wait_for_timeout(int(SETTLE_SECONDS * 1000))

    shot = shot + 1

    capture(page, shot, "answers-with-quotes")

    page.locator("#panelToggle").click()

    page.wait_for_timeout(int(BEAT_SECONDS * 1000))

    shot = shot + 1

    capture(page, shot, "chat-only")

    page.locator("#panelToggle").click()

    answered = page.locator(".turn.fromBot").count()

    return answered


def capture(page: Page, number: int, name: str) -> None:
    """Save one screenshot of the page as it stands.

    Taken by Playwright inside this script rather than by hand, so the pictures in `docs/` can be
    remade by running one command and cannot drift from what the demo actually does.

    The transcript is scrolled fully down and the pointer moved off the page first. A review of
    the first set found a message sliced in half by the top of the scroll area in two of three
    pictures, an orphaned reaction whose message had scrolled away, and a button captured in its
    hover state because the cursor had been left on it.

    Args:
        page: The browser page.
        number: Which screenshot this is, so the files sort in the order they were taken.
        name: What it shows.
    """
    SCREENSHOT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    page.mouse.move(0, 0)

    page.evaluate(
        "() => { const t = document.getElementById('transcript');"
        " if (t) { t.scrollTop = t.scrollHeight; } }"
    )

    page.wait_for_timeout(SETTLE_FRAME_MS)

    where = SCREENSHOT_DIRECTORY / f"{number}-{name}.png"

    page.screenshot(path=str(where))


def parse_options(argv: list[str] | None = None) -> argparse.Namespace:
    """Return what was asked for on the command line.

    Args:
        argv: The arguments to read, or None to read the process's own.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(prog="demo", description="Drive the demo page and record it.")

    parser.add_argument(
        "--gif", action="store_true", help=f"also write {KEPT_GIF} from the recording"
    )

    parser.add_argument(
        "--from",
        dest="existing",
        default=None,
        help="convert this recording instead of driving the page, which launches no browser",
    )

    options = parser.parse_args(argv)

    return options


def convert_and_report(source: pathlib.Path) -> int:
    """Write the GIF beside the recording and say how big it came out.

    Args:
        source: The recording to convert.

    Returns:
        The process exit code.
    """
    try:
        written = webm_to_gif(source, KEPT_GIF)
    except GifConversionError as refusal:
        print(f"gif: {refusal}")

        return 1

    print(f"gif: {written} ({written.stat().st_size} bytes)")

    print("not committed here on purpose: Phase F records the GIF that ships")

    return 0


def main(argv: list[str] | None = None) -> int:
    """Record the demo and say where it landed, or convert a recording already made.

    Args:
        argv: The arguments to read, or None to read the process's own.

    Returns:
        The process exit code.
    """
    options = parse_options(argv)

    if options.existing is not None:
        existing_source = pathlib.Path(options.existing)

        converted = convert_and_report(existing_source)

        return converted

    VIDEO_DIRECTORY.mkdir(parents=True, exist_ok=True)

    for one_old in VIDEO_DIRECTORY.glob("*.webm"):
        one_old.unlink()

    port = a_free_port()

    server = start_server(port)

    base = f"http://127.0.0.1:{port}"

    answered = 0

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()

        size = ViewportSize(width=VIEWPORT_WIDTH, height=VIEWPORT_HEIGHT)

        recorded_size = ViewportSize(width=VIEWPORT_WIDTH, height=VIEWPORT_HEIGHT)

        context = browser.new_context(
            viewport=size,
            record_video_dir=str(VIDEO_DIRECTORY),
            record_video_size=recorded_size,
        )

        page = context.new_page()

        answered = run_the_script(page, base)

        context.close()

        browser.close()

    server.should_exit = True

    print(f"bot answers on screen: {answered}")

    recorded = sorted(VIDEO_DIRECTORY.glob("*.webm"))

    for one_video in recorded:
        KEPT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

        KEPT_VIDEO.write_bytes(one_video.read_bytes())

        print(f"video: {KEPT_VIDEO} ({KEPT_VIDEO.stat().st_size} bytes)")

    for one_shot in sorted(SCREENSHOT_DIRECTORY.glob("*.png")):
        print(f"screenshot: {one_shot}")

    print("steps the browser cannot show, for the walkthrough to do live:")

    for one_step in STEPS_NOT_IN_THE_BROWSER:
        print(f"  - {one_step}")

    if options.gif:
        converted = convert_and_report(KEPT_VIDEO)

        return converted

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
