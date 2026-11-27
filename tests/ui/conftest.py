"""A live server for the UI tests, started once and torn down at the end.

Playwright drives a real browser against a real process, so the server cannot be a `TestClient`:
it has to listen on a port. One server serves the whole module, and each test opens the page with
its own `?chat=` so nothing one test says shows up in another's transcript. That is a real
requirement rather than tidiness: the page read a hard-coded chat id until the reload test started
counting the messages every earlier test had sent.
"""

import socket
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn

from chatagent.app.config import Settings
from chatagent.app.server import build_app

READY_TRIES = 100

READY_STEP_SECONDS = 0.1

FAST_ENOUGH = 0.02


def a_free_port() -> int:
    """Return a port nothing is listening on.

    Asking the operating system for one beats picking a number: a fixed port fails whenever
    anything else on the machine already holds it, which on a shared runner is a coin toss.

    Returns:
        The port.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))

        chosen = holder.getsockname()[1]

    return int(chosen)


@pytest.fixture(scope="module")
def live_server() -> Iterator[str]:
    """Run the demo server on a free port for the whole module.

    Yields:
        The base URL the browser should open.
    """
    settings = Settings(mode="fake", store="memory", gateway="web", fake_speed=FAST_ENOUGH)

    app = build_app(settings)

    port = a_free_port()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")

    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)

    thread.start()

    base = f"http://127.0.0.1:{port}"

    ready = False

    for _ in range(READY_TRIES):
        time.sleep(READY_STEP_SECONDS)

        try:
            answered = httpx.get(f"{base}/health", timeout=1.0)
        except httpx.HTTPError:
            continue

        if answered.status_code == 200:
            ready = True

            break

    if not ready:
        server.should_exit = True

        pytest.fail(f"the demo server did not come up on {base}")

    yield base

    server.should_exit = True

    thread.join(timeout=10.0)
