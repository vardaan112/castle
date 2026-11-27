"""Serve the demo over HTTP, which is how a person sees the thing work.

One command, no arguments needed: it reads the same `CASTLE_` variables everything else does and
runs the app on a local port. Keeping the server runner here rather than in `app/` means `app`
holds the routes and `cli` holds the ways of starting them, which is the layering the contracts
check.
"""

from __future__ import annotations

import argparse
import sys

import uvicorn

from chatagent.app.config import Settings
from chatagent.app.server import build_app

EXIT_OK = 0

DEFAULT_HOST = "127.0.0.1"

DEFAULT_PORT = 8000

WEB_GATEWAY = "web"


def parse_arguments(argv: tuple[str, ...]) -> argparse.Namespace:
    """Return the parsed options.

    Args:
        argv: The arguments, without the program name.

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(
        prog="castle-web", description="Serve the Castle demo over HTTP."
    )

    parser.add_argument("--host", default=DEFAULT_HOST)

    parser.add_argument("--port", type=int, default=DEFAULT_PORT)

    parser.add_argument("--mode", choices=("fake", "real"), default=None)

    options = parser.parse_args(argv)

    return options


def settings_for(options: argparse.Namespace) -> Settings:
    """Return the settings this invocation serves under.

    The gateway is forced to `web`, because the routes can only speak to a browser's platform and
    a run that reached them with the in-memory one would refuse every request.

    Args:
        options: The parsed options.

    Returns:
        The settings.
    """
    from_environment = Settings()

    chosen_mode = from_environment.mode

    if options.mode is not None:
        chosen_mode = options.mode

    made = Settings(
        mode=chosen_mode,
        store=from_environment.store,
        gateway=WEB_GATEWAY,
        sqlite_path=from_environment.sqlite_path,
        fake_speed=from_environment.fake_speed,
        api_key=from_environment.api_key,
        massive_api_key=from_environment.massive_api_key,
    )

    return made


def main() -> int:
    """Serve until interrupted.

    Returns:
        The process exit code.
    """
    options = parse_arguments(tuple(sys.argv[1:]))

    settings = settings_for(options)

    app = build_app(settings)

    print(f"Castle on http://{options.host}:{options.port} in {settings.mode} mode", flush=True)

    uvicorn.run(app, host=options.host, port=options.port, log_level="warning")

    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
