"""Run the simulation over a block of seeds and print what each one did.

The flags are not a fresh invention: `sim.driver.repro_command` already prints
`simulate --seeds 1 --start <seed> --profile <profile> --noise <noise>` whenever a seed fails, so
this is the command that message has always promised. Changing a flag here breaks every failure
message in the suite, which `tests/unit/cli/test_simulate.py` holds this to.

A run is deterministic in what it checks and not in how long it takes, so the summary reports
counts rather than timings; measurements live in `.reports/`.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from chatagent.sim.driver import NO_NOISE, SeedFailure, SeedRun, run_seed
from chatagent.sim.timeline import EVERY_PROFILE, Profile

EXIT_OK = 0

EXIT_FAILED = 1

DEFAULT_SEEDS = 20

DEFAULT_START = 1

EVERY_PROFILE_NAME = "every"


def profiles_asked_for(chosen: str) -> list[Profile]:
    """Return the profiles one invocation runs.

    Args:
        chosen: The `--profile` value, which may name one profile or every one.

    Returns:
        The profiles, in a stable order.
    """
    if chosen == EVERY_PROFILE_NAME:
        collected: list[Profile] = []

        for one_profile in EVERY_PROFILE:
            collected.append(one_profile)

        return collected

    named: list[Profile] = []

    for one_profile in EVERY_PROFILE:
        if one_profile == chosen:
            named.append(one_profile)

    return named


def profile_for_seed(seed: int, profiles: list[Profile]) -> Profile:
    """Return the profile one seed runs under, rotating through those asked for.

    Args:
        seed: The seed.
        profiles: The profiles in play.

    Returns:
        The profile.
    """
    position = seed % len(profiles)

    chosen = profiles[position]

    return chosen


def render_failure(run: SeedRun, failure: SeedFailure) -> str:
    """Return one failed seed as a line naming how to reproduce it.

    Args:
        run: The run that failed.
        failure: What broke.

    Returns:
        The line.
    """
    rendered = f"seed {run.seed} ({run.profile}) FAILED: {failure.detail}"

    return rendered


def render_summary(runs: list[SeedRun], failures: list[str]) -> str:
    """Return the block's summary.

    Args:
        runs: Every run.
        failures: The failure lines, in order.

    Returns:
        The summary.
    """
    lines: list[str] = []

    steps = 0

    events = 0

    peak = 0

    for one_run in runs:
        steps = steps + one_run.steps

        events = events + one_run.event_count

        if one_run.peak_concurrent_workers > peak:
            peak = one_run.peak_concurrent_workers

    lines.append(f"seeds: {len(runs)}")

    lines.append(f"steps: {steps}")

    lines.append(f"events: {events}")

    lines.append(f"peak concurrent workers: {peak}")

    lines.append(f"failures: {len(failures)}")

    for one_failure in failures:
        lines.append(f"  {one_failure}")

    joined = "\n".join(lines)

    return joined


async def run_block(seeds: int, start: int, chosen_profile: str, noise: float) -> tuple[int, str]:
    """Run one block of seeds and return its exit code and summary.

    Args:
        seeds: How many seeds to run.
        start: The first seed.
        chosen_profile: Which profile, or every one.
        noise: The classifier noise to run with.

    Returns:
        The exit code and the summary to print.
    """
    profiles = profiles_asked_for(chosen_profile)

    runs: list[SeedRun] = []

    failures: list[str] = []

    for one_offset in range(seeds):
        one_seed = start + one_offset

        one_profile = profile_for_seed(one_seed, profiles)

        one_run = await run_seed(one_seed, one_profile, noise)

        runs.append(one_run)

        if one_run.failure is not None:
            failures.append(render_failure(one_run, one_run.failure))

    summary = render_summary(runs, failures)

    if len(failures) > 0:
        return (EXIT_FAILED, summary)

    return (EXIT_OK, summary)


def parse_arguments(argv: tuple[str, ...]) -> argparse.Namespace:
    """Return the parsed options.

    Args:
        argv: The arguments, without the program name.

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(
        prog="simulate",
        description="Run the simulation over a block of seeds and report what broke.",
    )

    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)

    parser.add_argument("--start", type=int, default=DEFAULT_START)

    parser.add_argument(
        "--profile",
        choices=(*EVERY_PROFILE, EVERY_PROFILE_NAME),
        default=EVERY_PROFILE_NAME,
    )

    parser.add_argument("--noise", type=float, default=NO_NOISE)

    options = parser.parse_args(argv)

    return options


def main() -> int:
    """Run the block the arguments ask for and print its summary.

    Returns:
        The process exit code: zero when no seed failed.
    """
    options = parse_arguments(tuple(sys.argv[1:]))

    code, summary = asyncio.run(
        run_block(options.seeds, options.start, options.profile, options.noise)
    )

    print(summary)

    return code


if __name__ == "__main__":
    raise SystemExit(main())
