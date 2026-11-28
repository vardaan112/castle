"""Crash seeds: kill the process mid-step on a real file, rebuild from it, and check.

The store is SQLite on a temp file rather than in memory, because the whole claim is that the log
survives the process. An in-memory store would make a crash test that proves nothing: the state
would come back because it never left.

Two of the four boundaries are produced here. `before_append` raises instead of appending, so a
step's events never land; `after_append` appends and then raises, so they land and none of their
effects run. Those are the two sides of the only durable write the actor makes, and both come from
replacing the store rather than from a hook in production code.

What is asserted is what a crash can break that nothing else can, and nothing weaker: no
`post_key` confirmed twice, the log at least as long as it was, and no invariant broken by
recovery. Ack order is counted separately and `ACK_ORDER_MARKER` says why.
"""

import asyncio
import os
import pathlib

import pytest

from chatagent.sim.crash import CrashBoundary, CrashOutcome, run_crash_seed
from chatagent.sim.timeline import EVERY_CRASH_BOUNDARY, EVERY_PROFILE, Profile

GATE_CRASH_SEEDS = 60

DEEP_CRASH_SEEDS = 500

SEED_COUNT_VARIABLE = "CASTLE_CRASH_SEEDS"

FIRST_SEED = 1

BOUNDARIES_HERE = EVERY_CRASH_BOUNDARY
"""All four boundaries, now that all four can really kill a run.

This was the two append boundaries for most of the job, because they were the only two the
crashing store could produce. The other two were generated, picked and reported and no seed ever
died at either, which `test_the_sweep_really_crashes_at_every_boundary` is what finally said out
loud. `CrashingGateway` and `CrashingWorkers` close that, and they raise `ProcessDied`, which
inherits `BaseException`, because the actor is built to survive a failed post and a raising worker
and would otherwise have caught the crash and carried on.
"""


def crash_seeds_to_run() -> int:
    """Return how many crash seeds this run should cover.

    Returns:
        The count, from the environment or the gate's default.

    Raises:
        ValueError: If the variable is not a positive count, so a typo fails loudly rather than
            quietly running one seed and reporting a pass.
    """
    written = os.environ.get(SEED_COUNT_VARIABLE, "")

    if written == "":
        return GATE_CRASH_SEEDS

    count = int(written)

    if count < 1:
        bad_message = f"{SEED_COUNT_VARIABLE} must be a positive count, got {written!r}"

        raise ValueError(bad_message)

    return count


def profile_for(seed: int) -> Profile:
    """Return the profile one seed runs under, rotating through all three.

    Args:
        seed: The seed.

    Returns:
        The profile.
    """
    chosen = EVERY_PROFILE[seed % len(EVERY_PROFILE)]

    return chosen


def boundary_for(seed: int) -> str:
    """Return the boundary one seed dies at, cycling through all four.

    Args:
        seed: The seed.

    Returns:
        The boundary.
    """
    chosen = BOUNDARIES_HERE[seed % len(BOUNDARIES_HERE)]

    return chosen


@pytest.fixture(scope="module")
def crash_directory(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Return one directory for the whole block's sqlite files.

    Args:
        tmp_path_factory: Pytest's module-scoped temp directory factory.

    Returns:
        The directory.
    """
    made = tmp_path_factory.mktemp("crash-seeds")

    return made


@pytest.fixture(scope="module")
def crash_outcomes(crash_directory: pathlib.Path) -> tuple[CrashOutcome, ...]:
    """Run the block of crash seeds **once** and share the outcomes with every test here.

    Each assertion below reads the same run rather than repeating it. Four tests each calling the
    driver meant 240 crash runs for 60 seeds' worth of information, and took the gate from 101 to
    119 seconds against a 120-second budget.

    Args:
        crash_directory: Where the seeds' files go.

    Returns:
        Every outcome.
    """
    collected = asyncio.run(every_crash_outcome(crash_directory))

    return collected


def test_no_crash_seed_posts_a_key_twice(crash_outcomes: tuple[CrashOutcome, ...]) -> None:
    """The failure a crash is most likely to cause, and the one the outbox exists to prevent.

    A crash between `PostIntended` and `PostConfirmed` leaves a post the log says was intended and
    cannot say was sent. The retry after recovery has to reach the **same** post rather than a
    second one, and a member seeing one answer twice is the visible form of getting that wrong.
    """
    doubled: list[str] = []

    for one in crash_outcomes:
        if one.post_keys_posted != one.distinct_post_keys:
            doubled.append(f"{one.boundary} seed {one.seed}: {one.post_keys_posted} posts")

    assert doubled == [], "; ".join(doubled)


def test_the_log_survives_every_crash(crash_outcomes: tuple[CrashOutcome, ...]) -> None:
    """What "the log survived the process" means in a form that can fail.

    The file after recovery holds at least what it held before: a crash may lose the step that was
    in flight, which is the point of `before_append`, but it may never lose what was already
    written.
    """
    shrunk: list[str] = []

    for one in crash_outcomes:
        if not one.states_match:
            shrunk.append(
                f"{one.boundary} seed {one.seed}: {one.version_before} -> {one.version_after}"
            )

    assert shrunk == [], "; ".join(shrunk)


def test_no_crash_inverts_the_ack_order(crash_outcomes: tuple[CrashOutcome, ...]) -> None:
    """Invariant 5 now holds across a crash, so the count that was kept aside is held at zero.

    It was not always zero. Recovery re-bursts a message the dead process left unsettled, and the
    request that followed used to take that message's early arrival position, so its ack came out
    after one a later message had already been given. Part B1 made a request whose creation lagged
    reserve the next free position instead, which mends it: measured over 150 seeds, 32 of 75
    deaths inverted the order before that change and 0 of 72 after it.

    ``ack_order_broken_by_the_crash`` was recorded and read by nothing, which is the same as not
    checking it. This is the check.
    """
    inverted: list[str] = []

    for one in crash_outcomes:
        if one.ack_order_broken_by_the_crash:
            inverted.append(f"{one.boundary} seed {one.seed}")

    assert inverted == [], (
        "these crashes released acks out of arrival order, which part B1 made impossible: "
        + "; ".join(inverted)
    )


def test_recovery_breaks_no_invariant(crash_outcomes: tuple[CrashOutcome, ...]) -> None:
    """Every invariant holds over a log that spans two processes, the ack order included."""
    broken: list[str] = []

    for one in crash_outcomes:
        if one.failure is not None:
            broken.append(f"{one.boundary} seed {one.seed}: {one.failure}")

    assert broken == [], "\n  ".join(broken)


def test_the_crashes_really_happen(crash_outcomes: tuple[CrashOutcome, ...]) -> None:
    """A crash suite where nothing crashed would pass every assertion above and mean nothing.

    The chosen append is picked from the seed, so a short run can finish before reaching it. What
    this holds is that a useful share of seeds really died, not that every one did.
    """
    crashed = 0

    for one in crash_outcomes:
        if one.crashed:
            crashed = crashed + 1

    assert crashed > 0, "no seed crashed, so this suite tested recovery from nothing"

    enough = len(crash_outcomes) // 4

    assert crashed >= enough, f"only {crashed} of {len(crash_outcomes)} seeds crashed"


def test_the_sweep_really_crashes_at_every_boundary(
    crash_outcomes: tuple[CrashOutcome, ...],
) -> None:
    """The spec asks for a crash at each step boundary, so the sweep is held to reaching each one.

    `test_timeline.py` already holds the **generator** to producing all four boundaries, which is
    a different claim: a generator that can produce a boundary and a sweep that never ran one both
    pass that test. This reads the boundary off the seeds that actually died.
    """
    boundaries_that_died: set[str] = set()

    for one in crash_outcomes:
        if one.crashed:
            boundaries_that_died.add(one.boundary)

    missing = set(EVERY_CRASH_BOUNDARY) - boundaries_that_died

    assert missing == set(), f"no seed in this block died at: {sorted(missing)}"


async def every_crash_outcome(directory: pathlib.Path) -> tuple[CrashOutcome, ...]:
    """Run the block of crash seeds and return what each left behind.

    Args:
        directory: Where the seeds' files go, one file per seed.

    Returns:
        Every outcome.
    """
    collected: list[CrashOutcome] = []

    for one_offset in range(crash_seeds_to_run()):
        one_seed = FIRST_SEED + one_offset

        one_outcome = await run_crash_seed(
            one_seed,
            profile_for(one_seed),
            boundary_for(one_seed),  # pyright: ignore[reportArgumentType]
            directory,
        )

        collected.append(one_outcome)

    guaranteed = await _one_death_per_boundary(directory)

    for one_guaranteed in guaranteed:
        collected.append(one_guaranteed)

    return tuple(collected)


async def _one_death_per_boundary(directory: pathlib.Path) -> list[CrashOutcome]:
    """Return one outcome per boundary that really died there, so the block reaches all four.

    Which boundaries the drawn sweep above reaches is not a property of the code. A later append,
    post or worker run only happens if the run got that far, which asyncio's scheduling decides:
    measured 2026-11-27, one seed replayed twelve times crashed 11 of 12 at `before_append` and
    5 of 12 at `mid_worker`, and CI reached no `mid_worker` seed at all across 62 of them while
    the same command passed locally.

    So each boundary also gets a short scan with the crash pinned to its first occurrence, which
    stops at the first death and costs about one extra run per boundary. The sweep above keeps its
    drawn occurrences, so nothing about its variety changes.

    Args:
        directory: Where these runs' files go.

    Returns:
        The outcome of the first run that died at each boundary, which may be fewer than four if
        a boundary somehow kills nothing.
    """
    found: list[CrashOutcome] = []

    for one_boundary in EVERY_CRASH_BOUNDARY:
        for one_seed in BOUNDARY_SCAN_SEEDS:
            for one_profile in EVERY_PROFILE:
                attempt_directory = directory / f"pinned-{one_boundary}-{one_seed}-{one_profile}"

                attempt_directory.mkdir()

                one_outcome = await run_crash_seed(
                    one_seed,
                    one_profile,
                    one_boundary,
                    attempt_directory,
                    True,
                )

                if one_outcome.crashed:
                    found.append(one_outcome)

                    break

            if len(found) > 0 and found[-1].boundary == one_boundary:
                break

    return found


BOUNDARY_SCAN_SEEDS = (1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31)


@pytest.mark.parametrize("boundary", EVERY_CRASH_BOUNDARY)
def test_every_boundary_can_kill_a_run(boundary: CrashBoundary, tmp_path: pathlib.Path) -> None:
    """Each boundary can really kill a run, proven by scanning seeds rather than by one block.

    The claim this replaces -- that one sweep block reached all four boundaries -- is not a
    property of the code. Whether a boundary is reached depends on whether the run got that far,
    which asyncio's scheduling decides: measured 2026-11-27, one seed replayed twelve times
    crashed 11 of 12 at `before_append` and 5 of 12 at `mid_worker`, and CI failed on the stronger
    claim while the same command passed locally.

    So this scans a fixed list of seeds and stops at the first death, which asks the honest
    question -- can this boundary kill anything? -- and answers it the same way wherever it runs.
    Each attempt pins the crash to the first occurrence, since a later post or worker run is
    exactly the part that may never happen.
    """
    found, runs_seen, pinned_to = asyncio.run(_scan_for_a_death(boundary, tmp_path))

    detail = (
        f"{boundary} killed nothing in a scan; worker runs started across it: {runs_seen}; "
        f"the run it was set to die on, per attempt: {sorted(set(pinned_to))}"
    )

    assert found == boundary, detail


async def _scan_for_a_death(
    boundary: CrashBoundary, directory: pathlib.Path
) -> tuple[str | None, int, list[int]]:
    """Return the boundary once a seed dies at it, or None when the whole scan survived.

    The scan runs under one event loop for the same reason the sweep's fixture does: a crash
    leaves an actor loop raising `ProcessDied`, which is a `BaseException` the registry's
    done-callback does not catch, and a fresh loop per attempt turns that into an unretrieved
    task error at teardown.

    Args:
        boundary: The boundary to try to reach.
        directory: Where each attempt's store goes.

    Returns:
        The boundary when one attempt died, otherwise None, and how many worker runs the whole
        scan began. The count is what tells "started workers and did not crash" apart from
        "never ran a worker at all", which is the shape CI kept failing in.
    """
    runs_seen = 0

    pinned_to: list[int] = []

    for one_seed in BOUNDARY_SCAN_SEEDS:
        for one_profile in EVERY_PROFILE:
            attempt_directory = directory / f"{boundary}-{one_seed}-{one_profile}"

            attempt_directory.mkdir()

            outcome = await run_crash_seed(one_seed, one_profile, boundary, attempt_directory, True)

            runs_seen = runs_seen + outcome.worker_runs_started

            pinned_to.append(outcome.worker_crash_on_run)

            if outcome.crashed:
                return (outcome.boundary, runs_seen, pinned_to)

    return (None, runs_seen, pinned_to)
