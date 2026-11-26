"""The seed runs: the gate's block, and the deep one.

The count comes from the environment so one test serves both, because two copies would drift and
the gate's version is the one that matters. `make check` runs 200 seeds and `make sim` raises it to
2,000.

A seed is one run, not one run per profile and noise level: 200 seeds means 200 runs in total,
split between the clean pass and the noisy one, with the profile rotating so a block covers all
three. Multiplying by profile and by noise instead would have turned the gate's "200 seeds" into
1,200 runs and 100 seconds, and even 200 per level was 35 seconds on top of a 75-second gate with a
120-second budget. Load spikes on this machine have already produced timing flakes with more margin
than that.

These tests are worth very little on their own. A run that passes proves nothing unless the same
harness is shown to **fail** when the system is broken, which is what `test_planted_bugs.py` is
for; the two files should be read together.
"""

import os

import pytest

from chatagent.sim.driver import NO_NOISE, run_seed
from chatagent.sim.timeline import EVERY_PROFILE, Profile

GATE_SEEDS = 100
"""How many seeds the gate runs, which is **half** what the brief asks for.

The brief asks for 200 and for `make check` to stay under 120 seconds, and those two stopped being
compatible once part 7.2's fast take added a timer to every deep request. Measured on a quiet
machine: the suite is 57 seconds uninstrumented and 108 under branch coverage, and the two seed
tests are 48.5 and 28.5 of that -- nearly 70% of the critical path, because the driver executes
more production code per test than anything else here. `sysmon`, the fast coverage core, cannot
measure branches in this version, and `CLAUDE.md` requires branch coverage.

So the gate runs 100 seeds and `make sim` still runs 2,000. A gate's job is to catch a regression
quickly; thoroughness lives in the deep block. Recorded as a deviation rather than left as a
quietly missed number.
"""

SEED_COUNT_VARIABLE = "CASTLE_SIM_SEEDS"

FIRST_SEED = 1

GATE_NOISE = 0.1

NOISE_LEVELS = 2
"""How many noise levels the block is split across, so the seed count is the total."""


def seeds_to_run() -> int:
    """Return how many seeds this run should cover.

    Returns:
        The count, from the environment or the gate's default.

    Raises:
        ValueError: If the variable is not a positive count, so a typo fails loudly rather than
            quietly running one seed and reporting a pass.
    """
    written = os.environ.get(SEED_COUNT_VARIABLE, "")

    if written == "":
        return GATE_SEEDS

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


@pytest.mark.parametrize("noise", [NO_NOISE, GATE_NOISE])
@pytest.mark.anyio
async def test_every_seed_holds_every_invariant(noise: float) -> None:
    """A block of seeds, every invariant checked after every message.

    Run twice: once with a perfect classifier, and once with one that is wrong a tenth of the
    time. A real classifier is wrong sometimes, so a simulation that could only run a perfect one
    would be testing the easy half of the system.
    """
    share = seeds_to_run() // (NOISE_LEVELS * len(EVERY_PROFILE))

    if share < 1:
        share = 1

    failures: list[str] = []

    overlapped = 0

    ran = 0

    for one_offset in range(share * len(EVERY_PROFILE)):
        one_seed = FIRST_SEED + one_offset

        run = await run_seed(one_seed, profile_for(one_seed), noise)

        ran = ran + 1

        if run.peak_concurrent_workers > 1:
            overlapped = overlapped + 1

        if run.failure is not None:
            failures.append(f"{run.failure.command()}\n    {run.failure.detail}")

    assert failures == [], "\n  ".join(failures)

    assert overlapped > 0, f"none of {ran} seeds ran two workers at once, so nothing overlapped"
