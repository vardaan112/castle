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

GATE_SEEDS = 200
"""How many seeds the gate runs, which is what the brief asks for.

It was 100 for most of the build, because the brief's 200 seeds and its 120-second cap had stopped
being compatible. Both halves of that have since moved: the cap is 150 seconds, and the seed tests
are far cheaper than when the deviation was recorded. `make sim` still runs 2,000, because a gate's
job is to catch a regression quickly while thoroughness lives in the deep block.

Measurements live in `.reports/`, not here, for exactly the reason this docstring is being
rewritten: the figures the old one quoted were stale by the time they were acted on.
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


ACK_ORDER_SEED = 26
"""The seed whose clarified request first released an ack out of arrival order.

Its run has a clarification answered while a later message is already being decided, which is the
one shape that makes a request decidable after a request that arrived behind it. Invariant 5 is
the spec's own strict wording, so the position rule rather than the property has to absorb it.
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("noise", [0.0, 0.1])
async def test_the_seed_that_inverted_the_ack_order_stays_in_order(noise: float) -> None:
    """Seed 26, pinned, because a block of two hundred can stop covering one shape silently.

    It is inside the gate's range today and would be caught there, but the range is a count rather
    than a promise: raising the first seed or shrinking the block would drop it without a word.

    Args:
        noise: The noise level to run it under.
    """
    run = await run_seed(ACK_ORDER_SEED, profile_for(ACK_ORDER_SEED), noise)

    assert run.failure is None, f"{run.failure.command()}\n    {run.failure.detail}"
