"""The simulation driver: that a seed replays, that a failure names its step, and what it costs.

The driver's claim is that it swaps nothing it does not have to, so the tests here are mostly about
what it is *not* doing: not inventing time, not inventing ids, not reaching a network, and not
quietly diverging between two runs of the same seed. A simulation that could not be replayed would
turn every failure into a story rather than a bug report.
"""

import pytest

from chatagent.domain.ids import make_chat_id
from chatagent.sim.driver import NO_NOISE, SIM_START, SeedFailure, repro_command, run_seed
from chatagent.sim.timeline import EVERY_PROFILE, Profile, generate

SOME_SEED = 7


@pytest.mark.anyio
@pytest.mark.parametrize("profile", list(EVERY_PROFILE))
async def test_every_profile_runs_clean(profile: Profile) -> None:
    """A seed with no noise has to hold every invariant at every step."""
    run = await run_seed(SOME_SEED, profile)

    assert run.failure is None, f"{run.failure}"

    assert run.steps == len(run.timeline.messages)

    assert run.event_count > 0


@pytest.mark.anyio
async def test_a_seed_replays_exactly() -> None:
    """Two runs of one seed must agree, or a failing seed is not a reproduction."""
    first = await run_seed(SOME_SEED, "busy")

    second = await run_seed(SOME_SEED, "busy")

    assert first.event_count == second.event_count

    assert first.steps == second.steps

    assert sorted(first.states) == sorted(second.states)

    for one_chat_id in first.states:
        assert first.states[one_chat_id] == second.states[one_chat_id]


@pytest.mark.anyio
async def test_two_seeds_do_not_run_the_same() -> None:
    """A thousand seeds that all did the same thing would be one test repeated."""
    first = await run_seed(1, "busy")

    second = await run_seed(2, "busy")

    assert first.event_count != second.event_count or first.steps != second.steps


@pytest.mark.anyio
async def test_noise_is_a_separate_stream_from_the_timeline() -> None:
    """Two runs differing only in noise must share a timeline, or nothing is being isolated.

    Seeding both from the same number would couple the misclassifications to the message
    schedule, so a run meant to differ only in noise would differ in its messages too and the
    comparison would mean nothing.
    """
    quiet = await run_seed(SOME_SEED, "busy", NO_NOISE)

    noisy = await run_seed(SOME_SEED, "busy", 0.3)

    assert quiet.timeline == noisy.timeline


@pytest.mark.anyio
async def test_noise_holds_every_invariant() -> None:
    """The robustness claim: a wrong classification must not break the system's promises."""
    for one_profile in EVERY_PROFILE:
        run = await run_seed(SOME_SEED, one_profile, 0.1)

        assert run.failure is None, f"{one_profile}: {run.failure}"


@pytest.mark.anyio
async def test_the_run_starts_from_one_fixed_instant() -> None:
    """A run that started from the wall clock would not be a function of its seed."""
    run = await run_seed(SOME_SEED, "calm")

    assert run.timeline == generate(SOME_SEED, "calm")

    assert SIM_START.tzinfo is not None


def test_a_failure_carries_a_command_that_reproduces_it() -> None:
    """A seed nobody can replay is a story, not a bug report."""
    failure = SeedFailure(
        seed=1234,
        profile="chaotic",
        noise=0.1,
        step=17,
        chat_id=make_chat_id("chat-a"),
        detail="invariant 3: something followed a cancel",
    )

    command = failure.command()

    assert "--seeds 1" in command

    assert "--start 1234" in command

    assert "--profile chaotic" in command

    assert "--noise 0.1" in command


def test_the_repro_command_names_every_input_a_run_depends_on() -> None:
    """A command missing one input would replay a different run."""
    command = repro_command(99, "calm", 0.25)

    assert "99" in command

    assert "calm" in command

    assert "0.25" in command


@pytest.mark.anyio
@pytest.mark.parametrize("profile", list(EVERY_PROFILE))
async def test_the_run_really_overlaps_work(profile: Profile) -> None:
    """The simulation has to run questions at the same time, or it tests nothing that matters.

    An earlier driver settled each message to complete quiet before checking, which looked tidy
    and meant no two requests ever overlapped: peak concurrent workers over a whole chaotic run
    was one. Two hundred and one green seeds were therefore testing none of what this system is
    for, and a planted bug that dropped the per-chat cap was caught by none of sixty seeds.

    This is the test that would have caught that, so it asserts on overlap rather than on a score.
    """
    run = await run_seed(SOME_SEED, profile)

    assert run.failure is None, f"{run.failure}"

    assert run.peak_concurrent_workers > 1, (
        f"{profile} never ran two workers at once, so the run is serial"
    )
