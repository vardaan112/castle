"""The simulation's seeded generator: reproducibility, ranges, and the two branches nobody reaches.

The house bans importing ``random`` anywhere under ``src/``, so the simulation owns its generator
and these are the tests that make owning it safe. Two of them exist for branches an ordinary draw
never reaches: the rejection loop inside ``below``, and the boundary walk in ``weighted_pick``.
"""

import pytest

from chatagent.sim.rng import TWO_TO_THE_64, Rng

A_SEED = 7

ANOTHER_SEED = 8

DRAWS = 200


def drawn_stream(seed: int, count: int, bound: int) -> list[int]:
    """Return one generator's first values.

    Args:
        seed: The seed to start from.
        count: How many values to take.
        bound: The bound to draw below.

    Returns:
        The values, in order.
    """
    generator = Rng(seed)

    collected: list[int] = []

    index = 0

    while index < count:
        collected.append(generator.below(bound))

        index = index + 1

    return collected


def test_one_seed_gives_one_stream() -> None:
    """A simulation whose seed does not reproduce its run is worth nothing."""
    first = drawn_stream(A_SEED, DRAWS, 1000)

    second = drawn_stream(A_SEED, DRAWS, 1000)

    assert first == second


def test_two_seeds_give_different_streams() -> None:
    """A generator that ignored its seed would pass the test above and nothing else."""
    first = drawn_stream(A_SEED, DRAWS, 1_000_000)

    second = drawn_stream(ANOTHER_SEED, DRAWS, 1_000_000)

    assert first != second


def test_every_value_is_inside_the_bound() -> None:
    """The whole point of a bound."""
    values = drawn_stream(A_SEED, DRAWS, 17)

    for one_value in values:
        assert 0 <= one_value < 17


def test_a_bound_of_one_is_always_zero() -> None:
    """The degenerate bound still has to work: a timeline with one chat picks from one."""
    values = drawn_stream(A_SEED, 20, 1)

    assert set(values) == {0}


@pytest.mark.parametrize("bound", [0, -1])
def test_a_bound_that_is_not_positive_is_refused(bound: int) -> None:
    """There is no value in ``[0, 0)``, so a caller asking for one has a bug."""
    generator = Rng(A_SEED)

    with pytest.raises(ValueError, match="must be positive"):
        generator.below(bound)


def test_a_bound_just_over_half_the_word_range_exercises_the_rejection_loop() -> None:
    """The rejection branch, which no ordinary bound reaches.

    For the small bounds a timeline asks for, the largest whole multiple of the bound below 2^64 is
    within a few of 2^64, so a draw is essentially never rejected and the loop body is dead. At a
    bound of 2^63 + 1 the multiple is 2^63 + 1 itself, so about half of all draws are rejected and
    the loop really runs. Every value still has to land in range, which is what the loop is for.
    """
    bound = (1 << 63) + 1

    values = drawn_stream(A_SEED, DRAWS, bound)

    for one_value in values:
        assert 0 <= one_value < bound

    assert len(set(values)) > 1, "the large bound collapsed to one value"


def test_between_covers_both_ends() -> None:
    """Both ends are included, so a range of one value is legal and a draw can hit either end."""
    generator = Rng(A_SEED)

    seen: set[int] = set()

    index = 0

    while index < 400:
        seen.add(generator.between(3, 5))

        index = index + 1

    assert seen == {3, 4, 5}


def test_a_range_of_one_value_is_that_value() -> None:
    """A timeline that asks for two to six members can legitimately be given a span of one."""
    generator = Rng(A_SEED)

    assert generator.between(4, 4) == 4


def test_a_range_whose_high_is_below_its_low_is_refused() -> None:
    """An empty range is a caller mistake, not something to silently swap."""
    generator = Rng(A_SEED)

    with pytest.raises(ValueError, match="must not be below"):
        generator.between(5, 3)


def test_a_fraction_is_inside_the_unit_interval() -> None:
    """Scaling a word has to stay below one, or a probability of one would be reachable twice."""
    generator = Rng(A_SEED)

    index = 0

    while index < DRAWS:
        drawn = generator.fraction()

        assert 0.0 <= drawn < 1.0

        index = index + 1


def test_a_probability_of_zero_never_happens_and_one_always_does() -> None:
    """A noise rate of zero has to mean a clean run, exactly, or a run nobody can debug."""
    generator = Rng(A_SEED)

    index = 0

    while index < DRAWS:
        assert generator.chance(0.0) is False

        assert generator.chance(1.0) is True

        index = index + 1


def test_a_probability_in_between_happens_about_that_often() -> None:
    """A generator that answered the same way every time would pass the two tests above."""
    generator = Rng(A_SEED)

    happened = 0

    index = 0

    while index < 2000:
        if generator.chance(0.25):
            happened = happened + 1

        index = index + 1

    assert 350 < happened < 650, f"a quarter of 2000 came out as {happened}"


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_a_probability_outside_the_unit_interval_is_refused(probability: float) -> None:
    """Outside the interval there is no event to describe."""
    generator = Rng(A_SEED)

    with pytest.raises(ValueError, match="must be in"):
        generator.chance(probability)


def test_picking_reaches_every_item() -> None:
    """A pick that always returned the first item would pass a weaker test."""
    generator = Rng(A_SEED)

    seen: set[str] = set()

    index = 0

    while index < 200:
        seen.add(generator.pick(["a", "b", "c"]))

        index = index + 1

    assert seen == {"a", "b", "c"}


def test_picking_from_nothing_is_refused() -> None:
    """There is no item to return, so returning None would push the failure somewhere else."""
    generator = Rng(A_SEED)

    with pytest.raises(ValueError, match="empty list"):
        generator.pick([])


def test_a_weighted_pick_follows_its_weights() -> None:
    """Weights are how a profile makes chatter common and a cancel rare."""
    generator = Rng(A_SEED)

    counted: dict[str, int] = {"a": 0, "b": 0, "c": 0}

    index = 0

    while index < 6000:
        chosen = generator.weighted_pick([("a", 1), ("b", 2), ("c", 3)])

        counted[chosen] = counted[chosen] + 1

        index = index + 1

    assert counted["a"] < counted["b"] < counted["c"]

    assert 800 < counted["a"] < 1200

    assert 2700 < counted["c"] < 3300


def test_a_weighted_pick_of_one_option_is_that_option() -> None:
    """The first boundary already covers every target, so the walk takes no step."""
    generator = Rng(A_SEED)

    assert generator.weighted_pick([("only", 5)]) == "only"


def test_a_weighted_pick_from_nothing_is_refused() -> None:
    """Same reason as picking from nothing."""
    generator = Rng(A_SEED)

    with pytest.raises(ValueError, match="empty list of options"):
        generator.weighted_pick([])


@pytest.mark.parametrize("weight", [0, -3])
def test_a_weight_that_is_not_positive_is_refused(weight: int) -> None:
    """A zero weight is an option that can never be chosen, which is a caller mistake."""
    generator = Rng(A_SEED)

    with pytest.raises(ValueError, match="every weight must be positive"):
        generator.weighted_pick([("a", 1), ("b", weight)])


def test_the_word_range_constant_is_the_one_the_scaling_assumes() -> None:
    """``fraction`` divides by this, so a wrong value would quietly skew every probability."""
    assert TWO_TO_THE_64 == 2**64
