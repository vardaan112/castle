"""The simulation's own seeded generator, because the house forbids importing ``random``.

``test_conventions.py`` bans ``random`` and ``secrets`` anywhere under ``src/``, for a good reason:
a module that reaches for the global generator is a module whose output depends on whatever else
ran first, and a simulation whose seed does not reproduce its run is worth nothing. So the seed has
to be carried explicitly, and that means owning the generator.

This is splitmix64: one 64-bit state, advanced by the golden-ratio constant and finalised by two
xor-shift multiplies. It is chosen because it is a dozen lines with no imports, it is a bijection on
64 bits so a seed can never land in a short cycle, and its output passes the statistical tests a
simulation needs. It is **not** a cryptographic generator and must never be used as one.

``below`` rejects rather than taking a remainder. A remainder biases the low values whenever the
bound does not divide 2^64, and a generator used to pick which of three profiles or which of eight
failure kinds a seed gets is exactly where that bias would show. For the small bounds a timeline
actually asks for, rejection is astronomically rare — which makes it a branch no ordinary test
reaches, so its test uses a bound just over half the word range, where it fires about half the
time.

``weighted_pick`` walks cumulative boundaries rather than returning from inside its loop, so there
is one exit and no unreachable fallthrough to excuse with a coverage pragma.
"""

__all__ = ["Rng"]

GOLDEN_GAMMA = 0x9E3779B97F4A7C15
"""The increment splitmix64 advances its state by, two to the sixty-fourth over the golden ratio."""

FIRST_MULTIPLIER = 0xBF58476D1CE4E5B9

SECOND_MULTIPLIER = 0x94D049BB133111EB

MASK_64 = 0xFFFFFFFFFFFFFFFF

FIRST_SHIFT = 30

SECOND_SHIFT = 27

FINAL_SHIFT = 31

TWO_TO_THE_64 = 1 << 64


class Rng:
    """A seeded generator whose whole state is one 64-bit word."""

    def __init__(self, seed: int) -> None:
        """Start from one seed, which fixes every value this generator will ever produce.

        Args:
            seed: The seed. Any integer; only its low 64 bits are kept.
        """
        self._state = seed & MASK_64

    def next_word(self) -> int:
        """Return the next 64-bit word and advance the state.

        Returns:
            A value in ``[0, 2**64)``.
        """
        self._state = (self._state + GOLDEN_GAMMA) & MASK_64

        word = self._state

        word = ((word ^ (word >> FIRST_SHIFT)) * FIRST_MULTIPLIER) & MASK_64

        word = ((word ^ (word >> SECOND_SHIFT)) * SECOND_MULTIPLIER) & MASK_64

        finalised = word ^ (word >> FINAL_SHIFT)

        return finalised

    def below(self, bound: int) -> int:
        """Return a value in ``[0, bound)``, with no bias toward the low end.

        Args:
            bound: One past the largest value wanted.

        Returns:
            A value in ``[0, bound)``.

        Raises:
            ValueError: If the bound is not positive.
        """
        if bound <= 0:
            bound_message = f"bound must be positive, got {bound}"

            raise ValueError(bound_message)

        largest_whole_multiple = TWO_TO_THE_64 - (TWO_TO_THE_64 % bound)

        drawn = self.next_word()

        while drawn >= largest_whole_multiple:
            drawn = self.next_word()

        reduced = drawn % bound

        return reduced

    def between(self, low: int, high: int) -> int:
        """Return a value in ``[low, high]``, both ends included.

        Args:
            low: The smallest value wanted.
            high: The largest value wanted.

        Returns:
            A value in ``[low, high]``.

        Raises:
            ValueError: If the range is empty.
        """
        if high < low:
            range_message = f"high must not be below low, got {low} and {high}"

            raise ValueError(range_message)

        span = high - low + 1

        offset = self.below(span)

        picked = low + offset

        return picked

    def fraction(self) -> float:
        """Return a value in ``[0.0, 1.0)``.

        Returns:
            The next word scaled into the unit interval.
        """
        drawn = self.next_word()

        scaled = drawn / TWO_TO_THE_64

        return scaled

    def chance(self, probability: float) -> bool:
        """Say whether one event with this probability happens.

        A probability of zero never happens and one always does, rather than almost: a noise rate
        of zero has to mean a clean run, and a simulation that mislabelled one message in a
        thousand "clean" runs would be a bug nobody could find.

        Args:
            probability: How often it should happen, from 0.0 to 1.0.

        Returns:
            True when it happens.

        Raises:
            ValueError: If the probability is outside the unit interval.
        """
        if probability < 0.0 or probability > 1.0:
            probability_message = f"probability must be in [0.0, 1.0], got {probability}"

            raise ValueError(probability_message)

        if probability == 0.0:
            return False

        if probability == 1.0:
            return True

        drawn = self.fraction()

        happened = drawn < probability

        return happened

    def pick[Item](self, items: list[Item]) -> Item:
        """Return one of these items.

        Args:
            items: What to choose from.

        Returns:
            One item.

        Raises:
            ValueError: If there is nothing to choose from.
        """
        if len(items) == 0:
            empty_message = "cannot pick from an empty list"

            raise ValueError(empty_message)

        index = self.below(len(items))

        chosen = items[index]

        return chosen

    def weighted_pick[Item](self, options: list[tuple[Item, int]]) -> Item:
        """Return one item, chosen in proportion to its weight.

        Args:
            options: Each item with its weight, which must be positive.

        Returns:
            One item.

        Raises:
            ValueError: If there are no options, or a weight is not positive.
        """
        if len(options) == 0:
            empty_message = "cannot pick from an empty list of options"

            raise ValueError(empty_message)

        total = 0

        for one_option in options:
            weight = one_option[1]

            if weight <= 0:
                weight_message = f"every weight must be positive, got {weight}"

                raise ValueError(weight_message)

            total = total + weight

        boundaries: list[int] = []

        running = 0

        for one_option in options:
            running = running + one_option[1]

            boundaries.append(running)

        target = self.below(total)

        index = 0

        while boundaries[index] <= target:
            index = index + 1

        chosen = options[index][0]

        return chosen
