"""What is true only of the uuid id generator.

The shared contract runs against this generator through the subclass below, and the clock it is
given never moves, so every draw is made at one stopped instant. The fixture is function-scoped, so
each case gets a fresh generator and ten thousand draws of its own. That is on purpose: the
per-millisecond counter is the only reason ids minted at one instant can still sort into creation
order. It holds 4,096 values, so ten thousand draws fill it and borrow the next two milliseconds,
which is the overflow path the generator documents.

The clock here is a local double rather than the adapter ``FakeClock``. The requirement for this
part is that the id generator takes its milliseconds from the clock it was handed, and a
synchronous double that needs no event loop tests exactly that, while the backwards-clock cases
need a setter that a virtual-time clock has no reason to expose.

Most of what follows asserts no encoding at all, because the requirement names two things: that
the ids are uuid version 7 style and that they sort into creation order. Those two together are
what those tests check as text -- one width for every id of a kind, and later ids sorting after
earlier ones across eras, across single milliseconds, and within one millisecond.

The last two tests do read the layout, because "uuid version 7" is itself a layout. RFC 9562
section 5.7 fixes the 48 bit millisecond field, the version nibble and the variant bits, and
``ids_real.py`` documents where it puts the per-millisecond counter. Ordering and uniqueness
cannot see any of that: a generator whose ids were ordered, unique, lowercase and not uuids at all
passed every other test in this file.
"""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import pytest

from chatagent.adapters.ids_real import UuidGen
from chatagent.ports.clock import TimerHandle
from chatagent.ports.ids import IdGen
from tests.contracts.idgen_contract import (
    EVENT_ID_PREFIX,
    ID_KIND_TABLE,
    IdGenContract,
    count_duplicates,
    describe_first_descending_pair,
    draw_event_id,
    draw_many,
    strictly_ascends,
)

CONTRACT_MOMENT = datetime(2026, 3, 1, 12, 0, 0, 500000, tzinfo=UTC)

IDS_IN_ONE_MILLISECOND = 10000

SAME_LENGTH_DRAW_COUNT = 500

ENTROPY_DRAW_COUNT = 20

INTERLEAVED_ROUND_COUNT = 50

ID_LENGTH_LIMIT = 128

BACKWARD_STEP_DRAW_COUNT = 100

WELL_FORMED_DRAW_COUNT = 20

HEX_DIGIT_COUNT = 32

LOWERCASE_HEX_DIGITS = "0123456789abcdef"

UUID_VERSION_SEVEN = 7

TIMESTAMP_FIELD_END = 12

COUNTER_FIELD_START = 13

COUNTER_FIELD_END = 16

UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

ONE_MILLISECOND = timedelta(milliseconds=1)

DRAWS_PER_MILLISECOND = 3

MILLISECOND_STEP = 5

DRAWS_AFTER_THE_STEP = 2

EARLIER_MOMENT = datetime(2001, 1, 1, 0, 0, 0, tzinfo=UTC)

LATER_MOMENT = datetime(2099, 1, 1, 0, 0, 0, tzinfo=UTC)

BACKWARD_MOMENTS = [
    CONTRACT_MOMENT,
    CONTRACT_MOMENT - timedelta(seconds=1),
    CONTRACT_MOMENT - timedelta(hours=1),
    CONTRACT_MOMENT,
]

FORWARD_MOMENTS = [
    datetime(1970, 1, 1, 0, 0, 0, 0, tzinfo=UTC),
    datetime(1970, 1, 1, 0, 0, 0, 1000, tzinfo=UTC),
    datetime(1999, 12, 31, 23, 59, 59, 999000, tzinfo=UTC),
    datetime(2000, 1, 1, 0, 0, 0, 0, tzinfo=UTC),
    datetime(2026, 3, 1, 12, 0, 0, 0, tzinfo=UTC),
    datetime(2026, 3, 1, 12, 0, 0, 1000, tzinfo=UTC),
    datetime(2026, 3, 1, 12, 0, 0, 2000, tzinfo=UTC),
    datetime(2100, 1, 1, 0, 0, 0, 0, tzinfo=UTC),
    datetime(2300, 1, 1, 0, 0, 0, 0, tzinfo=UTC),
]


class StoppedClock:
    """A clock that reads one instant until a test sets it to another one."""

    def __init__(self, start: datetime) -> None:
        """Start the clock at one instant, which it keeps until a test moves it."""
        self._moment = start

    def set_to(self, moment: datetime) -> None:
        """Move the clock to an instant a test chose."""
        self._moment = moment

    def now(self) -> datetime:
        """Return the instant this clock is stopped at."""
        current_moment = self._moment

        return current_moment

    async def sleep(self, seconds: float) -> None:
        """Refuse to sleep, since nothing in these tests waits on a clock."""
        unsupported_message = f"StoppedClock cannot sleep for {seconds} seconds"

        raise NotImplementedError(unsupported_message)

    def call_at(self, when: datetime, callback: Callable[[], None]) -> TimerHandle:
        """Refuse to schedule, since nothing in these tests waits on a clock."""
        unsupported_message = f"StoppedClock cannot schedule {callback!r} at {when}"

        raise NotImplementedError(unsupported_message)

    async def wait_for[T](self, awaitable: Awaitable[T], seconds: float) -> T:
        """Refuse to time anything, since nothing in these tests waits on a clock."""
        unsupported_message = f"StoppedClock cannot wait {seconds} seconds for {awaitable!r}"

        raise NotImplementedError(unsupported_message)


class TestUuidGenContract(IdGenContract):
    """The shared contract, run against the uuid generator on a clock that never moves."""

    @pytest.fixture
    def id_gen(self) -> IdGen:
        """Return the uuid generator as the subject of the shared contract."""
        stopped_clock = StoppedClock(CONTRACT_MOMENT)

        generator: IdGen = UuidGen(stopped_clock)

        return generator


def draw_across_moments(
    stopped_clock: StoppedClock, generator: IdGen, moments: list[datetime], how_many: int
) -> list[str]:
    """Return the event ids one generator produces as its clock is set to each moment in turn."""
    produced_ids: list[str] = []

    for one_moment in moments:
        stopped_clock.set_to(one_moment)

        moment_ids = draw_many(generator, draw_event_id, how_many)

        produced_ids.extend(moment_ids)

    return produced_ids


def test_many_ids_made_in_one_millisecond_are_unique_and_sort_into_creation_order() -> None:
    """Ids drawn without the clock moving are all different and in order, overflow included."""
    stopped_clock = StoppedClock(CONTRACT_MOMENT)

    generator = UuidGen(stopped_clock)

    moment_before = stopped_clock.now()

    produced_ids = draw_many(generator, draw_event_id, IDS_IN_ONE_MILLISECOND)

    moment_after = stopped_clock.now()

    clock_message = f"the clock moved from {moment_before} to {moment_after} during the draws"

    assert moment_after == moment_before, clock_message

    unique_ids = set(produced_ids)

    unique_count = len(unique_ids)

    unique_message = (
        f"{IDS_IN_ONE_MILLISECOND} ids made in one millisecond gave {unique_count} different "
        "strings"
    )

    assert unique_count == IDS_IN_ONE_MILLISECOND, unique_message

    sorted_ids = sorted(produced_ids)

    first_descending_pair = describe_first_descending_pair(produced_ids)

    order_message = (
        f"{IDS_IN_ONE_MILLISECOND} ids made in one millisecond do not sort into creation "
        f"order: {first_descending_pair}"
    )

    assert sorted_ids == produced_ids, order_message

    ascends = strictly_ascends(produced_ids)

    ascent_message = (
        f"{IDS_IN_ONE_MILLISECOND} ids made in one millisecond do not strictly ascend across "
        f"the whole run: {first_descending_pair}"
    )

    assert ascends, ascent_message


def test_ids_sort_forward_as_the_clock_moves_forward() -> None:
    """One id per instant, from the epoch to the year 2300, sorts into the order of the instants."""
    stopped_clock = StoppedClock(FORWARD_MOMENTS[0])

    generator = UuidGen(stopped_clock)

    produced_ids: list[str] = []

    for one_moment in FORWARD_MOMENTS:
        stopped_clock.set_to(one_moment)

        one_id = generator.new_event_id()

        produced_ids.append(one_id)

    sorted_ids = sorted(produced_ids)

    first_descending_pair = describe_first_descending_pair(produced_ids)

    failure_message = (
        f"ids made as the clock moved forward do not sort into that order: {first_descending_pair}"
    )

    assert sorted_ids == produced_ids, failure_message


def test_an_id_made_on_an_earlier_clock_sorts_before_one_made_later_on_a_later_clock() -> None:
    """The milliseconds come from the clock, so a later draw on an earlier clock still sorts first.

    Every pair here is drawn later-clock first and earlier-clock second, so creation order and
    clock order disagree. A generator reading the wall clock instead of the clock it was handed
    would put the two ids of a pair in the same millisecond, where only the counter and the random
    bits separate them, and fifty pairs would not all land the right way round.
    """
    earlier_clock = StoppedClock(EARLIER_MOMENT)

    later_clock = StoppedClock(LATER_MOMENT)

    earlier_generator = UuidGen(earlier_clock)

    later_generator = UuidGen(later_clock)

    earlier_ids: list[str] = []

    later_ids: list[str] = []

    for _round_index in range(INTERLEAVED_ROUND_COUNT):
        later_id = later_generator.new_event_id()

        later_ids.append(later_id)

        earlier_id = earlier_generator.new_event_id()

        earlier_ids.append(earlier_id)

    sorted_earlier = sorted(earlier_ids)

    sorted_later = sorted(later_ids)

    largest_earlier = sorted_earlier[-1]

    smallest_later = sorted_later[0]

    failure_message = (
        f"an id made on the {EARLIER_MOMENT.year} clock ({largest_earlier!r}) does not sort "
        f"before every id made on the {LATER_MOMENT.year} clock ({smallest_later!r})"
    )

    assert largest_earlier < smallest_later, failure_message


def test_two_generators_stopped_at_the_same_instant_produce_different_ids() -> None:
    """Two generators on the same instant share no id, because each id carries random bits."""
    first_clock = StoppedClock(CONTRACT_MOMENT)

    second_clock = StoppedClock(CONTRACT_MOMENT)

    first_generator = UuidGen(first_clock)

    second_generator = UuidGen(second_clock)

    first_ids: list[str] = []

    second_ids: list[str] = []

    for _kind_name, _prefix, drawer, _constructor in ID_KIND_TABLE:
        first_kind_ids = draw_many(first_generator, drawer, ENTROPY_DRAW_COUNT)

        first_ids.extend(first_kind_ids)

        second_kind_ids = draw_many(second_generator, drawer, ENTROPY_DRAW_COUNT)

        second_ids.extend(second_kind_ids)

    first_set = set(first_ids)

    second_set = set(second_ids)

    shared_ids = first_set & second_set

    shared_count = len(shared_ids)

    sorted_shared = sorted(shared_ids)

    failure_message = (
        f"two generators stopped at {CONTRACT_MOMENT} shared {shared_count} ids, the first few "
        f"being {sorted_shared[:3]}"
    )

    assert shared_count == 0, failure_message


@pytest.mark.parametrize(("kind_name", "prefix", "drawer", "constructor"), ID_KIND_TABLE)
def test_every_id_of_one_kind_has_the_same_length(
    kind_name: str,
    prefix: str,
    drawer: Callable[[IdGen], str],
    constructor: Callable[[str], str],
) -> None:
    """One kind's ids are all one width, which is what makes sorting them as text mean anything."""
    stopped_clock = StoppedClock(CONTRACT_MOMENT)

    generator = UuidGen(stopped_clock)

    produced_ids = draw_many(generator, drawer, SAME_LENGTH_DRAW_COUNT)

    first_id = produced_ids[0]

    expected_length = len(first_id)

    for one_id in produced_ids:
        one_length = len(one_id)

        width_message = (
            f"{kind_name} id {one_id!r} is {one_length} characters while {first_id!r} is "
            f"{expected_length}"
        )

        assert one_length == expected_length, width_message

    limit_message = (
        f"{kind_name} ids are {expected_length} characters, over the {ID_LENGTH_LIMIT} "
        "character limit"
    )

    assert expected_length <= ID_LENGTH_LIMIT, limit_message


def test_ids_stay_unique_when_the_clock_steps_backwards() -> None:
    """Ids never repeat across a clock that jumps back, even back onto an instant already used.

    A clock does step backwards in the real world, across a correction to the machine's time, and
    the port makes the clock injectable so a test can do it here. A generator built from the clock
    and a counter the clock resets would mint the same ids a second time after a step back onto an
    instant it has already used, so uniqueness is the claim this test makes: it holds whichever way
    the ordering question below is answered.
    """
    stopped_clock = StoppedClock(CONTRACT_MOMENT)

    generator = UuidGen(stopped_clock)

    produced_ids = draw_across_moments(
        stopped_clock, generator, BACKWARD_MOMENTS, BACKWARD_STEP_DRAW_COUNT
    )

    expected_count = len(BACKWARD_MOMENTS) * BACKWARD_STEP_DRAW_COUNT

    drawn_count = len(produced_ids)

    count_message = f"the clock walk drew {drawn_count} ids, not {expected_count}"

    assert drawn_count == expected_count, count_message

    unique_ids = set(produced_ids)

    unique_count = len(unique_ids)

    duplicate_count = count_duplicates(produced_ids)

    failure_message = (
        f"stepping the clock backwards repeated an id: {expected_count} draws gave "
        f"{unique_count} different strings, with {duplicate_count} repeats"
    )

    assert unique_count == expected_count, failure_message


def test_ids_still_sort_into_creation_order_when_the_clock_steps_backwards() -> None:
    """Ids made after the clock jumps back still sort after the ids made before it.

    This is the stricter of two readings of the requirement and the one place in this suite where
    the two readings give different answers. The requirement says ids sort into creation order and
    says the milliseconds come from the clock, and a clock that steps backwards makes those two
    sentences disagree. Read strictly, creation order wins unconditionally, which means the
    generator has to hold its own millisecond field forward and lean on the counter until the clock
    catches up. Read the other way, the order is the clock's order and a step back reorders the
    ids. Nothing in the requirement chooses, so this test states the strict reading out loud rather
    than leaving the behaviour untested.
    """
    stopped_clock = StoppedClock(CONTRACT_MOMENT)

    generator = UuidGen(stopped_clock)

    produced_ids = draw_across_moments(
        stopped_clock, generator, BACKWARD_MOMENTS, BACKWARD_STEP_DRAW_COUNT
    )

    ascends = strictly_ascends(produced_ids)

    first_descending_pair = describe_first_descending_pair(produced_ids)

    failure_message = (
        "ids made across a clock that stepped backwards do not sort into creation order: "
        f"{first_descending_pair}"
    )

    assert ascends, failure_message


@pytest.mark.parametrize(("kind_name", "prefix", "drawer", "constructor"), ID_KIND_TABLE)
def test_every_id_is_a_well_formed_lowercase_uuid_version_seven(
    kind_name: str,
    prefix: str,
    drawer: Callable[[IdGen], str],
    constructor: Callable[[str], str],
) -> None:
    """What follows the prefix is a real RFC 9562 version 7 uuid, written in lowercase.

    If this fails the generator is minting text that is ordered and unique but is not uuid version
    7: the version nibble, the variant bits, the width of a field or the case of the alphabet has
    moved. None of those four show up in an ordering or a uniqueness test, because an id that is
    wrong in any of them still sorts and still never repeats, so this is the only test in the suite
    that would notice.

    Twenty draws is the point of the count. The counter field reaches a hex letter only at the
    eleventh id of a millisecond, so a smaller sample would leave the lowercase claim resting on
    the random tail alone.
    """
    stopped_clock = StoppedClock(CONTRACT_MOMENT)

    generator = UuidGen(stopped_clock)

    produced_ids = draw_many(generator, drawer, WELL_FORMED_DRAW_COUNT)

    prefix_length = len(prefix)

    for one_id in produced_ids:
        body_text = one_id[prefix_length:]

        body_length = len(body_text)

        width_message = (
            f"{kind_name} id {one_id!r} carries {body_length} characters after its prefix, "
            f"not the {HEX_DIGIT_COUNT} hex digits of a uuid"
        )

        assert body_length == HEX_DIGIT_COUNT, width_message

        for one_character in body_text:
            is_lowercase_hex = one_character in LOWERCASE_HEX_DIGITS

            character_message = (
                f"{kind_name} id {one_id!r} carries {one_character!r} where a lowercase hex "
                "digit belongs"
            )

            assert is_lowercase_hex, character_message

        parsed_uuid = uuid.UUID(hex=body_text)

        parsed_variant = parsed_uuid.variant

        variant_message = (
            f"{kind_name} id {one_id!r} carries the {parsed_variant} variant, not the "
            f"{uuid.RFC_4122} variant a uuid version 7 has"
        )

        assert parsed_variant == uuid.RFC_4122, variant_message

        parsed_version = parsed_uuid.version

        version_message = (
            f"{kind_name} id {one_id!r} parses as uuid version {parsed_version}, not version "
            f"{UUID_VERSION_SEVEN}"
        )

        assert parsed_version == UUID_VERSION_SEVEN, version_message


def test_the_counter_restarts_at_zero_on_each_new_millisecond() -> None:
    """The timestamp field is the clock's millisecond and the counter field restarts beside it.

    If this fails the generator has stopped laying its ids out the way ``ids_real.py`` says it
    does: either the first twelve hex digits are no longer the clock's own millisecond, or the
    per-millisecond counter keeps climbing into a millisecond it should have restarted in. Both
    leave every id ordered and unique, so the rest of the suite stays green while the counter
    space the generator has left in a millisecond quietly shrinks and its ids start reading ahead
    of the clock.
    """
    stopped_clock = StoppedClock(CONTRACT_MOMENT)

    generator = UuidGen(stopped_clock)

    first_ids = draw_many(generator, draw_event_id, DRAWS_PER_MILLISECOND)

    event_prefix_length = len(EVENT_ID_PREFIX)

    elapsed_since_epoch = CONTRACT_MOMENT - UNIX_EPOCH

    expected_millis = elapsed_since_epoch // ONE_MILLISECOND

    expected_counter = 0

    for one_id in first_ids:
        body_text = one_id[event_prefix_length:]

        timestamp_text = body_text[:TIMESTAMP_FIELD_END]

        timestamp_value = int(timestamp_text, 16)

        timestamp_message = (
            f"the timestamp field of {one_id!r} reads {timestamp_value}, not the clock's "
            f"{expected_millis}"
        )

        assert timestamp_value == expected_millis, timestamp_message

        counter_text = body_text[COUNTER_FIELD_START:COUNTER_FIELD_END]

        counter_value = int(counter_text, 16)

        counter_message = (
            f"the counter field of {one_id!r} reads {counter_value}, not {expected_counter}"
        )

        assert counter_value == expected_counter, counter_message

        expected_counter = expected_counter + 1

    step_duration = MILLISECOND_STEP * ONE_MILLISECOND

    stepped_moment = CONTRACT_MOMENT + step_duration

    stopped_clock.set_to(stepped_moment)

    stepped_ids = draw_many(generator, draw_event_id, DRAWS_AFTER_THE_STEP)

    stepped_millis = expected_millis + MILLISECOND_STEP

    expected_counter = 0

    for one_id in stepped_ids:
        body_text = one_id[event_prefix_length:]

        timestamp_text = body_text[:TIMESTAMP_FIELD_END]

        timestamp_value = int(timestamp_text, 16)

        timestamp_message = (
            f"after the clock moved on {MILLISECOND_STEP} milliseconds the timestamp field of "
            f"{one_id!r} reads {timestamp_value}, not {stepped_millis}"
        )

        assert timestamp_value == stepped_millis, timestamp_message

        counter_text = body_text[COUNTER_FIELD_START:COUNTER_FIELD_END]

        counter_value = int(counter_text, 16)

        counter_message = (
            f"the counter field of {one_id!r} reads {counter_value}, not {expected_counter}: the "
            "counter did not restart when the clock reached a new millisecond"
        )

        assert counter_value == expected_counter, counter_message

        expected_counter = expected_counter + 1
