"""What is true only of the seeded fake id generator.

Everything in ``IdGenContract`` is true of this generator too, and the subclass below is what runs
it. The tests that follow are the ones that would make no sense against the uuid generator: the
exact text of the id, the per-kind counter, and what happens to two generators seeded differently.

One thing is deliberately **not** pinned here: the behaviour of a seed too wide for the id length
limit, for the reason written on that test.

The first counter value is a near miss. The requirement gives the format
``f"{prefix}{seed:04d}_{n:08d}"`` without saying whether ``n`` starts at zero or one, so every
test here that walks a sequence reads the counter rather than expecting a particular first id. The
one test that does name ``evt_0007_00000000`` pins the worked example ``ids_fake.py`` documents
three times over, not a requirement: that exact text is what a recorded transcript is compared
against character by character, and nothing else in the suite would notice it changing.
"""

import re
from collections.abc import Callable

import pytest

from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.ports.ids import IdGen
from tests.contracts.idgen_contract import (
    ID_KIND_TABLE,
    ID_LENGTH_LIMIT,
    IdGenContract,
    draw_event_id,
    draw_many,
    draw_model_call_id,
    draw_request_id,
    draw_worker_id,
)

CONTRACT_SEED = 7

EXTRA_EVENT_DRAWS = 3

FOUR_DIGIT_SEED = 7

FOUR_DIGIT_SEED_TEXT = "0007"

WIDE_SEED = 123456

WIDE_SEED_TEXT = "123456"

COUNTER_DIGIT_COUNT = 8

CONSECUTIVE_DRAW_COUNT = 5

CROSS_SEED_DRAW_COUNT = 50

SEED_PAIRS_AGREEING_BELOW_THE_FIFTH_DIGIT = [
    (0, 10000),
    (7, 10007),
    (10000, 100000),
]

DETERMINISM_SCRIPT: list[Callable[[IdGen], str]] = [
    draw_event_id,
    draw_request_id,
    draw_event_id,
    draw_worker_id,
    draw_model_call_id,
    draw_request_id,
    draw_event_id,
    draw_model_call_id,
    draw_worker_id,
    draw_worker_id,
]

DETERMINISM_SCRIPT_REPEATS = 4

DOCUMENTED_FIRST_IDS = [
    "evt_0007_00000000",
    "req_0007_00000000",
    "wrk_0007_00000000",
    "mc_0007_00000000",
]


def counter_text_of(produced_id: str) -> str:
    """Return the counter field of a seeded id, which is the text after the last underscore."""
    pieces = produced_id.rsplit("_", 1)

    piece_count = len(pieces)

    missing_counter_message = f"{produced_id!r} has no counter field after an underscore"

    assert piece_count == 2, missing_counter_message

    counter_text = pieces[1]

    return counter_text


def run_script(generator: IdGen, repeats: int) -> list[str]:
    """Return the ids one generator produces when the fixed draw script runs ``repeats`` times."""
    produced_ids: list[str] = []

    for _repeat_index in range(repeats):
        for one_drawer in DETERMINISM_SCRIPT:
            one_id = one_drawer(generator)

            produced_ids.append(one_id)

    return produced_ids


def draw_every_kind(generator: IdGen, how_many: int) -> list[str]:
    """Return ``how_many`` ids of every kind from one generator, as whole strings."""
    produced_ids: list[str] = []

    for _kind_name, _prefix, drawer, _constructor in ID_KIND_TABLE:
        kind_ids = draw_many(generator, drawer, how_many)

        produced_ids.extend(kind_ids)

    return produced_ids


class TestSeededIdGenContract(IdGenContract):
    """The shared contract, run against the seeded fake."""

    @pytest.fixture
    def id_gen(self) -> IdGen:
        """Return the seeded fake as the subject of the shared contract."""
        generator: IdGen = SeededIdGen(CONTRACT_SEED)

        return generator


@pytest.mark.parametrize(("kind_name", "prefix", "drawer", "constructor"), ID_KIND_TABLE)
def test_the_seed_field_is_padded_to_four_digits(
    kind_name: str,
    prefix: str,
    drawer: Callable[[IdGen], str],
    constructor: Callable[[str], str],
) -> None:
    """A one-digit seed is written as four digits, so every id of one seed has one width."""
    generator = SeededIdGen(FOUR_DIGIT_SEED)

    produced_id = drawer(generator)

    expected_pattern = prefix + FOUR_DIGIT_SEED_TEXT + r"_\d{8}"

    matched = re.fullmatch(expected_pattern, produced_id)

    failure_message = f"{kind_name} id {produced_id!r} does not match {expected_pattern!r}"

    assert matched is not None, failure_message


def test_a_seed_wider_than_four_digits_is_not_truncated() -> None:
    """A five or six digit seed keeps all of its digits, so two such seeds stay apart."""
    generator = SeededIdGen(WIDE_SEED)

    produced_id = generator.new_event_id()

    expected_pattern = r"evt_" + WIDE_SEED_TEXT + r"_\d{8}"

    matched = re.fullmatch(expected_pattern, produced_id)

    failure_message = f"event id {produced_id!r} does not match {expected_pattern!r}"

    assert matched is not None, failure_message


def test_the_counter_field_is_eight_digits_wide_and_steps_by_one() -> None:
    """Consecutive ids of one kind differ by one in a fixed eight digit counter field."""
    generator = SeededIdGen(CONTRACT_SEED)

    produced_ids = draw_many(generator, draw_event_id, CONSECUTIVE_DRAW_COUNT)

    counter_values: list[int] = []

    for one_id in produced_ids:
        counter_text = counter_text_of(one_id)

        counter_width = len(counter_text)

        width_message = f"counter {counter_text!r} of {one_id!r} is not {COUNTER_DIGIT_COUNT} wide"

        assert counter_width == COUNTER_DIGIT_COUNT, width_message

        counter_value = int(counter_text)

        counter_values.append(counter_value)

    position = 0

    last_position = len(counter_values) - 1

    while position < last_position:
        current_value = counter_values[position]

        following_value = counter_values[position + 1]

        step = following_value - current_value

        step_message = (
            f"counter went from {current_value} to {following_value} between ids "
            f"{produced_ids[position]!r} and {produced_ids[position + 1]!r}"
        )

        assert step == 1, step_message

        position = position + 1


def test_the_counter_is_kept_per_kind_so_two_kinds_share_a_number() -> None:
    """Each kind counts on its own, so the first id of two kinds carries the same number."""
    generator = SeededIdGen(CONTRACT_SEED)

    first_event_id = generator.new_event_id()

    first_request_id = generator.new_request_id()

    first_event_counter = counter_text_of(first_event_id)

    first_request_counter = counter_text_of(first_request_id)

    shared_message = (
        f"the first event id {first_event_id!r} and the first request id {first_request_id!r} "
        "do not carry the same counter, so the counter is shared across kinds"
    )

    assert first_event_counter == first_request_counter, shared_message

    draw_many(generator, draw_event_id, EXTRA_EVENT_DRAWS)

    first_worker_id = generator.new_worker_id()

    first_worker_counter = counter_text_of(first_worker_id)

    untouched_message = (
        f"drawing four event ids moved the worker counter: the first worker id is "
        f"{first_worker_id!r}, not the counter {first_event_counter!r} that its own kind is on"
    )

    assert first_worker_counter == first_event_counter, untouched_message


@pytest.mark.parametrize(("first_seed", "second_seed"), SEED_PAIRS_AGREEING_BELOW_THE_FIFTH_DIGIT)
def test_two_seeds_that_agree_below_the_fifth_digit_never_collide(
    first_seed: int, second_seed: int
) -> None:
    """Seeds that differ only above the four digit field still produce disjoint id sets."""
    first_generator = SeededIdGen(first_seed)

    second_generator = SeededIdGen(second_seed)

    first_ids = draw_every_kind(first_generator, CROSS_SEED_DRAW_COUNT)

    second_ids = draw_every_kind(second_generator, CROSS_SEED_DRAW_COUNT)

    first_set = set(first_ids)

    second_set = set(second_ids)

    shared_ids = first_set & second_set

    shared_count = len(shared_ids)

    sorted_shared = sorted(shared_ids)

    failure_message = (
        f"seeds {first_seed} and {second_seed} shared {shared_count} ids, the first few being "
        f"{sorted_shared[:3]}"
    )

    assert shared_count == 0, failure_message


def test_the_same_seed_gives_the_same_sequence() -> None:
    """Two generators on one seed, driven by one script, produce the same ids in the same order."""
    first_generator = SeededIdGen(CONTRACT_SEED)

    second_generator = SeededIdGen(CONTRACT_SEED)

    first_ids = run_script(first_generator, DETERMINISM_SCRIPT_REPEATS)

    second_ids = run_script(second_generator, DETERMINISM_SCRIPT_REPEATS)

    drawn_count = len(first_ids)

    expected_count = len(DETERMINISM_SCRIPT) * DETERMINISM_SCRIPT_REPEATS

    count_message = f"the script drew {drawn_count} ids, not {expected_count}"

    assert drawn_count == expected_count, count_message

    failure_message = "the same seed did not repeat its sequence"

    assert first_ids == second_ids, failure_message


def test_a_seed_too_wide_for_the_id_length_limit_is_never_handed_out_silently() -> None:
    """A seed with more digits than the id limit allows is refused, not quietly over length.

    The requirement fixes the format but leaves the seed an unbounded ``int``, so a wide enough
    seed makes an id longer than the hundred and twenty eight characters a ``make_*`` constructor
    allows. Refusing the seed and refusing the id are both honest answers, so this test only
    insists that no over long id is handed back as if it were valid.
    """
    far_too_wide_seed = int("9" * 130)

    try:
        generator = SeededIdGen(far_too_wide_seed)

        produced_id = generator.new_event_id()
    except (ValueError, OverflowError):
        return

    produced_length = len(produced_id)

    failure_message = (
        f"a {produced_length} character event id was handed out for a seed of 130 digits, "
        f"over the {ID_LENGTH_LIMIT} character limit"
    )

    assert produced_length <= ID_LENGTH_LIMIT, failure_message


def test_every_kind_counts_only_its_own_ids() -> None:
    """Drawing an id of one kind moves that kind's counter and no other kind's.

    If this fails two kinds are sharing a counter. Their ids still differ, because their prefixes
    differ, so uniqueness, ordering and determinism all stay green -- but the number inside a
    worker id then depends on how many model-call ids were drawn before it, and the whole point of
    the seeded fake is that it does not.
    """
    generator = SeededIdGen(CONTRACT_SEED)

    produced_ids = run_script(generator, DETERMINISM_SCRIPT_REPEATS)

    first_counters: list[int] = []

    for kind_name, prefix, _drawer, _constructor in ID_KIND_TABLE:
        kind_counters: list[int] = []

        for one_id in produced_ids:
            belongs_to_this_kind = one_id.startswith(prefix)

            if not belongs_to_this_kind:
                continue

            counter_text = counter_text_of(one_id)

            counter_value = int(counter_text)

            kind_counters.append(counter_value)

        drawn_count = len(kind_counters)

        emptiness_message = f"the script drew no {kind_name} ids, so this proves nothing"

        assert drawn_count > 0, emptiness_message

        position = 0

        last_position = drawn_count - 1

        while position < last_position:
            current_value = kind_counters[position]

            following_value = kind_counters[position + 1]

            step = following_value - current_value

            step_message = (
                f"consecutive {kind_name} ids carry {current_value} then {following_value}, so "
                f"the {kind_name} counter moved for an id of another kind"
            )

            assert step == 1, step_message

            position = position + 1

        first_counter = kind_counters[0]

        first_counters.append(first_counter)

    shared_start = first_counters[0]

    for one_first_counter in first_counters:
        shared_message = (
            f"the four kinds do not all start counting at the same number: {first_counters}"
        )

        assert one_first_counter == shared_start, shared_message


def test_the_first_id_of_each_kind_is_the_text_the_module_docstring_names() -> None:
    """Seed 7's first id of each kind is exactly the worked example ``ids_fake.py`` documents.

    If this fails the counter no longer starts at zero, or the seed and counter fields have swapped
    or changed width, and ``ids_fake.py``'s ``evt_0007_00000000`` has become false. The
    requirement does not choose the first number, so what this pins is the documented text: a
    recorded transcript is compared to the fake's ids character by character, and the fake exists
    so that the comparison still holds next year.
    """
    generator = SeededIdGen(CONTRACT_SEED)

    produced_ids: list[str] = []

    for _kind_name, _prefix, drawer, _constructor in ID_KIND_TABLE:
        one_id = drawer(generator)

        produced_ids.append(one_id)

    failure_message = (
        f"the first id of each kind for seed {CONTRACT_SEED} is {produced_ids}, not the "
        f"documented {DOCUMENTED_FIRST_IDS}"
    )

    assert produced_ids == DOCUMENTED_FIRST_IDS, failure_message
