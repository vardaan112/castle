"""The behaviour every ``IdGen`` has to have, run once per implementation.

The suite is a plain class rather than a module of test functions, so each implementation's own
test file subclasses it and supplies the one fixture it is parametrized by, ``id_gen``. Both the
seeded fake and the uuid generator therefore run exactly these tests against exactly these
expectations, and a difference between them shows up as a failure here rather than as two test
files that quietly check different things.

Three claims are the reason the suite exists:

* **Valid.** Every id goes back through the ``make_*`` constructor for its kind, which is where the
  length limit and the non-blank rule live. The limit is also asserted here against a literal 128
  rather than against ``MAX_ID_LENGTH``: a test written against the constant moves when the
  constant moves and pins nothing.
* **Unique.** Ten thousand ids of one kind are ten thousand different strings. The count is per
  kind, because a per-kind counter legitimately gives ``evt_0001_00000001`` and
  ``req_0001_00000001`` the same number, and those are different ids because the prefixes differ.
  Collisions across kinds are checked separately, on the whole string.
* **Ordered.** ``sorted(produced_ids) == produced_ids`` on the id strings exactly as produced. That
  is a claim about text, not about parsed uuids: an encoding that is monotonic as an integer but
  not as a string fails here, which is the whole point of asserting it this way.

Nothing in the suite advances a clock, so a uuid generator handed a clock that stands still draws
every one of its ten thousand ids at one stopped instant. The per-millisecond counter is what
carries their order, and it holds 4,096 values, so ten thousand draws fill it and borrow the two
following milliseconds: the RFC 9562 overflow path, and the case these tests actually exercise.

The four prefixes and the length limit are written out here rather than imported from
``ports.ids``. A test that imported them would pass whatever the port said, including a port that
changed them, and these four strings are the part's wire format: an id already written into an
event store has to stay readable. Importing is right for code and wrong for the test that pins it.
"""

from collections.abc import Callable

import pytest

from chatagent.domain.ids import (
    make_event_id,
    make_model_call_id,
    make_request_id,
    make_worker_id,
)
from chatagent.ports.ids import IdGen

EVENT_ID_PREFIX = "evt_"

REQUEST_ID_PREFIX = "req_"

WORKER_ID_PREFIX = "wrk_"

MODEL_CALL_ID_PREFIX = "mc_"

IDS_PER_KIND = 10000

CROSS_KIND_DRAW_COUNT = 250

ID_LENGTH_LIMIT = 128


def draw_event_id(id_gen: IdGen) -> str:
    """Return one new event id from the generator under test."""
    produced_id = id_gen.new_event_id()

    return produced_id


def draw_request_id(id_gen: IdGen) -> str:
    """Return one new request id from the generator under test."""
    produced_id = id_gen.new_request_id()

    return produced_id


def draw_worker_id(id_gen: IdGen) -> str:
    """Return one new worker id from the generator under test."""
    produced_id = id_gen.new_worker_id()

    return produced_id


def draw_model_call_id(id_gen: IdGen) -> str:
    """Return one new model call id from the generator under test."""
    produced_id = id_gen.new_model_call_id()

    return produced_id


ID_KIND_TABLE: list[tuple[str, str, Callable[[IdGen], str], Callable[[str], str]]] = [
    ("EventId", EVENT_ID_PREFIX, draw_event_id, make_event_id),
    ("RequestId", REQUEST_ID_PREFIX, draw_request_id, make_request_id),
    ("WorkerId", WORKER_ID_PREFIX, draw_worker_id, make_worker_id),
    ("ModelCallId", MODEL_CALL_ID_PREFIX, draw_model_call_id, make_model_call_id),
]


def draw_many(id_gen: IdGen, drawer: Callable[[IdGen], str], how_many: int) -> list[str]:
    """Return ``how_many`` ids of one kind, in the order they were produced."""
    produced_ids: list[str] = []

    for _draw_index in range(how_many):
        one_id = drawer(id_gen)

        produced_ids.append(one_id)

    return produced_ids


def describe_first_descending_pair(produced_ids: list[str]) -> str:
    """Return a description of the first place a list of ids stops ascending."""
    position = 0

    last_position = len(produced_ids) - 1

    while position < last_position:
        current_id = produced_ids[position]

        following_id = produced_ids[position + 1]

        if current_id >= following_id:
            description = (
                f"id at position {position} ({current_id!r}) does not sort before the id at "
                f"position {position + 1} ({following_id!r})"
            )

            return description

        position = position + 1

    description = "every adjacent pair ascends"

    return description


def strictly_ascends(produced_ids: list[str]) -> bool:
    """Report whether every id in the list sorts strictly after the id before it."""
    position = 0

    last_position = len(produced_ids) - 1

    while position < last_position:
        current_id = produced_ids[position]

        following_id = produced_ids[position + 1]

        if current_id >= following_id:
            ascends = False

            return ascends

        position = position + 1

    ascends = True

    return ascends


def count_duplicates(produced_ids: list[str]) -> int:
    """Return how many ids in the list are repeats of an earlier id."""
    seen_ids: set[str] = set()

    duplicate_count = 0

    for one_id in produced_ids:
        already_seen = one_id in seen_ids

        if already_seen:
            duplicate_count = duplicate_count + 1

        seen_ids.add(one_id)

    return duplicate_count


class IdGenContract:
    """Every id generator passes these, with its own ``id_gen`` fixture supplying the subject."""

    @pytest.mark.parametrize(("kind_name", "prefix", "drawer", "constructor"), ID_KIND_TABLE)
    def test_a_produced_id_starts_with_the_prefix_for_its_kind(
        self,
        id_gen: IdGen,
        kind_name: str,
        prefix: str,
        drawer: Callable[[IdGen], str],
        constructor: Callable[[str], str],
    ) -> None:
        """Each kind carries its own prefix, and something follows the prefix."""
        produced_id = drawer(id_gen)

        starts_with_prefix = produced_id.startswith(prefix)

        prefix_message = f"{kind_name} id {produced_id!r} does not start with {prefix!r}"

        assert starts_with_prefix, prefix_message

        prefix_length = len(prefix)

        body_text = produced_id[prefix_length:]

        body_length = len(body_text)

        body_message = f"{kind_name} id {produced_id!r} is nothing but its prefix"

        assert body_length > 0, body_message

    @pytest.mark.parametrize(("kind_name", "prefix", "drawer", "constructor"), ID_KIND_TABLE)
    def test_a_produced_id_passes_the_constructor_for_its_kind(
        self,
        id_gen: IdGen,
        kind_name: str,
        prefix: str,
        drawer: Callable[[IdGen], str],
        constructor: Callable[[str], str],
    ) -> None:
        """Every id is non-blank, inside the length limit, and survives its own constructor."""
        produced_id = drawer(id_gen)

        stripped_text = produced_id.strip()

        stripped_length = len(stripped_text)

        blank_message = f"{kind_name} id {produced_id!r} is blank"

        assert stripped_length > 0, blank_message

        produced_length = len(produced_id)

        length_message = (
            f"{kind_name} id {produced_id!r} is {produced_length} characters, over the "
            f"{ID_LENGTH_LIMIT} character limit"
        )

        assert produced_length <= ID_LENGTH_LIMIT, length_message

        revalidated_id = constructor(produced_id)

        round_trip_message = f"{kind_name} constructor changed {produced_id!r}"

        assert revalidated_id == produced_id, round_trip_message

    @pytest.mark.parametrize(("kind_name", "prefix", "drawer", "constructor"), ID_KIND_TABLE)
    def test_ten_thousand_ids_of_one_kind_are_all_different(
        self,
        id_gen: IdGen,
        kind_name: str,
        prefix: str,
        drawer: Callable[[IdGen], str],
        constructor: Callable[[str], str],
    ) -> None:
        """Ten thousand draws of one kind give ten thousand different ids."""
        produced_ids = draw_many(id_gen, drawer, IDS_PER_KIND)

        unique_ids = set(produced_ids)

        unique_count = len(unique_ids)

        duplicate_count = count_duplicates(produced_ids)

        failure_message = (
            f"{IDS_PER_KIND} draws of {kind_name} gave {unique_count} different ids, "
            f"with {duplicate_count} repeats"
        )

        assert unique_count == IDS_PER_KIND, failure_message

    @pytest.mark.parametrize(("kind_name", "prefix", "drawer", "constructor"), ID_KIND_TABLE)
    def test_ten_thousand_ids_of_one_kind_sort_into_creation_order(
        self,
        id_gen: IdGen,
        kind_name: str,
        prefix: str,
        drawer: Callable[[IdGen], str],
        constructor: Callable[[str], str],
    ) -> None:
        """Sorting the id strings as text gives back the order they were created in."""
        produced_ids = draw_many(id_gen, drawer, IDS_PER_KIND)

        sorted_ids = sorted(produced_ids)

        first_descending_pair = describe_first_descending_pair(produced_ids)

        failure_message = (
            f"{IDS_PER_KIND} {kind_name} ids do not sort into creation order: "
            f"{first_descending_pair}"
        )

        assert sorted_ids == produced_ids, failure_message

    def test_ids_of_different_kinds_never_collide_as_whole_strings(self, id_gen: IdGen) -> None:
        """Four kinds drawn from one generator share no id, counting the prefix."""
        produced_ids: list[str] = []

        for kind_name, _prefix, drawer, _constructor in ID_KIND_TABLE:
            kind_ids = draw_many(id_gen, drawer, CROSS_KIND_DRAW_COUNT)

            produced_ids.extend(kind_ids)

            drawn_count = len(kind_ids)

            shortfall_message = f"{kind_name} gave {drawn_count} ids"

            assert drawn_count == CROSS_KIND_DRAW_COUNT, shortfall_message

        unique_ids = set(produced_ids)

        unique_count = len(unique_ids)

        expected_count = len(produced_ids)

        duplicate_count = count_duplicates(produced_ids)

        failure_message = (
            f"ids of different kinds collided: {expected_count} draws gave {unique_count} "
            f"different strings, with {duplicate_count} repeats"
        )

        assert unique_count == expected_count, failure_message

    def test_the_four_kind_prefixes_are_distinct_and_none_contains_another(self) -> None:
        """No prefix is another prefix's start, so a prefix alone names one kind."""
        for kind_name, prefix, _drawer, _constructor in ID_KIND_TABLE:
            for other_kind_name, other_prefix, _other_drawer, _other_constructor in ID_KIND_TABLE:
                same_kind = kind_name == other_kind_name

                if same_kind:
                    continue

                nested = other_prefix.startswith(prefix)

                failure_message = (
                    f"{other_kind_name} prefix {other_prefix!r} starts with {kind_name} "
                    f"prefix {prefix!r}"
                )

                assert not nested, failure_message
