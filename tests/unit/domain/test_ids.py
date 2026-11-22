"""Table-driven tests for the domain identifier and counter value types."""

from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from chatagent.domain.ids import (
    FIRST_REVISION,
    FIRST_SEQ,
    MAX_ID_LENGTH,
    Revision,
    make_args_hash,
    make_chat_id,
    make_event_id,
    make_message_id,
    make_model_call_id,
    make_post_key,
    make_request_id,
    make_revision,
    make_seq,
    make_user_id,
    make_worker_id,
    next_revision,
    next_seq,
)
from tests.strategies import (
    ARGS_HASHES,
    CHAT_IDS,
    EVENT_IDS,
    MESSAGE_IDS,
    MODEL_CALL_IDS,
    POST_KEYS,
    REQUEST_IDS,
    REVISIONS,
    SEQS,
    USER_IDS,
    WORKER_IDS,
)

ID_CONSTRUCTORS: list[tuple[str, Callable[[str], str]]] = [
    ("ChatId", make_chat_id),
    ("RequestId", make_request_id),
    ("MessageId", make_message_id),
    ("UserId", make_user_id),
    ("EventId", make_event_id),
    ("WorkerId", make_worker_id),
    ("ModelCallId", make_model_call_id),
    ("PostKey", make_post_key),
    ("ArgsHash", make_args_hash),
]

REJECTED_ID_TEXTS = [
    "",
    "   ",
    "\t\n",
]

ID_STRATEGY_TABLE: list[tuple[str, SearchStrategy[str], Callable[[str], str]]] = [
    ("CHAT_IDS", CHAT_IDS, make_chat_id),
    ("REQUEST_IDS", REQUEST_IDS, make_request_id),
    ("MESSAGE_IDS", MESSAGE_IDS, make_message_id),
    ("USER_IDS", USER_IDS, make_user_id),
    ("EVENT_IDS", EVENT_IDS, make_event_id),
    ("WORKER_IDS", WORKER_IDS, make_worker_id),
    ("MODEL_CALL_IDS", MODEL_CALL_IDS, make_model_call_id),
    ("POST_KEYS", POST_KEYS, make_post_key),
    ("ARGS_HASHES", ARGS_HASHES, make_args_hash),
]


@pytest.mark.parametrize(("type_name", "constructor"), ID_CONSTRUCTORS)
def test_id_constructor_round_trips_valid_text(
    type_name: str, constructor: Callable[[str], str]
) -> None:
    """A valid id keeps its exact text, so the NewType adds no runtime transformation."""
    raw_text = "abc-123"

    built_id = constructor(raw_text)

    failure_message = f"{type_name} did not round trip its text unchanged"

    assert built_id == raw_text, failure_message


@pytest.mark.parametrize(("type_name", "constructor"), ID_CONSTRUCTORS)
def test_id_constructor_rejects_empty_text(
    type_name: str, constructor: Callable[[str], str]
) -> None:
    """Every constructor rejects the empty string and names its own type in the error."""
    with pytest.raises(ValueError, match=type_name) as raised:
        constructor("")

    error_text = str(raised.value)

    assert type_name in error_text


@pytest.mark.parametrize("raw_text", REJECTED_ID_TEXTS)
def test_id_constructor_rejects_blank_text(raw_text: str) -> None:
    """Whitespace-only text is not a usable id, and the error names the type."""
    with pytest.raises(ValueError, match="ChatId must not be empty or whitespace only"):
        make_chat_id(raw_text)


def test_id_constructor_rejects_text_that_is_too_long() -> None:
    """Text longer than the maximum id length is rejected, and the boundary itself is allowed."""
    longest_allowed_text = "a" * MAX_ID_LENGTH

    accepted_id = make_chat_id(longest_allowed_text)

    assert accepted_id == longest_allowed_text

    too_long_text = "a" * (MAX_ID_LENGTH + 1)

    with pytest.raises(ValueError, match="ChatId must be at most 128 characters"):
        make_chat_id(too_long_text)

    longest_allowed_body = "a" * MAX_ID_LENGTH

    padded_too_long_text = longest_allowed_body + " "

    with pytest.raises(ValueError, match="at most 128 characters, got 129"):
        make_chat_id(padded_too_long_text)


def test_first_counters_are_the_documented_starting_points() -> None:
    """Seq counts from zero and Revision counts from one."""
    assert FIRST_SEQ == 0

    assert FIRST_REVISION == 1


def test_next_seq_increases_by_exactly_one() -> None:
    """next_seq is the successor function for arrival order."""
    first_value = FIRST_SEQ

    second_value = next_seq(first_value)

    assert second_value == first_value + 1

    third_value = next_seq(second_value)

    assert third_value == first_value + 2


def test_next_revision_increases_by_exactly_one() -> None:
    """next_revision is the successor function for amendment count."""
    first_value = FIRST_REVISION

    second_value = next_revision(first_value)

    assert second_value == first_value + 1

    third_value = next_revision(second_value)

    assert third_value == first_value + 2


def test_make_seq_accepts_zero_and_rejects_negative_numbers() -> None:
    """A sequence number is a non-negative count, and the error names the type."""
    zero_seq = make_seq(0)

    assert zero_seq == 0

    with pytest.raises(ValueError, match="Seq must be at least 0"):
        make_seq(-1)


def test_make_revision_accepts_one_and_rejects_zero_and_negative_numbers() -> None:
    """A revision starts at one, and the error names the type."""
    first_revision = make_revision(1)

    assert first_revision == 1

    with pytest.raises(ValueError, match="Revision must be at least 1"):
        make_revision(0)

    with pytest.raises(ValueError, match="Revision must be at least 1"):
        make_revision(-5)


@given(REVISIONS)
def test_next_revision_is_strictly_greater_and_still_valid(revision_value: Revision) -> None:
    """For any valid revision, its successor is greater and is itself a valid revision."""
    following_revision = next_revision(revision_value)

    assert following_revision > revision_value

    rebuilt_revision = make_revision(int(following_revision))

    assert rebuilt_revision == following_revision


def test_id_constructor_preserves_surrounding_whitespace() -> None:
    """Text that holds visible characters is returned exactly as given, never trimmed."""
    padded_text = "  abc-123\t"

    built_id = make_chat_id(padded_text)

    assert built_id == padded_text


@given(st.data())
def test_shared_strategies_draw_values_their_own_constructors_accept(
    drawn_data: st.DataObject,
) -> None:
    """Every strategy in tests/strategies.py yields a value its own constructor re-accepts."""
    for strategy_name, id_strategy, constructor in ID_STRATEGY_TABLE:
        drawn_id = drawn_data.draw(id_strategy)

        rebuilt_id = constructor(drawn_id)

        assert rebuilt_id == drawn_id, strategy_name

    drawn_seq = drawn_data.draw(SEQS)

    rebuilt_seq = make_seq(int(drawn_seq))

    assert rebuilt_seq == drawn_seq

    drawn_revision = drawn_data.draw(REVISIONS)

    rebuilt_revision = make_revision(int(drawn_revision))

    assert rebuilt_revision == drawn_revision
