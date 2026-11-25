"""The post key builder and the plan values the release policy produces.

These models build their own subjects rather than going through ``tests/builders.py``, because the
validation a builder routes around is what several of these tests are about.
"""

import pytest
from pydantic import ValidationError

from chatagent.domain.events import FIRST_CHUNK_INDEX, MIN_CHUNK_COUNT, PostPart
from chatagent.domain.ids import (
    FIRST_REVISION,
    make_message_id,
    make_request_id,
    make_revision,
)
from chatagent.domain.messages import MAX_TEXT_LENGTH
from chatagent.domain.policy import (
    ACK_REVISION,
    AckPlan,
    AnswerPlan,
    ApologyPlan,
    OutboxConfig,
    StatusPlan,
    post_key_for,
)

A_REQUEST = make_request_id("req-7")

AN_ORIGIN = make_message_id("msg-000001")

KEY_CASES: list[tuple[str, int, PostPart, int, str]] = [
    ("req-7", 1, "full", 0, "req-7:1:full"),
    ("req-7", 3, "full", 0, "req-7:3:full"),
    ("req-7", 3, "full", 1, "req-7:3:full:1"),
    ("req-7", 3, "full", 12, "req-7:3:full:12"),
    ("req-7", 1, "status", 0, "req-7:1:status"),
    ("req-7", 4, "status", 0, "req-7:4:status"),
    ("req-7", 2, "apology", 0, "req-7:2:apology"),
]


@pytest.mark.parametrize(("request_id", "revision", "part", "chunk_index", "expected"), KEY_CASES)
def test_a_post_key_is_built_from_the_request_the_revision_and_the_part(
    request_id: str, revision: int, part: PostPart, chunk_index: int, expected: str
) -> None:
    """Only an ack ignores its revision, and only a chunk above the first adds a suffix."""
    built_key = post_key_for(request_id, revision, part, chunk_index)

    assert built_key == expected


def test_an_ack_keys_at_the_first_revision_whatever_revision_it_is_given() -> None:
    """The ack-once rule is a property of the key, not a rule the planner has to remember.

    An ack says the question arrived, which is true of the question rather than of one revision of
    it. If the key carried the current revision, every amendment would make a key that is neither
    pending nor confirmed, and the request would be acked again for each edit.
    """
    key_at_the_first_revision = post_key_for(A_REQUEST, FIRST_REVISION, "ack")

    key_after_five_amendments = post_key_for(A_REQUEST, 6, "ack")

    assert key_after_five_amendments == key_at_the_first_revision

    assert key_at_the_first_revision == f"{A_REQUEST}:{ACK_REVISION}:ack"


def test_the_first_chunk_of_a_long_answer_keys_exactly_as_a_short_one_would() -> None:
    """The fence an answer posts behind does not change because the answer turned out to be long."""
    unsplit_key = post_key_for(A_REQUEST, 2, "full")

    first_chunk_key = post_key_for(A_REQUEST, 2, "full", FIRST_CHUNK_INDEX)

    assert first_chunk_key == unsplit_key


def test_two_chunks_of_one_answer_get_two_different_keys() -> None:
    """Chunks must not collide, or the chat state would refuse the second as a duplicate post."""
    first_key = post_key_for(A_REQUEST, 1, "full", 0)

    second_key = post_key_for(A_REQUEST, 1, "full", 1)

    third_key = post_key_for(A_REQUEST, 1, "full", 2)

    distinct_keys = {first_key, second_key, third_key}

    assert len(distinct_keys) == 3


def test_a_stale_revision_keys_differently_from_the_current_one() -> None:
    """A post for an old revision is a different post, not a duplicate of the current one."""
    stale_key = post_key_for(A_REQUEST, 1, "full")

    current_key = post_key_for(A_REQUEST, 2, "full")

    assert stale_key != current_key


def test_a_negative_chunk_index_is_refused() -> None:
    """A negative index would build a key that looks unsplit while claiming to be a chunk."""
    with pytest.raises(ValueError, match="cannot be negative"):
        post_key_for(A_REQUEST, 1, "full", -1)


def test_the_config_defaults_are_the_policy_the_spec_names() -> None:
    """A default that drifts changes behaviour everywhere at once, so they are pinned here."""
    config = OutboxConfig()

    assert config.order_per_requester is False

    assert config.ack_wait_s == 3.0

    assert config.status_after_s == 3.0

    assert config.min_post_gap_ms == 300

    assert config.ack_emoji == "\N{EYES}"

    assert config.max_post_chars == MAX_TEXT_LENGTH


def test_the_config_rejects_an_unknown_field() -> None:
    """``extra="forbid"`` is what stops a misspelled tunable from being silently ignored."""
    with pytest.raises(ValidationError):
        OutboxConfig(ack_wait_seconds=3.0)  # pyright: ignore[reportCallIssue]


def test_the_config_is_frozen() -> None:
    """A config read twice during one plan must not have changed in between."""
    config = OutboxConfig()

    with pytest.raises(ValidationError):
        config.ack_wait_s = 9.0


def test_an_answer_plan_needs_at_least_one_chunk() -> None:
    """A plan to post nothing should be expressed by returning no plan at all."""
    with pytest.raises(ValidationError, match="at least one chunk"):
        AnswerPlan(request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, chunks=())


def test_an_answer_plan_rejects_an_empty_chunk() -> None:
    """An empty chunk fails the outgoing post's own length rule later, further from the cause."""
    with pytest.raises(ValidationError, match="chunk 1 of an answer plan is empty"):
        AnswerPlan(
            request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, chunks=("ok", "")
        )


def test_an_answer_plan_rejects_a_chunk_longer_than_a_post() -> None:
    """Chunking exists to stay under the limit, so a chunk over it means the split did not work."""
    too_long = "x" * (MAX_TEXT_LENGTH + 1)

    with pytest.raises(ValidationError, match="longer than a post"):
        AnswerPlan(
            request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, chunks=(too_long,)
        )


def test_an_answer_plan_holds_its_chunks_in_order() -> None:
    """The order is the order they will be posted in, so it is part of the plan, not incidental."""
    plan = AnswerPlan(
        request_id=A_REQUEST,
        revision=make_revision(2),
        reply_to=AN_ORIGIN,
        chunks=("first", "second", "third"),
    )

    assert plan.chunks == ("first", "second", "third")

    assert len(plan.chunks) > MIN_CHUNK_COUNT


def test_an_ack_plan_names_the_message_it_will_react_to_and_no_revision() -> None:
    """An ack carries no revision because its key never does."""
    plan = AckPlan(request_id=A_REQUEST, origin_message_id=AN_ORIGIN)

    assert plan.request_id == A_REQUEST

    assert plan.origin_message_id == AN_ORIGIN

    assert not hasattr(plan, "revision")


def test_a_status_plan_and_an_apology_plan_carry_a_revision_and_a_quote() -> None:
    """Both are one message replying to the question, at the revision they are talking about."""
    status = StatusPlan(
        request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, text="On it: why?"
    )

    apology = ApologyPlan(
        request_id=A_REQUEST, revision=make_revision(2), reply_to=AN_ORIGIN, text="Sorry."
    )

    assert status.revision == 1

    assert status.reply_to == AN_ORIGIN

    assert apology.revision == 2

    assert apology.reply_to == AN_ORIGIN


def test_a_status_plan_rejects_empty_text() -> None:
    """A status line with nothing in it would be a post the platform refuses."""
    with pytest.raises(ValidationError):
        StatusPlan(request_id=A_REQUEST, revision=make_revision(1), reply_to=AN_ORIGIN, text="")


def test_an_apology_plan_rejects_an_unknown_field() -> None:
    """Every plan forbids extras, which is what stops a renamed field being silently dropped."""
    with pytest.raises(ValidationError):
        ApologyPlan(
            request_id=A_REQUEST,
            revision=make_revision(1),
            reply_to=AN_ORIGIN,
            message="Sorry.",  # pyright: ignore[reportCallIssue]
        )
