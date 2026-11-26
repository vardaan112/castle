"""The timeline generator: reproducibility, the label invariants, and the distribution table.

A simulation is only worth running if a failing seed can be printed and re-generated, so the first
test here is that one seed gives one timeline byte for byte. The rest hold the invariants a driver
will rely on: a message that refers to something earlier really has something earlier to refer to,
a question carries the cost class its words imply, and a failure is only attached to a message that
starts work.
"""

import pytest

from chatagent.domain.fields import canonical_json
from chatagent.sim.timeline import (
    DURATION_BOUNDS,
    EVERY_CRASH_BOUNDARY,
    EVERY_FAILURE_KIND,
    EVERY_LABEL,
    EVERY_PROFILE,
    MAX_CHATS,
    MAX_MEMBERS,
    MIN_CHATS,
    MIN_MEMBERS,
    Profile,
    Timeline,
    generate,
    question_text,
    ticker_in,
)

A_SEED = 7

SURVEY_SEEDS = 1000

LABELS_NEEDING_A_TARGET = ("follow_up", "amend_narrowing", "amend_broadening", "cancel")

LABELS_CARRYING_A_COST = ("question", "follow_up", "amend_narrowing", "amend_broadening")


def surveyed() -> list[Timeline]:
    """Return one timeline per seed, rotating through every profile.

    Returns:
        A thousand timelines.
    """
    collected: list[Timeline] = []

    seed = 0

    while seed < SURVEY_SEEDS:
        one_profile = EVERY_PROFILE[seed % len(EVERY_PROFILE)]

        collected.append(generate(seed, one_profile))

        seed = seed + 1

    return collected


@pytest.mark.parametrize("profile", EVERY_PROFILE)
def test_one_seed_gives_one_timeline_byte_for_byte(profile: Profile) -> None:
    """A failing seed has to be reproducible from the seed alone, or it cannot be investigated."""
    first = generate(A_SEED, profile)

    second = generate(A_SEED, profile)

    assert canonical_json(first) == canonical_json(second)


def test_two_seeds_give_different_timelines() -> None:
    """A generator that ignored its seed would pass the test above and nothing else."""
    first = generate(A_SEED, "busy")

    second = generate(A_SEED + 1, "busy")

    assert canonical_json(first) != canonical_json(second)


def test_one_seed_gives_different_timelines_for_different_profiles() -> None:
    """The profile has to reach the output, or calm and chaotic would be the same run."""
    calm = generate(A_SEED, "calm")

    chaotic = generate(A_SEED, "chaotic")

    assert canonical_json(calm) != canonical_json(chaotic)


def test_an_unknown_profile_is_refused() -> None:
    """A typo in a profile name must not quietly generate the default shape."""
    with pytest.raises(ValueError, match="unknown profile"):
        generate(A_SEED, "frantic")  # pyright: ignore[reportArgumentType]


def test_the_survey_reaches_every_label_every_failure_kind_and_every_profile() -> None:
    """The distribution table part 8.1 asks for, as an assertion rather than a printout.

    A generator that could not produce a cancel, or a permanent send refusal, would leave whole
    paths of the system untested while every seed passed.
    """
    every_timeline = surveyed()

    labels_seen: set[str] = set()

    kinds_seen: set[str] = set()

    profiles_seen: set[str] = set()

    boundaries_seen: set[str] = set()

    bursts_seen = 0

    for one_timeline in every_timeline:
        profiles_seen.add(one_timeline.profile)

        for one_message in one_timeline.messages:
            labels_seen.add(one_message.label)

            if one_message.continues_a_burst:
                bursts_seen = bursts_seen + 1

        for one_failure in one_timeline.failures:
            kinds_seen.add(one_failure.kind)

        for one_crash in one_timeline.crashes:
            boundaries_seen.add(one_crash.boundary)

    assert labels_seen == set(EVERY_LABEL), (
        f"labels never generated: {set(EVERY_LABEL) - labels_seen}"
    )

    assert kinds_seen == set(EVERY_FAILURE_KIND), (
        f"failure kinds never generated: {set(EVERY_FAILURE_KIND) - kinds_seen}"
    )

    assert profiles_seen == set(EVERY_PROFILE)

    assert boundaries_seen == set(EVERY_CRASH_BOUNDARY)

    assert bursts_seen > 0, "no burst was ever split over several messages"


def test_a_calm_run_plans_no_crash_and_a_chaotic_one_does() -> None:
    """Crash points are a profile's choice, and the calm profile asks for none."""
    calm_crashes = 0

    chaotic_crashes = 0

    seed = 0

    while seed < 60:
        calm_crashes = calm_crashes + len(generate(seed, "calm").crashes)

        chaotic_crashes = chaotic_crashes + len(generate(seed, "chaotic").crashes)

        seed = seed + 1

    assert calm_crashes == 0, "the calm profile planned a crash"

    assert chaotic_crashes > 0, "the chaotic profile planned none"


def test_every_timeline_stays_inside_the_member_and_chat_bounds() -> None:
    """Two to six members and one to three chats, which the brief fixes."""
    for one_timeline in surveyed():
        assert MIN_MEMBERS <= len(one_timeline.members) <= MAX_MEMBERS

        assert MIN_CHATS <= len(one_timeline.chats) <= MAX_CHATS

        assert len(set(one_timeline.members)) == len(one_timeline.members)

        assert len(set(one_timeline.chats)) == len(one_timeline.chats)


def test_messages_arrive_in_order_and_are_indexed_in_order() -> None:
    """A driver plays them in order, so the order has to be in the timeline rather than assumed."""
    for one_timeline in surveyed():
        previous_at = -1

        expected_index = 0

        for one_message in one_timeline.messages:
            assert one_message.index == expected_index

            assert one_message.at_ms > previous_at

            previous_at = one_message.at_ms

            expected_index = expected_index + 1


def test_a_message_that_refers_to_something_earlier_has_something_earlier() -> None:
    """The first message of a run can never be an amendment to a request that does not exist."""
    for one_timeline in surveyed():
        for one_message in one_timeline.messages:
            if one_message.replies_to is None:
                continue

            assert one_message.replies_to < one_message.index

            target = one_timeline.messages[one_message.replies_to]

            assert target.label in ("question", "follow_up"), (
                f"{one_message.label} replies to a {target.label}, which answers nothing"
            )


def test_a_label_needing_a_target_either_has_one_or_was_turned_into_a_question() -> None:
    """The fallback is what keeps an early amendment from naming nothing."""
    for one_timeline in surveyed():
        for one_message in one_timeline.messages:
            if one_message.label not in LABELS_NEEDING_A_TARGET:
                continue

            assert one_message.replies_to is not None, (
                f"a {one_message.label} at index {one_message.index} names no target"
            )


def test_a_cost_class_is_carried_by_exactly_the_labels_that_need_one() -> None:
    """A cancel has no cost, and a question without one would reach no duration."""
    for one_timeline in surveyed():
        for one_message in one_timeline.messages:
            needs_one = one_message.label in LABELS_CARRYING_A_COST

            if needs_one:
                assert one_message.cost_class is not None

                assert one_message.duration_ms is not None

                continue

            assert one_message.cost_class is None

            assert one_message.duration_ms is None


def test_every_duration_is_inside_its_cost_classes_bounds() -> None:
    """A deep question must not be handed a quick question's duration."""
    for one_timeline in surveyed():
        for one_message in one_timeline.messages:
            if one_message.cost_class is None:
                continue

            assert one_message.duration_ms is not None

            bounds = DURATION_BOUNDS[one_message.cost_class]

            assert bounds[0] <= one_message.duration_ms <= bounds[1]


def test_a_failure_is_only_attached_to_a_message_that_starts_work() -> None:
    """Chatter reaches no worker and no send, so a failure against it could never fire."""
    for one_timeline in surveyed():
        for one_failure in one_timeline.failures:
            target = one_timeline.messages[one_failure.message_index]

            assert target.cost_class is not None, (
                f"a {one_failure.kind} is attached to a {target.label}, which starts no work"
            )


def test_a_chaotic_run_goes_wrong_more_often_than_a_calm_one() -> None:
    """The failure rate is the profile's main lever, so it has to reach the output."""
    calm_failures = 0

    chaotic_failures = 0

    seed = 0

    while seed < 60:
        calm_failures = calm_failures + len(generate(seed, "calm").failures)

        chaotic_failures = chaotic_failures + len(generate(seed, "chaotic").failures)

        seed = seed + 1

    assert chaotic_failures > calm_failures


@pytest.mark.parametrize(
    ("cost_class", "expected_phrase"),
    [("quick", "price"), ("medium", "last year"), ("deep", "deep dive")],
)
def test_a_questions_words_imply_the_cost_class_it_is_labelled_with(
    cost_class: str, expected_phrase: str
) -> None:
    """A text classifier and the label have to agree, or the simulation disagrees with itself."""
    written = question_text(cost_class, "NVDA")  # pyright: ignore[reportArgumentType]

    assert expected_phrase in written

    assert "NVDA" in written


def test_a_text_naming_no_symbol_reads_back_as_empty() -> None:
    """The symbol is read back out of the text, and chatter names none.

    It is read back rather than carried alongside the text because the text is what both the oracle
    and a real classifier read, and a field that disagreed with the words would be a second truth.
    """
    assert ticker_in("morning all") == ""

    assert ticker_in("what's the price of NVDA?") == "NVDA"
