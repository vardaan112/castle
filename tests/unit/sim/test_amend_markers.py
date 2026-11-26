"""That the generator's amendments read as amendments, and its follow-ups do not.

The oracle tells an amendment from a follow-up by looking for a marker in the words, because both
arrive as a reply and a reply alone cannot tell them apart. That rule lives with the classifier,
so the generator has to produce text the classifier reads correctly, and this is the test that
holds it there.

Getting this backwards once already cost something: the first version of the rule keyed on the
generator's own two phrasings, which made the scenario suite's amendments ("make it the last five
years for NVDA instead") read as follow-ups and broke a test that had nothing to do with the
simulation.
"""

from chatagent.domain.requests import CostClass
from chatagent.sim.oracle_intake import AMEND_MARKERS, applicable_to
from chatagent.sim.timeline import (
    EVERY_PROFILE,
    STEER_THRESHOLD_MS,
    PlannedMessage,
    generate,
    late_in_the_work,
)
from chatagent.sim.worker_fake import DURATION_BY_COST_CLASS, STEER_BOUNDARIES

AMEND_LABELS = ("amend_narrowing", "amend_broadening")

SEEDS_CHECKED = 20


def text_reads_as_an_amendment(text: str) -> bool:
    """Return whether the oracle's rule would call this text an amendment.

    Args:
        text: The planned text.

    Returns:
        Whether a marker is present.
    """
    lowered = text.strip().lower()

    for one_marker in AMEND_MARKERS:
        if one_marker in lowered:
            found = True

            return found

    missing = False

    return missing


def test_every_generated_amendment_reads_as_one() -> None:
    """An amendment the classifier reads as a follow-up would never steer anything."""
    missed: list[str] = []

    for one_profile in EVERY_PROFILE:
        for one_seed in range(1, SEEDS_CHECKED + 1):
            for one_message in generate(one_seed, one_profile).messages:
                if one_message.label not in AMEND_LABELS:
                    continue

                if not text_reads_as_an_amendment(one_message.text):
                    missed.append(f"{one_message.label}: {one_message.text!r}")

    assert missed == [], "these amendments read as follow-ups: " + "; ".join(sorted(set(missed)))


def test_no_generated_question_reads_as_an_amendment() -> None:
    """A question carrying a marker by accident would be read as changing an earlier request."""
    confused: list[str] = []

    for one_profile in EVERY_PROFILE:
        for one_seed in range(1, SEEDS_CHECKED + 1):
            for one_message in generate(one_seed, one_profile).messages:
                if one_message.label not in ("question", "follow_up"):
                    continue

                if text_reads_as_an_amendment(one_message.text):
                    confused.append(f"{one_message.label}: {one_message.text!r}")

    assert confused == [], "these read as amendments: " + "; ".join(sorted(set(confused)))


def test_the_scenario_suites_own_amendments_read_as_amendments() -> None:
    """The phrasings that broke when the rule was keyed on the generator instead.

    These are copied from `tests/scenarios/test_scenarios.py` deliberately. If the rule narrows
    again, this says so here rather than in a scenario test that looks unrelated.
    """
    written_elsewhere = (
        "make it the last five years for NVDA instead",
        "actually I meant AMD, what is the price of AMD?",
    )

    for one_text in written_elsewhere:
        assert text_reads_as_an_amendment(one_text), f"{one_text!r} no longer reads as an amendment"


def test_the_markers_are_lowercase() -> None:
    """The rule lowercases the text before matching, so an uppercase marker would never fire."""
    for one_marker in AMEND_MARKERS:
        assert one_marker == one_marker.lower()


def test_the_noise_still_offers_something_for_every_decision() -> None:
    """A guard that the follow-up change did not strand the noise with nothing to pick.

    The perturbations are chosen from what would really change the decision in hand, so a new kind
    of decision with no applicable perturbation would silently lower the noise rate.
    """
    from chatagent.domain.decisions import IntakeDecision
    from chatagent.domain.ids import make_request_id

    follow_on = IntakeDecision(
        kind="new",
        target_request_id=None,
        standalone_question="what's the price of NVDA?",
        tickers=(),
        depends_on=frozenset([make_request_id("req-1")]),
        cost_class="quick",
        confidence="high",
    )

    assert len(applicable_to(follow_on)) > 0


def test_some_amendments_arrive_late_in_their_target_work() -> None:
    """A late amendment is the only way a steer is ever refused.

    A refused steer is the only way a stale answer exists, and a stale answer is the only thing the
    revision fence has to catch. Measured before the generator could place one: `steers_refused`
    was 0 across 60 simulation runs and `ResultDiscarded` was 0 across 45.

    The schedule alone never produced one. Gaps between messages run to a few seconds while a deep
    request runs for three minutes, so every amendment to a deep request landed in its first chunk,
    and a quick request's last chunk is half a second in, far below the five seconds a run must be
    old before the actor steers at all.
    """
    late = 0

    for one_profile in EVERY_PROFILE:
        for one_seed in range(1, SEEDS_CHECKED + 1):
            one_timeline = generate(one_seed, one_profile)

            by_index: dict[int, PlannedMessage] = {}

            for one_message in one_timeline.messages:
                by_index[one_message.index] = one_message

            for one_message in one_timeline.messages:
                if one_message.replies_to is None:
                    continue

                if one_message.label not in AMEND_LABELS:
                    continue

                target = by_index.get(one_message.replies_to)

                if target is None or target.cost_class is None:
                    continue

                work_ms = int(1000.0 * DURATION_BY_COST_CLASS[target.cost_class])

                since_ms = one_message.at_ms - target.at_ms

                opens_at = (work_ms * (STEER_BOUNDARIES - 1)) // STEER_BOUNDARIES

                in_the_last_chunk = opens_at <= since_ms < work_ms

                old_enough = since_ms > STEER_THRESHOLD_MS

                if in_the_last_chunk and old_enough:
                    late = late + 1

    assert late > 0, "no amendment arrives late enough to have its steer refused"


def test_not_every_amendment_arrives_late() -> None:
    """The ordinary case, where a steer is applied, has to stay the common one.

    An amendment that always arrived late would be as unrepresentative as one that never did.
    """
    early = 0

    for one_profile in EVERY_PROFILE:
        for one_seed in range(1, SEEDS_CHECKED + 1):
            one_timeline = generate(one_seed, one_profile)

            by_index: dict[int, PlannedMessage] = {}

            for one_message in one_timeline.messages:
                by_index[one_message.index] = one_message

            for one_message in one_timeline.messages:
                if one_message.replies_to is None:
                    continue

                if one_message.label not in AMEND_LABELS:
                    continue

                target = by_index.get(one_message.replies_to)

                if target is None:
                    continue

                if one_message.at_ms - target.at_ms < 2000:
                    early = early + 1

    assert early > 0, "every amendment was moved late, which is not a traffic model"


def a_planned_question(index: int, at_ms: int, cost: CostClass) -> PlannedMessage:
    """Return one planned question, for driving the late-arrival rule directly.

    Args:
        index: Its position.
        at_ms: When it arrives.
        cost: Its cost class.

    Returns:
        The message.
    """
    built = PlannedMessage(
        index=index,
        at_ms=at_ms,
        chat="chat-1",
        sender="alice",
        text="how has NVDA done over the last year?",
        label="question",
        cost_class=cost,
        replies_to=None,
        duration_ms=1000,
        continues_a_burst=False,
    )

    return built


def test_a_quick_target_has_no_late_window() -> None:
    """A quick run's last chunk opens half a second in, below the five the actor needs.

    This is the guard that keeps the rule from producing an amendment whose steer is refused for
    the wrong reason: a run too young to be steered at all is restarted, not refused.
    """
    planned = [a_planned_question(0, 0, "quick")]

    assert late_in_the_work(planned, {0: "quick"}, 0, 0) is None


def test_the_late_window_is_never_earlier_than_the_message_would_be() -> None:
    """Moving a message backwards would break the ordering the whole timeline rests on."""
    planned = [a_planned_question(0, 0, "medium")]

    far_later = 10_000_000

    assert late_in_the_work(planned, {0: "medium"}, 0, far_later) is None


def test_a_medium_target_gives_an_instant_inside_its_last_chunk() -> None:
    """The case the rule exists for."""
    planned = [a_planned_question(0, 0, "medium")]

    landing = late_in_the_work(planned, {0: "medium"}, 0, 0)

    assert landing is not None

    work_ms = int(1000.0 * DURATION_BY_COST_CLASS["medium"])

    opens_at = (work_ms * (STEER_BOUNDARIES - 1)) // STEER_BOUNDARIES

    assert opens_at <= landing < work_ms
