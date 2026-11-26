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

from chatagent.sim.oracle_intake import AMEND_MARKERS, applicable_to
from chatagent.sim.timeline import EVERY_PROFILE, generate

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
