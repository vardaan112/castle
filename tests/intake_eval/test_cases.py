"""The eval set itself, held to covering what it is for.

The cases are data, so nothing about them is checked by running the system. These tests are what
make the set trustworthy: every case loads, every id is unique, every "why" says something, and the
coverage the part brief asks for is present rather than assumed. A set that had quietly lost its
inexact stop phrases would still score well and would be protecting nothing.
"""

import json
import pathlib
from typing import Any

import pytest

from chatagent.cli.eval_intake import EXPECTABLE_KINDS, EvalCase, load_cases
from chatagent.intake.classifier import KIND_VALUES

EXPECTED_CASE_COUNT = 72

MIN_WHY_WORDS = 5


def every_case() -> tuple[EvalCase, ...]:
    """Return the eval set.

    Returns:
        Every case, loaded from the data file.
    """
    loaded = load_cases()

    return loaded


def test_the_set_is_the_size_the_brief_asks_for() -> None:
    """The sixty labelled bursts the spec's testing section names, and the cancel answers since.

    A count is held here rather than left to grow quietly, so a case lost in a merge fails rather
    than lowering the score nobody reads twice.
    """
    assert len(every_case()) == EXPECTED_CASE_COUNT


def test_every_case_explains_why_it_exists() -> None:
    """The reason is what makes a miss actionable, so an empty one is worse than no case."""
    for one_case in every_case():
        words = one_case.why.split()

        assert len(words) >= MIN_WHY_WORDS, f"{one_case.id} explains nothing: {one_case.why!r}"

        assert one_case.why.endswith("."), f"{one_case.id}'s reason is not a sentence"


def test_every_expected_kind_is_one_the_classifier_can_answer() -> None:
    """A case expecting an answer intake cannot give could never pass.

    A clarification counts: ``validate`` can return one, so a case may expect one.
    """
    for one_case in every_case():
        assert one_case.expected.kind in EXPECTABLE_KINDS, (
            f"{one_case.id} expects {one_case.expected.kind!r}, which intake cannot answer"
        )


def test_all_five_kinds_are_covered() -> None:
    """A set missing a kind leaves a whole branch of intake unjudged."""
    kinds_seen: set[str] = set()

    for one_case in every_case():
        kinds_seen.add(one_case.expected.kind)

    never_expected = set(KIND_VALUES) - kinds_seen

    assert never_expected == set(), f"never expected: {never_expected}"


def test_a_target_is_always_one_of_the_live_requests() -> None:
    """A case expecting a target that is not live could never be satisfied."""
    for one_case in every_case():
        if one_case.expected.target_request_id is None:
            continue

        live_ids: set[str] = set()

        for one_request in one_case.live_requests:
            live_ids.add(one_request.id)

        assert one_case.expected.target_request_id in live_ids, (
            f"{one_case.id} targets {one_case.expected.target_request_id!r}, which is not live"
        )


def test_a_dependency_is_always_one_of_the_live_requests() -> None:
    """Same for a follow-up: it cannot wait on a request the chat does not have."""
    for one_case in every_case():
        live_ids: set[str] = set()

        for one_request in one_case.live_requests:
            live_ids.add(one_request.id)

        for one_dependency in one_case.expected.depends_on:
            assert one_dependency in live_ids, (
                f"{one_case.id} depends on {one_dependency!r}, which is not live"
            )


def test_a_reply_always_names_a_live_request() -> None:
    """A reply to nothing is not a case the system can be judged on."""
    for one_case in every_case():
        live_ids: set[str] = set()

        for one_request in one_case.live_requests:
            live_ids.add(one_request.id)

        for one_message in one_case.burst:
            if one_message.reply_to is None:
                continue

            assert one_message.reply_to in live_ids, (
                f"{one_case.id} replies to {one_message.reply_to!r}, which is not live"
            )


def test_the_set_covers_an_inexact_stop_phrase() -> None:
    """The rules match a stop phrase exactly; the model is what has to read the rest.

    This is the coverage the brief calls out by name. A set holding only "never mind" would judge
    the rule layer and leave the model's half untested.
    """
    exact_phrases = ("never mind", "forget it", "cancel that", "stop that one actually")

    inexact_cancels = 0

    for one_case in every_case():
        if one_case.expected.kind != "cancel":
            continue

        said = one_case.burst[-1].text.lower()

        if said not in exact_phrases:
            inexact_cancels = inexact_cancels + 1

    assert inexact_cancels >= 3, f"only {inexact_cancels} cancels are phrased inexactly"


def test_the_set_covers_an_amendment_with_no_reply() -> None:
    """An amendment without a reply is the hard case: the target has to be inferred."""
    amends_without_a_reply = 0

    for one_case in every_case():
        if one_case.expected.kind != "amend":
            continue

        has_a_reply = False

        for one_message in one_case.burst:
            if one_message.reply_to is not None:
                has_a_reply = True

        if not has_a_reply:
            amends_without_a_reply = amends_without_a_reply + 1

    assert amends_without_a_reply >= 5, (
        f"only {amends_without_a_reply} amendments have to infer their target"
    )


def test_the_set_covers_another_members_request() -> None:
    """A member may not amend or cancel somebody else's work, and that has to be judged."""
    crossed = 0

    for one_case in every_case():
        for one_request in one_case.live_requests:
            if one_request.requester != one_case.burst[-1].sender:
                crossed = crossed + 1

                break

    assert crossed >= 5, f"only {crossed} cases put a burst against another member's request"


def test_the_set_covers_a_multi_request_chat() -> None:
    """With two live requests the decision has to pick one, which is where targets go wrong."""
    multi = 0

    for one_case in every_case():
        if len(one_case.live_requests) > 1:
            multi = multi + 1

    assert multi >= 4, f"only {multi} cases have more than one live request"


def test_the_set_covers_a_burst_split_over_several_messages() -> None:
    """A window closing over three lines is one question, and the set has to say so."""
    split = 0

    for one_case in every_case():
        if len(one_case.burst) > 1:
            split = split + 1

    assert split >= 5, f"only {split} bursts are split over several messages"


def test_the_set_covers_a_pronoun_only_burst() -> None:
    """A burst with no noun is what makes the live request table load-bearing."""
    pronouns = 0

    for one_case in every_case():
        if one_case.id.startswith("pronoun-"):
            pronouns = pronouns + 1

    assert pronouns >= 3, f"only {pronouns} bursts are pronoun-only"


def test_the_set_covers_a_follow_up_that_waits() -> None:
    """A follow-up with a dependency is the only thing that exercises depends_on at intake."""
    with_a_dependency = 0

    for one_case in every_case():
        if len(one_case.expected.depends_on) > 0:
            with_a_dependency = with_a_dependency + 1

    assert with_a_dependency >= 4, f"only {with_a_dependency} cases expect a dependency"


def test_a_cancel_target_is_always_one_of_the_live_requests() -> None:
    """A case cannot expect a cancel of a request its own chat does not have."""
    for one_case in every_case():
        live_ids: set[str] = set()

        for one_request in one_case.live_requests:
            live_ids.add(one_request.id)

        for one_target in one_case.expected.cancel_targets:
            assert one_target in live_ids, (
                f"{one_case.id} cancels {one_target!r}, which is not live"
            )


def test_a_case_that_cancels_several_names_the_first_as_its_target() -> None:
    """``IntakeDecision`` carries one target, so the expectation has to say which one it is."""
    for one_case in every_case():
        if len(one_case.expected.cancel_targets) == 0:
            continue

        assert one_case.expected.kind == "cancel", f"{one_case.id} cancels without expecting one"

        assert one_case.expected.target_request_id == one_case.expected.cancel_targets[0], (
            f"{one_case.id} targets {one_case.expected.target_request_id!r} while cancelling "
            f"{one_case.expected.cancel_targets}"
        )


def test_the_set_covers_answering_which_question_to_cancel() -> None:
    """The phrasings a member answers "which one?" with, which is where a cancel is lost.

    The eight the brief names are a symbol, a position, all of them, none of them, a paraphrase, a
    reply, something unreadable, and a new question asked instead of answering. Each is a different
    way of pointing at a list, so one case cannot stand in for another.
    """
    answers = 0

    phrasings: set[str] = set()

    for one_case in every_case():
        if one_case.open_question is None:
            continue

        if one_case.open_question.about != "cancel":
            continue

        answers = answers + 1

        phrasings.add(one_case.burst[-1].text.lower())

    assert answers >= 8, f"only {answers} cases answer a cancel clarification"

    assert len(phrasings) == answers, "two of those cases are phrased the same way"


def test_answering_a_cancel_clarification_needs_something_to_cancel() -> None:
    """Candidates are the sender's own live requests, so a case with none judges nothing."""
    for one_case in every_case():
        if one_case.open_question is None:
            continue

        if one_case.open_question.about != "cancel":
            continue

        owned = 0

        for one_request in one_case.live_requests:
            if one_request.requester == one_case.open_question.asked_of:
                owned = owned + 1

        assert owned > 1, (
            f"{one_case.id} asks which question to cancel with {owned} of the sender's own live"
        )


def test_a_blank_line_in_the_file_is_skipped(tmp_path: pathlib.Path) -> None:
    """A trailing newline is ordinary in a JSON-lines file and must not read as a case."""
    one_case: dict[str, Any] = {
        "id": "only",
        "why": "A single case, to prove the blank line is skipped.",
        "prior_messages": [],
        "live_requests": [],
        "burst": [{"sender": "alice", "text": "hello"}],
        "expected": {"kind": "chatter", "target_request_id": None, "depends_on": []},
    }

    written = tmp_path / "cases.jsonl"

    written.write_text(json.dumps(one_case) + "\n\n", encoding="utf-8")

    loaded = load_cases(written)

    assert len(loaded) == 1


def test_two_cases_sharing_an_id_are_refused(tmp_path: pathlib.Path) -> None:
    """A report naming a miss by id would be ambiguous, so the clash is caught at load."""
    one_case: dict[str, Any] = {
        "id": "same",
        "why": "The first of two cases that share an id.",
        "prior_messages": [],
        "live_requests": [],
        "burst": [{"sender": "alice", "text": "hello"}],
        "expected": {"kind": "chatter", "target_request_id": None, "depends_on": []},
    }

    written = tmp_path / "cases.jsonl"

    written.write_text(json.dumps(one_case) + "\n" + json.dumps(one_case) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="share the id"):
        load_cases(written)
