"""The eval run offline, against a model that answers every case the way the label says.

This is the plumbing test. It builds each case's state, puts it through the rules, and where the
rules defer, hands the model a scripted answer that already matches the label. So anything that
misses is a defect in the machinery rather than in a model's judgement: a state built wrong, a
reply that does not resolve, a request the classifier renders badly, a parse that loses a field, or
a validator that overrides an answer the label says is right.

It also catches the one thing a live run cannot. Where the **rules** decide a case, the model is
never called, so a rule that disagrees with the label shows up here as a miss that no amount of
prompt work would fix.
"""

import json

import pytest

from chatagent.cli.eval_intake import (
    CLARIFY_KIND,
    ScoredCase,
    load_cases,
    render_report,
    score_one,
)
from chatagent.intake.classifier import CLASSIFY_TOOL_NAME, ClassifierConfig
from chatagent.ports.model import ModelRequest, ModelResponse, ToolUseBlock

SCRIPTED_INPUT_TOKENS = 100

SCRIPTED_OUTPUT_TOKENS = 20


class LabelAnsweringModel:
    """A model client that answers with one case's label, whatever it is asked."""

    def __init__(
        self,
        kind: str,
        target: str | None,
        question: str,
        depends_on: tuple[str, ...],
        confidence: str = "high",
    ):
        """Hold the answer this model will give.

        Args:
            kind: The kind the label says.
            target: The request the label says is targeted.
            question: Text to stand in as the standalone question.
            depends_on: The requests the label says this one waits on.
            confidence: How sure the model claims to be, which is what decides whether an
                ambiguous target becomes a question rather than a guess.
        """
        self._kind = kind

        self._target = target

        self._question = question

        self._depends_on = depends_on

        self._confidence = confidence

        self.requests: list[ModelRequest] = []

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Return the label as though a model had chosen it.

        Args:
            request: The classification request, which is recorded and otherwise unused.

        Returns:
            A tool call carrying the label.
        """
        self.requests.append(request)

        chosen: dict[str, object] = {
            "kind": self._kind,
            "target_request_id": self._target,
            "standalone_question": self._question,
            "tickers": [],
            "depends_on": list(self._depends_on),
            "cost_class": "quick",
            "confidence": self._confidence,
        }

        if self._target is None:
            chosen["target_request_id"] = "none"

        answered = ModelResponse(
            stop_reason="tool_use",
            content=(
                ToolUseBlock(
                    id="tool-1", name=CLASSIFY_TOOL_NAME, input=json.loads(json.dumps(chosen))
                ),
            ),
            input_tokens=SCRIPTED_INPUT_TOKENS,
            output_tokens=SCRIPTED_OUTPUT_TOKENS,
        )

        return answered


@pytest.mark.anyio
async def test_the_whole_set_scores_perfectly_against_its_own_labels() -> None:
    """Every case has to come back as its label, or the machinery is losing something.

    A miss here is never a judgement call. The model is handing back the label verbatim, so a
    mismatch means the rules decided against the label, or a step between the case file and the
    decision dropped or changed a field.

    A case expecting a clarification is the one that cannot be scripted directly, because
    ``clarify`` is not a kind a model can choose. It is scripted as the answer that produces one:
    an amendment, naming no target, at **low** confidence. The confidence is the load-bearing
    part: ``validate`` only turns an ambiguous target into a question when the model admits to
    being unsure, and at high confidence the same answer is demoted to a new request instead.
    """
    cases = load_cases()

    config = ClassifierConfig()

    scored: list[ScoredCase] = []

    for one_case in cases:
        scripted_kind = one_case.expected.kind

        scripted_confidence = "high"

        if scripted_kind == CLARIFY_KIND:
            scripted_kind = "amend"

            scripted_confidence = "low"

        model = LabelAnsweringModel(
            kind=scripted_kind,
            target=one_case.expected.target_request_id,
            question=one_case.burst[-1].text,
            depends_on=one_case.expected.depends_on,
            confidence=scripted_confidence,
        )

        one_scored = await score_one(one_case, model, config)

        scored.append(one_scored)

    failures: list[str] = []

    for one in scored:
        if not one.kind_matched or not one.target_matched:
            failures.append(
                f"{one.case_id}: expected {one.expected_kind}/{one.expected_target}, "
                f"got {one.actual_kind}/{one.actual_target} by the {one.decided_by}s"
            )

    assert failures == [], "\n".join(failures)


@pytest.mark.anyio
async def test_a_case_the_rules_decide_never_reaches_the_model() -> None:
    """An exact stop phrase is the rules' own business, and spending a call on it would be waste."""
    cases = load_cases()

    never_mind = None

    for one_case in cases:
        if one_case.id == "cancel-never-mind":
            never_mind = one_case

    assert never_mind is not None

    model = LabelAnsweringModel("cancel", "req-nvda", "never mind", ())

    scored = await score_one(never_mind, model, ClassifierConfig())

    assert scored.decided_by == "rule"

    assert scored.model_calls == 0

    assert model.requests == []


@pytest.mark.anyio
async def test_the_report_names_every_miss_with_the_reason_its_case_exists() -> None:
    """A score alone is not actionable; the reason is what says what broke."""
    cases = load_cases()

    one_case = cases[0]

    wrong = ScoredCase(
        case_id=one_case.id,
        expected_kind="new",
        expected_target=None,
        actual_kind="chatter",
        actual_target=None,
        kind_matched=False,
        target_matched=True,
        decided_by="model",
        model_calls=1,
    )

    report = render_report((wrong,), cases, "a test")

    assert one_case.why in report

    assert "## Misses" in report

    assert "new | chatter" in report


@pytest.mark.anyio
async def test_a_reply_puts_an_inert_target_on_a_follow_up() -> None:
    """A `new` decision can come back carrying a target, and nothing reads it.

    ``_resolved_target`` substitutes a reply's hint for the string ``none``, which is what keeps an
    amendment by reply from losing its target. The substitution is not conditioned on the kind, so
    a follow-up that replies to a request is handed that request as a target. ``decide.py`` reads a
    target only on its amend and cancel arms, so today the field is inert there.

    This test pins the behaviour rather than endorsing it. If a future arm starts reading a target
    on a `new` decision, it will read a reply-derived value meaning "related to" rather than
    "targets", and this test is what will say so.
    """
    cases = load_cases()

    follow_up = None

    for one_case in cases:
        if one_case.id == "follow-up-by-reply":
            follow_up = one_case

    assert follow_up is not None

    assert follow_up.expected.kind == "new"

    assert follow_up.expected.target_request_id is None

    model = LabelAnsweringModel("new", None, "now compare that with SPY", ("req-nvda",))

    scored = await score_one(follow_up, model, ClassifierConfig())

    assert scored.actual_kind == "new"

    assert scored.actual_target == "req-nvda"

    assert scored.target_matched is True
