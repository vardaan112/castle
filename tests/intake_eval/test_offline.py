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
    EvalCase,
    ScoredCase,
    load_cases,
    render_report,
    score_one,
)
from chatagent.intake.classifier import (
    CANCEL_CANDIDATE_HEADER,
    CANCEL_TARGETS_PROPERTY,
    CLASSIFY_TOOL_NAME,
    ClassifierConfig,
)
from chatagent.ports.model import ModelRequest, ModelResponse, TextBlock, ToolUseBlock

SCRIPTED_INPUT_TOKENS = 100

SCRIPTED_OUTPUT_TOKENS = 20


def offers_cancel_targets(request: ModelRequest) -> bool:
    """Report whether the classify tool in one request asks for cancel targets at all."""
    for one_tool in request.tools:
        schema = one_tool.input_schema

        schema_is_an_object = isinstance(schema, dict)

        if not schema_is_an_object:
            continue

        properties = schema.get("properties")

        properties_is_an_object = isinstance(properties, dict)

        if not properties_is_an_object:
            continue

        if CANCEL_TARGETS_PROPERTY in properties:
            return True

    return False


def user_text_of(request: ModelRequest) -> str:
    """Return the user turn of one request, which is what the model is shown."""
    collected: list[str] = []

    for one_message in request.messages:
        for one_block in one_message.content:
            if isinstance(one_block, TextBlock):
                collected.append(one_block.text)

    joined = "\n".join(collected)

    return joined


def case_called(cases: tuple[EvalCase, ...], case_id: str) -> EvalCase:
    """Return the one case with this id, failing the test when the set has lost it."""
    for one_case in cases:
        if one_case.id == case_id:
            return one_case

    raise AssertionError(f"the set carries no case called {case_id!r}")


class LabelAnsweringModel:
    """A model client that answers with one case's label, whatever it is asked."""

    def __init__(
        self,
        kind: str,
        target: str | None,
        question: str,
        depends_on: tuple[str, ...],
        confidence: str = "high",
        cancel_targets: tuple[str, ...] = (),
    ):
        """Hold the answer this model will give.

        Args:
            kind: The kind the label says.
            target: The request the label says is targeted.
            question: Text to stand in as the standalone question.
            depends_on: The requests the label says this one waits on.
            confidence: How sure the model claims to be, which is what decides whether an
                ambiguous target becomes a question rather than a guess.
            cancel_targets: The requests the label says the answer cancels, sent only when the
                schema offered the field, exactly as a model honouring it would.
        """
        self._kind = kind

        self._target = target

        self._question = question

        self._depends_on = depends_on

        self._confidence = confidence

        self._cancel_targets = cancel_targets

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

        if offers_cancel_targets(request):
            chosen[CANCEL_TARGETS_PROPERTY] = list(self._cancel_targets)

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
            cancel_targets=one_case.expected.cancel_targets,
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


@pytest.mark.anyio
async def test_an_answer_choosing_which_question_to_cancel_is_asked_of_the_model() -> None:
    """The bug this field exists for: the answer must cancel the question, not re-ask it.

    The rules call the burst an answer, so without the referral the model is never asked what the
    answer *was*, and "the NVDA one" becomes a brand new NVDA request while both originals run on.
    """
    cases = load_cases()

    by_ticker = case_called(cases, "cancel-answer-by-ticker")

    model = LabelAnsweringModel(
        kind="cancel",
        target="req-nvda",
        question="",
        depends_on=(),
        cancel_targets=("req-nvda",),
    )

    scored = await score_one(by_ticker, model, ClassifierConfig())

    assert scored.decided_by == "model"

    assert scored.model_calls == 1

    assert scored.actual_kind == "cancel"

    assert scored.actual_target == "req-nvda"

    assert scored.actual_cancel_targets == ("req-nvda",)

    assert scored.cancel_targets_matched is True


@pytest.mark.anyio
async def test_the_call_that_asks_carries_the_candidates_and_nothing_else_does() -> None:
    """The candidates are the whole mechanism, so the block and the field are both pinned."""
    cases = load_cases()

    by_ticker = case_called(cases, "cancel-answer-by-ticker")

    model = LabelAnsweringModel(
        kind="cancel",
        target="req-nvda",
        question="",
        depends_on=(),
        cancel_targets=("req-nvda",),
    )

    await score_one(by_ticker, model, ClassifierConfig())

    asked = model.requests[0]

    assert offers_cancel_targets(asked) is True

    shown = user_text_of(asked)

    assert CANCEL_CANDIDATE_HEADER in shown

    assert "req-nvda" in shown

    assert "req-qqq" in shown

    plain = case_called(cases, "new-while-another-runs")

    other_model = LabelAnsweringModel(kind="new", target=None, question="x", depends_on=())

    await score_one(plain, other_model, ClassifierConfig())

    assert offers_cancel_targets(other_model.requests[0]) is False

    assert CANCEL_CANDIDATE_HEADER not in user_text_of(other_model.requests[0])


@pytest.mark.anyio
async def test_one_word_can_cancel_both_questions() -> None:
    """ "both" is why the answer is a list: a single target would carry out half of it."""
    cases = load_cases()

    both = case_called(cases, "cancel-answer-both")

    model = LabelAnsweringModel(
        kind="cancel",
        target="req-nvda",
        question="",
        depends_on=(),
        cancel_targets=("req-nvda", "req-qqq"),
    )

    scored = await score_one(both, model, ClassifierConfig())

    assert scored.actual_cancel_targets == ("req-nvda", "req-qqq")

    assert scored.actual_target == "req-nvda"


@pytest.mark.anyio
async def test_an_invented_id_cancels_nothing_and_falls_back() -> None:
    """A model that answers with an id nobody offered must not reach a cancel at all."""
    cases = load_cases()

    by_ticker = case_called(cases, "cancel-answer-by-ticker")

    model = LabelAnsweringModel(
        kind="cancel",
        target="req-nvda",
        question="the NVDA one",
        depends_on=(),
        cancel_targets=("req-invented",),
    )

    scored = await score_one(by_ticker, model, ClassifierConfig())

    assert scored.actual_kind == "new"

    assert scored.actual_cancel_targets == ()

    assert scored.cancel_targets_matched is False


@pytest.mark.anyio
async def test_an_ordinary_clarification_is_still_the_rules_own_business() -> None:
    """Only a cancel clarification is referred, so an ordinary answer still spends no call."""
    cases = load_cases()

    plain = case_called(cases, "answer-plain")

    model = LabelAnsweringModel(kind="answer", target=None, question="", depends_on=())

    scored = await score_one(plain, model, ClassifierConfig())

    assert scored.decided_by == "rule"

    assert scored.model_calls == 0

    assert model.requests == []


def test_the_report_counts_the_cancel_answers_and_names_the_ones_that_differ() -> None:
    """A cancel that carried out half of what was asked has to read as a miss, with both lists."""
    cases = load_cases()

    both = case_called(cases, "cancel-answer-both")

    half_done = ScoredCase(
        case_id=both.id,
        expected_kind="cancel",
        expected_target="req-nvda",
        actual_kind="cancel",
        actual_target="req-nvda",
        kind_matched=True,
        target_matched=True,
        decided_by="model",
        model_calls=1,
        expected_cancel_targets=("req-nvda", "req-qqq"),
        actual_cancel_targets=("req-nvda",),
        cancel_targets_matched=False,
    )

    report = render_report((half_done,), cases, "a test")

    assert "- Cancel targets correct, over the cases that name one: 0/1 (0.0%)" in report

    assert "Expected to cancel `('req-nvda', 'req-qqq')`, cancelled `('req-nvda',)`." in report

    assert both.why in report


def test_the_report_counts_a_cancel_answer_that_was_carried_out_whole() -> None:
    """The same line has to read as a pass, or a clean run would look like a broken one."""
    cases = load_cases()

    both = case_called(cases, "cancel-answer-both")

    done = ScoredCase(
        case_id=both.id,
        expected_kind="cancel",
        expected_target="req-nvda",
        actual_kind="cancel",
        actual_target="req-nvda",
        kind_matched=True,
        target_matched=True,
        decided_by="model",
        model_calls=1,
        expected_cancel_targets=("req-nvda", "req-qqq"),
        actual_cancel_targets=("req-nvda", "req-qqq"),
        cancel_targets_matched=True,
    )

    report = render_report((done,), cases, "a test")

    assert "- Cancel targets correct, over the cases that name one: 1/1 (100.0%)" in report

    assert "Expected to cancel" not in report
