"""The intake eval: labelled bursts, and what the classifier made of them.

A classifier is the one part of this system that cannot be held to a table of expected outputs,
because the thing being judged is a model. So it is judged the other way round: a set of bursts
whose right answer a person decided, scored per kind, with every miss printed next to the reason the
case exists. That reason is the load-bearing field. A score tells you something broke; the "why"
tells you what the case was protecting, which is what makes a regression actionable.

This module holds the case shape and the loader. The cases themselves are data, at
``tests/intake_eval/cases.jsonl``, one JSON object per line so a diff shows which case changed.
"""

import argparse
import asyncio
import json
import os
import pathlib
import sys
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field

from chatagent.adapters.model_anthropic import AnthropicModelClient
from chatagent.domain.chat_state import ChatState, OpenQuestion
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import ClarificationAbout
from chatagent.domain.ids import (
    MessageId,
    RequestId,
    UserId,
    make_chat_id,
    make_message_id,
    make_request_id,
    make_revision,
    make_seq,
    make_user_id,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import CostClass, Request, RequestSpec, RequestState
from chatagent.intake.classifier import (
    KIND_VALUES,
    CancelCandidate,
    Clarify,
    ClassifierConfig,
    IntakeOutcome,
    build_classify_request,
    cancel_candidates_when_asked,
    parse_classify_response,
    validated,
)
from chatagent.intake.rules import (
    IntakeConfig,
    NeedsModel,
    RuleClarify,
    apply_rules,
)
from chatagent.ports.model import ModelClient, ModelError

__all__ = [
    "CLARIFY_KIND",
    "EXPECTABLE_KINDS",
    "EvalCase",
    "EvalExpectation",
    "EvalMessage",
    "EvalOpenQuestion",
    "EvalRequest",
    "ScoredCase",
    "load_cases",
    "main",
    "parse_arguments",
    "render_report",
    "run_cli",
    "score_all",
    "score_one",
    "state_for",
]

CASES_PATH = pathlib.Path("tests/intake_eval/cases.jsonl")

EVAL_CHAT_ID = make_chat_id("eval-chat")

EVAL_INSTANT = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
"""One instant for every case, so a score is a function of the cases and nothing else."""

DEFAULT_REPORT_PATH = pathlib.Path(".reports/intake-eval.md")

API_KEY_VARIABLE = "ANTHROPIC_API_KEY"

OPEN_QUESTION_TTL_SECONDS = 600.0
"""How long a case's open question has left to run, which is long enough never to be the reason."""

MIN_TEXT = 1

CLARIFY_KIND = "clarify"
"""What a clarification scores as.

``validate`` returns ``IntakeDecision | Clarify``, so a question put back to the sender is one of
the real answers intake can give, and a set that could not expect it would mark the system wrong
for doing the best available thing with a burst nobody can resolve.
"""

EXPECTABLE_KINDS = (*KIND_VALUES, CLARIFY_KIND)
"""Every answer a case may expect: the five kinds, plus a clarification."""

ANSWER_KIND = "answer"
"""The kind the rules give a burst that answers a clarifying question we asked.

An answer is referred back to the classifier in production rather than acted on, so a case whose
answer is choosing which question to cancel is scored through the model, exactly as ``decide.py``
runs it: the rules say "this is the answer", and the model says what the answer *was*."""

TARGET_BEARING_KINDS = ("amend", "cancel")
"""The kinds whose ``target_request_id`` the actor actually reads.

``decide.py`` reads a decision's target on its amend arm and its cancel arm, and nowhere else. On a
``new``, ``answer`` or ``chatter`` decision the field is inert, and it is not always empty: a reply
makes ``_resolved_target`` substitute its hint for ``none``, so a follow-up that replies to a
request comes back carrying that request as a target it does not target. Scoring that as a miss
would be measuring a promise the system does not make, and scoring it as a hit would be asserting
one. It is reported and not counted, and the known-limits note carries the trap.
"""


class EvalMessage(BaseModel):
    """One message a case delivers, either as context or as the burst being judged."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sender: str = Field(min_length=MIN_TEXT)

    text: str = Field(min_length=MIN_TEXT)

    reply_to: str | None = None


class EvalRequest(BaseModel):
    """One request already live when the burst arrives, which a decision may target."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=MIN_TEXT)

    requester: str = Field(min_length=MIN_TEXT)

    state: str = Field(min_length=MIN_TEXT)

    question: str = Field(min_length=MIN_TEXT)

    tickers: tuple[str, ...]

    cost_class: CostClass


class EvalOpenQuestion(BaseModel):
    """A clarification one member has been asked and has not answered yet.

    Without this, an ``answer`` case is unsatisfiable: the kind means answering an open question,
    and a chat with none has nothing to answer. The live run is what showed that — six of eight
    misses were ``answer`` cases whose state had an empty question table.

    ``about`` is what makes a cancel clarification a different case from any other: only a question
    about a cancel offers the classifier candidates to choose between.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    asked_of: str = Field(min_length=MIN_TEXT)

    about: ClarificationAbout = "question"


class EvalExpectation(BaseModel):
    """What a person decided the right answer is."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=MIN_TEXT)

    target_request_id: str | None = None

    depends_on: tuple[str, ...] = ()

    cancel_targets: tuple[str, ...] = ()
    """Every request the answer cancels, when the case is answering which to cancel.

    A case that names none is held to cancelling none, so a burst that should cancel nothing and
    cancels something is a miss rather than a silent pass."""


class EvalCase(BaseModel):
    """One labelled burst, with the context it arrives in and the reason it is here."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=MIN_TEXT)

    why: str = Field(min_length=MIN_TEXT)

    prior_messages: tuple[EvalMessage, ...]

    live_requests: tuple[EvalRequest, ...]

    open_question: EvalOpenQuestion | None = None

    burst: tuple[EvalMessage, ...] = Field(min_length=1)

    expected: EvalExpectation


def load_cases(path: pathlib.Path = CASES_PATH) -> tuple[EvalCase, ...]:
    """Return every case in one file, in the order it is written.

    Args:
        path: The JSON-lines file to read.

    Returns:
        The cases.

    Raises:
        ValueError: If two cases share an id, which would make a report ambiguous about which
            one missed.
    """
    text = path.read_text(encoding="utf-8")

    loaded: list[EvalCase] = []

    seen: set[str] = set()

    for one_line in text.splitlines():
        if one_line.strip() == "":
            continue

        one_case = EvalCase.model_validate(json.loads(one_line))

        if one_case.id in seen:
            duplicate_message = f"two cases share the id {one_case.id!r}"

            raise ValueError(duplicate_message)

        seen.add(one_case.id)

        loaded.append(one_case)

    return tuple(loaded)


def _one_message(
    written: EvalMessage,
    seq: int,
    origin_of: dict[str, MessageId],
) -> ChatMessage:
    """Return one case message as a domain message.

    A case says ``reply_to: "req-nvda"``, naming the **request** being replied to, because that is
    what a person reads a case by. The domain's reply points at a *message*, and the rules resolve
    it through the request's origin message, so the two are joined here rather than in the data.

    Args:
        written: What the case says.
        seq: Its arrival position.
        origin_of: Each live request's origin message, keyed by request id.

    Returns:
        The message.
    """
    replied_to: MessageId | None = None

    if written.reply_to is not None:
        replied_to = origin_of[written.reply_to]

    built = ChatMessage(
        message_id=make_message_id(f"msg-{seq}"),
        chat_id=EVAL_CHAT_ID,
        sender=make_user_id(written.sender),
        text=written.text,
        reply_to=replied_to,
        received_at=EVAL_INSTANT,
        seq=make_seq(seq),
    )

    return built


def state_for(case: EvalCase) -> tuple[ChatState, tuple[ChatMessage, ...]]:
    """Return the chat as it stands when one case's burst arrives, and that burst.

    The state is built rather than folded. A fold would need an event per message and per request,
    and the eval judges what the classifier is *shown*: the recent messages and the live request
    table. Building it directly keeps the case file readable as the source of truth.

    Each live request gets a real origin message, in the chat's history, sent by its requester and
    carrying its question. That is not decoration. The rules resolve a reply through the origin
    message, so a request whose origin is missing is a request no reply can reach, and the seven
    cases that reply to one would all have quietly tested nothing.

    Args:
        case: The case to set up.

    Returns:
        The state and the burst.
    """
    messages: dict[MessageId, ChatMessage] = {}

    requests: dict[RequestId, Request] = {}

    order: list[RequestId] = []

    origin_of: dict[str, MessageId] = {}

    seq = 0

    position = 0

    for one_written in case.live_requests:
        origin_id = make_message_id(f"origin-{position}")

        origin_message = ChatMessage(
            message_id=origin_id,
            chat_id=EVAL_CHAT_ID,
            sender=make_user_id(one_written.requester),
            text=one_written.question,
            reply_to=None,
            received_at=EVAL_INSTANT,
            seq=make_seq(seq),
        )

        messages[origin_id] = origin_message

        origin_of[one_written.id] = origin_id

        one_request = Request(
            request_id=make_request_id(one_written.id),
            chat_id=EVAL_CHAT_ID,
            requester=make_user_id(one_written.requester),
            origin_message_id=origin_id,
            seq=make_seq(position),
            revision=make_revision(1),
            spec=RequestSpec(
                question=one_written.question,
                tickers=one_written.tickers,
                as_of=EVAL_INSTANT,
                cost_class=one_written.cost_class,
            ),
            state=RequestState(one_written.state),
            depends_on=frozenset(),
            replaces=None,
            posted_revision=None,
        )

        requests[one_request.request_id] = one_request

        order.append(one_request.request_id)

        position = position + 1

        seq = seq + 1

    for one_prior in case.prior_messages:
        prior_message = _one_message(one_prior, seq, origin_of)

        messages[prior_message.message_id] = prior_message

        seq = seq + 1

    burst: list[ChatMessage] = []

    for one_burst in case.burst:
        burst_message = _one_message(one_burst, seq, origin_of)

        messages[burst_message.message_id] = burst_message

        burst.append(burst_message)

        seq = seq + 1

    open_questions: dict[UserId, OpenQuestion] = {}

    if case.open_question is not None:
        asked_of = make_user_id(case.open_question.asked_of)

        burst_ids: set[MessageId] = set()

        for one_burst_message in burst:
            burst_ids.add(one_burst_message.message_id)

        their_messages: list[MessageId] = []

        for one_id in messages:
            message_is_in_the_burst = one_id in burst_ids

            if message_is_in_the_burst:
                continue

            if messages[one_id].sender == asked_of:
                their_messages.append(one_id)

        if len(their_messages) == 0:
            no_message = f"{case.id} opens a question with {asked_of}, who said nothing before it"

            raise ValueError(no_message)

        expires_at = EVAL_INSTANT + timedelta(seconds=OPEN_QUESTION_TTL_SECONDS)

        open_questions[asked_of] = OpenQuestion(
            request_id=None,
            message_ids=tuple(their_messages),
            about=case.open_question.about,
            asked_at=EVAL_INSTANT,
            expires_at=expires_at,
        )

    built = ChatState(
        chat_id=EVAL_CHAT_ID,
        version=0,
        next_seq=make_seq(seq),
        messages=messages,
        requests=requests,
        request_order=tuple(order),
        attempts={},
        started_at={},
        results={},
        fast_takes={},
        open_questions=open_questions,
        pending_posts={},
        confirmed_posts={},
        post_requests={},
        bot_messages={},
        settled_messages=frozenset(),
        failure_reasons={},
        failed_posts={},
    )

    return (built, tuple(burst))


class ScoredCase(BaseModel):
    """What one case's classification came out as, next to what a person said it should be."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str

    expected_kind: str

    expected_target: str | None

    actual_kind: str

    actual_target: str | None

    kind_matched: bool

    target_matched: bool

    decided_by: str

    model_calls: int

    expected_cancel_targets: tuple[str, ...] = ()

    actual_cancel_targets: tuple[str, ...] = ()

    cancel_targets_matched: bool = True


def _outcome_kind(outcome: IntakeOutcome) -> tuple[str, str | None]:
    """Return one outcome's kind and target, with a clarification counted as its own kind.

    A clarification is not one of the five kinds, and folding it into "chatter" would hide the
    commonest way intake declines to guess. It is reported as ``clarify`` so a confusion table
    shows it as the distinct answer it is.

    Args:
        outcome: What intake concluded.

    Returns:
        The kind and the target it names.
    """
    if isinstance(outcome, Clarify):
        return (CLARIFY_KIND, None)

    return (outcome.kind, outcome.target_request_id)


def _answer_goes_back_to_the_model(
    decision: IntakeDecision, candidates: tuple[CancelCandidate, ...]
) -> bool:
    """Report whether a rule-decided answer is one production hands back to the classifier.

    ``decide.py`` records the answer and then runs intake again over it, so an answer that is
    choosing which question to cancel is the model's call and not the rules'. Only that answer is
    referred here: an answer with no candidates reaches the model in production too, but with
    nothing new to say, and scoring it twice would move cases this part is not about.

    Args:
        decision: What the rules concluded.
        candidates: The questions the sender was asked to choose between.

    Returns:
        True when the model has to be asked what the answer was.
    """
    decision_is_an_answer = decision.kind == ANSWER_KIND

    candidate_count = len(candidates)

    answer_chooses_a_cancel = decision_is_an_answer and candidate_count > 0

    return answer_chooses_a_cancel


def _scored(
    case: EvalCase,
    *,
    actual_kind: str,
    actual_target: str | None,
    actual_cancel_targets: tuple[str, ...],
    decided_by: str,
    calls: int,
) -> ScoredCase:
    """Return one case's score, with every match rule applied in one place.

    Args:
        case: The labelled burst.
        actual_kind: The kind intake answered with.
        actual_target: The request it named, which only some kinds carry.
        actual_cancel_targets: Every request it cancels.
        decided_by: Whether the rules or the model settled it.
        calls: How many model calls were spent.

    Returns:
        The score.
    """
    kind_matched = actual_kind == case.expected.kind

    target_is_meaningful = case.expected.kind in TARGET_BEARING_KINDS

    target_matched = True

    if target_is_meaningful:
        target_matched = actual_target == case.expected.target_request_id

    expected_cancel_targets = case.expected.cancel_targets

    cancel_targets_matched = actual_cancel_targets == expected_cancel_targets

    scored = ScoredCase(
        case_id=case.id,
        expected_kind=case.expected.kind,
        expected_target=case.expected.target_request_id,
        actual_kind=actual_kind,
        actual_target=actual_target,
        kind_matched=kind_matched,
        target_matched=target_matched,
        decided_by=decided_by,
        model_calls=calls,
        expected_cancel_targets=expected_cancel_targets,
        actual_cancel_targets=actual_cancel_targets,
        cancel_targets_matched=cancel_targets_matched,
    )

    return scored


async def _scored_by_the_model(
    case: EvalCase,
    model: ModelClient,
    config: ClassifierConfig,
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    candidates: tuple[CancelCandidate, ...],
    hint: RequestId | None,
) -> ScoredCase:
    """Return one case's score, asking the model the way production asks it.

    Args:
        case: The labelled burst.
        model: Where the classification comes from.
        config: The classifier's tunables.
        state: The chat the burst arrives in.
        burst: The messages being classified.
        candidates: The questions the sender was asked to choose between, if any.
        hint: The request a reply or an open question resolved to, or None.

    Returns:
        The score.
    """
    request = build_classify_request(state, burst, config, candidates)

    response = await model.create(request)

    raw = parse_classify_response(response)

    validated_burst = validated(raw, state, burst, hint, candidates)

    actual_kind, actual_target = _outcome_kind(validated_burst.outcome)

    actual_cancel_targets = tuple(validated_burst.cancel_targets)

    scored = _scored(
        case,
        actual_kind=actual_kind,
        actual_target=actual_target,
        actual_cancel_targets=actual_cancel_targets,
        decided_by="model",
        calls=1,
    )

    return scored


async def score_one(
    case: EvalCase,
    model: ModelClient,
    config: ClassifierConfig,
) -> ScoredCase:
    """Return one case's score, going through the rules first and the model only if they defer.

    The rules are not bypassed. A burst the rules decide is a burst the model never sees in
    production, so scoring it through the model would measure something the system does not do.
    A question the rules put back is one of those: it scores as ``clarify`` and spends no call.

    The one answer that does go to the model is the one choosing which question to cancel, because
    that is what production does with it: the rules say the burst is an answer, and the classifier
    is then asked which of the sender's own questions the answer picked.

    Args:
        case: The labelled burst.
        model: Where a classification comes from when the rules defer.
        config: The classifier's tunables.

    Returns:
        The score.
    """
    state, burst = state_for(case)

    rule_outcome = apply_rules(state, burst, IntakeConfig())

    candidates = cancel_candidates_when_asked(state, burst)

    if isinstance(rule_outcome, NeedsModel):
        referred = await _scored_by_the_model(
            case, model, config, state, burst, candidates, rule_outcome.target_hint
        )

        return referred

    if isinstance(rule_outcome, RuleClarify):
        asked = _scored(
            case,
            actual_kind=CLARIFY_KIND,
            actual_target=None,
            actual_cancel_targets=(),
            decided_by="rule",
            calls=0,
        )

        return asked

    answer_is_referred = _answer_goes_back_to_the_model(rule_outcome.decision, candidates)

    if answer_is_referred:
        answered = await _scored_by_the_model(
            case,
            model,
            config,
            state,
            burst,
            candidates,
            rule_outcome.decision.target_request_id,
        )

        return answered

    actual_kind, actual_target = _outcome_kind(rule_outcome.decision)

    settled = _scored(
        case,
        actual_kind=actual_kind,
        actual_target=actual_target,
        actual_cancel_targets=(),
        decided_by="rule",
        calls=0,
    )

    return settled


def render_report(scored: tuple[ScoredCase, ...], cases: tuple[EvalCase, ...], label: str) -> str:
    """Return the eval report, with every miss printed next to the reason its case exists.

    Args:
        scored: Every case's score.
        cases: The cases, for their reasons.
        label: What this run was, which goes in the heading.

    Returns:
        The report, as markdown.
    """
    why_of: dict[str, str] = {}

    for one_case in cases:
        why_of[one_case.id] = one_case.why

    total = len(scored)

    kind_hits = 0

    target_hits = 0

    cancel_cases = 0

    cancel_hits = 0

    calls = 0

    by_rule = 0

    per_kind_total: dict[str, int] = {}

    per_kind_hits: dict[str, int] = {}

    confusion: dict[tuple[str, str], int] = {}

    misses: list[ScoredCase] = []

    for one in scored:
        if one.kind_matched:
            kind_hits = kind_hits + 1

        if one.target_matched:
            target_hits = target_hits + 1

        case_names_a_cancel = len(one.expected_cancel_targets) > 0

        if case_names_a_cancel:
            cancel_cases = cancel_cases + 1

            if one.cancel_targets_matched:
                cancel_hits = cancel_hits + 1

        calls = calls + one.model_calls

        if one.decided_by == "rule":
            by_rule = by_rule + 1

        per_kind_total[one.expected_kind] = per_kind_total.get(one.expected_kind, 0) + 1

        if one.kind_matched:
            per_kind_hits[one.expected_kind] = per_kind_hits.get(one.expected_kind, 0) + 1

        pair = (one.expected_kind, one.actual_kind)

        confusion[pair] = confusion.get(pair, 0) + 1

        if not one.kind_matched or not one.target_matched or not one.cancel_targets_matched:
            misses.append(one)

    lines: list[str] = []

    lines.append(f"# Intake eval \u2014 {label}")

    lines.append("")

    lines.append(f"- Cases: {total}")

    lines.append(f"- Kind correct: {kind_hits}/{total} ({_percent(kind_hits, total)})")

    lines.append(
        f"- Target correct, over the kinds that carry one: {target_hits}/{total} "
        f"({_percent(target_hits, total)})"
    )

    lines.append(
        f"- Cancel targets correct, over the cases that name one: {cancel_hits}/{cancel_cases} "
        f"({_percent(cancel_hits, cancel_cases)})"
    )

    lines.append(f"- Decided by the rules, with no model call: {by_rule}/{total}")

    lines.append(f"- Model calls spent: {calls}")

    lines.append("")

    lines.append("## Per expected kind")

    lines.append("")

    lines.append("| kind | correct | of | % |")

    lines.append("| --- | --- | --- | --- |")

    for one_kind in sorted(per_kind_total):
        hits = per_kind_hits.get(one_kind, 0)

        of = per_kind_total[one_kind]

        lines.append(f"| {one_kind} | {hits} | {of} | {_percent(hits, of)} |")

    lines.append("")

    lines.append("## Confusion, expected against actual")

    lines.append("")

    lines.append("| expected | actual | cases |")

    lines.append("| --- | --- | --- |")

    for one_pair in sorted(confusion):
        expected_kind, actual_kind = one_pair

        marker = ""

        if expected_kind != actual_kind:
            marker = " \u2190"

        lines.append(f"| {expected_kind} | {actual_kind}{marker} | {confusion[one_pair]} |")

    lines.append("")

    lines.append("## Misses")

    lines.append("")

    if len(misses) == 0:
        lines.append("None.")

    for one_miss in misses:
        lines.append(f"### {one_miss.case_id}")

        lines.append("")

        lines.append(f"- Why the case exists: {why_of[one_miss.case_id]}")

        lines.append(
            f"- Expected `{one_miss.expected_kind}` target `{one_miss.expected_target}`, "
            f"got `{one_miss.actual_kind}` target `{one_miss.actual_target}`, "
            f"decided by the {one_miss.decided_by}s."
        )

        if not one_miss.cancel_targets_matched:
            lines.append(
                f"- Expected to cancel `{one_miss.expected_cancel_targets}`, "
                f"cancelled `{one_miss.actual_cancel_targets}`."
            )

        lines.append("")

    report = "\n".join(lines) + "\n"

    return report


def _percent(part: int, whole: int) -> str:
    """Return one share as a percentage, to one decimal.

    Args:
        part: The numerator.
        whole: The denominator, which may be nought.

    Returns:
        The percentage, or a dash when there is nothing to divide.
    """
    if whole == 0:
        return "-"

    share = 100.0 * part / whole

    rendered = f"{share:.1f}%"

    return rendered


async def score_all(
    cases: tuple[EvalCase, ...],
    model: ModelClient,
    config: ClassifierConfig,
) -> tuple[tuple[ScoredCase, ...], tuple[str, ...]]:
    """Score every case in order, keeping going past one that fails outright.

    A provider timeout is a fact about one run rather than a verdict on a case, so it is collected
    and reported instead of ending the eval. A run that stopped at the first timeout would throw
    away the fifty cases after it.

    Args:
        cases: The set to score.
        model: Where a classification comes from.
        config: The classifier's tunables.

    Returns:
        The scores, and one line per case that could not be scored at all.
    """
    scored: list[ScoredCase] = []

    unscored: list[str] = []

    for one_case in cases:
        try:
            one_scored = await score_one(one_case, model, config)
        except ModelError as problem:
            unscored.append(f"{one_case.id}: {type(problem).__name__}: {problem}")

            continue

        scored.append(one_scored)

    return (tuple(scored), tuple(unscored))


def parse_arguments(argv: tuple[str, ...]) -> argparse.Namespace:
    """Return the options one invocation was given.

    Args:
        argv: The arguments, without the program name.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(
        prog="eval-intake",
        description="Score the intake eval set against a real classifier.",
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="call the real provider, which spends money. Required: there is no offline mode here.",
    )

    parser.add_argument(
        "--model",
        default="",
        help="the model to classify with, or empty for the classifier's own default.",
    )

    parser.add_argument(
        "--out",
        default=str(DEFAULT_REPORT_PATH),
        help="where to write the report.",
    )

    parsed = parser.parse_args(list(argv))

    return parsed


async def score_from_options(options: argparse.Namespace) -> tuple[str, str]:
    """Score the set against the real provider and return the report and a summary line.

    Args:
        options: The parsed command line.

    Returns:
        The report, and the line to print.
    """
    api_key = os.environ.get(API_KEY_VARIABLE, "")

    config = ClassifierConfig()

    if options.model != "":
        config = ClassifierConfig(model=options.model)

    cases = load_cases()

    client = AnthropicModelClient(api_key=api_key)

    scored, unscored = await score_all(cases, client, config)

    report = render_report(scored, cases, f"live, {config.model}")

    hits = 0

    for one in scored:
        if one.kind_matched and one.target_matched and one.cancel_targets_matched:
            hits = hits + 1

    summary = f"scored {len(scored)}/{len(cases)} cases, {hits} fully correct"

    for one_line in unscored:
        summary = summary + f"\n  not scored: {one_line}"

    return (report, summary)


def run_cli(argv: tuple[str, ...]) -> int:
    """Score the set and write the report, or explain why nothing ran.

    Offline scoring is deliberately not here. A model answering each case with the case's own label
    tests the machinery and judges nothing, which belongs in the gate rather than in a command
    somebody might mistake for a score. ``--live`` is required so that no run spends money by
    accident.

    Args:
        argv: The arguments, without the program name.

    Returns:
        The exit status.
    """
    options = parse_arguments(argv)

    if not options.live:
        print("eval-intake scores against the real provider, so it needs --live.")

        print("The offline run is a test: uv run pytest tests/intake_eval")

        return 2

    api_key = os.environ.get(API_KEY_VARIABLE, "")

    if api_key == "":
        print(f"{API_KEY_VARIABLE} is not set, so there is nothing to call.")

        return 2

    report, summary = asyncio.run(score_from_options(options))

    written = pathlib.Path(options.out)

    written.write_text(report, encoding="utf-8")

    print(summary)

    print(f"report written to {written}")

    return 0


def main() -> int:
    """Run the eval from a terminal.

    Returns:
        The exit status.
    """
    argv = tuple(sys.argv[1:])

    status = run_cli(argv)

    return status
