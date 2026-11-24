"""The IntakeDecision model, the full classifier output for one burst of messages.

A decision is what intake concluded, not what the actor then did about it: it carries the kind of
message the burst was, the request it points at, the standalone rewrite of the question, and the
classifier's own confidence. Validation here is shape only. The rules that turn a low-confidence
amend into a new request belong to intake, which a later part builds, because they need the live
request table to decide.

``tickers`` and ``cost_class`` reuse the constraints ``RequestSpec`` already carries: the
constants are imported and the uniqueness rule is the same shared function, not a second copy, so
a decision cannot accept a ticker a spec would reject.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chatagent.domain.fields import RequestIdField
from chatagent.domain.requests import (
    MAX_TICKERS,
    MIN_QUESTION_LENGTH,
    CostClass,
    Ticker,
    check_tickers_are_unique,
)

__all__ = [
    "KINDS_REQUIRING_A_QUESTION",
    "MAX_STANDALONE_QUESTION_LENGTH",
    "MIN_REQUIRED_STANDALONE_QUESTION_LENGTH",
    "MIN_STANDALONE_QUESTION_LENGTH",
    "Confidence",
    "IntakeDecision",
    "IntakeKind",
]

MIN_STANDALONE_QUESTION_LENGTH = 0

MIN_REQUIRED_STANDALONE_QUESTION_LENGTH = MIN_QUESTION_LENGTH

MAX_STANDALONE_QUESTION_LENGTH = 2000

IntakeKind = Literal["new", "amend", "cancel", "answer", "chatter"]

Confidence = Literal["high", "low"]

KINDS_REQUIRING_A_QUESTION: frozenset[IntakeKind] = frozenset(["new", "amend"])


class IntakeDecision(BaseModel):
    """What the intake rules or the classifier concluded about one burst of messages.

    The question is required for the two kinds that produce work: a ``new`` request and an
    ``amend`` both become a ``RequestSpec``, whose ``question`` has a one-character floor, so a
    decision with an empty question could not be carried out. For ``cancel``, ``answer`` and
    ``chatter`` it stays optional, because such a burst asks nothing and intake reports what it
    saw rather than inventing text to fill the field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: IntakeKind

    target_request_id: RequestIdField | None

    standalone_question: str = Field(
        min_length=MIN_STANDALONE_QUESTION_LENGTH,
        max_length=MAX_STANDALONE_QUESTION_LENGTH,
    )

    tickers: tuple[Ticker, ...] = Field(max_length=MAX_TICKERS)

    depends_on: frozenset[RequestIdField]

    cost_class: CostClass

    confidence: Confidence

    @model_validator(mode="after")
    def check_tickers_are_unique(self) -> "IntakeDecision":
        """Reject a decision that names the same ticker twice.

        Returns:
            The validated decision.

        Raises:
            ValueError: If tickers holds a duplicate.
        """
        check_tickers_are_unique(self.tickers)

        return self

    @model_validator(mode="after")
    def check_question_is_present_when_the_kind_needs_one(self) -> "IntakeDecision":
        """Reject a ``new`` or ``amend`` decision that carries no standalone question.

        Emptiness is measured in characters only: a question of one space passes, because
        trimming is a rule about text quality that intake has not been given.

        Returns:
            The validated decision.

        Raises:
            ValueError: If kind is new or amend and standalone_question is empty.
        """
        kind_needs_a_question = self.kind in KINDS_REQUIRING_A_QUESTION

        if not kind_needs_a_question:
            return self

        question_length = len(self.standalone_question)

        if question_length < MIN_REQUIRED_STANDALONE_QUESTION_LENGTH:
            missing_message = (
                f"standalone_question must not be empty when kind is {self.kind}, "
                f"got {question_length} characters"
            )

            raise ValueError(missing_message)

        return self
