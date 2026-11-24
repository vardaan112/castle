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
from chatagent.domain.requests import MAX_TICKERS, CostClass, Ticker, check_tickers_are_unique

__all__ = [
    "MAX_STANDALONE_QUESTION_LENGTH",
    "MIN_STANDALONE_QUESTION_LENGTH",
    "Confidence",
    "IntakeDecision",
    "IntakeKind",
]

MIN_STANDALONE_QUESTION_LENGTH = 0

MAX_STANDALONE_QUESTION_LENGTH = 2000

IntakeKind = Literal["new", "amend", "cancel", "answer", "chatter"]

Confidence = Literal["high", "low"]


class IntakeDecision(BaseModel):
    """What the intake rules or the classifier concluded about one burst of messages.

    The question is allowed to be empty because a ``chatter`` or ``cancel`` burst asks nothing:
    intake reports what it saw rather than inventing text to fill the field.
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
