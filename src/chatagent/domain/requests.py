"""The RequestState enum, RequestSpec and Request models.

These models validate the shape of a request, not its history: a POSTED request carries the
revision it was posted at, and no other state carries one at all. The rule that a request may
change until it is posted and never after is a property of the transitions between states, which
the state machine enforces in a later part.
"""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from chatagent.domain.fields import (
    ChatIdField,
    MessageIdField,
    RequestIdField,
    RevisionField,
    SeqField,
    UserIdField,
    UtcDatetime,
    WorkerIdField,
)
from chatagent.domain.ids import RequestId

__all__ = [
    "MAX_QUESTION_LENGTH",
    "MAX_TICKERS",
    "MIN_QUESTION_LENGTH",
    "TERMINAL_STATES",
    "TICKER_PATTERN",
    "CostClass",
    "Request",
    "RequestSpec",
    "RequestState",
    "Ticker",
    "check_tickers_are_unique",
    "is_terminal",
]

MIN_QUESTION_LENGTH = 1

MAX_QUESTION_LENGTH = 2000

MAX_TICKERS = 10

TICKER_PATTERN = r"^[A-Z][A-Z0-9.\-]{0,9}$"

CostClass = Literal["quick", "medium", "deep"]

Ticker = Annotated[str, StringConstraints(pattern=TICKER_PATTERN)]


def check_tickers_are_unique(tickers: tuple[str, ...]) -> None:
    """Raise when a ticker tuple names the same ticker twice.

    Shared by every model that carries tickers, so the rule cannot drift between them.

    Args:
        tickers: The tickers to check, in the order they were given.

    Raises:
        ValueError: If any ticker appears more than once.
    """
    seen_tickers: list[str] = []

    for one_ticker in tickers:
        if one_ticker in seen_tickers:
            duplicate_message = f"tickers must not repeat, got {one_ticker} twice"

            raise ValueError(duplicate_message)

        seen_tickers.append(one_ticker)


class RequestState(StrEnum):
    """Every state a request can occupy, as spec section 4 defines them."""

    WAITING = "WAITING"

    QUEUED = "QUEUED"

    RUNNING = "RUNNING"

    READY = "READY"

    POSTED = "POSTED"

    CANCELLED = "CANCELLED"

    FAILED = "FAILED"


TERMINAL_STATES = frozenset([RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED])


def is_terminal(state: RequestState) -> bool:
    """Report whether a state is terminal, so no further transition is legal."""
    state_is_terminal = state in TERMINAL_STATES

    return state_is_terminal


class RequestSpec(BaseModel):
    """What a request asks for, frozen to a point in time so an amended rerun sees the same data."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=MIN_QUESTION_LENGTH, max_length=MAX_QUESTION_LENGTH)

    tickers: tuple[Ticker, ...] = Field(max_length=MAX_TICKERS)

    as_of: UtcDatetime

    cost_class: CostClass

    @model_validator(mode="after")
    def check_tickers_are_unique(self) -> "RequestSpec":
        """Reject a spec that names the same ticker twice.

        Returns:
            The validated spec.

        Raises:
            ValueError: If tickers holds a duplicate.
        """
        check_tickers_are_unique(self.tickers)

        return self


class Request(BaseModel):
    """One question the bot is answering, with its arrival order, revision and live workers.

    ``active_workers`` holds the workers the log says are still working on this request, which
    is what tells a live worker's report apart from the report of one that lost its race. A
    hedged pair puts two workers here at once. The state machine keeps the set non-empty only
    while the request is RUNNING, but that is a rule about moves between states rather than
    about one request's shape, so this model does not enforce it: a request built directly may
    carry any set, which is what makes the state machine's guards about it testable.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField

    chat_id: ChatIdField

    requester: UserIdField

    origin_message_id: MessageIdField

    seq: SeqField

    revision: RevisionField

    spec: RequestSpec

    state: RequestState

    active_workers: frozenset[WorkerIdField] = frozenset()

    depends_on: frozenset[RequestIdField]

    replaces: RequestIdField | None

    posted_revision: RevisionField | None

    @model_validator(mode="after")
    def check_request_does_not_reference_itself(self) -> "Request":
        """Reject a request that depends on or replaces itself.

        Returns:
            The validated request.

        Raises:
            ValueError: If request_id appears in depends_on or in replaces.
        """
        own_id: RequestId = self.request_id

        if own_id in self.depends_on:
            depends_message = "depends_on must not contain request_id"

            raise ValueError(depends_message)

        if self.replaces == own_id:
            replaces_message = "replaces must not equal request_id"

            raise ValueError(replaces_message)

        return self

    @model_validator(mode="after")
    def check_posted_revision_matches_state(self) -> "Request":
        """Reject a posted revision that does not agree with the state.

        Returns:
            The validated request.

        Raises:
            ValueError: If posted_revision is set for a state other than POSTED, is missing for
                POSTED, or does not equal revision.
        """
        state_is_posted = self.state == RequestState.POSTED

        if not state_is_posted:
            if self.posted_revision is not None:
                unexpected_message = (
                    f"posted_revision must be None unless state is POSTED, got state {self.state}"
                )

                raise ValueError(unexpected_message)

            return self

        if self.posted_revision is None:
            missing_message = "posted_revision must be set when state is POSTED"

            raise ValueError(missing_message)

        if self.posted_revision != self.revision:
            mismatch_message = (
                f"posted_revision must equal revision when state is POSTED, got "
                f"{self.posted_revision} and {self.revision}"
            )

            raise ValueError(mismatch_message)

        return self
