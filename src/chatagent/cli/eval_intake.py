"""The intake eval: labelled bursts, and what the classifier made of them.

A classifier is the one part of this system that cannot be held to a table of expected outputs,
because the thing being judged is a model. So it is judged the other way round: a set of bursts
whose right answer a person decided, scored per kind, with every miss printed next to the reason the
case exists. That reason is the load-bearing field. A score tells you something broke; the "why"
tells you what the case was protecting, which is what makes a regression actionable.

This module holds the case shape and the loader. The cases themselves are data, at
``tests/intake_eval/cases.jsonl``, one JSON object per line so a diff shows which case changed.
"""

import json
import pathlib

from pydantic import BaseModel, ConfigDict, Field

from chatagent.domain.requests import CostClass

__all__ = ["EvalCase", "EvalExpectation", "EvalMessage", "EvalRequest", "load_cases"]

CASES_PATH = pathlib.Path("tests/intake_eval/cases.jsonl")

MIN_TEXT = 1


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


class EvalExpectation(BaseModel):
    """What a person decided the right answer is."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(min_length=MIN_TEXT)

    target_request_id: str | None = None

    depends_on: tuple[str, ...] = ()


class EvalCase(BaseModel):
    """One labelled burst, with the context it arrives in and the reason it is here."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=MIN_TEXT)

    why: str = Field(min_length=MIN_TEXT)

    prior_messages: tuple[EvalMessage, ...]

    live_requests: tuple[EvalRequest, ...]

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
