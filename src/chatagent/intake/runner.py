"""The model-backed intake runner: one burst in, one decision out, and never an exception.

The actor runs this off its queue and stops the whole chat if it raises, so every failure has to
end as a decision. Two retries cover a provider that is rate limited or briefly down; past that,
and for a reply whose shape cannot be read at all, the burst becomes a ``new`` request carrying
its own words and the fallback is recorded rather than passed off as the model's judgment.

It hands back a ``ResolvedBurst`` rather than an actor input, because ``intake`` sits below
``actor`` in the import layers, exactly as ``debounce.py``'s ``ClosedBurst`` does.
"""

import logging
from dataclasses import dataclass

from chatagent.domain.chat_state import ChatState
from chatagent.domain.decisions import (
    MAX_STANDALONE_QUESTION_LENGTH,
    Confidence,
    IntakeDecision,
    IntakeKind,
)
from chatagent.domain.ids import MessageId, ModelCallId, RequestId
from chatagent.domain.log_fields import MISSING_FIELD
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import CostClass
from chatagent.intake.classifier import (
    CancelCandidate,
    ClassifierConfig,
    ClassifierOutputError,
    IntakeOutcome,
    build_classify_request,
    parse_classify_response,
    validated,
)
from chatagent.ports.ids import IdGen
from chatagent.ports.model import ModelClient, ModelError

__all__ = [
    "CHATTER_CONFIDENCE",
    "CHATTER_COST_CLASS",
    "CHATTER_KIND",
    "FALLBACK_CONFIDENCE",
    "FALLBACK_COST_CLASS",
    "FALLBACK_KIND",
    "MAX_MODEL_RETRIES",
    "ModelIntakeRunner",
    "ResolvedBurst",
    "burst_text_of",
    "fallback_decision_for",
]

LOGGER = logging.getLogger(__name__)


MAX_MODEL_RETRIES = 2
"""How many further calls one burst is worth after the first has failed."""

FIRST_ATTEMPT = 1

NO_ATTEMPTS = 0

LINE_SEPARATOR = "\n"

NO_QUESTION = ""

FALLBACK_KIND: IntakeKind = "new"

FALLBACK_COST_CLASS: CostClass = "quick"

FALLBACK_CONFIDENCE: Confidence = "low"

CHATTER_KIND: IntakeKind = "chatter"

CHATTER_COST_CLASS: CostClass = "quick"

CHATTER_CONFIDENCE: Confidence = "high"


@dataclass(frozen=True)
class ResolvedBurst:
    """What intake concluded about one burst, and how it got there.

    ``fell_back`` is the load-bearing field: a fallback decision is shaped exactly like a
    low-confidence ``new`` the model chose for itself, so without this flag a user's amendment
    quietly becoming a new question would leave no trace anyone could read.

    ``decision`` is an outcome rather than a decision, because ``validate`` may answer with a
    ``Clarify``. A fallback never is one, so a fallback is always a decision.

    ``cancel_targets`` is every request an answer to "which of your questions do you want me to
    cancel?" named, which may be more than the decision's own target can hold. It is empty for
    every other burst, and a caller that reads only the decision carries out the first of them.
    """

    message_ids: tuple[MessageId, ...]

    decision: IntakeOutcome

    model_call_id: ModelCallId | None

    fell_back: bool

    attempts: int

    cancel_targets: tuple[RequestId, ...] = ()


def burst_text_of(burst: tuple[ChatMessage, ...]) -> str:
    """Return a burst's own words, cut to what a decision may carry.

    Args:
        burst: The messages the window collected, in arrival order.

    Returns:
        Their texts joined by newlines, trimmed to the decision's limit.
    """
    texts: list[str] = []

    for one_message in burst:
        texts.append(one_message.text)

    joined = LINE_SEPARATOR.join(texts)

    trimmed = joined[:MAX_STANDALONE_QUESTION_LENGTH]

    return trimmed


def fallback_decision_for(burst: tuple[ChatMessage, ...]) -> IntakeDecision:
    """Return the decision a burst the model could not settle becomes.

    A low-confidence ``new`` request carrying the burst's own words names no live request, so it
    cannot disturb one, and the worker sees what the sender actually wrote. It is the same shape
    ``classifier.validate`` falls back to, and a test holds the two together.

    Args:
        burst: The messages the window collected, which must not be empty.

    Returns:
        The fallback decision.
    """
    question = burst_text_of(burst)

    decision = IntakeDecision(
        kind=FALLBACK_KIND,
        target_request_id=None,
        standalone_question=question,
        tickers=(),
        depends_on=frozenset(),
        cost_class=FALLBACK_COST_CLASS,
        confidence=FALLBACK_CONFIDENCE,
    )

    return decision


def _chatter_decision() -> IntakeDecision:
    """Return the decision a burst this chat holds no messages for becomes.

    Returns:
        Chatter, which asks nothing and starts nothing.
    """
    decision = IntakeDecision(
        kind=CHATTER_KIND,
        target_request_id=None,
        standalone_question=NO_QUESTION,
        tickers=(),
        depends_on=frozenset(),
        cost_class=CHATTER_COST_CLASS,
        confidence=CHATTER_CONFIDENCE,
    )

    return decision


def _burst_of(state: ChatState, message_ids: tuple[MessageId, ...]) -> tuple[ChatMessage, ...]:
    """Return the messages of a burst this chat really holds, in the given order.

    Args:
        state: The chat as it stands.
        message_ids: The ids the window named.

    Returns:
        The messages behind those ids, without the ones the chat does not hold.
    """
    collected: list[ChatMessage] = []

    for one_message_id in message_ids:
        message_is_held = one_message_id in state.messages

        if not message_is_held:
            continue

        collected.append(state.messages[one_message_id])

    burst = tuple(collected)

    return burst


class ModelIntakeRunner:
    """Classifies a burst by asking the model, and answers with a decision whatever happens."""

    def __init__(
        self,
        model: ModelClient,
        ids: IdGen,
        config: ClassifierConfig,
        max_retries: int = MAX_MODEL_RETRIES,
    ) -> None:
        """Build a runner over one model client.

        Args:
            model: The client every classify call goes through.
            ids: Where a call id comes from once a call has answered.
            config: The classifier's tunables, which name the model.
            max_retries: How many further calls a burst is worth after the first has failed.

        Raises:
            ValueError: If max_retries is negative, which is a budget nobody could spend.
        """
        retries_are_negative = max_retries < NO_ATTEMPTS

        if retries_are_negative:
            negative_message = f"max_retries must not be negative, got {max_retries}"

            raise ValueError(negative_message)

        self._model = model

        self._ids = ids

        self._config = config

        self._max_retries = max_retries

        self._fallback_count = NO_ATTEMPTS

    @property
    def fallback_count(self) -> int:
        """How many bursts this runner has had to fall back on, since it was built."""
        return self._fallback_count

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        candidates: tuple[CancelCandidate, ...] = (),
    ) -> ResolvedBurst:
        """Classify one burst and return the decision the actor should carry out.

        Args:
            state: The chat as it stood when the effect was decided.
            message_ids: The burst's messages, in arrival order.
            hint: The request a reply resolved to, or None when nothing resolved.
            candidates: The sender's own live requests, when the burst is answering which of them
                to cancel. Empty for every other burst, which is almost all of them.

        Returns:
            The outcome, the burst it is about, the call that produced it when one did, whether
            this is a fallback rather than the model's own answer, and every request to cancel.
        """
        burst = _burst_of(state, message_ids)

        message_count = len(burst)

        if message_count == 0:
            nothing_to_read = ResolvedBurst(
                message_ids=message_ids,
                decision=_chatter_decision(),
                model_call_id=None,
                fell_back=False,
                attempts=NO_ATTEMPTS,
            )

            return nothing_to_read

        request = build_classify_request(state, burst, self._config, candidates)

        attempts_allowed = self._max_retries + FIRST_ATTEMPT

        attempts_made = NO_ATTEMPTS

        last_failure: ModelError | None = None

        while attempts_made < attempts_allowed:
            attempts_made = attempts_made + 1

            try:
                response = await self._model.create(request)
            except ModelError as provider_failure:
                last_failure = provider_failure

                LOGGER.warning(
                    "a classify call failed: chat_id=%s request_id=%s revision=%s attempt=%d "
                    "of=%d reason=%s",
                    state.chat_id,
                    MISSING_FIELD,
                    MISSING_FIELD,
                    attempts_made,
                    attempts_allowed,
                    provider_failure,
                )

                continue

            model_call_id = self._ids.new_model_call_id()

            try:
                raw = parse_classify_response(response)
            except ClassifierOutputError as shape_failure:
                unreadable = self._fallen_back(
                    state, message_ids, burst, model_call_id, attempts_made, str(shape_failure)
                )

                return unreadable

            validated_burst = validated(raw, state, burst, hint, candidates)

            answered = ResolvedBurst(
                message_ids=message_ids,
                decision=validated_burst.outcome,
                model_call_id=model_call_id,
                fell_back=False,
                attempts=attempts_made,
                cancel_targets=validated_burst.cancel_targets,
            )

            return answered

        exhausted = self._fallen_back(
            state, message_ids, burst, None, attempts_made, str(last_failure)
        )

        return exhausted

    def _fallen_back(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        burst: tuple[ChatMessage, ...],
        model_call_id: ModelCallId | None,
        attempts_made: int,
        reason: str,
    ) -> ResolvedBurst:
        """Record that one burst became a new request because the model could not settle it.

        Args:
            state: The chat the burst is in.
            message_ids: The burst as the window named it.
            burst: The messages the chat holds for it.
            model_call_id: The call that answered unreadably, or None when none answered at all.
            attempts_made: How many calls were spent.
            reason: What went wrong, for the log line.

        Returns:
            The fallback decision, flagged as one.
        """
        self._fallback_count = self._fallback_count + 1

        LOGGER.warning(
            "intake fell back to a new request: chat_id=%s request_id=%s revision=%s "
            "attempts=%d reason=%s",
            state.chat_id,
            MISSING_FIELD,
            MISSING_FIELD,
            attempts_made,
            reason,
        )

        resolved = ResolvedBurst(
            message_ids=message_ids,
            decision=fallback_decision_for(burst),
            model_call_id=model_call_id,
            fell_back=True,
            attempts=attempts_made,
        )

        return resolved
