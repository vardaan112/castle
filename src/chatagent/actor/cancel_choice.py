"""Reading which of a sender's live requests their answer to "cancel which one?" names.

The rules here run before the classifier, because the three shapes they cover are the ones a model
should never be asked to guess at: a reply points at exactly one request, "both" means every
candidate, and "neither" means none of them. Anything else is a judgement and goes to the model
with the candidates attached, which is the one thing that makes its answer checkable.
"""

from dataclasses import dataclass

from chatagent.domain.chat_state import ChatState
from chatagent.domain.ids import RequestId, UserId
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import is_terminal

__all__ = [
    "EVERY_CANDIDATE_PHRASES",
    "NO_CANDIDATE_PHRASES",
    "CancelChoice",
    "choice_from_a_reply",
    "choice_from_the_words",
    "live_request_ids_for",
]

EVERY_CANDIDATE_PHRASES = frozenset(
    [
        "both",
        "both of them",
        "all",
        "all of them",
        "all of the above",
        "everything",
        "every one",
    ]
)
"""Whole-message answers that mean every candidate, matched against the trimmed lower-cased text."""

NO_CANDIDATE_PHRASES = frozenset(
    [
        "neither",
        "none",
        "none of them",
        "keep them",
        "keep both",
        "keep them both",
        "keep all",
        "leave them",
        "forget it",
    ]
)
"""Whole-message answers that mean cancel nothing, which is not the same as not answering."""


@dataclass(frozen=True)
class CancelChoice:
    """What one answer to a cancel clarification resolves to.

    ``targets`` is empty for a deliberate "keep them", which is why the two cannot be told apart
    by the targets alone and ``keeps_everything`` carries the difference.
    """

    targets: tuple[RequestId, ...]

    keeps_everything: bool


def live_request_ids_for(state: ChatState, sender: UserId) -> tuple[RequestId, ...]:
    """Return the sender's unfinished requests in the order they arrived in the chat.

    Arrival order is read from ``request_order`` rather than from the request index, because an
    answer may name a position rather than a subject and "the first one" has to mean the first one
    the chat saw.

    Args:
        state: The chat as it stands.
        sender: The user whose requests to collect.

    Returns:
        The ids of their requests that are not in a terminal state, oldest first.
    """
    live_ids: list[RequestId] = []

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        sender_owns_it = one_request.requester == sender

        if not sender_owns_it:
            continue

        live_ids.append(one_request_id)

    ordered = tuple(live_ids)

    return ordered


def choice_from_a_reply(
    state: ChatState, answer: ChatMessage, candidates: tuple[RequestId, ...]
) -> CancelChoice | None:
    """Return the candidate a reply points at, or None when it points at none of them.

    A reply is the one signal that cannot be misread, so it is tried before the words. Only the
    member's own question counts as the thing quoted: the chat's message index folds from
    ``MessageReceived`` alone, so the bot's own posts are not in it and a reply to one of them
    arrives naming a message this state has never seen.

    Args:
        state: The chat as it stands.
        answer: The message answering the clarification.
        candidates: The requests the question was choosing between.

    Returns:
        The single-target choice, or None when the reply resolves to no candidate.
    """
    quoted_message_id = answer.reply_to

    if quoted_message_id is None:
        return None

    for one_request_id in candidates:
        one_request = state.requests[one_request_id]

        quotes_the_question = one_request.origin_message_id == quoted_message_id

        if quotes_the_question:
            pointed_at = CancelChoice(targets=(one_request_id,), keeps_everything=False)

            return pointed_at

    return None


def choice_from_the_words(text: str, candidates: tuple[RequestId, ...]) -> CancelChoice | None:
    """Return the choice a whole-message answer makes, or None when the words decide nothing.

    Only a whole message counts. "both" inside a longer sentence is as likely to be describing the
    two questions as choosing them, and a rule that guessed there would cancel work nobody asked
    it to.

    Args:
        text: The answer's text.
        candidates: The requests the question was choosing between.

    Returns:
        The choice the words make, or None when they make none.
    """
    trimmed = text.strip().lower()

    stripped = trimmed.rstrip(".!")

    if stripped in EVERY_CANDIDATE_PHRASES:
        all_of_them = CancelChoice(targets=candidates, keeps_everything=False)

        return all_of_them

    if stripped in NO_CANDIDATE_PHRASES:
        none_of_them = CancelChoice(targets=(), keeps_everything=True)

        return none_of_them

    return None
