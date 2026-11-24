"""The error types the pure domain raises.

Every error the domain raises inherits ``DomainError``, so a caller can catch the whole domain's
failures in one place without also swallowing a bug in its own code. There are two of them, one
per layer of rules. ``IllegalTransition`` is a rejected move inside one request: the state machine
raises it for a move no rule allows, and the actor logs it and drops the event rather than letting
the chat die. ``StateError`` is a breach of what the chat's own log already says, such as a message
arriving out of its stamped order or a post key used twice, which the projection raises while
folding.

A chat-level event handed to the state machine is deliberately not one of these errors. It is a
caller mistake rather than a rejected move, so it raises ``ValueError`` instead, which keeps
``IllegalTransition`` meaning exactly one thing: this event addressed this request and no rule
allowed it.
"""

from chatagent.domain.requests import RequestState

__all__ = [
    "DomainError",
    "IllegalTransition",
    "StateError",
]


def _illegal_transition_message(state: RequestState, event_type: str, reason: str) -> str:
    """Return the text that names a rejected move's state, event type and reason.

    Args:
        state: The state the request was in when the event arrived.
        event_type: The discriminator of the event that was rejected.
        reason: Why the move is not allowed.

    Returns:
        One line naming all three.
    """
    message = f"{event_type} is illegal in state {state}: {reason}"

    return message


class DomainError(Exception):
    """The base class of every error the pure domain raises."""


class IllegalTransition(DomainError):
    """An event that no rule allows in the state the request is currently in."""

    state: RequestState

    event_type: str

    reason: str

    def __init__(self, state: RequestState, event_type: str, reason: str) -> None:
        """Record the state, the event type and the reason the move is not allowed.

        Args:
            state: The state the request was in when the event arrived.
            event_type: The discriminator of the event that was rejected.
            reason: Why the move is not allowed, in a few words.
        """
        self.state = state

        self.event_type = event_type

        self.reason = reason

        message = _illegal_transition_message(state, event_type, reason)

        super().__init__(message)

    def __str__(self) -> str:
        """Return the message naming the state, the event type and the reason.

        Returns:
            One line naming all three.
        """
        message = _illegal_transition_message(self.state, self.event_type, self.reason)

        return message


class StateError(DomainError):
    """An event that contradicts what its chat's event log already says about the chat.

    A rejected move inside one request is an ``IllegalTransition``. This is the other kind: the
    chat as a whole cannot take the event. The projection raises it when the event belongs to
    another chat; when a message arrives out of the order it was stamped with or repeats an id;
    when an event names a request the chat never created, or creates one it has already created;
    when a request is created from a message the chat never received, at a seq that message does
    not carry, or at a seq another request of the same chat already holds; when a request is
    created on a dependency that does not exist, has already finished, or is not earlier than the
    request itself; when a request is unblocked while a dependency of its own has not finished;
    when a worker starts a request at any attempt but the one after the chat's own count of them;
    when a post key is intended while already pending or already confirmed, or confirmed without
    having been intended; and when a user is asked a second clarifying question while the first is
    still open, or a question is closed that was never open.

    All of those are impossible in a log the actor wrote, so one means a corrupted or mis-routed
    log rather than a race. A clarification whose window runs backwards used to be the exception,
    refused here because the event did not check it; ``ClarificationAsked`` now requires
    ``expires_at`` to be after ``at``, so such an event cannot be written at all and the projection
    no longer looks.
    """
