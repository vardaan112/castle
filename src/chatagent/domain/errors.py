"""The error types the pure domain raises.

Every error the domain raises inherits ``DomainError``, so a caller can catch the whole domain's
failures in one place without also swallowing a bug in its own code. ``IllegalTransition`` is the
only one so far: the state machine raises it for a move no rule allows, and the actor logs it and
drops the event rather than letting the chat die.

A chat-level event handed to the state machine is deliberately not one of these errors. It is a
caller mistake rather than a rejected move, so it raises ``ValueError`` instead, which keeps
``IllegalTransition`` meaning exactly one thing: this event addressed this request and no rule
allowed it.
"""

from chatagent.domain.requests import RequestState

__all__ = [
    "DomainError",
    "IllegalTransition",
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
