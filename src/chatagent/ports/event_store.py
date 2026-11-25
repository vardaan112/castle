"""The append-only log every chat's state is folded from, and the errors an append can hit.

A chat's current state is a fold over its events and nothing else, so this port is the only writer
of record in the system: ``ChatActor`` appends, everything else reads or subscribes. Two rules make
that fold trustworthy and both live here rather than in the projection.

The first is optimistic concurrency. ``append`` takes the version the caller believes the chat is
at, and a chat that has moved on rejects the append instead of writing on top of a state the caller
never saw. Versions count events applied and are **1-based**: the first event in a chat has version
1, so a chat with no events is at version 0 and a first append passes ``expected_version=0``. That
lines up with ``ChatState.version``, which is also the count of events applied, so a state folded
from ``read(chat_id)`` and the store agree on one number.

The second is ``event_id`` uniqueness. The fold deliberately does **not** de-duplicate by
``event_id`` — a recorded decision from part 1.5 — because this layer refuses a repeated id in the
first place. A retry that appends the same event twice is rejected here, which is what lets the
projection trust that one row is one event.

``StoredEvent`` is a Pydantic model rather than a frozen dataclass. Nearly every value the
system passes around is one — the five frozen dataclasses in ``policy.py`` and ``outbox.py`` are
the exception, and the model check does not walk them — the house convention of ``frozen=True``
plus ``extra="forbid"`` is checked for every model in the package by
``tests/unit/test_conventions.py``, and the convention buys the two
constraints this record needs for free: ``chat_id`` runs through the same validator every event's
``chat_id`` runs through, and ``version >= 1`` is enforced by the field rather than assumed by the
store that writes it.

The three errors share ``EventStoreError`` so a caller can catch every refusal from the log in one
place, the way ``DomainError`` works for the domain. They do not inherit from ``DomainError``: a
rejected append is a fact about this log and its writers, not a breach of a chat's own rules, and
catching one kind should never catch the other.
"""

from collections.abc import AsyncIterator, Sequence
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from chatagent.domain.events import Event
from chatagent.domain.fields import ChatIdField
from chatagent.domain.ids import ChatId, EventId

__all__ = [
    "MIN_VERSION",
    "NEW_CHAT_VERSION",
    "ChatMismatchError",
    "ConcurrencyError",
    "CorruptEventError",
    "DuplicateEventError",
    "EventStore",
    "EventStoreError",
    "StoredEvent",
]

NEW_CHAT_VERSION = 0

MIN_VERSION = 1


class StoredEvent(BaseModel):
    """One event as the log holds it: the chat it belongs to, its position there, and the event."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chat_id: ChatIdField

    version: int = Field(ge=MIN_VERSION)

    event: Event


class EventStoreError(Exception):
    """The base class of every refusal an event store raises.

    Every one, including a row an adapter cannot decode: a caller recovering from a failed read
    may write ``except EventStoreError`` and be sure it has caught everything the port can throw.
    That promise is why ``CorruptEventError`` exists — a durable store can be handed back bytes it
    did not write, and letting a validation error out raw would mean the one caller that most needs
    to handle it, crash recovery, is the one the port surprises.
    """


class CorruptEventError(EventStoreError):
    """A stored row this adapter could not decode into the event it claims to be.

    A durable store can be handed back bytes it did not write: a file edited by hand, a partial
    write from an older schema, a row another process inserted. The port promises that every
    refusal is an ``EventStoreError``, so the adapter converts the decode failure rather than
    letting it out raw — otherwise crash recovery, written as ``except EventStoreError``, would be
    the one caller that crashes on the one failure it exists to survive.

    The chat and version are carried so a caller can say which row it choked on, rather than only
    that something in the chat was unreadable.
    """

    def __init__(self, chat_id: str, version: int, cause: str) -> None:
        """Record which row failed to decode and what the decoder said about it.

        Args:
            chat_id: The chat the unreadable row belongs to.
            version: The version the unreadable row sits at.
            cause: What the decoder reported, for the log.
        """
        self.chat_id = chat_id

        self.version = version

        self.cause = cause

        message = f"event {version} of chat {chat_id} could not be decoded: {cause}"

        super().__init__(message)


class ConcurrencyError(EventStoreError):
    """An append whose expected version is not the version the chat is actually at.

    ``expected_version`` and ``actual_version`` match the parameter ``append`` takes. There are no
    shorter aliases: a previous version of this docstring documented ``expected`` and ``actual``,
    which were removed and which raise ``AttributeError``.
    """

    expected_version: int

    actual_version: int

    def __init__(self, expected_version: int, actual_version: int) -> None:
        """Record the version the caller expected and the version the chat is at.

        Args:
            expected_version: The version the caller passed to ``append``.
            actual_version: The version the chat was really at, which is the count of events it
                already holds.
        """
        self.expected_version = expected_version

        self.actual_version = actual_version

        message = (
            f"append expected version {expected_version}, "
            f"but the chat is at version {actual_version}"
        )

        super().__init__(message)


class DuplicateEventError(EventStoreError):
    """An append carrying an event_id the store already holds, or that the batch itself repeats."""

    event_id: EventId

    def __init__(self, event_id: EventId) -> None:
        """Record the id that is not new.

        Args:
            event_id: The repeated id, whether the store already held it or the same batch named
                it twice.
        """
        self.event_id = event_id

        message = f"event_id {event_id} is not new: the store or this batch already holds it"

        super().__init__(message)


class ChatMismatchError(EventStoreError):
    """An append carrying an event whose chat_id is not the chat being appended to."""

    chat_id: ChatId

    event_chat_id: ChatId

    def __init__(self, chat_id: ChatId, event_chat_id: ChatId) -> None:
        """Record the chat being appended to and the chat the event claims.

        Args:
            chat_id: The chat ``append`` was called for.
            event_chat_id: The chat the offending event carries.
        """
        self.chat_id = chat_id

        self.event_chat_id = event_chat_id

        message = f"event belongs to chat {event_chat_id}, not to chat {chat_id}"

        super().__init__(message)


@runtime_checkable
class EventStore(Protocol):
    """The append-only event log, one version sequence per chat."""

    async def append(self, chat_id: ChatId, events: Sequence[Event], expected_version: int) -> int:
        """Append a batch of events to one chat, all of them or none.

        Every rule is checked before anything is written, so a batch that breaks one leaves the
        store exactly as it was: no event of the batch is stored, no version is consumed and no
        subscriber sees anything.

        Args:
            chat_id: The chat to append to.
            events: The events to append, in the order they should be stored. An empty sequence
                changes nothing and returns the chat's current version.
            expected_version: The version the caller believes the chat is at, which must equal the
                chat's current version. A chat with no events is at version 0.

        Returns:
            The chat's version after the append, which is the version of the last event stored.

        Raises:
            ConcurrencyError: If expected_version is not the chat's current version. An empty
                batch is still held to this, because a caller who names the wrong version has a
                bug whether or not it brought any events, and letting that pass would hide the
                second writer this check exists to catch.
            ChatMismatchError: If any event's chat_id is not chat_id.
            DuplicateEventError: If any event_id is already in the store, or the batch names the
                same event_id twice.
        """
        ...

    async def read(self, chat_id: ChatId, after: int = 0) -> list[StoredEvent]:
        """Read one chat's events in version order.

        Args:
            chat_id: The chat to read. A chat the store has never held reads as empty.
            after: Return only versions strictly greater than this. The default of 0 returns the
                whole chat, because the first event in a chat has version 1.

        Returns:
            The matching events, ascending by version.
        """
        ...

    async def version(self, chat_id: ChatId) -> int:
        """Return the version one chat is currently at.

        Args:
            chat_id: The chat to measure.

        Returns:
            The highest version the chat holds, which is 0 for a chat the store has never held,
            is the number a first append must pass as expected_version, and equals the count of
            events for any history a store wrote itself.
        """
        ...

    async def chats(self) -> list[ChatId]:
        """Return every chat the store holds events for.

        Returns:
            The chat ids, sorted, so two runs over the same store read them in the same order.
        """
        ...

    def subscribe(self) -> AsyncIterator[StoredEvent]:
        """Return an iterator over every event appended from now on, across all chats.

        The subscription starts when this is called rather than when the iterator is first
        awaited, so an event appended immediately afterwards is not missed. Every subscriber
        receives every event, in one global append order that all subscribers agree on, and a
        subscriber that falls behind holds its backlog rather than losing events or stalling the
        writer. Closing one subscriber affects neither the other subscribers nor any append.

        Returns:
            An async iterator of stored events. Closing it ends the subscription.
        """
        ...
