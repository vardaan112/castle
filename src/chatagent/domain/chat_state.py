"""The ChatState projection: everything one chat's event log says about it, folded into one value.

Current state is a fold over the log and nothing else, so this module decides nothing of its own.
``apply`` answers one question per event: which fields of the state does this event change? It is
pure, it never changes the state it was given, and it raises ``StateError`` when an event
contradicts what the log already says. Almost every such event is one an actor could not have
written, so one in the log means the log is corrupted or was written for another chat. The
exception is a ``ClarificationAsked`` whose window runs backwards: ``events.py`` does not yet
validate ``expires_at`` against ``at``, so that one an actor can write and this module is where it
is refused.

Two layers of rules meet here and stay apart. Whether one request may take an event belongs to the
state machine, so an event that names a request is looked up by its id and handed to ``create`` or
``transition``, and an ``IllegalTransition`` from there travels out untouched. Three event types
that carry a ``request_id`` are deliberately not looked up: the two telemetry types, which only
raise the version, and ``ClarificationAsked``, which is chat-level. Whether the chat as a whole may
take an event belongs here: a message out of its stamped order, an id used twice, a
post key posted twice, a second clarifying question to a user who is still owed an answer. Those
raise ``StateError``.

``ChatState`` holds real dictionaries, so ``frozen=True`` stops a field being rebound and stops
nothing else: the dictionaries inside a frozen state stay mutable. Nothing here mutates one, every
change copies the dictionary it touches, and the property test that deep-copies a state, applies an
event and compares is what guarantees that this stays true.

Snapshots are deliberately not built here. What keeps them possible is that ``apply`` reads nothing
but the state and the event, and that a ``ChatState`` round-trips through its own JSON, so the pair
of ``version`` and the state is enough to resume from. ``fold`` itself always starts at ``empty``
and takes no starting state, so resuming is an addition a later part makes to ``fold`` rather than
something it can do by calling what is here; nothing in this module stands in its way, and nothing
in it checks that a resumed state's ``version`` agrees with the first event it is then given.
"""

from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chatagent.domain.errors import StateError
from chatagent.domain.events import (
    MIN_MESSAGE_ID_COUNT,
    AmendRejected,
    BurstCollected,
    ChatterIgnored,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    Event,
    IntakeDecided,
    MessageReceived,
    PostConfirmed,
    PostIntended,
    RequestAmended,
    RequestCancelled,
    RequestCreated,
    RequestFailed,
    RequestUnblocked,
    ResultDiscarded,
    ResultReady,
    ToolCalled,
    WorkerFailed,
    WorkerStarted,
    WorkerSteered,
)
from chatagent.domain.fields import (
    ChatIdField,
    MessageIdField,
    PostKeyField,
    RequestIdField,
    SeqField,
    UserIdField,
    UtcDatetime,
    evolve,
)
from chatagent.domain.ids import (
    FIRST_SEQ,
    ChatId,
    MessageId,
    PostKey,
    RequestId,
    Seq,
    UserId,
    next_seq,
)
from chatagent.domain.messages import ChatMessage, OutgoingPost
from chatagent.domain.requests import Request
from chatagent.domain.state_machine import create, transition

__all__ = [
    "ChatState",
    "OpenQuestion",
    "empty",
    "fold",
]

type _StateChanges = dict[str, Any]

type _RequestEvent = (
    RequestAmended
    | AmendRejected
    | RequestCancelled
    | RequestUnblocked
    | RequestFailed
    | WorkerStarted
    | WorkerSteered
    | WorkerFailed
    | ResultReady
)


def _mapping_copy[K, V](base: Mapping[K, V]) -> dict[K, V]:
    """Return a new dict holding every entry of the given mapping.

    A shallow copy is all any field here needs, because every value in every one of them is a frozen
    model, an int or a string, and all three are immutable. The loop is spelled out rather than
    written as ``dict(base)`` to keep one operation per line, which is the house rule.

    Args:
        base: The mapping to copy.

    Returns:
        A new dict with the same entries, in the same order.
    """
    copied_entries: dict[K, V] = {}

    for one_key in base:
        one_value = base[one_key]

        copied_entries[one_key] = one_value

    return copied_entries


def _mapping_with[K, V](base: Mapping[K, V], key: K, value: V) -> dict[K, V]:
    """Return a new dict holding every entry of the mapping plus one more.

    Args:
        base: The mapping to copy.
        key: The key to add or replace.
        value: The value to store under that key.

    Returns:
        A new dict, leaving the given mapping untouched.
    """
    extended_entries = _mapping_copy(base)

    extended_entries[key] = value

    return extended_entries


def _mapping_without[K, V](base: Mapping[K, V], key: K) -> dict[K, V]:
    """Return a new dict holding every entry of the mapping except one.

    Args:
        base: The mapping to copy.
        key: The key to drop, which must be in the mapping.

    Returns:
        A new dict, leaving the given mapping untouched.

    Raises:
        KeyError: If the key is not in the mapping, which every caller checks first.
    """
    remaining_entries = _mapping_copy(base)

    del remaining_entries[key]

    return remaining_entries


class OpenQuestion(BaseModel):
    """One clarifying question a user has been asked and has not yet answered."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField | None

    message_ids: tuple[MessageIdField, ...] = Field(min_length=MIN_MESSAGE_ID_COUNT)

    asked_at: UtcDatetime

    expires_at: UtcDatetime

    @model_validator(mode="after")
    def check_message_ids_are_unique(self) -> "OpenQuestion":
        """Reject a question that names the same message twice.

        Returns:
            The validated question.

        Raises:
            ValueError: If message_ids holds a duplicate.
        """
        unique_ids = set(self.message_ids)

        unique_count = len(unique_ids)

        named_count = len(self.message_ids)

        if unique_count != named_count:
            duplicate_message = (
                f"message_ids must not repeat, got {named_count} ids and {unique_count} of them "
                f"distinct"
            )

            raise ValueError(duplicate_message)

        return self

    @model_validator(mode="after")
    def check_expiry_is_not_before_the_question(self) -> "OpenQuestion":
        """Reject a question that expired before it was asked.

        The same comparison is made earlier, on the ``ClarificationAsked`` event itself, where it
        raises ``StateError``, so this validator is unreachable through ``apply`` and is reached
        only by building an ``OpenQuestion`` directly. Both exist on purpose, but they are two
        statements of one rule: a change to either belongs in both.

        Returns:
            The validated question.

        Raises:
            ValueError: If expires_at is earlier than asked_at.
        """
        if self.expires_at < self.asked_at:
            backwards_message = (
                f"expires_at must not be before asked_at, got expires_at {self.expires_at} and "
                f"asked_at {self.asked_at}"
            )

            raise ValueError(backwards_message)

        return self


class ChatState(BaseModel):
    """What one chat's events add up to: its messages, its requests and its outstanding posts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chat_id: ChatIdField

    version: int = Field(ge=0)

    next_seq: SeqField

    messages: dict[MessageIdField, ChatMessage]

    requests: dict[RequestIdField, Request]

    request_order: tuple[RequestIdField, ...]

    attempts: dict[RequestIdField, int]

    open_questions: dict[UserIdField, OpenQuestion]

    pending_posts: dict[PostKeyField, PostIntended]

    confirmed_posts: dict[PostKeyField, MessageIdField]

    bot_messages: dict[MessageIdField, PostKeyField]

    def apply(self, event: Event) -> "ChatState":
        """Return the state this event leaves behind, leaving this state untouched.

        Args:
            event: The event to apply, which must belong to this chat.

        Returns:
            A new state carrying whatever the event changes, with version one higher. An event
            that changes nothing else still raises version, so version always counts the events
            applied.

        Raises:
            StateError: If the event belongs to another chat, or contradicts what this chat's log
                already says.
            IllegalTransition: If the event names a request that no rule allows it to move.
        """
        if event.chat_id != self.chat_id:
            wrong_chat_message = (
                f"{event.type} belongs to chat {event.chat_id}, not to chat {self.chat_id}"
            )

            raise StateError(wrong_chat_message)

        changes = _changes_for_event(self, event)

        applied_count = self.version + 1

        changes["version"] = applied_count

        next_state = evolve(self, **changes)

        return next_state


def _request_order_with(state: ChatState, created: Request) -> tuple[RequestId, ...]:
    """Return the request order with one new request in its place by arrival position.

    Intake runs as a separate task per burst, so two decisions can come back in the other order
    and a created request can carry a lower ``seq`` than one already in the order. Sorting by the
    stamped position rather than appending keeps the order in ``seq`` order whichever way the
    decisions land, and the position in the current order breaks a tie between two requests that
    came from the same message.

    Args:
        state: The state before the request was created.
        created: The request the creation event carries.

    Returns:
        Every request id, the new one included, in the order their messages arrived.
    """
    orderable_entries: list[tuple[Seq, int, RequestId]] = []

    position = 0

    for existing_id in state.request_order:
        existing_request = state.requests[existing_id]

        existing_entry = (existing_request.seq, position, existing_id)

        orderable_entries.append(existing_entry)

        position = position + 1

    created_entry = (created.seq, position, created.request_id)

    orderable_entries.append(created_entry)

    orderable_entries.sort()

    ordered_ids: list[RequestId] = []

    for one_entry in orderable_entries:
        entry_request_id = one_entry[2]

        ordered_ids.append(entry_request_id)

    new_order = tuple(ordered_ids)

    return new_order


def _requests_after_transition(
    state: ChatState,
    request_id: RequestId,
    event: Event,
) -> dict[RequestId, Request]:
    """Return the requests index with the one this event names moved by the state machine.

    Args:
        state: The state before the event.
        request_id: The request the event names, which must already have been created.
        event: The event to hand to the state machine.

    Returns:
        A new requests index, with that one request replaced by what the event leaves behind.

    Raises:
        StateError: If this chat has never created that request.
        IllegalTransition: If no rule allows the event in the request's current state.
    """
    existing_request = state.requests.get(request_id)

    if existing_request is None:
        unknown_message = (
            f"{event.type} names request {request_id}, which this chat has never created"
        )

        raise StateError(unknown_message)

    moved_request = transition(existing_request, event)

    new_requests = _mapping_with(state.requests, request_id, moved_request)

    return new_requests


def _message_received_changes(state: ChatState, event: MessageReceived) -> _StateChanges:
    """Return the changes a delivered message makes: the message index and the next position.

    The duplicate check runs first so that a message delivered twice is reported as the duplicate
    it is, rather than as the gap its stale ``seq`` would also be.

    Args:
        state: The state before the event.
        event: The MessageReceived event.

    Returns:
        The new message index and the position the next message must carry.

    Raises:
        StateError: If this chat has already received that message id, or the message is stamped
            with any position other than the one this chat expects next.
    """
    message = event.message

    message_is_known = message.message_id in state.messages

    if message_is_known:
        duplicate_message = f"message {message.message_id} has already been received"

        raise StateError(duplicate_message)

    if message.seq != state.next_seq:
        out_of_order_message = (
            f"message {message.message_id} is stamped seq {message.seq} while this chat expects "
            f"seq {state.next_seq}"
        )

        raise StateError(out_of_order_message)

    new_messages = _mapping_with(state.messages, message.message_id, message)

    following_seq = next_seq(state.next_seq)

    changes: _StateChanges = {"messages": new_messages, "next_seq": following_seq}

    return changes


def _request_created_changes(state: ChatState, event: RequestCreated) -> _StateChanges:
    """Return the changes a created request makes: the request index and the arrival order.

    ``attempts`` is left alone, so a request that has never run has no entry at all rather than an
    entry of zero, and the first ``WorkerStarted`` makes it attempt one.

    Args:
        state: The state before the event.
        event: The RequestCreated event.

    Returns:
        The new request index and the new arrival order.

    Raises:
        StateError: If this chat has already created a request with that id.
        IllegalTransition: If the request is not a consistent new request.
    """
    created_id = event.request.request_id

    request_is_known = created_id in state.requests

    if request_is_known:
        duplicate_message = f"request {created_id} has already been created"

        raise StateError(duplicate_message)

    created_request = create(event)

    new_requests = _mapping_with(state.requests, created_id, created_request)

    new_order = _request_order_with(state, created_request)

    changes: _StateChanges = {"requests": new_requests, "request_order": new_order}

    return changes


def _post_intended_changes(state: ChatState, event: PostIntended) -> _StateChanges:
    """Return the changes an intended post makes: the pending post, and the request it answers.

    A post key is the outbox's promise that one post is sent once, so a key that is already
    pending or already confirmed means the promise was made twice.

    Args:
        state: The state before the event.
        event: The PostIntended event.

    Returns:
        The new pending posts, plus the new request index when the post names a request.

    Raises:
        StateError: If the post key is already pending or already confirmed, or the post names a
            request this chat has never created.
        IllegalTransition: If no rule allows the post in the request's current state.
    """
    post_key = event.post_key

    key_is_pending = post_key in state.pending_posts

    if key_is_pending:
        pending_message = f"post {post_key} is already waiting to be confirmed"

        raise StateError(pending_message)

    key_is_confirmed = post_key in state.confirmed_posts

    if key_is_confirmed:
        confirmed_message = f"post {post_key} has already been confirmed"

        raise StateError(confirmed_message)

    new_pending_posts = _mapping_with(state.pending_posts, post_key, event)

    changes: _StateChanges = {"pending_posts": new_pending_posts}

    answered_request_id = event.request_id

    if answered_request_id is not None:
        new_requests = _requests_after_transition(state, answered_request_id, event)

        changes["requests"] = new_requests

    return changes


def _post_confirmed_changes(state: ChatState, event: PostConfirmed) -> _StateChanges:
    """Return the changes a confirmation makes: the key moves, and the platform id is recorded.

    ``bot_messages`` maps a platform id to the post it came from, which a later part needs to read
    a reply to one of the bot's own messages. A reaction is not one of those: the gateway's
    ``react`` returns no id of its own, so the only id the actor can confirm a reaction with is the
    id of the message it reacted to, which belongs to a person. Indexing that would claim a user's
    message was written by the bot, and two reactions on one message would claim it twice, so a
    reaction moves to ``confirmed_posts`` and is left out of ``bot_messages``.

    Args:
        state: The state before the event.
        event: The PostConfirmed event.

    Returns:
        The new pending posts and confirmed posts, and the new bot message index when the post
        that was confirmed was a message rather than a reaction.

    Raises:
        StateError: If no post with that key is waiting to be confirmed.
    """
    post_key = event.post_key

    key_is_pending = post_key in state.pending_posts

    if not key_is_pending:
        unintended_message = f"post {post_key} was confirmed without being intended"

        raise StateError(unintended_message)

    platform_message_id = event.platform_message_id

    new_pending_posts = _mapping_without(state.pending_posts, post_key)

    new_confirmed_posts = _mapping_with(state.confirmed_posts, post_key, platform_message_id)

    intended_post = state.pending_posts[post_key]

    payload_is_a_message = isinstance(intended_post.payload, OutgoingPost)

    new_bot_messages = state.bot_messages

    if payload_is_a_message:
        new_bot_messages = _mapping_with(state.bot_messages, platform_message_id, post_key)

    changes: _StateChanges = {
        "pending_posts": new_pending_posts,
        "confirmed_posts": new_confirmed_posts,
        "bot_messages": new_bot_messages,
    }

    return changes


def _clarification_asked_changes(state: ChatState, event: ClarificationAsked) -> _StateChanges:
    """Return the changes a clarifying question makes: the asker now owes one answer.

    The question is chat level even when it names a request, so it is never handed to the state
    machine, which refuses a chat-level event by design.

    Args:
        state: The state before the event.
        event: The ClarificationAsked event.

    Returns:
        The new open questions, one per user.

    Raises:
        StateError: If that user already has an open question, or the question expires before the
            moment it was asked.
    """
    user_id = event.user_id

    user_is_already_asked = user_id in state.open_questions

    if user_is_already_asked:
        second_question_message = (
            f"user {user_id} already has an open clarifying question in this chat"
        )

        raise StateError(second_question_message)

    if event.expires_at < event.at:
        backwards_message = (
            f"the question for user {user_id} expires at {event.expires_at}, before it was asked "
            f"at {event.at}"
        )

        raise StateError(backwards_message)

    new_question = OpenQuestion(
        request_id=event.request_id,
        message_ids=event.message_ids,
        asked_at=event.at,
        expires_at=event.expires_at,
    )

    new_open_questions = _mapping_with(state.open_questions, user_id, new_question)

    changes: _StateChanges = {"open_questions": new_open_questions}

    return changes


def _clarification_closed_changes(
    state: ChatState,
    event: ClarificationAnswered | ClarificationExpired,
) -> _StateChanges:
    """Return the changes an answer or an expiry makes: the user owes nothing more.

    Args:
        state: The state before the event.
        event: The ClarificationAnswered or ClarificationExpired event.

    Returns:
        The new open questions, without that user's.

    Raises:
        StateError: If that user has no open question to close.
    """
    user_id = event.user_id

    user_has_open_question = user_id in state.open_questions

    if not user_has_open_question:
        not_open_message = (
            f"{event.type} names user {user_id}, who has no open clarifying question in this chat"
        )

        raise StateError(not_open_message)

    new_open_questions = _mapping_without(state.open_questions, user_id)

    changes: _StateChanges = {"open_questions": new_open_questions}

    return changes


def _request_event_changes(state: ChatState, event: _RequestEvent) -> _StateChanges:
    """Return the changes an event that names one request makes to the request index.

    Telemetry does not come through here. ``ToolCalled`` and ``ResultDiscarded`` are answered
    before this function, because they only raise the version: spec section 5 rebuilds a chat by
    folding every event from version 0, so a projection that refused to replay an event which by
    rule changes nothing would turn a harmless inconsistency into a chat that can never be rebuilt.

    Args:
        state: The state before the event.
        event: The event, which names the request it addresses.

    Returns:
        The new request index, plus the new attempt counts when a worker started.

    Raises:
        StateError: If this chat has never created the request the event names.
        IllegalTransition: If no rule allows the event in the request's current state.
    """
    request_id = event.request_id

    new_requests = _requests_after_transition(state, request_id, event)

    changes: _StateChanges = {"requests": new_requests}

    if isinstance(event, WorkerStarted):
        previous_attempts = state.attempts.get(request_id, 0)

        started_attempts = previous_attempts + 1

        new_attempts = _mapping_with(state.attempts, request_id, started_attempts)

        changes["attempts"] = new_attempts

    return changes


def _changes_for_event(state: ChatState, event: Event) -> _StateChanges:
    """Return the fields one event changes, as the field names mapped to their new values.

    The version is not one of them: ``apply`` raises it for every event, so that it counts the
    events applied and no handler can forget it.

    Args:
        state: The state before the event.
        event: The event to apply, which has already been checked to belong to this chat.

    Returns:
        The fields the event changes, which is empty for an event that only records something.

    Raises:
        StateError: If the event contradicts what this chat's log already says.
        IllegalTransition: If the event names a request that no rule allows it to move.
    """
    if isinstance(event, MessageReceived):
        message_changes = _message_received_changes(state, event)

        return message_changes

    if isinstance(event, RequestCreated):
        created_changes = _request_created_changes(state, event)

        return created_changes

    if isinstance(event, PostIntended):
        intended_changes = _post_intended_changes(state, event)

        return intended_changes

    if isinstance(event, PostConfirmed):
        confirmed_changes = _post_confirmed_changes(state, event)

        return confirmed_changes

    if isinstance(event, ClarificationAsked):
        asked_changes = _clarification_asked_changes(state, event)

        return asked_changes

    if isinstance(event, ClarificationAnswered | ClarificationExpired):
        closed_changes = _clarification_closed_changes(state, event)

        return closed_changes

    if isinstance(event, BurstCollected | IntakeDecided | ChatterIgnored):
        no_changes: _StateChanges = {}

        return no_changes

    if isinstance(event, ToolCalled | ResultDiscarded):
        telemetry_changes: _StateChanges = {}

        return telemetry_changes

    request_changes = _request_event_changes(state, event)

    return request_changes


def empty(chat_id: ChatId) -> ChatState:
    """Return the state of a chat whose log is empty: version zero and every index empty.

    Args:
        chat_id: The chat the state belongs to.

    Returns:
        The state every fold over that chat's log starts from.
    """
    no_events_applied = 0

    no_messages: dict[MessageId, ChatMessage] = {}

    no_requests: dict[RequestId, Request] = {}

    no_request_order: tuple[RequestId, ...] = ()

    no_attempts: dict[RequestId, int] = {}

    no_open_questions: dict[UserId, OpenQuestion] = {}

    no_pending_posts: dict[PostKey, PostIntended] = {}

    no_confirmed_posts: dict[PostKey, MessageId] = {}

    no_bot_messages: dict[MessageId, PostKey] = {}

    empty_state = ChatState(
        chat_id=chat_id,
        version=no_events_applied,
        next_seq=FIRST_SEQ,
        messages=no_messages,
        requests=no_requests,
        request_order=no_request_order,
        attempts=no_attempts,
        open_questions=no_open_questions,
        pending_posts=no_pending_posts,
        confirmed_posts=no_confirmed_posts,
        bot_messages=no_bot_messages,
    )

    return empty_state


def fold(chat_id: ChatId, events: Iterable[Event]) -> ChatState:
    """Return the state a chat's events add up to, applied in the order they are given.

    Args:
        chat_id: The chat the events belong to.
        events: That chat's events, in log order.

    Returns:
        The state after the last event, whose version counts the events applied.

    Raises:
        StateError: If any event belongs to another chat, or contradicts what the events before it
            already say.
        IllegalTransition: If any event names a request that no rule allows it to move.
    """
    current_state = empty(chat_id)

    for one_event in events:
        next_state = current_state.apply(one_event)

        current_state = next_state

    return current_state
