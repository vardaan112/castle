"""The ChatState projection: everything one chat's event log says about it, folded into one value.

Current state is a fold over the log and nothing else, so this module decides nothing of its own.
``apply`` answers one question per event: which fields of the state does this event change? It is
pure, it never changes the state it was given, and it raises ``StateError`` when an event
contradicts what the log already says. Every such event is one an actor could not have written, so
one in the log means the log is corrupted or was written for another chat. ``ClarificationAsked``
used to be the exception, because its window was checked here; ``events.py`` now refuses a window
that does not run forwards, so the rule has one enforcement home and this module no longer repeats
it as a check. ``OpenQuestion`` still states it as a validator at the boundary of the state, which
is the same rule said once more rather than a second rule.

Two layers of rules meet here and stay apart. Whether one request may take an event belongs to the
state machine, so an event that names a request is looked up by its id and handed to ``create`` or
``transition``, and an ``IllegalTransition`` from there travels out untouched. Three event types
that carry a ``request_id`` are deliberately not looked up: the two telemetry types, which only
raise the version, and ``ClarificationAsked``, which is chat-level. Whether the chat as a whole may
take an event belongs here: a message out of its stamped order, an id used twice, a post key posted
twice, a second clarifying question to a user who is still owed an answer, and a request created
from a message this chat never received or waiting on a dependency that cannot arrive. Those raise
``StateError``.

``results`` holds the answer of every request that is currently READY. ``ResultReady`` carries the
only copy of the answer text, and spec section 9 makes the release decision pure, so a request that
was READY when the process died has to be postable from rebuilt state; section 5's recovery list
names RUNNING requests and unconfirmed posts but not READY ones. An entry is written when a request
enters READY and dropped when it leaves, which is the restart amend, the cancel and the post that
the field's rule names and nothing else, because those three are the only ways out of READY. Both
moments are read from the state the machine returns rather than from the event, so a steer amend,
which never reaches a READY request and leaves a RUNNING one holding no answer, cannot clear one,
and a late result from a worker that is no longer active leaves the request in READY, so it never
overwrites the answer that was accepted. The two indexes therefore hold exactly the same request
ids, and every fold starting from ``empty`` keeps them in step. A ``ChatState`` built by hand with
the two out of step is a known limit rather than a defended path, of the same class as
``model_construct``: leaving READY with nothing held raises ``KeyError`` rather than a domain
error.

``RequestCreated`` is the one event that can see spec section 4's dependency clauses, because the
state machine sees one request and ``events.py`` sees one event, so this is where they are
enforced: the origin message must have been received and must carry the request's own ``seq``, and
every dependency must exist, be unfinished and come earlier. Intake drops a finished or unknown
dependency before the request is created, which is part 5.1's rule, so such a request reaching here
means a corrupted log rather than a race. The ``seq`` clause also makes a dependency cycle
unrepresentable. ``unblockable`` is the other side of the same rule and deliberately not its
mirror: creation refuses a dependency that has already finished, while a waiting request is
unblocked only once every dependency has.

Three pure helpers read the state and change nothing. ``unblockable`` names the waiting requests
the actor may queue, which it does in part 4.2, and ``requeue_on_recovery`` names the running
requests part 9.1 starts again. Both walk ``request_order``, so the ids come back in ``seq`` order
and cannot disagree with it. ``request_for_platform_message`` answers which request one of the
bot's own messages carried the answer to, which part 4.1's reply-to rule asks of every reply.

Nothing here de-duplicates by ``event_id``. Spec section 5 puts ``event_id UNIQUE`` in the store,
so ids are unique by construction in part 2.3 and a log that replays one event twice is a broken
store rather than something the projection absorbs; ``version`` therefore counts events applied.

Nothing here parses a ``post_key`` either. ``PostIntended`` carries ``request_id`` outright, the
whole event stays in ``pending_posts`` until its post is confirmed, and ``post_requests`` keeps
the key-to-request mapping afterwards, which is what ``request_for_platform_message`` reads to
walk from one of the bot's own messages back to the request it answered. Spec section 9 writes
the key as ``f"{request_id}:{revision}:{part}"``, so splitting it on a colon would answer the
same question in one line and is exactly what this module does not do: the format belongs to the
outbox, and a parsed key would be a second source of truth about which request a post answered
that drifts the moment the outbox changes it.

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
from typing import TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chatagent.domain.errors import StateError
from chatagent.domain.events import (
    MIN_MESSAGE_ID_COUNT,
    AmendRejected,
    BurstCollected,
    ChatterIgnored,
    ClarificationAbout,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    Event,
    FailureReason,
    FastTakeReady,
    IntakeDecided,
    MessageReceived,
    PostConfirmed,
    PostFailed,
    PostIntended,
    RequestAmended,
    RequestCancelled,
    RequestCreated,
    RequestRequeued,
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
from chatagent.domain.requests import Request, RequestState, is_terminal
from chatagent.domain.state_machine import create, transition

__all__ = [
    "ChatState",
    "OpenQuestion",
    "empty",
    "fold",
    "request_for_platform_message",
    "requeue_on_recovery",
    "unblockable",
]


type _RequestEvent = (
    RequestAmended
    | AmendRejected
    | RequestCancelled
    | RequestUnblocked
    | RequestRequeued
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
        KeyError: If the key is not in the mapping. Every caller either checks first or drops a
            key an invariant of the state puts there: a request that is leaving READY has an entry
            in ``results``, because entering READY is what wrote it.
    """
    remaining_entries = _mapping_copy(base)

    del remaining_entries[key]

    return remaining_entries


class OpenQuestion(BaseModel):
    """One clarifying question a user has been asked and has not yet answered."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField | None

    message_ids: tuple[MessageIdField, ...] = Field(min_length=MIN_MESSAGE_ID_COUNT)

    about: ClarificationAbout

    candidates: tuple[RequestIdField, ...] = ()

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
    def check_expiry_is_after_the_question(self) -> "OpenQuestion":
        """Reject a question whose window is empty or backwards.

        ``ClarificationAsked`` makes the same comparison on the event, and strictly, so this
        validator is unreachable through ``apply`` and is reached only by building an
        ``OpenQuestion`` directly. It is the same rule stated once more at the boundary of the
        state, not a second rule: a question that expires at or before the moment it was asked was
        never answerable, and the two layers have to agree on where the boundary is.

        Returns:
            The validated question.

        Raises:
            ValueError: If expires_at is not strictly later than asked_at.
        """
        if self.expires_at <= self.asked_at:
            backwards_message = (
                f"expires_at must be later than asked_at, got expires_at {self.expires_at} and "
                f"asked_at {self.asked_at}"
            )

            raise ValueError(backwards_message)

        return self


class ChatState(BaseModel):
    """What one chat's events add up to: its messages, its requests, its answers and its posts.

    ``results`` holds one ``ResultReady`` per request that is currently READY, so the answer a
    worker produced survives a rebuild and the release decision can stay pure. Every other index
    is keyed the way its events name it, and no field carries a default, so a new one fails loudly
    at every construction site rather than defaulting into silence.

    ``post_requests`` says which request each post answers, or ``None`` for one that answers no
    single request, such as an ack. It is written when the post is intended and **kept** when the
    post is confirmed, which is the point of it: ``pending_posts`` loses the entry at that moment,
    and the question "which request did this message of ours answer" is asked long afterwards,
    when somebody replies to it.

    ``failed_posts`` holds the reason each permanently refused key was given up on. A key is in
    at most one of pending, confirmed and failed, because both of the events that move it out of
    pending require it to be pending, and the release policy treats all three as decided, so a
    refused post is never planned again under the same key.

    ``started_at`` holds the newest ``WorkerStarted`` time per request, which the steer rule
    measures a run's age against. No event removes an entry.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chat_id: ChatIdField

    version: int = Field(ge=0)

    next_seq: SeqField

    messages: dict[MessageIdField, ChatMessage]

    requests: dict[RequestIdField, Request]

    request_order: tuple[RequestIdField, ...]

    attempts: dict[RequestIdField, int]

    started_at: dict[RequestIdField, UtcDatetime]

    results: dict[RequestIdField, ResultReady]

    fast_takes: dict[RequestIdField, FastTakeReady]

    open_questions: dict[UserIdField, OpenQuestion]

    pending_posts: dict[PostKeyField, PostIntended]

    confirmed_posts: dict[PostKeyField, MessageIdField]

    post_requests: dict[PostKeyField, RequestIdField | None]

    bot_messages: dict[MessageIdField, PostKeyField]

    settled_messages: frozenset[MessageIdField]

    failure_reasons: dict[RequestIdField, FailureReason]

    failed_posts: dict[PostKeyField, str]

    @property
    def pending_in_order(self) -> tuple[PostIntended, ...]:
        """Return the posts still waiting to be confirmed, oldest intention first.

        The outbox sends in the order it decided to post, so it needs the pending posts in the
        order they were appended rather than in whatever order a mapping iterates. ``pending_posts``
        is built by copying the previous mapping and adding one key, and a confirmation deletes one
        key from a copy, so insertion order is append order and a confirmation in the middle leaves
        the rest in order. This exposes that rather than leaving every caller to depend on it.

        It is derived rather than stored, so there is no second record of the order to disagree
        with the mapping. A key cannot be re-added once it is pending or confirmed, which is what
        makes "insertion order" well defined here.

        Returns:
            Every pending post, in the order its intention was appended.
        """
        ordered_posts: list[PostIntended] = []

        for one_post in self.pending_posts.values():
            ordered_posts.append(one_post)

        pending_in_order = tuple(ordered_posts)

        return pending_in_order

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
    decisions land.

    There is no tie-break, because a tie cannot arrive: ``_check_seq_is_not_already_taken`` has
    already refused a request at a position another one holds, so ``seq`` is a key over this
    chat's requests and sorting by it alone is a total order. Part 1.6 broke a tie by position in
    the current order instead, which claimed an order for two requests that the outbox had no
    order for; the sweep found the claim unexercised, and the answer was the rule rather than a
    better tie-break.

    Args:
        state: The state before the request was created.
        created: The request the creation event carries, at a seq no other request holds.

    Returns:
        Every request id, the new one included, in the order their messages arrived.
    """
    request_id_by_seq: dict[Seq, RequestId] = {}

    for existing_id in state.request_order:
        existing_request = state.requests[existing_id]

        request_id_by_seq[existing_request.seq] = existing_id

    request_id_by_seq[created.seq] = created.request_id

    ordered_seqs: list[Seq] = []

    for one_seq in request_id_by_seq:
        ordered_seqs.append(one_seq)

    ordered_seqs.sort()

    ordered_ids: list[RequestId] = []

    for one_seq in ordered_seqs:
        ordered_ids.append(request_id_by_seq[one_seq])

    new_order = tuple(ordered_ids)

    return new_order


class _StateChanges(TypedDict, total=False):
    """The fields one event changes, named so a handler cannot write a field that does not exist.

    Every key is one of ``ChatState``'s own fields and every value carries that field's type, so
    putting the wrong type in the right field, or inventing a field, is a type error rather than
    something only ``extra="forbid"`` and a re-validation would catch at runtime. ``total=False``
    because each handler returns only what its event changes.
    """

    version: int
    next_seq: Seq
    messages: dict[MessageId, ChatMessage]
    requests: dict[RequestId, Request]
    request_order: tuple[RequestId, ...]
    attempts: dict[RequestId, int]
    started_at: dict[RequestId, UtcDatetime]
    results: dict[RequestId, ResultReady]

    fast_takes: dict[RequestId, FastTakeReady]
    open_questions: dict[UserId, OpenQuestion]
    pending_posts: dict[PostKey, PostIntended]
    confirmed_posts: dict[PostKey, MessageId]
    post_requests: dict[PostKey, RequestId | None]
    bot_messages: dict[MessageId, PostKey]
    settled_messages: frozenset[MessageId]
    failure_reasons: dict[RequestId, FailureReason]
    failed_posts: dict[PostKey, str]


def _results_after_transition(
    state: ChatState,
    request_id: RequestId,
    state_before: RequestState,
    state_after: RequestState,
    event: Event,
) -> dict[RequestId, ResultReady]:
    """Return the held answers after one request moved between two states.

    The four moments the field's rule names are read off the pair of states rather than off the
    event, because the state machine decides what an event does and this projection only learns the
    answer. Entering READY is the one moment an answer is written, and the only event that can do
    it is a ``ResultReady`` the machine accepted, which is also the only event that carries the
    answer text. Leaving READY is the one moment an answer is dropped, and the three ways out are
    exactly the restart amend, the cancel and the post. A steer amend leaves a running request
    running and never reaches a ready one, so it drops nothing; a late or stale result from a
    worker that is no longer active leaves the request where it was, so a request already in READY
    keeps the answer that was accepted.

    Args:
        state: The state before the event.
        request_id: The request the event names.
        state_before: The state that request was in before the event.
        state_after: The state the state machine leaves it in.
        event: The event being applied, whose answer is kept when it is the one that was accepted.

    Returns:
        The held answers after the move, which is the index unchanged for any move that neither
        enters nor leaves READY.
    """
    was_ready = state_before == RequestState.READY

    is_ready = state_after == RequestState.READY

    if isinstance(event, ResultReady) and is_ready and not was_ready:
        answered_results = _mapping_with(state.results, request_id, event)

        return answered_results

    if was_ready and not is_ready:
        released_results = _mapping_without(state.results, request_id)

        return released_results

    unchanged_results = state.results

    return unchanged_results


def _transition_changes(
    state: ChatState,
    request_id: RequestId,
    event: Event,
) -> _StateChanges:
    """Return the changes made by moving the one request this event names.

    Args:
        state: The state before the event.
        request_id: The request the event names, which must already have been created.
        event: The event to hand to the state machine.

    Returns:
        The new requests index, with that one request replaced by what the event leaves behind,
        and the held answers that the move leaves behind.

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

    new_results = _results_after_transition(
        state,
        request_id,
        existing_request.state,
        moved_request.state,
        event,
    )

    changes: _StateChanges = {"requests": new_requests, "results": new_results}

    return changes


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


def _sorted_request_ids(ids: frozenset[RequestId]) -> list[RequestId]:
    """Return the given request ids in one fixed order.

    ``depends_on`` is a frozenset, so iterating it walks the ids in hash order, which differs
    between processes. Sorting first means two runs that refuse the same request name the same
    dependency in the message they raise.

    Args:
        ids: The request ids to order.

    Returns:
        The same ids as a list, in ascending order.
    """
    ordered_ids: list[RequestId] = []

    for one_id in ids:
        ordered_ids.append(one_id)

    ordered_ids.sort()

    return ordered_ids


def _check_request_comes_from_a_received_message(state: ChatState, created: Request) -> None:
    """Raise unless a request sits at the arrival position of a message that made it decidable.

    The request's ``seq`` is its place in the chat's arrival order and the outbox releases answers
    by it, so a position no message in this chat carries would order it against every other
    request by a number that means nothing. A request is decidable once the last message of its
    burst has arrived, and a clarified one only once its answer has, so any received message at or
    after its origin is a position it may legitimately take. Earlier than its origin is not. One
    position beyond them all is allowed: the next free one, which a request whose decision lagged
    behind a later request takes so its ack is still released after everything already acked.

    Args:
        state: The state before the creation.
        created: The request the creation event carries.

    Raises:
        StateError: If this chat has never received the origin message, or the request's seq
            belongs to no received message at or after it.
    """
    origin_message_id = created.origin_message_id

    origin_message = state.messages.get(origin_message_id)

    if origin_message is None:
        unknown_message = (
            f"request {created.request_id} comes from message {origin_message_id}, which this "
            f"chat has never received"
        )

        raise StateError(unknown_message)

    seq_belongs_to_a_deciding_message = False

    for one_message_id in state.messages:
        one_message = state.messages[one_message_id]

        sits_at_this_position = one_message.seq == created.seq

        arrived_no_earlier_than_the_origin = one_message.seq >= origin_message.seq

        if sits_at_this_position and arrived_no_earlier_than_the_origin:
            seq_belongs_to_a_deciding_message = True

    seq_is_the_next_free_position = created.seq == state.next_seq

    if not seq_belongs_to_a_deciding_message and not seq_is_the_next_free_position:
        mismatched_message = (
            f"request {created.request_id} is stamped seq {created.seq}, which is neither the "
            f"next free position {state.next_seq} nor a message this chat received at or after "
            f"its origin message {origin_message_id} at seq {origin_message.seq}"
        )

        raise StateError(mismatched_message)


def _check_seq_is_not_already_taken(state: ChatState, created: Request) -> None:
    """Raise unless the arrival position a request claims is one no other request of ours holds.

    ``seq`` is the request's place in the chat's arrival order, and spec section 9 releases
    answers strictly by it, so two requests at one position are two requests the outbox has no
    order for. In the real system a message originates at most one request and a request takes its
    message's ``seq``, so a duplicate is a log no actor could have written. Enforcing it here
    makes ``seq`` a key over this chat's requests, which is what lets ``_request_order_with`` sort
    by it with no tie-break and what makes a cycle through ``depends_on`` unrepresentable.

    Args:
        state: The state before the creation.
        created: The request the creation event carries.

    Raises:
        StateError: If another request of this chat is already stamped with that seq.
    """
    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        if one_request.seq == created.seq:
            taken_message = (
                f"request {created.request_id} is stamped seq {created.seq}, which request "
                f"{one_request_id} already holds"
            )

            raise StateError(taken_message)


def _check_dependencies_can_still_finish(state: ChatState, created: Request) -> None:
    """Raise unless every request this one waits for exists, is unfinished and came earlier.

    A request with dependencies is created WAITING and leaves that state only when every
    dependency has finished, so a dependency this chat never created, or one that finished before
    the request existed, is a request that waits for an event which can never legitimately arrive.
    Intake drops both kinds before creating the request, which is part 5.1's rule, so one that
    reaches here means a corrupted log. Requiring an earlier ``seq`` also makes a cycle
    unrepresentable, because two requests cannot each come before the other.

    Args:
        state: The state before the creation.
        created: The request the creation event carries.

    Raises:
        StateError: If a dependency is unknown to this chat, has already finished, or is stamped
            at the same position as the request or a later one.
    """
    dependency_ids = _sorted_request_ids(created.depends_on)

    for one_dependency_id in dependency_ids:
        dependency = state.requests.get(one_dependency_id)

        if dependency is None:
            unknown_message = (
                f"request {created.request_id} depends on request {one_dependency_id}, which this "
                f"chat has never created"
            )

            raise StateError(unknown_message)

        dependency_has_finished = is_terminal(dependency.state)

        if dependency_has_finished:
            finished_message = (
                f"request {created.request_id} depends on request {one_dependency_id}, which has "
                f"already finished in state {dependency.state}"
            )

            raise StateError(finished_message)

        if dependency.seq >= created.seq:
            later_message = (
                f"request {created.request_id} at seq {created.seq} depends on request "
                f"{one_dependency_id} at seq {dependency.seq}, which is not earlier"
            )

            raise StateError(later_message)


def _request_created_changes(state: ChatState, event: RequestCreated) -> _StateChanges:
    """Return the changes a created request makes: the request index and the arrival order.

    A request that took the next free position rather than its own message's advances ``next_seq``
    past it, so the position it reserved is never handed to a message as well.

    ``attempts`` is left alone, so a request that has never run has no entry at all rather than an
    entry of zero, and the first ``WorkerStarted`` makes it attempt one. ``results`` is left alone
    too: a created request has no answer in any state it can be created in.

    The two checks that read the rest of the chat run before ``create``, which reads nothing but
    the event: an id this chat does not know is a fact about the chat and belongs to this layer,
    so it is reported as such even when the request would also have failed the state machine's own
    consistency rules.

    Args:
        state: The state before the event.
        event: The RequestCreated event.

    Returns:
        The new request index and the new arrival order.

    Raises:
        StateError: If this chat has already created a request with that id, the origin message is
            unknown or stamped with another position, another request already holds that position,
            or a dependency is unknown, finished or not earlier than the request.
        IllegalTransition: If the request is not a consistent new request.
    """
    created_id = event.request.request_id

    request_is_known = created_id in state.requests

    if request_is_known:
        duplicate_message = f"request {created_id} has already been created"

        raise StateError(duplicate_message)

    _check_request_comes_from_a_received_message(state, event.request)

    _check_seq_is_not_already_taken(state, event.request)

    _check_dependencies_can_still_finish(state, event.request)

    created_request = create(event)

    new_requests = _mapping_with(state.requests, created_id, created_request)

    new_order = _request_order_with(state, created_request)

    changes: _StateChanges = {"requests": new_requests, "request_order": new_order}

    reservation_was_taken = created_request.seq == state.next_seq

    if reservation_was_taken:
        changes["next_seq"] = next_seq(state.next_seq)

    return changes


def _post_intended_changes(state: ChatState, event: PostIntended) -> _StateChanges:
    """Return the changes an intended post makes: the pending post, and the request it answers.

    A post key is the outbox's promise that one post is sent once, so a key that is already
    pending or already confirmed means the promise was made twice.

    ``post_requests`` is written here from the event's own ``request_id``, which is ``None`` for a
    post that answers no single request. The whole event is in ``pending_posts`` as well, so the
    mapping is a second copy of one field of it for as long as the post is pending; what it is for
    is afterwards, because ``PostConfirmed`` drops the pending entry and keeps this one.

    Args:
        state: The state before the event.
        event: The PostIntended event.

    Returns:
        The new pending posts and the new key-to-request mapping, plus the new request index and
        held answers when the post names a request. A full answer moves its request to POSTED,
        which is one of the three moments an answer stops being held.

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

    answered_request_id = event.request_id

    new_post_requests = _mapping_with(state.post_requests, post_key, answered_request_id)

    changes: _StateChanges = {
        "pending_posts": new_pending_posts,
        "post_requests": new_post_requests,
    }

    if answered_request_id is not None:
        posted_changes = _transition_changes(state, answered_request_id, event)

        changes.update(posted_changes)

    return changes


def _post_failed_changes(state: ChatState, event: PostFailed) -> _StateChanges:
    """Return the changes giving up on one post key the gateway refused permanently.

    The key leaves ``pending_posts`` so delivery stops retrying it and the queue behind it moves
    on, and the reason is kept in ``failed_posts`` so the log says why nothing was sent. The
    request is not touched: a post that will never go out is not an answer that was never produced.

    Args:
        state: The state before the event.
        event: The refusal, naming the key and the reason the gateway gave.

    Returns:
        The new pending posts and the new failed-post reasons.

    Raises:
        StateError: If the key is not pending, since there is nothing to give up on.
    """
    post_key = event.post_key

    key_is_pending = post_key in state.pending_posts

    if not key_is_pending:
        missing_message = f"post {post_key} is not waiting to be sent"

        raise StateError(missing_message)

    new_pending_posts = _mapping_without(state.pending_posts, post_key)

    new_failed_posts = _mapping_with(state.failed_posts, post_key, event.reason)

    changes: _StateChanges = {
        "pending_posts": new_pending_posts,
        "failed_posts": new_failed_posts,
    }

    return changes


def _post_confirmed_changes(state: ChatState, event: PostConfirmed) -> _StateChanges:
    """Return the changes a confirmation makes: the key moves, and the platform id is recorded.

    ``bot_messages`` maps a platform id to the post it came from, which part 4.1's rules read
    a reply to one of the bot's own messages. A reaction is not one of those: the gateway's
    ``react`` returns no id of its own, so the only id the actor can confirm a reaction with is the
    id of the message it reacted to, which belongs to a person. Indexing that would claim a user's
    message was written by the bot, and two reactions on one message would claim it twice, so a
    reaction moves to ``confirmed_posts`` and is left out of ``bot_messages``.

    ``post_requests`` is deliberately not touched. The pending entry goes, because the outbox is
    done with it, and the mapping from the key to the request it answered stays, because that is
    what a reply to one of the bot's own messages has to be resolved against later, long after the
    post was confirmed. Dropping it here would make ``request_for_platform_message`` answer only
    for posts that are still in flight, which is precisely the set it is never asked about.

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

    The window is not checked here. ``ClarificationAsked`` requires ``expires_at`` to be strictly
    later than ``at``, so a window that does not run forwards is refused before any fold sees it,
    and a copy of that rule in this handler would be a branch no valid event could reach.

    **It settles the messages it is about**, like an ``IntakeDecided``: asking is intake saying
    what the burst is, namely a question it cannot answer yet. Nothing else would settle them if
    the question ran out.

    Args:
        state: The state before the event.
        event: The ClarificationAsked event.

    Returns:
        The new open questions, one per user, and the messages the question settles.

    Raises:
        StateError: If that user already has an open question.
    """
    user_id = event.user_id

    user_is_already_asked = user_id in state.open_questions

    if user_is_already_asked:
        second_question_message = (
            f"user {user_id} already has an open clarifying question in this chat"
        )

        raise StateError(second_question_message)

    new_question = OpenQuestion(
        request_id=event.request_id,
        message_ids=event.message_ids,
        about=event.about,
        candidates=event.candidates,
        asked_at=event.at,
        expires_at=event.expires_at,
    )

    new_open_questions = _mapping_with(state.open_questions, user_id, new_question)

    new_settled_messages = _settled_messages_with(state, event.message_ids)

    changes: _StateChanges = {
        "open_questions": new_open_questions,
        "settled_messages": new_settled_messages,
    }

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


def _attempts_after_worker_started(state: ChatState, event: WorkerStarted) -> dict[RequestId, int]:
    """Return the attempt counts after one worker started, refusing a number out of step.

    The count is the chat's own, so the attempt a worker carries has to be the one after it: spec
    section 5 re-queues a running request "at attempt + 1", and section 8's retry budget is spent
    by attempts, so a number that disagrees with the count means the budget is being spent against
    a different ledger than the one being checked.

    A hedge is numbered against the same counter as any other attempt, because it is one: it runs
    a second worker, it costs a second model call, and the budget has to see both. That also makes
    the pair ordered, since the second of two workers started from one stale read of the counter
    would otherwise claim the number the first already took.

    Args:
        state: The state before the event.
        event: The WorkerStarted event, whose attempt must be the next one for its request.

    Returns:
        The attempt counts with this request's raised by one.

    Raises:
        StateError: If the attempt is not one past the count this chat has recorded.
    """
    request_id = event.request_id

    previous_attempts = state.attempts.get(request_id, 0)

    expected_attempt = previous_attempts + 1

    if event.attempt != expected_attempt:
        out_of_step_message = (
            f"worker {event.worker_id} started request {request_id} as attempt {event.attempt} "
            f"while this chat has recorded {previous_attempts} attempts and expects "
            f"attempt {expected_attempt}"
        )

        raise StateError(out_of_step_message)

    new_attempts = _mapping_with(state.attempts, request_id, expected_attempt)

    return new_attempts


def _started_at_after_worker_started(
    state: ChatState, event: WorkerStarted
) -> dict[RequestId, UtcDatetime]:
    """Return when each request's latest worker started, with this request's time the newest.

    The entry is overwritten rather than kept, because what the steer rule asks is how long the
    run that is going *now* has been going. A hedge overwrites it with its own start for the same
    reason: the pair is one run from the chat's point of view, and the later of the two starts is
    the one a steer would reach.

    Args:
        state: The state before the event.
        event: The start, which names the request and the time it began at.

    Returns:
        The new index, holding every earlier entry plus this one.
    """
    updated_times = _mapping_with(state.started_at, event.request_id, event.at)

    return updated_times


def _failure_reasons_after_worker_failed(
    state: ChatState, event: WorkerFailed
) -> dict[RequestId, FailureReason]:
    """Return the failure reasons after one worker gave up, with this request's reason the newest.

    Every ``WorkerFailed`` is recorded, not only the one that ends the request, because what the
    apology wants is the *last* thing that went wrong and a worker that failed while another was
    still live is still the most recent. Overwriting rather than appending is what makes it "last".

    Args:
        state: The state before the event.
        event: The failure, which names the request and the reason the worker gave.

    Returns:
        The new reason index, holding every earlier entry plus this one.
    """
    updated_reasons: dict[RequestId, FailureReason] = _mapping_copy(state.failure_reasons)

    updated_reasons[event.request_id] = event.reason

    return updated_reasons


def _request_event_changes(state: ChatState, event: _RequestEvent) -> _StateChanges:
    """Return the changes an event that names one request makes to the request index.

    Telemetry does not come through here. ``ToolCalled`` and ``ResultDiscarded`` are answered
    before this function, because they only raise the version: spec section 5 rebuilds a chat by
    folding every event from version 0, so a projection that refused to replay an event which by
    rule changes nothing would turn a harmless inconsistency into a chat that can never be rebuilt.

    The attempt number is checked after the move, not before. Whether a worker may start this
    request at all belongs to the state machine, so a start that no state allows is still reported
    as the illegal transition it is rather than as a counter that is out of step, and the counter
    is only read once the start is one the rules admit.

    Args:
        state: The state before the event.
        event: The event, which names the request it addresses.

    Returns:
        The new request index and held answers, plus the new attempt counts and start times when
        a worker started.

    Raises:
        StateError: If this chat has never created the request the event names, or a worker
            started it at an attempt that is not the next one.
        IllegalTransition: If no rule allows the event in the request's current state.
    """
    request_id = event.request_id

    changes = _transition_changes(state, request_id, event)

    if isinstance(event, WorkerStarted):
        new_attempts = _attempts_after_worker_started(state, event)

        changes["attempts"] = new_attempts

        new_started_at = _started_at_after_worker_started(state, event)

        changes["started_at"] = new_started_at

    if isinstance(event, WorkerFailed):
        new_failure_reasons = _failure_reasons_after_worker_failed(state, event)

        changes["failure_reasons"] = new_failure_reasons

    return changes


def _request_unblocked_changes(state: ChatState, event: RequestUnblocked) -> _StateChanges:
    """Return the changes queueing a waiting request whose dependencies have all finished.

    ``state_machine`` sees one request and cannot tell whether that request's dependencies have
    finished, so it queues whatever it is handed. This layer holds every request, so it is the only
    one that can check the condition ``SPEC.md`` section 4 writes for the move, and it refuses the
    event when the condition does not hold. ``unblockable`` computes the same condition for the
    actor to read, so the actor and the fold cannot disagree about it.

    Args:
        state: The state before the event.
        event: The RequestUnblocked event, which names the request to queue.

    Returns:
        The new request index.

    The dependency condition is checked only for a request that is actually waiting. Whether the
    move is legal at all from some other state belongs to the state machine, so an unblock aimed at
    a queued or finished request falls through and raises ``IllegalTransition`` as it always did,
    rather than being reported as a dependency problem it is not.

    Raises:
        StateError: If the request is waiting and is not one ``unblockable`` reports, or if this
            chat never created it.
        IllegalTransition: If the request is not waiting.
    """
    request_id = event.request_id

    known_request = state.requests.get(request_id)

    if known_request is not None and known_request.state == RequestState.WAITING:
        ready_to_queue = unblockable(state)

        request_is_ready = request_id in ready_to_queue

        if not request_is_ready:
            blocked_message = (
                f"request {request_id} cannot be unblocked yet, because its dependencies have not "
                f"all finished"
            )

            raise StateError(blocked_message)

    unblocked_changes = _transition_changes(state, request_id, event)

    return unblocked_changes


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

    if isinstance(event, IntakeDecided | ChatterIgnored):
        settled_changes = _settled_messages_changes(state, event)

        return settled_changes

    if isinstance(event, BurstCollected):
        no_changes: _StateChanges = {}

        return no_changes

    if isinstance(event, FastTakeReady):
        fast_take_changes = _fast_take_changes(state, event)

        return fast_take_changes

    if isinstance(event, ToolCalled | ResultDiscarded):
        telemetry_changes: _StateChanges = {}

        return telemetry_changes

    if isinstance(event, RequestUnblocked):
        unblocked_changes = _request_unblocked_changes(state, event)

        return unblocked_changes

    if isinstance(event, PostFailed):
        failed_changes = _post_failed_changes(state, event)

        return failed_changes

    request_changes = _request_event_changes(state, event)

    return request_changes


def _fast_take_changes(state: ChatState, event: FastTakeReady) -> _StateChanges:
    """Record one request's cheap first pass, so the policy can decide whether to post it.

    It is kept rather than discarded because the policy is pure: it reads the state and nothing
    else, so a take the fold threw away is one no post could ever quote. A second take for the same
    request replaces the first, which is the right answer for a value nobody has posted yet.

    The request's own state is untouched. A fast take is not an attempt and holds no slot, so this
    is a fact about what can be said rather than about what the request is doing.

    Args:
        state: The chat as it stands.
        event: The fast take that arrived.

    Returns:
        The new fast-take table.
    """
    new_fast_takes = _mapping_with(state.fast_takes, event.request_id, event)

    changes: _StateChanges = {"fast_takes": new_fast_takes}

    return changes


def _settled_messages_with(
    state: ChatState, settling_ids: tuple[MessageId, ...]
) -> frozenset[MessageId]:
    """Return the settled set with these ids added, which is the only way it ever grows.

    Three events settle messages and all three come through here, so there is one place that
    knows the set only ever grows and that adding an id already in it changes nothing.

    Args:
        state: The state before the event.
        settling_ids: The messages the event settles.

    Returns:
        The new set of settled message ids.
    """
    settled_ids: list[MessageId] = []

    for one_message_id in state.settled_messages:
        settled_ids.append(one_message_id)

    for one_message_id in settling_ids:
        settled_ids.append(one_message_id)

    new_settled_messages = frozenset(settled_ids)

    return new_settled_messages


def _settled_messages_changes(
    state: ChatState, event: IntakeDecided | ChatterIgnored
) -> _StateChanges:
    """Return the changes that record which messages intake has finished deciding about.

    A message is settled once intake has said what it is: a decision names it, it was chatter the
    bot stayed quiet about, or it was the burst a clarifying question was asked about. The release
    policy reads membership and nothing else — an ack may only overtake an earlier message that is
    in here, or one that has waited longer than ``ack_wait_s``.

    A decision settles every message in its burst at once, which is what makes a burst a burst.

    Args:
        state: The state before the event.
        event: The decision, or the deliberate silence, that settles one or more messages.

    Returns:
        The new set of settled message ids.
    """
    settling_ids: tuple[MessageId, ...] = ()

    event_is_a_decision = isinstance(event, IntakeDecided)

    if event_is_a_decision:
        settling_ids = event.message_ids

    if not event_is_a_decision:
        settling_ids = (event.message_id,)

    new_settled_messages = _settled_messages_with(state, settling_ids)

    changes: _StateChanges = {"settled_messages": new_settled_messages}

    return changes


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

    no_started_at: dict[RequestId, UtcDatetime] = {}

    no_results: dict[RequestId, ResultReady] = {}

    no_fast_takes: dict[RequestId, FastTakeReady] = {}

    no_open_questions: dict[UserId, OpenQuestion] = {}

    no_pending_posts: dict[PostKey, PostIntended] = {}

    no_confirmed_posts: dict[PostKey, MessageId] = {}

    no_post_requests: dict[PostKey, RequestId | None] = {}

    no_bot_messages: dict[MessageId, PostKey] = {}

    no_settled_messages: frozenset[MessageId] = frozenset()

    no_failure_reasons: dict[RequestId, FailureReason] = {}

    no_failed_posts: dict[PostKey, str] = {}

    empty_state = ChatState(
        chat_id=chat_id,
        version=no_events_applied,
        next_seq=FIRST_SEQ,
        messages=no_messages,
        requests=no_requests,
        request_order=no_request_order,
        attempts=no_attempts,
        started_at=no_started_at,
        results=no_results,
        fast_takes=no_fast_takes,
        open_questions=no_open_questions,
        pending_posts=no_pending_posts,
        confirmed_posts=no_confirmed_posts,
        post_requests=no_post_requests,
        settled_messages=no_settled_messages,
        failure_reasons=no_failure_reasons,
        failed_posts=no_failed_posts,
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


def _finished_request_ids(state: ChatState) -> set[RequestId]:
    """Return the ids of every request in this chat that has finished.

    Collecting them once keeps the dependency question one membership test per dependency, and it
    answers a dependency this chat never created without a lookup that could fail: an id that is
    in no request's place is not finished, so a request waiting on it stays waiting.

    Args:
        state: The state to read.

    Returns:
        The ids of the requests in POSTED, CANCELLED or FAILED.
    """
    finished_ids: set[RequestId] = set()

    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            finished_ids.add(one_request_id)

    return finished_ids


def _every_dependency_has_finished(request: Request, finished_ids: set[RequestId]) -> bool:
    """Report whether every request this one waits for has finished.

    Args:
        request: The waiting request.
        finished_ids: The ids of the requests that have finished.

    Returns:
        True when each id in depends_on names a finished request, False as soon as one does not.
    """
    for one_dependency_id in request.depends_on:
        dependency_has_finished = one_dependency_id in finished_ids

        if not dependency_has_finished:
            some_dependency_is_live = False

            return some_dependency_is_live

    all_dependencies_have_finished = True

    return all_dependencies_have_finished


def unblockable(state: ChatState) -> tuple[RequestId, ...]:
    """Return the waiting requests whose dependencies have all finished, in seq order.

    This names what the actor may queue; it emits one ``RequestUnblocked`` per id in part 4.2, and
    this function appends no event and changes nothing. A dependency counts as finished in POSTED,
    CANCELLED or FAILED, which is the asymmetry with creation: a request may not be created waiting
    on a dependency that has already finished, and it is unblocked only once every one of them
    has. Spec section 4 says "last dependency posted" and section 9's release rule holds an answer
    while a dependency is "not POSTED", so a dependent of a cancelled or failed request is
    unblocked here and would be held for ever there. **Part 3.1 decided that contradiction the same
    way this function does**: the release rule reads "not terminal", because a dependency that will
    never post would otherwise leave a request that was unblocked here, worked on and answered with
    its answer withheld for all time and nothing in the log saying why.

    The walk is over ``request_order``, which is kept in seq order, so the ids come back in seq
    order, and no two of them share a seq because the fold refuses a request at a position
    another one holds.

    Args:
        state: The state to read.

    Returns:
        The ids of the WAITING requests that may now be queued, in seq order, which is empty when
        none may.
    """
    finished_ids = _finished_request_ids(state)

    unblocked_ids: list[RequestId] = []

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_is_waiting = one_request.state == RequestState.WAITING

        if request_is_waiting:
            dependencies_have_finished = _every_dependency_has_finished(one_request, finished_ids)

            if dependencies_have_finished:
                unblocked_ids.append(one_request_id)

    ready_to_queue = tuple(unblocked_ids)

    return ready_to_queue


def requeue_on_recovery(state: ChatState) -> tuple[RequestId, ...]:
    """Return the requests that were running when the process stopped, in seq order.

    Spec section 5's crash recovery re-queues every RUNNING request at its current revision, which
    part 9.1 does by appending one ``RequestRequeued`` per id; no worker from the dead process will
    ever report on them, and ``RequestRequeued`` is the only way out of RUNNING that does not need
    one. This function names them and changes nothing.

    Args:
        state: The state rebuilt from the log.

    Returns:
        The ids of the RUNNING requests, in seq order, which is empty when none was running.
    """
    running_ids: list[RequestId] = []

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_is_running = one_request.state == RequestState.RUNNING

        if request_is_running:
            running_ids.append(one_request_id)

    to_requeue = tuple(running_ids)

    return to_requeue


def request_for_platform_message(state: ChatState, message_id: MessageId) -> RequestId | None:
    """Return the request one of the bot's own messages answered, or None if it answered none.

    The route is two lookups the fold has already recorded: ``bot_messages`` takes the platform id
    the gateway gave a post back to the post key it was sent under, and ``post_requests`` takes
    that key to the request the post answered. Part 4.1 reads it to tell what a reply to one of
    our messages is a reply *to*.

    The key is not parsed. Spec section 9 writes it as ``f"{request_id}:{revision}:{part}"``, so
    splitting it on the first colon would get the same answer with no state at all, and that is
    the thing this function exists not to do: the format belongs to the outbox, nothing validates
    it, and a parsed key would be a second source of truth about which request a post answered
    that goes wrong silently the moment the outbox changes the format or a request id contains a
    colon. ``PostIntended`` carries the request outright, so the mapping is carried in state.

    Args:
        state: The state to read.
        message_id: A platform message id, which may be one of the bot's or one of a person's.

    Returns:
        The request the post answered, or None when this chat never sent a post under that id, or
        the post it sent answered no one request, which is every ack, status and reaction.
    """
    post_key = state.bot_messages.get(message_id)

    if post_key is None:
        no_post_of_ours = None

        return no_post_of_ours

    answered_request_id = state.post_requests.get(post_key)

    return answered_request_id
