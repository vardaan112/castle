"""The discriminated union of every domain event, and its JSON round trip.

Every change to a chat is one of these events appended to the log, so the current state of a chat
is a fold over them and nothing else. Each event carries ``event_id``, ``chat_id``, ``at`` and the
``causation_id`` of the event that caused it, which is what makes a stored history explainable
after the fact.

``EventBase`` holds those four fields and is deliberately not a member of the union: it has no
``type`` field, so it cannot be parsed as an ``Event`` and cannot be appended. Only the
twenty-three concrete subclasses below are, each declaring ``type`` as a one-value ``Literal``
equal to its own class
name. That literal is the discriminator, so ``parse_event`` reads the ``type`` key first and
validates against exactly one class instead of trying all twenty-three and reporting the union's
errors together.

The validators here check one event against itself, never against history. That a result arrives
for a revision that is still current, or that a post key has not been used before, are facts about
other events, so they belong to the fold and the state machine rather than to a field constraint.
"""

from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.fields import (
    ArgsHashField,
    ChatIdField,
    EventIdField,
    MessageIdField,
    ModelCallIdField,
    PostKeyField,
    RequestIdField,
    RevisionField,
    UserIdField,
    UtcDatetime,
    WorkerIdField,
)
from chatagent.domain.ids import FIRST_REVISION
from chatagent.domain.messages import ChatMessage, OutgoingPost, Reaction
from chatagent.domain.requests import Request, RequestSpec, RequestState

__all__ = [
    "EVENT_ADAPTER",
    "EVENT_TYPE_NAMES",
    "FIRST_CHUNK_INDEX",
    "MAX_ANSWER_LENGTH",
    "MAX_CLARIFICATION_QUESTION_LENGTH",
    "MAX_FAST_TAKE_LENGTH",
    "MAX_TOOL_NAME_LENGTH",
    "MIN_ANSWER_LENGTH",
    "MIN_ATTEMPT",
    "MIN_CHUNK_COUNT",
    "MIN_CLARIFICATION_QUESTION_LENGTH",
    "MIN_MESSAGE_ID_COUNT",
    "MIN_TOOL_NAME_LENGTH",
    "AmendMode",
    "AmendRejected",
    "BurstCollected",
    "CancelChoicePath",
    "ChatterIgnored",
    "ClarificationAbout",
    "ClarificationAnswered",
    "ClarificationAsked",
    "ClarificationExpired",
    "DiscardReason",
    "Event",
    "EventBase",
    "FailureReason",
    "FastTakeReady",
    "IntakeDecided",
    "IntakeSource",
    "MessageReceived",
    "PostConfirmed",
    "PostFailed",
    "PostIntended",
    "PostPart",
    "RejectionReason",
    "RequestAmended",
    "RequestCancelled",
    "RequestCreated",
    "RequestRequeued",
    "RequestUnblocked",
    "RequeueReason",
    "ResultDiscarded",
    "ResultReady",
    "ToolCalled",
    "WorkerFailed",
    "WorkerStarted",
    "WorkerSteered",
    "dump_event",
    "parse_event",
]

MIN_MESSAGE_ID_COUNT = 1

MIN_ATTEMPT = 1

MIN_TOOL_NAME_LENGTH = 1

MAX_TOOL_NAME_LENGTH = 64

MIN_ANSWER_LENGTH = 1

MAX_ANSWER_LENGTH = 20000

MAX_FAST_TAKE_LENGTH = 1000
"""How long a quick take may be, which is far shorter than an answer on purpose.

The whole point is that it is cheap and arrives early. One that ran to the length of a real answer
would cost what the answer costs and say it worse, so the limit is part of the design rather than a
safety margin: the model is asked for 120 tokens and this is the ceiling that keeps it honest.
"""

MIN_CLARIFICATION_QUESTION_LENGTH = 1

MAX_CLARIFICATION_QUESTION_LENGTH = 500

IntakeSource = Literal["rule", "model", "fallback"]

AmendMode = Literal["in_place", "steer", "restart"]

ClarificationAbout = Literal["question", "cancel"]
"""What a clarifying question is trying to settle.

A ``question`` could not be read as a request at all, so the answer completes it and the
request that follows belongs at the original message's position. A ``cancel`` names which of
several live requests to drop; the original text carries no question, so folding it into the
answer would anchor a new request to a stop phrase."""

CancelChoicePath = Literal["rule", "model", "fallback"]
"""How a cancel clarification's answer was resolved, so a replay can tell the three apart."""

RejectionReason = Literal["already_posted"]

RequeueReason = Literal["crash_recovery"]

FailureReason = Literal[
    "rate_limited",
    "server_error",
    "timeout",
    "budget_turns",
    "budget_tokens",
    "budget_wall",
    "bad_request",
    "internal",
]

DiscardReason = Literal["stale_revision", "cancelled", "hedge_loser", "speculative"]

PostPart = Literal["ack", "cancel_ack", "status", "fast", "full", "clarify", "apology"]

MIN_FAILURE_REASON_LENGTH = 1

MAX_FAILURE_REASON_LENGTH = 500

FIRST_CHUNK_INDEX = 0
"""The chunk index of an unsplit post, and of the first chunk of a split one.

A post key carries a chunk suffix only above this index, so the first chunk of a long answer keys
exactly as a short answer would: the fence an answer is posted behind does not change because the
answer turned out to be long.
"""

MIN_CHUNK_COUNT = 1
"""The chunk count of a post that was not split, which is every post but a long answer."""


def _check_ids_are_unique(ids: tuple[str, ...], field_name: str) -> None:
    """Raise when a tuple of ids holds the same id twice.

    Args:
        ids: The ids to check, in the order they were given.
        field_name: The field the ids came from, named in any error message.

    Raises:
        ValueError: If any id appears more than once.
    """
    seen_ids: list[str] = []

    for one_id in ids:
        if one_id in seen_ids:
            duplicate_message = f"{field_name} must not repeat, got {one_id} twice"

            raise ValueError(duplicate_message)

        seen_ids.append(one_id)


class EventBase(BaseModel):
    """The four fields every event carries, and never a member of the union itself."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: EventIdField

    chat_id: ChatIdField

    at: UtcDatetime

    causation_id: EventIdField | None


class MessageReceived(EventBase):
    """The gateway delivered a message, already stamped with its per-chat arrival position."""

    type: Literal["MessageReceived"] = "MessageReceived"

    message: ChatMessage

    @model_validator(mode="after")
    def check_message_belongs_to_this_chat(self) -> "MessageReceived":
        """Reject a message that belongs to a different chat than the event.

        Returns:
            The validated event.

        Raises:
            ValueError: If message.chat_id differs from chat_id.
        """
        if self.message.chat_id != self.chat_id:
            mismatch_message = (
                f"message.chat_id must equal chat_id, got {self.message.chat_id} and {self.chat_id}"
            )

            raise ValueError(mismatch_message)

        return self


class BurstCollected(EventBase):
    """The debounce window closed, so one sender's run of messages is now one burst."""

    type: Literal["BurstCollected"] = "BurstCollected"

    user_id: UserIdField

    message_ids: tuple[MessageIdField, ...] = Field(min_length=MIN_MESSAGE_ID_COUNT)

    @model_validator(mode="after")
    def check_message_ids_are_unique(self) -> "BurstCollected":
        """Reject a burst that names the same message twice.

        Returns:
            The validated event.

        Raises:
            ValueError: If message_ids holds a duplicate.
        """
        _check_ids_are_unique(self.message_ids, "message_ids")

        return self


class IntakeDecided(EventBase):
    """Rules or the classifier returned a decision about a burst, with the raw output kept."""

    type: Literal["IntakeDecided"] = "IntakeDecided"

    message_ids: tuple[MessageIdField, ...] = Field(min_length=MIN_MESSAGE_ID_COUNT)

    decision: IntakeDecision

    source: IntakeSource

    model_call_id: ModelCallIdField | None

    @model_validator(mode="after")
    def check_message_ids_are_unique(self) -> "IntakeDecided":
        """Reject a decision that names the same message twice.

        Returns:
            The validated event.

        Raises:
            ValueError: If message_ids holds a duplicate.
        """
        _check_ids_are_unique(self.message_ids, "message_ids")

        return self

    @model_validator(mode="after")
    def check_model_call_id_matches_source(self) -> "IntakeDecided":
        """Reject a decision whose recorded model call does not agree with its source.

        A ``fallback`` may carry a call id or not, and both are legal: the runner falls back either
        because a reply could not be read, which leaves a call to point at, or because its retries
        ran out before any reply arrived, which leaves none. Requiring one would reject the second
        path, and forbidding one would throw away the only handle on the reply that failed.

        Returns:
            The validated event.

        Raises:
            ValueError: If model_call_id is missing for a model source, or set for a rule source.
        """
        source_is_model = self.source == "model"

        if source_is_model:
            if self.model_call_id is None:
                missing_message = "model_call_id must be set when source is model"

                raise ValueError(missing_message)

            return self

        source_is_fallback = self.source == "fallback"

        if source_is_fallback:
            return self

        if self.model_call_id is not None:
            unexpected_message = (
                f"model_call_id must be None unless source is model, got source {self.source}"
            )

            raise ValueError(unexpected_message)

        return self


class RequestCreated(EventBase):
    """The decision was ``new``, so a request now exists at its first revision."""

    type: Literal["RequestCreated"] = "RequestCreated"

    request: Request

    @model_validator(mode="after")
    def check_request_belongs_to_this_chat(self) -> "RequestCreated":
        """Reject a request that belongs to a different chat than the event.

        Returns:
            The validated event.

        Raises:
            ValueError: If request.chat_id differs from chat_id.
        """
        if self.request.chat_id != self.chat_id:
            mismatch_message = (
                f"request.chat_id must equal chat_id, got {self.request.chat_id} and {self.chat_id}"
            )

            raise ValueError(mismatch_message)

        return self

    @model_validator(mode="after")
    def check_request_is_newly_created(self) -> "RequestCreated":
        """Reject a request that has already been amended, posted or given a worker.

        Returns:
            The validated event.

        Raises:
            ValueError: If request.revision is past the first revision, posted_revision is set, or
                the request already holds an active worker.
        """
        if self.request.revision != FIRST_REVISION:
            revision_message = (
                f"request.revision must be {FIRST_REVISION} on creation, "
                f"got {self.request.revision}"
            )

            raise ValueError(revision_message)

        if self.request.posted_revision is not None:
            posted_message = (
                f"request.posted_revision must be None on creation, "
                f"got {self.request.posted_revision}"
            )

            raise ValueError(posted_message)

        if len(self.request.active_workers) > 0:
            workers_message = (
                f"request.active_workers must be empty on creation, "
                f"got {sorted(self.request.active_workers)}"
            )

            raise ValueError(workers_message)

        return self

    @model_validator(mode="after")
    def check_state_matches_dependencies(self) -> "RequestCreated":
        """Reject a created request whose state does not follow from its dependencies.

        Returns:
            The validated event.

        Raises:
            ValueError: If the request has dependencies and is not WAITING, or has none and is
                not QUEUED.
        """
        dependency_count = len(self.request.depends_on)

        has_dependencies = dependency_count > 0

        if has_dependencies:
            if self.request.state != RequestState.WAITING:
                waiting_message = (
                    f"request.state must be WAITING when depends_on is non-empty, "
                    f"got {self.request.state}"
                )

                raise ValueError(waiting_message)

            return self

        if self.request.state != RequestState.QUEUED:
            queued_message = (
                f"request.state must be QUEUED when depends_on is empty, got {self.request.state}"
            )

            raise ValueError(queued_message)

        return self


class RequestAmended(EventBase):
    """A valid amendment arrived, so the request moves to a new revision and spec."""

    type: Literal["RequestAmended"] = "RequestAmended"

    request_id: RequestIdField

    new_revision: RevisionField

    new_spec: RequestSpec

    amend_message_id: MessageIdField

    mode: AmendMode


class AmendRejected(EventBase):
    """An amendment arrived too late to change the request, so a follow-up request took its place.

    ``reason`` is a closed set with one member, ``already_posted``, for a request whose answer is
    already in the chat. Part 1.6 also carried ``request_terminal``, for a request that was
    cancelled or failed, and no history could ever write it: ``AmendRejected`` is legal in POSTED
    and nowhere else, so the literal named a state the rule table refuses. A vocabulary member
    that no row admits is a rule stated in one place and denied in another, so it is gone, and a
    second cause arrives here beside the row that lets it be written.

    Either way the amendment is not lost: ``follow_up_request_id`` names the new request that
    carries it, which is why the field is required and must differ from the request being amended.
    """

    type: Literal["AmendRejected"] = "AmendRejected"

    request_id: RequestIdField

    reason: RejectionReason

    follow_up_request_id: RequestIdField

    @model_validator(mode="after")
    def check_follow_up_is_a_different_request(self) -> "AmendRejected":
        """Reject a follow-up that points back at the request it follows.

        Returns:
            The validated event.

        Raises:
            ValueError: If follow_up_request_id equals request_id.
        """
        if self.follow_up_request_id == self.request_id:
            same_request_message = (
                f"follow_up_request_id must differ from request_id, got {self.request_id} twice"
            )

            raise ValueError(same_request_message)

        return self


class RequestCancelled(EventBase):
    """A valid cancel arrived, or a replacement superseded the request without a message."""

    type: Literal["RequestCancelled"] = "RequestCancelled"

    request_id: RequestIdField

    cancel_message_id: MessageIdField | None


class RequestUnblocked(EventBase):
    """Every request this one depended on has finished, so it may now be scheduled."""

    type: Literal["RequestUnblocked"] = "RequestUnblocked"

    request_id: RequestIdField


class RequestRequeued(EventBase):
    """A request that was running went back in the queue, so a fresh attempt can start.

    This is how crash recovery re-queues a RUNNING request: the process that owned its worker is
    gone, so no worker will ever report on it, and the fold has no other legal way out of RUNNING.
    ``reason`` is a closed set with one member today, so a second cause has to be named here
    rather than hidden inside an existing one.
    """

    type: Literal["RequestRequeued"] = "RequestRequeued"

    request_id: RequestIdField

    reason: RequeueReason


class WorkerStarted(EventBase):
    """The scheduler granted a slot, so a worker is now running this revision.

    ``hedge`` marks the second worker of a hedged pair, started alongside one that is already
    running the same revision rather than replacing it. It defaults to ``False`` because an
    ordinary attempt is the common case, and a hedged pair is only ever created on purpose.
    """

    type: Literal["WorkerStarted"] = "WorkerStarted"

    request_id: RequestIdField

    revision: RevisionField

    attempt: int = Field(ge=MIN_ATTEMPT)

    worker_id: WorkerIdField

    hedge: bool = False


class WorkerSteered(EventBase):
    """An amendment was injected into a running worker at a tool boundary."""

    type: Literal["WorkerSteered"] = "WorkerSteered"

    request_id: RequestIdField

    revision: RevisionField

    worker_id: WorkerIdField


class WorkerFailed(EventBase):
    """A worker gave up on one attempt, and says whether the request still has a future.

    ``will_retry`` only decides anything when this worker was the last one still live on the
    request: then ``True`` sends the request back to QUEUED for another attempt and ``False``
    sends it to FAILED. While another worker is still live, such as the other half of a hedged
    pair, the flag changes nothing, because that worker may still answer. This replaces the
    reading part 1.4 documented, where the flag chose between a retry and a separate event ending
    the request.
    """

    type: Literal["WorkerFailed"] = "WorkerFailed"

    request_id: RequestIdField

    revision: RevisionField

    attempt: int = Field(ge=MIN_ATTEMPT)

    worker_id: WorkerIdField

    reason: FailureReason

    will_retry: bool


class ToolCalled(EventBase):
    """A worker called a tool, with the arguments hashed so a repeat is visible in the log.

    ``as_of_bucket`` is which of the tool's cache buckets the call fell in, and it is what makes
    two reads either side of a boundary tell apart in the log: without it they carry the same tool,
    the same argument hash and ``cache_hit`` false twice, and a reader sees a cache that is not
    working. It is ``None`` whenever no bucket was computed: arguments that did not validate, a
    handler that raised, or an event stored before this field existed. That last case is why it
    defaults rather than being required: the sqlite store keeps event payloads as JSON and re-parses
    them, so a required field would make every already-stored ``ToolCalled`` unreadable.
    """

    type: Literal["ToolCalled"] = "ToolCalled"

    request_id: RequestIdField

    worker_id: WorkerIdField

    tool: str = Field(min_length=MIN_TOOL_NAME_LENGTH, max_length=MAX_TOOL_NAME_LENGTH)

    args_hash: ArgsHashField

    cache_hit: bool

    as_of_bucket: int | None = None


class ResultReady(EventBase):
    """A worker returned an answer for one revision, which the outbox may still fence."""

    type: Literal["ResultReady"] = "ResultReady"

    request_id: RequestIdField

    revision: RevisionField

    worker_id: WorkerIdField

    attempt: int = Field(ge=MIN_ATTEMPT)

    answer: str = Field(min_length=MIN_ANSWER_LENGTH, max_length=MAX_ANSWER_LENGTH)

    model_call_id: ModelCallIdField | None


class FastTakeReady(EventBase):
    """A cheap first pass came back for a deep request, so something can be said before the answer.

    A deep question takes minutes and a member who asked one is left wondering whether anything is
    happening. This is one short model call, made alongside the real work rather than instead of
    it, so there is something true to post in the meantime.

    It carries ``revision`` because the request can be amended while the fast take is in flight,
    and a quick take of a question nobody is asking any more is worse than silence. It is the
    policy's job to check that, not this event's.

    It changes no request state. The fast take is not an attempt and does not hold a slot: a
    request with one is still RUNNING its real worker, and a request whose fast take arrives after
    the full answer is a request that simply has nothing more to say.
    """

    type: Literal["FastTakeReady"] = "FastTakeReady"

    request_id: RequestIdField

    revision: RevisionField

    text: str = Field(min_length=MIN_ANSWER_LENGTH, max_length=MAX_FAST_TAKE_LENGTH)


class ResultDiscarded(EventBase):
    """The outbox threw a result away rather than post it, and says why and whose it was.

    ``worker_id`` is what makes a hedge loser identifiable in the log. A hedged pair produces two
    answers for one revision, the outbox posts one and discards the other, and until this field
    existed the discarded one could not say which of the two workers it came from, so the log
    recorded that a race had been lost without recording who lost it. It is optional because the
    outbox also fences results it cannot attribute to one worker, and a discard that cannot name
    one says so rather than naming the wrong one.

    Nothing here checks the worker against the request or the reason. Which workers a request has
    had is a fact about other events, which is the dividing line this module keeps.
    """

    type: Literal["ResultDiscarded"] = "ResultDiscarded"

    request_id: RequestIdField

    revision: RevisionField

    reason: DiscardReason

    worker_id: WorkerIdField | None


class PostIntended(EventBase):
    """The outbox decided to post, written down before the send so a retry cannot duplicate it."""

    type: Literal["PostIntended"] = "PostIntended"

    post_key: PostKeyField

    request_id: RequestIdField | None

    revision: RevisionField | None

    part: PostPart

    payload: OutgoingPost | Reaction

    chunk_index: int = Field(default=FIRST_CHUNK_INDEX, ge=FIRST_CHUNK_INDEX)

    chunk_count: int = Field(default=MIN_CHUNK_COUNT, ge=MIN_CHUNK_COUNT)

    @model_validator(mode="after")
    def check_the_chunk_numbering_is_usable(self) -> "PostIntended":
        """Reject a chunk numbered outside its own batch, or a chunked post that cannot be one.

        A long answer is posted as several events that share a request and a revision and differ
        only in ``chunk_index``, so the numbering is what tells a reader which part of the answer
        it is holding and how many parts there are. An index at or above the count describes a
        batch that cannot exist, and the two fields are the only record of it: the post key carries
        the index but is never parsed, and the text has had its own ``(i/n)`` suffix added by then,
        which is display rather than data.

        Only a full answer may be split. An ack is a reaction, a status line and an apology are one
        message each, and chunking any of them would post the same notice several times.

        Returns:
            The validated event.

        Raises:
            ValueError: If chunk_index is not below chunk_count, or a part other than full is
                split into more than one chunk.
        """
        if self.chunk_index >= self.chunk_count:
            numbering_message = (
                f"chunk_index must be below chunk_count, got index {self.chunk_index} "
                f"and count {self.chunk_count}"
            )

            raise ValueError(numbering_message)

        part_is_full = self.part == "full"

        is_split = self.chunk_count > MIN_CHUNK_COUNT

        if is_split and not part_is_full:
            split_message = f"only a full answer may be split into chunks, got part {self.part}"

            raise ValueError(split_message)

        return self

    @model_validator(mode="after")
    def check_full_answer_names_a_revision(self) -> "PostIntended":
        """Reject a full answer that does not say which request and revision it answers.

        This runs before the both-or-neither rule below, so a full answer that names a request
        but no revision is reported against the part that requires both.

        Returns:
            The validated event.

        Raises:
            ValueError: If part is full and request_id or revision is None.
        """
        part_is_full = self.part == "full"

        if not part_is_full:
            return self

        if self.request_id is None:
            missing_request_message = "request_id must be set when part is full"

            raise ValueError(missing_request_message)

        if self.revision is None:
            missing_revision_message = "revision must be set when part is full"

            raise ValueError(missing_revision_message)

        return self

    @model_validator(mode="after")
    def check_payload_belongs_to_this_chat(self) -> "PostIntended":
        """Reject a post whose payload names a different chat than the event.

        The event store is keyed by chat and the fold is per chat, so a post recorded under one
        chat with a payload addressed to another would replay cleanly and still be delivered to
        the wrong people. No per-chat projection can detect that, so it is rejected here.

        Returns:
            The validated event.

        Raises:
            ValueError: If the payload's chat_id differs from the event's chat_id.
        """
        if self.payload.chat_id != self.chat_id:
            mismatch_message = (
                f"payload.chat_id must equal chat_id, got {self.chat_id} and {self.payload.chat_id}"
            )

            raise ValueError(mismatch_message)

        return self

    @model_validator(mode="after")
    def check_payload_carries_the_same_post_key(self) -> "PostIntended":
        """Reject a post whose payload carries a different post key than the event.

        Crash recovery re-sends an intended post using the same post_key, and the gateway drops
        duplicates on that key. If the two keys could disagree, recovery would key off one and
        send the other, and the duplicate drop would not fire.

        Returns:
            The validated event.

        Raises:
            ValueError: If the payload's post_key differs from the event's post_key.
        """
        if self.payload.post_key != self.post_key:
            mismatch_message = (
                f"payload.post_key must equal post_key, got {self.post_key} "
                f"and {self.payload.post_key}"
            )

            raise ValueError(mismatch_message)

        return self

    @model_validator(mode="after")
    def check_request_and_revision_agree(self) -> "PostIntended":
        """Reject a post that names a request without a revision, or a revision without a request.

        Returns:
            The validated event.

        Raises:
            ValueError: If exactly one of request_id and revision is set.
        """
        has_request = self.request_id is not None

        has_revision = self.revision is not None

        if has_request != has_revision:
            mismatch_message = (
                f"request_id and revision must both be set or both be None, got request_id "
                f"{self.request_id} and revision {self.revision}"
            )

            raise ValueError(mismatch_message)

        return self


class PostConfirmed(EventBase):
    """The gateway confirmed an intended post, which closes the outbox entry for its key."""

    type: Literal["PostConfirmed"] = "PostConfirmed"

    post_key: PostKeyField

    platform_message_id: MessageIdField


class PostFailed(EventBase):
    """The gateway refused an intended post permanently, so the outbox gives up on that key.

    The key leaves ``pending_posts`` and the reason is kept in ``failed_posts``. The request does
    not move: a post that will never go out is not an answer that was never produced, and nothing
    about the request's own progress has changed.
    """

    type: Literal["PostFailed"] = "PostFailed"

    post_key: PostKeyField

    reason: str = Field(min_length=MIN_FAILURE_REASON_LENGTH, max_length=MAX_FAILURE_REASON_LENGTH)


class ChatterIgnored(EventBase):
    """The decision was ``chatter``, so the bot stayed quiet on purpose."""

    type: Literal["ChatterIgnored"] = "ChatterIgnored"

    message_id: MessageIdField


class ClarificationAsked(EventBase):
    """The bot asked one sender a clarifying question, which expires if nobody answers."""

    type: Literal["ClarificationAsked"] = "ClarificationAsked"

    user_id: UserIdField

    request_id: RequestIdField | None

    message_ids: tuple[MessageIdField, ...] = Field(min_length=MIN_MESSAGE_ID_COUNT)

    question: str = Field(
        min_length=MIN_CLARIFICATION_QUESTION_LENGTH,
        max_length=MAX_CLARIFICATION_QUESTION_LENGTH,
    )

    about: ClarificationAbout

    candidates: tuple[RequestIdField, ...] = ()

    model_call_id: ModelCallIdField | None

    expires_at: UtcDatetime

    @model_validator(mode="after")
    def check_message_ids_are_unique(self) -> "ClarificationAsked":
        """Reject a clarification that names the same message twice.

        Returns:
            The validated event.

        Raises:
            ValueError: If message_ids holds a duplicate.
        """
        _check_ids_are_unique(self.message_ids, "message_ids")

        return self

    @model_validator(mode="after")
    def check_expiry_is_after_the_question(self) -> "ClarificationAsked":
        """Reject a clarifying question whose window is empty or backwards.

        This compares two fields of one event, so it needs no clock and no history: a question
        that expires at or before the moment it was asked was never answerable, and the fold
        would have to absorb it as an impossible state. Both fields are ``UtcDatetime``, so both
        are aware and in UTC by the time this runs.

        Returns:
            The validated event.

        Raises:
            ValueError: If expires_at is not strictly later than at.
        """
        if self.expires_at <= self.at:
            backwards_message = (
                f"expires_at must be later than at, got {self.expires_at} and {self.at}"
            )

            raise ValueError(backwards_message)

        return self


class ClarificationAnswered(EventBase):
    """The sender answered the open clarifying question, so intake can run again.

    A cancel question also records what the answer chose and which of the three paths chose it, so
    a replay reaches the same cancellations without asking a model again.
    """

    type: Literal["ClarificationAnswered"] = "ClarificationAnswered"

    user_id: UserIdField

    answer_message_id: MessageIdField

    cancel_targets: tuple[RequestIdField, ...] = ()

    chosen_by: CancelChoicePath | None = None

    model_call_id: ModelCallIdField | None = None


class ClarificationExpired(EventBase):
    """The clarifying question timed out, so the bot stops waiting for an answer."""

    type: Literal["ClarificationExpired"] = "ClarificationExpired"

    user_id: UserIdField


Event = Annotated[
    MessageReceived
    | BurstCollected
    | IntakeDecided
    | RequestCreated
    | RequestAmended
    | AmendRejected
    | RequestCancelled
    | RequestUnblocked
    | RequestRequeued
    | WorkerStarted
    | WorkerSteered
    | WorkerFailed
    | ToolCalled
    | ResultReady
    | FastTakeReady
    | ResultDiscarded
    | PostIntended
    | PostConfirmed
    | PostFailed
    | ChatterIgnored
    | ClarificationAsked
    | ClarificationAnswered
    | ClarificationExpired,
    Field(discriminator="type"),
]

EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(Event)


def _collect_event_classes() -> tuple[type[EventBase], ...]:
    """Return every concrete event class the Event union holds, in the union's own order.

    Returns:
        The union's member classes, read off the annotation rather than listed again.
    """
    annotated_arguments = get_args(Event)

    union_alias = annotated_arguments[0]

    member_classes = get_args(union_alias)

    collected_classes: list[type[EventBase]] = []

    for one_class in member_classes:
        collected_classes.append(one_class)

    event_classes = tuple(collected_classes)

    return event_classes


def _collect_event_type_names(event_classes: tuple[type[EventBase], ...]) -> tuple[str, ...]:
    """Return the discriminator value each given event class declares.

    Args:
        event_classes: The event classes to read, in the order they should be reported.

    Returns:
        One type name per class, in the same order.
    """
    collected_names: list[str] = []

    for one_class in event_classes:
        type_field = one_class.model_fields["type"]

        literal_arguments = get_args(type_field.annotation)

        declared_value = literal_arguments[0]

        type_name = str(declared_value)

        collected_names.append(type_name)

    type_names = tuple(collected_names)

    return type_names


_EVENT_CLASSES = _collect_event_classes()

EVENT_TYPE_NAMES: tuple[str, ...] = _collect_event_type_names(_EVENT_CLASSES)


def parse_event(raw: str | bytes) -> Event:
    """Parse one event from its JSON form, choosing the class from the ``type`` key.

    Args:
        raw: The JSON text or bytes of a single event.

    Returns:
        The validated event, as the concrete class its type names.

    Raises:
        pydantic.ValidationError: If the JSON is malformed, names no known type, omits the type
            key, or fails any field or cross-field rule of the class it names.
    """
    parsed_event = EVENT_ADAPTER.validate_json(raw)

    return parsed_event


def dump_event(event: Event) -> str:
    """Dump one event to the JSON text ``parse_event`` reads back.

    Args:
        event: The event to serialise.

    Returns:
        The event's JSON text, including the ``type`` key that discriminates it.
    """
    dumped_bytes = EVENT_ADAPTER.dump_json(event)

    dumped_text = dumped_bytes.decode()

    return dumped_text
