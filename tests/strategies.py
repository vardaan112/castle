"""Shared Hypothesis strategies for the chatagent domain value types.

Every strategy builds its values through the public make_* constructors, so a value drawn in any
test has already passed the same validation production code uses.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timezone
from typing import Literal

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import (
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
from chatagent.domain.ids import (
    FIRST_REVISION,
    MAX_ID_LENGTH,
    ArgsHash,
    ChatId,
    EventId,
    MessageId,
    ModelCallId,
    PostKey,
    RequestId,
    Revision,
    Seq,
    UserId,
    WorkerId,
    make_args_hash,
    make_chat_id,
    make_event_id,
    make_message_id,
    make_model_call_id,
    make_post_key,
    make_request_id,
    make_revision,
    make_seq,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.messages import (
    MAX_EMOJI_LENGTH,
    MAX_TEXT_LENGTH,
    ChatMessage,
    OutgoingPost,
    Reaction,
)
from chatagent.domain.requests import (
    MAX_TICKERS,
    TICKER_PATTERN,
    CostClass,
    Request,
    RequestSpec,
    RequestState,
)

MAX_COUNTER_VALUE = 1_000_000


def has_visible_characters(raw: str) -> bool:
    """Report whether a string holds at least one non-whitespace character."""
    stripped_text = raw.strip()

    stripped_length = len(stripped_text)

    is_usable = stripped_length > 0

    return is_usable


RAW_ID_TEXT: SearchStrategy[str] = st.text(min_size=1, max_size=MAX_ID_LENGTH)

USABLE_ID_TEXT: SearchStrategy[str] = RAW_ID_TEXT.filter(has_visible_characters)

CHAT_IDS: SearchStrategy[ChatId] = USABLE_ID_TEXT.map(make_chat_id)

REQUEST_IDS: SearchStrategy[RequestId] = USABLE_ID_TEXT.map(make_request_id)

MESSAGE_IDS: SearchStrategy[MessageId] = USABLE_ID_TEXT.map(make_message_id)

USER_IDS: SearchStrategy[UserId] = USABLE_ID_TEXT.map(make_user_id)

EVENT_IDS: SearchStrategy[EventId] = USABLE_ID_TEXT.map(make_event_id)

WORKER_IDS: SearchStrategy[WorkerId] = USABLE_ID_TEXT.map(make_worker_id)

MODEL_CALL_IDS: SearchStrategy[ModelCallId] = USABLE_ID_TEXT.map(make_model_call_id)

POST_KEYS: SearchStrategy[PostKey] = USABLE_ID_TEXT.map(make_post_key)

ARGS_HASHES: SearchStrategy[ArgsHash] = USABLE_ID_TEXT.map(make_args_hash)

RAW_SEQ_NUMBERS: SearchStrategy[int] = st.integers(min_value=0, max_value=MAX_COUNTER_VALUE)

SEQS: SearchStrategy[Seq] = RAW_SEQ_NUMBERS.map(make_seq)

RAW_REVISION_NUMBERS: SearchStrategy[int] = st.integers(min_value=1, max_value=MAX_COUNTER_VALUE)

REVISIONS: SearchStrategy[Revision] = RAW_REVISION_NUMBERS.map(make_revision)


MIN_UTC_DATETIME = datetime(1970, 1, 1, tzinfo=UTC)

MAX_UTC_DATETIME = datetime(2100, 1, 1, tzinfo=UTC)

NAIVE_MIN_DATETIME = MIN_UTC_DATETIME.replace(tzinfo=None)

NAIVE_MAX_DATETIME = MAX_UTC_DATETIME.replace(tzinfo=None)

UTC_ZONES: SearchStrategy[timezone] = st.just(UTC)

UTC_DATETIMES: SearchStrategy[datetime] = st.datetimes(
    min_value=NAIVE_MIN_DATETIME,
    max_value=NAIVE_MAX_DATETIME,
    timezones=UTC_ZONES,
)

OPTIONAL_MESSAGE_IDS: SearchStrategy[MessageId | None] = st.one_of(st.none(), MESSAGE_IDS)

OPTIONAL_REQUEST_IDS: SearchStrategy[RequestId | None] = st.one_of(st.none(), REQUEST_IDS)

MESSAGE_TEXTS: SearchStrategy[str] = st.text(min_size=1, max_size=MAX_TEXT_LENGTH)

EMOJIS: SearchStrategy[str] = st.text(min_size=1, max_size=MAX_EMOJI_LENGTH)

QUESTIONS: SearchStrategy[str] = st.text(min_size=1, max_size=200)

TICKERS: SearchStrategy[str] = st.from_regex(TICKER_PATTERN, fullmatch=True)

TICKER_LISTS: SearchStrategy[list[str]] = st.lists(TICKERS, max_size=MAX_TICKERS, unique=True)


@st.composite
def draw_ticker_tuple(draw: st.DrawFn) -> tuple[str, ...]:
    """Draw a tuple of unique tickers, within the limit a spec allows."""
    ticker_list = draw(TICKER_LISTS)

    ticker_tuple = tuple(ticker_list)

    return ticker_tuple


TICKER_TUPLES: SearchStrategy[tuple[str, ...]] = draw_ticker_tuple()

COST_CLASS_VALUES: list[CostClass] = ["quick", "medium", "deep"]

COST_CLASSES: SearchStrategy[CostClass] = st.sampled_from(COST_CLASS_VALUES)

ALL_REQUEST_STATES = list(RequestState)

REQUEST_STATES: SearchStrategy[RequestState] = st.sampled_from(ALL_REQUEST_STATES)


@st.composite
def draw_chat_message(draw: st.DrawFn) -> ChatMessage:
    """Draw a valid ChatMessage whose reply_to never points at itself."""
    message_id = draw(MESSAGE_IDS)

    reply_to = draw(OPTIONAL_MESSAGE_IDS)

    if reply_to == message_id:
        reply_to = None

    chat_id = draw(CHAT_IDS)

    sender = draw(USER_IDS)

    text = draw(MESSAGE_TEXTS)

    received_at = draw(UTC_DATETIMES)

    seq = draw(SEQS)

    chat_message = ChatMessage(
        message_id=message_id,
        chat_id=chat_id,
        sender=sender,
        text=text,
        reply_to=reply_to,
        received_at=received_at,
        seq=seq,
    )

    return chat_message


@st.composite
def draw_outgoing_post(draw: st.DrawFn) -> OutgoingPost:
    """Draw a valid OutgoingPost."""
    post_key = draw(POST_KEYS)

    chat_id = draw(CHAT_IDS)

    text = draw(MESSAGE_TEXTS)

    reply_to = draw(OPTIONAL_MESSAGE_IDS)

    outgoing_post = OutgoingPost(
        post_key=post_key,
        chat_id=chat_id,
        text=text,
        reply_to=reply_to,
    )

    return outgoing_post


@st.composite
def draw_reaction(draw: st.DrawFn) -> Reaction:
    """Draw a valid Reaction."""
    post_key = draw(POST_KEYS)

    chat_id = draw(CHAT_IDS)

    message_id = draw(MESSAGE_IDS)

    emoji = draw(EMOJIS)

    reaction = Reaction(
        post_key=post_key,
        chat_id=chat_id,
        message_id=message_id,
        emoji=emoji,
    )

    return reaction


@st.composite
def draw_request_spec(draw: st.DrawFn) -> RequestSpec:
    """Draw a valid RequestSpec with unique tickers."""
    question = draw(QUESTIONS)

    tickers = draw(TICKER_TUPLES)

    as_of = draw(UTC_DATETIMES)

    cost_class = draw(COST_CLASSES)

    request_spec = RequestSpec(
        question=question,
        tickers=tickers,
        as_of=as_of,
        cost_class=cost_class,
    )

    return request_spec


REQUEST_SPECS: SearchStrategy[RequestSpec] = draw_request_spec()

DEPENDS_ON_SETS: SearchStrategy[frozenset[RequestId]] = st.frozensets(REQUEST_IDS, max_size=3)


@st.composite
def draw_request(draw: st.DrawFn) -> Request:
    """Draw a valid Request that respects the self-reference and posted-revision rules."""
    request_id = draw(REQUEST_IDS)

    drawn_depends_on = draw(DEPENDS_ON_SETS)

    own_id_set = {request_id}

    depends_on = drawn_depends_on - own_id_set

    replaces = draw(OPTIONAL_REQUEST_IDS)

    if replaces == request_id:
        replaces = None

    revision = draw(REVISIONS)

    state = draw(REQUEST_STATES)

    posted_revision = None

    if state == RequestState.POSTED:
        posted_revision = revision

    chat_id = draw(CHAT_IDS)

    requester = draw(USER_IDS)

    origin_message_id = draw(MESSAGE_IDS)

    seq = draw(SEQS)

    spec = draw(REQUEST_SPECS)

    request = Request(
        request_id=request_id,
        chat_id=chat_id,
        requester=requester,
        origin_message_id=origin_message_id,
        seq=seq,
        revision=revision,
        spec=spec,
        state=state,
        depends_on=depends_on,
        replaces=replaces,
        posted_revision=posted_revision,
    )

    return request


CHAT_MESSAGES: SearchStrategy[ChatMessage] = draw_chat_message()

OUTGOING_POSTS: SearchStrategy[OutgoingPost] = draw_outgoing_post()

REACTIONS: SearchStrategy[Reaction] = draw_reaction()

REQUESTS: SearchStrategy[Request] = draw_request()


STANDALONE_QUESTIONS: SearchStrategy[str] = st.text(max_size=200)

ANSWER_TEXTS: SearchStrategy[str] = st.text(min_size=1, max_size=200)

TOOL_NAMES: SearchStrategy[str] = st.text(min_size=1, max_size=64)

REJECTION_REASONS: SearchStrategy[str] = st.text(min_size=1, max_size=200)

ATTEMPTS: SearchStrategy[int] = st.integers(min_value=1, max_value=10)

FLAGS: SearchStrategy[bool] = st.booleans()

OPTIONAL_EVENT_IDS: SearchStrategy[EventId | None] = st.one_of(st.none(), EVENT_IDS)

OPTIONAL_MODEL_CALL_IDS: SearchStrategy[ModelCallId | None] = st.one_of(st.none(), MODEL_CALL_IDS)

MESSAGE_ID_LISTS: SearchStrategy[list[MessageId]] = st.lists(
    MESSAGE_IDS, min_size=1, max_size=4, unique=True
)

DISTINCT_REQUEST_ID_PAIRS: SearchStrategy[list[RequestId]] = st.lists(
    REQUEST_IDS, min_size=2, max_size=2, unique=True
)

IntakeKind = Literal["new", "amend", "cancel", "answer", "chatter"]

Confidence = Literal["high", "low"]

IntakeSource = Literal["rule", "model"]

AmendMode = Literal["in_place", "steer", "restart"]

DiscardReason = Literal["stale_revision", "cancelled", "hedge_loser", "speculative"]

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

PostPart = Literal["ack", "status", "fast", "full", "clarify", "apology"]

INTAKE_KIND_VALUES: list[IntakeKind] = ["new", "amend", "cancel", "answer", "chatter"]

INTAKE_KINDS: SearchStrategy[IntakeKind] = st.sampled_from(INTAKE_KIND_VALUES)

CONFIDENCE_VALUES: list[Confidence] = ["high", "low"]

CONFIDENCES: SearchStrategy[Confidence] = st.sampled_from(CONFIDENCE_VALUES)

INTAKE_SOURCE_VALUES: list[IntakeSource] = ["rule", "model"]

INTAKE_SOURCES: SearchStrategy[IntakeSource] = st.sampled_from(INTAKE_SOURCE_VALUES)

AMEND_MODE_VALUES: list[AmendMode] = ["in_place", "steer", "restart"]

AMEND_MODES: SearchStrategy[AmendMode] = st.sampled_from(AMEND_MODE_VALUES)

DISCARD_REASON_VALUES: list[DiscardReason] = [
    "stale_revision",
    "cancelled",
    "hedge_loser",
    "speculative",
]

DISCARD_REASONS: SearchStrategy[DiscardReason] = st.sampled_from(DISCARD_REASON_VALUES)

FAILURE_REASON_VALUES: list[FailureReason] = [
    "rate_limited",
    "server_error",
    "timeout",
    "budget_turns",
    "budget_tokens",
    "budget_wall",
    "bad_request",
    "internal",
]

FAILURE_REASONS: SearchStrategy[FailureReason] = st.sampled_from(FAILURE_REASON_VALUES)

LINKED_POST_PART_VALUES: list[PostPart] = [
    "ack",
    "status",
    "fast",
    "full",
    "clarify",
    "apology",
]

LINKED_POST_PARTS: SearchStrategy[PostPart] = st.sampled_from(LINKED_POST_PART_VALUES)

UNLINKED_POST_PART_VALUES: list[PostPart] = ["ack", "status", "fast", "clarify", "apology"]

UNLINKED_POST_PARTS: SearchStrategy[PostPart] = st.sampled_from(UNLINKED_POST_PART_VALUES)


@st.composite
def draw_message_id_tuple(draw: st.DrawFn) -> tuple[MessageId, ...]:
    """Draw a non-empty tuple of unique message ids."""
    message_id_list = draw(MESSAGE_ID_LISTS)

    message_id_tuple = tuple(message_id_list)

    return message_id_tuple


MESSAGE_ID_TUPLES: SearchStrategy[tuple[MessageId, ...]] = draw_message_id_tuple()


@st.composite
def draw_intake_decision(draw: st.DrawFn) -> IntakeDecision:
    """Draw a valid IntakeDecision with unique tickers and a question that may be empty."""
    kind = draw(INTAKE_KINDS)

    target_request_id = draw(OPTIONAL_REQUEST_IDS)

    standalone_question = draw(STANDALONE_QUESTIONS)

    tickers = draw(TICKER_TUPLES)

    depends_on = draw(DEPENDS_ON_SETS)

    cost_class = draw(COST_CLASSES)

    confidence = draw(CONFIDENCES)

    intake_decision = IntakeDecision(
        kind=kind,
        target_request_id=target_request_id,
        standalone_question=standalone_question,
        tickers=tickers,
        depends_on=depends_on,
        cost_class=cost_class,
        confidence=confidence,
    )

    return intake_decision


INTAKE_DECISIONS: SearchStrategy[IntakeDecision] = draw_intake_decision()


@dataclass(frozen=True)
class EventBaseValues:
    """The four fields every event carries, drawn once for whichever event needs them."""

    event_id: EventId

    chat_id: ChatId

    at: datetime

    causation_id: EventId | None


@st.composite
def draw_event_base_values(draw: st.DrawFn) -> EventBaseValues:
    """Draw the id, chat, timestamp and causation every event type shares."""
    event_id = draw(EVENT_IDS)

    chat_id = draw(CHAT_IDS)

    at = draw(UTC_DATETIMES)

    causation_id = draw(OPTIONAL_EVENT_IDS)

    base_values = EventBaseValues(
        event_id=event_id,
        chat_id=chat_id,
        at=at,
        causation_id=causation_id,
    )

    return base_values


EVENT_BASE_VALUES: SearchStrategy[EventBaseValues] = draw_event_base_values()


@st.composite
def draw_created_request(draw: st.DrawFn) -> Request:
    """Draw a Request in the shape a RequestCreated event requires."""
    request_id = draw(REQUEST_IDS)

    drawn_depends_on = draw(DEPENDS_ON_SETS)

    own_id_set = {request_id}

    depends_on = drawn_depends_on - own_id_set

    dependency_count = len(depends_on)

    state = RequestState.QUEUED

    if dependency_count > 0:
        state = RequestState.WAITING

    replaces = draw(OPTIONAL_REQUEST_IDS)

    if replaces == request_id:
        replaces = None

    chat_id = draw(CHAT_IDS)

    requester = draw(USER_IDS)

    origin_message_id = draw(MESSAGE_IDS)

    seq = draw(SEQS)

    spec = draw(REQUEST_SPECS)

    request = Request(
        request_id=request_id,
        chat_id=chat_id,
        requester=requester,
        origin_message_id=origin_message_id,
        seq=seq,
        revision=FIRST_REVISION,
        spec=spec,
        state=state,
        depends_on=depends_on,
        replaces=replaces,
        posted_revision=None,
    )

    return request


CREATED_REQUESTS: SearchStrategy[Request] = draw_created_request()


@st.composite
def draw_message_received(draw: st.DrawFn) -> MessageReceived:
    """Draw a MessageReceived whose message belongs to the event's own chat."""
    base_values = draw(EVENT_BASE_VALUES)

    chat_message = draw(CHAT_MESSAGES)

    chat_id = chat_message.chat_id

    event = MessageReceived(
        type="MessageReceived",
        event_id=base_values.event_id,
        chat_id=chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        message=chat_message,
    )

    return event


@st.composite
def draw_burst_collected(draw: st.DrawFn) -> BurstCollected:
    """Draw a BurstCollected naming at least one message, each once."""
    base_values = draw(EVENT_BASE_VALUES)

    user_id = draw(USER_IDS)

    message_ids = draw(MESSAGE_ID_TUPLES)

    event = BurstCollected(
        type="BurstCollected",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        user_id=user_id,
        message_ids=message_ids,
    )

    return event


@st.composite
def draw_intake_decided(draw: st.DrawFn) -> IntakeDecided:
    """Draw an IntakeDecided that names a model call exactly when the model decided."""
    base_values = draw(EVENT_BASE_VALUES)

    message_ids = draw(MESSAGE_ID_TUPLES)

    decision = draw(INTAKE_DECISIONS)

    source = draw(INTAKE_SOURCES)

    model_call_id = None

    if source == "model":
        model_call_id = draw(MODEL_CALL_IDS)

    event = IntakeDecided(
        type="IntakeDecided",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        message_ids=message_ids,
        decision=decision,
        source=source,
        model_call_id=model_call_id,
    )

    return event


@st.composite
def draw_request_created(draw: st.DrawFn) -> RequestCreated:
    """Draw a RequestCreated whose request is new, unposted and in the event's own chat."""
    base_values = draw(EVENT_BASE_VALUES)

    request = draw(CREATED_REQUESTS)

    chat_id = request.chat_id

    event = RequestCreated(
        type="RequestCreated",
        event_id=base_values.event_id,
        chat_id=chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request=request,
    )

    return event


@st.composite
def draw_request_amended(draw: st.DrawFn) -> RequestAmended:
    """Draw a RequestAmended carrying the new revision and the spec that replaces the old one."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    new_revision = draw(REVISIONS)

    new_spec = draw(REQUEST_SPECS)

    amend_message_id = draw(MESSAGE_IDS)

    mode = draw(AMEND_MODES)

    event = RequestAmended(
        type="RequestAmended",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        new_revision=new_revision,
        new_spec=new_spec,
        amend_message_id=amend_message_id,
        mode=mode,
    )

    return event


@st.composite
def draw_amend_rejected(draw: st.DrawFn) -> AmendRejected:
    """Draw an AmendRejected whose follow-up is a different request from the rejected one."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id_pair = draw(DISTINCT_REQUEST_ID_PAIRS)

    request_id = request_id_pair[0]

    follow_up_request_id = request_id_pair[1]

    reason = draw(REJECTION_REASONS)

    event = AmendRejected(
        type="AmendRejected",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        reason=reason,
        follow_up_request_id=follow_up_request_id,
    )

    return event


@st.composite
def draw_request_cancelled(draw: st.DrawFn) -> RequestCancelled:
    """Draw a RequestCancelled, which may or may not name the message that cancelled it."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    cancel_message_id = draw(OPTIONAL_MESSAGE_IDS)

    event = RequestCancelled(
        type="RequestCancelled",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        cancel_message_id=cancel_message_id,
    )

    return event


@st.composite
def draw_request_unblocked(draw: st.DrawFn) -> RequestUnblocked:
    """Draw a RequestUnblocked, the event that moves a waiting request into the queue."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    event = RequestUnblocked(
        type="RequestUnblocked",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
    )

    return event


@st.composite
def draw_request_failed(draw: st.DrawFn) -> RequestFailed:
    """Draw a RequestFailed carrying the reason the last attempt gave up for."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    last_reason = draw(FAILURE_REASONS)

    event = RequestFailed(
        type="RequestFailed",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        last_reason=last_reason,
    )

    return event


@st.composite
def draw_worker_started(draw: st.DrawFn) -> WorkerStarted:
    """Draw a WorkerStarted on an attempt counted from one."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    revision = draw(REVISIONS)

    attempt = draw(ATTEMPTS)

    worker_id = draw(WORKER_IDS)

    event = WorkerStarted(
        type="WorkerStarted",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        revision=revision,
        attempt=attempt,
        worker_id=worker_id,
    )

    return event


@st.composite
def draw_worker_steered(draw: st.DrawFn) -> WorkerSteered:
    """Draw a WorkerSteered, the amendment injected at a tool boundary."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    revision = draw(REVISIONS)

    worker_id = draw(WORKER_IDS)

    event = WorkerSteered(
        type="WorkerSteered",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        revision=revision,
        worker_id=worker_id,
    )

    return event


@st.composite
def draw_worker_failed(draw: st.DrawFn) -> WorkerFailed:
    """Draw a WorkerFailed carrying its reason and whether another attempt follows."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    revision = draw(REVISIONS)

    attempt = draw(ATTEMPTS)

    worker_id = draw(WORKER_IDS)

    reason = draw(FAILURE_REASONS)

    will_retry = draw(FLAGS)

    event = WorkerFailed(
        type="WorkerFailed",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        revision=revision,
        attempt=attempt,
        worker_id=worker_id,
        reason=reason,
        will_retry=will_retry,
    )

    return event


@st.composite
def draw_tool_called(draw: st.DrawFn) -> ToolCalled:
    """Draw a ToolCalled carrying the hashed arguments and whether the cache answered."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    worker_id = draw(WORKER_IDS)

    tool = draw(TOOL_NAMES)

    args_hash = draw(ARGS_HASHES)

    cache_hit = draw(FLAGS)

    event = ToolCalled(
        type="ToolCalled",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        worker_id=worker_id,
        tool=tool,
        args_hash=args_hash,
        cache_hit=cache_hit,
    )

    return event


@st.composite
def draw_result_ready(draw: st.DrawFn) -> ResultReady:
    """Draw a ResultReady carrying the answer and, when there was one, the model call."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    revision = draw(REVISIONS)

    worker_id = draw(WORKER_IDS)

    attempt = draw(ATTEMPTS)

    answer = draw(ANSWER_TEXTS)

    model_call_id = draw(OPTIONAL_MODEL_CALL_IDS)

    event = ResultReady(
        type="ResultReady",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        revision=revision,
        worker_id=worker_id,
        attempt=attempt,
        answer=answer,
        model_call_id=model_call_id,
    )

    return event


@st.composite
def draw_result_discarded(draw: st.DrawFn) -> ResultDiscarded:
    """Draw a ResultDiscarded carrying the reason the outbox fenced the result."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    revision = draw(REVISIONS)

    reason = draw(DISCARD_REASONS)

    event = ResultDiscarded(
        type="ResultDiscarded",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        revision=revision,
        reason=reason,
    )

    return event


@st.composite
def draw_post_intended(draw: st.DrawFn) -> PostIntended:
    """Draw a PostIntended that names a request and a revision together or names neither."""
    base_values = draw(EVENT_BASE_VALUES)

    post_key = draw(POST_KEYS)

    chat_id = base_values.chat_id

    payload_is_reaction = draw(FLAGS)

    if payload_is_reaction:
        reaction_message_id = draw(MESSAGE_IDS)

        emoji = draw(EMOJIS)

        payload = Reaction(
            post_key=post_key,
            chat_id=chat_id,
            message_id=reaction_message_id,
            emoji=emoji,
        )
    else:
        text = draw(MESSAGE_TEXTS)

        reply_to = draw(OPTIONAL_MESSAGE_IDS)

        payload = OutgoingPost(
            post_key=post_key,
            chat_id=chat_id,
            text=text,
            reply_to=reply_to,
        )

    post_is_linked = draw(FLAGS)

    if post_is_linked:
        request_id = draw(REQUEST_IDS)

        revision = draw(REVISIONS)

        part = draw(LINKED_POST_PARTS)
    else:
        request_id = None

        revision = None

        part = draw(UNLINKED_POST_PARTS)

    event = PostIntended(
        type="PostIntended",
        event_id=base_values.event_id,
        chat_id=chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        post_key=post_key,
        request_id=request_id,
        revision=revision,
        part=part,
        payload=payload,
    )

    return event


@st.composite
def draw_post_confirmed(draw: st.DrawFn) -> PostConfirmed:
    """Draw a PostConfirmed carrying the id the platform gave the post."""
    base_values = draw(EVENT_BASE_VALUES)

    post_key = draw(POST_KEYS)

    platform_message_id = draw(MESSAGE_IDS)

    event = PostConfirmed(
        type="PostConfirmed",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        post_key=post_key,
        platform_message_id=platform_message_id,
    )

    return event


@st.composite
def draw_chatter_ignored(draw: st.DrawFn) -> ChatterIgnored:
    """Draw a ChatterIgnored naming the message the bot stayed quiet about."""
    base_values = draw(EVENT_BASE_VALUES)

    message_id = draw(MESSAGE_IDS)

    event = ChatterIgnored(
        type="ChatterIgnored",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        message_id=message_id,
    )

    return event


@st.composite
def draw_clarification_asked(draw: st.DrawFn) -> ClarificationAsked:
    """Draw a ClarificationAsked naming at least one prompting message, each once."""
    base_values = draw(EVENT_BASE_VALUES)

    user_id = draw(USER_IDS)

    request_id = draw(OPTIONAL_REQUEST_IDS)

    message_ids = draw(MESSAGE_ID_TUPLES)

    question = draw(QUESTIONS)

    expires_at = draw(UTC_DATETIMES)

    event = ClarificationAsked(
        type="ClarificationAsked",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        user_id=user_id,
        request_id=request_id,
        message_ids=message_ids,
        question=question,
        expires_at=expires_at,
    )

    return event


@st.composite
def draw_clarification_answered(draw: st.DrawFn) -> ClarificationAnswered:
    """Draw a ClarificationAnswered naming the message that answered the question."""
    base_values = draw(EVENT_BASE_VALUES)

    user_id = draw(USER_IDS)

    answer_message_id = draw(MESSAGE_IDS)

    event = ClarificationAnswered(
        type="ClarificationAnswered",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        user_id=user_id,
        answer_message_id=answer_message_id,
    )

    return event


@st.composite
def draw_clarification_expired(draw: st.DrawFn) -> ClarificationExpired:
    """Draw a ClarificationExpired, the event that closes an unanswered question."""
    base_values = draw(EVENT_BASE_VALUES)

    user_id = draw(USER_IDS)

    event = ClarificationExpired(
        type="ClarificationExpired",
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        user_id=user_id,
    )

    return event


MESSAGE_RECEIVED_EVENTS: SearchStrategy[MessageReceived] = draw_message_received()

BURST_COLLECTED_EVENTS: SearchStrategy[BurstCollected] = draw_burst_collected()

INTAKE_DECIDED_EVENTS: SearchStrategy[IntakeDecided] = draw_intake_decided()

REQUEST_CREATED_EVENTS: SearchStrategy[RequestCreated] = draw_request_created()

REQUEST_AMENDED_EVENTS: SearchStrategy[RequestAmended] = draw_request_amended()

AMEND_REJECTED_EVENTS: SearchStrategy[AmendRejected] = draw_amend_rejected()

REQUEST_CANCELLED_EVENTS: SearchStrategy[RequestCancelled] = draw_request_cancelled()

REQUEST_UNBLOCKED_EVENTS: SearchStrategy[RequestUnblocked] = draw_request_unblocked()

REQUEST_FAILED_EVENTS: SearchStrategy[RequestFailed] = draw_request_failed()

WORKER_STARTED_EVENTS: SearchStrategy[WorkerStarted] = draw_worker_started()

WORKER_STEERED_EVENTS: SearchStrategy[WorkerSteered] = draw_worker_steered()

WORKER_FAILED_EVENTS: SearchStrategy[WorkerFailed] = draw_worker_failed()

TOOL_CALLED_EVENTS: SearchStrategy[ToolCalled] = draw_tool_called()

RESULT_READY_EVENTS: SearchStrategy[ResultReady] = draw_result_ready()

RESULT_DISCARDED_EVENTS: SearchStrategy[ResultDiscarded] = draw_result_discarded()

POST_INTENDED_EVENTS: SearchStrategy[PostIntended] = draw_post_intended()

POST_CONFIRMED_EVENTS: SearchStrategy[PostConfirmed] = draw_post_confirmed()

CHATTER_IGNORED_EVENTS: SearchStrategy[ChatterIgnored] = draw_chatter_ignored()

CLARIFICATION_ASKED_EVENTS: SearchStrategy[ClarificationAsked] = draw_clarification_asked()

CLARIFICATION_ANSWERED_EVENTS: SearchStrategy[ClarificationAnswered] = draw_clarification_answered()

CLARIFICATION_EXPIRED_EVENTS: SearchStrategy[ClarificationExpired] = draw_clarification_expired()

ALL_EVENT_STRATEGIES: list[SearchStrategy[Event]] = [
    MESSAGE_RECEIVED_EVENTS,
    BURST_COLLECTED_EVENTS,
    INTAKE_DECIDED_EVENTS,
    REQUEST_CREATED_EVENTS,
    REQUEST_AMENDED_EVENTS,
    AMEND_REJECTED_EVENTS,
    REQUEST_CANCELLED_EVENTS,
    REQUEST_UNBLOCKED_EVENTS,
    REQUEST_FAILED_EVENTS,
    WORKER_STARTED_EVENTS,
    WORKER_STEERED_EVENTS,
    WORKER_FAILED_EVENTS,
    TOOL_CALLED_EVENTS,
    RESULT_READY_EVENTS,
    RESULT_DISCARDED_EVENTS,
    POST_INTENDED_EVENTS,
    POST_CONFIRMED_EVENTS,
    CHATTER_IGNORED_EVENTS,
    CLARIFICATION_ASKED_EVENTS,
    CLARIFICATION_ANSWERED_EVENTS,
    CLARIFICATION_EXPIRED_EVENTS,
]

EVENTS: SearchStrategy[Event] = st.one_of(ALL_EVENT_STRATEGIES)
