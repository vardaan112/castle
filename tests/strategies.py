"""Shared Hypothesis strategies for the chatagent domain value types and the port value types.

The model port's values live here too, at the end of the module. They are not domain types, but
they are frozen pydantic values built through ``tests/builders.py`` exactly like the domain's, and
part 2.6's hash and round-trip properties, part 2.7's workers and any later recording test all
want the same request strategy. A second strategies module would have had to restate the same
builder-routing rule and the same closed-set-read-from-``src`` rule, so one module keeps both.


Every strategy builds its values through ``tests/builders.py``, which is the one place in the test
suite that names a model's fields, so a value drawn in any test has already passed the same
validation production code uses and no field list is stated twice.

Every closed set a strategy samples from is read off the ``Literal`` alias in ``src`` with
``get_args`` rather than written out again here. Part 1.3 wrote the seven event aliases out as an
independent oracle, which was a legitimate reason and a recorded drift risk: adding a member in
``src`` left the strategy sampling the old set with no test noticing. Reading the alias removes
the risk without losing anything, because the oracle that matters is the one in
``tests/unit/domain/test_events.py``, which asserts what the alias holds.

A strategy that draws the two sides of a cross-field rule independently generates values the rule
forbids, and those draws shrink to a validation error rather than to anything about the subject
under test. Part 1.5 measured 103 of 300 ``ClarificationAsked`` events carrying a window that
closed before it opened. So every cross-field rule here is satisfied by construction: a derived
value, a filtered draw or a pair drawn as a pair, never two independent draws and a hope. The
clarification window is drawn as a strictly positive offset from ``at``, and the other rules are
named in the composite that keeps them.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import get_args

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy
from pydantic import BaseModel, JsonValue

from chatagent.domain.decisions import (
    KINDS_REQUIRING_A_QUESTION,
    Confidence,
    IntakeDecision,
    IntakeKind,
)
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    MAX_FAST_TAKE_LENGTH,
    MIN_ANSWER_LENGTH,
    MIN_CHUNK_COUNT,
    AmendMode,
    AmendRejected,
    BurstCollected,
    ChatterIgnored,
    ClarificationAbout,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    DiscardReason,
    Event,
    FailureReason,
    FastTakeReady,
    IntakeDecided,
    IntakeSource,
    MessageReceived,
    PostConfirmed,
    PostFailed,
    PostIntended,
    PostPart,
    RejectionReason,
    RequestAmended,
    RequestCancelled,
    RequestCreated,
    RequestRequeued,
    RequestUnblocked,
    RequeueReason,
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
    InboundMessage,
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
from chatagent.ports.model import (
    ContentBlock,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from tests.builders import (
    make_amend_rejected,
    make_burst_collected,
    make_chat_message,
    make_chatter_ignored,
    make_clarification_answered,
    make_clarification_asked,
    make_clarification_expired,
    make_fast_take_ready,
    make_inbound_message,
    make_intake_decided,
    make_intake_decision,
    make_message_received,
    make_model_message,
    make_model_request,
    make_model_response,
    make_named_tool_choice,
    make_outgoing_post,
    make_post_confirmed,
    make_post_failed,
    make_post_intended,
    make_reaction,
    make_redacted_thinking_block,
    make_request,
    make_request_amended,
    make_request_cancelled,
    make_request_created,
    make_request_requeued,
    make_request_spec,
    make_request_unblocked,
    make_result_discarded,
    make_result_ready,
    make_text_block,
    make_thinking_block,
    make_tool_called,
    make_tool_result_block,
    make_tool_spec,
    make_tool_use_block,
    make_worker_failed,
    make_worker_started,
    make_worker_steered,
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

FAILURE_REASON_TEXTS: SearchStrategy[str] = st.text(min_size=1, max_size=120)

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

MIN_CLARIFICATION_WINDOW = timedelta(microseconds=1)

MAX_CLARIFICATION_WINDOW = timedelta(days=1)

CLARIFICATION_WINDOWS: SearchStrategy[timedelta] = st.timedeltas(
    min_value=MIN_CLARIFICATION_WINDOW,
    max_value=MAX_CLARIFICATION_WINDOW,
)

OPTIONAL_MESSAGE_IDS: SearchStrategy[MessageId | None] = st.one_of(st.none(), MESSAGE_IDS)

OPTIONAL_REQUEST_IDS: SearchStrategy[RequestId | None] = st.one_of(st.none(), REQUEST_IDS)

OPTIONAL_WORKER_IDS: SearchStrategy[WorkerId | None] = st.one_of(st.none(), WORKER_IDS)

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

COST_CLASS_VALUES: list[CostClass] = list(get_args(CostClass))

COST_CLASSES: SearchStrategy[CostClass] = st.sampled_from(COST_CLASS_VALUES)

ALL_REQUEST_STATES = list(RequestState)

REQUEST_STATES: SearchStrategy[RequestState] = st.sampled_from(ALL_REQUEST_STATES)


@st.composite
def draw_inbound_message(draw: st.DrawFn) -> InboundMessage:
    """Draw a valid InboundMessage whose reply_to never points at itself."""
    message_id = draw(MESSAGE_IDS)

    reply_to = draw(OPTIONAL_MESSAGE_IDS)

    if reply_to == message_id:
        reply_to = None

    chat_id = draw(CHAT_IDS)

    sender = draw(USER_IDS)

    text = draw(MESSAGE_TEXTS)

    received_at = draw(UTC_DATETIMES)

    inbound_message = make_inbound_message(
        message_id=message_id,
        chat_id=chat_id,
        sender=sender,
        text=text,
        reply_to=reply_to,
        received_at=received_at,
    )

    return inbound_message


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

    chat_message = make_chat_message(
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

    outgoing_post = make_outgoing_post(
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

    reaction = make_reaction(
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

    request_spec = make_request_spec(
        question=question,
        tickers=tickers,
        as_of=as_of,
        cost_class=cost_class,
    )

    return request_spec


REQUEST_SPECS: SearchStrategy[RequestSpec] = draw_request_spec()

DEPENDS_ON_SETS: SearchStrategy[frozenset[RequestId]] = st.frozensets(REQUEST_IDS, max_size=3)

ACTIVE_WORKER_SETS: SearchStrategy[frozenset[WorkerId]] = st.frozensets(WORKER_IDS, max_size=2)

NO_ACTIVE_WORKERS: frozenset[WorkerId] = frozenset()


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

    active_workers = draw(ACTIVE_WORKER_SETS)

    request = make_request(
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
        active_workers=active_workers,
    )

    return request


INBOUND_MESSAGES: SearchStrategy[InboundMessage] = draw_inbound_message()

CHAT_MESSAGES: SearchStrategy[ChatMessage] = draw_chat_message()

OUTGOING_POSTS: SearchStrategy[OutgoingPost] = draw_outgoing_post()

REACTIONS: SearchStrategy[Reaction] = draw_reaction()

REQUESTS: SearchStrategy[Request] = draw_request()


STANDALONE_QUESTIONS: SearchStrategy[str] = st.text(max_size=200)

REQUIRED_STANDALONE_QUESTIONS: SearchStrategy[str] = st.text(min_size=1, max_size=200)

ANSWER_TEXTS: SearchStrategy[str] = st.text(min_size=1, max_size=200)

TOOL_NAMES: SearchStrategy[str] = st.text(min_size=1, max_size=64)

REJECTION_REASON_VALUES: list[RejectionReason] = list(get_args(RejectionReason))

REJECTION_REASONS: SearchStrategy[RejectionReason] = st.sampled_from(REJECTION_REASON_VALUES)

REQUEUE_REASON_VALUES: list[RequeueReason] = list(get_args(RequeueReason))

REQUEUE_REASONS: SearchStrategy[RequeueReason] = st.sampled_from(REQUEUE_REASON_VALUES)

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

FULL_POST_PART = "full"

INTAKE_KIND_VALUES: list[IntakeKind] = list(get_args(IntakeKind))

INTAKE_KINDS: SearchStrategy[IntakeKind] = st.sampled_from(INTAKE_KIND_VALUES)

CLARIFICATION_ABOUT_VALUES: list[ClarificationAbout] = list(get_args(ClarificationAbout))

CLARIFICATION_ABOUTS: SearchStrategy[ClarificationAbout] = st.sampled_from(
    CLARIFICATION_ABOUT_VALUES
)

CONFIDENCE_VALUES: list[Confidence] = list(get_args(Confidence))

CONFIDENCES: SearchStrategy[Confidence] = st.sampled_from(CONFIDENCE_VALUES)

AS_OF_BUCKETS: SearchStrategy[int | None] = st.one_of(
    st.none(), st.integers(min_value=0, max_value=1_000_000)
)
"""Which cache bucket a tool call fell in, or None for a call that never reached one."""

INTAKE_SOURCE_VALUES: list[IntakeSource] = list(get_args(IntakeSource))

INTAKE_SOURCES: SearchStrategy[IntakeSource] = st.sampled_from(INTAKE_SOURCE_VALUES)

AMEND_MODE_VALUES: list[AmendMode] = list(get_args(AmendMode))

AMEND_MODES: SearchStrategy[AmendMode] = st.sampled_from(AMEND_MODE_VALUES)

DISCARD_REASON_VALUES: list[DiscardReason] = list(get_args(DiscardReason))

DISCARD_REASONS: SearchStrategy[DiscardReason] = st.sampled_from(DISCARD_REASON_VALUES)

FAILURE_REASON_VALUES: list[FailureReason] = list(get_args(FailureReason))

FAILURE_REASONS: SearchStrategy[FailureReason] = st.sampled_from(FAILURE_REASON_VALUES)

LINKED_POST_PART_VALUES: list[PostPart] = list(get_args(PostPart))

LINKED_POST_PARTS: SearchStrategy[PostPart] = st.sampled_from(LINKED_POST_PART_VALUES)


def parts_that_need_no_request() -> list[PostPart]:
    """Return every post part except the full answer, which must name a request and a revision."""
    collected_parts: list[PostPart] = []

    for one_part in LINKED_POST_PART_VALUES:
        if one_part == FULL_POST_PART:
            continue

        collected_parts.append(one_part)

    return collected_parts


UNLINKED_POST_PART_VALUES: list[PostPart] = parts_that_need_no_request()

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

    kind_needs_a_question = kind in KINDS_REQUIRING_A_QUESTION

    if kind_needs_a_question:
        standalone_question = draw(REQUIRED_STANDALONE_QUESTIONS)
    else:
        standalone_question = draw(STANDALONE_QUESTIONS)

    tickers = draw(TICKER_TUPLES)

    depends_on = draw(DEPENDS_ON_SETS)

    cost_class = draw(COST_CLASSES)

    confidence = draw(CONFIDENCES)

    intake_decision = make_intake_decision(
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

    request = make_request(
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
        active_workers=NO_ACTIVE_WORKERS,
    )

    return request


CREATED_REQUESTS: SearchStrategy[Request] = draw_created_request()


@st.composite
def draw_message_received(draw: st.DrawFn) -> MessageReceived:
    """Draw a MessageReceived whose message belongs to the event's own chat."""
    base_values = draw(EVENT_BASE_VALUES)

    chat_message = draw(CHAT_MESSAGES)

    chat_id = chat_message.chat_id

    event = make_message_received(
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

    event = make_burst_collected(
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

    event = make_intake_decided(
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

    event = make_request_created(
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

    event = make_request_amended(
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

    event = make_amend_rejected(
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

    event = make_request_cancelled(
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

    event = make_request_unblocked(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
    )

    return event


@st.composite
def draw_request_requeued(draw: st.DrawFn) -> RequestRequeued:
    """Draw a RequestRequeued carrying the reason the request went back in the queue."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    reason = draw(REQUEUE_REASONS)

    event = make_request_requeued(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        reason=reason,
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

    hedge = draw(FLAGS)

    event = make_worker_started(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        revision=revision,
        attempt=attempt,
        worker_id=worker_id,
        hedge=hedge,
    )

    return event


@st.composite
def draw_worker_steered(draw: st.DrawFn) -> WorkerSteered:
    """Draw a WorkerSteered, the amendment injected at a tool boundary."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    revision = draw(REVISIONS)

    worker_id = draw(WORKER_IDS)

    event = make_worker_steered(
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

    event = make_worker_failed(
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

    as_of_bucket = draw(AS_OF_BUCKETS)

    event = make_tool_called(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        worker_id=worker_id,
        tool=tool,
        args_hash=args_hash,
        cache_hit=cache_hit,
        as_of_bucket=as_of_bucket,
    )

    return event


@st.composite
def draw_fast_take_ready(draw: st.DrawFn) -> FastTakeReady:
    """Draw a FastTakeReady carrying the revision it is a take of and its short text."""
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    revision = draw(REVISIONS)

    text = draw(st.text(min_size=MIN_ANSWER_LENGTH, max_size=MAX_FAST_TAKE_LENGTH))

    event = make_fast_take_ready(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        revision=revision,
        text=text,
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

    event = make_result_ready(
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
    """Draw a ResultDiscarded carrying the reason the outbox fenced the result, and whose it was.

    ``worker_id`` is drawn optional rather than always set, because both are legal and a discard
    that can name no worker is the half nothing else in the suite builds.
    """
    base_values = draw(EVENT_BASE_VALUES)

    request_id = draw(REQUEST_IDS)

    revision = draw(REVISIONS)

    reason = draw(DISCARD_REASONS)

    worker_id = draw(OPTIONAL_WORKER_IDS)

    event = make_result_discarded(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        request_id=request_id,
        revision=revision,
        reason=reason,
        worker_id=worker_id,
    )

    return event


@st.composite
def draw_post_intended(draw: st.DrawFn) -> PostIntended:
    """Draw a PostIntended that names a request and a revision together or names neither.

    The payload is built with the event's own chat and post key, which three of the event's four
    cross-field rules require, and the part is drawn from the set the linkage allows, which is the
    fourth.
    """
    base_values = draw(EVENT_BASE_VALUES)

    post_key = draw(POST_KEYS)

    chat_id = base_values.chat_id

    payload_is_reaction = draw(FLAGS)

    payload: OutgoingPost | Reaction

    if payload_is_reaction:
        reaction_message_id = draw(MESSAGE_IDS)

        emoji = draw(EMOJIS)

        payload = make_reaction(
            post_key=post_key,
            chat_id=chat_id,
            message_id=reaction_message_id,
            emoji=emoji,
        )
    else:
        text = draw(MESSAGE_TEXTS)

        reply_to = draw(OPTIONAL_MESSAGE_IDS)

        payload = make_outgoing_post(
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

    event = make_post_intended(
        event_id=base_values.event_id,
        chat_id=chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        post_key=post_key,
        request_id=request_id,
        revision=revision,
        part=part,
        payload=payload,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return event


@st.composite
def draw_post_confirmed(draw: st.DrawFn) -> PostConfirmed:
    """Draw a PostConfirmed carrying the id the platform gave the post."""
    base_values = draw(EVENT_BASE_VALUES)

    post_key = draw(POST_KEYS)

    platform_message_id = draw(MESSAGE_IDS)

    event = make_post_confirmed(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        post_key=post_key,
        platform_message_id=platform_message_id,
    )

    return event


@st.composite
def draw_post_failed(draw: st.DrawFn) -> PostFailed:
    """Draw a PostFailed naming the key the gateway refused and the reason it gave."""
    base_values = draw(EVENT_BASE_VALUES)

    post_key = draw(POST_KEYS)

    reason = draw(FAILURE_REASON_TEXTS)

    event = make_post_failed(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        post_key=post_key,
        reason=reason,
    )

    return event


@st.composite
def draw_chatter_ignored(draw: st.DrawFn) -> ChatterIgnored:
    """Draw a ChatterIgnored naming the message the bot stayed quiet about."""
    base_values = draw(EVENT_BASE_VALUES)

    message_id = draw(MESSAGE_IDS)

    event = make_chatter_ignored(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        message_id=message_id,
    )

    return event


@st.composite
def draw_clarification_asked(draw: st.DrawFn) -> ClarificationAsked:
    """Draw a ClarificationAsked whose window opens when it is asked and closes after that.

    The window is an offset from ``at`` rather than a second independent timestamp. Drawn
    independently, 103 of 300 of these events closed before they opened, which is a window no
    clock can produce and which shrinks to a validation error instead of to anything about
    clarifications.
    """
    base_values = draw(EVENT_BASE_VALUES)

    user_id = draw(USER_IDS)

    request_id = draw(OPTIONAL_REQUEST_IDS)

    message_ids = draw(MESSAGE_ID_TUPLES)

    question = draw(QUESTIONS)

    window = draw(CLARIFICATION_WINDOWS)

    about = draw(CLARIFICATION_ABOUTS)

    model_call_id = draw(OPTIONAL_MODEL_CALL_IDS)

    expires_at = base_values.at + window

    event = make_clarification_asked(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        user_id=user_id,
        request_id=request_id,
        message_ids=message_ids,
        question=question,
        about=about,
        model_call_id=model_call_id,
        expires_at=expires_at,
        candidates=(),
    )

    return event


@st.composite
def draw_clarification_answered(draw: st.DrawFn) -> ClarificationAnswered:
    """Draw a ClarificationAnswered naming the message that answered the question."""
    base_values = draw(EVENT_BASE_VALUES)

    user_id = draw(USER_IDS)

    answer_message_id = draw(MESSAGE_IDS)

    event = make_clarification_answered(
        event_id=base_values.event_id,
        chat_id=base_values.chat_id,
        at=base_values.at,
        causation_id=base_values.causation_id,
        user_id=user_id,
        answer_message_id=answer_message_id,
        cancel_targets=(),
        chosen_by=None,
        model_call_id=None,
    )

    return event


@st.composite
def draw_clarification_expired(draw: st.DrawFn) -> ClarificationExpired:
    """Draw a ClarificationExpired, the event that closes an unanswered question."""
    base_values = draw(EVENT_BASE_VALUES)

    user_id = draw(USER_IDS)

    event = make_clarification_expired(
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

REQUEST_REQUEUED_EVENTS: SearchStrategy[RequestRequeued] = draw_request_requeued()

WORKER_STARTED_EVENTS: SearchStrategy[WorkerStarted] = draw_worker_started()

WORKER_STEERED_EVENTS: SearchStrategy[WorkerSteered] = draw_worker_steered()

WORKER_FAILED_EVENTS: SearchStrategy[WorkerFailed] = draw_worker_failed()

TOOL_CALLED_EVENTS: SearchStrategy[ToolCalled] = draw_tool_called()

RESULT_READY_EVENTS: SearchStrategy[ResultReady] = draw_result_ready()

FAST_TAKE_TEXTS: SearchStrategy[str] = st.text(
    min_size=MIN_ANSWER_LENGTH, max_size=MAX_FAST_TAKE_LENGTH
)

FAST_TAKE_READY_EVENTS: SearchStrategy[FastTakeReady] = draw_fast_take_ready()

RESULT_DISCARDED_EVENTS: SearchStrategy[ResultDiscarded] = draw_result_discarded()

POST_INTENDED_EVENTS: SearchStrategy[PostIntended] = draw_post_intended()

POST_CONFIRMED_EVENTS: SearchStrategy[PostConfirmed] = draw_post_confirmed()

POST_FAILED_EVENTS: SearchStrategy[PostFailed] = draw_post_failed()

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
    REQUEST_REQUEUED_EVENTS,
    WORKER_STARTED_EVENTS,
    WORKER_STEERED_EVENTS,
    WORKER_FAILED_EVENTS,
    TOOL_CALLED_EVENTS,
    RESULT_READY_EVENTS,
    FAST_TAKE_READY_EVENTS,
    RESULT_DISCARDED_EVENTS,
    POST_INTENDED_EVENTS,
    POST_CONFIRMED_EVENTS,
    POST_FAILED_EVENTS,
    CHATTER_IGNORED_EVENTS,
    CLARIFICATION_ASKED_EVENTS,
    CLARIFICATION_ANSWERED_EVENTS,
    CLARIFICATION_EXPIRED_EVENTS,
]

EVENTS: SearchStrategy[Event] = st.one_of(ALL_EVENT_STRATEGIES)


MAX_JSON_LEAVES = 6

MAX_JSON_CONTAINER_SIZE = 3

MAX_JSON_TEXT_LENGTH = 12

MAX_JSON_INTEGER = 1_000_000

MAX_MODEL_TEXT_LENGTH = 40

MAX_BLOCK_ID_LENGTH = 16

MAX_BLOCKS_PER_MESSAGE = 3

MAX_MESSAGES_PER_REQUEST = 3

MAX_TOOLS_PER_REQUEST = 2

MAX_TOKEN_BUDGET = 200_000

MAX_TOKEN_COUNT = 1_000_000

MIN_TEMPERATURE = 0.0

MAX_TEMPERATURE = 1.0

JSON_TEXTS: SearchStrategy[str] = st.text(max_size=MAX_JSON_TEXT_LENGTH)

JSON_LEAVES: SearchStrategy[JsonValue] = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-MAX_JSON_INTEGER, max_value=MAX_JSON_INTEGER),
    st.floats(allow_nan=False, allow_infinity=False),
    JSON_TEXTS,
)


def extend_json(children: SearchStrategy[JsonValue]) -> SearchStrategy[JsonValue]:
    """Return the strategy for one more level of JSON around an inner strategy.

    ``canonical_json`` has no rendering for a non-string object key and no rendering for bytes, so
    the only containers here are a list and an object whose keys are strings, which is also all
    JSON itself has.

    Args:
        children: The strategy for the values one level down.

    Returns:
        Lists and objects of those values.
    """
    json_lists = st.lists(children, max_size=MAX_JSON_CONTAINER_SIZE)

    json_objects = st.dictionaries(JSON_TEXTS, children, max_size=MAX_JSON_CONTAINER_SIZE)

    extended = st.one_of(json_lists, json_objects)

    return extended


JSON_VALUES: SearchStrategy[JsonValue] = st.recursive(
    JSON_LEAVES, extend_json, max_leaves=MAX_JSON_LEAVES
)


def literal_values_of(model_type: type[BaseModel], field_name: str) -> list[str]:
    """Return the members of one model field's ``Literal`` annotation.

    The closed sets on the model port are written inline on the fields rather than as named
    aliases, so this reads them off the model the way the strategies above read a named alias with
    ``get_args``: a fourth purpose or a fifth stop reason is drawn from the moment it is declared,
    instead of being missed by a list repeated here.

    Args:
        model_type: The model whose field to read.
        field_name: The field whose ``Literal`` members are wanted.

    Returns:
        The members, as text.
    """
    field_info = model_type.model_fields[field_name]

    annotation = field_info.annotation

    members = get_args(annotation)

    values: list[str] = []

    for one_member in members:
        values.append(str(one_member))

    return values


def tool_choice_names() -> list[ToolChoice]:
    """Return the three bare tool choices, read off the ``ToolChoice`` alias.

    The alias is a union of a ``Literal`` and a model, so the names come from the first arm. A
    fourth bare choice is drawn as soon as it is added to the alias.

    Returns:
        The bare choices, in the order the alias declares them.
    """
    union_members = get_args(ToolChoice)

    literal_member = union_members[0]

    literal_values = get_args(literal_member)

    names: list[ToolChoice] = []

    for one_value in literal_values:
        names.append(one_value)

    return names


MODEL_PURPOSE_VALUES = literal_values_of(ModelRequest, "purpose")

MODEL_ROLE_VALUES = literal_values_of(ModelMessage, "role")

STOP_REASON_VALUES = literal_values_of(ModelResponse, "stop_reason")

TOOL_CHOICE_NAME_VALUES = tool_choice_names()

MODEL_PURPOSES: SearchStrategy[str] = st.sampled_from(MODEL_PURPOSE_VALUES)

MODEL_ROLES: SearchStrategy[str] = st.sampled_from(MODEL_ROLE_VALUES)

STOP_REASONS: SearchStrategy[str] = st.sampled_from(STOP_REASON_VALUES)

MODEL_TEXTS: SearchStrategy[str] = st.text(max_size=MAX_MODEL_TEXT_LENGTH)

BLOCK_IDS: SearchStrategy[str] = st.text(max_size=MAX_BLOCK_ID_LENGTH)

MODEL_NAMES: SearchStrategy[str] = st.text(max_size=MAX_BLOCK_ID_LENGTH)

TOKEN_BUDGETS: SearchStrategy[int] = st.integers(min_value=1, max_value=MAX_TOKEN_BUDGET)

TOKEN_COUNTS: SearchStrategy[int] = st.integers(min_value=0, max_value=MAX_TOKEN_COUNT)

TEMPERATURES: SearchStrategy[float] = st.floats(
    min_value=MIN_TEMPERATURE, max_value=MAX_TEMPERATURE
)


@st.composite
def draw_text_block(draw: st.DrawFn) -> TextBlock:
    """Draw one block of plain model text."""
    text = draw(MODEL_TEXTS)

    block = make_text_block(text=text)

    return block


@st.composite
def draw_thinking_block(draw: st.DrawFn) -> ThinkingBlock:
    """Draw one block of the model's own reasoning, with the signature it arrived with."""
    thinking = draw(MODEL_TEXTS)

    signature = draw(BLOCK_IDS)

    block = make_thinking_block(thinking=thinking, signature=signature)

    return block


@st.composite
def draw_redacted_thinking_block(draw: st.DrawFn) -> RedactedThinkingBlock:
    """Draw one block of reasoning the provider encrypted on its way out."""
    data = draw(BLOCK_IDS)

    block = make_redacted_thinking_block(data=data)

    return block


@st.composite
def draw_tool_use_block(draw: st.DrawFn) -> ToolUseBlock:
    """Draw the model asking for one tool, with arbitrary JSON arguments."""
    block_id = draw(BLOCK_IDS)

    tool_name = draw(TOOL_NAMES)

    tool_input = draw(JSON_VALUES)

    block = make_tool_use_block(id=block_id, name=tool_name, input=tool_input)

    return block


@st.composite
def draw_tool_result_block(draw: st.DrawFn) -> ToolResultBlock:
    """Draw what one tool returned, under the id the model asked with."""
    tool_use_id = draw(BLOCK_IDS)

    content = draw(MODEL_TEXTS)

    is_error = draw(st.booleans())

    block = make_tool_result_block(tool_use_id=tool_use_id, content=content, is_error=is_error)

    return block


TEXT_BLOCKS: SearchStrategy[TextBlock] = draw_text_block()

TOOL_USE_BLOCKS: SearchStrategy[ToolUseBlock] = draw_tool_use_block()

TOOL_RESULT_BLOCKS: SearchStrategy[ToolResultBlock] = draw_tool_result_block()

THINKING_BLOCKS: SearchStrategy[ThinkingBlock] = draw_thinking_block()

REDACTED_THINKING_BLOCKS: SearchStrategy[RedactedThinkingBlock] = draw_redacted_thinking_block()

CONTENT_BLOCKS: SearchStrategy[ContentBlock] = st.one_of(
    TEXT_BLOCKS,
    TOOL_USE_BLOCKS,
    TOOL_RESULT_BLOCKS,
    THINKING_BLOCKS,
    REDACTED_THINKING_BLOCKS,
)
"""Every arm of the port's `ContentBlock` union, so a property over blocks sees all five.

The two thinking arms were added on 2026-11-27 with the arms themselves. Leaving them out would
have meant the round-trip property never drew one, which is the gap the A3 agent flagged and could
not close from the files it owned.
"""


@st.composite
def draw_block_tuple(draw: st.DrawFn) -> tuple[ContentBlock, ...]:
    """Draw a short tuple of content blocks, which may be empty."""
    block_list = draw(st.lists(CONTENT_BLOCKS, max_size=MAX_BLOCKS_PER_MESSAGE))

    block_tuple = tuple(block_list)

    return block_tuple


BLOCK_TUPLES: SearchStrategy[tuple[ContentBlock, ...]] = draw_block_tuple()


@st.composite
def draw_model_message(draw: st.DrawFn) -> ModelMessage:
    """Draw one turn of a model conversation."""
    role = draw(MODEL_ROLES)

    content = draw(BLOCK_TUPLES)

    message = make_model_message(role=role, content=content)

    return message


MODEL_MESSAGES: SearchStrategy[ModelMessage] = draw_model_message()


@st.composite
def draw_tool_spec(draw: st.DrawFn) -> ToolSpec:
    """Draw one tool offered to the model, whose input schema is arbitrary JSON."""
    tool_name = draw(TOOL_NAMES)

    description = draw(MODEL_TEXTS)

    input_schema = draw(JSON_VALUES)

    strict = draw(st.booleans())

    spec = make_tool_spec(
        name=tool_name, description=description, input_schema=input_schema, strict=strict
    )

    return spec


TOOL_SPECS: SearchStrategy[ToolSpec] = draw_tool_spec()


@st.composite
def draw_named_tool_choice(draw: st.DrawFn) -> NamedToolChoice:
    """Draw a demand that the model call one particular tool."""
    tool_name = draw(TOOL_NAMES)

    choice = make_named_tool_choice(tool=tool_name)

    return choice


NAMED_TOOL_CHOICES: SearchStrategy[NamedToolChoice] = draw_named_tool_choice()

BARE_TOOL_CHOICES: SearchStrategy[ToolChoice] = st.sampled_from(TOOL_CHOICE_NAME_VALUES)

TOOL_CHOICES: SearchStrategy[ToolChoice] = st.one_of(BARE_TOOL_CHOICES, NAMED_TOOL_CHOICES)


@st.composite
def draw_model_request(draw: st.DrawFn) -> ModelRequest:
    """Draw everything one model call is, including an empty conversation and no tools."""
    purpose = draw(MODEL_PURPOSES)

    model_name = draw(MODEL_NAMES)

    system = draw(MODEL_TEXTS)

    message_list = draw(st.lists(MODEL_MESSAGES, max_size=MAX_MESSAGES_PER_REQUEST))

    messages = tuple(message_list)

    tool_list = draw(st.lists(TOOL_SPECS, max_size=MAX_TOOLS_PER_REQUEST))

    tools = tuple(tool_list)

    tool_choice = draw(TOOL_CHOICES)

    max_tokens = draw(TOKEN_BUDGETS)

    temperature = draw(TEMPERATURES)

    request = make_model_request(
        purpose=purpose,
        model=model_name,
        system=system,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    return request


MODEL_REQUESTS: SearchStrategy[ModelRequest] = draw_model_request()


@st.composite
def draw_model_response(draw: st.DrawFn) -> ModelResponse:
    """Draw what one model call returned, including what it cost."""
    stop_reason = draw(STOP_REASONS)

    content = draw(BLOCK_TUPLES)

    input_tokens = draw(TOKEN_COUNTS)

    output_tokens = draw(TOKEN_COUNTS)

    response = make_model_response(
        stop_reason=stop_reason,
        content=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return response


MODEL_RESPONSES: SearchStrategy[ModelResponse] = draw_model_response()
