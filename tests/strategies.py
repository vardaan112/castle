"""Shared Hypothesis strategies for the chatagent domain value types.

Every strategy builds its values through the public make_* constructors, so a value drawn in any
test has already passed the same validation production code uses.
"""

from datetime import UTC, datetime, timezone

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from chatagent.domain.ids import (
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
