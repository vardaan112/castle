"""Shared Hypothesis strategies for the chatagent domain value types.

Every strategy builds its values through the public make_* constructors, so a value drawn in any
test has already passed the same validation production code uses.
"""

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
