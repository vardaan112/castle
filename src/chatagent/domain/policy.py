"""The outbox's ordering and fencing rules, and the plan values they produce.

A plan is what the outbox has decided to post, before anything has been written down or sent. It
names the request, the revision and the text, and nothing about how a platform sends it: turning a
plan into a ``PostIntended`` event belongs to the outbox, and turning that into a call belongs to a
gateway. Keeping the decision in a pure value is what lets the release rules be tested without a
clock, a gateway or an event store.

**Plans carry no post key.** The key is built from the request, the revision and the part by
``post_key_for``, so a plan cannot disagree with the key its post is sent under: there is one place
that knows the format, and a plan that named its own key would be a second.

**There is no parser.** Nothing reads a request id, a revision or a chunk index back out of a key.
A key is an opaque token for idempotency — the gateway compares it, the state indexes it, and the
conventions scanner forbids splitting it — so every reader takes those values from the event or the
state that holds them, where they are typed.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chatagent.domain.events import FIRST_CHUNK_INDEX, MIN_CHUNK_COUNT, PostPart
from chatagent.domain.fields import MessageIdField, RequestIdField, RevisionField
from chatagent.domain.ids import FIRST_REVISION, PostKey, Revision, make_post_key
from chatagent.domain.messages import MAX_TEXT_LENGTH, MIN_TEXT_LENGTH

__all__ = [
    "ACK_REVISION",
    "DEFAULT_ACK_EMOJI",
    "DEFAULT_ACK_WAIT_SECONDS",
    "DEFAULT_MAX_POST_CHARS",
    "DEFAULT_MIN_POST_GAP_MS",
    "DEFAULT_STATUS_AFTER_SECONDS",
    "FIRST_CHUNK_INDEX",
    "AckPlan",
    "AnswerPlan",
    "ApologyPlan",
    "OutboxConfig",
    "PostPlan",
    "StatusPlan",
    "post_key_for",
]

ACK_REVISION: Revision = FIRST_REVISION
"""The revision every ack key is built at, whatever revision the request has reached.

An ack says "your question arrived", which is true of the question, not of one revision of it. If
the key carried the current revision, an amendment would make a new key, the new key would be
neither pending nor confirmed, and the request would be acked again for every edit. Pinning it to
the first revision makes "acked at most once per request" a property of the key rather than a rule
the planner has to remember.
"""

DEFAULT_ACK_WAIT_SECONDS = 3.0

DEFAULT_STATUS_AFTER_SECONDS = 3.0

DEFAULT_MIN_POST_GAP_MS = 300

DEFAULT_ACK_EMOJI = "\N{EYES}"

DEFAULT_MAX_POST_CHARS = MAX_TEXT_LENGTH

MIN_MAX_POST_CHARS = 1


class OutboxConfig(BaseModel):
    """The release policy's tunables, so the rules read the same in a test and in production."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_per_requester: bool = False

    ack_wait_s: float = Field(default=DEFAULT_ACK_WAIT_SECONDS, ge=0.0)

    status_after_s: float = Field(default=DEFAULT_STATUS_AFTER_SECONDS, ge=0.0)

    min_post_gap_ms: int = Field(default=DEFAULT_MIN_POST_GAP_MS, ge=0)

    ack_emoji: str = Field(default=DEFAULT_ACK_EMOJI, min_length=1)

    max_post_chars: int = Field(default=DEFAULT_MAX_POST_CHARS, ge=MIN_MAX_POST_CHARS)


class AckPlan(BaseModel):
    """React to the message a request came from, to say the question arrived.

    It names no revision, because its key never carries one: see ``ACK_REVISION``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField

    origin_message_id: MessageIdField


class AnswerPlan(BaseModel):
    """Post one request's answer, already split into the chunks it will be sent as."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField

    revision: RevisionField

    reply_to: MessageIdField

    chunks: tuple[str, ...]

    @model_validator(mode="after")
    def check_there_is_at_least_one_usable_chunk(self) -> "AnswerPlan":
        """Reject an answer with no chunks, or with a chunk no platform would accept.

        An empty tuple is a plan to post nothing, which the planner should express by returning no
        plan at all; an empty chunk would fail the outgoing post's own length rule later, where the
        failure no longer names the answer it came from.

        Returns:
            The validated plan.

        Raises:
            ValueError: If there are no chunks, or any chunk is empty or too long.
        """
        chunk_count = len(self.chunks)

        if chunk_count < MIN_CHUNK_COUNT:
            raise ValueError("an answer plan needs at least one chunk")

        chunk_index = 0

        while chunk_index < chunk_count:
            one_chunk = self.chunks[chunk_index]

            chunk_length = len(one_chunk)

            if chunk_length < MIN_TEXT_LENGTH:
                raise ValueError(f"chunk {chunk_index} of an answer plan is empty")

            if chunk_length > MAX_TEXT_LENGTH:
                raise ValueError(f"chunk {chunk_index} of an answer plan is longer than a post")

            chunk_index = chunk_index + 1

        return self


class StatusPlan(BaseModel):
    """Tell the chat a request is being worked on, or that an amendment was taken."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField

    revision: RevisionField

    reply_to: MessageIdField

    text: str = Field(min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH)


class ApologyPlan(BaseModel):
    """Tell the chat a request will not be answered, and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField

    revision: RevisionField

    reply_to: MessageIdField

    text: str = Field(min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH)


type PostPlan = AckPlan | AnswerPlan | StatusPlan | ApologyPlan
"""One post the release policy has decided on, in the four shapes it can take.

The union carries no discriminator field. These values are never serialised — they are produced by
``plan`` and consumed by the outbox in the same process — so nothing needs to tell them apart from
their fields, and ``isinstance`` narrows them for pyright. Adding a tag would be a second place a
plan's kind is written down, which is the drift the shared post key already avoids.
"""


def post_key_for(
    request_id: str,
    revision: int,
    part: PostPart,
    chunk_index: int = FIRST_CHUNK_INDEX,
) -> PostKey:
    """Build the one key a post of this part, for this request and revision, is sent under.

    The key is the fence: the gateway refuses a key it has already sent, and the chat state refuses
    a key already pending or confirmed, so two attempts at the same post collapse into one as long
    as they build the same key. That is why this is the only place the format is written.

    An ack ignores the revision it is given and keys at ``ACK_REVISION``, so a request that is
    amended five times is still acked once. Every other part keys at the revision it answers, which
    is what makes a stale revision's post a different post rather than a duplicate of the current
    one.

    A chunk index above the first appends a suffix, so the first chunk of a long answer and the
    whole of a short one share a key.

    Args:
        request_id: The request this post is about.
        revision: The revision it answers. Ignored for an ack.
        part: Which post of that request this is.
        chunk_index: Which chunk of a chunked answer this is, counted from zero.

    Returns:
        The validated post key.

    Raises:
        ValueError: If the chunk index is negative, or the assembled key is not a usable id.
    """
    if chunk_index < FIRST_CHUNK_INDEX:
        raise ValueError(f"a chunk index cannot be negative, got {chunk_index}")

    part_is_an_ack = part == "ack"

    keyed_revision = Revision(revision)

    if part_is_an_ack:
        keyed_revision = ACK_REVISION

    assembled_key = f"{request_id}:{keyed_revision}:{part}"

    chunk_needs_a_suffix = chunk_index > FIRST_CHUNK_INDEX

    if chunk_needs_a_suffix:
        assembled_key = f"{assembled_key}:{chunk_index}"

    post_key = make_post_key(assembled_key)

    return post_key
