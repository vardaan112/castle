"""The outbox's ordering and fencing rules, and the plan values they produce.

A plan is what the outbox has decided to post, before anything has been written down or sent. It
names the request, the revision and the text, and nothing about how a platform sends it: turning a
plan into a ``PostIntended`` event belongs to the outbox, and turning that into a call belongs to a
gateway. Keeping the decision in a pure value is what lets the release rules be tested without a
clock, a gateway or an event store.

**Plans carry no post key.** It is built by ``post_key_for``, or by ``clarify_post_key`` for a
clarification, so a plan cannot disagree with the key its post is sent under: one place per shape
knows the format, and a plan that named its own key would be a second.

**There is no parser.** Nothing reads a request id, a revision or a chunk index back out of a key.
A key is an opaque token for idempotency — the gateway compares it, the state indexes it, and the
conventions scanner forbids splitting it — so every reader takes those values from the event or the
state that holds them, where they are typed.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import (
    FIRST_CHUNK_INDEX,
    MIN_CHUNK_COUNT,
    DiscardReason,
    FailureReason,
    PostIntended,
    PostPart,
    ResultReady,
)
from chatagent.domain.fields import (
    EventIdField,
    MessageIdField,
    RequestIdField,
    RevisionField,
)
from chatagent.domain.ids import (
    FIRST_REVISION,
    EventId,
    PostKey,
    Revision,
    Seq,
    WorkerId,
    make_post_key,
)
from chatagent.domain.messages import MAX_TEXT_LENGTH, MIN_TEXT_LENGTH, OutgoingPost, Reaction
from chatagent.domain.requests import CostClass, Request, RequestState, is_terminal

__all__ = [
    "ACK_REVISION",
    "ALREADY_ANSWERED_STATES",
    "CLARIFY_EXPIRED_TEXT",
    "CLARIFY_KEY_PREFIX",
    "DEFAULT_ACK_EMOJI",
    "DEFAULT_ACK_WAIT_SECONDS",
    "DEFAULT_MAX_POST_CHARS",
    "DEFAULT_MIN_POST_GAP_MS",
    "DEFAULT_STATUS_AFTER_SECONDS",
    "FIRST_CHUNK_INDEX",
    "KEEPING_BOTH_TEXT",
    "KEEPING_THEM_TEXT",
    "MIN_MAX_POST_CHARS",
    "NEVER_POSTING_STATES",
    "TWO_CANDIDATES",
    "WAKEUP_RESOLUTION",
    "Accept",
    "AckPlan",
    "AnswerPlan",
    "ApologyPlan",
    "CancelAckPlan",
    "ClarifyPlan",
    "Classification",
    "Discard",
    "EventIdSource",
    "FastTakePlan",
    "OutboxConfig",
    "PostPlan",
    "StatusPlan",
    "clarify_post_key",
    "classify_result",
    "intend",
    "next_wakeup",
    "plan",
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

FAST_TAKE_PREFIX = "Quick take: "
"""What a quick take is introduced with, so a reader can tell it from the real answer at a glance.

The prefix is the whole of the promise: everything after it is one cheap pass, not the analysis
that is still running. Without it a take and an answer look the same in a chat, and a member would
reasonably think the deep question had been answered in two seconds.
"""

DEFAULT_CANCEL_ACK_EMOJI = "\N{OK HAND SIGN}"

DEFAULT_MAX_POST_CHARS = MAX_TEXT_LENGTH

MIN_MAX_POST_CHARS = 500
"""The smallest post limit a config may carry, which is a floor on a chunk's body.

A chunk spends part of its limit on its ``(i/n)`` marker, so a tiny limit buys a numbered post
with almost nothing in it: a limit of nine leaves one character of body, which turns a
thirty-character answer into thirty posts. Five hundred is below every platform this system
targets and far above the widest marker any answer can need, so a body is always the greater part
of a chunk.
"""


class OutboxConfig(BaseModel):
    """The release policy's tunables, so the rules read the same in a test and in production."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_per_requester: bool = False

    ack_wait_s: float = Field(default=DEFAULT_ACK_WAIT_SECONDS, ge=0.0)

    status_after_s: float = Field(default=DEFAULT_STATUS_AFTER_SECONDS, ge=0.0)

    min_post_gap_ms: int = Field(default=DEFAULT_MIN_POST_GAP_MS, ge=0)

    ack_emoji: str = Field(default=DEFAULT_ACK_EMOJI, min_length=1)

    cancel_ack_emoji: str = Field(default=DEFAULT_CANCEL_ACK_EMOJI, min_length=1)

    max_post_chars: int = Field(default=DEFAULT_MAX_POST_CHARS, ge=MIN_MAX_POST_CHARS)


class AckPlan(BaseModel):
    """React to the message a request came from, to say the question arrived.

    It names no revision, because its key never carries one: see ``ACK_REVISION``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField

    origin_message_id: MessageIdField


class CancelAckPlan(BaseModel):
    """React to the message that asked for a cancel, to say the bot heard it.

    It names the revision, unlike ``AckPlan``: a cancel is acknowledged once per request, at the
    revision it was cancelled at, so there is no reason to flatten the key the way an ack's is.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: RequestIdField

    revision: RevisionField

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


class FastTakePlan(BaseModel):
    """Say something true about a deep request before its real answer is ready."""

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


class ClarifyPlan(BaseModel):
    """Ask one member what they meant, or tell them the question has been dropped.

    It names no request and no revision, because a clarification is about a burst rather than
    about work: the whole reason to ask is that no request could be named. Its key is built from
    ``source_event_id`` alone, which is the clarification event this post announces — the
    ``ClarificationAsked`` for a question, the ``ClarificationExpired`` for the notice that it has
    run out.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_event_id: EventIdField

    reply_to: MessageIdField

    text: str = Field(min_length=MIN_TEXT_LENGTH, max_length=MAX_TEXT_LENGTH)


type PostPlan = (
    AckPlan | CancelAckPlan | AnswerPlan | StatusPlan | FastTakePlan | ApologyPlan | ClarifyPlan
)
"""One post the release policy has decided on, in the six shapes it can take.

The union carries no discriminator field. These values are never serialised — they are produced by
``plan`` or by the actor's own clarification step and consumed by the outbox in the same process —
so nothing needs to tell them apart from their fields, and ``isinstance`` narrows them for pyright.
Adding a tag would be a second place a plan's kind is written down, which is the drift the shared
post key already avoids.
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


CLARIFY_KEY_PREFIX = "clarify:"
"""What a clarification's post key begins with, so no other key can collide with one.

Every other key begins with a request id, and a clarification has no request, so the prefix is
what keeps the two families apart rather than a format anything reads back.
"""


def clarify_post_key(event_id: str) -> PostKey:
    """Build the one key the post announcing one clarification event is sent under.

    The key is the clarification event's own id and nothing else, because that event is what the
    post announces and there is exactly one post per event. It is opaque: unlike ``post_key_for``
    it carries no request and no revision, so there is nothing in it to read back, and splitting
    it on a colon would hand a caller an event id where it expected a request.

    Args:
        event_id: The ``ClarificationAsked`` or ``ClarificationExpired`` this post announces.

    Returns:
        The validated post key.

    Raises:
        ValueError: If the assembled key is not a usable id.
    """
    assembled_key = f"{CLARIFY_KEY_PREFIX}{event_id}"

    post_key = make_post_key(assembled_key)

    return post_key


PARAGRAPH_BREAK = "\n\n"

LINE_BREAK = "\n"

MIN_MARKED_CHUNK_COUNT = 2

STATUS_WORKING_PREFIX = "On it: "

STATUS_UPDATED_PREFIX = "Updated"

AMENDED_ANSWER_NOTE = "updated: "

APOLOGY_WITH_REASON = "Sorry, I couldn't finish this one — {reason}. Ask again any time."
"""The apology for a FAILED request, saying in plain words why.

Two requests that died of different causes should not read alike in the chat, so the reason is
interpolated rather than dropped. It is phrased for a member rather than for an operator: the log
already holds the slug, and a person reading "budget_turns" in a group chat learns nothing.
"""

APOLOGY_REASON_WORDS: dict[FailureReason, str] = {
    "rate_limited": "the data service was too busy",
    "server_error": "the data service had a problem",
    "timeout": "it took too long to answer",
    "budget_turns": "it needed more steps than I allow",
    "budget_tokens": "it needed more reading than I allow",
    "budget_wall": "it ran longer than I allow",
    "bad_request": "I could not ask the question properly",
    "internal": "something went wrong on my side",
}
"""What a member is told for each failure reason.

Every member of ``FailureReason`` has an entry, which a conventions test holds exhaustive: a new
reason with no phrase would otherwise reach a chat as its own slug, which is what this table
exists to stop.
"""

CLARIFY_EXPIRED_TEXT = "Dropping this one. Ask again any time."

KEEPING_BOTH_TEXT = "Okay, keeping both."
"""Said when a sender asked which to cancel and answered that they want neither cancelled."""

KEEPING_THEM_TEXT = "Okay, keeping them."
"""The same answer where the sender had more than two questions running."""

TWO_CANDIDATES = 2
"""How many live requests make "both" the word for all of them."""
"""What the chat is told when nobody answered a clarifying question in time.

The part brief's own words; ``SPEC.md`` names none. It says nothing about the question, because
the post is a reply to the message that was asked about and the chat can read that for itself.
"""

APOLOGY_WITHOUT_REASON = "Sorry, I couldn't finish this one. Ask again any time."
"""The apology for a FAILED request whose failure reason the state does not hold.

No folded state reaches this: FAILED is entered only through a ``WorkerFailed``, and the fold
records that event's reason, so a request in FAILED always has one. It is here because ``plan`` is
total on **every state a fold can produce** and a test may hand it one built directly, and because
fabricating a reason would put a cause in the chat that nothing in the log supports.

Totality is claimed for folded states, not for every object of the right shape: a hand-built state
holding a deep, non-terminal request whose origin message is absent from ``messages`` raises a
``KeyError`` from the status rule, and a naive ``now`` raises a ``TypeError``. Neither is reachable
from a log — the fold refuses a request whose origin message it never received, and ``now`` comes
from the injected clock — and both are recorded as limits rather than defended against, because a
guard for either would be a branch no caller can reach under a 100% branch bar.
"""

DEEP_COST_CLASS: CostClass = "deep"


def _post_key_is_taken(state: ChatState, post_key: PostKey) -> bool:
    """Report whether a post under this key has already been decided.

    Pending, confirmed and refused are one answer here on purpose. A pending post is one the
    outbox has written down and not yet had confirmed, a confirmed one has reached the chat, and
    a refused one is a key the platform will reject every time; planning any of them again would
    be a second decision about one key, which is the duplicate the whole keying scheme exists to
    make impossible.

    Refused belongs in this answer because a ``PostFailed`` is what takes the key *out* of
    ``pending_posts``, so that delivery stops retrying it and the posts behind it go out. Asking
    only about pending and confirmed would read that as the post never having been decided, and
    plan it again under the same key for the platform to refuse again.

    Args:
        state: The chat state to read.
        post_key: The key to look for.

    Returns:
        True when the key is pending, confirmed or refused, False when it is free.
    """
    key_is_pending = post_key in state.pending_posts

    if key_is_pending:
        already_decided = True

        return already_decided

    key_is_confirmed = post_key in state.confirmed_posts

    if key_is_confirmed:
        already_sent = True

        return already_sent

    key_was_refused = post_key in state.failed_posts

    return key_was_refused


def _answer_has_been_intended(state: ChatState, request: Request) -> bool:
    """Report whether a full answer for this request has been decided at any revision.

    The question is asked by key rather than by scanning the posts, because a key is never parsed
    and a post does not record which revisions came before it. A revision only ever rises, and an
    answer is only ever intended at the revision it answers, so every answer this request can
    have had is one of the keys this loop builds.

    Args:
        state: The chat state to read.
        request: The request to ask about.

    Returns:
        True when some revision of this request already has a full answer decided.
    """
    revision_number = FIRST_REVISION

    while revision_number <= request.revision:
        answer_key = post_key_for(request.request_id, revision_number, "full")

        answer_is_decided = _post_key_is_taken(state, answer_key)

        if answer_is_decided:
            answer_is_out = True

            return answer_is_out

        revision_number = Revision(revision_number + 1)

    no_answer_yet = False

    return no_answer_yet


def _every_earlier_message_has_settled(
    state: ChatState, request: Request, now: datetime, config: OutboxConfig
) -> bool:
    """Report whether nothing ahead of this request is still waiting for intake to decide it.

    A message settles when intake says what it is, which is the moment the chat knows whether it
    becomes a request that belongs ahead of this one. Waiting for that is how the ack order is
    kept over the requests that do not exist yet: acking this request while an earlier message is
    undecided risks a request arriving behind it at a lower ``seq``. The timeout is the escape
    hatch: an intake that never came back must not stop the chat acking anything ever again, and
    an ack released under it is exactly the inversion the ruling allows.

    Args:
        state: The chat state to read.
        request: The request whose ack is being considered.
        now: The time the decision is being made at, which must carry a timezone.
        config: The release policy's tunables.

    Returns:
        True when every message ahead of this request is settled or older than the ack wait.
    """
    wait_window = timedelta(seconds=config.ack_wait_s)

    for one_message in state.messages.values():
        message_is_earlier = one_message.seq < request.seq

        if not message_is_earlier:
            continue

        message_has_settled = one_message.message_id in state.settled_messages

        if message_has_settled:
            continue

        waited_for = now - one_message.received_at

        wait_has_expired = waited_for > wait_window

        if wait_has_expired:
            continue

        someone_is_still_deciding = False

        return someone_is_still_deciding

    nothing_earlier_is_undecided = True

    return nothing_earlier_is_undecided


def _ack_plans(state: ChatState, now: datetime, config: OutboxConfig) -> tuple[AckPlan, ...]:
    """Return the acks owed right now, in ascending seq.

    Acks are released in ascending ``seq`` among the requests that existed when each ack was
    released. That is spec section 9 rule 1 as this system can keep it: ``request_order`` is in
    ``seq`` order and every ack this call releases follows it, while a request intake creates
    later at a lower ``seq`` is acked after one already out, because an ack that has reached the
    chat cannot be unsent.

    The ``break`` is where the ordering half lives. The three skips above it are not holds: a
    terminal request, an answered one and an already-decided one are each owed nothing, so they
    cannot delay a later ack. Only a request whose own wait is unexpired stops the queue, and it
    stops everything behind it.

    Args:
        state: The chat state to read.
        now: The time the decision is being made at.
        config: The release policy's tunables.

    Returns:
        One ack plan per request that is owed one, oldest first.
    """
    collected: list[AckPlan] = []

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        answer_is_out = _answer_has_been_intended(state, one_request)

        if answer_is_out:
            continue

        ack_key = post_key_for(one_request_id, one_request.revision, "ack")

        ack_is_decided = _post_key_is_taken(state, ack_key)

        if ack_is_decided:
            continue

        earlier_messages_are_resolved = _every_earlier_message_has_settled(
            state, one_request, now, config
        )

        if not earlier_messages_are_resolved:
            break

        one_plan = AckPlan(
            request_id=one_request_id, origin_message_id=one_request.origin_message_id
        )

        collected.append(one_plan)

    ack_plans = tuple(collected)

    return ack_plans


def _every_dependency_is_terminal(state: ChatState, request: Request) -> bool:
    """Report whether every request this one waits for has finished.

    Spec section 9 rule 3 says "not POSTED", and this reads it as "not terminal", which is the
    same reading ``chat_state.unblockable`` already takes: a dependency that was cancelled, or
    that failed, will never be posted, and holding its dependent on POSTED alone would hold it
    for ever. An id this chat never created counts as unfinished, so a corrupted log stalls one
    answer rather than releasing it as though the thing it waited for had happened.

    Args:
        state: The chat state to read.
        request: The request whose dependencies are being checked.

    Returns:
        True when every id in depends_on names a request of this chat in a terminal state.
    """
    for one_dependency_id in request.depends_on:
        dependency_is_known = one_dependency_id in state.requests

        if not dependency_is_known:
            dependency_can_never_finish = False

            return dependency_can_never_finish

        one_dependency = state.requests[one_dependency_id]

        dependency_has_finished = is_terminal(one_dependency.state)

        if not dependency_has_finished:
            dependency_is_still_live = False

            return dependency_is_still_live

    every_dependency_has_finished = True

    return every_dependency_has_finished


def _earlier_questions_from_this_requester_are_done(state: ChatState, request: Request) -> bool:
    """Report whether this requester is owed no answer to anything they asked earlier.

    This is spec section 9 rule 4, and it is only consulted when ``order_per_requester`` is set.
    Only *earlier* questions count: a later one of theirs that is still running has not been
    promised an earlier place, and counting it would let two of one user's READY requests hold
    each other.

    Args:
        state: The chat state to read.
        request: The request whose release is being considered.

    Returns:
        True when every earlier request from the same requester has finished.
    """
    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        same_requester = one_request.requester == request.requester

        if not same_requester:
            continue

        asked_earlier = one_request.seq < request.seq

        if not asked_earlier:
            continue

        earlier_has_finished = is_terminal(one_request.state)

        if not earlier_has_finished:
            an_earlier_answer_is_still_owed = False

            return an_earlier_answer_is_still_owed

    every_earlier_answer_is_out = True

    return every_earlier_answer_is_out


def _answer_text(request: Request, answer: str) -> str:
    """Return the text one answer is posted as, restating the question when it was amended.

    Spec section 9 rule 5: an answer to an edited question opens with a one-line restatement, so
    a reader scrolling past can see which version of the question was answered without finding
    the edit.

    Args:
        request: The request being answered.
        answer: The answer the worker produced.

    Returns:
        The answer, with a restatement and a blank line in front of it when the request was
        amended.
    """
    answer_text = answer

    request_was_amended = request.revision > FIRST_REVISION

    if request_was_amended:
        restatement = f"({AMENDED_ANSWER_NOTE}{request.spec.question})"

        answer_text = f"{restatement}{PARAGRAPH_BREAK}{answer}"

    return answer_text


def _effective_post_limit(config: OutboxConfig) -> int:
    """Return the longest a chunk may be, which no config may raise above a post's own limit.

    ``max_post_chars`` is only bounded below, so a config may ask for chunks longer than
    ``OutgoingPost`` accepts. Honouring that would build an ``AnswerPlan`` its own validator
    refuses, which would make ``plan`` raise on a legal state, so the post's limit wins.

    Args:
        config: The release policy's tunables.

    Returns:
        The smaller of the configured limit and what a single post allows.
    """
    post_limit = config.max_post_chars

    limit_is_above_a_post = post_limit > MAX_TEXT_LENGTH

    if limit_is_above_a_post:
        post_limit = MAX_TEXT_LENGTH

    return post_limit


def _cut_point(text: str, budget: int) -> int:
    """Return where to cut a text that is longer than one chunk's budget.

    Paragraph breaks first, then line breaks, then a hard cut at the budget. Every cut keeps the
    break it cut at on the end of the piece before it, so the pieces still concatenate to exactly
    the text they came from: chunking moves where the text is cut and never what it says.

    Args:
        text: The text still to be split, which is longer than the budget.
        budget: The most characters the next piece may hold, at least one.

    Returns:
        The index to cut at, which is between one and the budget.
    """
    paragraph_start = text.rfind(PARAGRAPH_BREAK, 0, budget)

    paragraph_fits = paragraph_start >= 0

    if paragraph_fits:
        paragraph_cut = paragraph_start + len(PARAGRAPH_BREAK)

        return paragraph_cut

    line_start = text.rfind(LINE_BREAK, 0, budget)

    line_fits = line_start >= 0

    if line_fits:
        line_cut = line_start + len(LINE_BREAK)

        return line_cut

    hard_cut = budget

    return hard_cut


def _split_to_budget(text: str, budget: int) -> tuple[str, ...]:
    """Return the text cut into pieces of at most ``budget`` characters each.

    The ``max`` is a stop no caller can reach: ``_cut_point`` already returns at least one for
    every budget ``MIN_MAX_POST_CHARS`` allows. It is here because this loop ends only by
    shortening what is left, so a cut of zero would append empty pieces for ever inside a pure
    function the outbox calls after every event. One character of guaranteed progress turns that
    into a visibly bad split a test can see.

    It is a ``max`` rather than an ``if`` because an ``if`` would add a branch nothing can
    exercise, which the 100% branch bar on ``domain/`` would then refuse.

    Args:
        text: The text to split, which must not be empty.
        budget: The most characters a piece may hold, at least one.

    Returns:
        The pieces, in order, each non-empty and together exactly the text.
    """
    pieces: list[str] = []

    remaining = text

    while len(remaining) > budget:
        cut = _cut_point(remaining, budget)

        progressing_cut = max(cut, MIN_TEXT_LENGTH)

        pieces.append(remaining[:progressing_cut])

        remaining = remaining[progressing_cut:]

    pieces.append(remaining)

    bodies = tuple(pieces)

    return bodies


def _longest_marker_length(chunk_count: int) -> int:
    """Return the length of the widest ``(i/n)`` marker a batch of this size can carry.

    The widest is always the last one, since ``i`` never exceeds ``n``. Budgeting for the widest
    rather than for each marker's own width keeps every body the same length, which is what makes
    the count a fixed point rather than a thing that shifts as the numbering widens.

    Args:
        chunk_count: How many chunks the batch holds.

    Returns:
        The number of characters the widest marker takes.
    """
    widest_marker = f" ({chunk_count}/{chunk_count})"

    marker_length = len(widest_marker)

    return marker_length


def _bodies_for_marked_chunks(text: str, limit: int) -> tuple[str, ...]:
    """Return the chunk bodies that leave room for their own ``(i/n)`` markers.

    The marker has to be counted inside the limit, and its width depends on how many chunks there
    turn out to be, which depends on the budget the marker leaves. So this is a fixed point, not a
    calculation: assume a count, split to the budget that count's widest marker leaves, and raise
    the assumption to whatever the split actually produced. Each round strictly raises the assumed
    count and every chunk is non-empty, so the count cannot pass the text's own length and the
    loop ends.

    Settling on ``actual <= assumed`` rather than on equality is safe because a narrower real
    marker than the one budgeted for only leaves a chunk shorter than the limit.

    A marker always fits: ``MIN_MAX_POST_CHARS`` is five hundred and the widest marker an answer
    can need is the one for ``MAX_ANSWER_LENGTH`` chunks of one character, so the budget is never
    spent.

    Args:
        text: The text to split, longer than the limit.
        limit: The most characters a chunk may hold, marker included.

    Returns:
        The bodies to mark, in order.
    """
    assumed_count = MIN_MARKED_CHUNK_COUNT

    while True:
        marker_length = _longest_marker_length(assumed_count)

        body_budget = limit - marker_length

        bodies = _split_to_budget(text, body_budget)

        actual_count = len(bodies)

        count_has_settled = actual_count <= assumed_count

        if count_has_settled:
            return bodies

        assumed_count = actual_count


def _with_chunk_markers(bodies: tuple[str, ...]) -> tuple[str, ...]:
    """Return the bodies with a ``(i/n)`` marker on the end of each.

    Args:
        bodies: The chunk bodies, in order.

    Returns:
        One marked chunk per body, in the same order.
    """
    chunk_count = len(bodies)

    marked: list[str] = []

    chunk_index = 0

    while chunk_index < chunk_count:
        chunk_number = chunk_index + 1

        marker = f" ({chunk_number}/{chunk_count})"

        marked.append(bodies[chunk_index] + marker)

        chunk_index = chunk_index + 1

    marked_chunks = tuple(marked)

    return marked_chunks


def _chunk_answer(text: str, limit: int) -> tuple[str, ...]:
    """Return the chunks one answer is posted as, each within the limit.

    A text that fits is one chunk and carries no marker: a batch of one is not a batch, and
    numbering it one of one would be noise on every short answer.

    Args:
        text: The answer text to post.
        limit: The most characters a chunk may hold.

    Returns:
        The chunks, in order, each non-empty and within the limit.
    """
    text_fits_one_post = len(text) <= limit

    if text_fits_one_post:
        single_chunk = (text,)

        return single_chunk

    bodies = _bodies_for_marked_chunks(text, limit)

    marked_chunks = _with_chunk_markers(bodies)

    return marked_chunks


def _answer_plans(state: ChatState, config: OutboxConfig) -> tuple[AnswerPlan, ...]:
    """Return the answers owed right now, in ascending seq.

    Args:
        state: The chat state to read.
        config: The release policy's tunables.

    Returns:
        One answer plan per READY request whose result is current and whose holds have lifted.
    """
    collected: list[AnswerPlan] = []

    post_limit = _effective_post_limit(config)

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_is_ready = one_request.state == RequestState.READY

        if not request_is_ready:
            continue

        held_result = state.results.get(one_request_id)

        result_is_held = held_result is not None

        result_is_current = result_is_held and held_result.revision == one_request.revision

        dependencies_have_finished = _every_dependency_is_terminal(state, one_request)

        answer_key = post_key_for(one_request_id, one_request.revision, "full")

        answer_is_undecided = not _post_key_is_taken(state, answer_key)

        requester_is_in_order = True

        if config.order_per_requester:
            requester_is_in_order = _earlier_questions_from_this_requester_are_done(
                state, one_request
            )

        is_releasable = (
            result_is_current
            and dependencies_have_finished
            and answer_is_undecided
            and requester_is_in_order
        )

        if not is_releasable:
            continue

        releasable_result = state.results[one_request_id]

        posted_text = _answer_text(one_request, releasable_result.answer)

        chunks = _chunk_answer(posted_text, post_limit)

        one_plan = AnswerPlan(
            request_id=one_request_id,
            revision=one_request.revision,
            reply_to=one_request.origin_message_id,
            chunks=chunks,
        )

        collected.append(one_plan)

    answer_plans = tuple(collected)

    return answer_plans


def _status_line_for(
    state: ChatState, request: Request, now: datetime, status_window: timedelta
) -> str:
    """Return the status line this request is owed, or the empty text when it is owed none.

    Both lines key at ``{request}:{revision}:status``, so a revision can carry only one of them,
    and this is where the choice is made rather than left to whichever rule is checked first. An
    amended request says "Updated #<n>", naming the revision the spec asks for, because the edit is
    the news and the user is waiting to know it was taken; an unamended deep one says "On it" once
    it has been waiting long enough to be worth reassuring about.

    Args:
        state: The chat state to read.
        request: The request to consider.
        now: The time the decision is being made at.
        status_window: How long a deep request waits before it is worth saying anything.

    Returns:
        The line to post, or the empty text.
    """
    request_was_amended = request.revision > FIRST_REVISION

    if request_was_amended:
        revision_number = request.revision

        amended_line = f"{STATUS_UPDATED_PREFIX} #{revision_number}: {request.spec.question}"

        return amended_line

    request_is_deep = request.spec.cost_class == DEEP_COST_CLASS

    if not request_is_deep:
        a_quick_answer_needs_no_notice = ""

        return a_quick_answer_needs_no_notice

    origin_message = state.messages[request.origin_message_id]

    waited_for = now - origin_message.received_at

    waited_long_enough = waited_for >= status_window

    if not waited_long_enough:
        too_soon_to_say_anything = ""

        return too_soon_to_say_anything

    working_line = f"{STATUS_WORKING_PREFIX}{request.spec.question}"

    return working_line


def _fast_take_plans(state: ChatState) -> tuple[FastTakePlan, ...]:
    """Return one plan per request whose cheap first pass is still worth saying.

    Four things stop one, and each is a way the take has become the wrong thing to post:

    - **the request is over.** A cancelled or failed request gets no posts at all, and a quick take
      of a question somebody withdrew is the worst of them. `test_plan_never_plans_anything_for_a
      _cancelled_request` caught this missing, which is what that property is for.
    - **the revision moved on.** The take answers the question as it was asked, and an amendment
      makes it an answer to a question nobody is asking. Posting it then is worse than silence.
    - **the full answer is already decided.** A quick take after the real answer is noise, and the
      race is real: a deep run can finish while its take is still in flight.
    - **this take was already posted.** The key is the fence, as it is for every other part.

    It takes no clock and no config, because none of those three is a question about time.

    Args:
        state: The chat as it stands.

    Returns:
        One plan per request owed a quick take, in request order.
    """
    collected: list[FastTakePlan] = []

    for one_request_id in state.request_order:
        one_take = state.fast_takes.get(one_request_id)

        if one_take is None:
            continue

        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        take_is_stale = one_take.revision != one_request.revision

        if take_is_stale:
            continue

        answer_key = post_key_for(one_request_id, one_request.revision, "full")

        answer_is_decided = _post_key_is_taken(state, answer_key)

        if answer_is_decided:
            continue

        fast_key = post_key_for(one_request_id, one_request.revision, "fast")

        take_is_decided = _post_key_is_taken(state, fast_key)

        if take_is_decided:
            continue

        one_plan = FastTakePlan(
            request_id=one_request_id,
            revision=one_request.revision,
            reply_to=one_request.origin_message_id,
            text=f"{FAST_TAKE_PREFIX}{one_take.text}",
        )

        collected.append(one_plan)

    fast_take_plans = tuple(collected)

    return fast_take_plans


def _status_plans(state: ChatState, now: datetime, config: OutboxConfig) -> tuple[StatusPlan, ...]:
    """Return the status lines owed right now, in ascending seq.

    A READY request is left out: its answer is one step away, and a line promising to work on it
    would land after the thing it promised.

    Args:
        state: The chat state to read.
        now: The time the decision is being made at.
        config: The release policy's tunables.

    Returns:
        One status plan per request that is owed one.
    """
    collected: list[StatusPlan] = []

    status_window = timedelta(seconds=config.status_after_s)

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        request_is_ready = one_request.state == RequestState.READY

        if request_is_ready:
            continue

        status_key = post_key_for(one_request_id, one_request.revision, "status")

        status_is_decided = _post_key_is_taken(state, status_key)

        if status_is_decided:
            continue

        status_line = _status_line_for(state, one_request, now, status_window)

        nothing_to_say = len(status_line) < MIN_TEXT_LENGTH

        if nothing_to_say:
            continue

        one_plan = StatusPlan(
            request_id=one_request_id,
            revision=one_request.revision,
            reply_to=one_request.origin_message_id,
            text=status_line,
        )

        collected.append(one_plan)

    status_plans = tuple(collected)

    return status_plans


def _apology_plans(state: ChatState) -> tuple[ApologyPlan, ...]:
    """Return the apologies owed right now, in ascending seq.

    Spec section 4's last row: a request whose retries are exhausted reaches FAILED and owes a
    short apology quoting the question. FAILED is terminal, so the revision in the key never
    moves again, which is what makes "exactly one apology" a property of the key.

    Args:
        state: The chat state to read.

    Returns:
        One apology plan per FAILED request that has not already been apologised for.
    """
    collected: list[ApologyPlan] = []

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_has_failed = one_request.state == RequestState.FAILED

        if not request_has_failed:
            continue

        apology_key = post_key_for(one_request_id, one_request.revision, "apology")

        apology_is_decided = _post_key_is_taken(state, apology_key)

        if apology_is_decided:
            continue

        failure_reason = state.failure_reasons.get(one_request_id)

        apology_line = APOLOGY_WITHOUT_REASON

        if failure_reason is not None:
            reason_words = APOLOGY_REASON_WORDS[failure_reason]

            apology_line = APOLOGY_WITH_REASON.format(reason=reason_words)

        one_plan = ApologyPlan(
            request_id=one_request_id,
            revision=one_request.revision,
            reply_to=one_request.origin_message_id,
            text=apology_line,
        )

        collected.append(one_plan)

    apology_plans = tuple(collected)

    return apology_plans


def plan(state: ChatState, now: datetime, config: OutboxConfig) -> tuple[PostPlan, ...]:
    """Return every post that should be intended now, in the order it should be sent.

    This is the whole release policy of spec section 9, as one pure function of the state, the
    time and the config. It is called after every event, so it has to be total and it has to be
    cheap to call when the answer is "nothing": a plan it returns twice would be a post sent
    twice, which is why nothing it returns is a key the chat already holds.

    The order is acks, then answers, then statuses, then apologies, each group in ascending
    ``seq``. Grouping by kind rather than interleaving by request keeps the chat readable when
    one step releases several posts: every "it arrived" comes before every answer, so nobody sees
    their answer before the acknowledgement of the question.

    Nothing is ever planned for a CANCELLED request. That is not a check of its own: an ack and a
    status both require a request that has not finished, an answer requires READY, and an apology
    requires FAILED, so a cancel excludes a request from all four.

    **A ``ClarifyPlan`` never comes from here.** A clarification is announced by the step that
    decided it, because the notice that a question has run out would have to be read out of the
    open question the expiry has just deleted.

    Args:
        state: The chat state to decide from.
        now: The time to decide at, taken from the injected clock by the caller. It must carry a
            timezone, as every timestamp in the log does.
        config: The release policy's tunables.

    Returns:
        Every post to intend now, in send order, and the empty tuple when there is nothing.
    """
    ack_plans = _ack_plans(state, now, config)

    answer_plans = _answer_plans(state, config)

    status_plans = _status_plans(state, now, config)

    fast_take_plans = _fast_take_plans(state)

    apology_plans = _apology_plans(state)

    collected: list[PostPlan] = []

    for one_ack in ack_plans:
        collected.append(one_ack)

    for one_answer in answer_plans:
        collected.append(one_answer)

    for one_status in status_plans:
        collected.append(one_status)

    for one_fast_take in fast_take_plans:
        collected.append(one_fast_take)

    for one_apology in apology_plans:
        collected.append(one_apology)

    every_plan = tuple(collected)

    return every_plan


WAKEUP_RESOLUTION = timedelta(microseconds=1)
"""The smallest step a wakeup can take past a deadline a strict comparison guards.

A candidate wakeup is the first instant the work it exists for is actually possible, not the
deadline itself, and for the ack wait those differ. ``_every_earlier_message_has_settled``
releases an ack once the wait is *strictly* exceeded, so a tick landing exactly on
``received_at + ack_wait_s`` releases nothing; waking one resolution later is the first moment it
does. One microsecond is ``datetime``'s own resolution, so no representable instant is skipped.
"""


def _request_is_owed_an_ack(state: ChatState, request: Request) -> bool:
    """Report whether this request still has an ack coming, by ``_ack_plans``' own three skips.

    Args:
        state: The chat state to read.
        request: The request to ask about.

    Returns:
        True when the request is unfinished, unanswered and not yet acked.
    """
    request_has_finished = is_terminal(request.state)

    if request_has_finished:
        owes_nothing = False

        return owes_nothing

    answer_is_out = _answer_has_been_intended(state, request)

    if answer_is_out:
        too_late_to_ack = False

        return too_late_to_ack

    ack_key = post_key_for(request.request_id, request.revision, "ack")

    ack_is_decided = _post_key_is_taken(state, ack_key)

    still_owed = not ack_is_decided

    return still_owed


def _highest_seq_owed_an_ack(state: ChatState) -> Seq | None:
    """Return the latest position any request still owed an ack sits at, or None if none is.

    An unsettled message holds up only the acks of requests that come *after* it, so this is the
    one number the ack deadlines have to be compared against: a message later than every request
    awaiting an ack blocks nothing and is not a deadline at all.

    The last one found is the answer rather than the largest, because ``request_order`` is kept in
    ascending ``seq`` and ``seq`` is a key over a chat's requests. Comparing would be a second
    statement of that ordering, and its "not larger" arm would be a branch no state can reach.

    Args:
        state: The chat state to read.

    Returns:
        The highest seq among the requests owed an ack, or None when every request has been acked,
        answered or finished.
    """
    highest_seq: Seq | None = None

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_is_owed_an_ack = _request_is_owed_an_ack(state, one_request)

        if not request_is_owed_an_ack:
            continue

        highest_seq = one_request.seq

    return highest_seq


def _ack_wakeups(state: ChatState, config: OutboxConfig) -> list[datetime]:
    """Return the instant each ack-blocking unsettled message stops blocking.

    Args:
        state: The chat state to read.
        config: The release policy's tunables, which carry the ack wait.

    Returns:
        One instant per unsettled message that is holding up some request's ack.
    """
    highest_seq = _highest_seq_owed_an_ack(state)

    collected: list[datetime] = []

    if highest_seq is None:
        return collected

    wait_window = timedelta(seconds=config.ack_wait_s)

    for one_message in state.messages.values():
        message_has_settled = one_message.message_id in state.settled_messages

        if message_has_settled:
            continue

        message_blocks_an_ack = one_message.seq < highest_seq

        if not message_blocks_an_ack:
            continue

        expiry = one_message.received_at + wait_window + WAKEUP_RESOLUTION

        collected.append(expiry)

    return collected


def _status_wakeups(state: ChatState, config: OutboxConfig) -> list[datetime]:
    """Return the instant each deep request that is still waiting becomes worth a status line.

    Only an unamended request is here. An amended one is owed its "Updated" line the moment the
    amendment lands, so ``_status_plans`` releases it in the same step and there is no deadline
    left to wake for.

    Args:
        state: The chat state to read.
        config: The release policy's tunables, which carry the status wait.

    Returns:
        One instant per deep request whose status line is still owed and not yet due.
    """
    status_window = timedelta(seconds=config.status_after_s)

    collected: list[datetime] = []

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        request_is_ready = one_request.state == RequestState.READY

        if request_is_ready:
            continue

        request_was_amended = one_request.revision > FIRST_REVISION

        if request_was_amended:
            continue

        request_is_deep = one_request.spec.cost_class == DEEP_COST_CLASS

        if not request_is_deep:
            continue

        status_key = post_key_for(one_request_id, one_request.revision, "status")

        status_is_decided = _post_key_is_taken(state, status_key)

        if status_is_decided:
            continue

        origin_message = state.messages[one_request.origin_message_id]

        due_at = origin_message.received_at + status_window

        collected.append(due_at)

    return collected


def _clarification_wakeups(state: ChatState) -> list[datetime]:
    """Return the instant each open clarifying question runs out.

    Args:
        state: The chat state to read.

    Returns:
        One instant per question a user has been asked and not yet answered.
    """
    collected: list[datetime] = []

    for one_question in state.open_questions.values():
        collected.append(one_question.expires_at)

    return collected


def next_wakeup(state: ChatState, now: datetime, config: OutboxConfig) -> datetime | None:
    """Return the earliest future instant a deadline alone will change what should be posted.

    Three things in a chat come due without any event announcing them: an unsettled message that
    is holding up a later request's ack, a deep request that has waited long enough to be worth
    saying something about, and a clarifying question running out. Everything else the actor does
    is driven by an input, so this is the whole of what a timer is for.

    **Each candidate is the first instant its work is possible**, which for the two waits is one
    resolution past the deadline they are measured from, because the rules that release them
    compare strictly, and for a clarification is the deadline itself, because the actor expires a
    question at ``expires_at`` inclusive. A wakeup that releases nothing would be a tick that
    changes nothing and schedules the same instant again.

    The ``> now`` filter is the other half: no wakeup is ever set at or before the instant it
    fires. ``now`` is a parameter rather than being left out, as the part brief's sketch has it,
    because a candidate already past cannot be told from a live one without it.

    Args:
        state: The chat state to read.
        now: The time the decision is being made at, which must carry a timezone.
        config: The release policy's tunables, which carry both waits.

    Returns:
        The earliest instant strictly after ``now`` that is worth waking for, or None when no
        deadline is outstanding.
    """
    candidates: list[datetime] = []

    for one_ack_wakeup in _ack_wakeups(state, config):
        candidates.append(one_ack_wakeup)

    for one_status_wakeup in _status_wakeups(state, config):
        candidates.append(one_status_wakeup)

    for one_clarification_wakeup in _clarification_wakeups(state):
        candidates.append(one_clarification_wakeup)

    earliest: datetime | None = None

    for one_candidate in candidates:
        candidate_has_passed = one_candidate <= now

        if candidate_has_passed:
            continue

        if earliest is None:
            earliest = one_candidate

            continue

        if one_candidate < earliest:
            earliest = one_candidate

    return earliest


NEVER_POSTING_STATES: frozenset[RequestState] = frozenset(
    [RequestState.CANCELLED, RequestState.FAILED]
)
"""The states a request can be in that no answer will ever be posted from.

Both are terminal and neither carries a posted revision, so a result arriving for one of them is
an answer to a question the chat has stopped waiting for.
"""

ALREADY_ANSWERED_STATES: frozenset[RequestState] = frozenset(
    [RequestState.READY, RequestState.POSTED]
)
"""The states a request can be in that already hold or have released an answer.

A second result arriving at one of these is the loser of a race, whether the race was a hedged
pair or a worker that was simply late, which is why both read as ``hedge_loser`` rather than as a
revision problem.
"""


class EventIdSource(Protocol):
    """The one thing ``intend`` needs from an id generator: a fresh event id.

    ``ports.IdGen`` satisfies this structurally and is what every real caller passes. It cannot be
    named here, because ``domain`` may not import ``ports``: two ``lint-imports`` contracts and the
    conventions allow-list both refuse it, and both were run against a probe import to check rather
    than assumed. The alternative to a structural parameter is handing ``intend`` a pre-drawn
    sequence of ids, which is worse than it looks: a chunked answer turns one plan into several
    events and only ``intend`` knows how many, so the caller would have to count the chunks itself
    to draw the right number, and the chunking rule would be written down twice.
    """

    def new_event_id(self) -> EventId:
        """Return a fresh event id.

        Returns:
            An id no generator in this process has returned before.
        """
        ...


@dataclass(frozen=True)
class Accept:
    """The result may be posted: a live worker's answer at a live request's current revision."""


@dataclass(frozen=True)
class Discard:
    """The result must be thrown away, under the reason part 4.2 records it with.

    ``worker_id`` is set for a ``hedge_loser`` and left ``None`` for the other two reasons, and the
    split is deliberate rather than an accident of what was to hand: ``ResultReady`` always names a
    worker, so every discard *could* name one. A hedge loser is the one reason that is a fact about
    a race between workers, and ``ResultDiscarded.worker_id`` exists precisely so the log can say
    which of the two lost. A cancelled or stale discard is a fact about the request — the chat
    stopped waiting, or the question moved on — and naming a worker there would read as a race that
    never happened.
    """

    reason: DiscardReason

    worker_id: WorkerId | None


type Classification = Accept | Discard
"""What the fence decided about one result: post it, or throw it away and say why.

Like ``PostPlan`` this is a plain union with no discriminator. It is produced by
``classify_result`` and consumed by the actor in the same call, never serialised, so ``isinstance``
narrowing is all either side needs.
"""


def classify_result(state: ChatState, result: ResultReady) -> Classification:
    """Decide whether one worker's result may be posted, applying the fences in order.

    The four reasons overlap, so the order they are tried in is observable and is the rule rather
    than an implementation detail:

    1. A result for a request this chat has never created is a caller mistake rather than a
       classification, so it raises instead of being discarded. There is no state to fence it
       against, and a ``ResultDiscarded`` naming an unknown request would put a request id in the
       log that nothing else in the log explains.
    2. CANCELLED or FAILED wins over everything below it. Cancelling a request clears its workers,
       so a cancelled request's result is *always* also an untracked worker's result, and reading
       that as a lost race would hide every cancellation behind ``hedge_loser``.
    3. An untracked worker, or a request that already has an answer, is a race that was lost. Both
       limbs read the same way because they are the same fact seen from two sides: the winner's
       result released the losers' worker ids *and* moved the request out of RUNNING.
    4. Only then does the revision matter. A tracked worker on a live request that answers an older
       revision is the amendment case, which is the one a reader should see as ``stale_revision``,
       while one that answers a *newer* revision raises. Telling a race from a bug is this
       function's job, and a revision the chat has not reached is a caller bug exactly as an
       unknown request is: both mean the caller and the log disagree, and neither is a result the
       outbox may quietly throw away.

    Args:
        state: The chat as it stands before this result has been applied to it.
        result: The result a worker reported.

    Returns:
        ``Accept`` when the result may be posted, or ``Discard`` carrying the reason and, for a
        lost race, the worker that lost it.

    Raises:
        ValueError: If the result names a request this chat has never created, or a revision later
            than the one that request has reached.
    """
    request_id = result.request_id

    request = state.requests.get(request_id)

    if request is None:
        missing_message = (
            f"classify_result was given a result for request {request_id}, which this chat has "
            f"never created"
        )

        raise ValueError(missing_message)

    request_will_never_post = request.state in NEVER_POSTING_STATES

    if request_will_never_post:
        cancelled_discard = Discard(reason="cancelled", worker_id=None)

        return cancelled_discard

    worker_is_still_tracked = result.worker_id in request.active_workers

    request_already_has_an_answer = request.state in ALREADY_ANSWERED_STATES

    if not worker_is_still_tracked or request_already_has_an_answer:
        hedge_discard = Discard(reason="hedge_loser", worker_id=result.worker_id)

        return hedge_discard

    revision_is_from_the_future = result.revision > request.revision

    if revision_is_from_the_future:
        future_message = (
            f"classify_result was given a result for request {request_id} naming "
            f"revision {result.revision} while revision {request.revision} is current"
        )

        raise ValueError(future_message)

    revision_is_stale = result.revision < request.revision

    if revision_is_stale:
        stale_discard = Discard(reason="stale_revision", worker_id=None)

        return stale_discard

    accepted = Accept()

    return accepted


def _intend_ack(
    one_plan: AckPlan,
    state: ChatState,
    ids: EventIdSource,
    now: datetime,
    causation_id: EventId | None,
    config: OutboxConfig,
) -> PostIntended:
    """Turn one ack one_plan into the reaction event that records it.

    The event names ``ACK_REVISION`` rather than the request's current revision, so that the event
    and the key it carries say the same thing. ``AckPlan`` carries no revision on purpose, and
    reading one out of the state here would put back exactly the field it removed.

    Args:
        one_plan: The ack to record.
        state: The chat the ack belongs to, which supplies the chat id.
        ids: Where the event id comes from.
        now: The time to stamp the event with.
        causation_id: The event that caused this one, or None.
        config: The policy's tunables, which carry the emoji an ack reacts with.

    Returns:
        The one ``PostIntended`` event the ack posts under.
    """
    post_key = post_key_for(one_plan.request_id, ACK_REVISION, "ack")

    reaction = Reaction(
        post_key=post_key,
        chat_id=state.chat_id,
        message_id=one_plan.origin_message_id,
        emoji=config.ack_emoji,
    )

    event_id = ids.new_event_id()

    ack_event = PostIntended(
        event_id=event_id,
        chat_id=state.chat_id,
        at=now,
        causation_id=causation_id,
        post_key=post_key,
        request_id=one_plan.request_id,
        revision=ACK_REVISION,
        part="ack",
        payload=reaction,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return ack_event


def _intend_cancel_ack(
    one_plan: CancelAckPlan,
    state: ChatState,
    ids: EventIdSource,
    now: datetime,
    causation_id: EventId | None,
    config: OutboxConfig,
) -> PostIntended:
    """Turn one cancel acknowledgement into the reaction event that records it.

    A cancel used to produce no reply at all, so the only trace a member had that the bot heard
    them was the work stopping, which is invisible. This reacts to the message that asked.

    Args:
        one_plan: The acknowledgement to record.
        state: The chat it belongs to, which supplies the chat id.
        ids: Where the event id comes from.
        now: The time to stamp the event with.
        causation_id: The event that caused this one, or None.
        config: The policy's tunables, which carry the emoji to react with.

    Returns:
        The one ``PostIntended`` event the acknowledgement posts under.
    """
    post_key = post_key_for(one_plan.request_id, one_plan.revision, "cancel_ack")

    reaction = Reaction(
        post_key=post_key,
        chat_id=state.chat_id,
        message_id=one_plan.origin_message_id,
        emoji=config.cancel_ack_emoji,
    )

    event_id = ids.new_event_id()

    acknowledgement = PostIntended(
        event_id=event_id,
        chat_id=state.chat_id,
        at=now,
        causation_id=causation_id,
        post_key=post_key,
        request_id=one_plan.request_id,
        revision=one_plan.revision,
        part="cancel_ack",
        payload=reaction,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return acknowledgement


def _intend_answer(
    one_plan: AnswerPlan,
    state: ChatState,
    ids: EventIdSource,
    now: datetime,
    causation_id: EventId | None,
) -> tuple[PostIntended, ...]:
    """Turn one answer one_plan into the whole batch of chunk events it posts as.

    Every chunk of one answer is intended together and in order, chunk zero first, because the
    state machine only lets a later chunk land on a request the first chunk has already moved to
    POSTED. A batch split across two calls would be a batch that can arrive out of order.

    The chunk text is copied exactly as the one_plan holds it. Any ``(i/n)`` marker is display the
    planner has already added, not data this function derives.

    Args:
        one_plan: The answer to record, already split into the chunks it will be sent as.
        state: The chat the answer belongs to, which supplies the chat id.
        ids: Where each event id comes from.
        now: The time to stamp every event in the batch with.
        causation_id: The event that caused this batch, or None.

    Returns:
        One ``PostIntended`` per chunk, in chunk order.
    """
    chunk_count = len(one_plan.chunks)

    chunk_events: list[PostIntended] = []

    chunk_index = FIRST_CHUNK_INDEX

    while chunk_index < chunk_count:
        one_chunk = one_plan.chunks[chunk_index]

        post_key = post_key_for(one_plan.request_id, one_plan.revision, "full", chunk_index)

        outgoing_post = OutgoingPost(
            post_key=post_key,
            chat_id=state.chat_id,
            text=one_chunk,
            reply_to=one_plan.reply_to,
        )

        event_id = ids.new_event_id()

        chunk_event = PostIntended(
            event_id=event_id,
            chat_id=state.chat_id,
            at=now,
            causation_id=causation_id,
            post_key=post_key,
            request_id=one_plan.request_id,
            revision=one_plan.revision,
            part="full",
            payload=outgoing_post,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
        )

        chunk_events.append(chunk_event)

        chunk_index = chunk_index + 1

    intended_chunks = tuple(chunk_events)

    return intended_chunks


def _intend_one_message(
    one_plan: StatusPlan | FastTakePlan | ApologyPlan,
    part: PostPart,
    state: ChatState,
    ids: EventIdSource,
    now: datetime,
    causation_id: EventId | None,
) -> PostIntended:
    """Turn one status or apology one_plan into the single message event that records it.

    The two plans have the same shape and differ only in the part they post under, so they share
    one builder rather than two that would drift apart.

    Args:
        one_plan: The status line or apology to record.
        part: Which part of the request's output this is.
        state: The chat the message belongs to, which supplies the chat id.
        ids: Where the event id comes from.
        now: The time to stamp the event with.
        causation_id: The event that caused this one, or None.

    Returns:
        The one ``PostIntended`` event the message posts under.
    """
    post_key = post_key_for(one_plan.request_id, one_plan.revision, part)

    outgoing_post = OutgoingPost(
        post_key=post_key,
        chat_id=state.chat_id,
        text=one_plan.text,
        reply_to=one_plan.reply_to,
    )

    event_id = ids.new_event_id()

    message_event = PostIntended(
        event_id=event_id,
        chat_id=state.chat_id,
        at=now,
        causation_id=causation_id,
        post_key=post_key,
        request_id=one_plan.request_id,
        revision=one_plan.revision,
        part=part,
        payload=outgoing_post,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return message_event


def _intend_clarification(
    one_plan: ClarifyPlan,
    state: ChatState,
    ids: EventIdSource,
    now: datetime,
    causation_id: EventId | None,
) -> PostIntended:
    """Turn one clarification plan into the single message event that records it.

    The event names no request and no revision, which ``PostIntended`` allows together but not
    singly: a clarification is about a burst, and naming a request would claim it was about work
    the chat has not created.

    Args:
        one_plan: The question, or the notice that it has run out.
        state: The chat the message belongs to, which supplies the chat id.
        ids: Where the event id comes from.
        now: The time to stamp the event with.
        causation_id: The event that caused this one, or None.

    Returns:
        The one ``PostIntended`` event the clarification posts under.
    """
    post_key = clarify_post_key(one_plan.source_event_id)

    outgoing_post = OutgoingPost(
        post_key=post_key,
        chat_id=state.chat_id,
        text=one_plan.text,
        reply_to=one_plan.reply_to,
    )

    event_id = ids.new_event_id()

    clarify_event = PostIntended(
        event_id=event_id,
        chat_id=state.chat_id,
        at=now,
        causation_id=causation_id,
        post_key=post_key,
        request_id=None,
        revision=None,
        part="clarify",
        payload=outgoing_post,
        chunk_index=FIRST_CHUNK_INDEX,
        chunk_count=MIN_CHUNK_COUNT,
    )

    return clarify_event


def intend(
    plans: Sequence[PostPlan],
    state: ChatState,
    ids: EventIdSource,
    now: datetime,
    causation_id: EventId | None,
    config: OutboxConfig,
) -> tuple[PostIntended, ...]:
    """Turn the release policy's plans into the events that write them down before any send.

    Each event carries the key ``post_key_for`` builds and a payload carrying that same key and
    this chat's id, which is what makes the ``PostIntended`` validators that compare the two pass
    by construction rather than by a caller remembering to keep them in step.

    A chunked answer contributes its whole batch, chunk zero first, in the order it has to be
    appended in.

    ``config`` is not in this function's sketch in the part brief, and is here because the ack
    emoji has nowhere else to come from: ``AckPlan`` carries no emoji and ``OutboxConfig.ack_emoji``
    is the field that configures it, so hard-coding ``DEFAULT_ACK_EMOJI`` here would make that
    field unreachable.

    Args:
        plans: The posts the release policy decided on, in release order.
        state: The chat these posts belong to, which supplies the chat id.
        ids: Where every event id comes from.
        now: The time to stamp every event in this batch with.
        causation_id: The event that caused this batch, or None.
        config: The policy's tunables, which carry the emoji an ack reacts with.

    Returns:
        One ``PostIntended`` per post, in plan order, with a chunked answer's chunks in chunk
        order inside it.
    """
    intended_events: list[PostIntended] = []

    for one_plan in plans:
        if isinstance(one_plan, AckPlan):
            ack_event = _intend_ack(one_plan, state, ids, now, causation_id, config)

            intended_events.append(ack_event)

            continue

        if isinstance(one_plan, CancelAckPlan):
            cancel_ack_event = _intend_cancel_ack(one_plan, state, ids, now, causation_id, config)

            intended_events.append(cancel_ack_event)

            continue

        if isinstance(one_plan, AnswerPlan):
            chunk_events = _intend_answer(one_plan, state, ids, now, causation_id)

            for one_chunk_event in chunk_events:
                intended_events.append(one_chunk_event)

            continue

        if isinstance(one_plan, StatusPlan):
            status_event = _intend_one_message(one_plan, "status", state, ids, now, causation_id)

            intended_events.append(status_event)

            continue

        if isinstance(one_plan, FastTakePlan):
            fast_event = _intend_one_message(one_plan, "fast", state, ids, now, causation_id)

            intended_events.append(fast_event)

            continue

        if isinstance(one_plan, ClarifyPlan):
            clarify_event = _intend_clarification(one_plan, state, ids, now, causation_id)

            intended_events.append(clarify_event)

            continue

        apology_event = _intend_one_message(one_plan, "apology", state, ids, now, causation_id)

        intended_events.append(apology_event)

    intended = tuple(intended_events)

    return intended
