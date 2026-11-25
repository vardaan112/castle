"""Delivery: the one place a decided post becomes a call to a chat platform.

The decision is already made by the time anything here runs. ``policy.plan`` chose what to post,
``policy.intend`` turned that into ``PostIntended`` events and the actor appended them, so what is
left is the part spec section 9 calls pacing: send the pending posts one at a time, oldest first,
wait for each to come back before starting the next, and leave ``min_post_gap_ms`` between them.

**Nothing here appends.** ``deliver`` returns the ``PostConfirmed`` events it earned and the actor
appends them, because only the actor writes to the log. That is also what makes a cancelled or
crashed delivery safe rather than lossy: a confirmation that never reaches the log leaves its key
in ``pending_posts``, the next delivery re-sends that key, and the gateway answers a key it has
already sent from its own record without posting again. The cost of losing a confirmation is one
redundant call, not a duplicate message in the chat.

**Stopping is the response to both failures, and the two differ in what the caller should do next.**
A ``TransientSendError`` comes back as a ``RetryAfter`` hint, because the rest of the batch is
still worth sending later and the platform may have said how long to wait. A ``RejectedSendError``
comes back as a ``PermanentFailure`` naming the key, because that post will be refused every time
and retrying it only spends the budget. Either way the posts already sent are confirmed in the
return value: they really happened, and throwing their confirmations away would make the next
delivery re-send them for no reason.

Delivery stops at the first failure rather than skipping the failed post and carrying on. Spec
section 9 puts one post in flight per chat and makes the next one wait for the previous
confirmation, so a batch whose second post is refused has no defined order to carry on in: the
answer the chat would then see is a later post arriving before an earlier one it was meant to
follow.

The gap is slept **between** sends within one call, so a single post is never delayed and three
posts are paced twice. A delivery resumed after a failure does not re-pace against the last send
of the previous call, because nothing here remembers when that was; ``KNOWN_LIMITS.md`` carries the
row.
"""

from dataclasses import dataclass
from datetime import datetime

from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import PostConfirmed, PostIntended
from chatagent.domain.ids import MessageId, PostKey
from chatagent.domain.messages import OutgoingPost
from chatagent.domain.policy import OutboxConfig
from chatagent.ports.clock import Clock
from chatagent.ports.gateway import ChatGateway, RejectedSendError, TransientSendError
from chatagent.ports.ids import IdGen

__all__ = [
    "DEFAULT_RETRY_AFTER_SECONDS",
    "FIRST_POST_INDEX",
    "MILLISECONDS_PER_SECOND",
    "DeliveryHalt",
    "DeliveryOutcome",
    "PermanentFailure",
    "RetryAfter",
    "deliver",
]

MILLISECONDS_PER_SECOND = 1000

DEFAULT_RETRY_AFTER_SECONDS = 1.0
"""How long to wait when a transient refusal came with no guidance of its own.

The platform is the better judge and its own number is used whenever it gives one. A refusal that
says only "not now" still has to leave the caller a number, because the alternative is a retry loop
with no delay in it at all.
"""

FIRST_POST_INDEX = 0


@dataclass(frozen=True)
class RetryAfter:
    """Delivery stopped on a refusal worth retrying, and this is how long to wait first."""

    seconds: float


@dataclass(frozen=True)
class PermanentFailure:
    """Delivery stopped on a post the platform will refuse every time, and says which and why."""

    post_key: PostKey

    reason: str


type DeliveryHalt = RetryAfter | PermanentFailure
"""Why a delivery stopped early, in the two shapes that call for different responses.

Like the plan union this carries no discriminator: it is produced here and read by the actor in the
same call, so ``isinstance`` narrowing is all either side needs.
"""


@dataclass(frozen=True)
class DeliveryOutcome:
    """What one delivery earned and why it stopped, with ``halted_by`` None when it finished.

    The two fields are independent. A delivery can earn confirmations *and* stop early, which is
    exactly what happens when the third post of a batch is refused, and a caller that read only one
    of them would either lose two confirmed posts or miss the refusal.
    """

    confirmations: tuple[PostConfirmed, ...]

    halted_by: DeliveryHalt | None


async def _send_one_post(gateway: ChatGateway, intended: PostIntended) -> MessageId:
    """Send one intended post or reaction and return the id to confirm it under.

    A reaction is not a message on any platform this system targets, so ``react`` returns nothing
    and the only id available is that of the message it was attached to. ``PostConfirmed`` requires
    one, and the chat state deliberately keeps a reaction out of ``bot_messages`` for that reason:
    the id belongs to whoever wrote the message, not to the bot.

    Args:
        gateway: The platform to send through.
        intended: The post that was written down before this send.

    Returns:
        The platform id of the message, or of the message a reaction was attached to.

    Raises:
        TransientSendError: If the send failed but may succeed on a retry.
        RejectedSendError: If the platform refused the send for good.
    """
    payload = intended.payload

    if isinstance(payload, OutgoingPost):
        posted_message_id = await gateway.post(payload)

        return posted_message_id

    await gateway.react(payload)

    reacted_message_id = payload.message_id

    return reacted_message_id


def _retry_hint_for(error: TransientSendError) -> RetryAfter:
    """Return the wait a transient refusal calls for, falling back when it named none.

    Args:
        error: The refusal the gateway raised.

    Returns:
        The hint to hand back to the caller.
    """
    requested_seconds = error.retry_after

    if requested_seconds is None:
        requested_seconds = DEFAULT_RETRY_AFTER_SECONDS

    hint = RetryAfter(seconds=requested_seconds)

    return hint


def _confirmation_for(
    intended: PostIntended,
    platform_message_id: MessageId,
    ids: IdGen,
    at: datetime,
) -> PostConfirmed:
    """Return the confirmation that closes one intended post's outbox entry.

    The confirmation is caused by the intent it closes, which is what lets a log reader walk from a
    message in the chat back to the decision that put it there.

    Args:
        intended: The post that was sent.
        platform_message_id: The id the platform gave it.
        ids: Where the confirmation's own event id comes from.
        at: The time the send came back, read from the injected clock.

    Returns:
        The ``PostConfirmed`` event, which this module does not append.
    """
    event_id = ids.new_event_id()

    confirmation = PostConfirmed(
        event_id=event_id,
        chat_id=intended.chat_id,
        at=at,
        causation_id=intended.event_id,
        post_key=intended.post_key,
        platform_message_id=platform_message_id,
    )

    return confirmation


async def deliver(
    state: ChatState,
    gateway: ChatGateway,
    clock: Clock,
    ids: IdGen,
    config: OutboxConfig,
) -> DeliveryOutcome:
    """Send every pending post, oldest first, one at a time and paced on the injected clock.

    Each send is awaited before the next one starts, so one post is in flight per chat, and the gap
    is slept between sends rather than before the first: a lone answer is not delayed by the
    pacing. Delivery stops at the first refusal of either kind and reports which, carrying back
    whatever it had already confirmed.

    ``ids`` is not in this function's sketch in the part brief and is here because ``PostConfirmed``
    carries an ``event_id``, which no code outside ``adapters/`` may mint for itself.

    Cancellation is not caught. The confirmations earned so far are lost with the call, which is
    safe because they were only ever return values: every key that was sent is still pending, the
    next delivery re-sends it, and the gateway's idempotency on the key means the chat sees nothing
    twice.

    **Two preconditions this function cannot check, and the caller owns.**

    First, *the caller serialises deliveries per chat.* "One post in flight" holds within one call
    and this function takes no lock, so two overlapping calls interleave their sends: measured, two
    deliveries parked in each other's pacing gap put a later answer in the chat before an earlier
    one, which is the very harm that stopping rather than skipping exists to avoid. With
    overlapping pending sets the gateway's key fence stops the duplicate post, but both calls then
    return confirmations for it and appending the second set raises. The actor is the only intended
    caller and one actor per chat is the design, so this is a precondition rather than a lock.

    Second, *the posts in the state handed here are already durably appended.* The cancellation
    argument above rests on it: "every key that was sent is still pending" is only true if the
    ``PostIntended`` reached the log before the send was attempted. The store's atomic
    commit-and-publish and the actor's append-then-effect ordering supply that; nothing in this
    module does.

    Args:
        state: The chat whose pending posts are to be sent.
        gateway: The platform to send through.
        clock: The only source of time and of waiting.
        ids: Where each confirmation's event id comes from.
        config: The policy's tunables, which carry the minimum gap between posts.

    Returns:
        The confirmations earned, in send order, and why delivery stopped early or None.

    Raises:
        asyncio.CancelledError: If the delivery is cancelled, which is re-raised untouched.
    """
    pending_posts = state.pending_in_order

    pending_count = len(pending_posts)

    confirmations: list[PostConfirmed] = []

    post_index = FIRST_POST_INDEX

    while post_index < pending_count:
        one_post = pending_posts[post_index]

        post_follows_another = post_index > FIRST_POST_INDEX

        if post_follows_another:
            gap_seconds = config.min_post_gap_ms / MILLISECONDS_PER_SECOND

            await clock.sleep(gap_seconds)

        try:
            platform_message_id = await _send_one_post(gateway, one_post)
        except TransientSendError as transient_error:
            retry_hint = _retry_hint_for(transient_error)

            earned_so_far = tuple(confirmations)

            paused = DeliveryOutcome(confirmations=earned_so_far, halted_by=retry_hint)

            return paused
        except RejectedSendError as rejected_error:
            permanent_failure = PermanentFailure(
                post_key=one_post.post_key, reason=rejected_error.reason
            )

            earned = tuple(confirmations)

            stopped = DeliveryOutcome(confirmations=earned, halted_by=permanent_failure)

            return stopped

        confirmed_at = clock.now()

        confirmation = _confirmation_for(one_post, platform_message_id, ids, confirmed_at)

        confirmations.append(confirmation)

        post_index = post_index + 1

    every_confirmation = tuple(confirmations)

    delivered = DeliveryOutcome(confirmations=every_confirmation, halted_by=None)

    return delivered
