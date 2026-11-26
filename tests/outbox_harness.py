"""The driver the outbox's properties are checked through, and the seams parts 4.x and 8.x swap.

It takes a legal history that contains **no posts at all** — ``POSTLESS_CHAT_HISTORIES`` — and walks
it one event at a time. After every event it runs the outbox end to end: it fences the result the
event carried, asks the release policy what to post, turns those plans into ``PostIntended`` events,
folds them, sends them through a gateway, and folds the confirmations. Every post in the run is
therefore a post the outbox decided on, from the state the real system would have shown it, which is
the whole reason the history may not contain one of its own.

**The three seams, which are the point of this module.** A part that needs its own behaviour
replaces one field and nothing else.

* ``OutboxPolicy`` holds the four functions as data: the release policy, the result fence, the
  intention builder and the delivery effect. ``default_policy()`` is the only place the *driver*
  says where they live — the scripted unit tests import the real functions directly — so a part
  with its own release rules passes its own policy and a planted bug can be a wrapper rather
  than an edit.
* ``Harness.gateway`` is the platform. It implements ``ChatGateway``, so a part may pass any other
  implementation.
* ``Harness.clock`` and ``Harness.ids`` are the ``FakeClock`` and the seeded ``IdGen``, so one seed
  reproduces a whole run, ids included.

**Where the four functions come from.** All four — ``plan`` from part 3.1 and
``classify_result``, ``intend`` and ``deliver`` from part 3.2 — are imported at the top of this
module like anything else. They are held on ``OutboxPolicy`` rather than called directly, so parts
4.x and 8.x can swap one of them for their own without touching the driver, and ``default_policy``
is the single place that says where the real ones live.

**The order of a step, and why the fence comes before the fold.** ``classify_result``'s own contract
is that it is given "the chat as it stands *before* this result has been applied to it": it reads
``active_workers`` and the request's state, and the fold of a ``ResultReady`` changes both. So a
step classifies first, on the state the event has not yet reached, then folds the event, then folds
the ``ResultDiscarded`` if the fence asked for one. A classification is thrown away when the fold
refuses the result it was about, because the actor appends both events together or neither.
``classify_result`` also *raises* for a request the chat never created, so it is asked only about a
result whose request is there.

**Why an event the fold refuses is dropped rather than raised.** The history's walk was drawn
against a chat in which nothing is ever posted, and this driver posts. So a request the walk still
believes is READY may already be POSTED here, and the walk's next step for it — a cancel, a
restarting amendment — is then a move no rule allows. `SPEC.md` section 4 says what to do with
exactly that: ``transition`` raises and "the actor logs and drops it". Each drop is recorded on its
step with the reason the fold gave, so a property can read them and a divergence is visible rather
than silent. Nothing the *outbox* produces is dropped quietly in the same sense: an intention or a
confirmation the fold refuses is recorded as a ``Refusal``, which is a finding for the properties to
report, not a step the driver is entitled to skip.

**The drain.** A history ends wherever its step budget ran out, which may be one event after a
request failed and before its apology was due. So the walk is followed by drain steps: the clock
moves past the longest wait in the config and the outbox is asked again, until a round produces no
intention and no confirmation. A run therefore ends quiescent, and "every failed request got exactly
one apology" is a question with an answer. A run that never goes quiet sets ``drain_exhausted``
rather than raising, because that is usually a symptom of a property that is already broken and the
property's own failure message is the more useful one.

**What the gateway translates, and why.** ``MemoryGateway`` refuses a ``reply_to`` or a reaction
target it never minted, which is correct platform behaviour: on a real platform every id a post
quotes came from that platform. A generated history's message ids never did — they are ``m-0``,
``m-1`` — so every answer and every ack would be refused for a reason that has nothing to do with
the outbox. ``HarnessGateway`` is the thin adapter that closes that gap exactly as a real gateway
adapter would: it injects each ingested message into a real ``MemoryGateway`` to obtain the
platform's own id, keeps the mapping both ways, and translates the one field that names a message on
the way out. The ``post_key`` is never touched, so the fence and the de-duplication that property 1
is about are the real gateway's own, and so is the transcript, the failure budget and the minting.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.domain.chat_state import ChatState, empty
from chatagent.domain.errors import IllegalTransition, StateError
from chatagent.domain.events import (
    Event,
    MessageReceived,
    PostConfirmed,
    PostIntended,
    ResultDiscarded,
    ResultReady,
)
from chatagent.domain.fields import evolve
from chatagent.domain.ids import ChatId, EventId, MessageId, PostKey
from chatagent.domain.messages import ChatMessage, InboundMessage, OutgoingPost, Reaction
from chatagent.domain.policy import (
    Classification,
    Discard,
    OutboxConfig,
    PostPlan,
    classify_result,
    intend,
    plan,
)
from chatagent.outbox.outbox import DeliveryHalt, DeliveryOutcome, deliver
from chatagent.ports.clock import Clock
from chatagent.ports.gateway import ChatGateway, GatewayError
from chatagent.ports.ids import IdGen
from tests.builders import make_result_discarded
from tests.histories import HISTORY_START, ChatHistory

__all__ = [
    "DEFAULT_HARNESS_SEED",
    "Harness",
    "HarnessError",
    "HarnessGateway",
    "HarnessRun",
    "HarnessStep",
    "OutboxPolicy",
    "Refusal",
    "UnregisteredMessageError",
    "default_policy",
    "drive",
    "drive_events",
    "new_harness",
    "run_history",
]

HARNESS_START = HISTORY_START
"""The instant the harness clock starts at, which is where a generated history is stamped from."""

DEFAULT_HARNESS_SEED = 1

DELIVERY_ADVANCE_SECONDS = 1.0

MAX_DELIVERY_ROUNDS = 64

MAX_DRAIN_ROUNDS = 8

EXTRA_DRAIN_SECONDS = 1.0

NO_ROUNDS = 0


class HarnessError(Exception):
    """The harness itself could not continue, which is never a finding about the outbox."""


class UnregisteredMessageError(HarnessError):
    """A post named a message this chat never ingested, so no platform id exists for it."""


type PlanFunction = Callable[[ChatState, datetime, OutboxConfig], Sequence[PostPlan]]
"""``plan(state, now, config)``: what the release policy has decided to post, as pure values."""

type ClassifyFunction = Callable[[ChatState, ResultReady], Classification]
"""``classify_result(state, result)``: post this result, or throw it away and say why."""

type IntendFunction = Callable[
    [Sequence[PostPlan], ChatState, IdGen, datetime, EventId | None, OutboxConfig],
    tuple[PostIntended, ...],
]
"""``intend(plans, state, ids, now, causation_id, config)``: the events that write plans down."""

type DeliverFunction = Callable[
    [ChatState, ChatGateway, Clock, IdGen, OutboxConfig],
    Awaitable[DeliveryOutcome],
]
"""``deliver(state, gateway, clock, ids, config)``: send what is pending, report what it earned."""


@dataclass(frozen=True)
class OutboxPolicy:
    """The four decisions the driver makes on every step, held as data so a part can swap one."""

    plan: PlanFunction

    classify_result: ClassifyFunction

    intend: IntendFunction

    deliver: DeliverFunction


def default_policy() -> OutboxPolicy:
    """Return the policy made of the four real functions parts 3.1 and 3.2 wrote.

    This is the one place the *driver* names where those functions live, so a part that wants its
    own release rule replaces the field rather than every call site. The scripted unit tests import
    them directly and are unaffected by a swap here.

    Returns:
        The policy the properties run against.
    """

    policy = OutboxPolicy(
        plan=plan,
        classify_result=classify_result,
        intend=intend,
        deliver=deliver,
    )

    return policy


class HarnessGateway:
    """A real ``MemoryGateway`` behind the one translation a generated history needs.

    Every message the chat ingests is injected into the inner gateway, which mints the platform id a
    real platform would have given it. A post or a reaction on the way out has the one field that
    names a message rewritten from the chat's id to that platform id, through ``evolve``, so the
    payload is re-validated rather than patched. Nothing else about the send is changed, and in
    particular the ``post_key`` is not, because the key is the fence.
    """

    def __init__(self, clock: Clock) -> None:
        """Start an empty platform reading its time from the given clock.

        Args:
            clock: The clock the inner ``MemoryGateway`` stamps its transcript from.
        """
        self.acked: list[MessageId] = []

        self._inner = MemoryGateway(clock)

        self._platform_ids: dict[MessageId, MessageId] = {}

        self._chat_ids: dict[MessageId, MessageId] = {}

    async def ack(self, message_id: MessageId) -> None:
        """Record the ack and do nothing else: this double delivers nothing to redeliver.

        Args:
            message_id: The message that is now durably recorded.
        """
        self.acked.append(message_id)

    def register(self, message: ChatMessage) -> MessageId:
        """Deliver one ingested message to the platform and remember the id it was given.

        Args:
            message: The message the chat has just received.

        Returns:
            The platform id the inner gateway minted for it.
        """
        delivered_reply_to = self._platform_id_or_given(message.reply_to)

        delivered = self._inner.inject(
            chat_id=message.chat_id,
            sender=message.sender,
            text=message.text,
            reply_to=delivered_reply_to,
        )

        platform_id = delivered.message_id

        self._platform_ids[message.message_id] = platform_id

        self._chat_ids[platform_id] = message.message_id

        return platform_id

    def platform_id_for(self, chat_message_id: MessageId) -> MessageId:
        """Return the platform id of one message this chat ingested.

        Args:
            chat_message_id: The id the chat's own events use.

        Returns:
            The id the platform minted for it.

        Raises:
            UnregisteredMessageError: If this chat never ingested that message, which means a plan
                quoted a message the chat has no record of.
        """
        platform_id = self._platform_ids.get(chat_message_id)

        if platform_id is None:
            unknown_message = (
                f"a post named message {chat_message_id}, which this chat never ingested, so the "
                f"platform has no id for it"
            )

            raise UnregisteredMessageError(unknown_message)

        return platform_id

    def chat_id_for(self, platform_message_id: MessageId) -> MessageId | None:
        """Return the chat's own id for one platform message, or None for one it never ingested.

        Args:
            platform_message_id: An id the platform minted, as a transcript entry carries it.

        Returns:
            The id the chat's events use for that message, or None when the platform minted it for
            a post of ours rather than for an ingested message.
        """
        chat_message_id = self._chat_ids.get(platform_message_id)

        return chat_message_id

    def incoming(self) -> AsyncIterator[InboundMessage]:
        """Return the inner gateway's stream of delivered messages."""
        delivery_iterator = self._inner.incoming()

        return delivery_iterator

    async def post(self, post: OutgoingPost) -> MessageId:
        """Send one post, with its quoted message translated to the platform's own id.

        Args:
            post: What the outbox decided to send.

        Returns:
            The platform id of the message.

        Raises:
            UnregisteredMessageError: If the post quotes a message this chat never ingested.
            GatewayError: Whatever the inner gateway raises.
        """
        sent_post = post

        if post.reply_to is not None:
            platform_reply_to = self.platform_id_for(post.reply_to)

            sent_post = evolve(post, reply_to=platform_reply_to)

        message_id = await self._inner.post(sent_post)

        return message_id

    async def react(self, reaction: Reaction) -> None:
        """Attach one emoji, with its target translated to the platform's own id.

        Args:
            reaction: What the outbox decided to react with.

        Raises:
            UnregisteredMessageError: If the target is a message this chat never ingested.
            GatewayError: Whatever the inner gateway raises.
        """
        platform_target = self.platform_id_for(reaction.message_id)

        sent_reaction = evolve(reaction, message_id=platform_target)

        await self._inner.react(sent_reaction)

    def transcript(self) -> tuple[TranscriptEntry, ...]:
        """Return the inner gateway's transcript: every delivery, post and reaction in order."""
        entries = self._inner.transcript()

        return entries

    def fail_next(self, count: int, error: GatewayError) -> None:
        """Arm the inner gateway's next sends to fail, so a retry can be exercised.

        Args:
            count: How many of the next sends raise.
            error: The error they raise.
        """
        self._inner.fail_next(count, error)

    def _platform_id_or_given(self, chat_message_id: MessageId | None) -> MessageId | None:
        """Return the platform id of a message if it has one, and the id as given if it has not.

        An inbound message's ``reply_to`` is what a member did rather than a send this gateway may
        refuse, so it is passed through untranslated when the chat has not ingested its target.
        Nothing in a generated history quotes a message that has not arrived, so the untranslated
        case is for a scenario that does.

        Args:
            chat_message_id: The quoted message's chat id, or None.

        Returns:
            The platform id, the given id, or None.
        """
        if chat_message_id is None:
            no_quote = None

            return no_quote

        platform_id = self._platform_ids.get(chat_message_id)

        if platform_id is None:
            return chat_message_id

        return platform_id


_IMPLEMENTS_CHAT_GATEWAY: type[ChatGateway] = HarnessGateway


@dataclass(frozen=True)
class Refusal:
    """One event the outbox produced that the fold would not accept, and what it said.

    This is always a finding. The driver drops a *history* event the fold refuses, because the
    history was drawn against a chat that never posts and the actor drops such an event too. An
    intention or a confirmation is the outbox's own output, so a fold that refuses one is the fold
    catching the outbox, and the properties report it rather than the driver hiding it.
    """

    event: Event

    reason: str


@dataclass(frozen=True)
class HarnessStep:
    """One event of the history, and everything the outbox did in response to it.

    ``state_at_decision`` is the state ``plan`` and ``intend`` were called with: the history's event
    and any discard are already folded in, and the step's own intentions are not. It is the state
    every "at intent time" question has to be asked of.

    ``classification`` is what the fence said about the result this event carried, read from the
    state *before* the event was folded, which is the state ``classify_result`` requires.
    """

    index: int

    now: datetime

    source_event: Event | None

    source_drop_reason: str | None

    classification: Classification | None

    discards: tuple[ResultDiscarded, ...]

    plans: tuple[PostPlan, ...]

    intentions: tuple[PostIntended, ...]

    confirmations: tuple[PostConfirmed, ...]

    refusals: tuple[Refusal, ...]

    delivery_halt: DeliveryHalt | None

    state_at_decision: ChatState

    state_after: ChatState

    transcript_after: tuple[TranscriptEntry, ...]

    def describe(self) -> str:
        """Return one line naming this step, for a failure message to say where it broke."""
        event_name = "drain"

        if self.source_event is not None:
            event_name = self.source_event.type

        description = f"step {self.index} ({event_name}, now={self.now.isoformat()})"

        return description


@dataclass(frozen=True)
class HarnessRun:
    """One finished run: every step, the state it ended in and the transcript it produced.

    ``drain_exhausted`` says the outbox was still producing posts when the drain budget ran out,
    which means this run never went quiet. It is recorded rather than raised, because a run that
    never settles is usually a run in which some *other* property is already broken — a post key
    intended over and over, for instance — and raising here would replace that property's own
    failure message with a complaint about the drain. One named test reports this flag, and every
    property reads the steps the run did take.
    """

    chat_id: ChatId

    config: OutboxConfig

    steps: tuple[HarnessStep, ...]

    intentions: tuple[PostIntended, ...]

    final_state: ChatState

    transcript: tuple[TranscriptEntry, ...]

    gateway: HarnessGateway

    drain_exhausted: bool

    def intention_for(self, post_key: PostKey | None) -> PostIntended | None:
        """Return the intention one post was sent under, or None when it was not one of ours.

        This is how a reader of the transcript learns a post's part, request and revision without
        reading them back out of the key, which nothing in this system is allowed to do.

        Args:
            post_key: The key a transcript entry carries, which is None for a delivered message.

        Returns:
            The intention that key belongs to, or None.
        """
        if post_key is None:
            not_a_post_of_ours = None

            return not_a_post_of_ours

        for one_intention in self.intentions:
            if one_intention.post_key == post_key:
                return one_intention

        unknown_key = None

        return unknown_key

    def refusals(self) -> tuple[Refusal, ...]:
        """Return every intention or confirmation the fold refused, across the whole run."""
        collected: list[Refusal] = []

        for one_step in self.steps:
            for one_refusal in one_step.refusals:
                collected.append(one_refusal)

        all_refusals = tuple(collected)

        return all_refusals


@dataclass(frozen=True)
class Harness:
    """The injected world one run happens in: its clock, its ids, its platform and its policy."""

    clock: FakeClock

    ids: SeededIdGen

    gateway: HarnessGateway

    policy: OutboxPolicy

    config: OutboxConfig


def new_harness(*, seed: int, config: OutboxConfig, policy: OutboxPolicy) -> Harness:
    """Build a world for one run, with one clock, one id generator and one platform.

    Args:
        seed: The seed every id in the run is minted from, so a failure reproduces exactly.
        config: The outbox tunables the run uses.
        policy: The four decisions the run makes, any one of which a part may replace.

    Returns:
        The harness, with its clock standing at the instant a history is stamped from.
    """
    clock = FakeClock(HARNESS_START)

    ids = SeededIdGen(seed)

    gateway = HarnessGateway(clock)

    harness = Harness(clock=clock, ids=ids, gateway=gateway, policy=policy, config=config)

    return harness


def _apply_event(state: ChatState, event: Event) -> tuple[ChatState, str | None]:
    """Apply one event to the state, or hand back the state unchanged and say why it was refused.

    Args:
        state: The state before the event.
        event: The event to fold in.

    Returns:
        The state after the event and None, or the state unchanged and the refusal's own message.
    """
    try:
        next_state = state.apply(event)
    except (StateError, IllegalTransition) as refusal:
        refusal_name = type(refusal).__name__

        reason = f"{refusal_name}: {refusal}"

        return state, reason

    return next_state, None


def _drain_advance_seconds(config: OutboxConfig) -> float:
    """Return how far a drain round moves the clock: past every wait the config can impose.

    Args:
        config: The outbox tunables this run uses.

    Returns:
        A number of seconds strictly greater than the longest wait in the config, so a drain round
        cannot stop short of a post that was only waiting for time to pass.
    """
    longest_wait = config.ack_wait_s

    if config.status_after_s > longest_wait:
        longest_wait = config.status_after_s

    advance_seconds = longest_wait + EXTRA_DRAIN_SECONDS

    return advance_seconds


async def _advance_to(clock: FakeClock, moment: datetime) -> None:
    """Move the clock to the given instant, or let it settle when it is already past it.

    Delivery spends virtual time, so the clock can be ahead of the next event's own stamp. Time
    never runs backwards here: it is moved forward to the event, or left where it is.

    Args:
        clock: The run's clock.
        moment: The instant to reach.
    """
    current_time = clock.now()

    if moment <= current_time:
        await clock.run_until_idle()

        return

    gap: timedelta = moment - current_time

    await clock.advance(gap.total_seconds())


async def _advance_for_step(harness: Harness, source_event: Event | None) -> None:
    """Move the clock to where this step happens.

    Args:
        harness: The world this run happens in.
        source_event: The history event this step is for, or None for a drain step.
    """
    if source_event is None:
        drain_seconds = _drain_advance_seconds(harness.config)

        await harness.clock.advance(drain_seconds)

        return

    await _advance_to(harness.clock, source_event.at)


def _classification_for(
    harness: Harness, state: ChatState, source_event: Event | None
) -> Classification | None:
    """Ask the fence about the result this event carried, before the event has been folded.

    ``classify_result`` reads the request's state and the workers it is tracking, both of which the
    fold of a ``ResultReady`` changes, and its contract is the state before that fold. It also
    raises for a request the chat has never created, so a result whose request was never created
    here — because the creation was itself dropped — is not put to it.

    Args:
        harness: The world this run happens in.
        state: The state before the event has been applied.
        source_event: The history event, which carries a result only when it is a ``ResultReady``.

    Returns:
        What the fence decided, or None when this event carried no result to fence.
    """
    if not isinstance(source_event, ResultReady):
        nothing_to_fence = None

        return nothing_to_fence

    request_is_known = source_event.request_id in state.requests

    if not request_is_known:
        no_state_to_fence_against = None

        return no_state_to_fence_against

    classification = harness.policy.classify_result(state, source_event)

    return classification


def _discard_event_if_refused(
    harness: Harness,
    source_event: Event | None,
    classification: Classification | None,
    causation_id: EventId | None,
) -> ResultDiscarded | None:
    """Build the event that records a result the fence threw away, or None if it accepted it.

    The reason and the worker both come from the ``Discard`` rather than from the result: part 3.2
    names a worker only for a lost race, and taking ``result.worker_id`` here would put a worker on
    a cancelled or stale discard and read as a race that never happened.

    Both kinds of narrowing happen here rather than in the caller, so the caller reads as one
    question and this function is the one place that knows a discard is only ever about a result.

    Args:
        harness: The world this run happens in, which holds the id generator and the clock.
        source_event: The event the step is for, which carries a result or does not.
        classification: What the fence decided, or None when there was nothing to fence.
        causation_id: The event that caused this one, which is the result itself.

    Returns:
        The ``ResultDiscarded`` event to append, or None when nothing is to be discarded.
    """
    if not isinstance(classification, Discard):
        nothing_refused = None

        return nothing_refused

    if not isinstance(source_event, ResultReady):
        nothing_to_discard = None

        return nothing_to_discard

    event = make_result_discarded(
        event_id=harness.ids.new_event_id(),
        chat_id=source_event.chat_id,
        at=harness.clock.now(),
        causation_id=causation_id,
        request_id=source_event.request_id,
        revision=source_event.revision,
        reason=classification.reason,
        worker_id=classification.worker_id,
    )

    return event


async def _run_delivery(
    harness: Harness, state: ChatState
) -> tuple[tuple[PostConfirmed, ...], DeliveryHalt | None]:
    """Run one delivery to completion on virtual time, and report why it stopped.

    ``deliver`` paces itself on the injected clock, and a ``FakeClock`` only moves when somebody
    moves it, so the delivery runs as a task while this function advances time under it. The first
    round spends no time at all, so a delivery that needs none costs the run none.

    A halt is not a harness failure. A transient refusal is a thing the outbox is supposed to
    survive: the post stays pending, and the next step sends it again under the same key. That retry
    is what property 1 is really about, so the halt is recorded and the walk goes on.

    Args:
        harness: The world this run happens in.
        state: The state whose pending posts are to be sent.

    Returns:
        The confirmations the delivery earned, and why it stopped early, or None when it finished.

    Raises:
        HarnessError: If the delivery is still not finished after ``MAX_DELIVERY_ROUNDS`` rounds,
            which means it is waiting for something this harness does not know how to advance.
    """
    delivery = harness.policy.deliver(
        state, harness.gateway, harness.clock, harness.ids, harness.config
    )

    delivery_task = asyncio.ensure_future(delivery)

    await harness.clock.run_until_idle()

    rounds_spent = NO_ROUNDS

    while not delivery_task.done() and rounds_spent < MAX_DELIVERY_ROUNDS:
        await harness.clock.advance(DELIVERY_ADVANCE_SECONDS)

        rounds_spent = rounds_spent + 1

    if not delivery_task.done():
        delivery_task.cancel()

        with contextlib.suppress(asyncio.CancelledError):
            await delivery_task

        stuck_message = (
            f"deliver did not finish after {MAX_DELIVERY_ROUNDS} rounds of "
            f"{DELIVERY_ADVANCE_SECONDS}s of virtual time"
        )

        raise HarnessError(stuck_message)

    outcome = await delivery_task

    return outcome.confirmations, outcome.halted_by


def _register_message(harness: Harness, event: Event) -> None:
    """Give the platform the message this event delivered, so a post may quote it.

    Args:
        harness: The world this run happens in.
        event: The event just folded in, which registers a message only when it delivered one.
    """
    if not isinstance(event, MessageReceived):
        return

    harness.gateway.register(event.message)


def _fold_outbox_events(
    state: ChatState, events: Sequence[Event]
) -> tuple[ChatState, list[Refusal]]:
    """Fold the outbox's own events in, recording any the fold refuses.

    Args:
        state: The state before them.
        events: The intentions or confirmations, in the order the outbox produced them.

    Returns:
        The state after them, and one refusal per event the fold would not take.
    """
    working_state = state

    refusals: list[Refusal] = []

    for one_event in events:
        working_state, refusal_reason = _apply_event(working_state, one_event)

        if refusal_reason is not None:
            refusals.append(Refusal(event=one_event, reason=refusal_reason))

    return working_state, refusals


async def _take_step(
    harness: Harness, state: ChatState, index: int, source_event: Event | None
) -> tuple[HarnessStep, ChatState]:
    """Run the whole outbox once, for one event of the history or for one drain round.

    The order is the one the brief fixes, with the fence where its own contract requires it: fence
    the result the event carries against the state before it, fold the event, record the discard,
    plan, intend, fold the intentions, deliver, fold the confirmations.

    Args:
        harness: The world this run happens in.
        state: The state before this step.
        index: Which step of the run this is, counted from one.
        source_event: The history event, or None for a drain round after the history has ended.

    Returns:
        The record of the step, and the state it leaves behind.
    """
    await _advance_for_step(harness, source_event)

    now = harness.clock.now()

    classification = _classification_for(harness, state, source_event)

    working_state = state

    drop_reason: str | None = None

    causation_id: EventId | None = None

    if source_event is not None:
        causation_id = source_event.event_id

        working_state, drop_reason = _apply_event(state, source_event)

    event_was_folded = source_event is not None and drop_reason is None

    if event_was_folded and source_event is not None:
        _register_message(harness, source_event)

    refusals: list[Refusal] = []

    discards: list[ResultDiscarded] = []

    discard_event: ResultDiscarded | None = None

    if event_was_folded:
        discard_event = _discard_event_if_refused(
            harness, source_event, classification, causation_id
        )

    if discard_event is not None:
        discards.append(discard_event)

        working_state, discard_refusals = _fold_outbox_events(working_state, [discard_event])

        refusals.extend(discard_refusals)

    state_at_decision = working_state

    plans = harness.policy.plan(state_at_decision, now, harness.config)

    intentions = harness.policy.intend(
        plans, state_at_decision, harness.ids, now, causation_id, harness.config
    )

    working_state, intention_refusals = _fold_outbox_events(working_state, intentions)

    refusals.extend(intention_refusals)

    confirmations, delivery_halt = await _run_delivery(harness, working_state)

    working_state, confirmation_refusals = _fold_outbox_events(working_state, confirmations)

    refusals.extend(confirmation_refusals)

    step = HarnessStep(
        index=index,
        now=now,
        source_event=source_event,
        source_drop_reason=drop_reason,
        classification=classification,
        discards=tuple(discards),
        plans=tuple(plans),
        intentions=intentions,
        confirmations=confirmations,
        refusals=tuple(refusals),
        delivery_halt=delivery_halt,
        state_at_decision=state_at_decision,
        state_after=working_state,
        transcript_after=harness.gateway.transcript(),
    )

    return step, working_state


def _step_was_quiet(step: HarnessStep) -> bool:
    """Report whether the outbox did nothing at all on one step.

    Args:
        step: The step to judge.

    Returns:
        True when nothing was discarded, intended or confirmed, which is what ends the drain.
    """
    discard_count = len(step.discards)

    intention_count = len(step.intentions)

    confirmation_count = len(step.confirmations)

    nothing_happened = discard_count == 0 and intention_count == 0 and confirmation_count == 0

    return nothing_happened


def _collected_intentions(steps: Sequence[HarnessStep]) -> tuple[PostIntended, ...]:
    """Return every intention the run produced, in the order it produced them."""
    collected: list[PostIntended] = []

    for one_step in steps:
        for one_intention in one_step.intentions:
            collected.append(one_intention)

    all_intentions = tuple(collected)

    return all_intentions


async def drive_events(harness: Harness, chat_id: ChatId, events: Sequence[Event]) -> HarnessRun:
    """Walk one chat's events through the whole outbox, then drain it until it goes quiet.

    This is the entry point a scenario uses, because a scenario is a list of events rather than a
    generated ``ChatHistory``.

    Args:
        harness: The world this run happens in.
        chat_id: The chat the events belong to.
        events: The events to walk, in log order, none of which may be a post.

    Returns:
        The finished run, whose ``drain_exhausted`` says whether the outbox ever went quiet.
    """
    state = empty(chat_id)

    steps: list[HarnessStep] = []

    step_index = 0

    for one_event in events:
        step_index = step_index + 1

        one_step, state = await _take_step(harness, state, step_index, one_event)

        steps.append(one_step)

    outbox_has_settled = False

    drain_rounds = NO_ROUNDS

    while not outbox_has_settled and drain_rounds < MAX_DRAIN_ROUNDS:
        step_index = step_index + 1

        drain_rounds = drain_rounds + 1

        one_step, state = await _take_step(harness, state, step_index, None)

        steps.append(one_step)

        outbox_has_settled = _step_was_quiet(one_step)

    collected_steps = tuple(steps)

    run = HarnessRun(
        chat_id=chat_id,
        config=harness.config,
        steps=collected_steps,
        intentions=_collected_intentions(collected_steps),
        final_state=state,
        transcript=harness.gateway.transcript(),
        gateway=harness.gateway,
        drain_exhausted=not outbox_has_settled,
    )

    return run


async def drive(harness: Harness, history: ChatHistory) -> HarnessRun:
    """Walk one generated postless history through the whole outbox.

    Args:
        harness: The world this run happens in.
        history: A history drawn from ``POSTLESS_CHAT_HISTORIES``.

    Returns:
        The finished run.
    """
    run = await drive_events(harness, history.chat_id, history.events)

    return run


async def run_history(
    history: ChatHistory,
    *,
    config: OutboxConfig,
    policy: OutboxPolicy,
    seed: int = DEFAULT_HARNESS_SEED,
) -> HarnessRun:
    """Build a world and walk one postless history through it, in one call.

    Args:
        history: A history drawn from ``POSTLESS_CHAT_HISTORIES``.
        config: The outbox tunables to run under.
        policy: The four decisions to run with, usually ``default_policy()``.
        seed: The seed ids are minted from.

    Returns:
        The finished run.
    """
    harness = new_harness(seed=seed, config=config, policy=policy)

    run = await drive(harness, history)

    return run
