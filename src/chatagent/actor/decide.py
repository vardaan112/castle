"""``decide``: everything the actor works out about one input, with nothing done yet.

One function takes the chat as it stands, one input and the time, and returns the events to append
and the effects to run after they are appended. It touches no clock, no gateway and no store, so
every judgment the actor makes is a value two plain arguments determine.

**Every event it returns applies cleanly to the state it was given, in the order it is returned.**
That is not checked afterwards; it is how this module is built. ``_Run`` folds each event onto its
own state as it is decided, so a later decision in the same step reads the state the earlier events
produced: a worker starts on the revision an amendment in the same step just raised, and a slot is
asked for only when the fold really did leave the request queued. A version deciding everything
against the entry state would pass a table test and break the moment two decisions interacted.

**The tail runs after every input**, in one order: unblock what dependencies have freed, plan and
write down the posts that are owed, deliver if anything is pending, then set a timer for whatever
only time will bring. That is why ``Tick`` is an input at all — it contributes nothing but the
tail, which is the whole of what the passage of time can change.

``decide`` raises rather than returning when the log and the input disagree about something only a
bug could produce: a result naming a revision the chat has not reached is ``classify_result``'s
documented refusal, and spec section 4 gives the actor the job of logging and dropping such an
event. An input that is merely out of date — a slot for a request that has since finished, a report
from a worker that lost its race — is ordinary and produces an empty step.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

from chatagent.actor.cancel_choice import (
    CancelChoice,
    choice_from_a_reply,
    choice_from_the_words,
    live_request_ids_for,
)
from chatagent.actor.effects import (
    NO_DELAY,
    AckMessage,
    CancelWorkers,
    Debounce,
    Deliver,
    Effect,
    RequestSlot,
    RunIntakeModel,
    StartFastTake,
    StartWorker,
    SteerWorker,
    WakeAt,
)
from chatagent.actor.inputs import (
    ActorInput,
    BurstClosed,
    DeliveryFinished,
    FastTakeDelivered,
    Incoming,
    IntakeResolved,
    Recover,
    SlotGranted,
    WorkerErrored,
    WorkerReported,
    WorkerSteeredInput,
)
from chatagent.domain.chat_state import ChatState, OpenQuestion, unblockable
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import (
    AmendMode,
    AmendRejected,
    BurstCollected,
    CancelChoicePath,
    ChatterIgnored,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    Event,
    FailureReason,
    FastTakeReady,
    IntakeDecided,
    IntakeSource,
    MessageReceived,
    PostFailed,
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
from chatagent.domain.ids import (
    FIRST_REVISION,
    EventId,
    MessageId,
    ModelCallId,
    RequestId,
    Seq,
    UserId,
    WorkerId,
    next_revision,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.policy import (
    CLARIFY_EXPIRED_TEXT,
    KEEPING_BOTH_TEXT,
    KEEPING_THEM_TEXT,
    TWO_CANDIDATES,
    WAKEUP_RESOLUTION,
    Accept,
    CancelAckPlan,
    ClarifyPlan,
    Discard,
    OutboxConfig,
    classify_result,
    intend,
    next_wakeup,
    plan,
)
from chatagent.domain.requests import (
    MIN_QUESTION_LENGTH,
    Request,
    RequestSpec,
    RequestState,
    is_terminal,
)
from chatagent.intake.classifier import Clarify
from chatagent.intake.rules import IntakeConfig, NeedsModel, RuleClarify, apply_rules
from chatagent.outbox.outbox import PermanentFailure
from chatagent.ports.ids import IdGen

__all__ = [
    "DEFAULT_CLARIFY_TIMEOUT_S",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_RESTART_THRESHOLD_S",
    "RETRYABLE_FAILURE_REASONS",
    "RETRY_BACKOFF_SECONDS",
    "ActorConfig",
    "Step",
    "backoff_delay_s",
    "decide",
]

DEFAULT_MAX_ATTEMPTS = 3

DEFAULT_RESTART_THRESHOLD_S = 5.0
"""How old a run has to be before an amendment is worth steering rather than restarting.

Spec section 8's number. Below it the run has cost almost nothing, so throwing it away and asking
the new question cleanly beats carrying a conversation that was built around the old one; the tool
cache means the restart re-reads nothing.
"""

RETRYABLE_FAILURE_REASONS: frozenset[FailureReason] = frozenset(
    ["rate_limited", "server_error", "timeout"]
)
"""The failures another attempt could plausibly survive, which is the whole retry rule's input.

Named once here rather than tested for inline, because the complement is the interesting half:
every other member of ``FailureReason`` is final. A budget that has run out, a request the model
refused as malformed and an internal error are all states a second identical attempt would reach
again, so spending an attempt on one buys nothing and delays the apology the chat is owed.
"""

RETRY_BACKOFF_SECONDS: tuple[float, ...] = (1.0, 2.0, 4.0)
"""The wait before a retry when the platform named none, indexed by the attempt that failed.

A platform that says ``retry_after`` is believed instead, because it knows when it will answer
again. The table is for the failures that say nothing: a doubling wait, starting at one second so
that a provider having a bad moment is not asked again inside it, and ending well short of the
patience of somebody waiting in a chat.
"""

DEFAULT_CLARIFY_TIMEOUT_S = 120.0
"""How long a clarifying question waits for its answer before the bot stops waiting.

The part brief's number; ``SPEC.md`` names none. It is long enough for a group chat to notice the
question and short enough that an unanswered one does not sit in the state for the rest of the
conversation, holding the sender's next burst into rule 3 as an answer to a question nobody
remembers.
"""

AMEND_IN_PLACE: AmendMode = "in_place"

AMEND_STEER: AmendMode = "steer"

AMEND_RESTART: AmendMode = "restart"

STARTABLE_STATES: frozenset[RequestState] = frozenset([RequestState.QUEUED, RequestState.RUNNING])

RESTARTING_STATES: frozenset[RequestState] = frozenset([RequestState.RUNNING, RequestState.READY])

NO_ATTEMPTS = 0

FIRST_ATTEMPT = 1

DEEP_COST_CLASS = "deep"
"""The one cost class a fast take is worth making, because it is the only slow one."""

FIRST_BACKOFF_INDEX = 0


def backoff_delay_s(attempt: int) -> float:
    """Return how long to wait before retrying the attempt that has just failed.

    Args:
        attempt: Which attempt failed, counted from one.

    Returns:
        That attempt's entry in ``RETRY_BACKOFF_SECONDS``. An attempt past the end of the table
        takes its last entry, because a revision fence and a hedge can both produce a retry the
        attempt budget alone would not have allowed, and such a retry still has to wait.
    """
    index = attempt - FIRST_ATTEMPT

    if index < FIRST_BACKOFF_INDEX:
        index = FIRST_BACKOFF_INDEX

    last_index = len(RETRY_BACKOFF_SECONDS) - 1

    if index > last_index:
        index = last_index

    delay_s = RETRY_BACKOFF_SECONDS[index]

    return delay_s


@dataclass(frozen=True)
class ActorConfig:
    """Everything ``decide`` is tuned by, gathered so one object is threaded through the actor."""

    intake: IntakeConfig

    outbox: OutboxConfig

    max_attempts: int = DEFAULT_MAX_ATTEMPTS

    restart_threshold_s: float = DEFAULT_RESTART_THRESHOLD_S

    clarify_timeout_s: float = DEFAULT_CLARIFY_TIMEOUT_S

    def __post_init__(self) -> None:
        """Reject a clarification window that cannot be represented as a window at all.

        ``ClarificationAsked`` requires ``expires_at`` to be strictly later than ``at``, so a
        window that rounds to nothing at ``datetime``'s own microsecond resolution would be an
        event the fold refuses and an actor that dies the first time it has to ask something. One
        resolution is the smallest window that is really a window.

        Raises:
            ValueError: If clarify_timeout_s is under one microsecond.
        """
        window = timedelta(seconds=self.clarify_timeout_s)

        if window < WAKEUP_RESOLUTION:
            short_message = (
                f"clarify_timeout_s must be at least {WAKEUP_RESOLUTION.total_seconds()} "
                f"seconds, got {self.clarify_timeout_s}"
            )

            raise ValueError(short_message)


@dataclass(frozen=True)
class Step:
    """What one input came to: the events to append, then the effects to run.

    The two lists are kept apart rather than interleaved because the actor treats them differently
    and in a fixed order: the events go to the store under an expected version, and only once that
    append has returned do the effects run. A caller holding one list could not tell which half it
    had, and running an effect before its event was durable is the crash this ordering exists to
    survive.
    """

    events: tuple[Event, ...]

    effects: tuple[Effect, ...]


class _Run:
    """One step being decided: the events and effects so far, and the state they fold onto.

    This is the fold-cleanly contract made structural. ``add_event`` appends *and* applies, so
    every read of ``state`` after it sees the event, and an event that does not apply raises here
    rather than reaching the store.
    """

    def __init__(self, state: ChatState) -> None:
        self.state = state

        self.events: list[Event] = []

        self.effects: list[Effect] = []

        self.delivery_is_paused = False

    def add_event(self, event: Event) -> None:
        """Record one event and fold it onto the running state.

        Args:
            event: The event decided, which must apply to the state as it now stands.

        Raises:
            StateError: If the event contradicts what the log already says.
            IllegalTransition: If no rule allows the event in its request's current state.
        """
        self.events.append(event)

        self.state = self.state.apply(event)

    def add_effect(self, effect: Effect) -> None:
        """Record one effect for the actor to run after the append.

        Args:
            effect: The effect decided.
        """
        self.effects.append(effect)

    def caused_by(self) -> EventId | None:
        """Return the event the next one in this step follows, or None at the start of a step.

        The chain is within the step, because an input is not an event and has no id of its own:
        the first event a step decides is caused by something outside the log, and each one after
        it is caused by the decision that came before.

        Returns:
            The id of the last event decided in this step, or None when none has been.
        """
        decided_count = len(self.events)

        if decided_count == 0:
            nothing_yet: EventId | None = None

            return nothing_yet

        last_event = self.events[-1]

        return last_event.event_id


def _sorted_worker_ids(request: Request) -> tuple[WorkerId, ...]:
    """Return a request's live worker ids in one fixed order.

    ``active_workers`` is a frozenset, so iterating it walks the ids in hash order, which differs
    between processes. Sorting makes ``CancelWorkers`` and ``SteerWorker`` the same value on every
    run, which is what ``decide``'s determinism means.

    Args:
        request: The request whose workers an effect is about to name.

    Returns:
        The live worker ids, ascending.
    """
    collected: list[WorkerId] = []

    for one_worker_id in request.active_workers:
        collected.append(one_worker_id)

    collected.sort()

    worker_ids = tuple(collected)

    return worker_ids


def _burst_messages(
    state: ChatState, message_ids: tuple[MessageId, ...]
) -> tuple[ChatMessage, ...]:
    """Return the messages of a burst that this chat has actually received, in the given order.

    An id the chat does not hold is dropped rather than guessed at: a request may only come from a
    received message, so a burst that named one would produce a request no fold would accept. In a
    running system the actor appends ``MessageReceived`` before it ever schedules the window, so
    this drops nothing; it is what keeps the function total when something has gone wrong.

    A repeat is dropped too, because ``BurstCollected`` refuses a burst that names one message
    twice.

    Args:
        state: The chat state to read.
        message_ids: The ids the window or the classifier named, in arrival order.

    Returns:
        The messages behind those ids, in the same order, without unknowns or repeats.
    """
    collected: list[ChatMessage] = []

    seen_ids: list[MessageId] = []

    for one_message_id in message_ids:
        message_is_known = one_message_id in state.messages

        if not message_is_known:
            continue

        message_is_a_repeat = one_message_id in seen_ids

        if message_is_a_repeat:
            continue

        seen_ids.append(one_message_id)

        collected.append(state.messages[one_message_id])

    burst = tuple(collected)

    return burst


def _message_ids_of(burst: tuple[ChatMessage, ...]) -> tuple[MessageId, ...]:
    """Return just the ids of a burst's messages, in the burst's own order.

    Args:
        burst: The messages the window collected.

    Returns:
        Their ids, in the same order.
    """
    collected: list[MessageId] = []

    for one_message in burst:
        collected.append(one_message.message_id)

    message_ids = tuple(collected)

    return message_ids


def _requeue_slot(
    run: _Run, request_id: RequestId, state_before: RequestState, delay_s: float
) -> None:
    """Ask for a slot when the event just folded is what put this request back in the queue.

    The question is asked of the move rather than of the destination, and the difference matters:
    a request that was already QUEUED has a slot outstanding, so a second one would run two
    workers where the scheduler granted one. Only a request that *arrived* in QUEUED is owed one.

    Args:
        run: The step being decided, whose state already carries the event.
        request_id: The request that may have been requeued.
        state_before: The state that request was in before the event was folded.
        delay_s: How long the scheduler should wait before granting, which a retry sets.
    """
    request_after = run.state.requests[request_id]

    was_already_queued = state_before == RequestState.QUEUED

    if was_already_queued:
        return

    is_queued_now = request_after.state == RequestState.QUEUED

    if not is_queued_now:
        return

    slot = RequestSlot(
        request_id=request_id,
        cost_class=request_after.spec.cost_class,
        delay_s=delay_s,
    )

    run.add_effect(slot)


def _usable_dependencies(
    state: ChatState, named: frozenset[RequestId], origin_seq: int
) -> frozenset[RequestId]:
    """Return the dependencies a new request may actually be created waiting on.

    Three kinds are dropped. An id this chat never created and one that has already finished are
    both requests whose unblocking event can never legitimately arrive, which is the part brief's
    rule. A dependency at the same position as the new request or a later one is dropped for the
    same reason from the other direction: the fold refuses it, because two requests cannot each
    come before the other and a cycle would be a request waiting on itself.

    Args:
        state: The chat state to read.
        named: The dependencies the decision asked for.
        origin_seq: The position the new request will take.

    Returns:
        The dependencies that are known, unfinished and earlier.
    """
    collected: list[RequestId] = []

    for one_request_id in named:
        dependency = state.requests.get(one_request_id)

        if dependency is None:
            continue

        dependency_has_finished = is_terminal(dependency.state)

        if dependency_has_finished:
            continue

        dependency_is_earlier = dependency.seq < origin_seq

        if not dependency_is_earlier:
            continue

        collected.append(one_request_id)

    usable = frozenset(collected)

    return usable


def _can_create_request(state: ChatState, decision: IntakeDecision, origin: ChatMessage) -> bool:
    """Report whether a request for this decision could be created from this origin message.

    Two things stop it. A decision with no question cannot become a ``RequestSpec``, whose question
    has a one-character floor; only an ``answer`` can arrive that way, since intake requires a
    question for ``new`` and ``amend``. And a position another request already holds would be two
    requests the outbox has no order between, which the fold refuses, so a burst whose first
    message has already produced a request produces no second one.

    Args:
        state: The chat state to read.
        decision: What intake concluded.
        origin: The message the request would come from.

    Returns:
        True when the request can be built and appended.
    """
    question_length = len(decision.standalone_question)

    question_is_missing = question_length < MIN_QUESTION_LENGTH

    if question_is_missing:
        nothing_to_ask = False

        return nothing_to_ask

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        if one_request.seq == origin.seq:
            position_is_taken = False

            return position_is_taken

    can_create = True

    return can_create


def _create_request(
    run: _Run,
    decision: IntakeDecision,
    origin: ChatMessage,
    request_id: RequestId,
    replaces: RequestId | None,
    now: datetime,
    ids: IdGen,
) -> None:
    """Create one request from a decision, waiting or queued by what it still depends on.

    Args:
        run: The step being decided.
        decision: What intake concluded, which supplies the question, tickers and cost class.
        origin: The burst's first message, which the answer will quote and whose position the
            request takes unless a later request already holds one.
        request_id: The id the request is created under, minted by the caller because the
            rejected-amendment path has to name it in an event that comes first.
        replaces: The request this one carries the amendment for, or None for an ordinary one.
        now: The time to stamp the event and freeze the market data at.
        ids: Where the event id comes from.
    """
    spec = RequestSpec(
        question=decision.standalone_question,
        tickers=decision.tickers,
        as_of=now,
        cost_class=decision.cost_class,
    )

    dependencies = _usable_dependencies(run.state, decision.depends_on, origin.seq)

    dependency_count = len(dependencies)

    created_state = RequestState.QUEUED

    if dependency_count > 0:
        created_state = RequestState.WAITING

    created_seq = _arrival_position_for(run.state, origin)

    request = Request(
        request_id=request_id,
        chat_id=run.state.chat_id,
        requester=origin.sender,
        origin_message_id=origin.message_id,
        seq=created_seq,
        revision=FIRST_REVISION,
        spec=spec,
        state=created_state,
        active_workers=frozenset(),
        depends_on=dependencies,
        replaces=replaces,
        posted_revision=None,
    )

    creation = RequestCreated(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request=request,
    )

    run.add_event(creation)

    request_is_queued = created_state == RequestState.QUEUED

    if request_is_queued:
        slot = RequestSlot(
            request_id=request_id,
            cost_class=spec.cost_class,
            delay_s=NO_DELAY,
        )

        run.add_effect(slot)


def _create_fresh_request(
    run: _Run,
    decision: IntakeDecision,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    ids: IdGen,
) -> None:
    """Create a request for a decision that asks a new question, if one can be created.

    Args:
        run: The step being decided.
        decision: What intake concluded.
        burst: The messages the decision was made about.
        now: The time to stamp the event at.
        ids: Where the event and request ids come from.
    """
    origin = burst[0]

    can_create = _can_create_request(run.state, decision, origin)

    if not can_create:
        return

    request_id = ids.new_request_id()

    _create_request(run, decision, origin, request_id, None, now, ids)


def _tickers_are_a_subset(new_spec: RequestSpec, old_spec: RequestSpec) -> bool:
    """Report whether the amended question asks about no symbol the running one did not.

    This is the whole safety argument for steering. A running worker has already fetched and
    reasoned about the symbols the old spec named, so an amendment that names a subset of them is
    one it holds the data for. An amendment that *adds* a symbol is one it holds nothing for, and
    a steered worker would answer the new question while silently ignoring the new symbol.

    An empty new set is a subset of every set, so a question that names no symbol at all can be
    steered: there is nothing the worker would have to have fetched.

    Args:
        new_spec: What the amendment asks for.
        old_spec: What the running worker was started on.

    Returns:
        True when every symbol the amendment names was already being worked on.
    """
    old_tickers: list[str] = []

    for one_ticker in old_spec.tickers:
        old_tickers.append(one_ticker)

    for one_ticker in new_spec.tickers:
        ticker_is_already_being_worked_on = one_ticker in old_tickers

        if not ticker_is_already_being_worked_on:
            return False

    every_ticker_was_already_named = True

    return every_ticker_was_already_named


def _mode_for_a_running_request(
    run: _Run, target: Request, new_spec: RequestSpec, now: datetime, threshold_s: float
) -> AmendMode:
    """Return whether an amendment to a running request is steered into it or starts it again.

    Three things must hold. The symbols must be a subset, because that is the only thing that makes
    the work done so far usable at all. The cost class must be unchanged, because a run's budget is
    bound from it before the first turn and a steer never re-reads it, so steering a quick run onto
    a deep question would leave it answering with the quick budget and failing terminally. And the
    run must be at least ``threshold_s`` old, because a run younger than that has cost almost
    nothing and a clean restart on the new question beats a conversation steered away from the old
    one.

    The age is measured from the latest ``WorkerStarted``, which a running request always has and
    which a steer deliberately does not reset: a second steer measures the same run.

    Args:
        run: The step being decided, whose state holds when this run started.
        target: The running request.
        new_spec: What the amendment asks for.
        now: The time the amendment is being decided at.
        threshold_s: How old the run must be for a steer to be worth it.

    Returns:
        ``steer`` when the work can be carried over, ``restart`` otherwise.
    """
    tickers_fit = _tickers_are_a_subset(new_spec, target.spec)

    if not tickers_fit:
        return AMEND_RESTART

    cost_class_is_unchanged = new_spec.cost_class == target.spec.cost_class

    if not cost_class_is_unchanged:
        return AMEND_RESTART

    started_at = run.state.started_at[target.request_id]

    run_age = now - started_at

    keep_window = timedelta(seconds=threshold_s)

    run_is_worth_keeping = run_age >= keep_window

    if not run_is_worth_keeping:
        return AMEND_RESTART

    return AMEND_STEER


def _amend_live_request(
    run: _Run,
    target: Request,
    decision: IntakeDecision,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Take an amendment to a request that has not been posted: in place, steered, or started again.

    A request that has not started yet only needs its spec replaced. A running one is steered when
    the work already done can be carried over and restarted when it cannot. One holding an answer
    is always restarted: the answer was written against the old question, and there is no run left
    to steer.

    Args:
        run: The step being decided.
        target: The request being amended, as it stands before the amendment.
        decision: What intake concluded, which carries the new question.
        burst: The messages the amendment arrived in.
        now: The time to stamp the event and freeze the market data at.
        config: The tunables, which carry how old a run must be to be worth steering.
        ids: Where the event id comes from.
    """
    new_spec = RequestSpec(
        question=decision.standalone_question,
        tickers=decision.tickers,
        as_of=now,
        cost_class=decision.cost_class,
    )

    mode = AMEND_IN_PLACE

    work_must_be_thrown_away = target.state in RESTARTING_STATES

    if work_must_be_thrown_away:
        mode = AMEND_RESTART

    request_is_running = target.state == RequestState.RUNNING

    if request_is_running:
        mode = _mode_for_a_running_request(run, target, new_spec, now, config.restart_threshold_s)

    state_before = target.state

    new_revision = next_revision(target.revision)

    amendment = RequestAmended(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request_id=target.request_id,
        new_revision=new_revision,
        new_spec=new_spec,
        amend_message_id=burst[-1].message_id,
        mode=mode,
    )

    run.add_event(amendment)

    worker_ids = _sorted_worker_ids(target)

    worker_count = len(worker_ids)

    if worker_count > 0:
        if mode == AMEND_STEER:
            run.add_effect(
                SteerWorker(
                    request_id=target.request_id,
                    worker_ids=worker_ids,
                    spec=new_spec,
                    revision=new_revision,
                )
            )
        else:
            run.add_effect(CancelWorkers(request_id=target.request_id, worker_ids=worker_ids))

    _requeue_slot(run, target.request_id, state_before, NO_DELAY)


def _reject_amendment(
    run: _Run,
    target: Request,
    decision: IntakeDecision,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    ids: IdGen,
) -> None:
    """Turn an amendment that arrived after the answer into a follow-up request.

    The posted request cannot change, so the edit becomes a new question that says what it
    replaces. **The link is ``replaces``, not ``depends_on``**: the part brief says the follow-up
    depends on the original, and the fold refuses that, because a dependency that has already
    finished is one whose unblocking event can never arrive and POSTED is finished. ``replaces`` is
    the field the domain model carries for exactly this chain, and it records the same fact without
    asking the request to wait for something that has already happened.

    Nothing is appended unless the follow-up can really be created, so the rejection never names a
    request that does not exist.

    Args:
        run: The step being decided.
        target: The posted request the amendment was aimed at.
        decision: What intake concluded, which carries the amended question.
        burst: The messages the amendment arrived in.
        now: The time to stamp both events at.
        ids: Where the event and request ids come from.
    """
    origin = burst[0]

    can_create = _can_create_request(run.state, decision, origin)

    if not can_create:
        return

    follow_up_id = ids.new_request_id()

    rejection = AmendRejected(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request_id=target.request_id,
        reason="already_posted",
        follow_up_request_id=follow_up_id,
    )

    run.add_event(rejection)

    _create_request(run, decision, origin, follow_up_id, target.request_id, now, ids)


def _apply_amendment(
    run: _Run,
    decision: IntakeDecision,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Carry out an amendment, by where the request it names has got to.

    A target this chat never created, one the decision named none for, and one that was cancelled
    or failed are all the same answer: there is nothing left to amend, so the burst asks a new
    question instead. That is the reading the part brief gives, and it loses nothing — the user's
    words are still answered, under a request of their own.

    Args:
        run: The step being decided.
        decision: What intake concluded.
        burst: The messages the amendment arrived in.
        now: The time to stamp the events at.
        config: The tunables, which carry how old a run must be to be worth steering.
        ids: Where the event and request ids come from.
    """
    target_id = decision.target_request_id

    target: Request | None = None

    if target_id is not None:
        target = run.state.requests.get(target_id)

    if target is None:
        _create_fresh_request(run, decision, burst, now, ids)

        return

    target_is_posted = target.state == RequestState.POSTED

    if target_is_posted:
        _reject_amendment(run, target, decision, burst, now, ids)

        return

    target_has_finished = is_terminal(target.state)

    if target_has_finished:
        _create_fresh_request(run, decision, burst, now, ids)

        return

    _amend_live_request(run, target, decision, burst, now, config, ids)


def _apply_cancellation(
    run: _Run,
    decision: IntakeDecision,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Cancel the request a decision named, if there is still one to cancel.

    The acknowledgement is intended here rather than planned, because ``plan`` is forbidden from
    planning anything for a cancelled request and a reaction saying "heard you" is not owed by the
    state: it belongs to the step that read the cancel. This is the same route a clarification's
    post takes, for the same reason.

    Args:
        run: The step being decided.
        decision: What intake concluded, which names the target.
        burst: The messages the cancellation arrived in, whose last one asked for it.
        now: The time to stamp the event at.
        config: The tunables, whose outbox half carries the emoji to react with.
        ids: Where the event id comes from.
    """
    target_id = decision.target_request_id

    if target_id is None:
        return

    _cancel_one_request(run, target_id, burst[-1], now, config, ids)


def _cancel_one_request(
    run: _Run,
    target_id: RequestId,
    cancel_message: ChatMessage,
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Cancel one live request and acknowledge it, whatever named it.

    Shared by the cancel a classifier read outright and the cancel an answer to "which one?"
    chose, because both owe the same event, the same acknowledgement and the same worker stop.

    Args:
        run: The step being decided.
        target_id: The request to cancel.
        cancel_message: The message that asked for it, which the ack quotes.
        now: The time to stamp the events at.
        config: The tunables, whose outbox half carries the emoji to react with.
        ids: Where the event ids come from.
    """
    target = run.state.requests.get(target_id)

    if target is None:
        return

    target_has_finished = is_terminal(target.state)

    if target_has_finished:
        return

    worker_ids = _sorted_worker_ids(target)

    cancellation = RequestCancelled(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request_id=target_id,
        cancel_message_id=cancel_message.message_id,
    )

    run.add_event(cancellation)

    acknowledgement = CancelAckPlan(
        request_id=target_id,
        revision=target.revision,
        origin_message_id=cancel_message.message_id,
    )

    intended = intend((acknowledgement,), run.state, ids, now, run.caused_by(), config.outbox)

    for one_event in intended:
        run.add_event(one_event)

    worker_count = len(worker_ids)

    if worker_count > 0:
        run.add_effect(CancelWorkers(request_id=target_id, worker_ids=worker_ids))


def _ignore_chatter(run: _Run, burst: tuple[ChatMessage, ...], now: datetime, ids: IdGen) -> None:
    """Record that the bot is deliberately staying quiet about every message in this burst.

    Args:
        run: The step being decided.
        burst: The messages intake read as conversation rather than a question.
        now: The time to stamp the events at.
        ids: Where the event ids come from.
    """
    for one_message in burst:
        ignored = ChatterIgnored(
            event_id=ids.new_event_id(),
            chat_id=run.state.chat_id,
            at=now,
            causation_id=run.caused_by(),
            message_id=one_message.message_id,
        )

        run.add_event(ignored)


def _intend_clarification_post(
    run: _Run,
    source_event_id: EventId,
    reply_to: MessageId,
    text: str,
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Write down the post that announces one clarification event, before anything is sent.

    This goes through ``ClarifyPlan`` and ``intend`` rather than building a ``PostIntended`` here,
    so the key and the payload are assembled in the one place that knows how a post is shaped.
    It does not go through ``plan``, because neither of the two posts is owed by the state: the
    question's is decided in the step that asks it and the notice's would have to be read out of
    the open question the expiry just deleted.

    Args:
        run: The step being decided.
        source_event_id: The clarification event this post announces, which keys it.
        reply_to: The message the post quotes.
        text: What the post says.
        now: The time to stamp the event at.
        config: The tunables, whose outbox half ``intend`` reads.
        ids: Where the event id comes from.
    """
    one_plan = ClarifyPlan(source_event_id=source_event_id, reply_to=reply_to, text=text)

    intended = intend((one_plan,), run.state, ids, now, run.caused_by(), config.outbox)

    for one_event in intended:
        run.add_event(one_event)


def _ask_for_clarification(
    run: _Run,
    clarify: Clarify,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
    model_call_id: ModelCallId | None,
) -> None:
    """Put intake's question back to the sender, unless they already owe us an answer.

    **One open question per user, and the first one stands.** A sender with a question outstanding
    is refused rather than re-asked: the fold raises on a second one, and replacing the first
    would leave their next message answering a question they were never shown. Two bursts from one
    sender can be in the model at once, which is the only way this arm is reached.

    Args:
        run: The step being decided.
        clarify: What intake wants to ask.
        burst: The messages it could not read, whose last sender is asked.
        now: The time to stamp the events at.
        config: The tunables, which carry how long the question waits.
        ids: Where the event ids come from.
        model_call_id: The call whose answer asked this, or None when a rule asked it.
    """
    sender = burst[-1].sender

    sender_already_owes_an_answer = sender in run.state.open_questions

    if sender_already_owes_an_answer:
        return

    quoted_message_id = burst[-1].message_id

    window = timedelta(seconds=config.clarify_timeout_s)

    expires_at = now + window

    question_is_about_a_cancel = clarify.about == "cancel"

    candidates: tuple[RequestId, ...] = ()

    if question_is_about_a_cancel:
        candidates = live_request_ids_for(run.state, sender)

    asked = ClarificationAsked(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        user_id=sender,
        request_id=None,
        message_ids=_message_ids_of(burst),
        question=clarify.question_text,
        about=clarify.about,
        candidates=candidates,
        model_call_id=model_call_id,
        expires_at=expires_at,
    )

    run.add_event(asked)

    _intend_clarification_post(
        run, asked.event_id, quoted_message_id, clarify.question_text, now, config, ids
    )


def _clarified_message_ids(
    asked_about: tuple[MessageId, ...], burst: tuple[ChatMessage, ...]
) -> tuple[MessageId, ...]:
    """Return the burst intake is asked to read again: the original messages, then the answer.

    The original messages come first so the request this produces takes the position of the
    question rather than of the answer, which is what keeps the ack and the reply on the message
    the member actually asked. A repeat is dropped, because ``BurstCollected`` refuses one.

    This is only for a question the sender could not be read as asking. A clarification about
    which request to cancel is answered without folding the originals in, because a stop phrase
    carries no question and a request anchored to one would be acked out of arrival order.

    Args:
        asked_about: The messages the clarifying question was about.
        burst: The messages that answered it.

    Returns:
        Their ids, originals first, each named once.
    """
    collected: list[MessageId] = []

    for one_message_id in asked_about:
        collected.append(one_message_id)

    for one_message in burst:
        message_is_a_repeat = one_message.message_id in collected

        if message_is_a_repeat:
            continue

        collected.append(one_message.message_id)

    message_ids = tuple(collected)

    return message_ids


def _question_is_about_the_senders_own_request(
    run: _Run, open_question: OpenQuestion, sender: UserId
) -> bool:
    """Say whether the request an open question names belongs to the member answering it.

    A question that names no request is about the burst alone, and answering it is always the
    sender's business. A question that names one must name the sender's own, or answering it would
    let one member steer another member's request through a clarification.

    Args:
        run: The step being decided.
        open_question: The question the sender owes an answer to.
        sender: Who is answering.

    Returns:
        True when the answer may be applied to that question.
    """
    named_request_id = open_question.request_id

    if named_request_id is None:
        return True

    named_request = run.state.requests.get(named_request_id)

    if named_request is None:
        return False

    return named_request.requester == sender


def _apply_answer(
    run: _Run,
    decision: IntakeDecision,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Close the sender's open question and send the whole exchange back through intake.

    Rule 3 is what reads a burst as an answer, and it fires only when the sender really owes one,
    so the open question is normally there. It is looked up again rather than trusted, because the
    model may also call a burst an ``answer``: from someone who owes nothing, that is a new
    question and is created as one.

    The question is looked up by sender, so it is always the sender's own. What is checked here is
    the request it names: a question about somebody else's request must not let this sender amend
    it, so that answer becomes a new question too.

    Args:
        run: The step being decided.
        decision: What intake concluded, which the new-question path reads.
        burst: The messages that answered, whose last sender owns the answer.
        now: The time to stamp the event at.
        config: The tunables, whose outbox half shapes the cancel acks and the spoken reply.
        ids: Where the event and request ids come from.
    """
    sender = burst[-1].sender

    open_question = run.state.open_questions.get(sender)

    if open_question is None:
        _create_fresh_request(run, decision, burst, now, ids)

        return

    if not _question_is_about_the_senders_own_request(run, open_question, sender):
        _create_fresh_request(run, decision, burst, now, ids)

        return

    question_was_about_a_cancel = open_question.about == "cancel"

    settled_by_a_rule = None

    if question_was_about_a_cancel:
        settled_by_a_rule = _cancel_choice_from_the_rules(run.state, burst[-1], open_question)

    chosen_targets: tuple[RequestId, ...] = ()

    chosen_by: CancelChoicePath | None = None

    if settled_by_a_rule is not None:
        chosen_targets = settled_by_a_rule.targets

        chosen_by = "rule"

    answered = ClarificationAnswered(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        user_id=sender,
        answer_message_id=burst[-1].message_id,
        cancel_targets=chosen_targets,
        chosen_by=chosen_by,
        model_call_id=None,
    )

    run.add_event(answered)

    if settled_by_a_rule is not None:
        _carry_out_the_cancel_choice(
            run, settled_by_a_rule, open_question, answered.event_id, burst, now, config, ids
        )

        return

    if question_was_about_a_cancel:
        message_ids = _message_ids_of(burst)
    else:
        message_ids = _clarified_message_ids(open_question.message_ids, burst)

    run.add_effect(
        RunIntakeModel(
            message_ids=message_ids,
            target_hint=open_question.request_id,
            cancel_candidate_ids=open_question.candidates,
        )
    )


def _cancel_choice_from_the_rules(
    state: ChatState, answer: ChatMessage, open_question: OpenQuestion
) -> CancelChoice | None:
    """Return the choice the rules can settle without asking a model, or None when they cannot.

    A reply is tried before the words because it is the one signal that cannot be misread, and the
    words are only read as a whole message, so a sentence that merely mentions both questions is
    left for the classifier rather than cancelling work nobody asked it to.

    Args:
        state: The chat as it stands.
        answer: The message answering the clarification.
        open_question: The question they are answering, which carries the candidates.

    Returns:
        The settled choice, or None when the answer needs a judgement.
    """
    pointed_at = choice_from_a_reply(state, answer, open_question.candidates)

    if pointed_at is not None:
        return pointed_at

    said_outright = choice_from_the_words(answer.text, open_question.candidates)

    return said_outright


def _carry_out_the_cancel_choice(
    run: _Run,
    choice: CancelChoice,
    open_question: OpenQuestion,
    answer_event_id: EventId,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Cancel what the answer chose, or say plainly that nothing was cancelled.

    A deliberate "keep them" is answered out loud rather than silently, because silence after a
    question reads as the question having been forgotten.

    Args:
        run: The step being decided.
        choice: What the answer resolved to.
        open_question: The question it answered, which carries the candidates.
        answer_event_id: The event the spoken reply is keyed by.
        burst: The messages the answer arrived in.
        now: The time to stamp the events at.
        config: The tunables, whose outbox half carries the emoji and the post shape.
        ids: Where the event ids come from.
    """
    if choice.keeps_everything:
        candidate_count = len(open_question.candidates)

        spoken = KEEPING_THEM_TEXT

        if candidate_count == TWO_CANDIDATES:
            spoken = KEEPING_BOTH_TEXT

        _intend_clarification_post(
            run, answer_event_id, burst[-1].message_id, spoken, now, config, ids
        )

        return

    for one_request_id in choice.targets:
        _cancel_one_request(run, one_request_id, burst[-1], now, config, ids)


def _arrival_position_for(state: ChatState, origin: ChatMessage) -> Seq:
    """Return the position a request created from one message takes in the chat's arrival order.

    Its own message's position, unless a request already created sits at a **later** one.
    That happens whenever a decision lagged, which answering a clarification guarantees because it
    costs a second intake pass, and which two model calls returning out of order can do on their
    own. Such a request takes the next free position instead, so its ack is released after the
    acks already out rather than claiming a place among them it can no longer have.

    Args:
        state: The chat as it stands before the request is created.
        origin: The message the request comes from.

    Returns:
        The position to stamp the request with.
    """
    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        arrived_before_this_one = origin.seq < one_request.seq

        if arrived_before_this_one:
            reserved = state.next_seq

            return reserved

    own_position = origin.seq

    return own_position


def _apply_decision(
    run: _Run,
    decision: IntakeDecision,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Carry out whatever intake concluded about one burst.

    ``answer`` has its own route: it closes the sender's open question and asks intake to read the
    question and the answer together. From a sender who owes no answer it is a new question, which
    is the one kind that can arrive without any question text, and such a decision creates nothing.

    Args:
        run: The step being decided.
        decision: What intake concluded.
        burst: The messages it concluded that about.
        now: The time to stamp the events at.
        config: The tunables, which carry how old a run must be to be worth steering.
        ids: Where the event and request ids come from.
    """
    kind = decision.kind

    if kind == "chatter":
        _ignore_chatter(run, burst, now, ids)

        return

    if kind == "cancel":
        _apply_cancellation(run, decision, burst, now, config, ids)

        return

    if kind == "amend":
        _apply_amendment(run, decision, burst, now, config, ids)

        return

    if kind == "answer":
        _apply_answer(run, decision, burst, now, config, ids)

        return

    _create_fresh_request(run, decision, burst, now, ids)


def _on_incoming(run: _Run, actor_input: Incoming, now: datetime, ids: IdGen) -> None:
    """Stamp a delivered message with its place in this chat and open its sender's window.

    The position comes from the state rather than from the gateway, which is the whole reason
    ``InboundMessage`` and ``ChatMessage`` differ: only the actor that owns the chat knows what
    arrival order means in it.

    A message this chat already holds is dropped. The gateway may deliver one twice, and the fold
    refuses the second as the duplicate it is, so the duplicate is answered here instead of
    becoming an append that cannot be made.

    **The duplicate is still acked.** Delivery is at least once, so a redelivered message the log
    already holds is the ordinary case after a crash; a drop that skipped the ack would leave the
    gateway handing that message back on every restart for ever.

    Args:
        run: The step being decided.
        actor_input: The delivered message.
        now: The time to stamp the event at.
        ids: Where the event id comes from.
    """
    inbound = actor_input.message

    message_is_known = inbound.message_id in run.state.messages

    if message_is_known:
        run.add_effect(AckMessage(message_id=inbound.message_id))

        return

    stamped = ChatMessage(
        message_id=inbound.message_id,
        chat_id=inbound.chat_id,
        sender=inbound.sender,
        text=inbound.text,
        reply_to=inbound.reply_to,
        received_at=inbound.received_at,
        seq=run.state.next_seq,
    )

    received = MessageReceived(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        message=stamped,
    )

    run.add_event(received)

    run.add_effect(AckMessage(message_id=inbound.message_id))

    run.add_effect(Debounce(message=stamped))


def _on_recover(run: _Run, now: datetime, ids: IdGen) -> None:
    """Pick up a log a dead process left behind, in the one order the steps are allowed in.

    Folding the log is the actor's job and is already done by the time this runs, so what is left
    is everything the log still owes:

    1. ``RequestRequeued`` for every RUNNING request. The process that owned its worker is gone, so
       nothing will ever report on it, and this is the fold's only legal way out of RUNNING.
    2. ``RequestSlot`` for every QUEUED request, which now includes the ones just requeued, because
       ``run.state`` folds as each event is added. That ordering is why the requeue comes first:
       slotting before requeuing would miss exactly the requests recovery exists for.
    3. ``Debounce`` for every message received but not settled.

    Step 3 covers two of the brief's steps at once, and the reason is worth stating. A burst
    collected without a decision cannot be found in the state: ``BurstCollected`` folds to **no
    changes**, so the fold keeps no record that a window ever closed. What it does keep is
    ``settled_messages``, and a message in a burst that was never decided is not in it. So handing
    every unsettled message back to the debouncer re-closes that window and re-collects that burst,
    which reaches the same place without a table the fold would otherwise have to carry.

    Re-collecting is safe because ``BurstCollected`` changes nothing: a second one for the same
    messages is absorbed, and the decision that follows settles them.

    Posts and the timer are not here. ``_run_the_tail`` re-writes every pending post, re-delivers
    what waits and re-arms the wakeup after **every** input, so recovery gets them by being an
    input at all rather than by asking.

    Args:
        run: The step being decided, over the state the log folded to.
        now: The time to stamp the events at.
        ids: Where every event id comes from.
    """
    running_ids: list[RequestId] = []

    for one_request_id in run.state.request_order:
        if run.state.requests[one_request_id].state == RequestState.RUNNING:
            running_ids.append(one_request_id)

    for one_running_id in running_ids:
        requeued = RequestRequeued(
            event_id=ids.new_event_id(),
            chat_id=run.state.chat_id,
            at=now,
            causation_id=run.caused_by(),
            request_id=one_running_id,
            reason="crash_recovery",
        )

        run.add_event(requeued)

    for one_request_id in run.state.request_order:
        one_request = run.state.requests[one_request_id]

        if one_request.state != RequestState.QUEUED:
            continue

        run.add_effect(
            RequestSlot(request_id=one_request_id, cost_class=one_request.spec.cost_class)
        )

    for one_message_id in sorted(run.state.messages):
        one_message = run.state.messages[one_message_id]

        message_has_settled = one_message_id in run.state.settled_messages

        if message_has_settled:
            continue

        run.add_effect(Debounce(message=one_message))


def _on_burst_closed(
    run: _Run, actor_input: BurstClosed, now: datetime, config: ActorConfig, ids: IdGen
) -> None:
    """Collect a closed window into a burst, then settle it, ask about it or send it to the model.

    Args:
        run: The step being decided.
        actor_input: The closed window, naming its sender and its messages.
        now: The time to stamp the events at.
        config: The tunables, whose intake half the rules read.
        ids: Where the event and request ids come from.
    """
    burst = _burst_messages(run.state, actor_input.message_ids)

    message_count = len(burst)

    if message_count == 0:
        return

    message_ids = _message_ids_of(burst)

    collected = BurstCollected(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        user_id=actor_input.user_id,
        message_ids=message_ids,
    )

    run.add_event(collected)

    outcome = apply_rules(run.state, burst, config.intake)

    if isinstance(outcome, NeedsModel):
        run.add_effect(RunIntakeModel(message_ids=message_ids, target_hint=outcome.target_hint))

        return

    if isinstance(outcome, RuleClarify):
        asked_by_rule = Clarify(question_text=outcome.question_text, about="cancel")

        _ask_for_clarification(run, asked_by_rule, burst, now, config, ids, None)

        return

    decided = IntakeDecided(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        message_ids=message_ids,
        decision=outcome.decision,
        source="rule",
        model_call_id=None,
    )

    run.add_event(decided)

    _apply_decision(run, outcome.decision, burst, now, config, ids)


def _on_intake_resolved(
    run: _Run, actor_input: IntakeResolved, now: datetime, config: ActorConfig, ids: IdGen
) -> None:
    """Record the classifier's decision about a burst and carry it out.

    **The source follows the call id rather than the input's name.** ``IntakeDecided`` requires the
    two to agree in both directions, so a resolution that carries no call id cannot be recorded as
    the model's: intake reached it without asking, which is what ``rule`` means. The part brief
    writes this branch as "source model" and leaves ``model_call_id`` nullable, and those two
    cannot both hold.

    A burst the runner fell back on is recorded as ``fallback`` rather than ``model``, because a
    fallback is shaped exactly like a low-confidence ``new`` and the log is the only place the
    difference can be read. The flag is read from the input rather than derived from the call id:
    one fallback path spends its retries without ever getting a reply, so it carries no call id
    and would otherwise be indistinguishable from a rule decision.

    A ``Clarify`` records no ``IntakeDecided``: there is no decision to record, so
    ``ClarificationAsked`` is what the log carries and what settles the burst.

    Args:
        run: The step being decided.
        actor_input: What intake concluded, the burst it is about and the call that produced it.
        now: The time to stamp the events at.
        config: The tunables, which carry how old a run must be to be worth steering.
        ids: Where the event and request ids come from.
    """
    burst = _burst_messages(run.state, actor_input.message_ids)

    message_count = len(burst)

    if message_count == 0:
        return

    outcome = actor_input.decision

    if isinstance(outcome, Clarify):
        _ask_for_clarification(run, outcome, burst, now, config, ids, actor_input.model_call_id)

        return

    model_call_id = actor_input.model_call_id

    source: IntakeSource = "rule"

    a_model_was_asked = model_call_id is not None

    if a_model_was_asked:
        source = "model"

    if actor_input.fell_back:
        source = "fallback"

    decided = IntakeDecided(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        message_ids=_message_ids_of(burst),
        decision=outcome,
        source=source,
        model_call_id=model_call_id,
    )

    run.add_event(decided)

    _apply_decision(run, outcome, burst, now, config, ids)

    _cancel_the_targets_beyond_the_first(run, actor_input, burst, now, config, ids)


def _cancel_the_targets_beyond_the_first(
    run: _Run,
    actor_input: IntakeResolved,
    burst: tuple[ChatMessage, ...],
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
) -> None:
    """Cancel every request the answer named after the one the decision itself carries.

    A decision holds one target, and an answer to "which of your questions do you want me to
    cancel?" may name several. Carrying out only the first would leave a request running that the
    member asked in plain words to stop, which is worse than cancelling none of them.

    Args:
        run: The step being decided.
        actor_input: What intake resolved, which carries every named target.
        burst: The messages the answer arrived in.
        now: The time to stamp the events at.
        config: The tunables, whose outbox half carries the emoji to react with.
        ids: Where the event ids come from.
    """
    named = actor_input.cancel_targets

    named_count = len(named)

    if named_count < TWO_CANDIDATES:
        return

    for one_index in range(1, named_count):
        one_request_id = named[one_index]

        _cancel_one_request(run, one_request_id, burst[-1], now, config, ids)


def _ask_for_a_fast_take(
    run: _Run,
    request_id: RequestId,
    target: Request,
    attempt: int,
    request_is_running: bool,
) -> None:
    """Ask for a cheap first pass, but only on a deep request's very first start.

    Three conditions, and each rules out a case where a take would be waste rather than help:

    - **deep only.** A quick request is answered in seconds, so a take of it would arrive about
      when the answer does and say less.
    - **not a hedge.** A hedge is a second worker on a run already going, so its request already
      had its take when the first worker started. This is checked before the attempt count because
      it is a fact about *this* start, while the attempt is derived from the request's history: a
      hedge of a first attempt would otherwise fall through to a condition that happens to catch
      it for the wrong reason.
    - **the first attempt only.** A retry means the member has already waited through one run; a
      second quick take at that point repeats what they were told rather than adding to it.

    Args:
        run: The step being decided.
        request_id: The request starting work.
        target: That request, for its spec and revision.
        attempt: Which attempt is starting, counted from one.
        request_is_running: Whether this start is a hedge alongside a live worker.
    """
    is_deep = target.spec.cost_class == DEEP_COST_CLASS

    if not is_deep:
        return

    if request_is_running:
        return

    is_first_attempt = attempt == FIRST_ATTEMPT

    if not is_first_attempt:
        return

    run.add_effect(StartFastTake(request_id=request_id, revision=target.revision, spec=target.spec))


def _on_fast_take_delivered(
    run: _Run, actor_input: FastTakeDelivered, now: datetime, ids: IdGen
) -> None:
    """Record a cheap first pass, or drop it when the request has moved past wanting one.

    The request can be gone or finished by the time this arrives, and a take has no state of its
    own to clean up, so there is nothing to do but not write it down. Writing it anyway would put
    an event in the log naming a request that no longer exists, which the fold refuses.

    The revision is **not** checked here. A take of an older revision is recorded and the policy
    decides it is too stale to post, which keeps the judgement in one place rather than two.

    Args:
        run: The step being decided.
        actor_input: The take that came back.
        now: The time to stamp the event at.
        ids: Where the event id comes from.
    """
    target = run.state.requests.get(actor_input.request_id)

    if target is None:
        return

    if is_terminal(target.state):
        return

    ready = FastTakeReady(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request_id=actor_input.request_id,
        revision=actor_input.revision,
        text=actor_input.text,
    )

    run.add_event(ready)


def _on_slot_granted(run: _Run, actor_input: SlotGranted, now: datetime, ids: IdGen) -> None:
    """Spend a granted slot, or let the actor release it because there is nothing to run.

    The revision and the attempt both come from the state rather than from the grant. A worker may
    only start the revision that is current, and the attempt has to be the one after the count this
    chat has recorded, so a grant that was minted before an amendment landed still starts correctly.

    A grant for a request that is merely queued starts an ordinary worker even when the scheduler
    asked for a hedge: there is no run for a hedge to race, and wasting the slot would leave a
    queued request waiting for a grant nobody will send again.

    Args:
        run: The step being decided.
        actor_input: The grant, naming the request and the worker id to spend it under.
        now: The time to stamp the event at.
        ids: Where the event id comes from.
    """
    target = run.state.requests.get(actor_input.request_id)

    if target is None:
        return

    request_can_start = target.state in STARTABLE_STATES

    if not request_can_start:
        return

    request_is_running = target.state == RequestState.RUNNING

    if request_is_running:
        if not actor_input.hedge:
            return

        worker_is_already_live = actor_input.worker_id in target.active_workers

        if worker_is_already_live:
            return

    attempts_so_far = run.state.attempts.get(actor_input.request_id, NO_ATTEMPTS)

    attempt = attempts_so_far + 1

    started = WorkerStarted(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request_id=actor_input.request_id,
        revision=target.revision,
        attempt=attempt,
        worker_id=actor_input.worker_id,
        hedge=request_is_running,
    )

    run.add_event(started)

    run.add_effect(
        StartWorker(
            request_id=actor_input.request_id,
            worker_id=actor_input.worker_id,
            revision=target.revision,
            attempt=attempt,
            spec=target.spec,
        )
    )

    _ask_for_a_fast_take(run, actor_input.request_id, target, attempt, request_is_running)


def _hedge_siblings_of(target: Request, winner_id: WorkerId) -> tuple[WorkerId, ...]:
    """Return the request's other live workers, sorted, which is the losers of a hedged race.

    Taken from the state **before** the result is folded, because accepting a result clears the
    whole worker set: afterwards there is nothing left to name. ``_accept_result``'s own docstring
    says "the actor cancels whatever hedge sibling is still running", and until now nothing did,
    so the loser ran to the end and threw its answer away.

    Sorted for the reason ``CancelWorkers`` always sorts: a request's live workers live in a
    frozenset, and an effect whose order came from set iteration would make two identical runs
    produce different logs.

    Args:
        target: The request as it stood before this result.
        winner_id: The worker whose answer is being accepted, which is not cancelled.

    Returns:
        The other live workers, oldest id first, and empty when there was no hedge.
    """
    others: list[WorkerId] = []

    for one_worker_id in target.active_workers:
        if one_worker_id != winner_id:
            others.append(one_worker_id)

    return tuple(sorted(others))


def _on_worker_reported(run: _Run, actor_input: WorkerReported, now: datetime, ids: IdGen) -> None:
    """Record a worker's tool calls and its answer, and fence the answer before anything posts.

    The fence is read before the result is folded, because that is what ``classify_result`` is
    documented to take: the chat as it stood when the worker reported. The result is appended
    either way — the log says what the worker produced even when the chat has moved on — and a
    discard is recorded beside it with the reason the fence gave.

    Args:
        run: The step being decided.
        actor_input: The report, carrying the answer, the revision the worker saw and its tools.
        now: The time to stamp the events at.
        ids: Where the event ids come from.

    Raises:
        ValueError: If the report names a revision this chat has not reached, which is a caller
            and log disagreement rather than a race, as ``classify_result`` documents.
    """
    target = run.state.requests.get(actor_input.request_id)

    if target is None:
        return

    for one_call in actor_input.tool_calls:
        called = ToolCalled(
            event_id=ids.new_event_id(),
            chat_id=run.state.chat_id,
            at=now,
            causation_id=run.caused_by(),
            request_id=actor_input.request_id,
            worker_id=actor_input.worker_id,
            tool=one_call.tool,
            args_hash=one_call.args_hash,
            cache_hit=one_call.cache_hit,
            as_of_bucket=one_call.as_of_bucket,
        )

        run.add_event(called)

    result = ResultReady(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request_id=actor_input.request_id,
        revision=actor_input.revision,
        worker_id=actor_input.worker_id,
        attempt=actor_input.attempt,
        answer=actor_input.answer,
        model_call_id=actor_input.model_call_id,
    )

    classification = classify_result(run.state, result)

    state_before = target.state

    siblings = _hedge_siblings_of(target, actor_input.worker_id)

    run.add_event(result)

    if isinstance(classification, Accept) and len(siblings) > 0:
        run.add_effect(CancelWorkers(request_id=actor_input.request_id, worker_ids=siblings))

    if isinstance(classification, Discard):
        discarded = ResultDiscarded(
            event_id=ids.new_event_id(),
            chat_id=run.state.chat_id,
            at=now,
            causation_id=run.caused_by(),
            request_id=actor_input.request_id,
            revision=actor_input.revision,
            reason=classification.reason,
            worker_id=classification.worker_id,
        )

        run.add_event(discarded)

    _requeue_slot(run, actor_input.request_id, state_before, NO_DELAY)


def _on_worker_steered(
    run: _Run, actor_input: WorkerSteeredInput, now: datetime, ids: IdGen
) -> None:
    """Record that a running worker has taken an amendment on, or drop a stale acknowledgement.

    The acknowledgement travels from the worker's tool boundary to this queue, and the chat can
    move while it is in flight: the request may have been cancelled, amended again or answered by
    a sibling worker by the time it arrives. Every one of those makes the acknowledgement out of
    date rather than wrong, so it is dropped, which is also what keeps the event the state machine
    would refuse from ever being appended.

    Args:
        run: The step being decided.
        actor_input: The acknowledgement, naming the worker and the revision it is now answering.
        now: The time to stamp the event at.
        ids: Where the event id comes from.
    """
    target = run.state.requests.get(actor_input.request_id)

    if target is None:
        return

    worker_is_still_live = actor_input.worker_id in target.active_workers

    if not worker_is_still_live:
        return

    steer_is_current = actor_input.revision == target.revision

    if not steer_is_current:
        return

    steered = WorkerSteered(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request_id=actor_input.request_id,
        revision=actor_input.revision,
        worker_id=actor_input.worker_id,
    )

    run.add_event(steered)


def _on_worker_errored(
    run: _Run, actor_input: WorkerErrored, now: datetime, config: ActorConfig, ids: IdGen
) -> None:
    """Record a worker giving up, and say in the event whether another attempt follows.

    ``will_retry`` is two questions, and both have to be yes. The budget is the chat's own ledger
    rather than the number the worker reports, because that ledger is what the next
    ``WorkerStarted`` is checked against; and the reason has to be one a second attempt could
    survive, since spending an attempt on a malformed request only delays the apology.

    **A failure at an older revision overrides both.** Steering keeps the running worker, so that
    worker may give up on a question the chat has already moved off, and ending the request there
    would apologise for a revision nobody ever attempted. The answer path fences such a report as
    stale; this is the same fence for the failure path.

    The slot is asked for only when the fold really did put the request back in the queue. A
    failure from one of two hedged workers leaves the other running, so there is nothing to
    schedule even though a retry is still allowed.

    **The wait is the platform's own when it named one, and the backoff table's otherwise.** A
    platform that asked for a negative wait is floored at none rather than refused, because a
    delay the scheduler cannot sleep would stop the whole chat over one bad header.

    Args:
        run: The step being decided.
        actor_input: The failure, naming the reason and any wait the platform asked for.
        now: The time to stamp the event at.
        config: The tunables, which carry the retry budget.
        ids: Where the event id comes from.
    """
    target = run.state.requests.get(actor_input.request_id)

    if target is None:
        return

    request_is_finished = is_terminal(target.state)

    if request_is_finished:
        return

    attempts_so_far = run.state.attempts.get(actor_input.request_id, NO_ATTEMPTS)

    budget_remains = attempts_so_far < config.max_attempts

    reason_is_retryable = actor_input.reason in RETRYABLE_FAILURE_REASONS

    will_retry = budget_remains and reason_is_retryable

    failure_is_stale = actor_input.revision < target.revision

    if failure_is_stale:
        will_retry = True

    state_before = target.state

    failure = WorkerFailed(
        event_id=ids.new_event_id(),
        chat_id=run.state.chat_id,
        at=now,
        causation_id=run.caused_by(),
        request_id=actor_input.request_id,
        revision=actor_input.revision,
        attempt=actor_input.attempt,
        worker_id=actor_input.worker_id,
        reason=actor_input.reason,
        will_retry=will_retry,
    )

    run.add_event(failure)

    if not will_retry:
        return

    delay_s = actor_input.retry_after

    if delay_s is None:
        delay_s = backoff_delay_s(actor_input.attempt)

    if delay_s < NO_DELAY:
        delay_s = NO_DELAY

    _requeue_slot(run, actor_input.request_id, state_before, delay_s)


def _on_delivery_finished(
    run: _Run, actor_input: DeliveryFinished, now: datetime, ids: IdGen
) -> None:
    """Close out a delivery: confirm what went, give up on what was refused, retry what may go.

    The confirmations are already events, built by delivery against the intents they close, so they
    are appended as they came rather than rebuilt. A permanent refusal takes its key out of the
    queue so the posts behind it can move; a transient one sets a timer, because the posts are
    still worth sending and nothing else will come back to say so.

    **A transient refusal pauses this step's delivery, and its wait is never zero.** Both are the
    same bug seen twice. The refused posts are still pending, so the tail would otherwise ask for a
    delivery in this very step and retry at once, which is the opposite of the wait the platform
    asked for and a tight loop against a service that is already refusing us. And a platform that
    answers "retry in zero seconds" would set a timer at the current instant, which fires
    immediately into a tick that changes nothing and sets the same timer again.

    The floor is one resolution rather than a backoff off ``RETRY_BACKOFF_SECONDS``: that table is
    a worker's retry and is indexed by an attempt a delivery does not count, and all that is owed
    here is a timer that really lies in the future.

    Args:
        run: The step being decided.
        actor_input: The outcome delivery returned.
        now: The time a retry's wait is measured from.
        ids: Where a refusal's event id comes from.
    """
    outcome = actor_input.outcome

    for one_confirmation in outcome.confirmations:
        run.add_event(one_confirmation)

    halt = outcome.halted_by

    if halt is None:
        return

    if isinstance(halt, PermanentFailure):
        refusal = PostFailed(
            event_id=ids.new_event_id(),
            chat_id=run.state.chat_id,
            at=now,
            causation_id=run.caused_by(),
            post_key=halt.post_key,
            reason=halt.reason,
        )

        run.add_event(refusal)

        return

    run.delivery_is_paused = True

    requested_wait = timedelta(seconds=halt.seconds)

    wait_is_usable = requested_wait >= WAKEUP_RESOLUTION

    if not wait_is_usable:
        requested_wait = WAKEUP_RESOLUTION

    run.add_effect(WakeAt(when=now + requested_wait))


def _unblock_what_is_ready(run: _Run, now: datetime, ids: IdGen) -> None:
    """Queue every waiting request whose dependencies have all finished.

    One pass is enough: unblocking a request does not finish it, so nothing here can make another
    request unblockable that was not already.

    Args:
        run: The step being decided.
        now: The time to stamp the events at.
        ids: Where the event ids come from.
    """
    ready_ids = unblockable(run.state)

    for one_request_id in ready_ids:
        one_request = run.state.requests[one_request_id]

        unblocked = RequestUnblocked(
            event_id=ids.new_event_id(),
            chat_id=run.state.chat_id,
            at=now,
            causation_id=run.caused_by(),
            request_id=one_request_id,
        )

        run.add_event(unblocked)

        run.add_effect(
            RequestSlot(
                request_id=one_request_id,
                cost_class=one_request.spec.cost_class,
                delay_s=NO_DELAY,
            )
        )


def _an_answer_is_still_in_flight(state: ChatState, user_id: UserId, asked_at: datetime) -> bool:
    """Report whether this member has said something since the question that intake has not read.

    A member's reply waits out their debounce window before intake ever sees it, and the wakeup
    lands on the deadline itself, so the last moment of every window is one in which the answer
    has arrived and has not been classified. Dropping the question then tells someone who did
    answer that nobody did.

    Args:
        state: The chat state to read.
        user_id: The member who was asked.
        asked_at: When the question was put to them.

    Returns:
        True when the member has an unsettled message newer than the question.
    """
    for one_message in state.messages.values():
        if one_message.sender != user_id:
            continue

        message_is_newer = one_message.received_at > asked_at

        if not message_is_newer:
            continue

        message_has_settled = one_message.message_id in state.settled_messages

        if message_has_settled:
            continue

        answer_is_coming = True

        return answer_is_coming

    nothing_is_coming = False

    return nothing_is_coming


def _users_with_an_expired_question(state: ChatState, now: datetime) -> tuple[UserId, ...]:
    """Return the senders whose clarifying question has run out, in one fixed order.

    The comparison is inclusive, which is what makes the timer productive: the wakeup
    ``next_wakeup`` offers is ``expires_at`` itself, so a tick landing exactly on it has to expire
    the question or it would wake, change nothing and have nothing left to set a timer for. A
    member whose answer is still in flight is left alone, because the step that classifies it
    closes the question itself.

    The ids are sorted because ``open_questions`` is a mapping and two users expiring in the same
    step would otherwise be logged in whatever order it iterates.

    Args:
        state: The chat state to read.
        now: The time the deadlines are measured against.

    Returns:
        The user ids whose question is at or past its expiry with nothing coming, sorted.
    """
    collected: list[UserId] = []

    for one_user_id in state.open_questions:
        one_question = state.open_questions[one_user_id]

        window_has_closed = now >= one_question.expires_at

        if not window_has_closed:
            continue

        answer_is_coming = _an_answer_is_still_in_flight(state, one_user_id, one_question.asked_at)

        if answer_is_coming:
            continue

        collected.append(one_user_id)

    collected.sort()

    expired_user_ids = tuple(collected)

    return expired_user_ids


def _expire_old_clarifications(run: _Run, now: datetime, config: ActorConfig, ids: IdGen) -> None:
    """Stop waiting on every clarifying question whose window has closed, and say so in the chat.

    **It runs on both sides of the input**, rather than in a ``Tick`` branch of its own. Before,
    so an expiry due in this very step cannot swallow the question the input brings; after,
    because the input may be what settled the answer that was holding a question open, and no
    timer is left to wake for a deadline already past. Both passes are idempotent: the event
    removes what it reads.

    Args:
        run: The step being decided.
        now: The time the deadlines are measured against.
        config: The tunables, whose outbox half ``intend`` reads.
        ids: Where the event ids come from.
    """
    expired_user_ids = _users_with_an_expired_question(run.state, now)

    for one_user_id in expired_user_ids:
        one_question = run.state.open_questions[one_user_id]

        last_asked_message_id = one_question.message_ids[-1]

        expired = ClarificationExpired(
            event_id=ids.new_event_id(),
            chat_id=run.state.chat_id,
            at=now,
            causation_id=run.caused_by(),
            user_id=one_user_id,
        )

        run.add_event(expired)

        _intend_clarification_post(
            run, expired.event_id, last_asked_message_id, CLARIFY_EXPIRED_TEXT, now, config, ids
        )


def _write_down_the_posts(run: _Run, now: datetime, config: ActorConfig, ids: IdGen) -> None:
    """Ask the release policy what should go out now and write every answer down before any send.

    Args:
        run: The step being decided.
        now: The time the release decision is made at.
        config: The tunables, whose outbox half is the release policy's.
        ids: Where the event ids come from.
    """
    plans = plan(run.state, now, config.outbox)

    intended = intend(plans, run.state, ids, now, run.caused_by(), config.outbox)

    for one_event in intended:
        run.add_event(one_event)


def _deliver_if_anything_waits(run: _Run, delivery_in_flight: bool) -> None:
    """Ask for a delivery when posts are waiting, nothing is running and nothing asked us to wait.

    Spec section 9 puts one post in flight per chat, and delivery takes no lock of its own, so the
    "already running" half is the actor's to answer. It is a parameter rather than a field of the
    chat because it is a fact about this process: a crash with it recorded in the log would leave a
    chat that never posts again.

    The third condition is the step's own: a transient refusal in this step already set the timer
    that will restart delivery, and asking for one now would ignore the wait entirely.

    Args:
        run: The step being decided.
        delivery_in_flight: Whether a delivery for this chat is running right now.
    """
    pending_count = len(run.state.pending_posts)

    nothing_waits = pending_count == 0

    if nothing_waits:
        return

    if delivery_in_flight:
        return

    if run.delivery_is_paused:
        return

    run.add_effect(Deliver())


def _set_the_timer(run: _Run, now: datetime, config: ActorConfig) -> None:
    """Set a timer for the earliest deadline no event will announce, if there is one.

    Args:
        run: The step being decided.
        now: The time the deadlines are measured against.
        config: The tunables, which carry both waits.
    """
    when = next_wakeup(run.state, now, config.outbox)

    if when is None:
        return

    run.add_effect(WakeAt(when=when))


def _run_the_tail(
    run: _Run, now: datetime, config: ActorConfig, ids: IdGen, delivery_in_flight: bool
) -> None:
    """Do the five things that follow every input, in the one order they are allowed in.

    The order is the rule. Unblocking and expiring first means work this step freed or deadlines
    it let pass are settled before the release policy is asked what to post, so nothing is held
    against a state one event out of date. Planning before delivering means the posts this step
    decided are in ``pending_posts`` when delivery is asked for. Setting the timer last means it
    is measured against everything this step did.

    Args:
        run: The step being decided.
        now: The time every decision in the tail is made at.
        config: The tunables.
        ids: Where the event ids come from.
        delivery_in_flight: Whether a delivery for this chat is running right now.
    """
    _unblock_what_is_ready(run, now, ids)

    _expire_old_clarifications(run, now, config, ids)

    _write_down_the_posts(run, now, config, ids)

    _deliver_if_anything_waits(run, delivery_in_flight)

    _set_the_timer(run, now, config)


def decide(
    state: ChatState,
    actor_input: ActorInput,
    now: datetime,
    config: ActorConfig,
    ids: IdGen,
    delivery_in_flight: bool,
) -> Step:
    """Work out everything one input comes to, as events to append and effects to run after.

    Pure given ``ids``: the same state, input, time and config decide the same step, and the only
    thing that varies is which fresh ids the generator hands out. Every event returned applies to
    the given state in the order returned, because each one is folded onto a running copy as it is
    decided and an event that would not apply raises here instead.

    ``Tick`` is handled by having no branch of its own. It contributes nothing but the expiry
    pass and the tail, which every other input runs as well, and that is exactly what a timer has
    to say: nothing has happened, so look again at what the passage of time alone has made
    possible.

    Args:
        state: The chat as it stands, which this function only reads.
        actor_input: The one thing that arrived.
        now: The time to decide at, taken from the injected clock by the caller.
        config: The tunables for intake, the outbox and the retry budget.
        ids: Where every event and request id comes from.
        delivery_in_flight: Whether a delivery for this chat is running right now.

    Returns:
        The events to append, in order, and the effects to run once they are appended.

    Raises:
        StateError: If an event this decided contradicts the log, which is a bug here.
        IllegalTransition: If an event this decided is not allowed in its request's state.
        ValueError: If the input and the log disagree about something only a bug could produce,
            such as a result naming a revision the chat has not reached.
    """
    run = _Run(state)

    _expire_old_clarifications(run, now, config, ids)

    if isinstance(actor_input, Incoming):
        _on_incoming(run, actor_input, now, ids)

    elif isinstance(actor_input, BurstClosed):
        _on_burst_closed(run, actor_input, now, config, ids)

    elif isinstance(actor_input, IntakeResolved):
        _on_intake_resolved(run, actor_input, now, config, ids)

    elif isinstance(actor_input, SlotGranted):
        _on_slot_granted(run, actor_input, now, ids)

    elif isinstance(actor_input, WorkerReported):
        _on_worker_reported(run, actor_input, now, ids)

    elif isinstance(actor_input, WorkerErrored):
        _on_worker_errored(run, actor_input, now, config, ids)

    elif isinstance(actor_input, WorkerSteeredInput):
        _on_worker_steered(run, actor_input, now, ids)

    elif isinstance(actor_input, DeliveryFinished):
        _on_delivery_finished(run, actor_input, now, ids)

    elif isinstance(actor_input, FastTakeDelivered):
        _on_fast_take_delivered(run, actor_input, now, ids)

    elif isinstance(actor_input, Recover):
        _on_recover(run, now, ids)

    _run_the_tail(run, now, config, ids, delivery_in_flight)

    step = Step(events=tuple(run.events), effects=tuple(run.effects))

    return step
