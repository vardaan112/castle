"""A strategy over the nine actor inputs, drawn to be plausible for the state they arrive at.

An input drawn independently of the state tests almost nothing. A ``SlotGranted`` naming a request
the chat never created only ever exercises the one line that drops it, and a property built on such
draws passes while every rule above that line is broken. So an input that names a request draws it
from the state most of the time, and an input that names messages draws them from the state's own
messages.

One id in seven is drawn deliberately wrong, because the rejection arms are rules too: a
slot for a request that has since finished and a report from a worker that lost its race are both
ordinary traffic, and a step that mishandled them would be a crash in production.
"""

from datetime import timedelta
from typing import Any

from hypothesis import strategies as st

from chatagent.actor.inputs import (
    ActorInput,
    BurstClosed,
    DeliveryFinished,
    FastTakeDelivered,
    Incoming,
    IntakeResolved,
    Recover,
    SlotGranted,
    Tick,
    WorkerReported,
    WorkerSteeredInput,
)
from chatagent.actor.inputs import WorkerErrored as WorkerErroredInput
from chatagent.domain.chat_state import ChatState, fold
from chatagent.domain.decisions import IntakeDecision, IntakeKind
from chatagent.domain.events import FailureReason, PostConfirmed
from chatagent.domain.ids import (
    MessageId,
    RequestId,
    Revision,
    WorkerId,
    make_message_id,
    make_request_id,
    make_revision,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.messages import InboundMessage
from chatagent.domain.requests import CostClass
from chatagent.outbox.outbox import DeliveryOutcome, PermanentFailure, RetryAfter
from tests.builders import (
    make_inbound_message,
    make_intake_decision,
    make_post_confirmed,
    make_tool_call_record,
)
from tests.histories import CHAT_HISTORIES, HISTORY_START, ChatHistory

KNOWN_WEIGHT = 6

FOREIGN_WEIGHT = 1

ID_SOURCE_TOKENS = ["known"] * KNOWN_WEIGHT + ["foreign"] * FOREIGN_WEIGHT
"""Whether an id names something in the state, as a weighted token list rather than a dice roll.

One in seven is deliberately wrong, which is enough that every property sees the rejection arms
many thousands of times over a ``make deep`` run and few enough that the arms doing real work stay
the common case. The weight is a repeated token drawn with ``sampled_from``, which is the idiom
``tests/histories.py`` already uses, because ``st.floats`` is **not** uniform: it favours special
values such as 0.0 heavily, and a measured ``roll < 0.15`` produced two thirds foreign ids.
"""

FOREIGN_REQUEST_ID = make_request_id("req-not-in-this-chat")

FOREIGN_MESSAGE_ID = make_message_id("msg-not-in-this-chat")

FOREIGN_WORKER_ID = make_worker_id("wrk-never-started")

NOW_OFFSETS_IN_SECONDS = [-5.0, 0.0, 0.5, 1.0, 3.0, 5.0, 30.0, 600.0]

FAILURE_REASONS: list[FailureReason] = [
    "rate_limited",
    "server_error",
    "timeout",
    "budget_turns",
    "budget_tokens",
    "budget_wall",
    "bad_request",
    "internal",
]

INTAKE_KINDS: list[IntakeKind] = ["new", "amend", "cancel", "answer", "chatter"]

COST_CLASSES: list[CostClass] = ["quick", "medium", "deep"]

MAX_TOOL_CALLS = 2

MAX_BURST_MESSAGES = 3

INPUT_KINDS = [
    "incoming",
    "burst",
    "intake",
    "slot",
    "reported",
    "errored",
    "steered",
    "tick",
    "delivery",
    "recover",
    "fast_take",
]
"""The kinds ``draw_actor_input_for`` chooses between, one per member of the input union.

Named here rather than written inside the draw so a test can diff it against the union: a tenth
input added without a kind would leave every property below drawing only nine.
"""


def state_of(history: ChatHistory) -> ChatState:
    """Return the state a drawn history folds to.

    Args:
        history: The history the generator walked.

    Returns:
        The state after every event in it.
    """
    state = fold(history.chat_id, history.events)

    return state


@st.composite
def draw_request_id_for(draw: st.DrawFn, state: ChatState) -> RequestId:
    """Draw a request id, mostly one this chat holds and sometimes one it never created.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the id is drawn against.

    Returns:
        A request id.
    """
    known_ids: list[RequestId] = []

    for one_request_id in state.request_order:
        known_ids.append(one_request_id)

    if len(known_ids) == 0:
        return FOREIGN_REQUEST_ID

    id_source = draw(st.sampled_from(ID_SOURCE_TOKENS))

    if id_source == "foreign":
        return FOREIGN_REQUEST_ID

    request_id = draw(st.sampled_from(known_ids))

    return request_id


@st.composite
def draw_message_ids_for(draw: st.DrawFn, state: ChatState) -> tuple[MessageId, ...]:
    """Draw a burst's message ids, mostly from one sender's own messages in this chat.

    A burst is one sender's run of messages, so the sender is drawn first and the burst from that
    sender's messages in arrival order. That is what intake's rules are written against: they
    judge the burst's last message and read nothing about whose the earlier ones were.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the ids are drawn against.

    Returns:
        One to three message ids, in arrival order, or a foreign id.
    """
    senders: list[str] = []

    for one_message in state.messages.values():
        if one_message.sender not in senders:
            senders.append(one_message.sender)

    if len(senders) == 0:
        return (FOREIGN_MESSAGE_ID,)

    id_source = draw(st.sampled_from(ID_SOURCE_TOKENS))

    if id_source == "foreign":
        return (FOREIGN_MESSAGE_ID,)

    sender = draw(st.sampled_from(senders))

    ordered_pairs: list[tuple[int, MessageId]] = []

    for one_message in state.messages.values():
        if one_message.sender == sender:
            ordered_pairs.append((one_message.seq, one_message.message_id))

    ordered_pairs.sort()

    wanted = draw(st.integers(min_value=1, max_value=MAX_BURST_MESSAGES))

    taken: list[MessageId] = []

    for one_pair in ordered_pairs:
        if len(taken) >= wanted:
            break

        taken.append(one_pair[1])

    message_ids = tuple(taken)

    return message_ids


@st.composite
def draw_decision_for(draw: st.DrawFn, state: ChatState) -> IntakeDecision:
    """Draw a decision of any kind, aimed mostly at a request this chat holds.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the decision is drawn against.

    Returns:
        A decision intake could have produced.
    """
    kind = draw(st.sampled_from(INTAKE_KINDS))

    target_request_id: RequestId | None = None

    kind_is_about_a_target = kind in frozenset(["amend", "cancel"])

    aims_at_a_request = kind_is_about_a_target

    if not kind_is_about_a_target:
        aims_at_a_request = draw(st.booleans())

    if aims_at_a_request:
        target_request_id = draw(draw_request_id_for(state))

    question = draw(st.sampled_from(["how did NVDA do?", "and over 5 years?", "x"]))

    kind_needs_no_question = kind in frozenset(["cancel", "answer", "chatter"])

    if kind_needs_no_question:
        drop_the_question = draw(st.booleans())

        if drop_the_question:
            question = ""

    dependencies: frozenset[RequestId] = frozenset()

    wants_a_dependency = draw(st.booleans())

    if wants_a_dependency:
        one_dependency = draw(draw_request_id_for(state))

        dependencies = frozenset([one_dependency])

    decision = make_intake_decision(
        kind=kind,
        target_request_id=target_request_id,
        standalone_question=question,
        tickers=draw(st.sampled_from([(), ("NVDA",), ("NVDA", "AMD")])),
        depends_on=dependencies,
        cost_class=draw(st.sampled_from(COST_CLASSES)),
        confidence=draw(st.sampled_from(["high", "low"])),
    )

    return decision


def live_worker_of(state: ChatState, request_id: RequestId) -> WorkerId | None:
    """Return one worker the log says is still on this request, or None if none is.

    Args:
        state: The chat to read.
        request_id: The request to ask about.

    Returns:
        The lowest-sorting live worker id, or None.
    """
    request = state.requests.get(request_id)

    if request is None:
        return None

    worker_ids: list[WorkerId] = []

    for one_worker_id in request.active_workers:
        worker_ids.append(one_worker_id)

    if len(worker_ids) == 0:
        return None

    worker_ids.sort()

    live_worker = worker_ids[0]

    return live_worker


def current_revision_of(state: ChatState, request_id: RequestId) -> Revision:
    """Return the revision a request has reached, or the first revision if it does not exist.

    A report naming a revision *later* than the chat has reached is a caller bug that
    ``classify_result`` refuses by design rather than a race, so no plausible input carries one and
    this is the ceiling every drawn revision is capped at.

    Args:
        state: The chat to read.
        request_id: The request to ask about.

    Returns:
        The request's current revision.
    """
    request = state.requests.get(request_id)

    if request is None:
        return make_revision(1)

    return request.revision


@st.composite
def draw_worker_reported_for(draw: st.DrawFn, state: ChatState) -> WorkerReported:
    """Draw a worker's report, mostly from a worker the log says is live on its request.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the report is drawn against.

    Returns:
        A report the actor could receive.
    """
    request_id = draw(draw_request_id_for(state))

    live_worker = live_worker_of(state, request_id)

    worker_id = FOREIGN_WORKER_ID

    if live_worker is not None:
        id_source = draw(st.sampled_from(ID_SOURCE_TOKENS))

        if id_source == "known":
            worker_id = live_worker

    ceiling = current_revision_of(state, request_id)

    revision = draw(st.integers(min_value=1, max_value=ceiling))

    attempts_so_far = state.attempts.get(request_id, 0)

    attempt = attempts_so_far

    if attempt < 1:
        attempt = 1

    tool_call_count = draw(st.integers(min_value=0, max_value=MAX_TOOL_CALLS))

    records: list[Any] = []

    index = 0

    while index < tool_call_count:
        records.append(
            make_tool_call_record(
                tool=draw(st.sampled_from(["get_quote", "compute"])),
                args_hash="a" * 16,
                cache_hit=draw(st.booleans()),
                as_of_bucket=draw(st.one_of(st.none(), st.integers(min_value=0, max_value=100))),
            )
        )

        index = index + 1

    report = WorkerReported(
        request_id=request_id,
        revision=make_revision(revision),
        worker_id=worker_id,
        attempt=attempt,
        answer=draw(st.sampled_from(["it rose", "NVDA closed at 120."])),
        model_call_id=None,
        tool_calls=tuple(records),
    )

    return report


@st.composite
def draw_worker_errored_for(draw: st.DrawFn, state: ChatState) -> WorkerErroredInput:
    """Draw a worker's failure, mostly from a worker the log says is live on its request.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the failure is drawn against.

    Returns:
        A failure the actor could receive.
    """
    request_id = draw(draw_request_id_for(state))

    live_worker = live_worker_of(state, request_id)

    worker_id = FOREIGN_WORKER_ID

    if live_worker is not None:
        id_source = draw(st.sampled_from(ID_SOURCE_TOKENS))

        if id_source == "known":
            worker_id = live_worker

    ceiling = current_revision_of(state, request_id)

    revision = draw(st.integers(min_value=1, max_value=ceiling))

    attempts_so_far = state.attempts.get(request_id, 0)

    attempt = attempts_so_far

    if attempt < 1:
        attempt = 1

    retry_after: float | None = None

    names_a_wait = draw(st.booleans())

    if names_a_wait:
        retry_after = draw(st.sampled_from([0.0, 0.25, 2.0]))

    failure = WorkerErroredInput(
        request_id=request_id,
        revision=make_revision(revision),
        worker_id=worker_id,
        attempt=attempt,
        reason=draw(st.sampled_from(FAILURE_REASONS)),
        retry_after=retry_after,
    )

    return failure


@st.composite
def draw_worker_steered_for(draw: st.DrawFn, state: ChatState) -> WorkerSteeredInput:
    """Draw a worker's acknowledgement that it has applied a steer.

    The revision is drawn up to the one the request has reached, so the arm that drops an
    acknowledgement the chat has moved off is reached as often as the one that records it.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the acknowledgement is drawn against.

    Returns:
        An acknowledgement the actor could receive.
    """
    request_id = draw(draw_request_id_for(state))

    live_worker = live_worker_of(state, request_id)

    worker_id = FOREIGN_WORKER_ID

    if live_worker is not None:
        id_source = draw(st.sampled_from(ID_SOURCE_TOKENS))

        if id_source == "known":
            worker_id = live_worker

    ceiling = current_revision_of(state, request_id)

    revision = draw(st.integers(min_value=1, max_value=ceiling))

    acknowledgement = WorkerSteeredInput(
        request_id=request_id,
        revision=make_revision(revision),
        worker_id=worker_id,
    )

    return acknowledgement


@st.composite
def draw_fast_take_delivered_for(draw: st.DrawFn, state: ChatState) -> FastTakeDelivered:
    """Draw a fast take for a request the chat holds, at a revision it has reached.

    An older revision is drawn as well as the current one, because a take of a question that was
    since amended is the case the policy has to refuse rather than a case that cannot happen.

    Args:
        draw: Hypothesis' draw function, taken from the enclosing composite strategy.
        state: The chat the take is about.

    Returns:
        The input.
    """
    known_ids = sorted(state.requests)

    if len(known_ids) == 0:
        stray = FastTakeDelivered(
            request_id=make_request_id("req-unknown"),
            revision=make_revision(1),
            text="first look at a question this chat never had",
        )

        return stray

    chosen_id = draw(st.sampled_from(known_ids))

    chosen = state.requests[chosen_id]

    revision = draw(st.integers(min_value=1, max_value=chosen.revision))

    built = FastTakeDelivered(
        request_id=chosen_id,
        revision=make_revision(revision),
        text="first look at the question",
    )

    return built


@st.composite
def draw_delivery_finished_for(draw: st.DrawFn, state: ChatState) -> DeliveryFinished:
    """Draw a delivery outcome shaped the way ``deliver`` really returns them.

    A delivery sends the pending posts oldest first and stops at the first refusal, so what it
    comes back with is a *prefix* of ``pending_in_order`` confirmed and, when it stopped, a halt
    about the post immediately after that prefix. Drawing a confirmation for a key that is not
    pending would be a state no delivery could produce, and the fold rightly refuses it.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the outcome is drawn against.

    Returns:
        An outcome the actor could receive.
    """
    pending = state.pending_in_order

    pending_count = len(pending)

    sent_count = draw(st.integers(min_value=0, max_value=pending_count))

    confirmations: list[PostConfirmed] = []

    index = 0

    while index < sent_count:
        one_post = pending[index]

        confirmations.append(
            make_post_confirmed(
                event_id=f"dlv-{index}",
                chat_id=state.chat_id,
                at=HISTORY_START,
                causation_id=one_post.event_id,
                post_key=one_post.post_key,
                platform_message_id=f"plat-{index}",
            )
        )

        index = index + 1

    halt_choice = draw(st.sampled_from(["none", "retry", "permanent"]))

    if halt_choice == "retry":
        outcome = DeliveryOutcome(
            confirmations=tuple(confirmations),
            halted_by=RetryAfter(seconds=draw(st.sampled_from([0.0, 1.0, 30.0]))),
        )

        return DeliveryFinished(outcome=outcome)

    a_post_is_left_to_refuse = sent_count < pending_count

    if halt_choice == "permanent" and a_post_is_left_to_refuse:
        refused = pending[sent_count]

        outcome = DeliveryOutcome(
            confirmations=tuple(confirmations),
            halted_by=PermanentFailure(post_key=refused.post_key, reason="channel archived"),
        )

        return DeliveryFinished(outcome=outcome)

    outcome = DeliveryOutcome(confirmations=tuple(confirmations), halted_by=None)

    return DeliveryFinished(outcome=outcome)


@st.composite
def draw_incoming_for(draw: st.DrawFn, state: ChatState) -> Incoming:
    """Draw a delivered message, mostly one new to this chat and sometimes a redelivery.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the message arrives at.

    Returns:
        A delivered message.
    """
    message_id = f"fresh-{len(state.messages)}"

    known_ids: list[MessageId] = []

    for one_message_id in state.messages:
        known_ids.append(one_message_id)

    known_ids.sort()

    if len(known_ids) > 0:
        id_source = draw(st.sampled_from(ID_SOURCE_TOKENS))

        if id_source == "foreign":
            message_id = draw(st.sampled_from(known_ids))

    reply_to: MessageId | None = None

    quotable: list[MessageId] = []

    for one_message_id in known_ids:
        if one_message_id != message_id:
            quotable.append(one_message_id)

    quotes_something = draw(st.booleans())

    if quotes_something and len(quotable) > 0:
        reply_to = draw(st.sampled_from(quotable))

    inbound: InboundMessage = make_inbound_message(
        message_id=message_id,
        chat_id=state.chat_id,
        sender=draw(st.sampled_from(["alice", "bob", "carol"])),
        text=draw(st.sampled_from(["how did NVDA do?", "never mind", "lol", "@castle hi?"])),
        reply_to=reply_to,
        received_at=HISTORY_START + timedelta(seconds=draw(st.integers(0, 60))),
    )

    return Incoming(message=inbound)


@st.composite
def draw_actor_input_for(draw: st.DrawFn, state: ChatState) -> ActorInput:
    """Draw one of the nine inputs, each shaped to be plausible for this state.

    Args:
        draw: Hypothesis' draw function.
        state: The chat the input arrives at.

    Returns:
        One actor input.
    """
    kind = draw(st.sampled_from(INPUT_KINDS))

    if kind == "incoming":
        return draw(draw_incoming_for(state))

    if kind == "burst":
        message_ids = draw(draw_message_ids_for(state))

        sender = make_user_id("alice")

        first_known = state.messages.get(message_ids[0])

        if first_known is not None:
            sender = first_known.sender

        return BurstClosed(user_id=sender, message_ids=message_ids)

    if kind == "intake":
        return IntakeResolved(
            message_ids=draw(draw_message_ids_for(state)),
            decision=draw(draw_decision_for(state)),
            model_call_id=None,
            fell_back=False,
        )

    if kind == "slot":
        request_id = draw(draw_request_id_for(state))

        live_worker = live_worker_of(state, request_id)

        worker_id = make_worker_id(f"wrk-granted-{len(state.attempts)}")

        if live_worker is not None:
            id_source = draw(st.sampled_from(ID_SOURCE_TOKENS))

            if id_source == "foreign":
                worker_id = live_worker

        return SlotGranted(
            request_id=request_id,
            worker_id=worker_id,
            hedge=draw(st.booleans()),
        )

    if kind == "reported":
        return draw(draw_worker_reported_for(state))

    if kind == "errored":
        return draw(draw_worker_errored_for(state))

    if kind == "steered":
        return draw(draw_worker_steered_for(state))

    if kind == "tick":
        return Tick()

    if kind == "recover":
        return Recover()

    if kind == "fast_take":
        return draw(draw_fast_take_delivered_for(state))

    return draw(draw_delivery_finished_for(state))


@st.composite
def draw_state_and_input(draw: st.DrawFn) -> tuple[ChatState, ActorInput, float]:
    """Draw a chat state, one plausible input for it, and how far past its start to decide.

    Args:
        draw: Hypothesis' draw function.

    Returns:
        The state, the input and the offset in seconds from the history's start.
    """
    history = draw(CHAT_HISTORIES)

    state = state_of(history)

    actor_input = draw(draw_actor_input_for(state))

    offset_s = draw(st.sampled_from(NOW_OFFSETS_IN_SECONDS))

    return (state, actor_input, offset_s)
