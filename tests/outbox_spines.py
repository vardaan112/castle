"""Two targeted generators for the outbox properties: a held-ack chat, and a dependency state.

``POSTLESS_HELD_ACK_HISTORIES`` is a postless chat walk forced through the one shape the uniform
walk and the two spines in ``tests/unit/outbox/test_outbox_properties.py`` never reach: a request
cancelled *before* its own ack was released, once from QUEUED and once from WAITING, under the C0
default tunables rather than a long-wait config. Measured over the gate's budget, the mix those
three make up reaches that shape zero times, which leaves property 3 with nothing to check.

``DEPENDENCY_RELEASE_CASES`` is not a history at all. It draws a ``ChatState`` directly, because
the state property 4 needs — a READY request holding a current answer while something it depends on
is still live — is one no legal event log can produce: ``ChatState`` refuses a ``RequestUnblocked``
whose dependencies have not finished, and no transition leaves a terminal request. The guard in
``_answer_plans`` is therefore unreachable from the harness, and a property that only ever folds
events cannot fail when that guard is removed. These states are built the way
``tests/unit/domain/test_policy.py`` builds its own, with ``evolve`` over ``chat_state.empty``, and
for the same stated reason.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

from chatagent.domain.chat_state import ChatState, empty
from chatagent.domain.events import Event, ResultReady
from chatagent.domain.fields import evolve
from chatagent.domain.ids import ChatId, MessageId, RequestId
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import Request, RequestState, is_terminal
from tests.builders import (
    make_chat_message,
    make_chatter_ignored,
    make_request,
    make_request_spec,
    make_result_ready,
)
from tests.histories import (
    CANCEL,
    HISTORY_START,
    INGEST_MESSAGE,
    RESULT_READY,
    SIMPLE_IDS,
    WORKER_STARTED,
    ChatHistory,
    ChatWalk,
    IngestedMessage,
    build_chat_history,
    build_chat_step_base,
    draw_chat_create_named_request,
    draw_chat_request_step,
    draw_chat_token_step,
    empty_chat_walk,
    unused_origin_messages,
)

__all__ = [
    "DEPENDENCY_RELEASE_CASES",
    "HELD_ACK_CANCELLED_REQUEST_INDEXES",
    "ONE_REQUESTER_MESSAGE_COUNT",
    "POSTLESS_HELD_ACK_HISTORIES",
    "POSTLESS_ONE_REQUESTER_HISTORIES",
    "DependencyCase",
    "draw_dependency_release_case",
    "draw_postless_held_ack_history",
    "draw_postless_one_requester_history",
    "repeated_sender_messages",
]

ANCHOR_REQUEST_INDEX = 0

QUEUED_CANCEL_REQUEST_INDEX = 1

WAITING_CANCEL_REQUEST_INDEX = 2

HELD_ACK_CANCELLED_REQUEST_INDEXES = [QUEUED_CANCEL_REQUEST_INDEX, WAITING_CANCEL_REQUEST_INDEX]

ANCHOR_ORIGIN_OFFSET = 0

QUEUED_ORIGIN_OFFSET = 0

WAITING_ORIGIN_OFFSET = 1

NO_POSTS = False

NO_DEPENDENCIES: frozenset[RequestId] = frozenset()


@st.composite
def draw_postless_held_ack_history(draw: st.DrawFn) -> ChatHistory:
    """Draw a postless history in which two requests are cancelled while their acks are held.

    An ack waits behind any earlier message that is neither settled nor older than ``ack_wait_s``,
    so the walk ingests a fresh unsettled message two steps before each request it wants held: the
    request is created while that message is three seconds young, and the cancel lands the step
    after, before the ack has been released. One cancel comes from QUEUED and one from WAITING, and
    the WAITING one needs something live to wait for, which is what the first request is for: it is
    created and never advanced.

    The last two steps ignore a message as chatter that no request ever came from, which is what
    property 8 reads and what the other three generators produce in roughly one example in forty.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        A legal postless history holding two requests cancelled with their acks still owed.
    """
    chat_text = draw(SIMPLE_IDS)

    chat_id = ChatId(chat_text)

    walk = empty_chat_walk(chat_id)

    collected_events: list[Event] = []

    step_index = 0

    for _one_message in range(2):
        step_index = step_index + 1

        one_event, walk = draw_chat_token_step(draw, walk, step_index, INGEST_MESSAGE, NO_POSTS)

        collected_events.append(one_event)

    step_index = step_index + 1

    spare_messages = unused_origin_messages(walk)

    anchor_origin = spare_messages[ANCHOR_ORIGIN_OFFSET]

    one_event, walk = draw_chat_create_named_request(
        draw, walk, step_index, anchor_origin, NO_DEPENDENCIES
    )

    collected_events.append(one_event)

    step_index = step_index + 1

    spare_messages = unused_origin_messages(walk)

    queued_origin = spare_messages[QUEUED_ORIGIN_OFFSET]

    one_event, walk = draw_chat_create_named_request(
        draw, walk, step_index, queued_origin, NO_DEPENDENCIES
    )

    collected_events.append(one_event)

    step_index = step_index + 1

    one_event, walk = draw_chat_request_step(
        draw, walk, step_index, QUEUED_CANCEL_REQUEST_INDEX, CANCEL
    )

    collected_events.append(one_event)

    for _one_message in range(2):
        step_index = step_index + 1

        one_event, walk = draw_chat_token_step(draw, walk, step_index, INGEST_MESSAGE, NO_POSTS)

        collected_events.append(one_event)

    step_index = step_index + 1

    spare_messages = unused_origin_messages(walk)

    waiting_origin = spare_messages[WAITING_ORIGIN_OFFSET]

    anchor_request_id = walk.requests[ANCHOR_REQUEST_INDEX].context.request_id

    waiting_dependencies = frozenset([anchor_request_id])

    one_event, walk = draw_chat_create_named_request(
        draw, walk, step_index, waiting_origin, waiting_dependencies
    )

    collected_events.append(one_event)

    step_index = step_index + 1

    one_event, walk = draw_chat_request_step(
        draw, walk, step_index, WAITING_CANCEL_REQUEST_INDEX, CANCEL
    )

    collected_events.append(one_event)

    step_index = step_index + 1

    one_event, walk = draw_chat_token_step(draw, walk, step_index, INGEST_MESSAGE, NO_POSTS)

    collected_events.append(one_event)

    step_index = step_index + 1

    chatter_event = build_chatter_ignored_for_last_message(walk, step_index)

    collected_events.append(chatter_event)

    events = tuple(collected_events)

    history = build_chat_history(walk, events)

    return history


def build_chatter_ignored_for_last_message(walk: ChatWalk, index: int) -> Event:
    """Return the event that settles the newest message as chatter.

    ``draw_chat_ignore_chatter`` samples any message the chat has ingested, which reaches a message
    some request came from about half the time and settles an earlier one the rest of the time,
    releasing the acks this walk is holding. Naming the newest message does neither.

    Args:
        walk: Where the chat stands, with the message to ignore as its last.
        index: Which step of the walk this is, counted from one.

    Returns:
        The ``ChatterIgnored`` event for the newest message.
    """
    newest_message = walk.messages[-1]

    arguments = build_chat_step_base(walk.chat_id, index)

    event = make_chatter_ignored(**arguments, message_id=newest_message.message_id)

    return event


POSTLESS_HELD_ACK_HISTORIES: SearchStrategy[ChatHistory] = draw_postless_held_ack_history()

ONE_REQUESTER_MESSAGE_COUNT = 4

ONE_REQUESTER_REQUEST_STEPS = [
    (0, WORKER_STARTED),
    (0, RESULT_READY),
    (1, WORKER_STARTED),
    (1, RESULT_READY),
]


def repeated_sender_messages(walk: ChatWalk) -> tuple[IngestedMessage, IngestedMessage]:
    """Return the first two ingested messages that came from the same person.

    The walk draws each sender from three users, so four messages cannot all come from different
    people and a pair always exists. That is what lets this spine force two requests from one
    requester without naming a sender, which the ingest step draws for itself.

    Args:
        walk: Where the chat stands, with at least four messages ingested.

    Returns:
        The earlier and the later message of the first repeated sender.

    Raises:
        AssertionError: If no two messages share a sender, which four draws from three users
            cannot produce.
    """
    earlier_index = 0

    while earlier_index < len(walk.messages):
        later_index = earlier_index + 1

        while later_index < len(walk.messages):
            earlier_message = walk.messages[earlier_index]

            later_message = walk.messages[later_index]

            if earlier_message.sender == later_message.sender:
                return earlier_message, later_message

            later_index = later_index + 1

        earlier_index = earlier_index + 1

    raise AssertionError("four messages from three users left no repeated sender")


@st.composite
def draw_postless_one_requester_history(draw: st.DrawFn) -> ChatHistory:
    """Draw a postless history in which one person is answered twice.

    Property 7 is the rule that one requester's answers come out in the order they asked, and the
    only shape that can break it is two answers for one person. No other generator here forces it:
    the forced spine takes two requests to READY but draws their senders, so they are the same
    person about one example in three, and measured over the gate's budget the whole mix reached
    the shape in eight of twelve randomised samples and missed it in four.

    This spine ingests four messages, which three possible senders cannot keep distinct, and
    creates its two requests from a repeated pair. Both run and both go READY, so both are
    answered, and under ``order_per_requester`` the second is held until the first has been posted.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        A legal postless history whose two requests share a requester.
    """
    chat_text = draw(SIMPLE_IDS)

    chat_id = ChatId(chat_text)

    walk = empty_chat_walk(chat_id)

    collected_events: list[Event] = []

    step_index = 0

    for _one_message in range(ONE_REQUESTER_MESSAGE_COUNT):
        step_index = step_index + 1

        one_event, walk = draw_chat_token_step(draw, walk, step_index, INGEST_MESSAGE, NO_POSTS)

        collected_events.append(one_event)

    earlier_message, later_message = repeated_sender_messages(walk)

    for one_origin in [earlier_message, later_message]:
        step_index = step_index + 1

        one_event, walk = draw_chat_create_named_request(
            draw, walk, step_index, one_origin, NO_DEPENDENCIES
        )

        collected_events.append(one_event)

    for one_request_index, one_token in ONE_REQUESTER_REQUEST_STEPS:
        step_index = step_index + 1

        one_event, walk = draw_chat_request_step(
            draw, walk, step_index, one_request_index, one_token
        )

        collected_events.append(one_event)

    events = tuple(collected_events)

    history = build_chat_history(walk, events)

    return history


POSTLESS_ONE_REQUESTER_HISTORIES: SearchStrategy[ChatHistory] = (
    draw_postless_one_requester_history()
)

DEPENDENCY_CHAT_ID = ChatId("chat-dependency")

DEPENDENCY_BASE_TIME = HISTORY_START

DEPENDENCY_AS_OF = HISTORY_START - timedelta(hours=1)

DEPENDENCY_QUESTION = "how did AAPL do?"

DEPENDENCY_ANSWER = "It rose four percent."

DEPENDENCY_REQUESTER = "alice"

DEPENDENCY_COST_CLASS = "quick"

FIRST_DEPENDENCY_REVISION = 1

MISSING_DEPENDENCY = "missing"

DEPENDENCY_SHAPES = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
    RequestState.POSTED,
    RequestState.CANCELLED,
    RequestState.FAILED,
]

DEPENDENT_REQUEST_ID = RequestId("r-dependent")

DEPENDENT_MESSAGE_ID = MessageId("m-dependent")

DEPENDENT_SEQ = 9


@dataclass(frozen=True)
class DependencyCase:
    """One state the release policy has to decide about, and what the rule says it must decide.

    ``answer_is_due`` is the spec's rule computed in the test rather than read off the policy: an
    answer is owed exactly when every dependency names a request of this chat that has finished.
    """

    state: ChatState

    dependent_request_id: RequestId

    answer_is_due: bool

    description: str


def message_for(message_id: MessageId, seq: int, received_at: datetime) -> ChatMessage:
    """Return one ingested message at one arrival position.

    Args:
        message_id: The id the chat's events use for it.
        seq: Its arrival position.
        received_at: When it arrived.

    Returns:
        The message.
    """
    built_message = make_chat_message(
        message_id=message_id,
        chat_id=DEPENDENCY_CHAT_ID,
        sender=DEPENDENCY_REQUESTER,
        text=DEPENDENCY_QUESTION,
        reply_to=None,
        received_at=received_at,
        seq=seq,
    )

    return built_message


def request_in(
    request_id: RequestId,
    origin_message_id: MessageId,
    seq: int,
    state: RequestState,
    depends_on: frozenset[RequestId],
) -> Request:
    """Return one request as it stands, with the posted revision its state demands.

    Args:
        request_id: The request's id.
        origin_message_id: The message it came from.
        seq: Its arrival position, taken from that message.
        state: Where it stands.
        depends_on: What it waits for.

    Returns:
        The request.
    """
    posted_revision = None

    state_is_posted = state == RequestState.POSTED

    if state_is_posted:
        posted_revision = FIRST_DEPENDENCY_REVISION

    spec = make_request_spec(
        question=DEPENDENCY_QUESTION,
        tickers=(),
        as_of=DEPENDENCY_AS_OF,
        cost_class=DEPENDENCY_COST_CLASS,
    )

    built_request = make_request(
        request_id=request_id,
        chat_id=DEPENDENCY_CHAT_ID,
        requester=DEPENDENCY_REQUESTER,
        origin_message_id=origin_message_id,
        seq=seq,
        revision=FIRST_DEPENDENCY_REVISION,
        spec=spec,
        state=state,
        depends_on=depends_on,
        replaces=None,
        posted_revision=posted_revision,
        active_workers=frozenset(),
    )

    return built_request


def held_answer_for(request_id: RequestId) -> ResultReady:
    """Return the answer a READY request is holding at its first revision.

    Args:
        request_id: The request the answer belongs to.

    Returns:
        The result event the fold would have written down.
    """
    built_result = make_result_ready(
        event_id=f"ev-result-{request_id}",
        chat_id=DEPENDENCY_CHAT_ID,
        at=DEPENDENCY_BASE_TIME,
        causation_id=None,
        request_id=request_id,
        revision=FIRST_DEPENDENCY_REVISION,
        worker_id="w-1",
        attempt=1,
        answer=DEPENDENCY_ANSWER,
        model_call_id=None,
    )

    return built_result


def dependency_state_for(dependency_shapes: list[str]) -> DependencyCase:
    """Return the state one list of dependency shapes describes, and what the rule owes it.

    Each shape is either a request state the dependency stands in, or ``MISSING_DEPENDENCY`` for an
    id the chat never created, which is the other half of the guard in ``_answer_plans``.

    Args:
        dependency_shapes: One entry per dependency the READY request waits for.

    Returns:
        The case, carrying the state and whether an answer is owed in it.
    """
    messages: dict[MessageId, ChatMessage] = {}

    requests: dict[RequestId, Request] = {}

    request_order: list[RequestId] = []

    depends_on: set[RequestId] = set()

    answer_is_due = True

    shape_index = 0

    for one_shape in dependency_shapes:
        dependency_id = RequestId(f"r-dependency-{shape_index}")

        depends_on.add(dependency_id)

        if one_shape == MISSING_DEPENDENCY:
            answer_is_due = False

            shape_index = shape_index + 1

            continue

        dependency_message_id = MessageId(f"m-dependency-{shape_index}")

        received_at = DEPENDENCY_BASE_TIME + timedelta(seconds=shape_index)

        messages[dependency_message_id] = message_for(
            dependency_message_id, shape_index, received_at
        )

        dependency_state = RequestState(one_shape)

        requests[dependency_id] = request_in(
            dependency_id, dependency_message_id, shape_index, dependency_state, frozenset()
        )

        request_order.append(dependency_id)

        dependency_has_finished = is_terminal(dependency_state)

        if not dependency_has_finished:
            answer_is_due = False

        shape_index = shape_index + 1

    dependent_received_at = DEPENDENCY_BASE_TIME + timedelta(seconds=DEPENDENT_SEQ)

    messages[DEPENDENT_MESSAGE_ID] = message_for(
        DEPENDENT_MESSAGE_ID, DEPENDENT_SEQ, dependent_received_at
    )

    requests[DEPENDENT_REQUEST_ID] = request_in(
        DEPENDENT_REQUEST_ID,
        DEPENDENT_MESSAGE_ID,
        DEPENDENT_SEQ,
        RequestState.READY,
        frozenset(depends_on),
    )

    request_order.append(DEPENDENT_REQUEST_ID)

    results = {DEPENDENT_REQUEST_ID: held_answer_for(DEPENDENT_REQUEST_ID)}

    settled_ids: list[MessageId] = []

    for one_message_id in messages:
        settled_ids.append(one_message_id)

    settled_messages = frozenset(settled_ids)

    built_state = evolve(
        empty(DEPENDENCY_CHAT_ID),
        messages=messages,
        requests=requests,
        request_order=tuple(request_order),
        results=results,
        settled_messages=settled_messages,
    )

    description = f"a READY request holding an answer behind dependencies {dependency_shapes}"

    case = DependencyCase(
        state=built_state,
        dependent_request_id=DEPENDENT_REQUEST_ID,
        answer_is_due=answer_is_due,
        description=description,
    )

    return case


@st.composite
def draw_dependency_release_case(draw: st.DrawFn) -> DependencyCase:
    """Draw one READY request behind one or two dependencies in drawn shapes.

    Args:
        draw: Hypothesis' draw function, supplied by the composite decorator.

    Returns:
        The case to put to ``plan``.
    """
    shape_choices: list[str] = [MISSING_DEPENDENCY]

    for one_state in DEPENDENCY_SHAPES:
        shape_choices.append(one_state.value)

    shape_lists = st.lists(st.sampled_from(shape_choices), min_size=1, max_size=2)

    drawn_shapes = draw(shape_lists)

    case = dependency_state_for(drawn_shapes)

    return case


DEPENDENCY_RELEASE_CASES: SearchStrategy[DependencyCase] = draw_dependency_release_case()
