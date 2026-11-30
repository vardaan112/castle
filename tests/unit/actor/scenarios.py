"""Chat states built by folding a real log, so a test's starting point is one a chat could reach.

Every state here is produced by applying events through ``ChatState.apply``, never by constructing
a ``ChatState`` directly. A hand-built state can hold a request the fold would have refused, and a
test starting from one proves nothing about ``decide``: the whole contract under test is that the
events ``decide`` returns apply to a state a real log produced.

The builders in ``tests/builders.py`` are the only place a model's fields are named, which is why
nothing here calls a model's constructor itself.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from chatagent.domain.chat_state import ChatState, fold
from chatagent.domain.events import Event
from chatagent.domain.ids import ChatId, MessageId, RequestId, WorkerId
from chatagent.domain.policy import post_key_for
from chatagent.domain.requests import RequestState
from tests.builders import (
    make_chat_message,
    make_clarification_asked,
    make_intake_decided,
    make_intake_decision,
    make_message_received,
    make_outgoing_post,
    make_post_confirmed,
    make_post_intended,
    make_reaction,
    make_request,
    make_request_cancelled,
    make_request_created,
    make_request_spec,
    make_result_ready,
    make_worker_failed,
    make_worker_started,
)

CHAT_ID = ChatId("chat-castle")

START = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

ALICE = "alice"

BOB = "bob"

ANSWER_TEXT = "NVDA closed at 120."

QUESTION_TEXT = "how did NVDA do?"


class EventIds:
    """A counter handing out the event ids a scenario's own log is built from."""

    def __init__(self) -> None:
        self._count = 0

    def next_id(self) -> str:
        """Return the next event id in this scenario's log.

        Returns:
            An id no earlier call returned.
        """
        self._count = self._count + 1

        event_id = f"scn-{self._count:04d}"

        return event_id


@dataclass(frozen=True)
class Scenario:
    """One chat state, with the ids a test needs to address what is in it."""

    state: ChatState

    message_ids: tuple[MessageId, ...]

    request_id: RequestId | None

    worker_id: WorkerId | None


def message_at(index: int, sender: str, text: str, reply_to: str | None) -> Event:
    """Return the event that receives one message at the position its index implies.

    Args:
        index: The message's arrival position, counted from zero.
        sender: Who sent it.
        text: What it said.
        reply_to: The message it quotes, or None.

    Returns:
        The MessageReceived event.
    """
    received_at = START + timedelta(seconds=index)

    message = make_chat_message(
        message_id=f"msg-{index}",
        chat_id=CHAT_ID,
        sender=sender,
        text=text,
        reply_to=reply_to,
        received_at=received_at,
        seq=index,
    )

    event = make_message_received(
        event_id=f"ev-msg-{index}",
        chat_id=CHAT_ID,
        at=received_at,
        causation_id=None,
        message=message,
    )

    return event


def request_created_at(
    event_ids: EventIds,
    request_id: str,
    origin_index: int,
    sender: str,
    cost_class: str,
    depends_on: frozenset[str],
    replaces: str | None,
    tickers: tuple[str, ...] = ("NVDA",),
) -> Event:
    """Return the event that creates one request from the message at the given position.

    Args:
        event_ids: The scenario's event id counter.
        request_id: The id to create it under.
        origin_index: The position of the message it comes from.
        sender: Who asked, which must be that message's sender.
        cost_class: How expensive the question is.
        depends_on: The requests it waits for.
        replaces: The request it carries an amendment for, or None.
        tickers: The symbols its question is about, which the steer rule compares against.

    Returns:
        The RequestCreated event.
    """
    dependency_count = len(depends_on)

    created_state = RequestState.QUEUED

    if dependency_count > 0:
        created_state = RequestState.WAITING

    spec = make_request_spec(
        question=QUESTION_TEXT,
        tickers=tickers,
        as_of=START,
        cost_class=cost_class,
    )

    request = make_request(
        request_id=request_id,
        chat_id=CHAT_ID,
        requester=sender,
        origin_message_id=f"msg-{origin_index}",
        seq=origin_index,
        revision=1,
        spec=spec,
        state=created_state,
        depends_on=depends_on,
        replaces=replaces,
        posted_revision=None,
        active_workers=frozenset(),
    )

    event = make_request_created(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        request=request,
    )

    return event


def worker_started_at(
    event_ids: EventIds, request_id: str, worker_id: str, attempt: int, hedge: bool
) -> Event:
    """Return the event that starts one worker on a queued or running request.

    Args:
        event_ids: The scenario's event id counter.
        request_id: The request the worker takes.
        worker_id: The worker that takes it.
        attempt: Which attempt this is, which must be the next one for that request.
        hedge: Whether this worker joins one already running.

    Returns:
        The WorkerStarted event.
    """
    event = make_worker_started(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        request_id=request_id,
        revision=1,
        attempt=attempt,
        worker_id=worker_id,
        hedge=hedge,
    )

    return event


def result_ready_at(
    event_ids: EventIds, request_id: str, worker_id: str, revision: int, attempt: int
) -> Event:
    """Return the event that hands one worker's answer back.

    Args:
        event_ids: The scenario's event id counter.
        request_id: The request answered.
        worker_id: The worker that answered.
        revision: The revision it saw.
        attempt: Which attempt it was.

    Returns:
        The ResultReady event.
    """
    event = make_result_ready(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        request_id=request_id,
        revision=revision,
        worker_id=worker_id,
        attempt=attempt,
        answer=ANSWER_TEXT,
        model_call_id=None,
    )

    return event


def ack_posted_at(event_ids: EventIds, request_id: str, origin_index: int) -> list[Event]:
    """Return the two events that put one request's ack in the chat and confirm it.

    Args:
        event_ids: The scenario's event id counter.
        request_id: The request being acked.
        origin_index: The position of the message the ack reacts to.

    Returns:
        The intent and the confirmation, in that order.
    """
    post_key = post_key_for(request_id, 1, "ack")

    reaction = make_reaction(
        post_key=post_key,
        chat_id=CHAT_ID,
        message_id=f"msg-{origin_index}",
        emoji="\N{EYES}",
    )

    intent = make_post_intended(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        post_key=post_key,
        request_id=request_id,
        revision=1,
        part="ack",
        payload=reaction,
        chunk_index=0,
        chunk_count=1,
    )

    confirmation = make_post_confirmed(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        post_key=post_key,
        platform_message_id=f"msg-{origin_index}",
    )

    events: list[Event] = [intent, confirmation]

    return events


def answer_posted_at(
    event_ids: EventIds, request_id: str, origin_index: int, revision: int
) -> list[Event]:
    """Return the two events that put one request's answer in the chat and confirm it.

    Args:
        event_ids: The scenario's event id counter.
        request_id: The request being answered.
        origin_index: The position of the message the answer quotes.
        revision: The revision being answered.

    Returns:
        The intent and the confirmation, in that order.
    """
    post_key = post_key_for(request_id, revision, "full")

    payload = make_outgoing_post(
        post_key=post_key,
        chat_id=CHAT_ID,
        text=ANSWER_TEXT,
        reply_to=f"msg-{origin_index}",
    )

    intent = make_post_intended(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        post_key=post_key,
        request_id=request_id,
        revision=revision,
        part="full",
        payload=payload,
        chunk_index=0,
        chunk_count=1,
    )

    confirmation = make_post_confirmed(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        post_key=post_key,
        platform_message_id=f"bot-{request_id}",
    )

    events: list[Event] = [intent, confirmation]

    return events


def status_posted_at(
    event_ids: EventIds, request_id: str, origin_index: int, revision: int
) -> list[Event]:
    """Return the two events that put one request's status line in the chat and confirm it.

    Args:
        event_ids: The scenario's event id counter.
        request_id: The request being reported on.
        origin_index: The position of the message the line quotes.
        revision: The revision the line is about.

    Returns:
        The intent and the confirmation, in that order.
    """
    post_key = post_key_for(request_id, revision, "status")

    payload = make_outgoing_post(
        post_key=post_key,
        chat_id=CHAT_ID,
        text="On it: something",
        reply_to=f"msg-{origin_index}",
    )

    intent = make_post_intended(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        post_key=post_key,
        request_id=request_id,
        revision=revision,
        part="status",
        payload=payload,
        chunk_index=0,
        chunk_count=1,
    )

    confirmation = make_post_confirmed(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        post_key=post_key,
        platform_message_id=f"bot-status-{request_id}",
    )

    events: list[Event] = [intent, confirmation]

    return events


def clarification_asked_at(
    event_ids: EventIds,
    user_id: str,
    message_index: int,
    expires_in_s: float,
    about: str = "question",
    candidates: tuple[str, ...] = (),
) -> Event:
    """Return the event that asks one user a clarifying question.

    Args:
        event_ids: The scenario's event id counter.
        user_id: Who is being asked.
        message_index: The position of the message that prompted it.
        expires_in_s: How long from the scenario's start the window runs.
        about: Whether the question is settling an unreadable request or which one to cancel.
        candidates: The live requests a cancel question is choosing between.

    Returns:
        The ClarificationAsked event.
    """
    event = make_clarification_asked(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        user_id=user_id,
        request_id=None,
        message_ids=(f"msg-{message_index}",),
        question="which one?",
        about=about,
        candidates=candidates,
        model_call_id=None,
        expires_at=START + timedelta(seconds=expires_in_s),
    )

    return event


def state_from(events: Sequence[Event]) -> ChatState:
    """Return the state a chat's events add up to, which refuses an event no log could hold.

    Args:
        events: The events to fold, in log order.

    Returns:
        The state after the last one.
    """
    state = fold(CHAT_ID, events)

    return state


def chat_with_messages(count: int, sender: str) -> Scenario:
    """Return a chat that has received some messages and decided nothing about them.

    Args:
        count: How many messages to receive.
        sender: Who sent all of them.

    Returns:
        The scenario, with every message id and no request.
    """
    events: list[Event] = []

    message_ids: list[MessageId] = []

    index = 0

    while index < count:
        events.append(message_at(index, sender, QUESTION_TEXT, None))

        message_ids.append(MessageId(f"msg-{index}"))

        index = index + 1

    scenario = Scenario(
        state=state_from(events),
        message_ids=tuple(message_ids),
        request_id=None,
        worker_id=None,
    )

    return scenario


def chat_with_request_in(
    target_state: RequestState,
    cost_class: str = "quick",
    acked: bool = True,
    tickers: tuple[str, ...] = ("NVDA",),
) -> Scenario:
    """Return a chat holding exactly one request, walked to the state asked for.

    Two messages are received either way, so a scenario always has a second message a later burst
    can arrive in: an amendment needs a message of its own to be stamped from.

    Args:
        target_state: Where the request should have got to.
        cost_class: How expensive its question is.
        acked: Whether its ack has already gone out, which the release policy reads.
        tickers: The symbols its question is about, which the steer rule compares against.

    Returns:
        The scenario, naming the request and the worker that ran it where one did.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, QUESTION_TEXT, None),
        message_at(1, ALICE, "and the last 5 years?", None),
    ]

    request_id = "req-one"

    worker_id = "wrk-one"

    events.append(
        request_created_at(event_ids, request_id, 0, ALICE, cost_class, frozenset(), None, tickers)
    )

    if acked:
        for one_event in ack_posted_at(event_ids, request_id, 0):
            events.append(one_event)

    request_has_run = target_state in frozenset(
        [
            RequestState.RUNNING,
            RequestState.READY,
            RequestState.POSTED,
            RequestState.FAILED,
        ]
    )

    if request_has_run:
        events.append(worker_started_at(event_ids, request_id, worker_id, 1, False))

    request_has_answered = target_state in frozenset([RequestState.READY, RequestState.POSTED])

    if request_has_answered:
        events.append(result_ready_at(event_ids, request_id, worker_id, 1, 1))

    request_has_posted = target_state == RequestState.POSTED

    if request_has_posted:
        for one_event in answer_posted_at(event_ids, request_id, 0, 1):
            events.append(one_event)

    request_has_failed = target_state == RequestState.FAILED

    if request_has_failed:
        events.append(
            make_worker_failed(
                event_id=event_ids.next_id(),
                chat_id=CHAT_ID,
                at=START,
                causation_id=None,
                request_id=request_id,
                revision=1,
                attempt=1,
                worker_id=worker_id,
                reason="internal",
                will_retry=False,
            )
        )

    request_was_cancelled = target_state == RequestState.CANCELLED

    if request_was_cancelled:
        events.append(
            make_request_cancelled(
                event_id=event_ids.next_id(),
                chat_id=CHAT_ID,
                at=START,
                causation_id=None,
                request_id=request_id,
                cancel_message_id=None,
            )
        )

    scenario = Scenario(
        state=state_from(events),
        message_ids=(MessageId("msg-0"), MessageId("msg-1")),
        request_id=RequestId(request_id),
        worker_id=WorkerId(worker_id),
    )

    return scenario


def chat_with_a_waiting_request(blocker_state: RequestState) -> Scenario:
    """Return a chat with one request waiting on an earlier one, walked to the state asked for.

    Args:
        blocker_state: Where the dependency should have got to, which decides whether the waiting
            request can be queued yet.

    Returns:
        The scenario, naming the *waiting* request rather than its blocker.
    """
    event_ids = EventIds()

    events: list[Event] = [
        message_at(0, ALICE, QUESTION_TEXT, None),
        message_at(1, BOB, "and after that?", None),
    ]

    blocker_id = "req-blocker"

    waiter_id = "req-waiter"

    worker_id = "wrk-blocker"

    events.append(request_created_at(event_ids, blocker_id, 0, ALICE, "quick", frozenset(), None))

    events.append(
        request_created_at(event_ids, waiter_id, 1, BOB, "quick", frozenset([blocker_id]), None)
    )

    blocker_has_run = blocker_state in frozenset(
        [RequestState.RUNNING, RequestState.READY, RequestState.POSTED]
    )

    if blocker_has_run:
        events.append(worker_started_at(event_ids, blocker_id, worker_id, 1, False))

    blocker_has_answered = blocker_state in frozenset([RequestState.READY, RequestState.POSTED])

    if blocker_has_answered:
        events.append(result_ready_at(event_ids, blocker_id, worker_id, 1, 1))

    blocker_has_posted = blocker_state == RequestState.POSTED

    if blocker_has_posted:
        for one_event in ack_posted_at(event_ids, blocker_id, 0):
            events.append(one_event)

        for one_event in answer_posted_at(event_ids, blocker_id, 0, 1):
            events.append(one_event)

    blocker_was_cancelled = blocker_state == RequestState.CANCELLED

    if blocker_was_cancelled:
        events.append(
            make_request_cancelled(
                event_id=event_ids.next_id(),
                chat_id=CHAT_ID,
                at=START,
                causation_id=None,
                request_id=blocker_id,
                cancel_message_id=None,
            )
        )

    built_state = state_from(events)

    blocker_as_built = built_state.requests[RequestId(blocker_id)].state

    assert blocker_as_built == blocker_state, (
        f"this builder has no arm for a blocker in {blocker_state.name} and silently left it in "
        f"{blocker_as_built.name}; a test asking for a state it does not build would pass "
        f"vacuously"
    )

    scenario = Scenario(
        state=built_state,
        message_ids=(MessageId("msg-0"), MessageId("msg-1")),
        request_id=RequestId(waiter_id),
        worker_id=None,
    )

    return scenario


def intake_decided_at(
    event_ids: EventIds,
    message_ids: tuple[str, ...],
    kind: str,
    question: str,
    cost_class: str,
) -> Event:
    """Return the event that settles a burst under a decision of the given kind.

    Args:
        event_ids: The scenario's event id counter.
        message_ids: The burst the decision is about.
        kind: What intake concluded.
        question: The standalone rewrite, which is empty for a kind that needs none.
        cost_class: How expensive the question is.

    Returns:
        The IntakeDecided event.
    """
    decision = make_intake_decision(
        kind=kind,
        target_request_id=None,
        standalone_question=question,
        tickers=("NVDA",),
        depends_on=frozenset(),
        cost_class=cost_class,
        confidence="high",
    )

    event = make_intake_decided(
        event_id=event_ids.next_id(),
        chat_id=CHAT_ID,
        at=START,
        causation_id=None,
        message_ids=message_ids,
        decision=decision,
        source="rule",
        model_call_id=None,
    )

    return event
