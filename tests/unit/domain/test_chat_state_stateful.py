"""A Hypothesis state machine that drives ChatState with legal actions only.

The rules below are a second, independent statement of the chat-level rules: each one builds its
own event rather than borrowing the generator in ``tests/histories.py``, so a mistake in that
module's rule table cannot hide a matching mistake here. The request-level steps are the one
exception, because part 1.4 already owns that table and its draw functions and a fourth copy of
them would be a drift risk rather than a second opinion.

Every invariant runs after every single step, which is the point of the machine: a fold that is
right about each event in isolation can still drift once a chat has four requests, two users with
questions outstanding and a post waiting to be confirmed.
"""

from typing import Any, cast

from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule
from hypothesis.strategies import DataObject

from chatagent.domain.chat_state import ChatState, empty
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import (
    BurstCollected,
    ChatterIgnored,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    Event,
    IntakeDecided,
    MessageReceived,
    PostConfirmed,
    PostIntended,
    RequestCreated,
    WorkerStarted,
)
from chatagent.domain.ids import (
    ChatId,
    MessageId,
    PostKey,
    RequestId,
    UserId,
    make_chat_id,
    make_message_id,
    make_request_id,
    make_user_id,
    make_worker_id,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import Request, RequestSpec, RequestState
from tests.histories import (
    CHAT_REQUEST_STEP_WEIGHTS,
    HISTORY_START,
    STALE_WORKER_FAILED_FINAL,
    STALE_WORKER_FAILED_RETRY,
    STEP_INTERVAL,
    UNCHANGED_STEP_TOKENS,
    HistoryContext,
    WalkState,
    chat_request_step_tokens,
    draw_progress_step,
    draw_stale_worker_failed,
    draw_unchanged_step,
    weighted_tokens,
)

STATEFUL_CHAT_ID = "stateful-chat"

STATEFUL_USER_VALUES = ["alice", "bob", "carol"]

STATEFUL_USER_COUNT = len(STATEFUL_USER_VALUES)

MAX_CHOICE = 1000

MAX_DEPENDENCIES = 2

CLARIFICATION_SECONDS = 30

VALID_REQUEST_STATES: list[RequestState] = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
    RequestState.POSTED,
    RequestState.CANCELLED,
    RequestState.FAILED,
]


def test_the_state_list_in_this_file_is_every_state_the_enum_defines() -> None:
    """The states this machine checks against are the enum's own membership."""
    declared_states = list(RequestState)

    assert declared_states == VALID_REQUEST_STATES

    assert len(VALID_REQUEST_STATES) == 7


def has_messages(machine: "ChatStateMachine") -> bool:
    """Report whether the chat has at least one message to talk about."""
    message_count = len(machine.message_ids)

    chat_has_messages = message_count > 0

    return chat_has_messages


def has_spare_origin(machine: "ChatStateMachine") -> bool:
    """Report whether a message is free to originate the next request."""
    spare_messages = machine.spare_origin_indexes()

    spare_count = len(spare_messages)

    chat_has_spare = spare_count > 0

    return chat_has_spare


def has_request(machine: "ChatStateMachine") -> bool:
    """Report whether the chat holds a request to advance."""
    request_count = len(machine.request_ids)

    chat_has_request = request_count > 0

    return chat_has_request


def has_pending_post(machine: "ChatStateMachine") -> bool:
    """Report whether a post is waiting for the gateway to confirm it."""
    pending_count = len(machine.pending_keys)

    chat_has_pending = pending_count > 0

    return chat_has_pending


def has_free_sender(machine: "ChatStateMachine") -> bool:
    """Report whether anyone who has written could be asked a question."""
    free_senders = machine.free_senders()

    free_count = len(free_senders)

    chat_has_free_sender = free_count > 0

    return chat_has_free_sender


def has_open_question(machine: "ChatStateMachine") -> bool:
    """Report whether any user has a question outstanding."""
    open_count = len(machine.open_users)

    chat_has_open_question = open_count > 0

    return chat_has_open_question


class ChatStateMachine(RuleBasedStateMachine):
    """Drive one ChatState with the chat-level actions a real actor would take."""

    def __init__(self) -> None:
        """Start from an empty chat and an empty account of what should be in it."""
        super().__init__()

        self.chat_id: ChatId = make_chat_id(STATEFUL_CHAT_ID)

        self.state: ChatState = empty(self.chat_id)

        self.step_index = 0

        self.applied_count = 0

        self.message_ids: list[MessageId] = []

        self.message_senders: list[UserId] = []

        self.used_origin_indexes: list[int] = []

        self.request_ids: list[RequestId] = []

        self.request_contexts: list[HistoryContext] = []

        self.request_walks: list[WalkState] = []

        self.request_seqs: list[int] = []

        self.open_users: list[UserId] = []

        self.pending_keys: list[PostKey] = []

        self.expected_attempts: dict[RequestId, int] = {}

    def next_step_base(self) -> dict[str, Any]:
        """Return the base fields of the next event, from the chat's one rising clock."""
        self.step_index = self.step_index + 1

        previous_index = self.step_index - 1

        causation_id: str | None = None

        if previous_index > 0:
            causation_id = f"ev-{previous_index}"

        step_time = HISTORY_START + STEP_INTERVAL * self.step_index

        arguments: dict[str, Any] = {
            "event_id": f"ev-{self.step_index}",
            "chat_id": self.chat_id,
            "at": step_time,
            "causation_id": causation_id,
        }

        return arguments

    def apply_event(self, event: Event) -> None:
        """Apply one event to the state under test and count it."""
        next_state = self.state.apply(event)

        assert next_state.version == self.state.version + 1

        self.applied_count = self.applied_count + 1

        self.state = next_state

    def spare_origin_indexes(self) -> list[int]:
        """Return the messages that may originate the next request.

        A message may originate at most one request, because a request takes its message's seq and
        two requests may not share one. A request may also not take a seq earlier than one already
        created, because the arrival order the fold keeps is sorted by seq and the actor works
        through bursts in order.

        Returns:
            The positions in the message list that are still available as an origin.
        """
        highest_used_seq = -1

        for one_seq in self.request_seqs:
            if one_seq > highest_used_seq:
                highest_used_seq = one_seq

        spare_indexes: list[int] = []

        message_count = len(self.message_ids)

        for one_index in range(message_count):
            if one_index in self.used_origin_indexes:
                continue

            if one_index <= highest_used_seq:
                continue

            spare_indexes.append(one_index)

        return spare_indexes

    def distinct_senders(self) -> list[UserId]:
        """Return everyone who has written to the chat, in first-arrival order."""
        collected: list[UserId] = []

        for one_sender in self.message_senders:
            if one_sender in collected:
                continue

            collected.append(one_sender)

        return collected

    def free_senders(self) -> list[UserId]:
        """Return everyone who has written and has no question outstanding."""
        free_users: list[UserId] = []

        known_senders = self.distinct_senders()

        for one_sender in known_senders:
            if one_sender in self.open_users:
                continue

            free_users.append(one_sender)

        return free_users

    def build_spec(self) -> RequestSpec:
        """Return the one spec this machine's requests ask for."""
        arguments: dict[str, Any] = {
            "question": "what is the price of NVDA",
            "tickers": ("NVDA",),
            "as_of": HISTORY_START,
            "cost_class": "quick",
        }

        spec = RequestSpec(**arguments)

        return spec

    @rule(sender_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def ingest_message(self, sender_choice: int) -> None:
        """Deliver the one message the chat is next expecting."""
        sender_index = sender_choice % STATEFUL_USER_COUNT

        sender = make_user_id(STATEFUL_USER_VALUES[sender_index])

        message_seq = len(self.message_ids)

        message_id = make_message_id(f"m-{message_seq}")

        arguments = self.next_step_base()

        message_arguments: dict[str, Any] = {
            "message_id": message_id,
            "chat_id": self.chat_id,
            "sender": sender,
            "text": "what is the price of NVDA",
            "reply_to": None,
            "received_at": arguments["at"],
            "seq": message_seq,
        }

        message = ChatMessage(**message_arguments)

        arguments["type"] = "MessageReceived"

        arguments["message"] = message

        event = MessageReceived(**arguments)

        self.apply_event(event)

        self.message_ids.append(message_id)

        self.message_senders.append(sender)

    @precondition(has_messages)
    @rule(user_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def collect_burst(self, user_choice: int) -> None:
        """Close a debounce window over the first message of the chat."""
        known_senders = self.distinct_senders()

        sender_index = user_choice % len(known_senders)

        arguments = self.next_step_base()

        arguments["type"] = "BurstCollected"

        arguments["user_id"] = known_senders[sender_index]

        arguments["message_ids"] = (self.message_ids[0],)

        event = BurstCollected(**arguments)

        self.apply_event(event)

    @precondition(has_messages)
    @rule()
    def decide_intake(self) -> None:
        """Record what intake concluded about the first message of the chat."""
        decision_arguments: dict[str, Any] = {
            "kind": "new",
            "target_request_id": None,
            "standalone_question": "what is the price of NVDA",
            "tickers": ("NVDA",),
            "depends_on": frozenset(),
            "cost_class": "quick",
            "confidence": "high",
        }

        decision = IntakeDecision(**decision_arguments)

        arguments = self.next_step_base()

        arguments["type"] = "IntakeDecided"

        arguments["message_ids"] = (self.message_ids[0],)

        arguments["decision"] = decision

        arguments["source"] = "rule"

        arguments["model_call_id"] = None

        event = IntakeDecided(**arguments)

        self.apply_event(event)

    @precondition(has_messages)
    @rule(message_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def ignore_chatter(self, message_choice: int) -> None:
        """Record the bot staying quiet about one message."""
        message_index = message_choice % len(self.message_ids)

        arguments = self.next_step_base()

        arguments["type"] = "ChatterIgnored"

        arguments["message_id"] = self.message_ids[message_index]

        event = ChatterIgnored(**arguments)

        self.apply_event(event)

    @precondition(has_spare_origin)
    @rule(
        origin_choice=st.integers(min_value=0, max_value=MAX_CHOICE),
        dependency_choice=st.integers(min_value=0, max_value=MAX_DEPENDENCIES),
    )
    def create_request(self, origin_choice: int, dependency_choice: int) -> None:
        """Create a request from a message that arrived and has originated nothing yet."""
        spare_indexes = self.spare_origin_indexes()

        chosen_position = origin_choice % len(spare_indexes)

        origin_index = spare_indexes[chosen_position]

        origin_message_id = self.message_ids[origin_index]

        requester = self.message_senders[origin_index]

        dependency_count = dependency_choice

        available_count = len(self.request_ids)

        if dependency_count > available_count:
            dependency_count = available_count

        dependency_ids: list[RequestId] = []

        for one_position in range(dependency_count):
            dependency_ids.append(self.request_ids[one_position])

        depends_on = frozenset(dependency_ids)

        initial_state = RequestState.QUEUED

        if dependency_count > 0:
            initial_state = RequestState.WAITING

        arguments = self.next_step_base()

        request_id = make_request_id(f"r-{self.step_index}")

        worker_id = make_worker_id(f"w-{self.step_index}")

        request_arguments: dict[str, Any] = {
            "request_id": request_id,
            "chat_id": self.chat_id,
            "requester": requester,
            "origin_message_id": origin_message_id,
            "seq": origin_index,
            "revision": 1,
            "spec": self.build_spec(),
            "state": initial_state,
            "depends_on": depends_on,
            "replaces": None,
            "posted_revision": None,
        }

        request = Request(**request_arguments)

        arguments["type"] = "RequestCreated"

        arguments["request"] = request

        event = RequestCreated(**arguments)

        self.apply_event(event)

        context = HistoryContext(
            chat_id=self.chat_id,
            request_id=request_id,
            requester=requester,
            origin_message_id=origin_message_id,
            worker_id=worker_id,
        )

        walk = WalkState(state=initial_state, revision=1, posted_revision=None)

        self.request_ids.append(request_id)

        self.request_contexts.append(context)

        self.request_walks.append(walk)

        self.request_seqs.append(origin_index)

        self.used_origin_indexes.append(origin_index)

    @precondition(has_request)
    @rule(drawn=st.data(), request_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def advance_request(self, drawn: DataObject, request_choice: int) -> None:
        """Take one legal request-level step for one of the chat's requests.

        The token is drawn from the weighted table rather than uniformly. Carrying a request from
        QUEUED to POSTED takes four particular steps in a row, so under a uniform draw the machine
        reached neither READY nor POSTED in 14,460 observations and the posted_revision invariant
        compared False with False every time.
        """
        request_index = request_choice % len(self.request_ids)

        context = self.request_contexts[request_index]

        walk = self.request_walks[request_index]

        available_tokens = chat_request_step_tokens(walk.state, walk.revision)

        weighted_choices = weighted_tokens(available_tokens, CHAT_REQUEST_STEP_WEIGHTS)

        token_choices = st.sampled_from(weighted_choices)

        token = drawn.draw(token_choices)

        draw_function = cast(st.DrawFn, drawn.draw)

        self.step_index = self.step_index + 1

        token_is_stale_retry = token == STALE_WORKER_FAILED_RETRY

        token_is_stale_final = token == STALE_WORKER_FAILED_FINAL

        token_is_stale = token_is_stale_retry or token_is_stale_final

        token_is_unchanged = token in UNCHANGED_STEP_TOKENS

        if token_is_stale:
            event, next_walk = draw_stale_worker_failed(
                draw_function, context, walk, self.step_index, token_is_stale_retry
            )

        elif token_is_unchanged:
            event = draw_unchanged_step(draw_function, context, walk, self.step_index, token)

            next_walk = walk

        else:
            event, next_walk = draw_progress_step(
                draw_function, context, walk, self.step_index, token
            )

        self.apply_event(event)

        self.request_walks[request_index] = next_walk

        if isinstance(event, PostIntended):
            self.pending_keys.append(event.post_key)

        if isinstance(event, WorkerStarted):
            request_id = self.request_ids[request_index]

            previous_attempts = self.expected_attempts.get(request_id, 0)

            self.expected_attempts[request_id] = previous_attempts + 1

    @precondition(has_pending_post)
    @rule(key_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def confirm_post(self, key_choice: int) -> None:
        """Let the gateway confirm one post that is really pending."""
        key_index = key_choice % len(self.pending_keys)

        post_key = self.pending_keys[key_index]

        arguments = self.next_step_base()

        arguments["type"] = "PostConfirmed"

        arguments["post_key"] = post_key

        arguments["platform_message_id"] = make_message_id(f"bot-{self.step_index}")

        event = PostConfirmed(**arguments)

        self.apply_event(event)

        self.pending_keys.remove(post_key)

    @precondition(has_free_sender)
    @rule(user_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def ask_clarification(self, user_choice: int) -> None:
        """Put a clarifying question to someone who has none outstanding."""
        free_users = self.free_senders()

        user_index = user_choice % len(free_users)

        user_id = free_users[user_index]

        arguments = self.next_step_base()

        arguments["type"] = "ClarificationAsked"

        arguments["user_id"] = user_id

        arguments["request_id"] = None

        arguments["message_ids"] = (self.message_ids[0],)

        arguments["question"] = "which five years did you mean"

        arguments["expires_at"] = arguments["at"] + STEP_INTERVAL * CLARIFICATION_SECONDS

        event = ClarificationAsked(**arguments)

        self.apply_event(event)

        self.open_users.append(user_id)

    @precondition(has_open_question)
    @rule(user_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def answer_clarification(self, user_choice: int) -> None:
        """Answer a question that is really outstanding."""
        user_index = user_choice % len(self.open_users)

        user_id = self.open_users[user_index]

        arguments = self.next_step_base()

        arguments["type"] = "ClarificationAnswered"

        arguments["user_id"] = user_id

        arguments["answer_message_id"] = self.message_ids[0]

        event = ClarificationAnswered(**arguments)

        self.apply_event(event)

        self.open_users.remove(user_id)

    @precondition(has_open_question)
    @rule(user_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def expire_clarification(self, user_choice: int) -> None:
        """Time out a question that is really outstanding."""
        user_index = user_choice % len(self.open_users)

        user_id = self.open_users[user_index]

        arguments = self.next_step_base()

        arguments["type"] = "ClarificationExpired"

        arguments["user_id"] = user_id

        event = ClarificationExpired(**arguments)

        self.apply_event(event)

        self.open_users.remove(user_id)

    @invariant()
    def the_version_counts_the_events_applied(self) -> None:
        """The version is the number of events the fold has taken, and nothing else."""
        assert self.state.version == self.applied_count

    @invariant()
    def the_next_seq_counts_the_messages(self) -> None:
        """The chat expects exactly as many seqs as it has messages."""
        assert self.state.next_seq == len(self.state.messages)

        assert self.state.next_seq == len(self.message_ids)

    @invariant()
    def every_request_is_in_a_state_the_domain_defines(self) -> None:
        """Every request holds a real state, and a posted revision exactly when it is POSTED."""
        for one_request in self.state.requests.values():
            assert one_request.state in VALID_REQUEST_STATES

            posted_revision_is_set = one_request.posted_revision is not None

            state_is_posted = one_request.state == RequestState.POSTED

            assert posted_revision_is_set == state_is_posted

    @invariant()
    def no_post_key_is_pending_and_confirmed_at_once(self) -> None:
        """A post is either still out or already confirmed, never both."""
        for one_key in self.state.pending_posts:
            assert one_key not in self.state.confirmed_posts

        for one_key in self.state.confirmed_posts:
            assert one_key not in self.state.pending_posts

    @invariant()
    def at_most_one_question_is_open_per_user(self) -> None:
        """Each user has at most one question outstanding, and the fold agrees which."""
        open_users = sorted(self.state.open_questions)

        expected_users = sorted(self.open_users)

        assert open_users == expected_users

        assert len(self.state.open_questions) <= STATEFUL_USER_COUNT

    @invariant()
    def the_arrival_order_is_sorted_by_seq(self) -> None:
        """The arrival order holds every request exactly once, in rising seq order."""
        assert len(self.state.request_order) == len(self.state.requests)

        previous_seq = -1

        for one_id in self.state.request_order:
            assert one_id in self.state.requests

            one_seq = self.state.requests[one_id].seq

            assert one_seq > previous_seq

            previous_seq = one_seq

    @invariant()
    def the_bot_messages_agree_with_the_confirmed_posts(self) -> None:
        """Every platform id the chat remembers points back at the post it came from.

        The count is a bound rather than an equality because a reaction is confirmed against the
        id of the message it reacted to, which belongs to a person, so a reaction reaches
        confirmed_posts without reaching bot_messages.
        """
        assert len(self.state.bot_messages) <= len(self.state.confirmed_posts)

        for one_message_id, one_key in self.state.bot_messages.items():
            assert self.state.confirmed_posts[one_key] == one_message_id

    @invariant()
    def the_attempt_counts_match_the_worker_starts(self) -> None:
        """Each request's attempt count is the number of workers it has been given."""
        assert self.state.attempts == self.expected_attempts


TestChatStateMachine = ChatStateMachine.TestCase
