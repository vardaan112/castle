"""A Hypothesis state machine that drives ChatState with legal actions only.

The rules below are a second, independent statement of the chat-level rules: each one decides for
itself which event to raise and with what, rather than borrowing the generator in
``tests/histories.py``, so a mistake in that module's rule table cannot hide a matching mistake
here. What it does share is ``tests/builders.py``, which only names each event type's fields and
chooses nothing, so the two statements of the rules stay two. The request-level steps are the one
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
from chatagent.domain.events import (
    Event,
    PostIntended,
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
from chatagent.domain.requests import TERMINAL_STATES, RequestSpec, RequestState
from tests.builders import (
    make_burst_collected,
    make_chat_message,
    make_chatter_ignored,
    make_clarification_answered,
    make_clarification_asked,
    make_clarification_expired,
    make_intake_decided,
    make_intake_decision,
    make_message_received,
    make_post_confirmed,
    make_request,
    make_request_created,
    make_request_spec,
)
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
from tests.histories import (
    UNBLOCK as UNBLOCK_TOKEN,
)

STATEFUL_CHAT_ID = "stateful-chat"

STATEFUL_USER_VALUES = ["alice", "bob", "carol"]

STATEFUL_USER_COUNT = len(STATEFUL_USER_VALUES)

MAX_CHOICE = 1000

MAX_DEPENDENCIES = 2

CLARIFICATION_SECONDS = 30

FINISHED_REQUEST_STATES: list[RequestState] = [
    RequestState.POSTED,
    RequestState.CANCELLED,
    RequestState.FAILED,
]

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

        self.request_dependencies: list[frozenset[RequestId]] = []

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

        A message may originate at most one request, because a request takes its message's seq
        and two requests may not share one. That is the only rule. Part 1.5 also refused any
        message below the highest seq already used, which meant this machine created requests in
        rising seq order for its whole run: across 9,148 observations the fold's sort never
        reordered anything and deleting the sort left this file green. Intake is a separate task
        per burst, so the real system has no such rule either.

        Returns:
            The positions in the message list that are still available as an origin.
        """
        spare_indexes: list[int] = []

        message_count = len(self.message_ids)

        for one_index in range(message_count):
            if one_index in self.used_origin_indexes:
                continue

            spare_indexes.append(one_index)

        return spare_indexes

    def live_dependency_indexes(self, origin_index: int) -> list[int]:
        """Return the requests a new request at one arrival position may wait for.

        A dependency must exist, must not have finished, and must have arrived strictly earlier,
        which is what the fold requires of a created request.

        Args:
            origin_index: The arrival position the new request takes from its origin message.

        Returns:
            The positions in this machine's own request list that may be depended on.
        """
        available_indexes: list[int] = []

        request_count = len(self.request_ids)

        for one_index in range(request_count):
            one_walk = self.request_walks[one_index]

            request_is_finished = one_walk.state in FINISHED_REQUEST_STATES

            if request_is_finished:
                continue

            if self.request_seqs[one_index] >= origin_index:
                continue

            available_indexes.append(one_index)

        return available_indexes

    def expected_arrival_order(self) -> list[RequestId]:
        """Return the arrival order this machine's own record says the fold must hold.

        The machine remembers the order it *created* requests in, which is no longer the order
        they arrived in, so this sorts its record by seq. An invariant that compared against the
        creation order would pass whether or not the fold sorted.

        There is no tie-break, because the fold refuses a request at a seq another request
        already holds, so seq is a key over the chat's requests and sorting by it is a total
        order. Part 1.6 broke a tie by creation position here, which stated an order for an input
        the fold now rejects. This is an equality against the whole tuple, so it also subsumes
        the separate rising-seq invariant 1.6 ran beside it: a repeated, missing or misplaced id
        fails here.

        Returns:
            Every request id in the order their origin messages arrived.
        """
        request_id_by_seq: dict[int, RequestId] = {}

        request_count = len(self.request_ids)

        for one_index in range(request_count):
            request_id_by_seq[self.request_seqs[one_index]] = self.request_ids[one_index]

        ordered_seqs = sorted(request_id_by_seq)

        ordered_ids: list[RequestId] = []

        for one_seq in ordered_seqs:
            ordered_ids.append(request_id_by_seq[one_seq])

        return ordered_ids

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
        spec = make_request_spec(
            question="what is the price of NVDA",
            tickers=("NVDA",),
            as_of=HISTORY_START,
            cost_class="quick",
        )

        return spec

    @rule(sender_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def ingest_message(self, sender_choice: int) -> None:
        """Deliver the one message the chat is next expecting."""
        sender_index = sender_choice % STATEFUL_USER_COUNT

        sender = make_user_id(STATEFUL_USER_VALUES[sender_index])

        message_seq = len(self.message_ids)

        message_id = make_message_id(f"m-{message_seq}")

        arguments = self.next_step_base()

        message = make_chat_message(
            message_id=message_id,
            chat_id=self.chat_id,
            sender=sender,
            text="what is the price of NVDA",
            reply_to=None,
            received_at=arguments["at"],
            seq=message_seq,
        )

        event = make_message_received(**arguments, message=message)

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

        event = make_burst_collected(
            **arguments,
            user_id=known_senders[sender_index],
            message_ids=(self.message_ids[0],),
        )

        self.apply_event(event)

    @precondition(has_messages)
    @rule()
    def decide_intake(self) -> None:
        """Record what intake concluded about the first message of the chat."""
        decision = make_intake_decision(
            kind="new",
            target_request_id=None,
            standalone_question="what is the price of NVDA",
            tickers=("NVDA",),
            depends_on=frozenset(),
            cost_class="quick",
            confidence="high",
        )

        arguments = self.next_step_base()

        event = make_intake_decided(
            **arguments,
            message_ids=(self.message_ids[0],),
            decision=decision,
            source="rule",
            model_call_id=None,
        )

        self.apply_event(event)

    @precondition(has_messages)
    @rule(message_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def ignore_chatter(self, message_choice: int) -> None:
        """Record the bot staying quiet about one message."""
        message_index = message_choice % len(self.message_ids)

        arguments = self.next_step_base()

        event = make_chatter_ignored(**arguments, message_id=self.message_ids[message_index])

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

        available_indexes = self.live_dependency_indexes(origin_index)

        dependency_count = dependency_choice

        available_count = len(available_indexes)

        if dependency_count > available_count:
            dependency_count = available_count

        dependency_ids: list[RequestId] = []

        for one_position in range(dependency_count):
            chosen_index = available_indexes[one_position]

            dependency_ids.append(self.request_ids[chosen_index])

        depends_on = frozenset(dependency_ids)

        initial_state = RequestState.QUEUED

        if dependency_count > 0:
            initial_state = RequestState.WAITING

        arguments = self.next_step_base()

        request_id = make_request_id(f"r-{self.step_index}")

        worker_id = make_worker_id(f"w-{self.step_index}")

        request = make_request(
            request_id=request_id,
            chat_id=self.chat_id,
            requester=requester,
            origin_message_id=origin_message_id,
            seq=origin_index,
            revision=1,
            spec=self.build_spec(),
            state=initial_state,
            depends_on=depends_on,
            replaces=None,
            posted_revision=None,
            active_workers=frozenset(),
        )

        event = make_request_created(**arguments, request=request)

        self.request_dependencies.append(depends_on)

        self.apply_event(event)

        context = HistoryContext(
            chat_id=self.chat_id,
            request_id=request_id,
            requester=requester,
            origin_message_id=origin_message_id,
            worker_id=worker_id,
        )

        walk = WalkState(state=initial_state, revision=1, posted_revision=None, active_workers=())

        self.request_ids.append(request_id)

        self.request_contexts.append(context)

        self.request_walks.append(walk)

        self.request_seqs.append(origin_index)

        self.used_origin_indexes.append(origin_index)

    def every_dependency_has_finished(self, request_index: int) -> bool:
        """Report whether every request the chosen one waits on has reached a terminal state."""
        dependencies = self.request_dependencies[request_index]

        for one_index in range(len(self.request_ids)):
            one_id = self.request_ids[one_index]

            dependency_is_named = one_id in dependencies

            if not dependency_is_named:
                continue

            one_walk = self.request_walks[one_index]

            dependency_has_finished = one_walk.state in TERMINAL_STATES

            if not dependency_has_finished:
                return False

        return True

    def tokens_this_chat_allows(self, request_index: int, offered: list[str]) -> list[str]:
        """Return the offered steps with the unblock withheld while a dependency is still live.

        The fold refuses a RequestUnblocked whose dependencies have not all finished, which is the
        condition the spec writes for the move. One request's own token list cannot apply it,
        because it sees one request; this machine holds them all.
        """
        unblock_is_offered = UNBLOCK_TOKEN in offered

        if not unblock_is_offered:
            return offered

        dependencies_have_finished = self.every_dependency_has_finished(request_index)

        if dependencies_have_finished:
            return offered

        allowed_tokens: list[str] = []

        for one_token in offered:
            if one_token != UNBLOCK_TOKEN:
                allowed_tokens.append(one_token)

        return allowed_tokens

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

        offered_tokens = chat_request_step_tokens(walk)

        available_tokens = self.tokens_this_chat_allows(request_index, offered_tokens)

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

        platform_message_id = make_message_id(f"bot-{self.step_index}")

        event = make_post_confirmed(
            **arguments,
            post_key=post_key,
            platform_message_id=platform_message_id,
        )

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

        expires_at = arguments["at"] + STEP_INTERVAL * CLARIFICATION_SECONDS

        event = make_clarification_asked(
            **arguments,
            user_id=user_id,
            request_id=None,
            message_ids=(self.message_ids[0],),
            question="which five years did you mean",
            about="question",
            model_call_id=None,
            expires_at=expires_at,
            candidates=(),
        )

        self.apply_event(event)

        self.open_users.append(user_id)

    @precondition(has_open_question)
    @rule(user_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def answer_clarification(self, user_choice: int) -> None:
        """Answer a question that is really outstanding."""
        user_index = user_choice % len(self.open_users)

        user_id = self.open_users[user_index]

        arguments = self.next_step_base()

        event = make_clarification_answered(
            **arguments,
            user_id=user_id,
            answer_message_id=self.message_ids[0],
            cancel_targets=(),
            chosen_by=None,
            model_call_id=None,
        )

        self.apply_event(event)

        self.open_users.remove(user_id)

    @precondition(has_open_question)
    @rule(user_choice=st.integers(min_value=0, max_value=MAX_CHOICE))
    def expire_clarification(self, user_choice: int) -> None:
        """Time out a question that is really outstanding."""
        user_index = user_choice % len(self.open_users)

        user_id = self.open_users[user_index]

        arguments = self.next_step_base()

        event = make_clarification_expired(**arguments, user_id=user_id)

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
    def the_arrival_order_is_the_one_this_machine_expects(self) -> None:
        """The order is the machine's own record sorted by seq, and holds every request once.

        Part 1.6 ran a second invariant beside this one asserting the order was *strictly*
        rising, which was a statement that no two requests share a seq at a time when no rule
        said so. B1 makes a shared seq a ``StateError``, so the claim belongs to the rule and is
        pinned where the rule is; and this equality against the machine's own tuple already
        catches every reordering, repeat and omission the rising check could, because the
        machine's record holds each request once at its own seq.
        """
        folded_order = list(self.state.request_order)

        expected_order = self.expected_arrival_order()

        assert folded_order == expected_order

        assert len(self.state.request_order) == len(self.state.requests)

    @invariant()
    def every_post_key_the_chat_has_seen_says_which_request_it_answered(self) -> None:
        """``post_requests`` covers every key, pending or confirmed, and loses none of them.

        The mapping is written when a post is intended and kept when it is confirmed, so it has
        to grow to hold both sets at once and never shrink. A fold that dropped the entry on
        confirmation would keep every other claim in this file true.
        """
        for one_key in self.state.pending_posts:
            assert one_key in self.state.post_requests

        for one_key in self.state.confirmed_posts:
            assert one_key in self.state.post_requests

        pending_count = len(self.state.pending_posts)

        confirmed_count = len(self.state.confirmed_posts)

        assert len(self.state.post_requests) == pending_count + confirmed_count

    @invariant()
    def only_a_running_request_tracks_a_worker(self) -> None:
        """A worker is live only while the request is running, and the walk agrees which."""
        request_count = len(self.request_ids)

        for one_index in range(request_count):
            one_id = self.request_ids[one_index]

            folded_request = self.state.requests[one_id]

            expected_workers = frozenset(self.request_walks[one_index].active_workers)

            assert folded_request.active_workers == expected_workers

            worker_count = len(folded_request.active_workers)

            if worker_count > 0:
                assert folded_request.state == RequestState.RUNNING

    @invariant()
    def a_result_is_held_for_exactly_the_requests_that_are_ready(self) -> None:
        """``results`` holds an answer for every READY request and for no other.

        The fold keeps the two indexes in step from ``empty`` onwards, which is what makes the
        unguarded removal in ``_results_after`` safe, so the claim is worth checking after every
        single step rather than only at the end of a history.
        """
        ready_ids: list[RequestId] = []

        for one_id, one_request in self.state.requests.items():
            if one_request.state == RequestState.READY:
                ready_ids.append(one_id)

        assert sorted(self.state.results) == sorted(ready_ids)

        for one_id, one_result in self.state.results.items():
            assert one_result.request_id == one_id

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
