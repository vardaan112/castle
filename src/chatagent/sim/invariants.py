"""Spec section 11's nine invariants, plus one house rule, over a scenario's finished log.

Seven of the ten read the log alone, folding it one event at a time so that a question about "the
state at the time this post was decided" has an answer. The other three are about where the chat
*ended*, so they take the state the actor finished with: invariant 6 asks whether every message
and every request reached an outcome, invariant 7 compares a rebuild against that state, and
invariant 9 reads the requests as well as the posts.

The tenth check, ``check_no_post_was_refused_and_confirmed``, is not one of the spec's nine: it is
this system's own rule that a post key ends either confirmed or refused and never both.

One of the nine is read wider than its one-line wording. Invariant 1 is checked on intentions as
well as confirmations, which is the stronger half: a key confirmed twice is a duplicate in the
chat, and a key *intended* twice is the decision that would have produced one.

Each check is a named public function rather than a step inside one, so a test can aim at the one
invariant it means: several of them fold the log, and a tampered log reaches the fold's own refusal
before it reaches the check the tampering was aimed at.

Invariant 6 is read as written and left strict: a request reaches POSTED when its answer is
*intended*, so a permanently refused answer still leaves it terminal.
"""

from chatagent.actor.slots import DEFAULT_MAX_WORKERS_PER_CHAT
from chatagent.domain.chat_state import ChatState, empty, fold
from chatagent.domain.events import (
    ChatterIgnored,
    Event,
    PostConfirmed,
    PostFailed,
    PostIntended,
    RequestCancelled,
)
from chatagent.domain.fields import canonical_json
from chatagent.domain.ids import ChatId, MessageId, PostKey, RequestId
from chatagent.domain.messages import OutgoingPost
from chatagent.domain.requests import RequestState, is_terminal

__all__ = [
    "ANSWERING_PARTS",
    "MAX_RUNNING_PER_CHAT",
    "StepWatcher",
    "check_acks_are_in_seq_order",
    "check_answer_revisions",
    "check_chatter_is_silent",
    "check_dependencies_came_first",
    "check_every_question_ended",
    "check_invariants",
    "check_no_key_twice",
    "check_no_post_was_refused_and_confirmed",
    "check_nothing_follows_a_cancel",
    "check_the_fold_reproduces_the_state",
    "check_the_running_cap",
]

ANSWERING_PARTS = ("fast", "full", "status", "apology")
"""The post parts that say something about one request's own progress.

An ack is left out: it says the question arrived, which stays true after a cancel, and it is
released before the chat can know whether the request will survive.
"""

MAX_RUNNING_PER_CHAT = DEFAULT_MAX_WORKERS_PER_CHAT
"""The cap invariant 8 holds a chat to, read from the scheduler rather than written again here."""

NOTHING = 0


ANSWER_PART = "full"

ACK_PART = "ack"


def _is_an_answer(event: Event) -> bool:
    """Report whether one event is a decision to post a full answer.

    Args:
        event: The event to judge.

    Returns:
        True for a ``PostIntended`` whose part is the full answer.
    """
    if not isinstance(event, PostIntended):
        return False

    event_is_an_answer = event.part == ANSWER_PART

    return event_is_an_answer


def _is_an_ack(event: Event) -> bool:
    """Report whether one event is a decision to react to a question.

    Args:
        event: The event to judge.

    Returns:
        True for a ``PostIntended`` whose part is the ack.
    """
    if not isinstance(event, PostIntended):
        return False

    event_is_an_ack = event.part == ACK_PART

    return event_is_an_ack


def _answers_a_request(event: PostIntended) -> bool:
    """Report whether one intended post is about a request's own progress.

    Args:
        event: The intention to judge.

    Returns:
        True for a status line, a fast take, a full answer or an apology.
    """
    part_answers = event.part in ANSWERING_PARTS

    return part_answers


def check_no_key_twice(events: tuple[Event, ...]) -> None:
    """Invariant 1: no post key is intended twice, confirmed twice, or confirmed unintended.

    Args:
        events: The whole log, in version order.

    Raises:
        AssertionError: If a key was decided or confirmed more than once.
    """
    intended_keys: list[PostKey] = []

    confirmed_keys: list[PostKey] = []

    for one_event in events:
        if isinstance(one_event, PostIntended):
            assert one_event.post_key not in intended_keys, (
                f"invariant 1: post key {one_event.post_key} was intended twice"
            )

            intended_keys.append(one_event.post_key)

        if isinstance(one_event, PostConfirmed):
            assert one_event.post_key not in confirmed_keys, (
                f"invariant 1: post key {one_event.post_key} was confirmed twice"
            )

            assert one_event.post_key in intended_keys, (
                f"invariant 1: post key {one_event.post_key} was confirmed without being intended"
            )

            confirmed_keys.append(one_event.post_key)


def check_answer_revisions(chat_id: ChatId, events: tuple[Event, ...]) -> None:
    """Invariant 2: an answer carries the revision its request stood at when it was decided.

    Args:
        chat_id: The chat the log belongs to.
        events: The whole log, in version order.

    Raises:
        AssertionError: If an answer was decided at a revision the request had moved off.
    """
    state = empty(chat_id)

    for one_event in events:
        if _is_an_answer(one_event):
            assert isinstance(one_event, PostIntended)

            request_id = one_event.request_id

            assert request_id is not None, "invariant 2: a full answer named no request"

            current = state.requests[request_id].revision

            assert one_event.revision == current, (
                f"invariant 2: the answer for {request_id} was decided at revision "
                f"{one_event.revision} while the request stood at {current}"
            )

        state = state.apply(one_event)


def check_nothing_follows_a_cancel(events: tuple[Event, ...]) -> None:
    """Invariant 3: nothing about a request's progress is decided after it is cancelled.

    Args:
        events: The whole log, in version order.

    Raises:
        AssertionError: If a cancelled request was answered, apologised for or reported on.
    """
    cancelled_ids: list[RequestId] = []

    for one_event in events:
        if isinstance(one_event, RequestCancelled):
            cancelled_ids.append(one_event.request_id)

        if not isinstance(one_event, PostIntended):
            continue

        if not _answers_a_request(one_event):
            continue

        request_id = one_event.request_id

        assert request_id not in cancelled_ids, (
            f"invariant 3: a {one_event.part} post was decided for {request_id} after it was "
            f"cancelled"
        )


def check_dependencies_came_first(chat_id: ChatId, events: tuple[Event, ...]) -> None:
    """Invariant 4: an answer is decided only once every request it depends on has finished.

    Args:
        chat_id: The chat the log belongs to.
        events: The whole log, in version order.

    Raises:
        AssertionError: If an answer went out while a dependency was still live.
    """
    state = empty(chat_id)

    for one_event in events:
        if _is_an_answer(one_event):
            assert isinstance(one_event, PostIntended)

            request_id = one_event.request_id

            assert request_id is not None, "invariant 4: a full answer named no request"

            request = state.requests[request_id]

            for one_dependency_id in request.depends_on:
                dependency = state.requests[one_dependency_id]

                assert is_terminal(dependency.state), (
                    f"invariant 4: {request_id} was answered while its dependency "
                    f"{one_dependency_id} was still {dependency.state.value}"
                )

        state = state.apply(one_event)


def check_acks_are_in_seq_order(chat_id: ChatId, events: tuple[Event, ...]) -> None:
    """Invariant 5: acks are decided in ascending arrival position.

    Args:
        chat_id: The chat the log belongs to.
        events: The whole log, in version order.

    Raises:
        AssertionError: If one request was acked before an earlier request already in the chat.
    """
    state = empty(chat_id)

    highest_acked_seq: int | None = None

    for one_event in events:
        if _is_an_ack(one_event):
            assert isinstance(one_event, PostIntended)

            request_id = one_event.request_id

            assert request_id is not None, "invariant 5: an ack named no request"

            seq = state.requests[request_id].seq

            if highest_acked_seq is not None:
                assert seq > highest_acked_seq, (
                    f"invariant 5: {request_id} at seq {seq} was acked after seq "
                    f"{highest_acked_seq}"
                )

            highest_acked_seq = seq

        state = state.apply(one_event)


def check_every_question_ended(state: ChatState) -> None:
    """Invariant 6: every message was decided by intake, and every request reached an end.

    Args:
        state: The chat as it ended.

    Raises:
        AssertionError: If a message was never classified, or a request was left in the air.
    """
    for one_message_id in state.messages:
        assert one_message_id in state.settled_messages, (
            f"invariant 6: message {one_message_id} was never decided by intake"
        )

    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        assert is_terminal(one_request.state), (
            f"invariant 6: request {one_request_id} ended {one_request.state.value}, so the "
            f"question it answers has no outcome"
        )


def check_the_fold_reproduces_the_state(
    chat_id: ChatId, events: tuple[Event, ...], state: ChatState
) -> None:
    """Invariant 7: folding the log from empty gives back exactly the actor's own state.

    Args:
        chat_id: The chat the log belongs to.
        events: The whole log, in version order.
        state: The state the actor held when the run ended.

    Raises:
        AssertionError: If a rebuild from the log differs from the state that wrote it.
    """
    rebuilt = fold(chat_id, events)

    assert canonical_json(rebuilt) == canonical_json(state), (
        "invariant 7: rebuilding the chat from its own log does not give the state the actor "
        "ended with"
    )


def check_the_running_cap(
    chat_id: ChatId, events: tuple[Event, ...], cap: int = MAX_RUNNING_PER_CHAT
) -> None:
    """Invariant 8: a chat never has more requests RUNNING than the per-chat cap allows.

    Args:
        chat_id: The chat the log belongs to.
        events: The whole log, in version order.
        cap: The limit to hold the chat to, which a test lowers to show the check can fail.

    Raises:
        AssertionError: If the cap was ever exceeded.
    """
    state = empty(chat_id)

    for one_event in events:
        state = state.apply(one_event)

        running_count = NOTHING

        for one_request_id in state.requests:
            if state.requests[one_request_id].state == RequestState.RUNNING:
                running_count = running_count + 1

        assert running_count <= cap, (
            f"invariant 8: {running_count} requests were RUNNING at once, over the cap of {cap}"
        )


def _messages_a_post_quotes(events: tuple[Event, ...]) -> list[MessageId]:
    """Return every message one of the bot's posts replied to or reacted on.

    Args:
        events: The whole log, in version order.

    Returns:
        The quoted and reacted-on message ids.
    """
    quoted: list[MessageId] = []

    for one_event in events:
        if not isinstance(one_event, PostIntended):
            continue

        payload = one_event.payload

        if isinstance(payload, OutgoingPost):
            if payload.reply_to is not None:
                quoted.append(payload.reply_to)

            continue

        quoted.append(payload.message_id)

    return quoted


def check_chatter_is_silent(state: ChatState, events: tuple[Event, ...]) -> None:
    """Invariant 9: a message decided as chatter produces no post of its own.

    Args:
        state: The chat as it ended.
        events: The whole log, in version order.

    Raises:
        AssertionError: If the bot answered, acked or reacted to a chatter message.
    """
    quoted = _messages_a_post_quotes(events)

    for one_event in events:
        if not isinstance(one_event, ChatterIgnored):
            continue

        assert one_event.message_id not in quoted, (
            f"invariant 9: the bot posted about {one_event.message_id}, which it had decided was "
            f"chatter"
        )

        for one_request_id in state.requests:
            one_request = state.requests[one_request_id]

            assert one_request.origin_message_id != one_event.message_id, (
                f"invariant 9: message {one_event.message_id} was chatter and became request "
                f"{one_request_id}"
            )


def check_no_post_was_refused_and_confirmed(events: tuple[Event, ...]) -> None:
    """Hold a key to one ending: refused for good, or confirmed, never both.

    Args:
        events: The whole log, in version order.

    Raises:
        AssertionError: If one key was both confirmed and given up on.
    """
    refused_keys: list[PostKey] = []

    confirmed_keys: list[PostKey] = []

    for one_event in events:
        if isinstance(one_event, PostFailed):
            refused_keys.append(one_event.post_key)

        if isinstance(one_event, PostConfirmed):
            confirmed_keys.append(one_event.post_key)

    for one_key in refused_keys:
        assert one_key not in confirmed_keys, (
            f"post key {one_key} was both confirmed and given up on"
        )


def check_invariants(chat_id: ChatId, events: tuple[Event, ...], state: ChatState) -> None:
    """Check every invariant of spec section 11 over one finished run.

    Args:
        chat_id: The chat the log belongs to.
        events: The whole log, in version order.
        state: The state the actor held when the run ended.

    Raises:
        AssertionError: Naming the invariant that failed and what it saw.
    """
    check_no_key_twice(events)

    check_answer_revisions(chat_id, events)

    check_nothing_follows_a_cancel(events)

    check_dependencies_came_first(chat_id, events)

    check_acks_are_in_seq_order(chat_id, events)

    check_every_question_ended(state)

    check_the_fold_reproduces_the_state(chat_id, events, state)

    check_the_running_cap(chat_id, events)

    check_chatter_is_silent(state, events)

    check_no_post_was_refused_and_confirmed(events)


class StepWatcher:
    """Checks every invariant after every step, applying each event exactly once.

    ``check_invariants`` is written for a finished run: four of its checks walk the log rebuilding
    the intermediate state they need, and a fifth folds it whole. Calling it after every step
    therefore folds the log five times per step, which is quadratic in the log and was measured at
    962 ms per seed, 96% of a profiled simulation.

    This carries the fold forward instead. Each event is applied once over the whole run, so the
    expensive part is linear, and the fold-reproduction check becomes a comparison against a state
    this object already holds rather than a rebuild.

    The cheap checks are still run over the whole log each step. They are scans with no ``apply``
    in them, measured together at under a fifth of a millisecond on a 246-event log, so making
    them incremental would be work spent where there is nothing to win.

    ``observe`` is safe to call at any moment, including with work in flight. That is deliberate and
    it is the reason the simulation is worth running: an earlier version of the driver settled each
    message to complete quiet before checking, which looked tidy and meant **no two requests ever
    overlapped**. Measured, peak concurrent workers over a whole chaotic run was one. The one
    invariant that genuinely needs a drained chat lives in ``finish``.
    """

    def __init__(self, chat_id: ChatId) -> None:
        """Start watching one chat from its empty state.

        Args:
            chat_id: The chat whose log this will follow.
        """
        self._chat_id = chat_id

        self._state = empty(chat_id)

        self._cursor = 0

        self._highest_acked_seq: int | None = None

    @property
    def events_seen(self) -> int:
        """How many events this watcher has already applied.

        Returns:
            The cursor.
        """
        return self._cursor

    def observe(
        self, events: tuple[Event, ...], state: ChatState, cap: int = MAX_RUNNING_PER_CHAT
    ) -> None:
        """Check every invariant over a log that has grown since the last call.

        Args:
            events: The whole log, in version order. Only what is new is applied.
            state: The state the actor holds now, which the carried fold must equal.
            cap: The per-chat running limit to hold the chat to.

        Raises:
            AssertionError: Naming the invariant that failed and what it saw.
            ValueError: If the log got shorter, which an append-only store cannot do.
        """
        log_shrank = len(events) < self._cursor

        if log_shrank:
            shrink_message = (
                f"the log went from {self._cursor} events to {len(events)}: "
                f"an appended log cannot shrink, so this watcher is reading another chat's log"
            )

            raise ValueError(shrink_message)

        for one_index in range(self._cursor, len(events)):
            one_event = events[one_index]

            self._check_before_applying(one_event)

            self._state = self._state.apply(one_event)

            self._check_after_applying(cap)

        self._cursor = len(events)

        check_no_key_twice(events)

        check_nothing_follows_a_cancel(events)

        check_chatter_is_silent(state, events)

        check_no_post_was_refused_and_confirmed(events)

        assert canonical_json(self._state) == canonical_json(state), (
            f"invariant 7: folding {self._chat_id}'s log gave a different state from the actor's"
        )

    def finish(self, events: tuple[Event, ...], state: ChatState) -> None:
        """Check the invariants that only hold once a chat has nothing left to do.

        ``check_every_question_ended`` asserts that every message was decided and every request
        reached an end. That is false while work is in flight, and work being in flight is the
        whole point of the simulation, so it cannot be checked per step. It is checked here, after
        the run has drained.

        Args:
            events: The whole log, in version order.
            state: The state the actor ended with.

        Raises:
            AssertionError: Naming the invariant that failed.
        """
        self.observe(events, state)

        check_every_question_ended(state)

    def _check_before_applying(self, event: Event) -> None:
        """Check the invariants that read the state as it stood before one event.

        Args:
            event: The event about to be applied.

        Raises:
            AssertionError: Naming the invariant that failed.
        """
        if _is_an_answer(event):
            assert isinstance(event, PostIntended)

            request_id = event.request_id

            assert request_id is not None, "invariant 2: a full answer named no request"

            current = self._state.requests[request_id].revision

            assert event.revision == current, (
                f"invariant 2: the answer for {request_id} was decided at revision "
                f"{event.revision} while the request stood at {current}"
            )

            request = self._state.requests[request_id]

            for one_dependency_id in request.depends_on:
                dependency = self._state.requests[one_dependency_id]

                assert is_terminal(dependency.state), (
                    f"invariant 4: {request_id} was answered while its dependency "
                    f"{one_dependency_id} was still {dependency.state.value}"
                )

        if _is_an_ack(event):
            assert isinstance(event, PostIntended)

            ack_request_id = event.request_id

            assert ack_request_id is not None, "invariant 5: an ack named no request"

            seq = self._state.requests[ack_request_id].seq

            if self._highest_acked_seq is not None:
                assert seq > self._highest_acked_seq, (
                    f"invariant 5: {ack_request_id} at seq {seq} was acked after seq "
                    f"{self._highest_acked_seq}"
                )

            self._highest_acked_seq = seq

    def _check_after_applying(self, cap: int) -> None:
        """Check the invariants that read the state as it stands after one event.

        Args:
            cap: The per-chat running limit.

        Raises:
            AssertionError: If the cap was exceeded.
        """
        running_count = NOTHING

        for one_request_id in self._state.requests:
            if self._state.requests[one_request_id].state == RequestState.RUNNING:
                running_count = running_count + 1

        assert running_count <= cap, (
            f"invariant 8: {running_count} requests were RUNNING at once, over the cap of {cap}"
        )
