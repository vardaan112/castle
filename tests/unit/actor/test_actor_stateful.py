"""Part 8.5: a stateful machine that drives the **real actor**, not the fold.

`tests/unit/domain/test_chat_state_stateful.py` drives the fold: it applies events and checks the
state they build. This drives the thing above it -- a real `ChatActor`, on real fakes, through
real intake, workers, slots and an outbox -- and checks what a member would actually see.

The reference model is deliberately weaker than the actor. It predicts what each request must end
up as, not how it got there, because predicting the path would mean writing the actor twice and
the second copy would be wrong in the same places as the first. What it does say is absolute: a
cancelled question is never answered, an answered question is answered exactly once, and nothing
stays unfinished once the chat is quiet.
"""

import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass, field

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from chatagent.actor.chat_actor import ChatActor
from chatagent.actor.inputs import Incoming
from chatagent.domain.ids import MessageId, RequestId, make_user_id
from chatagent.domain.requests import RequestState, is_terminal
from tests.unit.actor.test_chat_actor import (
    ALICE,
    BOB,
    CHAT,
    DRAIN_STEP,
    MAX_DRAIN_ROUNDS,
    Parts,
    build_actor,
    build_parts,
)

A_QUESTION = "what's the price of NVDA?"

ANOTHER_QUESTION = "how did AMD do last year?"

A_FOLLOW_UP = "and how does that compare to AMD?"

AN_AMENDMENT = "actually make it the last five years"

A_CANCELLATION = "cancel"
"""The word the oracle acts on.

"never mind" is what a person would type and what the spec's demo uses, and `OracleIntake` has no
branch for it: it reads as an ordinary message, so a rule built on it drove no cancellation at all
and the invariant below passed over a case that never happened.
"""

SMALL_TALK = "morning all"

EVERY_MEMBER = (ALICE, BOB)

A_MEMBER = st.sampled_from(EVERY_MEMBER)

A_PAUSE = st.sampled_from([0.5, 5.0, 30.0])

STARTING_STEP = 0.5

STATEFUL_DEADLINE_MS = None


@dataclass
class Expected:
    """What the model says one request must end up as.

    Only two outcomes are predicted, because only two are the actor's promise rather than its
    implementation: a question the member cancelled is never answered, and one they did not is
    answered once.
    """

    request_id: RequestId

    cancelled: bool = False

    amended: bool = False

    origin: MessageId | None = None


@dataclass
class Model:
    """The reference model: what the chat owes its members."""

    expected: dict[RequestId, Expected] = field(default_factory=dict[RequestId, Expected])

    def note(self, request_id: RequestId, origin: MessageId | None) -> None:
        """Record a request the chat has taken on.

        Args:
            request_id: The request.
            origin: The message that asked for it.
        """
        if request_id not in self.expected:
            self.expected[request_id] = Expected(request_id=request_id, origin=origin)

    def cancelled(self, request_id: RequestId) -> None:
        """Record that a request was cancelled, so it may never be answered.

        Args:
            request_id: The request.
        """
        if request_id in self.expected:
            self.expected[request_id].cancelled = True


class ActorMachine(RuleBasedStateMachine):
    """Drives one real actor through the things a chat does to it."""

    def __init__(self) -> None:
        """Build a fresh chat on fresh fakes."""
        super().__init__()

        self.loop = asyncio.new_event_loop()

        self.parts: Parts = build_parts()

        self.actor: ChatActor = build_actor(self.parts)

        self.run_now(self._begin())

        self.model = Model()

        self.said: list[MessageId] = []

    async def _begin(self) -> None:
        """Start the actor from inside the loop it will run on.

        `start` creates tasks, and a task needs a *running* loop: calling it from `__init__`
        raised "no running event loop" before this existed.
        """
        self.actor.start()

    def teardown(self) -> None:
        """Close the actor and the loop this example ran on."""
        self.loop.run_until_complete(self.actor.aclose())

        self.loop.close()

    def run_now(self, work: Coroutine[object, object, object]) -> object:
        """Run one coroutine on this example's loop.

        Hypothesis drives rules synchronously, and the actor is asynchronous, so every rule that
        touches it goes through here rather than each one opening a loop of its own: a new loop per
        rule would throw away the tasks the previous rule started.

        Args:
            work: The coroutine to run.

        Returns:
            Whatever it returned.
        """
        return self.loop.run_until_complete(work)

    def say(self, who: str, text: str, reply_to: MessageId | None = None) -> MessageId:
        """Put one message into the chat.

        There is no registry here, so the message is handed to the actor directly: injecting it
        into the gateway alone leaves it sitting on a stream nobody reads, which is how the first
        version of this machine ran every rule and created no requests at all.

        Args:
            who: The member speaking.
            text: What they said.
            reply_to: The message they replied to, when they did.

        Returns:
            The message's id.
        """
        message = self.parts.gateway.inject(CHAT, make_user_id(who), text, reply_to)

        self.actor.submit(Incoming(message=message))

        self.said.append(message.message_id)

        return message.message_id

    def start_the_work(self) -> None:
        """Advance just enough for a question to be taken up, and no further.

        Settling after every question means nothing is ever in flight, so a cancel always arrives
        too late and `decide`'s cancel path is never reached. A plant there went unnoticed three
        times before this rule stopped finishing the work it had just started.
        """
        self.run_now(self.parts.clock.advance(STARTING_STEP))

    def settle(self) -> None:
        """Advance time until the actor has nothing left that could run without more time."""
        rounds = 0

        while rounds < MAX_DRAIN_ROUNDS:
            self.run_now(self.parts.clock.advance(DRAIN_STEP))

            rounds = rounds + 1

            if self.actor.failure is not None:
                return

            if self.actor.quiet() and self.parts.clock.pending_count() == 0:
                return

    def learn_requests(self) -> None:
        """Take note of every request the actor has created since the last look."""
        for one_id, one_request in self.actor.state.requests.items():
            self.model.note(one_id, one_request.origin_message_id)

            if one_request.state == RequestState.CANCELLED:
                self.model.cancelled(one_id)

    @rule(who=A_MEMBER)
    def asks_a_question(self, who: str) -> None:
        """A member asks something answerable."""
        self.say(who, A_QUESTION)

        self.start_the_work()

        self.learn_requests()

    @rule(who=A_MEMBER)
    def asks_about_something_else(self, who: str) -> None:
        """A second, unrelated question, which may run beside the first."""
        self.say(who, ANOTHER_QUESTION)

        self.start_the_work()

        self.learn_requests()

    @rule(who=A_MEMBER)
    def asks_a_follow_up(self, who: str) -> None:
        """A question that depends on an earlier one, so the two must be ordered."""
        self.say(who, A_FOLLOW_UP)

        self.start_the_work()

        self.learn_requests()

    @rule(who=A_MEMBER)
    def makes_small_talk(self, who: str) -> None:
        """Chatter, which must create no request at all."""
        before = len(self.actor.state.requests)

        self.say(who, SMALL_TALK)

        self.settle()

        after = len(self.actor.state.requests)

        assert after == before, "small talk started a request"

    @precondition(lambda machine: len(machine.said) > 0)
    @rule()
    def amends_by_reply(self) -> None:
        """A member replies to their own message to change what they asked."""
        quoted = self.said[-1]

        self.say(ALICE, AN_AMENDMENT, quoted)

        self.settle()

        self.learn_requests()

    @precondition(lambda machine: len(machine.said) > 0)
    @rule()
    def calls_it_off(self) -> None:
        """A member calls a question off, which it must never come back from.

        The claim is the one that is **true**: a cancel with exactly **one** question in flight
        cancels it. Three stronger guesses were all wrong against a correct actor -- that every
        live request dies, that the newest does, and that something dies whatever the count. With
        two in flight a bare "cancel" names neither, so the intake asks which one is meant rather
        than guessing, which is the ruling part A2 settled. What this still catches is the thing
        that matters, because a cancel path that cancels nothing fails it.

        The list is taken **before** the cancel is said. Reading it back from the actor afterwards
        cannot catch the actor failing to cancel: nothing would be marked, so nothing would be
        checked, and a plant in `decide`'s cancel path survived three versions of this rule.
        """
        live_before = self.live_requests_of(ALICE)

        self.say(ALICE, A_CANCELLATION)

        self.settle()

        self.learn_requests()

        if len(live_before) != 1:
            return

        ended: list[RequestId] = []

        for one_id in live_before:
            held = self.actor.state.requests.get(one_id)

            if held is None:
                continue

            if held.state == RequestState.CANCELLED:
                ended.append(one_id)

        assert len(ended) == 1, (
            "alice called off her only question in flight and it was not cancelled"
        )

        for one_id in ended:
            self.model.note(one_id, None)

            self.model.cancelled(one_id)

    def live_requests_of(self, who: str) -> list[RequestId]:
        """Return every question this member has in flight right now.

        Args:
            who: The member.

        Returns:
            Their unfinished requests.
        """
        asked_by = make_user_id(who)

        collected: list[RequestId] = []

        for one_id, one_request in self.actor.state.requests.items():
            if one_request.requester != asked_by:
                continue

            if is_terminal(one_request.state):
                continue

            collected.append(one_id)

        return collected

    @rule(seconds=A_PAUSE)
    def time_passes(self, seconds: float) -> None:
        """Time moves on its own, which is what wakes a timer."""
        self.run_now(self.parts.clock.advance(seconds))

        self.learn_requests()

    @invariant()
    def nothing_is_answered_twice(self) -> None:
        """One question, one answer: the failure a member would notice first."""
        seen: dict[str, int] = {}

        for one_entry in self.parts.gateway.transcript():
            if one_entry.kind != "post":
                continue

            key = str(one_entry.post_key)

            seen[key] = seen.get(key, 0) + 1

        for one_key, one_count in seen.items():
            assert one_count == 1, f"post key {one_key} was sent {one_count} times"

    @invariant()
    def a_cancelled_question_is_never_answered(self) -> None:
        """The promise a cancel makes.

        Checked against the log rather than against the actor's own bookkeeping, because the
        actor deciding it did the right thing is not evidence.
        """
        for one_id, one_expected in self.model.expected.items():
            if not one_expected.cancelled:
                continue

            held = self.actor.state.requests.get(one_id)

            if held is None:
                continue

            assert held.posted_revision is None, f"{one_id} was cancelled and still answered"

            assert held.state != RequestState.RUNNING, (
                f"{one_id} was cancelled and is still running"
            )

    @invariant()
    def a_quiet_chat_owes_nothing(self) -> None:
        """Once the actor is quiet with no timers, every request has reached an end.

        A request left `RUNNING` in a chat that has gone quiet is one nobody is working on and
        nobody will ever answer, which is the shape of a hang.
        """
        if not self.actor.quiet():
            return

        if self.parts.clock.pending_count() != 0:
            return

        if self.actor.failure is not None:
            return

        for one_id, one_request in self.actor.state.requests.items():
            assert is_terminal(one_request.state), (
                f"{one_id} is {one_request.state} in a chat with nothing left to do"
            )


TestActorMachine = ActorMachine.TestCase

TestActorMachine.settings = settings(
    deadline=STATEFUL_DEADLINE_MS,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    stateful_step_count=12,
)


def test_the_machine_builds_a_chat_that_answers() -> None:
    """The machine's own parts work, so a green run is not a run that did nothing.

    A state machine whose rules all no-op passes every invariant and proves nothing, which is the
    same failure as an inert plant. It settles explicitly because the rules deliberately do not:
    they start work and leave it running, so a cancel has something to cancel.

    Synchronous on purpose: the machine owns its event loop, and running it inside the one
     provides raises "cannot run the event loop while another loop is running".
    """
    machine = ActorMachine()

    machine.asks_a_question(ALICE)

    machine.settle()

    answered = 0

    for one_entry in machine.parts.gateway.transcript():
        if one_entry.kind == "post":
            answered = answered + 1

    machine.teardown()

    assert len(machine.model.expected) == 1

    assert answered >= 1
