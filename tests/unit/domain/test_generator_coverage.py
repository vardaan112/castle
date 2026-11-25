"""One test that measures what the history generators actually reach, and names what they do not.

Three separately recorded holes from the last session are the reason this file exists, and each
one was a green gate over a property that could not reach the thing it claimed to check:

* part 1.4's single-request walk reached READY and POSTED **0 times in 890 steps** at the gate's
  profile, so the ``posted_revision`` invariant compared False with False for 200 examples;
* a single ``@given(EVENTS)`` draw covers **17 of the 21** event types at the gate, measured twice,
  in parts 1.3 and 1.5, and the four it misses include the one carrying the only cross-field rule
  that property was there to exercise;
* part 1.4's arbitrary-history property entered **5 of 16** transition handlers and ran only one
  of them to completion.

Every one of those was invisible because nothing counted. So this file counts: it drives every
history strategy the suite owns, folds each history event by event, and records which request
states appeared, which rows of ``TRANSITIONS`` fired and which of the 21 event types were built.
Then it asserts all three sets are complete and, when one is not, says exactly which names are
missing rather than that a number was too small.

Two things make the count honest rather than decorative.

The handler rows are observed, not inferred: ``TRANSITIONS`` is replaced for the duration of the
run by the same mapping with each handler wrapped in a recorder, so a row counts as fired only
when the state machine really called it. Re-deriving which row *would* fire from the state and the
event type would be a second copy of the dispatch rules, and a copy that drifted would report
coverage the machine never had.

And the coverage is asserted for the generators as a set, which is what the requirement asks, so
the per-strategy contribution is pinned separately below. The forced spines exist precisely to
reach what the weighted walk reaches rarely, and if they silently covered everything the uniform
walk would be free to stop producing anything at all without this test noticing.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import cast

import pytest
from hypothesis import given
from hypothesis.strategies import SearchStrategy

from chatagent.domain import state_machine
from chatagent.domain.chat_state import empty
from chatagent.domain.events import EVENT_TYPE_NAMES, Event
from chatagent.domain.ids import ChatId
from chatagent.domain.requests import RequestState
from chatagent.domain.state_machine import TRANSITIONS, TransitionHandler
from tests.conftest import slow_property
from tests.histories import (
    BUSY_CHAT_HISTORIES,
    CHAT_HISTORIES,
    DEPENDENCY_CHAIN_HISTORIES,
    LEGAL_HISTORIES,
    OUT_OF_ORDER_HISTORIES,
    POSTING_HISTORIES,
    ChatHistory,
    LegalHistory,
)

EXPECTED_EVENT_TYPE_COUNT = 22

EXPECTED_STATE_COUNT = 7

EXPECTED_HANDLER_ROW_COUNT = 18

type HandlerKey = tuple[RequestState, str]


def new_state_tally() -> dict[RequestState, int]:
    """Return an empty count of the states a run reached."""
    empty_tally: dict[RequestState, int] = {}

    return empty_tally


def new_row_tally() -> dict[HandlerKey, int]:
    """Return an empty count of the transition rows a run fired."""
    empty_tally: dict[HandlerKey, int] = {}

    return empty_tally


def new_event_tally() -> dict[str, int]:
    """Return an empty count of the event types a run built."""
    empty_tally: dict[str, int] = {}

    return empty_tally


@dataclass
class CoverageTally:
    """What the generators reached, counted by state, by transition row and by event type."""

    states: dict[RequestState, int] = field(default_factory=new_state_tally)

    handler_rows: dict[HandlerKey, int] = field(default_factory=new_row_tally)

    event_types: dict[str, int] = field(default_factory=new_event_tally)

    def record_state(self, state: RequestState) -> None:
        """Count one sighting of one request state."""
        previous_count = self.states.get(state, 0)

        self.states[state] = previous_count + 1

    def record_handler_row(self, key: HandlerKey) -> None:
        """Count one call of the handler filed under one row of the transition table."""
        previous_count = self.handler_rows.get(key, 0)

        self.handler_rows[key] = previous_count + 1

    def record_event_type(self, type_name: str) -> None:
        """Count one event of one type."""
        previous_count = self.event_types.get(type_name, 0)

        self.event_types[type_name] = previous_count + 1


def recording_handler(
    tally: CoverageTally, key: HandlerKey, handler: TransitionHandler
) -> TransitionHandler:
    """Return one transition handler that counts its own calls before delegating.

    Args:
        tally: Where to record the call.
        key: The row of the transition table this handler is filed under.
        handler: The real handler, which does the work.

    Returns:
        A handler with the same behaviour that records that it ran.
    """

    def recorded(request: state_machine.Request, event: Event) -> state_machine.Request:
        tally.record_handler_row(key)

        moved_request = handler(request, event)

        return moved_request

    return recorded


def recording_transitions(tally: CoverageTally) -> dict[HandlerKey, TransitionHandler]:
    """Return the real transition table with every handler wrapped in a recorder."""
    wrapped_table: dict[HandlerKey, TransitionHandler] = {}

    for one_key in TRANSITIONS:
        one_handler = TRANSITIONS[one_key]

        wrapped_table[one_key] = recording_handler(tally, one_key, one_handler)

    return wrapped_table


def tally_history(tally: CoverageTally, chat_id: ChatId, events: tuple[Event, ...]) -> None:
    """Fold one history event by event, recording every type and every state it passes through.

    Folding event by event rather than reading the final state is what makes a state count as
    reached when a request merely passed through it. READY and CANCELLED are both states a
    request leaves, and a history that ends posted shows neither at the end.

    Args:
        tally: Where to record what this history reached.
        chat_id: The chat the events belong to.
        events: The history, in log order.
    """
    state = empty(chat_id)

    for one_event in events:
        tally.record_event_type(one_event.type)

        state = state.apply(one_event)

        for one_request in state.requests.values():
            tally.record_state(one_request.state)


def chat_history_events(history: ChatHistory) -> tuple[Event, ...]:
    """Return a chat-level history's events as one chat's log."""
    walked_events = history.events

    return walked_events


def sorted_state_values(states: Mapping[RequestState, int]) -> list[str]:
    """Return the value of every state in the set, sorted, for a failure message to name them."""
    collected_values: list[str] = []

    for one_state in states:
        collected_values.append(one_state.value)

    sorted_values = sorted(collected_values)

    return sorted_values


def request_history_events(history: LegalHistory) -> tuple[Event, ...]:
    """Return a request-level history's events as one chat's log, prelude first."""
    collected: list[Event] = []

    for one_event in history.prelude:
        collected.append(one_event)

    collected.append(history.created)

    for one_event in history.dependency_finish:
        collected.append(one_event)

    for one_event in history.events:
        collected.append(one_event)

    collected_events = tuple(collected)

    return collected_events


def run_property(decorated: object) -> None:
    """Run one ``@given`` property to completion.

    A ``@given``-decorated function is an ordinary callable that takes no arguments and runs its
    whole example budget when called, which is what lets this file measure across several
    properties and then assert once. pyright reads the decorated function's own signature rather
    than what ``@given`` leaves behind, so the call goes through here.

    Args:
        decorated: The decorated property, which takes no arguments of its own any more.
    """
    runnable = cast(Callable[[], None], decorated)

    runnable()


def explore_chat_histories(tally: CoverageTally, strategy: SearchStrategy[ChatHistory]) -> None:
    """Run one chat-level strategy to the slow budget, recording what it reached."""
    chat_strategy = strategy

    @given(chat_strategy)
    @slow_property
    def explore(history: ChatHistory) -> None:
        tally_history(tally, history.chat_id, chat_history_events(history))

    run_property(explore)


def survey_chat_histories(tally: CoverageTally, strategy: SearchStrategy[ChatHistory]) -> None:
    """Run one chat-level strategy to the profile's own budget, recording what it reached.

    This is the measurement a *floor* needs, and it is deliberately five times the slow budget
    under the gate's profile. The slow budget exists because a history-generating property is two
    orders of magnitude dearer than a value draw, and forty examples is plenty for a property
    that has to hold of every example. A floor is a different kind of claim: it is a statement
    about the *distribution* of what a run of random walks happens to reach between them, and
    forty walks of a weighted random generator put that number anywhere in a wide band. Measured
    over thirty independent streams at forty examples, the uniform walk fired between five and
    eleven rows of ``TRANSITIONS``; over fifty streams at the profile's two hundred, between nine
    and sixteen. The floors in the test below sit under the second band and inside the first,
    which is the whole reason this function exists rather than another call to the one above.

    It takes no ``@settings`` of its own, so ``make deep`` runs it at the deep profile's own two
    thousand like everything else.

    Args:
        tally: Where to record what the strategy reached.
        strategy: The chat-level strategy to survey.
    """
    chat_strategy = strategy

    @given(chat_strategy)
    def survey(history: ChatHistory) -> None:
        tally_history(tally, history.chat_id, chat_history_events(history))

    run_property(survey)


def explore_request_histories(tally: CoverageTally, strategy: SearchStrategy[LegalHistory]) -> None:
    """Run one request-level strategy to the slow budget, recording what it reached."""
    request_strategy = strategy

    @given(request_strategy)
    @slow_property
    def explore(history: LegalHistory) -> None:
        tally_history(tally, history.chat_id, request_history_events(history))

    run_property(explore)


def collect_coverage() -> CoverageTally:
    """Drive every history strategy the suite owns and return what they reached between them.

    Returns:
        The tally, after the real transition table has been put back.
    """
    tally = CoverageTally()

    wrapped_table = recording_transitions(tally)

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(state_machine, "TRANSITIONS", wrapped_table)

        explore_chat_histories(tally, CHAT_HISTORIES)

        explore_chat_histories(tally, BUSY_CHAT_HISTORIES)

        explore_chat_histories(tally, DEPENDENCY_CHAIN_HISTORIES)

        explore_chat_histories(tally, OUT_OF_ORDER_HISTORIES)

        explore_request_histories(tally, LEGAL_HISTORIES)

        explore_request_histories(tally, POSTING_HISTORIES)

    return tally


def missing_state_names(tally: CoverageTally) -> list[str]:
    """Return the name of every request state no generated history ever reached."""
    missing_names: list[str] = []

    for one_state in RequestState:
        if one_state not in tally.states:
            missing_names.append(one_state.value)

    return missing_names


def missing_handler_row_names(tally: CoverageTally) -> list[str]:
    """Return ``state/EventType`` for every row of the transition table that never fired."""
    missing_names: list[str] = []

    for one_key in TRANSITIONS:
        if one_key in tally.handler_rows:
            continue

        one_state = one_key[0]

        one_type = one_key[1]

        missing_names.append(f"{one_state.value}/{one_type}")

    missing_names.sort()

    return missing_names


def missing_event_type_names(tally: CoverageTally) -> list[str]:
    """Return every one of the 21 event types no generated history ever built."""
    missing_names: list[str] = []

    for one_type in EVENT_TYPE_NAMES:
        if one_type not in tally.event_types:
            missing_names.append(one_type)

    missing_names.sort()

    return missing_names


def test_the_generators_reach_every_state_every_transition_row_and_every_event_type() -> None:
    """Under the default profile, the history generators reach all of it, and say what they miss.

    This is one test rather than three because the three claims share one expensive measurement:
    driving six strategies at the slow budget and folding every history event by event. Splitting
    them would triple the gate's cost to assert the same thing.

    Each claim fails with names. "Nine of seventeen rows fired" tells whoever reads the failure
    nothing; ``['READY/RequestCancelled']`` tells them which generator stopped producing which
    step. That is the whole difference between this test and a number nobody can act on.
    """
    tally = collect_coverage()

    missing_states = missing_state_names(tally)

    state_failure = f"no generated history ever reached these request states: {missing_states}"

    assert missing_states == [], state_failure

    assert len(tally.states) == EXPECTED_STATE_COUNT

    missing_rows = missing_handler_row_names(tally)

    row_failure = f"these rows of TRANSITIONS never fired: {missing_rows}"

    assert missing_rows == [], row_failure

    assert len(tally.handler_rows) == EXPECTED_HANDLER_ROW_COUNT

    assert len(TRANSITIONS) == EXPECTED_HANDLER_ROW_COUNT

    missing_types = missing_event_type_names(tally)

    type_failure = f"no generated history ever built these event types: {missing_types}"

    assert missing_types == [], type_failure

    assert len(tally.event_types) == EXPECTED_EVENT_TYPE_COUNT

    assert len(EVENT_TYPE_NAMES) == EXPECTED_EVENT_TYPE_COUNT


UNIFORM_WALK_MINIMUM_ROWS = 7

UNIFORM_WALK_MINIMUM_STATES = 5

UNIFORM_WALK_MINIMUM_EVENT_TYPES = 17


def test_the_uniform_chat_walk_carries_most_of_the_coverage_on_its_own() -> None:
    """The weighted walk reaches most of it by itself, so no forced spine is propping it up.

    The test above asserts the generators cover everything *between* them, which is what the
    requirement asks for and is also a claim a forced spine can satisfy single-handed. That would
    leave the headline test blind to the uniform walk quietly ceasing to produce anything, which
    is the failure mode this part exists to close.

    So this is the uniform chat walk measured on its own, at the profile's own budget. Over thirty
    independent randomized streams it fired eight to sixteen of the seventeen rows, reached five to
    seven of the seven states and built eighteen to twenty-one of the twenty-one event types, and
    no stream failed a floor. The margin is not uniform: the row and type floors sit one to three
    under the band, but one stream reached exactly five states, so the state floor is touched by
    the band's lower edge rather than cleared by it. The assertions are floors under those bands
    rather than equalities,
    because the walk is weighted and random and pinning its exact reach would fail on any change
    to a weight. What a floor cannot survive is the walk going quiet, which is the thing being
    guarded against. The floors are stated here and the exact rows are not, because which
    particular rare row a given seed happens to fire is not a property of the generator.

    The budget is the profile's own rather than the slow one, and part B1 is why. Part 1.6 read
    these three numbers off the single derandomized seed the gate runs at forty examples, where
    they were nine, six and nineteen, and set the floors just under them. All three floors were
    in fact above the generator's own minimum at that budget: measured over thirty streams of
    forty examples the walk fired as few as five rows, reached as few as four states and built as
    few as fifteen event types. B1 then removed one draw from every ``WorkerStarted`` it emits,
    because the attempt is now the chat's count plus one rather than a number drawn at random,
    which re-rolled the gate's stream and dropped it to six rows - and the test failed without
    the generator having lost any reach at all, its distribution being the same before and after.
    So the measurement moved to ``survey_chat_histories`` and the floors stayed exactly where
    1.6 put them. Lowering them was the one answer not available: this file exists because four
    earlier parts shipped a green gate over a generator that could not reach what it claimed.

    What the larger budget actually bought is not sensitivity. Measured both ways, it buys
    *stability*: at forty examples the floors failed three of twenty healthy randomized streams, so
    they sat inside the generator's own healthy band and only ``derandomize=True`` kept the gate
    green. At two hundred they sit below it. The cost is honest and worth stating — this is a
    liveness check, not a coverage check. It survives the walk being cut from six-to-twenty-four
    steps to five-to-seven, losing four rows, and only fires once the walk collapses to about four
    steps. Catching mild degradation would need a different instrument: a floor on volume, or an
    equality against the recorded reach of the gate's own stream, which would then need a
    deliberate update every time a weight changed.
    """
    tally = CoverageTally()

    wrapped_table = recording_transitions(tally)

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(state_machine, "TRANSITIONS", wrapped_table)

        survey_chat_histories(tally, CHAT_HISTORIES)

    row_count = len(tally.handler_rows)

    row_failure = (
        f"the uniform chat walk fired only {row_count} rows of TRANSITIONS, and it fired these: "
        f"{sorted(tally.handler_rows)}"
    )

    assert row_count >= UNIFORM_WALK_MINIMUM_ROWS, row_failure

    state_count = len(tally.states)

    state_failure = (
        f"the uniform chat walk reached only {state_count} request states, and it reached these: "
        f"{sorted_state_values(tally.states)}"
    )

    assert state_count >= UNIFORM_WALK_MINIMUM_STATES, state_failure

    type_count = len(tally.event_types)

    type_failure = (
        f"the uniform chat walk built only {type_count} event types, and it built these: "
        f"{sorted(tally.event_types)}"
    )

    assert type_count >= UNIFORM_WALK_MINIMUM_EVENT_TYPES, type_failure


def test_the_single_request_walk_reaches_the_states_a_whole_chat_cannot_force() -> None:
    """The request-level generators are measured too, because they close part 1.4's own hole.

    Part 1.4's walk reached READY and POSTED zero times in 890 steps, so the invariant that
    ``posted_revision`` is set exactly when a request is POSTED compared False with False for
    every one of its 200 examples. ``POSTING_HISTORIES`` is the answer to that and this is the
    measurement that keeps it answered: the forced spine is driven through RUNNING, READY and
    POSTED every single time, so if it stopped forcing those steps this fails rather than the
    invariant quietly going vacuous again.
    """
    tally = CoverageTally()

    wrapped_table = recording_transitions(tally)

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(state_machine, "TRANSITIONS", wrapped_table)

        explore_request_histories(tally, POSTING_HISTORIES)

    reached_names: list[str] = []

    for one_state in tally.states:
        reached_names.append(one_state.value)

    for one_name in ["RUNNING", "READY", "POSTED"]:
        reached_text = sorted(reached_names)

        failure_message = (
            f"the posting spine stopped reaching {one_name}: it reached {reached_text}"
        )

        assert one_name in reached_names, failure_message

    hedge_row = (RequestState.RUNNING, "WorkerStarted")

    assert hedge_row in tally.handler_rows, "the posting spine stopped starting a hedged pair"

    rejected_row = (RequestState.POSTED, "AmendRejected")

    assert rejected_row in tally.handler_rows, "the posting spine stopped rejecting a late amend"
