"""Additions to the ChatState fold's tests, one per gap a mutation sweep measured.

Nothing here replaces or weakens a test in ``test_chat_state.py`` or
``test_chat_state_stateful.py``, and the builders come from the first of those files so that the
two accounts of this chat stay one account. Every test below was written against a measured
surviving mutation of ``chat_state.py``: a change to the module that all 102 of those tests still
passed. Three rules are pinned by example, one contract is stated as a property over every event
type, and one is the snapshot hook section 5 asks ``ChatState`` to leave room for.

The arrival order is sorted by seq, and nothing exercised the sort, because every scripted test
and both generators create requests in rising seq order; dropping the sort entirely passed all
102. The clarification window is refused at ``expires_at < at``, and nothing drove an equal
window through the fold, so widening the test to ``<=`` passed all 102 as well, and nothing kept
``apply`` from answering a backwards window with a pydantic ``ValidationError`` instead of the
``StateError`` its docstring promises.
"""

from datetime import timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import DataObject, SearchStrategy
from pydantic import ValidationError

from chatagent.domain.chat_state import ChatState, empty, unblockable
from chatagent.domain.errors import DomainError, StateError
from chatagent.domain.events import Event
from chatagent.domain.ids import make_message_id, make_request_id
from chatagent.domain.requests import RequestState
from tests.strategies import ALL_EVENT_STRATEGIES
from tests.unit.domain.test_chat_state import (
    CLARIFICATION_WINDOW,
    build_clarification_asked,
    build_message,
    build_message_received,
    build_post_confirmed,
    build_request,
    build_request_created,
    build_result_ready,
    build_worker_started,
    driven_to_posted,
    folded,
)

NO_WINDOW = timedelta(0)

SNAPSHOT_CUT = 5


def ingest_messages(message_ids: list[str]) -> list[Event]:
    """Return the events that deliver the given messages, each at the seq the chat expects next.

    Args:
        message_ids: The message ids to deliver, in the order they arrive.

    Returns:
        One MessageReceived per id, stamped with its arrival position.
    """
    collected_events: list[Event] = []

    message_count = len(message_ids)

    for one_position in range(message_count):
        one_message_id = message_ids[one_position]

        one_message = build_message(one_message_id, one_position)

        step_index = one_position + 1

        one_event = build_message_received(step_index, one_message)

        collected_events.append(one_event)

    return collected_events


def test_a_request_created_out_of_seq_order_takes_its_place_in_the_arrival_order() -> None:
    """The arrival order follows seq, not the order the creations reached the fold.

    Intake runs as a separate task per burst, so a RequestCreated can carry a lower seq than one
    the chat has already created. Every scripted test creates requests in rising seq order, and
    both generators forbid anything else by construction, so a fold that appended instead of
    sorting passed all 102 of the oracle's tests. This is the case that tells them apart.
    """
    events = ingest_messages(["m-0", "m-1", "m-2"])

    late_request = build_request("r-late", 2, origin_message_id="m-2")

    events.append(build_request_created(4, late_request))

    early_request = build_request("r-early", 0, origin_message_id="m-0")

    events.append(build_request_created(5, early_request))

    middle_request = build_request("r-middle", 1, origin_message_id="m-1")

    events.append(build_request_created(6, middle_request))

    state = folded(events)

    expected_order = (
        make_request_id("r-early"),
        make_request_id("r-middle"),
        make_request_id("r-late"),
    )

    assert state.request_order == expected_order


def test_a_second_request_at_a_seq_another_request_already_holds_is_a_state_error() -> None:
    """One arrival position, one request: a second request at a taken seq is refused.

    This replaces part 1.6's tie-break test. 1.6 let two requests share a seq and documented
    that the sort broke the tie by position in the current order, which the sweep found was a
    claim no test reached and that nothing in the real system needs: a request takes its origin
    message's seq, a message originates at most one request, and spec section 9 releases answers
    strictly by seq, so two requests at one position are two answers the outbox has no order for.
    Making the duplicate an error is what lets the sort have no tie-break at all.

    Both requests here come from one message, which is the only way a duplicate seq can arise:
    every message of a chat carries a distinct seq, and a request whose seq disagrees with its
    own origin message is already refused by another rule, so this one is reached rather than
    shadowed.
    """
    events = ingest_messages(["m-0"])

    first_created = build_request("r-z", 0)

    events.append(build_request_created(2, first_created))

    state = folded(events)

    second_created = build_request("r-a", 0)

    with pytest.raises(StateError, match="already holds"):
        state.apply(build_request_created(3, second_created))

    assert state.request_order == (make_request_id("r-z"),)


def test_the_message_index_holds_the_messages_in_the_order_they_arrived() -> None:
    """The index is filed in arrival order, which is what every copy of it promises to keep.

    Pydantic compares two dicts by their entries and not by their order, so the purity property's
    deep-copy comparison cannot see a reordering, and no other test looks at the index's order:
    a copy helper that sorted its keys passed all 102 of the oracle's tests. These three ids
    arrive in the order that sorting would undo.
    """
    events = ingest_messages(["m-9", "m-5", "m-1"])

    state = folded(events)

    filed_ids = list(state.messages)

    expected_ids = [
        make_message_id("m-9"),
        make_message_id("m-5"),
        make_message_id("m-1"),
    ]

    assert filed_ids == expected_ids


def test_a_backwards_clarification_window_never_reaches_the_fold_at_all() -> None:
    """The rule moved to the event, so the fold has no copy of it left to get wrong.

    Part 1.5 kept the comparison in both places and the fold's copy was the looser of the two.
    With the event strict, the fold's copy could only ever be reached by an event the event
    itself refuses, which is a branch no test could cover and a second statement of one rule.
    It is gone, and what this test now pins is that the refusal happens at construction: the
    error a caller sees is a ``ValidationError`` from the event, not a ``StateError`` from the
    fold, and no state is produced either way.
    """
    with pytest.raises(ValidationError):
        build_clarification_asked(3, window=-CLARIFICATION_WINDOW)


def test_a_clarification_that_expires_the_moment_it_is_asked_is_refused() -> None:
    """The equal window is now refused, which reverses part 1.5's D20 deliberately.

    Part 1.5 accepted ``expires_at == asked_at`` at the model and recorded that the boundary was
    never driven through ``apply``. This part was asked to reverse that decline, and the reason
    is the rule rather than the coverage: a question that expires the instant it is asked is one
    nobody can answer, so it is not a question. Both the event and ``OpenQuestion`` are strict,
    so there is no layer at which the equal window is representable.
    """
    with pytest.raises(ValidationError):
        build_clarification_asked(3, window=NO_WINDOW)


def test_a_dependency_may_already_be_holding_its_answer_when_a_request_waits_on_it() -> None:
    """Creation requires a dependency to be live, and READY is live: the answer is not posted yet.

    This is the asymmetry between the two dependency rules at its narrowest. Creation refuses a
    dependency that has *finished*; READY has not finished, because the answer has not reached
    the chat and an amendment could still throw it away. So a request can be created waiting on
    an answer that is already held in ``results``, and that request is not yet unblockable.
    """
    events = ingest_messages(["m-0", "m-1"])

    parent = build_request("r-parent", 0, origin_message_id="m-0")

    events.append(build_request_created(3, parent))

    events.append(build_worker_started(4, "r-parent"))

    events.append(build_result_ready(5, "r-parent"))

    state = folded(events)

    parent_id = make_request_id("r-parent")

    assert state.requests[parent_id].state == RequestState.READY

    assert parent_id in state.results

    child = build_request(
        "r-child",
        1,
        state=RequestState.WAITING,
        depends_on=frozenset({"r-parent"}),
        origin_message_id="m-1",
    )

    next_state = state.apply(build_request_created(6, child))

    child_id = make_request_id("r-child")

    assert next_state.requests[child_id].state == RequestState.WAITING

    assert unblockable(next_state) == ()


def apply_or_domain_error(state: ChatState, event: Event) -> ChatState | None:
    """Return the state the event leaves behind, or None when a domain error refused it.

    Any other exception travels out, which is the assertion: ``apply`` documents StateError and
    IllegalTransition as the only two it raises.

    Args:
        state: The state to apply the event to.
        event: The event to apply.

    Returns:
        The next state, or None when the fold refused the event.
    """
    try:
        next_state = state.apply(event)

    except DomainError:
        return None

    return next_state


@pytest.mark.parametrize("event_strategy", ALL_EVENT_STRATEGIES)
@given(drawn=st.data())
def test_apply_lets_only_a_domain_error_escape_for_any_generated_event(
    event_strategy: SearchStrategy[Event], drawn: DataObject
) -> None:
    """Whatever one event of any type carries, the fold answers with a state or a domain error.

    Every rule is tested with an event built to exercise it, and the error *type* is pinned one
    rule at a time, so nothing says that a pydantic ValidationError, a KeyError, an AttributeError
    or a TypeError can never reach a caller. This drives one event type at an empty chat of its
    own and then at the state it left behind, which is where the duplicate rules answer, and lets
    anything that is not a DomainError fail the test.

    The parameter is one strategy per type rather than a union of all of them, because an
    ``st.one_of`` over these 21 strategies draws only 17 of them in 200 examples at the gate
    profile, and ClarificationAsked, which carries the only rule here that pydantic could answer
    instead of the fold, is one of the four it never draws.
    """
    event = drawn.draw(event_strategy)

    empty_state = empty(event.chat_id)

    applied_state = apply_or_domain_error(empty_state, event)

    if applied_state is None:
        return

    assert applied_state.version == 1

    repeated_state = apply_or_domain_error(applied_state, event)

    if repeated_state is None:
        return

    assert repeated_state.version == 2


def test_a_fold_resumed_from_a_serialised_snapshot_matches_folding_the_whole_log() -> None:
    """The snapshot hook works: the pair of a state and its version can be stored and carried on.

    Section 5 keys the store on ``(chat_id, version)``, stores payloads as JSON and asks for the
    hook rather than the snapshots. The determinism property compares two folds over the same
    events in one process, so it cannot see a state that fails to survive a dump and a parse. The
    cut leaves a post pending, which is the state crash recovery has to resume from.
    """
    events = driven_to_posted()

    events.append(build_post_confirmed(6, "p-full", "bot-1"))

    events.append(build_clarification_asked(7))

    whole_state = folded(events)

    prefix_events = events[:SNAPSHOT_CUT]

    prefix_state = folded(prefix_events)

    assert len(prefix_state.pending_posts) == 1

    snapshot_text = prefix_state.model_dump_json()

    restored_state = ChatState.model_validate_json(snapshot_text)

    assert restored_state == prefix_state

    resumed_state = restored_state

    suffix_events = events[SNAPSHOT_CUT:]

    for one_event in suffix_events:
        resumed_state = resumed_state.apply(one_event)

    assert resumed_state == whole_state

    assert resumed_state.version == len(events)
