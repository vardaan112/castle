"""The five scenarios of part 4.4: the burst window and two chats sharing one process.

Each one is a scripted timeline, a golden transcript, the invariants held per chat, and the few
assertions its name promises. The golden is the part a person reads; the assertions are what says
what the golden is for, so a golden rewritten by accident still fails on the thing the scenario
exists to show.

Every one of them runs through ``ActorRegistry`` on a ``FakeClock``: nothing here waits on a real
window, and the timestamps in the goldens are the exact instants the window's own deadlines fell
due.
"""

import pytest

from chatagent.domain.events import RequestAmended, RequestCreated, WorkerStarted
from chatagent.domain.ids import ChatId, RequestId, make_chat_id
from chatagent.domain.requests import RequestState
from tests.scenarios import multi
from tests.scenarios.multi import (
    MultiScenario,
    MultiScenarioRun,
    check_multi_golden,
    run_multi_scenario,
)
from tests.scenarios.scenario import DEFAULT_CHAT_NAME, At

ONE_CHAT: ChatId = make_chat_id(DEFAULT_CHAT_NAME)

CHAT_A_NAME = "chat-alpha"

CHAT_B_NAME = "chat-beta"

CHAT_A: ChatId = make_chat_id(CHAT_A_NAME)

CHAT_B: ChatId = make_chat_id(CHAT_B_NAME)

CHAT_C_NAME = "chat-gamma"

CHAT_D_NAME = "chat-delta"

CHAT_C: ChatId = make_chat_id(CHAT_C_NAME)

CHAT_D: ChatId = make_chat_id(CHAT_D_NAME)

NVDA_PRICE = "what's the price of NVDA?"

AMD_PRICE = "what's the price of AMD?"

TSM_PRICE = "what's the price of TSM?"

AAPL_PRICE = "what's the price of AAPL?"

MSFT_PRICE = "what's the price of MSFT?"

DEEP_AMD = "do a deep dive on AMD's last quarter"

DEEP_NVDA = "deep dive on NVDA margins"

DEEP_QQQ = "deep dive on QQQ holdings"

DEEP_SPY = "deep dive on SPY holdings"

BURST_MERGE = MultiScenario(
    name="burst_merge",
    steps=(
        At(t_seconds=0.0, user="alice", text="how did NVDA do", label="q1"),
        At(t_seconds=0.2, user="alice", text="over the last year"),
        At(t_seconds=0.4, user="alice", text="versus AMD"),
    ),
)

BURST_REPLY_CLOSES_IMMEDIATELY = MultiScenario(
    name="burst_reply_closes_immediately",
    steps=(
        At(t_seconds=0.0, user="alice", text=DEEP_NVDA, label="q1"),
        At(t_seconds=5.0, user="alice", text="make it the last five years", reply_to="q1"),
    ),
)

BURST_TWO_USERS_NEVER_MERGE = MultiScenario(
    name="burst_two_users_never_merge",
    steps=(
        At(t_seconds=0.0, user="alice", text="how did NVDA do", label="q1"),
        At(t_seconds=0.1, user="bob", text="what about AMD", label="q2"),
        At(t_seconds=0.2, user="alice", text="over the last year"),
        At(t_seconds=0.3, user="bob", text="over the last year too"),
    ),
)

TWO_CHATS_ISOLATED = MultiScenario(
    name="two_chats_isolated",
    steps=(
        At(t_seconds=0.0, chat=CHAT_A_NAME, user="alice", text=DEEP_AMD, label="a1"),
        At(t_seconds=1.0, chat=CHAT_A_NAME, user="bob", text=DEEP_NVDA, label="a2"),
        At(t_seconds=2.0, chat=CHAT_A_NAME, user="carol", text=DEEP_QQQ, label="a3"),
        At(t_seconds=3.0, chat=CHAT_A_NAME, user="dave", text=DEEP_SPY, label="a4"),
        At(t_seconds=4.0, chat=CHAT_B_NAME, user="erin", text=NVDA_PRICE, label="b1"),
    ),
)
"""Four members of chat A ask for deep dives; one member of chat B wants a price.

What it shows: a chat at its own per-chat cap of four does not delay a question in another chat.
What it does not show: anything about the caps binding. Chat A holds exactly four of the default
sixteen, so nothing queues, and the global cap is what ``global_cap_fairness`` is for.
"""

GLOBAL_CAP_FAIRNESS = MultiScenario(
    name="global_cap_fairness",
    steps=(
        At(t_seconds=0.0, chat=CHAT_A_NAME, user="alice", text=NVDA_PRICE, label="a1"),
        At(t_seconds=0.0, chat=CHAT_A_NAME, user="bob", text=AMD_PRICE, label="a2"),
        At(t_seconds=0.0, chat=CHAT_A_NAME, user="carol", text=TSM_PRICE, label="a3"),
        At(t_seconds=0.0, chat=CHAT_A_NAME, user="dave", text=AAPL_PRICE, label="a4"),
        At(t_seconds=0.1, chat=CHAT_B_NAME, user="erin", text=MSFT_PRICE, label="b1"),
    ),
    max_workers_global=1,
)
"""Four members of one chat ask at once, a fifth in another chat a tenth of a second later.

One slot in the whole process is what makes the turn order visible. Four separate senders rather
than one asking four times, because one sender's four lines inside the window would be one burst
and so one question.
"""

DEEP_THEN_THREE_QUICK = MultiScenario(
    name="deep_then_three_quick",
    steps=(
        At(t_seconds=0.0, chat=CHAT_A_NAME, user="alice", text=NVDA_PRICE, label="holder"),
        At(t_seconds=0.0, chat=CHAT_A_NAME, user="bob", text=DEEP_AMD, label="deep"),
        At(t_seconds=0.1, chat=CHAT_A_NAME, user="carol", text=TSM_PRICE, label="q1"),
        At(t_seconds=0.2, chat=CHAT_A_NAME, user="dave", text=AAPL_PRICE, label="q2"),
        At(t_seconds=0.3, chat=CHAT_A_NAME, user="erin", text=MSFT_PRICE, label="q3"),
    ),
    max_workers_global=1,
)
"""One slot, one deep question and three quick ones queued behind a running request.

Shortest job first is what lets the three quick questions overtake the deep one. The deep one runs
last rather than never, which is what aging is for: with the gate's twenty-second window and
two-second answers it does not age far enough to overtake, so this scenario shows the ordering and
not the aging. The unit table covers the aging arithmetic.
"""

STARVATION_GONE = MultiScenario(
    name="starvation_gone",
    steps=(
        At(t_seconds=0.0, chat=CHAT_A_NAME, user="alice", text=NVDA_PRICE, label="a-running"),
        At(t_seconds=0.1, chat=CHAT_A_NAME, user="bob", text=AMD_PRICE, label="a-waiting"),
        At(t_seconds=1.0, chat=CHAT_B_NAME, user="carol", text=TSM_PRICE, label="new-1"),
        At(t_seconds=1.1, chat=CHAT_C_NAME, user="dave", text=AAPL_PRICE, label="new-2"),
        At(t_seconds=1.2, chat=CHAT_D_NAME, user="erin", text=MSFT_PRICE, label="new-3"),
    ),
    max_workers_global=1,
)
"""Part 4.4's starvation, which this scheduler does not have.

The old manager sorted a chat that had never been granted ahead of every chat that had, so the
established chat's second question waited behind all three newcomers and would have waited behind
any number of them. A newcomer now joins the rotation at the back, so the established chat is
served first and the bound is three rather than unbounded.
"""

EVERY_SCENARIO = (
    DEEP_THEN_THREE_QUICK,
    STARVATION_GONE,
    BURST_MERGE,
    BURST_REPLY_CLOSES_IMMEDIATELY,
    BURST_TWO_USERS_NEVER_MERGE,
    TWO_CHATS_ISOLATED,
    GLOBAL_CAP_FAIRNESS,
)


def scenario_name(scenario: MultiScenario) -> str:
    """Return the name pytest shows for one parametrised scenario.

    Args:
        scenario: The scenario being run.

    Returns:
        Its own name.
    """
    name = scenario.name

    return name


async def play(scenario: MultiScenario) -> MultiScenarioRun:
    """Play one scenario, hold it to its golden and hand it back for its own assertions.

    Args:
        scenario: The scenario to play.

    Returns:
        The finished run.
    """
    run = await run_multi_scenario(scenario)

    assert run.failures == (), f"an actor stopped during {scenario.name}: {run.failures}"

    assert run.router_was_running, (
        f"the router stopped during {scenario.name}, so the chat it rendered is missing whatever "
        f"the platform delivered after that"
    )

    assert run.shutdown_failures == (), (
        f"{scenario.name} did not shut down cleanly: {run.shutdown_failures}"
    )

    assert run.drain_rounds < multi.MAX_DRAIN_ROUNDS, (
        f"{scenario.name} never went quiet within {multi.MAX_DRAIN_ROUNDS} rounds"
    )

    check_multi_golden(run)

    return run


def request_from(run: MultiScenarioRun, chat_id: ChatId, label: str) -> RequestId:
    """Return the request one labelled message asked for.

    Args:
        run: The finished run.
        chat_id: The chat the label was spoken in.
        label: The label the scenario gave that message.

    Returns:
        The request created from it.

    Raises:
        AssertionError: If no request came from that message.
    """
    origin_id = run.labels[label]

    chat = run.chat(chat_id)

    for one_request_id in chat.state.request_order:
        if chat.state.requests[one_request_id].origin_message_id == origin_id:
            return one_request_id

    raise AssertionError(f"no request came from the message labelled {label!r}")


def started_at_seconds(run: MultiScenarioRun, chat_id: ChatId, request_id: RequestId) -> float:
    """Return how far into the scenario one request's first worker started.

    Args:
        run: The finished run.
        chat_id: The chat the request belongs to.
        request_id: The request to measure.

    Returns:
        Seconds from the scenario's start.

    Raises:
        AssertionError: If no worker was ever started for that request.
    """
    for one_event in run.chat(chat_id).events:
        if not isinstance(one_event, WorkerStarted):
            continue

        if one_event.request_id != request_id:
            continue

        offset = one_event.at - multi.SCENARIO_START

        return offset.total_seconds()

    raise AssertionError(f"no worker was started for {request_id}")


def created_at_seconds(run: MultiScenarioRun, chat_id: ChatId, request_id: RequestId) -> float:
    """Return how far into the scenario one request was created.

    Args:
        run: The finished run.
        chat_id: The chat the request belongs to.
        request_id: The request to measure.

    Returns:
        Seconds from the scenario's start.

    Raises:
        AssertionError: If that request was never created in that chat.
    """
    for one_event in run.chat(chat_id).events:
        if not isinstance(one_event, RequestCreated):
            continue

        if one_event.request.request_id != request_id:
            continue

        offset = one_event.at - multi.SCENARIO_START

        return offset.total_seconds()

    raise AssertionError(f"{request_id} was never created")


@pytest.mark.parametrize("scenario", EVERY_SCENARIO, ids=scenario_name)
async def test_every_scenario_matches_its_golden(scenario: MultiScenario) -> None:
    """Every scenario renders exactly the way its golden says, with the invariants held."""
    await play(scenario)


async def test_burst_merge_turns_three_messages_into_one_request() -> None:
    """Three lines in 400 ms are one question, asked 600 ms after the last of them."""
    run = await play(BURST_MERGE)

    chat = run.chat(ONE_CHAT)

    assert len(chat.state.request_order) == 1

    only_request_id = chat.state.request_order[0]

    only_request = chat.state.requests[only_request_id]

    assert only_request.spec.question == "how did NVDA do over the last year versus AMD"

    assert only_request.origin_message_id == run.labels["q1"], (
        "the request quotes the first message of the burst"
    )

    created_at = created_at_seconds(run, ONE_CHAT, only_request_id)

    assert created_at == pytest.approx(1.0), "0.4 s of typing plus the 600 ms window"

    assert len(run.intake.decisions) == 1, "one burst is one classification, not three"

    assert len(chat.state.messages) == 3


async def test_a_reply_closes_its_window_without_waiting() -> None:
    """A reply is classified at the instant it arrives, not 600 ms later."""
    run = await play(BURST_REPLY_CLOSES_IMMEDIATELY)

    chat = run.chat(ONE_CHAT)

    amendments: list[RequestAmended] = []

    for one_event in chat.events:
        if isinstance(one_event, RequestAmended):
            amendments.append(one_event)

    assert len(amendments) == 1

    amended_at = amendments[0].at - multi.SCENARIO_START

    assert amended_at.total_seconds() == pytest.approx(5.0), (
        "the reply landed at 5.0 s and was acted on at 5.0 s"
    )

    first_request_id = request_from(run, ONE_CHAT, "q1")

    assert chat.state.requests[first_request_id].revision == 2


async def test_two_users_bursts_never_merge() -> None:
    """Interleaved typing is two questions, each carrying only its own sender's lines."""
    run = await play(BURST_TWO_USERS_NEVER_MERGE)

    chat = run.chat(ONE_CHAT)

    assert len(chat.state.request_order) == 2

    alice_request_id = request_from(run, ONE_CHAT, "q1")

    bob_request_id = request_from(run, ONE_CHAT, "q2")

    alice_question = chat.state.requests[alice_request_id].spec.question

    bob_question = chat.state.requests[bob_request_id].spec.question

    assert alice_question == "how did NVDA do over the last year"

    assert bob_question == "what about AMD over the last year too"

    assert chat.state.requests[alice_request_id].requester == "alice"

    assert chat.state.requests[bob_request_id].requester == "bob"

    assert len(run.intake.decisions) == 2


async def test_four_deep_requests_in_one_chat_do_not_delay_another_chat() -> None:
    """Chat A fills its own per-chat cap of four; chat B's quick question runs straight away."""
    run = await play(TWO_CHATS_ISOLATED)

    chat_a = run.chat(CHAT_A)

    chat_b = run.chat(CHAT_B)

    assert len(chat_a.state.request_order) == 4

    assert len(chat_b.state.request_order) == 1

    quick_request_id = request_from(run, CHAT_B, "b1")

    quick_created_at = created_at_seconds(run, CHAT_B, quick_request_id)

    quick_started_at = started_at_seconds(run, CHAT_B, quick_request_id)

    assert quick_started_at == pytest.approx(quick_created_at), (
        "chat B's worker started in the same step its request was created"
    )

    for one_label in ["a1", "a2", "a3", "a4"]:
        one_request_id = request_from(run, CHAT_A, one_label)

        one_started_at = started_at_seconds(run, CHAT_A, one_request_id)

        one_created_at = created_at_seconds(run, CHAT_A, one_request_id)

        assert one_started_at == pytest.approx(one_created_at), (
            f"{one_label} is inside chat A's own cap of four, so it did not queue"
        )

    assert chat_b.state.requests[quick_request_id].state == RequestState.POSTED

    assert run.slots.held_count(CHAT_A) == 0

    assert run.slots.held_count(CHAT_B) == 0


async def test_the_global_cap_is_shared_in_turn_not_first_come_first_served() -> None:
    """With one slot in the whole process, chat B's one question beats chat A's backlog.

    Chat A asks four questions before chat B asks one, so under a single arrival-ordered queue B
    would run fifth. The round-robin runs it second: as soon as A's first worker gives the slot
    back, the chat that has been granted nothing takes it.
    """
    run = await play(GLOBAL_CAP_FAIRNESS)

    first_in_a = request_from(run, CHAT_A, "a1")

    second_in_a = request_from(run, CHAT_A, "a2")

    third_in_a = request_from(run, CHAT_A, "a3")

    fourth_in_a = request_from(run, CHAT_A, "a4")

    only_in_b = request_from(run, CHAT_B, "b1")

    started_first_in_a = started_at_seconds(run, CHAT_A, first_in_a)

    started_in_b = started_at_seconds(run, CHAT_B, only_in_b)

    started_second_in_a = started_at_seconds(run, CHAT_A, second_in_a)

    started_third_in_a = started_at_seconds(run, CHAT_A, third_in_a)

    started_fourth_in_a = started_at_seconds(run, CHAT_A, fourth_in_a)

    assert started_first_in_a < started_in_b, "A asked first, so A ran first"

    assert started_in_b < started_second_in_a, (
        "and B's one question came before the rest of A's backlog"
    )

    assert started_second_in_a < started_third_in_a < started_fourth_in_a

    assert run.slots.waiting_count() == 0

    for one_chat in run.chats:
        for one_request_id in one_chat.state.request_order:
            assert one_chat.state.requests[one_request_id].state == RequestState.POSTED


async def test_three_quick_questions_overtake_a_waiting_deep_one() -> None:
    """Shortest job first, seen from the chat: the cheap questions do not wait behind the dear one.

    The deep question arrives second of five and starts last of five. That is the ordering rule
    doing something a reader can see, rather than a rank arithmetic assertion.
    """
    run = await play(DEEP_THEN_THREE_QUICK)

    holder = request_from(run, CHAT_A, "holder")

    deep = request_from(run, CHAT_A, "deep")

    first_quick = request_from(run, CHAT_A, "q1")

    second_quick = request_from(run, CHAT_A, "q2")

    third_quick = request_from(run, CHAT_A, "q3")

    started_holder = started_at_seconds(run, CHAT_A, holder)

    started_deep = started_at_seconds(run, CHAT_A, deep)

    started_first = started_at_seconds(run, CHAT_A, first_quick)

    started_second = started_at_seconds(run, CHAT_A, second_quick)

    started_third = started_at_seconds(run, CHAT_A, third_quick)

    assert started_holder < started_first, "the request already running was displaced"

    assert started_first < started_deep, "the first quick question waited behind the deep one"

    assert started_second < started_deep

    assert started_third < started_deep, "the deep question was not passed by all three"


async def test_an_established_chat_is_served_before_three_newcomers() -> None:
    """Part 4.4's limit, inverted and bounded.

    The established chat's second question arrives before any newcomer and is granted before any
    of them, so the bound on its wait is the slot in front of it rather than the length of the
    stream. Under the old rule it ran fourth of four.
    """
    run = await play(STARVATION_GONE)

    established = request_from(run, CHAT_A, "a-waiting")

    started_established = started_at_seconds(run, CHAT_A, established)

    newcomers = [
        (CHAT_B, "new-1"),
        (CHAT_C, "new-2"),
        (CHAT_D, "new-3"),
    ]

    for one_chat, one_label in newcomers:
        one_request = request_from(run, one_chat, one_label)

        started_newcomer = started_at_seconds(run, one_chat, one_request)

        assert started_established < started_newcomer, (
            f"{one_label} was served before the established chat's waiting question"
        )
