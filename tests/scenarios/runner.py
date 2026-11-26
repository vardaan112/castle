"""Plays one scenario on the fakes, renders what happened, and holds it against the golden.

The run is built from ``FakeClock``, ``MemoryGateway``, ``MemoryEventStore`` and ``SeededIdGen``,
so a scenario replays identically: the only thing that moves time is this module asking it to, and
every id comes from one seeded counter.

**The messages go in through the gateway and come to the actor from this module.** A real
platform's stream is read by ``ActorRegistry`` instead, which is what ``multi.py`` plays a scenario
through; injecting and then submitting is the same two steps in the same order, and it is what puts
the member's own words in the transcript the golden compares. This runner keeps the one actor and
``PassThroughDebouncer``, so its eleven goldens stay about the actor rather than about a window.

**The rendered file has three sections, and the chat is only the first.** A transcript alone cannot
show a retry, an unblocking or a discarded result, because none of them is a message — so the
requests table says where every question ended up and the log section lists the decisions that have
no voice in the chat. All three are deterministic.

``UPDATE_GOLDEN=1`` rewrites the files instead of comparing them.

**A run that ended healthily is held to spec section 11's invariants and one house rule before
it is handed back**, so a scenario cannot pass its golden while its own log breaks a rule. A run
the actor died in is not: its log stops mid-flight, and the failure is the finding worth
reporting.
"""

import os
import pathlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from chatagent.actor.chat_actor import ChatActor, PassThroughDebouncer
from chatagent.actor.decide import ActorConfig
from chatagent.actor.inputs import Incoming
from chatagent.actor.slots import SimpleSlotManager
from chatagent.adapters.clock_fake import FakeClock
from chatagent.adapters.gateway_memory import MemoryGateway, TranscriptEntry, render_transcript
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.store_memory import MemoryEventStore
from chatagent.domain.chat_state import ChatState
from chatagent.domain.events import (
    AmendRejected,
    ChatterIgnored,
    ClarificationAnswered,
    ClarificationAsked,
    ClarificationExpired,
    Event,
    IntakeDecided,
    PostFailed,
    PostIntended,
    PostPart,
    RequestAmended,
    RequestCancelled,
    RequestCreated,
    RequestRequeued,
    RequestUnblocked,
    ResultDiscarded,
    ResultReady,
    WorkerFailed,
    WorkerStarted,
    WorkerSteered,
)
from chatagent.domain.ids import (
    FIRST_REVISION,
    ChatId,
    MessageId,
    PostKey,
    Revision,
    make_chat_id,
    make_user_id,
)
from chatagent.domain.policy import OutboxConfig, post_key_for
from chatagent.domain.requests import Request
from chatagent.intake.rules import IntakeConfig
from chatagent.ports.gateway import RejectedSendError, TransientSendError
from chatagent.sim.invariants import check_invariants
from chatagent.sim.oracle_intake import OracleIntake
from chatagent.sim.worker_fake import FakeWorkerRunner
from tests.scenarios.scenario import (
    ACK_REFERENCE_PREFIX,
    ANSWER_REFERENCE_PREFIX,
    ArmSendFailure,
    At,
    Scenario,
    timeline_of,
)

__all__ = [
    "DRAIN_STEP_SECONDS",
    "MAX_DRAIN_ROUNDS",
    "NO_GAP",
    "SCENARIO_CHAT",
    "SCENARIO_SEED",
    "SCENARIO_START",
    "UPDATE_ENVIRONMENT_VARIABLE",
    "ScenarioRun",
    "arm_the_platform",
    "check_golden",
    "check_rendered",
    "golden_path",
    "goldens_are_being_rewritten",
    "labelled",
    "render_run",
    "resolve_reply",
    "run_scenario",
]

SCENARIO_START = datetime(2026, 1, 1, 9, 0, 0, tzinfo=UTC)

SCENARIO_CHAT: ChatId = make_chat_id("demo-chat")

SCENARIO_SEED = 1

DRAIN_STEP_SECONDS = 1.0

MAX_DRAIN_ROUNDS = 600

UPDATE_ENVIRONMENT_VARIABLE = "UPDATE_GOLDEN"

NOT_UPDATING = ("", "0")

GOLDEN_SUFFIX = ".txt"

NOTHING_PENDING = 0

SECTION_BREAK = "\n\n"

LOG_TIMESTAMP_FORMAT = "%H:%M:%S"

MISSING_SUBJECT = "-"

NO_GAP = 0.0

REQUEST_EVENT_TYPES = (
    RequestAmended,
    AmendRejected,
    RequestCancelled,
    RequestUnblocked,
    RequestRequeued,
    WorkerStarted,
    WorkerSteered,
    WorkerFailed,
    ResultReady,
    ResultDiscarded,
)
"""The logged event types that name a request, so one check covers every one of them."""

LOGGED_EVENT_TYPES = (
    "IntakeDecided",
    "RequestCreated",
    "RequestAmended",
    "AmendRejected",
    "RequestCancelled",
    "RequestUnblocked",
    "RequestRequeued",
    "WorkerStarted",
    "WorkerSteered",
    "WorkerFailed",
    "ResultReady",
    "ResultDiscarded",
    "ChatterIgnored",
    "PostFailed",
    "ClarificationAsked",
    "ClarificationAnswered",
    "ClarificationExpired",
)
"""The event types the log section shows: every decision the chat itself cannot show.

What is left out is named in ``UNLOGGED_EVENT_TYPES`` rather than described here, because this
docstring described it wrongly for two parts: it said intake decisions and all three post events
were left out, while ``IntakeDecided`` and ``PostFailed`` have been in this list throughout, and
it was silent about ``FastTakeReady`` and ``ToolCalled``.

The three clarification events are in because the chat shows only their posts: a question and the
notice that drops it look alike from the transcript, and an answer has no post at all.
"""

UNLOGGED_EVENT_TYPES = (
    "MessageReceived",
    "BurstCollected",
    "PostIntended",
    "PostConfirmed",
    "FastTakeReady",
    "ToolCalled",
)
"""The event types the log section deliberately omits, each because it is already on the page.

A message and a burst are the chat lines above. ``PostIntended`` and ``PostConfirmed`` are the
posts themselves, and ``PostFailed`` is logged because a post that never arrived leaves no line to
read. ``FastTakeReady`` is the ``:fast`` post. ``ToolCalled`` has the tools section of its own.

This exists to be checked against the event union rather than to be read: an event type in neither
tuple is one a golden would never show, and the test that holds the two tuples to the union is what
makes a new event type a decision instead of an omission.
"""


@dataclass(frozen=True)
class ScenarioRun:
    """Everything one played scenario left behind, for the golden and for a test's assertions."""

    scenario: Scenario

    clock: FakeClock

    gateway: MemoryGateway

    store: MemoryEventStore

    intake: OracleIntake

    workers: FakeWorkerRunner

    slots: SimpleSlotManager

    state: ChatState

    version: int

    events: tuple[Event, ...]

    entries: tuple[TranscriptEntry, ...]

    labels: dict[str, MessageId]

    rendered: str

    failure: BaseException | None

    slots_held_at_the_end: int
    """How many slots the chat still held the instant before it shut down.

    Read before ``aclose``, because ``detach`` empties the held table for the chat: a test that
    read it afterwards would compare nought to nought however badly the actor leaked.
    """

    drain_rounds: int


def _request_from_origin(state: ChatState, origin_message_id: MessageId) -> Request:
    """Return the request one message originated.

    Args:
        state: The chat as it stands.
        origin_message_id: The message a label named.

    Returns:
        The request created from it.

    Raises:
        AssertionError: If no request came from that message, which is a scenario that refers to
            an answer that was never asked for.
    """
    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        if one_request.origin_message_id == origin_message_id:
            return one_request

    raise AssertionError(f"no request came from message {origin_message_id}")


def _answer_message_id(state: ChatState, origin_message_id: MessageId) -> MessageId:
    """Return the platform id of the bot's answer to the question one message asked.

    The key is rebuilt rather than parsed out of the state, which is the house rule for a post
    key: the revision is walked from the first up to the one the request has reached, and the
    first confirmed answer is the message a member would be replying to.

    Args:
        state: The chat as it stands.
        origin_message_id: The message whose question was answered.

    Returns:
        The id of the answer post.

    Raises:
        AssertionError: If no answer for that question has been confirmed yet.
    """
    request = _request_from_origin(state, origin_message_id)

    revision_number = FIRST_REVISION

    while revision_number <= request.revision:
        answer_key = post_key_for(request.request_id, revision_number, "full")

        confirmed_id = state.confirmed_posts.get(answer_key)

        if confirmed_id is not None:
            return confirmed_id

        revision_number = Revision(revision_number + 1)

    raise AssertionError(f"no answer has been posted for the question in {origin_message_id}")


def resolve_reply(state: ChatState, labels: dict[str, MessageId], reference: str) -> MessageId:
    """Return the platform message one ``reply_to`` reference names.

    Args:
        state: The chat as it stands.
        labels: The messages the scenario has labelled so far.
        reference: A label, ``answer:<label>`` or ``ack:<label>``.

    Returns:
        The id to reply to.

    Raises:
        AssertionError: If the label is not one the scenario has reached.
    """
    if reference.startswith(ANSWER_REFERENCE_PREFIX):
        label = reference[len(ANSWER_REFERENCE_PREFIX) :]

        origin_id = labelled(labels, label)

        answer_id = _answer_message_id(state, origin_id)

        return answer_id

    if reference.startswith(ACK_REFERENCE_PREFIX):
        label = reference[len(ACK_REFERENCE_PREFIX) :]

        acked_id = labelled(labels, label)

        return acked_id

    plain_id = labelled(labels, reference)

    return plain_id


def labelled(labels: dict[str, MessageId], label: str) -> MessageId:
    """Return the message one label names.

    Args:
        labels: The messages the scenario has labelled so far.
        label: The label to look up.

    Returns:
        The message id.

    Raises:
        AssertionError: If nothing has been labelled that way yet.
    """
    message_id = labels.get(label)

    if message_id is None:
        raise AssertionError(f"the scenario replies to {label!r}, which no earlier step labelled")

    return message_id


def arm_the_platform(gateway: MemoryGateway, arm: ArmSendFailure) -> None:
    """Make the platform refuse the next sends the way one scripted refusal says.

    Args:
        gateway: The platform to arm.
        arm: How many sends to refuse, and whether the refusal is final.
    """
    if arm.permanent:
        gateway.fail_next(arm.count, RejectedSendError(arm.reason))

        return

    gateway.fail_next(arm.count, TransientSendError(arm.retry_after))


async def _play(
    scenario: Scenario,
    clock: FakeClock,
    gateway: MemoryGateway,
    actor: ChatActor,
    labels: dict[str, MessageId],
) -> None:
    """Walk the timeline, advancing the clock to each moment and doing what it says.

    Args:
        scenario: The scenario being played.
        clock: The clock to advance.
        gateway: The platform to inject into and arm.
        actor: The actor to hand each message to.
        labels: The label table, filled in as steps are played.
    """
    moments = timeline_of(scenario.steps, scenario.send_failures)

    for one_moment in moments:
        target_time = SCENARIO_START + timedelta(seconds=one_moment.time_seconds)

        gap_from_now = target_time - clock.now()

        gap = gap_from_now.total_seconds()

        if gap > NO_GAP:
            await clock.advance(gap)

        step = one_moment.step

        if isinstance(step, ArmSendFailure):
            arm_the_platform(gateway, step)

            continue

        _say_it(step, gateway, actor, labels)


def _say_it(
    step: At, gateway: MemoryGateway, actor: ChatActor, labels: dict[str, MessageId]
) -> None:
    """Deliver one member's message and hand it to the actor.

    Args:
        step: What the member said.
        gateway: The platform to deliver through.
        actor: The actor that owns the chat.
        labels: The label table, which this step may add to.
    """
    step_chat_id = make_chat_id(step.chat)

    assert step_chat_id == SCENARIO_CHAT, (
        f"this runner plays one chat, so the step {step.text!r} may not name {step.chat!r}; "
        f"play a scenario across chats through tests/scenarios/multi.py"
    )

    reply_to: MessageId | None = None

    if step.reply_to is not None:
        reply_to = resolve_reply(actor.state, labels, step.reply_to)

    message = gateway.inject(SCENARIO_CHAT, make_user_id(step.user), step.text, reply_to)

    if step.label is not None:
        labels[step.label] = message.message_id

    actor.submit(Incoming(message=message))


async def _drain(clock: FakeClock, actor: ChatActor) -> int:
    """Advance time until the chat has nothing left to do, and say how long that took.

    Args:
        clock: The clock to advance.
        actor: The actor to wait for.

    Returns:
        How many rounds of advancing were needed.
    """
    rounds = 0

    while rounds < MAX_DRAIN_ROUNDS:
        await clock.advance(DRAIN_STEP_SECONDS)

        rounds = rounds + 1

        if actor.failure is not None:
            return rounds

        nothing_is_scheduled = clock.pending_count() == NOTHING_PENDING

        if actor.quiet() and nothing_is_scheduled:
            return rounds

    return rounds


async def run_scenario(scenario: Scenario) -> ScenarioRun:
    """Play one scenario to the end and return everything it left behind.

    Args:
        scenario: The scenario to play.

    Returns:
        The run, including the rendered transcript the golden is compared against.
    """
    clock = FakeClock(SCENARIO_START)

    gateway = MemoryGateway(clock)

    store = MemoryEventStore()

    ids = SeededIdGen(SCENARIO_SEED)

    intake = OracleIntake(ids)

    workers = FakeWorkerRunner(clock, ids, scenario.worker_durations, scenario.worker_failures)

    slots = SimpleSlotManager(clock, ids, hedge_after_s=scenario.hedge_after_s)

    debouncer = PassThroughDebouncer()

    config = ActorConfig(
        intake=IntakeConfig(require_mention=scenario.require_mention),
        outbox=OutboxConfig(),
    )

    actor = ChatActor(
        SCENARIO_CHAT, store, clock, ids, gateway, intake, workers, slots, debouncer, config
    )

    labels: dict[str, MessageId] = {}

    actor.start()

    held_at_the_end = 0

    try:
        await _play(scenario, clock, gateway, actor, labels)

        drain_rounds = await _drain(clock, actor)
    finally:
        held_at_the_end = slots.held_count(SCENARIO_CHAT)

        await actor.aclose()

        await slots.aclose()

    stored_events = await store.read(SCENARIO_CHAT)

    events: list[Event] = []

    for one_stored in stored_events:
        events.append(one_stored.event)

    entries = _entries_of(gateway)

    whole_log = tuple(events)

    if actor.failure is None:
        check_invariants(SCENARIO_CHAT, whole_log, actor.state)

    rendered = render_run(scenario.name, actor.state, whole_log, entries)

    run = ScenarioRun(
        scenario=scenario,
        clock=clock,
        gateway=gateway,
        store=store,
        intake=intake,
        workers=workers,
        slots=slots,
        state=actor.state,
        version=actor.version,
        events=whole_log,
        entries=entries,
        labels=labels,
        rendered=rendered,
        failure=actor.failure,
        slots_held_at_the_end=held_at_the_end,
        drain_rounds=drain_rounds,
    )

    return run


def _entries_of(gateway: MemoryGateway) -> tuple[TranscriptEntry, ...]:
    """Return the transcript entries that belong to the scenario's own chat.

    Args:
        gateway: The platform the scenario ran on.

    Returns:
        The entries for ``SCENARIO_CHAT``, in the order the gateway recorded them.
    """
    collected: list[TranscriptEntry] = []

    for one_entry in gateway.transcript():
        if one_entry.chat_id != SCENARIO_CHAT:
            continue

        collected.append(one_entry)

    entries = tuple(collected)

    return entries


def _parts_by_key(events: tuple[Event, ...]) -> dict[PostKey, PostPart]:
    """Return which part of its request's output each intended post was.

    The part is read off ``PostIntended``, where it is a field, rather than off the end of the
    post key. A key is opaque: a clarification's carries no request and no part at all, and a
    chunked answer's ends in its chunk number, so splitting one would name the wrong thing twice.

    Args:
        events: The whole log, in version order.

    Returns:
        One entry per key the chat ever intended a post under.
    """
    parts: dict[PostKey, PostPart] = {}

    for one_event in events:
        if not isinstance(one_event, PostIntended):
            continue

        parts[one_event.post_key] = one_event.part

    return parts


def _render_requests(state: ChatState, events: tuple[Event, ...]) -> str:
    """Return one line per request: who asked, where it ended and what it asked.

    A request whose post the platform refused for good is annotated with the part that never
    arrived and why. Without that a reader sees POSTED beside a question that was never answered,
    because POSTED means the answer was written down rather than that it reached the chat.

    Which request a refused key belonged to comes from ``post_requests``, which is typed and
    ``None`` for a clarification; such a refusal shows up in the log section instead.

    Args:
        state: The chat as it ended.
        events: The whole log, which says what part each post was.

    Returns:
        The lines, joined by newlines.
    """
    parts_by_key = _parts_by_key(events)

    lines: list[str] = []

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        spec = one_request.spec

        refusals: list[str] = []

        refused_keys = sorted(state.failed_posts)

        for one_key in refused_keys:
            refused_request_id = state.post_requests.get(one_key)

            if refused_request_id != one_request_id:
                continue

            refused_part = parts_by_key[one_key]

            reason = state.failed_posts[one_key]

            refusals.append(f"{refused_part} refused: {reason}")

        refusal_text = ""

        if len(refusals) > 0:
            joined_refusals = "; ".join(refusals)

            refusal_text = f" [{joined_refusals}]"

        line = (
            f"{one_request_id} {one_request.requester} seq={one_request.seq} "
            f"rev={one_request.revision} {one_request.state.value} {spec.cost_class} "
            f'"{spec.question}"{refusal_text}'
        )

        lines.append(line)

    rendered = "\n".join(lines)

    return rendered


def _event_detail(event: Event) -> str:
    """Return the fields of one logged event that a reader of the log wants.

    Args:
        event: The event to describe.

    Returns:
        A short tail for the log line, which is empty when the type says everything.
    """
    if isinstance(event, WorkerStarted):
        started_detail = f"attempt={event.attempt} worker={event.worker_id}"

        return started_detail

    if isinstance(event, WorkerSteered):
        steered_detail = f"worker={event.worker_id}"

        return steered_detail

    if isinstance(event, WorkerFailed):
        failed_detail = (
            f"attempt={event.attempt} reason={event.reason} will_retry={event.will_retry}"
        )

        return failed_detail

    if isinstance(event, ResultReady):
        result_detail = f"attempt={event.attempt}"

        return result_detail

    if isinstance(event, ResultDiscarded):
        discarded_detail = f"reason={event.reason}"

        return discarded_detail

    if isinstance(event, IntakeDecided):
        decided_detail = f"source={event.source} kind={event.decision.kind}"

        return decided_detail

    if isinstance(event, RequestAmended):
        amended_detail = f"mode={event.mode}"

        return amended_detail

    if isinstance(event, AmendRejected):
        rejected_detail = f"reason={event.reason} follow_up={event.follow_up_request_id}"

        return rejected_detail

    if isinstance(event, PostFailed):
        refused_detail = f"reason={event.reason}"

        return refused_detail

    if isinstance(event, RequestCreated):
        created_detail = _created_detail(event)

        return created_detail

    if isinstance(event, ClarificationAsked):
        asked_detail = f'expires_at=+{_seconds_from_start(event.expires_at)}s "{event.question}"'

        return asked_detail

    if isinstance(event, ClarificationAnswered):
        answered_detail = f"answer={event.answer_message_id}"

        return answered_detail

    nothing_to_add = ""

    return nothing_to_add


def _seconds_from_start(moment: datetime) -> str:
    """Return how far past a scenario's start one instant is, as whole seconds.

    The expiry is shown as an offset rather than as a clock time because that is the number the
    scenario wrote down: a reader comparing the golden to the timeline should not have to add.

    Args:
        moment: The instant to describe.

    Returns:
        The offset in seconds, with no decimal part when there is none.
    """
    elapsed = moment - SCENARIO_START

    seconds = elapsed.total_seconds()

    whole_seconds = int(seconds)

    offset_text = str(whole_seconds)

    return offset_text


def _created_detail(event: RequestCreated) -> str:
    """Return what a creation line says beyond the request's id.

    Args:
        event: The creation event.

    Returns:
        The request's state, and what it waits for or replaces when it does either.
    """
    request = event.request

    details = [f"state={request.state.value}"]

    dependency_count = len(request.depends_on)

    if dependency_count > 0:
        dependency_ids: list[str] = []

        for one_dependency_id in request.depends_on:
            dependency_ids.append(one_dependency_id)

        dependency_ids.sort()

        details.append(f"depends_on={','.join(dependency_ids)}")

    if request.replaces is not None:
        details.append(f"replaces={request.replaces}")

    joined = " ".join(details)

    return joined


def _log_subject(event: Event) -> str:
    """Return what one logged event is about: its request, its member, or its message.

    Args:
        event: The event to describe.

    Returns:
        The request id, or the message id, user id or post key for an event that names no request.
    """
    if isinstance(event, ClarificationAsked | ClarificationAnswered | ClarificationExpired):
        asked_user_id = event.user_id

        return asked_user_id

    if isinstance(event, IntakeDecided):
        decided_about = event.message_ids[0]

        return decided_about

    if isinstance(event, ChatterIgnored):
        ignored_message_id = event.message_id

        return ignored_message_id

    if isinstance(event, PostFailed):
        refused_key = event.post_key

        return refused_key

    if isinstance(event, RequestCreated):
        created_request_id = event.request.request_id

        return created_request_id

    if isinstance(event, REQUEST_EVENT_TYPES):
        named_request_id = event.request_id

        return named_request_id

    names_no_request = MISSING_SUBJECT

    return names_no_request


def _log_revision(event: Event) -> str:
    """Return the revision one logged event names, or nothing when it names none.

    Args:
        event: The event to describe.

    Returns:
        The revision with its leading space, or an empty string.
    """
    if isinstance(event, RequestAmended):
        amended_revision = f" rev={event.new_revision}"

        return amended_revision

    if isinstance(
        event, WorkerStarted | WorkerSteered | WorkerFailed | ResultReady | ResultDiscarded
    ):
        carried_revision = f" rev={event.revision}"

        return carried_revision

    if isinstance(event, RequestCreated):
        created_revision = f" rev={event.request.revision}"

        return created_revision

    no_revision = ""

    return no_revision


def _render_log(events: tuple[Event, ...]) -> str:
    """Return one line per decision the chat itself cannot show.

    Args:
        events: The whole log, in version order.

    Returns:
        The lines, joined by newlines.
    """
    lines: list[str] = []

    for one_event in events:
        type_name = type(one_event).__name__

        if type_name not in LOGGED_EVENT_TYPES:
            continue

        stamp = one_event.at.astimezone(UTC).strftime(LOG_TIMESTAMP_FORMAT)

        subject = _log_subject(one_event)

        revision_text = _log_revision(one_event)

        detail = _event_detail(one_event)

        detail_text = ""

        if detail != "":
            detail_text = f" {detail}"

        lines.append(f"[{stamp}] {type_name} {subject}{revision_text}{detail_text}")

    rendered = "\n".join(lines)

    return rendered


def render_run(
    name: str,
    state: ChatState,
    events: tuple[Event, ...],
    entries: tuple[TranscriptEntry, ...],
) -> str:
    """Return the three-section text one run is pinned by.

    Args:
        name: The scenario's name.
        state: The chat as it ended.
        events: The whole log, in version order.
        entries: The chat's transcript entries.

    Returns:
        The chat, the requests table and the curated log, with a trailing newline.
    """
    chat_text = render_transcript(entries)

    requests_text = _render_requests(state, events)

    log_text = _render_log(events)

    sections = [
        f"scenario: {name}",
        f"-- chat --\n{chat_text}",
        f"-- requests --\n{requests_text}",
        f"-- log --\n{log_text}",
    ]

    joined = SECTION_BREAK.join(sections)

    rendered = f"{joined}\n"

    return rendered


def golden_path(name: str) -> pathlib.Path:
    """Return the file one scenario's transcript is kept in.

    Args:
        name: The scenario's name.

    Returns:
        The path under ``tests/scenarios/golden/``.
    """
    here = pathlib.Path(__file__).resolve()

    path = here.parent / "golden" / f"{name}{GOLDEN_SUFFIX}"

    return path


def goldens_are_being_rewritten() -> bool:
    """Report whether this run rewrites the goldens instead of comparing them.

    Returns:
        True when ``UPDATE_GOLDEN`` is set to anything but an empty string or zero.
    """
    wanted = os.environ.get(UPDATE_ENVIRONMENT_VARIABLE, "")

    rewriting = wanted not in NOT_UPDATING

    return rewriting


def check_rendered(name: str, rendered: str) -> None:
    """Compare one rendered run against its golden, or rewrite the golden when asked to.

    It takes the name and the text rather than a run, so that ``multi.py``'s own run type goes
    through this one comparison instead of a second copy of it.

    Args:
        name: The scenario's name, which names its golden file.
        rendered: What the run rendered to.

    Raises:
        AssertionError: If the golden is missing, or the run no longer renders the same way.
    """
    path = golden_path(name)

    if goldens_are_being_rewritten():
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(rendered, encoding="utf-8")

        return

    golden_exists = path.exists()

    assert golden_exists, (
        f"no golden for scenario {name}: write one with "
        f"UPDATE_GOLDEN=1 and read it before committing"
    )

    expected = path.read_text(encoding="utf-8")

    assert rendered == expected, (
        f"scenario {name} no longer renders the way its golden says.\n"
        f"--- golden ---\n{expected}\n--- this run ---\n{rendered}"
    )


def check_golden(run: ScenarioRun) -> None:
    """Compare one run against its golden, or rewrite the golden when asked to.

    Args:
        run: The played scenario.

    Raises:
        AssertionError: If the golden is missing, or the run no longer renders the same way.
    """
    check_rendered(run.scenario.name, run.rendered)
