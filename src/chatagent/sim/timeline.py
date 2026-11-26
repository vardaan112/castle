"""Seeded timelines: what a chat's traffic looks like, decided before anything runs.

``generate(seed, profile)`` returns a ``Timeline`` and nothing else: no clock, no actor, no model.
That separation is what makes a simulation reproducible. The driver that plays one is part 8.2's;
this module only decides what will happen, so a failing seed can be printed, re-generated and
replayed without the run that found it.

**A message carries its own ground truth.** Each one knows whether it is a question, a follow-up, an
amendment, a cancel, chatter or a pronoun-only line, and a question knows its cost class. The text
is then written so that its *phrases imply the same thing*: a quick question says "price", a deep
one says "deep dive", a cancel says a stop phrase. So a classifier reading the text and a classifier
reading the label agree by construction, and a disagreement is a real defect rather than a quirk of
how the generator phrased something.

Failures and crash points are decided here too, against message positions rather than wall-clock
times, so they survive a replay at any speed. Crash points are generated from every profile but
nothing consumes them until part 9.1.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from chatagent.domain.requests import CostClass
from chatagent.sim.rng import Rng
from chatagent.sim.worker_fake import DURATION_BY_COST_CLASS, STEER_BOUNDARIES

__all__ = [
    "CHATTER_LINES",
    "EVERY_PROFILE",
    "PRONOUN_LINES",
    "FailureKind",
    "MessageLabel",
    "PlannedCrash",
    "PlannedFailure",
    "PlannedMessage",
    "Profile",
    "Timeline",
    "generate",
    "late_in_the_work",
    "ticker_in",
]

Profile = Literal["calm", "busy", "chaotic"]

EVERY_PROFILE: tuple[Profile, ...] = ("calm", "busy", "chaotic")

MessageLabel = Literal[
    "question",
    "follow_up",
    "amend_narrowing",
    "amend_broadening",
    "cancel",
    "chatter",
    "pronoun",
]

EVERY_LABEL: tuple[MessageLabel, ...] = (
    "question",
    "follow_up",
    "amend_narrowing",
    "amend_broadening",
    "cancel",
    "chatter",
    "pronoun",
)

FailureKind = Literal[
    "rate_limited",
    "server_error",
    "timeout",
    "budget_breach",
    "send_transient",
    "send_permanent",
]

EVERY_FAILURE_KIND: tuple[FailureKind, ...] = (
    "rate_limited",
    "server_error",
    "timeout",
    "budget_breach",
    "send_transient",
    "send_permanent",
)

CrashBoundary = Literal["before_append", "after_append", "mid_delivery", "mid_worker"]

EVERY_CRASH_BOUNDARY: tuple[CrashBoundary, ...] = (
    "before_append",
    "after_append",
    "mid_delivery",
    "mid_worker",
)

MEMBER_NAMES = ("alice", "bob", "carol", "dave", "erin", "frank")

TICKERS = ("NVDA", "AMD", "AAPL", "MSFT", "QQQ", "SPY")

LATE_AMENDMENT_SHARE = 0.4
"""How often an amendment is moved to arrive inside its target's last chunk.

Not all of them: an amendment that always arrived late would be as unrepresentative as one that
never did, and the ordinary case, where a steer is applied, has to stay the common one.
"""

STEER_THRESHOLD_MS = 5000
"""How old a run must be before the actor steers rather than restarts, in milliseconds.

It mirrors ``DEFAULT_RESTART_THRESHOLD_S`` in ``actor/decide.py``. The generator needs it to aim an
amendment at a window the actor will actually steer in, and a timeline that aimed anywhere else
produced 29 restarts for every steer.
"""

STOP_PHRASES = ("never mind", "forget it", "cancel that", "stop that one actually")

CHATTER_LINES = ("morning all", "ha", "same here", "nice one", "brb")

PRONOUN_LINES = ("what about it?", "and that one?", "how about now?")

MIN_MEMBERS = 2

MAX_MEMBERS = 6

MIN_CHATS = 1

MAX_CHATS = 3

FIRST_INDEX = 0


class ProfileShape(BaseModel):
    """How much traffic one profile generates and how often it goes wrong."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages_low: int = Field(ge=1)

    messages_high: int = Field(ge=1)

    gap_low_ms: int = Field(ge=1)

    gap_high_ms: int = Field(ge=1)

    label_weights: tuple[tuple[MessageLabel, int], ...]

    failure_percent: int = Field(ge=0, le=100)

    crash_percent: int = Field(ge=0, le=100)

    burst_split_percent: int = Field(ge=0, le=100)


CALM = ProfileShape(
    messages_low=4,
    messages_high=10,
    gap_low_ms=800,
    gap_high_ms=6000,
    label_weights=(
        ("question", 60),
        ("follow_up", 10),
        ("amend_narrowing", 5),
        ("amend_broadening", 5),
        ("cancel", 3),
        ("chatter", 12),
        ("pronoun", 5),
    ),
    failure_percent=5,
    crash_percent=0,
    burst_split_percent=10,
)

BUSY = ProfileShape(
    messages_low=12,
    messages_high=26,
    gap_low_ms=120,
    gap_high_ms=1500,
    label_weights=(
        ("question", 40),
        ("follow_up", 14),
        ("amend_narrowing", 10),
        ("amend_broadening", 10),
        ("cancel", 8),
        ("chatter", 10),
        ("pronoun", 8),
    ),
    failure_percent=20,
    crash_percent=10,
    burst_split_percent=30,
)

CHAOTIC = ProfileShape(
    messages_low=24,
    messages_high=48,
    gap_low_ms=20,
    gap_high_ms=400,
    label_weights=(
        ("question", 30),
        ("follow_up", 15),
        ("amend_narrowing", 13),
        ("amend_broadening", 13),
        ("cancel", 12),
        ("chatter", 9),
        ("pronoun", 8),
    ),
    failure_percent=45,
    crash_percent=35,
    burst_split_percent=45,
)

SHAPES: dict[Profile, ProfileShape] = {"calm": CALM, "busy": BUSY, "chaotic": CHAOTIC}

COST_WEIGHTS: tuple[tuple[CostClass, int], ...] = (("quick", 55), ("medium", 30), ("deep", 15))

DURATION_BOUNDS: dict[CostClass, tuple[int, int]] = {
    "quick": (400, 2500),
    "medium": (2000, 9000),
    "deep": (8000, 30000),
}
"""How long a worker takes per cost class, in milliseconds, low and high."""


class PlannedMessage(BaseModel):
    """One message a timeline will deliver, with the ground truth about what it means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)

    at_ms: int = Field(ge=0)

    chat: str = Field(min_length=1)

    sender: str = Field(min_length=1)

    text: str = Field(min_length=1)

    label: MessageLabel

    cost_class: CostClass | None = None

    replies_to: int | None = None

    duration_ms: int | None = None

    continues_a_burst: bool = False


class PlannedFailure(BaseModel):
    """One thing that will go wrong, named against the message that provokes it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_index: int = Field(ge=0)

    kind: FailureKind


class PlannedCrash(BaseModel):
    """One process death, at a step boundary rather than at a time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_index: int = Field(ge=0)

    boundary: CrashBoundary


class Timeline(BaseModel):
    """Everything one seed decides, before anything runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int

    profile: Profile

    chats: tuple[str, ...]

    members: tuple[str, ...]

    messages: tuple[PlannedMessage, ...]

    failures: tuple[PlannedFailure, ...]

    crashes: tuple[PlannedCrash, ...]


def question_text(cost_class: CostClass, ticker: str) -> str:
    """Return a question whose words imply the cost class it is labelled with.

    The oracle reads the label, but a text classifier reads the words, and the two have to agree or
    a simulation would disagree with itself for reasons nobody could trace.

    Args:
        cost_class: What the question is labelled.
        ticker: The symbol it is about.

    Returns:
        The question.
    """
    if cost_class == "quick":
        return f"what's the price of {ticker}?"

    if cost_class == "medium":
        return f"how has {ticker} done over the last year?"

    return f"do a deep dive on {ticker}'s last quarter"


def generate(seed: int, profile: Profile) -> Timeline:
    """Return the timeline one seed and one profile decide on.

    Args:
        seed: The seed, which fixes every choice below.
        profile: Which traffic shape to generate.

    Returns:
        The timeline.

    Raises:
        ValueError: If the profile is not one this module knows.
    """
    shape = SHAPES.get(profile)

    if shape is None:
        profile_message = f"unknown profile {profile!r}, expected one of {EVERY_PROFILE}"

        raise ValueError(profile_message)

    generator = Rng(seed)

    member_count = generator.between(MIN_MEMBERS, MAX_MEMBERS)

    members: list[str] = []

    index = 0

    while index < member_count:
        members.append(MEMBER_NAMES[index])

        index = index + 1

    chat_count = generator.between(MIN_CHATS, MAX_CHATS)

    chats: list[str] = []

    index = 0

    while index < chat_count:
        chats.append(f"chat-{index + 1}")

        index = index + 1

    message_count = generator.between(shape.messages_low, shape.messages_high)

    messages = _planned_messages(generator, shape, members, chats, message_count)

    failures = _planned_failures(generator, shape, messages)

    crashes = _planned_crashes(generator, shape, messages)

    built = Timeline(
        seed=seed,
        profile=profile,
        chats=tuple(chats),
        members=tuple(members),
        messages=tuple(messages),
        failures=tuple(failures),
        crashes=tuple(crashes),
    )

    return built


def _planned_messages(
    generator: Rng,
    shape: ProfileShape,
    members: list[str],
    chats: list[str],
    message_count: int,
) -> list[PlannedMessage]:
    """Return the messages one timeline will deliver, in arrival order.

    A label that needs something earlier to refer to falls back to a plain question when there is
    nothing yet, so the first message of a run is never an amendment to a request that does not
    exist.

    Args:
        generator: Where every choice comes from.
        shape: The profile's traffic shape.
        members: Who is in the chats.
        chats: Which chats exist.
        message_count: How many messages to plan.

    Returns:
        The messages.
    """
    planned: list[PlannedMessage] = []

    ticker_of: dict[int, str] = {}

    class_of: dict[int, CostClass] = {}

    at_ms = 0

    answerable: list[int] = []

    index = 0

    while index < message_count:
        gap = generator.between(shape.gap_low_ms, shape.gap_high_ms)

        at_ms = at_ms + gap

        chat = generator.pick(chats)

        sender = generator.pick(members)

        label = generator.weighted_pick(list(shape.label_weights))

        needs_a_target = label in ("follow_up", "amend_narrowing", "amend_broadening", "cancel")

        if needs_a_target and len(answerable) == 0:
            label = "question"

        replies_to: int | None = None

        if needs_a_target and len(answerable) > 0:
            interrupting = _targets_still_working(planned, class_of, answerable, at_ms)

            if len(interrupting) > 0:
                replies_to = generator.pick(interrupting)
            else:
                replies_to = generator.pick(answerable)

            amends = label in ("amend_narrowing", "amend_broadening")

            if amends and generator.chance(LATE_AMENDMENT_SHARE):
                late_at = late_in_the_work(planned, class_of, replies_to, at_ms)

                if late_at is not None:
                    at_ms = late_at

        cost_class: CostClass | None = None

        duration_ms: int | None = None

        if label in ("question", "follow_up", "amend_narrowing", "amend_broadening"):
            chosen_class = generator.weighted_pick(list(COST_WEIGHTS))

            inherited_ticker: str | None = None

            narrows_its_target = label == "amend_narrowing" and replies_to is not None

            if narrows_its_target:
                assert replies_to is not None

                inherited_class = class_of.get(replies_to)

                if inherited_class is not None:
                    chosen_class = inherited_class

                inherited_ticker = ticker_of.get(replies_to)

            cost_class = chosen_class

            bounds = DURATION_BOUNDS[chosen_class]

            duration_ms = generator.between(bounds[0], bounds[1])

            text = _cost_text(generator, label, chosen_class, inherited_ticker)

            ticker_of[index] = ticker_in(text)

            class_of[index] = chosen_class
        else:
            text = _no_cost_text(generator, label)

        continues_a_burst = False

        if index > FIRST_INDEX and generator.chance(shape.burst_split_percent / 100.0):
            continues_a_burst = True

        one_message = PlannedMessage(
            index=index,
            at_ms=at_ms,
            chat=chat,
            sender=sender,
            text=text,
            label=label,
            cost_class=cost_class,
            replies_to=replies_to,
            duration_ms=duration_ms,
            continues_a_burst=continues_a_burst,
        )

        planned.append(one_message)

        if label in ("question", "follow_up"):
            answerable.append(index)

        index = index + 1

    return planned


def _no_cost_text(generator: Rng, label: MessageLabel) -> str:
    """Return text for a message that starts no work.

    Args:
        generator: Where the phrase choice comes from.
        label: Which of the three no-cost labels this is.

    Returns:
        The text.
    """
    if label == "cancel":
        return generator.pick(list(STOP_PHRASES))

    if label == "chatter":
        return generator.pick(list(CHATTER_LINES))

    return generator.pick(list(PRONOUN_LINES))


def late_in_the_work(
    planned: list[PlannedMessage],
    class_of: dict[int, CostClass],
    target_index: int,
    earliest_ms: int,
) -> int | None:
    """Return an instant inside the last chunk of a target's work, or None when there is none.

    Some amendments have to arrive **late**: a steer is only refused once a worker is past its last
    tool boundary, and that refusal is the only way a stale answer exists for the revision fence to
    catch. Measured before this existed, `steers_refused` was 0 across 60 runs, so the fence and
    the cancelled-answer guard were both unreachable.

    The schedule alone never produced one. Gaps between messages run to a few seconds while a deep
    request runs for three minutes, so every amendment to a deep request landed in its first chunk;
    and a quick request's last chunk is half a second in, far below the five seconds a run must be
    old before the actor steers at all. Medium requests were the only overlap, with four cases in
    120 timelines.

    So this moves one message rather than hoping. It never moves a message earlier, which would
    break the ordering the whole timeline is built on, and it returns None when the window has
    already passed.

    The landing point is half way into the last chunk rather than a fixed margin past its start, so
    it cannot overshoot the end of the work whatever the durations become. A fixed margin needed a
    guard against overshooting that no duration in this build could reach, which is dead code
    pretending to be a safety net.

    ``class_of`` is indexed rather than looked up with a default, because only a question or a
    follow-up is ever answerable and both always carry a cost class. A ``None`` branch here was
    unreachable for the same reason.

    Args:
        planned: The messages already planned.
        class_of: Each planned message's cost class.
        target_index: The request being amended, which is always answerable.
        earliest_ms: The instant the amendment would otherwise arrive, which it may not precede.

    Returns:
        An instant in the target's final chunk, or None when there is no reachable window.
    """
    one_class = class_of[target_index]

    target = planned[target_index]

    work_ms = int(1000.0 * DURATION_BY_COST_CLASS[one_class])

    chunk_ms = work_ms // STEER_BOUNDARIES

    last_chunk_opens = target.at_ms + chunk_ms * (STEER_BOUNDARIES - 1)

    run_is_old_enough = last_chunk_opens - target.at_ms > STEER_THRESHOLD_MS

    if not run_is_old_enough:
        return None

    landing_ms = last_chunk_opens + chunk_ms // 2

    if landing_ms < earliest_ms:
        return None

    return landing_ms


def _targets_still_working(
    planned: list[PlannedMessage],
    class_of: dict[int, CostClass],
    answerable: list[int],
    at_ms: int,
) -> list[int]:
    """Return the targets whose work an amendment arriving now would actually interrupt.

    Picking a target uniformly from everything answerable was the last reason the revision fence
    stayed unreachable. An amendment to a request that already finished is applied to a settled
    request, which steers nothing; the interesting case is an amendment landing while a worker is
    mid-run, and that only happens if the target is chosen for it.

    The window is the one the actor's own rule needs: the amendment has to arrive **more than**
    ``STEER_THRESHOLD_MS`` after its target, so the run is old enough to be worth keeping, and
    **before** the work ends. A deep request, at three minutes, is where that window is wide, which
    is why aiming at one matters more than scheduling differently.

    The durations are the fake worker's own, imported rather than restated: a second copy here
    would let the generator aim at a window the worker does not have.

    Args:
        planned: The messages already planned.
        class_of: Each planned message's cost class.
        answerable: The indices an amendment may target.
        at_ms: When the amendment would arrive.

    Returns:
        The subset still working, which may be empty.
    """
    interrupting: list[int] = []

    for one_index in answerable:
        one_class = class_of[one_index]

        target = planned[one_index]

        since_ms = at_ms - target.at_ms

        work_ms = int(1000.0 * DURATION_BY_COST_CLASS[one_class])

        old_enough = since_ms > STEER_THRESHOLD_MS

        still_running = since_ms < work_ms

        if old_enough and still_running:
            interrupting.append(one_index)

    return interrupting


def ticker_in(text: str) -> str:
    """Return the symbol one planned text names, or the empty string when it names none.

    The timeline has to know which symbol each message used so a narrowing amendment can reuse its
    target's. It is read back out of the text rather than carried alongside it, because the text is
    what both the oracle and a real classifier read, and a field that disagreed with the words
    would be a second truth.

    Args:
        text: The planned text.

    Returns:
        The symbol, or the empty string.
    """
    for one_ticker in TICKERS:
        if one_ticker in text:
            return one_ticker

    return ""


def _cost_text(
    generator: Rng,
    label: MessageLabel,
    cost_class: CostClass,
    inherited_ticker: str | None = None,
) -> str:
    """Return text whose words imply both the label and the cost class it is given.

    The function is split from the no-cost one so that neither carries a branch the other makes
    unreachable: a cancel never has a cost class and a question always does, so one function taking
    an optional class would have had a dead arm whichever way it was written.

    ``inherited_ticker`` is what lets a narrowing amendment name the same symbol as the request it
    narrows. Without it the symbol was drawn fresh, so an amendment almost never kept its target's
    ticker and the actor restarted the worker instead of steering it.

    Args:
        generator: Where the symbol choice comes from.
        label: What the message is.
        cost_class: Its cost class.
        inherited_ticker: The symbol to reuse, or None to draw one.

    Returns:
        The text.
    """
    ticker = generator.pick(list(TICKERS))

    if inherited_ticker is not None:
        ticker = inherited_ticker

    if label == "amend_narrowing":
        return f"make that just {ticker} and nothing else"

    if label == "amend_broadening":
        return f"actually do a deep dive on {ticker} too"

    return question_text(cost_class, ticker)


def _planned_failures(
    generator: Rng, shape: ProfileShape, messages: list[PlannedMessage]
) -> list[PlannedFailure]:
    """Return the failures one timeline will inject.

    Only a message that starts work can fail, because the other kinds reach no worker and no send.

    Args:
        generator: Where every choice comes from.
        shape: The profile's traffic shape.
        messages: The messages already planned.

    Returns:
        The failures, in message order.
    """
    planned: list[PlannedFailure] = []

    for one_message in messages:
        if one_message.cost_class is None:
            continue

        if not generator.chance(shape.failure_percent / 100.0):
            continue

        kind = generator.pick(list(EVERY_FAILURE_KIND))

        planned.append(PlannedFailure(message_index=one_message.index, kind=kind))

    return planned


def _planned_crashes(
    generator: Rng, shape: ProfileShape, messages: list[PlannedMessage]
) -> list[PlannedCrash]:
    """Return the crash points one timeline will take, which nothing consumes until part 9.1.

    Args:
        generator: Where every choice comes from.
        shape: The profile's traffic shape.
        messages: The messages already planned.

    Returns:
        The crash points, in message order.
    """
    planned: list[PlannedCrash] = []

    for one_message in messages:
        if not generator.chance(shape.crash_percent / 100.0):
            continue

        boundary = generator.pick(list(EVERY_CRASH_BOUNDARY))

        planned.append(PlannedCrash(message_index=one_message.index, boundary=boundary))

    return planned
