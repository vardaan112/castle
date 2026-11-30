"""OracleIntake: a classifier made of three readable rules, so a scenario is predictable by eye.

It stands where part 5.1's model stands and answers the same question: what is this burst
about. The rules are the ones part 4.3's brief names — a reply amends what it replies to, "and ..."
or "compare" depends on the sender's last question, anything else is new — plus the two lookups a
question needs before a worker can run: which tickers it mentions and what it will cost.

It returns a decision carrying a fresh ``model_call_id``, so the actor records the burst as decided
by the model rather than by the rules, which is what a real classifier's answer would look like.

**A reply resolves whatever state its target is in, not only a live one**, which is a deliberate
widening of the part brief's wording. ``decide`` is still what rules on the target: POSTED becomes
a follow-up request and cancelled or failed becomes a new question.
"""

from collections.abc import Mapping

from chatagent.actor.inputs import IntakeResolved
from chatagent.domain.chat_state import ChatState, request_for_platform_message
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.fields import evolve
from chatagent.domain.ids import MessageId, RequestId, Seq, UserId
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import MAX_TICKERS, CostClass, Ticker
from chatagent.ports.ids import IdGen
from chatagent.sim.rng import Rng
from chatagent.sim.timeline import CHATTER_LINES, PRONOUN_LINES

__all__ = [
    "AND_PREFIX",
    "COMPARE_WORD",
    "DEEP_PHRASES",
    "KNOWN_TICKERS",
    "QUICK_PHRASES",
    "OracleIntake",
    "applicable_to",
    "perturbed",
]

KNOWN_TICKERS: tuple[Ticker, ...] = ("NVDA", "AMD", "AAPL", "MSFT", "QQQ", "SPY", "TSM", "INTC")

DEEP_PHRASES = ("deep dive", "analysis")

QUICK_PHRASES = ("price",)

AND_PREFIX = "and "

COMPARE_WORD = "compare"

BURST_SEPARATOR = " "

NEW_KIND = "new"

AMEND_KIND = "amend"

CHATTER_KIND = "chatter"

HIGH_CONFIDENCE = "high"

DEEP_COST: CostClass = "deep"

QUICK_COST: CostClass = "quick"

MEDIUM_COST: CostClass = "medium"

NO_QUESTION = ""

AMEND_MARKERS = ("make it", "make that", "instead", "i meant", "actually")
"""The words that mark a reply as changing an earlier request rather than asking something new.

A reply alone cannot tell the two apart, and treating every reply as an amendment was wrong in a
way that hid two defects at once: a follow-up naming a different symbol became an amendment whose
tickers were not a subset of its target's, so the actor restarted the worker instead of steering
it; and because the follow-up never became a request of its own, it never carried a dependency, so
`RequestUnblocked` appeared twice across forty-five simulation runs instead of twenty-five.

The rule lives here, with the classifier, rather than in `timeline`. The first version keyed on the
generator's two phrasings and broke the scenario suite, whose amendments say "make it the last five
years for NVDA instead" and "actually I meant AMD". A classifier that only understood one caller's
wording was not a classifier. `tests/unit/sim/test_amend_markers.py` holds the generator to
producing text this reads correctly, which is the dependency in the right direction.
"""

NO_NOISE = 0.0

ALL_NOISE = 1.0

NEXT_COST_CLASS: Mapping[CostClass, CostClass] = {
    "quick": "medium",
    "medium": "deep",
    "deep": "quick",
}
"""What a misread cost class becomes, so a wrong budget and a wrong duration both get exercised."""


def _burst_text(burst: tuple[ChatMessage, ...]) -> str:
    """Return one burst's messages as a single question.

    Args:
        burst: The messages the window collected, in arrival order.

    Returns:
        Their texts joined by a space.
    """
    texts: list[str] = []

    for one_message in burst:
        texts.append(one_message.text)

    joined = BURST_SEPARATOR.join(texts)

    return joined


def _words_of(text: str) -> list[str]:
    """Return the upper-case words of one text, with punctuation treated as a separator.

    Args:
        text: The text to split.

    Returns:
        One entry per run of letters and digits, upper-cased.
    """
    spaced_characters: list[str] = []

    for one_character in text:
        if one_character.isalnum():
            spaced_characters.append(one_character)

            continue

        spaced_characters.append(BURST_SEPARATOR)

    spaced_text = "".join(spaced_characters)

    raw_words = spaced_text.split()

    words: list[str] = []

    for one_word in raw_words:
        words.append(one_word.upper())

    return words


def tickers_in(text: str) -> tuple[Ticker, ...]:
    """Return the known tickers one text names, in the order it names them.

    Whole words only, so a ticker inside a longer word is not a mention. Repeats are dropped,
    because a decision may not name the same ticker twice.

    Args:
        text: The burst's text.

    Returns:
        The tickers found, at most as many as a decision may carry.
    """
    words = _words_of(text)

    found: list[Ticker] = []

    for one_word in words:
        word_is_a_ticker = one_word in KNOWN_TICKERS

        if not word_is_a_ticker:
            continue

        word_is_a_repeat = one_word in found

        if word_is_a_repeat:
            continue

        found.append(one_word)

    kept = found[:MAX_TICKERS]

    tickers = tuple(kept)

    return tickers


def cost_class_for(text: str) -> CostClass:
    """Return what a question of this text will cost to answer.

    Args:
        text: The burst's text.

    Returns:
        ``deep`` for a deep dive or an analysis, ``quick`` for a price, ``medium`` otherwise.
    """
    lowered = text.lower()

    for one_phrase in DEEP_PHRASES:
        if one_phrase in lowered:
            return DEEP_COST

    for one_phrase in QUICK_PHRASES:
        if one_phrase in lowered:
            return QUICK_COST

    return MEDIUM_COST


def _request_from_an_origin_message(state: ChatState, message_id: MessageId) -> RequestId | None:
    """Return the request one message originated, or None when it originated none.

    Args:
        state: The chat as it stands.
        message_id: A platform message id, which may be anyone's.

    Returns:
        The request created from that message, or None.
    """
    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        if one_request.origin_message_id == message_id:
            return one_request_id

    nothing_came_from_it = None

    return nothing_came_from_it


def _reply_target(state: ChatState, last_message: ChatMessage) -> RequestId | None:
    """Return the request a reply is about, when the sender owns it.

    Three things can be replied to: the question itself, the ack reaction that sits on it, and
    one of the bot's own answers. The first two share a platform id, because a reaction is not a
    message, so both resolve through the origin lookup.

    Args:
        state: The chat as it stands.
        last_message: The burst's last message, whose reply the fake reads.

    Returns:
        The request the reply amends, or None when nothing of the sender's resolves.
    """
    replied_to_id = last_message.reply_to

    if replied_to_id is None:
        return None

    target_id = request_for_platform_message(state, replied_to_id)

    if target_id is None:
        target_id = _request_from_an_origin_message(state, replied_to_id)

    if target_id is None:
        return None

    target = state.requests[target_id]

    sender_owns_it = target.requester == last_message.sender

    if not sender_owns_it:
        return None

    return target_id


def _latest_request_before(state: ChatState, sender: UserId, origin_seq: Seq) -> RequestId | None:
    """Return the sender's most recent question ahead of this one, or None when they asked none.

    Args:
        state: The chat as it stands.
        sender: The member whose questions to look at.
        origin_seq: The position the new request will take.

    Returns:
        The id of the sender's latest earlier request, or None.
    """
    best_id: RequestId | None = None

    best_seq: Seq = Seq(0)

    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        sender_owns_it = one_request.requester == sender

        if not sender_owns_it:
            continue

        request_is_earlier = one_request.seq < origin_seq

        if not request_is_earlier:
            continue

        nothing_found_yet = best_id is None

        request_is_later = one_request.seq > best_seq

        if nothing_found_yet or request_is_later:
            best_id = one_request_id

            best_seq = one_request.seq

    return best_id


def _follows_an_earlier_question(text: str) -> bool:
    """Report whether a burst reads as a follow-on to the sender's last question.

    Args:
        text: The burst's text.

    Returns:
        True when it opens with "and " or mentions comparing.
    """
    lowered = text.lower()

    opens_with_and = lowered.startswith(AND_PREFIX)

    mentions_comparing = COMPARE_WORD in lowered

    follows_on = opens_with_and or mentions_comparing

    return follows_on


def _burst_of(state: ChatState, message_ids: tuple[MessageId, ...]) -> tuple[ChatMessage, ...]:
    """Return the messages of a burst this chat really holds, in the given order.

    Args:
        state: The chat as it stands.
        message_ids: The ids the window named.

    Returns:
        The messages behind those ids, without the ones the chat does not hold.
    """
    collected: list[ChatMessage] = []

    for one_message_id in message_ids:
        if one_message_id not in state.messages:
            continue

        collected.append(state.messages[one_message_id])

    burst = tuple(collected)

    return burst


class OracleIntake:
    """Classifies a burst by three rules, so a scenario's outcome is predictable by reading it."""

    def __init__(self, ids: IdGen, noise: float = NO_NOISE, rng: Rng | None = None) -> None:
        """Start a classifier that mints a call id for every decision it makes.

        Args:
            ids: Where each decision's model call id comes from.
            noise: The share of bursts to misclassify, from nought to one. A real classifier is
                wrong sometimes, and every invariant has to hold anyway, so a simulation that
                could only run a perfect classifier would be testing the easy half.
            rng: Where a misclassification's choices come from, required once noise is above
                nought so that a failing seed can be replayed exactly.

        Raises:
            ValueError: If noise is outside nought to one, or is above nought with no generator.
        """
        noise_is_out_of_range = noise < NO_NOISE or noise > ALL_NOISE

        if noise_is_out_of_range:
            range_message = f"noise must be between {NO_NOISE} and {ALL_NOISE}, got {noise}"

            raise ValueError(range_message)

        noise_without_a_generator = noise > NO_NOISE and rng is None

        if noise_without_a_generator:
            unseeded_message = "noise needs a seeded Rng, or a failing seed could not be replayed"

            raise ValueError(unseeded_message)

        self._ids = ids

        self._noise = noise

        self._rng = rng

        self.decisions: list[IntakeDecision] = []

        self.misclassified: list[tuple[IntakeDecision, IntakeDecision]] = []

    async def run(
        self,
        state: ChatState,
        message_ids: tuple[MessageId, ...],
        hint: RequestId | None,
        cancel_candidate_ids: tuple[RequestId, ...] = (),
    ) -> IntakeResolved:
        """Classify one burst.

        ``hint`` is ignored: this fake resolves the reply itself, from the same state, so its
        answer does not depend on which of the rules referred the burst. ``cancel_candidate_ids``
        is ignored too: this oracle emits only ``new``, ``amend`` and ``chatter``, so it has no
        way to name a cancel target and the rules settle every cancel it ever sees.

        Args:
            state: The chat as it stood when the effect was decided.
            message_ids: The burst's messages, in arrival order.
            hint: The request the rules resolved, which this fake re-derives.
            cancel_candidate_ids: What an open cancel question offered, which this fake ignores.

        Returns:
            The decision, the burst it is about and the call id that stands for the model.
        """
        burst = _burst_of(state, message_ids)

        truth = self._decide_about(state, burst)

        decision = self._with_noise(truth, burst)

        self.decisions.append(decision)

        model_call_id = self._ids.new_model_call_id()

        resolved = IntakeResolved(
            message_ids=message_ids, decision=decision, model_call_id=model_call_id, fell_back=False
        )

        return resolved

    def _with_noise(self, truth: IntakeDecision, burst: tuple[ChatMessage, ...]) -> IntakeDecision:
        """Return the decision a noisy classifier would give instead, or the true one.

        Every perturbation below is a decision the system must cope with, not one it may reject:
        each is structurally valid, so what is being tested is the actor's handling of a wrong
        answer rather than its handling of a malformed one. A classifier that invented an illegal
        decision would be a different fault, and the actor's own guards already cover it.

        Args:
            truth: What this burst really is.
            burst: The messages, for text a perturbation may need.

        Returns:
            The decision to act on.
        """
        if self._rng is None:
            return truth

        misclassify = self._rng.chance(self._noise)

        if not misclassify:
            return truth

        choices = applicable_to(truth)

        nothing_applies = len(choices) == 0

        if nothing_applies:
            return truth

        chosen = self._rng.pick(choices)

        wrong = perturbed(truth, chosen, burst)

        self.misclassified.append((truth, wrong))

        return wrong

    def _decide_about(self, state: ChatState, burst: tuple[ChatMessage, ...]) -> IntakeDecision:
        """Return what this burst is about.

        Args:
            state: The chat as it stands.
            burst: The messages the window collected.

        Returns:
            The decision, which is chatter when the chat holds none of the burst's messages.
        """
        message_count = len(burst)

        if message_count == 0:
            nothing_to_read = IntakeDecision(
                kind=CHATTER_KIND,
                target_request_id=None,
                standalone_question=NO_QUESTION,
                tickers=(),
                depends_on=frozenset(),
                cost_class=MEDIUM_COST,
                confidence=HIGH_CONFIDENCE,
            )

            return nothing_to_read

        text = _burst_text(burst)

        burst_is_small_talk = _is_small_talk(text)

        if burst_is_small_talk:
            small_talk = IntakeDecision(
                kind=CHATTER_KIND,
                target_request_id=None,
                standalone_question=NO_QUESTION,
                tickers=(),
                depends_on=frozenset(),
                cost_class=MEDIUM_COST,
                confidence=HIGH_CONFIDENCE,
            )

            return small_talk

        tickers = tickers_in(text)

        cost_class = cost_class_for(text)

        last_message = burst[-1]

        target_id = _reply_target(state, last_message)

        reply_amends = _text_amends(text)

        if target_id is not None and not reply_amends:
            follow_on = IntakeDecision(
                kind=NEW_KIND,
                target_request_id=None,
                standalone_question=text,
                tickers=tickers,
                depends_on=frozenset([target_id]),
                cost_class=cost_class,
                confidence=HIGH_CONFIDENCE,
            )

            return follow_on

        if target_id is not None:
            amendment = IntakeDecision(
                kind=AMEND_KIND,
                target_request_id=target_id,
                standalone_question=text,
                tickers=tickers,
                depends_on=frozenset(),
                cost_class=cost_class,
                confidence=HIGH_CONFIDENCE,
            )

            return amendment

        depends_on: frozenset[RequestId] = frozenset()

        follows_on = _follows_an_earlier_question(text)

        if follows_on:
            origin = burst[0]

            earlier_id = _latest_request_before(state, origin.sender, origin.seq)

            if earlier_id is not None:
                depends_on = frozenset([earlier_id])

        question = IntakeDecision(
            kind=NEW_KIND,
            target_request_id=None,
            standalone_question=text,
            tickers=tickers,
            depends_on=depends_on,
            cost_class=cost_class,
            confidence=HIGH_CONFIDENCE,
        )

        return question


def applicable_to(truth: IntakeDecision) -> list[str]:
    """Return the misreadings that would really change one decision.

    Choosing from all four regardless of the decision made ``noise`` mean less than it said: half
    of every draw was a no-op, because losing a target that is already absent and ignoring a burst
    that is already chatter both leave the decision alone. Measured over forty seeds of the busy
    profile, 48% of perturbations changed nothing, so a nominal noise of one in ten misclassified
    about one in twenty. Choosing only from what applies makes the number honest.

    Args:
        truth: What the burst really is.

    Returns:
        The names of the misreadings that would change it, which may be empty.
    """
    applicable: list[str] = ["wrong_cost"]

    burst_is_already_chatter = truth.kind == CHATTER_KIND

    if burst_is_already_chatter:
        applicable.append("invent_work")

    if not burst_is_already_chatter:
        applicable.append("ignore")

    has_a_target = truth.target_request_id is not None

    if has_a_target:
        applicable.append("lose_target")

    return applicable


def _text_amends(text: str) -> bool:
    """Return whether a reply is changing an earlier request or asking something new.

    Both arrive as a reply, so a reply alone cannot tell them apart. Treating every reply as an
    amendment was wrong in a way that hid two defects at once: a follow-up naming a different
    symbol became an amendment whose tickers were not a subset of its target's, so the actor
    restarted the worker instead of steering it and the revision fence was never reached; and
    because the follow-up never became a request of its own, it never carried a dependency either,
    so `RequestUnblocked` appeared twice in a census of forty-five runs.

    Args:
        text: The burst's whole text.

    Returns:
        Whether this reply amends rather than follows on.
    """
    lowered = text.strip().lower()

    for one_marker in AMEND_MARKERS:
        if one_marker in lowered:
            marker_found = True

            return marker_found

    nothing_matched = False

    return nothing_matched


def _is_small_talk(text: str) -> bool:
    """Return whether a burst is talk rather than work.

    Without this the oracle called every non-empty burst work, so a timeline's chatter and its
    pronoun-only lines all became requests. That cost the simulation two of its seven labels and
    left ``check_chatter_is_silent`` with nothing to check, since nothing was ever silent.

    The lines come from ``timeline`` rather than being restated, because the module's whole premise
    is that a classifier reading the words and one reading the label agree by construction. A
    second copy here would be a second thing to keep in step.

    A pronoun-only line counts as talk, and since the A2 ruling of 2026-11-27 that is what the
    real classifier does too when the sender holds no live request: a bare reference is chatter
    with none, amends with exactly one, and asks "which of your questions do you mean?" with two
    or more. This oracle models only the first of the three, which is the case the timeline
    generates, and a request built from "what about it?" would be a question no worker could
    answer.

    Args:
        text: The burst's whole text.

    Returns:
        Whether this is small talk.
    """
    trimmed = text.strip().lower()

    for one_line in CHATTER_LINES:
        if trimmed == one_line:
            chatter_matched = True

            return chatter_matched

    for one_line in PRONOUN_LINES:
        if trimmed == one_line:
            pronoun_matched = True

            return pronoun_matched

    nothing_matched = False

    return nothing_matched


def perturbed(truth: IntakeDecision, how: str, burst: tuple[ChatMessage, ...]) -> IntakeDecision:
    """Return one named misreading of a decision.

    Args:
        truth: What the burst really is.
        how: Which misreading to apply.
        burst: The messages, for text that a perturbation needs.

    Returns:
        The wrong decision, which is still a valid one.
    """
    if how == "ignore":
        ignored = IntakeDecision(
            kind=CHATTER_KIND,
            target_request_id=None,
            standalone_question=NO_QUESTION,
            tickers=(),
            depends_on=frozenset(),
            cost_class=truth.cost_class,
            confidence=HIGH_CONFIDENCE,
        )

        return ignored

    if how == "wrong_cost":
        misjudged = evolve(truth, cost_class=NEXT_COST_CLASS[truth.cost_class])

        return misjudged

    if how == "lose_target":
        target_is_already_absent = truth.target_request_id is None

        if target_is_already_absent:
            return truth

        kind_needs_a_question = truth.kind in ("amend", "cancel")

        if kind_needs_a_question and truth.standalone_question == NO_QUESTION:
            return truth

        unmoored = evolve(truth, kind=NEW_KIND, target_request_id=None)

        return unmoored

    text = _burst_text(burst)

    text_is_unusable = len(text) == 0

    if text_is_unusable:
        return truth

    invented = IntakeDecision(
        kind=NEW_KIND,
        target_request_id=None,
        standalone_question=text,
        tickers=truth.tickers,
        depends_on=frozenset(),
        cost_class=truth.cost_class,
        confidence=HIGH_CONFIDENCE,
    )

    return invented
