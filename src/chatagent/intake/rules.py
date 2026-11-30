"""The deterministic intake rules: what code settles about a burst before the model is asked.

Five checks run in order and the first that matches decides, so the order is itself the rule. A
match returns ``RuleDecided`` carrying a whole ``IntakeDecision``, and anything the five cannot
settle returns ``NeedsModel``. Rules never guess: an ambiguous stop phrase goes to the classifier
rather than cancelling the wrong request. Every rule judges the sender of the burst's **last**
message, and no rule can cancel a request that sender does not own.
"""

from dataclasses import dataclass

from chatagent.domain.chat_state import ChatState, request_for_platform_message
from chatagent.domain.decisions import Confidence, IntakeDecision, IntakeKind
from chatagent.domain.ids import MessageId, RequestId, UserId
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import CostClass, Ticker, is_terminal

__all__ = [
    "BARE_REFERENCE_LEADS",
    "BARE_REFERENCE_PHRASES",
    "BARE_REFERENCE_TAILS",
    "CANCEL_WHICH_QUESTION",
    "DEFAULT_BOT_HANDLE",
    "DEFAULT_BURST_WINDOW_MS",
    "DEFAULT_MAX_BURST_MESSAGES",
    "DEFAULT_MAX_BURST_WINDOW_MS",
    "DEFAULT_REQUIRE_MENTION",
    "DEFAULT_STOP_PHRASES",
    "TRAILING_CHARACTERS",
    "IntakeConfig",
    "NeedsModel",
    "RuleClarify",
    "RuleDecided",
    "RuleOutcome",
    "apply_rules",
    "bare_reference_forms",
    "normalised_text",
    "text_is_a_bare_reference",
    "text_is_a_stop_phrase",
]

DEFAULT_BOT_HANDLE = "@rook"

DEFAULT_REQUIRE_MENTION = False

DEFAULT_STOP_PHRASES = (
    "never mind",
    "nevermind",
    "nvm",
    "cancel",
    "stop",
    "cancel that",
    "forget it",
)

BARE_REFERENCE_PHRASES: tuple[str, ...] = (
    "that one",
    "this one",
    "the other one",
    "it",
    "this",
    "that",
)
"""The references that point at something without naming it: the core of the bare pattern.

A reference is compared against the whole normalised text, never searched for inside it, for the
same reason ``DEFAULT_STOP_PHRASES`` is: "what's the price of it and NVDA?" is a question, not a
reference, and a substring test would hijack it. One of ``BARE_REFERENCE_LEADS`` may stand in
front of it, and nothing else may stand anywhere.
"""

BARE_REFERENCE_LEADS: tuple[str, ...] = (
    "and",
    "what about",
    "how about",
    "same for",
)

BARE_REFERENCE_TAILS: tuple[str, ...] = (
    "now",
    "then",
    "too",
    "as well",
)
"""Trailing qualifiers that name no new subject, so a reference carrying one is still bare.

Added 2026-11-27 because the A2 ruling's grammar and the outcome it required disagreed. The
ruling fixed the pattern as lead plus reference, and also said the `pronoun-only-ambiguous` eval
case must become stable; that case is "how about it now?", whose trailing "now" the grammar as
written cannot match, so the case stayed on the model's confidence and scored `chatter` live.
Each tail is a word that qualifies *when*, not *what*, so it cannot turn a bare reference into an
answerable question: the safety argument of matching the whole normalised text is unchanged.
"""
"""The openings a pointing burst may carry in front of its reference, and the only ones.

"and that one?" points at exactly what "that one" points at, so a lead belongs to the pattern
rather than making the burst a question nobody could answer. The list is deliberately short: a
lead matches only immediately in front of a whole reference, so no sentence that merely mentions
"it" or "that" becomes a reference by carrying a word from this list.
"""

PHRASE_SEPARATOR = " "

DEFAULT_BURST_WINDOW_MS = 600

DEFAULT_MAX_BURST_WINDOW_MS = 3000

DEFAULT_MAX_BURST_MESSAGES = 20

TRAILING_PUNCTUATION = ".,;:!?…"

TRAILING_WHITESPACE = " \t\n\r\v\f"

TRAILING_CHARACTERS = TRAILING_PUNCTUATION + TRAILING_WHITESPACE

QUESTION_MARK = "?"

RULE_STANDALONE_QUESTION = ""

RULE_TICKERS: tuple[Ticker, ...] = ()

RULE_DEPENDS_ON: frozenset[RequestId] = frozenset()

RULE_COST_CLASS: CostClass = "quick"

RULE_CONFIDENCE: Confidence = "high"

CANCEL_KIND: IntakeKind = "cancel"

ANSWER_KIND: IntakeKind = "answer"

CHATTER_KIND: IntakeKind = "chatter"

NO_LIVE_REQUESTS = 0

ONE_LIVE_REQUEST = 1

CANCEL_WHICH_QUESTION = "Which of your questions do you want me to cancel?"
"""What a sender is asked when a bare stop phrase could mean any of several live requests."""


def normalised_text(raw: str) -> str:
    """Return the text a stop phrase is compared against: lowercased and trimmed.

    Surrounding whitespace goes, and so does trailing punctuation, repeated or mixed with
    trailing spaces, so ``"Stop!!"`` and ``"cancel ."`` both normalise to a bare phrase. Leading
    punctuation stays, because ``"...stop"`` is a sentence fragment rather than a stop word.

    Args:
        raw: The message text as it arrived.

    Returns:
        The normalised text, which is empty when the message was punctuation alone.
    """
    lowered = raw.lower()

    left_trimmed = lowered.lstrip()

    normalised = left_trimmed.rstrip(TRAILING_CHARACTERS)

    return normalised


@dataclass(frozen=True)
class IntakeConfig:
    """The tunables the rules and the burst window read, so a test and production agree.

    It is a frozen dataclass rather than a Pydantic model, like the other values this package
    produces and consumes inside one call: frozen gives the same immutability, and an unknown
    keyword is a ``TypeError`` at construction, which is what ``extra="forbid"`` buys on a model.

    The three burst fields are read by ``ClockDebouncer`` and by nothing in this module.
    """

    bot_handle: str = DEFAULT_BOT_HANDLE

    require_mention: bool = DEFAULT_REQUIRE_MENTION

    stop_phrases: tuple[str, ...] = DEFAULT_STOP_PHRASES

    burst_window_ms: int = DEFAULT_BURST_WINDOW_MS

    max_burst_window_ms: int = DEFAULT_MAX_BURST_WINDOW_MS

    max_burst_messages: int = DEFAULT_MAX_BURST_MESSAGES

    def __post_init__(self) -> None:
        """Reject a configuration whose rules could never fire.

        A stop phrase is compared against normalised text, so a phrase that is not already
        normalised matches nothing and silently disables itself. An empty handle is found in every
        message, so it would disable the chatter gate just as silently.

        Raises:
            ValueError: If the handle is empty, or a stop phrase is empty or not normalised.
        """
        handle_is_empty = self.bot_handle == ""

        if handle_is_empty:
            empty_handle_message = "bot_handle must not be empty"

            raise ValueError(empty_handle_message)

        for one_phrase in self.stop_phrases:
            normalised_phrase = normalised_text(one_phrase)

            if normalised_phrase == "":
                empty_phrase_message = "a stop phrase must not be empty once normalised"

                raise ValueError(empty_phrase_message)

            if normalised_phrase != one_phrase:
                unnormalised_message = (
                    f"stop phrase {one_phrase!r} is not normalised and would match nothing; "
                    f"write it as {normalised_phrase!r}"
                )

                raise ValueError(unnormalised_message)


@dataclass(frozen=True)
class RuleDecided:
    """The rules settled this burst themselves, and this is the decision they made."""

    decision: IntakeDecision


@dataclass(frozen=True)
class NeedsModel:
    """The rules could not settle this burst, so the classifier runs.

    ``target_hint`` is the request a reply resolved to, when the reply pointed at a live request
    the sender owns, and ``None`` when nothing was resolved. It is a hint and not a decision: the
    classifier is still what says what the burst is about.
    """

    target_hint: RequestId | None


@dataclass(frozen=True)
class RuleClarify:
    """The rules know the burst is a cancel but not which request, so the sender is asked.

    A bare stop phrase with two or more live requests names none of them, and the model cannot
    recover what the text never carried: referring it there buys a guess, while asking costs one
    message and cancels nothing until the sender says which. The question travels as plain text
    because ``Clarify`` lives in ``classifier``, which imports this module.
    """

    question_text: str


type RuleOutcome = RuleDecided | NeedsModel | RuleClarify
"""What the rules concluded: a decision, a question to put back, or a referral to the model.

Like the unions in ``domain/policy.py`` this carries no discriminator. It is produced here and
read by intake in the same call, never serialised, so ``isinstance`` narrowing is all either side
needs.
"""


def text_is_a_stop_phrase(raw: str, config: IntakeConfig) -> bool:
    """Report whether the whole of one message's normalised text is a stop phrase.

    Equality is what keeps the rule safe: a phrase embedded in a longer sentence, as in "stop loss
    on NVDA?" or "don't stop", leaves normalised text longer than any phrase, so nothing matches.

    Args:
        raw: The message text as it arrived.
        config: The tunables carrying the stop phrases.

    Returns:
        True when the normalised text equals one of the configured phrases.
    """
    normalised = normalised_text(raw)

    for one_phrase in config.stop_phrases:
        if normalised == one_phrase:
            phrase_matched = True

            return phrase_matched

    nothing_matched = False

    return nothing_matched


def text_is_a_bare_reference(raw: str) -> bool:
    """Report whether the whole of one text is a reference that names nothing.

    The pattern is fixed and tiny: an optional lead from ``BARE_REFERENCE_LEADS``, then one
    reference from ``BARE_REFERENCE_PHRASES``, and nothing else. Matching the whole normalised
    text is the safety argument, exactly as it is for a stop phrase: "what's the price of it and
    NVDA?" is longer than any form of the pattern, so it is answered rather than queried.
    Normalising is also what makes the trailing "?" or "!" of "and that one?" optional.

    Args:
        raw: The text to judge, which for a burst is all of its messages joined.

    Returns:
        True when the normalised text is one reference, with or without one lead.
    """
    normalised = normalised_text(raw)

    accepted_forms = bare_reference_forms()

    for one_form in accepted_forms:
        if normalised == one_form:
            form_matched = True

            return form_matched

    nothing_matched = False

    return nothing_matched


def bare_reference_forms() -> list[str]:
    """Return every normalised text the fixed pattern accepts, longest grammar first.

    The grammar is an optional lead, one reference, and an optional trailing qualifier. Building
    the forms and comparing is the same safety argument as before -- the whole normalised text must
    equal one of them -- written once rather than as nested loops per shape.

    Returns:
        Every accepted form, each a normalised string.
    """
    forms: list[str] = []

    for one_phrase in BARE_REFERENCE_PHRASES:
        forms.append(one_phrase)

        for one_tail in BARE_REFERENCE_TAILS:
            forms.append(one_phrase + PHRASE_SEPARATOR + one_tail)

    for one_lead in BARE_REFERENCE_LEADS:
        for one_phrase in BARE_REFERENCE_PHRASES:
            led_phrase = one_lead + PHRASE_SEPARATOR + one_phrase

            forms.append(led_phrase)

            for one_tail in BARE_REFERENCE_TAILS:
                forms.append(led_phrase + PHRASE_SEPARATOR + one_tail)

    return forms


def _reply_answers_a_cancel_question(
    state: ChatState, sender: UserId, target_request_id: RequestId
) -> bool:
    """Report whether a reply is this sender's answer to "which one shall I cancel?".

    A reply to one's own live request is normally an amendment, and that reading wins everywhere
    except here: a sender who has just been asked which request to cancel, and who replies to one
    of the very requests they were offered, is answering rather than amending. Without this the
    clearest possible answer would be read as a change of question.

    Args:
        state: The chat as it stands.
        sender: Who sent the reply.
        target_request_id: The request the reply resolved to.

    Returns:
        Whether an open cancel question offered that request.
    """
    open_question = state.open_questions.get(sender)

    if open_question is None:
        return False

    question_is_about_a_cancel = open_question.about == "cancel"

    if not question_is_about_a_cancel:
        return False

    reply_names_a_candidate = target_request_id in open_question.candidates

    return reply_names_a_candidate


def _live_request_ids_for(state: ChatState, sender: UserId) -> tuple[RequestId, ...]:
    """Return the ids of every request this sender has that has not finished.

    The whole request index is read rather than ``request_order``, because what the rules need is
    completeness rather than arrival order: rule 2 asks how many there are and which the one is,
    and rule 4 asks only whether there is any, so no outcome here depends on the order they come
    back in.

    Args:
        state: The chat as it stands.
        sender: The user whose requests to count.

    Returns:
        The ids of the sender's requests that are not in a terminal state.
    """
    live_ids: list[RequestId] = []

    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        sender_owns_it = one_request.requester == sender

        if not sender_owns_it:
            continue

        live_ids.append(one_request_id)

    live_request_ids = tuple(live_ids)

    return live_request_ids


def _request_from_an_origin_message(state: ChatState, message_id: MessageId) -> RequestId | None:
    """Return the request one of this chat's own messages originated, or None if it originated none.

    At most one request can answer to a given message: a request takes its origin message's
    ``seq``, and ``ChatState`` refuses a second request at a position another already holds, so
    the first match is the only match.

    Args:
        state: The chat as it stands.
        message_id: A platform message id, which may be anyone's.

    Returns:
        The request created from that message, or None when no request was.
    """
    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        if one_request.origin_message_id == message_id:
            return one_request_id

    no_request_from_it = None

    return no_request_from_it


def _resolve_reply_target(state: ChatState, message_id: MessageId) -> RequestId | None:
    """Return the request a reply to one message is a reply about, or None when none resolves.

    A reply to one of the bot's own posts goes through what the fold recorded about that post. A
    reply to anything else is read as a reply to the question that message asked. An ack is a
    reaction on the asker's own message rather than a message of ours, so a reply to an acked
    question resolves through the second route, not the first.

    Args:
        state: The chat as it stands.
        message_id: The message the burst's last message quoted.

    Returns:
        The request the reply is about, or None when the message is neither one of our answers nor
        the origin of a request.
    """
    answered_request_id = request_for_platform_message(state, message_id)

    if answered_request_id is not None:
        return answered_request_id

    origin_request_id = _request_from_an_origin_message(state, message_id)

    return origin_request_id


def _burst_mentions_the_bot(burst: tuple[ChatMessage, ...], config: IntakeConfig) -> bool:
    """Report whether any message in the burst carries the bot's handle, in any case.

    Args:
        burst: The messages the window collected.
        config: The tunables carrying the handle.

    Returns:
        True when the handle appears in one of the messages.
    """
    lowered_handle = config.bot_handle.lower()

    for one_message in burst:
        lowered_text = one_message.text.lower()

        if lowered_handle in lowered_text:
            handle_found = True

            return handle_found

    no_handle_found = False

    return no_handle_found


def _burst_asks_a_question(burst: tuple[ChatMessage, ...]) -> bool:
    """Report whether any message in the burst carries a question mark.

    The raw text is read rather than the normalised text, because normalising strips a trailing
    question mark and that is the one place most questions carry it.

    Args:
        burst: The messages the window collected.

    Returns:
        True when a question mark appears in one of the messages.
    """
    for one_message in burst:
        if QUESTION_MARK in one_message.text:
            question_found = True

            return question_found

    no_question_found = False

    return no_question_found


def _rule_decided(kind: IntakeKind, target_request_id: RequestId | None) -> RuleDecided:
    """Return the outcome for a decision the rules made themselves.

    A rule reports what it saw and invents nothing: there is no rewritten question, no ticker and
    no dependency, and the confidence is high because code rather than a model concluded it.

    Args:
        kind: The kind the matching rule concluded.
        target_request_id: The request the decision points at, or None when it points at none.

    Returns:
        The outcome carrying that decision.
    """
    decision = IntakeDecision(
        kind=kind,
        target_request_id=target_request_id,
        standalone_question=RULE_STANDALONE_QUESTION,
        tickers=RULE_TICKERS,
        depends_on=RULE_DEPENDS_ON,
        cost_class=RULE_COST_CLASS,
        confidence=RULE_CONFIDENCE,
    )

    outcome = RuleDecided(decision=decision)

    return outcome


def apply_rules(
    state: ChatState, burst: tuple[ChatMessage, ...], config: IntakeConfig
) -> RuleOutcome:
    """Settle what can be settled about one burst, or refer it to the classifier.

    The five rules of spec section 7, in the order they are tried:

    1. The last message is a reply, and it resolves to a live request the sender owns: a stop
       phrase cancels that request and anything else is referred with the request as the hint. A
       reply that resolves to nothing, to a finished request or to someone else's falls through.
    2. The last message is a stop phrase: one live request of the sender's is cancelled, no live
       request is chatter, and two or more are asked which one, cancelling nothing. A sender who
       already owes an answer is not asked a second question and falls through to rule 3, because
       the actor keeps one open question per member and a refused question would settle nothing.
    3. The sender owes an answer to a clarifying question: the burst is that answer.
    4. The chatter gate, when ``require_mention`` is on: no handle, no question mark and no live
       request of the sender's is chatter.
    5. Anything else goes to the model.

    Rule 1 goes first because a reply names the request rule 2 would have to guess at, and rule 3
    goes before rule 4 so an unmentioned answer to our own question is not read as chatter.

    Args:
        state: The chat as it stands, which the rules only read.
        burst: The messages the window collected, every one from the same sender, in arrival
            order. The last message is the one whose reply and whose text the rules read.
        config: The tunables.

    Returns:
        ``RuleDecided`` when one of the five rules settled the burst, otherwise ``NeedsModel``.

    Raises:
        ValueError: If the burst holds no messages, which is a caller that has nothing to classify.
    """
    message_count = len(burst)

    if message_count == 0:
        empty_burst_message = "a burst must hold at least one message"

        raise ValueError(empty_burst_message)

    last_message = burst[-1]

    sender = last_message.sender

    burst_ends_with_a_stop_phrase = text_is_a_stop_phrase(last_message.text, config)

    replied_to_id = last_message.reply_to

    if replied_to_id is not None:
        target_request_id = _resolve_reply_target(state, replied_to_id)

        if target_request_id is not None:
            target_request = state.requests[target_request_id]

            target_is_live = not is_terminal(target_request.state)

            sender_owns_the_target = target_request.requester == sender

            target_is_actionable = target_is_live and sender_owns_the_target

            if target_is_actionable:
                answers_an_open_cancel = _reply_answers_a_cancel_question(
                    state, sender, target_request_id
                )

                if not answers_an_open_cancel:
                    if burst_ends_with_a_stop_phrase:
                        cancelled = _rule_decided(CANCEL_KIND, target_request_id)

                        return cancelled

                    hinted = NeedsModel(target_hint=target_request_id)

                    return hinted

    if burst_ends_with_a_stop_phrase:
        live_request_ids = _live_request_ids_for(state, sender)

        live_count = len(live_request_ids)

        if live_count == ONE_LIVE_REQUEST:
            only_live_id = live_request_ids[0]

            cancelled = _rule_decided(CANCEL_KIND, only_live_id)

            return cancelled

        if live_count == NO_LIVE_REQUESTS:
            ignored = _rule_decided(CHATTER_KIND, None)

            return ignored

        sender_already_owes_an_answer = sender in state.open_questions

        if not sender_already_owes_an_answer:
            ambiguous = RuleClarify(question_text=CANCEL_WHICH_QUESTION)

            return ambiguous

    open_question = state.open_questions.get(sender)

    if open_question is not None:
        answered = _rule_decided(ANSWER_KIND, open_question.request_id)

        return answered

    if config.require_mention:
        burst_mentions_the_bot = _burst_mentions_the_bot(burst, config)

        burst_asks_a_question = _burst_asks_a_question(burst)

        live_request_ids = _live_request_ids_for(state, sender)

        sender_has_a_live_request = len(live_request_ids) > NO_LIVE_REQUESTS

        burst_is_aimed_elsewhere = (
            not burst_mentions_the_bot
            and not burst_asks_a_question
            and not sender_has_a_live_request
        )

        if burst_is_aimed_elsewhere:
            ignored = _rule_decided(CHATTER_KIND, None)

            return ignored

    unsettled = NeedsModel(target_hint=None)

    return unsettled
