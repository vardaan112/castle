"""The strict tool-call classifier: its per-call schema, its prompt, and the validation after it.

The tool schema is built per call, because the only ids the model may name are the ones this chat
has live right now, and an enum is what makes naming any other id impossible rather than merely
discouraged. It uses only the JSON Schema keywords Anthropic's structured-outputs documentation
lists as supported, since an unsupported keyword is a 400 that would break every intake call at
once; ``maxItems`` is not among them, so an empty ``depends_on`` is asked for in the description
and enforced here instead.

Validation is the second half and the load-bearing one. The model's output is untrusted: an id it
invented, a cancel aimed at someone else's work, a ticker in lower case or a kind this build has
never heard of all arrive the same way, and every one of them resolves to an outcome the actor can
carry out. Anything that cannot is a ``new`` request carrying the burst's own text. Two signals
outrank the model's own words: a reply the rules resolved to a live request of the sender's settles
the target, and for a burst that only points, the sender's live requests settle the whole decision,
so a ``Clarify`` is asked from the chat's state rather than from a self-reported confidence.

``cancel_targets`` is the third such signal and the narrowest. It exists only for the burst that
answers "which of your questions do you want me to cancel?", so the field is in the schema only
when the caller passes the candidates that answer could name, and an id outside that list is a
fallback rather than a cancel. The candidates travel from the step that asked, because the question
is closed by the time the answer is classified and the chat no longer says what was asked.
"""

from dataclasses import dataclass
from importlib import resources

from pydantic import JsonValue

from chatagent.domain.chat_state import ChatState
from chatagent.domain.decisions import (
    KINDS_REQUIRING_A_QUESTION,
    MAX_STANDALONE_QUESTION_LENGTH,
    Confidence,
    IntakeDecision,
    IntakeKind,
)
from chatagent.domain.events import (
    MAX_CLARIFICATION_QUESTION_LENGTH,
    ClarificationAbout,
)
from chatagent.domain.ids import MessageId, RequestId, UserId
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import MAX_TICKERS, CostClass, Request, is_terminal
from chatagent.intake.rules import CANCEL_WHICH_QUESTION, text_is_a_bare_reference
from chatagent.ports.model import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    TextBlock,
    ToolSpec,
    ToolUseBlock,
)

__all__ = [
    "AMBIGUOUS_TARGET_QUESTION",
    "AMENDING_KINDS",
    "CANCEL_CANDIDATE_COLUMNS",
    "CANCEL_CANDIDATE_HEADER",
    "CANCEL_TARGETS_PROPERTY",
    "CLASSIFY_MAX_TOKENS",
    "CLASSIFY_PROMPT_FILE",
    "CLASSIFY_SYSTEM_PROMPT",
    "CLASSIFY_TEMPERATURE",
    "CLASSIFY_TOOL_DESCRIPTION",
    "CLASSIFY_TOOL_NAME",
    "CONFIDENCE_VALUES",
    "COST_CLASS_VALUES",
    "DEFAULT_CLASSIFIER_MODEL",
    "KIND_VALUES",
    "MAX_CANDIDATE_TEXT_LENGTH",
    "NO_TARGET",
    "PROPERTIES_WITH_CANDIDATES",
    "RECENT_MESSAGE_LIMIT",
    "REQUIRED_PROPERTIES",
    "CancelCandidate",
    "Clarify",
    "ClassifierConfig",
    "ClassifierOutputError",
    "IntakeOutcome",
    "RawDecision",
    "ValidatedBurst",
    "build_classify_request",
    "build_classify_tool",
    "cancel_candidates_for",
    "cancel_candidates_named",
    "cancel_candidates_when_asked",
    "classify_user_content",
    "live_request_ids",
    "parse_classify_response",
    "validate",
    "validated",
]

CLASSIFY_TOOL_NAME = "classify_message"

CLASSIFY_TOOL_DESCRIPTION = (
    "Report what one burst of chat messages is: a new question, a change to a live request, a "
    "cancellation, an answer to our own question, or chatter. Call this exactly once."
)

CLASSIFY_PROMPT_DIRECTORY = "prompts"

CLASSIFY_PROMPT_FILE = "classify.md"

CLASSIFY_PROMPT_PACKAGE = "chatagent.intake"

DEFAULT_CLASSIFIER_MODEL = "claude-haiku-5-5"

CLASSIFY_MAX_TOKENS = 400

CLASSIFY_TEMPERATURE = 0.0

RECENT_MESSAGE_LIMIT = 20

MAX_SPEC_LINE_LENGTH = 160

MAX_MESSAGE_LINE_LENGTH = 400

NO_TARGET = "none"

NEW_KIND: IntakeKind = "new"

AMEND_KIND: IntakeKind = "amend"

CANCEL_KIND: IntakeKind = "cancel"

CHATTER_KIND: IntakeKind = "chatter"

LOW_CONFIDENCE: Confidence = "low"

REFERENCE_CONFIDENCE: Confidence = "high"

NO_QUESTION = ""

FALLBACK_COST_CLASS: CostClass = "quick"

FALLBACK_CONFIDENCE: Confidence = "low"

KIND_VALUES: tuple[IntakeKind, ...] = ("new", "amend", "cancel", "answer", "chatter")

COST_CLASS_VALUES: tuple[CostClass, ...] = ("quick", "medium", "deep")

CONFIDENCE_VALUES: tuple[Confidence, ...] = ("high", "low")

AMENDING_KINDS: frozenset[IntakeKind] = frozenset(["amend", "cancel"])

REQUIRED_PROPERTIES = (
    "kind",
    "target_request_id",
    "standalone_question",
    "tickers",
    "depends_on",
    "cost_class",
    "confidence",
)

CANCEL_TARGETS_PROPERTY = "cancel_targets"

PROPERTIES_WITH_CANDIDATES = (*REQUIRED_PROPERTIES, CANCEL_TARGETS_PROPERTY)
"""Every property the schema carries when the caller offered cancel candidates.

The eighth is offered rather than always present, because a burst nobody asked a cancel question
of has no candidate to name, and a field whose only legal value is an empty array is a field the
model can still get wrong."""

EMPTY_ARRAY_MIN_ITEMS = 0

KIND_DESCRIPTION = (
    "What this burst is: new, amend, cancel, answer or chatter. Only amend and cancel touch live "
    "work, and only for a request the burst's own sender owns."
)

TARGET_DESCRIPTION = (
    "The id of the live request this burst is about, copied from the LIVE REQUESTS block, or the "
    "string none when it is about no live request."
)

QUESTION_DESCRIPTION = (
    "The question rewritten so it stands on its own, with no pronouns. Required for new and "
    "amend; use an empty string for cancel, answer and chatter."
)

TICKERS_DESCRIPTION = (
    f"The symbols the question is about, uppercase, at most {MAX_TICKERS} of them and no repeats. "
    "Use an empty array when the question names none."
)

DEPENDS_ON_DESCRIPTION = (
    "The ids of live requests whose answers this one needs first. Use an empty array for almost "
    "every burst, and always when there are no live requests."
)

DEPENDS_ON_ITEM_DESCRIPTION = "One live request id, copied from the LIVE REQUESTS block."

COST_CLASS_DESCRIPTION = (
    "quick for one or two lookups, medium for a handful plus a comparison, deep for a multi-step "
    "analysis over a long window."
)

CANCEL_TARGETS_DESCRIPTION = (
    "The ids of the sender's own questions this burst tells us to cancel, copied from the CANCEL "
    "CANDIDATES block. Use an empty array when the burst cancels none of them."
)

CANCEL_TARGETS_ITEM_DESCRIPTION = "One candidate id, copied from the CANCEL CANDIDATES block."

CONFIDENCE_DESCRIPTION = (
    "high when the burst says plainly what it is, low when you are guessing. A low-confidence "
    "amend or cancel is turned into a new request rather than being acted on."
)

LIVE_REQUEST_HEADER = "LIVE REQUESTS"

LIVE_REQUEST_COLUMNS = "id | requester | state | revision | spec"

CANCEL_CANDIDATE_HEADER = "CANCEL CANDIDATES"

CANCEL_CANDIDATE_COLUMNS = "id | question | entities"

MAX_CANDIDATE_TEXT_LENGTH = 100

ENTITY_SEPARATOR = ", "

CANCEL_CLARIFICATION: ClarificationAbout = "cancel"

RECENT_MESSAGE_HEADER = "RECENT MESSAGES"

BURST_HEADER = "THIS BURST"

NOTHING_TO_SHOW = "(none)"

BLOCK_SEPARATOR = "\n\n"

LINE_SEPARATOR = "\n"

EMPTY_BURST_MESSAGE = "a burst must hold at least one message"

NO_LIVE_REQUESTS = 0

ONE_LIVE_REQUEST = 1

AMBIGUOUS_TARGET_QUESTION = "Which of your questions do you mean?"


class ClassifierOutputError(Exception):
    """The model's reply could not be read as a classification at all.

    This is the shape of the reply being wrong: no tool call, or a tool call whose arguments are
    not the named values of the schema it was given. A *value* that is wrong is not this error,
    because ``validate`` turns every wrong value into a usable decision instead.
    """


@dataclass(frozen=True)
class ClassifierConfig:
    """The tunables one classify call reads, so a test and production agree.

    A frozen dataclass rather than a Pydantic model, like ``IntakeConfig``: an unknown keyword is
    a ``TypeError`` at construction, which is what ``extra="forbid"`` buys on a model.
    """

    model: str = DEFAULT_CLASSIFIER_MODEL

    def __post_init__(self) -> None:
        """Reject a configuration that names no model.

        Raises:
            ValueError: If model is empty, which no provider would accept.
        """
        model_is_empty = self.model == ""

        if model_is_empty:
            empty_model_message = "model must not be empty"

            raise ValueError(empty_model_message)


@dataclass(frozen=True)
class RawDecision:
    """Every value the model returned, each one still untrusted.

    Each field is the JSON type the schema asks for and nothing narrower: ``kind`` is a ``str``
    rather than an ``IntakeKind`` because a build that has never heard of the kind the model sent
    must still be able to hold it long enough for ``validate`` to replace it.

    ``cancel_targets`` is empty whenever the schema did not offer the field, which is every call
    the caller passed no candidates to, so a model that was never asked cannot have answered.
    """

    kind: str

    target_request_id: str

    standalone_question: str

    tickers: tuple[str, ...]

    depends_on: tuple[str, ...]

    cost_class: str

    confidence: str

    cancel_targets: tuple[str, ...]


@dataclass(frozen=True)
class CancelCandidate:
    """One live request of the asking member's, as a cancel answer may name it.

    It carries the id the model may return, a short form of the question and the entities that
    question is about, which is what lets "the NVDA one" or "the first one" be read off a list
    rather than guessed at. It is built by the step that asks the question, because the question is
    closed by the time the answer is classified and the chat no longer says what was asked.
    """

    request_id: RequestId

    short_text: str

    entities: tuple[str, ...]


@dataclass(frozen=True)
class Clarify:
    """Intake could not tell what the burst meant, and this is the question to put back.

    It carries the question and nothing else. Who is being asked, which messages the question is
    about and when it runs out are all facts the actor already holds, and a value that repeated
    them would be a second place they are written down.
    """

    question_text: str

    about: ClarificationAbout

    def __post_init__(self) -> None:
        """Reject a question the chat could not answer or the log could not record.

        The upper bound is ``ClarificationAsked``'s own, checked here because this is where intake
        can still fall back: a question past the cap reaches the actor as an event the fold
        refuses, and the step that would have asked it is dropped whole, so the burst is never
        settled and the member is answered with silence.

        Raises:
            ValueError: If question_text is empty, or longer than an event may carry.
        """
        question_is_empty = self.question_text == ""

        if question_is_empty:
            empty_message = "question_text must not be empty"

            raise ValueError(empty_message)

        question_length = len(self.question_text)

        if question_length > MAX_CLARIFICATION_QUESTION_LENGTH:
            long_message = (
                f"question_text must be at most {MAX_CLARIFICATION_QUESTION_LENGTH} characters, "
                f"got {question_length}"
            )

            raise ValueError(long_message)


type IntakeOutcome = IntakeDecision | Clarify
"""What ``validate`` concluded: a decision to carry out, or a question to put back to the sender.

Like ``RuleOutcome`` this carries no discriminator. It is produced here and narrowed by the actor
with ``isinstance`` in the same process, and the clarification's stored form is the
``ClarificationAsked`` event rather than this value, so nothing serialises it.
"""


@dataclass(frozen=True)
class ValidatedBurst:
    """What validation concluded: the outcome to carry out, and every request it cancels.

    ``cancel_targets`` is the whole of an answer to "which of your questions do you want me to
    cancel?", which may name more than one, while ``outcome`` can name only the first. The two are
    built in one place so they cannot disagree, and a fallback carries no targets at all.
    """

    outcome: IntakeOutcome

    cancel_targets: tuple[RequestId, ...]


def _load_classify_prompt() -> str:
    """Return the classifier's system prompt, read from the package's own data.

    Returns:
        The prompt text as it is stored.
    """
    package_files = resources.files(CLASSIFY_PROMPT_PACKAGE)

    prompt_file = package_files.joinpath(CLASSIFY_PROMPT_DIRECTORY, CLASSIFY_PROMPT_FILE)

    prompt_text = prompt_file.read_text(encoding="utf-8")

    return prompt_text


CLASSIFY_SYSTEM_PROMPT = _load_classify_prompt()


def _check_burst_is_not_empty(burst: tuple[ChatMessage, ...]) -> None:
    """Reject a caller that has nothing to classify.

    Args:
        burst: The messages the window collected.

    Raises:
        ValueError: If the burst holds no messages.
    """
    message_count = len(burst)

    if message_count == 0:
        raise ValueError(EMPTY_BURST_MESSAGE)


def live_request_ids(state: ChatState) -> tuple[RequestId, ...]:
    """Return the ids of every request in this chat that has not finished, in arrival order.

    ``request_order`` is read rather than the request index, because the order is part of what the
    model is shown: the enum, the ledger table and the golden files all have to come out the same
    way twice.

    Args:
        state: The chat as it stands.

    Returns:
        The live ids, earliest first.
    """
    collected: list[RequestId] = []

    for one_request_id in state.request_order:
        one_request = state.requests[one_request_id]

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        collected.append(one_request_id)

    live_ids = tuple(collected)

    return live_ids


def _enum_property(values: tuple[str, ...], description: str) -> JsonValue:
    """Return the schema for one string chosen from a fixed set.

    Args:
        values: The allowed strings, in the order the model sees them.
        description: What the field means.

    Returns:
        The property schema.
    """
    allowed: list[JsonValue] = []

    for one_value in values:
        allowed.append(one_value)

    schema: dict[str, JsonValue] = {
        "type": "string",
        "enum": allowed,
        "description": description,
    }

    return schema


def build_classify_tool(
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    candidates: tuple[CancelCandidate, ...] = (),
) -> ToolSpec:
    """Return the one tool the classifier is offered, with this chat's live ids built into it.

    ``target_request_id`` enumerates the live ids plus the string ``none``, and ``depends_on``
    enumerates the live ids alone. With no live ids there is nothing to enumerate, and ``maxItems``
    is not a keyword strict tool use supports, so the item enum carries ``none`` as its only value
    and ``validate`` drops it: the schema stays inside the supported subset and an invented id
    still cannot reach a decision.

    ``cancel_targets`` is added only when candidates are given, and enumerates their ids alone, so
    a call nobody asked a cancel question of carries no way to answer one.

    Args:
        state: The chat as it stands, which the ledger enum is read from.
        burst: The messages being classified, which must not be empty.
        candidates: The sender's own live requests, when they were asked which to cancel.

    Returns:
        The tool spec, with strict set.

    Raises:
        ValueError: If the burst holds no messages.
    """
    _check_burst_is_not_empty(burst)

    live_ids = live_request_ids(state)

    target_values: list[str] = []

    dependency_values: list[str] = []

    for one_live_id in live_ids:
        target_values.append(one_live_id)

        dependency_values.append(one_live_id)

    target_values.append(NO_TARGET)

    no_live_requests = len(dependency_values) == 0

    if no_live_requests:
        dependency_values.append(NO_TARGET)

    required_names: list[JsonValue] = []

    for one_property_name in REQUIRED_PROPERTIES:
        required_names.append(one_property_name)

    properties: dict[str, JsonValue] = {
        "kind": _enum_property(KIND_VALUES, KIND_DESCRIPTION),
        "target_request_id": _enum_property(tuple(target_values), TARGET_DESCRIPTION),
        "standalone_question": {"type": "string", "description": QUESTION_DESCRIPTION},
        "tickers": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": EMPTY_ARRAY_MIN_ITEMS,
            "description": TICKERS_DESCRIPTION,
        },
        "depends_on": {
            "type": "array",
            "items": _enum_property(tuple(dependency_values), DEPENDS_ON_ITEM_DESCRIPTION),
            "minItems": EMPTY_ARRAY_MIN_ITEMS,
            "description": DEPENDS_ON_DESCRIPTION,
        },
        "cost_class": _enum_property(COST_CLASS_VALUES, COST_CLASS_DESCRIPTION),
        "confidence": _enum_property(CONFIDENCE_VALUES, CONFIDENCE_DESCRIPTION),
    }

    candidate_count = len(candidates)

    if candidate_count > 0:
        candidate_values: list[str] = []

        for one_candidate in candidates:
            already_named = one_candidate.request_id in candidate_values

            if already_named:
                continue

            candidate_values.append(one_candidate.request_id)

        properties[CANCEL_TARGETS_PROPERTY] = {
            "type": "array",
            "items": _enum_property(tuple(candidate_values), CANCEL_TARGETS_ITEM_DESCRIPTION),
            "minItems": EMPTY_ARRAY_MIN_ITEMS,
            "description": CANCEL_TARGETS_DESCRIPTION,
        }

        required_names.append(CANCEL_TARGETS_PROPERTY)

    schema: dict[str, JsonValue] = {
        "type": "object",
        "additionalProperties": False,
        "required": required_names,
        "properties": properties,
    }

    spec = ToolSpec(
        name=CLASSIFY_TOOL_NAME,
        description=CLASSIFY_TOOL_DESCRIPTION,
        input_schema=schema,
        strict=True,
    )

    return spec


def _one_line(raw: str, limit: int) -> str:
    """Return text with every run of whitespace collapsed to one space, cut to a length.

    Args:
        raw: The text as it was written.
        limit: The most characters to keep.

    Returns:
        The one-line form.
    """
    words = raw.split()

    collapsed = " ".join(words)

    trimmed = collapsed[:limit]

    return trimmed


def _live_request_line(request: Request) -> str:
    """Return one row of the live request table.

    Args:
        request: The live request to describe.

    Returns:
        Its row, as id, requester, state, revision and a one-line spec.
    """
    spec_text = _one_line(request.spec.question, MAX_SPEC_LINE_LENGTH)

    row = (
        f"{request.request_id} | {request.requester} | {request.state.value} | "
        f"{request.revision} | {spec_text}"
    )

    return row


def _live_request_block(state: ChatState) -> str:
    """Return the ledger block: the live requests the model may name, or a line saying it has none.

    Args:
        state: The chat as it stands.

    Returns:
        The block, header first.
    """
    lines = [LIVE_REQUEST_HEADER, LIVE_REQUEST_COLUMNS]

    live_ids = live_request_ids(state)

    nothing_is_live = len(live_ids) == 0

    if nothing_is_live:
        lines.append(NOTHING_TO_SHOW)

    for one_request_id in live_ids:
        one_request = state.requests[one_request_id]

        lines.append(_live_request_line(one_request))

    block = LINE_SEPARATOR.join(lines)

    return block


def _message_line(message: ChatMessage) -> str:
    """Return one message as the model sees it: its id, its sender and one line of text.

    Args:
        message: The message to describe.

    Returns:
        Its line.
    """
    text = _one_line(message.text, MAX_MESSAGE_LINE_LENGTH)

    line = f"[{message.message_id}] {message.sender}: {text}"

    return line


def _message_seq(message: ChatMessage) -> int:
    """Return the per-chat arrival position a message was stamped with.

    Args:
        message: The message to sort by.

    Returns:
        Its seq.
    """
    seq = message.seq

    return seq


def _recent_message_block(state: ChatState, burst: tuple[ChatMessage, ...]) -> str:
    """Return the chat history block: the last messages of the chat, oldest first.

    The burst's own messages are left out, because they are shown in their own block and a message
    the model saw twice would read as two messages.

    Args:
        state: The chat as it stands.
        burst: The messages being classified, which are excluded here.

    Returns:
        The block, header first.
    """
    burst_ids: list[MessageId] = []

    for one_message in burst:
        burst_ids.append(one_message.message_id)

    kept: list[ChatMessage] = []

    for one_message_id in state.messages:
        one_message = state.messages[one_message_id]

        message_is_in_the_burst = one_message.message_id in burst_ids

        if message_is_in_the_burst:
            continue

        kept.append(one_message)

    kept.sort(key=_message_seq)

    recent = kept[-RECENT_MESSAGE_LIMIT:]

    lines = [RECENT_MESSAGE_HEADER]

    nothing_to_show = len(recent) == 0

    if nothing_to_show:
        lines.append(NOTHING_TO_SHOW)

    for one_recent_message in recent:
        lines.append(_message_line(one_recent_message))

    block = LINE_SEPARATOR.join(lines)

    return block


def _cancel_candidate_line(candidate: CancelCandidate) -> str:
    """Return one row of the cancel candidate table.

    Args:
        candidate: One live request the sender may be pointing at.

    Returns:
        Its row, as the id, a one-line question and the entities that question names.
    """
    question_text = _one_line(candidate.short_text, MAX_CANDIDATE_TEXT_LENGTH)

    entities_text = ENTITY_SEPARATOR.join(candidate.entities)

    entity_count = len(candidate.entities)

    if entity_count == 0:
        entities_text = NOTHING_TO_SHOW

    row = f"{candidate.request_id} | {question_text} | {entities_text}"

    return row


def _cancel_candidate_block(candidates: tuple[CancelCandidate, ...]) -> str:
    """Return the candidate block: the sender's own questions, one of which they may be cancelling.

    Args:
        candidates: The live requests the sender was asked to choose between.

    Returns:
        The block, header first.
    """
    lines = [CANCEL_CANDIDATE_HEADER, CANCEL_CANDIDATE_COLUMNS]

    for one_candidate in candidates:
        lines.append(_cancel_candidate_line(one_candidate))

    block = LINE_SEPARATOR.join(lines)

    return block


def _burst_block(burst: tuple[ChatMessage, ...]) -> str:
    """Return the burst block: the messages being classified, in arrival order.

    Args:
        burst: The messages the window collected.

    Returns:
        The block, header first.
    """
    lines = [BURST_HEADER]

    for one_message in burst:
        lines.append(_message_line(one_message))

    block = LINE_SEPARATOR.join(lines)

    return block


def classify_user_content(
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    candidates: tuple[CancelCandidate, ...] = (),
) -> str:
    """Return the user turn of a classify call: the ledger, the recent messages and the burst.

    The candidate block is a fourth one, written after the ledger and only when there are
    candidates, so the ordinary call reads exactly as it did before the field existed.

    Args:
        state: The chat as it stands.
        burst: The messages being classified, which must not be empty.
        candidates: The sender's own live requests, when they were asked which to cancel.

    Returns:
        The blocks, in that order.

    Raises:
        ValueError: If the burst holds no messages.
    """
    _check_burst_is_not_empty(burst)

    blocks = [_live_request_block(state)]

    candidate_count = len(candidates)

    if candidate_count > 0:
        blocks.append(_cancel_candidate_block(candidates))

    blocks.append(_recent_message_block(state, burst))

    blocks.append(_burst_block(burst))

    content = BLOCK_SEPARATOR.join(blocks)

    return content


def build_classify_request(
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    config: ClassifierConfig,
    candidates: tuple[CancelCandidate, ...] = (),
) -> ModelRequest:
    """Return the whole model call one burst's classification is.

    Args:
        state: The chat as it stands.
        burst: The messages being classified, which must not be empty.
        config: The tunables, which name the model.
        candidates: The sender's own live requests, when they were asked which to cancel.

    Returns:
        The request, with the tool forced and the temperature at nought.

    Raises:
        ValueError: If the burst holds no messages.
    """
    tool = build_classify_tool(state, burst, candidates)

    content_text = classify_user_content(state, burst, candidates)

    user_block = TextBlock(text=content_text)

    user_message = ModelMessage(role="user", content=(user_block,))

    forced_choice = NamedToolChoice(tool=CLASSIFY_TOOL_NAME)

    request = ModelRequest(
        purpose="intake",
        model=config.model,
        system=CLASSIFY_SYSTEM_PROMPT,
        messages=(user_message,),
        tools=(tool,),
        tool_choice=forced_choice,
        max_tokens=CLASSIFY_MAX_TOKENS,
        temperature=CLASSIFY_TEMPERATURE,
    )

    return request


def _classify_arguments(response: ModelResponse) -> JsonValue:
    """Return the arguments the model called the classify tool with.

    Args:
        response: What the model returned.

    Returns:
        The tool call's input, still untrusted.

    Raises:
        ClassifierOutputError: If no block is a call to the classify tool.
    """
    for one_block in response.content:
        block_is_a_tool_call = isinstance(one_block, ToolUseBlock)

        if not block_is_a_tool_call:
            continue

        if one_block.name != CLASSIFY_TOOL_NAME:
            continue

        arguments = one_block.input

        return arguments

    missing_message = f"the response carries no {CLASSIFY_TOOL_NAME} tool_use block"

    raise ClassifierOutputError(missing_message)


def _required_text(arguments: dict[str, JsonValue], name: str) -> str:
    """Return one argument that has to be a string.

    Args:
        arguments: The tool call's input.
        name: The field to read.

    Returns:
        Its value.

    Raises:
        ClassifierOutputError: If the value is not a string.
    """
    value = arguments[name]

    value_is_text = isinstance(value, str)

    if not value_is_text:
        wrong_type_message = f"{name} must be a string, got {type(value).__name__}"

        raise ClassifierOutputError(wrong_type_message)

    text = value

    return text


def _required_text_tuple(arguments: dict[str, JsonValue], name: str) -> tuple[str, ...]:
    """Return one argument that has to be an array of strings.

    Args:
        arguments: The tool call's input.
        name: The field to read.

    Returns:
        Its entries, in the order they arrived.

    Raises:
        ClassifierOutputError: If the value is not an array, or holds anything but strings.
    """
    value = arguments[name]

    value_is_an_array = isinstance(value, list)

    if not value_is_an_array:
        wrong_type_message = f"{name} must be an array, got {type(value).__name__}"

        raise ClassifierOutputError(wrong_type_message)

    collected: list[str] = []

    for one_entry in value:
        entry_is_text = isinstance(one_entry, str)

        if not entry_is_text:
            wrong_entry_message = (
                f"every entry of {name} must be a string, got {type(one_entry).__name__}"
            )

            raise ClassifierOutputError(wrong_entry_message)

        collected.append(one_entry)

    entries = tuple(collected)

    return entries


def parse_classify_response(response: ModelResponse) -> RawDecision:
    """Return the values the model sent, checked for shape and for nothing else.

    Strict tool use is supposed to make this impossible to fail, so a failure here means the
    provider did not honour the schema and the caller has nothing to validate.

    The accepted key sets are the seven, or the seven and ``cancel_targets``, because the eighth
    property is in the schema only for a call that offered candidates and this reader is not told
    which call it is reading. Anything else is still refused whole.

    Args:
        response: What the model returned.

    Returns:
        The raw decision.

    Raises:
        ClassifierOutputError: If there is no classify tool call, or its arguments are not an
            object carrying exactly those values, of the right JSON types.
    """
    arguments = _classify_arguments(response)

    arguments_are_an_object = isinstance(arguments, dict)

    if not arguments_are_an_object:
        wrong_shape_message = (
            f"the classify tool call's input must be an object, got {type(arguments).__name__}"
        )

        raise ClassifierOutputError(wrong_shape_message)

    present_names = sorted(arguments)

    expected_names = sorted(REQUIRED_PROPERTIES)

    expected_with_candidates = sorted(PROPERTIES_WITH_CANDIDATES)

    names_are_the_required_ones = present_names == expected_names

    names_also_carry_the_candidates = present_names == expected_with_candidates

    if not names_are_the_required_ones and not names_also_carry_the_candidates:
        wrong_keys_message = (
            f"the classify tool call must carry exactly {expected_names}, or those and "
            f"{CANCEL_TARGETS_PROPERTY}, got {present_names}"
        )

        raise ClassifierOutputError(wrong_keys_message)

    raw_cancel_targets: tuple[str, ...] = ()

    if names_also_carry_the_candidates:
        raw_cancel_targets = _required_text_tuple(arguments, CANCEL_TARGETS_PROPERTY)

    raw = RawDecision(
        kind=_required_text(arguments, "kind"),
        target_request_id=_required_text(arguments, "target_request_id"),
        standalone_question=_required_text(arguments, "standalone_question"),
        tickers=_required_text_tuple(arguments, "tickers"),
        depends_on=_required_text_tuple(arguments, "depends_on"),
        cost_class=_required_text(arguments, "cost_class"),
        confidence=_required_text(arguments, "confidence"),
        cancel_targets=raw_cancel_targets,
    )

    return raw


def _unknown_value_message(field: str, allowed: tuple[str, ...], text: str) -> str:
    """Return the text that names a value this build does not know.

    Args:
        field: The field's name.
        allowed: The values this build knows.
        text: What the model sent.

    Returns:
        One line naming all three.
    """
    message = f"{field} must be one of {allowed}, got {text!r}"

    return message


def _narrowed_kind(text: str) -> IntakeKind:
    """Return the kind this text is, refusing a kind this build has never heard of.

    The three narrowing functions are written out rather than shared through one generic, because
    a type variable bound to ``str`` solves to ``str`` and loses the literal the caller needs.

    Args:
        text: The kind the model sent.

    Returns:
        The same kind, narrowed.

    Raises:
        ValueError: If the text is not one of the five kinds.
    """
    for one_value in KIND_VALUES:
        if text == one_value:
            narrowed = one_value

            return narrowed

    unknown_message = _unknown_value_message("kind", KIND_VALUES, text)

    raise ValueError(unknown_message)


def _narrowed_cost_class(text: str) -> CostClass:
    """Return the cost class this text is, refusing any other.

    Args:
        text: The cost class the model sent.

    Returns:
        The same cost class, narrowed.

    Raises:
        ValueError: If the text is not one of the three cost classes.
    """
    for one_value in COST_CLASS_VALUES:
        if text == one_value:
            narrowed = one_value

            return narrowed

    unknown_message = _unknown_value_message("cost_class", COST_CLASS_VALUES, text)

    raise ValueError(unknown_message)


def _narrowed_confidence(text: str) -> Confidence:
    """Return the confidence this text is, refusing any other.

    Args:
        text: The confidence the model sent.

    Returns:
        The same confidence, narrowed.

    Raises:
        ValueError: If the text is neither high nor low.
    """
    for one_value in CONFIDENCE_VALUES:
        if text == one_value:
            narrowed = one_value

            return narrowed

    unknown_message = _unknown_value_message("confidence", CONFIDENCE_VALUES, text)

    raise ValueError(unknown_message)


def _resolved_target(
    text: str, live_ids: tuple[RequestId, ...], hint: RequestId | None
) -> RequestId | None:
    """Return the live request a decision points at, or None when it points at none.

    The hint stands in for the string ``none``, which is how a reply that already named a request
    survives a model that did not repeat the id. Either way the answer has to be a currently live
    id, so an invented id, a finished one and a hint that has since finished all come back None.

    Args:
        text: The target the model sent.
        live_ids: The ids this chat has live.
        hint: The request a reply resolved to, or None.

    Returns:
        The live id the decision targets, or None.
    """
    candidate = text

    target_was_left_open = text == NO_TARGET

    if target_was_left_open and hint is not None:
        candidate = hint

    for one_live_id in live_ids:
        if candidate == one_live_id:
            found = one_live_id

            return found

    nothing_targeted = None

    return nothing_targeted


def _kept_dependencies(
    raw_dependencies: tuple[str, ...], live_ids: tuple[RequestId, ...]
) -> frozenset[RequestId]:
    """Return the dependencies worth keeping: the ones that name a live request of this chat.

    An id this chat never had and an id whose request has already finished are both dropped,
    because a request cannot be created waiting on either.

    Args:
        raw_dependencies: The ids the model sent.
        live_ids: The ids this chat has live.

    Returns:
        The ids that survived.
    """
    kept: list[RequestId] = []

    for one_entry in raw_dependencies:
        for one_live_id in live_ids:
            if one_entry == one_live_id:
                kept.append(one_live_id)

    dependencies = frozenset(kept)

    return dependencies


def _normalised_tickers(raw_tickers: tuple[str, ...]) -> tuple[str, ...]:
    """Return the tickers in one spelling and named once each, in the order they arrived.

    Args:
        raw_tickers: The symbols the model sent.

    Returns:
        The same symbols, uppercase and deduplicated.
    """
    kept: list[str] = []

    for one_ticker in raw_tickers:
        upper_ticker = one_ticker.upper()

        already_named = upper_ticker in kept

        if already_named:
            continue

        kept.append(upper_ticker)

    tickers = tuple(kept)

    return tickers


def _burst_text(burst: tuple[ChatMessage, ...]) -> str:
    """Return the burst's own words, which is what intake falls back to when it has nothing better.

    Args:
        burst: The messages the window collected.

    Returns:
        Their texts joined, cut to what a decision may carry.
    """
    texts: list[str] = []

    for one_message in burst:
        texts.append(one_message.text)

    joined = LINE_SEPARATOR.join(texts)

    trimmed = joined[:MAX_STANDALONE_QUESTION_LENGTH]

    return trimmed


def _question_for(kind: IntakeKind, raw_question: str, burst: tuple[ChatMessage, ...]) -> str:
    """Return the standalone question a decision carries.

    Args:
        kind: The kind the decision ended up as.
        raw_question: The rewrite the model sent.
        burst: The messages the window collected.

    Returns:
        The model's rewrite, or the burst's own text when a kind that needs one has none.
    """
    question = raw_question

    kind_needs_a_question = kind in KINDS_REQUIRING_A_QUESTION

    question_is_empty = len(question) == 0

    if kind_needs_a_question and question_is_empty:
        question = _burst_text(burst)

    return question


def _plausible_targets_for(state: ChatState, sender: UserId) -> tuple[RequestId, ...]:
    """Return the live requests an amend or a cancel from this sender could mean.

    A sender can only amend or cancel their own work, so their own live requests are the whole set
    of things such a burst might be about. One of them is no ambiguity at all; two or more is what
    makes a guess worth replacing with a question.

    Args:
        state: The chat as it stands.
        sender: The member who sent the burst.

    Returns:
        The ids the sender owns that have not finished, in arrival order.
    """
    collected: list[RequestId] = []

    for one_request_id in live_request_ids(state):
        one_request = state.requests[one_request_id]

        sender_owns_it = one_request.requester == sender

        if not sender_owns_it:
            continue

        collected.append(one_request_id)

    plausible_targets = tuple(collected)

    return plausible_targets


def _candidate_for(request: Request) -> CancelCandidate:
    """Return one live request as the candidate a cancel answer may name.

    Args:
        request: The request to describe.

    Returns:
        Its id, a one-line question and the entities that question names.
    """
    short_text = _one_line(request.spec.question, MAX_CANDIDATE_TEXT_LENGTH)

    candidate = CancelCandidate(
        request_id=request.request_id,
        short_text=short_text,
        entities=request.spec.tickers,
    )

    return candidate


def cancel_candidates_for(state: ChatState, user: UserId) -> tuple[CancelCandidate, ...]:
    """Return one member's live requests, as the candidates a cancel answer may name.

    Args:
        state: The chat as it stands.
        user: The member who is being asked which of their questions to cancel.

    Returns:
        Their unfinished requests, earliest first, each with a short question and its entities.
    """
    collected: list[CancelCandidate] = []

    for one_request_id in _plausible_targets_for(state, user):
        one_request = state.requests[one_request_id]

        collected.append(_candidate_for(one_request))

    candidates = tuple(collected)

    return candidates


def cancel_candidates_named(
    state: ChatState, request_ids: tuple[RequestId, ...]
) -> tuple[CancelCandidate, ...]:
    """Return the candidates for ids a caller has already settled on, in the order it named them.

    This is the adapter between a list of ids and the list the model is shown, for a caller that
    carries the ids themselves: the step that asked the question chose them, and the answer is
    classified later. An id this chat no longer holds, or whose request has finished since, is
    dropped, because there is nothing left to describe or to cancel.

    Args:
        state: The chat as it stands.
        request_ids: The candidate ids the caller carries.

    Returns:
        The candidates, in the caller's own order.
    """
    collected: list[CancelCandidate] = []

    for one_request_id in request_ids:
        one_request = state.requests.get(one_request_id)

        if one_request is None:
            continue

        request_has_finished = is_terminal(one_request.state)

        if request_has_finished:
            continue

        collected.append(_candidate_for(one_request))

    candidates = tuple(collected)

    return candidates


def cancel_candidates_when_asked(
    state: ChatState, burst: tuple[ChatMessage, ...]
) -> tuple[CancelCandidate, ...]:
    """Return the candidates this burst could be choosing between, when its sender was asked.

    Candidates are offered for one situation only: the sender owes an answer to a question about
    which of their own questions to cancel. Every other burst gets none, so a model that was never
    asked has no way to cancel anything through ``cancel_targets``.

    Args:
        state: The chat as it stood when the question was still open.
        burst: The messages the window collected, whose last sender owns the burst.

    Returns:
        The sender's live requests, or nothing when no cancel question is open for them.

    Raises:
        ValueError: If the burst holds no messages.
    """
    _check_burst_is_not_empty(burst)

    sender = burst[-1].sender

    open_question = state.open_questions.get(sender)

    if open_question is None:
        nothing_was_asked: tuple[CancelCandidate, ...] = ()

        return nothing_was_asked

    question_was_about_a_cancel = open_question.about == CANCEL_CLARIFICATION

    if not question_was_about_a_cancel:
        asked_about_something_else: tuple[CancelCandidate, ...] = ()

        return asked_about_something_else

    candidates = cancel_candidates_for(state, sender)

    return candidates


def _named_candidate(text: str, candidates: tuple[CancelCandidate, ...]) -> RequestId | None:
    """Return the candidate id one returned string names, or None when it names none.

    Args:
        text: One entry of ``cancel_targets``, still untrusted.
        candidates: The ids the caller offered.

    Returns:
        The candidate's own id, or None.
    """
    for one_candidate in candidates:
        if text == one_candidate.request_id:
            found = one_candidate.request_id

            return found

    nothing_named = None

    return nothing_named


def _check_cancel_targets_are_candidates(
    raw_targets: tuple[str, ...], candidates: tuple[CancelCandidate, ...]
) -> None:
    """Reject a cancel that names anything but the candidates it was offered.

    An invented id is not dropped the way an invented dependency is: a dependency only delays work,
    while a cancel throws work away, so a list this build cannot account for is refused whole and
    the burst becomes the fallback. The string ``none`` is the schema's own way of naming nothing,
    so it is allowed through and ignored.

    Args:
        raw_targets: The ids the model sent.
        candidates: The ids the caller offered.

    Raises:
        ValueError: If any entry is neither a candidate nor the no-target string.
    """
    for one_entry in raw_targets:
        if one_entry == NO_TARGET:
            continue

        named = _named_candidate(one_entry, candidates)

        if named is None:
            unknown_message = (
                f"{CANCEL_TARGETS_PROPERTY} must name only the candidates offered, "
                f"got {one_entry!r}"
            )

            raise ValueError(unknown_message)


def _kept_cancel_targets(
    raw_targets: tuple[str, ...],
    plausible_targets: tuple[RequestId, ...],
    candidates: tuple[CancelCandidate, ...],
) -> tuple[RequestId, ...]:
    """Return the cancels worth carrying out: a candidate the sender still has live work for.

    A candidate whose request has finished since the question was asked is dropped rather than
    refused, because there is nothing left to cancel and the rest of the answer still stands. The
    same id twice is one cancel.

    Args:
        raw_targets: The ids the model sent.
        plausible_targets: The sender's own live requests, as the state has them now.
        candidates: The ids the caller offered.

    Returns:
        The ids to cancel, in the order the model named them.
    """
    kept: list[RequestId] = []

    for one_entry in raw_targets:
        named = _named_candidate(one_entry, candidates)

        if named is None:
            continue

        target_is_still_live = named in plausible_targets

        if not target_is_still_live:
            continue

        already_named = named in kept

        if already_named:
            continue

        kept.append(named)

    targets = tuple(kept)

    return targets


def _settled_by_a_reply(
    state: ChatState, sender: UserId, live_ids: tuple[RequestId, ...], hint: RequestId | None
) -> RequestId | None:
    """Return the request a reply settled, when the reply settles one at all.

    A reply is the one unambiguous signal intake has: the member pointed at a message and the
    rules resolved that message to a request. It stands only for a request that is still live and
    that this sender owns, because those are the only ones an amend or a cancel of theirs could
    mean. Anything else comes back None, which leaves the model's own target in charge.

    Args:
        state: The chat as it stands.
        sender: The member who sent the burst.
        live_ids: The ids this chat has live.
        hint: The request a reply resolved to, or None.

    Returns:
        The request the reply settled, or None when nothing was settled.
    """
    if hint is None:
        no_reply = None

        return no_reply

    for one_live_id in live_ids:
        if one_live_id != hint:
            continue

        one_request = state.requests[one_live_id]

        sender_owns_it = one_request.requester == sender

        if sender_owns_it:
            settled = one_live_id

            return settled

    nothing_settled = None

    return nothing_settled


def _reference_outcome(
    raw: RawDecision,
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    sender: UserId,
    cost_class: CostClass,
) -> IntakeOutcome:
    """Return what a burst that only points at something means, read off the chat's own state.

    The sender's live requests decide it and the model's confidence does not: two or more and
    there is nothing to choose between, so the sender is asked which they mean; exactly one and
    that is the only thing they could be pointing at, so it is amended; none and there is nothing
    to point at, so the burst is chatter. The kind and the target are code's own conclusion, which
    is why the confidence is high, and the amendment still carries the model's words.

    Args:
        raw: The values the model sent.
        state: The chat as it stands.
        burst: The messages the window collected.
        sender: The member who sent the burst.
        cost_class: The cost class the model reported.

    Returns:
        The decision the state settles on, or the question to put back when it settles nothing.
    """
    plausible_targets = _plausible_targets_for(state, sender)

    target_count = len(plausible_targets)

    if target_count > ONE_LIVE_REQUEST:
        ambiguous = Clarify(question_text=AMBIGUOUS_TARGET_QUESTION, about="question")

        return ambiguous

    if target_count == NO_LIVE_REQUESTS:
        ignored = IntakeDecision(
            kind=CHATTER_KIND,
            target_request_id=None,
            standalone_question=NO_QUESTION,
            tickers=(),
            depends_on=frozenset(),
            cost_class=cost_class,
            confidence=REFERENCE_CONFIDENCE,
        )

        return ignored

    only_target = plausible_targets[0]

    tickers = _normalised_tickers(raw.tickers)

    question = _question_for(AMEND_KIND, raw.standalone_question, burst)

    amended = IntakeDecision(
        kind=AMEND_KIND,
        target_request_id=only_target,
        standalone_question=question,
        tickers=tickers,
        depends_on=frozenset(),
        cost_class=cost_class,
        confidence=REFERENCE_CONFIDENCE,
    )

    return amended


def _fallback_decision(burst: tuple[ChatMessage, ...]) -> IntakeDecision:
    """Return the decision every illegal classification becomes.

    A new request carrying the burst's own text is the one answer that is always available and
    always legal: it names no live request, so it cannot disturb one, and the worker sees the words
    the sender actually wrote.

    Args:
        burst: The messages the window collected.

    Returns:
        A low-confidence new request.
    """
    decision = IntakeDecision(
        kind=NEW_KIND,
        target_request_id=None,
        standalone_question=_burst_text(burst),
        tickers=(),
        depends_on=frozenset(),
        cost_class=FALLBACK_COST_CLASS,
        confidence=FALLBACK_CONFIDENCE,
    )

    return decision


def _decision_from(
    raw: RawDecision,
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    hint: RequestId | None,
) -> IntakeOutcome:
    """Return what one raw classification means, or raise when it means nothing legal.

    The adjustments to an ``amend`` or a ``cancel`` are tried in one order: a reply that settled a
    live request of the sender's is believed and nothing more is asked, a low confidence otherwise
    asks when the sender has more than one live request and demotes otherwise, a target that is no
    longer live demotes, and a target someone else owns demotes and becomes a dependency.

    The reference check runs last, on the target the adjustments settled on, and for every kind: a
    burst that only points and resolved nothing is settled by the sender's live requests alone.

    Args:
        raw: The values the model sent.
        state: The chat as it stands.
        burst: The messages the window collected.
        hint: The request a reply resolved to, or None.

    Returns:
        The decision, or the clarifying question to put back instead.

    Raises:
        ValueError: If any value is one this build does not know, or the values together do not
            make a legal decision.
    """
    live_ids = live_request_ids(state)

    sender = burst[-1].sender

    kind = _narrowed_kind(raw.kind)

    cost_class = _narrowed_cost_class(raw.cost_class)

    confidence = _narrowed_confidence(raw.confidence)

    target = _resolved_target(raw.target_request_id, live_ids, hint)

    dependencies = _kept_dependencies(raw.depends_on, live_ids)

    replied_target = _settled_by_a_reply(state, sender, live_ids, hint)

    kind_touches_live_work = kind in AMENDING_KINDS

    if kind_touches_live_work:
        if replied_target is not None:
            target = replied_target

        elif confidence == LOW_CONFIDENCE:
            plausible_targets = _plausible_targets_for(state, sender)

            target_is_ambiguous = len(plausible_targets) > ONE_LIVE_REQUEST

            if target_is_ambiguous:
                ambiguous = Clarify(question_text=AMBIGUOUS_TARGET_QUESTION, about="question")

                return ambiguous

            target = None

            kind = NEW_KIND

        elif target is None:
            kind = NEW_KIND

        elif state.requests[target].requester != sender:
            dependencies = dependencies | frozenset([target])

            target = None

            kind = NEW_KIND

    nothing_was_resolved = target is None

    burst_only_points = text_is_a_bare_reference(_burst_text(burst))

    if nothing_was_resolved and burst_only_points:
        settled_by_the_state = _reference_outcome(raw, state, burst, sender, cost_class)

        return settled_by_the_state

    tickers = _normalised_tickers(raw.tickers)

    question = _question_for(kind, raw.standalone_question, burst)

    decision = IntakeDecision(
        kind=kind,
        target_request_id=target,
        standalone_question=question,
        tickers=tickers,
        depends_on=dependencies,
        cost_class=cost_class,
        confidence=confidence,
    )

    return decision


def _chosen_cancel(
    raw: RawDecision,
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    candidates: tuple[CancelCandidate, ...],
) -> ValidatedBurst | None:
    """Return the cancel the answer chose from its candidates, or None when it chose none.

    The candidates are the sender's own live requests, so a cancel reached this way cannot touch
    another member's work however the model phrased it. The kind the model sent is not consulted:
    a burst answering "which of your questions do you want me to cancel?" with an id has told us
    what to do, and a model calling that an ``answer`` or a ``new`` question has not. The
    confidence is high for the same reason the reference outcome's is: this is code's conclusion.

    Args:
        raw: The values the model sent.
        state: The chat as it stands.
        burst: The messages the window collected.
        candidates: The ids the caller offered, which is empty for most calls.

    Returns:
        The cancel and the ids it covers, or None when the answer named nothing to cancel.

    Raises:
        ValueError: If the answer names an id that was never a candidate, or the cost class is one
            this build does not know.
    """
    _check_cancel_targets_are_candidates(raw.cancel_targets, candidates)

    sender = burst[-1].sender

    plausible_targets = _plausible_targets_for(state, sender)

    targets = _kept_cancel_targets(raw.cancel_targets, plausible_targets, candidates)

    target_count = len(targets)

    if target_count == 0:
        nothing_was_chosen = None

        return nothing_was_chosen

    cost_class = _narrowed_cost_class(raw.cost_class)

    cancelled = IntakeDecision(
        kind=CANCEL_KIND,
        target_request_id=targets[0],
        standalone_question=NO_QUESTION,
        tickers=(),
        depends_on=frozenset(),
        cost_class=cost_class,
        confidence=REFERENCE_CONFIDENCE,
    )

    chosen = ValidatedBurst(outcome=cancelled, cancel_targets=targets)

    return chosen


def _validated_from(
    raw: RawDecision,
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    hint: RequestId | None,
    candidates: tuple[CancelCandidate, ...],
) -> ValidatedBurst:
    """Return what one raw classification means, or raise when it means nothing legal.

    A chosen cancel is read first and nothing else is asked: the ids came off a list this side
    built, which is a stronger signal than any of the words in the same reply.

    Args:
        raw: The values the model sent.
        state: The chat as it stands.
        burst: The messages the window collected.
        hint: The request a reply resolved to, or None.
        candidates: The ids the caller offered.

    Returns:
        The outcome and the requests it cancels.

    Raises:
        ValueError: If any value is one this build does not know, or the values together do not
            make a legal decision.
    """
    chosen = _chosen_cancel(raw, state, burst, candidates)

    if chosen is not None:
        return chosen

    outcome = _decision_from(raw, state, burst, hint)

    outcome = _kept_about_the_cancel(outcome, candidates)

    no_cancels: tuple[RequestId, ...] = ()

    validated_burst = ValidatedBurst(outcome=outcome, cancel_targets=no_cancels)

    return validated_burst


def _kept_about_the_cancel(
    outcome: IntakeOutcome, candidates: tuple[CancelCandidate, ...]
) -> IntakeOutcome:
    """Return the outcome with any question put back still being about the cancel.

    A burst that was offered candidates is an answer to "which of your questions do you want me to
    cancel?", and an unreadable one has to be asked again as that same question. Letting it come
    back as the ordinary "which do you mean?" loses the candidate list, and the answer to the
    re-asked question is then classified as a bare phrase and becomes a new request - which is the
    defect this whole field exists to fix, reappearing one turn later.

    Args:
        outcome: What validation settled on.
        candidates: The requests the open question was choosing between.

    Returns:
        The outcome, with a question re-badged as being about the cancel when there were any.
    """
    candidate_count = len(candidates)

    if candidate_count == 0:
        return outcome

    if not isinstance(outcome, Clarify):
        return outcome

    still_about_the_cancel = Clarify(question_text=CANCEL_WHICH_QUESTION, about="cancel")

    return still_about_the_cancel


def validated(
    raw: RawDecision,
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    hint: RequestId | None,
    candidates: tuple[CancelCandidate, ...] = (),
) -> ValidatedBurst:
    """Return what a raw classification becomes, for every raw classification there is.

    This is total over a non-empty burst: whatever the model sent, an outcome comes back. Values
    this build does not know, ids it never had, and combinations ``IntakeDecision`` itself refuses
    all end as a new request carrying the burst's own text, since ``pydantic.ValidationError`` is
    a ``ValueError``. The fallback is a decision rather than a question, because a burst nobody
    could read is still better answered in the sender's own words than queried, and it cancels
    nothing: a list that could not be read is not a list anybody should act on.

    Args:
        raw: The values the model sent.
        state: The chat as it stands.
        burst: The messages the window collected, whose last sender owns the burst.
        hint: The request a reply resolved to, or None.
        candidates: The sender's own live requests, when they were asked which to cancel.

    Returns:
        A decision that names a live request or none and never cancels work another user owns, or
        a ``Clarify`` when guessing would be worse than asking, with every request it cancels.

    Raises:
        ValueError: If the burst holds no messages, which is a caller that has nothing to classify.
    """
    _check_burst_is_not_empty(burst)

    try:
        validated_burst = _validated_from(raw, state, burst, hint, candidates)
    except ValueError:
        no_cancels: tuple[RequestId, ...] = ()

        validated_burst = ValidatedBurst(
            outcome=_fallback_decision(burst), cancel_targets=no_cancels
        )

    return validated_burst


def validate(
    raw: RawDecision,
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    hint: RequestId | None,
    candidates: tuple[CancelCandidate, ...] = (),
) -> IntakeOutcome:
    """Return the outcome ``validated`` reached, for a caller that cancels at most one request.

    Args:
        raw: The values the model sent.
        state: The chat as it stands.
        burst: The messages the window collected, whose last sender owns the burst.
        hint: The request a reply resolved to, or None.
        candidates: The sender's own live requests, when they were asked which to cancel.

    Returns:
        The outcome alone. A cancel naming several candidates comes back naming the first, so a
        caller that reads this rather than ``validated`` carries out part of the answer.

    Raises:
        ValueError: If the burst holds no messages, which is a caller that has nothing to classify.
    """
    validated_burst = validated(raw, state, burst, hint, candidates)

    outcome = validated_burst.outcome

    return outcome
