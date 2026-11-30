"""The classifier's schema, its prompt, its parser and the validation that follows the model.

The schema is pinned twice: byte for byte against a golden for a fixed ledger, and against the
list of JSON Schema keywords Anthropic's structured-outputs documentation says strict tool use
supports. The second is the one that matters, because an unsupported keyword is a 400 on every
intake call at once rather than a wrong answer on one.

Validation gets one test per rule and then a property, and the property is measured rather than
trusted: a survey beside it counts how often the drawn decisions really aimed an amend or a cancel
at another user's live request, which is the case the property exists to be able to fail on.
"""

import hashlib
import json
import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast, get_args

import pytest
from hypothesis import given
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import JsonValue

from chatagent.domain.chat_state import ChatState, OpenQuestion, empty, fold
from chatagent.domain.decisions import (
    MAX_STANDALONE_QUESTION_LENGTH,
    Confidence,
    IntakeDecision,
    IntakeKind,
)
from chatagent.domain.events import MAX_CLARIFICATION_QUESTION_LENGTH, ClarificationAbout
from chatagent.domain.fields import evolve
from chatagent.domain.ids import (
    RequestId,
    UserId,
    make_chat_id,
    make_message_id,
    make_request_id,
    make_user_id,
)
from chatagent.domain.messages import ChatMessage
from chatagent.domain.requests import MAX_TICKERS, CostClass, Request, RequestState, is_terminal
from chatagent.intake.classifier import (
    AMBIGUOUS_TARGET_QUESTION,
    AMENDING_KINDS,
    CANCEL_CANDIDATE_COLUMNS,
    CANCEL_CANDIDATE_HEADER,
    CANCEL_TARGETS_PROPERTY,
    CLASSIFY_MAX_TOKENS,
    CLASSIFY_PROMPT_FILE,
    CLASSIFY_SYSTEM_PROMPT,
    CLASSIFY_TEMPERATURE,
    CLASSIFY_TOOL_NAME,
    CONFIDENCE_VALUES,
    COST_CLASS_VALUES,
    DEFAULT_CLASSIFIER_MODEL,
    KIND_VALUES,
    MAX_CANDIDATE_TEXT_LENGTH,
    NO_TARGET,
    PROPERTIES_WITH_CANDIDATES,
    RECENT_MESSAGE_LIMIT,
    REQUIRED_PROPERTIES,
    CancelCandidate,
    Clarify,
    ClassifierConfig,
    ClassifierOutputError,
    IntakeOutcome,
    RawDecision,
    build_classify_request,
    build_classify_tool,
    cancel_candidates_for,
    cancel_candidates_named,
    cancel_candidates_when_asked,
    classify_user_content,
    live_request_ids,
    parse_classify_response,
    validate,
    validated,
)
from chatagent.intake.rules import CANCEL_WHICH_QUESTION
from chatagent.ports.model import (
    STRICT_SCHEMA_KEYWORDS,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    ToolSpec,
)
from tests.builders import (
    make_chat_message,
    make_model_response,
    make_request,
    make_request_spec,
    make_text_block,
    make_tool_use_block,
)
from tests.conftest import slow_property
from tests.histories import CHAT_HISTORIES, CHAT_USER_ID_VALUES, ChatHistory

CHAT_ID = make_chat_id("chat-1")

ALICE = make_user_id("alice")

BOB = make_user_id("bob")

BASE_TIME = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

ONLY_REVISION = 1

A_QUESTION = "what is the dividend yield on AAPL"

ANOTHER_QUESTION = "compare NVDA and AMD on revenue growth"

BURST_MESSAGE_ID = "BURST-1"

SECOND_BURST_MESSAGE_ID = "BURST-2"

UNKNOWN_REQUEST_ID = "NOT-A-REQUEST"

A_BURST_TEXT = "and what about MSFT?"

GOLDEN_DIRECTORY = "golden"

TOOL_GOLDEN_TWO_LIVE = "classify_tool_two_live"

TOOL_GOLDEN_NO_LIVE = "classify_tool_no_live"

REQUEST_GOLDEN_TWO_LIVE = "classify_request_two_live"

TOOL_GOLDEN_CANDIDATES = "classify_tool_cancel_candidates"

QUESTION_WINDOW = timedelta(seconds=600)

DEFAULT_CONFIG = ClassifierConfig()

SUPPORTED_SCHEMA_KEYWORDS = STRICT_SCHEMA_KEYWORDS
"""The keywords this schema is allowed to use, read off Anthropic's documented subset.

The set itself lives in ``chatagent.ports.model`` so that this hand-built schema and the schemas
generated from a tool's input model are held to one list and cannot drift apart. The name is kept
here because this suite reads it in four places and the shorter name says less about where it came
from.
"""

SUPPORTED_BASIC_TYPES = frozenset(
    ["object", "array", "string", "integer", "number", "boolean", "null"]
)

SUPPORTED_MIN_ITEMS_VALUES = frozenset([0, 1])

ALL_REQUEST_STATES = list(RequestState)

LIVE_REQUEST_STATES = [
    RequestState.WAITING,
    RequestState.QUEUED,
    RequestState.RUNNING,
    RequestState.READY,
]

FINISHED_REQUEST_STATES = [RequestState.POSTED, RequestState.CANCELLED, RequestState.FAILED]

ALICE_FIRST_ID = "r-alice-0"

ALICE_SECOND_ID = "r-alice-1"

BOB_FIRST_ID = "r-bob-0"

BOB_SECOND_ID = "r-bob-1"

SCRIPTED_REQUEST_IDS = (ALICE_FIRST_ID, ALICE_SECOND_ID, BOB_FIRST_ID, BOB_SECOND_ID)

MAX_REQUESTS_PER_USER = 2


def chat_message(
    *,
    text: str,
    sender: UserId = ALICE,
    message_id: str = BURST_MESSAGE_ID,
    reply_to: str | None = None,
    seq: int = 0,
) -> ChatMessage:
    """Return one message, with the fields the classifier does not read left fixed."""
    built_message = make_chat_message(
        message_id=message_id,
        chat_id=CHAT_ID,
        sender=sender,
        text=text,
        reply_to=reply_to,
        received_at=BASE_TIME,
        seq=seq,
    )

    return built_message


def burst_of(text: str, *, sender: UserId = ALICE) -> tuple[ChatMessage, ...]:
    """Return a one-message burst, which is what most of these tests are about."""
    one_message = chat_message(text=text, sender=sender)

    burst = (one_message,)

    return burst


def request_of(
    *,
    request_id: str,
    requester: UserId,
    state: RequestState = RequestState.RUNNING,
    question: str = A_QUESTION,
    seq: int = 0,
) -> Request:
    """Return one request of a chat, with its origin message named after it."""
    built_spec = make_request_spec(
        question=question, tickers=("AAPL",), as_of=BASE_TIME, cost_class="quick"
    )

    posted_revision = None

    if state == RequestState.POSTED:
        posted_revision = ONLY_REVISION

    built_request = make_request(
        request_id=request_id,
        chat_id=CHAT_ID,
        requester=requester,
        origin_message_id=f"origin-{request_id}",
        seq=seq,
        revision=ONLY_REVISION,
        spec=built_spec,
        state=state,
        depends_on=frozenset(),
        replaces=None,
        posted_revision=posted_revision,
        active_workers=frozenset(),
    )

    return built_request


def scripted_state(
    *,
    requests: tuple[Request, ...] = (),
    messages: tuple[ChatMessage, ...] = (),
) -> ChatState:
    """Return the state these requests and messages add up to, in the order they are given.

    The defaults are empty, so each test names only the index its own rule reads. The no-default
    rule in the conventions note is about ``tests/builders.py``, whose job is to stop several files
    disagreeing about one model's fields; this helper lives in the only file that calls it.
    """
    request_index: dict[str, Request] = {}

    request_order: list[str] = []

    for one_request in requests:
        request_index[one_request.request_id] = one_request

        request_order.append(one_request.request_id)

    message_index: dict[str, ChatMessage] = {}

    for one_message in messages:
        message_index[one_message.message_id] = one_message

    built_state = evolve(
        empty(CHAT_ID),
        requests=request_index,
        request_order=tuple(request_order),
        messages=message_index,
    )

    return built_state


def with_open_question(state: ChatState, user: UserId, about: ClarificationAbout) -> ChatState:
    """Return the same chat with one member owing an answer to a question of this kind.

    ``OpenQuestion`` is built here rather than through ``tests/builders.py``, which carries no
    builder for it: ``tests/unit/intake/test_rules.py`` builds it the same way, because it is a
    value of the projection rather than a domain value a test hands to the fold.
    """
    asked = OpenQuestion(
        request_id=None,
        message_ids=(make_message_id(BURST_MESSAGE_ID),),
        about=about,
        asked_at=BASE_TIME,
        expires_at=BASE_TIME + QUESTION_WINDOW,
    )

    questions = {user: asked}

    built_state = evolve(state, open_questions=questions)

    return built_state


def two_live_requests() -> tuple[Request, ...]:
    """Return the fixed ledger the goldens are recorded for: one request each, both live."""
    alices = request_of(
        request_id=ALICE_FIRST_ID,
        requester=ALICE,
        state=RequestState.RUNNING,
        question=A_QUESTION,
        seq=0,
    )

    bobs = request_of(
        request_id=BOB_FIRST_ID,
        requester=BOB,
        state=RequestState.QUEUED,
        question=ANOTHER_QUESTION,
        seq=1,
    )

    requests = (alices, bobs)

    return requests


def golden_state() -> ChatState:
    """Return the fixed state the goldens are recorded for: two live requests and three messages."""
    first_message = chat_message(
        text="what is the dividend yield on AAPL?", sender=ALICE, message_id="m-1", seq=0
    )

    second_message = chat_message(
        text="compare NVDA and AMD on revenue growth", sender=BOB, message_id="m-2", seq=1
    )

    third_message = chat_message(text="morning all", sender=BOB, message_id="m-3", seq=2)

    built_state = scripted_state(
        requests=two_live_requests(),
        messages=(first_message, second_message, third_message),
    )

    return built_state


def golden_burst() -> tuple[ChatMessage, ...]:
    """Return the fixed burst the goldens are recorded for."""
    burst = burst_of(A_BURST_TEXT, sender=ALICE)

    return burst


def read_golden(name: str) -> Any:
    """Return one recorded golden file, read from ``tests/golden``."""
    tests_root = pathlib.Path(__file__).parents[2]

    golden_file = tests_root / GOLDEN_DIRECTORY / f"{name}.json"

    golden_text = golden_file.read_text(encoding="utf-8")

    recorded = json.loads(golden_text)

    return recorded


def schema_of(spec: ToolSpec) -> Any:
    """Return a built spec's input schema, as the JSON the provider would receive."""
    rendered = json.loads(spec.model_dump_json())

    schema = rendered["input_schema"]

    return schema


def request_fingerprint(request: ModelRequest) -> dict[str, Any]:
    """Return what a classify request is, with the system prompt reduced to its digest.

    The prompt itself is five kilobytes of worked examples, so recording it twice would make the
    golden unreadable and a one-word edit would rewrite it. The digest changes on any edit, which
    is the whole job, and the user content is recorded in full because that is what is built.
    """
    system_bytes = request.system.encode("utf-8")

    system_digest = hashlib.sha256(system_bytes).hexdigest()

    user_texts: list[str] = []

    for one_message in request.messages:
        for one_block in one_message.content:
            user_texts.append(json.loads(one_block.model_dump_json())["text"])

    tool_names: list[str] = []

    for one_tool in request.tools:
        tool_names.append(one_tool.name)

    rendered = json.loads(request.model_dump_json())

    fingerprint = {
        "purpose": rendered["purpose"],
        "model": rendered["model"],
        "system_sha256": system_digest,
        "user_content": user_texts,
        "tool_names": tool_names,
        "tool_choice": rendered["tool_choice"],
        "max_tokens": rendered["max_tokens"],
        "temperature": rendered["temperature"],
    }

    return fingerprint


def raw_decision(
    *,
    kind: str,
    target_request_id: str,
    standalone_question: str,
    tickers: tuple[str, ...],
    depends_on: tuple[str, ...],
    cost_class: str,
    confidence: str,
    cancel_targets: tuple[str, ...] = (),
) -> RawDecision:
    """Return one raw classification, every field named by the caller.

    ``cancel_targets`` is the one field with a default here, because the schema offers it only for
    a burst answering which question to cancel, so every other test is about a reply that carries
    an empty one. The no-default rule is about ``tests/builders.py``, which this is not.
    """
    built = RawDecision(
        kind=kind,
        target_request_id=target_request_id,
        standalone_question=standalone_question,
        tickers=tickers,
        depends_on=depends_on,
        cost_class=cost_class,
        confidence=confidence,
        cancel_targets=cancel_targets,
    )

    return built


def a_raw_amend(*, target: str, confidence: str = "high") -> RawDecision:
    """Return a raw amend naming one target, which is what most validation tests start from."""
    built = raw_decision(
        kind="amend",
        target_request_id=target,
        standalone_question=ANOTHER_QUESTION,
        tickers=(),
        depends_on=(),
        cost_class="quick",
        confidence=confidence,
    )

    return built


def a_raw_cancel(*, target: str, confidence: str = "high") -> RawDecision:
    """Return a raw cancel naming one target."""
    built = raw_decision(
        kind="cancel",
        target_request_id=target,
        standalone_question="",
        tickers=(),
        depends_on=(),
        cost_class="quick",
        confidence=confidence,
    )

    return built


def a_raw_new(
    *,
    question: str = ANOTHER_QUESTION,
    tickers: tuple[str, ...] = (),
    depends_on: tuple[str, ...] = (),
) -> RawDecision:
    """Return a raw new question, targeting nothing."""
    built = raw_decision(
        kind="new",
        target_request_id=NO_TARGET,
        standalone_question=question,
        tickers=tickers,
        depends_on=depends_on,
        cost_class="quick",
        confidence="high",
    )

    return built


def tool_arguments(raw: RawDecision, *, offer_cancel_targets: bool = False) -> dict[str, JsonValue]:
    """Return the JSON object a model honouring the schema would send for one raw decision.

    The eighth key is written when the schema would have offered it, which is when candidates were
    given, and also whenever the decision carries targets, since a model cannot answer a field it
    was never shown.
    """
    arguments: dict[str, JsonValue] = {
        "kind": raw.kind,
        "target_request_id": raw.target_request_id,
        "standalone_question": raw.standalone_question,
        "tickers": list(raw.tickers),
        "depends_on": list(raw.depends_on),
        "cost_class": raw.cost_class,
        "confidence": raw.confidence,
    }

    targets_were_answered = len(raw.cancel_targets) > 0

    field_was_shown = offer_cancel_targets or targets_were_answered

    if field_was_shown:
        arguments[CANCEL_TARGETS_PROPERTY] = list(raw.cancel_targets)

    return arguments


def tool_call_response(
    arguments: JsonValue, *, name: str = CLASSIFY_TOOL_NAME, with_text: bool = False
) -> ModelResponse:
    """Return a response whose content is one tool call, optionally preceded by text."""
    call_block = make_tool_use_block(id="call-1", name=name, input=arguments)

    content = (call_block,)

    if with_text:
        text_block = make_text_block(text="classifying")

        content = (text_block, call_block)

    built = make_model_response(
        stop_reason="tool_use", content=content, input_tokens=100, output_tokens=20
    )

    return built


def run_property(decorated: object) -> None:
    """Run one ``@given`` property to completion, so a survey can measure across every example."""
    runnable = cast(Callable[[], None], decorated)

    runnable()


def test_the_literal_tuples_match_the_domain_literals() -> None:
    """The schema's enums are written out here, so a kind added to the domain must reach them."""
    assert get_args(IntakeKind) == KIND_VALUES

    assert get_args(CostClass) == COST_CLASS_VALUES

    assert get_args(Confidence) == CONFIDENCE_VALUES


def test_the_required_properties_are_the_seven_the_spec_names() -> None:
    assert REQUIRED_PROPERTIES == (
        "kind",
        "target_request_id",
        "standalone_question",
        "tickers",
        "depends_on",
        "cost_class",
        "confidence",
    )


def test_the_amending_kinds_are_the_two_that_touch_live_work() -> None:
    assert frozenset(["amend", "cancel"]) == AMENDING_KINDS


def test_the_tool_spec_matches_its_golden_for_a_two_request_ledger() -> None:
    """The schema is what the model is constrained by, so it is pinned byte for byte."""
    built = json.loads(build_classify_tool(golden_state(), golden_burst()).model_dump_json())

    recorded = read_golden(TOOL_GOLDEN_TWO_LIVE)

    assert built == recorded


def test_the_tool_spec_matches_its_golden_for_an_empty_ledger() -> None:
    """The no-live-requests form is a different schema, so it is pinned separately."""
    built = json.loads(build_classify_tool(empty(CHAT_ID), golden_burst()).model_dump_json())

    recorded = read_golden(TOOL_GOLDEN_NO_LIVE)

    assert built == recorded


def collect_schema_keywords(node: Any, path: str, found: list[str]) -> None:
    """Walk a schema and record every keyword it uses, checking each one's value shape.

    The published meta-schema is checked separately, by the test below that calls
    ``Draft202012Validator``. This walk exists for what the meta-schema cannot judge: the
    provider's narrower subset, which admits only these eight keywords and limits their values
    further than the draft does.
    """
    assert isinstance(node, dict), f"{path} is not a schema object"

    node_keys = cast(dict[str, Any], node)

    for one_keyword in node_keys:
        found.append(one_keyword)

        assert one_keyword in SUPPORTED_SCHEMA_KEYWORDS, (
            f"{path} uses the JSON Schema keyword {one_keyword!r}, which this schema is not "
            f"built to emit; every keyword it does emit was confirmed against the provider's "
            f"documented subset"
        )

    if "type" in node_keys:
        type_value = node_keys["type"]

        assert isinstance(type_value, str), f"{path}.type must be a string"

        assert type_value in SUPPORTED_BASIC_TYPES, f"{path}.type is {type_value!r}"

    if "description" in node_keys:
        assert isinstance(node_keys["description"], str), f"{path}.description must be a string"

    if "additionalProperties" in node_keys:
        extra_value = node_keys["additionalProperties"]

        assert extra_value is False, (
            f"{path}.additionalProperties must be false, since the subset rejects every other "
            f"value, got {extra_value!r}"
        )

    if "required" in node_keys:
        required_value = node_keys["required"]

        assert isinstance(required_value, list), f"{path}.required must be an array"

        required_names = cast(list[Any], required_value)

        for one_name in required_names:
            assert isinstance(one_name, str), f"{path}.required holds a non-string"

        assert len(set(required_names)) == len(required_names), f"{path}.required repeats a name"

    if "enum" in node_keys:
        enum_value = node_keys["enum"]

        assert isinstance(enum_value, list), f"{path}.enum must be an array"

        enum_entries = cast(list[Any], enum_value)

        assert len(enum_entries) > 0, f"{path}.enum must not be empty"

        for one_entry in enum_entries:
            entry_is_primitive = isinstance(one_entry, str | int | float | bool | None)

            assert entry_is_primitive, (
                f"{path}.enum holds {one_entry!r}, and the subset rejects complex types in enums"
            )

        assert len(set(enum_entries)) == len(enum_entries), f"{path}.enum repeats a value"

    if "minItems" in node_keys:
        min_items_value = node_keys["minItems"]

        assert isinstance(min_items_value, int), f"{path}.minItems must be an integer"

        assert min_items_value in SUPPORTED_MIN_ITEMS_VALUES, (
            f"{path}.minItems is {min_items_value}, and the subset supports only 0 and 1"
        )

    if "properties" in node_keys:
        properties_value = node_keys["properties"]

        assert isinstance(properties_value, dict), f"{path}.properties must be an object"

        property_schemas = cast(dict[str, Any], properties_value)

        for one_property_name in property_schemas:
            collect_schema_keywords(
                property_schemas[one_property_name],
                f"{path}.properties.{one_property_name}",
                found,
            )

    if "items" in node_keys:
        collect_schema_keywords(node_keys["items"], f"{path}.items", found)


@pytest.mark.parametrize("live_count", [0, 1, 2])
def test_the_schema_is_valid_against_the_published_draft_2020_12_meta_schema(
    live_count: int,
) -> None:
    """The schema must be a legal JSON Schema, judged by the draft itself and not by us.

    The keyword allow-list beside this test checks the provider's narrower subset, which the
    meta-schema knows nothing about, so both checks are needed: one says the schema is legal, the
    other says the provider will accept it.
    """
    requests = two_live_requests()[:live_count]

    state = scripted_state(requests=requests)

    schema = schema_of(build_classify_tool(state, golden_burst()))

    Draft202012Validator.check_schema(schema)


@pytest.mark.parametrize("live_count", [0, 1, 2])
def test_the_schema_uses_only_the_keywords_strict_tool_use_supports(live_count: int) -> None:
    """An unsupported keyword is a 400 on every intake call at once, so the set is an allow-list."""
    requests = two_live_requests()[:live_count]

    state = scripted_state(requests=requests)

    schema = schema_of(build_classify_tool(state, golden_burst()))

    found: list[str] = []

    collect_schema_keywords(schema, "schema", found)

    assert set(found) <= SUPPORTED_SCHEMA_KEYWORDS


def test_the_schema_uses_every_keyword_the_allow_list_names() -> None:
    """A keyword nobody emits would make the allow-list unfalsifiable, so the set is exact."""
    schema = schema_of(build_classify_tool(golden_state(), golden_burst()))

    found: list[str] = []

    collect_schema_keywords(schema, "schema", found)

    assert set(found) == SUPPORTED_SCHEMA_KEYWORDS


def test_the_keyword_check_rejects_an_unsupported_keyword() -> None:
    """The allow-list is only worth having if it fires, so one planted keyword is checked here."""
    planted = {"type": "array", "items": {"type": "string"}, "maxItems": 0}

    found: list[str] = []

    with pytest.raises(AssertionError, match="maxItems"):
        collect_schema_keywords(planted, "schema", found)


def test_the_keyword_check_rejects_min_items_the_subset_does_not_support() -> None:
    planted = {"type": "array", "items": {"type": "string"}, "minItems": 2}

    found: list[str] = []

    with pytest.raises(AssertionError, match="minItems"):
        collect_schema_keywords(planted, "schema", found)


def test_the_keyword_check_rejects_an_open_object() -> None:
    planted: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": True}

    found: list[str] = []

    with pytest.raises(AssertionError, match="additionalProperties"):
        collect_schema_keywords(planted, "schema", found)


def test_the_keyword_check_rejects_a_complex_enum_entry() -> None:
    planted = {"type": "string", "enum": [["a"]]}

    found: list[str] = []

    with pytest.raises(AssertionError, match="complex types in enums"):
        collect_schema_keywords(planted, "schema", found)


def test_the_schema_is_a_closed_object_with_every_property_required() -> None:
    spec = build_classify_tool(golden_state(), golden_burst())

    schema = schema_of(spec)

    assert spec.strict is True

    assert spec.name == CLASSIFY_TOOL_NAME

    assert schema["type"] == "object"

    assert schema["additionalProperties"] is False

    assert schema["required"] == list(REQUIRED_PROPERTIES)

    assert sorted(schema["properties"]) == sorted(REQUIRED_PROPERTIES)


def test_the_target_enum_is_the_live_ids_plus_the_none_string() -> None:
    schema = schema_of(build_classify_tool(golden_state(), golden_burst()))

    assert schema["properties"]["target_request_id"]["enum"] == [
        ALICE_FIRST_ID,
        BOB_FIRST_ID,
        NO_TARGET,
    ]


@pytest.mark.parametrize("finished_state", FINISHED_REQUEST_STATES)
def test_the_target_enum_leaves_out_a_request_that_has_finished(
    finished_state: RequestState,
) -> None:
    """An id the model cannot name is an id it cannot amend, which is what a per-call enum buys."""
    finished = request_of(request_id=ALICE_FIRST_ID, requester=ALICE, state=finished_state, seq=0)

    live = request_of(request_id=BOB_FIRST_ID, requester=BOB, state=RequestState.RUNNING, seq=1)

    state = scripted_state(requests=(finished, live))

    schema = schema_of(build_classify_tool(state, golden_burst()))

    assert schema["properties"]["target_request_id"]["enum"] == [BOB_FIRST_ID, NO_TARGET]


def test_the_dependency_enum_is_the_live_ids_alone() -> None:
    schema = schema_of(build_classify_tool(golden_state(), golden_burst()))

    dependency_items = schema["properties"]["depends_on"]["items"]

    assert dependency_items["enum"] == [ALICE_FIRST_ID, BOB_FIRST_ID]

    assert schema["properties"]["depends_on"]["minItems"] == 0


def test_the_dependency_enum_falls_back_to_the_none_string_with_no_live_requests() -> None:
    """``maxItems`` is outside the supported subset, so an empty list is asked for, not enforced."""
    schema = schema_of(build_classify_tool(empty(CHAT_ID), golden_burst()))

    dependency_items = schema["properties"]["depends_on"]["items"]

    assert dependency_items["enum"] == [NO_TARGET]

    assert schema["properties"]["depends_on"]["minItems"] == 0

    assert schema["properties"]["target_request_id"]["enum"] == [NO_TARGET]


def two_candidates() -> tuple[CancelCandidate, ...]:
    """Return the two candidates a sender with two live questions is asked to choose between."""
    first = CancelCandidate(
        request_id=make_request_id(ALICE_FIRST_ID), short_text=A_QUESTION, entities=("AAPL",)
    )

    second = CancelCandidate(
        request_id=make_request_id(ALICE_SECOND_ID),
        short_text=ANOTHER_QUESTION,
        entities=("NVDA", "AMD"),
    )

    candidates = (first, second)

    return candidates


def test_the_schema_leaves_the_cancel_field_out_when_no_candidates_were_given() -> None:
    """Every ordinary call is one nobody asked a cancel question of, and it stays as it was."""
    schema = schema_of(build_classify_tool(golden_state(), golden_burst()))

    assert CANCEL_TARGETS_PROPERTY not in schema["properties"]

    assert schema["required"] == list(REQUIRED_PROPERTIES)


def test_the_schema_offers_the_cancel_field_only_when_candidates_were_given() -> None:
    """A field the model cannot answer correctly is a field it should never be shown."""
    schema = schema_of(
        build_classify_tool(two_live_requests_of_alices(), golden_burst(), two_candidates())
    )

    assert CANCEL_TARGETS_PROPERTY in schema["properties"]

    assert schema["required"] == list(PROPERTIES_WITH_CANDIDATES)

    assert sorted(schema["properties"]) == sorted(PROPERTIES_WITH_CANDIDATES)


def test_the_cancel_target_enum_is_the_candidate_ids_alone() -> None:
    """The ids are the only answer that can be acted on, so the enum is exactly them.

    Bob's live request is in the ledger enum and must not be in this one: a member choosing which
    of *their own* questions to cancel cannot reach anybody else's.
    """
    schema = schema_of(
        build_classify_tool(two_live_requests_of_alices(), golden_burst(), two_candidates())
    )

    cancel_items = schema["properties"][CANCEL_TARGETS_PROPERTY]["items"]

    assert cancel_items["enum"] == [ALICE_FIRST_ID, ALICE_SECOND_ID]

    assert schema["properties"][CANCEL_TARGETS_PROPERTY]["minItems"] == 0

    assert BOB_FIRST_ID not in cancel_items["enum"]


def test_a_candidate_offered_twice_is_one_value_in_the_enum() -> None:
    """An enum that repeats a value is a schema the provider refuses, so the list is cut down."""
    first = two_candidates()[0]

    schema = schema_of(
        build_classify_tool(two_live_requests_of_alices(), golden_burst(), (first, first))
    )

    cancel_items = schema["properties"][CANCEL_TARGETS_PROPERTY]["items"]

    assert cancel_items["enum"] == [ALICE_FIRST_ID]


def test_the_candidate_schema_stays_inside_the_subset_the_provider_supports() -> None:
    """The new property is sent on a real call too, so it is held to the same allow-list."""
    schema = schema_of(
        build_classify_tool(two_live_requests_of_alices(), golden_burst(), two_candidates())
    )

    Draft202012Validator.check_schema(schema)

    found: list[str] = []

    collect_schema_keywords(schema, "schema", found)

    assert set(found) <= SUPPORTED_SCHEMA_KEYWORDS


def test_the_tool_spec_matches_its_golden_for_a_cancel_clarification() -> None:
    """The schema a cancel answer is constrained by is pinned byte for byte, like the other two."""
    built = json.loads(
        build_classify_tool(
            two_live_requests_of_alices(), golden_burst(), two_candidates()
        ).model_dump_json()
    )

    recorded = read_golden(TOOL_GOLDEN_CANDIDATES)

    assert built == recorded


def test_the_candidates_are_the_senders_own_live_requests_in_arrival_order() -> None:
    candidates = cancel_candidates_for(two_live_requests_of_alices(), ALICE)

    named: list[str] = []

    for one_candidate in candidates:
        named.append(one_candidate.request_id)

    assert named == [ALICE_FIRST_ID, ALICE_SECOND_ID]


@pytest.mark.parametrize("finished_state", FINISHED_REQUEST_STATES)
def test_a_request_that_has_finished_is_not_a_candidate(finished_state: RequestState) -> None:
    """A finished question cannot be cancelled, so offering it would invite a dead answer."""
    finished = request_of(request_id=ALICE_FIRST_ID, requester=ALICE, state=finished_state, seq=0)

    live = request_of(
        request_id=ALICE_SECOND_ID, requester=ALICE, state=RequestState.RUNNING, seq=1
    )

    state = scripted_state(requests=(finished, live))

    candidates = cancel_candidates_for(state, ALICE)

    assert len(candidates) == 1

    assert candidates[0].request_id == ALICE_SECOND_ID


def test_a_candidate_carries_a_short_question_and_the_entities_it_names() -> None:
    """The text and the entities are what "the NVDA one" and "the drawdown one" are read off."""
    sprawling = request_of(
        request_id=ALICE_FIRST_ID,
        requester=ALICE,
        state=RequestState.RUNNING,
        question="B" * 400,
        seq=0,
    )

    state = scripted_state(requests=(sprawling,))

    candidates = cancel_candidates_for(state, ALICE)

    assert len(candidates[0].short_text) == MAX_CANDIDATE_TEXT_LENGTH

    assert candidates[0].entities == ("AAPL",)


def test_only_a_sender_who_owes_a_cancel_answer_is_offered_candidates() -> None:
    """The one situation the field exists for, and the two that look like it and are not."""
    state = two_live_requests_of_alices()

    burst = burst_of("the AAPL one")

    assert cancel_candidates_when_asked(state, burst) == ()

    asked_about_the_question = with_open_question(state, ALICE, "question")

    assert cancel_candidates_when_asked(asked_about_the_question, burst) == ()

    asked_about_a_cancel = with_open_question(state, ALICE, "cancel")

    offered = cancel_candidates_when_asked(asked_about_a_cancel, burst)

    assert len(offered) == 2


def test_candidates_can_be_built_from_ids_a_caller_already_carries() -> None:
    """The step that asks holds the ids, and the answer is classified long after it asked."""
    state = two_live_requests_of_alices()

    named = cancel_candidates_named(
        state, (make_request_id(ALICE_SECOND_ID), make_request_id(ALICE_FIRST_ID))
    )

    ordered: list[str] = []

    for one_candidate in named:
        ordered.append(one_candidate.request_id)

    assert ordered == [ALICE_SECOND_ID, ALICE_FIRST_ID]

    assert named[0].short_text == A_QUESTION

    assert named[0].entities == ("AAPL",)


@pytest.mark.parametrize("finished_state", FINISHED_REQUEST_STATES)
def test_an_id_whose_request_has_finished_or_gone_is_not_offered_again(
    finished_state: RequestState,
) -> None:
    """The list was built when the question was asked, and a dead option is worse than none."""
    finished = request_of(request_id=ALICE_FIRST_ID, requester=ALICE, state=finished_state, seq=0)

    state = scripted_state(requests=(finished,))

    named = cancel_candidates_named(
        state, (make_request_id(ALICE_FIRST_ID), make_request_id(UNKNOWN_REQUEST_ID))
    )

    assert named == ()


def test_a_cancel_question_open_with_someone_else_offers_this_sender_nothing() -> None:
    """The question is looked up by sender, so bob's open question is not alice's business."""
    state = with_open_question(two_live_requests_of_alices(), BOB, "cancel")

    assert cancel_candidates_when_asked(state, burst_of("the AAPL one")) == ()


def test_asking_for_candidates_without_a_burst_is_a_caller_mistake() -> None:
    with pytest.raises(ValueError, match="at least one message"):
        cancel_candidates_when_asked(two_live_requests_of_alices(), ())


def test_building_a_tool_for_an_empty_burst_is_a_caller_mistake() -> None:
    with pytest.raises(ValueError, match="at least one message"):
        build_classify_tool(golden_state(), ())


def test_live_request_ids_are_in_arrival_order() -> None:
    first = request_of(request_id=BOB_FIRST_ID, requester=BOB, state=RequestState.RUNNING, seq=0)

    second = request_of(
        request_id=ALICE_FIRST_ID, requester=ALICE, state=RequestState.QUEUED, seq=1
    )

    state = scripted_state(requests=(first, second))

    assert live_request_ids(state) == (BOB_FIRST_ID, ALICE_FIRST_ID)


def test_the_request_matches_its_golden() -> None:
    """The prompt and the user content are what the model sees, so both are pinned."""
    built = request_fingerprint(
        build_classify_request(golden_state(), golden_burst(), DEFAULT_CONFIG)
    )

    recorded = read_golden(REQUEST_GOLDEN_TWO_LIVE)

    assert built == recorded


def test_the_request_forces_the_classify_tool_at_temperature_nought() -> None:
    request = build_classify_request(golden_state(), golden_burst(), DEFAULT_CONFIG)

    assert request.purpose == "intake"

    assert request.tool_choice == NamedToolChoice(tool=CLASSIFY_TOOL_NAME)

    assert request.temperature == CLASSIFY_TEMPERATURE

    assert request.temperature == 0.0

    assert request.max_tokens == CLASSIFY_MAX_TOKENS

    assert request.max_tokens == 400

    assert len(request.tools) == 1

    assert request.tools[0].name == CLASSIFY_TOOL_NAME

    assert request.tools[0].strict is True


def test_the_request_carries_the_prompt_file_as_its_system_prompt() -> None:
    request = build_classify_request(golden_state(), golden_burst(), DEFAULT_CONFIG)

    assert request.system == CLASSIFY_SYSTEM_PROMPT

    assert request.system.startswith("# Intake classifier")


def test_the_request_names_the_model_the_config_carries() -> None:
    config = ClassifierConfig(model="claude-haiku-4-5")

    request = build_classify_request(golden_state(), golden_burst(), config)

    assert request.model == "claude-haiku-4-5"

    assert DEFAULT_CONFIG.model == DEFAULT_CLASSIFIER_MODEL


def test_the_config_refuses_a_model_it_could_never_call() -> None:
    with pytest.raises(ValueError, match="model must not be empty"):
        ClassifierConfig(model="")


def test_the_config_cannot_be_changed_after_it_is_built() -> None:
    config = ClassifierConfig()

    with pytest.raises(AttributeError):
        config.model = "other"  # pyright: ignore[reportAttributeAccessIssue]


def test_building_a_request_for_an_empty_burst_is_a_caller_mistake() -> None:
    with pytest.raises(ValueError, match="at least one message"):
        build_classify_request(golden_state(), (), DEFAULT_CONFIG)


def test_the_user_content_carries_the_three_blocks_in_order() -> None:
    content = classify_user_content(golden_state(), golden_burst())

    ledger_at = content.index("LIVE REQUESTS")

    history_at = content.index("RECENT MESSAGES")

    burst_at = content.index("THIS BURST")

    assert ledger_at < history_at < burst_at


def test_the_ledger_block_names_the_id_requester_state_revision_and_spec() -> None:
    content = classify_user_content(golden_state(), golden_burst())

    assert "id | requester | state | revision | spec" in content

    assert f"{ALICE_FIRST_ID} | alice | RUNNING | 1 | {A_QUESTION}" in content

    assert f"{BOB_FIRST_ID} | bob | QUEUED | 1 | {ANOTHER_QUESTION}" in content


def test_the_ledger_block_says_none_when_nothing_is_live() -> None:
    content = classify_user_content(empty(CHAT_ID), golden_burst())

    ledger_block = content.split("\n\n")[0]

    assert ledger_block.endswith("(none)")


def test_the_history_block_says_none_when_the_chat_has_only_this_burst() -> None:
    state = scripted_state(requests=(), messages=golden_burst())

    content = classify_user_content(state, golden_burst())

    history_block = content.split("\n\n")[1]

    assert history_block == "RECENT MESSAGES\n(none)"


def test_the_burst_block_names_every_message_of_the_burst() -> None:
    first = chat_message(text="what about MSFT", message_id=BURST_MESSAGE_ID, seq=9)

    second = chat_message(text="and GOOG", message_id=SECOND_BURST_MESSAGE_ID, seq=10)

    content = classify_user_content(golden_state(), (first, second))

    assert f"[{BURST_MESSAGE_ID}] alice: what about MSFT" in content

    assert f"[{SECOND_BURST_MESSAGE_ID}] alice: and GOOG" in content


def test_only_the_last_twenty_messages_are_shown() -> None:
    """A whole chat does not fit in a classify call, so the window is fixed and the newest wins."""
    messages: list[ChatMessage] = []

    for one_index in range(25):
        messages.append(
            chat_message(text=f"message {one_index}", message_id=f"m-{one_index}", seq=one_index)
        )

    state = scripted_state(requests=(), messages=tuple(messages))

    content = classify_user_content(state, golden_burst())

    history_block = content.split("\n\n")[1]

    history_lines = history_block.split("\n")

    assert len(history_lines) == RECENT_MESSAGE_LIMIT + 1

    assert "message 4" not in content

    assert "message 5" in content

    assert "message 24" in content


def test_the_history_is_oldest_first_whatever_order_the_index_holds() -> None:
    newest = chat_message(text="newest", message_id="m-9", seq=9)

    oldest = chat_message(text="oldest", message_id="m-1", seq=1)

    state = scripted_state(requests=(), messages=(newest, oldest))

    content = classify_user_content(state, golden_burst())

    assert content.index("oldest") < content.index("newest")


def test_the_bursts_own_messages_are_not_repeated_in_the_history() -> None:
    """A message shown twice reads as two messages, which is what the burst block is there for."""
    burst = burst_of(A_BURST_TEXT, sender=ALICE)

    earlier = chat_message(text="earlier", message_id="m-1", seq=0)

    state = scripted_state(requests=(), messages=(earlier, burst[0]))

    content = classify_user_content(state, burst)

    assert content.count(A_BURST_TEXT) == 1

    history_block = content.split("\n\n")[1]

    assert BURST_MESSAGE_ID not in history_block


def test_a_message_over_several_lines_is_collapsed_to_one() -> None:
    """One message per line is the format, so a newline in the text cannot become a second row."""
    wrapped = chat_message(text="first line\n\nsecond   line", message_id="m-1", seq=0)

    state = scripted_state(requests=(), messages=(wrapped,))

    content = classify_user_content(state, golden_burst())

    assert "[m-1] alice: first line second line" in content


def test_a_spec_over_several_lines_is_collapsed_to_one() -> None:
    sprawling = request_of(
        request_id=ALICE_FIRST_ID,
        requester=ALICE,
        state=RequestState.RUNNING,
        question="line one\nline two",
        seq=0,
    )

    state = scripted_state(requests=(sprawling,))

    content = classify_user_content(state, golden_burst())

    assert f"{ALICE_FIRST_ID} | alice | RUNNING | 1 | line one line two" in content


def test_a_very_long_spec_is_cut_rather_than_filling_the_prompt() -> None:
    sprawling = request_of(
        request_id=ALICE_FIRST_ID,
        requester=ALICE,
        state=RequestState.RUNNING,
        question="A" * 500,
        seq=0,
    )

    state = scripted_state(requests=(sprawling,))

    content = classify_user_content(state, golden_burst())

    assert "A" * 160 in content

    assert "A" * 161 not in content


def test_a_very_long_message_is_cut_rather_than_filling_the_prompt() -> None:
    shouting = chat_message(text="B" * 900, message_id="m-1", seq=0)

    state = scripted_state(requests=(), messages=(shouting,))

    content = classify_user_content(state, golden_burst())

    assert "B" * 400 in content

    assert "B" * 401 not in content


def test_the_candidate_block_is_written_after_the_ledger_and_only_when_asked() -> None:
    """The ordinary call must read exactly as it did, so the block is there only when it is owed."""
    state = two_live_requests_of_alices()

    without = classify_user_content(state, golden_burst())

    assert CANCEL_CANDIDATE_HEADER not in without

    with_candidates = classify_user_content(state, golden_burst(), two_candidates())

    ledger_at = with_candidates.index("LIVE REQUESTS")

    candidates_at = with_candidates.index(CANCEL_CANDIDATE_HEADER)

    history_at = with_candidates.index("RECENT MESSAGES")

    burst_at = with_candidates.index("THIS BURST")

    assert ledger_at < candidates_at < history_at < burst_at

    assert CANCEL_CANDIDATE_COLUMNS in with_candidates


def test_the_candidate_block_names_each_id_its_question_and_its_entities() -> None:
    content = classify_user_content(two_live_requests_of_alices(), golden_burst(), two_candidates())

    assert f"{ALICE_FIRST_ID} | {A_QUESTION} | AAPL" in content

    assert f"{ALICE_SECOND_ID} | {ANOTHER_QUESTION} | NVDA, AMD" in content


def test_a_candidate_naming_no_entities_says_none() -> None:
    """An empty cell reads as a missing one, and the model has to be told there is nothing."""
    bare = CancelCandidate(
        request_id=make_request_id(ALICE_FIRST_ID), short_text=A_QUESTION, entities=()
    )

    content = classify_user_content(two_live_requests_of_alices(), golden_burst(), (bare,))

    assert f"{ALICE_FIRST_ID} | {A_QUESTION} | (none)" in content


def test_a_sprawling_candidate_question_is_cut_to_one_line() -> None:
    """A candidate built by hand must not be able to put a paragraph in the prompt."""
    sprawling = CancelCandidate(
        request_id=make_request_id(ALICE_FIRST_ID), short_text="C" * 400, entities=("AAPL",)
    )

    content = classify_user_content(two_live_requests_of_alices(), golden_burst(), (sprawling,))

    assert "C" * MAX_CANDIDATE_TEXT_LENGTH in content

    assert "C" * (MAX_CANDIDATE_TEXT_LENGTH + 1) not in content


def test_the_prompt_file_carries_six_worked_examples() -> None:
    """The five the spec asks for, plus the one that picks which question to cancel.

    The five are a new question, an amend, a cancel, chatter and a follow-up. The sixth is the
    answer to "which of your questions do you want me to cancel?", which is the one reply that
    carries ``cancel_targets``.
    """
    assert CLASSIFY_PROMPT_FILE == "classify.md"

    assert CLASSIFY_SYSTEM_PROMPT.count("\n### ") == 6

    for one_kind in EXAMPLE_KINDS:
        assert f'"kind": "{one_kind}"' in CLASSIFY_SYSTEM_PROMPT

    assert CLASSIFY_SYSTEM_PROMPT.count('"depends_on": ["r-12"]') == 1


def test_the_prompt_file_describes_every_kind_the_schema_allows() -> None:
    """``answer`` has no worked example, because the rules settle it before the model is asked."""
    for one_kind in KIND_VALUES:
        assert f"`{one_kind}`" in CLASSIFY_SYSTEM_PROMPT


def test_the_prompt_file_names_every_field_the_schema_requires() -> None:
    for one_property in REQUIRED_PROPERTIES:
        assert f"`{one_property}`" in CLASSIFY_SYSTEM_PROMPT

        assert f'"{one_property}"' in CLASSIFY_SYSTEM_PROMPT


def test_the_prompt_file_names_every_block_of_the_user_turn() -> None:
    assert "LIVE REQUESTS" in CLASSIFY_SYSTEM_PROMPT

    assert CANCEL_CANDIDATE_HEADER in CLASSIFY_SYSTEM_PROMPT

    assert "RECENT MESSAGES" in CLASSIFY_SYSTEM_PROMPT

    assert "THIS BURST" in CLASSIFY_SYSTEM_PROMPT


def test_the_prompt_file_teaches_the_cancel_target_field_and_how_to_fill_it() -> None:
    """The field is only as good as the phrasings the prompt tells the model to read."""
    assert f"`{CANCEL_TARGETS_PROPERTY}`" in CLASSIFY_SYSTEM_PROMPT

    assert f'"{CANCEL_TARGETS_PROPERTY}"' in CLASSIFY_SYSTEM_PROMPT

    assert CANCEL_CANDIDATE_COLUMNS in CLASSIFY_SYSTEM_PROMPT


def test_parsing_reads_the_seven_values_a_tool_call_carries() -> None:
    sent = a_raw_amend(target=ALICE_FIRST_ID)

    parsed = parse_classify_response(tool_call_response(tool_arguments(sent)))

    assert parsed == sent


def test_parsing_reads_arrays_that_carry_entries() -> None:
    """An empty array and an array with entries are different paths through the same reader."""
    sent = raw_decision(
        kind="new",
        target_request_id=NO_TARGET,
        standalone_question=ANOTHER_QUESTION,
        tickers=("NVDA", "AMD"),
        depends_on=(ALICE_FIRST_ID,),
        cost_class="medium",
        confidence="high",
    )

    parsed = parse_classify_response(tool_call_response(tool_arguments(sent)))

    assert parsed.tickers == ("NVDA", "AMD")

    assert parsed.depends_on == (ALICE_FIRST_ID,)


def test_parsing_reads_a_tool_call_that_follows_a_text_block() -> None:
    sent = a_raw_new()

    parsed = parse_classify_response(tool_call_response(tool_arguments(sent), with_text=True))

    assert parsed == sent


def test_parsing_refuses_a_response_with_no_tool_call() -> None:
    text_only = make_model_response(
        stop_reason="end_turn",
        content=(make_text_block(text="I think this is chatter"),),
        input_tokens=10,
        output_tokens=5,
    )

    with pytest.raises(ClassifierOutputError, match="no classify_message tool_use block"):
        parse_classify_response(text_only)


def test_parsing_refuses_a_tool_call_for_some_other_tool() -> None:
    arguments = tool_arguments(a_raw_new())

    other_tool = tool_call_response(arguments, name="get_quote")

    with pytest.raises(ClassifierOutputError, match="no classify_message tool_use block"):
        parse_classify_response(other_tool)


def test_parsing_refuses_arguments_that_are_not_an_object() -> None:
    with pytest.raises(ClassifierOutputError, match="must be an object"):
        parse_classify_response(tool_call_response(["kind"]))


def test_parsing_refuses_a_tool_call_missing_a_value() -> None:
    arguments = tool_arguments(a_raw_new())

    del arguments["confidence"]

    with pytest.raises(ClassifierOutputError, match="exactly"):
        parse_classify_response(tool_call_response(arguments))


def test_parsing_refuses_a_tool_call_carrying_a_value_the_schema_forbids() -> None:
    arguments = tool_arguments(a_raw_new())

    arguments["reasoning"] = "because"

    with pytest.raises(ClassifierOutputError, match="exactly"):
        parse_classify_response(tool_call_response(arguments))


def test_parsing_refuses_a_text_value_that_is_not_text() -> None:
    arguments = tool_arguments(a_raw_new())

    arguments["kind"] = 3

    with pytest.raises(ClassifierOutputError, match="kind must be a string"):
        parse_classify_response(tool_call_response(arguments))


def test_parsing_refuses_an_array_value_that_is_not_an_array() -> None:
    arguments = tool_arguments(a_raw_new())

    arguments["tickers"] = "NVDA"

    with pytest.raises(ClassifierOutputError, match="tickers must be an array"):
        parse_classify_response(tool_call_response(arguments))


def test_parsing_refuses_an_array_entry_that_is_not_text() -> None:
    arguments = tool_arguments(a_raw_new())

    arguments["depends_on"] = [1]

    with pytest.raises(ClassifierOutputError, match="every entry of depends_on"):
        parse_classify_response(tool_call_response(arguments))


def test_parsing_reads_the_cancel_targets_the_schema_offered() -> None:
    sent = raw_decision(
        kind="cancel",
        target_request_id=ALICE_FIRST_ID,
        standalone_question="",
        tickers=(),
        depends_on=(),
        cost_class="quick",
        confidence="high",
        cancel_targets=(ALICE_FIRST_ID, ALICE_SECOND_ID),
    )

    parsed = parse_classify_response(tool_call_response(tool_arguments(sent)))

    assert parsed == sent

    assert parsed.cancel_targets == (ALICE_FIRST_ID, ALICE_SECOND_ID)


def test_parsing_reads_an_empty_cancel_target_array() -> None:
    """The field is required once offered, so an answer that cancels nothing still carries it."""
    sent = a_raw_new()

    arguments = tool_arguments(sent, offer_cancel_targets=True)

    assert arguments[CANCEL_TARGETS_PROPERTY] == []

    parsed = parse_classify_response(tool_call_response(arguments))

    assert parsed.cancel_targets == ()


def test_parsing_leaves_the_cancel_targets_empty_when_the_field_was_never_offered() -> None:
    """Seven keys is the shape of every call nobody asked a cancel question of."""
    arguments = tool_arguments(a_raw_new())

    assert CANCEL_TARGETS_PROPERTY not in arguments

    parsed = parse_classify_response(tool_call_response(arguments))

    assert parsed.cancel_targets == ()


def test_parsing_refuses_cancel_targets_that_are_not_an_array() -> None:
    arguments = tool_arguments(a_raw_new(), offer_cancel_targets=True)

    arguments[CANCEL_TARGETS_PROPERTY] = ALICE_FIRST_ID

    with pytest.raises(ClassifierOutputError, match="cancel_targets must be an array"):
        parse_classify_response(tool_call_response(arguments))


def test_parsing_refuses_a_cancel_target_that_is_not_text() -> None:
    arguments = tool_arguments(a_raw_new(), offer_cancel_targets=True)

    arguments[CANCEL_TARGETS_PROPERTY] = [7]

    with pytest.raises(ClassifierOutputError, match="every entry of cancel_targets"):
        parse_classify_response(tool_call_response(arguments))


def test_parsing_refuses_an_eighth_value_that_is_not_the_cancel_targets() -> None:
    """Eight keys is only legal when the eighth is the one the schema can offer."""
    arguments = tool_arguments(a_raw_new())

    arguments["reasoning"] = "because"

    with pytest.raises(ClassifierOutputError, match="exactly"):
        parse_classify_response(tool_call_response(arguments))


def decided(
    raw: RawDecision,
    state: ChatState,
    burst: tuple[ChatMessage, ...],
    hint: RequestId | None,
) -> IntakeDecision:
    """Return the decision ``validate`` reached, failing the test if it asked a question instead.

    Most of these cases are about what one classification came out as, and ``validate`` returns a
    union, so narrowing once here keeps each of them reading as it did before the second arm
    existed. The tests that are about the question call ``validate`` directly, and the ones about
    a cancel the model chose call ``validated``, which carries the whole list.
    """
    outcome = validate(raw, state, burst, hint)

    assert isinstance(outcome, IntakeDecision), f"validate asked a question instead: {outcome}"

    return outcome


def alice_and_bob_state() -> ChatState:
    """Return a chat in which alice and bob each hold one live request."""
    built_state = scripted_state(requests=two_live_requests())

    return built_state


def test_an_amend_on_the_senders_own_live_request_stands() -> None:
    decision = decided(
        a_raw_amend(target=ALICE_FIRST_ID), alice_and_bob_state(), burst_of(A_BURST_TEXT), None
    )

    assert decision.kind == "amend"

    assert decision.target_request_id == ALICE_FIRST_ID

    assert decision.depends_on == frozenset()


def test_a_cancel_on_the_senders_own_live_request_stands() -> None:
    decision = decided(
        a_raw_cancel(target=ALICE_FIRST_ID), alice_and_bob_state(), burst_of(A_BURST_TEXT), None
    )

    assert decision.kind == "cancel"

    assert decision.target_request_id == ALICE_FIRST_ID


def test_a_low_confidence_amend_becomes_a_new_request() -> None:
    """The model said it was guessing, so live work is left alone and a new request is made."""
    raw = a_raw_amend(target=ALICE_FIRST_ID, confidence="low")

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.kind == "new"

    assert decision.target_request_id is None

    assert decision.confidence == "low"

    assert decision.standalone_question == ANOTHER_QUESTION


def test_a_low_confidence_cancel_becomes_a_new_request() -> None:
    raw = a_raw_cancel(target=ALICE_FIRST_ID, confidence="low")

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.kind == "new"

    assert decision.target_request_id is None

    assert decision.standalone_question == A_BURST_TEXT


def test_an_amend_on_someone_elses_request_becomes_a_new_request_depending_on_it() -> None:
    """Alice asking to change bob's question is alice asking the changed question herself."""
    raw = a_raw_amend(target=BOB_FIRST_ID)

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.kind == "new"

    assert decision.target_request_id is None

    assert decision.depends_on == frozenset([BOB_FIRST_ID])


def test_a_cancel_on_someone_elses_request_becomes_a_new_request_depending_on_it() -> None:
    raw = a_raw_cancel(target=BOB_FIRST_ID)

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.kind == "new"

    assert decision.target_request_id is None

    assert decision.depends_on == frozenset([BOB_FIRST_ID])


def test_a_low_confidence_amend_on_someone_elses_request_creates_no_dependency() -> None:
    """Low confidence is tested first on purpose: a guess must not couple two users' work."""
    raw = a_raw_amend(target=BOB_FIRST_ID, confidence="low")

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.kind == "new"

    assert decision.target_request_id is None

    assert decision.depends_on == frozenset()


def two_live_requests_of_alices() -> ChatState:
    """Return a chat in which alice holds two live requests and bob holds one.

    This is the state the ambiguity arm needs and ``alice_and_bob_state`` is not: with one
    request of her own there is nothing for alice to be ambiguous between, which is why the
    demotion tests above still demote.
    """
    alices_first = request_of(
        request_id=ALICE_FIRST_ID, requester=ALICE, state=RequestState.RUNNING, seq=0
    )

    alices_second = request_of(
        request_id=ALICE_SECOND_ID, requester=ALICE, state=RequestState.QUEUED, seq=1
    )

    bobs = request_of(request_id=BOB_FIRST_ID, requester=BOB, state=RequestState.RUNNING, seq=2)

    built_state = scripted_state(requests=(alices_first, alices_second, bobs))

    return built_state


def test_a_low_confidence_amend_with_two_plausible_targets_asks_which() -> None:
    """One guess out of two is a coin toss, and the chat is asked rather than tossed for."""
    raw = a_raw_amend(target=ALICE_FIRST_ID, confidence="low")

    outcome = validate(raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), None)

    assert outcome == Clarify(question_text=AMBIGUOUS_TARGET_QUESTION, about="question")


def test_a_low_confidence_cancel_with_two_plausible_targets_asks_which() -> None:
    raw = a_raw_cancel(target=ALICE_FIRST_ID, confidence="low")

    outcome = validate(raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), None)

    assert outcome == Clarify(question_text=AMBIGUOUS_TARGET_QUESTION, about="question")


def test_a_low_confidence_amend_with_no_live_request_of_the_senders_is_demoted() -> None:
    """Nothing of hers is live, so there is nothing to be ambiguous between and nothing to ask."""
    bobs = request_of(request_id=BOB_FIRST_ID, requester=BOB, state=RequestState.RUNNING, seq=0)

    state = scripted_state(requests=(bobs,))

    raw = a_raw_amend(target=BOB_FIRST_ID, confidence="low")

    outcome = validate(raw, state, burst_of(A_BURST_TEXT), None)

    assert isinstance(outcome, IntakeDecision)

    assert outcome.kind == "new"


def test_two_live_requests_are_only_ambiguous_when_the_sender_owns_both() -> None:
    """Bob's work is never a candidate for alice's amendment, so it cannot make one ambiguous."""
    raw = a_raw_amend(target=ALICE_FIRST_ID, confidence="low")

    outcome = validate(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert isinstance(outcome, IntakeDecision), "bob's request made alice's amendment ambiguous"

    assert outcome.kind == "new"


def test_a_finished_request_of_the_senders_is_not_a_plausible_target() -> None:
    """Two requests but one already posted leaves one thing she could have meant."""
    posted = request_of(
        request_id=ALICE_FIRST_ID, requester=ALICE, state=RequestState.POSTED, seq=0
    )

    live = request_of(
        request_id=ALICE_SECOND_ID, requester=ALICE, state=RequestState.RUNNING, seq=1
    )

    state = scripted_state(requests=(posted, live))

    raw = a_raw_amend(target=ALICE_SECOND_ID, confidence="low")

    outcome = validate(raw, state, burst_of(A_BURST_TEXT), None)

    assert isinstance(outcome, IntakeDecision)

    assert outcome.kind == "new"


def test_a_high_confidence_amend_with_two_plausible_targets_is_never_queried() -> None:
    """The model said which one it meant and did not say it was guessing, so it is believed."""
    raw = a_raw_amend(target=ALICE_SECOND_ID, confidence="high")

    outcome = validate(raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), None)

    assert isinstance(outcome, IntakeDecision)

    assert outcome.kind == "amend"

    assert outcome.target_request_id == ALICE_SECOND_ID


BARE_REFERENCE_BURSTS = ["that one", "It.", "this", "  the other one  ", "and that one?"]


@pytest.mark.parametrize("text", BARE_REFERENCE_BURSTS)
def test_a_burst_that_only_points_with_two_live_requests_asks_which(text: str) -> None:
    """Two of her own and nothing in the words to choose between them, so she is asked which."""
    state = two_live_requests_of_alices()

    outcome = validate(a_raw_new(question=text), state, burst_of(text), None)

    assert outcome == Clarify(question_text=AMBIGUOUS_TARGET_QUESTION, about="question")


@pytest.mark.parametrize("text", BARE_REFERENCE_BURSTS)
def test_a_burst_that_only_points_with_one_live_request_amends_it(text: str) -> None:
    """One live request of hers is the only thing she can be pointing at, so it is amended."""
    outcome = validate(a_raw_new(question=text), alice_and_bob_state(), burst_of(text), None)

    assert isinstance(outcome, IntakeDecision), f"{text!r} was queried rather than resolved"

    assert outcome.kind == "amend"

    assert outcome.target_request_id == ALICE_FIRST_ID

    assert outcome.standalone_question == text


@pytest.mark.parametrize("text", BARE_REFERENCE_BURSTS)
def test_a_burst_that_only_points_at_nothing_live_is_chatter(text: str) -> None:
    """Nothing of hers is live, so there is nothing to point at and nothing worth asking."""
    bobs = request_of(request_id=BOB_FIRST_ID, requester=BOB, state=RequestState.RUNNING, seq=0)

    state = scripted_state(requests=(bobs,))

    outcome = validate(a_raw_new(question=text), state, burst_of(text), None)

    assert isinstance(outcome, IntakeDecision), f"{text!r} was queried rather than ignored"

    assert outcome.kind == "chatter"

    assert outcome.target_request_id is None


NOT_ONLY_A_REFERENCE = [
    "what's the price of it and NVDA?",
    "is this a good buy?",
    "that one over there",
]


@pytest.mark.parametrize("text", NOT_ONLY_A_REFERENCE)
def test_a_question_that_merely_contains_a_pronoun_is_answered(text: str) -> None:
    """The whole normalised text has to be the reference, or every such question is hijacked."""
    outcome = validate(a_raw_new(question=text), alice_and_bob_state(), burst_of(text), None)

    assert isinstance(outcome, IntakeDecision), f"{text!r} was read as a bare reference"

    assert outcome.kind == "new"

    assert outcome.standalone_question == text


def test_a_bare_reference_whose_reply_resolved_a_target_is_not_queried() -> None:
    """A reply names what the words do not, so two live requests are no longer ambiguous."""
    hint = make_request_id(ALICE_FIRST_ID)

    outcome = validate(
        a_raw_new(question="that one"), two_live_requests_of_alices(), burst_of("that one"), hint
    )

    assert isinstance(outcome, IntakeDecision), "a reply-settled reference was queried"

    assert outcome.target_request_id == ALICE_FIRST_ID


def test_a_bare_reference_amending_the_senders_own_request_is_not_queried() -> None:
    """A confident amend that named a live target of hers has resolved what the words did not."""
    raw = raw_decision(
        kind="amend",
        target_request_id=ALICE_SECOND_ID,
        standalone_question="that one",
        tickers=(),
        depends_on=(),
        cost_class="quick",
        confidence="high",
    )

    outcome = validate(raw, two_live_requests_of_alices(), burst_of("that one"), None)

    assert isinstance(outcome, IntakeDecision), "a named target was overridden by the state"

    assert outcome.kind == "amend"

    assert outcome.target_request_id == ALICE_SECOND_ID


def test_a_burst_whose_messages_are_only_a_reference_together_is_not_one() -> None:
    """The check reads the whole burst, so two messages that are each a reference are not one."""
    first = chat_message(text="that one", message_id=BURST_MESSAGE_ID)

    second = chat_message(text="it", message_id=SECOND_BURST_MESSAGE_ID)

    outcome = validate(a_raw_new(question=A_QUESTION), alice_and_bob_state(), (first, second), None)

    assert isinstance(outcome, IntakeDecision)

    assert outcome.kind == "new"


def test_an_unreadable_classification_of_a_bare_reference_falls_back_rather_than_asking() -> None:
    """The fallback is reached by an exception, which is past both arms that would have asked."""
    raw = raw_decision(
        kind="telepathy",
        target_request_id=NO_TARGET,
        standalone_question="that one",
        tickers=(),
        depends_on=(),
        cost_class="quick",
        confidence="low",
    )

    outcome = validate(raw, alice_and_bob_state(), burst_of("that one"), None)

    assert isinstance(outcome, IntakeDecision)

    assert fallback_shape(outcome, "that one")


def a_reference_read_as(kind: str, confidence: str, target: str) -> RawDecision:
    """Return one reading of a pointing burst, which is the thing the state is meant to outrank."""
    built = raw_decision(
        kind=kind,
        target_request_id=target,
        standalone_question="",
        tickers=(),
        depends_on=(),
        cost_class="quick",
        confidence=confidence,
    )

    return built


EVERY_READING_OF_A_REFERENCE = [
    ("chatter", "high", NO_TARGET),
    ("new", "high", NO_TARGET),
    ("answer", "high", NO_TARGET),
    ("amend", "low", NO_TARGET),
    ("cancel", "low", NO_TARGET),
    ("amend", "high", NO_TARGET),
]


@pytest.mark.parametrize(("kind", "confidence", "target"), EVERY_READING_OF_A_REFERENCE)
def test_a_pointing_burst_is_settled_the_same_way_whatever_the_model_read_it_as(
    kind: str, confidence: str, target: str
) -> None:
    """The flip-flop this replaced was one model answering chatter on one run and amend on the next.

    Every reading of "that one" that leaves the target unresolved comes out as the same question,
    because the sender's two live requests are what decide it and the reading is not.
    """
    raw = a_reference_read_as(kind, confidence, target)

    outcome = validate(raw, two_live_requests_of_alices(), burst_of("that one"), None)

    assert outcome == Clarify(question_text=AMBIGUOUS_TARGET_QUESTION, about="question")


def test_a_chatter_reading_of_a_pointing_burst_amends_her_one_live_request() -> None:
    """A model that called it chatter judged nothing: one live request of hers still resolves it."""
    raw = a_reference_read_as("chatter", "high", NO_TARGET)

    outcome = validate(raw, alice_and_bob_state(), burst_of("that one"), None)

    assert isinstance(outcome, IntakeDecision), "a pointing burst was queried with one live"

    assert outcome.kind == "amend"

    assert outcome.target_request_id == ALICE_FIRST_ID

    assert outcome.standalone_question == "that one"


def test_an_answer_reading_of_a_pointing_burst_is_settled_by_the_state_too() -> None:
    """A real answer never reaches here: rule 3 settles one while a question is open."""
    raw = a_reference_read_as("answer", "high", NO_TARGET)

    outcome = validate(raw, alice_and_bob_state(), burst_of("it"), None)

    assert isinstance(outcome, IntakeDecision)

    assert outcome.kind == "amend"

    assert outcome.target_request_id == ALICE_FIRST_ID


def test_a_clarification_with_no_question_cannot_be_built() -> None:
    """A question nobody could answer is a value, not a behaviour, so it is refused here."""
    with pytest.raises(ValueError, match="question_text must not be empty"):
        Clarify(question_text="", about="question")


def test_the_clarifying_question_fits_in_the_event_that_records_it() -> None:
    """A question past the event's cap is never asked: the actor drops the whole input instead."""
    question_length = len(AMBIGUOUS_TARGET_QUESTION)

    assert question_length <= MAX_CLARIFICATION_QUESTION_LENGTH


def test_a_clarification_longer_than_the_event_allows_cannot_be_built() -> None:
    """The refusal belongs here, where intake can still fall back, not in the actor's step."""
    over_the_cap = "A" * (MAX_CLARIFICATION_QUESTION_LENGTH + 1)

    with pytest.raises(ValueError, match="question_text must be at most"):
        Clarify(question_text=over_the_cap, about="question")


def test_a_clarification_exactly_at_the_cap_is_accepted() -> None:
    """The bound is inclusive, which is the only thing that tells it from a stricter one."""
    at_the_cap = "A" * MAX_CLARIFICATION_QUESTION_LENGTH

    built = Clarify(question_text=at_the_cap, about="question")

    assert len(built.question_text) == MAX_CLARIFICATION_QUESTION_LENGTH


def test_the_clarifying_question_asks_about_the_senders_own_questions() -> None:
    """One question covers both arms now, so it has to read as "which of yours" either way."""
    assert AMBIGUOUS_TARGET_QUESTION == "Which of your questions do you mean?"


def test_an_amend_naming_a_request_that_is_no_longer_live_becomes_a_new_request() -> None:
    posted = request_of(
        request_id=ALICE_FIRST_ID, requester=ALICE, state=RequestState.POSTED, seq=0
    )

    state = scripted_state(requests=(posted,))

    decision = decided(a_raw_amend(target=ALICE_FIRST_ID), state, burst_of(A_BURST_TEXT), None)

    assert decision.kind == "new"

    assert decision.target_request_id is None


def test_an_amend_naming_an_id_this_chat_never_had_becomes_a_new_request() -> None:
    raw = a_raw_amend(target=UNKNOWN_REQUEST_ID)

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.kind == "new"

    assert decision.target_request_id is None


def test_a_target_of_none_with_a_hint_uses_the_hint() -> None:
    """A reply already named the request, so a model that did not repeat the id loses nothing."""
    raw = a_raw_amend(target=NO_TARGET)

    hint = make_request_id(ALICE_FIRST_ID)

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), hint)

    assert decision.kind == "amend"

    assert decision.target_request_id == ALICE_FIRST_ID


def test_a_low_confidence_amend_whose_reply_settled_a_target_amends_it() -> None:
    """A reply is the one unambiguous signal intake has, so the model's own doubt cannot undo it."""
    raw = a_raw_amend(target=NO_TARGET, confidence="low")

    hint = make_request_id(ALICE_SECOND_ID)

    outcome = validate(raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), hint)

    assert isinstance(outcome, IntakeDecision), "a reply-settled amend was queried"

    assert outcome.kind == "amend"

    assert outcome.target_request_id == ALICE_SECOND_ID


def test_a_low_confidence_cancel_whose_reply_settled_a_target_cancels_it() -> None:
    """The same for a cancel: she pointed at the request, so the words need not carry it."""
    raw = a_raw_cancel(target=NO_TARGET, confidence="low")

    hint = make_request_id(ALICE_SECOND_ID)

    outcome = validate(raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), hint)

    assert isinstance(outcome, IntakeDecision), "a reply-settled cancel was queried"

    assert outcome.kind == "cancel"

    assert outcome.target_request_id == ALICE_SECOND_ID


def test_a_reply_settles_a_pointing_burst_rather_than_the_state() -> None:
    """Ruling one over ruling two: "that one" plus a reply is not ambiguous at all."""
    raw = a_raw_amend(target=NO_TARGET, confidence="low")

    hint = make_request_id(ALICE_SECOND_ID)

    outcome = validate(raw, two_live_requests_of_alices(), burst_of("that one"), hint)

    assert isinstance(outcome, IntakeDecision), "a reply-settled pointing burst was queried"

    assert outcome.kind == "amend"

    assert outcome.target_request_id == ALICE_SECOND_ID


def test_a_reply_outranks_a_model_target_the_sender_does_not_own() -> None:
    """The reply names a request of hers, so bob's is neither amended nor made a dependency."""
    raw = a_raw_amend(target=BOB_FIRST_ID, confidence="high")

    hint = make_request_id(ALICE_FIRST_ID)

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), hint)

    assert decision.kind == "amend"

    assert decision.target_request_id == ALICE_FIRST_ID

    assert decision.depends_on == frozenset()


def test_a_reply_to_someone_elses_request_settles_nothing() -> None:
    """Bob's work is not something alice can amend, so her reply to it is no signal at all."""
    raw = a_raw_amend(target=NO_TARGET, confidence="low")

    hint = make_request_id(BOB_FIRST_ID)

    outcome = validate(raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), hint)

    assert outcome == Clarify(question_text=AMBIGUOUS_TARGET_QUESTION, about="question")


def test_a_reply_to_a_request_that_has_finished_settles_nothing() -> None:
    """A finished request cannot be amended, so the reply falls back to the demotion."""
    posted = request_of(
        request_id=ALICE_FIRST_ID, requester=ALICE, state=RequestState.POSTED, seq=0
    )

    live = request_of(
        request_id=ALICE_SECOND_ID, requester=ALICE, state=RequestState.RUNNING, seq=1
    )

    state = scripted_state(requests=(posted, live))

    raw = a_raw_amend(target=NO_TARGET, confidence="low")

    hint = make_request_id(ALICE_FIRST_ID)

    decision = decided(raw, state, burst_of(A_BURST_TEXT), hint)

    assert decision.kind == "new"

    assert decision.target_request_id is None


def test_a_target_of_none_with_no_hint_targets_nothing() -> None:
    raw = a_raw_new()

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.target_request_id is None


def test_a_hint_whose_request_has_since_finished_is_dropped() -> None:
    posted = request_of(
        request_id=ALICE_FIRST_ID, requester=ALICE, state=RequestState.POSTED, seq=0
    )

    state = scripted_state(requests=(posted,))

    hint = make_request_id(ALICE_FIRST_ID)

    decision = decided(a_raw_amend(target=NO_TARGET), state, burst_of(A_BURST_TEXT), hint)

    assert decision.kind == "new"

    assert decision.target_request_id is None


def test_a_reply_wins_over_a_named_target() -> None:
    """A reply is a fact the platform recorded; a named id is the model's copy of it.

    The two disagreeing means one of them misread the burst, and the member pointing at a message
    is the half that cannot have. On a ``new`` or an ``answer`` the hint still only fills the
    string ``none``, because there the field is inert either way.
    """
    alices_second = request_of(
        request_id=ALICE_SECOND_ID, requester=ALICE, state=RequestState.QUEUED, seq=2
    )

    state = scripted_state(requests=(*two_live_requests(), alices_second))

    hint = make_request_id(ALICE_SECOND_ID)

    decision = decided(a_raw_amend(target=ALICE_FIRST_ID), state, burst_of(A_BURST_TEXT), hint)

    assert decision.target_request_id == ALICE_SECOND_ID


def test_an_unknown_dependency_is_dropped() -> None:
    raw = a_raw_new(depends_on=(ALICE_FIRST_ID, UNKNOWN_REQUEST_ID))

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.depends_on == frozenset([ALICE_FIRST_ID])


@pytest.mark.parametrize("finished_state", FINISHED_REQUEST_STATES)
def test_a_dependency_that_has_already_finished_is_dropped(finished_state: RequestState) -> None:
    """A request cannot be created waiting on work that has already stopped."""
    finished = request_of(request_id=ALICE_FIRST_ID, requester=ALICE, state=finished_state, seq=0)

    live = request_of(request_id=BOB_FIRST_ID, requester=BOB, state=RequestState.RUNNING, seq=1)

    state = scripted_state(requests=(finished, live))

    raw = a_raw_new(depends_on=(ALICE_FIRST_ID, BOB_FIRST_ID))

    decision = decided(raw, state, burst_of(A_BURST_TEXT), None)

    assert decision.depends_on == frozenset([BOB_FIRST_ID])


def test_tickers_are_uppercased_and_named_once_each() -> None:
    raw = a_raw_new(tickers=("nvda", "NVDA", "amd", "Nvda"))

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.tickers == ("NVDA", "AMD")


def test_tickers_keep_the_order_they_arrived_in() -> None:
    raw = a_raw_new(tickers=("msft", "aapl"))

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.tickers == ("MSFT", "AAPL")


@pytest.mark.parametrize("kind", ["new", "amend"])
def test_a_kind_that_needs_a_question_and_has_none_takes_the_bursts_text(kind: str) -> None:
    raw = raw_decision(
        kind=kind,
        target_request_id=ALICE_FIRST_ID,
        standalone_question="",
        tickers=(),
        depends_on=(),
        cost_class="quick",
        confidence="high",
    )

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.kind == kind

    assert decision.standalone_question == A_BURST_TEXT


def test_the_bursts_text_is_every_message_of_the_burst() -> None:
    first = chat_message(text="what about MSFT", message_id=BURST_MESSAGE_ID, seq=9)

    second = chat_message(text="and GOOG", message_id=SECOND_BURST_MESSAGE_ID, seq=10)

    raw = a_raw_new(question="")

    decision = decided(raw, alice_and_bob_state(), (first, second), None)

    assert decision.standalone_question == "what about MSFT\nand GOOG"


def test_a_cancel_with_no_question_keeps_an_empty_one() -> None:
    """Only the two kinds that become a request need a question, so nothing is invented here."""
    decision = decided(
        a_raw_cancel(target=ALICE_FIRST_ID), alice_and_bob_state(), burst_of(A_BURST_TEXT), None
    )

    assert decision.standalone_question == ""


def test_an_amend_that_demotes_to_new_still_takes_the_bursts_text() -> None:
    """Demotion happens before the question is chosen, so the new request is never left empty."""
    raw = raw_decision(
        kind="amend",
        target_request_id=UNKNOWN_REQUEST_ID,
        standalone_question="",
        tickers=(),
        depends_on=(),
        cost_class="quick",
        confidence="high",
    )

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert decision.kind == "new"

    assert decision.standalone_question == A_BURST_TEXT


def fallback_shape(decision: IntakeDecision, burst_text: str) -> bool:
    """Report whether a decision is the one every illegal classification becomes."""
    decision_is_the_fallback = (
        decision.kind == "new"
        and decision.target_request_id is None
        and decision.standalone_question == burst_text
        and decision.tickers == ()
        and decision.depends_on == frozenset()
        and decision.cost_class == "quick"
        and decision.confidence == "low"
    )

    return decision_is_the_fallback


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kind", "banana"),
        ("kind", ""),
        ("cost_class", "cheap"),
        ("confidence", "medium"),
    ],
)
def test_a_value_this_build_does_not_know_falls_back_to_a_new_request(
    field: str, value: str
) -> None:
    """A model that answered outside its own enum must not be able to stop intake."""
    sent = {
        "kind": "new",
        "target_request_id": NO_TARGET,
        "standalone_question": ANOTHER_QUESTION,
        "tickers": (),
        "depends_on": (),
        "cost_class": "quick",
        "confidence": "high",
    }

    sent[field] = value

    raw = raw_decision(**sent)  # pyright: ignore[reportArgumentType]

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert fallback_shape(decision, A_BURST_TEXT)


def test_a_ticker_the_domain_refuses_falls_back_to_a_new_request() -> None:
    """Uppercasing cannot rescue a symbol outside the alphabet, so the decision is replaced."""
    raw = a_raw_new(tickers=("nvda!",))

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert fallback_shape(decision, A_BURST_TEXT)


def test_more_tickers_than_a_request_may_carry_falls_back_to_a_new_request() -> None:
    too_many: list[str] = []

    for one_index in range(MAX_TICKERS + 1):
        too_many.append(f"TK{one_index}")

    raw = a_raw_new(tickers=tuple(too_many))

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert fallback_shape(decision, A_BURST_TEXT)


def test_a_question_longer_than_a_decision_may_carry_falls_back_to_a_new_request() -> None:
    raw = a_raw_new(question="A" * (MAX_STANDALONE_QUESTION_LENGTH + 1))

    decision = decided(raw, alice_and_bob_state(), burst_of(A_BURST_TEXT), None)

    assert fallback_shape(decision, A_BURST_TEXT)


def test_the_fallback_question_is_cut_to_what_a_decision_may_carry() -> None:
    """The fallback itself has to be legal, or nothing would come back at all."""
    shouting = chat_message(text="A" * 4000, message_id=BURST_MESSAGE_ID, seq=0)

    raw = a_raw_new(tickers=("nvda!",))

    decision = decided(raw, alice_and_bob_state(), (shouting,), None)

    assert decision.kind == "new"

    assert len(decision.standalone_question) == MAX_STANDALONE_QUESTION_LENGTH


def test_validating_an_empty_burst_is_a_caller_mistake() -> None:
    with pytest.raises(ValueError, match="at least one message"):
        validate(a_raw_new(), alice_and_bob_state(), (), None)


def test_validation_does_not_touch_the_state_it_was_given() -> None:
    state = alice_and_bob_state()

    before = state.model_dump_json()

    validate(a_raw_amend(target=BOB_FIRST_ID), state, burst_of(A_BURST_TEXT), None)

    assert state.model_dump_json() == before


A_POINTING_BURST = "that one"

EVERY_READING_OF_A_CHOSEN_CANCEL = ["cancel", "answer", "new", "chatter", "amend"]


def a_raw_cancel_answer(
    *,
    targets: tuple[str, ...],
    kind: str = "cancel",
    cost_class: str = "quick",
    confidence: str = "high",
) -> RawDecision:
    """Return the reply a member's answer to "which one?" produces."""
    built = raw_decision(
        kind=kind,
        target_request_id=NO_TARGET,
        standalone_question="",
        tickers=(),
        depends_on=(),
        cost_class=cost_class,
        confidence=confidence,
        cancel_targets=targets,
    )

    return built


@pytest.mark.parametrize("kind", EVERY_READING_OF_A_CHOSEN_CANCEL)
def test_a_chosen_candidate_is_cancelled_whatever_the_model_called_the_burst(kind: str) -> None:
    """The ids came off a list this side built, which outranks the word the model chose for it.

    This is the bug the field exists for: the model reading "the NVDA one" as an ``answer`` or as
    a ``new`` question is what re-ran the question instead of cancelling it.
    """
    raw = a_raw_cancel_answer(targets=(ALICE_FIRST_ID,), kind=kind)

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of("the AAPL one"), None, two_candidates()
    )

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.kind == "cancel"

    assert reached.outcome.target_request_id == ALICE_FIRST_ID

    assert reached.cancel_targets == (ALICE_FIRST_ID,)


def test_a_chosen_cancel_outranks_the_question_a_pointing_burst_would_have_asked() -> None:
    """ "that one" with two of her own is the ambiguity arm, and an id settles what it could not.

    When it settles nothing, the question has to go back as the cancel question it was, carrying
    the candidates again. Letting it come back as the ordinary "which do you mean?" loses them,
    and the answer to the re-asked question is then read as a bare phrase and becomes a new
    request - the defect the candidate list exists to stop, one turn later.
    """
    without_targets = validate(
        a_raw_cancel_answer(targets=()),
        two_live_requests_of_alices(),
        burst_of(A_POINTING_BURST),
        None,
        two_candidates(),
    )

    assert without_targets == Clarify(question_text=CANCEL_WHICH_QUESTION, about="cancel")

    chosen = validate(
        a_raw_cancel_answer(targets=(ALICE_SECOND_ID,)),
        two_live_requests_of_alices(),
        burst_of(A_POINTING_BURST),
        None,
        two_candidates(),
    )

    assert isinstance(chosen, IntakeDecision)

    assert chosen.kind == "cancel"

    assert chosen.target_request_id == ALICE_SECOND_ID


def test_both_chosen_candidates_are_cancelled_and_the_decision_names_the_first() -> None:
    """ "both" is why the answer is a list: one target would carry out half of what was asked."""
    raw = a_raw_cancel_answer(targets=(ALICE_SECOND_ID, ALICE_FIRST_ID))

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of("both"), None, two_candidates()
    )

    assert reached.cancel_targets == (ALICE_SECOND_ID, ALICE_FIRST_ID)

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.target_request_id == ALICE_SECOND_ID


def test_a_candidate_named_twice_is_cancelled_once() -> None:
    raw = a_raw_cancel_answer(targets=(ALICE_FIRST_ID, ALICE_FIRST_ID))

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of("the AAPL one"), None, two_candidates()
    )

    assert reached.cancel_targets == (ALICE_FIRST_ID,)


def test_an_id_that_was_never_a_candidate_falls_back_and_cancels_nothing() -> None:
    """An invented cancel throws work away, so the whole reply is refused rather than trimmed."""
    raw = a_raw_cancel_answer(targets=(UNKNOWN_REQUEST_ID,))

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), None, two_candidates()
    )

    assert isinstance(reached.outcome, IntakeDecision)

    assert fallback_shape(reached.outcome, A_BURST_TEXT)

    assert reached.cancel_targets == ()


def test_a_live_id_that_was_not_offered_as_a_candidate_falls_back() -> None:
    """The ledger enum is wider than the candidate enum, and only the narrow one may cancel."""
    raw = a_raw_cancel_answer(targets=(BOB_FIRST_ID,))

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), None, two_candidates()
    )

    assert isinstance(reached.outcome, IntakeDecision)

    assert fallback_shape(reached.outcome, A_BURST_TEXT)

    assert reached.cancel_targets == ()


def test_cancel_targets_sent_when_the_field_was_never_offered_fall_back() -> None:
    """With no candidates every id is one nobody offered, which is a strict-mode violation."""
    raw = a_raw_cancel_answer(targets=(ALICE_FIRST_ID,))

    reached = validated(raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), None)

    assert isinstance(reached.outcome, IntakeDecision)

    assert fallback_shape(reached.outcome, A_BURST_TEXT)

    assert reached.cancel_targets == ()


def test_the_no_target_string_among_the_cancel_targets_cancels_nothing() -> None:
    """``none`` is the schema's own word for nothing, so it is ignored rather than refused."""
    raw = a_raw_cancel_answer(targets=(NO_TARGET,), kind="chatter")

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of("neither"), None, two_candidates()
    )

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.kind == "chatter"

    assert reached.cancel_targets == ()


def test_a_candidate_whose_request_has_finished_since_it_was_offered_is_dropped() -> None:
    """The list was built when the question was asked, and the chat has moved on since."""
    posted = request_of(
        request_id=ALICE_FIRST_ID, requester=ALICE, state=RequestState.POSTED, seq=0
    )

    live = request_of(request_id=ALICE_SECOND_ID, requester=ALICE, state=RequestState.QUEUED, seq=1)

    state = scripted_state(requests=(posted, live))

    raw = a_raw_cancel_answer(targets=(ALICE_FIRST_ID,), kind="chatter")

    reached = validated(raw, state, burst_of("the AAPL one"), None, two_candidates())

    assert reached.cancel_targets == ()

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.kind == "chatter"


def test_a_candidate_another_member_owns_is_never_cancelled() -> None:
    """Candidates are built from the sender's own work, and the rule holds if one ever is not."""
    bobs = CancelCandidate(
        request_id=make_request_id(BOB_FIRST_ID), short_text=ANOTHER_QUESTION, entities=("NVDA",)
    )

    raw = a_raw_cancel_answer(targets=(BOB_FIRST_ID,), kind="chatter")

    reached = validated(raw, two_live_requests_of_alices(), burst_of("the NVDA one"), None, (bobs,))

    assert reached.cancel_targets == ()

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.target_request_id is None


def test_a_chosen_cancel_is_high_confidence_and_carries_no_question() -> None:
    """The conclusion is code's, not the model's, so an unsure reply still cancels what it named."""
    raw = a_raw_cancel_answer(targets=(ALICE_FIRST_ID,), confidence="low")

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of("the AAPL one"), None, two_candidates()
    )

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.confidence == "high"

    assert reached.outcome.standalone_question == ""

    assert reached.outcome.tickers == ()

    assert reached.outcome.depends_on == frozenset()


def test_a_chosen_cancel_keeps_the_cost_class_the_model_reported() -> None:
    raw = a_raw_cancel_answer(targets=(ALICE_FIRST_ID,), cost_class="deep")

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of("the AAPL one"), None, two_candidates()
    )

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.cost_class == "deep"


def test_a_cost_class_this_build_does_not_know_falls_back_with_the_cancel() -> None:
    """Every value the model sends is either one this build knows or the whole reply is refused."""
    raw = a_raw_cancel_answer(targets=(ALICE_FIRST_ID,), cost_class="cheap")

    reached = validated(
        raw, two_live_requests_of_alices(), burst_of(A_BURST_TEXT), None, two_candidates()
    )

    assert isinstance(reached.outcome, IntakeDecision)

    assert fallback_shape(reached.outcome, A_BURST_TEXT)

    assert reached.cancel_targets == ()


def test_an_ordinary_decision_cancels_nothing() -> None:
    """Every burst nobody asked a cancel question of has to come back with an empty list."""
    reached = validated(
        a_raw_amend(target=ALICE_FIRST_ID), alice_and_bob_state(), burst_of(A_BURST_TEXT), None
    )

    assert reached.cancel_targets == ()

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.kind == "amend"


def test_an_empty_cancel_list_leaves_the_models_own_reading_alone() -> None:
    """A member who answers with a new question is read the ordinary way, candidates or not."""
    raw = raw_decision(
        kind="new",
        target_request_id=NO_TARGET,
        standalone_question="what is AAPL's PE ratio",
        tickers=("AAPL",),
        depends_on=(),
        cost_class="quick",
        confidence="high",
        cancel_targets=(),
    )

    reached = validated(
        raw,
        two_live_requests_of_alices(),
        burst_of("actually, what's AAPL's PE ratio?"),
        None,
        two_candidates(),
    )

    assert isinstance(reached.outcome, IntakeDecision)

    assert reached.outcome.kind == "new"

    assert reached.outcome.standalone_question == "what is AAPL's PE ratio"

    assert reached.cancel_targets == ()


def test_validate_is_the_outcome_validated_reached() -> None:
    """The two readers must not be able to disagree about one reply."""
    raw = a_raw_cancel_answer(targets=(ALICE_SECOND_ID,))

    state = two_live_requests_of_alices()

    burst = burst_of("the second one")

    outcome = validate(raw, state, burst, None, two_candidates())

    reached = validated(raw, state, burst, None, two_candidates())

    assert outcome == reached.outcome


@dataclass(frozen=True)
class ValidationCase:
    """One chat with two owners, one burst, and one raw classification aimed at it."""

    state: ChatState

    burst: tuple[ChatMessage, ...]

    sender: UserId

    raw: RawDecision

    hint: RequestId | None


UNKNOWN_KINDS = ["banana", ""]

DRAWN_KINDS = list(KIND_VALUES) + UNKNOWN_KINDS

DRAWN_TARGETS = [NO_TARGET, UNKNOWN_REQUEST_ID, *SCRIPTED_REQUEST_IDS]

DRAWN_QUESTIONS = ["", ANOTHER_QUESTION, "A" * (MAX_STANDALONE_QUESTION_LENGTH + 1)]

DRAWN_TICKER_TUPLES = [
    (),
    ("nvda",),
    ("NVDA", "nvda", "amd"),
    ("nvda!",),
    ("TK0", "TK1", "TK2", "TK3", "TK4", "TK5", "TK6", "TK7", "TK8", "TK9", "TK10"),
]

DRAWN_DEPENDENCY_TUPLES = [
    (),
    (ALICE_FIRST_ID,),
    (BOB_FIRST_ID, BOB_SECOND_ID),
    (UNKNOWN_REQUEST_ID,),
    (ALICE_FIRST_ID, BOB_FIRST_ID, UNKNOWN_REQUEST_ID),
]

DRAWN_HINTS = [None, ALICE_FIRST_ID, ALICE_SECOND_ID, BOB_FIRST_ID]

DRAWN_SENDERS = [ALICE, BOB]

DRAWN_BURST_TEXTS = [A_BURST_TEXT, "never mind", "and MSFT too"]

EXAMPLE_KINDS = ("new", "amend", "cancel", "chatter")

CONTESTED_KINDS = ["amend", "cancel"]

CONTESTED_TICKER_TUPLES = [(), ("nvda",), ("NVDA", "nvda", "amd")]
"""Only tickers a decision may legally carry.

The broad strategy draws illegal ones on purpose, and that is the problem: an illegal ticker sends
the whole decision to the fallback, so every rule after it is skipped. 94 of the broad strategy's
first 200 examples fell back that way, which is most of why it reached the contested case three
times. This strategy keeps everything else legal so the ownership branch is what is being tested.
"""

CONTESTED_QUESTIONS = ["", ANOTHER_QUESTION]


def requests_for(
    alice_states: list[RequestState], bob_states: list[RequestState]
) -> tuple[Request, ...]:
    """Return one request per drawn state, named so every drawn target can name a real one."""
    built: list[Request] = []

    next_seq = 0

    for one_index in range(len(alice_states)):
        built.append(
            request_of(
                request_id=f"r-alice-{one_index}",
                requester=ALICE,
                state=alice_states[one_index],
                seq=next_seq,
            )
        )

        next_seq = next_seq + 1

    for one_index in range(len(bob_states)):
        built.append(
            request_of(
                request_id=f"r-bob-{one_index}",
                requester=BOB,
                state=bob_states[one_index],
                seq=next_seq,
            )
        )

        next_seq = next_seq + 1

    requests = tuple(built)

    return requests


@st.composite
def draw_validation_case(draw: st.DrawFn) -> ValidationCase:
    """Draw a chat in which two users hold requests, and one raw decision aimed at one of them.

    Both users get between nought and two requests in drawn states, and the drawn target is taken
    from the four ids this builds, so a decision that amends or cancels someone else's live work is
    the ordinary case rather than a rare one. That is the case the property exists to fail on, and
    a uniform generator over opaque ids would never reach it.
    """
    state_choices = st.lists(
        st.sampled_from(ALL_REQUEST_STATES), min_size=0, max_size=MAX_REQUESTS_PER_USER
    )

    alice_states = draw(state_choices)

    bob_states = draw(state_choices)

    requests = requests_for(alice_states, bob_states)

    state = scripted_state(requests=requests)

    sender = draw(st.sampled_from(DRAWN_SENDERS))

    text = draw(st.sampled_from(DRAWN_BURST_TEXTS))

    burst = burst_of(text, sender=sender)

    raw = raw_decision(
        kind=draw(st.sampled_from(DRAWN_KINDS)),
        target_request_id=draw(st.sampled_from(DRAWN_TARGETS)),
        standalone_question=draw(st.sampled_from(DRAWN_QUESTIONS)),
        tickers=draw(st.sampled_from(DRAWN_TICKER_TUPLES)),
        depends_on=draw(st.sampled_from(DRAWN_DEPENDENCY_TUPLES)),
        cost_class=draw(st.sampled_from(list(COST_CLASS_VALUES))),
        confidence=draw(st.sampled_from(list(CONFIDENCE_VALUES))),
    )

    hint_text = draw(st.sampled_from(DRAWN_HINTS))

    hint: RequestId | None = None

    if hint_text is not None:
        hint = make_request_id(hint_text)

    case = ValidationCase(state=state, burst=burst, sender=sender, raw=raw, hint=hint)

    return case


VALIDATION_CASES = draw_validation_case()


@st.composite
def draw_contested_case(draw: st.DrawFn) -> ValidationCase:
    """Draw a chat where both users hold a request and the decision deliberately crosses owners.

    The broad strategy reached this case three times in two hundred examples, because a target has
    to name an id that exists, that is live and that someone else owns, and because an illegal
    ticker or question sends the decision to the fallback before ownership is ever looked at. This
    one builds all of that on purpose: both users always hold a request, the kind is always one
    that touches live work, the target is drawn from ids that exist, and nothing else is illegal.
    """
    live_or_finished = st.sampled_from(LIVE_REQUEST_STATES + FINISHED_REQUEST_STATES)

    alice_state = draw(live_or_finished)

    bob_state = draw(live_or_finished)

    requests = requests_for([alice_state], [bob_state])

    state = scripted_state(requests=requests)

    sender = draw(st.sampled_from(DRAWN_SENDERS))

    burst = burst_of(draw(st.sampled_from(DRAWN_BURST_TEXTS)), sender=sender)

    target = draw(st.sampled_from([ALICE_FIRST_ID, BOB_FIRST_ID, NO_TARGET]))

    raw = raw_decision(
        kind=draw(st.sampled_from(CONTESTED_KINDS)),
        target_request_id=target,
        standalone_question=draw(st.sampled_from(CONTESTED_QUESTIONS)),
        tickers=draw(st.sampled_from(CONTESTED_TICKER_TUPLES)),
        depends_on=draw(st.sampled_from([(), (ALICE_FIRST_ID,), (BOB_FIRST_ID,)])),
        cost_class=draw(st.sampled_from(list(COST_CLASS_VALUES))),
        confidence=draw(st.sampled_from(list(CONFIDENCE_VALUES))),
    )

    hint_choice = draw(st.sampled_from([None, ALICE_FIRST_ID, BOB_FIRST_ID]))

    hint: RequestId | None = None

    if hint_choice is not None:
        hint = make_request_id(hint_choice)

    case = ValidationCase(state=state, burst=burst, sender=sender, raw=raw, hint=hint)

    return case


CONTESTED_CASES = draw_contested_case()

ALL_VALIDATION_CASES = st.one_of(VALIDATION_CASES, CONTESTED_CASES)


def check_outcome_is_safe(state: ChatState, sender: UserId, outcome: IntakeOutcome) -> None:
    """Assert the three things a validated decision must never get wrong.

    A target must be live, an amend or a cancel must name a live request of the sender's own, and
    every dependency must be live. A ``Clarify`` passes all three by construction, naming neither
    a request nor a dependency, so what it must carry is a question.
    """
    if isinstance(outcome, Clarify):
        assert outcome.question_text != "", "a clarification with no question asks nothing"

        return

    decision = outcome

    target = decision.target_request_id

    if target is not None:
        assert target in state.requests, f"decision targets {target}, which this chat never had"

        target_request = state.requests[target]

        assert not is_terminal(target_request.state), (
            f"decision targets {target}, already in {target_request.state}"
        )

    if decision.kind in AMENDING_KINDS:
        assert target is not None, f"a {decision.kind} must name the request it acts on"

        owner = state.requests[target].requester

        assert owner == sender, (
            f"{sender} would {decision.kind} request {target}, which belongs to {owner}"
        )

    for one_dependency in decision.depends_on:
        assert one_dependency in state.requests, f"decision depends on unknown {one_dependency}"

        dependency = state.requests[one_dependency]

        assert not is_terminal(dependency.state), (
            f"decision depends on {one_dependency}, already in {dependency.state}"
        )


@given(ALL_VALIDATION_CASES)
def test_validate_is_total_and_never_touches_another_users_live_work(
    case: ValidationCase,
) -> None:
    outcome = validate(case.raw, case.state, case.burst, case.hint)

    check_outcome_is_safe(case.state, case.sender, outcome)


@given(ALL_VALIDATION_CASES)
def test_validate_is_deterministic(case: ValidationCase) -> None:
    first = validate(case.raw, case.state, case.burst, case.hint)

    second = validate(case.raw, case.state, case.burst, case.hint)

    assert first == second


def live_request_counts(state: ChatState, sender: UserId) -> tuple[int, int]:
    """Return how many unfinished requests this sender holds, and how many everyone else holds."""
    own_count = 0

    other_count = 0

    for one_request_id in state.requests:
        one_request = state.requests[one_request_id]

        if is_terminal(one_request.state):
            continue

        if one_request.requester == sender:
            own_count = own_count + 1

            continue

        other_count = other_count + 1

    return own_count, other_count


@dataclass
class ValidationTally:
    """What the strategy really reached, so a property that cannot fail fails here instead."""

    examples: int = 0

    contested_states: int = 0

    aimed_at_another_owner: int = 0

    surviving_amends: int = 0

    surviving_cancels: int = 0

    demotions: int = 0

    dependencies_added: int = 0

    dependencies_dropped: int = 0

    hints_resolved: int = 0

    hints_kept: int = 0

    fallbacks: int = 0

    questions_filled: int = 0

    clarifications: int = 0


def record_case(tally: ValidationTally, case: ValidationCase, outcome: IntakeOutcome) -> None:
    """Add one example to a tally, counting what validation did and what it had to work with.

    A clarification is counted and then nothing else is: every other counter is about a field a
    decision carries, and a question carries none of them.
    """
    tally.examples = tally.examples + 1

    own_count, other_count = live_request_counts(case.state, case.sender)

    if own_count > 0 and other_count > 0:
        tally.contested_states = tally.contested_states + 1

    raw_touches_live_work = case.raw.kind in AMENDING_KINDS

    named = case.raw.target_request_id

    if raw_touches_live_work and named in case.state.requests:
        named_request = case.state.requests[make_request_id(named)]

        named_is_live = not is_terminal(named_request.state)

        if named_is_live and named_request.requester != case.sender:
            tally.aimed_at_another_owner = tally.aimed_at_another_owner + 1

    if isinstance(outcome, Clarify):
        tally.clarifications = tally.clarifications + 1

        return

    decision = outcome

    if decision.kind == "amend":
        tally.surviving_amends = tally.surviving_amends + 1

    if decision.kind == "cancel":
        tally.surviving_cancels = tally.surviving_cancels + 1

    if raw_touches_live_work and decision.kind == "new":
        tally.demotions = tally.demotions + 1

    kept_count = len(decision.depends_on)

    sent_count = len(set(case.raw.depends_on))

    if raw_touches_live_work and kept_count > sent_count:
        tally.dependencies_added = tally.dependencies_added + 1

    if kept_count < sent_count:
        tally.dependencies_dropped = tally.dependencies_dropped + 1

    target_was_left_open = case.raw.target_request_id == NO_TARGET

    hint_is_live = False

    if case.hint is not None and case.hint in case.state.requests:
        hint_is_live = not is_terminal(case.state.requests[case.hint].state)

    if target_was_left_open and hint_is_live:
        tally.hints_resolved = tally.hints_resolved + 1

    if target_was_left_open and decision.target_request_id is not None:
        tally.hints_kept = tally.hints_kept + 1

    burst_text = case.burst[-1].text

    if fallback_shape(decision, burst_text):
        tally.fallbacks = tally.fallbacks + 1

    if case.raw.standalone_question == "" and decision.standalone_question == burst_text:
        tally.questions_filled = tally.questions_filled + 1


def surveyed(cases: st.SearchStrategy[ValidationCase]) -> ValidationTally:
    """Run one strategy's whole example budget through validation and return what it reached."""
    tally = ValidationTally()

    @given(cases)
    def survey(case: ValidationCase) -> None:
        outcome = validate(case.raw, case.state, case.burst, case.hint)

        record_case(tally, case, outcome)

    run_property(survey)

    return tally


BROAD_MINIMUM_DEMOTIONS = 30

BROAD_MINIMUM_DEPENDENCIES_DROPPED = 80

BROAD_MINIMUM_FALLBACKS = 60

BROAD_MINIMUM_QUESTIONS_FILLED = 60

BROAD_MINIMUM_CONTESTED_STATES = 20

BROAD_MINIMUM_CLARIFICATIONS = 4
"""The floor on the arm that asks instead of guessing, which no other floor would notice.

It sits under the thinner of the two rates the part report measured, so a stream that varies does
not fail it and an arm that stopped firing does.
"""


def test_the_broad_strategy_reaches_the_fallback_and_the_demotions() -> None:
    """Measure the broad strategy: it exists for the illegal values, not for the ownership case.

    Its floors are the paths it really covers. The one path it does not cover is in the test
    below, because an amend aimed at another owner's live request needs all four of a target that
    exists, is live, is someone else's and survives every earlier rule, and drawing each
    independently reached that case three times in two hundred examples.
    """
    tally = surveyed(VALIDATION_CASES)

    assert tally.demotions >= BROAD_MINIMUM_DEMOTIONS, (
        f"only {tally.demotions} of {tally.examples} examples demoted an amend or a cancel"
    )

    assert tally.dependencies_dropped >= BROAD_MINIMUM_DEPENDENCIES_DROPPED, (
        f"only {tally.dependencies_dropped} examples dropped a dependency"
    )

    assert tally.fallbacks >= BROAD_MINIMUM_FALLBACKS, (
        f"only {tally.fallbacks} examples fell back to a new request, so the catch-all is barely "
        "exercised"
    )

    assert tally.questions_filled >= BROAD_MINIMUM_QUESTIONS_FILLED, (
        f"only {tally.questions_filled} examples filled an empty question from the burst"
    )

    assert tally.contested_states >= BROAD_MINIMUM_CONTESTED_STATES, (
        f"only {tally.contested_states} examples had the sender and someone else both holding "
        "live work"
    )

    assert tally.clarifications >= BROAD_MINIMUM_CLARIFICATIONS, (
        f"only {tally.clarifications} of {tally.examples} examples came back as a clarification, "
        "so the arm that asks instead of guessing is barely exercised"
    )


CONTESTED_MINIMUM_STATES = 60

CONTESTED_MINIMUM_AIMED_AT_ANOTHER_OWNER = 20

CONTESTED_MINIMUM_SURVIVING_AMENDS = 10

CONTESTED_MINIMUM_SURVIVING_CANCELS = 5

CONTESTED_MINIMUM_DEPENDENCIES_ADDED = 4

CONTESTED_MINIMUM_HINTS_RESOLVED = 12

CONTESTED_MINIMUM_HINTS_KEPT = 3


def test_the_contested_strategy_reaches_an_amend_and_a_cancel_on_another_owners_request() -> None:
    """Measure the strategy the ownership claim really rests on, and fail if its teeth fall out.

    Part 4.1 found this the hard way: its first generator reached one cancel and no contested
    cancel per run, so its ownership property could not have failed. Every floor below sits well
    under what two independent streams reached, so a stream that varies does not fail it.
    """
    tally = surveyed(CONTESTED_CASES)

    assert tally.contested_states >= CONTESTED_MINIMUM_STATES, (
        f"only {tally.contested_states} of {tally.examples} examples had the sender and someone "
        "else both holding live work, so the ownership claim is close to vacuous"
    )

    assert tally.aimed_at_another_owner >= CONTESTED_MINIMUM_AIMED_AT_ANOTHER_OWNER, (
        f"only {tally.aimed_at_another_owner} examples aimed an amend or a cancel at another "
        "owner's live request, which is the case the property exists to check"
    )

    assert tally.surviving_amends >= CONTESTED_MINIMUM_SURVIVING_AMENDS, (
        f"only {tally.surviving_amends} examples came back as an amend, so the rule that an "
        "amend survives at all is barely exercised"
    )

    assert tally.surviving_cancels >= CONTESTED_MINIMUM_SURVIVING_CANCELS, (
        f"only {tally.surviving_cancels} examples came back as a cancel"
    )

    assert tally.dependencies_added >= CONTESTED_MINIMUM_DEPENDENCIES_ADDED, (
        f"only {tally.dependencies_added} examples turned someone else's request into a "
        "dependency, which is the branch that carries the link"
    )

    assert tally.hints_resolved >= CONTESTED_MINIMUM_HINTS_RESOLVED, (
        f"only {tally.hints_resolved} examples left the target open with a live hint to fall "
        "back on, so the hint branch is barely exercised"
    )

    assert tally.hints_kept >= CONTESTED_MINIMUM_HINTS_KEPT, (
        f"only {tally.hints_kept} examples carried a hinted target through to the decision"
    )


@dataclass(frozen=True)
class HistoryCase:
    """One state a legal history really produces, and one raw decision to judge against it."""

    state: ChatState

    burst: tuple[ChatMessage, ...]

    sender: UserId

    raw: RawDecision

    hint: RequestId | None


@st.composite
def draw_history_case(draw: st.DrawFn) -> HistoryCase:
    """Draw a folded chat state from the shared generators, and a raw decision aimed at it.

    The scripted strategy above builds the ownership cases on purpose; this one checks the same
    claims against states the real event generators reach, whose ids and requesters nobody here
    chose. Targets and dependencies are drawn from the chat's own request ids, so they land.
    """
    history: ChatHistory = draw(CHAT_HISTORIES)

    state = fold(history.chat_id, history.events)

    sender_text = draw(st.sampled_from(CHAT_USER_ID_VALUES))

    sender = UserId(sender_text)

    burst = burst_of(draw(st.sampled_from(DRAWN_BURST_TEXTS)), sender=sender)

    nameable: list[str] = [NO_TARGET, UNKNOWN_REQUEST_ID]

    for one_request_id in state.requests:
        nameable.append(one_request_id)

    target = draw(st.sampled_from(nameable))

    dependencies = draw(st.lists(st.sampled_from(nameable), min_size=0, max_size=2))

    raw = raw_decision(
        kind=draw(st.sampled_from(DRAWN_KINDS)),
        target_request_id=target,
        standalone_question=draw(st.sampled_from(DRAWN_QUESTIONS)),
        tickers=draw(st.sampled_from(DRAWN_TICKER_TUPLES)),
        depends_on=tuple(dependencies),
        cost_class=draw(st.sampled_from(list(COST_CLASS_VALUES))),
        confidence=draw(st.sampled_from(list(CONFIDENCE_VALUES))),
    )

    hint_choice = draw(st.sampled_from(nameable))

    hint: RequestId | None = None

    if hint_choice != NO_TARGET:
        hint = make_request_id(hint_choice)

    case = HistoryCase(state=state, burst=burst, sender=sender, raw=raw, hint=hint)

    return case


HISTORY_CASES = draw_history_case()


@given(HISTORY_CASES)
@slow_property
def test_validate_is_safe_on_a_state_a_history_can_reach(case: HistoryCase) -> None:
    outcome = validate(case.raw, case.state, case.burst, case.hint)

    check_outcome_is_safe(case.state, case.sender, outcome)


@given(HISTORY_CASES)
@slow_property
def test_a_request_can_be_built_for_a_state_a_history_can_reach(case: HistoryCase) -> None:
    request = build_classify_request(case.state, case.burst, DEFAULT_CONFIG)

    schema = schema_of(request.tools[0])

    found: list[str] = []

    collect_schema_keywords(schema, "schema", found)
