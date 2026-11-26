"""The guard that keeps tests/builders.py level with the models it builds.

Consolidating six construction sites into one only removes the drift risk if the one site is held
to the models. A field that a model newly *requires* fails loudly wherever it is missed, but part
1.4's recorded risk was the other case: a field that gains a *default* is simply absent from a
builder, and every caller of that builder quietly stops setting it. So every field of every event
is checked against the builder's own signature here, and a twenty-second event type is checked
against the union.

The second half of the contract is checked too: no builder has a default and no builder takes a
positional argument, which is what keeps the choosing of values in the caller's own file rather
than in the shared one.
"""

import inspect
from collections.abc import Callable
from typing import Any, get_args

import pytest
from pydantic import BaseModel

from chatagent.adapters.model_recorded import ErrorRecord, RecordedCall
from chatagent.domain.decisions import IntakeDecision
from chatagent.domain.events import EVENT_TYPE_NAMES, Event
from chatagent.domain.messages import ChatMessage, InboundMessage, OutgoingPost, Reaction
from chatagent.domain.policy import (
    AckPlan,
    AnswerPlan,
    ApologyPlan,
    CancelAckPlan,
    ClarifyPlan,
    OutboxConfig,
    StatusPlan,
)
from chatagent.domain.requests import Request, RequestSpec
from chatagent.ports.event_store import StoredEvent
from chatagent.ports.market_data import Bar, Fundamentals, Holding, Position, Quote
from chatagent.ports.model import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from chatagent.workers.tools import (
    CorrelationInput,
    CorrelationResult,
    DrawdownInput,
    DrawdownResult,
    EtfHoldingsInput,
    FundamentalsInput,
    PortfolioInput,
    PriceHistoryInput,
    QuoteInput,
    ReturnsInput,
    ReturnsResult,
    ToolCallRecord,
)
from tests.builders import (
    EVENT_BUILDERS,
    make_ack_plan,
    make_answer_plan,
    make_apology_plan,
    make_bar,
    make_cancel_ack_plan,
    make_chat_message,
    make_clarify_plan,
    make_correlation_input,
    make_correlation_result,
    make_drawdown_input,
    make_drawdown_result,
    make_error_record,
    make_etf_holdings_input,
    make_fundamentals,
    make_fundamentals_input,
    make_holding,
    make_inbound_message,
    make_intake_decision,
    make_model_message,
    make_model_request,
    make_model_response,
    make_named_tool_choice,
    make_outbox_config,
    make_outgoing_post,
    make_portfolio_input,
    make_position,
    make_price_history_input,
    make_quote,
    make_quote_input,
    make_reaction,
    make_recorded_call,
    make_request,
    make_request_spec,
    make_returns_input,
    make_returns_result,
    make_status_plan,
    make_stored_event,
    make_text_block,
    make_tool_call_record,
    make_tool_result_block,
    make_tool_spec,
    make_tool_use_block,
)
from tests.unit.test_conventions import collect_model_classes

DISCRIMINATOR_FIELD = "type"

EXPECTED_EVENT_TYPE_COUNT = 22

ValueBuilder = Callable[..., Any]

VALUE_BUILDER_EXEMPTIONS = [
    "ChatState",
    "OpenQuestion",
    "TranscriptEntry",
]

VALUE_BUILDERS: list[tuple[type[BaseModel], ValueBuilder]] = [
    (OutboxConfig, make_outbox_config),
    (AckPlan, make_ack_plan),
    (CancelAckPlan, make_cancel_ack_plan),
    (AnswerPlan, make_answer_plan),
    (StatusPlan, make_status_plan),
    (ApologyPlan, make_apology_plan),
    (ClarifyPlan, make_clarify_plan),
    (ChatMessage, make_chat_message),
    (InboundMessage, make_inbound_message),
    (TextBlock, make_text_block),
    (ToolUseBlock, make_tool_use_block),
    (ToolResultBlock, make_tool_result_block),
    (ModelMessage, make_model_message),
    (ToolSpec, make_tool_spec),
    (NamedToolChoice, make_named_tool_choice),
    (ModelRequest, make_model_request),
    (ModelResponse, make_model_response),
    (OutgoingPost, make_outgoing_post),
    (Reaction, make_reaction),
    (RequestSpec, make_request_spec),
    (Request, make_request),
    (IntakeDecision, make_intake_decision),
    (StoredEvent, make_stored_event),
    (ErrorRecord, make_error_record),
    (RecordedCall, make_recorded_call),
    (Quote, make_quote),
    (Bar, make_bar),
    (Fundamentals, make_fundamentals),
    (Holding, make_holding),
    (Position, make_position),
    (QuoteInput, make_quote_input),
    (PriceHistoryInput, make_price_history_input),
    (FundamentalsInput, make_fundamentals_input),
    (EtfHoldingsInput, make_etf_holdings_input),
    (PortfolioInput, make_portfolio_input),
    (ReturnsInput, make_returns_input),
    (DrawdownInput, make_drawdown_input),
    (CorrelationInput, make_correlation_input),
    (ReturnsResult, make_returns_result),
    (DrawdownResult, make_drawdown_result),
    (CorrelationResult, make_correlation_result),
    (ToolCallRecord, make_tool_call_record),
]


def event_classes_by_name() -> dict[str, type[BaseModel]]:
    """Return every class the Event union holds, keyed by the discriminator it declares."""
    annotated_arguments = get_args(Event)

    union_alias = annotated_arguments[0]

    member_classes = get_args(union_alias)

    collected_classes: dict[str, type[BaseModel]] = {}

    for one_class in member_classes:
        type_field = one_class.model_fields[DISCRIMINATOR_FIELD]

        literal_arguments = get_args(type_field.annotation)

        type_name = str(literal_arguments[0])

        collected_classes[type_name] = one_class

    return collected_classes


def keyword_parameter_names(builder: ValueBuilder) -> list[str]:
    """Return a builder's parameter names, failing when one is positional or has a default."""
    signature = inspect.signature(builder)

    collected_names: list[str] = []

    for one_parameter in signature.parameters.values():
        assert one_parameter.kind == inspect.Parameter.KEYWORD_ONLY, one_parameter.name

        assert one_parameter.default is inspect.Parameter.empty, one_parameter.name

        collected_names.append(one_parameter.name)

    return collected_names


def model_field_names(model_class: type[BaseModel]) -> list[str]:
    """Return every field a model declares except the event discriminator."""
    collected_names: list[str] = []

    for one_field_name in model_class.model_fields:
        if one_field_name == DISCRIMINATOR_FIELD:
            continue

        collected_names.append(one_field_name)

    return collected_names


def test_the_builder_table_holds_exactly_the_event_types_the_union_declares() -> None:
    """A twenty-second event type has no builder, and this is where that is noticed."""
    builder_names = sorted(EVENT_BUILDERS)

    declared_names = sorted(EVENT_TYPE_NAMES)

    assert builder_names == declared_names

    assert len(builder_names) == EXPECTED_EVENT_TYPE_COUNT


@pytest.mark.parametrize("type_name", sorted(EVENT_BUILDERS))
def test_an_event_builder_names_every_field_its_event_declares(type_name: str) -> None:
    """Every field of the event is a parameter of its builder, and nothing else is."""
    classes_by_name = event_classes_by_name()

    event_class = classes_by_name[type_name]

    one_builder = EVENT_BUILDERS[type_name]

    parameter_names = keyword_parameter_names(one_builder)

    field_names = model_field_names(event_class)

    assert sorted(parameter_names) == sorted(field_names)


def test_every_domain_model_without_an_event_type_has_a_value_builder() -> None:
    """The value table is held to the package, so a new domain model cannot slip past it.

    ``EVENT_BUILDERS`` is diffed against the event union in both directions. This table was the one
    enumeration with nothing behind it, so a domain model added without a builder went unnoticed —
    which is the drift the whole module exists to prevent, one level up.
    """
    package_models = collect_model_classes()

    built_classes: list[type[BaseModel]] = []

    for one_class, _builder in VALUE_BUILDERS:
        built_classes.append(one_class)

    missing_names: list[str] = []

    for one_class in package_models:
        is_an_event = one_class.__name__ in EVENT_TYPE_NAMES

        if is_an_event:
            continue

        is_the_event_base = one_class.__name__ == "EventBase"

        if is_the_event_base:
            continue

        has_a_builder = one_class in built_classes

        if not has_a_builder and one_class.__name__ not in VALUE_BUILDER_EXEMPTIONS:
            missing_names.append(one_class.__name__)

    sorted_missing = sorted(missing_names)

    failure_message = f"these domain models have no builder and no exemption: {sorted_missing}"

    assert sorted_missing == [], failure_message


@pytest.mark.parametrize(("model_class", "builder"), VALUE_BUILDERS)
def test_a_value_builder_names_every_field_its_model_declares(
    model_class: type[BaseModel], builder: ValueBuilder
) -> None:
    """The same holds for the values an event carries, which have no discriminator."""
    parameter_names = keyword_parameter_names(builder)

    field_names = model_field_names(model_class)

    assert sorted(parameter_names) == sorted(field_names)
