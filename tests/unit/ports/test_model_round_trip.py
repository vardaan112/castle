"""Every value the model port defines survives a trip through JSON unchanged.

A recording is JSON on disk, so every one of these models is written and read back on every
replay. A field that does not survive the trip turns a replay into a miss, or worse into a
*different* request that still hashes the same because the hash was taken before the trip.

The two unions are the part worth testing rather than assuming. ``ContentBlock`` and
``ToolChoice`` are read back from text with nothing but the payload to go on, so each arm has to
come back as its own class: a ``ToolUseBlock`` that returned as a ``TextBlock`` would be a quiet
corruption rather than an error, and an unknown block type has to be refused rather than guessed
at.

``test_every_port_model_is_covered_by_a_round_trip_property`` is the net under the list. The
properties below can only cover the models they name, so the set of names is read off the port
module and compared: a new model on the port fails here instead of shipping untested.
"""

import pydantic
import pytest
from hypothesis import given
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

import chatagent.ports.model
from chatagent.ports.model import (
    CONTENT_BLOCK_ADAPTER,
    ContentBlock,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    NamedToolChoice,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)
from tests.strategies import (
    CONTENT_BLOCKS,
    MODEL_MESSAGES,
    MODEL_REQUESTS,
    MODEL_RESPONSES,
    TOOL_CHOICES,
    TOOL_SPECS,
)

"""The port exports the adapter now, so this file imports it rather than building a second one.

It built its own while ``ContentBlock`` was a bare union with no adapter to import, which meant
every caller that read a block from text defined its own discrimination. One adapter in the port is
what makes the discriminator the port's rule rather than each caller's.
"""

TOOL_CHOICE_ADAPTER: TypeAdapter[ToolChoice] = TypeAdapter(ToolChoice)

PORT_MODULE_NAME = "chatagent.ports.model"

COVERED_PORT_MODEL_NAMES = {
    "TextBlock",
    "ToolUseBlock",
    "ToolResultBlock",
    "ThinkingBlock",
    "RedactedThinkingBlock",
    "ModelMessage",
    "ToolSpec",
    "NamedToolChoice",
    "ModelRequest",
    "ModelResponse",
}

UNKNOWN_BLOCK_JSON = '{"type":"image","source":"nowhere"}'


@given(MODEL_REQUESTS)
def test_a_request_round_trips_through_json(request: ModelRequest) -> None:
    """A request written to a recording and read back is the same request."""
    dumped_text = request.model_dump_json()

    loaded_request = ModelRequest.model_validate_json(dumped_text)

    assert loaded_request == request


@given(MODEL_RESPONSES)
def test_a_response_round_trips_through_json(response: ModelResponse) -> None:
    """A response written to a recording and read back is the same response."""
    dumped_text = response.model_dump_json()

    loaded_response = ModelResponse.model_validate_json(dumped_text)

    assert loaded_response == response


@given(MODEL_MESSAGES)
def test_a_message_round_trips_through_json(message: ModelMessage) -> None:
    """One turn of a conversation survives the trip, blocks and all."""
    dumped_text = message.model_dump_json()

    loaded_message = ModelMessage.model_validate_json(dumped_text)

    assert loaded_message == message


@given(TOOL_SPECS)
def test_a_tool_spec_round_trips_through_json(spec: ToolSpec) -> None:
    """A tool's arbitrary JSON schema survives the trip without being reshaped."""
    dumped_text = spec.model_dump_json()

    loaded_spec = ToolSpec.model_validate_json(dumped_text)

    assert loaded_spec == spec


@given(CONTENT_BLOCKS)
def test_a_content_block_round_trips_as_its_own_class(block: ContentBlock) -> None:
    """Each arm of the block union comes back as the class it went in as.

    The equality check already implies the class, because a pydantic model is unequal to a model
    of another class, and the class is asserted on its own as well: that is the failure a reader
    of this test wants named when a union stops discriminating.
    """
    dumped_bytes = CONTENT_BLOCK_ADAPTER.dump_json(block)

    dumped_text = dumped_bytes.decode()

    loaded_block = CONTENT_BLOCK_ADAPTER.validate_json(dumped_text)

    assert type(loaded_block) is type(block)

    assert loaded_block == block


@given(TOOL_CHOICES)
def test_a_tool_choice_round_trips_through_json(tool_choice: ToolChoice) -> None:
    """A bare choice stays a string and a named choice stays a model."""
    dumped_bytes = TOOL_CHOICE_ADAPTER.dump_json(tool_choice)

    dumped_text = dumped_bytes.decode()

    loaded_choice = TOOL_CHOICE_ADAPTER.validate_json(dumped_text)

    assert type(loaded_choice) is type(tool_choice)

    assert loaded_choice == tool_choice


def test_each_block_type_is_read_back_as_the_class_its_type_key_names() -> None:
    """The five block types are told apart by the ``type`` key, one case each.

    The property above draws blocks and would pass if two arms were confused in a way the draws
    happened not to reach, so the five cases are also named here: a tool result read back as a
    tool use would be a silently wrong replay.
    """
    text_block = TextBlock(text="hello")

    tool_use_block = ToolUseBlock(id="toolu_01", name="quote", input=None)

    tool_result_block = ToolResultBlock(tool_use_id="toolu_01", content="done", is_error=False)

    thinking_block = ThinkingBlock(thinking="let me check the price", signature="sig_01")

    redacted_block = RedactedThinkingBlock(data="EncRypTeD")

    blocks: list[ContentBlock] = [
        text_block,
        tool_use_block,
        tool_result_block,
        thinking_block,
        redacted_block,
    ]

    expected_types: list[type[ContentBlock]] = [
        TextBlock,
        ToolUseBlock,
        ToolResultBlock,
        ThinkingBlock,
        RedactedThinkingBlock,
    ]

    block_count = len(blocks)

    for one_index in range(block_count):
        one_block = blocks[one_index]

        dumped_bytes = CONTENT_BLOCK_ADAPTER.dump_json(one_block)

        loaded_block = CONTENT_BLOCK_ADAPTER.validate_json(dumped_bytes.decode())

        assert type(loaded_block) is expected_types[one_index]


def test_both_thinking_arms_round_trip_with_every_field_intact() -> None:
    """A recorded thinking block has to come back byte for byte, signature included.

    The drawn property above cannot reach these two arms, because the shared strategy module does
    not draw them, so the trip is asserted here by hand. The provider refuses a thinking block
    whose signature no longer matches its text, so a replay that lost either field is a 400.
    """
    thinking_block = ThinkingBlock(thinking="NVDA is the ticker asked about", signature="sig_99")

    thinking_bytes = CONTENT_BLOCK_ADAPTER.dump_json(thinking_block)

    loaded_thinking = CONTENT_BLOCK_ADAPTER.validate_json(thinking_bytes.decode())

    assert loaded_thinking == thinking_block

    assert isinstance(loaded_thinking, ThinkingBlock)

    assert loaded_thinking.signature == "sig_99"

    redacted_block = RedactedThinkingBlock(data="RedACTed==")

    redacted_bytes = CONTENT_BLOCK_ADAPTER.dump_json(redacted_block)

    loaded_redacted = CONTENT_BLOCK_ADAPTER.validate_json(redacted_bytes.decode())

    assert loaded_redacted == redacted_block

    assert isinstance(loaded_redacted, RedactedThinkingBlock)

    assert loaded_redacted.data == "RedACTed=="


def test_an_unknown_block_type_is_refused_rather_than_guessed_at() -> None:
    """A recording from a later build that holds a block this one does not know must not load.

    Guessing would put an unknown block into a request that then hashes as something it is not.
    """
    with pytest.raises(pydantic.ValidationError):
        CONTENT_BLOCK_ADAPTER.validate_json(UNKNOWN_BLOCK_JSON)


def test_a_named_tool_choice_is_not_read_back_as_a_bare_one() -> None:
    """The two arms of the tool choice union have different JSON shapes and stay apart."""
    named_choice = NamedToolChoice(tool="quote")

    dumped_bytes = TOOL_CHOICE_ADAPTER.dump_json(named_choice)

    loaded_choice = TOOL_CHOICE_ADAPTER.validate_json(dumped_bytes.decode())

    assert isinstance(loaded_choice, NamedToolChoice)

    assert loaded_choice.tool == "quote"


def declared_port_model_names() -> set[str]:
    """Return the names of every pydantic model the model port defines itself.

    Returns:
        The class names, with models imported from elsewhere left out.
    """
    declared_names: set[str] = set()

    module_values = vars(chatagent.ports.model)

    for one_name in module_values:
        one_value = module_values[one_name]

        if not isinstance(one_value, type):
            continue

        if not issubclass(one_value, BaseModel):
            continue

        if one_value.__module__ != PORT_MODULE_NAME:
            continue

        declared_names.add(one_name)

    return declared_names


def test_every_port_model_is_covered_by_a_round_trip_property() -> None:
    """An eleventh model on the port fails here rather than shipping with no round trip."""
    declared_names = declared_port_model_names()

    assert declared_names == COVERED_PORT_MODEL_NAMES


def test_a_block_payload_with_no_type_key_is_refused() -> None:
    """A content block is told apart by its ``type`` key, never by its field shape.

    Before ``ContentBlock`` carried ``Field(discriminator="type")`` a bare union resolved a payload
    by trying each arm, so a block with no ``type`` at all was accepted and matched on shape. That
    was harmless only while the three arms had disjoint required fields: a fourth arm duplicating
    an existing one's fields made a payload resolve to whichever pydantic preferred, with no error
    and nothing in the file deciding it. A hand-written golden JSONL is the plausible source of a
    ``type``-less block, which is why this is the port's rule rather than a serialiser's habit.
    """
    text_shaped_without_a_type: dict[str, JsonValue] = {"text": "no type key here"}

    with pytest.raises(ValidationError):
        CONTENT_BLOCK_ADAPTER.validate_python(text_shaped_without_a_type)

    tool_shaped_without_a_type: dict[str, JsonValue] = {
        "id": "toolu_1",
        "name": "quote",
        "input": 1,
    }

    with pytest.raises(ValidationError):
        CONTENT_BLOCK_ADAPTER.validate_python(tool_shaped_without_a_type)

    properly_typed: dict[str, JsonValue] = {"type": "text", "text": "no type key here"}

    accepted = CONTENT_BLOCK_ADAPTER.validate_python(properly_typed)

    assert isinstance(accepted, TextBlock)
