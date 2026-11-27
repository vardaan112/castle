"""The model as the system sees it: one request in, one response out, and a hash that pins the pair.

Every call goes through ``ModelClient.create``, so a run can be recorded and replayed. That is what
makes a replay deterministic and free: ``RecordedModel`` serves stored responses by
``request_hash``, and a request that was never recorded is a loud miss rather than a live call.

``request_hash`` is the sha256 of ``canonical_json(request)``, not of ``model_dump_json``. The
difference is load-bearing: a dump is not canonical, because a set serialises in iteration order and
a float can render more than one way, so two *equal* requests could hash differently and a replay
would miss on a request it had already recorded. Canonical rendering sorts and normalises, so the
hash is a property of the request's content and nothing else.

Tool arguments and schemas are ``JsonValue``. This is the one place in the codebase where a
JSON-shaped field is allowed, against the house rule that no dicts cross module boundaries, because
a tool's schema and its arguments genuinely are arbitrary JSON chosen by whoever defines the tool.
It is a carve-out for that reason and is not to be widened.

The error taxonomy is what the retry rules read. ``RateLimitedError`` and ``ServerError`` are
worth retrying and the first carries ``retry_after`` when the provider said one. A
``ModelTimeoutError`` is its own case, because a timeout may mean the work is still running, and a
``BadRequestError`` is never
worth retrying, since the same request will be refused again.
"""

import hashlib
from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from chatagent.domain.fields import canonical_json

__all__ = [
    "CONTENT_BLOCK_ADAPTER",
    "STRICT_SCHEMA_KEYWORDS",
    "BadRequestError",
    "ContentBlock",
    "ModelClient",
    "ModelError",
    "ModelMessage",
    "ModelRequest",
    "ModelResponse",
    "ModelTimeoutError",
    "RateLimitedError",
    "RedactedThinkingBlock",
    "ServerError",
    "TextBlock",
    "ThinkingBlock",
    "ToolChoice",
    "ToolResultBlock",
    "ToolSpec",
    "ToolUseBlock",
    "request_hash",
]


STRICT_SCHEMA_KEYWORDS: frozenset[str] = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "enum",
        "items",
        "minItems",
        "description",
    }
)
"""Every JSON Schema keyword a strict tool schema may carry.

The provider documents a subset of JSON Schema for strict tool use, and this is it: part 5.1 read
it off the structured-outputs limitations table that the strict tool use page points at. It lives
here rather than in a test because both the hand-built classifier schema and the schemas generated
from a tool's input model are held to it, and one list is the only way the two cannot drift apart.

``maxItems`` is deliberately absent: the table supports ``minItems`` at 0 or 1 only and rejects
array constraints beyond that, so an empty-array constraint is a validator on this side instead.
A keyword outside this set is dropped rather than sent, which is schema hygiene and not a provider
requirement: a strict tool carrying ``title`` is accepted today.
"""


class ModelError(Exception):
    """Base for every failure that comes from the model provider rather than from this system."""


class RateLimitedError(ModelError):
    """The provider refused the call because the caller is over its rate limit."""

    retry_after: float | None

    def __init__(self, retry_after: float | None = None) -> None:
        """Record how long the provider asked the caller to wait, when it said.

        Args:
            retry_after: Seconds the provider asked for, or None when it gave no guidance.
        """
        self.retry_after = retry_after

        if retry_after is None:
            message = "the provider rate limited this call, with no retry guidance"
        else:
            message = f"the provider rate limited this call, retry after {retry_after} seconds"

        super().__init__(message)


class ServerError(ModelError):
    """The provider failed on its own side, which a retry may well get past."""


class ModelTimeoutError(ModelError):
    """The call did not answer inside its budget, so whether it ran at all is unknown."""


class BadRequestError(ModelError):
    """The provider refused the request itself, so the same request will be refused again."""


class TextBlock(BaseModel):
    """Plain text, in either direction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["text"] = "text"

    text: str


class ToolUseBlock(BaseModel):
    """The model asking for a tool to be run, with the arguments it chose."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["tool_use"] = "tool_use"

    id: str

    name: str

    input: JsonValue


class ThinkingBlock(BaseModel):
    """The model's own reasoning, which goes back to the model and nowhere else.

    ``signature`` is the provider's proof that it wrote the block, and a turn that hands the
    pair back altered is refused, so neither field is ever rewritten on this side.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["thinking"] = "thinking"

    thinking: str

    signature: str


class RedactedThinkingBlock(BaseModel):
    """Reasoning the provider encrypted, carried back unread so a tool loop keeps its place."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["redacted_thinking"] = "redacted_thinking"

    data: str


class ToolResultBlock(BaseModel):
    """What a tool returned, handed back to the model under the id it asked with."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["tool_result"] = "tool_result"

    tool_use_id: str

    content: str

    is_error: bool


ContentBlock = Annotated[
    TextBlock | ToolUseBlock | ToolResultBlock | ThinkingBlock | RedactedThinkingBlock,
    Field(discriminator="type"),
]
"""One block of model content, told apart by its ``type`` key rather than by its shape.

The discriminator is the house idiom from ``domain/events.py`` and it is load-bearing rather than
decoration. A bare union resolves a payload by trying each arm, so a block with **no** ``type`` key
at all is accepted and matched on field shape instead of being refused — measured, and harmless
only while no two arms share their required fields, which five arms no longer make obvious. A
hand-written ``tests/golden/*.jsonl`` is the plausible source of a ``type``-less block.

The two thinking arms are the model's own reasoning, and they are here so a tool loop can hand a
turn back exactly as it arrived, which the provider requires. Nothing else reads them.
"""

CONTENT_BLOCK_ADAPTER: TypeAdapter[ContentBlock] = TypeAdapter(ContentBlock)


class ModelMessage(BaseModel):
    """One turn of a conversation, carrying blocks rather than a bare string."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["user", "assistant"]

    content: tuple[ContentBlock, ...]


class ToolSpec(BaseModel):
    """One tool offered to the model, with the schema its arguments must satisfy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str

    description: str

    input_schema: JsonValue

    strict: bool


class NamedToolChoice(BaseModel):
    """A demand that the model call one particular tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str


ToolChoice = Literal["auto", "any", "none"] | NamedToolChoice


class ModelRequest(BaseModel):
    """Everything one model call is, and the only thing its hash is computed from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    purpose: Literal["intake", "worker", "fast_take"]

    model: str

    system: str

    messages: tuple[ModelMessage, ...]

    tools: tuple[ToolSpec, ...]

    tool_choice: ToolChoice

    max_tokens: int = Field(gt=0)

    temperature: float = Field(ge=0.0, le=1.0)


class ModelResponse(BaseModel):
    """What one model call returned, including what it cost."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "refusal"]

    content: tuple[ContentBlock, ...]

    input_tokens: int = Field(ge=0)

    output_tokens: int = Field(ge=0)


def request_hash(request: ModelRequest) -> str:
    """Return the sha256 hex digest of a request's canonical rendering.

    The hash is what a recording is keyed by, so it has to depend on the request's content and on
    nothing else: not on field order, not on a set's iteration order, and not on the interpreter's
    hash seed. ``canonical_json`` is what makes that true, and a plain ``model_dump_json`` would
    not, which is why the dump is not used here.

    Args:
        request: The call to identify.

    Returns:
        The digest as lowercase hex.
    """
    rendered = canonical_json(request)

    encoded = rendered.encode("utf-8")

    hasher = hashlib.sha256(encoded)

    digest = hasher.hexdigest()

    return digest


@runtime_checkable
class ModelClient(Protocol):
    """One model, as the only surface through which this system asks a model anything."""

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Make one model call.

        Args:
            request: Everything the call is.

        Returns:
            What the model returned.

        Raises:
            RateLimitedError: If the provider refused for rate reasons; worth a retry.
            ServerError: If the provider failed on its own side; worth a retry.
            ModelTimeoutError: If the call did not answer inside its budget.
            BadRequestError: If the provider refused the request itself; never worth a retry.
        """
        ...
