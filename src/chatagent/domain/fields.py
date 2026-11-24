"""Pydantic field aliases that validate through the id constructors.

Every id and timestamp field uses one of these aliases instead of the bare ``NewType``, so a value
that arrives from JSON or from a test fixture passes exactly the same validation the ``make_*``
constructors apply. Without them a model would accept an empty ``ChatId`` that the constructor
would have rejected. Fields that are not ids or timestamps, such as ``text`` and ``tickers``, carry
their own constraints on the model instead.

Two routes skip these aliases entirely. ``model_construct()`` runs no validation at all and is a
known limit rather than a defended path. ``model_copy(update=...)`` does not re-validate the fields
it replaces, so ``evolve`` below rebuilds the model through validation instead and
``tests/unit/test_conventions.py`` rejects any ``model_copy(update=...)`` under ``src/chatagent``.

``canonical_json`` at the end of the module is the other shared service here: one text per model
value that two processes agree on byte for byte, which ``model_dump_json()`` does not give because
a set field serialises in iteration order. Comparisons and hashes of model content go through it;
reading a model back still goes through ``parse_event`` and the field aliases above.
"""

from collections.abc import Mapping, Sequence, Set
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Annotated, Any, cast

from pydantic import AfterValidator, BaseModel, TypeAdapter

from chatagent.domain.ids import (
    ArgsHash,
    ChatId,
    EventId,
    MessageId,
    ModelCallId,
    PostKey,
    RequestId,
    Revision,
    Seq,
    UserId,
    WorkerId,
    make_args_hash,
    make_chat_id,
    make_event_id,
    make_message_id,
    make_model_call_id,
    make_post_key,
    make_request_id,
    make_revision,
    make_seq,
    make_user_id,
    make_worker_id,
)

__all__ = [
    "CANONICAL_TIMESTAMP_PRECISION",
    "CANONICAL_TIMESTAMP_SUFFIX",
    "UTC_OFFSET",
    "ArgsHashField",
    "ChatIdField",
    "EventIdField",
    "MessageIdField",
    "ModelCallIdField",
    "PostKeyField",
    "RequestIdField",
    "RevisionField",
    "SeqField",
    "UserIdField",
    "UtcDatetime",
    "WorkerIdField",
    "canonical_json",
    "evolve",
    "validated_utc_datetime",
]

UTC_OFFSET = timedelta(0)

CANONICAL_TIMESTAMP_PRECISION = "microseconds"

CANONICAL_TIMESTAMP_SUFFIX = "Z"

_POSITIVE_INFINITY = float("inf")

_NEGATIVE_INFINITY = float("-inf")

_NEGATIVE_ZERO_TEXT = "-0.0"

_POSITIVE_ZERO_TEXT = "0.0"

_STRING_ADAPTER: TypeAdapter[str] = TypeAdapter(str)


def validated_utc_datetime(value: datetime) -> datetime:
    """Return the value when it is an aware UTC datetime.

    Args:
        value: The candidate timestamp.

    Returns:
        The value, unchanged.

    Raises:
        ValueError: If the value is naive or carries an offset other than UTC.
    """
    value_offset = value.utcoffset()

    if value_offset is None:
        naive_message = "datetime must be timezone-aware and in UTC, got a naive value"

        raise ValueError(naive_message)

    if value_offset != UTC_OFFSET:
        offset_message = f"datetime must be in UTC, got offset {value_offset}"

        raise ValueError(offset_message)

    return value


ChatIdField = Annotated[ChatId, AfterValidator(make_chat_id)]

RequestIdField = Annotated[RequestId, AfterValidator(make_request_id)]

MessageIdField = Annotated[MessageId, AfterValidator(make_message_id)]

UserIdField = Annotated[UserId, AfterValidator(make_user_id)]

EventIdField = Annotated[EventId, AfterValidator(make_event_id)]

WorkerIdField = Annotated[WorkerId, AfterValidator(make_worker_id)]

ModelCallIdField = Annotated[ModelCallId, AfterValidator(make_model_call_id)]

PostKeyField = Annotated[PostKey, AfterValidator(make_post_key)]

ArgsHashField = Annotated[ArgsHash, AfterValidator(make_args_hash)]

SeqField = Annotated[Seq, AfterValidator(make_seq)]

RevisionField = Annotated[Revision, AfterValidator(make_revision)]

UtcDatetime = Annotated[datetime, AfterValidator(validated_utc_datetime)]


def evolve[M: BaseModel](model: M, /, **changes: Any) -> M:
    """Return a copy of a model with the given fields replaced, rebuilt through validation.

    ``model_copy(update=...)`` writes the new values straight into the copy, so neither the field
    aliases above nor any model validator ever sees them. This dumps the model, overlays the
    changes and validates the result, so every validator runs again on the new value.

    The first parameter is positional-only, and the slash is load-bearing: a model carrying a field
    named ``model`` would otherwise collide with it. ``ModelRequest`` has exactly that field, and
    without the slash ``evolve(request, model="other")`` raises ``TypeError: evolve() got multiple
    values for argument 'model'``. Since ``model_copy(update=...)`` is banned under ``src/``, there
    would then be no sanctioned way to change that field at all.

    Args:
        model: The model to rebuild.
        **changes: The field values to overlay on the model's current fields.

    Returns:
        A new model of the same type, carrying the changes and fully validated.

    Raises:
        pydantic.ValidationError: If the model with the changes applied fails validation.
    """
    payload = model.model_dump()

    payload.update(changes)

    model_type = type(model)

    evolved_model = model_type.model_validate(payload)

    return evolved_model


def _canonical_string(value: str) -> str:
    """Return one JSON string literal, escaped the way pydantic's own serialiser escapes it.

    The escaping is borrowed rather than written here: the same serialiser that writes every
    stored event writes these quotes, so a canonical rendering and a stored payload cannot
    disagree about what a backslash or a control character looks like.

    Args:
        value: The text to quote and escape.

    Returns:
        The JSON text of the string, including its surrounding quotes.
    """
    dumped_bytes = _STRING_ADAPTER.dump_json(value)

    dumped_text = dumped_bytes.decode()

    return dumped_text


def _canonical_timestamp(value: datetime) -> str:
    """Return one timestamp in the single format canonical JSON uses.

    The format is ``YYYY-MM-DDTHH:MM:SS.ffffffZ``: converted to UTC, always six fractional
    digits, and ``Z`` rather than ``+00:00``. The fractional digits are always written because
    pydantic drops them when they are zero, which makes the same instant two different strings
    depending on its microseconds. ``Z`` is written because an offset of zero can be spelled
    several ways and zone identity is already lost on a round trip, so one spelling of one
    offset is all a canonical form can carry.

    Args:
        value: The timestamp to format, which must be timezone-aware.

    Returns:
        The timestamp's canonical text, without quotes.

    Raises:
        ValueError: If the value is naive, because a naive timestamp means whatever the zone of
            the process reading it happens to be, which is the opposite of stable.
    """
    value_offset = value.utcoffset()

    if value_offset is None:
        naive_message = "canonical_json needs an aware datetime, got a naive value"

        raise ValueError(naive_message)

    utc_value = value.astimezone(UTC)

    naive_utc_value = utc_value.replace(tzinfo=None)

    timestamp_text = naive_utc_value.isoformat(timespec=CANONICAL_TIMESTAMP_PRECISION)

    canonical_text = timestamp_text + CANONICAL_TIMESTAMP_SUFFIX

    return canonical_text


def _canonical_float(value: float) -> str:
    """Return one finite float's canonical JSON text.

    A negative zero is written as a positive one. ``-0.0 == 0.0`` is True, so two models that
    differ only there are **equal** models, and ``repr`` spells them differently, which would
    give one model value two canonical texts and two different hashes.

    Args:
        value: The number to render.

    Returns:
        The number's shortest text that reads back as the same float, with one spelling of zero.

    Raises:
        ValueError: If the value is a NaN or an infinity, neither of which JSON can hold.
    """
    is_not_a_number = value != value

    is_positive_infinity = value == _POSITIVE_INFINITY

    is_negative_infinity = value == _NEGATIVE_INFINITY

    if is_not_a_number or is_positive_infinity or is_negative_infinity:
        unrepresentable_message = f"canonical_json needs a finite float, got {value!r}"

        raise ValueError(unrepresentable_message)

    float_text = repr(value)

    value_is_negative_zero = float_text == _NEGATIVE_ZERO_TEXT

    if value_is_negative_zero:
        positive_zero_text = _POSITIVE_ZERO_TEXT

        return positive_zero_text

    return float_text


def _canonical_mapping(value: Mapping[object, object]) -> str:
    """Return one mapping's canonical JSON object text, with its keys in sorted order.

    Args:
        value: The mapping to render, whose keys must all be strings.

    Returns:
        The object's canonical JSON text.

    Raises:
        ValueError: If any key is not a string, since a non-string key has no JSON spelling and
            no obvious order.
    """
    key_texts: list[str] = []

    for one_key in value:
        if not isinstance(one_key, str):
            key_type_name = type(one_key).__name__

            key_message = f"canonical_json needs string object keys, got a {key_type_name}"

            raise ValueError(key_message)

        key_texts.append(one_key)

    sorted_key_texts = sorted(key_texts)

    member_texts: list[str] = []

    for one_key_text in sorted_key_texts:
        quoted_key = _canonical_string(one_key_text)

        rendered_value = _canonical_render(value[one_key_text])

        member_texts.append(quoted_key + ":" + rendered_value)

    joined_members = ",".join(member_texts)

    object_text = "{" + joined_members + "}"

    return object_text


def _canonical_set(value: Set[object]) -> str:
    """Return one set's canonical JSON array text, with its elements in sorted order.

    A set has no order of its own, so JSON's array is the only shape available and the order has
    to be imposed. Each element is rendered first and the rendered texts are sorted, which gives
    one order for a set of anything renderable, not only for a set of strings.

    Args:
        value: The set or frozenset to render.

    Returns:
        The array's canonical JSON text.
    """
    element_texts: list[str] = []

    for one_element in value:
        rendered_element = _canonical_render(one_element)

        element_texts.append(rendered_element)

    sorted_element_texts = sorted(element_texts)

    joined_elements = ",".join(sorted_element_texts)

    array_text = "[" + joined_elements + "]"

    return array_text


def _canonical_sequence(value: Sequence[object]) -> str:
    """Return one sequence's canonical JSON array text, keeping its own order.

    Args:
        value: The list or tuple to render.

    Returns:
        The array's canonical JSON text, in the sequence's order, which is part of its value.
    """
    item_texts: list[str] = []

    for one_item in value:
        rendered_item = _canonical_render(one_item)

        item_texts.append(rendered_item)

    joined_items = ",".join(item_texts)

    array_text = "[" + joined_items + "]"

    return array_text


def _canonical_render(value: object) -> str:
    """Return the canonical JSON text of one value taken from a dumped model.

    The order of the checks matters. An enum member is tested first because a ``StrEnum`` member
    is also a string and an ``IntEnum`` member is also an integer, so a later test would catch it
    and render the member instead of its value. ``bool`` is tested before ``int`` for the same
    reason. ``str`` and ``bytes`` are tested before the sequence check, which would otherwise
    walk them one element at a time.

    Args:
        value: A value from ``model_dump()``: ``None``, a bool, an int, a float, a string, a
            datetime, an enum member, a mapping, a set or a sequence.

    Returns:
        The value's canonical JSON text.

    Raises:
        ValueError: If the value is of a type this canonical form has no fixed rendering for,
            which includes ``bytes``, a bare ``date`` and any object a future field might add.
    """
    if value is None:
        null_text = "null"

        return null_text

    if isinstance(value, Enum):
        member_text = _canonical_render(value.value)

        return member_text

    if isinstance(value, bool):
        if value:
            true_text = "true"

            return true_text

        false_text = "false"

        return false_text

    if isinstance(value, int):
        integer_text = str(value)

        return integer_text

    if isinstance(value, float):
        float_text = _canonical_float(value)

        return float_text

    if isinstance(value, str):
        string_text = _canonical_string(value)

        return string_text

    if isinstance(value, bytes | bytearray):
        bytes_message = "canonical_json has no fixed rendering for bytes"

        raise ValueError(bytes_message)

    if isinstance(value, datetime):
        timestamp_text = _canonical_timestamp(value)

        quoted_timestamp = _canonical_string(timestamp_text)

        return quoted_timestamp

    if isinstance(value, Mapping):
        mapping_value = cast(Mapping[object, object], value)

        object_text = _canonical_mapping(mapping_value)

        return object_text

    if isinstance(value, Set):
        set_value = cast(Set[object], value)

        set_text = _canonical_set(set_value)

        return set_text

    if isinstance(value, Sequence):
        sequence_value = cast(Sequence[object], value)

        sequence_text = _canonical_sequence(sequence_value)

        return sequence_text

    unsupported_type_name = type(value).__name__

    unsupported_message = f"canonical_json has no fixed rendering for a {unsupported_type_name}"

    raise ValueError(unsupported_message)


def canonical_json(model: BaseModel) -> str:
    """Return one model's canonical JSON text, which two processes agree on byte for byte.

    ``model_dump_json()`` is not canonical. A ``frozenset`` field such as ``Request.depends_on``
    is serialised in iteration order, so two **equal** models can dump different bytes, which
    part 1.5 reproduced. A UTC timestamp can also be spelled several ways, and pydantic drops the
    fractional digits when they are zero.

    This renders the dumped model instead, so sorting the keys is only part of it:

    - object keys are sorted by their own text, and so are nested objects' keys;
    - every set and frozenset is rendered as an array whose elements are sorted by their
      rendered text, which is what makes two equal models equal here;
    - lists and tuples keep their order, because for them the order is part of the value;
    - a negative zero is written as a positive one, because the two are equal floats and so two
      models that differ only there are equal models;
    - every timestamp is converted to UTC and written as ``YYYY-MM-DDTHH:MM:SS.ffffffZ``;
    - there is no whitespace anywhere, so no separator choice can differ.

    Use it for any comparison or hash of a model's content. Use ``dump_event`` and
    ``parse_event`` for anything that has to be read back, because this form is written to be
    compared, not parsed.

    Args:
        model: The model to render.

    Returns:
        The model's canonical JSON text.

    Raises:
        ValueError: If the dumped model holds a naive datetime, a non-finite float, a non-string
            object key, or a value this canonical form has no fixed rendering for.
    """
    payload = model.model_dump()

    canonical_text = _canonical_render(payload)

    return canonical_text
