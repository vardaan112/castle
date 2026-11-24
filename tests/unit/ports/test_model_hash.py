"""What ``request_hash`` promises: one hash per request content, in every process, for every field.

A recording is keyed by this hash, so three separate claims have to hold and each one is tested
here rather than assumed.

The hash is **pinned**: one fixed request has one fixed digest, written out below. A change to
``canonical_json``, to a field's name or to the order pydantic dumps fields in moves it, and the
golden digest is what makes that a failing test instead of a recording nobody can replay.

The hash is **stable across processes**. ``PYTHONHASHSEED`` randomises ``hash()`` and with it the
iteration order of sets and dicts, so a canonical rendering that leans on either would give one
request two digests in two runs. One subprocess under a seed the parent is not using recomputes
the same digest, and the same subprocess reports ``hash()`` of a fixed string so the test can
prove the seed really differed rather than assuming it.

The hash is **total over the request**: every field is part of it. That is a property, and the
property is written to fail loudly rather than quietly: each mutation is built to be a guaranteed
difference, the test asserts the mutated request really is a different request before it asserts
anything about digests, and a separate test holds the mutation list to ``ModelRequest``'s own field
set so a ninth field cannot arrive unmutated.
"""

import os
import pathlib
import subprocess
import sys
from typing import Any

from hypothesis import given
from pydantic import JsonValue

from chatagent.domain.fields import canonical_json, evolve
from chatagent.ports.model import ModelRequest, request_hash
from tests.builders import (
    make_model_message,
    make_model_request,
    make_named_tool_choice,
    make_text_block,
    make_tool_result_block,
    make_tool_spec,
    make_tool_use_block,
)
from tests.strategies import MODEL_REQUESTS

GOLDEN_REQUEST_HASH = "f10c003fdcb92dbd8423e19bd7e3f54b856b08acea42f05ee39676c88b76baa1"

SHA256_HEX_LENGTH = 64

LOWERCASE_HEX_CHARACTERS = "0123456789abcdef"

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

PRIMARY_CHILD_HASH_SEED = "4242424242"

FALLBACK_CHILD_HASH_SEED = "1"

CHILD_PROBE_TEXT = "castle"

CHILD_TIMEOUT_SECONDS = 120

CHILD_SCRIPT = (
    "import os\n"
    "from chatagent.ports.model import request_hash\n"
    "from tests.unit.ports.test_model_hash import CHILD_PROBE_TEXT, golden_request\n"
    "print(os.environ.get('PYTHONHASHSEED', 'unset'))\n"
    "print(request_hash(golden_request()))\n"
    "print(hash(CHILD_PROBE_TEXT))\n"
)

TEMPERATURE_STEP = 0.25

TEMPERATURE_MIDPOINT = 0.5


def golden_request() -> ModelRequest:
    """Return the one fixed request the golden digest was computed from.

    Every field carries a value, the conversation holds all three content block types, and the
    tool's input schema is a nested object, so the digest depends on the whole of the request
    rather than on the handful of fields a smaller fixture would reach.

    Returns:
        The fixed request.
    """
    question_block = make_text_block(text="what is NVDA doing today?")

    question_message = make_model_message(role="user", content=(question_block,))

    quote_arguments: JsonValue = {"ticker": "NVDA", "fields": ["last", "change"]}

    tool_use_block = make_tool_use_block(id="toolu_01", name="quote", input=quote_arguments)

    tool_use_message = make_model_message(role="assistant", content=(tool_use_block,))

    tool_result_block = make_tool_result_block(
        tool_use_id="toolu_01", content="NVDA 915.20 +1.4%", is_error=False
    )

    tool_result_message = make_model_message(role="user", content=(tool_result_block,))

    quote_schema: JsonValue = {
        "type": "object",
        "properties": {"ticker": {"type": "string"}},
        "required": ["ticker"],
    }

    quote_tool = make_tool_spec(
        name="quote",
        description="one quote for one ticker",
        input_schema=quote_schema,
        strict=True,
    )

    request = make_model_request(
        purpose="worker",
        model="claude-opus-5",
        system="answer in one line",
        messages=(question_message, tool_use_message, tool_result_message),
        tools=(quote_tool,),
        tool_choice="auto",
        max_tokens=1024,
        temperature=0.0,
    )

    return request


def test_the_golden_request_digest_is_pinned() -> None:
    """One fixed request has one fixed digest, so nothing may move it unnoticed.

    A recording made by an earlier build is keyed by these digests. If the rendering changes, every
    stored recording stops matching the requests it was recorded from, and the replay turns into a
    wall of misses rather than one failing test. This is that one failing test.
    """
    computed_hash = request_hash(golden_request())

    assert computed_hash == GOLDEN_REQUEST_HASH


def test_a_request_digest_is_lowercase_sha256_hex() -> None:
    """The digest is text a filename and a log line can both carry without escaping."""
    computed_hash = request_hash(golden_request())

    assert len(computed_hash) == SHA256_HEX_LENGTH

    for one_character in computed_hash:
        assert one_character in LOWERCASE_HEX_CHARACTERS


def child_hash_seed() -> str:
    """Return a hash seed for the subprocess that the parent is certainly not using.

    Returns:
        The seed to put in the child's environment.
    """
    parent_seed = os.environ.get("PYTHONHASHSEED")

    if parent_seed == PRIMARY_CHILD_HASH_SEED:
        return FALLBACK_CHILD_HASH_SEED

    return PRIMARY_CHILD_HASH_SEED


def child_environment(hash_seed: str) -> dict[str, str]:
    """Return the environment one child runs under.

    ``PYTHONPATH`` is the repository root so the child can import ``tests``; the bytecode cache is
    off because a cached module from a sibling run is exactly the kind of stale artifact that fakes
    a passing cross-process check; and pytest-cov's subprocess hooks are dropped so the child does
    not write a second coverage data file beside the one the gate reads.

    Args:
        hash_seed: The value of ``PYTHONHASHSEED`` the child must run under.

    Returns:
        The child's whole environment.
    """
    environment: dict[str, str] = {}

    for one_name in os.environ:
        if one_name.startswith("COV_CORE"):
            continue

        environment[one_name] = os.environ[one_name]

    environment["PYTHONHASHSEED"] = hash_seed

    environment["PYTHONPATH"] = str(REPO_ROOT)

    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    return environment


def test_the_golden_digest_is_the_same_under_a_different_hash_seed() -> None:
    """A second process under another hash seed computes the same digest.

    This is the test that says the hash is a property of the request and not of the interpreter.
    Hash randomisation moves ``hash()`` and with it the iteration order of every set and dict, so
    a rendering that walked a set in iteration order would give two digests here and a rendering
    that sorts gives one.

    The seed check is the part that makes the assertion mean something. The child reports the seed
    it ran under, which has to be the one it was handed, and it reports ``hash()`` of a fixed
    string, which has to differ from the parent's: without that, a child that quietly inherited
    the parent's seed would agree about the digest and prove nothing at all.
    """
    hash_seed = child_hash_seed()

    environment = child_environment(hash_seed)

    completed = subprocess.run(
        [sys.executable, "-c", CHILD_SCRIPT],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env=environment,
        timeout=CHILD_TIMEOUT_SECONDS,
    )

    reported_lines = completed.stdout.split()

    assert len(reported_lines) == 3

    reported_seed = reported_lines[0]

    reported_digest = reported_lines[1]

    reported_probe_hash = reported_lines[2]

    assert reported_seed == hash_seed

    parent_probe_hash = str(hash(CHILD_PROBE_TEXT))

    assert reported_probe_hash != parent_probe_hash

    assert reported_digest == GOLDEN_REQUEST_HASH

    assert reported_digest == request_hash(golden_request())


def different_purpose(purpose: str) -> str:
    """Return a purpose that is not the one given.

    Args:
        purpose: The request's current purpose.

    Returns:
        Another member of the purpose set.
    """
    if purpose == "intake":
        return "worker"

    return "intake"


def different_tool_choice(tool_choice: object) -> Any:
    """Return a tool choice that is not the one given.

    Args:
        tool_choice: The request's current choice, bare or named.

    Returns:
        A different choice, which is a bare one unless the current choice is already that bare one.
    """
    if tool_choice == "auto":
        return "any"

    return "auto"


def different_temperature(temperature: float) -> float:
    """Return a temperature inside the allowed range that is not the one given.

    A step is added below the midpoint and taken away above it, so the result is always inside
    ``[0.0, 1.0]`` and always a different number: a mutation that landed outside the range would
    raise instead of changing the hash, and one that landed on the same number would make the
    property pass while testing nothing.

    Args:
        temperature: The request's current temperature.

    Returns:
        A different temperature in range.
    """
    if temperature <= TEMPERATURE_MIDPOINT:
        raised_temperature = temperature + TEMPERATURE_STEP

        return raised_temperature

    lowered_temperature = temperature - TEMPERATURE_STEP

    return lowered_temperature


def extra_message_tuple(request: ModelRequest) -> Any:
    """Return the request's messages with one more on the end.

    Args:
        request: The request to lengthen.

    Returns:
        A longer tuple of messages, which is always a different value.
    """
    added_block = make_text_block(text="and what about AMD?")

    added_message = make_model_message(role="user", content=(added_block,))

    lengthened = (*request.messages, added_message)

    return lengthened


def extra_tool_tuple(request: ModelRequest) -> Any:
    """Return the request's tools with one more on the end.

    Args:
        request: The request to lengthen.

    Returns:
        A longer tuple of tools, which is always a different value.
    """
    added_schema: JsonValue = {"type": "object"}

    added_tool = make_tool_spec(
        name="news", description="recent headlines", input_schema=added_schema, strict=False
    )

    lengthened = (*request.tools, added_tool)

    return lengthened


def request_with_field_replaced(
    request: ModelRequest, field_name: str, new_value: Any
) -> ModelRequest:
    """Return the request with one field replaced, rebuilt through the builder and revalidated.

    ``evolve`` is the sanctioned way to change a model, and it cannot be used for this one:
    ``evolve(model, **changes)`` takes the model as a keyword-eligible parameter called ``model``,
    and ``ModelRequest`` has a field called ``model`` too, so ``evolve(request, model=...)``
    raises ``TypeError: got multiple values for argument 'model'``. Going through the builder has
    no such collision, keeps the field list in ``tests/builders.py`` where the conventions put it,
    and still revalidates every field because the builder calls the model's own constructor.

    Args:
        request: The request to rebuild.
        field_name: The one field to replace.
        new_value: What to put there.

    Returns:
        A fully validated request carrying the change.
    """
    arguments: dict[str, Any] = request.model_dump()

    arguments[field_name] = new_value

    rebuilt_request = make_model_request(**arguments)

    return rebuilt_request


def single_field_mutations(request: ModelRequest) -> list[tuple[str, Any]]:
    """Return one guaranteed-different replacement value for every field of a request.

    Every entry is built so that the new value cannot equal the old one whatever was drawn: a
    different member of a closed set, a longer string, a longer tuple, one more token, a
    temperature a step away. Nothing here is drawn independently and hoped to differ, because a
    mutation that happens to reproduce the original value is a property that passes without
    testing anything, and ``temperature`` is the field that does it: a strategy that always drew
    ``0.0`` would mutate it to ``0.0``.

    Args:
        request: The request to mutate.

    Returns:
        One ``(field name, new value)`` pair per field of ``ModelRequest``.
    """
    mutations: list[tuple[str, Any]] = []

    mutations.append(("purpose", different_purpose(request.purpose)))

    mutations.append(("model", request.model + "-mutated"))

    mutations.append(("system", request.system + " and be terse"))

    mutations.append(("messages", extra_message_tuple(request)))

    mutations.append(("tools", extra_tool_tuple(request)))

    mutations.append(("tool_choice", different_tool_choice(request.tool_choice)))

    mutations.append(("max_tokens", request.max_tokens + 1))

    mutations.append(("temperature", different_temperature(request.temperature)))

    return mutations


@given(MODEL_REQUESTS)
def test_changing_any_one_field_changes_the_digest(request: ModelRequest) -> None:
    """Every field of a request is part of its hash, one field at a time.

    Each field is mutated on its own and the mutated request is first asserted to be a *different*
    request. That assertion is the point: if a mutation silently reproduced the original value,
    the digest comparison below would be a value compared with itself and would pass while
    covering nothing.
    """
    base_hash = request_hash(request)

    mutations = single_field_mutations(request)

    for one_mutation in mutations:
        field_name = one_mutation[0]

        new_value = one_mutation[1]

        mutated_request = request_with_field_replaced(request, field_name, new_value)

        assert mutated_request != request, field_name

        mutated_hash = request_hash(mutated_request)

        assert mutated_hash != base_hash, field_name


def test_the_mutation_list_covers_every_field_of_a_request() -> None:
    """A ninth field on ``ModelRequest`` fails here rather than going unhashed and unnoticed.

    The property above can only cover the fields the list names. Reading the field set off the
    model is what stops a new field from being added to the request, left out of the list, and
    never tested.
    """
    mutations = single_field_mutations(golden_request())

    mutated_names: set[str] = set()

    for one_mutation in mutations:
        mutated_names.add(one_mutation[0])

    declared_names: set[str] = set()

    for one_name in ModelRequest.model_fields:
        declared_names.add(one_name)

    assert mutated_names == declared_names


def request_with_schema(schema: JsonValue) -> ModelRequest:
    """Return a fixed request whose one tool carries the given input schema.

    Args:
        schema: The tool's input schema, as arbitrary JSON.

    Returns:
        The request, identical in every other field.
    """
    one_block = make_text_block(text="schema order must not matter")

    one_message = make_model_message(role="user", content=(one_block,))

    one_tool = make_tool_spec(name="quote", description="a quote", input_schema=schema, strict=True)

    request = make_model_request(
        purpose="worker",
        model="claude-opus-5",
        system="answer briefly",
        messages=(one_message,),
        tools=(one_tool,),
        tool_choice="auto",
        max_tokens=256,
        temperature=0.0,
    )

    return request


def test_nested_json_object_keys_are_sorted_at_every_depth() -> None:
    """Key order must not matter however deep in a tool's schema it is.

    ``tests/unit/ports/test_port_errors.py`` already pins the one-level case. This is the case
    that would survive a rendering that sorted only the top level: objects three levels down, and
    objects inside an array, built in opposite key order.
    """
    ascending: JsonValue = {
        "alpha": {"inner": {"first": 1, "second": 2}},
        "beta": [{"left": "l", "right": "r"}],
    }

    descending: JsonValue = {
        "beta": [{"right": "r", "left": "l"}],
        "alpha": {"inner": {"second": 2, "first": 1}},
    }

    first = request_with_schema(ascending)

    second = request_with_schema(descending)

    assert first == second

    assert canonical_json(first) == canonical_json(second)

    assert request_hash(first) == request_hash(second)


def test_tool_argument_key_order_does_not_change_the_digest() -> None:
    """A tool call the model made is arbitrary JSON too, and it is hashed the same way."""
    ascending: JsonValue = {"fields": ["last"], "ticker": "NVDA"}

    descending: JsonValue = {"ticker": "NVDA", "fields": ["last"]}

    first_block = make_tool_use_block(id="toolu_01", name="quote", input=ascending)

    second_block = make_tool_use_block(id="toolu_01", name="quote", input=descending)

    first_message = make_model_message(role="assistant", content=(first_block,))

    second_message = make_model_message(role="assistant", content=(second_block,))

    assert first_message == second_message

    assert canonical_json(first_message) == canonical_json(second_message)


def test_a_named_tool_choice_changes_the_digest_against_a_bare_one() -> None:
    """The two arms of the tool choice union are different requests, so different digests."""
    bare_request = golden_request()

    named_choice = make_named_tool_choice(tool="quote")

    named_request = evolve(bare_request, tool_choice=named_choice)

    assert named_request != bare_request

    assert request_hash(named_request) != request_hash(bare_request)


def test_two_equal_requests_whose_json_numbers_differ_in_type_hash_differently() -> None:
    """A known limit of the hash, pinned so it is a documented fact rather than a surprise.

    ``1`` and ``1.0`` are equal in Python, so these two requests are **equal** models, and JSON
    spells them differently, so canonical rendering gives them different digests. The same holds
    for ``True`` and ``1``. It is confined to ``JsonValue``, the one JSON-shaped field in the
    codebase, and it is a limit rather than a defect: the wire format keeps the two apart, so a
    recording replays against the request it was recorded from, and it is only a caller that
    builds the *same* schema two ways in two runs that would see a miss.

    If a later part decides the hash must follow Python equality here, this test is the one to
    delete, with a reason.
    """
    integer_schema: JsonValue = {"limit": 1}

    float_schema: JsonValue = {"limit": 1.0}

    integer_request = request_with_schema(integer_schema)

    float_request = request_with_schema(float_schema)

    assert integer_request == float_request

    assert request_hash(integer_request) != request_hash(float_request)

    true_schema: JsonValue = {"limit": True}

    one_schema: JsonValue = {"limit": 1}

    true_request = request_with_schema(true_schema)

    one_request = request_with_schema(one_schema)

    assert true_request == one_request

    assert request_hash(true_request) != request_hash(one_request)
