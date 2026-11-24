"""The error taxonomies the gateway and model ports define.

These are the types part 6.5's retry rules read, so each one is constructed here and its message
checked. A retryable failure and a permanent one have to be different types rather than different
strings, because a caller deciding whether to retry must not be parsing prose.
"""

from pydantic import JsonValue

from chatagent.ports.gateway import (
    GatewayError,
    RejectedSendError,
    TransientSendError,
)
from chatagent.ports.model import (
    BadRequestError,
    ModelError,
    ModelRequest,
    ModelTimeoutError,
    RateLimitedError,
    ServerError,
    request_hash,
)
from tests.builders import (
    make_model_message,
    make_model_request,
    make_text_block,
    make_tool_spec,
)

RETRY_AFTER_SECONDS = 2.5


def test_a_transient_send_error_carries_the_wait_the_platform_asked_for() -> None:
    """A platform that named a delay must have it reachable without parsing the message."""
    raised = TransientSendError(RETRY_AFTER_SECONDS)

    assert raised.retry_after == RETRY_AFTER_SECONDS

    assert str(RETRY_AFTER_SECONDS) in str(raised)


def test_a_transient_send_error_without_guidance_says_so() -> None:
    """No delay is a real answer, not a missing one, so the caller's own backoff decides."""
    raised = TransientSendError()

    assert raised.retry_after is None

    assert "no retry guidance" in str(raised)


def test_a_rejected_send_error_carries_its_reason() -> None:
    """A permanent refusal has to say what the platform objected to, for the log reader."""
    raised = RejectedSendError("reply_to names a message this gateway has not seen")

    assert "reply_to" in raised.reason

    assert "permanently" in str(raised)


def test_both_gateway_failures_share_one_base() -> None:
    """A caller that wants every platform refusal catches one type.

    They do **not** subclass `DomainError`: a platform refusing a post is a fact about the
    platform, not a breach of a chat's own rules, and the two are handled in different places.
    """
    transient = TransientSendError()

    rejected = RejectedSendError("nope")

    assert isinstance(transient, GatewayError)

    assert isinstance(rejected, GatewayError)


def test_a_permanent_rejection_is_not_a_transient_failure() -> None:
    """The two gateway failures are siblings, so neither is caught by the other's except clause.

    Sharing one base is checked above; this is the other half, and it is the half that decides
    behaviour. Part 6.5 retries a ``TransientSendError`` and gives up on a ``RejectedSendError``.
    If either subclassed the other, one ``except`` would swallow the wrong one: a permanent
    rejection would be retried until the attempt budget ran out, which is the single outcome this
    split exists to prevent.
    """
    transient = TransientSendError()

    rejected = RejectedSendError("reply_to names a message this gateway has not seen")

    assert not isinstance(rejected, TransientSendError)

    assert not isinstance(transient, RejectedSendError)


def test_a_rate_limited_error_carries_the_wait_the_provider_asked_for() -> None:
    """The provider's own retry guidance is the best information available, so it is kept."""
    raised = RateLimitedError(RETRY_AFTER_SECONDS)

    assert raised.retry_after == RETRY_AFTER_SECONDS

    assert str(RETRY_AFTER_SECONDS) in str(raised)


def test_a_rate_limited_error_without_guidance_says_so() -> None:
    """A provider that named no delay leaves the decision to the caller's backoff."""
    raised = RateLimitedError()

    assert raised.retry_after is None

    assert "no retry guidance" in str(raised)


def test_every_model_failure_shares_one_base() -> None:
    """The four model failures are distinguishable by type and catchable as one.

    The split is the deliverable: rate limits and server errors are worth retrying, a timeout is
    its own case because the work may still be running, and a bad request never is.
    """
    failures = [
        RateLimitedError(),
        ServerError("upstream fell over"),
        ModelTimeoutError("no answer inside the budget"),
        BadRequestError("tool_choice names an unknown tool"),
    ]

    for one_failure in failures:
        assert isinstance(one_failure, ModelError)

    distinct_types: set[type[ModelError]] = set()

    for one_failure in failures:
        distinct_types.add(type(one_failure))

    assert len(distinct_types) == len(failures)


def test_request_hash_is_the_canonical_rendering_not_the_dump() -> None:
    """Two equal requests must hash alike however their nested JSON was built.

    A recording is keyed by this hash, so it has to depend on the request's content and nothing
    else. ``model_dump_json`` would not do: a set serialises in iteration order, so two equal
    requests could hash differently and a replay would miss a call it had already recorded. This
    pins the nested case too, because a tool's schema is arbitrary JSON whose key order is whatever
    the caller happened to build.
    """
    ascending: JsonValue = {"alpha": {"type": "string"}, "beta": {"type": "string"}}

    descending: JsonValue = {"beta": {"type": "string"}, "alpha": {"type": "string"}}

    first = _request_with_schema(ascending)

    second = _request_with_schema(descending)

    assert first == second

    assert request_hash(first) == request_hash(second)


def _request_with_schema(schema: JsonValue) -> ModelRequest:
    """Return a fixed request carrying one tool whose input schema is the argument.

    Args:
        schema: The tool's input schema, as arbitrary JSON.

    Returns:
        The request, identical in every field but the schema's key order.
    """
    one_block = make_text_block(text="what is NVDA doing?")

    one_message = make_model_message(role="user", content=(one_block,))

    one_tool = make_tool_spec(name="quote", description="a quote", input_schema=schema, strict=True)

    built = make_model_request(
        purpose="worker",
        model="claude-opus-5",
        system="answer briefly",
        messages=(one_message,),
        tools=(one_tool,),
        tool_choice="auto",
        max_tokens=256,
        temperature=0.0,
    )

    return built
