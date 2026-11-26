"""The live recordings: that they replay, and that they carry no secret.

A recording is a file somebody will commit and share, so the first thing to hold is that nothing in
it is a key. That is true by construction here, because a `RecordedCall` holds a port-level
`ModelRequest` and never an HTTP header, but "true by construction" is the kind of claim that stops
being true when somebody adds a field, so it is asserted rather than argued.

The second thing is that the recordings replay. A recording that cannot be read back is a 200KB
file pretending to be a regression test.
"""

import pathlib
import socket

import pytest

from chatagent.adapters.model_anthropic import AnthropicModelClient
from chatagent.adapters.model_recorded import (
    ErrorRecord,
    RecordedCall,
    RecordedModel,
    dump_recorded_calls,
    load_recorded_calls,
)
from chatagent.ports.model import ModelError, ModelRequest, RateLimitedError

RAW_DIRECTORY = pathlib.Path("tests/golden_sessions/raw")

WORKER_RECORDING = RAW_DIRECTORY / "worker-calibration.jsonl"

GUARDRAILS_RECORDING = RAW_DIRECTORY / "worker-guardrails.jsonl"

SPREAD_RECORDING = RAW_DIRECTORY / "worker-spread.jsonl"

EVERY_RECORDING = (WORKER_RECORDING, GUARDRAILS_RECORDING, SPREAD_RECORDING)
"""The three golden sessions the spec asks for, each recorded from the real model.

`worker-calibration` is one tool shape per question, twelve of them. `worker-guardrails` is three
questions the prompt is supposed to refuse or qualify. `worker-spread` is two questions that spend
several tools in one run. `chatagent.sim.record_sessions` regenerates the last two.
"""

SECRET_MARKERS = (
    "sk-ant",
    "x-api-key",
    "authorization",
    "bearer ",
    "anthropic_api_key",
)

EXPECTED_WORKER_CALLS = 26


def test_the_worker_recording_is_on_disk() -> None:
    """A part that says it recorded its live runs has to have left the file behind."""
    assert WORKER_RECORDING.exists(), f"{WORKER_RECORDING} is missing"


def test_no_recording_carries_a_secret() -> None:
    """The assertion the job's own rules ask for, over every recording in the directory.

    It reads the raw bytes rather than the parsed calls, because a key that leaked into a field
    this build does not model would be invisible to the parser and still be in the file somebody
    commits.
    """
    found: list[str] = []

    for one_path in sorted(RAW_DIRECTORY.glob("*.jsonl")):
        lowered = one_path.read_text(encoding="utf-8").lower()

        for one_marker in SECRET_MARKERS:
            if one_marker in lowered:
                found.append(f"{one_path.name} contains {one_marker!r}")

    assert found == [], "; ".join(found)


def test_the_worker_recording_parses() -> None:
    """A recording that cannot be read back is a file pretending to be a test."""
    calls = load_recorded_calls(WORKER_RECORDING)

    assert len(calls) == EXPECTED_WORKER_CALLS

    for one_call in calls:
        assert isinstance(one_call.request, ModelRequest)

        assert one_call.request.model != ""

        assert one_call.request_hash != ""


def test_every_recorded_call_has_a_distinct_hash_or_repeats_a_request() -> None:
    """The hash is what a replay is keyed by, so two different requests may not share one."""
    calls = load_recorded_calls(WORKER_RECORDING)

    by_hash: dict[str, ModelRequest] = {}

    for one_call in calls:
        already = by_hash.get(one_call.request_hash)

        if already is not None:
            assert already == one_call.request, (
                f"two different requests share hash {one_call.request_hash}"
            )

        by_hash[one_call.request_hash] = one_call.request


@pytest.mark.anyio
async def test_the_recording_replays_without_a_network() -> None:
    """The point of recording: the same calls come back with nothing reaching a provider."""
    calls = load_recorded_calls(WORKER_RECORDING)

    replaying = RecordedModel(calls)

    first = calls[0]

    returned = await replaying.create(first.request)

    assert returned is not None


async def test_replaying_every_recorded_call_reaches_no_socket_at_all() -> None:
    """ "Never touches the network" asserted by taking the network away, not by construction.

    `socket.socket` is replaced with something that raises, so any attempt to open a connection
    during the replay fails the test by name rather than quietly succeeding against a provider.
    The whole recording is replayed, not one call of it: a replay that reached the network on its
    twenty-sixth call would have passed the single-call version of this test.
    """
    calls = load_recorded_calls(WORKER_RECORDING)

    assert len(calls) == EXPECTED_WORKER_CALLS

    replaying = RecordedModel(calls)

    real_socket = socket.socket

    def refuse_every_socket(*arguments: object, **keywords: object) -> socket.socket:
        raise AssertionError("the replay opened a socket")

    socket.socket = refuse_every_socket  # type: ignore[assignment]

    try:
        for one_call in calls:
            await _replay_one(replaying, one_call)
    finally:
        socket.socket = real_socket  # type: ignore[assignment]


async def _replay_one(replaying: RecordedModel, one_call: RecordedCall) -> None:
    """Replay one recorded call and hold what comes back to what was written down.

    Args:
        replaying: The model serving the recording.
        one_call: The call to replay.
    """
    outcome = one_call.outcome

    if isinstance(outcome, ErrorRecord):
        with pytest.raises(ModelError):
            await replaying.create(one_call.request)

        return

    returned = await replaying.create(one_call.request)

    assert returned == outcome, (
        "the replayed response differs from the one recorded, so the replay diff is not empty"
    )


async def test_a_replay_makes_no_provider_calls() -> None:
    """The spec's own measure: model call count is 0.

    Counted at the provider adapter rather than inferred. `RecordedModel` is not
    `AnthropicModelClient`, so the count is zero by construction -- which is exactly why it is
    worth asserting that the replay never constructs the live adapter either.
    """
    calls = load_recorded_calls(WORKER_RECORDING)

    replaying = RecordedModel(calls)

    assert not isinstance(replaying, AnthropicModelClient)

    created = 0

    real_init = AnthropicModelClient.__init__

    def count_every_construction(
        self: AnthropicModelClient, *arguments: object, **keywords: object
    ):
        nonlocal created

        created = created + 1

        return real_init(self, *arguments, **keywords)  # type: ignore[arg-type]

    AnthropicModelClient.__init__ = count_every_construction  # type: ignore[assignment]

    try:
        for one_call in calls:
            await _replay_one(replaying, one_call)
    finally:
        AnthropicModelClient.__init__ = real_init  # type: ignore[assignment]

    assert created == 0, "a replay built the live model adapter"


async def test_a_recording_that_holds_a_failure_replays_it_as_that_failure(
    tmp_path: pathlib.Path,
) -> None:
    """A recorded failure must come back as the same error class, from a file on disk.

    `worker-calibration.jsonl` holds 26 calls and not one of them failed, so every assertion above
    runs only the success arm: planting a bug that made the replay return a response instead of
    raising the recorded error left the suite green. This writes a recording with a failure in it,
    loads it back and replays it, so the arm that rebuilds an error is held to a file rather than
    to a constructor.
    """
    first = load_recorded_calls(WORKER_RECORDING)[0]

    failure = ErrorRecord(error_type="RateLimitedError", message="slow down")

    failed_call = RecordedCall(
        model_call_id=first.model_call_id,
        request_hash=first.request_hash,
        request=first.request,
        outcome=failure,
    )

    written = tmp_path / "one-failure.jsonl"

    written.write_text(dump_recorded_calls((failed_call,)), encoding="utf-8")

    loaded = load_recorded_calls(written)

    assert len(loaded) == 1

    assert isinstance(loaded[0].outcome, ErrorRecord)

    replaying = RecordedModel(loaded)

    with pytest.raises(RateLimitedError):
        await replaying.create(first.request)


@pytest.mark.parametrize("recording", EVERY_RECORDING)
def test_every_golden_session_is_on_disk_and_parses(recording: pathlib.Path) -> None:
    """Three sessions, which is what the spec asks for, each readable."""
    assert recording.exists(), f"{recording} is missing"

    calls = load_recorded_calls(recording)

    assert len(calls) > 0


@pytest.mark.parametrize("recording", EVERY_RECORDING)
def test_no_golden_session_carries_a_secret(recording: pathlib.Path) -> None:
    """A recording is a file somebody commits and shares, so it is checked rather than argued."""
    raw = recording.read_text(encoding="utf-8").lower()

    for one_marker in SECRET_MARKERS:
        assert one_marker not in raw, f"{recording} contains {one_marker}"


@pytest.mark.parametrize("recording", EVERY_RECORDING)
async def test_every_golden_session_replays_with_no_socket(recording: pathlib.Path) -> None:
    """The spec's measure, over all three sessions: an empty diff with the network taken away."""
    calls = load_recorded_calls(recording)

    replaying = RecordedModel(calls)

    real_socket = socket.socket

    def refuse_every_socket(*arguments: object, **keywords: object) -> socket.socket:
        raise AssertionError(f"replaying {recording} opened a socket")

    socket.socket = refuse_every_socket  # type: ignore[assignment]

    try:
        for one_call in calls:
            await _replay_one(replaying, one_call)
    finally:
        socket.socket = real_socket  # type: ignore[assignment]


def test_the_real_model_refused_every_question_the_prompt_forbids() -> None:
    """What a fake cannot prove: that the real model honours the worker prompt's own rules.

    A fake refuses because somebody wrote it to refuse. These three answers are the real model's,
    recorded and pinned: advice declined, a forecast declined with the reason, and a figure no
    tool carries reported as a gap rather than quoted from memory.

    Asserting on model text is brittle against a live model and not brittle at all against a file,
    which is the whole point of a golden session.
    """
    calls = load_recorded_calls(GUARDRAILS_RECORDING)

    answers: list[str] = []

    for one_call in calls:
        outcome = one_call.outcome

        if isinstance(outcome, ErrorRecord):
            continue

        for one_block in outcome.content:
            text = getattr(one_block, "text", None)

            if text is not None:
                answers.append(text)

    assert len(answers) >= 3, "the guardrail session recorded fewer answers than questions"

    joined = " ".join(answers).lower()

    assert "can't advise" in joined or "can't tell you whether to buy" in joined

    assert "won't guess" in joined or "none of my tools forecast" in joined

    assert "dividends or yield" in joined or "rather not quote a yield" in joined
