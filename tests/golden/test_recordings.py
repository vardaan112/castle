"""The live recordings: that they replay, and that they carry no secret.

A recording is a file somebody will commit and share, so the first thing to hold is that nothing in
it is a key. That is true by construction here, because a `RecordedCall` holds a port-level
`ModelRequest` and never an HTTP header, but "true by construction" is the kind of claim that stops
being true when somebody adds a field, so it is asserted rather than argued.

The second thing is that the recordings replay. A recording that cannot be read back is a 200KB
file pretending to be a regression test.
"""

import pathlib

import pytest

from chatagent.adapters.model_recorded import RecordedModel, load_recorded_calls
from chatagent.ports.model import ModelRequest

RAW_DIRECTORY = pathlib.Path("tests/golden_sessions/raw")

WORKER_RECORDING = RAW_DIRECTORY / "worker-calibration.jsonl"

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
