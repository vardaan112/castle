"""The replay CLI's verdict, over a staged copy of one recorded session.

``test_commands_run.py`` proves the three committed sessions replay with no diff. It never proves
the other half: that a recording which no longer plays is caught. These stage one session in a
temporary directory and replay it untouched, with its final answer deliberately corrupted, and
with no golden at all, so that empty diff is known to be a verdict and not a function that cannot
fail. The last call is the one corrupted because its text is never fed back into a later request,
so the request hashes still match and the replay reaches a diff instead of a recording miss.
"""

import asyncio
import pathlib
import shutil

import pytest

from chatagent.adapters.model_recorded import (
    RecordedCall,
    load_recorded_calls,
    save_recorded_calls,
)
from chatagent.cli import replay
from chatagent.domain.fields import evolve
from chatagent.ports.model import ModelResponse, TextBlock
from tests.builders import make_text_block

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

REAL_RAW_DIRECTORY = REPO_ROOT / "tests" / "golden_sessions" / "raw"

REAL_RENDERED_DIRECTORY = REPO_ROOT / "tests" / "golden_sessions"

SESSION_NAME = "worker-spread"

CORRUPTION_MARKER = "corrupted-by-the-test"


def stage_session(
    monkeypatch: pytest.MonkeyPatch, destination: pathlib.Path, with_golden: bool
) -> pathlib.Path:
    """Point the CLI at a temporary copy of one recorded session and return its raw directory.

    Args:
        monkeypatch: The fixture used to redirect the module's two directories.
        destination: The temporary directory to stage into.
        with_golden: Whether to copy the session's rendered golden across too.

    Returns:
        The staged raw directory, so a test can corrupt what is in it.
    """
    raw_directory = destination / "raw"

    raw_directory.mkdir()

    source_recording = REAL_RAW_DIRECTORY / f"{SESSION_NAME}.jsonl"

    shutil.copyfile(source_recording, raw_directory / f"{SESSION_NAME}.jsonl")

    if with_golden:
        source_golden = REAL_RENDERED_DIRECTORY / f"{SESSION_NAME}.txt"

        shutil.copyfile(source_golden, destination / f"{SESSION_NAME}.txt")

    monkeypatch.setattr(replay, "RAW_DIRECTORY", raw_directory)

    monkeypatch.setattr(replay, "RENDERED_DIRECTORY", destination)

    return raw_directory


def corrupt_final_answer(raw_directory: pathlib.Path) -> None:
    """Rewrite one staged recording so its last answer no longer matches the golden.

    Args:
        raw_directory: The staged raw directory holding the recording.

    Raises:
        AssertionError: If the last recorded call did not answer, so corrupting it would prove
            nothing about the diff.
    """
    recording_path = raw_directory / f"{SESSION_NAME}.jsonl"

    calls = load_recorded_calls(recording_path)

    last_call = calls[-1]

    last_outcome = last_call.outcome

    assert isinstance(last_outcome, ModelResponse), "the last call has to be an answer"

    original_text = ""

    for one_block in last_outcome.content:
        if isinstance(one_block, TextBlock):
            original_text = one_block.text

    assert original_text != "", "the last answer has to carry text to corrupt"

    corrupted_block = make_text_block(text=f"{CORRUPTION_MARKER} {original_text}")

    corrupted_outcome = evolve(last_outcome, content=(corrupted_block,))

    corrupted_call = evolve(last_call, outcome=corrupted_outcome)

    kept: list[RecordedCall] = []

    for one_index in range(len(calls) - 1):
        kept.append(calls[one_index])

    kept.append(corrupted_call)

    save_recorded_calls(tuple(kept), recording_path)


def run_replay(write: bool) -> tuple[int, str]:
    """Replay every staged session and return the exit code with what it printed.

    Args:
        write: Whether to overwrite the goldens instead of comparing them.

    Returns:
        The exit code and the printed lines, joined.
    """
    code, printed = asyncio.run(replay.replay_every_session(write))

    joined = "\n".join(printed)

    return (code, joined)


def test_an_untouched_recording_replays_with_an_empty_diff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The staged harness agrees with CI, so a diff below means the corruption and not the setup."""
    stage_session(monkeypatch, tmp_path, with_golden=True)

    code, printed = run_replay(False)

    assert code == replay.EXIT_OK, printed

    assert f"{SESSION_NAME}: no diff" in printed

    assert "DIFFERS" not in printed


def test_a_corrupted_recording_differs_and_exits_non_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A recording that no longer plays has to fail the gate, and say which session and how."""
    raw_directory = stage_session(monkeypatch, tmp_path, with_golden=True)

    corrupt_final_answer(raw_directory)

    code, printed = run_replay(False)

    assert code != replay.EXIT_OK, printed

    assert code == replay.EXIT_DIFFERED, printed

    assert f"{SESSION_NAME}: DIFFERS" in printed

    assert CORRUPTION_MARKER in printed


def test_a_missing_golden_is_reported_rather_than_passing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A session with nothing to compare against is a failure, not an empty diff."""
    stage_session(monkeypatch, tmp_path, with_golden=False)

    code, printed = run_replay(False)

    assert code == replay.EXIT_DIFFERED, printed

    assert "is missing" in printed


def test_writing_the_goldens_makes_the_next_replay_agree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """`--write` records what the replay produced, so the run after it has nothing to report."""
    stage_session(monkeypatch, tmp_path, with_golden=False)

    write_code, write_printed = run_replay(True)

    assert write_code == replay.EXIT_OK, write_printed

    written_path = tmp_path / f"{SESSION_NAME}.txt"

    assert written_path.exists(), write_printed

    compare_code, compare_printed = run_replay(False)

    assert compare_code == replay.EXIT_OK, compare_printed

    assert f"{SESSION_NAME}: no diff" in compare_printed
