"""The process settings: a working default for everything, and the environment on top.

The demo has to start with no environment set at all, so every field here has a default that runs.
These tests hold that promise, and hold the four tunable groups to being the same objects the actor
already uses rather than copies this module could drift from.
"""

import pathlib

import pytest
from pydantic import ValidationError

from chatagent.app.config import DEFAULT_FAKE_SPEED, Settings
from chatagent.domain.policy import OutboxConfig
from chatagent.intake.classifier import ClassifierConfig
from chatagent.intake.rules import IntakeConfig
from chatagent.workers.worker import WorkerConfig


def test_a_run_with_nothing_set_is_a_fake_run_in_memory(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing configured has to mean a run that needs no key, no network and no file.

    It runs in an empty directory on purpose. `Settings` reads a `.env` beside the working
    directory, which is what makes the README's quick start work, so a developer who has one would
    otherwise find this test asserting that their own keys are empty.
    """
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.mode == "fake"

    assert settings.store == "memory"

    assert settings.api_key == ""

    assert settings.fake_speed == DEFAULT_FAKE_SPEED


def test_the_tunable_groups_are_the_objects_the_actor_already_uses() -> None:
    """A copy of each would drift; these have to be the same types the decider reads."""
    settings = Settings()

    assert isinstance(settings.outbox, OutboxConfig)

    assert isinstance(settings.intake, IntakeConfig)

    assert isinstance(settings.classifier, ClassifierConfig)

    assert isinstance(settings.worker, WorkerConfig)


def test_each_group_is_built_fresh_rather_than_shared() -> None:
    """A shared class default would hand every process one object, and pydantic cannot copy one.

    ``WorkerConfig.budgets`` is a read-only mapping, so a class-level default raised on
    construction. Factories fixed that, and this is the test that keeps them.
    """
    first = Settings()

    second = Settings()

    assert first.worker is not second.worker

    assert first.outbox is not second.outbox


def test_the_environment_is_read_under_its_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pointing a run at a real provider has to be two variables, not a code change."""
    monkeypatch.setenv("CASTLE_MODE", "real")

    monkeypatch.setenv("CASTLE_API_KEY", "not-a-real-key")

    settings = Settings()

    assert settings.mode == "real"

    assert settings.api_key == "not-a-real-key"


def test_an_unprefixed_variable_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """The prefix is what keeps an unrelated MODE in a shell from changing how a demo runs."""
    monkeypatch.setenv("MODE", "real")

    settings = Settings()

    assert settings.mode == "fake"


def test_a_mode_the_process_cannot_run_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo in a mode must not silently fall back to the default."""
    monkeypatch.setenv("CASTLE_MODE", "frantic")

    with pytest.raises(ValidationError):
        Settings()


def test_an_unknown_setting_is_refused() -> None:
    """``extra="forbid"`` is what turns a misspelled field into a failure rather than a no-op."""
    with pytest.raises(ValidationError):
        Settings(sqlite_pat="typo.sqlite")  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize("speed", ["0", "-1"])
def test_a_fake_speed_that_is_not_positive_is_refused(
    speed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero scale would make every fake answer instant, which is not a demo of anything."""
    monkeypatch.setenv("CASTLE_FAKE_SPEED", speed)

    with pytest.raises(ValidationError):
        Settings()


def test_an_empty_sqlite_path_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty path would open a file nobody named."""
    monkeypatch.setenv("CASTLE_SQLITE_PATH", "")

    with pytest.raises(ValidationError):
        Settings()


def test_the_settings_are_frozen() -> None:
    """One process has one configuration, so nothing may rewrite it mid-run."""
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.mode = "real"  # pyright: ignore[reportAttributeAccessIssue]
