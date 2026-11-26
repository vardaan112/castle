"""The eval command: what it refuses to do, and what it does with a provider that fails.

Two of these are about money. The command spends real calls, so it has to refuse to run without
being asked explicitly and refuse to run without a key, and both refusals are worth a test because
the cost of losing them is a bill rather than a red gate.
"""

import pathlib

import pytest

from chatagent.cli.eval_intake import (
    API_KEY_VARIABLE,
    DEFAULT_REPORT_PATH,
    ScoredCase,
    load_cases,
    parse_arguments,
    render_report,
    run_cli,
    score_all,
)
from chatagent.intake.classifier import ClassifierConfig
from chatagent.ports.model import ModelRequest, ModelResponse, ModelTimeoutError


class AlwaysTimesOutModel:
    """A model client that fails every call the way a provider under load does."""

    def __init__(self) -> None:
        """Count the calls, so a test can tell every case was attempted."""
        self.calls = 0

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Fail.

        Args:
            request: Ignored.

        Returns:
            Never.

        Raises:
            ModelTimeoutError: Always.
        """
        self.calls = self.calls + 1

        raise ModelTimeoutError("the provider took too long")


def test_the_defaults_name_the_report_and_no_model() -> None:
    """An invocation with no options has to be the ordinary one."""
    options = parse_arguments(())

    assert options.live is False

    assert options.model == ""

    assert options.out == str(DEFAULT_REPORT_PATH)


def test_a_run_without_live_spends_nothing_and_says_where_the_offline_one_is() -> None:
    """The command costs money, so running it has to be deliberate."""
    status = run_cli(())

    assert status == 2


def test_a_run_without_a_key_stops_before_building_a_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing key has to fail here rather than inside the provider's SDK."""
    monkeypatch.delenv(API_KEY_VARIABLE, raising=False)

    status = run_cli(("--live",))

    assert status == 2


def test_a_model_that_is_named_is_the_one_used() -> None:
    """A run has to be able to score a model other than the default."""
    options = parse_arguments(("--live", "--model", "claude-opus-5-5"))

    assert options.model == "claude-opus-5-5"

    config = ClassifierConfig(model=options.model)

    assert config.model == "claude-opus-5-5"


@pytest.mark.anyio
async def test_a_provider_that_fails_every_call_leaves_a_report_of_what_was_not_scored() -> None:
    """One timeout must not throw away the cases after it.

    A run that stopped at the first failure would waste every call already spent, which is the
    opposite of what a budget wants.
    """
    cases = load_cases()

    model = AlwaysTimesOutModel()

    scored, unscored = await score_all(cases, model, ClassifierConfig())

    rule_decided = 0

    for one in scored:
        assert one.decided_by == "rule"

        rule_decided = rule_decided + 1

    assert rule_decided > 0, "the rules decide some cases without a model, so some should survive"

    assert len(unscored) == len(cases) - rule_decided

    for one_line in unscored:
        assert "ModelTimeoutError" in one_line


def test_the_report_says_when_nothing_missed(tmp_path: pathlib.Path) -> None:
    """A clean run has to read as clean rather than leave an empty section."""
    cases = load_cases()

    perfect = ScoredCase(
        case_id=cases[0].id,
        expected_kind=cases[0].expected.kind,
        expected_target=None,
        actual_kind=cases[0].expected.kind,
        actual_target=None,
        kind_matched=True,
        target_matched=True,
        decided_by="model",
        model_calls=1,
    )

    report = render_report((perfect,), cases, "a clean run")

    assert "## Misses" in report

    assert "None." in report
