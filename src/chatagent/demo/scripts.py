"""The live tables a scenario installs: what each worker spends, says and fails with.

The fake worker and the scenario classifier are built once, when the process starts, and both
read these tables on every call. A run fills them before it injects a line, so a click changes
what the next worker does without rebuilding the registry every chat's actors came from. They are
mutable where everything else under `src/` is frozen, and that is the whole reason this class
exists rather than a dataclass: the tables are handed out once and written to later.
"""

from chatagent.demo.scenario import DemoScenario, ScenarioDecision
from chatagent.sim.worker_fake import ScriptedFailure

__all__ = ["ScenarioScripts"]


class ScenarioScripts:
    """The durations, answers, failures, clarifications and decisions a scenario has installed."""

    def __init__(self) -> None:
        """Start with nothing scripted, which is how the page behaves when a person types."""
        self.durations: dict[str, float] = {}

        self.answers: dict[str, str] = {}

        self.failures: dict[str, tuple[ScriptedFailure, ...]] = {}

        self.clarifications: dict[str, str] = {}

        self.decisions: dict[str, ScenarioDecision] = {}

    def clear(self) -> None:
        """Forget every script, so a chat a person types into behaves like an unscripted one."""
        self.durations.clear()

        self.answers.clear()

        self.failures.clear()

        self.clarifications.clear()

        self.decisions.clear()

    def install(self, scenario: DemoScenario) -> None:
        """Replace every table with this scenario's own.

        Args:
            scenario: The scenario about to play.
        """
        self.clear()

        for one_worker in scenario.workers:
            self.durations[one_worker.question] = one_worker.seconds

            if one_worker.answer is not None:
                self.answers[one_worker.question] = one_worker.answer

            scripted: list[ScriptedFailure] = []

            for one_failure in one_worker.failures:
                scripted.append(
                    ScriptedFailure(reason=one_failure.reason, retry_after=one_failure.retry_after)
                )

            failure_count = len(scripted)

            if failure_count > 0:
                self.failures[one_worker.question] = tuple(scripted)

        for one_message in scenario.messages:
            if one_message.clarify_with is not None:
                self.clarifications[one_message.text] = one_message.clarify_with

            if one_message.decide_as is not None:
                self.decisions[one_message.text] = one_message.decide_as
