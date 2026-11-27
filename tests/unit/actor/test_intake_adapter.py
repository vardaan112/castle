"""Tests for the wrapper that presents a model-backed runner as the actor's `IntakeRunner`.

`intake` sits below `actor` and cannot name the actor's input, so the runner answers with its own
`ResolvedBurst` and something above both converts. Part 6.6 needs that conversion in `src/`,
where the composition root can reach it, rather than only in the scenarios.
"""

import pytest

from chatagent.actor.inputs import IntakeResolved
from chatagent.actor.intake_adapter import ModelBackedIntake
from chatagent.adapters.ids_fake import SeededIdGen
from chatagent.adapters.model_scripted import ScriptedModel
from chatagent.app.config import ClassifierConfig
from chatagent.intake.runner import ModelIntakeRunner
from tests.unit.intake.test_runner import burst_ids, classify_reply, one_message_state

SEED = 7


def model_backed_intake_over_one_reply() -> ModelBackedIntake:
    """Return a wrapper whose model answers one classification and nothing more.

    Returns:
        The wrapper.
    """
    model = ScriptedModel([classify_reply()])

    ids = SeededIdGen(SEED)

    runner = ModelIntakeRunner(model, ids, ClassifierConfig())

    wrapped = ModelBackedIntake(runner)

    return wrapped


@pytest.mark.asyncio
async def test_the_wrapper_hands_back_the_actor_s_own_input_type() -> None:
    """A `ResolvedBurst` becomes an `IntakeResolved`, carrying the burst it was asked about.

    Wiring the wrapper and converting with it are two claims, and the composition root's test can
    only make the first one.
    """
    wrapper = model_backed_intake_over_one_reply()

    state = one_message_state()

    message_ids = burst_ids()

    resolved = await wrapper.run(state, message_ids, None)

    assert isinstance(resolved, IntakeResolved)

    assert resolved.message_ids == message_ids
