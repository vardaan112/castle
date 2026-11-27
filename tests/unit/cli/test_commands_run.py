"""Every command runs end to end, as a real process, offline.

Importing a `main` and calling it misses the half that breaks in practice: a console script that
does not resolve, an entry point naming a module that moved, a command that cannot parse its own
`--help`. So these run the installed commands in a subprocess and read their exit codes.

Nothing here needs a key or a network. `replay` serves every model call from a recording, and
`simulate` runs on the fakes.
"""

import subprocess
import sys

import pytest

COMMAND_TIMEOUT_SECONDS = 300

EVERY_COMMAND = ["simulate", "replay", "castle-chat", "benchmark", "eval-intake"]


def run_command(arguments: list[str], fed: str = "") -> subprocess.CompletedProcess[str]:
    """Run one command as its own process and return what it did.

    Args:
        arguments: The command and its arguments.
        fed: What to write to the process's stdin.

    Returns:
        The finished process.
    """
    finished = subprocess.run(
        arguments,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
        input=fed,
        check=False,
    )

    return finished


@pytest.mark.parametrize("command", EVERY_COMMAND)
def test_every_console_script_resolves_and_describes_itself(command: str) -> None:
    """A console script that does not resolve is a broken entry point, not a broken module.

    `--help` is the cheapest thing that proves the whole path: the script exists, it points at a
    module that imports, and that module builds its parser.
    """
    finished = run_command([command, "--help"])

    assert finished.returncode == 0, finished.stderr

    assert command.replace("castle-", "") in finished.stdout.lower()


def test_simulate_runs_a_block_of_seeds_and_reports_no_failure() -> None:
    """The simulation runs offline and says what it did."""
    finished = run_command(["simulate", "--seeds", "3", "--start", "1"])

    assert finished.returncode == 0, finished.stderr

    assert "failures: 0" in finished.stdout

    assert "seeds: 3" in finished.stdout


def test_the_repro_command_a_failure_prints_is_the_one_simulate_accepts() -> None:
    """A failure message that cannot be pasted back is worse than none.

    `sim.driver.repro_command` has always printed a `simulate` invocation. This holds the flags it
    names to the flags the command parses, so renaming one breaks here rather than silently
    leaving every failure message in the suite unusable.
    """
    from chatagent.sim.driver import repro_command

    printed = repro_command(7, "busy", 0.0)

    arguments = printed.split()

    assert arguments[0] == "uv"

    assert arguments[2] == "simulate"

    finished = run_command(arguments[2:])

    assert finished.returncode == 0, finished.stderr


def test_replay_replays_every_golden_session_with_an_empty_diff() -> None:
    """The three recorded sessions still turn into the same answers.

    This is the end of the recording chain: part 6.4 recorded live calls, and this proves a real
    `Worker` still renders those exact responses into those exact answers. It caught a live
    regression on its first run -- part A3 changed the worker's default model, and a request's
    hash covers the model, so nothing could replay through a worker any more.
    """
    finished = run_command(["replay"])

    assert finished.returncode == 0, finished.stdout + finished.stderr

    assert "DIFFERS" not in finished.stdout

    assert finished.stdout.count("no diff") == 3


def test_the_terminal_chat_answers_a_question_typed_at_it() -> None:
    """The surface a person actually uses, driven as a process with stdin."""
    typed = "alice: what is the price of NVDA?\n/quit\n"

    finished = run_command(["castle-chat", "--mode", "fake"], fed=typed)

    assert finished.returncode == 0, finished.stderr

    assert "bot>" in finished.stdout

    assert "NVDA" in finished.stdout


def test_a_command_run_as_a_module_works_too() -> None:
    """`python -m` is how a contributor runs it before installing anything."""
    finished = run_command([sys.executable, "-m", "chatagent.cli.simulate", "--seeds", "1"])

    assert finished.returncode == 0, finished.stderr

    assert "seeds: 1" in finished.stdout
