"""Every figure the README quotes has to be in the file that produced it.

A README is the one document nobody re-runs. Its numbers go stale silently, and a reader has no
way to tell a measured figure from one that was true months ago. So each one is held here against
the report it came from, and a measurement that moves fails the build until the README moves too.

`.reports/` is gitignored, so these skip rather than fail when the reports are not there: a fresh
clone has the README but not the runs behind it, and failing there would say the README is wrong
when it is only unverifiable.
"""

import pathlib
import re

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

README = REPO_ROOT / "README.md"

REPORTS = REPO_ROOT / ".reports"

BENCHMARK = REPORTS / "benchmark.md"

BENCHMARK_DOC = REPO_ROOT / "docs" / "benchmark.md"

INTAKE_EVAL = REPORTS / "intake-eval.md"

CALIBRATION = REPORTS / "calibration-live.md"


def readme_text() -> str:
    """Return the README.

    Returns:
        Its text.
    """
    return README.read_text(encoding="utf-8")


def report_or_skip(path: pathlib.Path) -> str:
    """Return one report's text, or skip when this checkout has not produced it.

    Args:
        path: The report to read.

    Returns:
        Its text.
    """
    if not path.is_file():
        pytest.skip(f"{path.name} has not been produced in this checkout")

    return path.read_text(encoding="utf-8")


def test_the_readme_exists_and_is_not_a_stub() -> None:
    """A guard on the guards: these tests prove nothing about a README that is not there."""
    assert README.is_file()

    assert len(readme_text()) > 2000


@pytest.mark.parametrize(
    "quoted",
    ["176.6s", "36.6s", "4.83x"],
)
def test_every_benchmark_figure_is_in_the_benchmark_report(quoted: str) -> None:
    """The headline speedup is the README's biggest claim, so it is held to its own run."""
    assert quoted in readme_text(), f"the README no longer quotes {quoted}"

    assert quoted in report_or_skip(BENCHMARK), (
        f"the README quotes {quoted} and the benchmark report does not say it"
    )


EVERY_MIXED_FIGURE = [
    "2.6s",
    "22.6s",
    "21.6s",
    "44.6s",
    "23.6s",
    "88.6s",
    "27.6s",
    "176.6s",
    "36.6s",
    "1.00x",
    "1.05x",
    "1.89x",
    "3.21x",
    "4.83x",
]
"""Every figure the benchmark document repeats, not a sample of them.

It held four of fourteen, under a paragraph claiming a measurement that moves fails the build.
Ten figures could have gone stale silently, which is the exact failure that paragraph says is
prevented.
"""


@pytest.mark.parametrize("quoted", EVERY_MIXED_FIGURE)
def test_the_benchmark_doc_matches_its_own_report(quoted: str) -> None:
    """`docs/benchmark.md` repeats the mixed table, so it is held to the same source.

    Repeating a measurement in prose is only safe when something re-runs it. That is the whole
    argument the document itself makes, so it had better be true of the document.
    """
    said = BENCHMARK_DOC.read_text(encoding="utf-8")

    assert quoted in said, f"the benchmark doc no longer quotes {quoted}"

    assert quoted in report_or_skip(BENCHMARK), (
        f"the benchmark doc quotes {quoted} and the report does not say it"
    )


@pytest.mark.parametrize("quoted", ["69/72", "95.8%", "72/72", "5/6"])
def test_every_eval_figure_is_in_the_eval_report(quoted: str) -> None:
    """The classifier's scores move whenever the rules or the model do."""
    assert quoted in readme_text(), f"the README no longer quotes {quoted}"

    assert quoted in report_or_skip(INTAKE_EVAL), (
        f"the README quotes {quoted} and the eval report does not say it"
    )


def test_the_calibration_claim_matches_the_calibration_report() -> None:
    """The README says twelve runs touched all eight tools; the report has to agree."""
    said = readme_text()

    assert "12 live runs, all 8 tools touched" in said

    measured = report_or_skip(CALIBRATION)

    assert "12 of 12 runs answered" in measured

    for one_tool in (
        "get_quote",
        "get_price_history",
        "get_fundamentals",
        "get_etf_holdings",
        "get_portfolio",
        "compute_returns",
        "compute_drawdown",
        "compute_correlation",
    ):
        assert one_tool in measured, f"the calibration did not touch {one_tool}"


def test_every_command_the_readme_names_is_a_real_target() -> None:
    """A quick start that does not run is worse than none.

    Every `make` target the README names has to exist in the Makefile, so a renamed target breaks
    here rather than in front of a reader.
    """
    said = readme_text()

    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")

    named = set(re.findall(r"`make ([a-z-]+)`", said))

    assert len(named) > 5

    for one_target in sorted(named):
        named_target = f"\n{one_target}:"

        assert named_target in makefile, (
            f"the README names `make {one_target}`, which is not a target"
        )


def test_every_console_script_the_readme_names_is_declared() -> None:
    """Same for the `uv run` commands, which are console scripts in pyproject."""
    said = readme_text()

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    named = set(re.findall(r"uv run ([a-z-]+)", said))

    assert len(named) > 3

    for one_script in sorted(named):
        assert f"{one_script} =" in pyproject, (
            f"the README names `uv run {one_script}`, which is not a console script"
        )
