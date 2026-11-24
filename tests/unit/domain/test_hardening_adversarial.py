"""Adversarial additions for part 1.6, aimed at ``canonical_json``'s stability as a hash input.

Part 2.6 keys recorded model calls on ``canonical_json`` and part 2.3's contract suite compares
stored events by it, so a canonical form that is subtly not canonical corrupts both. The 13 tests
in ``test_fields.py`` pin every rendering rule and every refusal within one process. These are the
three claims they leave open, each of which only breaks somewhere a single process cannot see:

* **two equal models must give one text.** ``-0.0 == 0.0`` is True, so a model carrying one and a
  model carrying the other are equal models, and ``repr`` spells them differently. That was a real
  defect in ``_canonical_float``, found by this file and fixed in the same change;
* **one model must give one text in every process.** Every set is rendered by sorting its elements'
  rendered texts, which is what makes the form independent of ``PYTHONHASHSEED``. Nothing measured
  that, and sorting is exactly the step a later refactor would drop;
* **the timestamp format has edges.** Four year digits below the year 1000 and a zero-offset zone
  that is not ``UTC`` both come out right today and both would break under a ``strftime``-based
  rewrite, where ``%Y`` gives three digits and a named zone is not normalised.

Everything is reused rather than rebuilt: the probe model and its argument set come from
``test_fields.py`` and the domain values come from ``tests/builders.py``.
"""

import os
import pathlib
import subprocess
import sys
from datetime import UTC, datetime

from chatagent.domain.fields import canonical_json
from chatagent.domain.requests import Request, RequestSpec, RequestState
from tests.builders import make_request, make_request_spec
from tests.unit.domain.test_fields import (
    ZERO_OFFSET_ZONE,
    CanonicalProbe,
    build_canonical_probe_arguments,
)

POSITIVE_ZERO = 0.0

NEGATIVE_ZERO = -0.0

HASH_SEEDS = ["0", "1", "7919"]

COVERAGE_ENVIRONMENT_NAMES = [
    "COV_CORE_SOURCE",
    "COV_CORE_CONFIG",
    "COV_CORE_DATAFILE",
    "COV_CORE_CONTEXT",
]

CHILD_PROGRAM = (
    "from tests.unit.domain.test_hardening_adversarial import stability_probe_text\n"
    'print(stability_probe_text(), end="")\n'
)

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[3]

STABILITY_MOMENT = datetime(2026, 3, 1, 12, 0, 0, 123456, tzinfo=UTC)

LOW_YEAR_MOMENT = datetime(999, 1, 1, tzinfo=UTC)

UTC_MOMENT = datetime(2026, 3, 1, tzinfo=UTC)

ZERO_OFFSET_MOMENT = datetime(2026, 3, 1, tzinfo=ZERO_OFFSET_ZONE)

LOW_YEAR_TEXT = '"as_of":"0999-01-01T00:00:00.000000Z"'


def test_canonical_json_gives_a_negative_zero_the_text_of_a_positive_zero() -> None:
    """Two equal models must give one text, and a negative zero equals a positive one.

    ``_canonical_float`` rendered with ``repr``, which spells the two zeros ``0.0`` and ``-0.0``.
    Both models below are equal, because pydantic compares the field values and ``-0.0 == 0.0``,
    so before the fix one model value had two canonical texts and therefore two hashes. Part 2.6
    keys recorded model calls on this text, so that is a cache that misses on a value it holds.
    """
    positive_arguments = build_canonical_probe_arguments()

    positive_arguments["ratio"] = POSITIVE_ZERO

    negative_arguments = build_canonical_probe_arguments()

    negative_arguments["ratio"] = NEGATIVE_ZERO

    positive_probe = CanonicalProbe(**positive_arguments)

    negative_probe = CanonicalProbe(**negative_arguments)

    assert positive_probe == negative_probe

    positive_text = canonical_json(positive_probe)

    negative_text = canonical_json(negative_probe)

    failure_message = f"two equal models rendered: {positive_text} and {negative_text}"

    assert negative_text == positive_text, failure_message


def build_stability_probe() -> Request:
    """Return one request whose dumped value holds two sets a process walks in hash order.

    Returns:
        A running request with four dependencies, four live workers and three tickers.
    """
    request_spec = make_request_spec(
        question="what is the price",
        tickers=("NVDA", "AMD", "INTC"),
        as_of=STABILITY_MOMENT,
        cost_class="quick",
    )

    request = make_request(
        request_id="request-1",
        chat_id="chat-1",
        requester="user-1",
        origin_message_id="message-1",
        seq=3,
        revision=2,
        spec=request_spec,
        state=RequestState.RUNNING,
        depends_on=frozenset({"request-2", "request-3", "request-4", "request-5"}),
        replaces=None,
        posted_revision=None,
        active_workers=frozenset({"worker-1", "worker-2", "worker-3", "worker-4"}),
    )

    return request


def stability_probe_text() -> str:
    """Return the stability probe's canonical text, which a child process prints.

    Returns:
        The canonical JSON text of the probe request.
    """
    request = build_stability_probe()

    canonical_text = canonical_json(request)

    return canonical_text


def canonical_text_from_a_child_process(hash_seed: str) -> str:
    """Return what one fresh interpreter renders the stability probe as.

    A set of strings is walked in an order that depends on the process's hash seed, so the only
    way to show the rendering does not depend on that order is to render it in a process that
    hashes differently. ``PYTHONHASHSEED`` has to be set before the interpreter starts, which is
    why this is a child and not a monkeypatch.

    ``pytest-cov`` starts coverage in every subprocess through the ``COV_CORE_`` variables and
    merges what it records into the parent's data file. The child is a bare interpreter rather
    than a test, so anything it executed would be coverage this suite never asked for, and the
    gate now enforces 100% on ``domain/``. Dropping those variables keeps the measurement the
    parent's own.

    Args:
        hash_seed: The value to give the child's ``PYTHONHASHSEED``.

    Returns:
        The canonical text the child printed, with no trailing newline.
    """
    child_environment = dict(os.environ)

    child_environment["PYTHONHASHSEED"] = hash_seed

    for one_name in COVERAGE_ENVIRONMENT_NAMES:
        child_environment.pop(one_name, None)

    completed = subprocess.run(
        [sys.executable, "-c", CHILD_PROGRAM],
        cwd=str(REPOSITORY_ROOT),
        env=child_environment,
        capture_output=True,
        text=True,
        check=True,
    )

    child_text = completed.stdout

    return child_text


def test_canonical_json_renders_the_same_bytes_in_a_process_that_hashes_differently() -> None:
    """One model, one text, in every process: the claim the whole form exists to make.

    ``test_canonical_json_gives_two_equal_models_the_same_text`` shows two frozensets built in
    different orders agree, but both are built in one interpreter with one hash seed, so a
    rendering that leaked iteration order would still agree with itself. Three child processes
    with three different seeds is what makes the claim a cross-process one. Hashes written by one
    process and compared by another are what parts 2.3 and 2.6 do with this text.
    """
    expected_text = stability_probe_text()

    for one_seed in HASH_SEEDS:
        child_text = canonical_text_from_a_child_process(one_seed)

        failure_message = (
            f"PYTHONHASHSEED={one_seed} rendered {child_text} rather than {expected_text}"
        )

        assert child_text == expected_text, failure_message


def canonical_text_for_one_moment(moment: datetime) -> str:
    """Return the canonical text of a real domain model carrying one timestamp.

    Args:
        moment: The timestamp to put in ``as_of``, which must be zero-offset and aware.

    Returns:
        The spec's canonical JSON text.
    """
    request_spec = make_request_spec(
        question="what is the price",
        tickers=("NVDA",),
        as_of=moment,
        cost_class="quick",
    )

    canonical_text = canonical_json(request_spec)

    return canonical_text


def test_the_canonical_timestamp_keeps_four_year_digits_below_the_year_1000() -> None:
    """``as_of`` carries no lower bound, so a three-digit year is a shape the form must fix.

    ``isoformat`` pads the year and ``strftime("%Y")`` does not, so a rewrite to ``strftime``
    would turn year 999 into ``999-01-01`` on this platform: still parseable, one byte shorter,
    and no longer sorting or hashing as the same shape as every other timestamp.
    """
    low_year_text = canonical_text_for_one_moment(LOW_YEAR_MOMENT)

    failure_message = f"a year below 1000 lost its padding: {low_year_text}"

    assert LOW_YEAR_TEXT in low_year_text, failure_message


def build_spec_for_one_moment(moment: datetime) -> RequestSpec:
    """Return one spec that differs from another only in the zone its timestamp carries.

    Args:
        moment: The timestamp to put in ``as_of``.

    Returns:
        The spec.
    """
    request_spec = make_request_spec(
        question="what is the price",
        tickers=("NVDA",),
        as_of=moment,
        cost_class="quick",
    )

    return request_spec


def test_a_zero_offset_zone_that_is_not_utc_renders_exactly_as_utc_does() -> None:
    """``validated_utc_datetime`` admits any zero-offset zone, so the form must flatten them.

    The rule on the field is about the offset, not about the zone object: a timestamp tagged
    ``timezone(timedelta(0), "Zulu")`` passes it, and it compares equal to the same instant
    tagged ``UTC``, so the two specs below are equal models. Only ``astimezone(UTC)`` makes them
    one text; dropping it would leave the zone name's identity deciding a hash.
    """
    utc_spec = build_spec_for_one_moment(UTC_MOMENT)

    zero_offset_spec = build_spec_for_one_moment(ZERO_OFFSET_MOMENT)

    assert utc_spec == zero_offset_spec

    utc_text = canonical_json(utc_spec)

    zero_offset_text = canonical_json(zero_offset_spec)

    failure_message = f"a zero-offset zone rendered {zero_offset_text}, not {utc_text}"

    assert zero_offset_text == utc_text, failure_message
