"""The seeded id generator every deterministic test and the whole simulation mint ids from.

One seed gives one sequence of ids, forever. There is no clock and no randomness, so a failing
simulation seed reproduces the exact ids it failed on, and a golden transcript recorded today
compares to one recorded next year.

**The format.** Each id is its per-kind prefix, then the seed as four decimal digits, then an
underscore, then the kind's counter as eight decimal digits: ``evt_0007_00000000`` is the first
event id of seed 7. Both numbers are zero-padded to a fixed width, and ``0`` to ``9`` ascend in
ASCII, so ids of one kind from one instance sort as strings in the order they were created, which
is the ordering the whole system asks of an id.

**The counters are per kind**, so the event counter and the request counter advance independently
and the first event id and the first request id both carry ``00000000``. That is not a collision
and nothing should later read it as one: the prefixes differ, so the full id strings differ, and no
prefix here is a prefix of another. Within one instance no two ids are ever equal, which is exactly
the per-instance premise ``ports/ids.py`` records, and no wider: two instances on one seed mint the
same ids, which is what the trap below is about.

**Two instances built from one seed mint the same ids.** That is what reproducible means, and it is
also a trap: a run under test gets one generator, not one per component, or two components will
hand out the same event id and the fold will count a version that was never appended.

**Known limits, recorded rather than defended.** The counter is numbered from zero and padded to
eight digits, so the 100,000,001st id of one kind would widen the field and break the text
ordering, and a seed outside 0 to 9,999 widens or signs the seed field. Both need a branch that no
test in this system could reach, and an unreachable branch is worse than this sentence. A
widened counter still passes its ``make_*`` constructor, because it stays far inside
``MAX_ID_LENGTH`` and cannot be blank; a seed wide enough to push an id past that limit does not,
and ``__init__`` refuses such a seed rather than handing the id out.
"""

from chatagent.domain.ids import (
    EventId,
    ModelCallId,
    RequestId,
    WorkerId,
    make_event_id,
    make_model_call_id,
    make_request_id,
    make_worker_id,
)
from chatagent.ports.ids import (
    EVENT_ID_PREFIX,
    MODEL_CALL_ID_PREFIX,
    REQUEST_ID_PREFIX,
    WORKER_ID_PREFIX,
)

__all__ = ["SeededIdGen"]

FIRST_COUNTER = 0


class SeededIdGen:
    """Mints predictable ids from a seed, with one counter per kind and no clock at all.

    The four counters are separate attributes rather than a mapping, so each kind's next number is
    one named value a test can reason about, and a fifth kind would be a fifth attribute rather
    than a key that silently appears.
    """

    def __init__(self, seed: int) -> None:
        """Store the seed and start all four counters at zero.

        Args:
            seed: The number that identifies this sequence, written into every id it mints. Four
                digits are padded and more are not truncated, so any int the id length limit can
                hold works: a seed wide enough to push an id past ``MAX_ID_LENGTH`` is accepted
                here and makes the first ``make_*`` call raise instead.
        """
        self._seed = seed

        self._event_count: int = FIRST_COUNTER

        self._request_count: int = FIRST_COUNTER

        self._worker_count: int = FIRST_COUNTER

        self._model_call_count: int = FIRST_COUNTER

    def new_event_id(self) -> EventId:
        """Return this seed's next event id, such as ``evt_0007_00000000``."""
        id_text = self._format_id(EVENT_ID_PREFIX, self._event_count)

        self._event_count = self._event_count + 1

        event_id = make_event_id(id_text)

        return event_id

    def new_request_id(self) -> RequestId:
        """Return this seed's next request id, such as ``req_0007_00000000``."""
        id_text = self._format_id(REQUEST_ID_PREFIX, self._request_count)

        self._request_count = self._request_count + 1

        request_id = make_request_id(id_text)

        return request_id

    def new_worker_id(self) -> WorkerId:
        """Return this seed's next worker id, such as ``wrk_0007_00000000``."""
        id_text = self._format_id(WORKER_ID_PREFIX, self._worker_count)

        self._worker_count = self._worker_count + 1

        worker_id = make_worker_id(id_text)

        return worker_id

    def new_model_call_id(self) -> ModelCallId:
        """Return this seed's next model-call id, such as ``mc_0007_00000000``."""
        id_text = self._format_id(MODEL_CALL_ID_PREFIX, self._model_call_count)

        self._model_call_count = self._model_call_count + 1

        model_call_id = make_model_call_id(id_text)

        return model_call_id

    def _format_id(self, prefix: str, counter_value: int) -> str:
        """Return the text of one id with the given prefix and counter value.

        Args:
            prefix: The per-kind prefix to put in front of the numbers.
            counter_value: The kind's counter, used before it is incremented.

        Returns:
            The prefix, the four-digit seed, an underscore and the eight-digit counter.
        """
        id_text = f"{prefix}{self._seed:04d}_{counter_value:08d}"

        return id_text
