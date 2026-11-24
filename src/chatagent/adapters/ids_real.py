"""The real id generator: a per-kind prefix followed by UUIDv7 text, minted from a ``Clock``.

Python 3.12 has no ``uuid.uuid7``, so the RFC 9562 layout is built here by hand rather than pinned
as a dependency. It is a handful of constants and two short methods, it needs no new row in the
lockfile, and the one thing a library would hide is the one thing this part exists to control: where
the
per-millisecond counter goes and which characters end up carrying the sort order.

**The layout.** Each id is its prefix followed by exactly 32 lowercase hex digits, laid out as RFC
9562 section 5.7 specifies:

* digits 1 to 12: the whole milliseconds since the Unix epoch, big-endian, as 48 bits;
* digit 13: the version nibble, always ``7``;
* digits 14 to 16: ``rand_a``, used as the 12-bit per-millisecond counter RFC 9562 section 6.2
  calls the fixed-length dedicated counter;
* digits 17 to 32: the variant bits ``10`` followed by 62 bits from ``os.urandom``.

**Why it sorts as text.** The digits that carry the order are the first 16 after the prefix: the
12 timestamp digits, then the fixed ``7``, then the 3 counter digits. Everything after them is
random and never decides an order, because no two ids from one generator share a millisecond *and*
a counter value. Three facts make the string comparison agree with creation order. Every id of one
kind is the same length and its prefix is the same text, so comparison starts at the first
timestamp digit. The hex alphabet is written lowercase, and ``0`` to ``9`` then ``a`` to ``f``
ascend in ASCII exactly as the nibble values do, so digit-by-digit text order is the order of the
128-bit number. And the timestamp is fixed-width and big-endian, so a later millisecond is larger
at the first digit that differs rather than merely longer. No dashes are written: the canonical
dashed form would also sort correctly, since equal-length strings with separators at identical
positions compare the same way, but the undashed form keeps the argument to one sentence and
``uuid.UUID`` still parses it if anything ever wants to.

**A millisecond that repeats.** Ids minted in the same millisecond differ in the counter, which
rises by one per id and resets to zero on each new millisecond.

**A clock that goes backwards.** A real clock can step back, across an NTP correction. This
generator never emits a millisecond lower than the one it last emitted: anything not strictly
greater than the last takes the same path as a repeated millisecond, so the id is stamped with the
last millisecond and the next counter value. Ordering therefore survives a backwards step, at the
cost of ids reading slightly ahead of the wall clock until it catches up. A clock set before the
Unix epoch is floored the same way, by the same comparison against an initial zero, so the
timestamp field is never negative and the text is never malformed.

**A counter that fills.** The counter holds 4,096 values. The 4,097th id inside one millisecond
borrows the next millisecond — the stamped millisecond rises by one and the counter restarts at
zero — which RFC 9562 section 6.2 allows and which keeps the ids strictly ordered without
sleeping, something a synchronous method cannot do anyway.

**Known limits, both recorded rather than defended.** The timestamp is masked to 48 bits, so the
fixed width and the UUIDv7 shape hold for any clock, but a clock past 10889-08-02 would wrap and
the text order would restart there. And the ordering claim is per instance: two generators share no
counter, so their ids interleave only to millisecond precision. Neither is reachable by this
system, and a branch nothing can reach is worse than a sentence here.
"""

import os
from datetime import UTC, datetime, timedelta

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
from chatagent.ports.clock import Clock
from chatagent.ports.ids import (
    EVENT_ID_PREFIX,
    MODEL_CALL_ID_PREFIX,
    REQUEST_ID_PREFIX,
    WORKER_ID_PREFIX,
)

__all__ = ["UuidGen"]

UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

ONE_MILLISECOND = timedelta(milliseconds=1)

FIRST_MILLIS = 0

FIRST_COUNTER = 0

TIMESTAMP_MASK = (1 << 48) - 1

VERSION_HEX = "7"

MAX_COUNTER = (1 << 12) - 1

RANDOM_BYTE_COUNT = 8

RANDOM_MASK = (1 << 62) - 1

VARIANT_BITS = 0b10 << 62


class UuidGen:
    """Mints prefixed UUIDv7 ids from an injected clock, ordered as plain strings.

    The clock is injected rather than read from ``datetime.now`` so that a replay of a recorded
    run mints the ids that run minted. ``os.urandom`` supplies the 62 random bits, which is the
    one thing here a test cannot predict; uniqueness does not depend on it, because the
    millisecond and counter pair this generator stamps is different for every id it returns.

    That one counter is shared by all four kinds, unlike the seeded fake's four separate ones, so
    the pair rises for every id whatever kind it names. Each kind's own ids therefore still rise as
    text, with gaps where the other three took a slot.

    No lock guards the counter. Every method is synchronous and does not await, so one call runs to
    completion before the event loop can start another, and the process is single-threaded asyncio.
    """

    def __init__(self, clock: Clock) -> None:
        """Store the clock this generator takes its milliseconds from.

        Args:
            clock: The clock to read. A fake clock makes the timestamp half of every id as
                reproducible as the counter half.
        """
        self._clock = clock

        self._last_millis: int = FIRST_MILLIS

        self._counter: int = FIRST_COUNTER

    def new_event_id(self) -> EventId:
        """Return a fresh event id: ``evt_`` followed by 32 hex digits of UUIDv7."""
        id_text = self._new_id_text(EVENT_ID_PREFIX)

        event_id = make_event_id(id_text)

        return event_id

    def new_request_id(self) -> RequestId:
        """Return a fresh request id: ``req_`` followed by 32 hex digits of UUIDv7."""
        id_text = self._new_id_text(REQUEST_ID_PREFIX)

        request_id = make_request_id(id_text)

        return request_id

    def new_worker_id(self) -> WorkerId:
        """Return a fresh worker id: ``wrk_`` followed by 32 hex digits of UUIDv7."""
        id_text = self._new_id_text(WORKER_ID_PREFIX)

        worker_id = make_worker_id(id_text)

        return worker_id

    def new_model_call_id(self) -> ModelCallId:
        """Return a fresh model-call id: ``mc_`` followed by 32 hex digits of UUIDv7."""
        id_text = self._new_id_text(MODEL_CALL_ID_PREFIX)

        model_call_id = make_model_call_id(id_text)

        return model_call_id

    def _observed_millis(self) -> int:
        """Return the clock's current instant as whole milliseconds since the Unix epoch.

        The subtraction is done on ``datetime`` and ``timedelta`` rather than on the float that
        ``timestamp()`` returns, so no millisecond is ever lost to rounding. A naive datetime from
        a misbehaving clock raises ``TypeError`` here, which is the loud failure it should be.

        Returns:
            Whole milliseconds since the epoch, rounded down, and negative for a clock set before
            it.
        """
        current_time = self._clock.now()

        elapsed_since_epoch = current_time - UNIX_EPOCH

        observed_millis = elapsed_since_epoch // ONE_MILLISECOND

        return observed_millis

    def _advance_to_next_slot(self) -> None:
        """Move this generator on to the millisecond and counter the next id is stamped with.

        A millisecond strictly greater than the last one emitted restarts the counter. Anything
        else — the same millisecond, a clock that stepped backwards, or a clock set before the
        epoch — keeps the last millisecond and takes the next counter value, so the pair never
        decreases. A counter that has run out borrows one millisecond from the future and restarts.
        """
        observed_millis = self._observed_millis()

        clock_moved_forward = observed_millis > self._last_millis

        if clock_moved_forward:
            self._last_millis = observed_millis

            self._counter = FIRST_COUNTER

            return

        next_counter = self._counter + 1

        counter_is_full = next_counter > MAX_COUNTER

        if counter_is_full:
            self._last_millis = self._last_millis + 1

            next_counter = FIRST_COUNTER

        self._counter = next_counter

    def _new_id_text(self, prefix: str) -> str:
        """Return the text of one fresh id carrying the given prefix.

        Args:
            prefix: The per-kind prefix to put in front of the hex digits.

        Returns:
            The prefix followed by 32 lowercase hex digits in the RFC 9562 version 7 layout.
        """
        self._advance_to_next_slot()

        masked_millis = self._last_millis & TIMESTAMP_MASK

        timestamp_hex = f"{masked_millis:012x}"

        counter_hex = f"{self._counter:03x}"

        random_bytes = os.urandom(RANDOM_BYTE_COUNT)

        random_value = int.from_bytes(random_bytes, "big")

        tail_value = (random_value & RANDOM_MASK) | VARIANT_BITS

        tail_hex = f"{tail_value:016x}"

        id_text = prefix + timestamp_hex + VERSION_HEX + counter_hex + tail_hex

        return id_text
