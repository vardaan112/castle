"""The source of every identifier the system mints for itself, and the prefixes they carry.

Nothing outside an adapter calls ``uuid4`` or reads a clock, so a new id arrives through this
protocol instead. That is what lets a simulation and a replay produce the same ids as the run they
repeat: an id built from wall-clock time and real randomness differs on every run, and a golden
transcript recorded against one run would then mismatch on every event.

Four kinds are minted here, and the domain's other five id types are not. ``ChatId``, ``UserId``
and ``MessageId`` belong to the chat platform, which has already chosen all three by the time a
message reaches intake. A ``PostKey`` is built by the outbox from the request and revision it
fences, because its whole purpose is to be the *same* key twice for one answer rather than a fresh
one each time, and an ``ArgsHash`` is derived from the arguments it describes.

**Every method must return an id that this generator has not returned before.** The scope is one
generator instance within one run, and it is deliberately no wider, because ``SeededIdGen`` exists
to repeat: two instances built on one seed return the same ids, which is the whole point of a
replayable transcript and is asserted by its own determinism test. So a run gets **one** generator,
passed to everything that needs an id, and the shared contract suite proves the per-instance
promise rather than a process-wide one, which it could not: every contract test holds a single
generator.

Two parts of the system already rest on that premise without checking it. The identity fence added
in part 1.6 tells a live worker's report from the report of one that lost its race by comparing the
report's ``worker_id`` against the request's ``active_workers``, so a reused ``WorkerId`` lets a
dead worker's result requeue a live request and the live worker's own answer is then discarded
against the requeued one. And the fold does not de-duplicate by ``event_id``: it trusts the store's
``UNIQUE`` constraint, so a repeated event id is a version count that is quietly wrong rather than
an append that is refused. Neither call site can check it, which is why it is stated here.

The restart caveat belongs with those two dependants: a process restarted with a fake generator on
the same seed mints the same ids again, so a store carried across a restart can be handed an id it
already holds. The real generator does not have that problem, because its millisecond field moves.

**Ids of one kind sort in the order they were created, compared as plain strings.** String order is
the only order this system ever asks for — an id is a ``str`` everywhere it travels, and nothing
parses one back into a timestamp — so every implementation has to be monotonic as *text*, not
merely as a number it could be decoded into. Nothing is claimed about two different kinds, whose
prefixes differ, or about two separate generator instances.

The prefixes live here rather than in either adapter because both implementations have to agree on
them. A transcript recorded with the fake is read next to a transcript posted by the real
generator, and one copy of the literal per adapter is exactly the kind of pair that diverges
without anything noticing.
"""

from typing import Protocol, runtime_checkable

from chatagent.domain.ids import EventId, ModelCallId, RequestId, WorkerId

__all__ = [
    "EVENT_ID_PREFIX",
    "MODEL_CALL_ID_PREFIX",
    "REQUEST_ID_PREFIX",
    "WORKER_ID_PREFIX",
    "IdGen",
]

EVENT_ID_PREFIX = "evt_"

REQUEST_ID_PREFIX = "req_"

WORKER_ID_PREFIX = "wrk_"

MODEL_CALL_ID_PREFIX = "mc_"


@runtime_checkable
class IdGen(Protocol):
    """Every identifier the system mints itself, so that id generation is an injected dependency."""

    def new_event_id(self) -> EventId:
        """Return a fresh event id, prefixed ``evt_``.

        Returns:
            An id **this generator** has not returned before, which sorts as a string after
            every event id this generator has already returned.
        """
        ...

    def new_request_id(self) -> RequestId:
        """Return a fresh request id, prefixed ``req_``.

        Returns:
            An id **this generator** has not returned before, which sorts as a string after
            every request id this generator has already returned.
        """
        ...

    def new_worker_id(self) -> WorkerId:
        """Return a fresh worker id, prefixed ``wrk_``.

        A reused worker id makes the identity fence described in this module's docstring
        unsound, which is why this kind's promise is stated as strictly as the other three. The
        restart caveat in that docstring applies here too: a fake generator rebuilt on the same
        seed mints the same worker ids again.

        Returns:
            An id **this generator** has not returned before, which sorts as a string after
            every worker id this generator has already returned.
        """
        ...

    def new_model_call_id(self) -> ModelCallId:
        """Return a fresh model-call id, prefixed ``mc_``.

        Returns:
            An id **this generator** has not returned before, which sorts as a string after
            every model-call id this generator has already returned.
        """
        ...
