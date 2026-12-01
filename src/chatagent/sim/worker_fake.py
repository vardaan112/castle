"""FakeWorkerRunner: a worker that spends time on the clock and answers in one fixed sentence.

It stands where part 6.2's real worker stands, and it has exactly the three properties the
actor's tests need from one. It spends its cost class's worth of virtual time, so a quick answer
really does overtake a deep one; it answers ``Answer to: <question> (rev <n>)``, so a transcript
says which question and which revision an answer came from; and its failures are scripted per
question and per attempt, so a retry and an exhausted budget are both reachable without a model.

Cancellation is spec section 8's: the ``CancelledError`` is counted here for a test to read and
then re-raised untouched, and the fake reports nothing at all. Nothing it counts reaches the log.

Steering is the fourth property. A run is divided into ``STEER_BOUNDARIES`` chunks, standing for
a real worker's tool boundaries: an amendment arriving before the last one is taken at once and the
steered revision is answered, while one arriving in the final chunk is refused, because the answer
being composed is already the one that will arrive. That refusal is what leaves a stale answer for
the revision fence to catch, and it is why the run is chunked rather than a single sleep.
"""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass

from chatagent.actor.chat_actor import ChatContext, SteerSink
from chatagent.actor.effects import StartFastTake, StartWorker, SteerWorker
from chatagent.actor.inputs import WorkerErrored, WorkerReported
from chatagent.domain.events import FailureReason
from chatagent.domain.ids import Revision, WorkerId
from chatagent.domain.requests import CostClass, RequestSpec
from chatagent.ports.clock import Clock
from chatagent.ports.ids import IdGen

__all__ = [
    "DEEP_SECONDS",
    "DURATION_BY_COST_CLASS",
    "FAST_TAKE_SECONDS",
    "FAST_TAKE_TEXT",
    "MEDIUM_SECONDS",
    "NORMAL_SPEED",
    "QUICK_SECONDS",
    "FakeWorkerRunner",
    "LiveRun",
    "ScriptedFailure",
    "answer_for",
]

FAST_TAKE_TEXT = "looking at this now, the full answer is still running"
"""What this fake's quick take says, which is fixed because the brief says a fixed answer.

It does not quote the question. The policy's prefix already says "Quick take: ", and quoting the
question after that read as "Quick take: first look at do a deep dive on NVDA margins" in every
golden that has one. A transcript is read by people, so the fake's words have to survive being
read.
"""

FAST_TAKE_SECONDS = 2.0
"""How long a quick take takes, whatever the question's own cost class.

A take that took as long as the deep run it covers for would arrive with the answer and be worth
nothing, so this is fixed rather than scaled.
"""

QUICK_SECONDS = 2.0

MEDIUM_SECONDS = 20.0

DEEP_SECONDS = 180.0

DURATION_BY_COST_CLASS: Mapping[CostClass, float] = {
    "quick": QUICK_SECONDS,
    "medium": MEDIUM_SECONDS,
    "deep": DEEP_SECONDS,
}

NORMAL_SPEED = 1.0

STEER_BOUNDARIES = 4
"""How many chunks a run is divided into, and so how many chances it has to take an amendment.

Four rather than one because one made a refused steer unreachable, and rather than many because
each chunk is a clock timer and the simulation runs two thousand seeds.
"""

LAST_CHUNK = 1

FIRST_ATTEMPT = 1

NO_TOOL_CALLS = ()


@dataclass(frozen=True)
class LiveRun:
    """One run of this fake that has not finished yet, and the revision it is now answering.

    Frozen, like every dataclass under ``src/``: a steer replaces the entry in the table rather
    than rewriting the one that is there, so nothing holding a reference to it can see the spec
    change under them mid-turn.

    ``chunks_left`` is what makes a refused steer reachable. A real worker can only take an
    amendment at a tool boundary, and once it is past its last one the answer it is already
    composing is the one that arrives. This fake used to be a single boundary, so a steer either
    applied or found no run at all, and the stale answer the revision fence exists to catch could
    not happen: a simulation of 45 runs produced zero ``ResultDiscarded`` events, and a planted bug
    that removed the fence was caught by none of 120 seeds.
    """

    spec: RequestSpec

    revision: Revision

    chunks_left: int


@dataclass(frozen=True)
class ScriptedFailure:
    """One attempt that is scripted to fail, and what the platform asked the caller to wait."""

    reason: FailureReason

    retry_after: float | None = None


def answer_for(question: str, revision: int) -> str:
    """Return the answer this fake gives to one question at one revision.

    It quotes the question so a transcript can be read against what was asked, and names the
    revision so an amended answer is visibly the second one.

    Args:
        question: The request's question, as the spec stood when the worker started.
        revision: The revision the worker was started at.

    Returns:
        The answer text.
    """
    answer = f"Answer to: {question} (rev {revision})"

    return answer


class FakeWorkerRunner:
    """Answers a request after its cost class's worth of virtual time, or fails to a script."""

    def __init__(
        self,
        clock: Clock,
        ids: IdGen,
        durations: Mapping[str, float] | None = None,
        failures: Mapping[str, tuple[ScriptedFailure, ...]] | None = None,
        speed: float = NORMAL_SPEED,
        answers: Mapping[str, str] | None = None,
    ) -> None:
        """Start a runner with optional per-question durations and failure scripts.

        Args:
            clock: The only place time is spent.
            ids: Where each answer's model call id comes from.
            speed: What every duration is multiplied by. A real clock needs this: the cost
                classes are written in the seconds a real answer takes, and `deep` at 180 of them
                is not a demo anybody watches. The simulation leaves it at one, because a virtual
                clock spends 180 seconds instantly.
            durations: Seconds to spend, keyed by the question. A question not named here spends
                its cost class's default.
            failures: The failures to script, keyed by the question. The nth entry is the nth
                attempt's failure, and an attempt past the end of the tuple succeeds.
            answers: What to answer, keyed by the question. A question not named here is answered
                in this fake's own words, which quote the question and name the revision.
        """
        self._clock = clock

        self._ids = ids

        self._durations: Mapping[str, float] = {}

        if durations is not None:
            self._durations = durations

        self._speed = speed

        self._failures: Mapping[str, tuple[ScriptedFailure, ...]] = {}

        if failures is not None:
            self._failures = failures

        self._answers: Mapping[str, str] = {}

        if answers is not None:
            self._answers = answers

        self.started: list[StartWorker] = []

        self.contexts: list[ChatContext] = []

        self.cancelled: list[WorkerId] = []

        self.steers_refused: list[WorkerId] = []

        self._live_runs: dict[WorkerId, LiveRun] = {}

        self.fast_takes_started: list[StartFastTake] = []

    def speed(self) -> float:
        """Return the multiplier every duration is scaled by.

        Returns:
            The speed.
        """
        return self._speed

    def set_speed(self, speed: float) -> None:
        """Change the multiplier, so a demo can be sped up or slowed down while it runs.

        Args:
            speed: The new multiplier.

        Raises:
            ValueError: If the speed is not positive, which would make a run take no time or
                run backwards.
        """
        if speed <= 0.0:
            bad = f"a speed must be positive, got {speed}"

            raise ValueError(bad)

        self._speed = speed

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Spend this request's time and then answer it, or fail the way the script says.

        Args:
            start: The request, revision, attempt and worker id to run.
            context: What the chat looks like around the request, which this fake only records.

        Returns:
            The answer, or the scripted failure for this attempt.

        Raises:
            asyncio.CancelledError: If the actor cancelled this worker, which reports nothing.
        """
        self.started.append(start)

        self.contexts.append(context)

        question = start.spec.question

        duration = self._duration_for(question, start.spec.cost_class) * self._speed

        self._live_runs[start.worker_id] = LiveRun(
            spec=start.spec, revision=start.revision, chunks_left=STEER_BOUNDARIES
        )

        chunk_seconds = duration / STEER_BOUNDARIES

        for _one_chunk in range(STEER_BOUNDARIES):
            try:
                await self._clock.sleep(chunk_seconds)
            except asyncio.CancelledError:
                self.cancelled.append(start.worker_id)

                self._live_runs.pop(start.worker_id)

                raise

            carried = self._live_runs[start.worker_id]

            self._live_runs[start.worker_id] = LiveRun(
                spec=carried.spec,
                revision=carried.revision,
                chunks_left=carried.chunks_left - 1,
            )

        finished_run = self._live_runs.pop(start.worker_id)

        answered_spec = finished_run.spec

        answered_revision = finished_run.revision

        scripted = self._failure_for(question, start.attempt)

        if scripted is not None:
            failed = WorkerErrored(
                request_id=start.request_id,
                revision=answered_revision,
                worker_id=start.worker_id,
                attempt=start.attempt,
                reason=scripted.reason,
                retry_after=scripted.retry_after,
            )

            return failed

        answer = self._answer_for(answered_spec.question, answered_revision)

        reported = WorkerReported(
            request_id=start.request_id,
            revision=answered_revision,
            worker_id=start.worker_id,
            attempt=start.attempt,
            answer=answer,
            model_call_id=self._ids.new_model_call_id(),
            tool_calls=NO_TOOL_CALLS,
        )

        return reported

    async def fast_take(self, start: StartFastTake) -> str | None:
        """Spend a fixed two seconds and answer with a quick take of the question.

        Two seconds rather than the cost class's own duration, because the whole point of a take
        is that it arrives while the real work is still going. A take that took as long as the
        deep run it covers for would arrive with the answer and be worth nothing.

        Args:
            start: The request, revision and spec to take a pass at.

        Returns:
            The take's text.

        Raises:
            asyncio.CancelledError: If the take was cancelled, which reports nothing.
        """
        self.fast_takes_started.append(start)

        await self._clock.sleep(FAST_TAKE_SECONDS)

        return FAST_TAKE_TEXT

    async def aclose(self) -> None:
        """Hold nothing to cancel: this runner has no cache."""

    def steer(self, steer: SteerWorker, applied: SteerSink) -> None:
        """Take one amendment into every named run that is still spending its time.

        The whole of this fake's run is one tool boundary, so a run that is still going applies
        the steer at once and says so. A run whose time is already spent is past its last boundary
        and is recorded as refused, which leaves its stale answer to be fenced.

        Args:
            steer: The request, the runs to reach, and the spec and revision to take on.
            applied: Where this fake says a run really applied the steer.
        """
        for one_worker_id in steer.worker_ids:
            live_run = self._live_runs.get(one_worker_id)

            if live_run is None:
                self.steers_refused.append(one_worker_id)

                continue

            past_its_last_boundary = live_run.chunks_left <= LAST_CHUNK

            if past_its_last_boundary:
                self.steers_refused.append(one_worker_id)

                continue

            self._live_runs[one_worker_id] = LiveRun(
                spec=steer.spec, revision=steer.revision, chunks_left=live_run.chunks_left
            )

            applied(one_worker_id, steer.revision)

    def _answer_for(self, question: str, revision: int) -> str:
        """Return what this run answers: the script's words for this question, or the fake's own.

        A demo scenario writes the answer a reviewer reads, so a scripted answer is served as it
        stands and says nothing about the revision. Anything not scripted falls back to the
        quoted answer every other test reads.

        Args:
            question: The request's question.
            revision: The revision the worker was started at.

        Returns:
            The answer text.
        """
        scripted = self._answers.get(question)

        if scripted is not None:
            return scripted

        quoted = answer_for(question, revision)

        return quoted

    def _duration_for(self, question: str, cost_class: CostClass) -> float:
        """Return how long this question takes to answer.

        Args:
            question: The request's question.
            cost_class: What the request was classified as costing.

        Returns:
            The override for this question, or the cost class's own duration.
        """
        override = self._durations.get(question)

        if override is not None:
            return override

        default_duration = DURATION_BY_COST_CLASS[cost_class]

        return default_duration

    def _failure_for(self, question: str, attempt: int) -> ScriptedFailure | None:
        """Return the failure scripted for one attempt at one question, or None to succeed.

        Args:
            question: The request's question.
            attempt: Which attempt this is, counted from one.

        Returns:
            The scripted failure, or None when this attempt is meant to answer.
        """
        script = self._failures.get(question)

        if script is None:
            return None

        index = attempt - FIRST_ATTEMPT

        attempt_is_past_the_script = index >= len(script)

        if attempt_is_past_the_script:
            return None

        scripted = script[index]

        return scripted
