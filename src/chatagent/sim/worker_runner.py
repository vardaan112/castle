"""ModelWorkerRunner: the model-backed worker, wearing the actor's ``WorkerRunner`` shape.

``workers`` sits below ``actor`` in the import layering, so ``Worker`` cannot name ``StartWorker``,
``ChatContext`` or the two inputs the protocol returns. This translates between them and does
nothing else: the ids come from the effect the actor decided, and the revision, the answer and the
tool calls come from the run. It sits beside ``FakeWorkerRunner`` so a scenario can plug in either.

A steer goes straight to the worker's own queue, and each run's acknowledgement is bound to the
worker id it was started under.
"""

from functools import partial

from chatagent.actor.chat_actor import ChatContext, SteerSink
from chatagent.actor.effects import StartFastTake, StartWorker, SteerWorker
from chatagent.actor.inputs import WorkerErrored, WorkerReported
from chatagent.domain.ids import Revision, WorkerId
from chatagent.workers.worker import Worker, WorkerAnswer, WorkerJob

__all__ = ["ModelWorkerRunner"]


class ModelWorkerRunner:
    """Runs one request on a real ``Worker`` and reports it as the actor's own input."""

    def __init__(self, worker: Worker) -> None:
        """Hold the worker every run goes through.

        Args:
            worker: The tool loop, already wired to its model, tools and cache.
        """
        self._worker = worker

        self.jobs: list[WorkerJob] = []

        self.steers_accepted: list[tuple[WorkerId, Revision]] = []

        self.steers_taken: list[tuple[WorkerId, Revision]] = []

        self._sinks: dict[WorkerId, SteerSink] = {}

    async def fast_take(self, start: StartFastTake) -> str | None:
        """Ask the worker for one sentence to post while the real answer is still running.

        It is the worker's own model call, with no tools and a short cap, so a take cannot read
        the market and cannot become a second answer racing the first. A take that fails comes
        back as ``None``: the chat loses a courtesy, not an answer.

        Args:
            start: The request, revision and spec to take a pass at.

        Returns:
            The take's text, or ``None`` when there is nothing worth posting.
        """
        taken = await self._worker.fast_take(start.spec, start.revision)

        return taken

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Answer one request and hand the outcome back in the actor's own shape.

        Args:
            start: The request, revision, attempt and worker id to run.
            context: What the chat looks like around the request.

        Returns:
            The answer or the failure, as the input the actor should process.

        Raises:
            asyncio.CancelledError: If the actor cancelled this run, which reports nothing.
        """
        acknowledge = partial(self._steer_applied, start.worker_id)

        job = WorkerJob(
            chat_id=context.chat_id,
            request_id=start.request_id,
            worker_id=start.worker_id,
            revision=start.revision,
            spec=start.spec,
            recent_messages=context.recent_messages,
            steer_applied=acknowledge,
        )

        self.jobs.append(job)

        try:
            outcome = await self._worker.run(job)
        finally:
            self._sinks.pop(start.worker_id, None)

        if isinstance(outcome, WorkerAnswer):
            reported = WorkerReported(
                request_id=start.request_id,
                revision=outcome.revision,
                worker_id=start.worker_id,
                attempt=start.attempt,
                answer=outcome.answer,
                model_call_id=outcome.model_call_id,
                tool_calls=outcome.tool_calls,
            )

            return reported

        errored = WorkerErrored(
            request_id=start.request_id,
            revision=outcome.revision,
            worker_id=start.worker_id,
            attempt=start.attempt,
            reason=outcome.reason,
            retry_after=outcome.retry_after,
        )

        return errored

    async def aclose(self) -> None:
        """Cancel the fetches the shared cache still has running."""
        await self._worker.aclose()

    def steer(self, steer: SteerWorker, applied: SteerSink) -> None:
        """Put one amendment in every named run's queue, for its next tool boundary.

        ``steers_accepted`` records only the runs that really took one into their queue, so a
        test cannot mistake a steer the worker refused outright for one it went on to miss.

        Args:
            steer: The request, the runs to reach, and the spec and revision to take on.
            applied: Where a run says it has really applied the steer.
        """
        for one_worker_id in steer.worker_ids:
            self._sinks[one_worker_id] = applied

            landed = self._worker.steer(one_worker_id, steer.spec, steer.revision)

            if landed:
                self.steers_accepted.append((one_worker_id, steer.revision))

    def _steer_applied(self, worker_id: WorkerId, revision: Revision) -> None:
        """Pass one run's acknowledgement on to whoever asked for the steer.

        Args:
            worker_id: The run that applied it.
            revision: The revision that run is now answering.
        """
        self.steers_taken.append((worker_id, revision))

        sink = self._sinks[worker_id]

        sink(worker_id, revision)
