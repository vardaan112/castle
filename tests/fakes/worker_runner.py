"""ModelWorkerRunner: the model-backed worker, wearing the actor's ``WorkerRunner`` shape.

``workers`` sits below ``actor`` in the import layering, so ``Worker`` cannot name ``StartWorker``,
``ChatContext`` or the two inputs the protocol returns. This translates between them and does
nothing else: the ids come from the effect the actor decided, and the revision, the answer and the
tool calls come from the run. It sits beside ``FakeWorkerRunner`` so a scenario can plug in either.
"""

from chatagent.actor.chat_actor import ChatContext
from chatagent.actor.effects import StartWorker
from chatagent.actor.inputs import WorkerErrored, WorkerReported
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

    async def run(self, start: StartWorker, context: ChatContext) -> WorkerReported | WorkerErrored:
        """Answer one request and hand the outcome back in the actor's own shape.

        Args:
            start: The request, revision, attempt and worker id to run.
            context: What the chat looks like around the request.

        Returns:
            The answer or the failure, as the input the actor should process.

        Raises:
            asyncio.CancelledError: If the actor cancelled this worker, which reports nothing.
        """
        job = WorkerJob(
            chat_id=context.chat_id,
            request_id=start.request_id,
            worker_id=start.worker_id,
            revision=start.revision,
            spec=start.spec,
            recent_messages=context.recent_messages,
        )

        self.jobs.append(job)

        outcome = await self._worker.run(job)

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
