"""The scripted model: a ``ModelClient`` that answers from a list the test wrote by hand.

A unit test needs a model whose answers it chose, in the order it chose them, and it needs to see
what the system actually asked. ``ScriptedModel`` is that: a sequence of steps served one per call,
and a ``calls`` property holding every request it received.

A step is one of three things, because the three are what a test needs and nothing more. A
``ModelResponse`` is served as it stands. A ``ModelError`` instance is **raised**, which is how a
test drives the retry and apology paths without a provider. A callable is given the request and
returns the response, which is how a test answers differently depending on what was asked, for
instance echoing back the tool the request demanded.

Running off the end of the script raises ``ScriptExhaustedError``, which is deliberately **not** a
``ModelError``. A provider failure is part of the system's world and part 6.5's retry rules key on
that taxonomy; a script that ran out is a bug in the test, and a worker that retried it or
apologised for it would be hiding that bug rather than reporting it. The same reasoning covers
``ExpectationFailedError``.

The expectation is the one place this adapter accepts two styles, on purpose. A check written as a
plain ``assert`` inside the callable reads best in a pytest failure, so a callable that raises is
served by letting its exception propagate untouched; a check written as a predicate is served by
treating a returned ``False`` as a rejection. Returning ``None`` or ``True`` passes. The whole
point of the expectation is to make a *wrong* request fail at the call that made it rather than
three assertions later, so both spellings are cheaper to support than to argue about.
"""

from collections.abc import Callable, Sequence

from chatagent.ports.model import ModelError, ModelRequest, ModelResponse

__all__ = [
    "ExpectationFailedError",
    "RequestExpectation",
    "ScriptExhaustedError",
    "ScriptStep",
    "ScriptedModel",
]

ScriptStep = ModelResponse | ModelError | Callable[[ModelRequest], ModelResponse]

RequestExpectation = Callable[[ModelRequest], bool | None]


class ScriptExhaustedError(Exception):
    """A scripted model was called more times than its script has steps to serve."""


class ExpectationFailedError(Exception):
    """A scripted model's expectation callable rejected the request it was given."""


class ScriptedModel:
    """A model client that serves a written script in order and records what it was asked."""

    def __init__(
        self,
        steps: Sequence[ScriptStep],
        expectation: RequestExpectation | None = None,
    ) -> None:
        """Hold the script, and the expectation every request will be checked against.

        Args:
            steps: What to serve, one step per call, in order. A ``ModelResponse`` is returned, a
                ``ModelError`` is raised, and a callable is called with the request and its return
                value is returned. An empty sequence means the first call is already past the end.
            expectation: Called with every request before the step for it is served, or None to
                check nothing. It may raise for itself, which this adapter does not interfere
                with, or return False to be reported as ``ExpectationFailedError``.
        """
        self._steps: tuple[ScriptStep, ...] = tuple(steps)

        self._expectation = expectation

        self._received_requests: list[ModelRequest] = []

        self._next_step_index = 0

    @property
    def calls(self) -> tuple[ModelRequest, ...]:
        """Every request this model has been given, in the order it received them.

        A request that the expectation rejected, or that ran past the end of the script, is in
        here too: the list is what the model was *asked*, not what it managed to answer.

        Returns:
            A snapshot of the requests received so far, which a caller may keep.
        """
        received_requests = tuple(self._received_requests)

        return received_requests

    async def create(self, request: ModelRequest) -> ModelResponse:
        """Serve the next step of the script.

        The request is recorded first, then checked, then served, so a rejected request and a
        request past the end of the script both still show up in ``calls``. A rejected request
        consumes no step, because the expectation failing says nothing about the script.

        Args:
            request: The call to serve.

        Returns:
            The step's response, either the one written in the script or the one its callable
            built from this request.

        Raises:
            ExpectationFailedError: If the expectation returned False for this request.
            ScriptExhaustedError: If every step has already been served.
            ModelError: The step itself, when the step is an error to raise.
        """
        self._received_requests.append(request)

        call_number = len(self._received_requests)

        if self._expectation is not None:
            verdict = self._expectation(request)

            if verdict is False:
                rejection_message = (
                    f"the expectation rejected call {call_number}: purpose "
                    f"{request.purpose!r}, model {request.model!r}"
                )

                rejection_error = ExpectationFailedError(rejection_message)

                raise rejection_error

        step_count = len(self._steps)

        if self._next_step_index >= step_count:
            exhausted_message = (
                f"the script holds {step_count} steps and call {call_number} has none left: "
                f"purpose {request.purpose!r}, model {request.model!r}"
            )

            exhausted_error = ScriptExhaustedError(exhausted_message)

            raise exhausted_error

        current_step = self._steps[self._next_step_index]

        self._next_step_index = self._next_step_index + 1

        if isinstance(current_step, ModelResponse):
            scripted_response = current_step

            return scripted_response

        if isinstance(current_step, ModelError):
            raise current_step

        built_response = current_step(request)

        return built_response
