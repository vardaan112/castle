"""The deterministic simulation: the fakes a demo runs on, and the timelines it runs.

These are not test doubles kept beside the tests. The terminal chat's fake mode and the web demo
both run on them, so they are production code that happens to be deterministic: one seed gives one
run, which is what makes a failure reproducible and a benchmark comparable.

``sim`` sits above ``actor`` and below ``cli`` in the import contracts. It has to be above the actor
because a fake intake answers with an ``IntakeResolved`` and a fake worker runner with a
``WorkerReported``, and it has to be below ``cli`` because ``simulate`` and ``benchmark`` drive it.
It imports no adapter, so the house rule that only ``app`` and ``cli`` wire adapters still holds.
"""
