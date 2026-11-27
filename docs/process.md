# How this was built

A note on process, because the repository's shape is a consequence of it.

## AI tools were used, heavily

This was built with Claude Code. Castle's brief allows it, so here is the specific version rather
than a disclaimer: the code, the tests, the docstrings and these documents were written in a long
series of sessions, each one given a part of `SPEC.md` to implement and the conventions in
`CLAUDE.md` to work within. A human set the spec, the conventions and the budget, read the reports
and decided what landed.

What that means for a reviewer: **the guardrails in this repository exist because the author
needed them.** A model that writes a test and the code it tests in the same breath will write a
test that passes. Most of what follows is an answer to that.

## The loop, per part

1. **Read the spec first.** `SPEC.md` is the source of truth and is never edited.
2. **Plan.** Name the files that will be touched and the tests that will be written, before
   writing code.
3. **Build with tests alongside.** Pure code gets table-driven tests; anything with time gets a
   fake clock.
4. **Sweep.** Four reviewers with fresh context and only the diff: a spec checker, a test
   adversary, a conventions auditor, and from part 4.3 a concurrency reviewer. Every finding is
   fixed or declined with a reason.
5. **Gate.** `make check` must pass — at every commit, not only at a part boundary.
6. **Record.** Spec deviations and design rulings to `DECISIONS.md`; declined findings and known
   limits to `KNOWN_LIMITS.md`.
7. **Report**, then commit.

## Blind tests

For several parts the tests were written by a session that had not seen the implementation — it
was given the spec section and the public signatures only. A test written against the spec fails
when the code disagrees with the spec. A test written against the code passes whatever the code
does, which is the failure mode this guards against.

## Plants

A test that passes proves nothing on its own: it may be asserting something that cannot fail. So
the discipline throughout is to **break the thing on purpose and watch the test fail.** This
caught more than it should have:

- A plant whose anchor text did not exist in the file, so nothing was planted and the "pass" was
  an empty run. The fix was to assert the anchor occurs exactly once before trusting the result.
- A state machine whose rules settled after every question, so nothing was ever in flight when a
  cancel arrived — a planted bug in the cancel path survived three versions of the test.
- A reference model that read its expectations back from the actor, so it could not notice the
  actor failing to act.

## The ledgers

`DECISIONS.md` and `KNOWN_LIMITS.md` are load-bearing, not decoration. `test_conventions.py` holds
each live row's quoted literals and backticked identifiers against the tree, so a row that names a
symbol which no longer exists fails the build. A sibling guard does the same for coverage: it fails when a
reason is recorded for omitting a file that is no longer omitted. That table lives in
`test_conventions.py` rather than in a ledger, but the shape is the same, and an exemption
outliving the thing it excused is the kind of rot that normally sits unnoticed for months.

## What the test tiers are for

| Tier | What it is for |
| --- | --- |
| unit | one module's behaviour, including its refusals |
| contracts | a suite per port for five of the six, run against every adapter, so two implementations cannot drift. `ports/model.py` has three adapters and no suite, which is the gap the tier exists to close |
| scenarios | a rendered transcript per scenario, held against a golden |
| sim | thousands of seeded runs checking invariants that must hold for every run |
| crash | a process killed at four boundaries, recovering with no duplicate answer |
| ui | the demo page driven in a real browser |
| redpanda | the event store contract against a real broker, skipped without one |
| live | the real model and the real market, deselected by default |

## What went wrong, and what it cost

Worth knowing, because the repository carries the scars:

- **A composition root was impossible for three parts** because an import contract counted
  indirect imports. The contract was right and the design was right; what was missing was a
  ruling. It is `allow_indirect_imports` on one contract now, and the ruling is written down.
- **CI disagreed with a laptop for five cycles.** Two real defects: a drain that never waited for
  work running on a thread, and a crash detector that only looked inside the message loop while
  the worker died asynchronously. Both were found by instrumenting until the numbers contradicted
  each other, not by guessing.
- **A measurement was wrong in its own favour** more than once. A calibration that said all eight
  tools were touched had only ever seen four, because the wrapper that counted them wrapped the
  market and not the tool runner.

## Running it yourself

`make install`, then `make check`. The README has the rest.
