<!-- Vardaan: replace with your own opener -->

# Castle

[![gate](https://github.com/vardaan112/castle/actions/workflows/ci.yml/badge.svg)](https://github.com/vardaan112/castle/actions/workflows/ci.yml)

A group chat where a bot answers several questions at once, keeps the answers in an order a reader
can follow, and copes when somebody changes their mind halfway through. Castle is the system; the
bot it runs answers to **Rook**, which is the name you will see in the screenshots and the demo. Three people ask about
their portfolios in the same minute; one question is quick, one needs a chart, one is a deep dive.
The quick answer should not wait behind the deep one, every answer has to say which question it
belongs to, and a question that was amended or called off must never be answered as it first
stood. **Models judge; code decides.** A classifier reads intent and a worker writes prose, but
what gets posted, in what order, and whether it is still wanted are decided by an event log and a
state machine.

![Rook answering several questions at once, with the live system pane beside the chat](docs/demo.gif)

Three people ask at once, one changes their mind, one calls theirs off. The right-hand pane is the
system itself: the six stations a request passes through, one lane per request in arrival order,
and the event log every one of those views is folded from.

![Rook answering two overlapping questions](docs/img/1-overlapping-questions.png)

A recording of the full demo is at [`docs/demo.webm`](docs/demo.webm).
`uv run python scripts/demo.py --gif` records it again and converts it, and
`--gif --from docs/demo.webm` converts the recording already there without driving a browser.

## Quick start

Fake mode needs no keys and no network:

```bash
make install
uv run castle-web --mode fake      # http://127.0.0.1:8000
```

Real mode needs two keys in `.env`:

```bash
ANTHROPIC_API_KEY=...   # the classifier and the workers
MASSIVE_API_KEY=...     # market data; without it the fixture market answers
```

```bash
uv run castle-web --mode real
```

There is a terminal chat too, where one window acts as the whole group:

```bash
uv run castle-chat            # type "alice: what's the price of NVDA?"
```

## How it answers the brief

### Parallel work, in an order a reader can follow

"Ordered" here means four specific things, each held by a test:

- **Acknowledgements go out in arrival order.** A 👀 on your message is the promise that it was
  heard, and it lands before any answer does.
- **Every answer quotes its question.** With several answers in flight, the quote is what tells a
  reader which one this is.
- **Dependency chains stay in order.** "and how does that compare to AMD?" waits for the NVDA
  answer it depends on, even though it is quicker.
- **Nothing stale is ever posted.** An answer carries the revision it was computed at, and a
  revision behind the request's current one is discarded rather than sent.

### Changing your mind mid-run

| What happens | What the system does |
| --- | --- |
| Amend while the worker is early in its run | **steers** it: same worker, new instructions |
| Amend when the run is older, or the tickers changed | **restarts** it, cancelling the first |
| Amend after the answer was posted | answers the new question and says the old one is already out |
| Cancel | stops the worker, releases its slot, acknowledges with 👌 |

### Router, or one runtime with subagents?

Neither on its own. A **router** that hands each message to a model loses the ordering, because
nothing above the models knows what else is in flight. **One runtime with subagents** keeps the
ordering but puts the decisions inside a model, where they cannot be tested or replayed.

Castle is the hybrid: one `ChatActor` per chat is the only writer, every change is an appended
event, and state is a fold over those events. Models are asked only what they are good at --
"what did this person mean?" and "write this answer" -- and their output is schema-bound and
validated before it reaches a decision.

```mermaid
flowchart LR
    M[chat members] -->|messages| G[ChatGateway]
    G --> R[ActorRegistry]
    R --> A[ChatActor, one per chat]
    A -->|appends| L[(event log)]
    L -->|folds to| S[ChatState]
    S --> D[decide]
    D --> A
    A -->|asks| I[intake: what did they mean?]
    A -->|starts| W[workers: write the answer]
    A -->|hands posts to| O[outbox]
    O -->|at most once per post key| G
    I -.->|judges| MODEL[models]
    W -.->|judges| MODEL
```

## Evidence

Every number below is produced by a named command. The ones with a report path are written to a
file in `.reports/`; the rest are what the named command prints.

| Claim | Number | Where it comes from |
| --- | --- | --- |
| Parallel beats serial on a mixed workload | 16 questions: **176.6s serial, 36.6s parallel, 4.83x**, peak 8 workers | `make bench` → `.reports/benchmark.md` |
| The classifier reads intent correctly | **69/72 kinds (95.8%)**, **72/72 targets (100%)**, **5/6 cancel targets** | `uv run eval-intake --live` → `.reports/intake-eval.md` |
| The simulation finds no broken invariant | 1,000 seeds and 250 crash seeds, **14 passed** | `make sim-ci` |
| A crash never costs a duplicate answer | every crash seed, at four boundaries | `tests/sim/test_crash_seeds.py` |
| Recorded sessions replay with no network | three sessions, empty diff | `uv run replay` |
| Budgets come from measurement, not guesswork | 12 live runs, all 8 tools touched | `uv run calibrate` → `.reports/calibration-live.md` |
| Coverage | **100%** on `domain/`, `ports/`, `actor/`, `outbox/`, four `intake/` modules, `app/wiring.py` and the named adapters; 90% floor overall | `make coverage` |

## Key decisions

The dozen calls that shaped everything else, and what each one was weighed against.

| Decision | What was chosen | Why |
| --- | --- | --- |
| Source of truth | an append-only event log, folded to state | a decision you can replay is a decision you can test |
| Who may write | one `ChatActor` per chat, and nothing else | the single writer is what makes optimistic concurrency enough |
| Staleness | every answer carries a revision, and a stale one is discarded | the alternative is posting an answer to a question nobody asked any more |
| Steer or restart | steer if the tickers match and the run is young, else restart | a restart is correct but wasteful; a steer is cheap but only safe while the run is early |
| At-most-once posting | a `post_key` per answer, held by the gateway | the failure a member notices first is seeing one answer twice |
| Kafka's role | per-chat arrival order only | Kafka cannot order answers, and saying so stops anybody relying on it |
| Concurrency on Redpanda | one writer per chat, assumed and stated | Kafka has no compare-and-set, so no adapter over it can refuse another process's stale write |
| Budgets | p95 of live runs, doubled, with floors | measured against the real market, because a fixture answers instantly |
| Intake targeting | a reply to your own live request is authoritative | it is the one signal that cannot be misread |
| Ambiguity | two live requests and a bare reference asks which | guessing is worse than asking |
| Layering | eight import contracts, checked in CI | a layering nothing enforces is a layering that has already rotted |
| Models in the loop | judged, never trusted: schema-bound and validated | a model that returns a shape the code cannot use is a bug caught at the boundary |

## Honest limitations

I kept a running list of what this does not do, one entry per mechanism, and the list below is
the part of it a reader should see first. The first four are properties of the design rather than
of any one module, and they are written down here because here is where a reader will look:

1. **Everybody in a chat sees everybody's portfolio answers.** There is no per-member privacy; a
   portfolio question answered in a group chat is answered to the group.
2. **Chat text reaches prompts.** Intake's output is schema-bound and validated before it reaches
   any decision, and workers have read-only tools, so the blast radius is bounded -- but a member
   can still put words in front of a model.
3. **A refused post is silent.** If the platform rejects an answer for good, the log records the
   attempt and nobody in the chat is told.
4. **A cancel is acknowledged only by a reaction.** If you miss the 👌, nothing says the question
   was dropped.
5. **Two processes writing one chat both succeed on Redpanda.** Kafka has no compare-and-set. The
   single-writer assumption is stated, not enforced.
6. **In fake mode the bot answers small talk.** The oracle decides by shape, so "anyone want
   lunch?" is a question to it. Telling small talk from a question is a judgement only the real
   classifier makes.
7. **A folded actor loses the first message routed to it.** Reproduced over sqlite and recorded as
   NEEDS-REVIEW; it does not show in a fresh process.
8. **`get_fundamentals` reports no P/E and no trailing revenue.** Massive's overview carries
   neither, and inventing them from other figures would be worse than saying so.
9. **Two processes on one store don't share a lease.** The second fails fast on its first append
   instead of double-posting. A lease is the next step.

## What I would do next

- **A real platform gateway.** `ChatGateway` has two implementations and a contract suite; Slack
  or iMessage is a third, not a rewrite.
- **A durable workflow engine.** Temporal or Restate would survive a process death without the
  replay this design does by hand.
- **Speculative start with adoption.** Begin a worker on a question before the classifier returns,
  and adopt the run if the classification matches; today the classifier is on the critical path.
- **Evals from real chat logs.** The 72 labelled cases were written by hand, so they test the
  cases somebody thought of. Real transcripts would show which bursts the rules and the classifier
  actually disagree about.
- **Per-user fairness.** The scheduler is global and cost-aware but has no notion of one member
  monopolising the workers.
- **Thinking-aware budgets.** Extended thinking spends tokens the current budgets count but do not
  anticipate.

## Testing

| Command | What it proves | Roughly |
| --- | --- | --- |
| `make check` | lint, types, the eight import contracts, every test but the three marked tiers, the coverage bars | about 130s, budgeted at 150s |
| `make ci` | the above plus 1,000 simulated seeds and 250 crash seeds | about 220s |
| `make sim` | 2,000 seeds and 500 crash seeds | a few minutes |
| `make sim-big` | 10,000 seeds | long; run it once |
| `make deep` | the whole suite under Hypothesis's deep profile | about 80 minutes |
| `make ui-test` | the demo page driven in a real browser | about 40s |
| `make redpanda-test` | the event store contract against a real broker | needs docker |
| `make bench` | the parallel-versus-serial benchmark | seconds |
| `uv run eval-intake --live` | the classifier against 72 labelled cases | 60 model calls |

## Repo map

| Path | What lives there |
| --- | --- |
| `src/chatagent/domain/` | pure state, events, policy; no I/O, no clock, no randomness |
| `src/chatagent/ports/` | the interfaces everything else is written against |
| `src/chatagent/actor/` | the chat actor, the decision function, the scheduler |
| `src/chatagent/intake/` | turning a burst of messages into a decision |
| `src/chatagent/workers/` | running a model with tools to produce one answer |
| `src/chatagent/outbox/` | posting at most once per post key |
| `src/chatagent/adapters/` | the edge: models, markets, stores, gateways, clocks, ids |
| `src/chatagent/sim/` | the deterministic simulation and the crash harness |
| `src/chatagent/app/` | the composition root and the web server |
| `src/chatagent/cli/` | the commands: chat, web, simulate, replay, benchmark, calibrate, eval-intake |
| `tests/contracts/` | a suite per port for five of the six, run against every adapter |
| `.reports/` | every measurement this README quotes (not committed) |
