# Spec: Parallel group-chat agent (Castle Option 3)

A Python system that answers many questions in a group chat at once, keeps the answers clear and ordered, and handles edits and cancels mid-run. Models make judgments; code makes every decision that must be right. This spec is the source of truth for every Claude Code prompt.

Part A is the system spec (sections 1 to 13). Part B is the build plan: 41 small parts, each one Claude Code prompt.

---

# PART A: SYSTEM SPEC

## 1. Goal, demo and design rules

**The demo in one sentence:** a browser group chat where you play three members at once, fire off overlapping questions, edit and cancel them mid-run, and watch the bot answer each one correctly, in a clear order, while a live event panel shows exactly why.

**What the demo must show**

1. A 2-second question answered before a 3-minute one that was asked first, each answer quoting its question.
2. "Actually make it 5 years" mid-run: one answer, on the new version. The old version is never posted.
3. "Never mind" mid-run: nothing posted.
4. An edit after the answer was posted: rejected as too late and answered as a follow-up.
5. "How does that compare to AMD?" waits for the answer it refers to.
6. Members chatting with each other: the bot stays quiet.
7. Kill the server mid-run, restart, and the chat recovers from the event log with no duplicate posts.
8. A replay of a recorded session produces the same transcript with zero model calls.
9. A simulation run of thousands of random timelines with every invariant passing.

**Design rules (every module follows these)**

| Rule | Meaning in code |
| --- | --- |
| Models judge, code decides | A model output is a proposal. Code validates it against the state machine before anything happens. |
| One writer per chat | Only the chat actor changes a chat's state or posts to it. Workers return results; they never post. |
| Events are the truth | Every change is an appended event. Current state is a fold over events. Nothing is updated in place. |
| Everything nondeterministic is injected | Clock, ID generation, randomness, model calls, market data and the chat gateway are interfaces with fake versions. |
| Pure core, thin edges | Decision logic is pure functions of (state, event). I/O lives at the edges. |
| Typed everywhere | Pydantic models for every message, event and tool schema. Pyright in strict mode. |
| Safe when unsure | Low-confidence intake never cancels or amends. It creates a new request or asks. |

**Out of scope:** real trading or any side effect, real iMessage or WhatsApp integration, authentication, multi-process scaling.

## 2. Stack and repo layout

| Concern | Choice | Why |
| --- | --- | --- |
| Language and runtime | Python 3.12, asyncio | One process, real concurrency for I/O-bound model calls, easy cancel. |
| Packaging | uv, `pyproject.toml` | Fast, one lockfile. |
| Schemas | Pydantic v2 | Typed events, tool schemas generated from models. |
| Models | `anthropic` SDK, strict tool use | Grammar-constrained tool inputs. Model names live in config. |
| Event store | SQLite via `aiosqlite`, behind `EventStore` | Zero setup, durable, inspectable. |
| Optional log | Redpanda in docker compose, behind `EventStore` | Stretch goal: shows where Kafka plugs in. |
| Web | FastAPI + WebSocket, one static HTML page | Chat UI and event panel without a frontend build. |
| Market data | Massive (formerly Polygon.io) behind `MarketData` | Castle provides the key. Fake version for tests. |
| Logging | `structlog`, JSON lines | Every log line carries `chat_id`, `request_id`, `revision`. |
| Tests | pytest, pytest-asyncio, Hypothesis | Unit, simulation and property tests. |
| Quality | ruff (lint + format), pyright strict, pre-commit | One command keeps the repo clean. |

**Repo layout**

```
castle-chat-agent/
  CLAUDE.md                 # conventions for Claude Code (section 13)
  SPEC.md                   # this file
  pyproject.toml
  docker-compose.yml        # optional Redpanda
  src/chatagent/
    domain/                 # pure: no I/O, no asyncio
      ids.py                # ChatId, RequestId, MessageId, UserId, Seq, Revision
      messages.py           # ChatMessage, Reaction, OutgoingPost
      requests.py           # Request, RequestSpec, RequestState
      events.py             # Event union (discriminated)
      state_machine.py      # allowed transitions, transition()
      chat_state.py         # ChatState + apply(event) fold
      policy.py             # outbox ordering + fencing rules
    ports/                  # interfaces (typing.Protocol)
      clock.py  ids.py  event_store.py  model.py
      market_data.py  gateway.py
    adapters/               # real + fake implementations of ports
      clock_real.py  clock_fake.py
      store_sqlite.py  store_memory.py  store_redpanda.py
      model_anthropic.py  model_scripted.py
      market_massive.py  market_fake.py
      gateway_web.py  gateway_memory.py
    intake/
      rules.py              # deterministic pre-classification
      classifier.py         # strict tool call + validation
      debounce.py           # collect window
    workers/
      worker.py             # tool loop, steering, cancel
      tools.py              # tool registry + schemas
      cache.py              # tool-result cache
      scheduler.py          # slots, priorities, hedging
    actor/
      chat_actor.py         # the per-chat loop
      registry.py           # chat_id -> actor
    outbox/
      outbox.py             # release, fence, idempotent post
    app/
      server.py             # FastAPI + WebSocket
      static/index.html     # chat UI + event panel
      config.py             # pydantic-settings
    cli/
      replay.py  simulate.py  eval_intake.py
  tests/
    unit/  sim/  golden/  intake_eval/  scenarios/
```

The import rule that keeps it maintainable: `domain` imports nothing from the project. `ports` imports only `domain`. Everything else depends inward. An import-linter check enforces it.

## 3. Domain model

All models are frozen Pydantic models. IDs are `NewType` strings so they cannot be mixed up.

```python
class ChatMessage(BaseModel, frozen=True):
    message_id: MessageId
    chat_id: ChatId
    sender: UserId
    text: str
    reply_to: MessageId | None      # platform reply/quote target
    received_at: datetime           # from Clock, never datetime.now()
    seq: Seq                        # per-chat, stamped at ingest

class RequestSpec(BaseModel, frozen=True):
    question: str                   # standalone rewrite, no pronouns
    tickers: list[str]
    as_of: datetime                 # market data frozen to this time
    cost_class: Literal["quick", "medium", "deep"]

class Request(BaseModel, frozen=True):
    request_id: RequestId
    chat_id: ChatId
    requester: UserId
    origin_message_id: MessageId    # what the answer quotes
    seq: Seq                        # arrival order
    revision: Revision              # starts at 1, +1 per amendment
    spec: RequestSpec
    state: RequestState
    depends_on: frozenset[RequestId]
    replaces: RequestId | None      # cancel/replace chain (FIX-style)
    posted_revision: Revision | None
```

**Events** form one discriminated union on a `type` field. Every event carries `event_id`, `chat_id`, `at` (from Clock) and `causation_id` (the event that caused it).

| Event | Emitted when | Key fields |
| --- | --- | --- |
| `MessageReceived` | Gateway delivers a message | message |
| `BurstCollected` | Debounce window closes | message_ids |
| `IntakeDecided` | Rules or classifier return | decision (full classifier output), source (`rule` or `model`), model_call_id |
| `RequestCreated` | Decision is `new` | request |
| `RequestAmended` | Valid amendment | request_id, new_revision, new_spec |
| `AmendRejected` | Amend arrives after posting | request_id, reason, follow_up_request_id |
| `RequestCancelled` | Valid cancel | request_id |
| `WorkerStarted` | Scheduler grants a slot | request_id, revision, attempt, worker_id |
| `WorkerSteered` | Amendment injected at a tool boundary | request_id, revision |
| `ToolCalled` | Worker calls a tool | request_id, tool, args_hash, cache_hit |
| `ResultReady` | Worker returns | request_id, revision, answer, attempt |
| `ResultDiscarded` | Outbox fences a stale result | request_id, revision, reason |
| `PostIntended` | Outbox decides to post | post_key, payload |
| `PostConfirmed` | Gateway confirms | post_key, platform_message_id |
| `ChatterIgnored` | Decision is `chatter` | message_id |

`PostIntended` before `PostConfirmed` is the transactional outbox: after a crash, an intended post with no confirmation is retried with the same `post_key`, and the gateway drops duplicates.

## 4. Request state machine

A request can change until it is posted, never after.

```
                 amend after result: discard it, revision + 1, rerun
             +--------------------------------------------------+
             v                                                  |
 WAITING --> QUEUED --> RUNNING --> READY ---------------------> POSTED
   |           |         |  ^ amend: steer (revision + 1)  |        |
   |           |         +--+                              |        | amend after post
   +-----------+---------+---------------------------------+        v
                         | cancel from any earlier state       new follow-up request
                         v
                     CANCELLED          (RUNNING --retries exhausted--> FAILED)
```

`state_machine.py` holds the only definition of legal moves. `transition(request, event) -> Request` raises `IllegalTransition` for anything not in this table, and the actor logs and drops it.

| From | Trigger | To | Side effect |
| --- | --- | --- | --- |
| (none) | `RequestCreated`, has unfinished dependencies | WAITING | none |
| (none) | `RequestCreated`, no dependencies | QUEUED | ask scheduler for a slot |
| WAITING | last dependency posted | QUEUED | ask scheduler for a slot |
| QUEUED | `WorkerStarted` | RUNNING | none |
| RUNNING | `ResultReady` with current revision | READY | outbox checks release |
| RUNNING | `ResultReady` with old revision | RUNNING | `ResultDiscarded` |
| READY | outbox releases | POSTED | `PostIntended`, then `PostConfirmed` |
| WAITING, QUEUED | `RequestAmended` | same | spec replaced, revision + 1 |
| RUNNING | `RequestAmended` | RUNNING | revision + 1, steer or restart (section 8) |
| READY | `RequestAmended` | QUEUED | result discarded, revision + 1 |
| POSTED | amend attempt | POSTED | `AmendRejected`, new follow-up request |
| WAITING, QUEUED, RUNNING, READY | `RequestCancelled` | CANCELLED | cancel worker task |
| RUNNING | retries exhausted | FAILED | post a short apology quoting the question |

POSTED, CANCELLED and FAILED are terminal.

## 5. Event store and projections

```python
class EventStore(Protocol):
    async def append(self, chat_id: ChatId, events: Sequence[Event],
                     expected_version: int) -> int: ...   # optimistic concurrency
    async def read(self, chat_id: ChatId, after: int = 0) -> list[StoredEvent]: ...
    async def chats(self) -> list[ChatId]: ...
    def subscribe(self) -> AsyncIterator[StoredEvent]: ...  # feeds the UI event panel
```

- **SQLite table:** `events(chat_id, version, event_id UNIQUE, type, at, payload_json)`, primary key `(chat_id, version)`. `expected_version` must match the chat's current version, which catches a second writer by mistake.
- **Projection:** `ChatState.apply(event) -> ChatState` is a pure fold. `ChatState` holds requests by id, the message index, `next_seq`, the open clarifying question per user, and posted keys. Rebuild = fold every event from version 0.
- **Snapshots:** skipped for the demo. Note the hook in `ChatState` so it can be added.
- **Recorded model calls:** every model call is stored with its request, response and `model_call_id`. `IntakeDecided` and `ResultReady` reference it. Replay mode serves these instead of calling Claude, which makes replays deterministic and free.
- **Crash recovery on startup:** for each chat, rebuild state; re-queue RUNNING requests at their current revision (attempt + 1); re-send any `PostIntended` without a `PostConfirmed` using the same `post_key`.
- **Redpanda adapter (stretch):** same `EventStore` interface. Topic `chat-events`, key = `chat_id`, one producer per process. Reads rebuild from the topic. The point to make: it gives durability and replay; ordering of answers still lives in the outbox.

## 6. Chat actor

One `ChatActor` per `chat_id`, created lazily by `ActorRegistry`. It owns one `asyncio.Queue` of inputs and processes them one at a time. It is the only code that appends events for its chat or calls the gateway's `post`.

**Inputs to the queue**

| Input | From |
| --- | --- |
| `Incoming(message)` | gateway |
| `BurstClosed(user_id)` | debounce timer |
| `IntakeResult(decision)` | intake task |
| `WorkerResult(request_id, revision, answer)` | worker |
| `WorkerFailed(request_id, revision, error)` | worker |
| `SlotGranted(request_id)` | scheduler |

**Loop** (every step: decide with pure functions, append events, then do side effects)

```python
async def run(self):
    while True:
        item = await self.inbox.get()
        events = decide(self.state, item, self.clock.now())   # pure
        self.version = await self.store.append(self.chat_id, events, self.version)
        for e in events:
            self.state = self.state.apply(e)
        await self.effects(events)   # start/steer/cancel workers, schedule intake, post
```

**Rules the actor enforces**

- Intake runs as a separate task, so a slow classifier never blocks the queue. Its result comes back as an input.
- Debounce: messages from the same user inside `burst_window_ms` (default 600) are merged into one burst before intake. A reply-to or a stop word closes the window at once.
- Per-chat limits: at most `max_workers_per_chat` RUNNING (default 4). Global limit lives in the scheduler.
- Every `effects` call is idempotent, keyed by event id, so a crash between append and effect is safe to retry.
- `decide` and `apply` never await, never read the clock directly and never call a model. They are unit tested with plain inputs.

## 7. Intake classifier

Intake turns a burst of messages into one `IntakeDecision`. Rules run first. The model only sees what rules could not settle.

**Step 1: deterministic rules** (`intake/rules.py`, pure)

| Check | Result |
| --- | --- |
| Message replies to one of the bot's acks or answers | target = that request; class from the text (stop words mean cancel) |
| Text matches a stop phrase ("never mind", "cancel", "stop") and the sender has exactly one live request | cancel that request |
| Bot has an open clarifying question to this sender | class = answer, target = that request |
| No @mention, no question mark, no live request from the sender, and `require_mention` is on | chatter |

**Step 2: model** (`intake/classifier.py`), one strict tool call with `tool_choice` forced to `classify_message`.

```python
def classify_tool(live: list[Request]) -> dict:
    ids = [r.request_id for r in live]
    return {
      "name": "classify_message",
      "strict": True,
      "input_schema": {
        "type": "object", "additionalProperties": False,
        "required": ["kind", "target_request_id", "standalone_question",
                     "tickers", "depends_on", "cost_class", "confidence"],
        "properties": {
          "kind": {"enum": ["new", "amend", "cancel", "answer", "chatter"]},
          "target_request_id": {"enum": ids + [None]},   # built per call
          "standalone_question": {"type": "string"},
          "tickers": {"type": "array", "items": {"type": "string"}},
          "depends_on": {"type": "array", "items": {"enum": ids}},
          "cost_class": {"enum": ["quick", "medium", "deep"]},
          "confidence": {"enum": ["high", "low"]},
        },
      },
    }
```

The prompt contains: the live request table (id, requester, one-line spec, state), the last N messages with sender names, the burst, and five worked examples. Temperature 0. Check the current JSON Schema limits in Anthropic's structured outputs docs before relying on nullable enums; fall back to a `"none"` string if needed.

**Step 3: validation** (code, after the model)

- `amend` or `cancel` with `confidence = low` becomes `new` (or a clarifying question if the text is only a pronoun).
- `amend` or `cancel` on someone else's request becomes `new`, linked to the target.
- `amend` on a POSTED request becomes `AmendRejected` plus a follow-up request.
- `depends_on` entries that are already POSTED are dropped.
- Any illegal result falls back to `new`. The raw model output is always stored in `IntakeDecided`.

## 8. Workers and scheduler

**Worker** (`workers/worker.py`): one asyncio task per (request, attempt). It runs a Claude tool loop and returns `WorkerResult(request_id, revision, answer)` to the actor. It never posts.

```python
async def run(self, spec: RequestSpec, revision: Revision) -> None:
    messages = [system_prompt(), chat_context_prefix(), user(spec)]  # shared prefix = cache hit
    while True:
        if (s := self.steer.get_nowait_or_none()):       # tool boundary
            spec, revision = s.spec, s.revision
            messages.append(user(f"The request is now revision {revision}: {spec.question}. "
                                 "Discard anything that conflicts."))
        resp = await self.model.create(messages, tools=TOOLS)
        if resp.stop_reason != "tool_use":
            return await self.report(revision, resp.text)
        results = await self.tools.run_all(resp.tool_calls, as_of=spec.as_of)  # cached
        messages += [assistant(resp), tool_results(results)]
```

- **Cancel:** the actor calls `task.cancel()`. The worker catches `CancelledError`, records nothing, and re-raises.
- **Steer or restart:** when an amendment lands on a RUNNING request, the actor steers if the change is additive or a parameter tweak (classifier says so, or same tickers). It restarts if the tickers changed or the run is under `restart_threshold_s` (default 5 s). Restarts are cheap because of the cache.
- **Revision tag:** the result carries the revision the worker last saw. The outbox fences on it.

**Tool cache** (`workers/cache.py`): key = `hash(tool_name, canonical_json(args), as_of bucket)`. TTL per tool (prices 60 s, fundamentals 1 day). Shared across the chat's requests, so two members asking about NVDA fetch once.

**Scheduler** (`workers/scheduler.py`)

| Feature | Behaviour | Config |
| --- | --- | --- |
| Slots | Global `asyncio.Semaphore` plus per-chat cap | `max_workers_global=16`, `max_workers_per_chat=4` |
| Shortest job first | Priority queue ordered by (cost_class, seq). Quick beats deep. | on |
| Aging | A waiting request gains priority over time so deep jobs never starve | `aging_s=20` |
| Hedging | If a quick request runs past its p95, start a second attempt; first result wins, the other is cancelled | `hedge_quick=True` |
| Speculative start | Start a worker as if `new` while intake runs. If intake says amend, cancel, or chatter, cancel the speculative worker and discard. | `speculative=False` by default; demo toggle |
| Fast then full | For `deep`, post a short take first (one cheap call), then the full answer quoting it | `fast_then_full=True` |

All timing reads the injected `Clock`, so every one of these is testable in simulation.

## 9. Outbox

`outbox/outbox.py` decides what gets posted and when. The decision part is pure (`domain/policy.py`); posting is an effect run by the actor.

**Release policy** (called after every event)

1. **Ack in arrival order.** When a request is created, react 👀 to its origin message. Acks are released strictly by `seq`.
2. **Answers on completion.** A READY request is released as soon as it is READY, unless rule 3 holds it.
3. **Dependency order.** A request is held while any request in `depends_on` is not POSTED.
4. **Per-requester order (config).** With `order_per_requester=True`, a user's answers come out in the order that user asked.
5. **Quote the question.** Every answer is a reply to `origin_message_id`. If the request was amended, the answer starts with a one-line restatement: "(updated: last 5 years)".

**Fencing:** before posting, check `result.revision == request.revision` and the request is not CANCELLED. Otherwise emit `ResultDiscarded`. This is the fencing-token rule: nothing stale ever reaches the chat.

**Idempotent posting:** `post_key = f"{request_id}:{revision}:{part}"` where part is `ack`, `fast` or `full`. Sequence: append `PostIntended` → call `gateway.post(post_key, ...)` → append `PostConfirmed`. The gateway keeps a set of seen keys and ignores repeats. Recovery re-sends intended-but-unconfirmed posts.

**Status messages** (when no edits are available): for a `deep` request, post "On it: <one-line spec>" after 3 s. On amendment post "Updated #<n>: <change>". Both go through the same post-key path.

**Pacing:** one post in flight per chat. Next post waits for the previous confirmation, plus `min_post_gap_ms` (default 300), which mirrors real platform rate limits.

## 10. Chat surface and tools

**Gateway interface**

```python
class ChatGateway(Protocol):
    def incoming(self) -> AsyncIterator[ChatMessage]: ...
    async def post(self, post_key: str, chat_id: ChatId, text: str,
                   reply_to: MessageId | None) -> MessageId: ...      # idempotent on post_key
    async def react(self, post_key: str, message_id: MessageId, emoji: str) -> None: ...
```

It deliberately has no `edit` and no typing indicator, matching the weakest real platform (an iMessage group). A real Slack, Telegram or iMessage gateway is one new adapter.

**Web chat UI** (`app/static/index.html`, plain HTML + JS, one WebSocket)

- Left pane: the group chat. A user switcher (Alice, Bob, Carol) so one person can play three members. Each message has a Reply button that sets `reply_to`. Replies render with the quoted message above them. Reactions render under the message.
- Right pane: the live event log for the chat (type, request id, revision, short payload), colour-coded by request. A request table above it shows each request's state and revision.
- Controls: speed slider for fake workers, toggles for speculative start and hedging, "Kill server" (exits the process) and "Replay session".
- Two run modes: `--model real` (Claude + Massive) and `--model fake` (scripted workers with set durations), so the UI demo works without keys and is repeatable.

**Worker tools** (`workers/tools.py`, each a Pydantic input model with `strict: true`)

| Tool | Purpose | Backed by |
| --- | --- | --- |
| `get_quote(ticker)` | Last price and day change as of `as_of` | Massive |
| `get_price_history(ticker, start, end)` | Daily bars | Massive |
| `get_fundamentals(ticker)` | Basic financials | Massive (verify endpoint) |
| `get_portfolio(user_id)` | The member's holdings | Fixture JSON per demo user |
| `get_etf_holdings(etf)` | Look-through to underlying stocks | Massive if available, fixture otherwise |
| `compute(expression, data_ref)` | Returns, drawdown, correlation in plain Python | Local, no model |

All market tools take `as_of`, so an amended rerun sees the same prices. Check Massive's current endpoint names in its docs before writing the adapter; keep the adapter the only file that knows them.

## 11. Determinism and testing

**Injected ports with fakes**

| Port | Real | Fake |
| --- | --- | --- |
| `Clock` | wall clock, `asyncio.sleep` | virtual time; `advance(dt)` runs due timers in order |
| `IdGen` | uuid7 | counter seeded per test |
| `ModelClient` | Anthropic SDK | `ScriptedModel` (per-test answers) and `RecordedModel` (serves stored calls by hash) |
| `MarketData` | Massive | fixture tables |
| `ChatGateway` | WebSocket | `MemoryGateway` that records every post |
| `EventStore` | SQLite | in-memory list |

**Test layers**

1. **Unit (pure):** `state_machine`, `ChatState.apply`, `policy.release`, `rules`, classifier validation. Table-driven, no asyncio.
2. **Deterministic simulation (the headline):** `tests/sim/`. A seed generates a random timeline of messages, amendments, cancels, chatter, worker durations, worker failures and crashes. A `FakeClock` drives it. After every step, assert the invariants. Failures print the seed; rerunning the seed reproduces it exactly. Run 2,000 seeds in CI, 100,000 locally with `cli/simulate.py`.
3. **Property tests:** Hypothesis strategies for event sequences; check that `fold(events)` equals step-by-step state and that replay is idempotent.
4. **Golden transcripts:** `tests/golden/*.jsonl` hold recorded sessions (events plus recorded model calls). `cli/replay.py` replays one and diffs the posted transcript against the stored one.
5. **Intake eval:** `tests/intake_eval/cases.jsonl`, about 60 labelled bursts with expected kind and target. `cli/eval_intake.py` runs the real classifier and prints accuracy per class plus a confusion table. Run on demand, not in CI.

**Invariants checked in simulation**

1. No `post_key` is posted twice, including across crashes.
2. A posted answer's revision equals the request's revision at post time.
3. A CANCELLED request has no answer posted after the cancel event.
4. A request is never posted before every request in its `depends_on`.
5. Acks appear in `seq` order.
6. Every non-chatter message ends with exactly one terminal outcome: answer, cancel, failure apology or follow-up.
7. Rebuilding state from the log after a crash equals the state before the crash.
8. Per-chat RUNNING count never exceeds the cap.
9. Chatter never produces a post.

## 12. Build phases (summary)

Phases 1 to 4 prove the design with no model at all. If time runs short, stop after phase 9 and still have a complete, defensible submission. Part B below breaks these into 41 prompt-sized parts.

| # | Phase | Spec sections |
| --- | --- | --- |
| 0 | Scaffold and conventions | 2, 13 |
| 1 | Domain: ids, messages, requests, events, state machine, fold | 3, 4 |
| 2 | Ports + fakes: Clock, IdGen, EventStore, gateway, model | 5, 11 |
| 3 | Outbox policy (pure) | 9 |
| 4 | Chat actor with fake workers and rule-only intake | 6 |
| 5 | Intake classifier | 7 |
| 6 | Real workers: tools, cache, steer, cancel | 8, 10 |
| 7 | Scheduler | 8 |
| 8 | Simulation harness + invariants + Hypothesis | 11 |
| 9 | Crash recovery + replay | 5, 11 |
| 10 | Web UI | 10 |
| 11 | Massive adapter + fixtures | 10 |
| 12 | Stretch: Redpanda EventStore | 5 |
| 13 | README | all |

## 13. Demo script, conventions and open decisions

**Demo script (about 6 minutes, fake mode first, then real)**

1. Bob: "deep dive on how chip tariffs hit my portfolio". Alice: "NVDA price?" Alice's answer lands first, quoting her question. Point at the event panel.
2. Bob replies to his own question: "actually only the last 5 years". Panel shows `RequestAmended` revision 2, `WorkerSteered`. One answer arrives, marked "(updated)".
3. Carol: "how's my portfolio?" then "never mind". Nothing posted.
4. Alice: "and how does that compare to AMD?" It waits for her NVDA answer.
5. Alice and Carol chat about lunch. The bot stays quiet.
6. Bob edits a question that was already answered: "too late" follow-up.
7. Kill the server mid-run. Restart. Answers finish, no duplicates.
8. Click Replay: the same transcript, zero model calls.
9. Terminal: `uv run simulate --seeds 10000`, all invariants pass. Plant a bug (skip the fence), rerun, show the failing seed.

**CLAUDE.md conventions**

- `domain/` is pure: no I/O, no asyncio, no clock or random calls.
- Never call `datetime.now()`, `uuid4()`, `random` or `asyncio.sleep` outside adapters.
- Every state change is a new event type in `events.py` plus a row in the state machine table plus a test.
- Only `ChatActor` appends events or posts. Workers and intake return values.
- Pydantic models are frozen. No dicts crossing module boundaries.
- Every log line carries `chat_id`, `request_id`, `revision`.
- New tool: add a Pydantic input model, register in `tools.py`, add a fixture in `market_fake.py`, add a cache TTL.
- New platform: implement `ChatGateway`, pass the gateway contract tests in `tests/unit/test_gateway_contract.py`.

**Open decisions** (state the choice in the README)

| Decision | Default chosen | Alternative |
| --- | --- | --- |
| Answer order | Completion order, quoted; dependency chains in order | Strict arrival order |
| Who can amend | Requester only | Anyone in chat |
| Steer vs restart | Steer if same tickers and run older than 5 s | Always restart (simpler, relies on cache) |
| Bot speaks when | @mention or a question from a member | Every message classified |
| Models | Haiku-class for intake, Sonnet-class for workers, set in config | One model for both |
| Persistence | SQLite | Redpanda (stretch), Temporal or Restate (production) |

---

# PART B: BUILD PLAN

The build is 41 small parts in five stages. Each part is one Claude Code prompt, ends with every check green, and ends with a verification report pasted back for review. Nothing moves to the next part until the report is checked.

## The loop for every part

1. **Prompt.** The part's prompt is pasted into Claude Code. Read `SPEC.md` and `CLAUDE.md` first.
2. **Plan.** State which files will be touched and which tests will be written, before writing code.
3. **Build + test.** Tests are written alongside the code. Pure code gets table-driven tests; anything with time gets a `FakeClock` test.
4. **Sweep.** Launch three review subagents in parallel (table below), each with fresh context and only the diff, the spec sections and `CLAUDE.md`. Every finding is fixed or explicitly declined with a reason.
5. **Gate.** `make check` must pass: pytest with coverage, ruff check, ruff format --check, pyright strict, import-linter (from part 0.2).
6. **Report.** Print the verification report in the exact format below.
7. **Verify.** The report is checked against the part's "expected report". Then commit and move on.

## The review subagents

| Subagent | Brief | Must output |
| --- | --- | --- |
| Spec checker | Compare the diff with the spec sections named in the part. List every requirement as met, missing or deviated. | A requirement checklist with file:line for each |
| Test adversary | Find behaviour in the diff that no test would catch if it broke. Write at least one new failing-then-passing test or explain why none is needed. | Gaps found, tests added |
| Conventions auditor | Check `CLAUDE.md` rules: purity of `domain/`, no `datetime.now`/`uuid4`/`random`/`asyncio.sleep` outside adapters, frozen models, no dicts across modules, import layering, naming, docstrings on public functions. | Violations with file:line, or "none" |

From part 4.3 on, add a fourth: **Concurrency reviewer**, which looks for races, missing cancellation handling, unawaited tasks and anything that could post twice.

## Verification report format

```markdown
## Part X.Y report
- Files changed: (git diff --stat)
- Tests: N passed, 0 failed, 0 skipped (list new test names)
- Coverage on touched modules: (per-module %)
- Gate: ruff ok | format ok | pyright 0 errors | import-linter ok
- Sweep findings: (each finding -> fixed / declined + reason)
- Spec deviations: (none, or what and why)
- Simulation/scenario added: (name, or n/a)
- Open questions for Vardaan:
```

Coverage bar: `domain/` and `outbox` 100% branch coverage. Everything else 90% line coverage. Adapters that hit the network are excluded and tested by contract tests with fakes.

## Stage A: foundation (parts 0.1 to 1.5)

No model, no asyncio. This stage proves the rules of the system as pure code.

| Part | Builds | Tests | Simulation / scenario | Sweep focus | Expected report |
| --- | --- | --- | --- | --- | --- |
| 0.1 Scaffold | uv project, Python 3.12, `src/chatagent` tree with stub modules, deps, ruff, pyright strict, pytest + cov config, `Makefile` with `check` | Smoke test imports every module | n/a | Tree matches spec section 2 exactly; no logic snuck in | `make check` green; smoke test passes once per module (about 40); pyright 0 errors |
| 0.2 Conventions | `CLAUDE.md`, import-linter contracts, pre-commit, a conventions test that scans for banned calls outside adapters | Conventions test passes; a planted `datetime.now()` in `domain/` makes it fail (then removed) | n/a | Contracts actually encode the layering, not a weaker version | import-linter reports 3+ contracts kept; planted-violation proof described |
| 1.1 IDs and value types | `ids.py`: NewType ids, `Seq`, `Revision` with `next()` | Revision ordering, Seq monotonic, ids not interchangeable (pyright test file) | n/a | No raw `str` ids in signatures | 100% branch on `ids.py` |
| 1.2 Messages and requests | `ChatMessage`, `RequestSpec`, `Request`, `RequestState` enum, all frozen | Construction, immutability, validation errors on bad input | Hypothesis strategies for each model (reused later) | Field names and types match spec section 3 | strategies module exists; 100% branch |
| 1.3 Events | Discriminated union of the 15 event types, `causation_id`, JSON round-trip | Round-trip every event type; unknown `type` rejected | Hypothesis: any generated event round-trips | Every event in spec table present, none extra | 15 event types listed in report |
| 1.4 State machine | `transition()` and `IllegalTransition`, transition table as data | One test per row of spec section 4 table, plus every illegal pair | Hypothesis: random event sequences never reach an undefined state; terminal states stay terminal | Table in code equals table in spec, row for row | Count of legal and illegal cases tested; 100% branch |
| 1.5 ChatState fold | `ChatState.apply`, `fold(events)`, `next_seq`, open questions, posted keys | Fold of scripted histories gives expected state | Property: `fold(a + b) == fold(b) applied to fold(a)`; apply is deterministic | `apply` has no I/O and no clock | Property tests run 500+ examples each |

## Stage B: ports and the outbox (parts 2.1 to 3.2)

Every outside dependency gets an interface and a fake. The outbox rules are written and proven before any actor exists.

| Part | Builds | Tests | Simulation / scenario | Sweep focus | Expected report |
| --- | --- | --- | --- | --- | --- |
| 2.1 Clock | `Clock` protocol, `RealClock`, `FakeClock` with `advance()`, `sleep()`, `call_at()` | Timers fire in time order; ties fire in registration order; `sleep` wakes only on advance | Property: random timer sets always fire sorted | No hidden wall-clock reads in FakeClock | FakeClock ordering test names listed |
| 2.2 IdGen | `IdGen` protocol, uuid7 real, seeded counter fake | Fake is reproducible per seed; real is unique over 10k | n/a | Ids sortable by creation | n/a beyond gate |
| 2.3 EventStore (memory) | Protocol from spec section 5, in-memory adapter, `subscribe()` | Append/read, `expected_version` conflict raises, subscribers see events in order | Shared contract test suite written here, parametrized by adapter | Contract suite is adapter-agnostic | Contract suite test count |
| 2.4 EventStore (SQLite) | `aiosqlite` adapter, schema, unique `event_id` | Same contract suite passes; restart process keeps data (temp file) | Contract suite x2 adapters | SQL injection-safe, transactions correct | Contract suite green for both adapters |
| 2.5 Gateway fake | `ChatGateway` protocol, `MemoryGateway` that records posts and reactions, dedups on `post_key` | Duplicate `post_key` ignored; reply_to preserved | Gateway contract suite (reused by web gateway later) | No `edit` method exists | Contract suite count |
| 2.6 Model port | `ModelClient` protocol, `ScriptedModel`, `RecordedModel` (hash of request to stored response), recording format | Scripted returns in order; recorded misses raise clearly | n/a | Hash is stable across runs (canonical JSON) | Hash stability test |
| 3.1 Release policy | `policy.release(state) -> list[PostDecision]`: ack order, completion release, dependency hold, per-requester option | One test per rule in spec section 9; combinations | Property: acks always in `seq` order; never releases a request with unposted deps | Policy is pure and total | 100% branch on `policy.py` |
| 3.2 Fencing and post keys | Revision fence, cancelled fence, `post_key` builder, `PostIntended`/`PostConfirmed` decisions | Stale revision discarded; cancelled never posted; key format exact | Property: for any event history, no key decided twice | Fence cannot be bypassed by any path | 100% branch on outbox |

## Stage C: actor, intake and workers (parts 4.1 to 6.4)

The system starts to move. From 4.3 every part adds a named scenario to `tests/scenarios/`: a scripted timeline plus the exact expected transcript. The simulation harness in stage D replays all of them.

| Part | Builds | Tests | Simulation / scenario | Sweep focus | Expected report |
| --- | --- | --- | --- | --- | --- |
| 4.1 Intake rules | `rules.py`: reply-to, stop words, open question, chatter gate | One test per rule row in spec section 7; rule priority order | n/a | Rules never guess; unknown goes to the model | 100% branch on `rules.py` |
| 4.2 decide() | Pure `decide(state, input, now) -> list[Event]` for every actor input | Table of (state, input) to expected events | Property: `decide` output always passes the state machine | No awaits, no I/O | 100% branch |
| 4.3 ChatActor | Actor loop, effects, fake workers (fixed durations on FakeClock), rule-only intake | Two overlapping requests: quick posts first, both quoted | Scenario `overlap_quick_first` | Concurrency reviewer joins: append-then-effect ordering, idempotent effects | Scenario transcript printed in report |
| 4.4 Registry and debounce | `ActorRegistry`, burst collection window, reply-to closes window | Three messages in 400 ms become one burst; separate users never merge | Scenarios `burst_merge`, `two_chats_isolated` | One chat cannot block another | Both transcripts printed |
| 5.1 Classifier schema and validation | Tool builder with per-call enums; validation rules (low confidence, wrong requester, too late) | Validation table; illegal outputs fall back to `new` | Scenario `low_confidence_cancel_ignored` | Schema matches spec exactly; enum built from live ledger | Generated schema printed for a sample ledger |
| 5.2 Classifier call | Anthropic call with strict tool use and forced `tool_choice`, prompt template, call recording | ScriptedModel unit tests; one live smoke test behind `-m live` | Scenarios `amend_mid_run`, `chatter_ignored` with scripted classifier | Prompt contains ledger and sender names; temperature 0 | Live smoke output pasted |
| 5.3 Intake eval | `cases.jsonl` (60 cases), `eval_intake` CLI, confusion table | CLI runs on scripted model in CI | n/a | Cases cover all 5 kinds, multi-request targets | Accuracy per class from a live run |
| 6.1 Tools and cache | Tool registry, Pydantic inputs with `strict`, fake market data, cache with TTL and `as_of` bucket | Cache hit and expiry on FakeClock; same args different `as_of` miss | Scenario `shared_ticker_fetched_once` | Cache key canonical; no stale price beyond TTL | Cache hit counts in scenario |
| 6.2 Worker loop | Tool loop on ScriptedModel, revision tag, cancel handling | Cancel mid-tool posts nothing; result carries revision | Scenario `cancel_mid_run` | `CancelledError` always re-raised | Transcript shows no post |
| 6.3 Steer or restart | Steering queue at tool boundaries, restart rule, `WorkerSteered` | Additive amend steers; ticker change restarts; old revision fenced | Scenarios `amend_steer`, `amend_restart`, `amend_too_late` | No path posts revision 1 after revision 2 exists | Three transcripts printed |
| 6.4 Real model adapter | Anthropic worker adapter, recording on, config for model names | Live smoke test answering a fixture question | n/a | Keys only from env; nothing logged that leaks them | Live answer excerpt pasted |

## Stage D: scheduling, simulation and recovery (parts 7.1 to 9.2)

This is where the design gets proven at scale. After 8.2 every later part must keep the full simulation green.

| Part | Builds | Tests | Simulation / scenario | Sweep focus | Expected report |
| --- | --- | --- | --- | --- | --- |
| 7.1 Slots, SJF, aging | Global and per-chat semaphores, priority queue by (cost, seq), aging | Quick beats deep; aged deep eventually runs; caps never exceeded | Scenario `deep_then_three_quick` | No starvation; no slot leak on cancel | Wait times per request in scenario |
| 7.2 Hedging and fast-then-full | Hedge after p95 for quick; short take then full for deep | First result wins and the loser is cancelled; fast and full share the question quote | Scenarios `hedge_slow_worker`, `fast_then_full` | Hedge loser never posts | Both transcripts |
| 7.3 Speculative start | Speculative worker during intake, cancelled on non-new | Speculation cancelled on amend, chatter, cancel | Scenario `speculation_discarded` | Speculative work never reaches the outbox | Toggle on and off both pass |
| 8.1 Timeline generator | Seeded random timelines: messages, amends, cancels, chatter, durations, failures | Same seed gives identical timeline | Runs every stored scenario through the harness | Generator covers every event type | Distribution table of generated events |
| 8.2 Invariants | The 9 invariants from spec section 11, checked after every step; `simulate` CLI | Planted bug (skip fence) is caught; seed reproduces it | 2,000 seeds in CI | Invariants are not weakened to pass | Seeds run, failures 0, planted-bug seed number |
| 8.3 Hypothesis properties | Fold equivalence, replay idempotence, policy totality on generated histories | Properties pass with 1,000 examples | n/a | Strategies reach deep states | Example counts and runtime |
| 9.1 Crash recovery | Startup rebuild, re-queue RUNNING, re-send intended posts | Crash injected at each step boundary | Generator adds crash events; invariant 7 enforced | No double post at any crash point | Crash points tested count |
| 9.2 Replay and golden | `replay` CLI using RecordedModel, 3 golden sessions | Replay diff is empty; model call count is 0 | Golden sessions part of CI | Replay never touches network (test asserts it) | Diff output and call count |

## Stage E: the demo surface (parts 10.1 to 13)

| Part | Builds | Tests | Simulation / scenario | Sweep focus | Expected report |
| --- | --- | --- | --- | --- | --- |
| 10.1 Server and web gateway | FastAPI app, WebSocket gateway implementing `ChatGateway`, config via pydantic-settings, `--model fake\|real` | Gateway contract suite passes against the web gateway; FastAPI test client round trip | Simulation runs with web gateway in-process | Dedup on `post_key` survives reconnect | Contract suite green |
| 10.2 Chat pane | `index.html`: user switcher, reply button, quoted replies, reactions | Playwright smoke: send, reply, see quoted answer | Manual: demo steps 1 to 5 | No framework, one file, readable JS | Screenshot of the demo state |
| 10.3 Event panel and controls | Live event stream, request table, speed slider, toggles, kill, replay | Playwright: toggles change config; replay button runs replay | Manual: demo steps 6 to 9 | Kill really exits; restart recovers | Screenshot plus recovery log |
| 11.1 Massive adapter | Quote, history, fundamentals behind `MarketData`, `as_of` honoured | Contract tests against fake; live smoke behind `-m live` | n/a | Endpoint names only in this file; key from env | Live quote and 5-year history excerpt |
| 11.2 Fixtures | Portfolios for Alice, Bob, Carol; ETF look-through | Portfolio tool returns fixture; QQQ look-through includes NVDA | n/a | Fixtures realistic and small | Fixture summary |
| 12 Redpanda (stretch) | `docker-compose.yml`, Redpanda `EventStore` | EventStore contract suite passes against it | Simulation subset (200 seeds) against Redpanda | Ordering claim stated correctly in docstring | Contract and sim results |
| 13 README | Architecture diagram, decisions table, how to run, how to test, trade-offs | Fresh clone + `make demo` works | n/a | Every claim in README matches code | Time-to-demo from fresh clone |

If time runs short, stop after 9.2. That is already a complete submission: every behaviour is proven in simulation, and the UI is presentation.
