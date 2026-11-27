# Architecture

One sentence: **every change is an appended event, state is a fold over those events, and exactly
one writer per chat decides what to append.** Everything below follows from that.

## Why an event log rather than a mutable object

A chat has several questions in flight, each at a different stage, and members keep changing their
minds. Held as mutable state, "is this answer still wanted?" is a question about whatever the
object happens to contain when you ask. Held as a log, it is a question about what the log says,
and the same log replays to the same answer every time — which is what makes the decisions
testable, and what lets a process die mid-run and pick up where it left off.

The cost is that nothing is edited. An amendment is not a change to a request; it is a
`RequestAmended` event that raises the request's revision. A cancellation does not delete
anything. The log only grows.

## The flow of one message

```mermaid
sequenceDiagram
    participant M as member
    participant G as ChatGateway
    participant A as ChatActor
    participant L as event log
    participant I as intake
    participant W as worker
    participant O as outbox

    M->>G: "what's the price of NVDA?"
    G->>A: InboundMessage
    A->>L: MessageReceived
    A->>G: ack (delivery, no emoji)
    A->>I: this burst, and the chat it landed in
    I-->>A: new question, quick, tickers NVDA
    A->>L: IntakeDecided, RequestCreated, PostIntended (the 👀)
    A->>O: hand it the intended posts
    O->>G: react 👀
    O-->>A: PostConfirmed
    A->>L: PostConfirmed
    A->>W: start a worker at revision 1
    W-->>A: answer, at revision 1
    A->>L: ResultReady, PostIntended (the answer)
    A->>O: hand it the intended post
    O->>G: post
    O-->>A: PostConfirmed
    A->>L: PostConfirmed
```

Every arrow into the log is the actor's. Intake and workers return values; they never append and
never post. **Two** of the eight import contracts hold that -- "only the actor appends events" and
"only the outbox posts" -- so it is checked rather than hoped for.

Two things in that diagram are easy to get backwards, and the first version of this document got
both wrong. The 👀 is **not** `gateway.ack`: `ack` is delivery bookkeeping and carries no emoji,
while the reaction is an ordinary intended post that the outbox sends with `gateway.react`. And
`PostIntended` is appended **before** anything is sent, never after.

## The request state machine

```mermaid
stateDiagram-v2
    [*] --> WAITING: RequestCreated with dependencies
    [*] --> QUEUED: RequestCreated with none
    WAITING --> QUEUED: every dependency finished
    QUEUED --> RUNNING: a slot was granted
    RUNNING --> READY: the worker answered
    RUNNING --> QUEUED: the worker failed, was requeued by recovery, or lost its last worker
    RUNNING --> RUNNING: amended, and steered in place
    RUNNING --> QUEUED: amended, and restarted
    READY --> POSTED: PostIntended was appended
    READY --> QUEUED: amended after the answer was ready
    RUNNING --> CANCELLED: the member called it off
    READY --> CANCELLED: the member called it off
    QUEUED --> CANCELLED: the member called it off
    WAITING --> CANCELLED: the member called it off
    WAITING --> WAITING: amended in place
    QUEUED --> QUEUED: amended in place
    RUNNING --> FAILED: out of retries, tokens, turns or time
    POSTED --> [*]
    CANCELLED --> [*]
    FAILED --> [*]
```

**A request is `POSTED` when `PostIntended` is appended, not when the platform confirms.** That is
deliberate and it is what the crash story below rests on: the log records the intention first, so a
process that dies mid-send leaves evidence that a post was owed. `PostConfirmed` appears nowhere in
the transition table at all.

`POSTED`, `CANCELLED` and `FAILED` are terminal. A request in any other state is one somebody is
still owed an answer to, which is why the simulation asserts that a chat with nothing left to do
holds no request outside those three.

## Revision fencing

Every request carries a revision. A worker is started at a revision and reports at one; the actor
compares what came back against what the request is at now:

- **Equal** — the answer is current and may be posted.
- **Behind** — the question changed while the worker was running, so the answer describes a
  question nobody is asking any more. It is discarded, not posted.

This is the whole defence against stale answers, and it is why an amendment never has to cancel
anything synchronously: the late answer fences itself out when it arrives.

## The outbox and at-most-once posting

Posting is the only step with a side effect nobody can take back. A member who sees one answer
twice stops trusting the whole chat, so the rule is **at most once per post key**, where a post
key names the request, the revision and the kind of post, as in
`req_0007_00000000:2:full`.

The sequence is deliberately three steps:

1. `PostIntended` is appended **before** the gateway is called.
2. The gateway is called.
3. `PostConfirmed` is appended after it returns.

A crash between 1 and 3 leaves a post the log says was intended and cannot say was sent. Recovery
re-sends it, and the gateway recognises the key and hands back the id it gave the first time, so
the member sees one answer. The crash simulation kills a process at exactly that boundary and
asserts no post key was ever used twice.

A post refused permanently is recorded and not retried. Nobody in the chat is told, which
[`README.md`](../README.md) lists among its honest limitations.

## Recovery

A process that dies leaves a log. A new one:

1. reads every chat the store holds,
2. folds each chat's events into a `ChatState`,
3. queues a `Recover` for every chat that has one,
4. requeues requests that were `RUNNING` when the process died, asks for a slot for every one that
   was `QUEUED`, and re-opens a burst for every message received but never settled,
5. re-sends posts that were intended but never confirmed.

Step 4's third part is easy to miss and is the one that keeps a member's message from vanishing: a
message that arrived just before the crash was recorded but not yet classified, and nothing else
would ever come back for it.

What makes this safe is that recovery decides from the log and nothing else. A request the log
says was `POSTED` is not posted again, whatever the new process's gateway happens to hold — which
is tested by restarting over the same sqlite file and asserting the second process posts nothing.

## Layering

```mermaid
flowchart TD
    CLI[cli] --> APP[app]
    APP --> SIM[sim]
    SIM --> ACTOR[actor]
    ACTOR --> INTAKE[intake]
    ACTOR --> WORKERS[workers]
    ACTOR --> OUTBOX[outbox]
    INTAKE --> PORTS[ports]
    WORKERS --> PORTS
    OUTBOX --> PORTS
    PORTS --> DOMAIN[domain]
    ADAPTERS[adapters] --> PORTS
```

Eight `lint-imports` contracts hold this, and `test_conventions.py` fails if a subpackage exists
that no contract names. The two that matter most:

- **`domain` imports nothing from the project** and none of asyncio, aiosqlite, httpx, anthropic,
  fastapi or structlog. `pydantic-settings` is kept out by a different guard -- the allow-list in
  `test_conventions.py`, which admits `pydantic` and nothing that merely starts with it. It is pure state and pure decisions, which is why it can be tested by folding
  events with no I/O at all.
- **Only the actor appends events.** `intake`, `workers`, `outbox`, `app` and `cli` may not name
  `ports.event_store`. The contract allows reaching it *indirectly* — a composition root has to
  build an `ActorRegistry`, and that imports the port — but naming it is refused.

## Where the models are, and where they are not

| Question | Who answers |
| --- | --- |
| What did this person mean? | a model, through `intake` |
| Which request does this reply refer to? | **code**, when the reply resolves it; a model only when it does not |
| Is this answer still current? | code, by comparing revisions |
| What order do answers go out in? | code, in `policy.plan`; the outbox only paces what it is given |
| Has this already been posted? | code, by post key |
| What should the answer say? | a model, through `workers` |

A model's output is parsed into a frozen Pydantic model with `extra="forbid"` before anything acts
on it. A shape the code cannot use is a failure at the boundary, not a surprise three steps later.
