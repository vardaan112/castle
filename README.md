# Castle

[![gate](https://github.com/vardaan112/castle/actions/workflows/ci.yml/badge.svg)](https://github.com/vardaan112/castle/actions/workflows/ci.yml)

A group chat where a bot answers several questions at once, keeps the answers in an order a reader
can follow, and copes when somebody changes their mind halfway through. Castle is the system; the
bot it runs answers to **Rook**.

Three people ask about their portfolios in the same minute; one question is quick, one needs a
chart, one is a deep dive. The quick answer should not wait behind the deep one, every answer has
to say which question it belongs to, and a question that was amended or called off must never be
answered as it first stood.

**Models judge; code decides.** A classifier reads intent and a worker writes prose, but what gets
posted, in what order, and whether it is still wanted are decided by an event log and a state
machine.

![Rook answering several questions at once, with the live system pane beside the chat](docs/demo.gif)

## The system

```mermaid
flowchart LR
    IN(["a member asks"]) --> G
    G["gateway<br/>the chat platform"] --> I
    I["intake<br/>rules first,<br/>classifier if needed"] --> A
    A["the actor<br/>the only writer"] --> S
    S["scheduler<br/>budget and priority"] --> W
    W["workers<br/>one per request,<br/>running in parallel"] --> O
    O["outbox<br/>at-most-once,<br/>released in arrival order"] --> OUT(["the answer is posted"])

    L[("event log")]

    A -.->|"appends"| L
    L -.->|"folds back"| A
    W -.->|"stale revisions fenced"| A

    style L fill:#fff3c4,stroke:#b8860b
    style A fill:#dfe7ff,stroke:#3b5bdb
```

One question's path, left to right. The shape that matters is in the middle: **one actor per
chat, and it is the only thing allowed to write.** It never mutates state. It appends an event to
the log, and the state it decides against is a fold over that log, so intake, the scheduler, the
workers and the outbox all hand values back to it rather than writing anything themselves.

That is what buys the three hard behaviours. Workers run in parallel but the outbox releases in
arrival order, so a fast answer never jumps the queue it arrived in. An amendment bumps a
request's revision, so a worker still answering the old one comes back stamped with it and is
fenced rather than posted. And because the log is the truth, a restarted process folds it and
carries on, with every post carrying a key the gateway has already seen.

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

Everything else — the architecture in depth, the benchmark, the options that were weighed — is in
[`docs/`](docs/).
