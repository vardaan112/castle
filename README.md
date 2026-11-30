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
    M(["members"]) -->|messages| G["ChatGateway"]
    G -->|inbound| A

    subgraph chat ["one chat, one actor"]
        direction TB
        A["<b>ChatActor</b><br/>the only writer"]
        L[("event log<br/>append-only")]
        A -->|appends| L
        L -->|folds back to| A
    end

    A -->|a burst of messages| I["<b>intake</b><br/>rules first,<br/>classifier only if needed"]
    I -->|new · amend · cancel · answer · chatter| A

    A -->|start · steer · cancel| W["<b>workers</b><br/>one task per request,<br/>read-only market tools"]
    W -->|an answer, stamped with<br/>the revision it answers| A

    A -->|intended posts| O["<b>outbox</b><br/>at-most-once,<br/>released in arrival order"]
    O -->|post| G
    G -->|answers| M
```

Read it as one loop. Everything enters through the gateway and reaches **one actor per chat**,
which is the only thing in the system allowed to write. It never mutates state: it appends an
event to the log, and the state it decides against is a fold over that log. Intake, the workers
and the outbox all hand values *back* to the actor rather than writing anything themselves.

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
