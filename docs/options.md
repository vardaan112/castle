# The design options, and why this one

Castle's brief asks for a group-chat agent that answers several overlapping questions at once,
keeps the stream ordered, and copes when somebody changes their mind mid-run. This is the set of
designs that were considered, what each buys, what each costs, and why the build landed where it
did.

It is written as a record of the reasoning rather than a defence of the result. Two of the options
rejected here are better than this one at something, and one of them is the better production path.

## The four hard parts

Everything below is an answer to the same four questions, and the questions are harder than they
look.

1. **What does "ordered" even mean?** Not "answers come out in the order the questions arrived" --
   a two-second question behind a three-minute one should not wait. The useful definition is
   narrower and has several parts, and settling it is most of the design.
2. **What is this new message?** A new question, an amendment to a live one, a cancellation, an
   answer to something the bot asked, or chatter nobody expects a reply to. Five kinds, and
   getting it wrong is visible to everyone in the chat.
3. **What happens to work already done when a request changes?** A run three tool calls deep is an
   asset. Throwing it away on every edit is wasteful; keeping it when the question changed is
   wrong.
4. **Which requests are really independent?** "And the same for AMD" depends on the answer before
   it. Two unrelated questions do not. Answering a follow-up before the thing it follows up on
   reads as broken even when both answers are correct.

## The options

### A. Router plus parallel runtimes, hardened

A thin router classifies each message and hands it to an isolated runtime; the router keeps a
ledger of live requests, and the step that combines results is code rather than a model.

**For:** fast, and each question is isolated, so one runaway run cannot spoil another.

**Against:** siblings cannot see each other, so a follow-up has no access to what the first run
learned. Once the router keeps a ledger it has stopped being a router and become an orchestrator,
without being designed as one. Every message costs a model call, and a misroute is a wrong answer
rather than a slow one.

### B. One runtime with subagents, hardened

A single long-lived loop owns the conversation and never does slow work itself; persistent
subagents do the research and can take amendments mid-flight.

**For:** the best context story of any option -- the root sees everything -- and amendments are
natural, because a subagent is still alive to receive one.

**Against:** the root is a bottleneck, and it is busy exactly when new messages arrive. Ordering
rests on a prompt, which means it is a tendency rather than a guarantee. It costs the most, and it
is a single point of failure.

### C. Chat actor with a sequencer — **chosen**

One code-level actor per chat owns the inbox, a request ledger and the outbox, and is the **only
writer**. Models are used only where judgement is genuinely needed: classifying an incoming
message, and doing the research. Every result carries the revision it was computed for, and the
outbox drops anything stale.

**For:** order is guaranteed by code, not by a prompt. Intake never blocks, because classification
does not hold the loop. Nothing stale can post, because the fence is a comparison rather than an
instruction. And the whole thing is testable without a model, which is what makes deterministic
simulation possible.

**Against:** more moving parts than either A or B, and the classifier is still a model, so message
kind is still a judgement that can be wrong. The honest summary is that this design moves the
model's mistakes somewhere they are cheap, rather than eliminating them.

This is the hybrid: A's isolation and B's shared context, with the ordering taken away from the
model and given to code.

### D. C on an event log (Kafka or Redpanda)

The same actor, with the event log as the durable substrate rather than a table.

**For:** replay, audit, fan-out to a UI, and decoupling of writers from readers.

**Against, and this is the interesting part:** Kafka orders **arrival**, not answers, which is the
wrong half of the problem. As a work queue it actively fails: a partition is consumed serially, so
one slow run blocks every message behind it -- the exact head-of-line blocking this project exists
to avoid -- and a run long enough will trip `max.poll.interval.ms` and be considered dead. Share
groups give up ordering to get parallelism. And there is no cancel: you cannot un-send work.

**Verdict:** Kafka is the log, not the queue. Built here as a stretch adapter behind the
`EventStore` port, where it is useful and cannot do harm.

### E. Durable chat workflow (Temporal or Restate)

Each chat is a durable workflow; amendments arrive as signals.

**For:** a single writer per chat for free, signals that map exactly onto amendments, and crash
recovery as a platform feature rather than something you write and test yourself.

**Against:** the sequencer is still your code -- the platform gives you durability, not ordering.
Determinism constraints shape how everything is written. And it is operational weight that a
take-home cannot carry.

**Verdict: the best production path.** If this were going to run for real, this is where it should
go, and the actor here is deliberately shaped so that move is possible.

### F. Order-book semantics (FIX cancel/replace) — **adopted**

Not a whole architecture, but the right model for amendments, borrowed from a domain that settled
this decades ago. A request is a revision chain; an amendment supersedes a revision; an amendment
that arrives too late to change anything becomes a follow-up rather than an error.

### G. Spreadsheet recalculation — **adopted in its light form**

A spreadsheet recomputes the smallest set of cells a change can affect. The full dependency graph
was more than this needed, but its cheap half is in: a tool cache keyed by arguments and `as_of`,
with single-flight, so two members asking about NVDA in the same minute cost one fetch.

### H. A mesh of persistent specialists (the "swarm" shape)

Many warm, long-lived agents talking to each other, no root.

**For:** warm context everywhere and no bottleneck.

**Against:** the hardest of all of these to order and to test, which is most of the work here. The
swarm argument itself concedes that trees are fine at around ten agents, and a group chat is well
inside that.

**Verdict:** a future direction, not this build.

## Ideas borrowed from elsewhere

Four of these did real work in the design:

- **A CPU's reorder buffer.** Execute out of order, commit in order. That is precisely the shape:
  workers run concurrently, the outbox decides what the chat sees and when.
- **Fencing tokens** (Kleppmann, on distributed locks). A result carries the revision it was
  computed for, and a stale one is rejected on arrival rather than prevented from being produced.
  Cheaper and more reliable than trying to stop the work.
- **A kitchen expediter.** Many cooks, one voice to the room. The outbox is the expediter, and the
  reason there is exactly one of them per chat.
- **Deterministic simulation testing** (FoundationDB, TigerBeetle). Every source of
  nondeterminism -- time, ids, randomness, the model, the market, the platform -- is an injected
  port with a fake, so a seed reproduces a failure exactly. This is why the simulation can run
  thousands of generated conversations and mean something.

## What this would look like if it were wrong

Worth stating plainly, since every option above has a failure mode and this one is no exception.

If the classifier is wrong often enough, the design fails regardless of how well the sequencer
works, because a correctly-ordered wrong answer is still a wrong answer. That is why intake is
measured against a labelled eval rather than trusted, why its output is schema-bound and
validated, and why a decision that fails validation is retried rather than half-used. The eval
score is in the README, and it is the number to argue with first.
