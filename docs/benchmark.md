# Backlog benchmark: what running questions at once actually buys

Castle's premise is that a group chat asks several overlapping questions and the bot answers them
together. This is the measurement of that claim.

## Method

**The baseline is not a second agent.** It is this same agent with both worker caps set to one,
which makes it serial by construction. Same actor, same fold, same policy, same fakes, same
questions, same durations — the only difference between the two columns is scheduling. A separate
`SerialAgent` class would have been a second implementation to keep correct, and any gap it showed
could have been its own sloppiness rather than the thing being measured.

**Time is simulated.** Every clock is a `FakeClock`, so a run takes the same number of simulated
seconds on a loaded laptop as on an idle one. The numbers are reproducible rather than indicative.
What is measured is how long a member waits, which is the only thing a backlog costs them.

**Two backlog shapes.** One where every question costs the same (`quick`, two seconds), and one
that alternates `quick` with `medium` (twenty seconds). The mixed shape is the one worth reading:
a serial agent answers in arrival order, so a single medium question holds up every quick question
behind it, however short those are. Being rid of that head-of-line blocking is most of what
running questions at once buys.

**Questions arrive one second apart.** Wide enough to clear the 600ms burst window, because the
debouncer is doing its job: two questions inside one window are one burst and become one request.
An undelayed backlog of sixteen measured a single request sixteen times over, which is how this
was found. Both columns get the identical arrival pattern, so the gap costs each the same.

## Running it

```
make bench
```

That writes `.reports/benchmark.md` — the table and a chart for both shapes. The figures live
there and not in this file on purpose: `CLAUDE.md` keeps measurements in `.reports/` because a
number pasted into prose goes stale silently and nothing re-runs it. `.reports/` is gitignored, so
run the command to see the figures rather than looking for them here.

## What the numbers say, and what they do not

Read the real table from `make bench`. The shape of it, as of 2026-11-26:

- **All quick**: the speedup climbs with the backlog but flattens below 2x. That ceiling is the
  arrival gap, not the scheduler: questions arriving a second apart and taking two seconds each
  only ever leave about three overlapping, so there is little for a parallel agent to win. The
  measured peak concurrency of 3 against a cap of 8 is the evidence — the caps were never the
  limit in this shape.
- **Mixed**: the speedup keeps climbing as the backlog deepens, and peak concurrency reaches the
  global cap. This is head-of-line blocking being removed, and it is the regime the design is for.
- **One question**: identical in both columns, to one decimal place. Parallelism costs nothing when
  there is nothing to overlap, which is worth knowing.

**What this does not measure.** It is a single chat on fake workers with fixed durations and no
failures, retries, amendments or cancels, and no real model or network. It measures scheduling
under a clean load, which is what it claims to measure and no more. The wall-clock cost of the
real thing is a different question and is not answered here.
