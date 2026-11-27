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

That writes `.reports/benchmark.md` — the table and a chart for both shapes.

The mixed-workload figures are repeated below, because this is the document a reader opens to see
the claim. `CLAUDE.md` keeps measurements out of docstrings and ledger cells for a good reason: a
number pasted into prose goes stale silently and nothing re-runs it. The answer here is not to
hide the number but to make something re-run it — `tests/unit/test_readme_numbers.py` holds each
figure below against the report that produced it, so a measurement that moves fails the build
until this file moves too.

## The mixed workload, measured

| questions | serial, last answer | parallel, last answer | speedup | peak |
| --- | --- | --- | --- | --- |
| 1 | 2.6s | 2.6s | 1.00x | 1 |
| 2 | 22.6s | 21.6s | 1.05x | 2 |
| 4 | 44.6s | 23.6s | 1.89x | 3 |
| 8 | 88.6s | 27.6s | 3.21x | 5 |
| 16 | 176.6s | 36.6s | 4.83x | 8 |

```
last answer, simulated seconds (lower is better)

n=1   serial   ##                                       2.6
      parallel ##                                       2.6  (1.00x)

n=2   serial   ######                                   22.6
      parallel ######                                   21.6  (1.05x)

n=4   serial   ###########                              44.6
      parallel ######                                   23.6  (1.89x)

n=8   serial   #####################                    88.6
      parallel #######                                  27.6  (3.21x)

n=16  serial   ######################################## 176.6
      parallel #########                                36.6  (4.83x)

```

A quick question arriving behind a medium one waits the full twenty seconds in the serial column
and does not wait at all in the parallel one. That gap is the whole design, and it widens with
the backlog: 1.05x at two questions, 4.83x at sixteen.

## What the numbers say, and what they do not

Both shapes are in `.reports/benchmark.md` after `make bench`. What they show:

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
