# CLAUDE.md — conventions for Claude Code

Castle is a Python 3.12 asyncio group-chat agent: a bot answers many overlapping questions at once,
keeps them ordered, and handles edits and cancels mid-run. Models judge; code decides whatever must be
right. One `ChatActor` per chat is the only writer, every change is an appended event, state is a fold
over events, and everything nondeterministic is an injected port with a fake.

**`SPEC.md` is the source of truth.** Read it before any part. Never edit it unless told to; if it
and this file disagree, the spec wins.

**One session per checkout.** A second session copies the tree.

**This file's own cap is 200 lines.** Shorten prose to stay under it, never a rule.

## Commands

| Command | Does |
| --- | --- |
| `make install` | `uv sync` |
| `make fmt` | `ruff format` then `ruff check --fix` |
| `make lint` | `ruff check` and `ruff format --check` |
| `make type` | `pyright` in strict mode |
| `make imports` | `lint-imports`, the eight import contracts |
| `make test` | `pytest` with branch coverage |
| `make coverage` | the five coverage gates, over the data `make test` left behind |
| **`make check`** | lint + type + imports + test + coverage: the gate for every part |
| `make deep` | the whole suite under the deep Hypothesis profile |

Hypothesis profiles, chosen by `HYPOTHESIS_PROFILE`: `default` (derandomized, 200) keeps `make
check` reproducible; `deep` (randomized, 2000) is `make deep`, and an unregistered name fails at
conftest import. Neither sets a `deadline` and `too_slow` is suppressed: both judge one example in
wall-clock time, so both fail on a loaded machine. A hang is caught by `pytest-timeout`, 120 s at
the gate and 900 s for `deep`. A whole-chat-history property takes `@slow_property`: 40 under
`default`, 2000 under `deep`. Never `@settings(max_examples=N)` — it **overrides** the profile.

## The loop for every part

1. **Prompt.** Read `SPEC.md` and this file first.
2. **Plan.** State which files will be touched and which tests will be written, before writing code.
3. **Build + test.** Tests alongside the code. Pure code gets table-driven tests; anything with
   time gets a `FakeClock` test.
4. **Sweep.** Three review subagents in parallel, each with fresh context and only the diff, the
   named spec sections and this file: **spec checker** (every requirement met / missing / deviated,
   with file:line), **test adversary** (behaviour no test would catch if it broke; adds a
   failing-then-passing test), **conventions auditor** (the rules below, with file:line). From part
   4.3 on add a fourth, **concurrency reviewer** (races, missing cancellation, unawaited tasks,
   anything that could post twice). Every finding is fixed or explicitly declined with a reason.
5. **Gate.** `make check` must pass.
6. **Decisions.** Append this part's rows **before** the report, and restatus any row it
   supersedes. Which file is not a style choice: `DECISIONS.md` (`date | part | decision | reason |
   status`) takes **spec deviations and design rulings**, plus a question nobody can answer yet,
   marked `NEEDS-REVIEW`; `KNOWN_LIMITS.md` (`area | limit | why accepted | what would fix it`)
   takes **declined sweep findings and known limits**.
7. **Report.** Print the report in the exact format below, and write it to `.reports/part-X.Y.md`.
   **`.reports/` is gitignored and never committed**: working notes, not a repo artifact; an
   explicit `sl add` beats the ignore.
8. **Verify.** The report is checked, then the part is committed.

## Report format

```markdown
## Part X.Y report
- Files changed: (git diff --stat)
- Tests: N passed, 0 failed, 0 skipped (list new test names)
- Coverage on touched modules: (per-module %)
- Gate: ruff ok | format ok | pyright 0 errors | import-linter ok
- Sweep findings: (each finding -> fixed / declined + reason)
- Spec deviations: (none, or what and why)
- Simulation/scenario added: (name, or n/a)
- Open questions for Krish:
```

Coverage bar, enforced by `make coverage` rather than by reading the report: **100% line and
branch on `domain/`** and on **`ports/`**, **100% on the adapters a part names** (each part adds its
own files to that run's `--include`), **90% overall**. A `--fail-under=100` must really be 100, so a
single partial branch fails the gate. A part that promises 100% on a file puts that file in the gate. `outbox` has its own gate line. Adapters that hit the
network are excluded and tested by contract tests with fakes.

This repo is **Sapling**, not git: there is no `.git`. The report format above is reproduced from
the spec verbatim, so where it says `git diff --stat`, run `sl diff --stat`; likewise `sl status` for
`git status`.

## Design conventions

- Every state change is a new event type in `events.py`, a state machine row, and a test.
- `ChatState.version` and the store's versions count **events applied**: an empty chat is 0.
- Only `ChatActor` appends events or posts; workers and intake return values.
- Every log line carries `chat_id`, `request_id`, `revision`.
- Pydantic models are frozen and set `extra="forbid"`. Both are checked for every model in the
  package by `test_conventions.py`. No dicts crossing module boundaries.
- `model_construct()` runs no validation: build models through their constructors. A test may use
  it only for a deliberately invalid input, and says which rule it evades.
- Tests build every domain value and event through `tests/builders.py`, the one place that names
  a model's fields for a test of anything other than that model: a model's own unit test builds
  its own subject, because the validation a builder routes around is what that test is about.
  No builder has a default or a positional parameter: each caller passes every field, so the
  choosing stays in the caller's own file, and `tests/unit/test_builders.py` holds the builders to
  the models in both directions.
- `model_copy(update=...)` does not re-validate the fields it replaces, so it is banned everywhere
  under `src/chatagent/` by `test_conventions.py`, adapters included. Change a model with
  `chatagent.domain.fields.evolve(model, **changes)`, which dumps it, overlays the changes and
  re-validates, so every field alias and model validator runs again. A bare `model_copy()` replaces
  nothing and stays allowed. It is an `ast` rule, so `model_copy(**changes)` with the update hidden
  in a dict is evasion: a known limit rather than a defence.
- A new tool: a Pydantic input model, registration in `tools.py`, a `market_fake.py` fixture, a TTL.
- New platform: implement `ChatGateway` and pass `tests/contracts/gateway_contract.py`. **Every
  multi-adapter contract suite lives in `tests/contracts/`**, overriding `SPEC.md`'s path for that
  one. Copy `event_store_contract.py`: module-level tests behind a factory fixture. Use the clock
  suite's class-per-adapter shape only when adapters differ by a *method* the suite calls, and a
  harness only when the port lacks an operation the suite needs.

## Prose discipline

- **A docstring says what and why in about six lines.** No history, no measurements. One that has
  to argue for itself is a `DECISIONS.md` row, and a ledger cell is at most three sentences.
- **Measurements live in `.reports/`**, never in a docstring or a ledger cell: a figure in prose
  goes stale silently and nothing re-runs it.
- **A behaviour change fixes every docstring and every ledger row naming the symbol it changed, in
  the same commit.** This is the house's top recurring defect. `test_conventions.py` holds a live
  row's quoted literals *and* its backticked identifiers to the tree; the rest is a reader's job.

## Naming

This repo follows **PEP 8 naming**, enforced by ruff's `N` rules, with one per-file ignore under
`src/`: N818 on `domain/errors.py`, because the spec fixes the name `IllegalTransition` and a
`# noqa` would be a comment. PEP 8 overrides any personal or global style rule: `snake_case` for
functions, locals and parameters, `UPPER_SNAKE` for module constants, `CapWords` for classes.

Everything else about style still holds: no comments (docstrings are not comments), one operation
per line with every intermediate value named, a named result returned rather than an expression,
beginner-level constructs only (no comprehensions, generator expressions, ternaries, lambdas, or
chained builtins such as `any`/`all`/`zip`), and blank lines between logical blocks.

## Banned calls outside `src/chatagent/adapters/`

Enforced by `tests/unit/test_conventions.py`, which parses every file under `src/`, `tests/sim/`,
`tests/scenarios/` and `tests/golden/`, plus `builders.py`, `histories.py`, `strategies.py`,
`outbox_harness.py` and `conftest.py` directly under `tests/`, with `ast`, resolving aliased,
`from`-style, star and rebound imports (`tests/unit/` is deliberately not scanned):

- `datetime.now`, `datetime.utcnow`, `datetime.today`, `date.today`
- `time.time`, `time.time_ns`, `time.monotonic`, `time.monotonic_ns`, `time.perf_counter`,
  `time.perf_counter_ns`
- `uuid.uuid1`, `uuid.uuid4`, `os.urandom`
- any import of `random` or `secrets`, including `importlib.import_module("random")` and
  `__import__("secrets")` when the module name is a literal
- `asyncio.sleep`, `time.sleep`
- `importlib.import_module` or `__import__` whose module name is not a string literal

Take the time from the injected `Clock`, ids from `IdGen`, randomness from the simulation's seeded
generator.

## `domain/` is stricter still

`src/chatagent/domain/` additionally has **no `async def`, no `await`**, no `@types.coroutine` and
no `open`/`print`/`input`. Its imports are an **allow-list**, not a deny-list: only `__future__`,
`typing`, `enum`, `datetime`, `dataclasses`, `collections.abc`, `functools`, `re`, `pydantic` and
`chatagent.domain.*` (a relative import may not leave the package). Anything else fails the
conventions test, `math` and `json` included. Indirection (`getattr` with a computed attribute,
`eval`, `exec`, `sys.modules`, `attrgetter`) defeats any `ast` scanner: a known limit, not a
defended one.

## Import layering

`domain` imports nothing else from the project. `ports` imports only `domain`. Everything depends
inward. Only `app` and `cli` wire adapters. Eight `lint-imports` contracts in `pyproject.toml`:

| Contract | Rule |
| --- | --- |
| domain is pure (project) | `domain` imports no other `chatagent` subpackage |
| domain is pure (libraries) | `domain` imports no asyncio, aiosqlite, httpx, anthropic, fastapi, structlog |
| ports depend only on domain | `ports` imports no adapters, intake, workers, actor, outbox, app, cli |
| core never touches adapters | `intake`, `workers`, `actor`, `outbox` import no adapters, app, cli |
| adapters stay at the edge | `adapters` imports no intake, workers, actor, outbox, app, cli |
| only the actor appends events | `intake`, `workers`, `outbox`, `app`, `cli` import no `ports.event_store` |
| only the outbox posts | `intake`, `workers` import no `ports.gateway` |
| everything else depends inward | layers `app \| cli` > `actor` > `intake \| workers \| outbox` > `ports` > `domain`; no outward or sibling imports |

Every subpackage must be named by at least one contract, and "domain is pure (project)" must
forbid `domain` importing every other; `test_conventions.py` reads `pyproject.toml` and fails when
one escapes. A directory with no `__init__.py` is invisible to it and `test_smoke_imports.py`
catches that, so neither guard is redundant. `tests/conftest.py` fails any run in which `test_smoke_imports.py` or
`test_conventions.py` is renamed, ignored, skipped or fully deselected, unless the run is `-m live`
or names its own paths.

## Sweep scope

- **Fix what an honest mistake would cause.** Deliberate evasion is a known limit, not a defence:
  write the limit down rather than chase it.
- **Keep tests proportional:** ~3 cases per rule, unless it has real branches.

## Commits

One conventional commit per spec part, shipped as granular stacked PRs with `sl pr submit`, written
after the report is checked. Title
`type(area): short description` — `type` is one of `feat`, `fix`, `migration`, `refactor`, `test`,
`docs`, `chore`; `area` is short and lowercase; the description is a short lowercase phrase. Body is
short bullets under exactly three headings: **Summary** (what changed), **Motivation** (why),
**Tested** (how it was verified, said plainly if it could not be run). No trailers — never append
`Co-Authored-By:` or `Claude-Session:` lines.
