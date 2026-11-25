# CLAUDE.md — conventions for Claude Code

Castle is a Python 3.12 asyncio group-chat agent: a bot in a group chat answers many overlapping
questions at once, keeps the answers clear and ordered, and handles edits and cancels mid-run. Models
make judgments; code makes every decision that must be right. One `ChatActor` per chat is the only
writer, every change is an appended event, current state is a fold over events, and everything
nondeterministic (clock, ids, randomness, model calls, market data, gateway) is an injected port with
a fake.

**`SPEC.md` is the source of truth.** Read it before acting on any part prompt. Never edit `SPEC.md`
unless explicitly told to. If the spec and this file disagree, the spec wins and this file is wrong.

**One session per checkout.** Two sessions shared this tree once, each read the other's writes as a
misbehaving subagent, and test files were overwritten five times. A second session takes its own copy.

**This file's own size cap is 200 lines.** Shorten the prose to stay under it, never a rule: a rule
that no longer fits goes in full and something else gets tightened.

## Commands

| Command | Does |
| --- | --- |
| `make install` | `uv sync` |
| `make fmt` | `ruff format` then `ruff check --fix` |
| `make lint` | `ruff check` and `ruff format --check` |
| `make type` | `pyright` in strict mode |
| `make imports` | `lint-imports`, the seven import contracts |
| `make test` | `pytest` with branch coverage |
| `make coverage` | the two coverage gates, over the data `make test` left behind |
| **`make check`** | lint + type + imports + test + coverage: the gate for every part |
| `make deep` | the whole suite under the deep Hypothesis profile |

Hypothesis profiles, chosen by `HYPOTHESIS_PROFILE`: `default` (derandomized, 200 examples) keeps
`make check` reproducible; `deep` (randomized, 2000) is `make deep`. An unregistered name fails
loudly at conftest import. A 120 s `pytest-timeout` turns a hang into a failure with a stack
dump; `make deep` uses 900 s, since a property at 2000 examples passes 120 s honestly. A property
generating a whole chat history takes `@slow_property`: 40 under `default`, 2000 under `deep`.
Never `@settings(max_examples=N)` on a test — it **overrides** the profile, capping `make deep`.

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
6. **Decisions.** Append this part's rows **before** writing the report, and change the status of
   any row this part supersedes. Two files, and which one a row goes in is not a style choice:
   `DECISIONS.md` (`date | part | decision | reason | status`) takes **spec deviations and design
   rulings**, plus a question nobody can answer yet, marked `NEEDS-REVIEW`. `KNOWN_LIMITS.md`
   (`area | limit | why accepted | what would fix it`) takes **declined sweep findings and known
   limits**. The fourth column is the point of the split: a limit nobody wrote an exit for is a
   limit that becomes a defect later, discovered by whoever trips over it.
7. **Report.** Print the report in the exact format below, and write it to `.reports/part-X.Y.md`.
   **`.reports/` is gitignored and never committed**: a report is working notes, not a repo
   artifact, and an explicit `sl add` overrides the ignore, which is how three once got tracked.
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
single partial branch fails the gate. A bar a report merely asserts is a bar that silently slips, so
a part that promises 100% on a file puts that file in the gate. `outbox` has its own
package-level line in the gate as of part 3.2, beside `domain/` and `ports/`. Adapters that hit the
network are excluded and tested by contract tests with fakes.

This repo is **Sapling**, not git: there is no `.git`. The report format above is reproduced from
the spec verbatim, so where it says `git diff --stat`, run `sl diff --stat`; likewise `sl status` for
`git status`.

## Design conventions

- `domain/` is pure: no I/O, no asyncio, no clock or random calls.
- Never call `datetime.now()`, `uuid4()`, `random` or `asyncio.sleep` outside `adapters/`.
- Every state change is a new event type in `events.py`, a state machine row, and a test.
- `ChatState.version` and the `EventStore`'s versions both count **events applied**, so an empty
  chat is version 0 and the first event in a chat has version 1.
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

## Naming

This repo follows **PEP 8 naming**, enforced by ruff's `N` rules, with exactly one per-file
ignore: N818 on `domain/errors.py`, because the spec fixes the name `IllegalTransition` and a
`# noqa` would be a comment. PEP 8 overrides any personal or global style rule: `snake_case` for
functions, locals and parameters, `UPPER_SNAKE` for module constants, `CapWords` for classes.

Everything else about style still holds: no comments (docstrings are not comments), one operation
per line with every intermediate value named, a named result returned rather than an expression,
beginner-level constructs only (no comprehensions, generator expressions, ternaries, lambdas, or
chained builtins such as `any`/`all`/`zip`), and blank lines between logical blocks.

## Banned calls outside `src/chatagent/adapters/`

Enforced by `tests/unit/test_conventions.py`, which parses every file under `src/`, `tests/sim/`,
`tests/scenarios/` and `tests/golden/`, plus `tests/histories.py` and `tests/strategies.py` because
the simulation imports them, with `ast`, resolving aliased, `from`-style, star and rebound imports
(`tests/unit/` is not scanned):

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
inward. Only `app` and `cli` wire adapters. Seven `lint-imports` contracts in `pyproject.toml`:

| Contract | Rule |
| --- | --- |
| domain is pure (project) | `domain` imports no other `chatagent` subpackage |
| domain is pure (libraries) | `domain` imports no asyncio, aiosqlite, httpx, anthropic, fastapi, structlog |
| ports depend only on domain | `ports` imports no adapters, intake, workers, actor, outbox, app, cli |
| core never touches adapters | `intake`, `workers`, `actor`, `outbox` import no adapters, app, cli |
| adapters stay at the edge | `adapters` imports no intake, workers, actor, outbox, app, cli |
| only the actor appends events | `intake`, `workers`, `outbox` import no `ports.event_store` |
| everything else depends inward | layers `app \| cli` > `actor` > `intake \| workers \| outbox` > `ports` > `domain`; no outward or sibling imports |

Every `chatagent` subpackage must be named by at least one contract, and the "domain is pure
(project)" contract must forbid `domain` from importing every other one; `test_conventions.py` reads `pyproject.toml` and fails when
a new subpackage escapes both. `tests/conftest.py` fails any run in which `test_smoke_imports.py` or
`test_conventions.py` is renamed, ignored, skipped or fully deselected, unless the run is `-m live`
or names its own paths.

## Sweep scope

- **Fix what an honest mistake would cause.** Deliberate evasion is a known limit, not a defence:
  `getattr` tricks with a computed attribute, `eval`, `exec` and reaching through `sys.modules` all
  slip past an `ast` scanner, and the answer is to write the limit down, not to chase it.
- **Keep tests proportional:** at most about 3 cases per rule, unless the rule has real branches.

## Commits

One conventional commit per spec part, shipped as granular stacked PRs with `sl pr submit`, written
after the report is checked. Title
`type(area): short description` — `type` is one of `feat`, `fix`, `migration`, `refactor`, `test`,
`docs`, `chore`; `area` is short and lowercase; the description is a short lowercase phrase. Body is
short bullets under exactly three headings: **Summary** (what changed), **Motivation** (why),
**Tested** (how it was verified, said plainly if it could not be run). No trailers — never append
`Co-Authored-By:` or `Claude-Session:` lines.
