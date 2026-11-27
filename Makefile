.PHONY: sim sim-ci sim-big bench ui-test redpanda-test install fmt lint type imports test coverage deep check ci

install:
	uv sync

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff check .
	uv run ruff format --check .

type:
	uv run pyright

imports:
	uv run lint-imports

test:
	uv run pytest -n auto

coverage:
	uv run coverage report --include='*/chatagent/domain/*' --fail-under=100
	uv run coverage report --include='*/chatagent/ports/*' --fail-under=100
	uv run coverage report --include='*/chatagent/outbox/*' --fail-under=100
	uv run coverage report --include='*/chatagent/intake/rules.py,*/chatagent/intake/classifier.py,*/chatagent/intake/debounce.py,*/chatagent/intake/runner.py' --fail-under=100
	uv run coverage report --include='*/chatagent/actor/*' --fail-under=100
	uv run coverage report --include='*/chatagent/app/wiring.py,*/chatagent/adapters/gateway_web.py,*/chatagent/adapters/market_massive.py' --fail-under=100
	uv run coverage report --include='*/adapters/clock_fake.py,*/adapters/clock_real.py,*/adapters/ids_fake.py,*/adapters/ids_real.py,*/adapters/store_memory.py,*/adapters/gateway_memory.py,*/adapters/store_sqlite.py,*/adapters/_subscriptions.py,*/adapters/model_scripted.py,*/adapters/model_recorded.py,*/adapters/market_fake.py,*/adapters/model_anthropic.py,*/adapters/__init__.py,*/workers/tools.py,*/workers/cache.py,*/workers/worker.py' --fail-under=100
	uv run coverage report --fail-under=90

deep:
	HYPOTHESIS_PROFILE=deep uv run pytest -o timeout=900

check: lint type imports test coverage

ui-test:
	uv run pytest tests/ui/ -m ui -q --no-cov -p no:randomly

redpanda-test:
	uv run pytest tests/unit/adapters/test_store_redpanda.py tests/contracts/event_store_contract.py -m redpanda -q --no-cov -p no:randomly

ci: check sim-ci

sim:
	CASTLE_SIM_SEEDS=2000 CASTLE_CRASH_SEEDS=500 uv run pytest tests/sim/ -q --no-cov -p no:randomly

sim-ci:
	CASTLE_SIM_SEEDS=1000 CASTLE_CRASH_SEEDS=250 uv run pytest tests/sim/ -q --no-cov -p no:randomly -o timeout=900

sim-big:
	CASTLE_SIM_SEEDS=10000 CASTLE_CRASH_SEEDS=500 uv run pytest tests/sim/ -q --no-cov -p no:randomly -o timeout=1800

bench:
	uv run benchmark > .reports/benchmark.md
	@echo "wrote .reports/benchmark.md"
