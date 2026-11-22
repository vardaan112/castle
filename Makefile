.PHONY: install fmt lint type imports test deep check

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
	uv run pytest

deep:
	HYPOTHESIS_PROFILE=deep uv run pytest

check: lint type imports test
