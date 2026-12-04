export UV_PROJECT_ENVIRONMENT = /goinfre/$(USER)/.venv

.PHONY: install run debug lint lint-strict clean

install:
	uv sync

run:
	uv run python3 -m src

debug:
	uv run python3 -m pdb -m src

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +

