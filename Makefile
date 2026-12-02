export UV_PROJECT_ENVIRONMENT = /goinre/$(USER)/.venv

install: uv sync

run: uv run python3 -m src

.PHONY: install run