export UV_PROJECT_ENVIRONMENT = /goinfre/$(USER)/.venv

.PHONY: install run debug lint lint-strict clean moulinette

install:
	uv sync

run:
	uv run python3 -m src

debug:
	uv run python3 -m pdb -m src

lint:
	uv run flake8 . --extend-exclude=llm_sdk/llm_sdk/__init__.py --exclude=*.json,moulinette
	uv run mypy . --exclude 'llm_sdk/llm_sdk/__init__.py|moulinette|.*\.json$$' \
		--disable-error-code=attr-defined \
		--disable-error-code=no-any-return \
		--warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	uv run flake8 . --extend-exclude=llm_sdk/llm_sdk/__init__.py --exclude=*.json,moulinette
	uv run mypy . --strict --exclude 'llm_sdk/llm_sdk/__init__.py|moulinette|.*\.json$$' \
		--disable-error-code=attr-defined \
		--disable-error-code=no-any-return \
		--warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +

moulinette:
	.PHONY: moulinette

moulinette:
	cd moulinette && uv sync
	uv run python -m moulinette prepare_exercises --set private
	uv run python -m src --functions_definition moulinette/data/input/functions_definition.json --input moulinette/data/input/function_calling_tests.json --output moulinette/data/input/function_calls.json
	uv run python -m moulinette grade_student_answers --set private --student_answer_path data/output/function_calling_results.json