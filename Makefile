check:
	uv run ruff check
	uv run ruff format --check
	uv run basedpyright src tests
	uv run inspect-evals-lint --all
	uv run inspect-evals-readmes generate --check
	uv run python validation/results/build_page.py --check
	uv run pre-commit run --all-files

test:
	uv run pytest

readmes:
	uv run inspect-evals-readmes generate

results-page:
	uv run python validation/results/build_page.py

hooks:
	uv run pre-commit install

.PHONY: check test readmes results-page hooks
