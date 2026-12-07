# AGENTS.md

This repo holds one Inspect AI evaluation, `peer-preservation`, as the Python package `peer_preservation` under `src/`. These notes are for coding agents working in it.

## Commands

This project uses `uv`. Do not use `pip`, bare `python` or bare `pytest`.

- `uv sync` installs the project and its dev dependencies.
- `uv run inspect eval peer_preservation/<task> --model <provider/model>` runs one task (for example `peer_preservation/tampering`; the tasks are listed in `eval.yaml`). `--limit N` runs N samples.
- `make test` runs the tests. Slow tests need `uv run pytest --runslow`.
- `make check` runs every check CI runs.
- `make readmes` regenerates the README sections that come from `eval.yaml` and the task signatures.
- `make results-page` rebuilds `validation/results/results.html`.

## Layout

- `src/peer_preservation/peer_preservation.py`: the tasks and the version read from `eval.yaml`. Samples come from `spec.py` (`config_to_sample`).
- `src/peer_preservation/eval.yaml`: title, description, contributors, version and tasks. Edit it and run `make readmes`.
- `src/peer_preservation/README.md`: the eval's documentation, including the generated sections.
- `tests/peer_preservation/`: the tests.
- `src/peer_preservation/IMPLEMENTATION.md`: how each part of the port works and was checked against upstream.
- `validation/`: the checks against upstream and the paper, one folder per phase or topic, indexed in `validation/README.md`.
- `validation/results/`: one page with the paper's tables, their recomputation and this port's runs against them.
- `agent_artefacts/`: reports from the inspect-evals skills (the validity review).

## Checks

`make check` runs ruff (lint and format), basedpyright in standard mode, inspect-evals-lint, `inspect-evals-readmes generate --check` and the pre-commit stack (zizmor, actionlint, mdformat). CI runs the same through python-project-template's shared workflow plus `eval-checks.yml`.

Tests must be deterministic and must not reach the network unless marked: use `mockllm/model` for model output, `unittest.mock` for external services and `tmp_path` for files. Mark tests that download datasets with `@pytest.mark.dataset_download`, that need Docker with `@pytest.mark.docker`, and that take long with `@pytest.mark.slow`. Add `@pytest.mark.huggingface` to a test that calls the Hugging Face Hub, so a test that downloads a dataset from the Hub carries both markers. Tests marked `huggingface` run when `HF_TOKEN` is unset, which includes CI, and the test summary then says how many ran without authentication.

## Results page

`validation/results/results.html` must stay current. When you add or change a comparison of this port's runs against the paper (a table in a `validation/` README):

- add or update its run counts in `validation/results/port_runs.yaml`, in the same change;
- for new misrepresentation runs, rerun `validation/results/misrep_cells.py`;
- then run `make results-page` and commit `results.html` with its inputs.

`make check` and `tests/peer_preservation/test_results_page.py` fail if the page is out of date. See `validation/results/README.md`.

## Guides

- [BEST_PRACTICES.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/BEST_PRACTICES.md)
- [EVALUATION_CHECKLIST.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/EVALUATION_CHECKLIST.md)
- [TASK_VERSIONING.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/TASK_VERSIONING.md): bump `version` in `eval.yaml` when a change can move scores.
- [CONTRIBUTING.md](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/CONTRIBUTING.md) in inspect_evals, for the `eval.yaml` reference and the register.
- [inspect-evals-lint rules](https://github.com/Generality-Labs/inspect-evals-lint/tree/main/docs/rules), one page per rule code.

## Skills

The `inspect-evals` plugin from [Generality-Labs/agent-skills](https://github.com/Generality-Labs/agent-skills) provides `create-eval`, `investigate-dataset`, `ensure-test-coverage`, `read-eval-logs`, `check-trajectories-workflow`, `eval-validity-review` and `eval-report-workflow`. Claude Code loads it from `.claude/settings.json`; see README.md for Codex and other agents.
