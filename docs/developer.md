# Developer guide

## Architecture

The project metadata describes its public functions, interfaces, quality tools,
and collaboration policy. Keep implementation code and tests in clearly owned
locations, and keep public files synchronized with that metadata.

## Development setup

```bash
uv sync --all-extras
uv run pre-commit install
```

Install the hooks once per clone to run the configured checks before each commit.

## Local checks

| Check | Command |
| --- | --- |
| Format | `uv run ruff format --check .` |
| Lint | `uv run ruff check .` |
| Type check | `uv run mypy src` |
| Tests | `uv run pytest` |

See `CONTRIBUTING.md` in the repository root for the complete contribution policy.

## Function metadata

The implemented commands, accepted inputs, emitted outputs should stay aligned with README `biotools-function` metadata blocks.

## Interface contracts

Keep public interface descriptions aligned with implementation files, documentation, and stability status.

- Command-line tool (Stable)

## Project architecture

The Python package uses a `src` layout.
Runtime dependencies point inward: public entry points delegate reusable
behavior to the service layer.

```text
public entry points
    -> adapters/
    -> services/
```

Services must not import interface adapters.

Component paths:
- `src/adhd_dlip/services/`
- `src/adhd_dlip/adapters/`
- `tests/`

### Command-line tool

See the component paths above.

## Automation

- `docs.yml`
- `metadata.yml`
- `quality.yml`
- `tests.yml`

## Documentation publishing

The documentation workflow builds on pushes and pull requests, and deploys to GitHub Pages only from the default branch. In repository Settings → Pages, select **GitHub Actions** as the build source before the first deployment.
