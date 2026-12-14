# Developer guide

## Setup

```bash
uv sync --all-extras
uv run pre-commit install
```

Install the hooks once per clone.

## Checks

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
uv run zensical build --strict
```

## Architecture

CLI adapters call reusable services. Services must not import adapters.
Descriptions below come from package docstrings.

::: adhd_dlip.adapters
    options:
      members: false
      show_root_heading: true
      heading_level: 3
      show_source: false

::: adhd_dlip.services
    options:
      members: false
      show_root_heading: true
      heading_level: 3
      show_source: false

::: adhd_dlip.services.parsing
    options:
      members: false
      show_root_heading: true
      heading_level: 3
      show_source: false

Update package docstrings to change these descriptions. CLI help and API details
are generated in the [CLI](cli.md) and [Python API](api.md) references.

The Streamlit adapter lives in `adapters/dashboard`. Each experiment has its own
tab and controls. Services return a shared `RunResult` with dataset identity,
participant splits, participant-level predictions and metrics for saved run
records. The CNN and LSTM encode each trial and use attention or masked mean pooling
over the participant's bag of trial features. Older trial-level records remain
explicitly marked as trial-level.
Keep model-specific training in `services/models`.
CNN and LSTM share sequence loading and the training/evaluation protocol in
`services/models/training.py`. Their dashboard controls remain separate.
Optuna search in `services/models/tuning.py` accepts a validation scoring callable;
it does not choose data splits or evaluate test data. The current caller uses a
participant holdout; nested validation can later supply an inner-fold objective.
`TuningResult` artifacts in `tuning/` are separate from evaluated `RunResult`
records. Training checks compatibility before applying saved parameters and
records only the tuning ID. Tuning never performs test-set evaluation.
Cleaning preserves sample count and scale. The shared model input transform
averages samples, standardizes each trial, and zero-fills gaps; both tuning and
training use the saved subsampling factor and derived model input length.

See [documentation setup](documentation.md) for previewing docs and
[CONTRIBUTING.md](https://github.com/16hlavinka-boop/ADHD_DLiP/blob/HEAD/CONTRIBUTING.md)
for contribution guidelines.
