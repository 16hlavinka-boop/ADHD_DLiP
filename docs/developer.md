# Developer guide

## Setup and checks

```bash
uv sync --all-extras
uv run pre-commit install
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest
uv run zensical build --strict
```

## Architecture

Services own data preparation, modeling, and experiment records. Adapters handle
controls and presentation. Services do not import adapters.

| Package | Responsibility |
| --- | --- |
| `services.data.ingestion` | Download, convert MATLAB, and export prepared arrays. |
| `services.data.preprocessing` | Clean datasets and transform signal arrays. |
| `services.data` | Generic loading, inspection, and source identity. |
| `adhd_dlip.features` | Per-trial feature formulas. |
| `services.features` | Feature-dataset preparation and storage. |
| `services.modeling` | Public configuration, fitting, tuning, and validation entry points. |
| `services.modeling.keras` | CNN/LSTM inputs, fitting, Optuna search, and refitting. |
| `services.modeling.sklearn` | Engineered feature inputs, classical fitting, and grid search. |
| `services.experiments` | Record validation, persistence, tuning compatibility, and comparisons. |
| `adapters.dashboard` | Data controls, experiment controls, and result views. |

Each modeling backend has a `models/` subpackage for model construction.
The remaining module conventions are `config`, `inputs`, `fit`, `tune`, and
`validate`. These contain backend-specific work; they do not copy shared workflow
logic. Keras models share participant pooling and fitting across CNN and LSTM.
Sklearn models share preprocessing and calibration pipelines.

`modeling.config` owns common run defaults. `modeling.split` constructs participant
partitions, including the complete nested-fold plan used by both backends.
Metrics, result validation, persistence, and comparisons remain shared in
`services.experiments`. Backend validation keeps its own parameter-selection and
refitting rules. Tuning accepts a validation scorer and never evaluates test data.

Model and search settings live in each backend's `config.py`. Shared entry points
are exported from `services.modeling`; backend model construction and fitting can
also be imported directly for reports. Data and feature preparation do not import
neural models or Streamlit.

Evaluated records in `results/` and reusable tuning artifacts in `tuning/` are
separate. Saved tuning requires matching data, participant splits, fixed settings,
implementation, and runtime. `services.experiments.compatibility` owns those
checks; dashboard selection and training use them. Storage and downloads share
validated JSON serialization. Source identity connects derived datasets, while
each record also fingerprints its actual input artifact.

See the [Python API](api.md), [documentation setup](documentation.md), and
[contribution policy](https://github.com/16hlavinka-boop/ADHD_DLiP/blob/HEAD/CONTRIBUTING.md).
