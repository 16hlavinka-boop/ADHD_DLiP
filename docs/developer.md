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

Model definitions and feature formulas are domain code. Services coordinate
data preparation, training, and experiment records. The Streamlit adapter calls
services and handles controls and presentation.

| Package | Responsibility |
| --- | --- |
| `adhd_dlip.services.data` | Downloading, conversion, generic trial loading, inspection, cleaning, shared array transforms, and source identity. |
| `adhd_dlip.features` | Feature formulas for individual pupil traces. |
| `adhd_dlip.services.features` | Feature-dataset preparation and storage. |
| `adhd_dlip.services.modeling` | Neural and classical model definitions, participant pooling, and configurations. |
| `adhd_dlip.services.modeling` | Shared fitting, participant splits, nested validation, and Optuna objectives. |
| `adhd_dlip.services.experiments` | Experiment entry points, validated records, persistence, tuning reuse, and comparisons. |
| `adhd_dlip.adapters.dashboard` | Data preparation and experiment controls, results, and comparison views. |

Data responsibilities are separated by stage:

| Module | Responsibility |
| --- | --- |
| `services.data.ingestion` | Download source data, convert MATLAB, and export prepared arrays. |
| `services.data.loading` | Load signals aligned with trial metadata. |
| `services.data.preprocessing.cleaning` | Remove empty trials, interpolate gaps, and save cleaned datasets. |
| `services.data.preprocessing.transforms` | Average or standardize arrays without reading or writing files. |
| `services.modeling.keras.inputs` | Prepare neural inputs and pad participant trial bags. |
| `services.modeling.split` | Participant holdout and cross-validation partitions. |
| `services.features` | Prepare feature-specific trials, extract features, and store feature tables. |

Domain modules do not import services or adapters. Services do not import
adapters; adapters do not fit models or construct experiment metadata. Data and
feature preparation can be used without Streamlit or importing neural models.
CNN and LSTM share sequence training and validation; baseline estimators use
sklearn pipelines. Baseline imputation and scaling are fitted within training
folds, including SVM calibration folds.

Model defaults share `services.modeling.keras.config.SequenceConfig`; model-specific settings stay
in `CNNConfig` and `LSTMConfig`. Search spaces and experiment budgets are declared
in `services.modeling.keras.config`. Sampling, artifact validation, and dashboard
controls reuse these definitions. Custom search spaces are saved with studies.

Evaluated records in `results/` and reusable tuning artifacts in `tuning/` are
separate. Saved tuning requires matching data, participant splits, fixed settings,
implementation, and runtime. `services.experiments.compatibility` owns those
checks; both dashboard selection and training use them. Record validation and
JSON serialization are shared by storage and dashboard downloads. Source identity
connects derived signal and feature datasets, while each record also fingerprints
its actual input artifact.

See the [Python API](api.md), [documentation setup](documentation.md), and
[contribution policy](https://github.com/16hlavinka-boop/ADHD_DLiP/blob/HEAD/CONTRIBUTING.md).
