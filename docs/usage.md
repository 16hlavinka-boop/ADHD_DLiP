# Usage

## Install and start the dashboard

```bash
uv sync --all-extras
uv run streamlit run src/adhd_dlip/adapters/dashboard/streamlit_app.py
```

The Data tab prepares and cleans pupil signals and extracts baseline features.
CNN, LSTM, and baseline experiments have separate tabs. Saved results are
available in Compare when their source data, participant partitions, and
validation protocol match.

## Use the library

Use the same functions in a notebook or report:

```python
from pathlib import Path

from adhd_dlip.services.data import clean_dataset, prepare_dataset
from adhd_dlip.services.features import prepare_feature_dataset

prepared = prepare_dataset(data_dir=Path("data"))
cleaned = clean_dataset(prepared, Path("data/cleaned"))
features = prepare_feature_dataset(prepared, Path("data/feature_engineered"))
```

Cleaning writes a new directory. Feature tables are saved separately from pupil
signals. Both carry the prepared dataset's source identity for model comparison.

```python
from adhd_dlip.services.modeling import CNNConfig
from adhd_dlip.services.modeling import run_nested_experiment
from adhd_dlip.services.experiments import save_nested_cv_run

run = run_nested_experiment(
    cleaned,
    config=CNNConfig(),
)
save_nested_cv_run(run, Path("results"))
```

Use `LSTMConfig` with the same experiment functions to run the LSTM.

Nested CV selects parameters on inner participant folds and evaluates on outer
folds. The trial budget applies per outer fold. Pooling and missingness settings
stay fixed. Results include selected parameters, studies, predictions, and fold
metrics. The dashboard also supports a single participant split and standalone
holdout tuning; tuning artifacts are saved separately in `tuning/`.

Model inputs are averaged, standardized per trial, and zero-filled. An optional
missingness channel marks windows with no observations. All trials from one
participant stay together in validation.

For report tables and ROC plots, use `compare_runs` from
`adhd_dlip.services.experiments.comparison`. It returns a DataFrame and a Plotly figure.
Nested comparisons report fold means and sample standard deviations, with pooled
out-of-fold ROC curves. Single-split and nested results are grouped separately.

See the [Python API reference](api.md) for configurations and functions, and the
[data guide](data.md) for preprocessing details.

## Parameter defaults and overrides

`CNNConfig` and `LSTMConfig` share input and fitting defaults, including early
stopping `patience`. The dashboard reads these defaults too. Search ranges and
trial/fold defaults live in `services.modeling.keras.config`; model defaults and search
bounds are separate settings.

Override only the search settings needed for an experiment:

```python
from adhd_dlip.services.modeling.keras.config import CNNSearchSpace

space = CNNSearchSpace(
    learning_rate=(1e-4, 1e-3),
    n_layers=(1, 3),
)
run = run_nested_experiment(cleaned, config=CNNConfig(), search_space=space)
```

Use `LSTMSearchSpace` for LSTM. `tune_experiment` accepts the same `search_space`
argument. CNN depth is also limited by input length and pooling. Search settings
are saved in the study metadata alongside the actual candidate values.

Baseline nested experiments accept a grid override per classifier:

```python
from adhd_dlip.services.modeling import run_nested_baseline_experiment

baselines = run_nested_baseline_experiment(
    features.parent,
    classifiers=("logistic_regression",),
    parameter_grids={"logistic_regression": {"C": (0.1, 1.0, 10.0)}},
)
```

Unspecified classifiers use their declared default grids. Estimator defaults
come from sklearn; the logistic regression iteration limit remains explicit.

## Report tables and figures

```python
from adhd_dlip.services.experiments import compare_runs
from adhd_dlip.services.modeling import run_nested_baseline_experiment

baselines = run_nested_baseline_experiment(
    features.parent,
    classifiers=("logistic_regression",),
    outer_folds=5,
    inner_folds=3,
)
table, roc = compare_runs([run, baselines["logistic_regression"]])
table.to_csv("comparison.csv", index=False)
roc.write_html("roc.html", include_plotlyjs=True)
```

Comparisons require the same source, participant partitions, labels, and scoring
rules. Outputs remain regular DataFrames, Plotly figures, and validated records;
report code does not need to import the dashboard. For fitted estimators or
neural models, use the lower-level functions in `services.modeling`.
