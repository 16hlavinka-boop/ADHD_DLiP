# Usage

## Install and start the dashboard

```bash
uv sync --all-extras
uv run adhd-dlip-dashboard
```

The Data tab prepares and cleans pupil signals and extracts baseline features.
A ready feature dataset is summarized with participant, class, trial, and
feature counts (also available as `summarize_feature_dataset`).
CNN, LSTM, and baseline experiments have separate tabs and use nested
cross-validation. Compare accepts any saved runs on the same source data. It
lists the settings that differ and notes when outer folds differ, since scores
are then not paired per fold. A ranking chart orders runs by a chosen metric's
outer-fold mean, with ± 1 SD bars (`reports.metric_ranking` and
`reports.ranking_chart` in notebooks).

In Exp: CNN and Exp: LSTM, check **Tune** for each parameter to search;
unchecked parameters use their **Fixed value**. **Edit search** sets ranges,
spacing, or candidate values; complete filter and kernel profiles use JSON.
Uncheck all to evaluate one fixed configuration per outer fold. Fold counts are
under **Validation**; epochs, seed, and trial budget are under **Run settings**.
Hover a parameter name for a short description. The **Run plan** line above
the run button summarizes what is tuned and how many model fits a run needs.

Exp: Baseline uses the same layout: choose classifiers, set folds under
**Validation** and the seed under **Run settings**. **Hyperparameter grids**
lists comma-separated candidate values per classifier, starting from the
defaults. Saved runs are shown only when the folds, seed, and grid match. With
several classifiers, a comparison table and pooled ROC curves come first, and
each classifier's details have their own tab. Classifiers run one at a time with
a progress bar, and each record is saved as soon as its classifier finishes.

A saved run is shown when the whole configuration matches, including the
implementation and runtime versions. Otherwise the tab offers **Tune and run
nested CV**, or **Run nested CV** when every parameter is fixed. Reruns are
explicit and save a fresh record; editing settings never starts training.

During a run, progress bars track outer folds and trials, with elapsed and
estimated remaining time. The loss chart adds a
line for every inner-fold fit and the refit of the current outer fold (solid:
validation, dotted: training; one color per trial). The search chart adds a line
per outer fold with each candidate's mean inner validation loss and the best so
far. A summary table lists each scored candidate's searched values and loss,
marks the selected one, and adds its outer test scores. Saved runs show the same
table, including pruned candidates, under **Candidates per fold**. They also list
each fold's tuned values under **Selected parameters per fold**, and records keep
the loss histories so **Learning curves** can redraw the loss chart per fold.

## Image-and-prompt API experiment

In **Exp: LLM**, choose a pupil dataset and participant, edit **Model** and
**Prompt**, then click **Preview image**. The image is a heatmap with one row per
trial in dataset order. Consecutive groups of eight samples are averaged within
each trial using the shared subsampling transform. Each resulting bin is one
pixel wide; each trial is four pixels high, repeated without blending adjacent
trials. An 8,000-sample, 151-trial input produces a 1,000 × 604 PNG. It contains
no titles, axes, ticks, labels, colorbar, or other annotations. Colors range from
purple (−4) to yellow (+4), using the same fixed scale for the supplied pupil
z-scores in every participant. Values outside the range saturate at the endpoint
colors; source values are unchanged. A bin is gray when all its samples are
missing; otherwise its observed samples determine the mean. Binning reduces
temporal detail and can obscure short gaps within a bin. Trials are never
averaged together, and no new standardization or interpolation is applied. The
saved saturation fraction counts finite bins outside the display range. The
prompt explains the encoding; sample bins do not imply aligned elapsed timestamps.

Create an API key in [Google AI Studio](https://aistudio.google.com/apikey)
using a free-tier project. From the repository root:

```bash
cp .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` to your key, then start the dashboard:

```bash
uv run adhd-dlip-dashboard
```

The dashboard launcher loads `.env` from the working directory automatically.
The file is optional, and exported environment variables take precedence.
`.env` is ignored by Git; `.env.example` contains only an empty setting.
Library imports do not load `.env`; notebooks can use an exported key or call
`dotenv.load_dotenv()` explicitly. Previewing images and reading saved responses
need no key. The default model is
`gemini-4-hydrogen`; model availability and quotas depend on the project. Keep
billing disabled to stay on the free tier. The app does not check billing status.
Requests start only through **Send to Gemini**, **Run again**, or **Run all
participants**. Each request sends one participant's generated PNG and the
configured prompt, with no automatic retries or model fallback.

Select **All participants** under **Run for** to process the whole dataset.
The preview shows one selected participant; every participant uses the same
image settings and prompt in a separate, independent request. **Run all
participants** reports progress and saves each response immediately. Completed
matching responses are reused unless **Rerun completed participants** is checked.
The first error, including a quota limit, stops the batch while keeping completed
responses. Run it again to resume through saved matches. Cached batches can be
read without a key; an uncached participant requires one.

The participant table attaches IDs locally and reads `predicted_group` from the
response JSON (ADHD = 1, non-ADHD = 0). Blank predictions mean abstention,
incomplete output, or a custom response without a valid JSON group. Raw responses
remain available under **Inspect a response**. Editing controls never starts a
request.

The default prompt describes the exact heatmap encoding and requests JSON with
`predicted_group`, an uncalibrated `adhd_score`, and a brief `explanation`. This is
an exploratory, zero-shot research task, not a clinical assessment. No labeled
reference images or participant labels are sent. The prompt forbids inventing
reference evidence, inferring eye movements from pupil fluctuations, or making
unsupported precise measurements, and allows abstention when evidence is
insufficient. These responses are not diagnoses.

Responses and the input PNG are saved under `results/api/<request-id>/`.
Matching data, image, model, prompt, and request settings restore the latest
response, also after restarting. The library reuses the latest completed
response even if a newer attempt is incomplete; the dashboard shows the latest
attempt. **Run again** saves a fresh response. Incomplete responses are retained
for inspection but are not reused as completed results. Unreadable records are
reported and skipped. Storage is checked before requests, and images and records
are written atomically. The JSON record includes
source and dataset fingerprints, participant ID (local only), heatmap settings,
value range, saturation fraction, API revision, token limit, timestamps, and the
full provider response including
any usage information. Keys are never saved. Response records are exploratory
outputs, separate from nested-CV scores and the Compare tab.

From a notebook or report:

```python
from pathlib import Path
from adhd_dlip.services.modeling import (
    APIConfig, prepare_participant_image, run_api_experiment,
)

image = prepare_participant_image(Path("data/cleaned"), subject_id=1)
response = run_api_experiment(image, config=APIConfig())
print(response.text)

# Save or reuse one response at a time for every participant.
from adhd_dlip.services.modeling import run_api_batch
from adhd_dlip.services.experiments.api import api_response_rows

responses = []
for response in run_api_batch(Path("data/cleaned"), config=APIConfig()):
    responses.append(response)
print(api_response_rows(responses))
```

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
from adhd_dlip.services.modeling import CNNConfig, run_nested_experiment
from adhd_dlip.services.experiments import save_nested_cv_run

run = run_nested_experiment(
    cleaned,
    config=CNNConfig(),
)
save_nested_cv_run(run, Path("results"))
```

Use `LSTMConfig` with the same experiment functions to run the LSTM.

Nested CV selects parameters on inner participant folds and evaluates on outer
folds. The trial budget applies per outer fold. Each model setting is either fixed
or tuned. Results include selected parameters, studies, predictions, and fold
metrics. Nested CV is the evaluation workflow for locally fitted model families.

Model inputs are averaged, standardized per trial, and zero-filled. An optional
missingness channel marks windows with no observations. All trials from one
participant stay together in validation.

For report tables and ROC plots, use `compare_runs` from
`adhd_dlip.services.experiments.comparison`. It returns a DataFrame and a Plotly figure.
Comparisons report fold means and sample standard deviations, with pooled
out-of-fold ROC curves.

See the [Python API reference](api.md) for configurations and functions, and the
[data guide](data.md) for preprocessing details.

## Parameter defaults and overrides

`CNNConfig` and `LSTMConfig` share input and fitting defaults, including early
stopping `patience`. The dashboard reads these defaults too. Model settings and
search specifications live in `services.modeling.keras.config`; shared trial/fold
defaults live in `services.modeling.config`.

`search_space` is a JSON-serializable mapping. Listed parameters are tuned on the
inner folds; omitted parameters keep their configuration values:

```python
run = run_nested_experiment(
    cleaned,
    config=CNNConfig(subsample_factor=5),
    n_trials=10,
    search_space={
        "dropout": {"type": "float", "low": 0.1, "high": 0.5, "step": 0.1},
        "pooling": {"type": "categorical", "choices": ["attention", "mean"]},
        "n_layers": {"type": "int", "low": 1, "high": 3},
    },
)
```

`None` uses `default_search_space`; `{}` evaluates one fixed configuration per
outer fold without an Optuna study. Numeric ranges support `step` or `log`.
Categorical choices can contain complete CNN filter or kernel profiles;
`base_filters` derives a doubled profile capped at 128 and cannot be searched
with `filters`. Fixed values and search schemas are validated before running.
Invalid combinations, such as CNN depths that do not fit the input after pooling,
are pruned before fitting; fixed values are never adjusted. Input dimensions are
derived; seeds, epoch budgets, and fold counts are run controls. Sampling order
does not depend on JSON key order.

Each outer fold's study records a `specification` with `fixed`, `search`, and
`derived` fields, plus trial states, sampled values, and the selected epochs.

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

Comparisons require the same source data, participants, labels, and scoring
rules; outer folds may differ (`folds_paired` tells whether they match), and
`reports.differences_table` lists the settings that differ. Outputs remain regular DataFrames, Plotly figures, and validated records;
report code does not need to import the dashboard. For fitted estimators or
neural models, use the lower-level functions in `services.modeling`.

The dashboard's run tables and charts come from
`adhd_dlip.services.experiments.reports`, so a notebook (for example on Colab or
Kaggle) can show the same views for saved runs:

```python
import altair as alt
from adhd_dlip.services.experiments import load_nested_cv_runs
from adhd_dlip.services.experiments import reports

runs, _ = load_nested_cv_runs(Path("results"))
run = runs[0]
reports.fold_table(run)  # outer-fold scores
reports.candidate_table(run)  # every candidate, selected marked
reports.selected_parameter_table(run)  # tuned values per fold
alt.Chart.from_dict(
    reports.with_data(reports.loss_chart(), reports.learning_curves(run, 1))
)
alt.Chart.from_dict(
    reports.with_data(
        reports.search_chart(reports.candidate_unit(run)),
        reports.search_progress(run),
    )
)
```

Tables are DataFrames and charts are Vega-Lite specifications, so they also
export to CSV, HTML, or images with the usual pandas and Altair tools.
