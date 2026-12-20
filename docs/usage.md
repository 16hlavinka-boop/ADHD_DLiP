# Usage

## Install and start the dashboard

```bash
uv sync --all-extras
uv run adhd-dlip-dashboard
```

The Data tab prepares and cleans pupil signals and extracts baseline features.
A ready feature dataset is summarized with participant, class, trial, and
feature counts (also available as `summarize_feature_dataset`).
1D CNN, Image CNN, LSTM, and baseline experiments have separate tabs and use nested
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

**Exp: Image CNN** uses a 2D numeric pupil heatmap per participant. It shares
`prepare_pupil_heatmap` with the API's PNG renderer: trial rows, sample bins,
fixed −4 to +4 clipping, and missing bins have the same meaning. The CNN divides
values by 4 and adds a missingness channel; missing values are zero-filled.
**Trial capacity** is fixed before validation (160 by default), kept across all
folds, and never tuned. Participants exceeding it are rejected before fitting;
trials are never cropped. A separate valid-trial mask excludes structural padding
through convolution, pooling, and aggregation. There is no image resizing or
color decoding.

The default model has three 1×3 convolution blocks with 8/16/32 filters. Kernels
and max pooling operate only along samples within each trial. A masked mean
aggregates the trial features before dropout and a binary output, so predictions
are invariant to trial-row permutations. Numeric inputs use the same seeded
shuffle as PNG preparation (seed 42). The fixed default uses 16 samples per bin;
the input search includes 8/16/20/32/40. Eight matches the API heatmaps. Parameters
can be fixed or tuned using the shared controls. Nested CV, live progress, saved
runs, and Compare work the same way as for the other Keras classifiers.

CNN, Image CNN, and LSTM run up to **four outer folds in separate processes** by
default. Set **Run settings → Outer-fold workers** to change this, or use
`run_nested_experiment(..., workers=1)` for sequential execution. Workers are
capped by the fold count and available CPUs. Each worker limits TensorFlow's
compute threads; trials and inner folds remain sequential within each outer
fold. Worker/thread counts are recorded as execution settings, outside the
hyperparameter search. Changing workers alone can still reuse a matching saved
run; choose an explicit rerun to execute it again.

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
estimated remaining time. The live loss chart includes inner fits and refits
across outer folds (solid: validation; dotted: training; one color per outer
fold). Hover a curve to identify its trial and inner fold. The search chart adds a line
per outer fold with each candidate's mean inner validation loss and the best so
far. A summary table lists each scored candidate's searched values and loss,
marks the selected one, and adds its outer test scores. Saved runs show the same
table, including pruned candidates, under **Candidates per fold**. They also list
each fold's tuned values under **Selected parameters per fold**, and records keep
the loss histories so **Learning curves** can redraw the loss chart per fold.

## Image-and-prompt API experiment

First select a pupil dataset under **Data → Prepare LLM images** and click
**Prepare images**. PNGs and their manifest are saved under that dataset's
`images/seed-<seed>/` folder and reused when they match. **Row-order seed**
defaults to 42 and is independent of the validation seed. Preparation reports
participant progress; experiments load saved images without rendering them again.

In **Exp: LLM**, choose that pupil dataset, edit **Model** and **Prompt**, and set
outer folds, random seed, and references per group under **Validation**. Click
**Preview fold** and select an image to inspect. Each image is a heatmap with one
row per trial, shuffled reproducibly per participant. Vertical order and adjacency have
no temporal meaning; sample order within each trial is preserved. Choose the
same **Row-order seed** as in Data. Consecutive groups of eight samples are averaged
within each trial using the shared subsampling transform. Each resulting bin is one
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

To inspect sensitivity, select **Prepare three row orders for a sensitivity check**
in Data, then **Exp: LLM → Row-order check → Check row orders** after previewing a
fold. This explicitly sends one request at each of three predeclared seeds
(default: 42, 43, 44), reusing completed matches. The fold, references, and prompt
stay fixed. The table shows group agreement and disagreements;
partial checks stay marked incomplete. Responses are saved normally. This does
not select a best seed, and model variability can also affect agreement.
Library users can call `run_api_row_order_check` and report
`experiments.api_evaluation.row_order_stability` after preparing those seeds.

Start your [UvA AI proxy](https://github.com/immischein/UvA-AI-proxy) in a
separate terminal. For an existing checkout and virtual environment:

```bash
cd /path/to/UvA-AI-proxy
source .venv/bin/activate
HOST=127.0.0.1 bash start.sh
```

The proxy must pass inline images on to the model as images and report their number as
`images_sent`. Requests stop with an error if it does not, because the original
version stores images as documents and the models then only get a short text
description.

Follow the proxy's browser sign-in if requested. Its `SESSION_TOKEN` stays with
the proxy; do not copy it into this project. Access uses your UvA account and its
limits. Leave the proxy running, then launch the dashboard from this repository:

```bash
uv run adhd-dlip-dashboard
```

In **Exp: LLM**, **Proxy URL** defaults to `http://127.0.0.1:8000` (without `/v1`).
The default model is `claude-sonnet-4.6`; use the full ID of an image-capable model exposed by
the proxy's `/v1/models`. The returned ID must match; there is no model fallback.
Previewing images and reading saved responses need no running proxy.

Optionally copy `.env.example` to `.env` and set `UVA_PROXY_URL` for another host
or port. The launcher loads `.env` automatically; exported environment variables
take precedence. `.env` is ignored by Git. Library imports do not load `.env`;
notebooks can export the variable, call `dotenv.load_dotenv()`, or pass
`APIConfig(proxy_url="http://127.0.0.1:8000")`. No API key is needed in this project.

In the dashboard, requests start only through **Run fold**, **Run fold again**, or
**Run all folds**.
Every attempt starts a fresh chat and attaches the PNGs to its messages, each directly
after its anonymous name and role. UvA accepts 10 images per message, so the
references go first and the held-out participants follow in further messages, the last
of which asks for the answer. Message numbers, attempts and retry countdowns appear
for both single-fold and batch runs. Temporary HTTP 408, 500, 502, 503, and 504 errors
and connection/read timeouts receive up to three retries with 2, 4, and 8 second base
waits plus 0–2 seconds of jitter. Authentication and quota errors stop immediately.
Each message uses a 300-second network timeout. The proxy ignores temperature and
token-limit settings, so none are sent. A fold takes two chats. Each contains:

- All labeled **training** participants, the same ones the other models learn from.
- Every **held-out** participant in one outer fold, with labels withheld. The second
  chat shows their trials in another order (the next row-order seed).

Outer folds use the shared stratified participant splitter, matching CNN/LSTM when the
dataset, fold count, and seed match. Training and assessment participants are disjoint
within each request. All trials of a participant stay together, and each participant
is assessed in one fold. The prompt is fixed before evaluation; there
is no inner tuning for these API requests. Images use request-local names
(`reference_1`, `assessment_1`, etc.); participant IDs are attached locally, never
sent. The preview includes every reference and assessment image and shows reference
labels separately from the PNG.

Select **All folds** under **Run for** to assess the whole dataset.
**Run all folds** reports fold progress and saves each response immediately.
Completed matching responses are reused unless **Rerun completed folds** is
checked. An error that cannot be retried, or exhausting the retry limit, stops
the batch while keeping saved responses. Run it again to resume through completed
matches. Cached batches need no running proxy; an uncached fold requires an
active proxy session. Editing controls never starts a request.

The default prompt describes the encoding and reference-based task. It requests one
JSON object with a `predictions` array: exactly one entry per assessment image, with
its request-local name as `participant_id`, `predicted_group` (ADHD = 1, non-ADHD =
0), an uncalibrated `adhd_score`, and a brief `explanation`. Every participant must be
judged; weak evidence shows as a score near 0.5. Text around the JSON object is
ignored. Missing, duplicate, or unexpected IDs and invalid groups or scores make the
response incomplete for reuse; raw outputs remain inspectable. The participant table
shows only held-out participants and maps names back to local IDs. Blank predictions
mean an incomplete or invalid response. **Inspect a fold response** shows the full
record. The prompt restricts judgments to reference-supported visible patterns and
forbids inferring eye movements or making unsupported precise measurements. These are
exploratory research outputs, not diagnoses.

Held-out accuracy and prediction coverage summarize the displayed folds. A
participant's score is the average of its two answers, and consistency is the share of
participants given the same group both times. Accuracy uses every held-out participant
as its denominator: invalid outputs count as unanswered failures. The confusion matrix
shows counts and percentages within each actual group, with an unanswered column when
needed. True labels are attached locally for scoring and never enter the UvA proxy
request.

Responses and all input PNGs are saved under `results/api/<request-id>/`.
Matching requires the exact ordered images, reference labels, partitions, fold
settings, dataset, model, prompt, and request settings. The library reuses the
latest completed response even if a newer attempt is incomplete; the dashboard
shows the latest attempt. **Run fold again** saves a fresh response. Incomplete
responses are retained but are not reused as completed results. Unreadable records
are reported and skipped. Storage is checked before requests, and images and
records are written atomically. Records keep source and dataset fingerprints,
local participant mappings, heatmap settings, value range, saturation fraction,
API revision, token limit, timestamps, and the full provider response including
any usage information. Local evaluation fields also retain held-out labels and
the dataset path, separately from the request. Keys are never saved.

The **Compare** tab includes complete LLM outer-fold evaluations alongside CNN, LSTM,
and baselines from the same source, participants, and true labels. It groups the
latest valid response per fold under identical model, prompt, reference, split, and
image settings; incomplete fold sets are omitted. Comparison scores are fold means and
sample SDs, while the LLM tab shows pooled accuracy for the displayed folds. API
evaluations keep their own response records without artificial inner folds or
fitted-model metadata.

From a notebook or report:

```python
from pathlib import Path
from adhd_dlip.services.data import prepare_image_dataset
from adhd_dlip.services.modeling import (
    APIConfig,
    prepare_api_folds,
    run_api_experiment,
)

config = APIConfig(outer_folds=5, random_state=42)
prepare_image_dataset(Path("data/cleaned"), row_order_seed=config.row_order_seed)
fold = next(prepare_api_folds(Path("data/cleaned"), config=config, outer_fold=1))
response = run_api_experiment(fold, config=config)
print(response.text)

# Save or reuse one response per outer fold.
from adhd_dlip.services.modeling import run_api_batch
from adhd_dlip.services.experiments.api import api_response_rows

responses = []
for response in run_api_batch(Path("data/cleaned"), config=config):
    responses.append(response)
print(api_response_rows(responses))

from adhd_dlip.services.experiments.api import evaluate_api_responses
from adhd_dlip.services.experiments.api_evaluation import load_api_runs

metrics, confusion = evaluate_api_responses(responses)
api_runs, errors = load_api_runs(Path("results"))
# compare_runs([api_runs[0], saved_cnn_run]) uses the same comparison as the UI.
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

Use `LSTMConfig` or `ImageCNNConfig` with the same experiment functions:

```python
from adhd_dlip.services.modeling import ImageCNNConfig

image_run = run_nested_experiment(cleaned, config=ImageCNNConfig(), search_space={})
save_nested_cv_run(image_run, Path("results"))
```

TimEE is a pretrained network that classifies trials by comparing them with labeled
examples. It sees random trials of the training participants and scores every trial of a
held-out participant, so the network itself is not trained. Like the baselines, it tries
every combination of a small grid on the inner folds: how far trials are averaged down,
whether missing samples count, and how many example trials each training participant gives:

```python
from adhd_dlip.services.modeling import TimEEConfig, run_timee_experiment

timee_run = run_timee_experiment(cleaned, config=TimEEConfig())
```

It uses the same participant folds and the same prepared trials as the 1D CNN. TimEE scores
the pupil signal and the missing samples separately and averages the two; without the
missingness mask, only the pupil signal counts. `TimEEConfig` holds the options, and a
single value is simply used: `TimEEConfig(subsample_factor=(20,))`. It uses the GPU when
there is one; the saved run names the device.

The default grid averages trials down by 20, 40, or 80 samples (50–12.5 Hz), with and
without the missingness mask, and shows 8, 16, or 32 random trials of each training
participant. The held-out scores average three random draws of these examples.
`reports.candidate_table(timee_run)` lists every combination tried. The network and its
weights come from [TimEE](https://github.com/automl/timee) (Küken and Hoo, 2026).

Nothing has to be installed or downloaded by hand. The first run downloads one fixed
version of the weights (18 MB) to `data/timee/` and verifies its checksum. Runs are saved
in `results/nested-cv/` and reused when the data, settings, and code match.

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

The dashboard and library use the same model defaults. All Keras models use
participant batches of four, up to 50 epochs, and early-stopping patience five.
CNN and LSTM enable the missingness mask and use mean trial pooling.

| Model | Layers | Subsampling factor | Learning rate |
| --- | --- | --- | --- |
| CNN | 4, ELU, base width 16 | 20 | 0.001 |
| LSTM | 2, 32 units | 80 | 0.003 |
| Image CNN | 3, ReLU, widths 8/16/32 | 16 | 0.001 |

Each fold's winner is trained once by default. `run_nested_experiment(..., refits=10)`
trains it ten times with different seeds and averages the predictions, which makes
scores less dependent on one random start.

The default search budget is 30 trials per outer fold. Searches include zero
dropout, participant batches 1/2/4/8, and model-specific sampling and depth
ranges. CNN widths include 8/16/32/64 and LSTM units include 16/32/64/128.
These are starting choices for inner-fold selection, not validated optima.
Model settings and search specifications live in `services.modeling.keras.config`;
shared trial/fold defaults live in `services.modeling.config`.

`search_space` is a JSON-serializable mapping. Listed parameters are tuned on the
inner folds; omitted parameters keep their configuration values:

```python
run = run_nested_experiment(
    cleaned,
    config=CNNConfig(),
    n_trials=30,
    search_space={
        "dropout": {"type": "float", "low": 0.0, "high": 0.5, "step": 0.1},
        "pooling": {"type": "categorical", "choices": ["attention", "mean"]},
        "n_layers": {"type": "int", "low": 2, "high": 6},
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
derived; image trial capacity is fixed in advance. Seeds, epoch budgets, and fold
counts are run controls. Sampling order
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
The SVM grid compares linear/RBF kernels and unweighted/balanced classes with
`gamma="scale"`; Gaussian NB and logistic regression include strong regularization.

## Report notebook

`notebooks/experiments.ipynb` is the final experiment setup. It loads the data, tunes
the three baselines, 1D CNN, image CNN, LSTM, and the inputs of the pretrained network
TimEE, asks two LLMs (Claude Sonnet 4.6 and GPT-5.1) to classify the same participants,
and shows the dashboard's tables and charts. Everything, tuning included, is repeated on three splits of the participants,
and each model's section shows the combined scores, ROC curves, participant scores,
and confusion matrix; click a split to see its folds, parameters, and curves.

The network sections, TimEE included, draw the architecture as a row of blocks with the
values chosen in the outer folds.

Click **Parameters** to see what each tuned parameter changes: the inner-fold result of
every setting tried, compared with the median setting of the same outer fold. Baselines
also show feature importance: the drop in ROC-AUC on held-out participants when a group of
features is shuffled between them. Features are grouped because many are nearly copies of
each other, so shuffling one at a time changes little; `FEATURE_GROUPS` in
`services/modeling/sklearn/importance.py` defines the groups. Both combine all splits.

`RUN_EVERYTHING_AGAIN` in the setup cell decides where the results come from:

- `False` (default) downloads our saved runs (5 MB) from the
  [`report` release](https://github.com/16hlavinka-boop/ADHD_DLiP/releases/tag/report).
  Only the original data is still downloaded and prepared. A run from the release is used
  if the original data, the settings, and the model code are the same; package versions
  may differ. Without a match, or without the release, a run starts on your computer.
- `True` trains everything on your computer, in about 10 hours, and saves it in
  `results/final/rerun/`.

To run it without installing anything, open it in
[Colab](https://colab.research.google.com/github/16hlavinka-boop/ADHD_DLiP/blob/main/notebooks/experiments.ipynb)
or
[Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/16hlavinka-boop/ADHD_DLiP/blob/main/notebooks/experiments.ipynb)
(turn on Internet in Kaggle's settings) and choose **Run all**. The first cell installs
the project; if it asks for a restart, restart the session and choose **Run all** again.

To ask the LLMs yourself, start the
[UvA AI proxy](https://github.com/immischein/UvA-AI-proxy) first: the notebook then sends
the LLM requests, 30 in total (one per model, outer fold, and split; each takes two
chats). They come first, while the sign-in is fresh. If they stop, for example at a quota
limit, the training continues and they are tried again at the end. To leave an LLM out,
remove it from `LLM_EXPERIMENTS` and `ORDER`, and delete its section.

Open the notebook in Jupyter and choose **Run → Run All Cells** to follow the training
live below the experiments cell: finished runs, time left, loss curves, and the trials
so far. The data cell shows the download and preparation the same way.

```bash
caffeinate -i uv run --with jupyterlab jupyter lab notebooks/experiments.ipynb
```

Keep the browser tab open. After a reload the training goes on, but the live view does
not come back. Clear the outputs before committing the notebook.

To save the notebook as one interactive HTML page, run it once with:

```bash
uv run --with nbconvert jupyter nbconvert --execute --to html notebooks/experiments.ipynb --output-dir results/final
```

Your own runs are saved in the `nested-cv/` and `api/` folders. Saved runs that match the
notebook's data, settings, and code are reused; anything else is run again. Reruns give
the same models on the same machine and worker count.

To continue after an interruption, run all cells again. A stopped download continues
where it was. Finished runs are reused. An unfinished network also keeps its finished
trials and refits, in the `unfinished/` folder, and ends with the same result as
without the interruption; only the trial or refit each worker was training is
repeated. Changing the data, settings, code, packages, or `WORKERS` in between starts
the unfinished network over.

### Why these settings

| Setting | Values | Reason |
| --- | --- | --- |
| Splits | 3 | Scores depend on who is held out; repeating splits is recommended [1]. |
| Folds | 5 outer × 3 inner, by participant | Tuning needs its own inner folds; holding out 10–20% for testing is recommended [1]. |
| Refits | 10 per network | A network's score also depends on its random start, so the final predictions average ten trainings. |
| LLMs | all 40 training participants as labeled examples, same fixed prompt | The LLMs see the same labeled participants as the trained models; nothing is tuned. |
| TimEE | pretrained; tunes subsampling (20, 40, 80), the missingness mask, and 8, 16, or 32 random trials of each training participant as labeled examples; averages 3 draws | TimEE learns from the examples in one pass [11]; its inputs are tuned like the 1D CNN's, with every combination tried as for the baselines. |
| Trials | 40 per outer fold | 40 random draws have a 95% chance of reaching the best 7% of settings (1 − 0.93⁴⁰); the search also learns from earlier trials. |
| Epochs, patience | up to 100, 10 | With a limit of 50, 15% of earlier fits were cut off before they stopped improving. |
| Learning rate | 1e-4–1e-2 (LSTM from 3e-4), log | Upper part of the LSTM study's 1e-6–1e-2 [2]; lower rates would not finish in 100 epochs. |
| Batch size | 2, 4, 8 participants | Small batches of 2–32 generalize best [3]; an inner fit trains on about 27 participants. |
| Dropout | 0–0.5 | From none to the common maximum. |
| Subsampling, CNNs | 20, 40, 80 (50–12.5 Hz) | 20 Hz is enough to compare conditions [4]; 100 Hz was left out because it trains about 8 times slower. |
| Subsampling, LSTM | 80, 160 (12.5–6.25 Hz) | Short sequences suit an LSTM and train faster; earlier folds all chose 80, the largest value then, so 160 was added [5]. |
| CNN kernels | four profiles, 3 to 39 wide | Cover the common 8/5/3 [6] and 10/20/40 [7] kernels. |
| CNN size | 2–6 layers, 8–64 base filters | Small to medium networks for 50 participants. |
| LSTM size | 1–2 layers, 16–64 units | Lower part of the 20–200 units of the LSTM study [2], to limit the training time for 50 participants. |
| Trial pooling | attention, mean | Standard options for bags of trials [8]. |
| SVM | C 1e-3–1e3, gamma 1e-4–0.1, linear/RBF | Log grids within published ranges [9, 10]; larger gammas overfit with 172 features. |
| Logistic regression | C 1e-5–100, L1 to L2 mix | Elastic net suits many correlated features; its mix is commonly tuned [10]. |

Patience and epochs stay fixed: they control training and are not model
choices. The image CNN always uses the missingness mask and mean pooling. Some ranges
were widened after looking at earlier runs on the same participants, so describe the
setup as informed by pilot runs.

1. Varoquaux et al. (2017), [Assessing and tuning brain decoders](https://arxiv.org/abs/1606.05201)
2. Greff et al. (2017), [LSTM: A search space odyssey](https://arxiv.org/abs/1503.04069)
3. Masters and Luschi (2018), [Revisiting small batch training](https://arxiv.org/abs/1804.07612)
4. Mathôt and Vilotijević (2022), [Methods in cognitive pupillometry](https://pmc.ncbi.nlm.nih.gov/articles/PMC10556184)
5. Bengio (2012), [Practical recommendations for gradient-based training](https://arxiv.org/abs/1206.5533): extend a range when its best value is at the edge
6. Wang et al. (2017), [Time series classification from scratch](https://arxiv.org/abs/1611.06455)
7. Ismail Fawaz et al. (2020), [InceptionTime](https://arxiv.org/abs/1909.04939)
8. Ilse et al. (2018), [Attention-based deep multiple instance learning](https://arxiv.org/abs/1802.04712)
9. Hsu et al. (2003), [A practical guide to support vector classification](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf)
10. Probst et al. (2019), [Tunability](https://arxiv.org/abs/1802.09596)
11. Küken and Hoo (2026), [TimEE](https://github.com/automl/timee)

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
reports.split_figure([run])  # ROC curve, scores, and confusion, also over splits
reports.score_figure({"Model": run})  # score distributions of several models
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
