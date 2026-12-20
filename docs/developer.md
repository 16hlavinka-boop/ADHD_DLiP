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
| `services.data` | Generic loading, inspection, source identity, shared numeric heatmaps, and prepared PNGs. |
| `adhd_dlip.features` | Per-trial feature formulas. |
| `services.features` | Feature-dataset preparation and storage. |
| `services.modeling` | Public configuration, fitting, tuning, and validation entry points. |
| `services.modeling.keras` | 1D/2D CNN and LSTM inputs, shared fitting, Optuna search, and refitting. |
| `services.modeling.api` | Reference/assessment fold images and isolated UvA proxy requests; provider code lives in `models/`. |
| `services.modeling.timee` | Weights download, tuning, and evaluation of the pretrained TimEE, which is not trained here and gets the networks' trial inputs. |
| `services.modeling.sklearn` | Engineered feature inputs, classical fitting, and grid search. |
| `services.experiments` | Record validation, persistence, saved-run reuse checks, comparisons, and report tables and charts. `derived` joins repeated splits; `published` matches the results of a release. |
| `adapters.dashboard` | Data controls, experiment controls, and result views. |
| `adapters.notebook` | What the report notebook shows: `run` loads the data and runs the models, `live` shows the progress, and `report` draws the finished results from the pieces in `html`. |
| `adapters.progress` | Progress bookkeeping shared by both live views. |

Each modeling backend has a `models/` subpackage for model construction.
The remaining module conventions are `config`, `inputs`, `fit`, `tune`, and
`validate`. These contain backend-specific work; they do not copy shared workflow
logic. Only create modules a backend needs; API requests have no fit or tune
stages. Keras models share fitting and nested validation. Sequence models use
participant bags; the image CNN uses a numeric heatmap, a missingness channel,
and a separate valid-trial mask. Its fixed trial capacity is set before CV;
oversized participants fail validation rather than changing the model shape.
Participant grouping/label validation is shared, with a single allocation of
the final image tensor. Structural padding is masked through convolution,
pooling, and final averaging. Convolution/pooling kernels have height one;
masked averaging over trials makes predictions invariant to row permutation.
`services.data.heatmaps` owns the numeric representation and seeded trial-row
ordering also used by the API PNG renderer. Input formatting is
backend-specific; fold/search logic
is shared.
Sklearn models share preprocessing and calibration pipelines.

`modeling.config` owns common run defaults. `modeling.split` constructs participant
partitions, including the complete nested-fold plan used by both backends.
Metrics, result validation, persistence, and comparisons remain shared in
`services.experiments`. Backend validation keeps its own parameter-selection and
refitting rules. Tuning accepts a validation scorer and never evaluates test data.
An optional `on_progress` callback reports fold, trial, and epoch updates as
`modeling.progress.TrainingProgress`. Adapters render these transient
notifications; they are not part of selected parameters or saved results.

Keras validation shares `_run_outer_fold` between serial execution and a spawned
process pool (`keras.parallel`). The default is four workers; `workers=1` runs in
the caller. Workers receive dataset paths, partitions, configuration and an
importable model builder, then load their own inputs. Each owns a sequential
Optuna study and Keras state; local custom builders can use `workers=1`.
TensorFlow intra-op threads are limited by CPUs divided by active worker count,
with one inter-op thread per worker. Their operations are deterministic, so a rerun
with the same worker count gives the same models. Progress travels through a queue; only the
parent calls the adapter callback, counts completed folds, and sorts results by
fold number. Failure cancels pending work and kills the pool's workers before
joining them, including when submission fails or a fit is blocked. The
Streamlit entry point is guarded so spawning
workers never renders the app again. Worker/thread counts are execution metadata,
not tunable model parameters.

Model and search settings live in each backend's `config.py`. Shared entry points
are exported from `services.modeling`; backend model construction and fitting can
also be imported directly for reports. Data and feature preparation do not import
neural models or Streamlit.

Nested CV is the evaluation protocol for locally fitted models. Records in
`results/nested-cv/` keep
each outer fold's selected parameters, study, predictions, and scores. CNN and
LSTM records also fingerprint the model, input, fitting, search, and validation
code. `services.experiments.compatibility` reuses a saved run only when the
dataset, model, fixed values, search spaces, seeds, fold counts, trial budget,
implementation, and runtime all match; the dashboard uses the same check and
offers explicit reruns. Storage and downloads share validated JSON serialization. Source identity connects
derived datasets, while each record also fingerprints its actual input artifact.

See the [Python API](api.md), [documentation setup](documentation.md), and
[contribution policy](https://github.com/16hlavinka-boop/ADHD_DLiP/blob/HEAD/CONTRIBUTING.md).

API experiments use the [UvA AI proxy](https://github.com/immischein/UvA-AI-proxy)
and reuse generic data loading, provenance, and outer participant splits. The API
backend loads participant PNGs from `services.data.images` and sends the labeled
heatmaps of all training participants together with one entire unlabeled held-out
fold. Two separate chats do this, the second with the held-out trials in another
order. Anonymous image names
are mapped to local participant IDs only in the saved manifest. The
prompt is not selected on held-out data. `experiments.api` validates complete
assessment prediction sets and owns response storage and matching. Held-out labels
are stored separately from request metadata and are never transmitted.
`experiments.api_evaluation` derives comparable runs from complete saved fold sets;
`experiments.evaluation` shares metrics and cohort/fold identities with fitted
models. API evaluations have no artificial fitting or inner-search fields.
A response without a valid score for every participant is incomplete and never compared.
The dashboard previews each exact PNG sent
by the library. The proxy owns authentication; the library needs only its root
URL. Matching includes the ordered images, reference labels, partitions, split
settings, model, prompt, data identity, proxy URL, and client protocol version. The only extra dependency is
Matplotlib (`api` extra), used for static PNG rendering without a browser.
Image preparation saves reusable PNGs and a dataset/settings/hash manifest under
the input dataset's `images/seed-<seed>/` folder. Model execution never renders
images.
The manifest fingerprints the shared heatmap and binning implementation, so code
changes invalidate cached PNGs as well as CNN runs. API settings and saved image
metadata record the row seed separately from the fold/reference seed.
`run_api_row_order_check` holds all other request settings fixed and checks one
fold at three predeclared row seeds. `row_order_stability` reports assignments
without selecting a seed or combining them into a CV run.
The UvA client attaches PNGs to `/v1/chat/completions` messages as `image_url` blocks
with `data:` URLs, each directly after a text block with its name and role. It never
uses the proxy's `/upload`, which only gives the model a text description of an image.
`fold_chats` splits each chat into messages of at most 10 images. The first message
sets `new_thread`, and the next ones repeat its `thread_id`. The proxy's `images_sent`
must match the attached images.
Every attempt starts a fresh conversation, keeping folds and retries isolated.
The client retries temporary HTTP failures at most three times with exponential
backoff and jitter. Status callbacks report messages, attempts and countdowns
without coupling services to Streamlit. Upstream authentication/quota errors
wrapped in proxy HTTP 502 responses are not retried. No temperature or output
limit is sent because this proxy ignores those settings. Returned model IDs must
match the full requested ID. Raw Chat Completions responses and the proxy thread
ID are saved; only stopped, valid prediction sets qualify for reuse.
Prepared images and response records share atomic file writes.

## Publish new results

Changing the model code, the settings, or the prompt makes the published results of the
report notebook outdated: they are then not used anymore and everything runs again. To
publish new ones, run the notebook with `RUN_EVERYTHING_AGAIN = True` and pack the runs:

```python
from pathlib import Path

from adhd_dlip.services.experiments.published import pack_results

checksum = pack_results(
    Path("results/final/rerun"), Path("data/prepared"), Path("results/results.zip")
)
print(checksum)
```

Attach `results.zip` to the GitHub release `report` and put the printed checksum in the
notebook's download cell. The file contains no images, folder names, or chat numbers of
the LLM proxy.
