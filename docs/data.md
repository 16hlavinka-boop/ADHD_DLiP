# Dataset preparation

## Prepare

```bash
uv run adhd-dlip data
```

Downloads the [ADHD pupil dataset (v3)](https://doi.org/10.6084/m9.figshare.7218725.v3),
converts it, and reuses existing files. The source download is about 1.26 GB
and licensed CC BY 4.0.

## Output

| File | Contents |
| --- | --- |
| `data/prepared/X.npy` | Pupil traces for controls and ADHD participants off medication. |
| `data/prepared/trials.parquet` | Matching trial details; `signal_row` maps each trial to a row in `X.npy`. |

The original MATLAB file stays in `data/raw/`; intermediate Parquet files stay
in `data/processed/`.

## Prepare baseline features

After preparing the pupil signals, extract and save the hand-engineered features:

```bash
uv run adhd-dlip features
```

This reads `data/prepared/` and writes `data/feature_engineered/features.parquet`.
The Baseline experiment tab reads this saved feature table; it does not extract
features from the CNN signal dataset when fitting classifiers. Use
`uv run adhd-dlip features --help` to select another input or output directory.

| File | Contents |
| --- | --- |
| `data/feature_engineered/features.parquet` | Per-trial hand-engineered features for baseline classifiers, stored separately from CNN signals. |

Feature calculations retain sample positions: gaps do not join neighbours or
shift chunks and trend coordinates. FFT and autoregressive features use the
span between the first and last observed samples, whose duration can vary by
trial; these features are missing if internal gaps remain after cleaning.
Participant averages omit missing trial features, and remaining missing feature
values are imputed using training participants only.

## Load in Python

```python
import numpy as np
import pyarrow.parquet as pq

X = np.load("data/prepared/X.npy", mmap_mode="r")
trials = pq.read_table(
    "data/prepared/trials.parquet",
    columns=["signal_row", "subject_id", "adhd_label", "on_medication"],
)
rows = trials["signal_row"].to_numpy()
y = trials["adhd_label"].to_numpy()
trace = X[rows[0]]
```

- Labels: `0` = control, `1` = ADHD off medication.
- `X`/`y` contain controls (`y=0`) and ADHD trials off medication (`y=1`).
- Split training and test data by `subject_id` to keep each child's trials together.
- Source processing and NaNs are preserved; model preprocessing is still needed.

## Inspect

```bash
uv run adhd-dlip inspect
```

Prints a summary and shows both static Plotly plots on one browser page, styled with
[plotstyles](https://github.com/thatmariia/plot-styles). Use `--no-show` for text
only, or `--output-dir data/inspection` to save PNG files.
Add `--show` to open saved plots too. Inspects `data/cleaned/` when present,
otherwise `data/prepared/`, and prints the chosen path. Use `--input-dir` to
select a dataset explicitly. The short-gap threshold follows saved cleaning
settings; `--max-gap` overrides it in current samples.
Plot rendering requires Chrome or Chromium.

## Clean

```bash
uv run adhd-dlip clean
```

This removes fully missing trials and interpolates internal gaps up to 500 input
samples. Saves full-resolution `X.npy` and aligned `trials.parquet` in
`data/cleaned/`, preserving timestamps and the source signal scale; long and edge
gaps may remain NaN. Model input preparation averages samples, standardizes each
trial, and zero-fills remaining gaps during tuning/training. Cleaning settings
are stored under `adhd_dlip.preprocessing` in the Parquet schema metadata.
Use `uv run adhd-dlip clean --help` for paths and preprocessing options.

For either model, an optional second channel flags missing inputs after averaging
and before zero-filling: `1` when an entire averaging window is missing, `0` when it contains
observations. Gaps interpolated during cleaning are not marked. The channel is
enabled by default; use `--no-missingness-mask` to disable it.

See the [CLI reference](cli.md) for source and path options, or the
[Python API reference](api.md) for individual preparation functions.

## Train CNN

Train and evaluate the CNN on `data/cleaned/`:

```bash
uv run adhd-dlip train
```

Use `uv run adhd-dlip train --help` for input and training options.
For loading inputs in Python, see the [API reference](api.md#model-inputs).
