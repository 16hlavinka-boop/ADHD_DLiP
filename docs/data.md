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

## Clean and subsample

```python
from adhd_dlip.services.preprocessing.missing_values_clean import clean_trials

X_clean, y_clean = clean_trials(X, y, subsample_factor=5)
# Use subsample_factor=10 for fewer samples per trial.
```

This removes fully missing trials, interpolates internal gaps up to 500 samples,
averages samples in groups of the selected size, and standardizes each trial.

See the [CLI reference](cli.md) for source and path options, or the
[Python API reference](api.md) for individual preparation functions.
