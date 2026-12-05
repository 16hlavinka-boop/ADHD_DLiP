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
| `data/prepared/X.npy` | Pupil traces: 10,720 trials × 8,000 samples. |
| `data/prepared/trials.parquet` | Trial details, labels, subject IDs and `signal_row`, which maps each trial to a row in `X.npy`. |
| `data/prepared/X2.npy` | Pupil traces for controls and ADHD participants off medication. |
| `data/prepared/trials2.parquet` | Matching trial details; `signal_row` maps each trial to a row in `X2.npy`. |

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

X2 = np.load("data/prepared/X2.npy", mmap_mode="r")
trials2 = pq.read_table(
    "data/prepared/trials2.parquet",
    columns=["signal_row", "subject_id", "adhd_label", "on_medication"],
)
rows2 = trials2["signal_row"].to_numpy()
y2 = trials2["adhd_label"].to_numpy()
trace2 = X2[rows2[0]]
```

- Labels: `0` = control, `1` = ADHD (both medication states).
- `X2`/`y2` contain controls (`y2=0`) and ADHD trials off medication (`y2=1`).
- Split training and test data by `subject_id` to keep each child's trials together.
- Source processing and NaNs are preserved; model preprocessing is still needed.

See the [CLI reference](cli.md) for source and path options, or the
[Python API reference](api.md) for individual preparation functions.
