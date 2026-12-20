# Dataset preparation

Use the dashboard's Data tab or these library functions:

```python
from pathlib import Path

from adhd_dlip.services.data import (
    clean_dataset,
    inspect_dataset,
    prepare_dataset,
    prepare_image_dataset,
)
from adhd_dlip.services.features import load_feature_dataset, prepare_feature_dataset

prepared = prepare_dataset(data_dir=Path("data"))
report = inspect_dataset(prepared)
cleaned = clean_dataset(prepared, Path("data/cleaned"), max_gap=500)
feature_path = prepare_feature_dataset(prepared, Path("data/feature_engineered"))
features = load_feature_dataset(feature_path.parent)
images = prepare_image_dataset(cleaned)
```

Preparation downloads the
[ADHD pupil dataset (v3)](https://doi.org/10.6084/m9.figshare.7218725.v3), converts
it, and reuses existing files. The source download is about 1.26 GB and licensed
CC BY 4.0. Original MATLAB files stay in `data/raw/`; intermediate Parquet files
stay in `data/processed/`.

| File | Contents |
| --- | --- |
| `data/prepared/X.npy` | Pupil traces for controls and ADHD participants off medication. |
| `data/prepared/trials.parquet` | Matching trial details; `signal_row` maps each trial to a row in `X.npy`. |
| `data/cleaned/` | Cleaned signals and aligned trial metadata. |
| `data/feature_engineered/features.parquet` | Per-trial features for baseline classifiers. |
| `data/cleaned/images/seed-42/` | Participant heatmap PNGs and a provenance manifest for LLM experiments. |

## Cleaning and model inputs

Cleaning removes fully missing trials and interpolates internal gaps up to
`max_gap` input samples. It preserves timestamps, sample count, and source scale;
long and edge gaps may remain missing. Cleaning settings are stored under
`adhd_dlip.preprocessing` in the Parquet schema metadata.

During sequence-model fitting, inputs are averaged, standardized per trial, and
zero-filled. The optional missingness channel is `1` for averaging windows with
no observations and `0` otherwise. Interpolated gaps are not marked.

## Features

Feature extraction removes trials with more than 80% missing observations,
interpolates short internal gaps, and averages groups of 16 samples. Timestamps
are averaged in the same groups. Feature calculations retain sample positions:
gaps do not join neighbours or shift chunks and trend coordinates.

FFT and autoregressive features use the span between the first and last observed
samples, whose duration can vary by trial. These features are missing if internal
gaps remain. Participant averages omit missing trial features; remaining missing
feature values are imputed using training participants only.

## Participant images

`prepare_pupil_heatmap(signals, factor=8)` is the shared numeric representation
for the image CNN and API renderer. It bins within each trial, preserves missing
positions, clips to −4 to +4, and reports missing bins and saturation before
clipping. The CNN adds its value/missingness channels; the API renderer adds
viridis colors and repeated rows for display. Neither path averages trials.
Both use `trial_row_order` from `services.data.heatmaps`: a fixed seeded shuffle
per participant, determined only by participant ID and seed (default 42).
It reorders trial rows, preserving samples and missing positions within each row.
The CNN pools trial features symmetrically; the API prompt describes rows as
independent and unordered.

Use **Prepare LLM images** in the Data tab, or `prepare_image_dataset(dataset)`.
It saves one PNG per participant and `images/seed-42/manifest.json` under that
dataset. Set `row_order_seed` on preparation/loading to use another order;
each seed has its own directory.
Images preserve separate trials, with eight-sample bins, four-pixel trial rows,
and a fixed −4 to +4 viridis scale without annotations. Missing bins are gray.
The manifest records dataset/source fingerprints, participant IDs, trial counts,
image settings (including row-order policy and seed), PNG hashes, and a fingerprint
of the shared heatmap/binning code.
Labels are not embedded in the images or manifest.

Matching images are reused. Changes to the shared numeric implementation invalidate
the image cache. Preparation regenerates stale or damaged artifacts;
LLM experiments only load prepared images and reject mismatches. Signal files are
unchanged. `load_image_dataset(dataset)` returns the same images used by previews
and UvA proxy requests.

## Load aligned trials

```python
from adhd_dlip.services.data import load_trial_data

signals, trials = load_trial_data(prepared)
labels = trials["adhd_label"].to_numpy()
participants = trials["subject_id"].to_numpy()
```

The loader follows `signal_row` and preserves missing samples. Labels are `0`
for controls and `1` for ADHD off medication. Split by participant to keep each
child's trials together. `inspect_dataset` returns summaries and per-trial and
participant tables; `plot_inspections` compares datasets, such as before and after
cleaning, in one figure.
