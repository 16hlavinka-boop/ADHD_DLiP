"""Load aligned pupil trials and prepare sequence-model inputs."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from adhd_dlip.services.preprocessing.missing_values_clean import (
    standardize_trials,
    subsample_trials,
)


def validate_cleaned_data(input_dir: Path) -> None:
    """Require cleaning to preserve sampling and leave model transforms to training."""
    metadata = pq.read_schema(input_dir / "trials.parquet").metadata or {}
    settings = json.loads(metadata.get(b"adhd_dlip.preprocessing", b"{}"))
    if settings and (
        settings["subsampling"] != "none" or settings["standardization"] != "none"
    ):
        raise ValueError(
            "Model inputs require full-resolution cleaned data. "
            "Use the clean command to prepare the dataset."
        )


def prepare_sequence_inputs(
    X: NDArray[np.float32],
    subsample_factor: int,
    *,
    include_missingness_mask: bool = False,
) -> NDArray[np.float32]:
    """Average and z-score trials, optionally flag missing inputs, then zero-fill."""
    if subsample_factor > X.shape[1]:
        raise ValueError("Subsample factor cannot exceed the sequence length.")
    signals = subsample_trials(X[:, :, 0], factor=subsample_factor)
    signals = standardize_trials(signals)
    inputs: NDArray[np.float32] = np.nan_to_num(signals, nan=0.0).astype(np.float32)
    if include_missingness_mask:
        return np.stack((inputs, np.isnan(signals).astype(np.float32)), axis=-1)
    return inputs[..., np.newaxis]


def load_trial_data(
    input_dir: Path,
    *,
    columns: list[str] | None = None,
) -> tuple[NDArray[Any], pa.Table]:
    """Load 2D signals aligned with metadata, preserving precision and NaNs.

    Requested columns must include signal_row, adhd_label, and subject_id.
    Omit columns to retain all metadata, including timestamps. Cleaning and
    model-specific transforms belong to the caller.
    """
    signals = np.load(input_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    trials = pq.read_table(input_dir / "trials.parquet", columns=columns)
    if signals.ndim != 2 or not signals.shape[1] or not trials.num_rows:
        raise ValueError("Trial inputs require non-empty 2D signals and metadata.")
    rows = trials["signal_row"].to_numpy()
    if (
        rows.dtype.kind not in "iu"
        or rows.min() < 0
        or rows.max() >= len(signals)
        or len(np.unique(rows)) != len(rows)
    ):
        raise ValueError("signal_row must uniquely identify existing signal rows.")

    labels = trials["adhd_label"].to_numpy()
    if labels.dtype.kind not in "biuf" or not np.isin(labels, [0, 1]).all():
        raise ValueError("ADHD labels must be 0 (control) or 1 (ADHD), without nulls.")
    subject_ids = trials["subject_id"].to_numpy()
    if (
        subject_ids.dtype.kind not in "iu"
        or int(subject_ids.max()) > np.iinfo(np.int64).max
    ):
        raise ValueError("Subject IDs must be non-null integers within int64 range.")

    y = labels.astype(np.int64)
    groups = subject_ids.astype(np.int64)
    for subject in np.unique(groups):
        if np.unique(y[groups == subject]).size != 1:
            raise ValueError(f"Subject {subject} has conflicting ADHD labels.")

    return signals[rows], trials


def load_sequence_data(
    input_dir: Path = Path("data/cleaned"),
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """Return sequence inputs, ADHD labels, and subject IDs from cleaned data.

    Follow signal_row to align signals with trial metadata. Preserve NaNs
    for candidate-specific averaging, convert signals to float32, and add the
    channel axis: (trials, samples, 1). Require binary labels, integer subject
    IDs that fit int64, and one label per subject. Leave source files unchanged.
    """
    validate_cleaned_data(input_dir)
    signals, trials = load_trial_data(
        input_dir, columns=["signal_row", "adhd_label", "subject_id"]
    )
    y = trials["adhd_label"].to_numpy().astype(np.int64)
    groups = trials["subject_id"].to_numpy().astype(np.int64)
    X = signals.astype(np.float32)
    if np.isinf(X).any() or np.isnan(X).all(axis=1).any():
        raise ValueError("Cleaned trials must contain observations and no infinities.")
    return X[..., np.newaxis], y, groups


def make_subject_bags(
    X: NDArray[np.float32],
    y: NDArray[np.int64],
    groups: NDArray[np.int64],
    subject_ids: NDArray[np.int64],
) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.int64]]:
    """Pad selected participants' trials into bags and return a trial mask."""
    if (
        X.ndim != 3
        or y.ndim != 1
        or groups.ndim != 1
        or subject_ids.ndim != 1
        or not len(X)
        or y.shape != groups.shape
        or len(X) != len(y)
        or not len(subject_ids)
        or len(np.unique(subject_ids)) != len(subject_ids)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Participant bags require aligned non-empty trial data.")

    trial_indices = [np.flatnonzero(groups == subject) for subject in subject_ids]
    if any(not len(indices) for indices in trial_indices):
        raise ValueError("Every requested participant must have at least one trial.")

    max_trials = max(len(indices) for indices in trial_indices)
    bags = np.zeros(
        (len(subject_ids), max_trials, *X.shape[1:]),
        dtype=np.float32,
    )
    trial_mask = np.zeros((len(subject_ids), max_trials), dtype=np.bool_)
    subject_labels = np.empty(len(subject_ids), dtype=np.int64)
    for index, rows in enumerate(trial_indices):
        labels = np.unique(y[rows])
        if len(labels) != 1:
            raise ValueError(
                f"Participant {subject_ids[index]} has conflicting ADHD labels."
            )
        bags[index, : len(rows)] = X[rows]
        trial_mask[index, : len(rows)] = True
        subject_labels[index] = labels[0]

    return bags, trial_mask, subject_labels
