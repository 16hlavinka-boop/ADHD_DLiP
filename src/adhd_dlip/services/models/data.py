"""Load cleaned pupil signals and prepare aligned sequence-model inputs."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray


def load_sequence_data(
    input_dir: Path = Path("data/cleaned"),
    *,
    include_missingness_mask: bool = False,
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """Return sequence inputs, ADHD labels, and subject IDs from cleaned data.

    Follow signal_row to align signals with trial metadata. Replace remaining
    NaNs with zero and optionally append a 1=missing, 0=observed channel before
    adding the channel axis. Require binary labels, integer subject IDs that fit
    int64, and one label per subject. Leave source files unchanged.
    """
    signals = np.load(input_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    trials = pq.read_table(
        input_dir / "trials.parquet",
        columns=["signal_row", "adhd_label", "subject_id"],
    )
    if signals.ndim != 2 or not signals.shape[1] or not trials.num_rows:
        raise ValueError("Sequence inputs require non-empty 2D signals and metadata.")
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

    selected_signals = signals[rows]
    missingness_mask = np.isnan(selected_signals)
    X = np.nan_to_num(selected_signals, nan=0.0).astype(np.float32)
    if include_missingness_mask:
        X = np.stack((X, missingness_mask.astype(np.float32)), axis=-1)
    else:
        X = X[..., np.newaxis]
    return X, y, groups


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
