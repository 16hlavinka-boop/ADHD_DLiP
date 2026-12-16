"""Load pupil signals aligned with their trial metadata."""

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray


def load_trial_data(
    input_dir: Path,
    *,
    columns: list[str] | None = None,
    subject_id: int | None = None,
) -> tuple[NDArray[Any], pa.Table]:
    """Load 2D signals aligned with metadata, preserving precision and NaNs.

    Requested columns must include signal_row, adhd_label, and subject_id.
    Omit columns to retain all metadata, including timestamps. Cleaning and
    model-specific transforms belong to the caller. Optional participant filtering
    happens before signal rows are copied; an absent participant returns no rows.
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

    if subject_id is not None:
        selected = groups == subject_id
        rows = rows[selected]
        trials = trials.filter(pa.array(selected))
    return signals[rows], trials
