"""Load cleaned pupil signals and prepare aligned CNN inputs."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numpy.typing import NDArray


def load_cnn_data(
    input_dir: Path = Path("data/cleaned"),
) -> tuple[NDArray[np.float32], NDArray[np.int64], NDArray[np.int64]]:
    """Return CNN inputs, ADHD labels, and subject IDs from a cleaned dataset.

    Follow signal_row to align signals with trial metadata. For this baseline,
    replace remaining NaNs with zero, convert signals to float32, and add the
    channel axis: (trials, samples, 1). Leave the source files unchanged.
    """
    signals = np.load(input_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    trials = pq.read_table(
        input_dir / "trials.parquet",
        columns=["signal_row", "adhd_label", "subject_id"],
    )
    if signals.ndim != 2 or not signals.shape[1] or not trials.num_rows:
        raise ValueError("CNN inputs require non-empty 2D signals and trial metadata.")
    rows = trials["signal_row"].to_numpy()
    if (
        rows.dtype.kind not in "iu"
        or rows.min() < 0
        or rows.max() >= len(signals)
        or len(np.unique(rows)) != len(rows)
    ):
        raise ValueError("signal_row must uniquely identify existing signal rows.")

    X = np.nan_to_num(signals[rows], nan=0.0).astype(np.float32)
    y = trials["adhd_label"].to_numpy().astype(np.int64)
    groups = trials["subject_id"].to_numpy().astype(np.int64)
    return X[..., np.newaxis], y, groups
