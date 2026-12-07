"""Clean pupil trials while keeping their labels aligned."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.interpolate import CubicSpline  # type: ignore[import-untyped]


def remove_fully_missing_trials(
    X: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Drop trials containing only NaNs and their corresponding labels."""
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be 2D and y must contain one label per trial.")
    keep = ~np.isnan(X).all(axis=1)
    return X[keep], y[keep]


def interpolate_short_gaps(X: np.ndarray, max_gap: int = 500) -> np.ndarray:
    """Cubic-spline interpolate internal NaN gaps no longer than max_gap."""
    if not isinstance(max_gap, (int, np.integer)) or max_gap < 0:
        raise ValueError("max_gap must be a non-negative integer.")
    X = np.array(X, dtype=float, copy=True)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of trials.")

    for row in X:
        missing = np.isnan(row)
        edges = np.diff(np.r_[False, missing, False].astype(np.int8))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        for start, end in zip(starts, ends, strict=True):
            if end - start > max_gap or start == 0 or end == len(row):
                continue
            left = np.flatnonzero(~missing[:start])[-2:]
            right = end + np.flatnonzero(~missing[end:])[:2]
            support = np.concatenate((left, right))
            if len(support) >= 4:
                row[start:end] = CubicSpline(support, row[support])(
                    np.arange(start, end)
                )
    return X


def subsample_trials(X: np.ndarray, factor: int = 5) -> np.ndarray:
    """Average each consecutive group of factor samples in every trial."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("X must be a 2D array with at least one sample per trial.")
    if not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError("factor must be a positive integer.")

    n_bins = (X.shape[1] + factor - 1) // factor
    result = np.full((len(X), n_bins), np.nan)
    for index, start in enumerate(range(0, X.shape[1], factor)):
        chunk = X[:, start : start + factor]
        counts = np.sum(~np.isnan(chunk), axis=1)
        np.divide(
            np.nansum(chunk, axis=1),
            counts,
            out=result[:, index],
            where=counts > 0,
        )
    return result


def standardize_trials(X: np.ndarray) -> np.ndarray:
    """Z-score each trial independently, leaving missing samples as NaNs."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array of trials.")
    means = np.nanmean(X, axis=1, keepdims=True)
    standard_deviations = np.nanstd(X, axis=1, keepdims=True)
    standard_deviations[standard_deviations == 0] = 1
    return (X - means) / standard_deviations


def clean_trials(
    X: np.ndarray,
    y: np.ndarray,
    subsample_factor: int = 5,
    max_gap: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove empty trials, fill short gaps, average samples, and standardize."""
    X, y = remove_fully_missing_trials(X, y)
    X = interpolate_short_gaps(X, max_gap=max_gap)
    X = subsample_trials(X, factor=subsample_factor)
    return standardize_trials(X), y


def clean_dataset(
    input_dir: Path = Path("data/prepared"),
    output_dir: Path = Path("data/cleaned"),
    *,
    subsample_factor: int = 5,
    max_gap: int = 500,
) -> Path:
    """Save cleaned signals and matching trial metadata in a new directory.

    Follow signal_row when loading trials, drop fully missing trials, and reset
    signal_row for the cleaned arrays. Average time_ms over the same sample
    blocks, when present. Record cleaning settings in Parquet schema metadata;
    max_gap is measured in input samples. Long and edge gaps can remain NaN.
    """
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory; {output_dir} exists.")
    signals = np.load(input_dir / "X.npy", mmap_mode="r", allow_pickle=False)
    trials = pq.read_table(input_dir / "trials.parquet")
    if signals.ndim != 2 or not signals.shape[1] or not trials.num_rows:
        raise ValueError("Cleaning requires non-empty 2D signals and trial metadata.")
    if not {"signal_row", "subject_id", "adhd_label"} <= set(trials.column_names):
        raise ValueError("Trial metadata requires signal_row, subject_id, adhd_label.")
    rows = trials["signal_row"].to_numpy()
    if (
        rows.dtype.kind not in "iu"
        or rows.min() < 0
        or rows.max() >= len(signals)
        or len(np.unique(rows)) != len(rows)
    ):
        raise ValueError("signal_row must uniquely identify existing signal rows.")

    # Carry metadata indices through cleaning so all trial details stay aligned.
    cleaned, kept = clean_trials(
        signals[rows],
        np.arange(trials.num_rows),
        subsample_factor=subsample_factor,
        max_gap=max_gap,
    )
    if not len(cleaned):
        raise ValueError("No trials remain after removing fully missing signals.")
    trials = trials.take(pa.array(kept))
    trials = trials.set_column(
        trials.schema.get_field_index("signal_row"),
        "signal_row",
        pa.array(np.arange(len(cleaned), dtype=np.int64)),
    )
    if "time_ms" in trials.column_names:
        timestamps = trials["time_ms"].combine_chunks()
        if timestamps.null_count or not np.all(
            pc.list_value_length(timestamps).to_numpy() == signals.shape[1]
        ):
            raise ValueError("time_ms must contain one timestamp per input sample.")
        times = timestamps.flatten().to_numpy().reshape(len(cleaned), signals.shape[1])
        times = subsample_trials(times, factor=subsample_factor)
        trials = trials.set_column(
            trials.schema.get_field_index("time_ms"),
            "time_ms",
            pa.FixedSizeListArray.from_arrays(
                pa.array(times.ravel()), cleaned.shape[1]
            ).cast(pa.list_(pa.float64())),
        )
    settings = {
        "input_dir": str(input_dir.resolve()),
        "input_samples_per_trial": signals.shape[1],
        "output_samples_per_trial": cleaned.shape[1],
        "drop_fully_missing_trials": True,
        "max_gap": max_gap,
        "max_gap_unit": "input_samples",
        "interpolation": "cubic_spline",
        "subsample_factor": subsample_factor,
        "subsampling": "mean",
        "standardization": "per_trial_z_score",
    }
    trials = trials.replace_schema_metadata(
        {
            **(trials.schema.metadata or {}),
            b"adhd_dlip.preprocessing": json.dumps(settings).encode(),
        }
    )
    output_dir.mkdir(parents=True)
    np.save(output_dir / "X.npy", cleaned, allow_pickle=False)
    pq.write_table(trials, output_dir / "trials.parquet", compression="zstd")
    return output_dir
