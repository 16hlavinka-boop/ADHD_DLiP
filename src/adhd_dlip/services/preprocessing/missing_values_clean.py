"""Clean pupil trials while keeping their labels aligned."""

import numpy as np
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
