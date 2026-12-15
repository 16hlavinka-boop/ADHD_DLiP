"""Array transforms shared by feature extraction and model input preparation."""

import numpy as np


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
