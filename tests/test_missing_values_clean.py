"""Tests for missing-value cleaning and trial transforms."""

import numpy as np

from adhd_dlip.services.preprocessing.missing_values_clean import (
    clean_trials,
    interpolate_short_gaps,
    remove_fully_missing_trials,
    standardize_trials,
    subsample_trials,
)


def test_remove_fully_missing_trials_keeps_labels_aligned():
    X = np.array([[1.0, np.nan], [np.nan, np.nan], [2.0, 3.0]])
    y = np.array([0, 1, 1])

    cleaned_X, cleaned_y = remove_fully_missing_trials(X, y)

    np.testing.assert_array_equal(cleaned_X, [[1.0, np.nan], [2.0, 3.0]])
    np.testing.assert_array_equal(cleaned_y, [0, 1])


def test_interpolate_short_internal_gaps_only():
    X = np.array([[0.0, 1.0, np.nan, np.nan, 64.0, 125.0, np.nan]])

    result = interpolate_short_gaps(X, max_gap=2)

    np.testing.assert_allclose(result[0, 2:4], [8.0, 27.0])
    assert np.isnan(result[0, -1])


def test_subsample_averages_groups_using_configurable_factor():
    X = np.arange(20, dtype=float).reshape(1, -1)

    np.testing.assert_allclose(subsample_trials(X, factor=5), [[2, 7, 12, 17]])
    np.testing.assert_allclose(subsample_trials(X, factor=10), [[4.5, 14.5]])


def test_standardize_trials_independently_and_preserve_missing_values():
    X = np.array([[1.0, 2.0, 3.0, np.nan], [5.0, 5.0, np.nan, 5.0]])

    result = standardize_trials(X)

    np.testing.assert_allclose(np.nanmean(result, axis=1), [0, 0])
    np.testing.assert_allclose(np.nanstd(result, axis=1), [1, 0])
    assert np.isnan(result[0, -1])


def test_clean_trials_runs_steps_and_preserves_labels():
    X = np.array(
        [
            [0.0, 1.0, np.nan, np.nan, 64.0, 125.0, 216.0, 343.0],
            [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        ]
    )
    y = np.array([1, 0, 0])

    cleaned_X, cleaned_y = clean_trials(X, y, subsample_factor=2, max_gap=2)

    assert cleaned_X.shape == (2, 4)
    np.testing.assert_array_equal(cleaned_y, [1, 0])
    np.testing.assert_allclose(np.mean(cleaned_X, axis=1), [0, 0], atol=1e-12)
    np.testing.assert_allclose(np.std(cleaned_X, axis=1), [1, 1])
