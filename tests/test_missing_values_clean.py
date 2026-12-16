"""Tests for missing-value cleaning and trial transforms."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adhd_dlip.services.data.preprocessing.cleaning import (
    clean_dataset,
    clean_trials,
    interpolate_short_gaps,
    remove_fully_missing_trials,
)
from adhd_dlip.services.data.preprocessing.transforms import (
    standardize_trials,
    subsample_trials,
)
from adhd_dlip.services.modeling.keras.inputs import load_sequence_data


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

    cleaned_X, cleaned_y = clean_trials(X, y, max_gap=2)

    assert cleaned_X.shape == (2, 8)
    np.testing.assert_array_equal(cleaned_y, [1, 0])
    np.testing.assert_allclose(
        cleaned_X, [[0, 1, 8, 27, 64, 125, 216, 343], [1, 2, 3, 4, 5, 6, 7, 8]]
    )


def test_clean_dataset_preserves_full_resolution_timestamps_and_records(tmp_path):
    source = tmp_path / "prepared"
    source.mkdir()
    signals = np.array([[1, 2, np.nan, 4], [np.nan] * 4, [5, 6, 7, 8]])
    np.save(source / "X.npy", signals)
    trials = pa.table(
        {
            "signal_row": [2, 1, 0],
            "subject_id": [30, 20, 10],
            "adhd_label": [1, 1, 0],
            "time_ms": [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]],
        }
    )
    pq.write_table(trials, source / "trials.parquet")
    output = clean_dataset(source, tmp_path / "cleaned", max_gap=0)
    cleaned = pq.read_table(output / "trials.parquet")

    np.testing.assert_array_equal(np.load(output / "X.npy"), signals[[2, 0]])
    assert cleaned["time_ms"].to_pylist() == [[10, 11, 12, 13], [30, 31, 32, 33]]
    assert cleaned["signal_row"].to_pylist() == [0, 1]
    assert cleaned["subject_id"].to_pylist() == [30, 10]
    settings = json.loads(cleaned.schema.metadata[b"adhd_dlip.preprocessing"])
    assert (
        settings["input_samples_per_trial"] == settings["output_samples_per_trial"] == 4
    )
    assert settings["subsampling"] == settings["standardization"] == "none"
    load_sequence_data(output)

    settings["subsampling"] = "mean"
    pq.write_table(
        cleaned.replace_schema_metadata(
            {b"adhd_dlip.preprocessing": json.dumps(settings).encode()}
        ),
        output / "trials.parquet",
    )
    with pytest.raises(ValueError, match="full-resolution cleaned data"):
        load_sequence_data(output)
