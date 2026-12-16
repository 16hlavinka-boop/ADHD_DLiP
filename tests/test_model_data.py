"""Check sequence loading independently of training and local data availability."""

import importlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adhd_dlip.services.modeling.keras.inputs import (
    load_sequence_data,
    make_subject_bags,
    prepare_sequence_inputs,
)


def test_load_sequence_data_aligns_inputs_without_changing_source_files(tmp_path):
    signals = np.array([[1.0, np.nan, -1.0], [2.0, 3.0, np.nan], [4.0, 5.0, 6.0]])
    trials = pa.table(
        {"signal_row": [2, 0, 1], "adhd_label": [1, 0, 1], "subject_id": [30, 10, 30]}
    )
    np.save(tmp_path / "X.npy", signals)
    pq.write_table(trials, tmp_path / "trials.parquet")

    X, y, groups = load_sequence_data(tmp_path)

    np.testing.assert_array_equal(
        X[:, :, 0], [[4, 5, 6], [1, np.nan, -1], [2, 3, np.nan]]
    )
    assert X.shape == (3, 3, 1)
    assert X.dtype == np.float32
    np.testing.assert_array_equal(y, [1, 0, 1])
    np.testing.assert_array_equal(groups, [30, 10, 30])
    np.testing.assert_array_equal(np.load(tmp_path / "X.npy"), signals)


def test_model_input_averages_before_normalizing_and_zero_filling():
    X = np.array(
        [[1, np.nan, 3, 7, np.nan, np.nan], [4, 4, 4, 4, 4, np.nan]],
        dtype=np.float32,
    )[..., None]
    original = X.copy()

    actual = prepare_sequence_inputs(X, subsample_factor=2)

    np.testing.assert_allclose(actual[:, :, 0], [[-1, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(X, original)
    assert actual.shape == (2, 3, 1)
    assert actual.dtype == np.float32

    masked = prepare_sequence_inputs(
        X, subsample_factor=2, include_missingness_mask=True
    )
    assert masked.shape == (2, 3, 2)
    np.testing.assert_array_equal(masked[:, :, 0], actual[:, :, 0])
    np.testing.assert_array_equal(masked[:, :, 1], [[0, 0, 1], [0, 0, 0]])


def test_make_subject_bags_pads_trials_and_preserves_participant_order():
    X = np.array([[[20], [21]], [[10], [11]], [[22], [23]]], dtype=np.float32)
    y = np.array([1, 0, 1], dtype=np.int64)
    groups = np.array([20, 10, 20], dtype=np.int64)

    bags, trial_mask, labels = make_subject_bags(
        X, y, groups, np.array([10, 20], dtype=np.int64)
    )

    assert bags.shape == (2, 2, 2, 1)
    np.testing.assert_array_equal(trial_mask, [[True, False], [True, True]])
    np.testing.assert_array_equal(labels, [0, 1])
    np.testing.assert_array_equal(bags[0, 0, :, 0], [10, 11])
    np.testing.assert_array_equal(bags[0, 1], np.zeros((2, 1)))


def test_cnn_builder_can_be_imported_without_a_local_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    cnn = importlib.import_module("adhd_dlip.services.modeling.keras.models.cnn")
    importlib.reload(cnn)

    assert callable(cnn.build_cnn)


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("signal_row", [-1, 0], "signal_row"),
        ("adhd_label", [0.9, 1.9], "ADHD labels"),
        ("subject_id", [10.1, 10.9], "Subject IDs"),
        ("subject_id", [10, 10], "conflicting ADHD labels"),
    ],
)
def test_load_sequence_data_rejects_invalid_metadata(tmp_path, column, values, message):
    np.save(tmp_path / "X.npy", np.ones((2, 8)))
    metadata = {"signal_row": [0, 1], "adhd_label": [0, 1], "subject_id": [10, 20]}
    metadata[column] = values
    pq.write_table(pa.table(metadata), tmp_path / "trials.parquet")

    with pytest.raises(ValueError, match=message):
        load_sequence_data(tmp_path)
