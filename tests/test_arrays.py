"""Tests for preparing aligned signal and trial arrays."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adhd_dlip.services.parsing.arrays import export_arrays


def test_export_arrays_writes_off_medication_adhd_subset(tmp_path):
    """The secondary output pairs controls with off-medication ADHD trials."""
    input_path = tmp_path / "input.parquet"
    output_dir = tmp_path / "prepared"
    signals = [[0.0, 0.1], [1.0, 1.1], [2.0, 2.1], [3.0, 3.1]]
    pq.write_table(
        pa.table(
            {
                "pupil_z": pa.array(signals, type=pa.list_(pa.float64())),
                "subject_id": [10, 11, 12, 13],
                "adhd_label": pa.array([1, 1, 0, 1], type=pa.int8()),
                "on_medication": pa.array([False, True, None, False], type=pa.bool_()),
            }
        ),
        input_path,
    )

    export_arrays(input_path, output_dir)

    np.testing.assert_array_equal(np.load(output_dir / "X.npy"), signals)
    np.testing.assert_array_equal(
        np.load(output_dir / "X2.npy"), [signals[0], signals[2], signals[3]]
    )
    trials = pq.read_table(output_dir / "trials.parquet")
    trials2 = pq.read_table(output_dir / "trials2.parquet")
    assert trials["signal_row"].to_pylist() == [0, 1, 2, 3]
    assert trials2["signal_row"].to_pylist() == [0, 1, 2]
    assert trials2["subject_id"].to_pylist() == [10, 12, 13]
    assert trials2["adhd_label"].to_pylist() == [1, 0, 1]
    assert trials2["on_medication"].to_pylist() == [False, None, False]


def test_export_arrays_requires_medication_state(tmp_path):
    """The off-medication subset cannot be created without medication labels."""
    input_path = tmp_path / "input.parquet"
    pq.write_table(
        pa.table(
            {
                "pupil_z": [[0.0, 0.1]],
                "subject_id": [10],
                "adhd_label": [1],
            }
        ),
        input_path,
    )

    with pytest.raises(ValueError, match="on_medication"):
        export_arrays(input_path, tmp_path / "prepared")


def test_export_arrays_supports_empty_secondary_subset(tmp_path):
    """A cohort without controls or off-medication ADHD can have empty X2."""
    input_path = tmp_path / "input.parquet"
    output_dir = tmp_path / "prepared"
    pq.write_table(
        pa.table(
            {
                "pupil_z": [[0.0, 0.1]],
                "subject_id": [10],
                "adhd_label": [1],
                "on_medication": [True],
            }
        ),
        input_path,
    )

    export_arrays(input_path, output_dir)

    assert np.load(output_dir / "X2.npy").shape == (0, 2)
    assert pq.read_table(output_dir / "trials2.parquet").num_rows == 0
