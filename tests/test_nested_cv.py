import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adhd_dlip.services.experiments import (
    NestedCVFoldResult,
    NestedCVRunResult,
    evaluate_predictions,
    load_nested_cv_runs,
    load_runs,
    save_nested_cv_run,
)
from adhd_dlip.services.models.config import CNNConfig
from adhd_dlip.services.models.nested_cv import (
    run_nested_sequence_cv,
    split_subjects_cv,
)


def test_subject_folds_keep_participants_together_and_stratified():
    groups = np.repeat(np.arange(12), 2)
    y = np.repeat(np.repeat([0, 1], 6), 2)

    folds = split_subjects_cv(y, groups, n_splits=3, random_state=7)

    held_out = []
    for train_subjects, test_subjects in folds:
        assert not set(train_subjects) & set(test_subjects)
        assert np.count_nonzero(test_subjects < 6) == 2
        assert np.count_nonzero(test_subjects >= 6) == 2
        held_out.extend(test_subjects.tolist())
    assert sorted(held_out) == list(range(12))


def test_nested_cv_records_round_trip_without_affecting_single_split_runs(tmp_path):
    y_true = [0, 1]
    y_prob = [0.2, 0.8]
    metrics, confusion = evaluate_predictions(
        np.asarray(y_true), np.asarray(y_prob, dtype=np.float64)
    )
    folds = [
        NestedCVFoldResult(
            outer_fold=1,
            train_subjects=[3, 4],
            test_subjects=[1, 2],
            inner_best_epochs=[2, 3],
            selected_epochs=3,
            metrics=metrics,
            confusion=confusion,
            y_true=y_true,
            y_prob=y_prob,
            parameters={"epochs": 3},
            study={},
        ),
        NestedCVFoldResult(
            outer_fold=2,
            train_subjects=[1, 2],
            test_subjects=[3, 4],
            inner_best_epochs=[3, 4],
            selected_epochs=4,
            metrics=metrics,
            confusion=confusion,
            y_true=y_true,
            y_prob=y_prob,
            parameters={"epochs": 4},
            study={},
        ),
    ]
    result = NestedCVRunResult(
        model="1D CNN",
        dataset_id="dataset",
        dataset_path=str(tmp_path),
        parameters={"outer_folds": 2, "inner_folds": 2, "epochs": 5},
        folds=folds,
        versions={},
    )
    output_dir = tmp_path / "results"

    save_nested_cv_run(result, output_dir)
    runs, errors = load_nested_cv_runs(output_dir)

    assert not errors
    assert len(runs) == 1
    assert runs[0].comparison_key == result.comparison_key
    assert runs[0].metrics_summary["Accuracy"] == (1.0, 0.0)
    assert load_runs(output_dir) == ([], [])


def test_nested_cnn_run_saves_fold_records_separately_from_single_split(tmp_path):
    pytest.importorskip("tensorflow")

    from adhd_dlip.services.models.cnn import build_cnn

    signals = np.arange(8 * 8, dtype=np.float32).reshape(8, 8)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    subjects = np.arange(100, 108, dtype=np.int64)
    np.save(tmp_path / "X.npy", signals)
    pq.write_table(
        pa.table(
            {
                "signal_row": np.arange(8),
                "adhd_label": labels,
                "subject_id": subjects,
            }
        ),
        tmp_path / "trials.parquet",
    )

    result = run_nested_sequence_cv(
        tmp_path,
        build_model=build_cnn,
        model_name="1D CNN",
        config=CNNConfig(
            n_layers=1,
            filters=(2,),
            kernel_sizes=(3,),
            dropout=0,
            epochs=1,
            batch_size=4,
        ),
        outer_folds=2,
        inner_folds=2,
        n_trials=1,
    )

    output_dir = tmp_path / "results"
    save_nested_cv_run(result, output_dir)
    runs, errors = load_nested_cv_runs(output_dir)

    assert not errors
    assert len(runs) == 1
    assert len(runs[0].folds) == 2
    assert all(fold.selected_epochs == 1 for fold in runs[0].folds)
    assert load_runs(output_dir) == ([], [])
