from dataclasses import asdict, replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adhd_dlip.services.experiments.compatibility import implementation_fingerprint
from adhd_dlip.services.experiments.records import (
    NestedCVFoldResult,
    NestedCVRunResult,
    evaluate_predictions,
    load_nested_cv_runs,
    save_nested_cv_run,
)
from adhd_dlip.services.modeling.keras.config import (
    CNNConfig,
    default_search_space,
    search_specification,
)
from adhd_dlip.services.modeling.keras.validate import (
    run_nested_keras_cv,
)
from adhd_dlip.services.modeling.split import split_subjects_cv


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


def test_nested_cv_records_round_trip(tmp_path):
    y_true = [0, 1]
    y_prob = [0.2, 0.8]
    metrics, confusion = evaluate_predictions(
        np.asarray(y_true), np.asarray(y_prob, dtype=np.float64)
    )
    config = CNNConfig(input_length=1600, epochs=5)
    trial_parameters = {
        name: getattr(config, name)
        for name in (
            "learning_rate",
            "dropout",
            "batch_size",
            "subsample_factor",
            "n_layers",
        )
    }
    folds = [
        NestedCVFoldResult(
            outer_fold=index,
            train_subjects=train,
            test_subjects=test,
            inner_best_epochs=epochs,
            selected_epochs=selected,
            metrics=metrics,
            confusion=confusion,
            y_true=y_true,
            y_prob=y_prob,
            parameters=asdict(
                replace(
                    config,
                    input_length=(config.input_length + config.subsample_factor - 1)
                    // config.subsample_factor,
                    epochs=selected,
                    random_state=config.random_state + index * 2,
                )
            ),
            study={
                "method": "optuna",
                "specification": search_specification(
                    replace(config, random_state=config.random_state + index - 1),
                    default_search_space(config),
                ),
                "direction": "minimize",
                "objective": "mean_minimum_inner_validation_loss",
                "n_trials": 1,
                "best_trial": 0,
                "best_validation_loss": 0.2,
                "trials": [
                    {
                        **trial_parameters,
                        "trial": 0,
                        "state": "COMPLETE",
                        "validation_loss": 0.2,
                        "filters": list(config.filters),
                        "inner_best_epochs": epochs,
                    }
                ],
            },
        )
        for index, (train, test, epochs, selected) in enumerate(
            [([3, 4], [1, 2], [2, 3], 3), ([1, 2], [3, 4], [3, 4], 4)], start=1
        )
    ]
    result = NestedCVRunResult(
        model="1D CNN",
        dataset_id="dataset",
        dataset_path=str(tmp_path),
        parameters={
            **asdict(config),
            "outer_folds": 2,
            "inner_folds": 2,
            "n_trials": 1,
            "search_space": default_search_space(config),
        },
        folds=folds,
        versions={},
        implementation_id=implementation_fingerprint("1D CNN"),
    )
    output_dir = tmp_path / "results"

    save_nested_cv_run(result, output_dir)
    runs, errors = load_nested_cv_runs(output_dir)

    assert not errors
    assert len(runs) == 1
    assert runs[0].comparison_key == result.comparison_key
    assert runs[0].metrics_summary["Accuracy"] == (1.0, 0.0)


def test_nested_cnn_run_saves_fold_records(tmp_path):
    pytest.importorskip("tensorflow")

    from adhd_dlip.services.modeling.keras.models.cnn import build_cnn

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

    result = run_nested_keras_cv(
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
