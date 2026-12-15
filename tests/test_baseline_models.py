import warnings

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from adhd_dlip.services.experiments import load_nested_cv_runs, save_nested_cv_run
from adhd_dlip.services.models import baseline_models
from adhd_dlip.services.models.baseline_models import (
    run_logistic_regression,
    run_naive_bayes,
    run_nested_baseline_models,
    run_support_vector_machine,
)
from adhd_dlip.services.models.features import extract_trend_features


def _feature_data() -> pd.DataFrame:
    rows = []
    for subject_id in range(30):
        label = subject_id % 2
        for trial in range(2):
            rows.append(
                {
                    "subject_id": subject_id,
                    "adhd_label": label,
                    "signal_row": subject_id * 2 + trial,
                    "mean": label * 2.0 + subject_id / 100 + trial / 10,
                    "variance": subject_id % 7 + trial,
                    "empty_feature": np.nan,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "run_model",
    [run_naive_bayes, run_logistic_regression, run_support_vector_machine],
)
def test_baseline_classifier_uses_participant_split_and_imputation(run_model):
    result = run_model(_feature_data())

    assert len(result.y_true) == len(result.evaluation_ids) == 6
    assert result.split["train"]
    assert result.split["validation"]
    assert set(result.evaluation_ids) == set(result.split["test"])
    assert set(result.split["train"]).isdisjoint(result.split["test"])
    assert set(result.split["validation"]).isdisjoint(result.split["test"])
    assert set(result.metrics) == {"Accuracy", "Balanced accuracy", "ROC-AUC"}
    assert np.isfinite(result.y_prob).all()


def test_constant_trial_trend_features_do_not_warn_on_nan_rvalues() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message="invalid value encountered in subtract",
            category=RuntimeWarning,
        )
        features = extract_trend_features(np.ones(500, dtype=np.float64))

    assert np.isnan(features["agg_linear_trend_rvalue_5_var"])


def test_run_baseline_models_extracts_features_once_and_runs_all_classifiers(
    monkeypatch,
):
    calls = []

    def extract(input_dir):
        calls.append(input_dir)
        return _feature_data()

    monkeypatch.setattr(baseline_models, "extract_feature_dataset", extract)

    results = baseline_models.run_baseline_models()

    assert len(calls) == 1
    assert set(results) == {
        "naive_bayes",
        "logistic_regression",
        "support_vector_machine",
    }
    assert len({tuple(result.evaluation_ids) for result in results.values()}) == 1


def test_nested_baseline_search_round_trips_with_inner_and_outer_folds(
    tmp_path, monkeypatch
):
    np.save(tmp_path / "X.npy", np.ones((2, 4), dtype=np.float32))
    pq.write_table(pa.table({"signal_row": [0, 1]}), tmp_path / "trials.parquet")
    monkeypatch.setattr(
        baseline_models, "extract_feature_dataset", lambda _: _feature_data()
    )

    results = run_nested_baseline_models(
        tmp_path,
        classifiers=(
            "naive_bayes",
            "logistic_regression",
            "support_vector_machine",
        ),
        outer_folds=3,
        inner_folds=2,
        random_state=4,
    )

    assert set(results) == {
        "naive_bayes",
        "logistic_regression",
        "support_vector_machine",
    }
    output_dir = tmp_path / "results"
    for result in results.values():
        assert len(result.folds) == 3
        assert all(fold.study["method"] == "grid_search" for fold in result.folds)
        assert all(fold.selected_epochs == 0 for fold in result.folds)
        save_nested_cv_run(result, output_dir)
    loaded, errors = load_nested_cv_runs(output_dir)

    assert not errors
    assert len(loaded) == 3
    assert all(run.parameters["model_family"] == "baseline" for run in loaded)
