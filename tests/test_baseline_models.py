import warnings

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from adhd_dlip.features import extract_trend_features
from adhd_dlip.services.experiments.records import (
    load_nested_cv_runs,
    save_nested_cv_run,
)
from adhd_dlip.services.modeling.sklearn import validate as baseline_validation
from adhd_dlip.services.modeling.sklearn.validate import (
    run_nested_baseline_models,
)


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


def test_constant_trial_trend_features_do_not_warn_on_nan_rvalues() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message="invalid value encountered in subtract",
            category=RuntimeWarning,
        )
        features = extract_trend_features(np.ones(500, dtype=np.float64))

    assert np.isnan(features["agg_linear_trend_rvalue_5_var"])


def test_nested_baseline_search_round_trips_with_inner_and_outer_folds(
    tmp_path, monkeypatch
):
    (tmp_path / "features.parquet").write_bytes(b"features")
    monkeypatch.setattr(
        baseline_validation, "load_feature_dataset", lambda _: _feature_data()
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
