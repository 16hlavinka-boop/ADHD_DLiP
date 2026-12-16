"""Baseline classifiers for participant-level hand-engineered pupil features."""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from adhd_dlip.services.data.provenance import feature_dataset_fingerprint
from adhd_dlip.services.experiments.compatibility import package_versions
from adhd_dlip.services.experiments.records import (
    NestedCVFoldResult,
    NestedCVRunResult,
    evaluate_predictions,
)
from adhd_dlip.services.features import (
    DEFAULT_FEATURE_DATASET_DIR,
    load_feature_dataset,
)
from adhd_dlip.services.modeling.config import (
    DEFAULT_INNER_FOLDS,
    DEFAULT_OUTER_FOLDS,
    DEFAULT_RANDOM_STATE,
)
from adhd_dlip.services.modeling.sklearn.config import (
    BASELINE_CLASSIFIERS,
    BaselineGrid,
    validate_classifiers,
)
from adhd_dlip.services.modeling.sklearn.fit import positive_class_probabilities
from adhd_dlip.services.modeling.sklearn.inputs import aggregate_feature_data
from adhd_dlip.services.modeling.sklearn.models.estimators import build_baseline
from adhd_dlip.services.modeling.sklearn.tune import (
    baseline_search_space,
    tune_parameters,
)
from adhd_dlip.services.modeling.split import split_subjects_cv


def run_nested_baseline_models(
    input_dir: Path = DEFAULT_FEATURE_DATASET_DIR,
    *,
    classifiers: tuple[str, ...] | None = None,
    outer_folds: int = DEFAULT_OUTER_FOLDS,
    inner_folds: int = DEFAULT_INNER_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    parameter_grids: dict[str, BaselineGrid] | None = None,
) -> dict[str, NestedCVRunResult]:
    """Tune selected baselines on inner folds and evaluate outer participant folds."""
    if outer_folds < 2 or inner_folds < 2:
        raise ValueError("Nested CV requires at least two inner and outer folds.")
    selected = validate_classifiers(classifiers)
    if parameter_grids and not set(parameter_grids) <= BASELINE_CLASSIFIERS.keys():
        raise ValueError(
            "Parameter grids must use supported baseline classifier names."
        )
    dataset_id = feature_dataset_fingerprint(input_dir)
    feature_data = load_feature_dataset(input_dir)
    X, y, groups = aggregate_feature_data(feature_data)
    outer_partitions = split_subjects_cv(
        y, groups, outer_folds, random_state=random_state
    )
    results: dict[str, NestedCVRunResult] = {}

    for classifier in selected:
        model_name = BASELINE_CLASSIFIERS[classifier]
        candidate_parameters = baseline_search_space(
            classifier, grid=(parameter_grids or {}).get(classifier)
        )
        folds = []
        for outer_index, (outer_train_ids, outer_test_ids) in enumerate(
            outer_partitions
        ):
            outer_train_mask = np.isin(groups, outer_train_ids)
            outer_test_mask = np.isin(groups, outer_test_ids)
            X_outer = X[outer_train_mask]
            y_outer = y[outer_train_mask]
            groups_outer = groups[outer_train_mask]
            inner_partitions = split_subjects_cv(
                y_outer,
                groups_outer,
                inner_folds,
                random_state=(random_state + outer_index + 1) % 2**32,
            )

            def score_parameters(
                parameters: dict[str, Any],
                *,
                inner_partitions: list[
                    tuple[NDArray[np.int64], NDArray[np.int64]]
                ] = inner_partitions,
                groups_outer: NDArray[np.int64] = groups_outer,
                classifier: str = classifier,
                y_outer: NDArray[np.int64] = y_outer,
                X_outer: NDArray[np.float64] = X_outer,
            ) -> float:
                inner_scores = []
                for inner_train_ids, inner_validation_ids in inner_partitions:
                    inner_train_mask = np.isin(groups_outer, inner_train_ids)
                    inner_validation_mask = np.isin(groups_outer, inner_validation_ids)
                    estimator = build_baseline(
                        classifier,
                        parameters,
                        random_state,
                        y_outer[inner_train_mask],
                    )
                    estimator.fit(X_outer[inner_train_mask], y_outer[inner_train_mask])
                    probabilities = positive_class_probabilities(
                        estimator, X_outer[inner_validation_mask]
                    )
                    inner_scores.append(
                        float(
                            roc_auc_score(
                                y_outer[inner_validation_mask],
                                probabilities,
                            )
                        )
                    )
                return float(np.mean(inner_scores))

            selected_parameters, study = tune_parameters(
                candidate_parameters, score_parameters
            )
            outer_estimator = build_baseline(
                classifier, selected_parameters, random_state, y_outer
            )
            outer_estimator.fit(X_outer, y_outer)
            y_prob = positive_class_probabilities(outer_estimator, X[outer_test_mask])
            y_test = y[outer_test_mask]
            metrics, confusion = evaluate_predictions(y_test, y_prob)
            folds.append(
                NestedCVFoldResult(
                    outer_fold=outer_index + 1,
                    train_subjects=outer_train_ids.tolist(),
                    test_subjects=outer_test_ids.tolist(),
                    inner_best_epochs=[],
                    selected_epochs=0,
                    metrics=metrics,
                    confusion=confusion,
                    y_true=y_test.tolist(),
                    y_prob=y_prob.tolist(),
                    parameters=selected_parameters,
                    study=study,
                )
            )

        if feature_dataset_fingerprint(input_dir) != dataset_id:
            raise ValueError("Dataset files changed during nested CV; run again.")
        results[classifier] = NestedCVRunResult(
            model=model_name,
            dataset_id=dataset_id,
            source_id=feature_data.attrs.get("source_id"),
            dataset_path=str(input_dir.resolve()),
            parameters={
                "model_family": "baseline",
                "classifier": classifier,
                "outer_folds": outer_folds,
                "inner_folds": inner_folds,
                "n_trials": len(candidate_parameters),
                "random_state": random_state,
                "feature_aggregation": "mean_of_trial_features",
            },
            folds=folds,
            versions=package_versions(),
        )
    return results
