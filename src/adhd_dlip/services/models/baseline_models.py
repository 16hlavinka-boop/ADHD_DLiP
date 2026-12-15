"""Baseline classifiers for participant-level hand-engineered pupil features."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy.special import expit  # type: ignore[import-untyped]
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from adhd_dlip.services.experiments import (
    NestedCVFoldResult,
    NestedCVRunResult,
    evaluate_predictions,
    feature_dataset_fingerprint,
    package_versions,
)
from adhd_dlip.services.models.feature_data import (
    DEFAULT_FEATURE_DATASET_DIR,
    load_feature_dataset,
)
from adhd_dlip.services.models.nested_cv import split_subjects_cv
from adhd_dlip.services.models.split import split_subjects

BASELINE_CLASSIFIERS = {
    "naive_bayes": "Gaussian Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "support_vector_machine": "Support Vector Machine",
}


@dataclass
class BaselineResult:
    """Fitted baseline model and participant-level holdout results."""

    model: str
    estimator: Pipeline
    metrics: dict[str, float]
    confusion: list[list[int]]
    split: dict[str, list[int]]
    y_true: list[int]
    y_prob: list[float]
    evaluation_ids: list[int]
    source_id: str | None = None


@dataclass
class _BaselineData:
    X_train: NDArray[np.float64]
    y_train: NDArray[np.int64]
    X_test: NDArray[np.float64]
    y_test: NDArray[np.int64]
    split: dict[str, list[int]]
    evaluation_ids: list[int]
    source_id: str | None = None


def _aggregate_feature_data(
    feature_data: pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Validate trial features and average them to one row per participant."""
    required_columns = {"subject_id", "adhd_label"}
    if feature_data.empty or not required_columns.issubset(feature_data.columns):
        raise ValueError("Feature data must include subject_id and adhd_label.")
    if feature_data[["subject_id", "adhd_label"]].isna().any().any():
        raise ValueError("Feature metadata cannot contain missing values.")
    if not feature_data["adhd_label"].isin([0, 1]).all():
        raise ValueError("ADHD labels must be binary values 0 or 1.")
    if (feature_data.groupby("subject_id")["adhd_label"].nunique() != 1).any():
        raise ValueError("Each participant must have exactly one ADHD label.")

    metadata_columns = {"subject_id", "adhd_label", "signal_row"}
    feature_columns = [
        column for column in feature_data.columns if column not in metadata_columns
    ]
    if not feature_columns or not all(
        pd.api.types.is_numeric_dtype(feature_data[column])
        for column in feature_columns
    ):
        raise ValueError("Feature data must contain numeric feature columns.")

    grouped = feature_data.groupby("subject_id", sort=True)
    X_frame = grouped[feature_columns].mean().replace([np.inf, -np.inf], np.nan)
    labels = grouped["adhd_label"].first()
    groups = X_frame.index.to_numpy(dtype=np.int64)
    y = labels.to_numpy(dtype=np.int64)
    X = X_frame.to_numpy(dtype=np.float64)

    available_features = np.isfinite(X).any(axis=0)
    if not available_features.any():
        raise ValueError("Feature data contains no finite feature values.")
    X = X[:, available_features]
    return X, y, groups


def _prepare_baseline_data(
    feature_data: pd.DataFrame,
    random_state: int,
) -> _BaselineData:
    """Aggregate trial features by participant and create the shared split."""
    X, y, groups = _aggregate_feature_data(feature_data)
    train_ids, validation_ids, test_ids = split_subjects(y, groups, random_state)
    train_validation_ids = np.concatenate((train_ids, validation_ids))
    train_mask = np.isin(groups, train_validation_ids)
    test_mask = np.isin(groups, test_ids)
    split = {
        "train": train_ids.tolist(),
        "validation": validation_ids.tolist(),
        "test": test_ids.tolist(),
    }

    return _BaselineData(
        X_train=X[train_mask],
        y_train=y[train_mask],
        X_test=X[test_mask],
        y_test=y[test_mask],
        split=split,
        evaluation_ids=groups[test_mask].tolist(),
        source_id=feature_data.attrs.get("source_id"),
    )


def _fit_baseline(
    feature_data: pd.DataFrame,
    *,
    estimator: Pipeline,
    model_name: str,
    random_state: int,
) -> BaselineResult:
    """Fit one classifier and score its held-out participants."""
    data = _prepare_baseline_data(feature_data, random_state)
    return _fit_prepared_baseline(data, estimator, model_name)


def _fit_prepared_baseline(
    data: _BaselineData,
    estimator: Pipeline,
    model_name: str,
) -> BaselineResult:
    """Fit one classifier against an already prepared shared participant split."""
    estimator.fit(data.X_train, data.y_train)
    positive_class = int(np.flatnonzero(estimator.classes_ == 1)[0])
    y_prob = estimator.predict_proba(data.X_test)[:, positive_class]
    metrics, confusion = evaluate_predictions(data.y_test, y_prob)

    return BaselineResult(
        model=model_name,
        estimator=estimator,
        metrics=metrics,
        confusion=confusion,
        split=data.split,
        y_true=data.y_test.tolist(),
        y_prob=y_prob.tolist(),
        evaluation_ids=data.evaluation_ids,
        source_id=data.source_id,
    )


def _make_pipeline(classifier: BaseEstimator) -> Pipeline:
    """Impute missing engineered features and scale them before classification."""
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        classifier,
    )


def run_naive_bayes(
    feature_data: pd.DataFrame,
    *,
    random_state: int = 42,
) -> BaselineResult:
    """Fit Gaussian Naive Bayes using hand-engineered features."""
    return _fit_baseline(
        feature_data,
        estimator=_make_pipeline(GaussianNB()),
        model_name="Gaussian Naive Bayes",
        random_state=random_state,
    )


def run_logistic_regression(
    feature_data: pd.DataFrame,
    *,
    random_state: int = 42,
) -> BaselineResult:
    """Fit logistic regression using hand-engineered features."""
    return _fit_baseline(
        feature_data,
        estimator=_make_pipeline(
            LogisticRegression(max_iter=1000, random_state=random_state)
        ),
        model_name="Logistic Regression",
        random_state=random_state,
    )


def run_support_vector_machine(
    feature_data: pd.DataFrame,
    *,
    random_state: int = 42,
) -> BaselineResult:
    """Fit an RBF support vector machine using hand-engineered features."""
    return _fit_baseline(
        feature_data,
        estimator=_make_pipeline(CalibratedClassifierCV(SVC(), cv=5)),
        model_name="Support Vector Machine",
        random_state=random_state,
    )


def run_baseline_models(
    input_dir: Path = DEFAULT_FEATURE_DATASET_DIR,
    *,
    classifiers: tuple[str, ...] | None = None,
    random_state: int = 42,
) -> dict[str, BaselineResult]:
    """Load prepared features and evaluate the selected baseline classifiers."""
    selected = _validate_classifiers(classifiers)
    feature_data = load_feature_dataset(input_dir)
    data = _prepare_baseline_data(feature_data, random_state)
    results: dict[str, BaselineResult] = {}
    for key in selected:
        model_name = BASELINE_CLASSIFIERS[key]
        estimator = _make_selected_pipeline(key, {}, random_state, data.y_train)
        results[key] = _fit_prepared_baseline(
            data,
            estimator,
            model_name,
        )
    return results


def run_nested_baseline_models(
    input_dir: Path = DEFAULT_FEATURE_DATASET_DIR,
    *,
    classifiers: tuple[str, ...] | None = None,
    outer_folds: int = 5,
    inner_folds: int = 3,
    random_state: int = 42,
) -> dict[str, NestedCVRunResult]:
    """Tune selected baselines on inner folds and evaluate outer participant folds."""
    if outer_folds < 2 or inner_folds < 2:
        raise ValueError("Nested CV requires at least two inner and outer folds.")
    selected = _validate_classifiers(classifiers)
    dataset_id = feature_dataset_fingerprint(input_dir)
    feature_data = load_feature_dataset(input_dir)
    X, y, groups = _aggregate_feature_data(feature_data)
    outer_partitions = split_subjects_cv(
        y, groups, outer_folds, random_state=random_state
    )
    results: dict[str, NestedCVRunResult] = {}

    for classifier in selected:
        model_name = BASELINE_CLASSIFIERS[classifier]
        candidate_parameters = _baseline_search_space(classifier)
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

            trials: list[dict[str, Any]] = []
            for trial_index, parameters in enumerate(candidate_parameters):
                inner_scores = []
                for inner_train_ids, inner_validation_ids in inner_partitions:
                    inner_train_mask = np.isin(groups_outer, inner_train_ids)
                    inner_validation_mask = np.isin(groups_outer, inner_validation_ids)
                    estimator = _make_selected_pipeline(
                        classifier,
                        parameters,
                        random_state,
                        y_outer[inner_train_mask],
                    )
                    estimator.fit(X_outer[inner_train_mask], y_outer[inner_train_mask])
                    score = _positive_class_scores(
                        estimator, X_outer[inner_validation_mask]
                    )
                    inner_scores.append(
                        float(
                            roc_auc_score(
                                y_outer[inner_validation_mask],
                                score,
                            )
                        )
                    )
                trials.append(
                    {
                        "trial": trial_index,
                        "validation_score": float(np.mean(inner_scores)),
                        "parameters": parameters,
                    }
                )

            best_trial = max(trials, key=lambda trial: trial["validation_score"])
            selected_parameters = best_trial["parameters"]
            outer_estimator = _make_selected_pipeline(
                classifier, selected_parameters, random_state, y_outer
            )
            outer_estimator.fit(X_outer, y_outer)
            y_prob = _positive_class_probabilities(outer_estimator, X[outer_test_mask])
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
                    study={
                        "method": "grid_search",
                        "direction": "maximize",
                        "objective": "mean_inner_roc_auc",
                        "n_trials": len(trials),
                        "best_trial": best_trial["trial"],
                        "best_validation_score": best_trial["validation_score"],
                        "trials": trials,
                    },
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


def _validate_classifiers(classifiers: tuple[str, ...] | None) -> tuple[str, ...]:
    selected = tuple(BASELINE_CLASSIFIERS) if classifiers is None else classifiers
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(classifier not in BASELINE_CLASSIFIERS for classifier in selected)
    ):
        raise ValueError("Select one or more supported baseline classifiers.")
    return selected


def _baseline_search_space(classifier: str) -> list[dict[str, Any]]:
    if classifier == "naive_bayes":
        return [{"var_smoothing": value} for value in (1e-11, 1e-9, 1e-7, 1e-5)]
    if classifier == "logistic_regression":
        return [{"C": value} for value in (0.01, 0.1, 1.0, 10.0, 100.0)]
    return [
        {"C": c_value, "gamma": gamma}
        for c_value in (0.1, 1.0, 10.0)
        for gamma in ("scale", "auto")
    ]


def _make_selected_pipeline(
    classifier: str,
    parameters: dict[str, Any],
    random_state: int,
    labels: NDArray[np.int64],
) -> Pipeline:
    if classifier == "naive_bayes":
        model: BaseEstimator = GaussianNB(
            var_smoothing=float(parameters.get("var_smoothing", 1e-9))
        )
    elif classifier == "logistic_regression":
        model = LogisticRegression(
            C=float(parameters.get("C", 1.0)),
            max_iter=1000,
            random_state=random_state,
        )
    elif classifier == "support_vector_machine":
        svm = SVC(
            C=float(parameters.get("C", 1.0)),
            gamma=parameters.get("gamma", "scale"),
        )
        class_counts = np.bincount(labels, minlength=2)
        calibration_folds = min(5, int(np.min(class_counts)))
        model = (
            CalibratedClassifierCV(svm, cv=calibration_folds)
            if calibration_folds >= 2
            else svm
        )
    else:
        raise ValueError(f"Unknown baseline classifier: {classifier}")
    return _make_pipeline(model)


def _positive_class_scores(
    estimator: Pipeline,
    X: NDArray[np.float64],
) -> NDArray[np.float64]:
    if hasattr(estimator, "predict_proba"):
        probabilities = np.asarray(estimator.predict_proba(X), dtype=np.float64)
        positive_class = int(np.flatnonzero(estimator.classes_ == 1)[0])
        return probabilities[:, positive_class]
    scores = np.asarray(estimator.decision_function(X), dtype=np.float64)
    return scores if estimator.classes_[1] == 1 else -scores


def _positive_class_probabilities(
    estimator: Pipeline,
    X: NDArray[np.float64],
) -> NDArray[np.float64]:
    if hasattr(estimator, "predict_proba"):
        return _positive_class_scores(estimator, X)
    return np.asarray(expit(_positive_class_scores(estimator, X)), dtype=np.float64)
