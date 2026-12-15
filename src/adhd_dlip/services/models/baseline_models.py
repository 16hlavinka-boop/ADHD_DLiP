"""Baseline classifiers for participant-level hand-engineered pupil features."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from adhd_dlip.services.experiments import evaluate_predictions
from adhd_dlip.services.models.feature_data import extract_feature_dataset
from adhd_dlip.services.models.split import split_subjects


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


@dataclass
class _BaselineData:
    X_train: NDArray[np.float64]
    y_train: NDArray[np.int64]
    X_test: NDArray[np.float64]
    y_test: NDArray[np.int64]
    split: dict[str, list[int]]
    evaluation_ids: list[int]


def _prepare_baseline_data(
    feature_data: pd.DataFrame,
    random_state: int,
) -> _BaselineData:
    """Aggregate trial features by participant and create the shared split."""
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
    input_dir: Path = Path("data/prepared"),
    *,
    random_state: int = 42,
) -> dict[str, BaselineResult]:
    """Extract hand-engineered features once and evaluate all baseline models."""
    feature_data = extract_feature_dataset(input_dir)
    data = _prepare_baseline_data(feature_data, random_state)
    classifiers = {
        "naive_bayes": (
            "Gaussian Naive Bayes",
            _make_pipeline(GaussianNB()),
        ),
        "logistic_regression": (
            "Logistic Regression",
            _make_pipeline(
                LogisticRegression(max_iter=1000, random_state=random_state)
            ),
        ),
        "support_vector_machine": (
            "Support Vector Machine",
            _make_pipeline(CalibratedClassifierCV(SVC(), cv=5)),
        ),
    }
    results: dict[str, BaselineResult] = {}
    for key, (model_name, estimator) in classifiers.items():
        results[key] = _fit_prepared_baseline(
            data,
            estimator,
            model_name,
        )
    return results
